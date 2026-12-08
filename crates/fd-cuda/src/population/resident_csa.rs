//! Explicit-start resident OPT-00 CSA on the owner stream.

use std::mem::size_of;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use super::resident_abi::*;
use super::resident_layout::{CsaResidentLayout, CsaResidentShape};
use crate::{
    CudaBuffer, CudaError, CudaEvent, CudaFunction, CudaHostPinned, FdLocalOptSummaryF32,
    FdVec3F32, FdVec4F32, FdVinaWeightsF32, GpuLocalOptWorkspace, GpuReceptorGrid,
    LocalOptLigandDesc, LocalOptOptions, LocalOptPoseF32,
};

/// Parent selection applies the same persistent unused flags as CPU CSA.
#[derive(Clone, Copy, Debug)]
pub enum ResidentCsaParentSelection {
    LowestEnergyUnused,
    RandomUnused,
}

#[derive(Clone, Copy)]
pub struct ResidentCsaOptions<'a> {
    pub task_id: u64,
    pub attempt_id: u64,
    pub seed: u64,
    /// Raw ligand identity. The device applies the CSA RNG domain separator.
    pub ligand_identity_hash: u64,
    pub local_opt: LocalOptOptions,
    pub total_evaluations: u64,
    /// Workspace budget in bytes. The caller already owns the grid.
    pub max_device_bytes: u64,
    /// Maximum number of rounds enqueued per completion check, capped at 32.
    pub chunk_rounds: usize,
    pub search_min: [f64; 3],
    pub search_max: [f64; 3],
    pub feasibility_tolerance: f64,
    pub rounds: usize,
    pub initial_cutoff: f64,
    /// The CPU cutoff policy for each positive numbered child round.
    pub cutoff_for_round: &'a dyn Fn(usize) -> f64,
    pub seeds_per_round: usize,
    pub children_per_seed: usize,
    pub parent_selection: ResidentCsaParentSelection,
    pub mutation_weight: f64,
    pub crossover_weight: f64,
    pub translation_probability: f64,
    pub rotation_probability: f64,
    pub torsion_probability: f64,
    pub translation_step_angstrom: f64,
    pub rotation_step_rad: f64,
    pub torsion_step_rad: f64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ResidentCsaWork {
    pub joint_evaluations: u64,
    pub energy_only_evaluations: u64,
    pub other_evaluations: u64,
    pub remaining: u64,
    pub unresolved: u64,
    pub indeterminate: bool,
}

impl From<CsaSettleReceipt> for ResidentCsaWork {
    fn from(receipt: CsaSettleReceipt) -> Self {
        Self {
            joint_evaluations: receipt.joint_evaluations,
            energy_only_evaluations: receipt.energy_only_evaluations,
            other_evaluations: receipt.other_evaluations,
            remaining: receipt.remaining,
            unresolved: receipt.unresolved,
            indeterminate: receipt.indeterminate != 0,
        }
    }
}

#[derive(Debug)]
pub struct ResidentCsaFailure {
    pub error: CudaError,
    pub work: ResidentCsaWork,
    /// Device stage status when a completion receipt is available.
    pub stage_status: Option<u32>,
}

impl std::fmt::Display for ResidentCsaFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.error.fmt(f)?;
        if let Some(status) = self.stage_status {
            write!(f, " (status {status})")?;
        }
        Ok(())
    }
}

impl std::error::Error for ResidentCsaFailure {}

#[derive(Debug, Clone)]
pub struct ResidentCsaCandidate {
    pub pose: LocalOptPoseF32,
    pub summary: FdLocalOptSummaryF32,
    pub chain_id: u64,
    pub proposal_index: u64,
    pub candidate_id: u64,
    pub box_violation: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResidentCsaStop {
    Completed,
    Cancelled,
    EvaluationBudgetExhausted,
    EmptyFeasibleBank,
}

#[derive(Debug, Default)]
pub struct ResidentCsaAccounting {
    pub init_attempts: u64,
    pub chains_initialized: u64,
    pub proposals_attempted: u64,
    pub local_failures: u64,
    pub truncated: u64,
    pub infeasible: u64,
    /// Child-round bank decisions over feasible proposals.
    pub accepted: u64,
    pub rejected: u64,
}

#[derive(Debug, Default)]
pub struct ResidentCsaTiming {
    /// Host duration for the explicit start transfers.
    pub htod_ms: f64,
    /// Sum of per-round CUDA event intervals enclosing the five ordered kernel launches.
    pub kernel_ms: f64,
    /// Sum of per-round CUDA event intervals enclosing receipt DMA, plus host duration
    /// of the synchronous bank-state and final result transfers.
    pub dtoh_ms: f64,
}

#[derive(Debug)]
pub struct ResidentCsaResult {
    pub accounting: ResidentCsaAccounting,
    pub timing: ResidentCsaTiming,
    pub device_bytes: u64,
    pub grid_id: u64,
    pub ptx_source: &'static str,
    pub bank: Vec<ResidentCsaCandidate>,
    pub best: Option<ResidentCsaCandidate>,
    pub best_feasible: bool,
    pub work: ResidentCsaWork,
    pub rounds_completed: u64,
    pub batches_executed: usize,
    pub stop: ResidentCsaStop,
    pub elapsed: Duration,
}

#[derive(Debug)]
pub struct ResidentCsaSearch {
    pub accounting: ResidentCsaAccounting,
    pub timing: ResidentCsaTiming,
    pub device_bytes: u64,
    pub ptx_source: &'static str,
    pub bank: Vec<ResidentCsaCandidate>,
    pub best: Option<ResidentCsaCandidate>,
    pub best_feasible: bool,
    pub work: ResidentCsaWork,
    pub rounds_completed: u64,
    pub batches_executed: usize,
    pub stop: ResidentCsaStop,
    pub elapsed: Duration,
}

/// Direct S0 candidates carry translations relative to the first input translation.
#[derive(Debug)]
pub struct ResidentS0CsaResult {
    pub translation_origin: fd_core::Vec3,
    pub search: ResidentCsaSearch,
}

const INVALID_OPTIONS: CudaError = CudaError::InvalidInput("invalid resident CSA options");
const BYTE_OVERFLOW: CudaError = CudaError::InvalidInput("resident CSA byte count overflow");
const INVALID_RECEIPT: CudaError =
    CudaError::InvalidInput("invalid resident CSA completion receipt");

fn validate(
    options: &ResidentCsaOptions<'_>,
    num_atoms: usize,
    num_torsions: usize,
    starts: &[LocalOptPoseF32],
    heavy_indices: &[u32],
) -> Result<CsaRoundConfigF64, CudaError> {
    let probabilities = [
        options.translation_probability,
        options.rotation_probability,
        options.torsion_probability,
    ];
    let weights = [options.mutation_weight, options.crossover_weight];
    let steps = [
        options.translation_step_angstrom,
        options.rotation_step_rad,
        options.torsion_step_rad,
    ];
    if options.rounds == usize::MAX
        || options.chunk_rounds == 0
        || !options.initial_cutoff.is_finite()
        || options.initial_cutoff <= 0.0
        || options
            .search_min
            .into_iter()
            .zip(options.search_max)
            .any(|(lo, hi)| !lo.is_finite() || !hi.is_finite() || lo > hi)
        || !options.feasibility_tolerance.is_finite()
        || options.feasibility_tolerance < 0.0
        || weights
            .into_iter()
            .chain(probabilities)
            .any(|v| !v.is_finite() || v < 0.0)
        || !weights.into_iter().sum::<f64>().is_finite()
        || weights.into_iter().sum::<f64>() <= 0.0
        || !probabilities.into_iter().sum::<f64>().is_finite()
        || probabilities[0] + probabilities[1] <= 0.0
        || steps
            .iter()
            .any(|v| !v.is_finite() || *v <= 0.0 || !(*v as f32).is_finite())
        || heavy_indices.is_empty()
    {
        return Err(INVALID_OPTIONS);
    }
    options.local_opt.validate()?;
    crate::local_opt::validate_poses(starts, num_torsions, num_atoms)?;
    let mut sorted = heavy_indices.to_vec();
    sorted.sort_unstable();
    if sorted.iter().any(|&index| index as usize >= num_atoms)
        || sorted.windows(2).any(|pair| pair[0] == pair[1])
    {
        return Err(CudaError::InvalidInput(
            "invalid resident CSA heavy-atom order",
        ));
    }
    Ok(CsaRoundConfigF64 {
        task_id: options.task_id,
        attempt_id: options.attempt_id,
        seed: options.seed,
        ligand_identity_hash: options.ligand_identity_hash,
        mutation_weight: options.mutation_weight,
        crossover_weight: options.crossover_weight,
        translation_probability: probabilities[0],
        rotation_probability: probabilities[1],
        torsion_probability: probabilities[2],
        translation_step_angstrom: steps[0],
        rotation_step_rad: steps[1],
        torsion_step_rad: steps[2],
        seeds_per_round: options.seeds_per_round.min(starts.len()) as u32,
        children_per_seed: u32::try_from(options.children_per_seed).map_err(|_| INVALID_OPTIONS)?,
        parent_selection: match options.parent_selection {
            ResidentCsaParentSelection::LowestEnergyUnused => 0,
            ResidentCsaParentSelection::RandomUnused => 1,
        },
        local_cap: options.local_opt.max_evaluations,
        total_cap: options.total_evaluations,
    })
}

fn device_bytes(layout: &CsaResidentLayout, heavy_atoms: usize) -> Result<u64, CudaError> {
    let bank = u64::from(layout.bank_poses.count);
    let round = u64::from(layout.round_poses.count);
    let parts = [
        (bank + 1, size_of::<FdLocalOptSummaryF32>()),
        (bank + 1 + round, size_of::<CsaRank>() + size_of::<f64>()),
        (bank, size_of::<u8>() + size_of::<f64>() + size_of::<u64>()),
        (
            round,
            3 * size_of::<u32>()
                + size_of::<u8>()
                + CSA_WORK_SLOT_WORDS as usize * size_of::<u64>(),
        ),
        (heavy_atoms as u64, size_of::<u32>()),
        (u64::from(CSA_WORK_WORDS), size_of::<u64>()),
        (
            1,
            size_of::<FdVec3F32>()
                + size_of::<CsaAcceptedBoxF64>()
                + size_of::<u64>()
                + size_of::<CsaRoundConfigF64>()
                + size_of::<CsaPrepareReceipt>()
                + size_of::<CsaSettleReceipt>()
                + size_of::<CsaAcceptedReceipt>()
                + size_of::<CsaBankState>()
                + size_of::<CsaBankUpdateReceipt>(),
        ),
    ];
    parts
        .into_iter()
        .try_fold(layout.known_device_bytes, |sum, (count, stride)| {
            count
                .checked_mul(stride as u64)
                .and_then(|bytes| sum.checked_add(bytes))
                .ok_or(BYTE_OVERFLOW)
        })
}

/// Run explicit-start, direct-RMSD CSA with OPT-00 and no backend fallback.
/// The seed cohort determines bank capacity. Keep the exact original bounds
/// and CPU cutoff sequence in `options`. Cancellation is checked between
/// bounded chunks; completed device work remains in the receipt.
pub fn run_resident_csa(
    grid: &GpuReceptorGrid,
    ligand: &LocalOptLigandDesc,
    weights: FdVinaWeightsF32,
    starts: &[LocalOptPoseF32],
    heavy_indices: &[u32],
    options: &ResidentCsaOptions<'_>,
    cancel: Option<&AtomicBool>,
) -> Result<ResidentCsaResult, ResidentCsaFailure> {
    let start_time = Instant::now();
    let mut work = ResidentCsaWork {
        remaining: options.total_evaluations,
        ..ResidentCsaWork::default()
    };
    let mut stage_status = None;
    run(
        grid,
        ligand,
        weights,
        starts,
        heavy_indices,
        options,
        cancel,
        &mut work,
        &mut stage_status,
    )
    .map(|mut result| {
        result.elapsed = start_time.elapsed();
        ResidentCsaResult {
            grid_id: grid.grid_id(),
            accounting: result.accounting,
            timing: result.timing,
            device_bytes: result.device_bytes,
            ptx_source: result.ptx_source,
            bank: result.bank,
            best: result.best,
            best_feasible: result.best_feasible,
            work: result.work,
            rounds_completed: result.rounds_completed,
            batches_executed: result.batches_executed,
            stop: result.stop,
            elapsed: result.elapsed,
        }
    })
    .map_err(|error| ResidentCsaFailure {
        error,
        work,
        stage_status,
    })
}

#[allow(clippy::too_many_arguments)]
fn run(
    grid: &GpuReceptorGrid,
    ligand: &LocalOptLigandDesc,
    weights: FdVinaWeightsF32,
    starts: &[LocalOptPoseF32],
    heavy_indices: &[u32],
    options: &ResidentCsaOptions<'_>,
    cancel: Option<&AtomicBool>,
    work: &mut ResidentCsaWork,
    stage_status: &mut Option<u32>,
) -> Result<ResidentCsaSearch, CudaError> {
    ligand.validate()?;
    let config = validate(
        options,
        ligand.atoms.len(),
        ligand.joints.len(),
        starts,
        heavy_indices,
    )?;
    if cancel.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
        return Ok(empty_search(*work, ResidentCsaStop::Cancelled));
    }
    let moving_atoms = ligand.joints.iter().try_fold(0usize, |sum, joint| {
        sum.checked_add(joint.moving_atoms.len())
            .ok_or(BYTE_OVERFLOW)
    })?;
    let shape = CsaResidentShape {
        atoms: ligand.atoms.len(),
        heavy_atoms: heavy_indices.len(),
        torsions: ligand.joints.len(),
        moving_atoms,
        intra_pairs: ligand.intra_pairs.len(),
        bank_size: starts.len(),
        seeds_per_round: options.seeds_per_round,
        children_per_seed: options.children_per_seed,
    };
    let limits = grid.info().launch_limits;
    if limits.max_threads_per_block.min(limits.max_block_x) < 128 || limits.max_grid_y == 0 {
        return Err(CudaError::LaunchLimit(
            "resident CSA requires 128-thread OPT-00 blocks",
        ));
    }
    let context = grid.context();
    let layout = CsaResidentLayout::checked(
        shape,
        limits.max_grid_x.saturating_mul(128),
        options.max_device_bytes,
    )?;
    run_protocol(
        CsaObjective::Grid {
            grid,
            ligand,
            weights,
        },
        context,
        shape,
        layout,
        config,
        ligand.pivot_ref,
        starts,
        heavy_indices,
        options,
        cancel,
        work,
        stage_status,
    )
}

/// Run explicit-start native CSA with the direct S0 objective. Search-box
/// feasibility bounds use receptor-frame coordinates. All emitted poses use
/// one translated frame; add `translation_origin` to each emitted translation.
pub fn run_resident_s0_csa(
    session: &crate::CudaSession,
    batch: &crate::ferrum::S0Opt00BatchRequest<'_>,
    options: &ResidentCsaOptions<'_>,
    cancel: Option<&AtomicBool>,
) -> Result<ResidentS0CsaResult, ResidentCsaFailure> {
    let timer = Instant::now();
    let mut work = ResidentCsaWork {
        remaining: options.total_evaluations,
        ..Default::default()
    };
    let mut stage_status = None;
    let result = (|| {
        let frame = crate::ferrum::PopulationFrame::new(batch, options.local_opt)?;
        let mut local = *options;
        frame.translate_bounds(&mut local.search_min, &mut local.search_max);
        let packed = &frame.packed;
        let starts = &frame.starts;
        let config = validate(
            &local,
            packed.atoms.len(),
            packed.joints.len(),
            starts,
            &packed.heavy,
        )?;
        let shape = CsaResidentShape {
            atoms: packed.atoms.len(),
            heavy_atoms: packed.heavy.len(),
            torsions: packed.joints.len(),
            moving_atoms: packed.moving.len(),
            intra_pairs: batch.pairs.len(),
            bank_size: starts.len(),
            seeds_per_round: options.seeds_per_round,
            children_per_seed: options.children_per_seed,
        };
        let limits = session.device_info().launch_limits;
        if limits.max_threads_per_block.min(limits.max_block_x) < 128 {
            return Err(CudaError::LaunchLimit(
                "resident CSA requires 128-thread blocks",
            ));
        }
        let layout = CsaResidentLayout::checked_for_solver(
            shape,
            limits.max_grid_x.saturating_mul(32),
            options.max_device_bytes,
            |rows| crate::driver::S0PopulationWorkspace::bytes(packed, rows),
        )?;
        let pivot = [
            packed.config.pivot_x,
            packed.config.pivot_y,
            packed.config.pivot_z,
        ];
        let mut search = run_protocol(
            CsaObjective::Direct(packed),
            &session.context,
            shape,
            layout,
            config,
            pivot,
            starts,
            &packed.heavy,
            &local,
            cancel,
            &mut work,
            &mut stage_status,
        )?;
        search.elapsed = timer.elapsed();
        Ok(ResidentS0CsaResult {
            translation_origin: frame.translation_origin,
            search,
        })
    })();
    result.map_err(|error| ResidentCsaFailure {
        error,
        work,
        stage_status,
    })
}

fn empty_search(work: ResidentCsaWork, stop: ResidentCsaStop) -> ResidentCsaSearch {
    ResidentCsaSearch {
        accounting: ResidentCsaAccounting::default(),
        timing: ResidentCsaTiming::default(),
        device_bytes: 0,
        ptx_source: crate::RUST_PTX_SOURCE,
        bank: Vec::new(),
        best: None,
        best_feasible: false,
        work,
        rounds_completed: 0,
        batches_executed: 0,
        stop,
        elapsed: Duration::ZERO,
    }
}

enum CsaObjective<'a> {
    Grid {
        grid: &'a GpuReceptorGrid,
        ligand: &'a LocalOptLigandDesc,
        weights: FdVinaWeightsF32,
    },
    Direct(&'a crate::ferrum::PackedOpt),
}

#[allow(clippy::too_many_arguments)]
fn run_protocol(
    objective: CsaObjective<'_>,
    context: &std::sync::Arc<crate::CudaContext>,
    shape: CsaResidentShape,
    layout: CsaResidentLayout,
    config: CsaRoundConfigF64,
    pivot_ref: [f32; 3],
    starts: &[LocalOptPoseF32],
    heavy_indices: &[u32],
    options: &ResidentCsaOptions<'_>,
    cancel: Option<&AtomicBool>,
    work: &mut ResidentCsaWork,
    stage_status: &mut Option<u32>,
) -> Result<ResidentCsaSearch, CudaError> {
    let cancelled = || cancel.is_some_and(|flag| flag.load(Ordering::Relaxed));
    let mut result = empty_search(*work, ResidentCsaStop::Completed);
    if cancelled() {
        result.stop = ResidentCsaStop::Cancelled;
        return Ok(result);
    }

    let bytes = device_bytes(&layout, heavy_indices.len())?;
    result.device_bytes = bytes;
    if bytes > options.max_device_bytes || bytes > context.memory_info()?.free_bytes {
        return Err(CudaError::InvalidInput(
            "resident CSA workspace exceeds device byte limit",
        ));
    }
    let prepare = context.function(CudaFunction::CSA_PREPARE_ROUND_ENTRY)?;
    let settle = context.function(CudaFunction::CSA_SETTLE_OPT00_ENTRY)?;
    let accepted = context.function(CudaFunction::CSA_PREPARE_ACCEPTED_ENTRY)?;
    let bank = context.function(CudaFunction::CSA_BANK_UPDATE_ENTRY)?;

    let rows = layout.round_poses.count;
    let capacity = layout.bank_poses.count;
    let torsions = shape.torsions as u32;
    let resident_rows = (layout.best_pose.offset + layout.best_pose.count) as usize;
    let resident_torsions = (layout.best_torsions.offset + layout.best_torsions.count) as usize;
    let grid_solver;
    let grid_entry;
    let direct_solver;
    let grid_launch;
    let direct_launch;
    type Launch<'a> = dyn Fn(&CudaBuffer<u32>) -> Result<(), CudaError> + 'a;
    let (cuda, launch): (ProtocolBuffers<'_>, &Launch<'_>) = match objective {
        CsaObjective::Grid {
            grid,
            ligand,
            weights,
        } => {
            grid_solver = GpuLocalOptWorkspace::new(grid, ligand, weights, rows as usize)?;
            grid_entry = context.function(CudaFunction::POPULATION_SOLVE_ENTRY)?;
            let resources = grid_solver.prepare_population(grid, options.local_opt, starts)?;
            grid_launch = |caps: &CudaBuffer<u32>| {
                grid_solver.enqueue_population_solve(&grid_entry, grid, rows, caps)
            };
            (ProtocolBuffers::from(resources), &grid_launch)
        }
        CsaObjective::Direct(packed) => {
            direct_solver =
                crate::driver::S0PopulationWorkspace::new(context, packed, rows as usize)?;
            direct_launch = |caps: &CudaBuffer<u32>| direct_solver.solve(caps);
            (ProtocolBuffers::from(&direct_solver), &direct_launch)
        }
    };
    let stream = cuda.stream;
    let storage = CudaBuffer::alloc(context.clone(), CSA_WORK_WORDS as usize)?;
    let slots = CudaBuffer::alloc(
        context.clone(),
        (rows as usize) * CSA_WORK_SLOT_WORDS as usize,
    )?;
    let kinds = CudaBuffer::alloc(context.clone(), rows as usize)?;
    let parents = CudaBuffer::alloc(context.clone(), capacity as usize)?;
    let config_buf = CudaBuffer::from_slice(context, &[config])?;
    let heavy = CudaBuffer::from_slice(context, heavy_indices)?;
    let pivot = CudaBuffer::from_slice(context, &[vec3(pivot_ref)])?;
    let box_buf = CudaBuffer::from_slice(
        context,
        &[CsaAcceptedBoxF64 {
            min: options.search_min,
            max: options.search_max,
            tolerance: options.feasibility_tolerance,
        }],
    )?;
    let prepare_receipt = CudaBuffer::from_slice(context, &[CsaPrepareReceipt::default()])?;
    let settle_receipt = CudaBuffer::from_slice(context, &[CsaSettleReceipt::default()])?;
    let accepted_receipt = CudaBuffer::from_slice(context, &[CsaAcceptedReceipt::default()])?;
    let bank_receipt = CudaBuffer::from_slice(context, &[CsaBankUpdateReceipt::default()])?;
    let state = CudaBuffer::from_slice(context, &[CsaBankState::default()])?;
    let candidate_id = CudaBuffer::from_slice(context, &[1_u64])?;
    let caps = CudaBuffer::alloc(context.clone(), rows as usize)?;
    let chains = CudaBuffer::alloc(context.clone(), rows as usize)?;
    let dispositions = CudaBuffer::alloc(context.clone(), rows as usize)?;
    let round_rank = CudaBuffer::alloc(context.clone(), rows as usize)?;
    let round_violation = CudaBuffer::alloc(context.clone(), rows as usize)?;
    let xyz = CudaBuffer::alloc(
        context.clone(),
        (layout.round_xyz.offset + layout.round_xyz.count) as usize,
    )?;
    let used = CudaBuffer::alloc(context.clone(), capacity as usize)?;
    let distances = CudaBuffer::alloc(context.clone(), capacity as usize)?;
    let bank_trans = CudaBuffer::alloc(context.clone(), resident_rows)?;
    let bank_quat = CudaBuffer::alloc(context.clone(), resident_rows)?;
    let bank_torsions = CudaBuffer::alloc(context.clone(), resident_torsions.max(1))?;
    let bank_summary = CudaBuffer::alloc(context.clone(), resident_rows)?;
    let bank_rank = CudaBuffer::alloc(context.clone(), resident_rows)?;
    let bank_violation = CudaBuffer::alloc(context.clone(), resident_rows)?;
    let start_trans: Vec<_> = starts.iter().map(|pose| vec3(pose.translation)).collect();
    let start_quat: Vec<_> = starts
        .iter()
        .map(|pose| {
            let [w, x, y, z] = pose.orientation;
            FdVec4F32 { w, x, y, z }
        })
        .collect();
    let start_torsions: Vec<_> = starts
        .iter()
        .flat_map(|pose| pose.torsions.iter().copied())
        .collect();
    let upload_begin = Instant::now();
    cuda.in_trans.copy_from_slice(&start_trans)?;
    cuda.in_quat.copy_from_slice(&start_quat)?;
    if torsions != 0 {
        cuda.in_torsions.copy_from_slice(&start_torsions)?;
    }
    drop((start_trans, start_quat, start_torsions));
    result.timing.htod_ms = upload_begin.elapsed().as_secs_f64() * 1000.0;
    let total_rounds = options.rounds + 1;
    let mut round_reads = (0..options.chunk_rounds.min(32).min(total_rounds))
        .map(|_| {
            Ok(RoundReadback {
                settled: CudaHostPinned::alloc_zeroed(context.clone(), 1)?,
                accepted: CudaHostPinned::alloc_zeroed(context.clone(), 1)?,
                bank: CudaHostPinned::alloc_zeroed(context.clone(), 1)?,
                begin: CudaEvent::create(context.clone())?,
                kernels_end: CudaEvent::create(context.clone())?,
                transfers_end: CudaEvent::create(context.clone())?,
            })
        })
        .collect::<Result<Vec<_>, CudaError>>()?;
    let resident = || CsaBankPoseBuffers {
        trans: &bank_trans,
        quat: &bank_quat,
        torsions: &bank_torsions,
        summary: &bank_summary,
        rank: &bank_rank,
        violation: &bank_violation,
    };
    let round_pose = || CsaBankPoseBuffers {
        trans: cuda.out_trans,
        quat: cuda.out_quat,
        torsions: cuda.out_torsions,
        summary: cuda.out_summary,
        rank: &round_rank,
        violation: &round_violation,
    };
    let prepare_buffers = CsaPrepareBuffers {
        resident: resident(),
        used: &used,
        state: &state,
        config: &config_buf,
        work_storage: &storage,
        slots_storage: &slots,
        kinds_storage: &kinds,
        parents: &parents,
        settled: &settle_receipt,
        accepted: &accepted_receipt,
        bank_update: &bank_receipt,
        in_trans: cuda.in_trans,
        in_quat: cuda.in_quat,
        in_torsions: cuda.in_torsions,
        evaluation_caps: &caps,
        chain_ids: &chains,
        solver_summary: cuda.out_summary,
        receipt: &prepare_receipt,
    };
    let settle_buffers = CsaSettleBuffers {
        work_storage: &storage,
        slots_storage: &slots,
        prepared: &prepare_receipt,
        evaluation_caps: &caps,
        summaries: cuda.out_summary,
        receipt: &settle_receipt,
    };
    let accepted_buffers = CsaAcceptedBuffers {
        atoms: cuda.atoms,
        joints: cuda.joints,
        moving_atoms: cuda.moving_atoms,
        heavy_indices: &heavy,
        pivot: &pivot,
        search_box: &box_buf,
        evaluation_caps: &caps,
        chain_ids: &chains,
        settled: &settle_receipt,
        round: round_pose(),
        coords: cuda.work_coords,
        xyz: &xyz,
        dispositions: &dispositions,
        next_candidate_id: &candidate_id,
        receipt: &accepted_receipt,
    };
    let bank_buffers = CsaBankUpdateBuffers {
        round: round_pose(),
        dispositions: &dispositions,
        accepted: &accepted_receipt,
        resident: resident(),
        xyz: &xyz,
        used: &used,
        distances: &distances,
        state: &state,
        receipt: &bank_receipt,
    };

    let mut bank_state = CsaBankState::default();
    let mut first = 0;
    let mut last_batch = 0_u64;
    while first < total_rounds {
        if cancelled() {
            result.stop = ResidentCsaStop::Cancelled;
            break;
        }
        // Read the seed outcome before allowing a child round.
        let count = if first == 0 {
            1
        } else {
            options.chunk_rounds.min(32)
        };
        let end = first.saturating_add(count).min(total_rounds);
        let mut possible_calls = 0_u64;
        let mut unsettled = 0_u64;
        let submitted = (|| {
            for (round, readback) in (first..end).zip(&mut round_reads) {
                let cutoff = if round == 0 {
                    options.initial_cutoff
                } else {
                    (options.cutoff_for_round)(round)
                };
                if !cutoff.is_finite() || cutoff <= 0.0 {
                    return Err(INVALID_OPTIONS);
                }
                let round_rows = rows;
                readback.begin.record(stream)?;
                prepare.launch_csa_prepare_round(
                    stream,
                    &prepare_buffers,
                    CsaPreparePlan {
                        round_rows,
                        capacity,
                        torsions,
                        round: round as u64,
                    },
                )?;
                let eligible_rows = if round == 0 { capacity } else { round_rows };
                let bound = u64::from(eligible_rows) * u64::from(config.local_cap);
                let launch = launch(&caps);
                // Driver launch errors can represent an asynchronous fault from
                // earlier work. Validation failures precede submission.
                if launch.is_ok() || matches!(launch, Err(CudaError::DriverCallFailed { .. })) {
                    possible_calls = possible_calls.saturating_add(bound);
                    unsettled = bound;
                }
                launch?;
                settle.launch_csa_settle_opt00(
                    stream,
                    &settle_buffers,
                    CsaSettlePlan {
                        round_rows,
                        task_id: options.task_id,
                        attempt_id: options.attempt_id,
                    },
                )?;
                unsettled = 0;
                accepted.launch_csa_prepare_accepted(
                    stream,
                    &accepted_buffers,
                    CsaAcceptedPlan {
                        num_atoms: shape.atoms as u32,
                        num_torsions: torsions,
                        num_moving_atoms: shape.moving_atoms as u32,
                        num_heavy_atoms: shape.heavy_atoms as u32,
                        round_rows,
                        proposal_index: round as u64,
                        bank_capacity: capacity,
                    },
                )?;
                bank.launch_csa_bank_update(
                    stream,
                    &bank_buffers,
                    CsaBankUpdatePlan {
                        round_rows,
                        capacity,
                        heavy_atoms: shape.heavy_atoms as u32,
                        torsions,
                        cutoff,
                    },
                )?;
                readback.kernels_end.record(stream)?;
                settle_receipt.copy_to_pinned_async(&mut readback.settled, 1, stream)?;
                accepted_receipt.copy_to_pinned_async(&mut readback.accepted, 1, stream)?;
                bank_receipt.copy_to_pinned_async(&mut readback.bank, 1, stream)?;
                readback.transfers_end.record(stream)?;
            }
            Ok(())
        })();
        let completion = stream.synchronize();
        if let Err(error) = completion {
            withhold_unknown(work, possible_calls);
            return Err(error);
        }

        if let Err(error) = submitted {
            let mut settled = [CsaSettleReceipt::default()];
            if settle_receipt.copy_to_slice(&mut settled).is_ok()
                && settled[0].task_id == options.task_id
                && settled[0].attempt_id == options.attempt_id
                && (settled[0].ready != 0 || settled[0].status != 0)
                && settled[0].batch_id >= last_batch
                && settled[0].joint_evaluations >= work.joint_evaluations
                && settled[0].energy_only_evaluations == 0
                && settled[0].other_evaluations == 0
                && settled[0].remaining <= work.remaining
            {
                *work = settled[0].into();
                withhold_unknown(work, unsettled);
            } else {
                withhold_unknown(work, possible_calls);
            }
            return Err(error);
        }

        // All per-round receipts were staged in stream order, including any
        // sticky fault preceding a subsequent no-op preparation.
        for (round, readback) in (first..end).zip(&round_reads) {
            let settled = match readback.settled.as_slice() {
                Ok(receipt) => receipt[0],
                Err(error) => {
                    withhold_unknown(work, possible_calls);
                    return Err(error);
                }
            };
            if settled.task_id != options.task_id || settled.attempt_id != options.attempt_id {
                withhold_unknown(work, possible_calls);
                return Err(INVALID_RECEIPT);
            }
            let eligible_rows = if round == 0 { capacity } else { rows };
            let plausible_work = settled.admitted <= eligible_rows
                && settled.energy_only_evaluations == 0
                && settled.other_evaluations == 0
                && settled.joint_evaluations >= work.joint_evaluations
                && settled.remaining <= work.remaining;
            if !plausible_work {
                withhold_unknown(work, possible_calls);
                return Err(INVALID_RECEIPT);
            }
            if settled.status != 0 {
                *work = settled.into();
                *stage_status = Some(settled.status);
                return Err(CudaError::InvalidInput("resident CSA settlement failed"));
            }
            if settled.ready != 1
                || settled.indeterminate != 0
                || settled.unresolved != 0
                || settled.admitted != settled.verified
                || last_batch.checked_add(u64::from(settled.admitted != 0))
                    != Some(settled.batch_id)
                || settled.joint_evaluations.checked_add(settled.remaining)
                    != Some(config.total_cap)
                || settled.joint_evaluations - work.joint_evaluations
                    > u64::from(settled.admitted) * u64::from(config.local_cap)
            {
                withhold_unknown(work, possible_calls);
                return Err(INVALID_RECEIPT);
            }
            *work = settled.into();
            let (observed_accepted, observed_bank) =
                match (readback.accepted.as_slice(), readback.bank.as_slice()) {
                    (Ok(accepted), Ok(bank)) => (accepted[0], bank[0]),
                    (Err(error), _) | (_, Err(error)) => {
                        withhold_unknown(work, possible_calls);
                        return Err(error);
                    }
                };
            for (status, message) in [
                (
                    observed_accepted.status,
                    "resident CSA accepted-pose stage failed",
                ),
                (observed_bank.status, "resident CSA bank stage failed"),
            ] {
                if status != 0 {
                    *stage_status = Some(status);
                    return Err(CudaError::InvalidInput(message));
                }
            }
            if observed_accepted.processed != rows
                || observed_bank.processed != rows
                || observed_accepted
                    .eligible
                    .checked_add(observed_accepted.local_failures)
                    != Some(settled.admitted)
                || observed_accepted.local_failures < settled.local_failures
                || observed_accepted.truncated > observed_accepted.eligible
                || observed_bank.eligible != observed_accepted.eligible
                || observed_bank
                    .accepted
                    .checked_add(observed_bank.rejected)
                    .and_then(|n| n.checked_add(observed_bank.infeasible))
                    != Some(observed_bank.eligible)
            {
                withhold_unknown(work, possible_calls);
                return Err(INVALID_RECEIPT);
            }
            last_batch = settled.batch_id;
            let accounting = &mut result.accounting;
            if round == 0 {
                accounting.init_attempts = u64::from(settled.admitted);
            } else {
                accounting.proposals_attempted = accounting
                    .proposals_attempted
                    .checked_add(u64::from(settled.admitted))
                    .ok_or(INVALID_RECEIPT)?;
                accounting.accepted = accounting
                    .accepted
                    .checked_add(u64::from(observed_bank.accepted))
                    .ok_or(INVALID_RECEIPT)?;
                accounting.rejected = accounting
                    .rejected
                    .checked_add(u64::from(observed_bank.rejected))
                    .ok_or(INVALID_RECEIPT)?;
            }
            accounting.local_failures = accounting
                .local_failures
                .checked_add(u64::from(observed_accepted.local_failures))
                .ok_or(INVALID_RECEIPT)?;
            accounting.truncated = accounting
                .truncated
                .checked_add(u64::from(observed_accepted.truncated))
                .ok_or(INVALID_RECEIPT)?;
            accounting.infeasible = accounting
                .infeasible
                .checked_add(u64::from(observed_bank.infeasible))
                .ok_or(INVALID_RECEIPT)?;
        }

        // Timing queries follow receipt attestation so a telemetry error
        // cannot erase completed evaluation work.
        for readback in round_reads.iter().take(end - first) {
            result.timing.kernel_ms += f64::from(readback.begin.elapsed_ms(&readback.kernels_end)?);
            result.timing.dtoh_ms +=
                f64::from(readback.kernels_end.elapsed_ms(&readback.transfers_end)?);
        }
        let state_read = Instant::now();
        let mut observed_state = [CsaBankState::default()];
        state.copy_to_slice(&mut observed_state)?;
        result.timing.dtoh_ms += state_read.elapsed().as_secs_f64() * 1000.0;
        [bank_state] = observed_state;
        if bank_state.bank_len > capacity
            || bank_state.best_valid > 1
            || bank_state.best_feasible > bank_state.best_valid
            || (bank_state.bank_len != 0 && bank_state.best_valid == 0)
        {
            return Err(INVALID_RECEIPT);
        }
        if first == 0 {
            result.accounting.chains_initialized = u64::from(bank_state.bank_len);
        }
        result.rounds_completed = last_batch.saturating_sub(1);
        result.batches_executed += 1;
        first = end;
        if bank_state.bank_len == 0 {
            result.stop = ResidentCsaStop::EmptyFeasibleBank;
            break;
        }
        if work.remaining == 0 {
            result.stop = ResidentCsaStop::EvaluationBudgetExhausted;
            break;
        }
    }
    result.work = *work;
    if bank_state.best_valid == 0 {
        return Ok(result);
    }

    let mut trans = vec![FdVec3F32::default(); resident_rows];
    let mut quat = vec![FdVec4F32::default(); resident_rows];
    let mut torsion_data = vec![0.0; resident_torsions];
    let mut summary = vec![FdLocalOptSummaryF32::default(); resident_rows];
    let mut rank = vec![CsaRank::default(); resident_rows];
    let mut violation = vec![0.0; resident_rows];
    let output_read = Instant::now();
    bank_trans.copy_to_slice(&mut trans)?;
    bank_quat.copy_to_slice(&mut quat)?;
    if !torsion_data.is_empty() {
        bank_torsions.copy_to_slice(&mut torsion_data)?;
    }
    bank_summary.copy_to_slice(&mut summary)?;
    bank_rank.copy_to_slice(&mut rank)?;
    bank_violation.copy_to_slice(&mut violation)?;
    result.timing.dtoh_ms += output_read.elapsed().as_secs_f64() * 1000.0;
    let candidate = |row: usize| ResidentCsaCandidate {
        pose: LocalOptPoseF32 {
            translation: [trans[row].x, trans[row].y, trans[row].z],
            orientation: [quat[row].w, quat[row].x, quat[row].y, quat[row].z],
            torsions: torsion_data[row * torsions as usize..(row + 1) * torsions as usize].to_vec(),
        },
        summary: summary[row],
        chain_id: rank[row].chain_id,
        proposal_index: rank[row].proposal_index,
        candidate_id: rank[row].candidate_id,
        box_violation: violation[row],
    };
    result.bank = (0..bank_state.bank_len as usize).map(candidate).collect();
    result.best = Some(candidate(capacity as usize));
    result.best_feasible = bank_state.best_feasible == 1;
    Ok(result)
}

struct RoundReadback {
    settled: CudaHostPinned<CsaSettleReceipt>,
    accepted: CudaHostPinned<CsaAcceptedReceipt>,
    bank: CudaHostPinned<CsaBankUpdateReceipt>,
    begin: CudaEvent,
    kernels_end: CudaEvent,
    transfers_end: CudaEvent,
}

fn vec3([x, y, z]: [f32; 3]) -> FdVec3F32 {
    FdVec3F32 { x, y, z, _pad: 0.0 }
}

fn withhold_unknown(work: &mut ResidentCsaWork, possible_calls: u64) {
    let withheld = possible_calls.min(work.remaining);
    work.remaining -= withheld;
    work.unresolved = work.unresolved.saturating_add(withheld);
    work.indeterminate |= possible_calls != 0;
}
