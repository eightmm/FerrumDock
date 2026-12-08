//! Owner-stream, explicit-start resident LGA.

use std::mem::size_of;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use super::resident_abi::{
    CsaAcceptedBoxF64, CsaSettleReceipt, CSA_WORK_SLOT_WORDS, CSA_WORK_WORDS,
};
use super::ResidentCsaWork;
use crate::{
    CudaBuffer, CudaError, CudaEvent, CudaFunction, CudaHostPinned, FdLocalOptSummaryF32,
    FdVec3F32, FdVec4F32, FdVinaWeightsF32, GpuLocalOptWorkspace, GpuReceptorGrid,
    LocalOptLigandDesc, LocalOptOptions, LocalOptPoseF32,
};

#[derive(Debug, Clone, Copy)]
pub struct ResidentLgaOptions {
    pub task_id: u64,
    pub attempt_id: u64,
    pub seed: u64,
    /// Raw ligand identity. The device applies LGA's domain separator.
    pub ligand_identity_hash: u64,
    pub local_opt: LocalOptOptions,
    pub total_evaluations: u64,
    /// Workspace limit with the caller-owned grid already resident.
    pub max_device_bytes: u64,
    pub chunk_rounds: usize,
    pub search_min: [f64; 3],
    pub search_max: [f64; 3],
    pub feasibility_tolerance: f64,
    pub population_size: usize,
    pub generations: usize,
    pub tournament_size: usize,
    pub crossover_rate: f64,
    pub mutation_rate: f64,
    pub local_search_rate: f64,
    pub elite_count: usize,
    pub translation_sigma_angstrom: f64,
    pub rotation_sigma_rad: f64,
    pub torsion_sigma_rad: f64,
    pub archive_capacity: usize,
    pub rmsd_cutoff: f64,
    pub energy_window: Option<f64>,
}

/// Counts completed work and holds credits whose completion is unknown.
pub type ResidentLgaWork = ResidentCsaWork;

#[derive(Debug)]
pub struct ResidentLgaFailure {
    pub error: CudaError,
    pub work: ResidentLgaWork,
    pub stage_status: Option<u32>,
}

impl std::fmt::Display for ResidentLgaFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.error.fmt(f)?;
        if let Some(status) = self.stage_status {
            write!(f, " (status {status})")?;
        }
        Ok(())
    }
}

impl std::error::Error for ResidentLgaFailure {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResidentLgaStop {
    Completed,
    Cancelled,
    EvaluationBudgetExhausted,
    EmptyFeasiblePopulation,
}

#[derive(Debug, Default)]
pub struct ResidentLgaAccounting {
    pub init_attempts: u64,
    pub chains_initialized: u64,
    pub proposals_attempted: u64,
    pub proposals_scored: u64,
    pub proposals_accepted: u64,
    pub local_failures: u64,
    pub infeasible: u64,
}

#[derive(Debug, Default)]
pub struct ResidentLgaTiming {
    pub htod_ms: f64,
    pub kernel_ms: f64,
    pub dtoh_ms: f64,
}

#[derive(Debug, Clone)]
pub struct ResidentLgaCandidate {
    pub pose: LocalOptPoseF32,
    pub summary: FdLocalOptSummaryF32,
    pub chain_id: u64,
    pub proposal_index: u64,
    pub candidate_id: u64,
    pub search_objective: f64,
    pub box_violation: f64,
    pub feasible: bool,
    pub value_only: bool,
}

#[derive(Debug)]
pub struct ResidentLgaResult {
    pub accounting: ResidentLgaAccounting,
    pub timing: ResidentLgaTiming,
    pub device_bytes: u64,
    pub grid_id: u64,
    pub ptx_source: &'static str,
    pub archive: Vec<ResidentLgaCandidate>,
    pub best: Option<ResidentLgaCandidate>,
    pub work: ResidentLgaWork,
    pub generations_completed: u64,
    pub batches_executed: usize,
    pub stop: ResidentLgaStop,
    pub elapsed: Duration,
}

#[derive(Debug)]
pub struct ResidentLgaSearch {
    pub accounting: ResidentLgaAccounting,
    pub timing: ResidentLgaTiming,
    pub device_bytes: u64,
    pub ptx_source: &'static str,
    pub archive: Vec<ResidentLgaCandidate>,
    pub best: Option<ResidentLgaCandidate>,
    pub work: ResidentLgaWork,
    pub generations_completed: u64,
    pub batches_executed: usize,
    pub stop: ResidentLgaStop,
    pub elapsed: Duration,
}

/// Direct S0 candidates carry translations relative to the first input translation.
#[derive(Debug)]
pub struct ResidentS0LgaResult {
    pub translation_origin: fd_core::Vec3,
    pub search: ResidentLgaSearch,
}

const INVALID_OPTIONS: CudaError = CudaError::InvalidInput("invalid resident LGA options");
const INVALID_RECEIPT: CudaError =
    CudaError::InvalidInput("invalid resident LGA completion receipt");
const INVALID_SHAPE: CudaError = CudaError::InvalidInput("resident LGA index exceeds u32");
const BYTE_OVERFLOW: CudaError = CudaError::InvalidInput("resident LGA byte count overflow");
const MAX_CHUNK: usize = 32;
const RANK_WORDS: u32 = 5;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct LgaPrepareConfigF64 {
    pub(crate) seed: u64,
    pub(crate) ligand_identity_hash: u64,
    pub(crate) task_id: u64,
    pub(crate) attempt_id: u64,
    pub(crate) total_cap: u64,
    pub(crate) crossover_rate: f64,
    pub(crate) mutation_rate: f64,
    pub(crate) local_search_rate: f64,
    pub(crate) translation_sigma_angstrom: f64,
    pub(crate) rotation_sigma_rad: f64,
    pub(crate) torsion_sigma_rad: f64,
    pub(crate) population_size: u32,
    pub(crate) elite_count: u32,
    pub(crate) tournament_size: u32,
    pub(crate) local_cap: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct LgaPreparePopulation {
    pub(crate) population_len: u32,
    pub(crate) status: u32,
    pub(crate) generation: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct LgaPrepareReceipt {
    pub(crate) status: u32,
    pub(crate) planned: u32,
    pub(crate) admitted: u32,
    pub(crate) failed_row: u32,
    pub(crate) batch_id: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct LgaValueReceiptF32 {
    pub(crate) inter_energy: f32,
    pub(crate) intra_energy: f32,
    pub(crate) box_penalty: f32,
    pub(crate) total_energy: f32,
    pub(crate) evaluations: u32,
    pub(crate) status: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct LgaCandidateRef {
    pub(crate) candidate_id: u64,
    pub(crate) generation: u64,
    pub(crate) objective: f64,
    pub(crate) payload: u32,
    pub(crate) chain_id: u32,
    pub(crate) feasible: u32,
    pub(crate) reserved: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct LgaUpdateConfig {
    pub(crate) archive_capacity: u32,
    pub(crate) payload_capacity: u32,
    pub(crate) heavy_atom_count: u32,
    pub(crate) torsion_count: u32,
    pub(crate) energy_window_enabled: u32,
    pub(crate) reserved: u32,
    pub(crate) rmsd_cutoff: f64,
    pub(crate) energy_window: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct LgaAcceptedDetails {
    pub(crate) summary: FdLocalOptSummaryF32,
    pub(crate) box_violation: f64,
    pub(crate) kind: u32,
    pub(crate) reserved: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct LgaUpdateChild {
    pub(crate) objective: f64,
    pub(crate) payload_row: u32,
    pub(crate) chain_id: u32,
    pub(crate) kind: u32,
    pub(crate) eligible: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct LgaUpdateAttestation {
    pub(crate) task_id: u64,
    pub(crate) attempt_id: u64,
    pub(crate) batch_id: u64,
    pub(crate) generation: u64,
    pub(crate) admitted: u32,
    pub(crate) status: u32,
    pub(crate) ready: u32,
    pub(crate) reserved: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct LgaUpdateReceipt {
    pub(crate) task_id: u64,
    pub(crate) attempt_id: u64,
    pub(crate) batch_id: u64,
    pub(crate) generation: u64,
    pub(crate) next_candidate_id: u64,
    pub(crate) best: LgaCandidateRef,
    pub(crate) population_len: u32,
    pub(crate) archive_len: u32,
    pub(crate) admitted: u32,
    pub(crate) scored: u32,
    pub(crate) feasible: u32,
    pub(crate) status: u32,
    pub(crate) ready: u32,
    pub(crate) reserved: u32,
}

const _: () = {
    use std::mem::{align_of, offset_of};
    assert!(size_of::<LgaPrepareConfigF64>() == 104);
    assert!(offset_of!(LgaPrepareConfigF64, population_size) == 88);
    assert!(size_of::<LgaPreparePopulation>() == 16);
    assert!(size_of::<LgaPrepareReceipt>() == 24);
    assert!(offset_of!(LgaPrepareReceipt, batch_id) == 16);
    assert!(size_of::<LgaValueReceiptF32>() == 24);
    assert!(offset_of!(LgaValueReceiptF32, status) == 20);
    assert!(size_of::<LgaCandidateRef>() == 40 && align_of::<LgaCandidateRef>() == 8);
    assert!(offset_of!(LgaCandidateRef, payload) == 24);
    assert!(size_of::<LgaUpdateConfig>() == 40);
    assert!(offset_of!(LgaUpdateConfig, rmsd_cutoff) == 24);
    assert!(size_of::<LgaAcceptedDetails>() == 56);
    assert!(offset_of!(LgaAcceptedDetails, box_violation) == 40);
    assert!(size_of::<LgaUpdateChild>() == 24);
    assert!(size_of::<LgaUpdateAttestation>() == 48);
    assert!(offset_of!(LgaUpdateAttestation, status) == 36);
    assert!(size_of::<LgaUpdateReceipt>() == 112);
    assert!(offset_of!(LgaUpdateReceipt, status) == 100);
};

#[derive(Clone, Copy, Debug)]
pub(crate) struct LgaStagePlan {
    pub(crate) rows: u32,
    pub(crate) resident_rows: u32,
    pub(crate) archive_capacity: u32,
    pub(crate) atoms: u32,
    pub(crate) torsions: u32,
    pub(crate) moving_atoms: u32,
    pub(crate) pairs: u32,
    pub(crate) heavy_atoms: u32,
    pub(crate) scratch_words: u64,
    pub(crate) task_id: u64,
    pub(crate) attempt_id: u64,
    pub(crate) generation: u64,
}

/// Each driver launch validates and leases only the arguments it consumes.
pub(crate) struct LgaStageBuffers<'a> {
    pub(crate) local: super::resident_abi::ProtocolBuffers<'a>,
    pub(crate) config: &'a CudaBuffer<LgaPrepareConfigF64>,
    pub(crate) update_config: &'a CudaBuffer<LgaUpdateConfig>,
    pub(crate) state: &'a CudaBuffer<LgaPreparePopulation>,
    pub(crate) resident_ranks: &'a CudaBuffer<u64>,
    pub(crate) resident_trans: &'a CudaBuffer<FdVec3F32>,
    pub(crate) resident_quat: &'a CudaBuffer<FdVec4F32>,
    pub(crate) resident_torsions: &'a CudaBuffer<f32>,
    pub(crate) resident_heavy: &'a CudaBuffer<FdVec3F32>,
    pub(crate) resident_details: &'a CudaBuffer<LgaAcceptedDetails>,
    pub(crate) work_storage: &'a CudaBuffer<u64>,
    pub(crate) slots_storage: &'a CudaBuffer<u64>,
    pub(crate) kinds: &'a CudaBuffer<u8>,
    pub(crate) sorted_parents: &'a CudaBuffer<u64>,
    pub(crate) snapshot_roots: &'a CudaBuffer<u64>,
    pub(crate) snapshot_torsions: &'a CudaBuffer<f64>,
    pub(crate) trial_torsions: &'a CudaBuffer<f64>,
    pub(crate) combined_caps: &'a CudaBuffer<u32>,
    pub(crate) local_caps: &'a CudaBuffer<u32>,
    pub(crate) chain_ids: &'a CudaBuffer<u32>,
    pub(crate) prepared: &'a CudaBuffer<LgaPrepareReceipt>,
    pub(crate) settled: &'a CudaBuffer<CsaSettleReceipt>,
    pub(crate) value_receipts: &'a CudaBuffer<LgaValueReceiptF32>,
    pub(crate) geometry_ready: &'a CudaBuffer<u32>,
    pub(crate) heavy_indices: &'a CudaBuffer<u32>,
    pub(crate) pivot: &'a CudaBuffer<FdVec3F32>,
    pub(crate) bounds: &'a CudaBuffer<CsaAcceptedBoxF64>,
    pub(crate) round_heavy: &'a CudaBuffer<FdVec3F32>,
    pub(crate) round_details: &'a CudaBuffer<LgaAcceptedDetails>,
    pub(crate) ranked: &'a CudaBuffer<LgaUpdateChild>,
    pub(crate) replayed: &'a CudaBuffer<LgaUpdateAttestation>,
    pub(crate) archive: &'a CudaBuffer<LgaCandidateRef>,
    pub(crate) update_scratch: &'a CudaBuffer<u64>,
    pub(crate) updated: &'a CudaBuffer<LgaUpdateReceipt>,
}

fn validate(
    options: &ResidentLgaOptions,
    atoms: usize,
    torsions: usize,
    starts: &[LocalOptPoseF32],
    heavy_indices: &[u32],
) -> Result<LgaPrepareConfigF64, CudaError> {
    let rates = [
        options.crossover_rate,
        options.mutation_rate,
        options.local_search_rate,
    ];
    let scales = [
        options.translation_sigma_angstrom,
        options.rotation_sigma_rad,
        options.torsion_sigma_rad,
        options.feasibility_tolerance,
        options.rmsd_cutoff,
    ];
    if options.population_size == 0
        || options.population_size != starts.len()
        || options.generations == 0
        || options.generations.checked_add(1).is_none()
        || options.chunk_rounds == 0
        || options.archive_capacity == 0
        || options.elite_count >= options.population_size
        || !(1..=options.population_size).contains(&options.tournament_size)
        || rates.into_iter().any(|v| !(0.0..=1.0).contains(&v))
        || scales.into_iter().any(|v| !v.is_finite() || v < 0.0)
        || options
            .energy_window
            .is_some_and(|v| !v.is_finite() || v < 0.0)
        || options
            .search_min
            .into_iter()
            .zip(options.search_max)
            .any(|(lo, hi)| !lo.is_finite() || !hi.is_finite() || lo > hi)
        || heavy_indices.is_empty()
    {
        return Err(INVALID_OPTIONS);
    }
    options.local_opt.validate()?;
    crate::local_opt::validate_poses(starts, torsions, atoms)?;
    let mut sorted = heavy_indices.to_vec();
    sorted.sort_unstable();
    if sorted.last().is_some_and(|&index| index as usize >= atoms)
        || sorted.windows(2).any(|pair| pair[0] == pair[1])
    {
        return Err(CudaError::InvalidInput(
            "invalid resident LGA heavy-atom order",
        ));
    }
    Ok(LgaPrepareConfigF64 {
        seed: options.seed,
        ligand_identity_hash: options.ligand_identity_hash,
        task_id: options.task_id,
        attempt_id: options.attempt_id,
        total_cap: options.total_evaluations,
        crossover_rate: options.crossover_rate,
        mutation_rate: options.mutation_rate,
        local_search_rate: options.local_search_rate,
        translation_sigma_angstrom: options.translation_sigma_angstrom,
        rotation_sigma_rad: options.rotation_sigma_rad,
        torsion_sigma_rad: options.torsion_sigma_rad,
        population_size: index_count(options.population_size)?,
        elite_count: index_count(options.elite_count)?,
        tournament_size: index_count(options.tournament_size)?,
        local_cap: options.local_opt.max_evaluations,
    })
}

fn index_count(count: usize) -> Result<u32, CudaError> {
    u32::try_from(count).map_err(|_| INVALID_SHAPE)
}

impl LgaStagePlan {
    fn new(
        options: &ResidentLgaOptions,
        ligand: &LocalOptLigandDesc,
        heavy_atoms: usize,
        max_launch_rows: u32,
    ) -> Result<Self, CudaError> {
        let atoms = index_count(ligand.atoms.len())?;
        let heavy_atoms = index_count(heavy_atoms)?;
        let torsions = index_count(ligand.joints.len())?;
        let pairs = index_count(ligand.intra_pairs.len())?;
        let moving_atoms = ligand.joints.iter().try_fold(0u32, |count, joint| {
            count
                .checked_add(index_count(joint.moving_atoms.len())?)
                .ok_or(INVALID_SHAPE)
        })?;
        Self::for_shape(
            options,
            atoms,
            torsions,
            moving_atoms,
            pairs,
            heavy_atoms,
            max_launch_rows,
        )
    }

    fn for_shape(
        options: &ResidentLgaOptions,
        atoms: u32,
        torsions: u32,
        moving_atoms: u32,
        pairs: u32,
        heavy_atoms: u32,
        max_launch_rows: u32,
    ) -> Result<Self, CudaError> {
        let rows = index_count(options.population_size)?;
        let archive_capacity = index_count(options.archive_capacity)?;
        if rows > max_launch_rows {
            return Err(CudaError::LaunchLimit(
                "resident LGA round exceeds CUDA launch row limit",
            ));
        }
        let resident_rows = rows
            .checked_mul(2)
            .and_then(|n| n.checked_add(archive_capacity))
            .and_then(|n| n.checked_add(1))
            .ok_or(INVALID_SHAPE)?;
        for (count, stride) in [
            (rows, atoms),
            (rows, heavy_atoms),
            (resident_rows, torsions),
            (resident_rows, heavy_atoms),
            (rows, CSA_WORK_SLOT_WORDS),
            (rows, RANK_WORDS),
            (rows, 7),
        ] {
            count.checked_mul(stride).ok_or(INVALID_SHAPE)?;
        }
        torsions.checked_add(6).ok_or(INVALID_SHAPE)?;
        let scratch_words = (2 * u64::from(rows) + 2 * u64::from(archive_capacity) + 1)
            * u64::from(RANK_WORDS)
            + u64::from(resident_rows).div_ceil(8);
        let scratch_bytes = scratch_words
            .checked_mul(size_of::<u64>() as u64)
            .ok_or(BYTE_OVERFLOW)?;
        if scratch_bytes > isize::MAX as u64 {
            return Err(BYTE_OVERFLOW);
        }
        Ok(Self {
            rows,
            resident_rows,
            archive_capacity,
            atoms,
            torsions,
            moving_atoms,
            pairs,
            heavy_atoms,
            scratch_words,
            task_id: options.task_id,
            attempt_id: options.attempt_id,
            generation: 0,
        })
    }
}

fn device_bytes(plan: LgaStagePlan) -> Result<u64, CudaError> {
    let solver = GpuLocalOptWorkspace::estimate_workspace_device_bytes(
        plan.rows as usize,
        plan.atoms as usize,
        plan.torsions as usize,
        plan.moving_atoms as usize,
        plan.pairs as usize,
    )
    .ok_or(BYTE_OVERFLOW)?;
    bytes_with_solver(plan, solver)
}

fn bytes_with_solver(plan: LgaStagePlan, solver: u64) -> Result<u64, CudaError> {
    let rows = u64::from(plan.rows);
    let resident = u64::from(plan.resident_rows);
    let heavy = u64::from(plan.heavy_atoms);
    let torsions = u64::from(plan.torsions);
    let buffers = [
        (
            rows,
            CSA_WORK_SLOT_WORDS as usize * size_of::<u64>()
                + size_of::<u8>()
                + 2 * RANK_WORDS as usize * size_of::<u64>()
                + 7 * size_of::<u64>()
                + 4 * size_of::<u32>()
                + size_of::<LgaValueReceiptF32>()
                + size_of::<LgaAcceptedDetails>()
                + size_of::<LgaUpdateChild>(),
        ),
        ((rows * torsions).max(1), size_of::<f64>()),
        (torsions.max(1), size_of::<f64>()),
        (heavy, size_of::<u32>()),
        (rows * heavy, size_of::<FdVec3F32>()),
        (resident * heavy, size_of::<FdVec3F32>()),
        (
            resident,
            size_of::<FdVec3F32>() + size_of::<FdVec4F32>() + size_of::<LgaAcceptedDetails>(),
        ),
        ((resident * torsions).max(1), size_of::<f32>()),
        (plan.scratch_words, size_of::<u64>()),
        (
            u64::from(plan.archive_capacity),
            size_of::<LgaCandidateRef>(),
        ),
        (
            1,
            CSA_WORK_WORDS as usize * size_of::<u64>()
                + size_of::<LgaPrepareConfigF64>()
                + size_of::<LgaUpdateConfig>()
                + size_of::<LgaPreparePopulation>()
                + size_of::<LgaPrepareReceipt>()
                + size_of::<CsaSettleReceipt>()
                + size_of::<LgaUpdateAttestation>()
                + size_of::<LgaUpdateReceipt>()
                + size_of::<FdVec3F32>()
                + size_of::<CsaAcceptedBoxF64>(),
        ),
    ];
    buffers
        .into_iter()
        .try_fold(solver, |total, (count, stride)| {
            count
                .checked_mul(stride as u64)
                .and_then(|bytes| total.checked_add(bytes))
                .ok_or(BYTE_OVERFLOW)
        })
}

/// Returns the checked device workspace allocation size, excluding the
/// existing grid, before the caller constructs an explicit start cohort.
pub fn estimate_resident_lga_device_bytes(
    ligand: &LocalOptLigandDesc,
    options: &ResidentLgaOptions,
    heavy_atom_count: usize,
) -> Result<u64, CudaError> {
    if options.population_size == 0
        || options.archive_capacity == 0
        || heavy_atom_count == 0
        || heavy_atom_count > ligand.atoms.len()
    {
        return Err(INVALID_OPTIONS);
    }
    device_bytes(LgaStagePlan::new(
        options,
        ligand,
        heavy_atom_count,
        u32::MAX,
    )?)
}

/// Run explicit-start OPT-00 LGA on the grid owner's stream. Generations
/// share resident pose, population and archive storage. Cancellation is
/// checked at synchronized chunk boundaries and retains attested work.
pub fn run_resident_lga(
    grid: &GpuReceptorGrid,
    ligand: &LocalOptLigandDesc,
    weights: FdVinaWeightsF32,
    starts: &[LocalOptPoseF32],
    heavy_indices: &[u32],
    options: &ResidentLgaOptions,
    cancel: Option<&AtomicBool>,
) -> Result<ResidentLgaResult, ResidentLgaFailure> {
    let begin = Instant::now();
    let mut work = ResidentLgaWork {
        remaining: options.total_evaluations,
        ..ResidentLgaWork::default()
    };
    let mut stage_status = None;
    run(
        LgaObjective::Grid {
            grid,
            ligand,
            weights,
        },
        starts,
        heavy_indices,
        options,
        cancel,
        &mut work,
        &mut stage_status,
    )
    .map(|mut result| {
        result.elapsed = begin.elapsed();
        ResidentLgaResult {
            grid_id: grid.grid_id(),
            accounting: result.accounting,
            timing: result.timing,
            device_bytes: result.device_bytes,
            ptx_source: result.ptx_source,
            archive: result.archive,
            best: result.best,
            work: result.work,
            generations_completed: result.generations_completed,
            batches_executed: result.batches_executed,
            stop: result.stop,
            elapsed: result.elapsed,
        }
    })
    .map_err(|error| ResidentLgaFailure {
        error,
        work,
        stage_status,
    })
}

/// Run native explicit-start LGA with direct S0 value-only or capped OPT-00
/// evaluations. Add `translation_origin` to archive/best pose translations.
pub fn run_resident_s0_lga(
    session: &crate::CudaSession,
    batch: &crate::ferrum::S0Opt00BatchRequest<'_>,
    options: &ResidentLgaOptions,
    cancel: Option<&AtomicBool>,
) -> Result<ResidentS0LgaResult, ResidentLgaFailure> {
    let begin = Instant::now();
    let mut work = ResidentLgaWork {
        remaining: options.total_evaluations,
        ..Default::default()
    };
    let mut stage_status = None;
    let result = (|| {
        let frame = crate::ferrum::PopulationFrame::new(batch, options.local_opt)?;
        let mut local = *options;
        frame.translate_bounds(&mut local.search_min, &mut local.search_max);
        let mut search = run(
            LgaObjective::Direct {
                session,
                packed: &frame.packed,
            },
            &frame.starts,
            &frame.packed.heavy,
            &local,
            cancel,
            &mut work,
            &mut stage_status,
        )?;
        search.elapsed = begin.elapsed();
        Ok(ResidentS0LgaResult {
            translation_origin: frame.translation_origin,
            search,
        })
    })();
    result.map_err(|error| ResidentLgaFailure {
        error,
        work,
        stage_status,
    })
}

#[derive(Clone, Copy)]
enum LgaObjective<'a> {
    Grid {
        grid: &'a GpuReceptorGrid,
        ligand: &'a LocalOptLigandDesc,
        weights: FdVinaWeightsF32,
    },
    Direct {
        session: &'a crate::CudaSession,
        packed: &'a crate::ferrum::PackedOpt,
    },
}

#[allow(clippy::too_many_arguments)]
fn run(
    objective: LgaObjective<'_>,
    starts: &[LocalOptPoseF32],
    heavy_indices: &[u32],
    options: &ResidentLgaOptions,
    cancel: Option<&AtomicBool>,
    work: &mut ResidentLgaWork,
    stage_status: &mut Option<u32>,
) -> Result<ResidentLgaSearch, CudaError> {
    let (atoms, torsions, context, limits, pivot_ref) = match objective {
        LgaObjective::Grid { grid, ligand, .. } => {
            ligand.validate()?;
            (
                ligand.atoms.len(),
                ligand.joints.len(),
                grid.context(),
                grid.info().launch_limits,
                ligand.pivot_ref,
            )
        }
        LgaObjective::Direct { session, packed } => (
            packed.atoms.len(),
            packed.joints.len(),
            &session.context,
            session.device_info().launch_limits,
            [
                packed.config.pivot_x,
                packed.config.pivot_y,
                packed.config.pivot_z,
            ],
        ),
    };
    let config = validate(options, atoms, torsions, starts, heavy_indices)?;
    let cancelled = || cancel.is_some_and(|flag| flag.load(Ordering::Relaxed));
    let mut result = ResidentLgaSearch {
        accounting: ResidentLgaAccounting::default(),
        timing: ResidentLgaTiming::default(),
        device_bytes: 0,
        ptx_source: crate::RUST_PTX_SOURCE,
        archive: Vec::new(),
        best: None,
        work: *work,
        generations_completed: 0,
        batches_executed: 0,
        stop: ResidentLgaStop::Completed,
        elapsed: Duration::ZERO,
    };
    if cancelled() {
        result.stop = ResidentLgaStop::Cancelled;
        return Ok(result);
    }
    if options.total_evaluations == 0 {
        result.stop = ResidentLgaStop::EvaluationBudgetExhausted;
        return Ok(result);
    }

    if limits.max_threads_per_block.min(limits.max_block_x) < 128 || limits.max_grid_y == 0 {
        return Err(CudaError::LaunchLimit(
            "resident LGA requires 128-thread OPT-00 blocks",
        ));
    }
    let (plan, bytes) = match objective {
        LgaObjective::Grid { ligand, .. } => {
            let plan = LgaStagePlan::new(
                options,
                ligand,
                heavy_indices.len(),
                limits.max_grid_x.saturating_mul(128),
            )?;
            (plan, device_bytes(plan)?)
        }
        LgaObjective::Direct { packed, .. } => {
            let plan = LgaStagePlan::for_shape(
                options,
                index_count(atoms)?,
                index_count(torsions)?,
                index_count(packed.moving.len())?,
                0,
                index_count(heavy_indices.len())?,
                limits.max_grid_x.saturating_mul(32),
            )?;
            let solver = crate::driver::S0PopulationWorkspace::bytes(packed, plan.rows as usize)?;
            (plan, bytes_with_solver(plan, solver)?)
        }
    };
    result.device_bytes = bytes;
    if bytes > options.max_device_bytes || bytes > context.memory_info()?.free_bytes {
        return Err(CudaError::InvalidInput(
            "resident LGA workspace exceeds device byte limit",
        ));
    }
    let prepare = context.function(CudaFunction::LGA_PREPARE_ENTRY)?;
    let materialize = context.function(CudaFunction::LGA_MATERIALIZE_ENTRY)?;

    let settle = context.function(CudaFunction::LGA_SETTLE_ENTRY)?;
    let replay = context.function(CudaFunction::LGA_REPLAY_ENTRY)?;
    let update = context.function(CudaFunction::LGA_UPDATE_ENTRY)?;

    let rows = plan.rows as usize;
    let resident = plan.resident_rows as usize;
    let torsions = plan.torsions as usize;
    let heavy = plan.heavy_atoms as usize;
    let grid_solver;
    let direct_solver;
    let grid_solve;
    let value_entry;
    let grid_value;
    let direct_value;
    let grid_local;
    let direct_local;
    type ValueLaunch<'a> = dyn Fn(&LgaStageBuffers<'_>, LgaStagePlan) -> Result<(), CudaError> + 'a;
    type LocalLaunch<'a> = dyn Fn(&CudaBuffer<u32>) -> Result<(), CudaError> + 'a;
    let (cuda, value_launch, local_launch): (
        super::resident_abi::ProtocolBuffers<'_>,
        &ValueLaunch<'_>,
        &LocalLaunch<'_>,
    ) = match objective {
        LgaObjective::Grid {
            grid,
            ligand,
            weights,
        } => {
            grid_solver = GpuLocalOptWorkspace::new(grid, ligand, weights, rows)?;
            let local = grid_solver.prepare_population(grid, options.local_opt, starts)?;
            grid_solve = context.function(CudaFunction::POPULATION_SOLVE_ENTRY)?;
            value_entry = context.function(CudaFunction::LGA_VALUE_ENTRY)?;
            grid_value = |b: &LgaStageBuffers<'_>, p| {
                value_entry.launch_lga_value(&local.stream, b, grid, local, p)
            };
            grid_local = |caps: &CudaBuffer<u32>| {
                grid_solver.enqueue_population_solve(&grid_solve, grid, plan.rows, caps)
            };
            (local.into(), &grid_value, &grid_local)
        }
        LgaObjective::Direct { packed, .. } => {
            direct_solver = crate::driver::S0PopulationWorkspace::new(context, packed, rows)?;
            value_entry = context.function("fd_ferrum_s0_population_lga_value_f32")?;
            direct_value = |b: &LgaStageBuffers<'_>, _p| {
                direct_solver.score_values(
                    &value_entry,
                    b.kinds,
                    b.combined_caps,
                    b.geometry_ready,
                    b.value_receipts,
                )
            };
            direct_local = |caps: &CudaBuffer<u32>| direct_solver.solve(caps);
            ((&direct_solver).into(), &direct_value, &direct_local)
        }
    };
    let stream = cuda.stream;
    let config_buffer = CudaBuffer::from_slice(context, &[config])?;
    let update_config = CudaBuffer::from_slice(
        context,
        &[LgaUpdateConfig {
            archive_capacity: plan.archive_capacity,
            payload_capacity: plan.resident_rows,
            heavy_atom_count: plan.heavy_atoms,
            torsion_count: plan.torsions,
            energy_window_enabled: u32::from(options.energy_window.is_some()),
            reserved: 0,
            rmsd_cutoff: options.rmsd_cutoff,
            energy_window: options.energy_window.unwrap_or_default(),
        }],
    )?;
    let state = CudaBuffer::from_slice(context, &[LgaPreparePopulation::default()])?;
    let resident_ranks = CudaBuffer::alloc(context.clone(), rows * RANK_WORDS as usize)?;
    let resident_trans = CudaBuffer::alloc(context.clone(), resident)?;
    let resident_quat = CudaBuffer::alloc(context.clone(), resident)?;
    let resident_torsions = CudaBuffer::alloc(context.clone(), (resident * torsions).max(1))?;
    let resident_heavy = CudaBuffer::alloc(context.clone(), resident * heavy)?;
    let resident_details = CudaBuffer::alloc(context.clone(), resident)?;
    let work_storage = CudaBuffer::alloc(context.clone(), CSA_WORK_WORDS as usize)?;
    let slots_storage = CudaBuffer::alloc(context.clone(), rows * CSA_WORK_SLOT_WORDS as usize)?;
    let kinds = CudaBuffer::from_slice(context, &vec![0u8; rows])?;
    let sorted_parents = CudaBuffer::alloc(context.clone(), rows * RANK_WORDS as usize)?;
    let snapshot_roots = CudaBuffer::alloc(context.clone(), rows * 7)?;
    let snapshot_torsions = CudaBuffer::alloc(context.clone(), (rows * torsions).max(1))?;
    let trial_torsions = CudaBuffer::alloc(context.clone(), torsions.max(1))?;
    let combined_caps = CudaBuffer::alloc(context.clone(), rows)?;
    let local_caps = CudaBuffer::alloc(context.clone(), rows)?;
    let chain_ids = CudaBuffer::alloc(context.clone(), rows)?;
    let prepared = CudaBuffer::from_slice(context, &[LgaPrepareReceipt::default()])?;
    let settled = CudaBuffer::from_slice(context, &[CsaSettleReceipt::default()])?;
    let value_receipts = CudaBuffer::alloc(context.clone(), rows)?;
    let geometry_ready = CudaBuffer::alloc(context.clone(), rows)?;
    let heavy_indices = CudaBuffer::from_slice(context, heavy_indices)?;
    let pivot = CudaBuffer::from_slice(context, &[vec3(pivot_ref)])?;
    let bounds = CudaBuffer::from_slice(
        context,
        &[CsaAcceptedBoxF64 {
            min: options.search_min,
            max: options.search_max,
            tolerance: options.feasibility_tolerance,
        }],
    )?;
    let round_heavy = CudaBuffer::alloc(context.clone(), rows * heavy)?;
    let round_details = CudaBuffer::alloc(context.clone(), rows)?;
    let ranked = CudaBuffer::alloc(context.clone(), rows)?;
    let replayed = CudaBuffer::from_slice(context, &[LgaUpdateAttestation::default()])?;
    let archive = CudaBuffer::alloc(context.clone(), plan.archive_capacity as usize)?;
    let update_scratch = CudaBuffer::alloc(context.clone(), plan.scratch_words as usize)?;
    let updated = CudaBuffer::from_slice(context, &[LgaUpdateReceipt::default()])?;
    let buffers = LgaStageBuffers {
        local: cuda,
        config: &config_buffer,
        update_config: &update_config,
        state: &state,
        resident_ranks: &resident_ranks,
        resident_trans: &resident_trans,
        resident_quat: &resident_quat,
        resident_torsions: &resident_torsions,
        resident_heavy: &resident_heavy,
        resident_details: &resident_details,
        work_storage: &work_storage,
        slots_storage: &slots_storage,
        kinds: &kinds,
        sorted_parents: &sorted_parents,
        snapshot_roots: &snapshot_roots,
        snapshot_torsions: &snapshot_torsions,
        trial_torsions: &trial_torsions,
        combined_caps: &combined_caps,
        local_caps: &local_caps,
        chain_ids: &chain_ids,
        prepared: &prepared,
        settled: &settled,
        value_receipts: &value_receipts,
        geometry_ready: &geometry_ready,
        heavy_indices: &heavy_indices,
        pivot: &pivot,
        bounds: &bounds,
        round_heavy: &round_heavy,
        round_details: &round_details,
        ranked: &ranked,
        replayed: &replayed,
        archive: &archive,
        update_scratch: &update_scratch,
        updated: &updated,
    };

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

    let chunk = options.chunk_rounds.min(MAX_CHUNK).min(options.generations);
    let mut reads = (0..chunk)
        .map(|_| {
            Ok(RoundReadback {
                prepared: CudaHostPinned::alloc_zeroed(context.clone(), 1)?,
                settled: CudaHostPinned::alloc_zeroed(context.clone(), 1)?,
                replayed: CudaHostPinned::alloc_zeroed(context.clone(), 1)?,
                updated: CudaHostPinned::alloc_zeroed(context.clone(), 1)?,
                begin: CudaEvent::create(context.clone())?,
                kernels_end: CudaEvent::create(context.clone())?,
                transfers_end: CudaEvent::create(context.clone())?,
            })
        })
        .collect::<Result<Vec<_>, CudaError>>()?;

    let total = options.generations + 1;
    let round_bound = u64::from(plan.rows) * u64::from(config.local_cap);
    let mut first = 0usize;
    let mut publication = LgaUpdateReceipt::default();
    while first < total {
        if cancelled() {
            result.stop = ResidentLgaStop::Cancelled;
            break;
        }
        let count = if first == 0 {
            1
        } else {
            chunk.min(total - first)
        };
        let mut possible_calls = 0u64;
        let mut unsettled = 0u64;
        let submitted = (|| {
            for (generation, read) in (first..first + count).zip(&mut reads) {
                let round = LgaStagePlan {
                    generation: generation as u64,
                    ..plan
                };
                read.begin.record(stream)?;
                prepare.launch_lga_prepare(stream, &buffers, round)?;
                materialize.launch_lga_materialize(stream, &buffers, round)?;
                let value_launch = value_launch(&buffers, round);
                // Once either objective launch can have executed, the whole
                // admitted cohort is reserved until a verified receipt.
                if value_launch.is_ok()
                    || matches!(value_launch, Err(CudaError::DriverCallFailed { .. }))
                {
                    possible_calls = possible_calls.saturating_add(round_bound);
                    unsettled = round_bound;
                }
                value_launch?;
                local_launch(buffers.local_caps)?;
                settle.launch_lga_settle(stream, &buffers, round)?;
                unsettled = 0;
                replay.launch_lga_replay(stream, &buffers, round)?;
                update.launch_lga_update(stream, &buffers, round)?;
                read.kernels_end.record(stream)?;
                prepared.copy_to_pinned_async(&mut read.prepared, 1, stream)?;
                settled.copy_to_pinned_async(&mut read.settled, 1, stream)?;
                replayed.copy_to_pinned_async(&mut read.replayed, 1, stream)?;
                updated.copy_to_pinned_async(&mut read.updated, 1, stream)?;
                read.transfers_end.record(stream)?;
            }
            Ok(())
        })();
        if let Err(error) = stream.synchronize() {
            withhold_unknown(work, possible_calls);
            return Err(error);
        }
        if let Err(error) = submitted {
            let mut last = [CsaSettleReceipt::default()];
            if settled.copy_to_slice(&mut last).is_ok()
                && plausible_work(last[0], *work, plan, publication.batch_id)
                && last[0].batch_id.saturating_sub(publication.batch_id) <= count as u64
                && (last[0].ready == 1 || last[0].status != 0)
            {
                retain_receipt(work, last[0]);
                withhold_unknown(work, unsettled);
            } else {
                withhold_unknown(work, possible_calls);
            }
            return Err(error);
        }

        let mut unread_bound = possible_calls;
        for (generation, read) in (first..first + count).zip(&reads) {
            let round = LgaStagePlan {
                generation: generation as u64,
                ..plan
            };
            let (prepared, settled) = match (read.prepared.as_slice(), read.settled.as_slice()) {
                (Ok(prepared), Ok(settled)) => (prepared[0], settled[0]),
                (Err(error), _) | (_, Err(error)) => {
                    withhold_unknown(work, unread_bound);
                    return Err(error);
                }
            };
            if !plausible_work(settled, *work, round, publication.batch_id)
                || prepared.planned > round.rows
                || prepared.admitted > prepared.planned
                || prepared.admitted != settled.admitted
            {
                withhold_unknown(work, unread_bound);
                return Err(INVALID_RECEIPT);
            }
            if settled.status != 0 {
                retain_receipt(work, settled);
                *stage_status = Some(if prepared.status == 0 {
                    settled.status
                } else {
                    prepared.status
                });
                // A failed generation makes later stages sticky no-ops.
                return Err(CudaError::InvalidInput(
                    "resident LGA preparation or settlement failed",
                ));
            }
            if !exact_round(prepared, settled, *work, &publication, config) {
                withhold_unknown(work, unread_bound);
                return Err(INVALID_RECEIPT);
            }
            *work = settled.into();
            unread_bound = unread_bound.saturating_sub(round_bound);

            let (replayed, next) = match (read.replayed.as_slice(), read.updated.as_slice()) {
                (Ok(replayed), Ok(updated)) => (replayed[0], updated[0]),
                (Err(error), _) | (_, Err(error)) => {
                    withhold_unknown(work, unread_bound);
                    return Err(error);
                }
            };
            for (status, message) in [
                (replayed.status, "resident LGA accepted-pose stage failed"),
                (next.status, "resident LGA population update failed"),
            ] {
                if status != 0 {
                    *stage_status = Some(status);
                    return Err(CudaError::InvalidInput(message));
                }
            }
            if !exact_publication(replayed, next, settled, round, publication) {
                withhold_unknown(work, unread_bound);
                return Err(INVALID_RECEIPT);
            }
            publication = next;
            if settled.admitted != 0 {
                let accounting = &mut result.accounting;
                if generation == 0 {
                    accounting.init_attempts = u64::from(settled.admitted);
                    accounting.chains_initialized = u64::from(next.population_len);
                } else {
                    add_count(&mut accounting.proposals_attempted, next.admitted)?;
                    add_count(&mut accounting.proposals_scored, next.scored)?;
                    add_count(&mut accounting.proposals_accepted, next.feasible)?;
                    result.generations_completed = generation as u64;
                }
                add_count(&mut accounting.local_failures, settled.local_failures)?;
                add_count(&mut accounting.infeasible, next.scored - next.feasible)?;
            }
        }

        // Attest scientific work before timing calls, which can also fail.
        for read in reads.iter().take(count) {
            result.timing.kernel_ms += f64::from(read.begin.elapsed_ms(&read.kernels_end)?);
            result.timing.dtoh_ms += f64::from(read.kernels_end.elapsed_ms(&read.transfers_end)?);
        }
        result.batches_executed += 1;
        first += count;
        if publication.population_len == 0 {
            result.stop = ResidentLgaStop::EmptyFeasiblePopulation;
            break;
        }
        if work.remaining == 0 {
            result.stop = ResidentLgaStop::EvaluationBudgetExhausted;
            break;
        }
    }

    result.work = *work;
    let output_begin = Instant::now();
    if publication.best.candidate_id != 0 {
        let mut ranked = vec![LgaCandidateRef::default(); publication.archive_len as usize];
        if !ranked.is_empty() {
            archive.copy_to_slice(&mut ranked)?;
        }
        let mut seen_ids = std::collections::BTreeSet::new();
        let mut seen_payloads = std::collections::BTreeSet::new();
        for rank in ranked {
            if rank.feasible != 1
                || !seen_ids.insert(rank.candidate_id)
                || !seen_payloads.insert(rank.payload)
                || ((rank.candidate_id == publication.best.candidate_id
                    || rank.payload == publication.best.payload)
                    && rank != publication.best)
            {
                return Err(INVALID_RECEIPT);
            }
            result
                .archive
                .push(read_candidate(&buffers, plan, publication, rank, options)?);
        }
        result.best = Some(read_candidate(
            &buffers,
            plan,
            publication,
            publication.best,
            options,
        )?);
    }
    result.timing.dtoh_ms += output_begin.elapsed().as_secs_f64() * 1000.0;
    Ok(result)
}

struct RoundReadback {
    prepared: CudaHostPinned<LgaPrepareReceipt>,
    settled: CudaHostPinned<CsaSettleReceipt>,
    replayed: CudaHostPinned<LgaUpdateAttestation>,
    updated: CudaHostPinned<LgaUpdateReceipt>,
    begin: CudaEvent,
    kernels_end: CudaEvent,
    transfers_end: CudaEvent,
}

fn vec3([x, y, z]: [f32; 3]) -> FdVec3F32 {
    FdVec3F32 { x, y, z, _pad: 0.0 }
}

fn add_count(total: &mut u64, count: u32) -> Result<(), CudaError> {
    *total = total.checked_add(u64::from(count)).ok_or(INVALID_RECEIPT)?;
    Ok(())
}

fn withhold_unknown(work: &mut ResidentLgaWork, possible_calls: u64) {
    let withheld = possible_calls.min(work.remaining);
    work.remaining -= withheld;
    work.unresolved = work.unresolved.saturating_add(withheld);
    work.indeterminate |= possible_calls != 0;
}

fn plausible_work(
    receipt: CsaSettleReceipt,
    prior: ResidentLgaWork,
    plan: LgaStagePlan,
    previous_batch: u64,
) -> bool {
    receipt.task_id == plan.task_id
        && receipt.attempt_id == plan.attempt_id
        && receipt.batch_id >= previous_batch
        && receipt.admitted <= plan.rows
        && receipt.verified <= receipt.admitted
        && receipt.local_failures <= receipt.verified
        && receipt.joint_evaluations >= prior.joint_evaluations
        && receipt.energy_only_evaluations >= prior.energy_only_evaluations
        && receipt.other_evaluations == 0
        && receipt.remaining <= prior.remaining
        && receipt
            .unresolved
            .checked_add(receipt.remaining)
            .is_some_and(|sum| sum <= prior.remaining)
        && receipt.ready <= 1
        && receipt.indeterminate <= 1
}

fn retain_receipt(work: &mut ResidentLgaWork, receipt: CsaSettleReceipt) {
    // A fresh prepare fault has no initialized ledger or remaining-balance
    // field. The original host-side balance is exact in that case.
    if receipt.batch_id != 0 || receipt.indeterminate != 0 {
        *work = receipt.into();
    }
}

fn exact_round(
    prepared: LgaPrepareReceipt,
    settled: CsaSettleReceipt,
    prior: ResidentLgaWork,
    previous: &LgaUpdateReceipt,
    config: LgaPrepareConfigF64,
) -> bool {
    let admitted = u64::from(settled.admitted);
    let Some(value) = settled
        .energy_only_evaluations
        .checked_sub(prior.energy_only_evaluations)
    else {
        return false;
    };
    let Some(joint) = settled
        .joint_evaluations
        .checked_sub(prior.joint_evaluations)
    else {
        return false;
    };
    let cap = u64::from(config.local_cap);
    let route_ok = if admitted == 0 {
        prepared.batch_id == 0
            && prepared.planned == 0
            && settled.batch_id == previous.batch_id
            && settled.remaining == prior.remaining
    } else {
        previous.batch_id.checked_add(1) == Some(prepared.batch_id)
            && settled.batch_id == prepared.batch_id
            && prepared.planned
                == config.population_size - config.elite_count.min(previous.population_len)
    };
    prepared.status == 0
        && prepared.failed_row == u32::MAX
        && route_ok
        && settled.ready == 1
        && settled.indeterminate == 0
        && settled.unresolved == 0
        && settled.admitted == settled.verified
        && value <= admitted
        && joint <= (admitted - value) * cap
        && settled
            .joint_evaluations
            .checked_add(settled.energy_only_evaluations)
            .and_then(|counts| counts.checked_add(settled.remaining))
            == Some(config.total_cap)
}

fn exact_publication(
    replay: LgaUpdateAttestation,
    update: LgaUpdateReceipt,
    settled: CsaSettleReceipt,
    plan: LgaStagePlan,
    previous: LgaUpdateReceipt,
) -> bool {
    let next_id = previous
        .next_candidate_id
        .max(1)
        .checked_add(u64::from(update.scored));
    let other_stats_ok = if settled.admitted == 0 {
        update.best == previous.best
            && update.population_len == previous.population_len
            && update.archive_len == previous.archive_len
    } else {
        update.population_len <= plan.rows
            && update.archive_len <= plan.archive_capacity
            && (update.population_len == 0 || update.archive_len != 0)
            && update.best.candidate_id < update.next_candidate_id
            && (update.best.candidate_id != 0 || update.archive_len == 0)
    };
    replay.status == 0
        && replay.task_id == plan.task_id
        && replay.attempt_id == plan.attempt_id
        && replay.generation == plan.generation
        && replay.batch_id == settled.batch_id
        && replay.admitted == settled.admitted
        && replay.ready == 1
        && replay.reserved == 0
        && update.status == 0
        && update.task_id == plan.task_id
        && update.attempt_id == plan.attempt_id
        && update.generation == plan.generation
        && update.batch_id == settled.batch_id
        && update.admitted == settled.admitted
        && update.scored <= update.admitted
        && update.feasible <= update.scored
        && update.ready == 1
        && update.reserved == 0
        && next_id == Some(update.next_candidate_id)
        && other_stats_ok
}

fn read_candidate(
    buffers: &LgaStageBuffers<'_>,
    plan: LgaStagePlan,
    published: LgaUpdateReceipt,
    rank: LgaCandidateRef,
    options: &ResidentLgaOptions,
) -> Result<ResidentLgaCandidate, CudaError> {
    if rank.candidate_id == 0
        || rank.candidate_id >= published.next_candidate_id
        || rank.generation > published.generation
        || rank.chain_id >= plan.rows
        || rank.payload >= plan.resident_rows
        || rank.feasible > 1
        || rank.reserved != 0
        || !rank.objective.is_finite()
    {
        return Err(INVALID_RECEIPT);
    }
    let row = rank.payload as usize;
    let mut trans = [FdVec3F32::default()];
    let mut quat = [FdVec4F32::default()];
    let mut details = [LgaAcceptedDetails::default()];
    let mut torsions = vec![0.0; plan.torsions as usize];
    buffers.resident_trans.copy_to_slice_at(row, &mut trans)?;
    buffers.resident_quat.copy_to_slice_at(row, &mut quat)?;
    buffers
        .resident_details
        .copy_to_slice_at(row, &mut details)?;
    if !torsions.is_empty() {
        buffers
            .resident_torsions
            .copy_to_slice_at(row * plan.torsions as usize, &mut torsions)?;
    }
    let [trans] = trans;
    let [quat] = quat;
    let [details] = details;
    let summary = details.summary;
    let status_ok = match details.kind {
        0 => matches!(summary.status, 0 | 1 | 2 | 5) && summary.evaluations > 0,
        1 => summary.status == 0 && summary.evaluations == 1,
        _ => false,
    };
    let pose = LocalOptPoseF32 {
        translation: [trans.x, trans.y, trans.z],
        orientation: [quat.w, quat.x, quat.y, quat.z],
        torsions,
    };
    if !status_ok
        || details.reserved != 0
        || !details.box_violation.is_finite()
        || details.box_violation < 0.0
        || rank.feasible != u32::from(details.box_violation <= options.feasibility_tolerance)
        || rank.objective != f64::from(summary.total_energy)
        || [
            summary.inter_energy,
            summary.intra_energy,
            summary.box_penalty,
            summary.total_energy,
            summary.gradient_norm,
            summary.max_box_violation,
        ]
        .into_iter()
        .any(|v| !v.is_finite())
    {
        return Err(INVALID_RECEIPT);
    }
    crate::local_opt::validate_poses(
        std::slice::from_ref(&pose),
        plan.torsions as usize,
        plan.atoms as usize,
    )?;
    Ok(ResidentLgaCandidate {
        pose,
        summary,
        chain_id: u64::from(rank.chain_id),
        proposal_index: rank.generation,
        candidate_id: rank.candidate_id,
        search_objective: rank.objective,
        box_violation: details.box_violation,
        feasible: rank.feasible == 1,
        value_only: details.kind == 1,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plan() -> LgaStagePlan {
        LgaStagePlan {
            rows: 4,
            resident_rows: 11,
            archive_capacity: 2,
            atoms: 3,
            torsions: 0,
            moving_atoms: 0,
            pairs: 0,
            heavy_atoms: 2,
            scratch_words: 67,
            task_id: 43,
            attempt_id: 8,
            generation: 0,
        }
    }

    #[test]
    fn mixed_settlement_uses_both_categories_without_accepting_wrong_route_or_cap() {
        let plan = plan();
        let config = LgaPrepareConfigF64 {
            total_cap: 12,
            local_cap: 3,
            population_size: plan.rows,
            elite_count: 1,
            ..Default::default()
        };
        let work = ResidentLgaWork {
            remaining: 12,
            ..Default::default()
        };
        let previous = LgaUpdateReceipt::default();
        let prepared = LgaPrepareReceipt {
            planned: 4,
            admitted: 3,
            batch_id: 1,
            failed_row: u32::MAX,
            ..Default::default()
        };
        let settled = CsaSettleReceipt {
            task_id: plan.task_id,
            attempt_id: plan.attempt_id,
            batch_id: 1,
            joint_evaluations: 6,
            energy_only_evaluations: 1,
            remaining: 5,
            admitted: 3,
            verified: 3,
            ready: 1,
            ..Default::default()
        };
        assert!(plausible_work(settled, work, plan, 0));
        assert!(exact_round(prepared, settled, work, &previous, config));
        assert!(!plausible_work(
            CsaSettleReceipt {
                attempt_id: 7,
                ..settled
            },
            work,
            plan,
            0
        ));
        assert!(!exact_round(
            LgaPrepareReceipt {
                planned: 3,
                ..prepared
            },
            settled,
            work,
            &previous,
            config
        ));
        assert!(!exact_round(
            prepared,
            CsaSettleReceipt {
                joint_evaluations: 7,
                remaining: 4,
                ..settled
            },
            work,
            &previous,
            config
        ));
    }

    #[test]
    fn exhausted_chunk_noop_must_preserve_population_archive_and_known_work() {
        let mut plan = plan();
        plan.generation = 3;
        let previous = LgaUpdateReceipt {
            task_id: plan.task_id,
            attempt_id: plan.attempt_id,
            generation: 2,
            batch_id: 3,
            next_candidate_id: 6,
            population_len: 2,
            archive_len: 2,
            best: LgaCandidateRef {
                candidate_id: 4,
                ..Default::default()
            },
            ready: 1,
            ..Default::default()
        };
        let current = LgaUpdateReceipt {
            generation: 3,
            ..previous
        };
        let prepared = LgaPrepareReceipt {
            failed_row: u32::MAX,
            ..Default::default()
        };
        let settled = CsaSettleReceipt {
            task_id: plan.task_id,
            attempt_id: plan.attempt_id,
            batch_id: 3,
            joint_evaluations: 10,
            energy_only_evaluations: 2,
            ready: 1,
            ..Default::default()
        };
        let replay = LgaUpdateAttestation {
            task_id: plan.task_id,
            attempt_id: plan.attempt_id,
            generation: 3,
            batch_id: 3,
            ready: 1,
            ..Default::default()
        };
        let config = LgaPrepareConfigF64 {
            total_cap: 12,
            local_cap: 3,
            ..Default::default()
        };
        assert!(exact_round(
            prepared,
            settled,
            settled.into(),
            &previous,
            config
        ));
        assert!(exact_publication(replay, current, settled, plan, previous));
        assert!(!exact_publication(
            replay,
            LgaUpdateReceipt {
                archive_len: 1,
                ..current
            },
            settled,
            plan,
            previous
        ));
        assert!(!exact_publication(
            replay, previous, settled, plan, previous
        ));
    }

    #[test]
    fn unknown_submissions_hold_only_remaining_credits_and_keep_exact_categories() {
        let original = ResidentLgaWork {
            joint_evaluations: 4,
            energy_only_evaluations: 2,
            remaining: 2,
            ..Default::default()
        };
        let mut work = original;
        retain_receipt(
            &mut work,
            CsaSettleReceipt {
                status: 1,
                ..Default::default()
            },
        );
        assert_eq!(work, original);
        withhold_unknown(&mut work, 16);
        assert_eq!(
            work,
            ResidentLgaWork {
                remaining: 0,
                unresolved: 2,
                indeterminate: true,
                ..original
            }
        );
    }
}
