//! Bounded GPU-resident Metropolis Monte Carlo chunk search.
//!
//! Runs deterministic per-chain pose mutation + cooperative warp-per-pose local
//! optimization (`OPT-00` BFGS or `OPT-01` L-BFGS) + best-pose tracking +
//! Metropolis acceptance completely on the CUDA device across `chunk_steps`
//! proposals without host-device ping-pong inside a chunk.

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
pub(crate) mod steric;

use crate::driver::McChunkMode;
use crate::local_opt::{validate_ligand_profile, validate_poses, validate_weights};
use crate::{
    CudaError, CudaLocalOptimizerVariant, CudaScoringProfile, FdIntraPairU32, FdLocalOptAtomF32,
    FdLocalOptConfigF32, FdLocalOptSummaryF32, FdTorsionJointU32, FdVec3F32, FdVec4F32,
    FdVinaWeightsF32, GpuReceptorGrid, LocalOptLigandDesc, LocalOptOptions, LocalOptPoseF32,
    LocalOptVariantParams,
};

/// Shared C ABI configuration for the resident MC chunk kernels.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct FdMcConfigF32 {
    pub opt: FdLocalOptConfigF32,
    pub temperature_energy: f32,
    pub translation_step_angstrom: f32,
    pub rotation_step_rad: f32,
    pub torsion_step_rad: f32,
    pub prob_translation: f32,
    pub prob_rotation: f32,
    pub prob_torsion: f32,
    pub feasibility_tolerance: f32,
    pub optimizer_variant: u32,
    pub chunk_steps: u32,
    /// Generic MC allows four attempts. Steric v1 permits the initial start and four retries.
    pub max_init_attempts: u32,
}

/// C ABI per-chain Markov, best-pose, RNG, and evaluation budget state.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct FdMcChainStateF32 {
    pub rng_state: u64,
    pub rng_inc: u64,
    pub cur_total_energy: f32,
    pub cur_inter_energy: f32,
    pub cur_intra_energy: f32,
    pub cur_box_penalty: f32,
    pub cur_max_box_violation: f32,
    pub cur_grad_norm: f32,
    pub best_total_energy: f32,
    pub best_inter_energy: f32,
    pub best_intra_energy: f32,
    pub best_box_penalty: f32,
    pub best_max_box_violation: f32,
    pub initialized: u32,
    pub has_best: u32,
    pub best_feasible: u32,
    pub best_step: u32,
    pub proposal_index: u32,
    pub proposals_attempted: u32,
    pub proposals_accepted_mc: u32,
    pub proposals_rejected_mc: u32,
    pub proposals_rejected_local: u32,
    pub proposals_truncated_local: u32,
    pub proposals_infeasible: u32,
    pub remaining_evals: u32,
    pub total_evaluations: u32,
    pub total_iterations: u32,
    pub budget_exhausted: u32,
}

/// Hyperparameters for [`GpuMcWorkspace::run_chunk`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct McChunkOptions {
    pub optimizer: CudaLocalOptimizerVariant,
    pub local_opt: LocalOptOptions,
    pub local_opt_params: LocalOptVariantParams,
    pub chunk_steps: u32,
    /// Generic MC allows four attempts. Steric v1 permits the initial start and four retries.
    pub max_init_attempts: u32,
    pub temperature_energy: f32,
    pub translation_step_angstrom: f32,
    pub rotation_step_rad: f32,
    pub torsion_step_rad: f32,
    pub prob_translation: f32,
    pub prob_rotation: f32,
    pub prob_torsion: f32,
    pub feasibility_tolerance: f32,
}

impl Default for McChunkOptions {
    fn default() -> Self {
        Self {
            optimizer: CudaLocalOptimizerVariant::Opt00Bfgs,
            local_opt: LocalOptOptions {
                max_iterations: 100,
                max_evaluations: 256,
                ..LocalOptOptions::default()
            },
            local_opt_params: LocalOptVariantParams::default(),
            max_init_attempts: 4,
            chunk_steps: 16,
            temperature_energy: 1.2,
            translation_step_angstrom: 2.0,
            rotation_step_rad: 1.0,
            torsion_step_rad: std::f32::consts::PI,
            prob_translation: 0.35,
            prob_rotation: 0.35,
            prob_torsion: 0.30,
            feasibility_tolerance: 1e-4,
        }
    }
}

impl McChunkOptions {
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    pub(crate) fn device_config(
        self,
        pivot_ref: [f32; 3],
        profile: CudaScoringProfile,
    ) -> FdMcConfigF32 {
        let options = self;
        let opt_cfg = FdLocalOptConfigF32 {
            pivot_x: pivot_ref[0],
            pivot_y: pivot_ref[1],
            pivot_z: pivot_ref[2],
            gradient_tolerance: options.local_opt.gradient_tolerance,
            initial_step: options.local_opt.initial_step,
            min_step: options.local_opt.min_step,
            armijo_c1: options.local_opt.armijo_c1,
            backtrack_factor: options.local_opt.backtrack_factor,
            max_chart_rotation_rad: options.local_opt.max_chart_rotation_rad,
            max_iterations: options.local_opt.max_iterations,
            max_evaluations: options.local_opt.max_evaluations,
            max_line_search_steps: options.local_opt.max_line_search_steps,
            lbfgs_history: options.local_opt_params.lbfgs_history,
            profile_id: profile as u32,
            cautious_eps: options.local_opt_params.cautious_eps,
            curvature_c2: options.local_opt_params.curvature_c2,
            max_step: options.local_opt_params.max_step,
            adadelta_rho: options.local_opt_params.adadelta_rho,
            adadelta_eps: options.local_opt_params.adadelta_eps,
            adadelta_max_step_norm: options.local_opt_params.adadelta_max_step_norm,
        };
        FdMcConfigF32 {
            opt: opt_cfg,
            temperature_energy: options.temperature_energy,
            translation_step_angstrom: options.translation_step_angstrom,
            rotation_step_rad: options.rotation_step_rad,
            torsion_step_rad: options.torsion_step_rad,
            prob_translation: options.prob_translation,
            prob_rotation: options.prob_rotation,
            prob_torsion: options.prob_torsion,
            feasibility_tolerance: options.feasibility_tolerance,
            optimizer_variant: match options.optimizer {
                CudaLocalOptimizerVariant::Opt01Lbfgs => 1,
                _ => 0,
            },
            chunk_steps: options.chunk_steps,
            max_init_attempts: options.max_init_attempts,
        }
    }

    /// Validate MC chunk configuration before CUDA upload.
    pub fn validate(&self) -> Result<(), CudaError> {
        self.validate_attempts(4)
    }

    fn validate_attempts(&self, limit: u32) -> Result<(), CudaError> {
        if !matches!(
            self.optimizer,
            CudaLocalOptimizerVariant::Opt00Bfgs | CudaLocalOptimizerVariant::Opt01Lbfgs
        ) {
            return Err(CudaError::InvalidInput(
                "resident MC chunk supports Opt00Bfgs and Opt01Lbfgs only",
            ));
        }
        if !(1..=limit).contains(&self.max_init_attempts) {
            return Err(CudaError::InvalidInput(if limit == 4 {
                "MC max_init_attempts must be in 1..=4"
            } else {
                "steric MC max_init_attempts must be in 1..=5"
            }));
        }
        self.local_opt.validate()?;
        self.local_opt_params
            .validate(self.optimizer, &self.local_opt)?;
        if !self.temperature_energy.is_finite() || self.temperature_energy < 0.0 {
            return Err(CudaError::InvalidInput(
                "temperature_energy must be finite and non-negative",
            ));
        }
        if !self.translation_step_angstrom.is_finite() || self.translation_step_angstrom <= 0.0 {
            return Err(CudaError::InvalidInput(
                "translation_step_angstrom must be finite and positive",
            ));
        }
        if !self.rotation_step_rad.is_finite() || self.rotation_step_rad <= 0.0 {
            return Err(CudaError::InvalidInput(
                "rotation_step_rad must be finite and positive",
            ));
        }
        if !self.torsion_step_rad.is_finite() || self.torsion_step_rad <= 0.0 {
            return Err(CudaError::InvalidInput(
                "torsion_step_rad must be finite and positive",
            ));
        }
        if ![self.prob_translation, self.prob_rotation, self.prob_torsion]
            .iter()
            .all(|v| v.is_finite() && *v >= 0.0)
            || (self.prob_translation + self.prob_rotation) <= 0.0
        {
            return Err(CudaError::InvalidInput(
                "mutation probabilities must be finite >= 0 with translation+rotation > 0",
            ));
        }
        if !self.feasibility_tolerance.is_finite() || self.feasibility_tolerance < 0.0 {
            return Err(CudaError::InvalidInput(
                "feasibility_tolerance must be finite and non-negative",
            ));
        }
        Ok(())
    }
}

/// Per-chain logical identity and evaluation cap for batched resident MC
/// initialization via [`GpuMcWorkspace::init_chains_with_specs`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChainInitSpec {
    pub seed: u64,
    pub ligand_identity_hash: u64,
    pub logical_chain_id: usize,
    pub eval_budget: Option<u32>,
}

/// Host snapshot of one resident chain after an MC chunk completes.
#[derive(Debug, Clone, PartialEq)]
pub struct McChainSnapshot {
    pub state: FdMcChainStateF32,
    pub cur_pose: LocalOptPoseF32,
    pub best_pose: LocalOptPoseF32,
}

/// Aggregate result and timings of one resident MC chunk invocation.
#[derive(Debug, Clone)]
pub struct McChunkResult {
    pub chains: Vec<McChainSnapshot>,
    pub best_feasible_chain: Option<usize>,
    pub total_evaluations: u64,
    pub total_iterations: u64,
    pub htod_ms: f64,
    pub kernel_ms: f64,
    pub dtoh_ms: f64,
    pub total_ms: f64,
}

/// Payload bytes and non-empty copy calls of one successful
/// [`GpuMcWorkspace::launch_chunk`] + [`GpuMcWorkspace::finish_chunk`] pair.
///
/// Derived arithmetically from a result's snapshot shape (see
/// [`McChunkResult::successful_buffer_traffic`]), not read from driver counters.
/// Counts only the per-chunk config upload and the seven state/pose downloads;
/// zero-length copies, tail capacity and grid/initialization transfers are excluded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct McChunkBufferTraffic {
    pub htod_bytes: u64,
    pub htod_copies: u32,
    pub dtoh_bytes: u64,
    pub dtoh_copies: u32,
}

impl McChunkResult {
    /// Buffer traffic implied by this result, assuming it came from a successful
    /// `launch_chunk` + `finish_chunk` pair (`run_chunk` included).
    ///
    /// H2D is the single [`FdMcConfigF32`] copy. D2H is chain states, current/best
    /// translation and orientation for the active chains, plus current/best torsions
    /// (`chains * torsions` elements each, skipped when zero because the driver returns
    /// early). Failed operations produce no result, so none is inferred. Because the
    /// result type is public, shape is validated (non-empty, uniform torsion count);
    /// a hand-built result is only as trustworthy as its shape. Launch and
    /// synchronization counts are not reported. Time fields remain separate:
    /// `htod_ms` is CPU enqueue time, `kernel_ms` is device event time and `dtoh_ms`
    /// is CPU time including stream synchronization.
    pub fn successful_buffer_traffic(&self) -> Result<McChunkBufferTraffic, CudaError> {
        let n = self.chains.len();
        let first = self.chains.first().ok_or(CudaError::InvalidInput(
            "MC chunk result has no chains to account",
        ))?;
        let nt = first.cur_pose.torsions.len();
        if self
            .chains
            .iter()
            .any(|c| c.cur_pose.torsions.len() != nt || c.best_pose.torsions.len() != nt)
        {
            return Err(CudaError::InvalidInput(
                "MC chunk result has inconsistent torsion counts",
            ));
        }
        McChunkBufferTraffic::for_shape(n, nt)
    }
}

impl McChunkBufferTraffic {
    fn for_shape(n: usize, nt: usize) -> Result<Self, CudaError> {
        use std::mem::size_of;
        const OVERFLOW: CudaError = CudaError::InvalidInput("MC chunk traffic size overflow");
        let tor = n.checked_mul(nt).ok_or(OVERFLOW)?;
        let mut dtoh_bytes = 0u64;
        let mut dtoh_copies = 0u32;
        let arrays = [
            (n, size_of::<FdMcChainStateF32>()),
            (n, size_of::<FdVec3F32>()),
            (n, size_of::<FdVec4F32>()),
            (tor, size_of::<f32>()),
            (n, size_of::<FdVec3F32>()),
            (n, size_of::<FdVec4F32>()),
            (tor, size_of::<f32>()),
        ];
        for (len, elem) in arrays {
            if len == 0 {
                continue;
            }
            let bytes = len.checked_mul(elem).ok_or(OVERFLOW)?;
            dtoh_bytes = dtoh_bytes
                .checked_add(u64::try_from(bytes).map_err(|_| OVERFLOW)?)
                .ok_or(OVERFLOW)?;
            dtoh_copies += 1;
        }
        Ok(McChunkBufferTraffic {
            htod_bytes: size_of::<FdMcConfigF32>() as u64,
            htod_copies: 1,
            dtoh_bytes,
            dtoh_copies,
        })
    }
}

/// Linear handle for an asynchronous GPU-resident MC chunk launched via [`GpuMcWorkspace::launch_chunk`].
pub struct PendingMcChunk<'grid> {
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    workspace_id: u64,
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    generation: u64,
    // The workspace keeps the event alive and can drain without this handle.
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    end: std::rc::Weak<crate::CudaEvent>,
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    htod_ms: f64,
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    total_start: std::time::Instant,
    _grid: std::marker::PhantomData<&'grid GpuReceptorGrid>,
}

impl Drop for PendingMcChunk<'_> {
    fn drop(&mut self) {
        #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
        if let Some(end) = self.end.upgrade() {
            let _ = end.synchronize();
        }
    }
}

impl std::fmt::Debug for PendingMcChunk<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PendingMcChunk").finish_non_exhaustive()
    }
}

/// SplitMix64 mixer used to seed device-side PCG32 `(rng_state, rng_inc)` streams per chain
/// (distinct from `fd-optim`'s 128-bit host `Pcg64` seed expansion).
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Derive deterministic initial PCG32 `(rng_state, rng_inc)` for `chain_id`.
pub fn derive_chain_rng_seed(seed: u64, ligand_identity_hash: u64, chain_id: usize) -> (u64, u64) {
    let mut sm = seed ^ ligand_identity_hash.rotate_left(17) ^ ((chain_id as u64).rotate_left(31));
    let raw_state = splitmix64(&mut sm);
    let raw_inc = (splitmix64(&mut sm) << 1) | 1;
    let init = raw_state.wrapping_add(raw_inc);
    (init, raw_inc)
}

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
static NEXT_WORKSPACE_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

const MC_WARPS_ENV: &str = "FD_CUDA_MC_WARPS_PER_BLOCK";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum McWarpPolicy {
    Auto,
    Fixed(McChunkMode),
}

impl McWarpPolicy {
    fn parse(value: Option<&std::ffi::OsStr>) -> Result<Self, CudaError> {
        let Some(value) = value else {
            return Ok(Self::Auto);
        };
        let mode = match value.to_str() {
            Some("legacy") => McChunkMode::Legacy,
            Some("1") => McChunkMode::Warp1,
            Some("2") => McChunkMode::Warp2,
            Some("4") => McChunkMode::Warp4,
            Some("8") => McChunkMode::Warp8,
            _ => {
                return Err(CudaError::InvalidInput(
                    "FD_CUDA_MC_WARPS_PER_BLOCK must be one of legacy, 1, 2, 4, or 8",
                ));
            }
        };
        Ok(Self::Fixed(mode))
    }

    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    fn select(
        self,
        (compute_major, sm_count): (i32, i32),
        num_atoms: u32,
        num_torsions: u32,
        active_chains: u32,
    ) -> McChunkMode {
        match self {
            Self::Fixed(mode) => mode,
            // Use the measured two-warp shared-memory path when legacy blocks
            // would leave SMs idle.
            Self::Auto
                if compute_major == 12
                    && (32..=64).contains(&num_atoms)
                    && num_torsions >= 8
                    && active_chains > 0
                    && active_chains.div_ceil(McChunkMode::Legacy.warps_per_block())
                        < u32::try_from(sm_count).unwrap_or_default() =>
            {
                McChunkMode::Warp2
            }
            Self::Auto => McChunkMode::Legacy,
        }
    }
}

/// Persistent GPU workspace for bounded GPU-resident Metropolis MC chunks.
pub struct GpuMcWorkspace {
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    workspace_id: u64,
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    grid_id: u64,
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    context: std::sync::Arc<crate::CudaContext>,
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    cuda: Option<McCudaResources>,
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    profile: CudaScoringProfile,
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    weights_host: FdVinaWeightsF32,
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    pivot_ref: [f32; 3],
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    num_atoms: u32,
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    num_torsions: u32,
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    num_pairs: u32,
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    total_moving: usize,
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    max_chains: usize,
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    active_chains: usize,
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    in_flight: bool,
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    launch_generation: u64,
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    poisoned: bool,
}

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
struct McCudaResources {
    kernel: crate::driver::CudaMcKernel,
    warp_policy: McWarpPolicy,
    device_shape: (i32, i32),
    stream: crate::CudaStream,
    timing_events: Option<(crate::CudaEvent, std::rc::Rc<crate::CudaEvent>)>,
    // The workspace retains its immutable grid inputs across chunk launches.
    grid: crate::grid::GpuGridBufferLease,
    repulsion: Option<crate::grid::GpuGridBufferLease>,
    observations: Option<steric::observation::ObservationBuffers>,
    atoms: crate::CudaBuffer<FdLocalOptAtomF32>,
    joints: crate::CudaBuffer<FdTorsionJointU32>,
    moving_atoms: crate::CudaBuffer<u32>,
    pairs: crate::CudaBuffer<FdIntraPairU32>,
    weights: crate::CudaBuffer<FdVinaWeightsF32>,
    mc_config: crate::CudaBuffer<FdMcConfigF32>,
    chain_states: crate::CudaBuffer<FdMcChainStateF32>,
    cur_trans: crate::CudaBuffer<FdVec3F32>,
    cur_quat: crate::CudaBuffer<FdVec4F32>,
    cur_torsions: crate::CudaBuffer<f32>,
    best_trans: crate::CudaBuffer<FdVec3F32>,
    best_quat: crate::CudaBuffer<FdVec4F32>,
    best_torsions: crate::CudaBuffer<f32>,
    trial_in_trans: crate::CudaBuffer<FdVec3F32>,
    trial_in_quat: crate::CudaBuffer<FdVec4F32>,
    trial_in_torsions: crate::CudaBuffer<f32>,
    trial_out_trans: crate::CudaBuffer<FdVec3F32>,
    trial_out_quat: crate::CudaBuffer<FdVec4F32>,
    trial_out_torsions: crate::CudaBuffer<f32>,
    trial_out_summary: crate::CudaBuffer<FdLocalOptSummaryF32>,
    work_coords: crate::CudaBuffer<FdVec3F32>,
    work_atom_grads: crate::CudaBuffer<FdVec3F32>,
    work_vecs: crate::CudaBuffer<f32>,
    work_hessian: crate::CudaBuffer<f32>,
    pinned_mc_cfg: crate::CudaHostPinned<FdMcConfigF32>,
    pinned_states: crate::CudaHostPinned<FdMcChainStateF32>,
    pinned_cur_t: crate::CudaHostPinned<FdVec3F32>,
    pinned_cur_q: crate::CudaHostPinned<FdVec4F32>,
    pinned_cur_tor: crate::CudaHostPinned<f32>,
    pinned_best_t: crate::CudaHostPinned<FdVec3F32>,
    pinned_best_q: crate::CudaHostPinned<FdVec4F32>,
    pinned_best_tor: crate::CudaHostPinned<f32>,
}

impl Drop for GpuMcWorkspace {
    fn drop(&mut self) {
        #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
        if let Some(cuda) = self.cuda.as_ref() {
            // The workspace owns the stream even if PendingMcChunk was forgotten.
            // Failed waits leave the backing allocations in driver quarantine.
            cuda.stream.drain();
        }
    }
}

impl GpuMcWorkspace {
    /// Estimate all device allocations made by `new_rust`, with checked arithmetic.
    pub fn estimate_workspace_device_bytes(
        chains: usize,
        atoms: usize,
        torsions: usize,
        moving: usize,
        pairs: usize,
    ) -> Option<u64> {
        use std::mem::size_of;
        let dim = 6usize.checked_add(torsions)?;
        let atom_work = chains.checked_mul(atoms)?;
        let tor_work = chains.checked_mul(torsions)?;
        let vec_work = chains.checked_mul(8)?.checked_mul(dim)?;
        let hess_work = crate::local_opt::local_opt_aux_stride(dim)?.checked_mul(chains)?;
        let mut total = 0usize;
        for (count, size) in [
            (atoms, size_of::<FdLocalOptAtomF32>()),
            (torsions.max(1), size_of::<FdTorsionJointU32>()),
            (moving.max(1), size_of::<u32>()),
            (pairs.max(1), size_of::<FdIntraPairU32>()),
            (1, size_of::<FdVinaWeightsF32>()),
            (1, size_of::<FdMcConfigF32>()),
            (chains, size_of::<FdMcChainStateF32>()),
            (chains.checked_mul(4)?, size_of::<FdVec3F32>()),
            (chains.checked_mul(4)?, size_of::<FdVec4F32>()),
            (tor_work.max(1).checked_mul(4)?, size_of::<f32>()),
            (chains, size_of::<FdLocalOptSummaryF32>()),
            (atom_work.checked_mul(2)?, size_of::<FdVec3F32>()),
            (vec_work, size_of::<f32>()),
            (hess_work, size_of::<f32>()),
        ] {
            total = total.checked_add(count.checked_mul(size)?)?;
        }
        u64::try_from(total).ok()
    }
    /// Allocate GPU-resident MC chain workspace from the bundled `cuda-oxide` Rust PTX.
    /// `FD_CUDA_MC_WARPS_PER_BLOCK` is read once per workspace. Unset enables
    /// automatic selection, `legacy` forces the original four-warp kernel, and
    /// `1`, `2`, `4`, or `8` force that many warps on the alternate kernel.
    pub fn new_rust(
        grid: &GpuReceptorGrid,
        ligand: &LocalOptLigandDesc,
        weights: FdVinaWeightsF32,
        max_chains: usize,
    ) -> Result<Self, CudaError> {
        let warp_policy = McWarpPolicy::parse(std::env::var_os(MC_WARPS_ENV).as_deref())?;
        Self::with_warp_policy(grid, ligand, weights, max_chains, warp_policy)
    }

    fn with_warp_policy(
        grid: &GpuReceptorGrid,
        ligand: &LocalOptLigandDesc,
        weights: FdVinaWeightsF32,
        max_chains: usize,
        warp_policy: McWarpPolicy,
    ) -> Result<Self, CudaError> {
        ligand.validate()?;
        validate_weights(weights)?;
        validate_ligand_profile(ligand, grid.profile())?;
        if grid.build_weights().is_some_and(|w| w != weights) {
            return Err(CudaError::InvalidInput(
                "mc workspace weights differ from the weights the grid was built with",
            ));
        }
        if max_chains == 0 || u32::try_from(max_chains).is_err() {
            return Err(CudaError::InvalidInput(
                "max_chains must be in 1..=u32::MAX",
            ));
        }

        #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
        {
            use std::sync::Arc;
            let context = Arc::clone(grid.context());
            let info = grid.info();
            let device_shape = (info.compute_major, info.multiprocessor_count);
            let mode = match warp_policy {
                McWarpPolicy::Auto => McChunkMode::Legacy,
                McWarpPolicy::Fixed(mode) => mode,
            };
            let kernel = crate::driver::CudaMcKernel::load(&context, mode)?;
            let stream = crate::CudaStream::create(Arc::clone(&context))?;

            let num_atoms = ligand.atoms.len();
            let num_torsions = ligand.joints.len();
            let dim = 6usize
                .checked_add(num_torsions)
                .ok_or(CudaError::InvalidInput("dimension overflow"))?;
            let atom_work = max_chains
                .checked_mul(num_atoms)
                .ok_or(CudaError::InvalidInput("atom workspace overflow"))?;
            let _ = u32::try_from(atom_work)
                .map_err(|_| CudaError::InvalidInput("atom workspace > u32"))?;
            let tor_work = max_chains
                .checked_mul(num_torsions)
                .ok_or(CudaError::InvalidInput("torsion buffer overflow"))?;
            let vec_work = max_chains
                .checked_mul(8)
                .and_then(|n| n.checked_mul(dim))
                .ok_or(CudaError::InvalidInput("vector workspace overflow"))?;
            let hess_work = crate::local_opt::local_opt_aux_stride(dim)
                .and_then(|n| n.checked_mul(max_chains))
                .ok_or(CudaError::InvalidInput("hessian workspace overflow"))?;

            let (flat_joints, flat_moving) = ligand.flatten_joints();
            let total_moving = flat_moving.len();

            let atoms_buf = crate::CudaBuffer::alloc(Arc::clone(&context), num_atoms)?;
            let joints_buf =
                crate::CudaBuffer::alloc(Arc::clone(&context), flat_joints.len().max(1))?;
            let moving_buf = crate::CudaBuffer::alloc(Arc::clone(&context), total_moving.max(1))?;
            let pairs_buf =
                crate::CudaBuffer::alloc(Arc::clone(&context), ligand.intra_pairs.len().max(1))?;
            let weights_buf = crate::CudaBuffer::alloc(Arc::clone(&context), 1)?;
            let mc_config = crate::CudaBuffer::alloc(Arc::clone(&context), 1)?;

            atoms_buf.copy_from_slice(&ligand.atoms)?;
            if !flat_joints.is_empty() {
                joints_buf.copy_from_slice(&flat_joints)?;
            }
            if !flat_moving.is_empty() {
                moving_buf.copy_from_slice(&flat_moving)?;
            }
            if !ligand.intra_pairs.is_empty() {
                pairs_buf.copy_from_slice(&ligand.intra_pairs)?;
            }
            weights_buf.copy_from_slice(&[weights])?;

            Ok(Self {
                workspace_id: NEXT_WORKSPACE_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
                grid_id: grid.grid_id(),
                context: Arc::clone(&context),
                cuda: Some(McCudaResources {
                    kernel,
                    warp_policy,
                    device_shape,
                    stream,
                    timing_events: None,
                    grid: grid.buffer_lease(),
                    repulsion: None,
                    observations: None,
                    atoms: atoms_buf,
                    joints: joints_buf,
                    moving_atoms: moving_buf,
                    pairs: pairs_buf,
                    weights: weights_buf,
                    mc_config,
                    chain_states: crate::CudaBuffer::alloc(Arc::clone(&context), max_chains)?,
                    cur_trans: crate::CudaBuffer::alloc(Arc::clone(&context), max_chains)?,
                    cur_quat: crate::CudaBuffer::alloc(Arc::clone(&context), max_chains)?,
                    cur_torsions: crate::CudaBuffer::alloc(Arc::clone(&context), tor_work.max(1))?,
                    best_trans: crate::CudaBuffer::alloc(Arc::clone(&context), max_chains)?,
                    best_quat: crate::CudaBuffer::alloc(Arc::clone(&context), max_chains)?,
                    best_torsions: crate::CudaBuffer::alloc(Arc::clone(&context), tor_work.max(1))?,
                    trial_in_trans: crate::CudaBuffer::alloc(Arc::clone(&context), max_chains)?,
                    trial_in_quat: crate::CudaBuffer::alloc(Arc::clone(&context), max_chains)?,
                    trial_in_torsions: crate::CudaBuffer::alloc(
                        Arc::clone(&context),
                        tor_work.max(1),
                    )?,
                    trial_out_trans: crate::CudaBuffer::alloc(Arc::clone(&context), max_chains)?,
                    trial_out_quat: crate::CudaBuffer::alloc(Arc::clone(&context), max_chains)?,
                    trial_out_torsions: crate::CudaBuffer::alloc(
                        Arc::clone(&context),
                        tor_work.max(1),
                    )?,
                    trial_out_summary: crate::CudaBuffer::alloc(Arc::clone(&context), max_chains)?,
                    work_coords: crate::CudaBuffer::alloc(Arc::clone(&context), atom_work)?,
                    work_atom_grads: crate::CudaBuffer::alloc(Arc::clone(&context), atom_work)?,
                    work_vecs: crate::CudaBuffer::alloc(Arc::clone(&context), vec_work)?,
                    work_hessian: crate::CudaBuffer::alloc(Arc::clone(&context), hess_work)?,
                    pinned_mc_cfg: crate::CudaHostPinned::alloc_zeroed(Arc::clone(&context), 1)?,
                    pinned_states: crate::CudaHostPinned::alloc_zeroed(
                        Arc::clone(&context),
                        max_chains,
                    )?,
                    pinned_cur_t: crate::CudaHostPinned::alloc_zeroed(
                        Arc::clone(&context),
                        max_chains,
                    )?,
                    pinned_cur_q: crate::CudaHostPinned::alloc_zeroed(
                        Arc::clone(&context),
                        max_chains,
                    )?,
                    pinned_cur_tor: crate::CudaHostPinned::alloc_zeroed(
                        Arc::clone(&context),
                        tor_work.max(1),
                    )?,
                    pinned_best_t: crate::CudaHostPinned::alloc_zeroed(
                        Arc::clone(&context),
                        max_chains,
                    )?,
                    pinned_best_q: crate::CudaHostPinned::alloc_zeroed(
                        Arc::clone(&context),
                        max_chains,
                    )?,
                    pinned_best_tor: crate::CudaHostPinned::alloc_zeroed(
                        Arc::clone(&context),
                        tor_work.max(1),
                    )?,
                }),
                profile: grid.profile(),
                weights_host: weights,
                pivot_ref: ligand.pivot_ref,
                num_atoms: num_atoms as u32,
                num_torsions: num_torsions as u32,
                num_pairs: ligand.intra_pairs.len() as u32,
                total_moving,
                max_chains,
                active_chains: 0,
                in_flight: false,
                launch_generation: 0,
                poisoned: false,
            })
        }
        #[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
        {
            let _ = warp_policy;
            Err(CudaError::DriverLibraryUnavailable)
        }
    }

    /// Seed and upload initial chain poses + evaluation quotas to device memory once.
    ///
    /// Chains start unminimized (`initialized = 0`); the first [`Self::run_chunk`] call
    /// minimizes them on-device and initializes each chain's Markov and best-pose state.
    pub fn init_chains(
        &mut self,
        initial_poses: &[LocalOptPoseF32],
        seed: u64,
        ligand_identity_hash: u64,
        total_eval_budget: Option<u32>,
    ) -> Result<f64, CudaError> {
        let nchains = initial_poses.len();
        let specs: Vec<ChainInitSpec> = (0..nchains)
            .map(|chain_id| {
                let eval_budget = total_eval_budget.map(|total| {
                    let base = total / (nchains as u32);
                    let rem = total % (nchains as u32);
                    base + u32::from((chain_id as u32) < rem)
                });
                ChainInitSpec {
                    seed,
                    ligand_identity_hash,
                    logical_chain_id: chain_id,
                    eval_budget,
                }
            })
            .collect();
        self.init_chains_with_specs(initial_poses, &specs)
    }

    /// Seed and upload initial chain poses with explicit per-chain logical RNG
    /// identities and evaluation budgets (enabling exact-parity packed multi-seed
    /// / homogeneous batches in one resident launch).
    pub fn init_chains_with_specs(
        &mut self,
        initial_poses: &[LocalOptPoseF32],
        specs: &[ChainInitSpec],
    ) -> Result<f64, CudaError> {
        if initial_poses.is_empty() {
            return Err(CudaError::InvalidInput(
                "initial_poses count must be positive",
            ));
        }
        if initial_poses.len() != specs.len() {
            return Err(CudaError::InvalidInput(
                "initial_poses and ChainInitSpec slice lengths must match",
            ));
        }
        #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
        {
            use std::time::Instant;
            if self.poisoned {
                return Err(CudaError::InvalidInput(
                    "MC workspace is poisoned after a failed stream synchronization",
                ));
            }
            if self.in_flight {
                return Err(CudaError::InvalidInput(
                    "cannot reinitialize MC workspace while a chunk is in flight",
                ));
            }
            if initial_poses.len() > self.max_chains {
                return Err(CudaError::InvalidInput(
                    "initial_poses count must be in 1..=max_chains",
                ));
            }
            let nt = self.num_torsions as usize;
            validate_poses(initial_poses, nt, self.num_atoms as usize)?;
            let nchains = initial_poses.len();

            let trans: Vec<FdVec3F32> = initial_poses
                .iter()
                .map(|p| FdVec3F32 {
                    x: p.translation[0],
                    y: p.translation[1],
                    z: p.translation[2],
                    _pad: 0.0,
                })
                .collect();
            let quats: Vec<FdVec4F32> = initial_poses
                .iter()
                .map(|p| FdVec4F32 {
                    w: p.orientation[0],
                    x: p.orientation[1],
                    y: p.orientation[2],
                    z: p.orientation[3],
                })
                .collect();
            let mut torsions = Vec::with_capacity(nchains * nt);
            for p in initial_poses {
                torsions.extend_from_slice(&p.torsions);
            }

            let mut states = Vec::with_capacity(nchains);
            for spec in specs {
                let (rng_state, rng_inc) = derive_chain_rng_seed(
                    spec.seed,
                    spec.ligand_identity_hash,
                    spec.logical_chain_id,
                );
                states.push(FdMcChainStateF32 {
                    rng_state,
                    rng_inc,
                    remaining_evals: spec.eval_budget.unwrap_or(u32::MAX),
                    ..FdMcChainStateF32::default()
                });
            }

            let cuda = self.cuda.as_ref().ok_or(CudaError::InvalidInput(
                "MC workspace is poisoned after a failed stream synchronization",
            ))?;
            self.context.ensure_submissions()?;
            // If initialization fails after the first upload, no prior chain set
            // can be reused because its state may have been partially overwritten.
            self.active_chains = 0;
            let t0 = Instant::now();
            cuda.chain_states.copy_from_slice(&states)?;
            cuda.cur_trans.copy_from_slice(&trans)?;
            cuda.cur_quat.copy_from_slice(&quats)?;
            if !torsions.is_empty() {
                cuda.cur_torsions.copy_from_slice(&torsions)?;
            }
            cuda.best_trans.copy_from_slice(&trans)?;
            cuda.best_quat.copy_from_slice(&quats)?;
            if !torsions.is_empty() {
                cuda.best_torsions.copy_from_slice(&torsions)?;
            }
            cuda.stream.synchronize()?;
            self.active_chains = nchains;
            Ok(t0.elapsed().as_secs_f64() * 1000.0)
        }
        #[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
        {
            let _ = (initial_poses, specs);
            Err(CudaError::DriverLibraryUnavailable)
        }
    }

    /// Launch one bounded GPU-resident MC chunk asynchronously on this workspace's
    /// dedicated CUDA stream. Call [`Self::finish_chunk`] to synchronize and collect
    /// host snapshots.
    pub fn launch_chunk<'grid>(
        &mut self,
        grid: &'grid GpuReceptorGrid,
        options: McChunkOptions,
    ) -> Result<PendingMcChunk<'grid>, CudaError> {
        #[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
        options.validate()?;
        #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
        {
            if self.cuda.as_ref().is_some_and(|c| c.repulsion.is_some()) {
                options.validate_attempts(steric::MAX_ATTEMPTS)?;
            } else {
                options.validate()?;
            }
            use std::{sync::Arc, time::Instant};
            if self.poisoned {
                return Err(CudaError::InvalidInput(
                    "MC workspace is poisoned after a failed stream synchronization",
                ));
            }
            if self.in_flight {
                return Err(CudaError::InvalidInput(
                    "MC workspace already has a chunk in flight",
                ));
            }
            if self.active_chains == 0 {
                return Err(CudaError::InvalidInput(
                    "call init_chains before launching run_chunk",
                ));
            }
            if grid.profile() != self.profile {
                return Err(CudaError::InvalidInput(
                    "grid scoring profile differs from the MC workspace profile",
                ));
            }
            if grid.build_weights().is_some_and(|w| w != self.weights_host) {
                return Err(CudaError::InvalidInput(
                    "MC workspace weights differ from the weights the grid was built with",
                ));
            }
            if grid.grid_id() != self.grid_id {
                return Err(CudaError::InvalidInput(
                    "MC workspace is bound to a different receptor grid; reinitialize for a new grid",
                ));
            }
            if !Arc::ptr_eq(&self.context, grid.context()) {
                return Err(CudaError::InvalidInput(
                    "grid belongs to a different CUDA context than MC workspace",
                ));
            }
            self.context.ensure_submissions()?;

            let total_start = Instant::now();
            let mc_cfg = options.device_config(self.pivot_ref, self.profile);

            let cuda = self.cuda.as_mut().ok_or(CudaError::InvalidInput(
                "MC workspace is poisoned after a failed stream synchronization",
            ))?;
            let num_chains = self.active_chains as u32;
            if cuda.repulsion.is_some()
                && (options.optimizer != CudaLocalOptimizerVariant::Opt00Bfgs
                    || self.profile != CudaScoringProfile::Vina)
            {
                return Err(CudaError::InvalidInput("steric MC requires Vina opt00"));
            }
            cuda.kernel.select(cuda.warp_policy.select(
                cuda.device_shape,
                self.num_atoms,
                self.num_torsions,
                num_chains,
            ))?;
            // A driver error can surface after work has been enqueued.
            self.in_flight = true;
            let mut kernel_may_have_run = false;
            let mut enqueue = || -> Result<(crate::CudaEvent, crate::CudaEvent, f64), CudaError> {
                let htod_start = Instant::now();
                cuda.pinned_mc_cfg.as_mut_slice()?[0] = mc_cfg;
                cuda.mc_config
                    .copy_from_pinned_async(&cuda.pinned_mc_cfg, 1, &cuda.stream)?;
                let htod_ms = htod_start.elapsed().as_secs_f64() * 1000.0;
                let begin = crate::CudaEvent::create(Arc::clone(&self.context))?;
                let end = crate::CudaEvent::create(Arc::clone(&self.context))?;
                begin.record(&cuda.stream)?;
                let launch = cuda.kernel.launch_mc_chunk(
                    &cuda.stream,
                    cuda.grid.values(),
                    cuda.repulsion.as_ref().map(|g| g.values()),
                    cuda.observations.as_ref().filter(|log| log.enabled),
                    &mc_cfg,
                    cuda.grid.header(),
                    &cuda.atoms,
                    &cuda.joints,
                    &cuda.moving_atoms,
                    &cuda.pairs,
                    &cuda.weights,
                    &cuda.mc_config,
                    &cuda.chain_states,
                    &cuda.cur_trans,
                    &cuda.cur_quat,
                    &cuda.cur_torsions,
                    &cuda.best_trans,
                    &cuda.best_quat,
                    &cuda.best_torsions,
                    &cuda.trial_in_trans,
                    &cuda.trial_in_quat,
                    &cuda.trial_in_torsions,
                    &cuda.trial_out_trans,
                    &cuda.trial_out_quat,
                    &cuda.trial_out_torsions,
                    &cuda.trial_out_summary,
                    &cuda.work_coords,
                    &cuda.work_atom_grads,
                    &cuda.work_vecs,
                    &cuda.work_hessian,
                    self.num_atoms,
                    self.num_torsions,
                    self.num_pairs,
                    num_chains,
                    self.total_moving,
                );
                kernel_may_have_run = launch.is_ok()
                    || matches!(
                        launch,
                        Err(CudaError::DriverCallFailed {
                            fn_name: "cuLaunchKernel",
                            ..
                        })
                    );
                launch?;
                end.record(&cuda.stream)?;
                Ok((begin, end, htod_ms))
            };

            match enqueue() {
                Ok((begin, end, htod_ms)) => {
                    let end = std::rc::Rc::new(end);
                    let pending_end = std::rc::Rc::downgrade(&end);
                    cuda.timing_events = Some((begin, end));
                    self.launch_generation = self.launch_generation.wrapping_add(1);
                    Ok(PendingMcChunk {
                        workspace_id: self.workspace_id,
                        generation: self.launch_generation,
                        end: pending_end,
                        htod_ms,
                        total_start,
                        _grid: std::marker::PhantomData,
                    })
                }
                Err(err) => {
                    self.in_flight = !cuda.stream.drain();
                    self.poisoned = self.in_flight || kernel_may_have_run;
                    Err(err)
                }
            }
        }
        #[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
        {
            let _ = grid;
            Err(CudaError::DriverLibraryUnavailable)
        }
    }

    /// Synchronize an in-flight chunk launched with [`Self::launch_chunk`] and collect host snapshots.
    pub fn finish_chunk(
        &mut self,
        pending: PendingMcChunk<'_>,
    ) -> Result<McChunkResult, CudaError> {
        #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
        {
            use std::time::Instant;
            if self.poisoned {
                return Err(CudaError::InvalidInput(
                    "MC workspace is poisoned after a failed stream synchronization",
                ));
            }
            if pending.workspace_id != self.workspace_id {
                return Err(CudaError::InvalidInput(
                    "PendingMcChunk does not match this MC workspace",
                ));
            }
            if pending.generation != self.launch_generation {
                return Err(CudaError::InvalidInput(
                    "PendingMcChunk belongs to a stale or aborted launch generation",
                ));
            }
            if !self.in_flight {
                return Err(CudaError::InvalidInput(
                    "MC workspace has no chunk currently in flight",
                ));
            }
            self.context.ensure_submissions()?;
            let n = self.active_chains;
            let nt = self.num_torsions as usize;
            let tor_len = n * nt;
            let total_start = pending.total_start;
            let htod_ms = pending.htod_ms;

            let cuda = self.cuda.as_mut().ok_or(CudaError::InvalidInput(
                "MC workspace is poisoned after a failed stream synchronization",
            ))?;
            let (begin, end) = cuda.timing_events.take().expect("active chunk owns events");
            if let Err(err) = end.synchronize() {
                self.in_flight = !cuda.stream.drain();
                self.poisoned = true;
                return Err(err);
            }
            let mut finish_io = || -> Result<(f64, f64), CudaError> {
                let kernel_ms = f64::from(begin.elapsed_ms(&end)?);
                let dtoh_start = Instant::now();
                cuda.chain_states
                    .copy_to_pinned_async(&mut cuda.pinned_states, n, &cuda.stream)?;
                cuda.cur_trans
                    .copy_to_pinned_async(&mut cuda.pinned_cur_t, n, &cuda.stream)?;
                cuda.cur_quat
                    .copy_to_pinned_async(&mut cuda.pinned_cur_q, n, &cuda.stream)?;
                cuda.cur_torsions.copy_to_pinned_async(
                    &mut cuda.pinned_cur_tor,
                    tor_len,
                    &cuda.stream,
                )?;
                cuda.best_trans
                    .copy_to_pinned_async(&mut cuda.pinned_best_t, n, &cuda.stream)?;
                cuda.best_quat
                    .copy_to_pinned_async(&mut cuda.pinned_best_q, n, &cuda.stream)?;
                cuda.best_torsions.copy_to_pinned_async(
                    &mut cuda.pinned_best_tor,
                    tor_len,
                    &cuda.stream,
                )?;
                cuda.stream.synchronize()?;
                Ok((kernel_ms, dtoh_start.elapsed().as_secs_f64() * 1000.0))
            };

            let (kernel_ms, dtoh_ms) = match finish_io() {
                Ok(times) => {
                    self.in_flight = false;
                    times
                }
                Err(err) => {
                    self.in_flight = !cuda.stream.drain();
                    self.poisoned = true;
                    return Err(err);
                }
            };

            let host_states = &cuda.pinned_states.as_slice()?[..n];
            let host_cur_t = &cuda.pinned_cur_t.as_slice()?[..n];
            let host_cur_q = &cuda.pinned_cur_q.as_slice()?[..n];
            let host_cur_tor = &cuda.pinned_cur_tor.as_slice()?[..tor_len];
            let host_best_t = &cuda.pinned_best_t.as_slice()?[..n];
            let host_best_q = &cuda.pinned_best_q.as_slice()?[..n];
            let host_best_tor = &cuda.pinned_best_tor.as_slice()?[..tor_len];

            let mut chains = Vec::with_capacity(n);
            let mut best_feasible_chain: Option<usize> = None;
            let mut total_evaluations = 0u64;
            let mut total_iterations = 0u64;

            for i in 0..n {
                let st = host_states[i];
                total_evaluations += u64::from(st.total_evaluations);
                total_iterations += u64::from(st.total_iterations);
                let rankable =
                    cuda.repulsion.is_none() || steric::GpuStericEpoch::lambda(i) == Some(1.0);
                if rankable && st.has_best != 0 && st.best_feasible != 0 {
                    let replace = match best_feasible_chain {
                        None => true,
                        Some(prev) => st.best_total_energy < host_states[prev].best_total_energy,
                    };
                    if replace {
                        best_feasible_chain = Some(i);
                    }
                }
                let tor_slice = |buf: &[f32]| {
                    if nt == 0 {
                        Vec::new()
                    } else {
                        buf[i * nt..(i + 1) * nt].to_vec()
                    }
                };
                chains.push(McChainSnapshot {
                    state: st,
                    cur_pose: LocalOptPoseF32 {
                        translation: [host_cur_t[i].x, host_cur_t[i].y, host_cur_t[i].z],
                        orientation: [
                            host_cur_q[i].w,
                            host_cur_q[i].x,
                            host_cur_q[i].y,
                            host_cur_q[i].z,
                        ],
                        torsions: tor_slice(host_cur_tor),
                    },
                    best_pose: LocalOptPoseF32 {
                        translation: [host_best_t[i].x, host_best_t[i].y, host_best_t[i].z],
                        orientation: [
                            host_best_q[i].w,
                            host_best_q[i].x,
                            host_best_q[i].y,
                            host_best_q[i].z,
                        ],
                        torsions: tor_slice(host_best_tor),
                    },
                });
            }

            Ok(McChunkResult {
                chains,
                best_feasible_chain,
                total_evaluations,
                total_iterations,
                htod_ms,
                kernel_ms,
                dtoh_ms,
                total_ms: total_start.elapsed().as_secs_f64() * 1000.0,
            })
        }
        #[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
        {
            let _ = pending;
            Err(CudaError::DriverLibraryUnavailable)
        }
    }

    /// Synchronize the stream and invalidate the current [`PendingMcChunk`] generation.
    /// This also works if the handle was dropped or forgotten.
    pub fn abort_in_flight(&mut self) -> Result<(), CudaError> {
        #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
        {
            if self.poisoned {
                return Err(CudaError::InvalidInput(
                    "MC workspace is poisoned after a failed stream synchronization",
                ));
            }
            self.launch_generation = self.launch_generation.wrapping_add(1);
            if self.in_flight {
                let cuda = self.cuda.as_mut().ok_or(CudaError::InvalidInput(
                    "MC workspace is poisoned after a failed stream synchronization",
                ))?;
                let wait = cuda.stream.synchronize();
                cuda.timing_events = None;
                match wait {
                    Ok(()) => {
                        self.in_flight = false;
                    }
                    Err(err) => {
                        self.in_flight = !cuda.stream.drain();
                        self.poisoned = true;
                        return Err(err);
                    }
                }
            }
            Ok(())
        }
        #[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
        {
            Ok(())
        }
    }

    /// Execute one bounded GPU-resident MC chunk on the chains initialized via [`Self::init_chains`].
    ///
    /// Resident chain states (`cur_*`, `best_*`, `chain_states`) remain on device so consecutive
    /// `run_chunk` calls continue seamlessly across chunk boundaries.
    pub fn run_chunk(
        &mut self,
        grid: &GpuReceptorGrid,
        options: McChunkOptions,
    ) -> Result<McChunkResult, CudaError> {
        let pending = self.launch_chunk(grid, options)?;
        self.finish_chunk(pending)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{align_of, offset_of, size_of};

    #[test]
    fn mc_warp_override_accepts_only_documented_values() {
        use std::ffi::OsStr;

        assert_eq!(McWarpPolicy::parse(None), Ok(McWarpPolicy::Auto));
        for (value, mode) in [
            ("legacy", McChunkMode::Legacy),
            ("1", McChunkMode::Warp1),
            ("2", McChunkMode::Warp2),
            ("4", McChunkMode::Warp4),
            ("8", McChunkMode::Warp8),
        ] {
            assert_eq!(
                McWarpPolicy::parse(Some(OsStr::new(value))),
                Ok(McWarpPolicy::Fixed(mode))
            );
        }
        for value in ["", "0", "3", "16", "auto", "Legacy", " 1"] {
            assert!(matches!(
                McWarpPolicy::parse(Some(OsStr::new(value))),
                Err(CudaError::InvalidInput(_))
            ));
        }
        #[cfg(unix)]
        {
            use std::os::unix::ffi::OsStrExt;
            assert!(matches!(
                McWarpPolicy::parse(Some(OsStr::from_bytes(&[0xff]))),
                Err(CudaError::InvalidInput(_))
            ));
        }
    }

    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    #[test]
    fn mc_auto_warps_use_active_chains_and_blackwell_sm_count() {
        let auto = McWarpPolicy::Auto;
        let device = (12, 100);
        assert_eq!(auto.select(device, 32, 8, 1), McChunkMode::Warp2);
        assert_eq!(auto.select(device, 32, 8, 396), McChunkMode::Warp2);
        assert_eq!(auto.select(device, 32, 8, 397), McChunkMode::Legacy);
        assert_eq!(auto.select(device, 64, 8, 396), McChunkMode::Warp2);
        assert_eq!(auto.select(device, 65, 8, 396), McChunkMode::Legacy);
        assert_eq!(auto.select(device, 32, 8, 0), McChunkMode::Legacy);
        assert_eq!(auto.select(device, 31, 8, 8), McChunkMode::Legacy);
        assert_eq!(auto.select(device, 32, 7, 8), McChunkMode::Legacy);
        assert_eq!(auto.select((12, 2), 32, 8, 8), McChunkMode::Legacy);
        assert_eq!(auto.select((12, 0), 32, 8, 8), McChunkMode::Legacy);
        assert_eq!(auto.select((9, 100), 32, 8, 8), McChunkMode::Legacy);
        assert_eq!(auto.select((13, 100), 32, 8, 8), McChunkMode::Legacy);
        assert_eq!(
            McWarpPolicy::Fixed(McChunkMode::Legacy).select(device, 32, 8, 8),
            McChunkMode::Legacy
        );
        assert_eq!(
            McWarpPolicy::Fixed(McChunkMode::Warp8).select((9, 100), 1, 0, 8),
            McChunkMode::Warp8
        );
    }

    #[test]
    fn mc_abi_layouts_match_device_crate() {
        assert_eq!(
            (size_of::<FdMcConfigF32>(), align_of::<FdMcConfigF32>()),
            (124, 4)
        );
        assert_eq!(offset_of!(FdMcConfigF32, temperature_energy), 80);
        assert_eq!(offset_of!(FdMcConfigF32, optimizer_variant), 112);
        assert_eq!(offset_of!(FdMcConfigF32, chunk_steps), 116);
        assert_eq!(offset_of!(FdMcConfigF32, max_init_attempts), 120);

        assert_eq!(
            (
                size_of::<FdMcChainStateF32>(),
                align_of::<FdMcChainStateF32>()
            ),
            (120, 8)
        );
        assert_eq!(offset_of!(FdMcChainStateF32, rng_inc), 8);
        assert_eq!(offset_of!(FdMcChainStateF32, cur_total_energy), 16);
        assert_eq!(offset_of!(FdMcChainStateF32, best_total_energy), 40);
        assert_eq!(offset_of!(FdMcChainStateF32, initialized), 60);
        assert_eq!(offset_of!(FdMcChainStateF32, remaining_evals), 104);
        assert_eq!(offset_of!(FdMcChainStateF32, budget_exhausted), 116);
    }

    #[test]
    fn mc_options_reject_invalid_parameters() {
        let mut opts = McChunkOptions::default();
        assert!(opts.validate().is_ok());

        opts.optimizer = CudaLocalOptimizerVariant::Opt02CautiousLbfgs;
        assert!(matches!(opts.validate(), Err(CudaError::InvalidInput(_))));

        opts = McChunkOptions::default();
        opts.temperature_energy = -0.1;
        assert!(matches!(opts.validate(), Err(CudaError::InvalidInput(_))));

        opts = McChunkOptions::default();
        opts.prob_translation = 0.0;
        opts.prob_rotation = 0.0;
        assert!(matches!(opts.validate(), Err(CudaError::InvalidInput(_))));
    }

    #[test]
    fn chain_init_spec_validation_rejects_empty_and_mismatched_lengths() {
        let a = ChainInitSpec {
            seed: 42,
            ligand_identity_hash: 0x1234,
            logical_chain_id: 0,
            eval_budget: Some(100),
        };
        let mut b = a;
        b.seed = 43;
        assert_ne!(a, b);
        assert_eq!(
            derive_chain_rng_seed(a.seed, a.ligand_identity_hash, a.logical_chain_id),
            derive_chain_rng_seed(42, 0x1234, 0)
        );
        assert_ne!(
            derive_chain_rng_seed(a.seed, a.ligand_identity_hash, a.logical_chain_id),
            derive_chain_rng_seed(b.seed, b.ligand_identity_hash, b.logical_chain_id)
        );
    }

    fn synthetic_chunk(chains: usize, torsions: usize) -> McChunkResult {
        let pose = LocalOptPoseF32 {
            translation: [0.0; 3],
            orientation: [1.0, 0.0, 0.0, 0.0],
            torsions: vec![0.0; torsions],
        };
        let chain = McChainSnapshot {
            state: FdMcChainStateF32::default(),
            cur_pose: pose.clone(),
            best_pose: pose,
        };
        McChunkResult {
            chains: vec![chain; chains],
            best_feasible_chain: None,
            total_evaluations: 0,
            total_iterations: 0,
            htod_ms: 0.0,
            kernel_ms: 0.0,
            dtoh_ms: 0.0,
            total_ms: 0.0,
        }
    }

    #[test]
    fn successful_buffer_traffic_matches_independent_size_oracle() {
        // Oracle uses literal ABI sizes: state 120 B, vec3 16 B, vec4 16 B, f32 4 B, config 124 B.
        let cfg = 124u64;
        assert_eq!(size_of::<FdMcChainStateF32>(), 120);
        for (n, nt) in [(1usize, 0usize), (3, 0), (3, 5), (1, 1)] {
            let t = synthetic_chunk(n, nt).successful_buffer_traffic().unwrap();
            let (n, nt) = (n as u64, nt as u64);
            let tor = if nt == 0 { 0 } else { 2 * n * nt * 4 };
            assert_eq!(t.htod_copies, 1);
            assert_eq!(t.htod_bytes, cfg);
            assert_eq!(t.dtoh_copies, if nt == 0 { 5 } else { 7 });
            assert_eq!(t.dtoh_bytes, n * (120 + 2 * 16 + 2 * 16) + tor);
        }
    }

    #[test]
    fn successful_buffer_traffic_rejects_unaccountable_results() {
        assert!(synthetic_chunk(0, 0).successful_buffer_traffic().is_err());
        let mut ragged = synthetic_chunk(2, 3);
        ragged.chains[1].best_pose.torsions.pop();
        assert!(matches!(
            ragged.successful_buffer_traffic(),
            Err(CudaError::InvalidInput(_))
        ));
        let mut cur = synthetic_chunk(2, 3);
        cur.chains[0].cur_pose.torsions.clear();
        assert!(cur.successful_buffer_traffic().is_err());
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn buffer_traffic_rejects_size_overflow() {
        // Overflow in turn: torsion element count, one array's bytes, summed bytes.
        for (n, nt) in [(usize::MAX, 2), (usize::MAX, 0), (usize::MAX / 120, 0)] {
            assert_eq!(
                McChunkBufferTraffic::for_shape(n, nt),
                Err(CudaError::InvalidInput("MC chunk traffic size overflow")),
                "{n} chains, {nt} torsions"
            );
        }
    }

    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    fn live_mc_fixture(
        session: &crate::CudaSession,
    ) -> (GpuReceptorGrid, LocalOptLigandDesc, LocalOptPoseF32) {
        use crate::FdGridHeaderF32;
        let profile = CudaScoringProfile::Vina;
        let weights = profile.default_weights();
        let header = FdGridHeaderF32 {
            origin_x: 0.0,
            origin_y: 0.0,
            origin_z: 0.0,
            spacing: 1.0,
            nx: 3,
            ny: 3,
            nz: 3,
            num_types: 19,
            box_min_x: 0.0,
            box_min_y: 0.0,
            box_min_z: 0.0,
            box_max_x: 2.0,
            box_max_y: 2.0,
            box_max_z: 2.0,
            penalty_stiffness: 1.0,
        };
        let (grid, _) = session
            .build_grid_on_device_rust(
                header,
                &[profile.xs_site(0, [1.0, 1.0, 1.0]).unwrap()],
                weights,
                profile,
            )
            .unwrap();
        let ligand = LocalOptLigandDesc {
            atoms: vec![FdLocalOptAtomF32 {
                ref_x: 0.0,
                ref_y: 0.0,
                ref_z: 0.0,
                radius: profile.xs_radius(0).unwrap(),
                type_id: 0,
                flags: CudaScoringProfile::xs_flags(0).unwrap(),
                _pad0: 0,
                _pad1: 0,
            }],
            pivot_ref: [0.0, 0.0, 0.0],
            joints: vec![],
            intra_pairs: vec![],
        };
        let pose = LocalOptPoseF32 {
            translation: [1.0, 1.0, 1.0],
            orientation: [1.0, 0.0, 0.0, 0.0],
            torsions: vec![],
        };
        (grid, ligand, pose)
    }

    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    #[test]
    #[ignore = "requires live NVIDIA GPU and libcuda.so.1"]
    fn live_mc_failed_initialization_respects_each_budget_and_retry_limit() {
        let session = crate::CudaSession::new(0).unwrap();
        let (grid, mut ligand, pose) = live_mc_fixture(&session);
        // The coincident pair stays singular after every rigid mutation.
        ligand.atoms.push(ligand.atoms[0]);
        ligand.intra_pairs.push(FdIntraPairU32 {
            atom_a: 0,
            atom_b: 1,
        });
        let budgets = [0, 2, 7];
        let specs = budgets.map(|budget| ChainInitSpec {
            seed: 42,
            ligand_identity_hash: 17,
            logical_chain_id: budget as usize,
            eval_budget: Some(budget),
        });
        let mut ws = GpuMcWorkspace::with_warp_policy(
            &grid,
            &ligand,
            grid.profile().default_weights(),
            specs.len(),
            McWarpPolicy::Fixed(McChunkMode::Warp4),
        )
        .unwrap();
        for attempts in [1, 4] {
            ws.init_chains_with_specs(&vec![pose.clone(); specs.len()], &specs)
                .unwrap();
            for steps in [0, 3] {
                let out = ws
                    .run_chunk(
                        &grid,
                        McChunkOptions {
                            chunk_steps: steps,
                            max_init_attempts: attempts,
                            ..McChunkOptions::default()
                        },
                    )
                    .unwrap();
                for (chain, budget) in out.chains.iter().zip(budgets) {
                    let st = chain.state;
                    let used = budget.min(attempts);
                    assert_eq!(st.initialized, 2);
                    assert_eq!(st.has_best, 0);
                    assert_eq!(st.total_evaluations, used);
                    assert_eq!(st.proposals_rejected_local, used);
                    assert_eq!(st.proposals_attempted, 0);
                    assert_eq!(st.remaining_evals, budget - used);
                    assert_eq!(st.budget_exhausted, u32::from(used == budget));
                }
            }
        }
    }

    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    #[test]
    #[ignore = "requires live NVIDIA GPU and libcuda.so.1"]
    fn live_mc_workspace_drains_in_flight_on_drop_and_respects_stop_submissions() {
        let session = crate::CudaSession::new(0).unwrap();
        let (grid, ligand, pose) = live_mc_fixture(&session);
        let weights = grid.profile().default_weights();
        let legacy = McWarpPolicy::Fixed(McChunkMode::Legacy);
        let mut ws = GpuMcWorkspace::with_warp_policy(&grid, &ligand, weights, 1, legacy).unwrap();
        ws.init_chains(std::slice::from_ref(&pose), 42, 1, None)
            .unwrap();

        // Force launch validation to fail after the upload and begin event have been queued.
        ws.active_chains = 2;
        assert_eq!(
            ws.launch_chunk(&grid, McChunkOptions::default())
                .unwrap_err(),
            CudaError::InvalidInput("invalid mc chunk launch buffers or contexts"),
        );
        assert!(!ws.in_flight);
        assert!(!ws.poisoned);
        assert_eq!(ws.launch_generation, 0);
        ws.active_chains = 1;
        let pending = ws.launch_chunk(&grid, McChunkOptions::default()).unwrap();
        drop(ws);
        drop(pending);
        assert!(grid.context().ensure_submissions().is_ok());

        let mut ws2 = GpuMcWorkspace::with_warp_policy(&grid, &ligand, weights, 1, legacy).unwrap();
        ws2.init_chains(&[pose], 43, 1, None).unwrap();
        grid.context().stop_submissions();
        assert_eq!(
            ws2.launch_chunk(&grid, McChunkOptions::default())
                .unwrap_err(),
            grid.context().ensure_submissions().unwrap_err(),
        );
        assert!(!ws2.in_flight);
        assert!(!ws2.poisoned);
        assert_eq!(ws2.launch_generation, 0);
        let cuda = ws2.cuda.as_ref().unwrap();
        assert!(cuda.pinned_mc_cfg.as_slice().is_err());

        // Cleanup can still synchronize after the context stops accepting submissions.
        ws2.poisoned = true;
        drop(ws2);
        assert!(grid.context().synchronize().is_ok());
    }

    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    #[test]
    #[ignore = "requires live NVIDIA GPU and PTX containing fd_vina_mc_chunk_warp_f32"]
    fn live_mc_warp_modes_preserve_bitwise_chain_snapshots() {
        fn state_bits(mut state: FdMcChainStateF32) -> (FdMcChainStateF32, [u32; 11]) {
            let energies = [
                &mut state.cur_total_energy,
                &mut state.cur_inter_energy,
                &mut state.cur_intra_energy,
                &mut state.cur_box_penalty,
                &mut state.cur_max_box_violation,
                &mut state.cur_grad_norm,
                &mut state.best_total_energy,
                &mut state.best_inter_energy,
                &mut state.best_intra_energy,
                &mut state.best_box_penalty,
                &mut state.best_max_box_violation,
            ]
            .map(|value| std::mem::take(value).to_bits());
            (state, energies)
        }

        fn pose_bits(pose: &LocalOptPoseF32) -> Vec<u32> {
            pose.translation
                .iter()
                .chain(&pose.orientation)
                .chain(&pose.torsions)
                .map(|x| x.to_bits())
                .collect()
        }

        let session = crate::CudaSession::new(0).unwrap();
        let (grid, mut ligand, pose) = live_mc_fixture(&session);
        steric::check_device(&session, grid.grid_header(), &ligand, &pose);
        let weights = grid.profile().default_weights();
        let atom = ligand.atoms[0];
        // Nine active chains exercise a partial final block for the multi-warp modes.
        let active_chains = 9;
        for (num_atoms, num_torsions) in [(1, 0), (64, 8), (65, 8)] {
            ligand.atoms = (0..num_atoms)
                .map(|i| FdLocalOptAtomF32 {
                    ref_x: (i % 5) as f32 * 0.16,
                    ref_y: (i % 3) as f32 * 0.23,
                    ref_z: (i % 4) as f32 * 0.18,
                    ..atom
                })
                .collect();
            ligand.joints = (0..num_torsions)
                .map(|i| crate::TorsionJointDesc {
                    parent_atom: i,
                    child_atom: i + 1,
                    moving_atoms: (i + 1..num_atoms).collect(),
                })
                .collect();
            ligand.intra_pairs = if num_atoms == 64 {
                // One nonzero pair reaches the shared gradient atomics without
                // introducing ordering differences between competing updates.
                vec![FdIntraPairU32 {
                    atom_a: 0,
                    atom_b: 9,
                }]
            } else {
                Vec::new()
            };
            let poses: Vec<_> = (0..active_chains)
                .map(|i| LocalOptPoseF32 {
                    translation: [0.5 + i as f32 * 0.08, 0.8, 0.9],
                    torsions: vec![0.04 * i as f32; num_torsions as usize],
                    ..pose.clone()
                })
                .collect();
            if num_atoms == 64 {
                steric::check_observed_torsions(&session, grid.grid_header(), &ligand, &poses);
            }
            let run = |mode, optimizer| {
                let mut ws = GpuMcWorkspace::with_warp_policy(
                    &grid,
                    &ligand,
                    weights,
                    active_chains + 3,
                    McWarpPolicy::Fixed(mode),
                )
                .unwrap();
                ws.init_chains(&poses, 42, 1234, Some(1024)).unwrap();
                let options = McChunkOptions {
                    optimizer,
                    local_opt: LocalOptOptions {
                        max_evaluations: 16,
                        ..LocalOptOptions::default()
                    },
                    chunk_steps: 2,
                    ..McChunkOptions::default()
                };
                // Successful wrapper submissions only (not PCIe observation); setup is
                // discarded and each chunk's tally is taken right after its run_chunk.
                let _ = crate::driver::copy_trace::take();
                let mut traces = Vec::new();
                let mut run_chunk = || {
                    let result = ws.run_chunk(&grid, options).unwrap();
                    traces.push(crate::driver::copy_trace::take());
                    result
                };
                let chunks = [run_chunk(), run_chunk()];
                // Literal bytes for 9 active chains; all 12 slots would give 2208 and 2976.
                let (dtoh_bytes, dtoh_copies) = if num_torsions == 0 {
                    (1656, 5)
                } else {
                    (2232, 7)
                };
                for (chunk, (result, trace)) in chunks.iter().zip(&traces).enumerate() {
                    let expected = McChunkBufferTraffic {
                        htod_bytes: 124,
                        htod_copies: 1,
                        dtoh_bytes,
                        dtoh_copies,
                    };
                    assert_eq!(
                        *trace,
                        crate::driver::copy_trace::CopyTrace {
                            async_htod_bytes: expected.htod_bytes,
                            async_htod_copies: expected.htod_copies,
                            async_dtoh_bytes: expected.dtoh_bytes,
                            async_dtoh_copies: expected.dtoh_copies,
                            sync_htod_bytes: 0,
                            sync_dtoh_bytes: 0,
                            sync_htod_copies: 0,
                            sync_dtoh_copies: 0,
                        },
                        "{mode:?} {optimizer:?}, {num_atoms} atoms, {num_torsions} torsions, chunk {chunk}"
                    );
                    assert_eq!(
                        result.successful_buffer_traffic(),
                        Ok(expected),
                        "{mode:?} {optimizer:?}, {num_atoms} atoms, {num_torsions} torsions, chunk {chunk}"
                    );
                }
                chunks
            };
            for optimizer in [
                CudaLocalOptimizerVariant::Opt00Bfgs,
                CudaLocalOptimizerVariant::Opt01Lbfgs,
            ] {
                let baseline = run(McChunkMode::Legacy, optimizer);
                assert!(baseline[0]
                    .chains
                    .iter()
                    .all(|chain| chain.state.proposals_attempted > 0));
                if num_atoms == 64 {
                    assert!(baseline[0]
                        .chains
                        .iter()
                        .all(|chain| chain.state.cur_intra_energy != 0.0));
                }
                for mode in [
                    McChunkMode::Warp1,
                    McChunkMode::Warp2,
                    McChunkMode::Warp4,
                    McChunkMode::Warp8,
                ] {
                    let actual = run(mode, optimizer);
                    for (chunk, (want, got)) in baseline.iter().zip(&actual).enumerate() {
                        assert_eq!(got.chains.len(), active_chains);
                        assert_eq!(got.best_feasible_chain, want.best_feasible_chain);
                        assert_eq!(got.total_evaluations, want.total_evaluations);
                        assert_eq!(got.total_iterations, want.total_iterations);
                        for (chain, (want, got)) in want.chains.iter().zip(&got.chains).enumerate()
                        {
                            let context = format!("{mode:?} {optimizer:?}, {num_atoms} atoms, {num_torsions} torsions, chunk {chunk}, chain {chain}");
                            assert_eq!(state_bits(got.state), state_bits(want.state), "{context}");
                            assert_eq!(
                                pose_bits(&got.cur_pose),
                                pose_bits(&want.cur_pose),
                                "{context}"
                            );
                            assert_eq!(
                                pose_bits(&got.best_pose),
                                pose_bits(&want.best_pose),
                                "{context}"
                            );
                        }
                    }
                }
            }
        }
    }
}
