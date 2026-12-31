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
        // The specialized Warp OPT00 loop indexes initialization attempts
        // and proposals together. Never let a wrapped count shorten the run.
        if self
            .max_init_attempts
            .checked_add(self.chunk_steps)
            .is_none()
        {
            return Err(CudaError::InvalidInput("MC chunk slot count overflow"));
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

#[cfg(any(test, all(target_os = "linux", target_pointer_width = "64")))]
fn snapshot_pose(
    t: FdVec3F32,
    q: FdVec4F32,
    angles: &[f32],
    previous: Option<&mut LocalOptPoseF32>,
) -> LocalOptPoseF32 {
    let mut torsions = previous
        .map(|p| std::mem::take(&mut p.torsions))
        .unwrap_or_default();
    torsions.clear();
    torsions.extend_from_slice(angles);
    LocalOptPoseF32 {
        translation: [t.x, t.y, t.z],
        orientation: [q.w, q.x, q.y, q.z],
        torsions,
    }
}

#[cfg(any(test, all(target_os = "linux", target_pointer_width = "64")))]
struct SnapshotPoses<'a> {
    translations: &'a [FdVec3F32],
    orientations: &'a [FdVec4F32],
    torsions: &'a [f32],
}

// The caller has synchronized the stream and borrowed all active host slices.
// Only now may the previous result surrender its storage. When `current` is
// `None`, the caller skipped the `cur_*` D2H copies and `cur_pose` is cleared.
#[cfg(test)]
#[inline]
fn decode_snapshots(
    states: &[FdMcChainStateF32],
    current: SnapshotPoses<'_>,
    best: SnapshotPoses<'_>,
    nt: usize,
    chains: Vec<McChainSnapshot>,
    rankable: impl Fn(usize) -> bool,
) -> (Vec<McChainSnapshot>, Option<usize>, u64, u64) {
    decode_snapshots_opt(states, Some(current), best, nt, chains, rankable)
}

#[cfg(any(test, all(target_os = "linux", target_pointer_width = "64")))]
#[inline]
fn decode_snapshots_opt(
    states: &[FdMcChainStateF32],
    current: Option<SnapshotPoses<'_>>,
    best: SnapshotPoses<'_>,
    nt: usize,
    mut chains: Vec<McChainSnapshot>,
    rankable: impl Fn(usize) -> bool,
) -> (Vec<McChainSnapshot>, Option<usize>, u64, u64) {
    chains.truncate(states.len());
    chains.reserve(states.len() - chains.len());
    let mut winner: Option<usize> = None;
    let mut best_energy = 0.0;
    let mut evaluations = 0u64;
    let mut iterations = 0u64;
    for (i, &st) in states.iter().enumerate() {
        evaluations += u64::from(st.total_evaluations);
        iterations += u64::from(st.total_iterations);
        if rankable(i)
            && st.has_best != 0
            && st.best_feasible != 0
            && (winner.is_none() || st.best_total_energy < best_energy)
        {
            winner = Some(i);
            best_energy = st.best_total_energy;
        }
        let range = i * nt..(i + 1) * nt;
        if let Some(chain) = chains.get_mut(i) {
            // Reuse both pose headers and their angle allocations in place.
            let update = |dst: &mut LocalOptPoseF32, poses: &SnapshotPoses<'_>| {
                let t = poses.translations[i];
                let q = poses.orientations[i];
                dst.translation = [t.x, t.y, t.z];
                dst.orientation = [q.w, q.x, q.y, q.z];
                let angles = &poses.torsions[range.clone()];
                if dst.torsions.len() == nt {
                    dst.torsions.copy_from_slice(angles);
                } else {
                    dst.torsions.clear();
                    dst.torsions.extend_from_slice(angles);
                }
            };
            chain.state = st;
            update(&mut chain.best_pose, &best);
            if let Some(poses) = &current {
                update(&mut chain.cur_pose, poses);
            } else {
                chain.cur_pose.translation = [0.0; 3];
                chain.cur_pose.orientation = [0.0; 4];
                chain.cur_pose.torsions.clear();
            }
        } else {
            let decode = |poses: &SnapshotPoses<'_>| {
                snapshot_pose(
                    poses.translations[i],
                    poses.orientations[i],
                    &poses.torsions[range.clone()],
                    None,
                )
            };
            chains.push(McChainSnapshot {
                state: st,
                cur_pose: current
                    .as_ref()
                    .map(decode)
                    .unwrap_or_else(|| LocalOptPoseF32 {
                        translation: [0.; 3],
                        orientation: [0.; 4],
                        torsions: Vec::new(),
                    }),
                best_pose: decode(&best),
            });
        }
    }
    (chains, winner, evaluations, iterations)
}

/// Termination classes of every device local solve recorded in cumulative
/// [`FdMcChainStateF32`] counters of the generic resident MC kernel.
///
/// The kernel runs at most `max_init_attempts` initialization solves and one
/// solve per proposal. A solve is `failed` when its status is not eligible or its
/// energy is non-finite (`proposals_rejected_local`, initialization included).
/// Eligible solves ending at the iteration or evaluation cap, including the
/// per-chain budget clamp, are `truncated`; the remaining eligible solves are
/// `converged`. OPT-00/OPT-01 cannot report `BestStateNotConverged`, so here
/// `converged` means the gradient tolerance was met. `infeasible` is a subset of
/// eligible solves. Host-side solves (for example steric restarts) are not
/// covered.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct McLocalSolveCounts {
    pub init_attempts: u64,
    pub init_failures: u64,
    pub proposal_solves: u64,
    pub proposal_failures: u64,
    pub converged: u64,
    pub truncated: u64,
    pub failed: u64,
    pub infeasible: u64,
}

impl McLocalSolveCounts {
    /// Every counted local solve; equals `converged + truncated + failed`.
    pub fn solves(&self) -> u64 {
        self.init_attempts + self.proposal_solves
    }

    /// Classify one chain, rejecting counters the kernel cannot produce for
    /// `max_init_attempts` instead of saturating them into a plausible split.
    pub fn from_chain_state(
        st: &FdMcChainStateF32,
        max_init_attempts: u32,
    ) -> Result<Self, CudaError> {
        const BAD: CudaError =
            CudaError::InvalidInput("resident MC chain counters are inconsistent");
        if !(1..=5).contains(&max_init_attempts) {
            return Err(CudaError::InvalidInput(
                "MC max_init_attempts must be in 1..=5",
            ));
        }
        let mc_decided = st
            .proposals_accepted_mc
            .checked_add(st.proposals_rejected_mc)
            .ok_or(BAD)?;
        let proposal_failures = st.proposals_attempted.checked_sub(mc_decided).ok_or(BAD)?;
        let init_failures = st
            .proposals_rejected_local
            .checked_sub(proposal_failures)
            .ok_or(BAD)?;
        let init_success = match st.initialized {
            0 | 2 => 0u32,
            1 => 1,
            _ => return Err(BAD),
        };
        let init_ok = match st.initialized {
            0 => init_failures == 0,
            1 => init_failures < max_init_attempts,
            _ => init_failures <= max_init_attempts,
        };
        // Truncated and infeasible solves are eligible, so they are bounded by
        // the successful initialization plus the MC-decided proposals.
        let eligible = u64::from(init_success) + u64::from(mc_decided);
        let truncated = u64::from(st.proposals_truncated_local);
        let infeasible = u64::from(st.proposals_infeasible);
        if !init_ok
            || (init_success == 0 && st.proposals_attempted != 0)
            || truncated > eligible
            || infeasible > eligible
        {
            return Err(BAD);
        }
        let init_attempts = u64::from(init_success) + u64::from(init_failures);
        Ok(Self {
            init_attempts,
            init_failures: u64::from(init_failures),
            proposal_solves: u64::from(st.proposals_attempted),
            proposal_failures: u64::from(proposal_failures),
            converged: eligible - truncated,
            truncated,
            failed: u64::from(st.proposals_rejected_local),
            infeasible,
        })
    }

    /// Validate a completed ordinary MC chunk, not a pre-launch or steric snapshot.
    pub fn from_terminal_chain_states<'a>(
        states: impl IntoIterator<Item = &'a FdMcChainStateF32>,
        max_init_attempts: u32,
    ) -> Result<Self, CudaError> {
        if !(1..=4).contains(&max_init_attempts) {
            return Err(CudaError::InvalidInput(
                "ordinary MC init cap must be in 1..=4",
            ));
        }
        let mut states = states.into_iter().peekable();
        if states.peek().is_none() {
            return Err(CudaError::InvalidInput("empty terminal MC readback"));
        }
        Self::sum_counts(states.map(|st| {
            let counts = Self::from_chain_state(st, max_init_attempts)?;
            let eligible = counts.converged + counts.truncated;
            let decisions = st.proposals_accepted_mc + st.proposals_rejected_mc;
            // Both MC kernels latch an initial best on success. They may
            // abandon initialization early only when the chain runs out of work.
            if !matches!(st.initialized, 1 | 2)
                || st.has_best != u32::from(st.initialized == 1)
                || st.proposal_index != st.proposals_attempted
                || st.best_feasible != u32::from(eligible > counts.infeasible)
                || st.best_step > st.proposal_index
                || (decisions == 0 && st.best_step != 0)
                || st.total_evaluations.checked_add(st.remaining_evals).is_none()
                // A zero allocation cannot start even a failed solve. With
                // positive quota a setup failure can still cost zero.
                || (st.remaining_evals == 0 && st.total_evaluations == 0 && counts.init_attempts != 0)
                // Each eligible solve and any solve reaching an iteration
                // must first have evaluated its starting pose.
                || u64::from(st.total_evaluations)
                    < u64::from(st.total_iterations) + eligible.max(u64::from(st.total_iterations != 0))
                || st.budget_exhausted != u32::from(st.remaining_evals == 0)
                || (st.initialized == 2
                    && counts.init_failures < u64::from(max_init_attempts)
                    && st.remaining_evals != 0)
            {
                return Err(CudaError::InvalidInput(
                    "inconsistent terminal MC chain state",
                ));
            }
            Ok(counts)
        }))
    }

    /// Classify and sum chains with checked totals.
    pub fn from_chain_states<'a>(
        states: impl IntoIterator<Item = &'a FdMcChainStateF32>,
        max_init_attempts: u32,
    ) -> Result<Self, CudaError> {
        Self::sum_counts(
            states
                .into_iter()
                .map(|st| Self::from_chain_state(st, max_init_attempts)),
        )
    }

    fn sum_counts(
        counts: impl Iterator<Item = Result<Self, CudaError>>,
    ) -> Result<Self, CudaError> {
        const OVERFLOW: CudaError = CudaError::InvalidInput("MC local solve count overflow");
        let mut total = Self::default();
        for item in counts {
            let c = item?;
            for (sum, add) in [
                (&mut total.init_attempts, c.init_attempts),
                (&mut total.init_failures, c.init_failures),
                (&mut total.proposal_solves, c.proposal_solves),
                (&mut total.proposal_failures, c.proposal_failures),
                (&mut total.converged, c.converged),
                (&mut total.truncated, c.truncated),
                (&mut total.failed, c.failed),
                (&mut total.infeasible, c.infeasible),
            ] {
                *sum = sum.checked_add(add).ok_or(OVERFLOW)?;
            }
        }
        Ok(total)
    }
}

/// Host wall intervals within one successful resident snapshot collection.
/// These are not CUDA event durations or measurements of device idle time.
#[derive(Debug, Default, Clone, Copy)]
pub struct McFinishProfile {
    /// Time inside the existing stream synchronization call only.
    pub stream_sync: std::time::Duration,
    /// Reading completed pinned buffers and constructing host chain snapshots.
    pub snapshot_decode: std::time::Duration,
}

/// Aggregate result and timings of one resident MC chunk invocation.
#[derive(Debug, Clone)]
pub struct McChunkResult {
    /// False for best-only snapshots; current poses are then placeholders.
    pub include_current: bool,
    pub chains: Vec<McChainSnapshot>,
    pub best_feasible_chain: Option<usize>,
    pub total_evaluations: u64,
    pub total_iterations: u64,
    pub htod_ms: f64,
    pub kernel_ms: f64,
    /// CUDA event interval from kernel completion through the pinned snapshot copies.
    pub dtoh_ms: f64,
    pub total_ms: f64,
}

/// Payload bytes and non-empty copy calls of one successful
/// [`GpuMcWorkspace::launch_chunk`] + [`GpuMcWorkspace::finish_chunk`] pair.
///
/// Derived arithmetically from a result's snapshot shape (see
/// [`McChunkResult::successful_buffer_traffic`]), not read from driver counters.
/// Counts only the per-chunk config upload and up to seven state/pose downloads;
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
    /// H2D is the single [`FdMcConfigF32`] copy. D2H is chain states, best pose
    /// and, when `include_current`, current pose. Each pose contributes translation,
    /// orientation for the active chains and torsions
    /// (`chains * torsions` elements each, skipped when zero because the driver returns
    /// early). Failed operations produce no result, so none is inferred. Because the
    /// result type is public, shape is validated (non-empty, uniform torsion count);
    /// a hand-built result is only as trustworthy as its shape. Launch and
    /// synchronization counts are not reported. Time fields remain separate:
    /// `htod_ms` is CPU enqueue time, `kernel_ms` is device event time and `dtoh_ms`
    /// is the subsequent device event interval through the last snapshot copy.
    pub fn successful_buffer_traffic(&self) -> Result<McChunkBufferTraffic, CudaError> {
        let n = self.chains.len();
        let first = self.chains.first().ok_or(CudaError::InvalidInput(
            "MC chunk result has no chains to account",
        ))?;
        let nt = first.best_pose.torsions.len();
        let current_nt = if self.include_current { nt } else { 0 };
        if self
            .chains
            .iter()
            .any(|c| c.cur_pose.torsions.len() != current_nt || c.best_pose.torsions.len() != nt)
        {
            return Err(CudaError::InvalidInput(
                "MC chunk result has inconsistent torsion counts",
            ));
        }
        McChunkBufferTraffic::for_shape(n, nt, self.include_current)
    }
}

impl McChunkBufferTraffic {
    fn for_shape(n: usize, nt: usize, include_current: bool) -> Result<Self, CudaError> {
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
        let count = if include_current { arrays.len() } else { 4 };
        for &(len, elem) in &arrays[..count] {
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
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    include_current: bool,
    _grid: std::marker::PhantomData<&'grid GpuReceptorGrid>,
}

impl PendingMcChunk<'_> {
    /// Nonblocking scheduling hint for the snapshot event, not permission to
    /// access staging memory or recycle the slot. Always finish or drain it.
    pub fn snapshot_ready(&self) -> Result<bool, CudaError> {
        #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
        return self
            .end
            .upgrade()
            .ok_or(CudaError::InvalidInput("expired MC snapshot event"))?
            .ready();
        #[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
        Err(CudaError::DriverLibraryUnavailable)
    }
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

/// Private resident MC policy bit for ordered intramolecular pair gradients.
/// [`LocalOptVariantParams::validate`] rejects it in any caller-supplied
/// history, so only [`GpuMcWorkspace::launch_ordered_chunk`] and its staged
/// variant can set it.
pub(crate) const ORDERED_PAIR_FLAG: u32 = 1 << 30;

/// Floats of deferred ordered pair-gradient staging for `chains` chains of
/// `pairs` intramolecular pairs: three coalesced planes (x, y, z) of `pairs`
/// per chain, never fewer than one element so the allocation is always
/// addressable. Monotone in both arguments, so a workspace sized from the
/// immutable `max_chains` and pair capacity also covers every rebound ligand
/// and every smaller active chain count.
pub(crate) fn ordered_pair_stage_elements(chains: usize, pairs: usize) -> Option<usize> {
    Some(chains.checked_mul(3)?.checked_mul(pairs)?.max(1))
}

/// Words of the ordered torsion plan for `torsions` joints moving
/// `total_moving` atoms in all. Monotone in both arguments.
pub(crate) fn torsion_plan_words(torsions: usize, total_moving: usize) -> Option<usize> {
    total_moving
        .checked_mul(2)?
        .checked_add(torsions)?
        .checked_add(1)
}

/// A joint without moving atoms must still validate its angle and axis at
/// its original position. A zero round count selects serial torsion handling
/// for that entire ligand, not a different optimizer or pair-gradient path.
#[cfg(any(test, all(target_os = "linux", target_pointer_width = "64")))]
fn uploadable_torsion_plan(joints: &[crate::TorsionJointDesc]) -> Option<Vec<u32>> {
    let mut plan = torsion_plan(joints)?;
    if joints.iter().any(|joint| joint.moving_atoms.is_empty()) {
        plan[0] = 0;
    }
    Some(plan)
}

/// Items a round may hold when it packs more than one joint.
#[cfg(any(test, all(target_os = "linux", target_pointer_width = "64")))]
const TORSION_ROUND_ITEMS: usize = 32;

/// Schedule the torsion applications of a validated joint list into rounds.
///
/// Two joints conflict when their moving sets intersect or either set holds the
/// other's parent or child. A joint's level is one past the highest level of any
/// earlier conflicting joint. Joints are taken by level, then joint index, and
/// whole joints are packed greedily into rounds of at most
/// [`TORSION_ROUND_ITEMS`] items without crossing a level; a larger joint gets a
/// round of its own. A joint that moves no atom (which ligand validation
/// accepts) still takes part in levelling but emits no item and no round.
///
/// Layout for `nt` joints: word 0 is the round count; words `1..=nt` are the
/// exclusive item end of each round (unused words are zero); from word `1 + nt`
/// come interleaved `(joint index, atom index)` items, each joint's atoms in
/// their original order.
#[cfg(any(test, all(target_os = "linux", target_pointer_width = "64")))]
fn torsion_plan(joints: &[crate::TorsionJointDesc]) -> Option<Vec<u32>> {
    if joints.is_empty() {
        return Some(vec![0]);
    }
    let levels = torsion_levels(joints);
    let mut order: Vec<usize> = (0..joints.len())
        .filter(|&j| !joints[j].moving_atoms.is_empty())
        .collect();
    // Stable, so joint indices stay ascending within a level.
    order.sort_by_key(|&j| levels[j]);

    let total = joints
        .iter()
        .try_fold(0usize, |n, j| n.checked_add(j.moving_atoms.len()))?;
    u32::try_from(total).ok()?;
    let mut plan = vec![0u32; torsion_plan_words(joints.len(), total)?];
    let (ends, items) = plan.split_at_mut(1 + joints.len());
    let mut items = items.as_chunks_mut::<2>().0.iter_mut();
    let (mut rounds, mut end, mut in_round, mut level) = (0usize, 0usize, 0usize, 0usize);
    for j in order {
        let atoms = &joints[j].moving_atoms;
        if rounds == 0 || levels[j] != level || in_round + atoms.len() > TORSION_ROUND_ITEMS {
            (rounds, in_round, level) = (rounds + 1, 0, levels[j]);
        }
        let joint = u32::try_from(j).ok()?;
        for (&atom, item) in atoms.iter().zip(&mut items) {
            *item = [joint, atom];
        }
        in_round += atoms.len();
        end += atoms.len();
        ends[rounds] = u32::try_from(end).ok()?;
    }
    ends[0] = u32::try_from(rounds).ok()?;
    Some(plan)
}

// Per atom, store one plus the highest prior level that moved it or used it
// as an axis. Axis reads conflict only with moves; moves conflict with both.
// Read all dependencies before publishing a joint, including its child atom.
#[cfg(any(test, all(target_os = "linux", target_pointer_width = "64")))]
fn torsion_levels(joints: &[crate::TorsionJointDesc]) -> Vec<usize> {
    #[derive(Default, Clone, Copy)]
    struct History {
        moved: usize,
        accessed: usize,
    }
    let mut small = [History::default(); 64];
    let mut other = std::collections::BTreeMap::<u32, History>::new();
    let mut levels = Vec::with_capacity(joints.len());
    for joint in joints {
        let history = |atom: u32| {
            small
                .get(atom as usize)
                .or_else(|| other.get(&atom))
                .copied()
                .unwrap_or_default()
        };
        let mut level = history(joint.parent_atom)
            .moved
            .max(history(joint.child_atom).moved);
        for &atom in &joint.moving_atoms {
            level = level.max(history(atom).accessed);
        }
        levels.push(level);
        let mut record = |atom: u32, moved: bool| {
            let h = small
                .get_mut(atom as usize)
                .unwrap_or_else(|| other.entry(atom).or_default());
            h.accessed = h.accessed.max(level + 1);
            if moved {
                h.moved = level + 1;
            }
        };
        record(joint.parent_atom, false);
        record(joint.child_atom, false);
        for &atom in &joint.moving_atoms {
            record(atom, true);
        }
    }
    levels
}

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
            // A full 1024-chain launch already fills the device. Four warps
            // share atom descriptors while keeping pose scratch on chip.
            Self::Auto
                if compute_major == 12
                    && sm_count > 0
                    && active_chains == 1024
                    && (1..=64).contains(&num_atoms) =>
            {
                McChunkMode::Warp4
            }
            // Use the measured two-warp shared-memory path when legacy blocks
            // would leave SMs idle.
            Self::Auto
                if compute_major == 12
                    && ((1..32).contains(&num_atoms)
                        || ((32..=64).contains(&num_atoms) && num_torsions >= 8))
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
    // Immutable logical capacity: in particular, a zero-joint placeholder
    // allocation is not capacity for one torsion per chain.
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    ligand_capacity: [usize; 4],
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    active_chains: usize,
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    desc_upload_pending: bool,
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    init_upload_pending: bool,
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    in_flight: bool,
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    launch_generation: u64,
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    poisoned: bool,
}

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
struct ChunkEvents {
    begin: crate::CudaEvent,
    kernel_end: crate::CudaEvent,
    snapshot_ready: std::rc::Rc<crate::CudaEvent>,
}

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
struct McCudaResources {
    kernel: crate::driver::CudaMcKernel,
    warp_policy: McWarpPolicy,
    device_shape: (i32, i32),
    stream: crate::CudaStream,
    timing_events: Option<ChunkEvents>,
    cached_events: Option<ChunkEvents>,
    // The workspace retains its immutable grid inputs across chunk launches.
    grid: crate::grid::GpuGridBufferLease,
    repulsion: Option<crate::grid::GpuGridBufferLease>,
    observations: Option<steric::observation::ObservationBuffers>,
    exchange: Option<steric::exchange::Buffers>,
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
    // Present only in a workspace from `new_rust_ordered`, sized once from the
    // immutable capacity, and bound only by an ordered launch.
    ordered: Option<OrderedBuffers>,
    pinned_mc_cfg: crate::CudaHostPinned<FdMcConfigF32>,
    pinned_states: crate::CudaHostPinned<FdMcChainStateF32>,
    pinned_cur_t: crate::CudaHostPinned<FdVec3F32>,
    pinned_cur_q: crate::CudaHostPinned<FdVec4F32>,
    pinned_cur_tor: crate::CudaHostPinned<f32>,
    pinned_best_t: crate::CudaHostPinned<FdVec3F32>,
    pinned_best_q: crate::CudaHostPinned<FdVec4F32>,
    pinned_best_tor: crate::CudaHostPinned<f32>,
    // Single reusable staging buffer for async stream-ordered descriptor uploads
    // on create/rebind, avoiding legacy-stream cuMemcpyHtoD_v2 stalls.
    desc_staging: crate::CudaHostPinned<u8>,
}

fn aligned_end<T>(offset: usize, count: usize) -> Option<usize> {
    let align = std::mem::align_of::<T>();
    let aligned = offset.checked_add(align - 1)? & !(align - 1);
    aligned.checked_add(count.checked_mul(std::mem::size_of::<T>())?)
}

fn desc_staging_capacity(
    atoms: usize,
    joints: usize,
    moving: usize,
    pairs: usize,
    plan_words: usize,
) -> Option<usize> {
    let off = aligned_end::<FdLocalOptAtomF32>(0, atoms)?;
    let off = aligned_end::<FdTorsionJointU32>(off, joints)?;
    let off = aligned_end::<u32>(off, moving)?;
    let off = aligned_end::<FdIntraPairU32>(off, pairs)?;
    let off = aligned_end::<FdVinaWeightsF32>(off, 1)?;
    aligned_end::<u32>(off, plan_words)
}

/// Buffers only the ordered policy reads; bound together or not at all.
#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
struct OrderedBuffers {
    staged_only: bool,
    // Experimental deferred ordered pair-gradient staging.
    pair_stage: crate::CudaBuffer<f32>,
    // [`torsion_plan`] of the bound ligand, rewritten on every rebind.
    torsion_plan: crate::CudaBuffer<u32>,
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

#[derive(Clone, Copy, PartialEq, Eq)]
enum McStorage {
    Ordinary,
    Ordered,
    StagedOpt00,
}

/// K3a uses shared coordinates and gradients for the entire small-atom
/// bucket. Keep distinct addressable buffers for the unchanged kernel ABI.
pub(crate) fn mc_atom_scratch(chains: usize, atoms: usize, staged_opt00: bool) -> Option<usize> {
    let full = chains.checked_mul(atoms)?;
    // Retain the logical indexing limit even for shared-only scratch.
    u32::try_from(full).ok()?;
    Some(
        if staged_opt00 && (1..=64).contains(&atoms) && chains != 0 {
            1
        } else {
            full
        },
    )
}

/// Requested allocation sizes for one MC workspace, in bytes. Excludes the
/// borrowed grid, optional steric resources, driver overhead and pageable
/// host memory. These are allocation requests, not measured memory usage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct McWorkspaceMemory {
    pub device: McDeviceMemory,
    pub pinned_host: McPinnedHostMemory,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct McDeviceMemory {
    /// Atoms, joints, moving indices, pairs and weights.
    pub descriptors: usize,
    pub config: usize,
    pub chain_states: usize,
    /// Current and best translations, quaternions and torsions.
    pub poses: usize,
    /// Trial input and output poses and the trial output summaries.
    pub trials: usize,
    /// Coordinates and atom gradients, including staged placeholders.
    pub atom_scratch: usize,
    pub optimizer_vectors: usize,
    /// Larger of the dense Hessian and the L-BFGS history.
    pub optimizer_aux: usize,
    pub pair_stage: usize,
    pub torsion_plan: usize,
    pub total_bytes: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct McPinnedHostMemory {
    /// One aligned upload buffer, including the plan for ordered workspaces.
    pub descriptor_staging: usize,
    pub config: usize,
    pub chain_states: usize,
    pub poses: usize,
    pub total_bytes: usize,
}

/// Element counts shared by the constructor and the offline estimates.
struct McWorkspaceLayout {
    chains: usize,
    capacity: [usize; 4],
    pose_torsions: usize,
    atom_scratch: usize,
    optimizer_vectors: usize,
    optimizer_aux: usize,
    pair_stage: usize,
    plan_words: usize,
}

fn buffer_bytes<T>(elements: usize) -> Option<usize> {
    elements.checked_mul(size_of::<T>())
}

fn sum_bytes<const N: usize>(components: [usize; N]) -> Option<usize> {
    components.into_iter().try_fold(0, usize::checked_add)
}

impl McWorkspaceLayout {
    fn new(chains: usize, capacity: [usize; 4], storage: McStorage) -> Option<Self> {
        let [atoms, torsions, moving, pairs] = capacity;
        let dim = 6usize.checked_add(torsions)?;
        let atom_scratch = if storage == McStorage::StagedOpt00 {
            mc_atom_scratch(chains, atoms, true)?
        } else {
            // The existing general device estimates allow arithmetic-only
            // queries beyond the kernel's u32 indexing limit.
            chains.checked_mul(atoms)?
        };
        let (pair_stage, plan_words) = if storage == McStorage::Ordinary {
            (0, 0)
        } else {
            (
                ordered_pair_stage_elements(chains, pairs)?,
                torsion_plan_words(torsions, moving)?,
            )
        };
        Some(Self {
            chains,
            capacity,
            pose_torsions: chains.checked_mul(torsions)?.max(1),
            atom_scratch,
            optimizer_vectors: chains.checked_mul(8)?.checked_mul(dim)?,
            optimizer_aux: crate::local_opt::local_opt_aux_stride(dim)?.checked_mul(chains)?,
            pair_stage,
            plan_words,
        })
    }

    fn device_descriptor_counts(&self) -> [usize; 4] {
        // Empty device arrays still need a valid address. The packed host
        // upload only reserves space for the actual bucket capacity.
        let [atoms, torsions, moving, pairs] = self.capacity;
        [atoms, torsions.max(1), moving.max(1), pairs.max(1)]
    }

    fn descriptor_staging(&self) -> Option<usize> {
        let [atoms, torsions, moving, pairs] = self.capacity;
        desc_staging_capacity(atoms, torsions, moving, pairs, self.plan_words)
            .filter(|&bytes| bytes <= isize::MAX as usize)
    }

    fn pose_pair_bytes(&self) -> Option<usize> {
        // Each of the two poses has its own torsion placeholder when rigid.
        sum_bytes([
            buffer_bytes::<FdVec3F32>(self.chains)?,
            buffer_bytes::<FdVec4F32>(self.chains)?,
            buffer_bytes::<f32>(self.pose_torsions)?,
        ])?
        .checked_mul(2)
    }

    fn device(&self) -> Option<McDeviceMemory> {
        let [atoms, torsions, moving, pairs] = self.device_descriptor_counts();
        let descriptors = sum_bytes([
            buffer_bytes::<FdLocalOptAtomF32>(atoms)?,
            buffer_bytes::<FdTorsionJointU32>(torsions)?,
            buffer_bytes::<u32>(moving)?,
            buffer_bytes::<FdIntraPairU32>(pairs)?,
            size_of::<FdVinaWeightsF32>(),
        ])?;
        let config = size_of::<FdMcConfigF32>();
        let chain_states = buffer_bytes::<FdMcChainStateF32>(self.chains)?;
        let poses = self.pose_pair_bytes()?;
        let trials = poses.checked_add(buffer_bytes::<FdLocalOptSummaryF32>(self.chains)?)?;
        let atom_scratch = buffer_bytes::<FdVec3F32>(self.atom_scratch)?.checked_mul(2)?;
        let optimizer_vectors = buffer_bytes::<f32>(self.optimizer_vectors)?;
        let optimizer_aux = buffer_bytes::<f32>(self.optimizer_aux)?;
        let pair_stage = buffer_bytes::<f32>(self.pair_stage)?;
        let torsion_plan = buffer_bytes::<u32>(self.plan_words)?;
        let total_bytes = sum_bytes([
            descriptors,
            config,
            chain_states,
            poses,
            trials,
            atom_scratch,
            optimizer_vectors,
            optimizer_aux,
            pair_stage,
            torsion_plan,
        ])?;
        Some(McDeviceMemory {
            descriptors,
            config,
            chain_states,
            poses,
            trials,
            atom_scratch,
            optimizer_vectors,
            optimizer_aux,
            pair_stage,
            torsion_plan,
            total_bytes,
        })
    }

    fn memory(&self) -> Option<McWorkspaceMemory> {
        if self.chains == 0 || self.capacity[0] == 0 {
            return None;
        }
        u32::try_from(self.atom_scratch).ok()?;
        let device = self.device()?;
        let descriptor_staging = self.descriptor_staging()?;
        let total_bytes = sum_bytes([
            descriptor_staging,
            device.config,
            device.chain_states,
            device.poses,
        ])?;
        Some(McWorkspaceMemory {
            device,
            pinned_host: McPinnedHostMemory {
                descriptor_staging,
                config: device.config,
                chain_states: device.chain_states,
                poses: device.poses,
                total_bytes,
            },
        })
    }
}

impl GpuMcWorkspace {
    /// Offline allocation breakdown for [`Self::new_rust`]. Supply the maximum
    /// chains and `[atoms, torsions, moving indices, pairs]` capacity. Returns
    /// `None` for zero chains or atoms, an unindexable atom span or size overflow.
    pub fn estimate_workspace_memory(
        chains: usize,
        capacity: [usize; 4],
    ) -> Option<McWorkspaceMemory> {
        McWorkspaceLayout::new(chains, capacity, McStorage::Ordinary)?.memory()
    }

    /// As [`Self::estimate_workspace_memory`] for [`Self::new_rust_ordered_with_capacity`].
    pub fn estimate_ordered_workspace_memory(
        chains: usize,
        capacity: [usize; 4],
    ) -> Option<McWorkspaceMemory> {
        McWorkspaceLayout::new(chains, capacity, McStorage::Ordered)?.memory()
    }

    /// As [`Self::estimate_workspace_memory`] for [`Self::new_staged_opt00`].
    /// Buckets of at most 64 atoms use shared scratch and two device placeholders.
    pub fn estimate_staged_opt00_memory(
        chains: usize,
        capacity: [usize; 4],
    ) -> Option<McWorkspaceMemory> {
        McWorkspaceLayout::new(chains, capacity, McStorage::StagedOpt00)?.memory()
    }

    /// Estimate all device allocations made by `new_rust`, with checked arithmetic.
    pub fn estimate_workspace_device_bytes(
        chains: usize,
        atoms: usize,
        torsions: usize,
        moving: usize,
        pairs: usize,
    ) -> Option<u64> {
        let layout = McWorkspaceLayout::new(
            chains,
            [atoms, torsions, moving, pairs],
            McStorage::Ordinary,
        )?;
        u64::try_from(layout.device()?.total_bytes).ok()
    }

    /// [`Self::estimate_workspace_device_bytes`] plus the deferred ordered
    /// pair-gradient staging and torsion plan.
    pub fn estimate_ordered_workspace_device_bytes(
        chains: usize,
        atoms: usize,
        torsions: usize,
        total_moving: usize,
        pairs: usize,
    ) -> Option<u64> {
        let layout = McWorkspaceLayout::new(
            chains,
            [atoms, torsions, total_moving, pairs],
            McStorage::Ordered,
        )?;
        u64::try_from(layout.device()?.total_bytes).ok()
    }

    /// Requested device bytes for [`Self::new_staged_opt00`]. Use the
    /// bucket capacity, not the first ligand, when reserving for reuse.
    pub fn estimate_staged_opt00_bytes(
        chains: usize,
        atoms: usize,
        torsions: usize,
        moving: usize,
        pairs: usize,
    ) -> Option<u64> {
        let layout = McWorkspaceLayout::new(
            chains,
            [atoms, torsions, moving, pairs],
            McStorage::StagedOpt00,
        )?;
        u64::try_from(layout.device()?.total_bytes).ok()
    }

    /// Experimental staged Vina OPT00 workspace. Small buckets reserve no
    /// per-chain global atom scratch; use only with staged ordered launches.
    /// Other entry points still require full spans in the checked driver.
    pub fn new_staged_opt00(
        grid: &GpuReceptorGrid,
        ligand: &LocalOptLigandDesc,
        weights: FdVinaWeightsF32,
        max_chains: usize,
        capacity: Option<[usize; 4]>,
    ) -> Result<Self, CudaError> {
        let policy = McWarpPolicy::parse(std::env::var_os(MC_WARPS_ENV).as_deref())?;
        if grid.profile() != CudaScoringProfile::Vina
            || !matches!(
                policy,
                McWarpPolicy::Auto | McWarpPolicy::Fixed(McChunkMode::Warp4)
            )
        {
            return Err(CudaError::InvalidInput(
                "staged OPT00 requires Vina and auto or four warps",
            ));
        }
        Self::with_warp_policy_and_ordered(
            grid,
            ligand,
            weights,
            max_chains,
            policy,
            McStorage::StagedOpt00,
            capacity,
        )
    }

    /// [`Self::new_rust`] with the deferred ordered pair-gradient staging and
    /// torsion plan preallocated, for [`Self::launch_staged_ordered_chunk`]. An allocation
    /// failure is returned; there is no unstaged substitute.
    pub fn new_rust_ordered(
        grid: &GpuReceptorGrid,
        ligand: &LocalOptLigandDesc,
        weights: FdVinaWeightsF32,
        max_chains: usize,
    ) -> Result<Self, CudaError> {
        let warp_policy = McWarpPolicy::parse(std::env::var_os(MC_WARPS_ENV).as_deref())?;
        Self::with_warp_policy_and_ordered(
            grid,
            ligand,
            weights,
            max_chains,
            warp_policy,
            McStorage::Ordered,
            None,
        )
    }

    /// Like [`Self::new_rust_ordered`], allocating workspace buffers up to the
    /// requested `[atoms, torsions, moving, pairs]` bucket capacity so pooled
    /// reuse stays resident across varying ligand sizes without `cuMemFree_v2`.
    pub fn new_rust_ordered_with_capacity(
        grid: &GpuReceptorGrid,
        ligand: &LocalOptLigandDesc,
        weights: FdVinaWeightsF32,
        max_chains: usize,
        capacity: [usize; 4],
    ) -> Result<Self, CudaError> {
        let warp_policy = McWarpPolicy::parse(std::env::var_os(MC_WARPS_ENV).as_deref())?;
        Self::with_warp_policy_and_ordered(
            grid,
            ligand,
            weights,
            max_chains,
            warp_policy,
            McStorage::Ordered,
            Some(capacity),
        )
    }

    /// Whether this workspace holds the preallocated ordered staging.
    pub fn has_ordered_pair_stage(&self) -> bool {
        #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
        {
            self.cuda.as_ref().is_some_and(|c| c.ordered.is_some())
        }
        #[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
        {
            false
        }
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
        Self::with_warp_policy_and_ordered(
            grid,
            ligand,
            weights,
            max_chains,
            warp_policy,
            McStorage::Ordinary,
            None,
        )
    }

    fn with_warp_policy(
        grid: &GpuReceptorGrid,
        ligand: &LocalOptLigandDesc,
        weights: FdVinaWeightsF32,
        max_chains: usize,
        warp_policy: McWarpPolicy,
    ) -> Result<Self, CudaError> {
        Self::with_warp_policy_and_ordered(
            grid,
            ligand,
            weights,
            max_chains,
            warp_policy,
            McStorage::Ordinary,
            None,
        )
    }

    fn with_warp_policy_and_ordered(
        grid: &GpuReceptorGrid,
        ligand: &LocalOptLigandDesc,
        weights: FdVinaWeightsF32,
        max_chains: usize,
        warp_policy: McWarpPolicy,
        storage: McStorage,
        capacity_override: Option<[usize; 4]>,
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
            let (flat_joints, flat_moving) = ligand.flatten_joints();
            let total_moving = flat_moving.len();
            let capacity = match capacity_override {
                Some(cap) => {
                    if cap[0] < num_atoms
                        || cap[1] < num_torsions
                        || cap[2] < total_moving
                        || cap[3] < ligand.intra_pairs.len()
                    {
                        return Err(CudaError::InvalidInput(
                            "workspace bucket capacity smaller than ligand",
                        ));
                    }
                    cap
                }
                None => [
                    num_atoms,
                    num_torsions,
                    total_moving,
                    ligand.intra_pairs.len(),
                ],
            };
            let layout = McWorkspaceLayout::new(max_chains, capacity, storage)
                .ok_or(CudaError::InvalidInput("mc workspace size overflow"))?;
            let memory = layout
                .memory()
                .ok_or(CudaError::InvalidInput("mc workspace size overflow"))?;
            let staging_bytes = memory.pinned_host.descriptor_staging;
            let ordered_plan = if layout.plan_words != 0 {
                Some(
                    uploadable_torsion_plan(&ligand.joints)
                        .ok_or(CudaError::InvalidInput("torsion plan overflow"))?,
                )
            } else {
                None
            };
            let mut desc_staging =
                crate::CudaHostPinned::<u8>::alloc_zeroed(Arc::clone(&context), staging_bytes)?;

            let [atoms, joints, moving, pairs] = layout.device_descriptor_counts();
            let atoms_buf = crate::CudaBuffer::alloc(Arc::clone(&context), atoms)?;
            let joints_buf = crate::CudaBuffer::alloc(Arc::clone(&context), joints)?;
            let moving_buf = crate::CudaBuffer::alloc(Arc::clone(&context), moving)?;
            let pairs_buf = crate::CudaBuffer::alloc(Arc::clone(&context), pairs)?;
            let weights_buf = crate::CudaBuffer::alloc(Arc::clone(&context), 1)?;
            let mc_config = crate::CudaBuffer::alloc(Arc::clone(&context), 1)?;
            let ordered = match ordered_plan {
                Some(plan) => Some((
                    OrderedBuffers {
                        staged_only: storage == McStorage::StagedOpt00,
                        pair_stage: crate::CudaBuffer::alloc(
                            Arc::clone(&context),
                            layout.pair_stage,
                        )?,
                        torsion_plan: crate::CudaBuffer::alloc(
                            Arc::clone(&context),
                            layout.plan_words,
                        )?,
                    },
                    plan,
                )),
                None => None,
            };

            // Stage every descriptor before enqueueing the first async upload so
            // `desc_staging` remains idle across all staging calls, then submit
            // on `stream` to avoid legacy-stream cross-stream stalls.
            let (atoms_off, atoms_len) = desc_staging.stage_slice(0, &ligand.atoms)?;
            let mut cursor = atoms_off + atoms_len * std::mem::size_of::<FdLocalOptAtomF32>();
            let (joints_off, joints_len) = desc_staging.stage_slice(cursor, &flat_joints)?;
            cursor = joints_off + joints_len * std::mem::size_of::<FdTorsionJointU32>();
            let (moving_off, moving_len) = desc_staging.stage_slice(cursor, &flat_moving)?;
            cursor = moving_off + moving_len * std::mem::size_of::<u32>();
            let (pairs_off, pairs_len) = desc_staging.stage_slice(cursor, &ligand.intra_pairs)?;
            cursor = pairs_off + pairs_len * std::mem::size_of::<FdIntraPairU32>();
            let weight_slice = [weights];
            let (weights_off, weights_len) = desc_staging.stage_slice(cursor, &weight_slice)?;
            cursor = weights_off + weights_len * std::mem::size_of::<FdVinaWeightsF32>();
            let plan_span = if let Some((_, plan)) = &ordered {
                Some(desc_staging.stage_slice(cursor, plan)?)
            } else {
                None
            };

            atoms_buf.copy_from_pinned_bytes_async(&desc_staging, atoms_off, atoms_len, &stream)?;
            joints_buf.copy_from_pinned_bytes_async(
                &desc_staging,
                joints_off,
                joints_len,
                &stream,
            )?;
            moving_buf.copy_from_pinned_bytes_async(
                &desc_staging,
                moving_off,
                moving_len,
                &stream,
            )?;
            pairs_buf.copy_from_pinned_bytes_async(&desc_staging, pairs_off, pairs_len, &stream)?;
            weights_buf.copy_from_pinned_bytes_async(
                &desc_staging,
                weights_off,
                weights_len,
                &stream,
            )?;
            let ordered =
                if let (Some((ordered, _)), Some((plan_off, plan_len))) = (ordered, plan_span) {
                    ordered.torsion_plan.copy_from_pinned_bytes_async(
                        &desc_staging,
                        plan_off,
                        plan_len,
                        &stream,
                    )?;
                    Some(ordered)
                } else {
                    None
                };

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
                    cached_events: None,
                    grid: grid.buffer_lease(),
                    repulsion: None,
                    observations: None,
                    exchange: None,
                    atoms: atoms_buf,
                    joints: joints_buf,
                    moving_atoms: moving_buf,
                    pairs: pairs_buf,
                    weights: weights_buf,
                    mc_config,
                    chain_states: crate::CudaBuffer::alloc(Arc::clone(&context), max_chains)?,
                    cur_trans: crate::CudaBuffer::alloc(Arc::clone(&context), max_chains)?,
                    cur_quat: crate::CudaBuffer::alloc(Arc::clone(&context), max_chains)?,
                    cur_torsions: crate::CudaBuffer::alloc(
                        Arc::clone(&context),
                        layout.pose_torsions,
                    )?,
                    best_trans: crate::CudaBuffer::alloc(Arc::clone(&context), max_chains)?,
                    best_quat: crate::CudaBuffer::alloc(Arc::clone(&context), max_chains)?,
                    best_torsions: crate::CudaBuffer::alloc(
                        Arc::clone(&context),
                        layout.pose_torsions,
                    )?,
                    trial_in_trans: crate::CudaBuffer::alloc(Arc::clone(&context), max_chains)?,
                    trial_in_quat: crate::CudaBuffer::alloc(Arc::clone(&context), max_chains)?,
                    trial_in_torsions: crate::CudaBuffer::alloc(
                        Arc::clone(&context),
                        layout.pose_torsions,
                    )?,
                    trial_out_trans: crate::CudaBuffer::alloc(Arc::clone(&context), max_chains)?,
                    trial_out_quat: crate::CudaBuffer::alloc(Arc::clone(&context), max_chains)?,
                    trial_out_torsions: crate::CudaBuffer::alloc(
                        Arc::clone(&context),
                        layout.pose_torsions,
                    )?,
                    trial_out_summary: crate::CudaBuffer::alloc(Arc::clone(&context), max_chains)?,
                    work_coords: crate::CudaBuffer::alloc(
                        Arc::clone(&context),
                        layout.atom_scratch,
                    )?,
                    work_atom_grads: crate::CudaBuffer::alloc(
                        Arc::clone(&context),
                        layout.atom_scratch,
                    )?,
                    work_vecs: crate::CudaBuffer::alloc(
                        Arc::clone(&context),
                        layout.optimizer_vectors,
                    )?,
                    work_hessian: crate::CudaBuffer::alloc(
                        Arc::clone(&context),
                        layout.optimizer_aux,
                    )?,
                    ordered,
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
                        layout.pose_torsions,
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
                        layout.pose_torsions,
                    )?,
                    desc_staging,
                }),
                profile: grid.profile(),
                weights_host: weights,
                pivot_ref: ligand.pivot_ref,
                num_atoms: num_atoms as u32,
                num_torsions: num_torsions as u32,
                num_pairs: ligand.intra_pairs.len() as u32,
                total_moving,
                max_chains,
                ligand_capacity: capacity,
                active_chains: 0,
                desc_upload_pending: true,
                init_upload_pending: false,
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

    /// Whether a settled ordinary MC allocation can hold this new ligand.
    /// All scratch strides (including max(d², L-BFGS ring) and the ordered
    /// pair-gradient staging planes) are monotone in atoms, torsions and pairs
    /// at fixed chain capacity. Never compare bytes alone.
    pub fn fits_ligand(
        &self,
        grid: &GpuReceptorGrid,
        ligand: &LocalOptLigandDesc,
        weights: FdVinaWeightsF32,
        chains: usize,
    ) -> bool {
        #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
        {
            self.grid_id == grid.grid_id()
                && self.fits_ligand_any_grid(grid, ligand, weights, chains)
        }
        #[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
        {
            let _ = (grid, ligand, weights, chains);
            false
        }
    }

    /// Like [`Self::fits_ligand`], permitting rebinding to a different grid on
    /// the same CUDA context, scoring profile, and weights.
    pub fn fits_ligand_any_grid(
        &self,
        grid: &GpuReceptorGrid,
        ligand: &LocalOptLigandDesc,
        weights: FdVinaWeightsF32,
        chains: usize,
    ) -> bool {
        #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
        {
            let [atoms, torsions, moving, pairs] = self.ligand_capacity;
            !self.in_flight
                && !self.poisoned
                && std::sync::Arc::ptr_eq(&self.context, grid.context())
                && self.profile == grid.profile()
                && self.weights_host == weights
                && chains == self.max_chains
                && ligand.atoms.len() <= atoms
                && ligand.joints.len() <= torsions
                && ligand.intra_pairs.len() <= pairs
                && ligand
                    .joints
                    .iter()
                    .try_fold(moving, |left, j| left.checked_sub(j.moving_atoms.len()))
                    .is_some()
                && self.cuda.as_ref().is_some_and(|c| {
                    c.timing_events.is_none()
                        && c.repulsion.is_none()
                        && c.observations.is_none()
                        && c.exchange.is_none()
                })
        }
        #[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
        {
            let _ = (grid, ligand, weights, chains);
            false
        }
    }

    /// Consume a settled workspace. A partial upload drops it rather than
    /// exposing mixed topology. The returned workspace requires fresh seeds.
    /// Rebinding preserves the warp policy chosen at construction. Automatic
    /// selection still uses the current ligand and active chain count at launch.
    pub fn rebind_ligand(
        self,
        grid: &GpuReceptorGrid,
        ligand: &LocalOptLigandDesc,
        weights: FdVinaWeightsF32,
        chains: usize,
    ) -> Result<Self, CudaError> {
        if !self.fits_ligand(grid, ligand, weights, chains) {
            return Err(CudaError::InvalidInput(
                "incompatible resident MC workspace",
            ));
        }
        self.rebind_ligand_and_grid(grid, ligand, weights, chains)
    }

    /// Like [`Self::rebind_ligand`], also swapping the workspace's immutable
    /// receptor grid lease when `grid` lives on the same context/profile/weights.
    pub fn rebind_ligand_and_grid(
        mut self,
        grid: &GpuReceptorGrid,
        ligand: &LocalOptLigandDesc,
        weights: FdVinaWeightsF32,
        chains: usize,
    ) -> Result<Self, CudaError> {
        if !self.fits_ligand_any_grid(grid, ligand, weights, chains) {
            return Err(CudaError::InvalidInput(
                "incompatible resident MC workspace",
            ));
        }
        #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
        {
            ligand.validate()?;
            validate_ligand_profile(ligand, self.profile)?;
            self.context.ensure_submissions()?;
            if self.init_upload_pending {
                self.abort_in_flight()?;
            }
            let cuda = self
                .cuda
                .as_mut()
                .ok_or(CudaError::DriverLibraryUnavailable)?;
            if self.grid_id != grid.grid_id() {
                cuda.grid = grid.buffer_lease();
                self.grid_id = grid.grid_id();
            }
            let (joints, moving) = ligand.flatten_joints();
            let plan = if cuda.ordered.is_some() {
                Some(
                    uploadable_torsion_plan(&ligand.joints)
                        .ok_or(CudaError::InvalidInput("torsion plan overflow"))?,
                )
            } else {
                None
            };
            self.active_chains = 0;
            self.launch_generation = self.launch_generation.wrapping_add(1);
            if self.desc_upload_pending {
                cuda.stream.synchronize()?;
                self.desc_upload_pending = false;
            }
            let (atoms_off, atoms_len) = cuda.desc_staging.stage_slice(0, &ligand.atoms)?;
            let mut cursor = atoms_off + atoms_len * std::mem::size_of::<FdLocalOptAtomF32>();
            let (joints_off, joints_len) = cuda.desc_staging.stage_slice(cursor, &joints)?;
            cursor = joints_off + joints_len * std::mem::size_of::<FdTorsionJointU32>();
            let (moving_off, moving_len) = cuda.desc_staging.stage_slice(cursor, &moving)?;
            cursor = moving_off + moving_len * std::mem::size_of::<u32>();
            let (pairs_off, pairs_len) =
                cuda.desc_staging.stage_slice(cursor, &ligand.intra_pairs)?;
            cursor = pairs_off + pairs_len * std::mem::size_of::<FdIntraPairU32>();
            let plan_span = match &plan {
                Some(plan) => Some(cuda.desc_staging.stage_slice(cursor, plan)?),
                None => None,
            };
            self.desc_upload_pending = true;
            cuda.atoms.copy_from_pinned_bytes_async(
                &cuda.desc_staging,
                atoms_off,
                atoms_len,
                &cuda.stream,
            )?;
            cuda.joints.copy_from_pinned_bytes_async(
                &cuda.desc_staging,
                joints_off,
                joints_len,
                &cuda.stream,
            )?;
            cuda.moving_atoms.copy_from_pinned_bytes_async(
                &cuda.desc_staging,
                moving_off,
                moving_len,
                &cuda.stream,
            )?;
            cuda.pairs.copy_from_pinned_bytes_async(
                &cuda.desc_staging,
                pairs_off,
                pairs_len,
                &cuda.stream,
            )?;
            if let (Some(ordered), Some((plan_off, plan_len))) = (&cuda.ordered, plan_span) {
                ordered.torsion_plan.copy_from_pinned_bytes_async(
                    &cuda.desc_staging,
                    plan_off,
                    plan_len,
                    &cuda.stream,
                )?;
            }
            self.pivot_ref = ligand.pivot_ref;
            self.num_atoms = ligand.atoms.len() as u32;
            self.num_torsions = joints.len() as u32;
            self.total_moving = moving.len();
            self.num_pairs = ligand.intra_pairs.len() as u32;
        }
        Ok(self)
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
        self.init_chains_with_specs_mode(initial_poses, specs, true)
    }

    /// Like [`Self::init_chains_with_specs`], enqueuing the initial pose/state
    /// H2D uploads on this workspace's FIFO stream without calling
    /// `cuStreamSynchronize`. The immediately following launch on the same
    /// stream orders `H2D -> kernel -> snapshot D2H` safely on device.
    pub fn init_chains_with_specs_async(
        &mut self,
        initial_poses: &[LocalOptPoseF32],
        specs: &[ChainInitSpec],
    ) -> Result<f64, CudaError> {
        self.init_chains_with_specs_mode(initial_poses, specs, false)
    }

    fn init_chains_with_specs_mode(
        &mut self,
        initial_poses: &[LocalOptPoseF32],
        specs: &[ChainInitSpec],
        synchronize: bool,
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
            // An asynchronous initialization may have been followed by a
            // rejected launch. Its pinned sources must be idle before refill.
            if self.init_upload_pending {
                self.abort_in_flight()?;
            }
            let nchains = initial_poses.len();
            let tor_len = nchains * nt;

            let cuda = self.cuda.as_mut().ok_or(CudaError::InvalidInput(
                "MC workspace is poisoned after a failed stream synchronization",
            ))?;
            self.context.ensure_submissions()?;
            // If initialization fails after the first upload, no prior chain set
            // can be reused because its state may have been partially overwritten.
            self.active_chains = 0;
            let t0 = Instant::now();
            // No snapshot is live during initialization. Write directly into
            // the workspace's pinned buffers (zero intermediate Vecs). Current
            // and best start identical, so upload both from the same immutable
            // source. Separate best staging is only needed for snapshot D2H.
            {
                let states = &mut cuda.pinned_states.as_mut_slice()?[..nchains];
                let cur_t = &mut cuda.pinned_cur_t.as_mut_slice()?[..nchains];
                let cur_q = &mut cuda.pinned_cur_q.as_mut_slice()?[..nchains];
                for (i, (pose, spec)) in initial_poses.iter().zip(specs).enumerate() {
                    let (rng_state, rng_inc) = derive_chain_rng_seed(
                        spec.seed,
                        spec.ligand_identity_hash,
                        spec.logical_chain_id,
                    );
                    states[i] = FdMcChainStateF32 {
                        rng_state,
                        rng_inc,
                        remaining_evals: spec.eval_budget.unwrap_or(u32::MAX),
                        ..FdMcChainStateF32::default()
                    };
                    let t = FdVec3F32 {
                        x: pose.translation[0],
                        y: pose.translation[1],
                        z: pose.translation[2],
                        _pad: 0.0,
                    };
                    let q = FdVec4F32 {
                        w: pose.orientation[0],
                        x: pose.orientation[1],
                        y: pose.orientation[2],
                        z: pose.orientation[3],
                    };
                    cur_t[i] = t;
                    cur_q[i] = q;
                }
                if nt != 0 {
                    let cur_tor = &mut cuda.pinned_cur_tor.as_mut_slice()?[..tor_len];
                    for (i, pose) in initial_poses.iter().enumerate() {
                        let dst = i * nt..(i + 1) * nt;
                        cur_tor[dst].copy_from_slice(&pose.torsions);
                    }
                }
            }
            let upload_result = (|| {
                cuda.chain_states.copy_from_pinned_async(
                    &cuda.pinned_states,
                    nchains,
                    &cuda.stream,
                )?;
                cuda.cur_trans
                    .copy_from_pinned_async(&cuda.pinned_cur_t, nchains, &cuda.stream)?;
                cuda.cur_quat
                    .copy_from_pinned_async(&cuda.pinned_cur_q, nchains, &cuda.stream)?;
                cuda.cur_torsions.copy_from_pinned_async(
                    &cuda.pinned_cur_tor,
                    tor_len,
                    &cuda.stream,
                )?;
                cuda.best_trans.copy_from_pinned_same_stream_async(
                    &cuda.pinned_cur_t,
                    nchains,
                    &cuda.stream,
                )?;
                cuda.best_quat.copy_from_pinned_same_stream_async(
                    &cuda.pinned_cur_q,
                    nchains,
                    &cuda.stream,
                )?;
                cuda.best_torsions.copy_from_pinned_same_stream_async(
                    &cuda.pinned_cur_tor,
                    tor_len,
                    &cuda.stream,
                )?;
                if synchronize {
                    cuda.stream.synchronize()?;
                }
                Ok::<(), CudaError>(())
            })();
            if let Err(err) = upload_result {
                self.in_flight = !cuda.stream.drain();
                self.desc_upload_pending = false;
                self.init_upload_pending = false;
                self.poisoned = true;
                return Err(err);
            }
            if synchronize {
                self.desc_upload_pending = false;
                self.init_upload_pending = false;
            } else {
                self.init_upload_pending = true;
            }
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
    /// dedicated CUDA stream followed by its pinned snapshot copies. Device errors
    /// can surface during enqueue after execution started. Call [`Self::finish_chunk`] to synchronize and collect
    /// host snapshots.
    pub fn launch_chunk<'grid>(
        &mut self,
        grid: &'grid GpuReceptorGrid,
        options: McChunkOptions,
    ) -> Result<PendingMcChunk<'grid>, CudaError> {
        self.launch_impl(grid, options, None, true)
    }

    /// Research path: four warps per block, ordered intramolecular gradient
    /// accumulation. Same snapshot, work and completion contract as launch_chunk.
    /// A workspace from [`Self::new_rust_ordered`] also binds its deferred
    /// pair-gradient staging, which holds each trial's folds until the Armijo
    /// bound passes; any other workspace accumulates them in-loop.
    pub fn launch_ordered_chunk<'grid>(
        &mut self,
        grid: &'grid GpuReceptorGrid,
        options: McChunkOptions,
    ) -> Result<PendingMcChunk<'grid>, CudaError> {
        if options.optimizer != CudaLocalOptimizerVariant::Opt00Bfgs {
            return Err(CudaError::InvalidInput(
                "ordered pair gradients require opt00",
            ));
        }
        self.launch_impl(grid, options, Some(ORDERED_PAIR_FLAG), true)
    }

    /// [`Self::launch_ordered_chunk`] that refuses to run without the
    /// preallocated staging of [`Self::new_rust_ordered`].
    pub fn launch_staged_ordered_chunk<'grid>(
        &mut self,
        grid: &'grid GpuReceptorGrid,
        options: McChunkOptions,
    ) -> Result<PendingMcChunk<'grid>, CudaError> {
        if !self.has_ordered_pair_stage() {
            return Err(CudaError::InvalidInput(
                "staged ordered MC requires a workspace with preallocated pair staging",
            ));
        }
        self.launch_ordered_chunk(grid, options)
    }

    /// Matched four-warp OPT-01 experiment. Normalize only the first trial of
    /// each solve, never later iterations or history resets. Keep atomic pairs.
    pub fn launch_opt01_trial<'grid>(
        &mut self,
        grid: &'grid GpuReceptorGrid,
        options: McChunkOptions,
        trial: crate::Opt01Trial,
    ) -> Result<PendingMcChunk<'grid>, CudaError> {
        if options.optimizer != CudaLocalOptimizerVariant::Opt01Lbfgs {
            return Err(CudaError::InvalidInput("OPT-01 trial requires opt01"));
        }
        self.launch_impl(grid, options, Some(trial.flags()), true)
    }

    /// Like [`Self::launch_chunk`], but returns an owned handle backed by the
    /// workspace's existing `GpuGridBufferLease` so callers can manage multiple
    /// independently admitted resident slots without holding `&'grid` borrows.
    pub fn launch_leased_chunk(
        &mut self,
        grid: &GpuReceptorGrid,
        options: McChunkOptions,
    ) -> Result<PendingMcChunk<'static>, CudaError> {
        self.launch_impl(grid, options, None, true)
    }

    /// Like [`Self::launch_staged_ordered_chunk`], returning a lease-backed
    /// `'static` handle backed by this workspace's `GpuGridBufferLease`.
    pub fn launch_leased_staged_ordered_chunk(
        &mut self,
        grid: &GpuReceptorGrid,
        options: McChunkOptions,
    ) -> Result<PendingMcChunk<'static>, CudaError> {
        self.launch_leased_staged_ordered_chunk_mode(grid, options, true)
    }

    /// Like [`Self::launch_leased_staged_ordered_chunk`], allowing callers
    /// that never read `cur_pose` on multi-step suffix chunks to skip its D2H
    /// transfers and host decode. When `include_current` is `false`, returned
    /// `cur_pose` fields are zeroed/empty rather than stale.
    pub fn launch_leased_staged_ordered_chunk_mode(
        &mut self,
        grid: &GpuReceptorGrid,
        options: McChunkOptions,
        include_current: bool,
    ) -> Result<PendingMcChunk<'static>, CudaError> {
        if options.optimizer != CudaLocalOptimizerVariant::Opt00Bfgs {
            return Err(CudaError::InvalidInput(
                "ordered pair gradients require opt00",
            ));
        }
        if !self.has_ordered_pair_stage() {
            return Err(CudaError::InvalidInput(
                "staged ordered MC requires a workspace with preallocated pair staging",
            ));
        }
        self.launch_impl(grid, options, Some(ORDERED_PAIR_FLAG), include_current)
    }

    /// Like [`Self::launch_opt01_trial`], returning a lease-backed `'static`
    /// handle backed by this workspace's `GpuGridBufferLease`.
    pub fn launch_leased_opt01_trial(
        &mut self,
        grid: &GpuReceptorGrid,
        options: McChunkOptions,
        trial: crate::Opt01Trial,
    ) -> Result<PendingMcChunk<'static>, CudaError> {
        if options.optimizer != CudaLocalOptimizerVariant::Opt01Lbfgs {
            return Err(CudaError::InvalidInput("OPT-01 trial requires opt01"));
        }
        self.launch_impl(grid, options, Some(trial.flags()), true)
    }

    fn launch_impl<'pending>(
        &mut self,
        grid: &GpuReceptorGrid,
        options: McChunkOptions,
        warp4_flags: Option<u32>,
        include_current: bool,
    ) -> Result<PendingMcChunk<'pending>, CudaError> {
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
            let mut mc_cfg = options.device_config(self.pivot_ref, self.profile);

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
            // Only the ordered OPT-00 policy reads the ordered buffers, so only
            // that launch leases them to the stream.
            let ordered_pairs = warp4_flags.is_some_and(|f| f & ORDERED_PAIR_FLAG != 0);
            if cuda.ordered.as_ref().is_some_and(|o| o.staged_only)
                && (!ordered_pairs
                    || options.optimizer != CudaLocalOptimizerVariant::Opt00Bfgs
                    || self.profile != CudaScoringProfile::Vina)
            {
                return Err(CudaError::InvalidInput(
                    "compact workspace requires staged Vina OPT00",
                ));
            }
            cuda.kernel.select(if let Some(flags) = warp4_flags {
                if cuda.repulsion.is_some()
                    || cuda.exchange.is_some()
                    || !matches!(
                        cuda.warp_policy,
                        McWarpPolicy::Auto | McWarpPolicy::Fixed(McChunkMode::Warp4)
                    )
                {
                    return Err(CudaError::InvalidInput(
                        "experimental launch requires ordinary MC and auto or four warps",
                    ));
                }
                mc_cfg.opt.lbfgs_history |= flags;
                if ordered_pairs
                    && cuda.ordered.is_some()
                    && options.optimizer == CudaLocalOptimizerVariant::Opt00Bfgs
                    && self.profile == CudaScoringProfile::Vina
                {
                    McChunkMode::Warp4Opt00
                } else {
                    McChunkMode::Warp4
                }
            } else if cuda.exchange.is_some() {
                McChunkMode::Exchange
            } else {
                cuda.warp_policy.select(
                    cuda.device_shape,
                    self.num_atoms,
                    self.num_torsions,
                    num_chains,
                )
            })?;
            // A driver error can surface after work has been enqueued.
            self.in_flight = true;
            let mut kernel_may_have_run = false;
            let mut enqueue = || -> Result<(ChunkEvents, f64), CudaError> {
                let htod_start = Instant::now();
                cuda.pinned_mc_cfg.as_mut_slice()?[0] = mc_cfg;
                cuda.mc_config
                    .copy_from_pinned_async(&cuda.pinned_mc_cfg, 1, &cuda.stream)?;
                let htod_ms = htod_start.elapsed().as_secs_f64() * 1000.0;
                let (begin, kernel_end, snapshot_ready) = match cuda.cached_events.take() {
                    Some(events) => (events.begin, events.kernel_end, events.snapshot_ready),
                    None => (
                        crate::CudaEvent::create(Arc::clone(&self.context))?,
                        crate::CudaEvent::create(Arc::clone(&self.context))?,
                        std::rc::Rc::new(crate::CudaEvent::create(Arc::clone(&self.context))?),
                    ),
                };
                begin.record(&cuda.stream)?;
                let launch = cuda.kernel.launch_mc_chunk(
                    &cuda.stream,
                    cuda.grid.values(),
                    cuda.repulsion.as_ref().map(|g| g.values()),
                    cuda.observations.as_ref().filter(|log| log.enabled),
                    cuda.exchange.as_ref(),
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
                    cuda.ordered
                        .as_ref()
                        .filter(|_| ordered_pairs)
                        .map(|o| (&o.pair_stage, &o.torsion_plan)),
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
                kernel_end.record(&cuda.stream)?;
                // Queue the snapshot on its owner stream immediately. Other
                // streams can compute while these copies are in flight. Never
                // expose pinned storage until finish_chunk drains the stream.
                let n = num_chains as usize;
                let tor_len = n * self.num_torsions as usize;
                if self.init_upload_pending {
                    cuda.chain_states.copy_to_pinned_same_stream_async(
                        &mut cuda.pinned_states,
                        n,
                        &cuda.stream,
                    )?;
                    if include_current {
                        cuda.cur_trans.copy_to_pinned_same_stream_async(
                            &mut cuda.pinned_cur_t,
                            n,
                            &cuda.stream,
                        )?;
                        cuda.cur_quat.copy_to_pinned_same_stream_async(
                            &mut cuda.pinned_cur_q,
                            n,
                            &cuda.stream,
                        )?;
                        cuda.cur_torsions.copy_to_pinned_same_stream_async(
                            &mut cuda.pinned_cur_tor,
                            tor_len,
                            &cuda.stream,
                        )?;
                    }
                    cuda.best_trans.copy_to_pinned_same_stream_async(
                        &mut cuda.pinned_best_t,
                        n,
                        &cuda.stream,
                    )?;
                    cuda.best_quat.copy_to_pinned_same_stream_async(
                        &mut cuda.pinned_best_q,
                        n,
                        &cuda.stream,
                    )?;
                    cuda.best_torsions.copy_to_pinned_same_stream_async(
                        &mut cuda.pinned_best_tor,
                        tor_len,
                        &cuda.stream,
                    )?;
                } else {
                    cuda.chain_states.copy_to_pinned_async(
                        &mut cuda.pinned_states,
                        n,
                        &cuda.stream,
                    )?;
                    if include_current {
                        cuda.cur_trans.copy_to_pinned_async(
                            &mut cuda.pinned_cur_t,
                            n,
                            &cuda.stream,
                        )?;
                        cuda.cur_quat.copy_to_pinned_async(
                            &mut cuda.pinned_cur_q,
                            n,
                            &cuda.stream,
                        )?;
                        cuda.cur_torsions.copy_to_pinned_async(
                            &mut cuda.pinned_cur_tor,
                            tor_len,
                            &cuda.stream,
                        )?;
                    }
                    cuda.best_trans.copy_to_pinned_async(
                        &mut cuda.pinned_best_t,
                        n,
                        &cuda.stream,
                    )?;
                    cuda.best_quat.copy_to_pinned_async(
                        &mut cuda.pinned_best_q,
                        n,
                        &cuda.stream,
                    )?;
                    cuda.best_torsions.copy_to_pinned_async(
                        &mut cuda.pinned_best_tor,
                        tor_len,
                        &cuda.stream,
                    )?;
                }
                snapshot_ready.record(&cuda.stream)?;
                Ok((
                    ChunkEvents {
                        begin,
                        kernel_end,
                        snapshot_ready,
                    },
                    htod_ms,
                ))
            };

            match enqueue() {
                Ok((events, htod_ms)) => {
                    let pending_end = std::rc::Rc::downgrade(&events.snapshot_ready);
                    cuda.timing_events = Some(events);
                    self.launch_generation = self.launch_generation.wrapping_add(1);
                    Ok(PendingMcChunk {
                        workspace_id: self.workspace_id,
                        generation: self.launch_generation,
                        end: pending_end,
                        htod_ms,
                        total_start,
                        include_current,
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
        self.finish_chunk_reusing(pending, &mut None, None)
    }

    /// Like [`Self::finish_chunk`], consuming the previous result for host storage
    /// only on success. Errors leave the last completed work receipt intact.
    /// Optional profiling uses the same barrier and transfers; no extra queries.
    pub fn finish_chunk_reusing(
        &mut self,
        mut pending: PendingMcChunk<'_>,
        previous: &mut Option<McChunkResult>,
        profile: Option<&mut McFinishProfile>,
    ) -> Result<McChunkResult, CudaError> {
        #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
        {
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
            let include_current = pending.include_current;
            // Detach the caller's weak event handle without triggering
            // `PendingMcChunk::drop`'s fallback `event.synchronize()`. The
            // stream barrier below completes the chunk and lets `events` be
            // recycled safely with zero aliasing weak refs.
            pending.end = std::rc::Weak::new();
            drop(pending);

            let cuda = self.cuda.as_mut().ok_or(CudaError::InvalidInput(
                "MC workspace is poisoned after a failed stream synchronization",
            ))?;
            let events = cuda.timing_events.take().expect("active chunk owns events");
            let finish_io = || -> Result<_, CudaError> {
                // The workspace stream owns the kernel, D2H transfers and
                // snapshot marker. This barrier also retires pinned leases.
                // Do not wait separately on the marker in the normal path.
                let sync = profile.is_some().then(std::time::Instant::now);
                cuda.stream.synchronize()?;
                Ok((
                    sync.map(|start| start.elapsed()),
                    f64::from(events.begin.elapsed_ms(&events.kernel_end)?),
                    f64::from(events.kernel_end.elapsed_ms(&events.snapshot_ready)?),
                ))
            };

            let (stream_sync, kernel_ms, dtoh_ms) = match finish_io() {
                Ok(times) => {
                    self.in_flight = false;
                    self.desc_upload_pending = false;
                    self.init_upload_pending = false;
                    times
                }
                Err(err) => {
                    self.in_flight = !cuda.stream.drain();
                    self.desc_upload_pending = false;
                    self.init_upload_pending = false;
                    self.poisoned = true;
                    return Err(err);
                }
            };

            let decode = stream_sync.map(|_| std::time::Instant::now());
            let host_states = &cuda.pinned_states.as_slice()?[..n];
            let current = if include_current {
                Some(SnapshotPoses {
                    translations: &cuda.pinned_cur_t.as_slice()?[..n],
                    orientations: &cuda.pinned_cur_q.as_slice()?[..n],
                    torsions: &cuda.pinned_cur_tor.as_slice()?[..tor_len],
                })
            } else {
                None
            };
            let host_best_t = &cuda.pinned_best_t.as_slice()?[..n];
            let host_best_q = &cuda.pinned_best_q.as_slice()?[..n];
            let host_best_tor = &cuda.pinned_best_tor.as_slice()?[..tor_len];

            let (chains, best_feasible_chain, total_evaluations, total_iterations) =
                decode_snapshots_opt(
                    host_states,
                    current,
                    SnapshotPoses {
                        translations: host_best_t,
                        orientations: host_best_q,
                        torsions: host_best_tor,
                    },
                    nt,
                    previous.take().map(|r| r.chains).unwrap_or_default(),
                    |i| cuda.repulsion.is_none() || steric::GpuStericEpoch::lambda(i) == Some(1.0),
                );
            if std::rc::Rc::strong_count(&events.snapshot_ready) == 1
                && std::rc::Rc::weak_count(&events.snapshot_ready) == 0
            {
                cuda.cached_events = Some(events);
            }

            if let (Some(out), Some(stream_sync), Some(start)) = (profile, stream_sync, decode) {
                *out = McFinishProfile {
                    stream_sync,
                    snapshot_decode: start.elapsed(),
                };
            }
            Ok(McChunkResult {
                include_current,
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
            let _ = (pending, previous, profile);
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
            if self.in_flight || self.init_upload_pending {
                let cuda = self.cuda.as_mut().ok_or(CudaError::InvalidInput(
                    "MC workspace is poisoned after a failed stream synchronization",
                ))?;
                let wait = cuda.stream.synchronize();
                cuda.timing_events = None;
                match wait {
                    Ok(()) => {
                        self.in_flight = false;
                        self.desc_upload_pending = false;
                        self.init_upload_pending = false;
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

    #[test]
    fn snapshot_best_only_clears_current_and_keeps_best_exact() {
        let states = [FdMcChainStateF32 {
            total_evaluations: 42,
            total_iterations: 7,
            best_total_energy: -5.0,
            has_best: 1,
            best_feasible: 1,
            ..Default::default()
        }];
        let t = [FdVec3F32 {
            x: 1.0,
            y: 2.0,
            z: 3.0,
            _pad: 0.0,
        }];
        let q = [FdVec4F32 {
            w: 1.0,
            x: 0.0,
            y: 0.0,
            z: 0.0,
        }];
        let angles = [0.25f32, -0.5];
        let prior = vec![McChainSnapshot {
            state: states[0],
            cur_pose: LocalOptPoseF32 {
                translation: [99.0; 3],
                orientation: [99.0; 4],
                torsions: vec![9.0, 8.0],
            },
            best_pose: LocalOptPoseF32 {
                translation: [0.0; 3],
                orientation: [0.0; 4],
                torsions: Vec::new(),
            },
        }];
        let cur_ptr = prior[0].cur_pose.torsions.as_ptr();
        let (chains, winner, evals, iters) = decode_snapshots_opt(
            &states,
            None,
            SnapshotPoses {
                translations: &t,
                orientations: &q,
                torsions: &angles,
            },
            2,
            prior,
            |_| true,
        );
        assert_eq!((winner, evals, iters), (Some(0), 42, 7));
        assert_eq!(chains[0].cur_pose.translation, [0.0; 3]);
        assert_eq!(chains[0].cur_pose.orientation, [0.0; 4]);
        assert!(chains[0].cur_pose.torsions.is_empty());
        assert_eq!(chains[0].cur_pose.torsions.as_ptr(), cur_ptr);
        assert_eq!(chains[0].best_pose.translation, [1.0, 2.0, 3.0]);
        assert_eq!(chains[0].best_pose.orientation, [1.0, 0.0, 0.0, 0.0]);
        assert_eq!(chains[0].best_pose.torsions, angles);
    }

    #[test]
    fn mc_chunk_slot_count_must_fit_before_upload() {
        let mut options = McChunkOptions {
            chunk_steps: u32::MAX - 4,
            ..Default::default()
        };
        options.validate().unwrap();
        options.chunk_steps += 1;
        assert!(matches!(
            options.validate(),
            Err(CudaError::InvalidInput(_))
        ));
    }

    #[test]
    fn best_only_snapshot_clears_current_and_preserves_storage() {
        let n = 1024;
        let nt = 8;
        let states: Vec<_> = (0..n)
            .map(|i| FdMcChainStateF32 {
                total_evaluations: 101,
                total_iterations: 16,
                has_best: 1,
                best_feasible: 1,
                best_total_energy: -(i as f32),
                ..Default::default()
            })
            .collect();
        let t = vec![
            FdVec3F32 {
                x: -0.0,
                y: 1.,
                ..Default::default()
            };
            n
        ];
        let q = vec![
            FdVec4F32 {
                w: 1.,
                ..Default::default()
            };
            n
        ];
        let angles = vec![-0.0; n * nt];
        let poses = || SnapshotPoses {
            translations: &t,
            orientations: &q,
            torsions: &angles,
        };
        let decode = |chains, full: bool| {
            decode_snapshots_opt(&states, full.then(poses), poses(), nt, chains, |_| true)
        };
        let (first, ..) = decode(Vec::new(), true);
        let ptr = first[0].cur_pose.torsions.as_ptr();
        let (mut chains, winner, evals, iters) = decode(first, false);
        assert_eq!(
            (winner, evals, iters),
            (Some(n - 1), 101 * n as u64, 16 * n as u64)
        );
        for c in &chains {
            assert_eq!(c.cur_pose.translation, [0.; 3]);
            assert_eq!(c.cur_pose.orientation, [0.; 4]);
            assert!(c.cur_pose.torsions.is_empty());
            assert_eq!(c.best_pose.torsions[7].to_bits(), (-0.0f32).to_bits());
        }
        (chains, ..) = decode(chains, true);
        assert_eq!(chains[0].cur_pose.torsions.as_ptr(), ptr);
        assert_eq!(
            chains[0].cur_pose.translation[0].to_bits(),
            (-0.0f32).to_bits()
        );
        if std::env::var_os("FD_BENCH_SNAPSHOT_REUSE").is_some() {
            for full in [false, true] {
                let start = std::time::Instant::now();
                for _ in 0..2000 {
                    (chains, ..) = std::hint::black_box(decode(chains, full));
                }
                eprintln!("snapshot_full_{full}_ns={}", start.elapsed().as_nanos());
            }
        }
    }

    #[test]
    fn snapshot_batch_reuse_preserves_slices_effort_and_ranking() {
        let states: Vec<_> = [-2., -9., -12., -11., -2.]
            .into_iter()
            .enumerate()
            .map(|(i, energy)| FdMcChainStateF32 {
                total_evaluations: u32::MAX - i as u32,
                total_iterations: i as u32,
                best_total_energy: energy,
                has_best: u32::from(i != 2),
                best_feasible: u32::from(i != 3),
                ..Default::default()
            })
            .collect();
        let t: Vec<_> = (0..10)
            .map(|i| FdVec3F32 {
                x: i as f32,
                ..Default::default()
            })
            .collect();
        let q: Vec<_> = (0..10)
            .map(|i| FdVec4F32 {
                w: -(i as f32),
                ..Default::default()
            })
            .collect();
        let angles: Vec<_> = (0..30).map(|i| i as f32 + 0.5).collect();
        let mut previous = Vec::new();
        for (n, nt, filtered, expected) in [
            (5, 3, false, 1),
            (2, 0, true, 0),
            (5, 2, true, 0),
            (1, 1, false, 0),
        ] {
            let poses = |start: usize| SnapshotPoses {
                translations: &t[start..start + n],
                orientations: &q[start..start + n],
                torsions: &angles[start * nt..(start + n) * nt],
            };
            let ptr = previous.as_ptr();
            let reuse = !previous.is_empty();
            let (chains, winner, evals, iters) =
                decode_snapshots(&states[..n], poses(0), poses(5), nt, previous, |i| {
                    !filtered || i % 4 == 0
                });
            assert_eq!(chains.len(), n);
            if reuse {
                assert_eq!(chains.as_ptr(), ptr);
            }
            assert_eq!(winner, Some(expected));
            let steps = (n * (n - 1) / 2) as u64;
            assert_eq!(
                (evals, iters),
                (n as u64 * u64::from(u32::MAX) - steps, steps)
            );
            for (i, c) in chains.iter().enumerate() {
                assert_eq!(c.state, states[i]);
                for (index, pose) in [(i, &c.cur_pose), (5 + i, &c.best_pose)] {
                    assert_eq!(pose.translation[0], index as f32);
                    assert_eq!(pose.orientation[0].to_bits(), (-(index as f32)).to_bits());
                    assert_eq!(pose.torsions, angles[index * nt..(index + 1) * nt]);
                }
            }
            previous = chains;
        }
    }

    #[test]
    fn snapshot_reuse_replaces_every_component_and_retains_angle_storage() {
        let t = FdVec3F32 {
            x: -0.0,
            y: 2.0,
            z: -3.0,
            _pad: 0.0,
        };
        let q = FdVec4F32 {
            w: 0.5,
            x: -0.5,
            y: 0.5,
            z: -0.5,
        };
        let mut pose = LocalOptPoseF32 {
            translation: [99.; 3],
            orientation: [99.; 4],
            torsions: vec![99.; 64],
        };
        let storage = pose.torsions.as_ptr();
        for n in [64, 3, 0, 8, 32, 64] {
            let angles: Vec<_> = (0..n).map(|i| -(i as f32)).collect();
            pose = snapshot_pose(t, q, &angles, Some(&mut pose));
            assert_eq!(pose.torsions.as_ptr(), storage);
            assert_eq!(
                pose.translation.map(f32::to_bits),
                [-0.0, 2., -3.].map(f32::to_bits)
            );
            assert_eq!(pose.orientation, [0.5, -0.5, 0.5, -0.5]);
            assert!(pose
                .torsions
                .iter()
                .map(|x| x.to_bits())
                .eq(angles.iter().map(|x| x.to_bits())));
            assert_eq!(pose, snapshot_pose(t, q, &angles, None));
        }
    }

    #[test]
    fn decode_snapshots_opt_matches_reference_across_reuse_and_edge_cases() {
        fn pose_bits(p: &LocalOptPoseF32) -> Vec<u32> {
            p.translation
                .iter()
                .chain(&p.orientation)
                .chain(&p.torsions)
                .map(|x| x.to_bits())
                .collect()
        }

        fn reference_decode(
            states: &[FdMcChainStateF32],
            current: Option<SnapshotPoses<'_>>,
            best: SnapshotPoses<'_>,
            nt: usize,
            rankable: impl Fn(usize) -> bool,
        ) -> (Vec<McChainSnapshot>, Option<usize>, u64, u64) {
            let mut chains = Vec::with_capacity(states.len());
            let mut winner: Option<usize> = None;
            let mut evals = 0u64;
            let mut iters = 0u64;
            for (i, &st) in states.iter().enumerate() {
                evals += u64::from(st.total_evaluations);
                iters += u64::from(st.total_iterations);
                if rankable(i)
                    && st.has_best != 0
                    && st.best_feasible != 0
                    && winner
                        .is_none_or(|prev| st.best_total_energy < states[prev].best_total_energy)
                {
                    winner = Some(i);
                }
                let cur_pose = match &current {
                    Some(p) => snapshot_pose(
                        p.translations[i],
                        p.orientations[i],
                        &p.torsions[i * nt..(i + 1) * nt],
                        None,
                    ),
                    None => LocalOptPoseF32 {
                        translation: [0.0; 3],
                        orientation: [0.0; 4],
                        torsions: Vec::new(),
                    },
                };
                let best_pose = snapshot_pose(
                    best.translations[i],
                    best.orientations[i],
                    &best.torsions[i * nt..(i + 1) * nt],
                    None,
                );
                chains.push(McChainSnapshot {
                    state: st,
                    cur_pose,
                    best_pose,
                });
            }
            (chains, winner, evals, iters)
        }

        let energies = [
            -0.0f32,
            f32::NAN,
            -4.5,
            -4.5,
            -9.25,
            -9.25,
            f32::NEG_INFINITY,
            -1.0,
        ];
        let mut reused: Vec<McChainSnapshot> = Vec::new();
        for (step, &(n, nt, include_current, nan_first, filtered)) in [
            (0usize, 0usize, false, false, false),
            (5, 4, true, false, false),
            (5, 4, false, false, true),
            (5, 4, false, true, false),
            (3, 0, false, false, false),
            (3, 0, true, false, true),
            (8, 3, true, false, false),
            (8, 3, false, false, true),
            (8, 3, false, true, false),
            (0, 5, true, false, false),
        ]
        .iter()
        .enumerate()
        {
            let states: Vec<_> = (0..n)
                .map(|i| FdMcChainStateF32 {
                    total_evaluations: u32::MAX - (i as u32 + step as u32),
                    total_iterations: (i as u32 + 1) * (step as u32 + 1),
                    best_total_energy: if nan_first && i == 0 {
                        f32::NAN
                    } else {
                        energies[(i + step) % energies.len()]
                    },
                    has_best: u32::from(!(i == 2 && !nan_first)),
                    best_feasible: u32::from(!(i == 6 && !nan_first)),
                    ..Default::default()
                })
                .collect();
            let cur_t: Vec<_> = (0..n)
                .map(|i| FdVec3F32 {
                    x: if i % 2 == 0 { -0.0 } else { i as f32 },
                    y: step as f32,
                    z: -(i as f32),
                    _pad: 0.0,
                })
                .collect();
            let cur_q: Vec<_> = (0..n)
                .map(|i| FdVec4F32 {
                    w: 1.0,
                    x: -(i as f32) * 0.25,
                    y: 0.0,
                    z: -0.0,
                })
                .collect();
            let cur_tor: Vec<f32> = (0..n * nt)
                .map(|k| if k == 0 { -0.0 } else { k as f32 + step as f32 })
                .collect();
            let best_t: Vec<_> = cur_t
                .iter()
                .map(|t| FdVec3F32 {
                    x: t.x + 10.0,
                    y: -t.y,
                    z: t.z - 0.5,
                    _pad: 0.0,
                })
                .collect();
            let best_q: Vec<_> = cur_q
                .iter()
                .map(|q| FdVec4F32 {
                    w: -q.w,
                    x: q.x,
                    y: 0.5,
                    z: q.z,
                })
                .collect();
            let best_tor: Vec<f32> = cur_tor.iter().map(|&v| -v).collect();

            let prev_best_ptrs: Vec<(*const f32, usize)> = reused
                .iter()
                .map(|c| {
                    (
                        c.best_pose.torsions.as_ptr(),
                        c.best_pose.torsions.capacity(),
                    )
                })
                .collect();
            let prev_cur_ptrs: Vec<(*const f32, usize)> = reused
                .iter()
                .map(|c| (c.cur_pose.torsions.as_ptr(), c.cur_pose.torsions.capacity()))
                .collect();

            let make_cur = || {
                include_current.then_some(SnapshotPoses {
                    translations: &cur_t,
                    orientations: &cur_q,
                    torsions: &cur_tor,
                })
            };
            let make_best = || SnapshotPoses {
                translations: &best_t,
                orientations: &best_q,
                torsions: &best_tor,
            };
            let rankable = |i: usize| !filtered || i % 2 == 1;

            let (want_chains, want_winner, want_evals, want_iters) =
                reference_decode(&states, make_cur(), make_best(), nt, rankable);
            let (got_chains, got_winner, got_evals, got_iters) =
                decode_snapshots_opt(&states, make_cur(), make_best(), nt, reused, rankable);

            assert_eq!(
                (got_winner, got_evals, got_iters),
                (want_winner, want_evals, want_iters),
                "step {step}"
            );
            assert_eq!(got_chains.len(), want_chains.len(), "step {step}");
            for (i, (got, want)) in got_chains.iter().zip(&want_chains).enumerate() {
                assert_eq!(
                    got.state.best_total_energy.to_bits(),
                    want.state.best_total_energy.to_bits(),
                    "step {step} chain {i} energy bits"
                );
                assert_eq!(got.state.total_evaluations, want.state.total_evaluations);
                assert_eq!(got.state.total_iterations, want.state.total_iterations);
                assert_eq!(
                    pose_bits(&got.cur_pose),
                    pose_bits(&want.cur_pose),
                    "step {step} chain {i} cur_pose"
                );
                assert_eq!(
                    pose_bits(&got.best_pose),
                    pose_bits(&want.best_pose),
                    "step {step} chain {i} best_pose"
                );
                if let Some(&(ptr, cap)) = prev_best_ptrs.get(i) {
                    if cap >= nt && cap > 0 {
                        assert_eq!(
                            got.best_pose.torsions.as_ptr(),
                            ptr,
                            "step {step} chain {i} best_pose storage reused"
                        );
                    }
                }
                if let Some(&(ptr, cap)) = prev_cur_ptrs.get(i) {
                    let cur_need = if include_current { nt } else { 0 };
                    if cap >= cur_need && cap > 0 {
                        assert_eq!(
                            got.cur_pose.torsions.as_ptr(),
                            ptr,
                            "step {step} chain {i} cur_pose storage reused"
                        );
                    }
                }
            }
            reused = got_chains;
        }
    }
    use std::mem::{align_of, offset_of, size_of};

    #[test]
    fn local_solve_counts_classify_kernel_counters_and_reject_impossible_ones() {
        let counts = |st: FdMcChainStateF32, max| McLocalSolveCounts::from_chain_state(&st, max);
        // One failed init retry, a truncated init success, 16 proposals:
        // 6 accepted, 8 MC-rejected, 2 local failures, 3 truncated, 1 infeasible.
        let mixed = FdMcChainStateF32 {
            initialized: 1,
            proposals_attempted: 16,
            proposals_accepted_mc: 6,
            proposals_rejected_mc: 8,
            proposals_rejected_local: 3,
            proposals_truncated_local: 4,
            proposals_infeasible: 1,
            ..Default::default()
        };
        let c = counts(mixed, 4).unwrap();
        assert_eq!(
            c,
            McLocalSolveCounts {
                init_attempts: 2,
                init_failures: 1,
                proposal_solves: 16,
                proposal_failures: 2,
                converged: 11,
                truncated: 4,
                failed: 3,
                infeasible: 1,
            }
        );
        assert_eq!(c.solves(), c.converged + c.truncated + c.failed);

        let all_init_failed = FdMcChainStateF32 {
            initialized: 2,
            proposals_rejected_local: 4,
            ..Default::default()
        };
        let c = counts(all_init_failed, 4).unwrap();
        assert_eq!((c.init_attempts, c.failed, c.converged), (4, 4, 0));
        // A zero budget never attempts initialization.
        let unfunded = FdMcChainStateF32 {
            initialized: 2,
            ..Default::default()
        };
        assert_eq!(counts(unfunded, 1).unwrap(), McLocalSolveCounts::default());
        assert_eq!(
            counts(FdMcChainStateF32::default(), 4).unwrap(),
            McLocalSolveCounts::default()
        );
        // Steric v1 permits a fifth initialization solve.
        assert!(counts(
            FdMcChainStateF32 {
                proposals_rejected_local: 5,
                ..all_init_failed
            },
            5
        )
        .is_ok());

        for (bad, max) in [
            (
                FdMcChainStateF32 {
                    initialized: 3,
                    ..mixed
                },
                4,
            ),
            // More MC decisions than proposals.
            (
                FdMcChainStateF32 {
                    proposals_attempted: 13,
                    ..mixed
                },
                4,
            ),
            // Fewer local rejections than proposal-level failures.
            (
                FdMcChainStateF32 {
                    proposals_rejected_local: 1,
                    ..mixed
                },
                4,
            ),
            // An initialized chain used every retry and still failed one.
            (
                FdMcChainStateF32 {
                    proposals_rejected_local: 6,
                    ..mixed
                },
                4,
            ),
            (
                FdMcChainStateF32 {
                    proposals_rejected_local: 5,
                    ..all_init_failed
                },
                4,
            ),
            (
                FdMcChainStateF32 {
                    proposals_rejected_local: 1,
                    initialized: 0,
                    ..Default::default()
                },
                4,
            ),
            (
                FdMcChainStateF32 {
                    proposals_attempted: 1,
                    proposals_rejected_local: 5,
                    ..all_init_failed
                },
                4,
            ),
            // Truncation or infeasibility on more solves than were eligible.
            (
                FdMcChainStateF32 {
                    proposals_truncated_local: 16,
                    ..mixed
                },
                4,
            ),
            (
                FdMcChainStateF32 {
                    proposals_infeasible: 16,
                    ..mixed
                },
                4,
            ),
            (
                FdMcChainStateF32 {
                    proposals_truncated_local: 1,
                    ..all_init_failed
                },
                4,
            ),
            (
                FdMcChainStateF32 {
                    proposals_accepted_mc: u32::MAX,
                    ..mixed
                },
                4,
            ),
            (mixed, 0),
            (mixed, 6),
        ] {
            assert!(
                matches!(counts(bad, max), Err(CudaError::InvalidInput(_))),
                "{bad:?}"
            );
        }
        let sum = McLocalSolveCounts::from_chain_states([&mixed, &all_init_failed], 4).unwrap();
        assert_eq!((sum.solves(), sum.failed, sum.truncated), (22, 7, 4));
        assert!(McLocalSolveCounts::from_chain_states([&mixed, &mixed], 0).is_err());
    }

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
        for atoms in [1, 31, 32, 64] {
            assert_eq!(auto.select(device, atoms, 0, 1024), McChunkMode::Warp4);
        }
        for (shape, atoms, chains) in [
            (device, 65, 1024),
            (device, 32, 1023),
            (device, 32, 1025),
            ((9, 100), 32, 1024),
            ((12, 0), 32, 1024),
        ] {
            assert_eq!(auto.select(shape, atoms, 8, chains), McChunkMode::Legacy);
        }
        assert_eq!(
            McWarpPolicy::Fixed(McChunkMode::Legacy).select(device, 32, 8, 1024),
            McChunkMode::Legacy
        );
        assert_eq!(auto.select(device, 32, 8, 1), McChunkMode::Warp2);
        assert_eq!(auto.select(device, 32, 8, 396), McChunkMode::Warp2);
        assert_eq!(auto.select(device, 32, 8, 397), McChunkMode::Legacy);
        assert_eq!(auto.select(device, 64, 8, 396), McChunkMode::Warp2);
        assert_eq!(auto.select(device, 65, 8, 396), McChunkMode::Legacy);
        assert_eq!(auto.select(device, 32, 8, 0), McChunkMode::Legacy);
        assert_eq!(auto.select(device, 31, 8, 8), McChunkMode::Warp2);
        assert_eq!(auto.select(device, 12, 1, 64), McChunkMode::Warp2);
        assert_eq!(auto.select(device, 12, 1, 397), McChunkMode::Legacy);
        assert_eq!(auto.select((9, 100), 12, 1, 64), McChunkMode::Legacy);
        assert_eq!(auto.select(device, 0, 0, 64), McChunkMode::Legacy);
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
    fn terminal_counts_distinguish_budget_stops_from_incomplete_initialization() {
        let failed = FdMcChainStateF32 {
            initialized: 2,
            proposals_rejected_local: 4,
            total_evaluations: 94,
            remaining_evals: 20,
            ..Default::default()
        };
        let spent = FdMcChainStateF32 {
            proposals_rejected_local: 2,
            remaining_evals: 0,
            budget_exhausted: 1,
            ..failed
        };
        let ok = FdMcChainStateF32 {
            initialized: 1,
            has_best: 1,
            best_feasible: 1,
            proposals_rejected_local: 0,
            proposals_accepted_mc: 1,
            proposals_attempted: 1,
            proposal_index: 1,
            ..failed
        };
        let states = [&failed, &spent, &ok];
        let counts = McLocalSolveCounts::from_terminal_chain_states(states, 4).unwrap();
        assert_eq!(
            counts,
            McLocalSolveCounts::from_chain_states(states, 4).unwrap()
        );
        assert_eq!((counts.init_attempts, counts.init_failures), (7, 6));
        for bad in [
            FdMcChainStateF32::default(),
            FdMcChainStateF32 {
                proposals_rejected_local: 3,
                ..failed
            },
            FdMcChainStateF32 {
                has_best: 1,
                ..failed
            },
            FdMcChainStateF32 { has_best: 0, ..ok },
            FdMcChainStateF32 {
                proposal_index: 2,
                ..ok
            },
            FdMcChainStateF32 {
                total_iterations: 93,
                ..ok
            },
            FdMcChainStateF32 {
                budget_exhausted: 0,
                ..spent
            },
            FdMcChainStateF32 {
                budget_exhausted: 1,
                ..failed
            },
        ] {
            assert!(McLocalSolveCounts::from_chain_state(&bad, 4).is_ok());
            assert!(McLocalSolveCounts::from_terminal_chain_states([&ok, &bad], 4).is_err());
        }
        let zero = FdMcChainStateF32 {
            total_evaluations: 0,
            proposals_rejected_local: 0,
            ..spent
        };
        let setup_failed = FdMcChainStateF32 {
            total_evaluations: 0,
            ..failed
        };
        McLocalSolveCounts::from_terminal_chain_states([&zero, &setup_failed], 4).unwrap();
        let invalid = [
            FdMcChainStateF32 {
                proposals_rejected_local: 1,
                ..zero
            },
            FdMcChainStateF32 {
                best_feasible: 0,
                ..ok
            },
            FdMcChainStateF32 {
                best_feasible: 2,
                ..ok
            },
            FdMcChainStateF32 { best_step: 2, ..ok },
            FdMcChainStateF32 {
                best_step: 1,
                proposals_accepted_mc: 0,
                proposals_rejected_local: 1,
                ..ok
            },
            FdMcChainStateF32 {
                remaining_evals: u32::MAX,
                ..ok
            },
            FdMcChainStateF32 {
                total_iterations: 94,
                ..failed
            },
        ];
        let accepted: Vec<_> = invalid
            .iter()
            .enumerate()
            .filter_map(|(i, s)| {
                McLocalSolveCounts::from_terminal_chain_states([s], 4)
                    .is_ok()
                    .then_some(i)
            })
            .collect();
        assert!(accepted.is_empty(), "invalid states accepted: {accepted:?}");
        for cap in [0, 4, 5] {
            assert!(McLocalSolveCounts::from_terminal_chain_states([], cap).is_err());
        }
    }

    #[test]
    fn ordered_pair_stage_spans_cover_every_chain_and_tile_slot() {
        // One addressable element even without pairs, and the exact product
        // otherwise: three planes of `pairs` floats per chain.
        assert_eq!(ordered_pair_stage_elements(1024, 0), Some(1));
        assert_eq!(ordered_pair_stage_elements(0, 256), Some(1));
        assert_eq!(ordered_pair_stage_elements(1, 1), Some(3));
        assert_eq!(ordered_pair_stage_elements(1024, 256), Some(786_432));
        assert_eq!(ordered_pair_stage_elements(usize::MAX, 2), None);
        assert_eq!(ordered_pair_stage_elements(usize::MAX / 2, 3), None);

        // Monotone in both arguments, which is what makes a workspace sized
        // from `max_chains` and the immutable pair capacity sufficient for
        // every smaller active launch and every rebound ligand.
        let capacity = ordered_pair_stage_elements(64, 40).unwrap();
        for chains in 1..=64usize {
            for pairs in 0..=40usize {
                let needed = ordered_pair_stage_elements(chains, pairs).unwrap();
                assert!(
                    needed <= capacity,
                    "chains={chains} pairs={pairs}: {needed} > {capacity}"
                );
            }
        }

        // Independent oracle for the device indexing: chain-major spans of
        // three planes, each lane walking its own tile-strided pair slots.
        for (chains, pairs) in [(1usize, 1usize), (3, 7), (5, 64), (2, 97)] {
            let total = ordered_pair_stage_elements(chains, pairs).unwrap();
            let mut writes = vec![0u32; total];
            for chain in 0..chains {
                let base = chain * 3 * pairs;
                for lane in 0..32usize {
                    let mut k = lane;
                    while k - lane < pairs {
                        if k < pairs {
                            for plane in 0..3usize {
                                writes[base + plane * pairs + k] += 1;
                            }
                        }
                        k += 32;
                    }
                }
            }
            assert!(
                writes.iter().all(|&n| n == 1),
                "chains={chains} pairs={pairs} staging coverage: {writes:?}"
            );
        }
    }

    #[test]
    fn staged_scratch_tracks_capacity_and_only_skips_shared_atoms() {
        for atoms in [1, 32, 63, 64, 65, 128] {
            for chains in [1, 7, 1024] {
                let full = GpuMcWorkspace::estimate_ordered_workspace_device_bytes(
                    chains, atoms, 8, 42, 96,
                )
                .unwrap();
                let compact =
                    GpuMcWorkspace::estimate_staged_opt00_bytes(chains, atoms, 8, 42, 96).unwrap();
                let saved = if atoms <= 64 {
                    (chains * atoms - 1) * 32
                } else {
                    0
                };
                assert_eq!(full - compact, saved as u64);
                assert_eq!(mc_atom_scratch(chains, atoms, false), Some(chains * atoms));
                assert_eq!(
                    mc_atom_scratch(chains, atoms, true),
                    Some(if atoms <= 64 { 1 } else { chains * atoms })
                );
            }
        }
        assert_eq!(mc_atom_scratch(usize::MAX, 64, true), None);
        let max_chains = u32::MAX as usize / 64;
        assert_eq!(mc_atom_scratch(max_chains, 64, true), Some(1));
        assert_eq!(mc_atom_scratch(max_chains + 1, 64, true), None);
        assert_eq!(
            GpuMcWorkspace::estimate_staged_opt00_bytes(max_chains + 1, 64, 0, 0, 0),
            None
        );
        assert_eq!(
            GpuMcWorkspace::estimate_staged_opt00_bytes(usize::MAX, 64, 0, 0, 0),
            None
        );
    }

    #[test]
    fn workspace_memory_sums_match_device_estimates_and_pinned_requests() {
        use GpuMcWorkspace as W;
        for (chains, capacity) in [
            (1, [1, 0, 0, 0]),
            (7, [64, 0, 0, 0]),
            (7, [64, 8, 42, 96]),
            (7, [65, 8, 42, 96]),
            (1024, [30, 6, 60, 128]),
            (4, [32, 12, 128, 256]),
        ] {
            let [a, t, m, p] = capacity;
            for (memory, estimate) in [
                (
                    W::estimate_workspace_memory(chains, capacity),
                    W::estimate_workspace_device_bytes(chains, a, t, m, p),
                ),
                (
                    W::estimate_ordered_workspace_memory(chains, capacity),
                    W::estimate_ordered_workspace_device_bytes(chains, a, t, m, p),
                ),
                (
                    W::estimate_staged_opt00_memory(chains, capacity),
                    W::estimate_staged_opt00_bytes(chains, a, t, m, p),
                ),
            ] {
                let memory = memory.unwrap();
                let d = memory.device;
                let h = memory.pinned_host;
                assert_eq!(
                    d.total_bytes,
                    d.descriptors
                        + d.config
                        + d.chain_states
                        + d.poses
                        + d.trials
                        + d.atom_scratch
                        + d.optimizer_vectors
                        + d.optimizer_aux
                        + d.pair_stage
                        + d.torsion_plan
                );
                assert_eq!(Some(d.total_bytes as u64), estimate);
                assert_eq!(
                    h.total_bytes,
                    h.descriptor_staging + h.config + h.chain_states + h.poses
                );
                // Independent ABI sizes. The packed upload omits empty
                // descriptor arrays, but the two pinned torsion buffers
                // each reserve one float even for a rigid ligand.
                assert_eq!(
                    h.descriptor_staging,
                    32 * a + 16 * t + 4 * m + 8 * p + 24 + d.torsion_plan
                );
                assert_eq!(h.config, 124);
                assert_eq!(h.chain_states, 120 * chains);
                assert_eq!(h.poses, 64 * chains + 8 * (chains * t).max(1));
                assert_eq!(d.trials, h.poses + 40 * chains);
            }
        }
    }

    #[test]
    fn workspace_memory_counts_placeholders_and_bucket_scratch() {
        use GpuMcWorkspace as W;
        let rigid = W::estimate_ordered_workspace_memory(1, [1, 0, 0, 0]).unwrap();
        assert_eq!(rigid.device.descriptors, 84);
        assert_eq!(rigid.device.pair_stage, 4);
        assert_eq!(rigid.device.torsion_plan, 4);
        assert_eq!(rigid.device.total_bytes, 1136);
        assert_eq!(rigid.pinned_host.total_bytes, 376);

        let bucket = [64, 8, 42, 96];
        let general = W::estimate_ordered_workspace_memory(7, bucket).unwrap();
        assert_eq!(general.device.atom_scratch, 14_336);
        assert_eq!(general.device.optimizer_vectors, 3136);
        assert_eq!(general.device.optimizer_aux, 5880);
        assert_eq!(general.device.pair_stage, 8064);
        assert_eq!(general.device.torsion_plan, 372);
        assert_eq!(general.device.total_bytes, 37_960);
        assert_eq!(general.pinned_host.total_bytes, 5368);
        let staged = W::estimate_staged_opt00_memory(7, bucket).unwrap();
        assert_eq!(staged.device.atom_scratch, 32);
        assert_eq!(staged.device.total_bytes, 23_656);
        assert_eq!(staged.pinned_host, general.pinned_host);
        let large = [65, 8, 42, 96];
        assert_eq!(
            W::estimate_staged_opt00_memory(7, large),
            W::estimate_ordered_workspace_memory(7, large)
        );
        let dense = W::estimate_workspace_memory(4, [32, 12, 128, 256]).unwrap();
        assert_eq!(dense.device.optimizer_aux, 5184);
        assert_eq!(dense.device.total_bytes, 17_428);
        assert_eq!(dense.pinned_host.total_bytes, 5044);
    }

    #[test]
    fn workspace_memory_rejects_invalid_spans_and_overflow() {
        use GpuMcWorkspace as W;
        for estimate in [
            W::estimate_workspace_memory,
            W::estimate_ordered_workspace_memory,
            W::estimate_staged_opt00_memory,
        ] {
            assert!(estimate(0, [1, 0, 0, 0]).is_none());
            assert!(estimate(1, [0, 0, 0, 0]).is_none());
            assert!(estimate(usize::MAX, [1, 0, 0, 0]).is_none());
            assert!(estimate(u32::MAX as usize / 64 + 1, [64, 0, 0, 0]).is_none());
            assert!(estimate(1, [1, usize::MAX, 0, 0]).is_none());
            assert!(estimate(1, [1, 0, usize::MAX, 0]).is_none());
            assert!(estimate(1, [1, 0, 0, usize::MAX / 8]).is_none());
        }
        // The packed pinned upload must fit a single host slice even
        // when the device total still fits in usize.
        let pairs = isize::MAX as usize / 8;
        assert!(W::estimate_workspace_device_bytes(1, 1, 0, 0, pairs).is_some());
        assert!(W::estimate_workspace_memory(1, [1, 0, 0, pairs]).is_none());
    }

    #[test]
    fn default_workspace_estimate_excludes_the_ordered_pair_stage() {
        type Estimate = fn(usize, usize, usize, usize, usize) -> Option<u64>;
        let default: Estimate = GpuMcWorkspace::estimate_workspace_device_bytes;
        let ordered: Estimate = GpuMcWorkspace::estimate_ordered_workspace_device_bytes;

        // Bytes of the estimator before ordered staging existed.
        assert_eq!(default(1, 1, 0, 0, 0), Some(1_128));
        assert_eq!(default(1024, 30, 6, 60, 128), Some(2_517_412));
        // Pairs cost only their descriptors in the default workspace.
        assert_eq!(
            default(1024, 30, 6, 60, 256).unwrap() - default(1024, 30, 6, 60, 128).unwrap(),
            (128 * size_of::<FdIntraPairU32>()) as u64
        );

        // The ordered workspace adds exactly three f32 planes per chain and one
        // torsion plan of 1 + 6 + 2 * 60 words.
        for (chains, pairs, stage) in [(1, 0, 4), (1, 1, 12), (1024, 128, 1_572_864)] {
            assert_eq!(
                ordered(chains, 30, 6, 60, pairs).unwrap(),
                default(chains, 30, 6, 60, pairs).unwrap() + stage + 127 * 4
            );
        }
        // Without joints the plan is its round count alone.
        assert_eq!(
            ordered(1, 1, 0, 0, 0).unwrap(),
            default(1, 1, 0, 0, 0).unwrap() + 4 + 4
        );

        // Both are checked, including a staging term that alone overflows.
        assert!(default(usize::MAX, 1, 0, 1, 1).is_none());
        assert!(ordered(usize::MAX, 1, 0, 1, 1).is_none());
        assert!(default(1 << 20, 1, 0, 1, 1 << 42).is_some());
        assert!(ordered(1 << 20, 1, 0, 1, 1 << 42).is_none());
    }

    fn joint(parent: u32, child: u32, moving: &[u32]) -> crate::TorsionJointDesc {
        crate::TorsionJointDesc {
            parent_atom: parent,
            child_atom: child,
            moving_atoms: moving.to_vec(),
        }
    }

    /// Item lists of each round, after checking the fixed parts of the layout.
    fn plan_rounds(joints: &[crate::TorsionJointDesc]) -> Vec<Vec<(u32, u32)>> {
        let nt = joints.len();
        let total: usize = joints.iter().map(|j| j.moving_atoms.len()).sum();
        let plan = torsion_plan(joints).unwrap();
        assert_eq!(plan.len(), 1 + nt + 2 * total);
        assert_eq!(Some(plan.len()), torsion_plan_words(nt, total));
        let rounds = plan[0] as usize;
        assert!(rounds <= nt);
        assert!(plan[1 + rounds..1 + nt].iter().all(|&end| end == 0));
        let items = &plan[1 + nt..];
        let mut begin = 0;
        let out = plan[1..=rounds]
            .iter()
            .map(|&end| {
                let end = end as usize;
                assert!(end > begin);
                let round = items[2 * begin..2 * end]
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|&[joint, atom]| (joint, atom))
                    .collect();
                begin = end;
                round
            })
            .collect();
        assert_eq!(begin, total);
        out
    }

    fn items(joint: u32, atoms: std::ops::Range<u32>) -> Vec<(u32, u32)> {
        atoms.map(|atom| (joint, atom)).collect()
    }

    #[test]
    fn torsion_plan_keeps_empty_joint_validation_in_serial_order() {
        let joints = [joint(0, 1, &[1]), joint(2, 3, &[])];
        let plan = uploadable_torsion_plan(&joints).unwrap();
        assert_eq!(plan.len(), 5);
        assert_eq!(plan[0], 0);
        assert_eq!(uploadable_torsion_plan(&joints[..1]).unwrap()[0], 1);
    }

    #[test]
    fn torsion_plan_orders_by_level_then_joint_keeping_atom_order() {
        assert_eq!(torsion_plan(&[]), Some(vec![0]));
        // Joint 1 is nested in joint 0; joint 2 is disjoint from both.
        let joints = [
            joint(0, 1, &[3, 1, 2]),
            joint(1, 2, &[3, 2]),
            joint(0, 4, &[5, 4]),
        ];
        assert_eq!(
            torsion_plan(&joints).unwrap(),
            [2, 5, 7, 0, 0, 3, 0, 1, 0, 2, 2, 5, 2, 4, 1, 3, 1, 2]
        );
        // Each conflict rule on its own: shared atom, moved parent, moved
        // child, in either direction.
        for pair in [
            [joint(0, 1, &[2]), joint(3, 4, &[2])],
            [joint(0, 1, &[3]), joint(3, 4, &[5])],
            [joint(0, 1, &[4]), joint(3, 4, &[5])],
            [joint(0, 1, &[2]), joint(2, 4, &[5])],
            [joint(0, 1, &[2]), joint(3, 2, &[5])],
        ] {
            assert_eq!(plan_rounds(&pair).len(), 2, "{pair:?}");
        }
        // A shared axis that neither joint moves is not a conflict.
        assert_eq!(
            plan_rounds(&[joint(0, 1, &[2]), joint(0, 1, &[3])]).len(),
            1
        );
    }

    #[test]
    fn torsion_plan_packs_whole_joints_into_warp_sized_rounds() {
        let span = |parent: u32, first: u32, len: u32| {
            let moving: Vec<u32> = (first..first + len).collect();
            joint(parent, parent + 1, &moving)
        };
        // Independent joints: 16 + 16 fills a round, 33 is alone, 1 + 31 fills
        // the next and the last one spills over.
        let joints = [
            span(0, 100, 16),
            span(2, 200, 16),
            span(4, 300, 33),
            span(6, 400, 1),
            span(8, 500, 31),
            span(10, 600, 1),
        ];
        assert_eq!(
            plan_rounds(&joints),
            [
                [items(0, 100..116), items(1, 200..216)].concat(),
                items(2, 300..333),
                [items(3, 400..401), items(4, 500..531)].concat(),
                items(5, 600..601),
            ]
        );
        // Zero-length joints emit nothing and neither open nor split a round.
        let empty = joint(20, 21, &[]);
        assert!(plan_rounds(&[empty.clone(), empty.clone()]).is_empty());
        assert_eq!(
            plan_rounds(&[span(0, 100, 2), empty.clone(), span(2, 200, 2)]),
            [[items(0, 100..102), items(2, 200..202)].concat()]
        );
        // They do take part in levelling: joint 1 sits above joint 0, which
        // moves its axis, and joint 2 moves that axis too.
        assert_eq!(
            plan_rounds(&[span(0, 20, 1), empty, joint(4, 5, &[21])]),
            [items(0, 20..21), items(2, 21..22)]
        );
    }

    #[test]
    fn torsion_levels_match_pairwise_conflict_oracle() {
        let mut seed = 0xaa55_u64;
        for n in 0..96 {
            let mut atom = || match splitmix64(&mut seed) % 25 {
                0 => u32::MAX,
                1 => 63,
                2 => 64,
                x => x as u32,
            };
            let joints: Vec<_> = (0..n)
                .map(|i| {
                    let moving: Vec<_> = (0..i % 9).map(|_| atom()).collect();
                    joint(atom(), atom(), &moving)
                })
                .collect();
            let mut expected = vec![0; n];
            for (i, a) in joints.iter().enumerate() {
                for (j, b) in joints[..i].iter().enumerate() {
                    let touches = |x: &crate::TorsionJointDesc, y: &crate::TorsionJointDesc| {
                        x.moving_atoms.contains(&y.parent_atom)
                            || x.moving_atoms.contains(&y.child_atom)
                    };
                    if touches(a, b)
                        || touches(b, a)
                        || a.moving_atoms.iter().any(|x| b.moving_atoms.contains(x))
                    {
                        expected[i] = expected[i].max(expected[j] + 1);
                    }
                }
            }
            assert_eq!(torsion_levels(&joints), expected, "n={n}");
        }
    }

    #[test]
    fn torsion_plan_rounds_reproduce_sequential_joint_order() {
        // Symbolic positions: applying a joint to an atom mixes the atom with
        // both axis atoms, so reordering dependent work changes a term.
        fn apply(state: &[u64], joint: u32, atom: u32, j: &crate::TorsionJointDesc) -> u64 {
            [
                u64::from(joint),
                state[atom as usize],
                state[j.parent_atom as usize],
                state[j.child_atom as usize],
            ]
            .iter()
            .fold(0x243f_6a88_85a3_08d3, |h, &v| {
                let mut x = h ^ v;
                splitmix64(&mut x)
            })
        }
        let mut seed = 0x5eed_u64;
        for case in 0..200u32 {
            // A random tree of atoms; each joint moves the subtree of its child.
            let atoms = 2 + case % 90;
            let parents: Vec<u32> = (0..atoms)
                .map(|a| match a {
                    0 => 0,
                    _ => (splitmix64(&mut seed) % u64::from(a)) as u32,
                })
                .collect();
            let joints: Vec<_> = (1..atoms)
                .filter(|_| !splitmix64(&mut seed).is_multiple_of(3))
                .map(|child| {
                    let below = |mut a: u32| {
                        while a > child {
                            a = parents[a as usize];
                        }
                        a == child
                    };
                    let moving: Vec<u32> = (0..atoms).filter(|&a| below(a)).collect();
                    joint(parents[child as usize], child, &moving)
                })
                .collect();
            let start: Vec<u64> = (0..u64::from(atoms)).collect();

            let mut sequential = start.clone();
            for (i, j) in (0..).zip(&joints) {
                let before = sequential.clone();
                for &a in &j.moving_atoms {
                    sequential[a as usize] = apply(&before, i, a, j);
                }
            }

            let rounds = plan_rounds(&joints);
            let mut scheduled = start;
            for round in &rounds {
                let first = round[0].0;
                assert!(round.len() <= 32 || round.iter().all(|item| item.0 == first));
                let before = scheduled.clone();
                let mut written = std::collections::BTreeSet::new();
                for &(i, a) in round {
                    assert!(written.insert(a), "case {case}: atom written twice");
                    scheduled[a as usize] = apply(&before, i, a, &joints[i as usize]);
                }
            }
            assert_eq!(scheduled, sequential, "case {case}");

            // Every (joint, atom) entry exactly once, in per-joint order.
            for (i, j) in (0..).zip(&joints) {
                let got: Vec<u32> = rounds
                    .iter()
                    .flatten()
                    .filter(|item| item.0 == i)
                    .map(|item| item.1)
                    .collect();
                assert_eq!(got, j.moving_atoms, "case {case} joint {i}");
            }
        }
    }

    #[test]
    fn torsion_plan_capacity_covers_every_fitting_ligand_and_is_checked() {
        // `fits_ligand` bounds joints and total moving atoms independently.
        let capacity = torsion_plan_words(8, 64).unwrap();
        for torsions in 0..=8 {
            for moving in 0..=64 {
                assert!(torsion_plan_words(torsions, moving).unwrap() <= capacity);
            }
        }
        assert_eq!(torsion_plan_words(0, 0), Some(1));
        assert_eq!(torsion_plan_words(0, usize::MAX / 2 + 1), None);
        assert_eq!(torsion_plan_words(usize::MAX, 0), None);
        assert_eq!(torsion_plan_words(1, usize::MAX / 2), None);
        let estimate = GpuMcWorkspace::estimate_ordered_workspace_device_bytes;
        assert!(estimate(1, 1, 0, usize::MAX / 4, 0).is_none());
    }

    #[test]
    fn only_the_ordered_launch_can_request_pair_staging() {
        // The private policy bit is rejected in any public parameter, and the
        // separate OPT-01 experiment encodes different private bits, so no
        // other launch can turn the deferred staging path on.
        let reserved = crate::LocalOptVariantParams {
            lbfgs_history: ORDERED_PAIR_FLAG | 1,
            ..Default::default()
        };
        assert!(reserved
            .validate(
                CudaLocalOptimizerVariant::Opt00Bfgs,
                &crate::LocalOptOptions::default()
            )
            .is_err());
        for normalize_first in [false, true] {
            for rechart in [false, true] {
                let flags = crate::Opt01Trial {
                    normalize_first,
                    rechart,
                }
                .flags();
                assert_eq!(flags & ORDERED_PAIR_FLAG, 0);
            }
        }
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

    #[test]
    fn best_only_traffic_excludes_current_pose_arrays() {
        for nt in [0, 3] {
            let mut result = synthetic_chunk(7, nt);
            result.include_current = false;
            for chain in &mut result.chains {
                chain.cur_pose.orientation = [0.0; 4];
                chain.cur_pose.torsions.clear();
            }
            let traffic = result.successful_buffer_traffic().unwrap();
            assert_eq!(traffic.dtoh_copies, if nt == 0 { 3 } else { 4 });
            assert_eq!(traffic.dtoh_bytes, 7 * (152 + 4 * nt as u64));
            result.chains[0].cur_pose.torsions.push(0.0);
            assert!(result.successful_buffer_traffic().is_err());
        }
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
            include_current: true,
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
                McChunkBufferTraffic::for_shape(n, nt, true),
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
    fn live_mc_rebind_requires_settlement_capacity_and_fresh_seeds() {
        let session = crate::CudaSession::new(0).unwrap();
        let (grid, small, pose) = live_mc_fixture(&session);
        let (other, _, _) = live_mc_fixture(&session);
        let w = grid.profile().default_weights();
        let mut large = small.clone();
        large.atoms.push(large.atoms[0]);
        large.atoms[1].ref_x = 0.6;
        large.pivot_ref[0] = 0.3;
        let mut ws = GpuMcWorkspace::new_rust(&grid, &large, w, 4).unwrap();
        let starts = vec![pose; 4];
        let opts = McChunkOptions {
            chunk_steps: 2,
            ..Default::default()
        };
        ws.init_chains(&starts, 2, 3, None).unwrap();
        let stale = ws.launch_chunk(&grid, opts).unwrap();
        assert!(!ws.fits_ligand(&grid, &small, w, 4));
        ws.abort_in_flight().unwrap();
        assert!(!ws.fits_ligand(&other, &small, w, 4));
        assert!(!ws.fits_ligand(&grid, &small, w, 3));
        for ligand in [&small, &large, &small] {
            ws = ws.rebind_ligand(&grid, ligand, w, 4).unwrap();
            assert!(ws.launch_chunk(&grid, opts).is_err());
            let mut fresh = GpuMcWorkspace::new_rust(&grid, ligand, w, 4).unwrap();
            assert_eq!(
                fresh.fits_ligand(&grid, &large, w, 4),
                ligand.atoms.len() == 2
            );
            for slot in [&mut ws, &mut fresh] {
                slot.init_chains(&starts, 42, 17, None).unwrap();
            }
            assert_eq!(
                ws.run_chunk(&grid, opts).unwrap().chains,
                fresh.run_chunk(&grid, opts).unwrap().chains
            );
        }
        assert!(ws.finish_chunk(stale).is_err());
        ws.poisoned = true;
        assert!(!ws.fits_ligand(&grid, &small, w, 4));
    }

    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    #[test]
    #[ignore = "requires live NVIDIA GPU and libcuda.so.1"]
    fn live_rebind_preserves_construction_warp_policy() {
        let session = crate::CudaSession::new(0).unwrap();
        let (grid, ligand, _) = live_mc_fixture(&session);
        let weights = grid.profile().default_weights();
        // At least one explicit policy differs from the process setting.
        for policy in [McWarpPolicy::Auto, McWarpPolicy::Fixed(McChunkMode::Warp4)] {
            let ws = GpuMcWorkspace::with_warp_policy(&grid, &ligand, weights, 1, policy).unwrap();
            let rebound = ws
                .rebind_ligand_and_grid(&grid, &ligand, weights, 1)
                .unwrap();
            assert_eq!(rebound.cuda.as_ref().unwrap().warp_policy, policy);
        }
    }

    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    #[test]
    #[ignore = "requires live NVIDIA GPU and libcuda.so.1"]
    fn live_async_init_recovers_after_prelaunch_rejection() {
        let session = crate::CudaSession::new(0).unwrap();
        let (grid, ligand, pose) = live_mc_fixture(&session);
        let weights = grid.profile().default_weights();
        let mut ws = GpuMcWorkspace::new_rust(&grid, &ligand, weights, 1).unwrap();
        let specs = [ChainInitSpec {
            seed: 42,
            ligand_identity_hash: 17,
            logical_chain_id: 0,
            eval_budget: None,
        }];
        let poses = [pose];
        let bad = McChunkOptions {
            max_init_attempts: 0,
            ..Default::default()
        };
        let opts = McChunkOptions {
            chunk_steps: 1,
            ..Default::default()
        };
        ws.init_chains_with_specs(&poses, &specs).unwrap();
        let expected = ws.run_chunk(&grid, opts).unwrap();
        for recovery in 0..3 {
            ws.init_chains_with_specs_async(&poses, &specs).unwrap();
            assert!(ws.launch_chunk(&grid, bad).is_err());
            assert!(ws.init_upload_pending && !ws.in_flight);
            match recovery {
                0 => ws.abort_in_flight().unwrap(),
                1 => {
                    ws = ws
                        .rebind_ligand_and_grid(&grid, &ligand, weights, 1)
                        .unwrap()
                }
                _ => (), // Direct reinitialization must also settle the upload.
            }
            ws.init_chains_with_specs(&poses, &specs).unwrap();
            assert!(!ws.init_upload_pending);
            assert_eq!(ws.run_chunk(&grid, opts).unwrap().chains, expected.chains);
        }
    }

    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    #[test]
    #[ignore = "requires live NVIDIA GPU and libcuda.so.1"]
    fn live_mc_snapshot_is_queued_before_finish_and_abort_preserves_progress() {
        use crate::driver::copy_trace::take;
        let session = crate::CudaSession::new(0).unwrap();
        let (grid, ligand, pose) = live_mc_fixture(&session);
        let make = || {
            let mut ws =
                GpuMcWorkspace::new_rust(&grid, &ligand, grid.profile().default_weights(), 1024)
                    .unwrap();
            ws.init_chains(&vec![pose.clone(); 1024], 42, 17, None)
                .unwrap();
            ws
        };
        let opts = McChunkOptions {
            chunk_steps: 1,
            ..Default::default()
        };
        let mut reference = make();
        let first = reference.run_chunk(&grid, opts).unwrap();
        let expected = reference.run_chunk(&grid, opts).unwrap();
        let mut ws = make();
        let _ = take();
        let pending = ws.launch_chunk(&grid, opts).unwrap();
        let _ = crate::driver::copy_trace::take_activity();
        let _ready = pending.snapshot_ready().unwrap();
        let copies = take();
        assert_eq!(crate::driver::copy_trace::take_activity().event_syncs, 0);
        assert_eq!(
            copies.async_dtoh_bytes,
            first.successful_buffer_traffic().unwrap().dtoh_bytes
        );
        assert_eq!(copies.async_dtoh_copies, 5); // no torsions
        assert!(ws.launch_chunk(&grid, opts).is_err());
        ws.abort_in_flight().unwrap();
        let mut previous = Some(first.clone());
        let storage = previous.as_ref().unwrap().chains.as_ptr();
        assert!(ws
            .finish_chunk_reusing(pending, &mut previous, None)
            .is_err());
        assert_eq!(previous.as_ref().unwrap().chains, first.chains);
        let next = ws.launch_chunk(&grid, opts).unwrap();
        let _ = take();
        let _ = crate::driver::copy_trace::take_activity();
        let mut profile = McFinishProfile::default();
        let start = std::time::Instant::now();
        let actual = ws
            .finish_chunk_reusing(next, &mut previous, Some(&mut profile))
            .unwrap();
        assert!(previous.is_none());
        assert_eq!(actual.chains.as_ptr(), storage);
        assert!(profile.stream_sync + profile.snapshot_decode <= start.elapsed());
        assert!(!profile.snapshot_decode.is_zero());
        assert_eq!(crate::driver::copy_trace::take_activity().event_syncs, 0);
        assert_eq!(take().async_dtoh_copies, 0);
        assert_eq!(actual.chains, expected.chains);
        assert!(actual.dtoh_ms.is_finite() && actual.dtoh_ms >= 0.0);
        drop(ws.launch_chunk(&grid, opts).unwrap());
        ws.abort_in_flight().unwrap();
        assert!(!ws.in_flight && !ws.poisoned);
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
                let _ = crate::driver::copy_trace::take();
                ws.init_chains(&poses, 42, 1234, Some(1024)).unwrap();
                let init = crate::driver::copy_trace::take();
                assert_eq!(init.sync_htod_copies, 0);
                assert_eq!(
                    init.async_htod_copies,
                    if num_torsions == 0 { 5 } else { 7 }
                );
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
                            let context = format!(
                                "{mode:?} {optimizer:?}, {num_atoms} atoms, {num_torsions} torsions, chunk {chunk}, chain {chain}"
                            );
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
