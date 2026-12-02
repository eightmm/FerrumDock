//! P0 #7: Bounded GPU-resident Monte Carlo chain state and chunked execution.
//!
//! Defines explicit per-chain MC state ([`ResidentMcChainState`]) and a bounded
//! chunk-execution driver ([`BoundedMcChunkDriver`]) that checkpoints and checks
//! cancellation cleanly between bounded MC chunks instead of launching unbounded
//! persistent device kernels.

use crate::coop_dispatch::{
    select_execution_mapping, CoopWorkloadSpec, DeviceLaunchProfile, ExecutionMapping,
};
use crate::{
    CudaError, CudaLocalOptimizerVariant, GpuLocalOptWorkspace, LocalOptPoseF32,
    LocalOptTermination, FD_LBFGS_MAX_HISTORY,
};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

/// Explicit SplitMix64 + PCG-XSL-RR-128/64 RNG state stored per chain (`u64` words).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct McRngState {
    pub master_seed: u64,
    pub ligand_identity_hash: u64,
    pub chain_id: u32,
    pub _pad: u32,
    pub proposal_index: u64,
    pub draw_counter: u64,
    pub pcg_state_lo: u64,
    pub pcg_state_hi: u64,
    pub pcg_inc_lo: u64,
    pub pcg_inc_hi: u64,
}

impl McRngState {
    const PCG_MULTIPLIER: u128 = 0x2360_ED05_1FC6_5DA4_4385_DF64_9FCC_F645;

    /// Deterministically initialize an explicit chain RNG stream from logical identity.
    pub fn for_chain(master_seed: u64, ligand_identity_hash: u64, chain_id: u32) -> Self {
        let mut sm = splitmix64_step(master_seed ^ ligand_identity_hash.rotate_left(13));
        let tag = u64::from(chain_id).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        sm = splitmix64_step(sm.0 ^ tag);
        let seed_lo = sm.1;
        sm = splitmix64_step(sm.0);
        let seed_hi = sm.1;
        sm = splitmix64_step(sm.0);
        let stream_lo = sm.1;
        sm = splitmix64_step(sm.0);
        let stream_hi = sm.1;

        let seed = (u128::from(seed_hi) << 64) | u128::from(seed_lo);
        let stream = (u128::from(stream_hi) << 64) | u128::from(stream_lo);
        let inc = (stream << 1) | 1;

        let mut rng = Self {
            master_seed,
            ligand_identity_hash,
            chain_id,
            _pad: 0,
            proposal_index: 0,
            draw_counter: 0,
            pcg_state_lo: 0,
            pcg_state_hi: 0,
            pcg_inc_lo: inc as u64,
            pcg_inc_hi: (inc >> 64) as u64,
        };
        let _ = rng.next_u64();
        let next_state = rng.state_u128().wrapping_add(seed);
        rng.set_state_u128(next_state);
        let _ = rng.next_u64();
        rng.draw_counter = 0;
        rng
    }

    #[inline]
    fn state_u128(&self) -> u128 {
        (u128::from(self.pcg_state_hi) << 64) | u128::from(self.pcg_state_lo)
    }

    #[inline]
    fn inc_u128(&self) -> u128 {
        (u128::from(self.pcg_inc_hi) << 64) | u128::from(self.pcg_inc_lo)
    }

    #[inline]
    fn set_state_u128(&mut self, value: u128) {
        self.pcg_state_lo = value as u64;
        self.pcg_state_hi = (value >> 64) as u64;
    }

    /// Advance PCG64 by one 64-bit output and increment `draw_counter`.
    pub fn next_u64(&mut self) -> u64 {
        let old = self.state_u128();
        let next = old
            .wrapping_mul(Self::PCG_MULTIPLIER)
            .wrapping_add(self.inc_u128());
        self.set_state_u128(next);
        self.draw_counter = self.draw_counter.wrapping_add(1);
        let xorshifted = ((old >> 64) as u64) ^ (old as u64);
        let rot = (old >> 122) as u32;
        xorshifted.rotate_right(rot)
    }

    /// Uniform `f32` in `[0, 1)` using top 24 bits.
    pub fn next_f32_unit(&mut self) -> f32 {
        const SCALE: f32 = 1.0 / ((1u32 << 24) as f32);
        ((self.next_u64() >> 40) as f32) * SCALE
    }

    /// Uniform `f32` strictly in `(0, 1)` for log-space Metropolis checks.
    pub fn next_f32_open01(&mut self) -> f32 {
        const SCALE: f32 = 1.0 / ((1u32 << 24) as f32);
        (((self.next_u64() >> 40) as f32) + 0.5) * SCALE
    }
}

#[inline]
const fn splitmix64_step(state: u64) -> (u64, u64) {
    let next = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = next;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    (next, z ^ (z >> 31))
}

/// Pose plus separated energy components, feasibility, and provenance.
#[derive(Debug, Clone, PartialEq)]
pub struct McPoseSnapshot {
    pub pose: LocalOptPoseF32,
    pub heavy_atom_coords: Vec<[f32; 3]>,
    pub inter_energy: f32,
    pub intra_energy: f32,
    pub box_penalty: f32,
    pub total_energy: f32,
    pub gradient_norm: f32,
    pub max_box_violation: f32,
    pub feasible: bool,
    pub valid: bool,
    pub origin_proposal: u64,
    pub local_termination: Option<LocalOptTermination>,
}

impl McPoseSnapshot {
    /// Construct an empty uninitialized snapshot with `num_torsions` zeroed angles.
    pub fn uninitialized(num_torsions: usize) -> Self {
        Self {
            pose: LocalOptPoseF32 {
                translation: [0.0; 3],
                orientation: [1.0, 0.0, 0.0, 0.0],
                torsions: vec![0.0; num_torsions],
            },
            heavy_atom_coords: Vec::new(),
            inter_energy: 0.0,
            intra_energy: 0.0,
            box_penalty: 0.0,
            total_energy: f32::INFINITY,
            gradient_norm: f32::INFINITY,
            max_box_violation: f32::INFINITY,
            feasible: false,
            valid: false,
            origin_proposal: 0,
            local_termination: None,
        }
    }

    /// Attach validated Cartesian heavy-atom coordinates (in Ångströms) for archive RMSD filtering.
    pub fn with_heavy_atom_coords(mut self, coords: Vec<[f32; 3]>) -> Result<Self, CudaError> {
        if coords.is_empty() {
            return Err(CudaError::InvalidInput(
                "heavy-atom coordinates must be non-empty",
            ));
        }
        if coords
            .iter()
            .any(|p| !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite())
        {
            return Err(CudaError::InvalidInput(
                "heavy-atom coordinates must be finite",
            ));
        }
        self.heavy_atom_coords = coords;
        Ok(self)
    }

    /// Construct a validated initial snapshot from an evaluated starting pose.
    #[allow(clippy::too_many_arguments)]
    pub fn from_evaluated(
        pose: LocalOptPoseF32,
        inter_energy: f32,
        intra_energy: f32,
        box_penalty: f32,
        total_energy: f32,
        gradient_norm: f32,
        max_box_violation: f32,
        feasibility_tolerance: f32,
        origin_proposal: u64,
        local_termination: Option<LocalOptTermination>,
    ) -> Result<Self, CudaError> {
        validate_pose(&pose)?;
        if ![
            inter_energy,
            intra_energy,
            box_penalty,
            total_energy,
            gradient_norm,
            max_box_violation,
        ]
        .iter()
        .all(|v| v.is_finite())
        {
            return Err(CudaError::InvalidInput("snapshot energies must be finite"));
        }
        let feasible = max_box_violation <= feasibility_tolerance
            && local_termination != Some(LocalOptTermination::NumericalFailure);
        Ok(Self {
            pose,
            heavy_atom_coords: Vec::new(),
            inter_energy,
            intra_energy,
            box_penalty,
            total_energy,
            gradient_norm,
            max_box_violation,
            feasible,
            valid: true,
            origin_proposal,
            local_termination,
        })
    }
}

/// MC proposal move family.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum McMoveKind {
    None = 0,
    Translation = 1,
    Rotation = 2,
    Torsion = 3,
}

/// Mutation amplitudes, move probabilities, and Metropolis temperature.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct McMutationConfig {
    pub translation_prob: f32,
    pub rotation_prob: f32,
    pub torsion_prob: f32,
    pub translation_step_angstrom: f32,
    pub rotation_step_rad: f32,
    pub torsion_step_rad: f32,
    /// Metropolis energy scale `k_B * T` in kcal/mol (`0.0` selects greedy acceptance).
    pub temperature_energy: f32,
    pub feasibility_tolerance: f32,
}

impl Default for McMutationConfig {
    fn default() -> Self {
        Self {
            translation_prob: 0.35,
            rotation_prob: 0.35,
            torsion_prob: 0.30,
            translation_step_angstrom: 2.0,
            rotation_step_rad: 1.0,
            torsion_step_rad: std::f32::consts::PI,
            temperature_energy: 1.2,
            feasibility_tolerance: 1e-4,
        }
    }
}

impl McMutationConfig {
    pub fn validate(&self) -> Result<(), CudaError> {
        if ![
            self.translation_prob,
            self.rotation_prob,
            self.torsion_prob,
            self.translation_step_angstrom,
            self.rotation_step_rad,
            self.torsion_step_rad,
            self.temperature_energy,
            self.feasibility_tolerance,
        ]
        .iter()
        .all(|v| v.is_finite())
        {
            return Err(CudaError::InvalidInput(
                "mutation config parameters must be finite",
            ));
        }
        if self.translation_prob < 0.0 || self.rotation_prob < 0.0 || self.torsion_prob < 0.0 {
            return Err(CudaError::InvalidInput(
                "mutation probabilities must be non-negative",
            ));
        }
        if self.translation_prob + self.rotation_prob <= 0.0 {
            return Err(CudaError::InvalidInput(
                "translation + rotation probability must be positive",
            ));
        }
        if self.translation_step_angstrom <= 0.0
            || self.rotation_step_rad <= 0.0
            || self.torsion_step_rad <= 0.0
        {
            return Err(CudaError::InvalidInput("mutation steps must be positive"));
        }
        if self.temperature_energy < 0.0 || self.feasibility_tolerance < 0.0 {
            return Err(CudaError::InvalidInput(
                "temperature_energy and feasibility_tolerance must be non-negative",
            ));
        }
        Ok(())
    }
}

/// Explicit per-chain mutation history and streak counters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct McMutationState {
    pub last_move: McMoveKind,
    pub last_joint_index: u32,
    pub last_delta_translation: [f32; 3],
    pub last_delta_axis_angle: [f32; 3],
    pub last_delta_torsion_rad: f32,
    pub consecutive_rejections: u32,
    pub consecutive_local_failures: u32,
    pub total_mutations_attempted: u64,
}

impl Default for McMutationState {
    fn default() -> Self {
        Self {
            last_move: McMoveKind::None,
            last_joint_index: u32::MAX,
            last_delta_translation: [0.0; 3],
            last_delta_axis_angle: [0.0; 3],
            last_delta_torsion_rad: 0.0,
            consecutive_rejections: 0,
            consecutive_local_failures: 0,
            total_mutations_attempted: 0,
        }
    }
}

/// Explicit bounds and resource limits for a chain's device local-opt workspace.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LocalOptWorkspaceBounds {
    pub num_atoms: u32,
    pub num_torsions: u32,
    pub num_intra_pairs: u32,
    pub total_moving_atoms: u32,
    pub opt_dim: u32,
    pub lbfgs_history: u32,
    pub aux_stride_floats: u64,
    pub per_chain_device_bytes: u64,
    pub max_iterations_per_proposal: u32,
    pub max_evaluations_per_proposal: u32,
    pub max_line_search_steps: u32,
    pub optimizer_variant: CudaLocalOptimizerVariant,
    pub execution_mapping: ExecutionMapping,
}

impl LocalOptWorkspaceBounds {
    /// Construct and validate bounded device workspace sizing for one chain.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        num_atoms: u32,
        num_torsions: u32,
        num_intra_pairs: u32,
        total_moving_atoms: u32,
        max_iterations_per_proposal: u32,
        max_evaluations_per_proposal: u32,
        max_line_search_steps: u32,
        lbfgs_history: u32,
        optimizer_variant: CudaLocalOptimizerVariant,
        pose_batch_size: u32,
    ) -> Result<Self, CudaError> {
        if num_atoms == 0 {
            return Err(CudaError::InvalidInput("num_atoms must be positive"));
        }
        if max_evaluations_per_proposal == 0 || max_line_search_steps == 0 {
            return Err(CudaError::InvalidInput(
                "local opt evaluation and line-search limits must be positive",
            ));
        }
        if !(1..=FD_LBFGS_MAX_HISTORY).contains(&lbfgs_history) {
            return Err(CudaError::InvalidInput("lbfgs_history must be in 1..=7"));
        }
        let opt_dim = 6u32
            .checked_add(num_torsions)
            .ok_or(CudaError::InvalidInput("opt_dim overflow"))?;
        let dim = u64::from(opt_dim);
        let ring = 2u64
            .checked_mul(u64::from(FD_LBFGS_MAX_HISTORY))
            .and_then(|v| v.checked_mul(dim.saturating_add(1)))
            .ok_or(CudaError::InvalidInput("aux_stride overflow"))?;
        let aux_stride_floats = dim
            .checked_mul(dim)
            .ok_or(CudaError::InvalidInput("aux_stride overflow"))?
            .max(ring);
        let per_chain_device_bytes = GpuLocalOptWorkspace::estimate_workspace_device_bytes(
            1,
            num_atoms as usize,
            num_torsions as usize,
            total_moving_atoms as usize,
            num_intra_pairs as usize,
        )
        .ok_or(CudaError::InvalidInput("workspace device bytes overflow"))?;

        let workload = CoopWorkloadSpec::new(
            num_atoms,
            num_torsions,
            num_intra_pairs,
            pose_batch_size.max(1),
            optimizer_variant,
        )?;
        let plan = select_execution_mapping(workload, DeviceLaunchProfile::default())?;

        Ok(Self {
            num_atoms,
            num_torsions,
            num_intra_pairs,
            total_moving_atoms,
            opt_dim,
            lbfgs_history,
            aux_stride_floats,
            per_chain_device_bytes,
            max_iterations_per_proposal,
            max_evaluations_per_proposal,
            max_line_search_steps,
            optimizer_variant,
            execution_mapping: plan.selected,
        })
    }
}

/// One retained feasible candidate inside [`CandidateArchiveRing`].
#[derive(Debug, Clone, PartialEq)]
pub struct ArchivedCandidate {
    pub candidate_id: u64,
    pub chain_id: u32,
    pub proposal_index: u64,
    pub pose: LocalOptPoseF32,
    pub heavy_atom_coords: Vec<[f32; 3]>,
    pub inter_energy: f32,
    pub intra_energy: f32,
    pub box_penalty: f32,
    pub total_energy: f32,
    pub max_box_violation: f32,
    pub local_termination: LocalOptTermination,
}

/// Fixed-capacity candidate archive ring maintaining bounded diverse/best storage.
#[derive(Debug, Clone, PartialEq)]
pub struct CandidateArchiveRing {
    pub capacity: usize,
    pub rmsd_cutoff_angstrom: f32,
    pub energy_window: Option<f32>,
    pub write_cursor: usize,
    pub next_candidate_id: u64,
    pub total_offered: u64,
    pub total_admitted: u64,
    pub evicted_count: u64,
    pub best_energy: Option<f32>,
    pub entries: Vec<ArchivedCandidate>,
}

impl CandidateArchiveRing {
    pub fn new(
        capacity: usize,
        rmsd_cutoff_angstrom: f32,
        energy_window: Option<f32>,
    ) -> Result<Self, CudaError> {
        if capacity == 0 {
            return Err(CudaError::InvalidInput("archive capacity must be positive"));
        }
        if !rmsd_cutoff_angstrom.is_finite() || rmsd_cutoff_angstrom < 0.0 {
            return Err(CudaError::InvalidInput(
                "rmsd_cutoff_angstrom must be finite and non-negative",
            ));
        }
        if let Some(win) = energy_window {
            if !win.is_finite() || win < 0.0 {
                return Err(CudaError::InvalidInput(
                    "energy_window must be finite and non-negative",
                ));
            }
        }
        Ok(Self {
            capacity,
            rmsd_cutoff_angstrom,
            energy_window,
            write_cursor: 0,
            next_candidate_id: 0,
            total_offered: 0,
            total_admitted: 0,
            evicted_count: 0,
            best_energy: None,
            entries: Vec::with_capacity(capacity),
        })
    }

    /// Offer an evaluated snapshot into the bounded ring; returns `true` if admitted.
    pub fn offer(&mut self, chain_id: u32, snap: &McPoseSnapshot) -> bool {
        self.total_offered += 1;
        if !snap.valid || !snap.feasible || !snap.total_energy.is_finite() {
            return false;
        }
        let Some(term) = snap.local_termination else {
            return false;
        };
        if term == LocalOptTermination::LineSearchFailed
            || term == LocalOptTermination::NumericalFailure
        {
            return false;
        }

        let new_best = self
            .best_energy
            .map_or(snap.total_energy, |b| b.min(snap.total_energy));
        if let Some(win) = self.energy_window {
            if snap.total_energy > new_best + win {
                return false;
            }
        }

        if self.rmsd_cutoff_angstrom > 0.0
            && (snap.heavy_atom_coords.is_empty()
                || self
                    .entries
                    .first()
                    .is_some_and(|e| e.heavy_atom_coords.len() != snap.heavy_atom_coords.len()))
        {
            return false;
        }

        // Reject near-duplicate poses strictly by Cartesian heavy-atom RMSD in angstroms.
        if let Some(dup_idx) = self.entries.iter().position(|e| {
            cartesian_rmsd_angstrom(&e.heavy_atom_coords, &snap.heavy_atom_coords)
                .is_some_and(|rmsd| rmsd < self.rmsd_cutoff_angstrom)
        }) {
            if snap.total_energy >= self.entries[dup_idx].total_energy {
                return false;
            }
            let cand = self.build_candidate(chain_id, snap, term);
            self.entries[dup_idx] = cand;
            self.total_admitted += 1;
            self.best_energy = Some(new_best);
            self.sort_and_prune(new_best);
            return true;
        }

        let cand = self.build_candidate(chain_id, snap, term);
        if self.entries.len() < self.capacity {
            self.entries.push(cand);
        } else {
            // Bounded ring eviction: overwrite worst entry if strictly better; otherwise skip.
            let worst_idx = self
                .entries
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| {
                    a.total_energy
                        .total_cmp(&b.total_energy)
                        .then_with(|| a.proposal_index.cmp(&b.proposal_index))
                        .then_with(|| a.candidate_id.cmp(&b.candidate_id))
                })
                .map(|(i, _)| i)
                .unwrap_or(self.write_cursor % self.capacity);
            if cand.total_energy >= self.entries[worst_idx].total_energy {
                return false;
            }
            self.entries[worst_idx] = cand;
            self.write_cursor = (worst_idx + 1) % self.capacity;
            self.evicted_count += 1;
        }

        self.total_admitted += 1;
        self.best_energy = Some(new_best);
        self.sort_and_prune(new_best);
        true
    }

    fn build_candidate(
        &mut self,
        chain_id: u32,
        snap: &McPoseSnapshot,
        local_termination: LocalOptTermination,
    ) -> ArchivedCandidate {
        let candidate_id = self.next_candidate_id;
        self.next_candidate_id += 1;
        ArchivedCandidate {
            candidate_id,
            chain_id,
            proposal_index: snap.origin_proposal,
            pose: snap.pose.clone(),
            heavy_atom_coords: snap.heavy_atom_coords.clone(),
            inter_energy: snap.inter_energy,
            intra_energy: snap.intra_energy,
            box_penalty: snap.box_penalty,
            total_energy: snap.total_energy,
            max_box_violation: snap.max_box_violation,
            local_termination,
        }
    }

    fn sort_and_prune(&mut self, best_energy: f32) {
        if let Some(win) = self.energy_window {
            let before = self.entries.len();
            self.entries.retain(|e| e.total_energy <= best_energy + win);
            self.evicted_count += (before - self.entries.len()) as u64;
        }
        self.entries.sort_by(|a, b| {
            normalize_neg_zero(a.total_energy)
                .total_cmp(&normalize_neg_zero(b.total_energy))
                .then_with(|| a.chain_id.cmp(&b.chain_id))
                .then_with(|| a.proposal_index.cmp(&b.proposal_index))
                .then_with(|| a.candidate_id.cmp(&b.candidate_id))
        });
    }
}

#[inline]
fn normalize_neg_zero(x: f32) -> f32 {
    if x == 0.0 {
        0.0
    } else {
        x
    }
}

/// Receptor-frame heavy-atom RMSD in angstroms when both coordinate slices are present and equal length.
fn cartesian_rmsd_angstrom(a: &[[f32; 3]], b: &[[f32; 3]]) -> Option<f32> {
    if a.is_empty() || a.len() != b.len() {
        return None;
    }
    let sum_sq: f64 = a
        .iter()
        .zip(b)
        .map(|(p, q)| {
            let dx = f64::from(p[0]) - f64::from(q[0]);
            let dy = f64::from(p[1]) - f64::from(q[1]);
            let dz = f64::from(p[2]) - f64::from(q[2]);
            dx * dx + dy * dy + dz * dz
        })
        .sum();
    if !sum_sq.is_finite() {
        return None;
    }
    Some((sum_sq / (a.len() as f64)).sqrt() as f32)
}

/// Exact per-chain acceptance and evaluation counters.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct McChainCounters {
    pub proposals_completed: u64,
    pub proposals_accepted: u64,
    pub proposals_accepted_downhill: u64,
    pub proposals_accepted_uphill: u64,
    pub proposals_rejected_metropolis: u64,
    pub proposals_rejected_local_failure: u64,
    pub local_opt_calls: u64,
    pub local_opt_iterations: u64,
    pub joint_evaluations: u64,
    pub energy_only_evaluations: u64,
    pub line_search_steps: u64,
    pub chunks_executed: u64,
}

/// Terminal or active state of one resident MC chain.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum McChainTermination {
    Running = 0,
    CompletedProposalBudget = 1,
    ExhaustedEvaluationBudget = 2,
    CancelledAtCheckpoint = 3,
    NumericalFailure = 4,
    MaxConsecutiveLocalFailures = 5,
}

impl McChainTermination {
    pub const fn is_terminal(self) -> bool {
        !matches!(self, Self::Running)
    }
}

/// Complete host-device state for one bounded GPU-resident MC chain.
#[derive(Debug, Clone, PartialEq)]
pub struct ResidentMcChainState {
    pub chain_id: u32,
    pub current_pose: McPoseSnapshot,
    pub candidate_pose: McPoseSnapshot,
    pub best_pose: McPoseSnapshot,
    pub rng: McRngState,
    pub mutation_config: McMutationConfig,
    pub mutation_state: McMutationState,
    pub workspace_bounds: LocalOptWorkspaceBounds,
    pub archive: CandidateArchiveRing,
    pub counters: McChainCounters,
    pub termination: McChainTermination,
}

impl ResidentMcChainState {
    /// Construct and validate an initialized MC chain state ready for chunked execution.
    pub fn new(
        chain_id: u32,
        initial_pose: McPoseSnapshot,
        master_seed: u64,
        ligand_identity_hash: u64,
        mutation_config: McMutationConfig,
        workspace_bounds: LocalOptWorkspaceBounds,
        archive: CandidateArchiveRing,
    ) -> Result<Self, CudaError> {
        mutation_config.validate()?;
        if !initial_pose.valid {
            return Err(CudaError::InvalidInput(
                "initial_pose must be evaluated and valid",
            ));
        }
        if initial_pose.pose.torsions.len() != workspace_bounds.num_torsions as usize {
            return Err(CudaError::InvalidInput(
                "initial_pose torsion count mismatches workspace_bounds",
            ));
        }
        let num_torsions = workspace_bounds.num_torsions as usize;
        let mut archive = archive;
        if initial_pose.feasible {
            let _ = archive.offer(chain_id, &initial_pose);
        }
        Ok(Self {
            chain_id,
            current_pose: initial_pose.clone(),
            candidate_pose: McPoseSnapshot::uninitialized(num_torsions),
            best_pose: initial_pose,
            rng: McRngState::for_chain(master_seed, ligand_identity_hash, chain_id),
            mutation_config,
            mutation_state: McMutationState::default(),
            workspace_bounds,
            archive,
            counters: McChainCounters::default(),
            termination: McChainTermination::Running,
        })
    }
}

/// Cooperative cancellation flag checked cleanly between bounded MC chunks.
#[derive(Debug, Clone, Default)]
pub struct McCancellationFlag {
    cancelled: Arc<AtomicBool>,
}

impl McCancellationFlag {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
    }

    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }
}

/// Bounded chunk-execution configuration replacing unbounded persistent kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BoundedMcChunkConfig {
    /// Maximum MC proposals executed per chain in a single chunk launch.
    pub max_proposals_per_chunk: u32,
    /// Maximum joint objective evaluations allowed per chain in a single chunk launch.
    pub max_evals_per_chunk: u32,
    /// Total MC proposals budgeted per chain across all chunks.
    pub total_proposals_per_chain: u64,
    /// Strict total joint evaluation budget per chain across all chunks.
    pub total_evals_per_chain: u64,
    /// Optional consecutive local-opt failure cap (`0` disables early stop).
    pub max_consecutive_local_failures: u32,
    /// Check cancellation between proposals inside a chunk as well as before each chunk.
    pub check_cancel_between_proposals: bool,
}

impl BoundedMcChunkConfig {
    pub fn validate(&self) -> Result<(), CudaError> {
        if self.max_proposals_per_chunk == 0 || self.max_evals_per_chunk == 0 {
            return Err(CudaError::InvalidInput(
                "chunk proposal and evaluation limits must be positive",
            ));
        }
        if self.total_proposals_per_chain == 0 || self.total_evals_per_chain == 0 {
            return Err(CudaError::InvalidInput(
                "total proposal and evaluation budgets must be positive",
            ));
        }
        Ok(())
    }
}

/// Output of one bounded local minimization call for an MC proposal.
#[derive(Debug, Clone, PartialEq)]
pub struct ProposalMinimizeOutcome {
    pub pose: LocalOptPoseF32,
    pub heavy_atom_coords: Vec<[f32; 3]>,
    pub inter_energy: f32,
    pub intra_energy: f32,
    pub box_penalty: f32,
    pub total_energy: f32,
    pub gradient_norm: f32,
    pub max_box_violation: f32,
    pub iterations: u32,
    pub evaluations: u32,
    pub energy_only_evaluations: u32,
    pub line_search_steps: u32,
    pub termination: LocalOptTermination,
}

/// Host or device-backed proposal local minimizer invoked by [`BoundedMcChunkDriver`].
pub trait McProposalMinimizer {
    fn minimize_proposal(
        &mut self,
        chain_id: u32,
        proposal_index: u64,
        candidate_pose: &LocalOptPoseF32,
        bounds: &LocalOptWorkspaceBounds,
        reserved_eval_budget: u32,
    ) -> Result<ProposalMinimizeOutcome, CudaError>;
}

/// Summary produced by executing one bounded MC chunk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct McChunkOutcome {
    pub chunk_index: u64,
    pub proposals_executed: u64,
    pub evaluations_consumed: u64,
    pub proposals_accepted: u64,
    pub active_chains_remaining: usize,
    pub cancelled: bool,
    pub all_done: bool,
}

/// Serializable full-state checkpoint captured between bounded MC chunks.
#[derive(Debug, Clone, PartialEq)]
pub struct McCheckpoint {
    pub config: BoundedMcChunkConfig,
    pub chains: Vec<ResidentMcChainState>,
    pub next_chunk_index: u64,
    pub total_chunks_executed: u64,
    pub cancelled: bool,
}

/// Bounded chunk-execution driver for GPU-resident MC chains.
pub struct BoundedMcChunkDriver {
    config: BoundedMcChunkConfig,
    chains: Vec<ResidentMcChainState>,
    next_chunk_index: u64,
    total_chunks_executed: u64,
    cancelled: bool,
}

impl BoundedMcChunkDriver {
    /// Validate config and chains, ensuring every chain's per-proposal local budget
    /// fits inside `max_evals_per_chunk` so chunks never silently shrink a solve.
    pub fn new(
        config: BoundedMcChunkConfig,
        chains: Vec<ResidentMcChainState>,
    ) -> Result<Self, CudaError> {
        config.validate()?;
        if chains.is_empty() {
            return Err(CudaError::InvalidInput("chains must be non-empty"));
        }
        for chain in &chains {
            if chain.workspace_bounds.max_evaluations_per_proposal > config.max_evals_per_chunk {
                return Err(CudaError::InvalidInput(
                    "max_evals_per_chunk must be >= max_evaluations_per_proposal",
                ));
            }
        }
        Ok(Self {
            config,
            chains,
            next_chunk_index: 0,
            total_chunks_executed: 0,
            cancelled: false,
        })
    }

    /// Resume a driver cleanly from an earlier [`McCheckpoint`].
    pub fn from_checkpoint(checkpoint: McCheckpoint) -> Result<Self, CudaError> {
        let mut driver = Self::new(checkpoint.config, checkpoint.chains)?;
        driver.next_chunk_index = checkpoint.next_chunk_index;
        driver.total_chunks_executed = checkpoint.total_chunks_executed;
        driver.cancelled = checkpoint.cancelled;
        Ok(driver)
    }

    /// Snapshot full deterministic state between chunks for persistence or handoff.
    pub fn checkpoint(&self) -> McCheckpoint {
        McCheckpoint {
            config: self.config,
            chains: self.chains.clone(),
            next_chunk_index: self.next_chunk_index,
            total_chunks_executed: self.total_chunks_executed,
            cancelled: self.cancelled,
        }
    }

    pub fn chains(&self) -> &[ResidentMcChainState] {
        &self.chains
    }

    pub fn config(&self) -> BoundedMcChunkConfig {
        self.config
    }

    pub fn all_done(&self) -> bool {
        self.chains.iter().all(|c| c.termination.is_terminal())
    }

    /// Execute at most one bounded chunk across all active chains.
    pub fn step_chunk<M: McProposalMinimizer>(
        &mut self,
        minimizer: &mut M,
        cancel_flag: &McCancellationFlag,
    ) -> Result<McChunkOutcome, CudaError> {
        let chunk_index = self.next_chunk_index;
        if self.cancelled || cancel_flag.is_cancelled() {
            self.mark_active_cancelled();
            return Ok(McChunkOutcome {
                chunk_index,
                proposals_executed: 0,
                evaluations_consumed: 0,
                proposals_accepted: 0,
                active_chains_remaining: 0,
                cancelled: true,
                all_done: true,
            });
        }

        if self.all_done() {
            return Ok(McChunkOutcome {
                chunk_index,
                proposals_executed: 0,
                evaluations_consumed: 0,
                proposals_accepted: 0,
                active_chains_remaining: 0,
                cancelled: false,
                all_done: true,
            });
        }

        let mut proposals_executed = 0u64;
        let mut evaluations_consumed = 0u64;
        let mut proposals_accepted = 0u64;
        let mut cancelled_mid_chunk = false;

        for chain in &mut self.chains {
            if chain.termination.is_terminal() {
                continue;
            }
            let mut chunk_proposals = 0u32;
            let mut chunk_evals = 0u32;

            while !chain.termination.is_terminal()
                && chunk_proposals < self.config.max_proposals_per_chunk
            {
                if self.config.check_cancel_between_proposals && cancel_flag.is_cancelled() {
                    cancelled_mid_chunk = true;
                    break;
                }
                if chain.counters.proposals_completed >= self.config.total_proposals_per_chain {
                    chain.termination = McChainTermination::CompletedProposalBudget;
                    break;
                }
                let remaining_total_evals = self
                    .config
                    .total_evals_per_chain
                    .saturating_sub(chain.counters.joint_evaluations);
                if remaining_total_evals == 0 {
                    chain.termination = McChainTermination::ExhaustedEvaluationBudget;
                    break;
                }
                let needed_budget = u64::from(chain.workspace_bounds.max_evaluations_per_proposal)
                    .min(remaining_total_evals) as u32;
                let remaining_chunk_evals = self.config.max_evals_per_chunk - chunk_evals;
                if remaining_chunk_evals < needed_budget {
                    // Pause cleanly at chunk boundary without shrinking the proposal's scientific budget.
                    break;
                }

                let proposal_idx = chain.counters.proposals_completed;
                let saved_rng = chain.rng;
                let saved_mut_state = chain.mutation_state;
                let saved_cand = chain.candidate_pose.clone();
                chain.rng.proposal_index = proposal_idx;

                let mutated = match propose_mutation(
                    &chain.current_pose.pose,
                    &chain.mutation_config,
                    &mut chain.rng,
                    &mut chain.mutation_state,
                ) {
                    Ok(m) => m,
                    Err(e) => {
                        chain.rng = saved_rng;
                        chain.mutation_state = saved_mut_state;
                        chain.candidate_pose = saved_cand;
                        return Err(e);
                    }
                };
                chain.candidate_pose = McPoseSnapshot::uninitialized(mutated.torsions.len());
                chain.candidate_pose.pose = mutated.clone();
                chain.candidate_pose.origin_proposal = proposal_idx;

                let outcome = match minimizer.minimize_proposal(
                    chain.chain_id,
                    proposal_idx,
                    &mutated,
                    &chain.workspace_bounds,
                    needed_budget,
                ) {
                    Ok(o) => o,
                    Err(e) => {
                        chain.rng = saved_rng;
                        chain.mutation_state = saved_mut_state;
                        chain.candidate_pose = saved_cand;
                        return Err(e);
                    }
                };
                if outcome.evaluations > needed_budget {
                    chain.rng = saved_rng;
                    chain.mutation_state = saved_mut_state;
                    chain.candidate_pose = saved_cand;
                    return Err(CudaError::InvalidInput(
                        "minimizer exceeded reserved evaluation budget",
                    ));
                }

                chain.counters.proposals_completed += 1;
                chain.counters.local_opt_calls += 1;
                chain.counters.local_opt_iterations += u64::from(outcome.iterations);
                chain.counters.joint_evaluations += u64::from(outcome.evaluations);
                chain.counters.energy_only_evaluations +=
                    u64::from(outcome.energy_only_evaluations);
                chain.counters.line_search_steps += u64::from(outcome.line_search_steps);

                chunk_proposals += 1;
                chunk_evals += outcome.evaluations;
                proposals_executed += 1;
                evaluations_consumed += u64::from(outcome.evaluations);

                let accepted = apply_proposal_outcome(
                    chain,
                    proposal_idx,
                    outcome,
                    self.config.max_consecutive_local_failures,
                )?;
                if accepted {
                    proposals_accepted += 1;
                }

                if !chain.termination.is_terminal()
                    && chain.counters.proposals_completed >= self.config.total_proposals_per_chain
                {
                    chain.termination = McChainTermination::CompletedProposalBudget;
                }
            }

            if chunk_proposals > 0 {
                chain.counters.chunks_executed += 1;
            }
            if cancelled_mid_chunk {
                break;
            }
        }

        self.next_chunk_index += 1;
        self.total_chunks_executed += 1;

        if cancelled_mid_chunk || cancel_flag.is_cancelled() {
            self.mark_active_cancelled();
        }

        let active_chains_remaining = self
            .chains
            .iter()
            .filter(|c| !c.termination.is_terminal())
            .count();

        Ok(McChunkOutcome {
            chunk_index,
            proposals_executed,
            evaluations_consumed,
            proposals_accepted,
            active_chains_remaining,
            cancelled: self.cancelled,
            all_done: active_chains_remaining == 0,
        })
    }

    /// Run bounded chunks until all chains terminate or cancellation occurs.
    pub fn run_all<M: McProposalMinimizer>(
        &mut self,
        minimizer: &mut M,
        cancel_flag: &McCancellationFlag,
    ) -> Result<Vec<McChunkOutcome>, CudaError> {
        let mut outcomes = Vec::new();
        while !self.all_done() {
            let outcome = self.step_chunk(minimizer, cancel_flag)?;
            let stop = outcome.all_done || outcome.cancelled;
            outcomes.push(outcome);
            if stop {
                break;
            }
        }
        Ok(outcomes)
    }

    fn mark_active_cancelled(&mut self) {
        self.cancelled = true;
        for chain in &mut self.chains {
            if !chain.termination.is_terminal() {
                chain.termination = McChainTermination::CancelledAtCheckpoint;
            }
        }
    }
}

fn apply_proposal_outcome(
    chain: &mut ResidentMcChainState,
    proposal_idx: u64,
    outcome: ProposalMinimizeOutcome,
    max_consecutive_local_failures: u32,
) -> Result<bool, CudaError> {
    let finite = [
        outcome.inter_energy,
        outcome.intra_energy,
        outcome.box_penalty,
        outcome.total_energy,
        outcome.gradient_norm,
        outcome.max_box_violation,
    ]
    .iter()
    .all(|v| v.is_finite())
        && validate_pose(&outcome.pose).is_ok();

    let eligible = finite
        && outcome.termination != LocalOptTermination::LineSearchFailed
        && outcome.termination != LocalOptTermination::NumericalFailure;

    if !eligible {
        chain.counters.proposals_rejected_local_failure += 1;
        chain.mutation_state.consecutive_local_failures += 1;
        chain.mutation_state.consecutive_rejections += 1;
        chain.candidate_pose.valid = false;
        chain.candidate_pose.local_termination = Some(outcome.termination);
        if max_consecutive_local_failures > 0
            && chain.mutation_state.consecutive_local_failures >= max_consecutive_local_failures
        {
            chain.termination = McChainTermination::MaxConsecutiveLocalFailures;
        }
        return Ok(false);
    }

    chain.mutation_state.consecutive_local_failures = 0;
    let snap = McPoseSnapshot::from_evaluated(
        outcome.pose,
        outcome.inter_energy,
        outcome.intra_energy,
        outcome.box_penalty,
        outcome.total_energy,
        outcome.gradient_norm,
        outcome.max_box_violation,
        chain.mutation_config.feasibility_tolerance,
        proposal_idx,
        Some(outcome.termination),
    )?
    .with_heavy_atom_coords(outcome.heavy_atom_coords)?;
    chain.candidate_pose = snap.clone();

    if snap.feasible {
        let _ = chain.archive.offer(chain.chain_id, &snap);
    }
    if !chain.best_pose.valid || snap.total_energy < chain.best_pose.total_energy {
        chain.best_pose = snap.clone();
    }

    let delta_e = snap.total_energy - chain.current_pose.total_energy;
    let mut accepted = false;
    let mut uphill = false;

    if delta_e <= 0.0 {
        accepted = true;
    } else if chain.mutation_config.temperature_energy > 0.0 {
        let u = chain.rng.next_f32_open01();
        if u.ln() < -(delta_e / chain.mutation_config.temperature_energy) {
            accepted = true;
            uphill = true;
        }
    }

    if accepted {
        chain.current_pose = snap;
        chain.counters.proposals_accepted += 1;
        if uphill {
            chain.counters.proposals_accepted_uphill += 1;
        } else {
            chain.counters.proposals_accepted_downhill += 1;
        }
        chain.mutation_state.consecutive_rejections = 0;
    } else {
        chain.counters.proposals_rejected_metropolis += 1;
        chain.mutation_state.consecutive_rejections += 1;
    }
    Ok(accepted)
}

fn propose_mutation(
    current: &LocalOptPoseF32,
    cfg: &McMutationConfig,
    rng: &mut McRngState,
    state: &mut McMutationState,
) -> Result<LocalOptPoseF32, CudaError> {
    let has_torsions = !current.torsions.is_empty();
    let p_tor = if has_torsions { cfg.torsion_prob } else { 0.0 };
    let total_p = cfg.translation_prob + cfg.rotation_prob + p_tor;
    if !total_p.is_finite() || total_p <= 0.0 {
        return Err(CudaError::InvalidInput("invalid move probability sum"));
    }

    let pick = rng.next_f32_unit() * total_p;
    let mut next = current.clone();
    state.total_mutations_attempted += 1;
    state.last_joint_index = u32::MAX;
    state.last_delta_translation = [0.0; 3];
    state.last_delta_axis_angle = [0.0; 3];
    state.last_delta_torsion_rad = 0.0;

    if pick < cfg.translation_prob {
        let dir = sample_unit_sphere(rng);
        let r = cfg.translation_step_angstrom * rng.next_f32_unit().cbrt();
        let delta = [dir[0] * r, dir[1] * r, dir[2] * r];
        next.translation = [
            current.translation[0] + delta[0],
            current.translation[1] + delta[1],
            current.translation[2] + delta[2],
        ];
        state.last_move = McMoveKind::Translation;
        state.last_delta_translation = delta;
    } else if pick < cfg.translation_prob + cfg.rotation_prob {
        let axis = sample_unit_sphere(rng);
        let angle = (2.0 * rng.next_f32_unit() - 1.0) * cfg.rotation_step_rad;
        let omega = [axis[0] * angle, axis[1] * angle, axis[2] * angle];
        let dq = exp_so3_quat(omega);
        next.orientation = normalize_quat(mul_quat(dq, current.orientation))?;
        state.last_move = McMoveKind::Rotation;
        state.last_delta_axis_angle = omega;
    } else {
        let joint = ((rng.next_f32_unit() * current.torsions.len() as f32) as usize)
            .min(current.torsions.len() - 1);
        let delta = (2.0 * rng.next_f32_unit() - 1.0) * cfg.torsion_step_rad;
        next.torsions[joint] = wrap_pi_f32(current.torsions[joint] + delta);
        state.last_move = McMoveKind::Torsion;
        state.last_joint_index = joint as u32;
        state.last_delta_torsion_rad = delta;
    }
    Ok(next)
}

fn sample_unit_sphere(rng: &mut McRngState) -> [f32; 3] {
    loop {
        let x = 2.0 * rng.next_f32_unit() - 1.0;
        let y = 2.0 * rng.next_f32_unit() - 1.0;
        let s = x * x + y * y;
        if s > 0.0 && s < 1.0 {
            let factor = 2.0 * (1.0 - s).sqrt();
            return [x * factor, y * factor, 1.0 - 2.0 * s];
        }
    }
}

fn exp_so3_quat(omega: [f32; 3]) -> [f32; 4] {
    let norm = (omega[0] * omega[0] + omega[1] * omega[1] + omega[2] * omega[2]).sqrt();
    let half = 0.5 * norm;
    let sinc_half = if half < 1e-4 {
        1.0 - (half * half) / 6.0
    } else {
        half.sin() / half
    };
    let s = 0.5 * sinc_half;
    [half.cos(), s * omega[0], s * omega[1], s * omega[2]]
}

#[inline]
fn mul_quat(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    [
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    ]
}

fn normalize_quat(q: [f32; 4]) -> Result<[f32; 4], CudaError> {
    let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if !n.is_finite() || n <= 1e-6 {
        return Err(CudaError::InvalidInput("degenerate quaternion"));
    }
    Ok([q[0] / n, q[1] / n, q[2] / n, q[3] / n])
}

#[inline]
fn wrap_pi_f32(angle: f32) -> f32 {
    let tau = std::f32::consts::TAU;
    let pi = std::f32::consts::PI;
    let mut wrapped = (angle + pi).rem_euclid(tau) - pi;
    if wrapped <= -pi {
        wrapped += tau;
    }
    wrapped
}

fn validate_pose(pose: &LocalOptPoseF32) -> Result<(), CudaError> {
    if !pose.translation.iter().all(|v| v.is_finite())
        || !pose.orientation.iter().all(|v| v.is_finite())
        || !pose.torsions.iter().all(|v| v.is_finite())
    {
        return Err(CudaError::InvalidInput("pose coordinates must be finite"));
    }
    let norm = pose.orientation.iter().map(|v| v * v).sum::<f32>().sqrt();
    if !norm.is_finite() || (norm - 1.0).abs() > 1e-3 {
        return Err(CudaError::InvalidInput(
            "pose orientation must be a unit quaternion",
        ));
    }
    Ok(())
}
