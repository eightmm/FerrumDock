//! Deterministic seeded Metropolis Monte Carlo global docking search over a
//! generic batched evaluator trait (`PoseSearchEvaluator`) and fixed-chart
//! molecular local optimization (`Opt00Bfgs`, `Opt01Lbfgs`, `Opt02CautiousLbfgs`,
//! `Opt03Adadelta`).

pub mod proposal;
pub(crate) mod replica;
pub mod restart;
pub mod steric_bank;

use crate::rmsd::{
    cluster_top_k, cluster_top_k_with_support, ClusteringConfig, DiversePoseCandidate, RmsdError,
    RmsdMetric, DEFAULT_RMSD_CUTOFF_ANGSTROM,
};
use crate::{
    minimize, minimize_adadelta, minimize_cautious_lbfgs, minimize_lbfgs, AdadeltaOptions,
    BfgsOptions, CautiousLbfgsOptions, LbfgsOptions, OptimizeError, Termination,
};
use fd_core::{
    left_jacobian_transpose_mul, validate_buffers, wrap_angle_pi, EvalError, Objective, Pose,
    UnitQuaternion, Vec3,
};
use std::cell::{Cell, RefCell};
use std::collections::VecDeque;
use std::f64::consts::{PI, TAU};
use std::fmt;
use std::str::FromStr;
use std::sync::atomic::{AtomicBool, Ordering};

/// Deterministic SplitMix64 generator used for seed expansion and counter mixing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform `f64` in `[0, 1)` using 53 bits of precision.
    pub fn next_f64_unit(&mut self) -> f64 {
        const SCALE: f64 = 1.0 / ((1_u64 << 53) as f64);
        ((self.next_u64() >> 11) as f64) * SCALE
    }

    /// Uniform `f64` strictly in `(0, 1)` for log-space acceptance checks.
    pub fn next_f64_open01(&mut self) -> f64 {
        const SCALE: f64 = 1.0 / ((1_u64 << 53) as f64);
        (((self.next_u64() >> 11) as f64) + 0.5) * SCALE
    }
}

/// Deterministic PCG64 (PCG-XSL-RR-128/64) pseudorandom number generator.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Pcg64 {
    state: u128,
    inc: u128,
}

impl Pcg64 {
    const MULTIPLIER: u128 = 0x2360_ED05_1FC6_5DA4_4385_DF64_9FCC_F645;

    pub fn from_seed_and_stream(seed: u128, stream: u128) -> Self {
        let inc = (stream << 1) | 1;
        let mut rng = Self { state: 0, inc };
        let _ = rng.next_u64();
        rng.state = rng.state.wrapping_add(seed);
        let _ = rng.next_u64();
        rng
    }

    /// Seed PCG64 deterministically from a 64-bit master seed and stream tag
    /// using [`SplitMix64`].
    pub fn from_splitmix(master_seed: u64, stream_tag: u64) -> Self {
        let mut sm = SplitMix64::new(master_seed ^ stream_tag.rotate_left(17));
        let seed_lo = u128::from(sm.next_u64());
        let seed_hi = u128::from(sm.next_u64());
        let stream_lo = u128::from(sm.next_u64());
        let stream_hi = u128::from(sm.next_u64());
        Self::from_seed_and_stream((seed_hi << 64) | seed_lo, (stream_hi << 64) | stream_lo)
    }

    pub fn next_u64(&mut self) -> u64 {
        let old = self.state;
        self.state = old.wrapping_mul(Self::MULTIPLIER).wrapping_add(self.inc);
        let xorshifted = ((old >> 64) as u64) ^ (old as u64);
        let rot = (old >> 122) as u32;
        xorshifted.rotate_right(rot)
    }

    /// Uniform `f64` in `[0, 1)` using 53 bits of precision.
    pub fn next_f64_unit(&mut self) -> f64 {
        const SCALE: f64 = 1.0 / ((1_u64 << 53) as f64);
        ((self.next_u64() >> 11) as f64) * SCALE
    }

    /// Uniform `f64` strictly in `(0, 1)`.
    pub fn next_f64_open01(&mut self) -> f64 {
        const SCALE: f64 = 1.0 / ((1_u64 << 53) as f64);
        (((self.next_u64() >> 11) as f64) + 0.5) * SCALE
    }

    pub fn uniform_range(&mut self, low: f64, high: f64) -> f64 {
        low + (high - low) * self.next_f64_unit()
    }

    /// Uniform random vector on the unit sphere `S^2` (Marsaglia rejection).
    pub fn uniform_unit_sphere(&mut self) -> Vec3 {
        loop {
            let x = 2.0 * self.next_f64_unit() - 1.0;
            let y = 2.0 * self.next_f64_unit() - 1.0;
            let s = x * x + y * y;
            if s > 0.0 && s < 1.0 {
                let factor = 2.0 * (1.0 - s).sqrt();
                return Vec3::new(x * factor, y * factor, 1.0 - 2.0 * s);
            }
        }
    }

    /// Uniform random vector inside the 3D ball of radius `radius`.
    pub fn uniform_ball(&mut self, radius: f64) -> Vec3 {
        let dir = self.uniform_unit_sphere();
        let r = radius * self.next_f64_unit().cbrt();
        dir * r
    }

    /// Uniform Haar-measure orientation on SO(3) (Shoemake algorithm).
    pub fn uniform_rotation(&mut self) -> Result<UnitQuaternion, EvalError> {
        let u1 = self.next_f64_unit();
        let u2 = TAU * self.next_f64_unit();
        let u3 = TAU * self.next_f64_unit();
        let r1 = (1.0 - u1).sqrt();
        let r2 = u1.sqrt();
        UnitQuaternion::new_normalized(r2 * u3.cos(), r1 * u2.sin(), r1 * u2.cos(), r2 * u3.sin())
    }
}

#[repr(u64)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RngPhase {
    Initialization = 1,
    MoveSelection = 2,
    MoveValue = 3,
    Acceptance = 4,
}

/// Derive an independent, deterministic PCG64 stream from the logical search coordinates
/// `(master_seed, ligand_identity_hash, chain_id, phase, proposal_index, retry_index)`.
pub fn derive_stream_rng(
    master_seed: u64,
    ligand_identity_hash: u64,
    chain_id: usize,
    phase: RngPhase,
    proposal_index: usize,
    retry_index: usize,
) -> Pcg64 {
    derive_domain_rng(
        master_seed,
        ligand_identity_hash,
        chain_id,
        phase as u64,
        proposal_index,
        retry_index,
    )
}

pub(super) fn derive_domain_rng(
    master_seed: u64,
    ligand_identity_hash: u64,
    chain_id: usize,
    phase: u64,
    proposal_index: usize,
    retry_index: usize,
) -> Pcg64 {
    let mut mixer = SplitMix64::new(master_seed);
    let mix_u64 = |sm: &mut SplitMix64, val: u64| {
        let k = sm.next_u64() ^ val;
        *sm = SplitMix64::new(k);
    };
    mix_u64(&mut mixer, ligand_identity_hash);
    mix_u64(&mut mixer, chain_id as u64);
    mix_u64(&mut mixer, phase);
    mix_u64(&mut mixer, proposal_index as u64);
    mix_u64(&mut mixer, retry_index as u64);
    let seed_lo = u128::from(mixer.next_u64());
    let seed_hi = u128::from(mixer.next_u64());
    let stream_lo = u128::from(mixer.next_u64());
    let stream_hi = u128::from(mixer.next_u64());
    Pcg64::from_seed_and_stream((seed_hi << 64) | seed_lo, (stream_hi << 64) | stream_lo)
}

/// Local optimizer family from `docs/optimizers.md` (FD-009).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OptimizerVariant {
    Opt00Bfgs,
    Opt01Lbfgs,
    Opt02CautiousLbfgs,
    Opt03Adadelta,
}

impl OptimizerVariant {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Opt00Bfgs => "opt00",
            Self::Opt01Lbfgs => "opt01",
            Self::Opt02CautiousLbfgs => "opt02",
            Self::Opt03Adadelta => "opt03",
        }
    }
}

impl fmt::Display for OptimizerVariant {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for OptimizerVariant {
    type Err = SearchError;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "opt00" | "bfgs" | "opt00-bfgs" => Ok(Self::Opt00Bfgs),
            "opt01" | "lbfgs" | "opt01-lbfgs" => Ok(Self::Opt01Lbfgs),
            "opt02" | "cautious-lbfgs" | "opt02-cautious-lbfgs" => Ok(Self::Opt02CautiousLbfgs),
            "opt03" | "adadelta" | "opt03-adadelta" => Ok(Self::Opt03Adadelta),
            _ => Err(SearchError::InvalidConfig(
                "unknown optimizer variant; expected opt00|opt01|opt02|opt03",
            )),
        }
    }
}

/// Separate empirical energy components in kcal/mol.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PoseEnergy {
    pub intermolecular: f64,
    pub intramolecular: f64,
    pub box_penalty: f64,
    pub constraint_penalty: f64,
    pub search_objective: f64,
}

impl From<fd_scoring::EnergyBreakdown> for PoseEnergy {
    fn from(b: fd_scoring::EnergyBreakdown) -> Self {
        Self {
            intermolecular: b.intermolecular,
            intramolecular: b.intramolecular,
            box_penalty: b.box_penalty,
            constraint_penalty: b.constraint_penalty,
            search_objective: b.search_objective,
        }
    }
}

impl PoseEnergy {
    /// Restore the evaluation mode at the reporting boundary without recomputing the objective.
    pub fn breakdown(
        self,
        evaluation_mode: fd_scoring::EvaluationMode,
    ) -> fd_scoring::EnergyBreakdown {
        fd_scoring::EnergyBreakdown {
            intermolecular: self.intermolecular,
            intramolecular: self.intramolecular,
            box_penalty: self.box_penalty,
            constraint_penalty: self.constraint_penalty,
            search_objective: self.search_objective,
            evaluation_mode,
        }
    }

    pub fn is_finite(&self) -> bool {
        self.intermolecular.is_finite()
            && self.intramolecular.is_finite()
            && self.box_penalty.is_finite()
            && self.constraint_penalty.is_finite()
            && self.search_objective.is_finite()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LocalTermination {
    GradientConverged,
    BestStateNotConverged,
    MaximumIterations,
    MaximumEvaluations,
    LineSearchFailed,
}

impl LocalTermination {
    pub const fn is_eligible(self) -> bool {
        !matches!(self, Self::LineSearchFailed)
    }

    pub const fn is_truncated(self) -> bool {
        matches!(self, Self::MaximumIterations | Self::MaximumEvaluations)
    }
}

impl From<Termination> for LocalTermination {
    fn from(t: Termination) -> Self {
        match t {
            Termination::GradientConverged => Self::GradientConverged,
            Termination::BestStateNotConverged => Self::BestStateNotConverged,
            Termination::MaximumIterations => Self::MaximumIterations,
            Termination::MaximumEvaluations => Self::MaximumEvaluations,
            Termination::LineSearchFailed => Self::LineSearchFailed,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct PoseEvaluation {
    pub energy: PoseEnergy,
    /// Ligand atom coordinates in receptor frame (angstroms).
    pub atom_coords: Vec<Vec3>,
    /// Derivative of `search_objective` with respect to `(delta_t, delta_omega, delta_theta)`.
    pub param_gradient: Vec<f64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct LocalOptOutcome {
    pub pose: Pose,
    pub energy: PoseEnergy,
    pub atom_coords: Vec<Vec3>,
    pub gradient_norm: f64,
    pub iterations: usize,
    pub evaluations: usize,
    pub termination: LocalTermination,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LocalOptWork {
    pub energy_only_evaluations: usize,
    pub joint_evaluations: usize,
    pub other_evaluations: usize,
}

impl LocalOptWork {
    pub fn joint(joint_evaluations: usize) -> Self {
        Self {
            joint_evaluations,
            ..Self::default()
        }
    }

    fn checked_total(self) -> Option<usize> {
        self.joint_evaluations
            .checked_add(self.energy_only_evaluations)?
            .checked_add(self.other_evaluations)
    }
}

/// A local solve's result and work, including calls that returned errors.
/// For indeterminate completion, work is a lower bound.
#[derive(Clone, Debug, PartialEq)]
pub struct CountedLocalOptResult {
    pub result: Result<LocalOptOutcome, SearchError>,
    pub work: LocalOptWork,
    indeterminate: bool,
    evaluation_denied: bool,
}

impl CountedLocalOptResult {
    pub fn complete(result: Result<LocalOptOutcome, SearchError>, work: LocalOptWork) -> Self {
        Self {
            result,
            work,
            indeterminate: false,
            evaluation_denied: false,
        }
    }

    pub fn indeterminate(error: SearchError, known_work: LocalOptWork) -> Self {
        Self {
            result: Err(error),
            work: known_work,
            indeterminate: true,
            evaluation_denied: false,
        }
    }

    pub fn is_indeterminate(&self) -> bool {
        self.indeterminate
    }

    pub(crate) fn evaluation_denied(&self) -> bool {
        self.evaluation_denied
    }

    fn from_legacy_result(result: Result<LocalOptOutcome, SearchError>) -> Self {
        match result {
            Ok(outcome) => {
                let work = LocalOptWork::joint(outcome.evaluations);
                Self::complete(Ok(outcome), work)
            }
            // Unmigrated batch overrides retain their historical failure charge.
            Err(error) => Self::complete(Err(error), LocalOptWork::joint(1)),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct LocalOptConfig {
    pub variant: OptimizerVariant,
    pub max_iterations: usize,
    pub max_evaluations: usize,
    pub max_line_search_steps: usize,
    pub gradient_tolerance: f64,
    pub initial_step: f64,
    pub min_step: f64,
    pub armijo_c1: f64,
    pub backtrack_factor: f64,
    /// Rotation chart radius strictly below `PI` radians.
    pub rotation_chart_radius: f64,
    pub lbfgs_history: usize,
    pub cautious_eps: f64,
    pub curvature_c2: f64,
    pub adadelta_rho: f64,
    pub adadelta_eps: f64,
    pub adadelta_max_step_norm: f64,
}

impl Default for LocalOptConfig {
    fn default() -> Self {
        let bfgs = BfgsOptions::default();
        let lbfgs = LbfgsOptions::default();
        let cautious = CautiousLbfgsOptions::default();
        let adadelta = AdadeltaOptions::default();
        Self {
            variant: OptimizerVariant::Opt00Bfgs,
            max_iterations: 100,
            max_evaluations: 256,
            max_line_search_steps: bfgs.max_line_search_steps,
            gradient_tolerance: 1e-4,
            initial_step: bfgs.initial_step,
            min_step: bfgs.min_step,
            armijo_c1: bfgs.armijo_c1,
            backtrack_factor: bfgs.backtrack_factor,
            rotation_chart_radius: PI - 1e-3,
            lbfgs_history: lbfgs.history_size,
            cautious_eps: cautious.cautious_eps,
            curvature_c2: cautious.curvature_c2,
            adadelta_rho: adadelta.rho,
            adadelta_eps: adadelta.epsilon,
            adadelta_max_step_norm: adadelta.max_step_norm,
        }
    }
}

impl LocalOptConfig {
    pub fn validate(&self) -> Result<(), SearchError> {
        if !self.rotation_chart_radius.is_finite()
            || self.rotation_chart_radius <= 0.0
            || self.rotation_chart_radius >= PI
        {
            return Err(SearchError::InvalidConfig(
                "rotation_chart_radius must be finite and in (0, PI)",
            ));
        }
        match self.variant {
            OptimizerVariant::Opt00Bfgs => self
                .to_bfgs_options(self.max_evaluations)
                .validate()
                .map_err(|_| SearchError::InvalidConfig("invalid Opt00Bfgs options")),
            OptimizerVariant::Opt01Lbfgs => self
                .to_lbfgs_options(self.max_evaluations)
                .validate()
                .map_err(|_| SearchError::InvalidConfig("invalid Opt01Lbfgs options")),
            OptimizerVariant::Opt02CautiousLbfgs => self
                .to_cautious_options(self.max_evaluations)
                .validate()
                .map_err(|_| SearchError::InvalidConfig("invalid Opt02CautiousLbfgs options")),
            OptimizerVariant::Opt03Adadelta => self
                .to_adadelta_options(self.max_evaluations)
                .validate()
                .map_err(|_| SearchError::InvalidConfig("invalid Opt03Adadelta options")),
        }
    }

    fn to_bfgs_options(&self, max_evaluations: usize) -> BfgsOptions {
        BfgsOptions {
            max_iterations: self.max_iterations,
            max_evaluations,
            max_line_search_steps: self.max_line_search_steps,
            gradient_tolerance: self.gradient_tolerance,
            initial_step: self.initial_step,
            min_step: self.min_step,
            armijo_c1: self.armijo_c1,
            backtrack_factor: self.backtrack_factor,
        }
    }

    fn to_lbfgs_options(&self, max_evaluations: usize) -> LbfgsOptions {
        LbfgsOptions {
            history_size: self.lbfgs_history,
            max_iterations: self.max_iterations,
            max_evaluations,
            max_line_search_steps: self.max_line_search_steps,
            gradient_tolerance: self.gradient_tolerance,
            initial_step: self.initial_step,
            min_step: self.min_step,
            armijo_c1: self.armijo_c1,
            backtrack_factor: self.backtrack_factor,
        }
    }

    fn to_cautious_options(&self, max_evaluations: usize) -> CautiousLbfgsOptions {
        CautiousLbfgsOptions {
            history_size: self.lbfgs_history,
            cautious_eps: self.cautious_eps,
            armijo_c1: self.armijo_c1,
            curvature_c2: self.curvature_c2,
            max_iterations: self.max_iterations,
            max_evaluations,
            max_line_search_steps: self.max_line_search_steps,
            gradient_tolerance: self.gradient_tolerance,
            initial_step: self.initial_step,
            min_step: self.min_step,
            max_step: 1e6,
        }
    }

    fn to_adadelta_options(&self, max_evaluations: usize) -> AdadeltaOptions {
        AdadeltaOptions {
            rho: self.adadelta_rho,
            epsilon: self.adadelta_eps,
            max_step_norm: self.adadelta_max_step_norm,
            max_iterations: self.max_iterations,
            max_evaluations,
            gradient_tolerance: self.gradient_tolerance,
        }
    }
}

/// Axis-aligned search box used for random root sampling and output feasibility.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SearchBoxBounds {
    pub center: Vec3,
    pub size: Vec3,
    pub feasibility_tolerance_angstrom: f64,
}

impl SearchBoxBounds {
    pub fn new(center: Vec3, size: Vec3) -> Result<Self, SearchError> {
        let bounds = Self {
            center,
            size,
            feasibility_tolerance_angstrom: 1e-4,
        };
        bounds.validate()?;
        Ok(bounds)
    }

    pub fn validate(&self) -> Result<(), SearchError> {
        if !self.center.is_finite() || !self.size.is_finite() {
            return Err(SearchError::InvalidConfig(
                "search box center/size must be finite",
            ));
        }
        if self.size.x <= 0.0 || self.size.y <= 0.0 || self.size.z <= 0.0 {
            return Err(SearchError::InvalidConfig(
                "search box size must be positive on all axes",
            ));
        }
        if !self.feasibility_tolerance_angstrom.is_finite()
            || self.feasibility_tolerance_angstrom < 0.0
        {
            return Err(SearchError::InvalidConfig(
                "feasibility_tolerance_angstrom must be finite and non-negative",
            ));
        }
        Ok(())
    }

    pub fn min_corner(&self) -> Vec3 {
        self.center - self.size * 0.5
    }

    pub fn max_corner(&self) -> Vec3 {
        self.center + self.size * 0.5
    }

    pub fn max_violation(&self, coords: &[Vec3]) -> f64 {
        let min_c = self.min_corner();
        let max_c = self.max_corner();
        // Finite center and size can still overflow a corner. In that case
        // an infinity could compare inside, so validate before the fast path.
        if (!min_c.is_finite() || !max_c.is_finite()) && coords.iter().any(|x| !x.is_finite()) {
            return f64::INFINITY;
        }
        let mut max_v = 0.0_f64;
        for &x in coords {
            // Comparing against finite bounds rejects NaN/Inf as well, so
            // in-box atoms skip `norm()`/`sqrt()` completely (bit-identical).
            let inside = (x.x >= min_c.x)
                & (x.x <= max_c.x)
                & (x.y >= min_c.y)
                & (x.y <= max_c.y)
                & (x.z >= min_c.z)
                & (x.z <= max_c.z);
            if inside {
                continue;
            }
            if !x.is_finite() {
                return f64::INFINITY;
            }
            let clamped = Vec3::new(
                x.x.max(min_c.x).min(max_c.x),
                x.y.max(min_c.y).min(max_c.y),
                x.z.max(min_c.z).min(max_c.z),
            );
            let v = (x - clamped).norm();
            if v > max_v {
                max_v = v;
            }
        }
        max_v
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MutationProbabilities {
    pub translation: f64,
    pub rotation: f64,
    pub torsion: f64,
}

impl Default for MutationProbabilities {
    fn default() -> Self {
        Self {
            translation: 0.35,
            rotation: 0.35,
            torsion: 0.30,
        }
    }
}

impl MutationProbabilities {
    pub fn validate(&self) -> Result<(), SearchError> {
        if ![self.translation, self.rotation, self.torsion]
            .iter()
            .all(|v| v.is_finite() && *v >= 0.0)
        {
            return Err(SearchError::InvalidConfig(
                "mutation probabilities must be finite and non-negative",
            ));
        }
        if self.translation + self.rotation <= 0.0 {
            return Err(SearchError::InvalidConfig(
                "translation + rotation probability must be positive",
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct SearchConfig {
    pub seed: u64,
    pub ligand_identity_hash: u64,
    pub num_chains: usize,
    pub proposals_per_chain: usize,
    pub max_init_retries_per_chain: usize,
    /// Optional ordered raw starts for controlled strategy comparisons.
    /// Exactly one pose per initial chain/bank/population slot is required.
    /// Explicit starts require zero initialization retries; there is no random
    /// fallback. `None` preserves each strategy's existing initialization.
    pub initial_poses: Option<Vec<Pose>>,
    /// Optional per-chain pre-selected torsion vectors (e.g. `--init-sampler torsion-bank`).
    /// Preserves each chain's torsion angles while allowing normal box
    /// translation/orientation sampling and initialization retries on steric clash
    /// or infeasibility. Mutually exclusive with `initial_poses`.
    pub initial_torsions: Option<Vec<Vec<f64>>>,
    /// Optional strict global joint-evaluation budget partitioned across chains before launch.
    /// MC charges all work categories reported by counted local solves to this budget.
    pub max_total_evaluations: Option<usize>,
    /// Metropolis energy temperature `k_B * T` in kcal/mol (`0.0` = greedy downhill/equal).
    pub temperature_energy: f64,
    pub translation_step_angstrom: f64,
    pub rotation_step_rad: f64,
    pub torsion_step_rad: f64,
    pub mutation_probs: MutationProbabilities,
    pub local_opt: LocalOptConfig,
    pub archive_capacity: usize,
    /// Optional RMSD cutoff in angstroms for returned modes only.
    pub final_rmsd_cutoff: Option<f64>,
    /// Optional energy window above the best mode for returned modes only.
    pub final_energy_window: Option<f64>,
    pub archive_rmsd_cutoff: f64,
    pub energy_window: Option<f64>,
    pub num_modes: usize,
    pub rmsd_metric: RmsdMetric,
    pub search_box: SearchBoxBounds,
}

impl SearchConfig {
    /// Resolve each unset override independently from the archive settings.
    pub fn final_clustering(&self) -> ClusteringConfig {
        ClusteringConfig {
            rmsd_cutoff: self.final_rmsd_cutoff.unwrap_or(self.archive_rmsd_cutoff),
            max_modes: self.num_modes,
            energy_window: self
                .final_energy_window
                .or(self.energy_window)
                .map(crate::rmsd::canonical_f64),
            metric: self.rmsd_metric.clone(),
        }
    }

    pub fn new(search_box: SearchBoxBounds) -> Self {
        Self {
            seed: 42,
            ligand_identity_hash: 0,
            num_chains: 8,
            proposals_per_chain: 32,
            max_init_retries_per_chain: 4,
            initial_poses: None,
            initial_torsions: None,
            max_total_evaluations: None,
            temperature_energy: 1.2,
            translation_step_angstrom: 2.0,
            rotation_step_rad: 1.0,
            torsion_step_rad: PI,
            mutation_probs: MutationProbabilities::default(),
            local_opt: LocalOptConfig::default(),
            archive_capacity: 64,
            final_rmsd_cutoff: None,
            final_energy_window: None,
            archive_rmsd_cutoff: DEFAULT_RMSD_CUTOFF_ANGSTROM,
            energy_window: Some(3.0),
            num_modes: 9,
            rmsd_metric: RmsdMetric::DirectAtomOrder,
            search_box,
        }
    }

    pub fn validate(&self) -> Result<(), SearchError> {
        self.search_box.validate()?;
        self.mutation_probs.validate()?;
        self.local_opt.validate()?;
        if self.num_chains == 0 {
            return Err(SearchError::InvalidConfig("num_chains must be positive"));
        }
        if self.initial_poses.is_some() && self.initial_torsions.is_some() {
            return Err(SearchError::InvalidConfig(
                "cannot specify both initial_poses and initial_torsions",
            ));
        }
        if self.initial_poses.is_some() && self.max_init_retries_per_chain != 0 {
            return Err(SearchError::InvalidConfig(
                "explicit initial poses require max_init_retries_per_chain == 0",
            ));
        }
        if !self.temperature_energy.is_finite() || self.temperature_energy < 0.0 {
            return Err(SearchError::InvalidConfig(
                "temperature_energy must be finite and non-negative",
            ));
        }
        if !self.translation_step_angstrom.is_finite() || self.translation_step_angstrom <= 0.0 {
            return Err(SearchError::InvalidConfig(
                "translation_step_angstrom must be finite and positive",
            ));
        }
        if !self.rotation_step_rad.is_finite() || self.rotation_step_rad <= 0.0 {
            return Err(SearchError::InvalidConfig(
                "rotation_step_rad must be finite and positive",
            ));
        }
        if !self.torsion_step_rad.is_finite() || self.torsion_step_rad <= 0.0 {
            return Err(SearchError::InvalidConfig(
                "torsion_step_rad must be finite and positive",
            ));
        }
        if self
            .final_rmsd_cutoff
            .is_some_and(|v| !v.is_finite() || v <= 0.0)
            || self
                .final_energy_window
                .is_some_and(|v| !v.is_finite() || v < 0.0)
        {
            return Err(SearchError::InvalidConfig("invalid final pose selection"));
        }
        if self.archive_capacity == 0 || self.num_modes == 0 {
            return Err(SearchError::InvalidConfig(
                "archive_capacity and num_modes must be positive",
            ));
        }
        if !self.archive_rmsd_cutoff.is_finite() || self.archive_rmsd_cutoff < 0.0 {
            return Err(SearchError::InvalidConfig(
                "archive_rmsd_cutoff must be finite and non-negative",
            ));
        }
        if let Some(w) = self.energy_window {
            if !w.is_finite() || w < 0.0 {
                return Err(SearchError::InvalidConfig(
                    "energy_window must be finite and non-negative",
                ));
            }
        }
        Ok(())
    }

    /// Validate the complete cohort before any initialization work is executed.
    pub(crate) fn validate_initial_poses(
        &self,
        expected_starts: usize,
        active_torsions: usize,
    ) -> Result<(), SearchError> {
        if let Some(poses) = &self.initial_poses {
            if poses.len() != expected_starts {
                return Err(SearchError::InvalidConfig(
                    "initial poses must match the strategy initialization size",
                ));
            }
            for pose in poses {
                pose.validate()?;
                if pose.torsions.len() != active_torsions {
                    return Err(SearchError::EvaluatorMismatch(
                        "initial pose torsion count does not match the evaluator",
                    ));
                }
            }
        }
        if let Some(torsion_bank) = &self.initial_torsions {
            if torsion_bank.len() != expected_starts {
                return Err(SearchError::InvalidConfig(
                    "initial torsions must match the strategy initialization size",
                ));
            }
            for torsions in torsion_bank {
                if torsions.len() != active_torsions {
                    return Err(SearchError::EvaluatorMismatch(
                        "initial torsion count does not match the evaluator",
                    ));
                }
                if torsions.iter().any(|angle| !angle.is_finite()) {
                    return Err(SearchError::InvalidConfig(
                        "initial torsion angles must be finite",
                    ));
                }
            }
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct CandidatePose {
    pub candidate_id: u64,
    pub chain_id: usize,
    pub proposal_index: usize,
    pub pose: Pose,
    pub energy: PoseEnergy,
    pub heavy_coords: Vec<Vec3>,
    pub atom_coords: Vec<Vec3>,
    pub local_termination: LocalTermination,
    pub local_truncated: bool,
    pub local_evaluations: usize,
    pub local_iterations: usize,
    pub max_box_violation_angstrom: f64,
    pub feasible: bool,
}

impl CandidatePose {
    /// Common validated boundary between a local result and MC retention.
    pub(super) fn from_local(
        outcome: LocalOptOutcome,
        heavy: &[usize],
        bounds: &SearchBoxBounds,
        candidate_id: u64,
        chain_id: usize,
        proposal_index: usize,
    ) -> Result<Self, SearchError> {
        if !outcome.termination.is_eligible() || !outcome.energy.is_finite() {
            return Err(SearchError::EvaluatorMismatch("ineligible local result"));
        }
        let heavy_coords = extract_heavy_coords(&outcome.atom_coords, heavy)?;
        let violation = bounds.max_violation(&heavy_coords);
        if !violation.is_finite() {
            return Err(EvalError::NonFinite("box violation").into());
        }
        Ok(Self {
            candidate_id,
            chain_id,
            proposal_index,
            pose: outcome.pose,
            energy: outcome.energy,
            heavy_coords,
            atom_coords: outcome.atom_coords,
            local_termination: outcome.termination,
            local_truncated: outcome.termination.is_truncated(),
            local_evaluations: outcome.evaluations,
            local_iterations: outcome.iterations,
            max_box_violation_angstrom: violation,
            feasible: violation <= bounds.feasibility_tolerance_angstrom,
        })
    }
}

/// Preserve each controller's floating-point convention and lazy RNG draw.
#[derive(Clone, Copy)]
pub(super) enum MetropolisMath {
    LogUniform,
    Exponential,
}

impl MetropolisMath {
    pub(super) fn accepts(self, delta: f64, temperature: f64, draw: impl FnOnce() -> f64) -> bool {
        if delta <= 0.0 {
            return true;
        }
        if temperature == 0.0 {
            return false;
        }
        let uniform = draw();
        match self {
            Self::LogUniform => uniform.ln() < -delta / temperature,
            Self::Exponential => uniform < (-delta / temperature).exp(),
        }
    }
}

impl DiversePoseCandidate for CandidatePose {
    fn sort_energy(&self) -> f64 {
        self.energy.search_objective
    }
    fn heavy_coords(&self) -> &[Vec3] {
        &self.heavy_coords
    }
    fn tie_break_key(&self) -> (usize, usize, u64) {
        (self.chain_id, self.proposal_index, self.candidate_id)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SearchStopReason {
    Completed,
    EvaluationBudgetExhausted,
    Cancelled,
    NoFeasiblePoses,
    AllChainsFailedInitialization,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SearchAccounting {
    pub chains_requested: usize,
    pub chains_initialized: usize,
    pub chains_failed_initialization: usize,
    pub init_attempts: usize,
    pub proposals_attempted: usize,
    pub proposals_accepted_mc: usize,
    pub proposals_rejected_mc: usize,
    pub proposals_rejected_local_failure: usize,
    pub proposals_truncated_local: usize,
    pub proposals_infeasible: usize,
    pub total_joint_evaluations: usize,
    pub total_energy_only_evaluations: usize,
    pub total_local_iterations: usize,
    pub cancelled: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct McSearchResult {
    pub candidates: Vec<CandidatePose>,
    /// Per-candidate count of unique `chain_id`s within 2.0 Å in the search archive (`n_unique_chains`).
    pub candidate_supports: Vec<usize>,
    pub best_search_pose: Option<CandidatePose>,
    pub stop_reason: SearchStopReason,
    pub accounting: SearchAccounting,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SearchError {
    InvalidConfig(&'static str),
    EvaluatorMismatch(&'static str),
    Evaluation(EvalError),
    LocalOptimizer(OptimizeError),
    Rmsd(RmsdError),
}

impl fmt::Display for SearchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(msg) | Self::EvaluatorMismatch(msg) => f.write_str(msg),
            Self::Evaluation(err) => write!(f, "pose evaluation error: {err}"),
            Self::LocalOptimizer(err) => write!(f, "local optimization error: {err}"),
            Self::Rmsd(err) => write!(f, "RMSD/clustering error: {err}"),
        }
    }
}

impl std::error::Error for SearchError {}

impl From<EvalError> for SearchError {
    fn from(value: EvalError) -> Self {
        Self::Evaluation(value)
    }
}

impl From<OptimizeError> for SearchError {
    fn from(value: OptimizeError) -> Self {
        Self::LocalOptimizer(value)
    }
}

impl From<RmsdError> for SearchError {
    fn from(value: RmsdError) -> Self {
        Self::Rmsd(value)
    }
}

/// Optional native diversity decisions for an ordered batch of population poses.
pub trait PopulationDiversity {
    /// Return an inserted/replaced slot per offer or None for rejection.
    /// The first initial members are incumbents. Archive input is already
    /// energy-ordered and filtered by its energy window.
    fn select(
        &self,
        mode: PopulationMode,
        poses: &[&CandidatePose],
        initial: usize,
        capacity: usize,
        cutoff: f64,
    ) -> Result<Vec<Option<usize>>, SearchError>;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PopulationMode {
    CsaBank,
    OrderedArchive,
}

/// Generic pose evaluation & local-optimization backend trait supporting both CPU
/// reference systems and GPU batched device backends.
pub trait PoseSearchEvaluator {
    fn population_diversity(&self) -> Option<&dyn PopulationDiversity> {
        None
    }

    /// Number of active torsion DOFs (`pose.torsions.len()`).
    fn active_torsions(&self) -> usize;

    /// Indices inside `PoseEvaluation::atom_coords` corresponding to heavy atoms.
    fn heavy_atom_indices(&self) -> &[usize];

    /// Evaluate energy, coordinates, and `(g_t, g_omega, g_theta)` at `pose`.
    fn evaluate_pose(&self, pose: &Pose) -> Result<PoseEvaluation, EvalError>;

    /// The flag is true once a joint evaluation begins, including if it fails.
    /// A guard that denies the call before evaluation returns false.
    fn evaluate_pose_counted(&self, pose: &Pose) -> (Result<PoseEvaluation, EvalError>, bool) {
        (self.evaluate_pose(pose), true)
    }

    /// Evaluate `pose` into caller-owned scratch buffers to avoid per-trial
    /// coordinate and gradient allocations.
    ///
    /// Default implementations forward to [`Self::evaluate_pose_counted`] so
    /// existing evaluators remain compatible and bit-identical.
    fn evaluate_pose_into_counted(
        &self,
        pose: &Pose,
        atom_coords: &mut Vec<Vec3>,
        param_gradient: &mut Vec<f64>,
    ) -> (Result<PoseEnergy, EvalError>, bool) {
        let (result, started) = self.evaluate_pose_counted(pose);
        let energy = result.map(|eval| {
            atom_coords.clear();
            atom_coords.extend_from_slice(&eval.atom_coords);
            param_gradient.clear();
            param_gradient.extend_from_slice(&eval.param_gradient);
            eval.energy
        });
        (energy, started)
    }

    /// Batched evaluation; GPU backends can override with a single batched launch.
    fn evaluate_batch(&self, poses: &[Pose]) -> Vec<Result<PoseEvaluation, EvalError>> {
        poses.iter().map(|p| self.evaluate_pose(p)).collect()
    }

    /// Locally optimize a batch of starting poses with per-pose evaluation budgets.
    ///
    /// Default implementation runs the fixed-chart molecular local optimizer over
    /// `evaluate_pose`; GPU backends can override to execute device-resident
    /// batched local minimization without per-step host callbacks.
    fn optimize_batch(
        &self,
        starts: &[Pose],
        config: &LocalOptConfig,
        max_evaluations_per_pose: &[usize],
    ) -> Result<Vec<Result<LocalOptOutcome, SearchError>>, SearchError> {
        if starts.len() != max_evaluations_per_pose.len() {
            return Err(SearchError::InvalidConfig(
                "starts and max_evaluations_per_pose lengths must match",
            ));
        }
        Ok(starts
            .iter()
            .zip(max_evaluations_per_pose)
            .map(|(start, &budget)| optimize_pose_local(self, start, config, budget))
            .collect())
    }

    /// Ordered per-start work receipts. A batch that completed only in part
    /// should return per-start receipts, including any indeterminate starts.
    /// An outer error leaves all reservations for the batch unresolved.
    ///
    /// The compatibility adapter calls the existing batch override. It uses
    /// the outcome's count on success and the historical one-call charge for
    /// per-start errors. An evaluator with exact counts should override this
    /// method, using [`optimize_pose_batch_local_counted`] for serial CPU solves.
    fn optimize_batch_counted(
        &self,
        starts: &[Pose],
        config: &LocalOptConfig,
        max_evaluations_per_pose: &[usize],
    ) -> Result<Vec<CountedLocalOptResult>, SearchError> {
        self.optimize_batch(starts, config, max_evaluations_per_pose)
            .map(|results| {
                results
                    .into_iter()
                    .map(CountedLocalOptResult::from_legacy_result)
                    .collect()
            })
    }
}

/// Compute `J_left(phi)^T * g_omega` for the fixed rotational chart
/// `Q(phi) = Exp(phi) * Q0` (`docs/search-and-pose-spec.md` section 3.1).
pub fn left_jacobian_transpose(phi: Vec3, g_omega: Vec3) -> Vec3 {
    left_jacobian_transpose_mul(phi, g_omega)
}

type EvalCacheEntry = (Vec<f64>, PoseEnergy, Vec<Vec3>);

const FIXED_CHART_ZEROS_LEN: usize = 256;
static FIXED_CHART_ZEROS: [f64; FIXED_CHART_ZEROS_LEN] = [0.0; FIXED_CHART_ZEROS_LEN];

struct FixedChartScratch {
    trial_pose: Pose,
    trial_coords: Vec<Vec3>,
    trial_param_grad: Vec<f64>,
    eval_cache: VecDeque<EvalCacheEntry>,
    free_cache: Vec<EvalCacheEntry>,
    has_best: bool,
    best_entry: EvalCacheEntry,
    best_grad: Vec<f64>,
    best_grad_norm: Option<f64>,
}

impl Default for FixedChartScratch {
    fn default() -> Self {
        Self {
            trial_pose: Pose::identity(0),
            trial_coords: Vec::new(),
            trial_param_grad: Vec::new(),
            eval_cache: VecDeque::new(),
            free_cache: Vec::new(),
            has_best: false,
            best_entry: (Vec::new(), PoseEnergy::default(), Vec::new()),
            best_grad: Vec::new(),
            best_grad_norm: None,
        }
    }
}

impl FixedChartScratch {
    fn reset_for_solve(&mut self) {
        while let Some(entry) = self.eval_cache.pop_front() {
            self.free_cache.push(entry);
        }
        self.has_best = false;
        self.best_grad.clear();
        self.best_grad_norm = None;
    }
}

thread_local! {
    static FIXED_CHART_SCRATCH: RefCell<Option<FixedChartScratch>> = const { RefCell::new(None) };
}

struct FixedChartScratchGuard {
    scratch: Option<FixedChartScratch>,
}

impl FixedChartScratchGuard {
    fn acquire() -> Self {
        let scratch = FIXED_CHART_SCRATCH
            .try_with(|cell| cell.try_borrow_mut().ok().and_then(|mut slot| slot.take()))
            .ok()
            .flatten()
            .map(|mut s| {
                s.reset_for_solve();
                s
            })
            .unwrap_or_default();
        Self {
            scratch: Some(scratch),
        }
    }

    fn get(&self) -> &FixedChartScratch {
        self.scratch
            .as_ref()
            .expect("FixedChartScratchGuard active until Drop")
    }

    fn get_mut(&mut self) -> &mut FixedChartScratch {
        self.scratch
            .as_mut()
            .expect("FixedChartScratchGuard active until Drop")
    }
}

impl Drop for FixedChartScratchGuard {
    fn drop(&mut self) {
        if let Some(mut scratch) = self.scratch.take() {
            scratch.reset_for_solve();
            let _ = FIXED_CHART_SCRATCH.try_with(|cell| {
                if let Ok(mut slot) = cell.try_borrow_mut() {
                    if slot.is_none() {
                        *slot = Some(scratch);
                    }
                }
            });
        }
    }
}

fn assign_eval_cache_entry(
    dst: &mut EvalCacheEntry,
    z: &[f64],
    energy: PoseEnergy,
    coords: &[Vec3],
) {
    dst.0.clear();
    dst.0.extend_from_slice(z);
    dst.1 = energy;
    dst.2.clear();
    dst.2.extend_from_slice(coords);
}

struct FixedChartObjective<'a, E: PoseSearchEvaluator + ?Sized> {
    evaluator: &'a E,
    base_pose: Pose,
    rotation_chart_radius: f64,
    cache_limit: usize,
    evaluator_calls: &'a Cell<usize>,
    evaluation_denied: &'a Cell<bool>,
    scratch: RefCell<FixedChartScratchGuard>,
}

impl<'a, E: PoseSearchEvaluator + ?Sized> FixedChartObjective<'a, E> {
    fn new(
        evaluator: &'a E,
        base_pose: Pose,
        rotation_chart_radius: f64,
        cache_limit: usize,
        evaluator_calls: &'a Cell<usize>,
        evaluation_denied: &'a Cell<bool>,
    ) -> Self {
        Self {
            evaluator,
            base_pose,
            rotation_chart_radius,
            cache_limit,
            evaluator_calls,
            evaluation_denied,
            scratch: RefCell::new(FixedChartScratchGuard::acquire()),
        }
    }

    fn write_pose_from_chart(
        &self,
        z: &[f64],
        wrap_torsions: bool,
        out: &mut Pose,
    ) -> Result<(), EvalError> {
        let phi = Vec3::new(z[3], z[4], z[5]);
        let r = phi.norm();
        if !r.is_finite() || r >= self.rotation_chart_radius {
            return Err(EvalError::OutOfDomain("rotation chart radius exceeded"));
        }
        out.translation = self.base_pose.translation + Vec3::new(z[0], z[1], z[2]);
        out.orientation = UnitQuaternion::from_rotation_vector(phi)?
            .mul(self.base_pose.orientation)
            .canonicalize();
        out.torsions.clear();
        for (&theta0, &eta) in self.base_pose.torsions.iter().zip(&z[6..]) {
            let angle = theta0 + eta;
            out.torsions.push(if wrap_torsions {
                wrap_angle_pi(angle)?
            } else {
                angle
            });
        }
        Ok(())
    }

    fn pose_from_chart(&self, z: &[f64], wrap_torsions: bool) -> Result<Pose, EvalError> {
        let mut pose = Pose::identity(0);
        pose.torsions.reserve(self.base_pose.torsions.len());
        self.write_pose_from_chart(z, wrap_torsions, &mut pose)?;
        Ok(pose)
    }
}

impl<E: PoseSearchEvaluator + ?Sized> Objective for FixedChartObjective<'_, E> {
    fn dimension(&self) -> usize {
        6 + self.base_pose.torsions.len()
    }

    fn evaluate(&self, z: &[f64], grad: &mut [f64]) -> Result<f64, EvalError> {
        let dim = self.dimension();
        validate_buffers(z, grad, dim)?;
        let mut guard = self.scratch.borrow_mut();
        let scratch = guard.get_mut();
        self.write_pose_from_chart(z, false, &mut scratch.trial_pose)?;
        let (result, started) = self.evaluator.evaluate_pose_into_counted(
            &scratch.trial_pose,
            &mut scratch.trial_coords,
            &mut scratch.trial_param_grad,
        );
        self.evaluator_calls
            .set(self.evaluator_calls.get() + usize::from(started));
        if !started {
            self.evaluation_denied.set(true);
        }
        let energy = result?;
        if scratch.trial_param_grad.len() != dim {
            return Err(EvalError::Dimension {
                expected: dim,
                actual: scratch.trial_param_grad.len(),
            });
        }
        if !energy.is_finite() || !scratch.trial_coords.iter().all(|c| c.is_finite()) {
            return Err(EvalError::NonFinite("pose evaluation output"));
        }
        grad[0..3].copy_from_slice(&scratch.trial_param_grad[0..3]);
        let g_omega = Vec3::new(
            scratch.trial_param_grad[3],
            scratch.trial_param_grad[4],
            scratch.trial_param_grad[5],
        );
        let g_phi = left_jacobian_transpose(Vec3::new(z[3], z[4], z[5]), g_omega);
        grad[3] = g_phi.x;
        grad[4] = g_phi.y;
        grad[5] = g_phi.z;
        grad[6..].copy_from_slice(&scratch.trial_param_grad[6..]);

        // Only exact energy ties need the projected gradient norm. Preserve
        // the original ordered hypot fold and keep the incumbent on equal norms.
        let mut trial_norm = None;
        let previous = scratch.best_entry.1.search_objective;
        let replace_best = if !scratch.has_best || energy.search_objective < previous {
            true
        } else if energy.search_objective == previous {
            let incumbent_norm = *scratch
                .best_grad_norm
                .get_or_insert_with(|| crate::norm(&scratch.best_grad));
            let norm = crate::norm(grad);
            trial_norm = Some(norm);
            norm < incumbent_norm
        } else {
            false
        };
        if replace_best {
            assign_eval_cache_entry(&mut scratch.best_entry, z, energy, &scratch.trial_coords);
            scratch.best_grad.clear();
            if trial_norm.is_none() {
                scratch.best_grad.extend_from_slice(grad);
            }
            scratch.best_grad_norm = trial_norm;
            scratch.has_best = true;
        }
        if self.cache_limit > 0 {
            let mut entry = if scratch.eval_cache.len() >= self.cache_limit {
                scratch
                    .eval_cache
                    .pop_front()
                    .expect("non-empty eval_cache")
            } else if let Some(recycled) = scratch.free_cache.pop() {
                recycled
            } else {
                (Vec::with_capacity(dim), energy, Vec::new())
            };
            assign_eval_cache_entry(&mut entry, z, energy, &scratch.trial_coords);
            scratch.eval_cache.push_back(entry);
        }
        Ok(energy.search_objective)
    }
}

/// Optimize a single `start_pose` on the fixed local chart around `start_pose`.
pub fn optimize_pose_local<E: PoseSearchEvaluator + ?Sized>(
    evaluator: &E,
    start_pose: &Pose,
    config: &LocalOptConfig,
    max_evaluations: usize,
) -> Result<LocalOptOutcome, SearchError> {
    optimize_pose_local_counted(evaluator, start_pose, config, max_evaluations).result
}

/// Optimize a single fixed-chart start, retaining work even on failure.
pub fn optimize_pose_local_counted<E: PoseSearchEvaluator + ?Sized>(
    evaluator: &E,
    start_pose: &Pose,
    config: &LocalOptConfig,
    max_evaluations: usize,
) -> CountedLocalOptResult {
    let calls = Cell::new(0);
    let evaluation_denied = Cell::new(false);
    let result = solve_fixed_chart(
        evaluator,
        start_pose,
        config,
        max_evaluations,
        &calls,
        &evaluation_denied,
    );
    CountedLocalOptResult {
        evaluation_denied: evaluation_denied.get(),
        ..CountedLocalOptResult::complete(result, LocalOptWork::joint(calls.get()))
    }
}

/// Optimize CPU starts serially and return one work receipt per start.
pub fn optimize_pose_batch_local_counted<E: PoseSearchEvaluator + ?Sized>(
    evaluator: &E,
    starts: &[Pose],
    config: &LocalOptConfig,
    budgets: &[usize],
) -> Result<Vec<CountedLocalOptResult>, SearchError> {
    if starts.len() != budgets.len() {
        return Err(SearchError::InvalidConfig(
            "starts and max_evaluations_per_pose lengths must match",
        ));
    }
    Ok(starts
        .iter()
        .zip(budgets)
        .map(|(start, &budget)| optimize_pose_local_counted(evaluator, start, config, budget))
        .collect())
}

fn solve_fixed_chart<E: PoseSearchEvaluator + ?Sized>(
    evaluator: &E,
    start_pose: &Pose,
    config: &LocalOptConfig,
    max_evaluations: usize,
    evaluator_calls: &Cell<usize>,
    evaluation_denied: &Cell<bool>,
) -> Result<LocalOptOutcome, SearchError> {
    config.validate()?;
    if max_evaluations == 0 {
        return Err(SearchError::InvalidConfig(
            "max_evaluations budget must be positive",
        ));
    }
    start_pose.validate()?;
    if start_pose.torsions.len() != evaluator.active_torsions() {
        return Err(SearchError::EvaluatorMismatch(
            "start_pose torsion count disagrees with evaluator",
        ));
    }
    let dim = start_pose.dof();
    let obj = FixedChartObjective::new(
        evaluator,
        start_pose.clone(),
        config.rotation_chart_radius,
        config.max_line_search_steps + 4,
        evaluator_calls,
        evaluation_denied,
    );
    let zeros_fallback;
    let zeros: &[f64] = if dim <= FIXED_CHART_ZEROS_LEN {
        &FIXED_CHART_ZEROS[..dim]
    } else {
        zeros_fallback = vec![0.0; dim];
        &zeros_fallback
    };
    let opt_res = match config.variant {
        OptimizerVariant::Opt00Bfgs => {
            minimize(&obj, zeros, &config.to_bfgs_options(max_evaluations))?
        }
        OptimizerVariant::Opt01Lbfgs => {
            minimize_lbfgs(&obj, zeros, &config.to_lbfgs_options(max_evaluations))?
        }
        OptimizerVariant::Opt02CautiousLbfgs => {
            minimize_cautious_lbfgs(&obj, zeros, &config.to_cautious_options(max_evaluations))?
        }
        OptimizerVariant::Opt03Adadelta => {
            minimize_adadelta(&obj, zeros, &config.to_adadelta_options(max_evaluations))?
        }
    };

    let final_pose = obj.pose_from_chart(&opt_res.point, true)?;
    let (energy, atom_coords) = {
        let guard = obj.scratch.borrow();
        let scratch = guard.get();
        scratch
            .eval_cache
            .iter()
            .rev()
            .find(|(z, _, _)| *z == opt_res.point)
            .map(|(_, e, coords)| (*e, coords.clone()))
            .or_else(|| {
                scratch
                    .has_best
                    .then_some(&scratch.best_entry)
                    .filter(|(z, _, _)| *z == opt_res.point)
                    .map(|(_, e, coords)| (*e, coords.clone()))
            })
            .ok_or(SearchError::EvaluatorMismatch(
                "accepted local-opt point missing from evaluation cache",
            ))?
    };

    Ok(LocalOptOutcome {
        pose: final_pose,
        energy,
        atom_coords,
        gradient_norm: opt_res.gradient_norm,
        iterations: opt_res.iterations,
        evaluations: obj.evaluator_calls.get(),
        termination: LocalTermination::from(opt_res.termination),
    })
}

#[derive(Clone, Copy, Debug)]
pub(super) enum MoveKind {
    Translation,
    Rotation,
    Torsion,
}

pub(super) fn select_move(
    rng: &mut Pcg64,
    probs: MutationProbabilities,
    active_torsions: usize,
) -> MoveKind {
    let p_t = probs.translation;
    let p_r = probs.rotation;
    let p_tor = if active_torsions > 0 {
        probs.torsion
    } else {
        0.0
    };
    let total = p_t + p_r + p_tor;
    let u = rng.next_f64_unit() * total;
    if u < p_t {
        MoveKind::Translation
    } else if u < p_t + p_r {
        MoveKind::Rotation
    } else {
        MoveKind::Torsion
    }
}

fn perturb_torsion(angle: &mut f64, rng: &mut Pcg64, step: f64) -> Result<(), EvalError> {
    *angle = wrap_angle_pi(*angle + rng.uniform_range(-step, step))?;
    Ok(())
}

pub(super) fn mutate_pose(
    pose: &Pose,
    kind: MoveKind,
    rng: &mut Pcg64,
    config: &SearchConfig,
) -> Result<Pose, EvalError> {
    let mut trial = pose.clone();
    match kind {
        MoveKind::Translation => {
            trial.translation =
                trial.translation + rng.uniform_ball(config.translation_step_angstrom);
        }
        MoveKind::Rotation => {
            let axis = rng.uniform_unit_sphere();
            let angle = rng.uniform_range(-config.rotation_step_rad, config.rotation_step_rad);
            trial.orientation = UnitQuaternion::from_rotation_vector(axis * angle)?
                .mul(trial.orientation)
                .canonicalize();
        }
        MoveKind::Torsion => {
            if !trial.torsions.is_empty() {
                let idx = (rng.next_u64() as usize) % trial.torsions.len();
                perturb_torsion(&mut trial.torsions[idx], rng, config.torsion_step_rad)?;
            }
        }
    }
    Ok(trial)
}

pub(super) fn sample_initial_pose(
    rng: &mut Pcg64,
    box_bounds: &SearchBoxBounds,
    active_torsions: usize,
) -> Result<Pose, EvalError> {
    let min_c = box_bounds.min_corner();
    let max_c = box_bounds.max_corner();
    let translation = Vec3::new(
        rng.uniform_range(min_c.x, max_c.x),
        rng.uniform_range(min_c.y, max_c.y),
        rng.uniform_range(min_c.z, max_c.z),
    );
    let orientation = rng.uniform_rotation()?;
    let torsions = (0..active_torsions)
        .map(|_| rng.uniform_range(-PI, PI))
        .collect();
    Ok(Pose {
        translation,
        orientation,
        torsions,
    })
}

/// Sample a random box translation and orientation while optionally pinning
/// the starting torsion vector (preserving retry-safe initialization for
/// torsion-bank conformers and keeping `fixed_torsions == None` byte-identical
/// to [`sample_initial_pose`]).
pub(super) fn sample_initial_pose_with_torsions(
    rng: &mut Pcg64,
    box_bounds: &SearchBoxBounds,
    active_torsions: usize,
    fixed_torsions: Option<&[f64]>,
) -> Result<Pose, EvalError> {
    let Some(torsions) = fixed_torsions else {
        return sample_initial_pose(rng, box_bounds, active_torsions);
    };
    let min_c = box_bounds.min_corner();
    let max_c = box_bounds.max_corner();
    let translation = Vec3::new(
        rng.uniform_range(min_c.x, max_c.x),
        rng.uniform_range(min_c.y, max_c.y),
        rng.uniform_range(min_c.z, max_c.z),
    );
    let orientation = rng.uniform_rotation()?;
    Ok(Pose {
        translation,
        orientation,
        torsions: torsions.to_vec(),
    })
}

fn propose_move(
    cfg: &SearchConfig,
    pose: &Pose,
    chain_id: usize,
    proposal_idx: usize,
    torsions: usize,
    control: Option<&mut proposal::Controller>,
) -> Result<Pose, EvalError> {
    let mut sel_rng = derive_stream_rng(
        cfg.seed,
        cfg.ligand_identity_hash,
        chain_id,
        RngPhase::MoveSelection,
        proposal_idx,
        0,
    );
    let move_kind = select_move(&mut sel_rng, cfg.mutation_probs, torsions);
    let mut val_rng = derive_stream_rng(
        cfg.seed,
        cfg.ligand_identity_hash,
        chain_id,
        RngPhase::MoveValue,
        proposal_idx,
        0,
    );
    if let (MoveKind::Torsion, Some(ctrl)) = (move_kind, control) {
        return ctrl.torsion(pose, &mut val_rng, cfg);
    }
    mutate_pose(pose, move_kind, &mut val_rng, cfg)
}

pub(super) fn extract_heavy_coords(
    atom_coords: &[Vec3],
    heavy_indices: &[usize],
) -> Result<Vec<Vec3>, SearchError> {
    let mut heavy = Vec::with_capacity(heavy_indices.len());
    for &idx in heavy_indices {
        let coord = *atom_coords.get(idx).ok_or(SearchError::EvaluatorMismatch(
            "heavy atom index out of bounds",
        ))?;
        if !coord.is_finite() {
            return Err(SearchError::Evaluation(EvalError::NonFinite(
                "heavy atom coordinate",
            )));
        }
        heavy.push(coord);
    }
    Ok(heavy)
}

struct WalkerState {
    pose: Pose,
    energy: PoseEnergy,
    feasible: bool,
    id: usize,
}

struct ChainState {
    initialized: bool,
    walker: WalkerState,
    remaining_quota: usize,
    unresolved_evaluations: usize,
}

struct TaskSearchState<'a> {
    config: &'a SearchConfig,
    chains: Vec<ChainState>,
    accounting: SearchAccounting,
    archive_pool: Vec<CandidatePose>,
    best_search_pose: Option<CandidatePose>,
    next_candidate_id: u64,
    budget_exhausted: bool,
    cancelled: bool,
    work: LocalOptWork,
    indeterminate_evaluations: bool,
}

/// Run deterministic Metropolis Monte Carlo docking search.
pub fn run_mc_search<E: PoseSearchEvaluator + ?Sized>(
    evaluator: &E,
    config: &SearchConfig,
) -> Result<McSearchResult, SearchError> {
    run_mc_search_with_cancel(evaluator, config, None)
}

/// Run deterministic Metropolis Monte Carlo docking search with optional
/// cooperative cancellation checked at safe batch boundaries.
pub fn run_mc_search_with_cancel<E: PoseSearchEvaluator + ?Sized>(
    evaluator: &E,
    config: &SearchConfig,
    cancel: Option<&AtomicBool>,
) -> Result<McSearchResult, SearchError> {
    let mut results = run_mc_search_batch(evaluator, std::slice::from_ref(config), cancel)?;
    Ok(results.pop().expect("single config produces single result"))
}

/// Legacy batch failure carrying each task's reported joint evaluation count.
/// Use [`CountedBatchSearchError`] to retain unresolved reservations and other
/// evaluation categories. Legacy evaluators can report nominal failure work.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BatchSearchError {
    pub error: SearchError,
    pub task_evaluations: Vec<usize>,
}

/// A task's search result and accumulated local evaluation work.
#[derive(Debug, Clone, PartialEq)]
pub struct CountedMcSearchResult {
    pub result: McSearchResult,
    pub work: LocalOptWork,
}

/// Failure of a counted batch. Each vector is ordered by input task.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CountedBatchSearchError {
    pub error: SearchError,
    /// Known work, including work returned alongside a failed completion.
    pub task_work: Vec<LocalOptWork>,
    /// Unused portions of reservations whose completion could not be verified.
    pub task_unresolved_evaluations: Vec<usize>,
    /// An indeterminate receipt can spend its entire reservation without
    /// establishing completion.
    pub task_indeterminate_evaluations: Vec<bool>,
}

impl CountedBatchSearchError {
    fn before_dispatch(error: SearchError, task_count: usize) -> Self {
        Self {
            error,
            task_work: vec![LocalOptWork::default(); task_count],
            task_unresolved_evaluations: vec![0; task_count],
            task_indeterminate_evaluations: vec![false; task_count],
        }
    }
}

impl From<CountedBatchSearchError> for BatchSearchError {
    fn from(failure: CountedBatchSearchError) -> Self {
        Self {
            error: failure.error,
            task_evaluations: failure
                .task_work
                .into_iter()
                .map(|work| work.joint_evaluations)
                .collect(),
        }
    }
}

/// Run multiple independent MC search tasks (for example multiple seeds or
/// homogeneous screening tasks against one shared evaluator/receptor grid) in
/// lock-step batched local-optimization launches while guaranteeing bit-identical
/// outcomes per task compared to separate `run_mc_search_with_cancel` runs.
pub fn run_mc_search_batch<E: PoseSearchEvaluator + ?Sized>(
    evaluator: &E,
    configs: &[SearchConfig],
    cancel: Option<&AtomicBool>,
) -> Result<Vec<McSearchResult>, SearchError> {
    run_mc_search_batch_with_evals(evaluator, configs, cancel).map_err(|b| b.error)
}

/// Variant of [`run_mc_search_batch`] that carries reported joint work when
/// a stage fails. Use [`run_mc_search_batch_counted`] to distinguish known work
/// from unresolved reservations.
pub fn run_mc_search_batch_with_evals<E: PoseSearchEvaluator + ?Sized>(
    evaluator: &E,
    configs: &[SearchConfig],
    cancel: Option<&AtomicBool>,
) -> Result<Vec<McSearchResult>, BatchSearchError> {
    run_mc_search_batch_counted(evaluator, configs, cancel)
        .map(|results| results.into_iter().map(|counted| counted.result).collect())
        .map_err(BatchSearchError::from)
}

/// Run batched MC and retain per-task work on both completed and failed searches.
/// Counts are exact for evaluators that supply exact per-start receipts. See
/// [`PoseSearchEvaluator::optimize_batch_counted`] for legacy batch behavior.
pub fn run_mc_search_batch_counted<E: PoseSearchEvaluator + ?Sized>(
    evaluator: &E,
    configs: &[SearchConfig],
    cancel: Option<&AtomicBool>,
) -> Result<Vec<CountedMcSearchResult>, CountedBatchSearchError> {
    if let Some(first) = configs.first() {
        if configs.iter().any(|cfg| cfg.local_opt != first.local_opt) {
            return Err(CountedBatchSearchError::before_dispatch(
                SearchError::InvalidConfig(
                    "run_mc_search_batch requires matching local_opt configuration across tasks",
                ),
                configs.len(),
            ));
        }
    }
    let layouts = vec![
        McTaskLayout {
            active_torsions: evaluator.active_torsions(),
            heavy_atom_indices: evaluator.heavy_atom_indices(),
        };
        configs.len()
    ];
    run_mc_search_mixed_batch_counted(
        configs,
        &layouts,
        cancel,
        None,
        None,
        |_, starts, budgets| {
            evaluator.optimize_batch_counted(starts, &configs[0].local_opt, budgets)
        },
    )
}

/// Geometry used by the MC controller for an individual ligand.
#[derive(Clone, Copy)]
pub struct McTaskLayout<'a> {
    pub active_torsions: usize,
    pub heavy_atom_indices: &'a [usize],
}

/// Run independent MC controllers in lockstep. Each local solve receives
/// (task index, chain index), its world-space start and its remaining budget.
/// Results must be returned in the same order. Scientific state and geometry
/// are local to each task, including tasks omitted from a later stage.
pub fn run_mc_search_mixed_batch(
    configs: &[SearchConfig],
    layouts: &[McTaskLayout<'_>],
    cancel: Option<&AtomicBool>,
    mut optimize: impl FnMut(
        &[(usize, usize)],
        &[Pose],
        &[usize],
    ) -> Result<Vec<Result<LocalOptOutcome, SearchError>>, SearchError>,
) -> Result<Vec<McSearchResult>, BatchSearchError> {
    run_mc_search_mixed_batch_counted(
        configs,
        layouts,
        cancel,
        None,
        None,
        |owners, starts, budgets| {
            optimize(owners, starts, budgets).map(|results| {
                results
                    .into_iter()
                    .map(CountedLocalOptResult::from_legacy_result)
                    .collect()
            })
        },
    )
    .map(|results| results.into_iter().map(|counted| counted.result).collect())
    .map_err(BatchSearchError::from)
}

fn run_mc_search_mixed_batch_counted(
    configs: &[SearchConfig],
    layouts: &[McTaskLayout<'_>],
    cancel: Option<&AtomicBool>,
    replica: Option<&mut replica::ReplicaController<'_>>,
    restart: Option<&mut restart::RestartController<'_>>,
    optimize: impl FnMut(
        &[(usize, usize)],
        &[Pose],
        &[usize],
    ) -> Result<Vec<CountedLocalOptResult>, SearchError>,
) -> Result<Vec<CountedMcSearchResult>, CountedBatchSearchError> {
    run_mc_search_controlled(configs, layouts, cancel, replica, restart, None, optimize)
}

fn run_mc_search_controlled(
    configs: &[SearchConfig],
    layouts: &[McTaskLayout<'_>],
    cancel: Option<&AtomicBool>,
    mut replica: Option<&mut replica::ReplicaController<'_>>,
    mut restart: Option<&mut restart::RestartController<'_>>,
    mut control: Option<&mut proposal::Controller>,
    mut optimize: impl FnMut(
        &[(usize, usize)],
        &[Pose],
        &[usize],
    ) -> Result<Vec<CountedLocalOptResult>, SearchError>,
) -> Result<Vec<CountedMcSearchResult>, CountedBatchSearchError> {
    let invalid = |error| CountedBatchSearchError::before_dispatch(error, configs.len());
    if configs.is_empty() || configs.len() != layouts.len() {
        return Err(invalid(SearchError::InvalidConfig(
            "MC requires one ligand layout per task and at least one task",
        )));
    }
    for (cfg, layout) in configs.iter().zip(layouts) {
        cfg.validate().map_err(invalid)?;
        cfg.validate_initial_poses(cfg.num_chains, layout.active_torsions)
            .map_err(invalid)?;
        if layout.heavy_atom_indices.is_empty() {
            return Err(invalid(SearchError::EvaluatorMismatch(
                "evaluator must expose at least one heavy atom",
            )));
        }
    }

    let mut tasks: Vec<TaskSearchState<'_>> = configs
        .iter()
        .zip(layouts)
        .map(|(config, layout)| {
            let chains = (0..config.num_chains)
                .map(|c| {
                    let quota = match config.max_total_evaluations {
                        Some(total) => {
                            total / config.num_chains + usize::from(c < total % config.num_chains)
                        }
                        None => usize::MAX,
                    };
                    ChainState {
                        initialized: false,
                        walker: WalkerState {
                            pose: Pose::identity(layout.active_torsions),
                            energy: PoseEnergy::default(),
                            feasible: false,
                            id: c,
                        },
                        remaining_quota: quota,
                        unresolved_evaluations: 0,
                    }
                })
                .collect();
            TaskSearchState {
                config,
                chains,
                accounting: SearchAccounting {
                    chains_requested: config.num_chains,
                    ..SearchAccounting::default()
                },
                archive_pool: Vec::new(),
                best_search_pose: None,
                next_candidate_id: 1,
                budget_exhausted: false,
                cancelled: false,
                work: LocalOptWork::default(),
                indeterminate_evaluations: false,
            }
        })
        .collect();

    let is_cancelled = || cancel.is_some_and(|flag| flag.load(Ordering::Relaxed));

    let experimental = replica.is_some() || restart.is_some();
    let mut dispatch =
        |tasks: &mut [TaskSearchState<'_>],
         owners: &[(usize, usize)],
         starts: &[Pose],
         budgets: &[usize]| {
            for (&(task_idx, chain_id), &budget) in owners.iter().zip(budgets) {
                let chain = &mut tasks[task_idx].chains[chain_id];
                chain.remaining_quota -= budget;
                chain.unresolved_evaluations = budget;
            }
            let outcomes = optimize(owners, starts, budgets)?;
            let cancelled = is_cancelled();
            let mut error = None;
            // Settle every reported start before processing candidates or returning
            // a batch error. A missing receipt leaves its full reservation in place.
            for ((&(task_idx, chain_id), &budget), outcome) in
                owners.iter().zip(budgets).zip(&outcomes)
            {
                let task = &mut tasks[task_idx];
                // A guard may interrupt a solve even in the final batch.
                // Otherwise cancellation takes effect before the next dispatch.
                task.cancelled |= (cancelled || experimental) && outcome.evaluation_denied;
                let chain = &mut task.chains[chain_id];
                let work = outcome.work;
                task.indeterminate_evaluations |= outcome.is_indeterminate();
                task.work.joint_evaluations = task
                    .work
                    .joint_evaluations
                    .saturating_add(work.joint_evaluations);
                task.work.energy_only_evaluations = task
                    .work
                    .energy_only_evaluations
                    .saturating_add(work.energy_only_evaluations);
                task.work.other_evaluations = task
                    .work
                    .other_evaluations
                    .saturating_add(work.other_evaluations);
                match work.checked_total() {
                    Some(spent) if spent <= budget && !outcome.is_indeterminate() => {
                        chain.unresolved_evaluations = 0;
                        chain.remaining_quota += budget - spent;
                    }
                    Some(spent) if spent <= budget => {
                        chain.unresolved_evaluations = budget - spent;
                        error.get_or_insert_with(|| {
                            outcome.result.as_ref().err().cloned().unwrap_or(
                                SearchError::EvaluatorMismatch("indeterminate local solve"),
                            )
                        });
                    }
                    _ => {
                        chain.unresolved_evaluations = 0;
                        error.get_or_insert(SearchError::EvaluatorMismatch(
                            "local solve exceeded its evaluation reservation",
                        ));
                    }
                }
            }
            if outcomes.len() != owners.len() {
                if experimental {
                    tasks[0].indeterminate_evaluations = true;
                }
                error.get_or_insert(SearchError::EvaluatorMismatch(
                    "optimize_batch returned mismatched result count",
                ));
            }
            error.map_or(Ok(outcomes), Err)
        };

    let mut run_stages =
        |tasks: &mut [TaskSearchState<'_>]| -> Result<Vec<McSearchResult>, SearchError> {
            // Stage 1: Bounded random chain initialization with batched local minimization.
            let max_init_retries = configs
                .iter()
                .map(|c| c.max_init_retries_per_chain)
                .max()
                .unwrap_or(0);
            for retry in 0..=max_init_retries {
                if is_cancelled() || (experimental && tasks[0].cancelled) {
                    for task in tasks.iter_mut() {
                        if retry <= task.config.max_init_retries_per_chain
                            && task
                                .chains
                                .iter()
                                .any(|c| !c.initialized && c.remaining_quota > 0)
                        {
                            task.cancelled = true;
                        }
                    }
                    break;
                }
                let mut batch_owners: Vec<(usize, usize)> = Vec::new();
                let mut batch_starts: Vec<Pose> = Vec::new();
                let mut batch_budgets: Vec<usize> = Vec::new();
                for (task_idx, task) in tasks.iter_mut().enumerate() {
                    if retry > task.config.max_init_retries_per_chain {
                        continue;
                    }
                    let mut task_attempts = 0usize;
                    for (chain_id, chain) in task.chains.iter().enumerate() {
                        if !chain.initialized && chain.remaining_quota > 0 {
                            let mut rng = derive_stream_rng(
                                task.config.seed,
                                task.config.ligand_identity_hash,
                                chain_id,
                                RngPhase::Initialization,
                                0,
                                retry,
                            );
                            let start = match &task.config.initial_poses {
                                Some(poses) => poses[chain_id].clone(),
                                None => sample_initial_pose_with_torsions(
                                    &mut rng,
                                    &task.config.search_box,
                                    layouts[task_idx].active_torsions,
                                    task.config
                                        .initial_torsions
                                        .as_ref()
                                        .map(|bank| bank[chain_id].as_slice()),
                                )?,
                            };
                            batch_owners.push((task_idx, chain_id));
                            batch_starts.push(start);
                            batch_budgets.push(
                                task.config
                                    .local_opt
                                    .max_evaluations
                                    .min(chain.remaining_quota),
                            );
                            task_attempts += 1;
                        }
                    }
                    task.accounting.init_attempts += task_attempts;
                }
                if batch_owners.is_empty() {
                    break;
                }
                let outcomes = dispatch(tasks, &batch_owners, &batch_starts, &batch_budgets)?;

                for ((task_idx, chain_id), outcome_res) in batch_owners.into_iter().zip(outcomes) {
                    let task = &mut tasks[task_idx];
                    let chain = &mut task.chains[chain_id];
                    if let Some(controller) = control.as_deref_mut() {
                        controller.observe_solve(
                            chain_id,
                            outcome_res.result.as_ref().ok().map(|o| o.termination),
                        );
                    }
                    let Ok(outcome) = outcome_res.result else {
                        continue;
                    };
                    task.accounting.total_local_iterations += outcome.iterations;
                    if experimental
                        && (outcome_res.evaluation_denied
                            || !replica::valid_pose(&outcome, layouts[task_idx].active_torsions))
                    {
                        continue;
                    }
                    let Ok(candidate) = CandidatePose::from_local(
                        outcome,
                        layouts[task_idx].heavy_atom_indices,
                        &task.config.search_box,
                        task.next_candidate_id,
                        chain_id,
                        0,
                    ) else {
                        continue;
                    };
                    task.accounting.proposals_truncated_local +=
                        usize::from(candidate.local_truncated);
                    let feasible = candidate.feasible;
                    let next_pose = candidate.pose.clone();
                    let next_energy = candidate.energy;
                    task.next_candidate_id += 1;
                    if let Some(controller) = restart.as_deref_mut() {
                        controller.observe(&candidate)?;
                    }
                    let retain = match replica.as_deref_mut() {
                        Some(controller) => controller.retain(task.config, &candidate)?,
                        None => true,
                    };
                    if retain {
                        update_best_pose(&mut task.best_search_pose, &candidate);
                        if feasible {
                            task.archive_pool.push(candidate);
                        }
                    }
                    if !feasible {
                        task.accounting.proposals_infeasible += 1;
                    }
                    chain.initialized = true;
                    chain.walker.pose = next_pose;
                    chain.walker.energy = next_energy;
                    chain.walker.feasible = feasible;
                    task.accounting.chains_initialized += 1;
                }
            }

            for task in tasks.iter_mut() {
                task.cancelled |= experimental && is_cancelled();
                task.accounting.chains_failed_initialization = task
                    .config
                    .num_chains
                    .saturating_sub(task.accounting.chains_initialized);
            }

            // Stage 2: Batched Metropolis Monte Carlo proposals across all initialized tasks.
            let max_proposals = configs
                .iter()
                .map(|c| c.proposals_per_chain)
                .max()
                .unwrap_or(0);
            for proposal_idx in 1..=max_proposals {
                if is_cancelled() || (experimental && tasks[0].cancelled) {
                    for task in tasks.iter_mut() {
                        if !task.budget_exhausted
                            && !task.cancelled
                            && proposal_idx <= task.config.proposals_per_chain
                            && task
                                .chains
                                .iter()
                                .any(|c| c.initialized && c.remaining_quota > 0)
                        {
                            task.cancelled = true;
                        }
                    }
                    break;
                }
                if let Some(controller) = restart.as_deref_mut() {
                    controller.maybe_restart(&mut tasks[0], proposal_idx);
                }
                let mut batch_owners: Vec<(usize, usize)> = Vec::new();
                let mut batch_starts: Vec<Pose> = Vec::new();
                let mut batch_budgets: Vec<usize> = Vec::new();
                for (task_idx, task) in tasks.iter_mut().enumerate() {
                    if task.accounting.chains_initialized == 0
                        || task.budget_exhausted
                        || proposal_idx > task.config.proposals_per_chain
                    {
                        continue;
                    }
                    let mut task_attempted = 0usize;
                    for (chain_id, chain) in task.chains.iter().enumerate() {
                        if chain.initialized && chain.remaining_quota > 0 {
                            let torsions = layouts[task_idx].active_torsions;
                            let fresh = match restart.as_deref_mut() {
                                Some(ctrl) => {
                                    ctrl.fresh_start(task.config, chain_id, proposal_idx, torsions)?
                                }
                                None => None,
                            };
                            let budget = task
                                .config
                                .local_opt
                                .max_evaluations
                                .min(chain.remaining_quota);
                            let (budget, rigid) = match control.as_deref_mut() {
                                Some(c) => c.prepare(task.config, chain_id, chain, budget),
                                None => (budget, false),
                            };
                            let trial = match fresh {
                                Some(start) => start,
                                None => propose_move(
                                    task.config,
                                    &chain.walker.pose,
                                    chain_id,
                                    proposal_idx,
                                    if rigid { 0 } else { torsions },
                                    control.as_deref_mut(),
                                )?,
                            };
                            batch_owners.push((task_idx, chain_id));
                            batch_starts.push(trial);
                            batch_budgets.push(budget);
                            task_attempted += 1;
                        }
                    }
                    if task_attempted == 0 {
                        task.budget_exhausted = true;
                    } else {
                        task.accounting.proposals_attempted += task_attempted;
                    }
                }
                if batch_owners.is_empty() {
                    break;
                }
                let outcomes = dispatch(tasks, &batch_owners, &batch_starts, &batch_budgets)?;

                if let Some(controller) = replica.as_deref_mut() {
                    controller.begin_round();
                }
                let mut touched_tasks = vec![false; tasks.len()];
                for ((task_idx, chain_id), outcome_res) in batch_owners.into_iter().zip(outcomes) {
                    touched_tasks[task_idx] = true;
                    let task = &mut tasks[task_idx];
                    let chain = &mut task.chains[chain_id];
                    if let Some(controller) = control.as_deref_mut() {
                        controller.observe_solve(
                            chain_id,
                            outcome_res.result.as_ref().ok().map(|o| o.termination),
                        );
                    }
                    if let Some(controller) = replica.as_deref_mut() {
                        controller.attempted(chain_id);
                    }
                    match outcome_res.result {
                        Ok(outcome) => {
                            task.accounting.total_local_iterations += outcome.iterations;
                            if experimental
                                && (outcome_res.evaluation_denied
                                    || !replica::valid_pose(
                                        &outcome,
                                        layouts[task_idx].active_torsions,
                                    ))
                            {
                                task.accounting.proposals_rejected_local_failure += 1;
                                continue;
                            }

                            let Ok(candidate) = CandidatePose::from_local(
                                outcome,
                                layouts[task_idx].heavy_atom_indices,
                                &task.config.search_box,
                                task.next_candidate_id,
                                chain_id,
                                proposal_idx,
                            ) else {
                                task.accounting.proposals_rejected_local_failure += 1;
                                continue;
                            };
                            task.accounting.proposals_truncated_local +=
                                usize::from(candidate.local_truncated);
                            let feasible = candidate.feasible;
                            let next_pose = candidate.pose.clone();
                            let next_energy = candidate.energy;
                            task.next_candidate_id += 1;
                            let fresh_acceptance = if let Some(controller) = restart.as_deref_mut()
                            {
                                controller.observe(&candidate)?;
                                controller
                                    .is_fresh(chain_id, proposal_idx)
                                    .then(|| controller.accept_fresh(&candidate))
                            } else {
                                None
                            };
                            let retain = match replica.as_deref_mut() {
                                Some(controller) => controller.retain(task.config, &candidate)?,
                                None => true,
                            };
                            if retain {
                                update_best_pose(&mut task.best_search_pose, &candidate);
                                if feasible {
                                    task.archive_pool.push(candidate);
                                }
                            }
                            if !feasible {
                                task.accounting.proposals_infeasible += 1;
                            }

                            let delta_e =
                                next_energy.search_objective - chain.walker.energy.search_objective;
                            let accepted = if let Some(accepted) = fresh_acceptance {
                                accepted
                            } else if let Some(controller) = replica.as_deref_mut() {
                                controller.accept_proposal(
                                    task.config,
                                    chain_id,
                                    proposal_idx,
                                    delta_e,
                                )
                            } else {
                                MetropolisMath::LogUniform.accepts(
                                    delta_e,
                                    task.config.temperature_energy,
                                    || {
                                        let mut acc_rng = derive_stream_rng(
                                            task.config.seed,
                                            task.config.ligand_identity_hash,
                                            chain_id,
                                            RngPhase::Acceptance,
                                            proposal_idx,
                                            0,
                                        );
                                        acc_rng.next_f64_open01()
                                    },
                                )
                            };
                            if accepted {
                                chain.walker.pose = next_pose;
                                chain.walker.energy = next_energy;
                                chain.walker.feasible = feasible;
                                task.accounting.proposals_accepted_mc +=
                                    usize::from(fresh_acceptance.is_none());
                            } else if fresh_acceptance.is_none() {
                                task.accounting.proposals_rejected_mc += 1;
                            }
                        }
                        Err(_) => {
                            task.accounting.proposals_rejected_local_failure += 1;
                        }
                    }
                }

                for (task_idx, touched) in touched_tasks.into_iter().enumerate() {
                    if !touched {
                        continue;
                    }
                    let task = &mut tasks[task_idx];
                    if let Some(controller) = replica.as_deref_mut() {
                        task.cancelled |= is_cancelled();
                        controller.exchange_with_cancel(task, proposal_idx, cancel);
                    }
                    if task.archive_pool.len() > task.config.archive_capacity.saturating_mul(4) {
                        let prune_cfg = ClusteringConfig {
                            rmsd_cutoff: task.config.archive_rmsd_cutoff,
                            max_modes: task.config.archive_capacity,
                            energy_window: task.config.energy_window,
                            metric: task.config.rmsd_metric.clone(),
                        };
                        task.archive_pool = cluster_top_k(&task.archive_pool, &prune_cfg)?;
                    }
                }
            }

            let mut results = Vec::with_capacity(tasks.len());
            for task in tasks.iter_mut() {
                if let Some(controller) = replica.as_deref_mut() {
                    controller.promote(task, cancel)?;
                }
                task.accounting.cancelled = task.cancelled;
                task.accounting.total_joint_evaluations = task.work.joint_evaluations;
                task.accounting.total_energy_only_evaluations = task.work.energy_only_evaluations;
                if task.accounting.chains_initialized == 0 {
                    results.push(McSearchResult {
                        candidates: Vec::new(),
                        candidate_supports: Vec::new(),
                        best_search_pose: None,
                        stop_reason: if task.cancelled {
                            SearchStopReason::Cancelled
                        } else {
                            SearchStopReason::AllChainsFailedInitialization
                        },
                        accounting: task.accounting.clone(),
                    });
                    continue;
                }
                if !task.budget_exhausted
                    && task.config.max_total_evaluations.is_some()
                    && task
                        .chains
                        .iter()
                        .all(|c| !c.initialized || c.remaining_quota == 0)
                {
                    task.budget_exhausted = true;
                }
                let final_cfg = task.config.final_clustering();
                let (candidates, candidate_supports): (Vec<_>, Vec<_>) =
                    cluster_top_k_with_support(
                        &task.archive_pool,
                        &final_cfg,
                        DEFAULT_RMSD_CUTOFF_ANGSTROM,
                    )?
                    .into_iter()
                    .unzip();

                let stop_reason = if task.cancelled {
                    SearchStopReason::Cancelled
                } else if candidates.is_empty() {
                    SearchStopReason::NoFeasiblePoses
                } else if task.budget_exhausted {
                    SearchStopReason::EvaluationBudgetExhausted
                } else {
                    SearchStopReason::Completed
                };

                results.push(McSearchResult {
                    candidates,
                    candidate_supports,
                    best_search_pose: task.best_search_pose.take(),
                    stop_reason,
                    accounting: task.accounting.clone(),
                });
            }

            Ok(results)
        };

    let results = run_stages(&mut tasks).map_err(|error| CountedBatchSearchError {
        error,
        task_work: tasks.iter().map(|task| task.work).collect(),
        task_indeterminate_evaluations: tasks
            .iter()
            .map(|task| task.indeterminate_evaluations)
            .collect(),
        task_unresolved_evaluations: tasks
            .iter()
            .map(|t| {
                t.chains.iter().fold(0usize, |total, chain| {
                    total.saturating_add(chain.unresolved_evaluations)
                })
            })
            .collect(),
    })?;
    Ok(results
        .into_iter()
        .zip(tasks)
        .map(|(result, task)| CountedMcSearchResult {
            result,
            work: task.work,
        })
        .collect())
}

pub(super) fn update_best_pose(best: &mut Option<CandidatePose>, candidate: &CandidatePose) {
    let replace = match best {
        None => true,
        Some(prev) => {
            let cmp = (candidate.energy.search_objective + 0.0)
                .total_cmp(&(prev.energy.search_objective + 0.0));
            cmp.is_lt() || (cmp.is_eq() && candidate.tie_break_key() < prev.tie_break_key())
        }
    };
    if replace {
        *best = Some(candidate.clone());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fd_core::{MolecularKinematics, TorsionJoint};
    use fd_scoring::{MolecularSystem, SearchBox, VinaPairScorer, XsSiteTemplate};
    use std::cell::Cell;

    #[test]
    fn overflowing_box_corners_never_admit_infinite_coordinates() {
        for sign in [1.0, -1.0] {
            let center = Vec3::new(sign * 1.5e308, 0.0, 0.0);
            let bounds = SearchBoxBounds::new(center, Vec3::new(1.5e308, 2.0, 2.0)).unwrap();
            assert_eq!(bounds.max_violation(&[center]), 0.0);
            let outside = Vec3::new(center.x, 4.0, 0.0);
            assert_eq!(bounds.max_violation(&[outside]), 3.0);
            for x in [sign * f64::INFINITY, f64::NAN] {
                assert_eq!(
                    bounds.max_violation(&[outside, Vec3::new(x, 0.0, 0.0)]),
                    f64::INFINITY
                );
            }
        }
    }

    struct MolecularTestEvaluator {
        system: MolecularSystem,
        heavy_indices: Vec<usize>,
        eval_calls: Cell<usize>,
    }

    impl MolecularTestEvaluator {
        fn new(system: MolecularSystem) -> Self {
            let heavy_indices: Vec<usize> =
                system.ligand_sites.iter().map(|s| s.atom_index).collect();
            Self {
                system,
                heavy_indices,
                eval_calls: Cell::new(0),
            }
        }
    }

    impl PoseSearchEvaluator for MolecularTestEvaluator {
        fn active_torsions(&self) -> usize {
            self.system.kinematics.joints().len()
        }
        fn heavy_atom_indices(&self) -> &[usize] {
            &self.heavy_indices
        }
        fn evaluate_pose(&self, pose: &Pose) -> Result<PoseEvaluation, EvalError> {
            self.eval_calls.set(self.eval_calls.get() + 1);
            let eval = self.system.evaluate_direct(pose)?;
            Ok(PoseEvaluation {
                energy: PoseEnergy {
                    intermolecular: eval.breakdown.intermolecular,
                    intramolecular: eval.breakdown.intramolecular,
                    box_penalty: eval.breakdown.box_penalty,
                    constraint_penalty: eval.breakdown.constraint_penalty,
                    search_objective: eval.breakdown.search_objective,
                },
                atom_coords: eval.atom_coords,
                param_gradient: eval.param_gradient,
            })
        }
    }

    fn test_system() -> MolecularSystem {
        let carbon = |i| XsSiteTemplate::from_type_id(i, 0).unwrap();
        let donor = |i| XsSiteTemplate::from_type_id(i, 3).unwrap();
        let acceptor = |i| XsSiteTemplate::from_type_id(i, 8).unwrap();
        MolecularSystem {
            receptor_sites: vec![
                (Vec3::new(0.0, 0.0, 3.5), acceptor(0)),
                (Vec3::new(4.0, 0.0, 3.5), carbon(1)),
                (Vec3::new(-4.0, 0.0, 3.5), carbon(2)),
            ],
            ligand_sites: vec![donor(0), carbon(1), carbon(2), carbon(3)],
            intra_pairs: vec![(0, 3)],
            kinematics: MolecularKinematics::new(
                vec![
                    Vec3::new(0.0, 0.0, 0.0),
                    Vec3::new(1.5, 0.0, 0.0),
                    Vec3::new(2.2, 1.2, 0.0),
                    Vec3::new(3.6, 1.2, 0.0),
                ],
                Vec3::new(0.75, 0.0, 0.0),
                vec![TorsionJoint {
                    parent_atom: 1,
                    child_atom: 2,
                    moving_atoms: vec![2, 3],
                }],
            )
            .unwrap(),
            scorer: VinaPairScorer::default(),
            search_box: SearchBox::new(Vec3::new(0.0, 0.0, 0.0), Vec3::new(12.0, 12.0, 12.0))
                .unwrap(),
        }
    }

    #[test]
    fn fixed_chart_jacobian_matches_finite_differences_at_nonzero_rotation() {
        let eval = MolecularTestEvaluator::new(test_system());
        let base_pose = Pose {
            translation: Vec3::new(0.3, -0.4, 0.2),
            orientation: UnitQuaternion::from_rotation_vector(Vec3::new(0.4, -0.3, 0.5)).unwrap(),
            torsions: vec![0.6],
        };
        let calls = Cell::new(0);
        let denied = Cell::new(false);
        let obj = FixedChartObjective::new(&eval, base_pose, PI - 1e-3, 8, &calls, &denied);
        // Non-zero chart point phi = (0.7, -0.5, 0.4) tests J_left(phi)^T != I.
        let z = [0.2, -0.1, 0.15, 0.7, -0.5, 0.4, -0.25];
        let mut grad = vec![0.0; 7];
        obj.evaluate(&z, &mut grad).unwrap();

        let h = 1e-6;
        let mut tmp_grad = vec![0.0; 7];
        for i in 0..7 {
            let mut zp = z;
            let mut zm = z;
            zp[i] += h;
            zm[i] -= h;
            let ep = obj.evaluate(&zp, &mut tmp_grad).unwrap();
            let em = obj.evaluate(&zm, &mut tmp_grad).unwrap();
            let num = (ep - em) / (2.0 * h);
            assert!(
                (num - grad[i]).abs() < 1e-6,
                "dim {i}: numeric={num} analytic={}",
                grad[i]
            );
        }
    }

    #[test]
    fn fixed_chart_best_matches_eager_norm_through_ties_and_scratch_reuse() {
        struct Trials<'a>(&'a [(f64, f64)], usize);
        impl PoseSearchEvaluator for Trials<'_> {
            fn active_torsions(&self) -> usize {
                self.1
            }
            fn heavy_atom_indices(&self) -> &[usize] {
                &[0]
            }
            fn evaluate_pose(&self, pose: &Pose) -> Result<PoseEvaluation, EvalError> {
                let (energy, slope) = self.0[pose.translation.x as usize];
                let mut gradient = vec![0.0; pose.dof()];
                // Overflowing norms still compare with the same FP64 semantics.
                // The last term exercises truncation of a reused longer buffer.
                gradient[0] = slope;
                gradient[pose.dof() - 1] = slope;
                Ok(PoseEvaluation {
                    energy: PoseEnergy {
                        search_objective: energy,
                        ..PoseEnergy::default()
                    },
                    atom_coords: vec![pose.translation],
                    param_gradient: gradient,
                })
            }
        }
        let trials = [
            (1.0, 0.0),
            (-0.0, 2.0),
            (0.0, -2.0),
            (0.0, 1.0),
            (0.0, 2.0),
            (1.0, 0.0),
            (-1.0, f64::MAX),
            (-1.0, -f64::MAX),
            (-1.0, f64::MIN_POSITIVE),
            (-1.0, -0.0),
        ];
        for torsions in [9, 0, 3] {
            let eval = Trials(&trials, torsions);
            let calls = Cell::new(0);
            let denied = Cell::new(false);
            let obj =
                FixedChartObjective::new(&eval, Pose::identity(torsions), 1.0, 1, &calls, &denied);
            let mut grad = vec![0.0; obj.dimension()];
            let mut z = grad.clone();
            let mut best: Option<(f64, f64, usize)> = None;
            for i in 0..trials.len() {
                z[0] = i as f64;
                let energy = obj.evaluate(&z, &mut grad).unwrap();
                let norm = grad.iter().fold(0.0_f64, |n, x| n.hypot(*x));
                if best.is_none_or(|(e, n, _)| energy < e || (energy == e && norm < n)) {
                    best = Some((energy, norm, i));
                }
                let guard = obj.scratch.borrow();
                let scratch = guard.get();
                let (energy, _, best_index) = best.unwrap();
                assert_eq!(scratch.best_entry.0[0], best_index as f64);
                assert_eq!(
                    scratch.best_entry.1.search_objective.to_bits(),
                    energy.to_bits()
                );
                assert_eq!(
                    scratch.best_entry.2,
                    vec![Vec3::new(best_index as f64, 0.0, 0.0)]
                );
                assert_eq!(scratch.eval_cache.len(), 1);
                if matches!(i, 0 | 1 | 6) {
                    assert!(scratch.best_grad_norm.is_none());
                    assert_eq!(scratch.best_grad, grad);
                } else {
                    assert_eq!(
                        scratch.best_grad_norm.unwrap().to_bits(),
                        best.unwrap().1.to_bits()
                    );
                }
            }
            assert_eq!(calls.get(), trials.len());
            assert!(!denied.get());
        }
    }

    #[test]
    fn fixed_seed_search_is_repeatable_across_all_optimizer_variants() {
        let system = test_system();
        let bounds =
            SearchBoxBounds::new(system.search_box.center, system.search_box.size).unwrap();
        for variant in [
            OptimizerVariant::Opt00Bfgs,
            OptimizerVariant::Opt01Lbfgs,
            OptimizerVariant::Opt02CautiousLbfgs,
            OptimizerVariant::Opt03Adadelta,
        ] {
            let mut cfg = SearchConfig::new(bounds);
            cfg.seed = 20261202;
            cfg.ligand_identity_hash = 0xdead_beef_cafe_babe;
            cfg.num_chains = 3;
            cfg.proposals_per_chain = 4;
            cfg.local_opt.variant = variant;
            cfg.local_opt.max_iterations = 25;
            cfg.local_opt.max_evaluations = 60;

            let eval_a = MolecularTestEvaluator::new(system.clone());
            let eval_b = MolecularTestEvaluator::new(system.clone());
            let res_a = run_mc_search(&eval_a, &cfg).unwrap();
            let res_b = run_mc_search(&eval_b, &cfg).unwrap();

            assert_eq!(res_a, res_b, "repeatability mismatch for {variant}");
            assert_eq!(
                res_a.accounting.total_joint_evaluations,
                eval_a.eval_calls.get()
            );
            assert!(
                !res_a.candidates.is_empty(),
                "{variant} produced no candidates"
            );
            assert!(res_a.best_search_pose.is_some());
        }
    }

    #[test]
    fn budget_and_cancellation_stop_cleanly_without_overshoot() {
        let system = test_system();
        let bounds =
            SearchBoxBounds::new(system.search_box.center, system.search_box.size).unwrap();

        let mut cfg = SearchConfig::new(bounds);
        cfg.num_chains = 4;
        cfg.proposals_per_chain = 20;
        cfg.max_total_evaluations = Some(40);
        cfg.local_opt.max_evaluations = 20;
        let eval = MolecularTestEvaluator::new(system.clone());
        let res = run_mc_search(&eval, &cfg).unwrap();
        assert!(
            res.accounting.total_joint_evaluations <= 40,
            "overshot budget: {}",
            res.accounting.total_joint_evaluations
        );
        assert_eq!(
            res.accounting.total_joint_evaluations,
            eval.eval_calls.get()
        );
        assert_eq!(res.stop_reason, SearchStopReason::EvaluationBudgetExhausted);

        let cancel = AtomicBool::new(true);
        let eval_c = MolecularTestEvaluator::new(system);
        let res_c = run_mc_search_with_cancel(&eval_c, &cfg, Some(&cancel)).unwrap();
        assert_eq!(res_c.stop_reason, SearchStopReason::Cancelled);
        assert!(res_c.accounting.cancelled);
        assert_eq!(eval_c.eval_calls.get(), 0);
    }

    #[test]
    fn greedy_uphill_rejection_and_best_pose_tracking_on_synthetic_evaluator() {
        struct SyntheticEval {
            fail_when_x_above: f64,
        }
        impl PoseSearchEvaluator for SyntheticEval {
            fn active_torsions(&self) -> usize {
                0
            }
            fn heavy_atom_indices(&self) -> &[usize] {
                &[0]
            }
            fn evaluate_pose(&self, pose: &Pose) -> Result<PoseEvaluation, EvalError> {
                if pose.translation.x > self.fail_when_x_above {
                    return Err(EvalError::SingularGeometry("synthetic forbidden zone"));
                }
                let x = pose.translation;
                // Minimum at (0, 0, 0) with energy = -10 + 0.5*||x||^2.
                let energy = -10.0 + 0.5 * x.norm_sq();
                Ok(PoseEvaluation {
                    energy: PoseEnergy {
                        intermolecular: energy,
                        intramolecular: 0.0,
                        box_penalty: 0.0,
                        constraint_penalty: 0.0,
                        search_objective: energy,
                    },
                    atom_coords: vec![x],
                    param_gradient: vec![x.x, x.y, x.z, 0.0, 0.0, 0.0],
                })
            }
        }

        let bounds = SearchBoxBounds::new(Vec3::ZERO, Vec3::new(4.0, 4.0, 4.0)).unwrap();
        let mut cfg = SearchConfig::new(bounds);
        cfg.num_chains = 2;
        cfg.proposals_per_chain = 5;
        cfg.temperature_energy = 0.0; // greedy
        cfg.local_opt.max_iterations = 20;
        cfg.local_opt.max_evaluations = 50;

        let eval = SyntheticEval {
            fail_when_x_above: 100.0,
        };
        let res = run_mc_search(&eval, &cfg).unwrap();
        assert_eq!(res.stop_reason, SearchStopReason::Completed);
        assert!(res.best_search_pose.unwrap().energy.search_objective < -9.99);

        // If every pose is infeasible (box tolerance check fails), report NoFeasiblePoses
        // while preserving best_search_pose.
        let mut infeasible_cfg = cfg.clone();
        // Force box outside coordinates by checking a zero-tolerance sub-box? Instead,
        // use an evaluator returning out-of-box atom_coords.
        struct OutOfBoxEval;
        impl PoseSearchEvaluator for OutOfBoxEval {
            fn active_torsions(&self) -> usize {
                0
            }
            fn heavy_atom_indices(&self) -> &[usize] {
                &[0]
            }
            fn evaluate_pose(&self, pose: &Pose) -> Result<PoseEvaluation, EvalError> {
                let x = pose.translation;
                let e = x.norm_sq();
                Ok(PoseEvaluation {
                    energy: PoseEnergy {
                        intermolecular: e,
                        intramolecular: 0.0,
                        box_penalty: 0.0,
                        constraint_penalty: 0.0,
                        search_objective: e,
                    },
                    // Always 50 A outside box!
                    atom_coords: vec![Vec3::new(50.0, 0.0, 0.0)],
                    param_gradient: vec![2.0 * x.x, 2.0 * x.y, 2.0 * x.z, 0.0, 0.0, 0.0],
                })
            }
        }
        infeasible_cfg.proposals_per_chain = 2;
        let out = run_mc_search(&OutOfBoxEval, &infeasible_cfg).unwrap();
        assert_eq!(out.stop_reason, SearchStopReason::NoFeasiblePoses);
        assert!(out.candidates.is_empty());
        assert!(out.best_search_pose.is_some());
        assert!(!out.best_search_pose.unwrap().feasible);
    }

    #[test]
    fn metropolis_consumes_rng_only_for_positive_temperature_uphill_moves() {
        for math in [MetropolisMath::LogUniform, MetropolisMath::Exponential] {
            assert!(math.accepts(-1.0, 1.0, || panic!("downhill draw")));
            assert!(math.accepts(0.0, 0.0, || panic!("tie draw")));
            assert!(!math.accepts(1.0, 0.0, || panic!("zero-temperature draw")));
            assert!(math.accepts(1.0, 1.0, || 0.1));
            assert!(!math.accepts(1.0, 1.0, || 0.5));
        }
    }

    #[test]
    fn prng_streams_are_independent_across_chains_and_phases() {
        let mut a = derive_stream_rng(1234, 99, 0, RngPhase::MoveValue, 1, 0);
        let mut b = derive_stream_rng(1234, 99, 1, RngPhase::MoveValue, 1, 0);
        let mut c = derive_stream_rng(1234, 99, 0, RngPhase::Acceptance, 1, 0);
        let mut a2 = derive_stream_rng(1234, 99, 0, RngPhase::MoveValue, 1, 0);
        assert_eq!(a.next_u64(), a2.next_u64());
        assert_ne!(a.next_u64(), b.next_u64());
        assert_ne!(a.next_u64(), c.next_u64());
        for _ in 0..100 {
            let u = a.next_f64_open01();
            assert!(u > 0.0 && u < 1.0);
        }
    }

    #[test]
    fn batched_override_uphill_acceptance_and_local_failure_rollback() {
        use std::sync::atomic::AtomicUsize;

        struct BatchedMockEvaluator {
            batch_calls: AtomicUsize,
            step_counter: AtomicUsize,
        }

        impl PoseSearchEvaluator for BatchedMockEvaluator {
            fn active_torsions(&self) -> usize {
                0
            }
            fn heavy_atom_indices(&self) -> &[usize] {
                &[0]
            }
            fn evaluate_pose(&self, _pose: &Pose) -> Result<PoseEvaluation, EvalError> {
                unreachable!("optimize_batch override handles batched optimization")
            }
            fn optimize_batch(
                &self,
                starts: &[Pose],
                _config: &LocalOptConfig,
                max_evaluations_per_pose: &[usize],
            ) -> Result<Vec<Result<LocalOptOutcome, SearchError>>, SearchError> {
                let batch_idx = self.batch_calls.fetch_add(1, Ordering::Relaxed);
                Ok(starts
                    .iter()
                    .zip(max_evaluations_per_pose)
                    .enumerate()
                    .map(|(i, (pose, &budget))| {
                        assert!(budget > 0);
                        let call_id = self.step_counter.fetch_add(1, Ordering::Relaxed);
                        // Batch 0 (init): energy -10.0 at origin.
                        // Batch 1 (proposal 1): LineSearchFailed with terrible energy -100.0 -> MUST be rejected!
                        // Batch 2 (proposal 2): slight uphill -9.9 (delta_E = +0.1 at T=10.0) -> accepted by MC,
                        //                       while best_search_pose MUST remain -10.0!
                        let (energy, termination) = match batch_idx {
                            0 => (-10.0, LocalTermination::GradientConverged),
                            1 => (-100.0, LocalTermination::LineSearchFailed),
                            _ => (-9.9, LocalTermination::GradientConverged),
                        };
                        let mut p = pose.clone();
                        p.translation =
                            Vec3::new((i as f64) * 3.0 + (call_id as f64) * 0.01, 0.0, 0.0);
                        Ok(LocalOptOutcome {
                            pose: p.clone(),
                            energy: PoseEnergy {
                                intermolecular: energy,
                                intramolecular: 0.0,
                                box_penalty: 0.0,
                                constraint_penalty: 0.0,
                                search_objective: energy,
                            },
                            atom_coords: vec![p.translation],
                            gradient_norm: 1e-6,
                            iterations: 2,
                            evaluations: 3.min(budget),
                            termination,
                        })
                    })
                    .collect())
            }
        }

        let bounds = SearchBoxBounds::new(Vec3::ZERO, Vec3::new(20.0, 20.0, 20.0)).unwrap();
        let mut cfg = SearchConfig::new(bounds);
        cfg.num_chains = 1;
        cfg.proposals_per_chain = 2;
        cfg.temperature_energy = 100.0; // high T ensures +0.1 uphill is almost certainly accepted
        let eval = BatchedMockEvaluator {
            batch_calls: AtomicUsize::new(0),
            step_counter: AtomicUsize::new(0),
        };
        let res = run_mc_search(&eval, &cfg).unwrap();
        assert_eq!(eval.batch_calls.load(Ordering::Relaxed), 3);
        assert_eq!(res.accounting.proposals_rejected_local_failure, 1);
        assert_eq!(res.accounting.proposals_accepted_mc, 1);
        // LineSearchFailed(-100.0) must NEVER leak into best_search_pose or archive;
        // uphill(-9.9) must NEVER erase init(-10.0) as best_search_pose.
        assert_eq!(
            res.best_search_pose
                .as_ref()
                .unwrap()
                .energy
                .search_objective,
            -10.0
        );
        assert_eq!(res.candidates[0].energy.search_objective, -10.0);
    }

    #[test]
    fn batch_mc_search_matches_individual_runs_across_multiple_seeds_and_budgets() {
        use std::sync::atomic::AtomicUsize;

        struct QuadraticEval {
            optimize_calls: AtomicUsize,
        }
        impl PoseSearchEvaluator for QuadraticEval {
            fn active_torsions(&self) -> usize {
                1
            }
            fn heavy_atom_indices(&self) -> &[usize] {
                &[0]
            }
            fn evaluate_pose(&self, pose: &Pose) -> Result<PoseEvaluation, EvalError> {
                let x = pose.translation;
                let t = pose.torsions[0];
                let e = -12.0 + 0.5 * (x.x * x.x + x.y * x.y + x.z * x.z) + (1.0 - t.cos());
                Ok(PoseEvaluation {
                    energy: PoseEnergy {
                        intermolecular: e,
                        intramolecular: 0.0,
                        box_penalty: 0.0,
                        constraint_penalty: 0.0,
                        search_objective: e,
                    },
                    atom_coords: vec![x],
                    param_gradient: vec![x.x, x.y, x.z, 0.0, 0.0, 0.0, t.sin()],
                })
            }
            fn optimize_batch(
                &self,
                starts: &[Pose],
                config: &LocalOptConfig,
                max_evaluations_per_pose: &[usize],
            ) -> Result<Vec<Result<LocalOptOutcome, SearchError>>, SearchError> {
                self.optimize_calls.fetch_add(1, Ordering::Relaxed);
                Ok(starts
                    .iter()
                    .zip(max_evaluations_per_pose)
                    .map(|(start, &budget)| optimize_pose_local(self, start, config, budget))
                    .collect())
            }
        }

        let bounds = SearchBoxBounds::new(Vec3::ZERO, Vec3::new(10.0, 10.0, 10.0)).unwrap();
        let mut cfgs = Vec::new();
        for (i, seed) in [42u64, 43, 44, 45].into_iter().enumerate() {
            let mut c = SearchConfig::new(bounds);
            c.seed = seed;
            c.num_chains = 3;
            c.proposals_per_chain = 4 + (i % 2);
            c.local_opt.max_iterations = 8;
            c.local_opt.max_evaluations = 12;
            c.max_total_evaluations = if i == 2 { Some(25) } else { None };
            cfgs.push(c);
        }

        let solo_eval = QuadraticEval {
            optimize_calls: AtomicUsize::new(0),
        };
        let solo: Vec<_> = cfgs
            .iter()
            .map(|c| run_mc_search(&solo_eval, c).unwrap())
            .collect();

        let batch_eval = QuadraticEval {
            optimize_calls: AtomicUsize::new(0),
        };
        let batched = run_mc_search_batch(&batch_eval, &cfgs, None).unwrap();

        assert_eq!(batched, solo);
        assert!(
            batch_eval.optimize_calls.load(Ordering::Relaxed)
                < solo_eval.optimize_calls.load(Ordering::Relaxed)
        );

        // Differing local_opt configurations must be rejected explicitly.
        let mut mismatch = cfgs.clone();
        mismatch[1].local_opt.max_evaluations = 99;
        assert!(matches!(
            run_mc_search_batch(&batch_eval, &mismatch, None),
            Err(SearchError::InvalidConfig(_))
        ));
    }

    #[test]
    fn mixed_layout_mc_matches_separate_searches_with_unequal_work() {
        let flexible = MolecularTestEvaluator::new(test_system());
        let mut rigid_system = test_system();
        rigid_system.kinematics = MolecularKinematics::new(
            rigid_system.kinematics.reference_coords().to_vec(),
            Vec3::ZERO,
            vec![],
        )
        .unwrap();
        let mut rigid = MolecularTestEvaluator::new(rigid_system);
        rigid.heavy_indices = vec![1, 3];
        let evaluators = [flexible, rigid];
        let bounds = SearchBoxBounds::new(Vec3::ZERO, Vec3::new(20.0, 20.0, 20.0)).unwrap();
        let mut a = SearchConfig::new(bounds);
        a.num_chains = 3;
        a.local_opt.max_evaluations = 16;
        a.proposals_per_chain = 3;
        let mut b = a.clone();
        b.num_chains = 2;
        b.seed = 71;
        b.local_opt.max_evaluations = 12;
        b.proposals_per_chain = 1;
        b.max_total_evaluations = Some(45);
        let configs = [a, b];
        let solo: Vec<_> = evaluators
            .iter()
            .zip(&configs)
            .map(|(eval, cfg)| run_mc_search(eval, cfg).unwrap())
            .collect();
        let layouts: Vec<_> = evaluators
            .iter()
            .map(|eval| McTaskLayout {
                active_torsions: eval.active_torsions(),
                heavy_atom_indices: eval.heavy_atom_indices(),
            })
            .collect();
        let mut stages = Vec::new();
        let mixed = run_mc_search_mixed_batch(&configs, &layouts, None, |owners, starts, caps| {
            stages.push(
                owners
                    .iter()
                    .map(|&(t, _)| t)
                    .collect::<std::collections::BTreeSet<_>>(),
            );
            Ok(owners
                .iter()
                .zip(starts)
                .zip(caps)
                .map(|((&(owner, _), start), &cap)| {
                    assert_eq!(start.torsions.len(), layouts[owner].active_torsions);
                    optimize_pose_local(&evaluators[owner], start, &configs[owner].local_opt, cap)
                })
                .collect())
        })
        .unwrap();
        assert_eq!(mixed, solo);
        assert!(stages.iter().any(|owners| owners.len() == 2));
        assert!(stages.iter().any(|owners| owners.len() == 1));
        assert!(mixed
            .iter()
            .all(|result| result.accounting.chains_initialized > 0));
    }

    #[test]
    fn batch_mc_search_with_evals_preserves_exact_per_task_counts_on_failure() {
        use std::sync::atomic::AtomicUsize;
        struct FailSecondRoundEval {
            call: AtomicUsize,
        }
        impl PoseSearchEvaluator for FailSecondRoundEval {
            fn active_torsions(&self) -> usize {
                0
            }
            fn heavy_atom_indices(&self) -> &[usize] {
                &[0]
            }
            fn evaluate_pose(&self, _pose: &Pose) -> Result<PoseEvaluation, EvalError> {
                unreachable!("batch test uses optimize_batch")
            }
            fn optimize_batch(
                &self,
                starts: &[Pose],
                _config: &LocalOptConfig,
                max_evaluations_per_pose: &[usize],
            ) -> Result<Vec<Result<LocalOptOutcome, SearchError>>, SearchError> {
                let round = self.call.fetch_add(1, Ordering::Relaxed);
                if round >= 1 {
                    return Err(SearchError::Evaluation(EvalError::InvalidInput(
                        "simulated failure",
                    )));
                }
                assert_eq!(starts.len(), 2);
                Ok(vec![
                    Ok(LocalOptOutcome {
                        pose: starts[0].clone(),
                        energy: PoseEnergy::default(),
                        atom_coords: vec![Vec3::ZERO],
                        gradient_norm: 0.0,
                        iterations: 1,
                        evaluations: max_evaluations_per_pose[0].min(4),
                        termination: LocalTermination::GradientConverged,
                    }),
                    Ok(LocalOptOutcome {
                        pose: starts[1].clone(),
                        energy: PoseEnergy::default(),
                        atom_coords: vec![Vec3::ZERO],
                        gradient_norm: 0.0,
                        iterations: 2,
                        evaluations: max_evaluations_per_pose[1].min(10),
                        termination: LocalTermination::GradientConverged,
                    }),
                ])
            }
        }

        let bounds = SearchBoxBounds::new(Vec3::ZERO, Vec3::new(10.0, 10.0, 10.0)).unwrap();
        let mut c0 = SearchConfig::new(bounds);
        c0.seed = 1;
        c0.num_chains = 1;
        c0.proposals_per_chain = 1;
        c0.local_opt.max_evaluations = 12;
        let mut c1 = c0.clone();
        c1.seed = 2;

        let eval = FailSecondRoundEval {
            call: AtomicUsize::new(0),
        };
        let err = run_mc_search_batch_with_evals(&eval, &[c0, c1], None)
            .expect_err("round 2 fails cleanly");
        assert_eq!(err.task_evaluations, vec![4, 10]);
    }

    #[test]
    fn initial_torsions_retries_tight_pocket_and_preserves_torsion_vector() {
        use std::sync::Mutex;

        struct TightPocketRetryEval {
            seen_starts: Mutex<Vec<Vec<Pose>>>,
        }
        impl PoseSearchEvaluator for TightPocketRetryEval {
            fn active_torsions(&self) -> usize {
                2
            }
            fn heavy_atom_indices(&self) -> &[usize] {
                &[0]
            }
            fn evaluate_pose(&self, _pose: &Pose) -> Result<PoseEvaluation, EvalError> {
                unreachable!("batch test uses optimize_batch")
            }
            fn optimize_batch(
                &self,
                starts: &[Pose],
                _config: &LocalOptConfig,
                _max_evaluations_per_pose: &[usize],
            ) -> Result<Vec<Result<LocalOptOutcome, SearchError>>, SearchError> {
                let mut log = self.seen_starts.lock().unwrap();
                let round = log.len();
                log.push(starts.to_vec());
                drop(log);
                // Round 0 simulates every chain's first box placement hitting a severe steric clash
                // (line-search failure / non-eligible termination), forcing an initialization retry.
                // Round >= 1 lands feasibly inside the pocket.
                let outcomes = starts
                    .iter()
                    .map(|start| {
                        let (coord, termination) = if round == 0 {
                            (
                                Vec3::new(99.0, 0.0, 0.0),
                                LocalTermination::LineSearchFailed,
                            )
                        } else {
                            (Vec3::ZERO, LocalTermination::GradientConverged)
                        };
                        Ok(LocalOptOutcome {
                            pose: start.clone(),
                            energy: PoseEnergy {
                                intermolecular: -5.0,
                                intramolecular: 0.0,
                                box_penalty: 0.0,
                                constraint_penalty: 0.0,
                                search_objective: -5.0,
                            },
                            atom_coords: vec![coord],
                            gradient_norm: 0.0,
                            iterations: 1,
                            evaluations: 2,
                            termination,
                        })
                    })
                    .collect();
                Ok(outcomes)
            }
        }

        let bounds = SearchBoxBounds::new(Vec3::ZERO, Vec3::new(10.0, 10.0, 10.0)).unwrap();
        let bank = vec![vec![0.25, -0.75], vec![-1.10, 0.40], vec![0.85, 1.25]];
        let mut cfg = SearchConfig::new(bounds);
        cfg.seed = 42;
        cfg.num_chains = bank.len();
        cfg.proposals_per_chain = 0;
        cfg.max_init_retries_per_chain = 4;
        cfg.initial_torsions = Some(bank.clone());
        cfg.local_opt.max_evaluations = 8;

        let eval = TightPocketRetryEval {
            seen_starts: Mutex::new(Vec::new()),
        };
        let results = run_mc_search_batch(&eval, &[cfg], None).expect("retry-safe init succeeds");
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].accounting.chains_initialized, 3);
        assert_eq!(results[0].accounting.init_attempts, 6);

        let rounds = eval.seen_starts.lock().unwrap();
        assert_eq!(rounds.len(), 2, "expected initial attempt + 1 retry round");
        for chain in 0..3 {
            // Pre-selected torsion vector is preserved identically across retries.
            assert_eq!(rounds[0][chain].torsions, bank[chain]);
            assert_eq!(rounds[1][chain].torsions, bank[chain]);
            // Box translation and orientation are freshly resampled on retry.
            assert_ne!(rounds[0][chain].translation, rounds[1][chain].translation);
        }

        // Validation rejects simultaneous initial_poses and initial_torsions.
        let mut bad = SearchConfig::new(bounds);
        bad.num_chains = 1;
        bad.max_init_retries_per_chain = 0;
        bad.initial_poses = Some(vec![Pose::identity(2)]);
        bad.initial_torsions = Some(vec![vec![0.0, 0.0]]);
        assert!(bad.validate().is_err());
    }
}
