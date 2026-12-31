//! Opt-in P5 adaptive search controller reusing `mc_search` primitives.
//!
//! Supports independent experiments on:
//! - P5-01: fast/full two-stage selective local minimization
//! - P5-02: single-evaluation pre-minimization clash filtering with optional
//!   budgeted false-rejection auditing
//! - P5-04: independent Metropolis acceptance objectives (`VinaOnly`,
//!   `EmpiricalOnly`, `Mixed`)
//! - P5-05: stage-by-stage candidate retention telemetry
//!
//! Does not modify or replace existing `run_mc_search`, `csa`, or `lga`.

use crate::mc_search::{
    derive_stream_rng, extract_heavy_coords, optimize_pose_local_counted, CandidatePose,
    LocalOptConfig, LocalOptOutcome, MetropolisMath, OptimizerVariant, Pcg64, PoseEnergy,
    PoseEvaluation, PoseSearchEvaluator, RngPhase, SearchBoxBounds, SearchError,
};
use crate::rmsd::{cluster_top_k, ClusteringConfig, DiversePoseCandidate};
use fd_core::{wrap_angle_pi, EvalError, Pose, UnitQuaternion, Vec3};
use std::cell::Cell;

const ARCHIVE_CAPACITY: usize = 512;

/// Acceptance objective policy for Metropolis MC transitions (P5-04).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum AcceptanceMode {
    /// Standard Vina/search objective acceptance.
    VinaOnly,
    /// Pure empirical score acceptance with calibrated temperature.
    EmpiricalOnly { temperature: f64 },
    /// Linear blend `(1 - alpha) * vina + alpha * empirical`.
    Mixed { alpha: f64, temperature: f64 },
    /// Research only: change acceptance after a fixed number of search evaluations.
    /// Candidate retention stays Vina-based throughout. Callback returns the
    /// empirical objective including the same penalties as the search objective.
    LateMixed { after_evals: usize, alpha: f64 },
}

/// Ordering of the bounded archive and its diverse representatives. Independent
/// of local optimization, promotion, Metropolis acceptance and reported affinity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RetentionMode {
    SearchObjective,
    Empirical,
}

#[derive(Clone, Debug, PartialEq)]
pub struct AdaptiveSearchConfig {
    pub seed: u64,
    pub num_chains: usize,
    /// Hard cap on all search calls, including clash audits and empirical acceptance.
    pub max_evaluations: usize,
    pub num_modes: usize,
    pub mc_temperature: f64,
    pub translation_step: f64,
    pub rotation_step: f64,
    pub torsion_step: f64,
    /// P5-02: if `Some(thr)`, reject proposals whose initial single-eval
    /// `search_objective > thr` before BFGS minimization.
    pub clash_filter_threshold: Option<f64>,
    /// P5-02 diagnostic: use remaining budget for full minimization on every Nth
    /// rejected clash candidate (`0` disables auditing).
    pub audit_clash_sample_every: usize,
    /// Fixed audit partition of max_evaluations. Keep the same partition in
    /// audit-off controls so logging cannot change the search horizon or RNG.
    pub audit_reserve: usize,
    /// P5-01: optional fast first-pass BFGS budget.
    pub fast_local_evals: Option<usize>,
    /// P5-01: full refinement BFGS budget.
    pub full_local_evals: usize,
    /// P5-01: promote fast-minimized pose to full refinement when
    /// `fast_energy <= chain_best_energy + promotion_margin`.
    pub promotion_margin: f64,
    pub acceptance_mode: AcceptanceMode,
    pub retention_mode: RetentionMode,
    pub local_opt: LocalOptConfig,
    pub rmsd_cutoff: f64,
    /// Optional internal diverse pool size clustered before post-search
    /// reranking/refinement. When `None`, clusters directly to `num_modes`.
    pub pool_modes: Option<usize>,
    /// Optional per-chain initial torsion angles (e.g. from a low-strain
    /// diverse conformer bank). When `None`, torsions are sampled uniformly.
    pub initial_torsions: Option<Vec<Vec<f64>>>,
}

impl Default for AdaptiveSearchConfig {
    fn default() -> Self {
        Self {
            seed: 42,
            num_chains: 16,
            max_evaluations: 32_768,
            num_modes: 20,
            mc_temperature: 1.2,
            translation_step: 2.0,
            rotation_step: 1.0,
            torsion_step: 1.0,
            clash_filter_threshold: None,
            audit_clash_sample_every: 0,
            audit_reserve: 0,
            fast_local_evals: None,
            full_local_evals: 64,
            promotion_margin: 3.0,
            acceptance_mode: AcceptanceMode::VinaOnly,
            retention_mode: RetentionMode::SearchObjective,
            local_opt: LocalOptConfig::default(),
            rmsd_cutoff: 2.0,
            pool_modes: None,
            initial_torsions: None,
        }
    }
}

/// Exact work accounting and stage-by-stage candidate retention telemetry.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct AdaptiveSearchTelemetry {
    /// Sum of screen, fast, full, empirical and clash audit evaluations.
    pub total_evaluations: usize,
    pub screen_evaluations: usize,
    pub fast_evaluations: usize,
    pub full_evaluations: usize,
    pub empirical_evaluations: usize,
    pub clash_audit_evaluations: usize,
    /// Counts all fast, full and audit solves, including discarded trials.
    pub truncated_solves: usize,
    pub failed_solves: usize,
    /// Remaining credit below the minimum cost of a new search proposal.
    pub unused_search_evaluations: usize,
    /// Unspent audit credit cannot be used for ordinary proposals.
    pub unused_audit_evaluations: usize,
    /// Post-search scoring belongs to the caller. Clustering uses cached scores.
    pub final_evaluations: usize,
    pub proposals_total: usize,
    pub clash_rejected: usize,
    pub saved_local_evals_estimate: usize,
    pub clash_audit_checked: usize,
    pub clash_audit_recovered_better_than_best: usize,
    pub fast_minimized: usize,
    pub full_refined: usize,
    pub accepted: usize,
    /// Successful insertions, including replacements in the full archive.
    pub candidates_admitted: usize,
    pub candidates_infeasible: usize,
    pub candidates_archived: usize,
    /// Proposal number (1-based), before archive pruning or RMSD selection.
    pub first_feasible_proposal: Option<usize>,
    pub initial_pivots: usize,
    pub initial_pivot_distance_sum: f64,
    pub initial_pivot_distance_max: f64,
    pub maximum_local_box_violation: f64,
    pub fast_promotions: usize,
    pub candidates_clustered: usize,
}

impl AdaptiveSearchTelemetry {
    fn record_solve(&mut self, result: &LocalOptOutcome) {
        self.truncated_solves += usize::from(result.termination.is_truncated());
        self.failed_solves += usize::from(!result.termination.is_eligible());
    }

    /// Why the search loop stopped, independent of whether the archive is empty.
    pub fn search_termination(&self) -> &'static str {
        if self.unused_search_evaluations == 0 {
            "search_budget_exhausted"
        } else {
            "insufficient_proposal_credit"
        }
    }

    fn search_work(&self) -> usize {
        self.screen_evaluations
            + self.fast_evaluations
            + self.full_evaluations
            + self.empirical_evaluations
            + self.clash_audit_evaluations
    }
}

#[derive(Clone, Debug)]
pub struct AdaptiveSearchResult {
    pub candidates: Vec<CandidatePose>,
    /// One ranking key per returned candidate, never a reported affinity.
    pub retention_scores: Vec<f64>,
    /// Lowest search objective among feasible candidates before clustering.
    pub best_energy: Option<PoseEnergy>,
    pub telemetry: AdaptiveSearchTelemetry,
}

fn random_initial_pose(rng: &mut Pcg64, search_box: &SearchBoxBounds, n_tors: usize) -> Pose {
    let half = search_box.size * 0.5;
    let translation = Vec3::new(
        rng.uniform_range(search_box.center.x - half.x, search_box.center.x + half.x),
        rng.uniform_range(search_box.center.y - half.y, search_box.center.y + half.y),
        rng.uniform_range(search_box.center.z - half.z, search_box.center.z + half.z),
    );
    let orientation = rng.uniform_rotation().unwrap_or(UnitQuaternion::IDENTITY);
    let torsions = (0..n_tors)
        .map(|_| rng.uniform_range(-std::f64::consts::PI, std::f64::consts::PI))
        .collect();
    Pose {
        translation,
        orientation,
        torsions,
    }
}

fn mutate_pose(rng: &mut Pcg64, pose: &Pose, cfg: &AdaptiveSearchConfig) -> Pose {
    let mut next = pose.clone();
    let choice = rng.next_u64() % 3;
    match choice {
        0 => {
            let dir = rng.uniform_unit_sphere();
            let amp = rng.uniform_range(0.0, cfg.translation_step);
            next.translation = next.translation + dir * amp;
        }
        1 => {
            let axis = rng.uniform_unit_sphere();
            let ang = rng.uniform_range(-cfg.rotation_step, cfg.rotation_step);
            if let Ok(dq) = UnitQuaternion::from_rotation_vector(axis * ang) {
                next.orientation = dq.mul(next.orientation);
            }
        }
        _ => {
            if !next.torsions.is_empty() {
                let idx = (rng.next_u64() as usize) % next.torsions.len();
                let delta = rng.uniform_range(-cfg.torsion_step, cfg.torsion_step);
                if let Ok(w) = wrap_angle_pi(next.torsions[idx] + delta) {
                    next.torsions[idx] = w;
                }
            } else {
                let dir = rng.uniform_unit_sphere();
                next.translation =
                    next.translation + dir * rng.uniform_range(0.0, cfg.translation_step);
            }
        }
    }
    next
}

impl AdaptiveSearchConfig {
    fn validate(&self, n_tors: usize, has_empirical: bool) -> Result<(), SearchError> {
        self.local_opt.validate()?;
        if self.num_chains == 0 || self.num_chains > self.max_evaluations {
            return Err(SearchError::InvalidConfig(
                "num_chains must be in 1..=max_evaluations",
            ));
        }
        if self.fast_local_evals == Some(0) || self.full_local_evals == 0 {
            return Err(SearchError::InvalidConfig(
                "local evaluation budgets must be positive",
            ));
        }
        if self.num_modes == 0 || self.pool_modes == Some(0) {
            return Err(SearchError::InvalidConfig("mode counts must be positive"));
        }
        if !self.mc_temperature.is_finite()
            || self.mc_temperature < 0.0
            || [self.translation_step, self.rotation_step, self.torsion_step]
                .iter()
                .any(|&v| !v.is_finite() || v <= 0.0)
            || !self.promotion_margin.is_finite()
            || self.promotion_margin < 0.0
            || self.clash_filter_threshold.is_some_and(|v| !v.is_finite())
        {
            return Err(SearchError::InvalidConfig(
                "invalid adaptive search parameters",
            ));
        }
        if self.initial_torsions.as_ref().is_some_and(|bank| {
            bank.is_empty()
                || bank
                    .iter()
                    .any(|row| row.len() != n_tors || row.iter().any(|v| !v.is_finite()))
        }) {
            return Err(SearchError::InvalidConfig("invalid initial torsion bank"));
        }
        let dim = n_tors
            .checked_add(6)
            .ok_or(SearchError::InvalidConfig("too many torsions"))?;
        if self.local_opt.variant == OptimizerVariant::Opt00Bfgs && dim > crate::MAX_BFGS_DIMENSION
        {
            return Err(crate::OptimizeError::DimensionLimit {
                dimension: dim,
                maximum: crate::MAX_BFGS_DIMENSION,
            }
            .into());
        }
        if self.retention_mode == RetentionMode::Empirical && !has_empirical {
            return Err(SearchError::InvalidConfig(
                "empirical retention requires a callback",
            ));
        }
        let (alpha, temperature) = match self.acceptance_mode {
            AcceptanceMode::VinaOnly => return Ok(()),
            AcceptanceMode::EmpiricalOnly { temperature } => (1.0, temperature),
            AcceptanceMode::Mixed { alpha, temperature } => (alpha, temperature),
            AcceptanceMode::LateMixed { after_evals, alpha } => {
                if after_evals >= self.max_evaluations {
                    return Err(SearchError::InvalidConfig(
                        "late switch outside search budget",
                    ));
                }
                (alpha, self.mc_temperature)
            }
        };
        if !has_empirical
            || !(0.0..=1.0).contains(&alpha)
            || !temperature.is_finite()
            || temperature <= 0.0
        {
            return Err(SearchError::InvalidConfig(
                "invalid empirical acceptance policy",
            ));
        }
        Ok(())
    }
}

/// Validate every evaluator response, including line-search trials. The shared
/// optimizers can backtrack on nonfinite trials, so retain the original error
/// and stop the adaptive solve before another evaluator call.
struct CheckedEvaluator<'a, E: ?Sized> {
    inner: &'a E,
    atom_count: Cell<Option<usize>>,
    failure: Cell<Option<EvalError>>,
}

impl<E: PoseSearchEvaluator + ?Sized> PoseSearchEvaluator for CheckedEvaluator<'_, E> {
    fn active_torsions(&self) -> usize {
        self.inner.active_torsions()
    }

    fn heavy_atom_indices(&self) -> &[usize] {
        self.inner.heavy_atom_indices()
    }

    fn evaluate_pose(&self, pose: &Pose) -> Result<PoseEvaluation, EvalError> {
        let mut atom_coords = Vec::new();
        let mut param_gradient = Vec::new();
        let (energy, _) =
            self.evaluate_pose_into_counted(pose, &mut atom_coords, &mut param_gradient);
        if let Some(error) = self.failure.take() {
            return Err(error);
        }
        Ok(PoseEvaluation {
            energy: energy?,
            atom_coords,
            param_gradient,
        })
    }

    fn evaluate_pose_into_counted(
        &self,
        pose: &Pose,
        coords: &mut Vec<Vec3>,
        gradient: &mut Vec<f64>,
    ) -> (Result<PoseEnergy, EvalError>, bool) {
        let (result, started) = self
            .inner
            .evaluate_pose_into_counted(pose, coords, gradient);
        let checked = result.and_then(|energy| {
            if !started {
                return Err(EvalError::InvalidInput("evaluation denied"));
            }
            if !energy.is_finite()
                || coords.iter().any(|v| !v.is_finite())
                || gradient.iter().any(|v| !v.is_finite())
            {
                return Err(EvalError::NonFinite("adaptive pose evaluation"));
            }
            if gradient.len() != pose.dof() {
                return Err(EvalError::Dimension {
                    expected: pose.dof(),
                    actual: gradient.len(),
                });
            }
            if self.atom_count.get().is_some_and(|n| n != coords.len())
                || self.heavy_atom_indices().iter().any(|&i| i >= coords.len())
            {
                return Err(EvalError::InvalidInput("inconsistent ligand atom layout"));
            }
            self.atom_count.set(Some(coords.len()));
            Ok(energy)
        });
        match checked {
            Ok(energy) => (Ok(energy), started),
            Err(error) => {
                self.failure.set(Some(error));
                (
                    Err(EvalError::InvalidInput("adaptive evaluation failed")),
                    started,
                )
            }
        }
    }
}

impl<E: PoseSearchEvaluator + ?Sized> CheckedEvaluator<'_, E> {
    fn solve(
        &self,
        pose: &Pose,
        cfg: &LocalOptConfig,
        budget: usize,
    ) -> Result<LocalOptOutcome, SearchError> {
        let receipt = optimize_pose_local_counted(self, pose, cfg, budget);
        if let Some(error) = self.failure.take() {
            return Err(error.into());
        }
        let denied = receipt.evaluation_denied();
        let outcome = receipt.result?;
        if denied
            || outcome.evaluations == 0
            || outcome.evaluations > budget
            || outcome.evaluations != receipt.work.joint_evaluations
        {
            return Err(SearchError::EvaluatorMismatch(
                "invalid local evaluation count",
            ));
        }
        outcome.pose.validate()?;
        if !outcome.gradient_norm.is_finite() {
            return Err(EvalError::NonFinite("local gradient norm").into());
        }
        Ok(outcome)
    }

    fn minimize_proposal(
        &self,
        start: &Pose,
        cfg: &AdaptiveSearchConfig,
        best_vina: f64,
        mut available: usize,
        telemetry: &mut AdaptiveSearchTelemetry,
    ) -> Result<LocalOptOutcome, SearchError> {
        let fast = if let Some(limit) = cfg.fast_local_evals {
            let fast = self.solve(start, &cfg.local_opt, limit.min(available))?;
            telemetry.record_solve(&fast);
            telemetry.fast_minimized += 1;
            telemetry.fast_evaluations += fast.evaluations;
            available -= fast.evaluations;
            if !fast.termination.is_eligible()
                || available == 0
                || fast.energy.search_objective > best_vina + cfg.promotion_margin
            {
                return Ok(fast);
            }
            Some(fast)
        } else {
            None
        };
        let full_start = fast.as_ref().map_or(start, |out| &out.pose);
        let mut full = self.solve(
            full_start,
            &cfg.local_opt,
            cfg.full_local_evals.min(available),
        )?;
        telemetry.record_solve(&full);
        telemetry.full_refined += 1;
        telemetry.full_evaluations += full.evaluations;
        if let Some(fast) = fast {
            telemetry.fast_promotions += 1;
            full.evaluations += fast.evaluations;
            full.iterations += fast.iterations;
        }
        Ok(full)
    }
}

/// Preserve evaluated components while clustering by an independent score.
#[derive(Clone)]
pub struct RankedCandidate {
    pub candidate: CandidatePose,
    pub score: f64,
}

impl DiversePoseCandidate for RankedCandidate {
    fn sort_energy(&self) -> f64 {
        self.score
    }
    fn heavy_coords(&self) -> &[Vec3] {
        self.candidate.heavy_coords()
    }
    fn tie_break_key(&self) -> (usize, usize, u64) {
        self.candidate.tie_break_key()
    }
}

fn admit(pool: &mut Vec<RankedCandidate>, candidate: RankedCandidate) -> bool {
    // New IDs increase monotonically. Insert after equal scores to retain
    // earlier candidates on ties, including at the capacity boundary.
    let pos = pool.partition_point(|old| old.score.total_cmp(&candidate.score).is_le());
    if pos == ARCHIVE_CAPACITY {
        return false;
    }
    if pool.len() == ARCHIVE_CAPACITY {
        pool.pop();
    }
    pool.insert(pos, candidate);
    true
}

/// Greedily select up to `target_count` low-strain, torsionally diverse torsion
/// vectors from scored `(energy, torsions)` candidates using circular angular
/// RMSD (`>= min_angular_rmsd_rad`), backfilling from lowest energy when fewer
/// than `target_count` satisfy the cutoff.
///
/// Pure, deterministic, and independent of receptor or crystal coordinates.
pub fn select_diverse_torsion_bank(
    candidates: &[(f64, Vec<f64>)],
    target_count: usize,
    min_angular_rmsd_rad: f64,
) -> Vec<Vec<f64>> {
    if target_count == 0 || candidates.is_empty() {
        return Vec::new();
    }
    let mut order: Vec<usize> = (0..candidates.len())
        .filter(|&i| candidates[i].0.is_finite())
        .collect();
    order.sort_by(|&a, &b| {
        candidates[a]
            .0
            .total_cmp(&candidates[b].0)
            .then_with(|| a.cmp(&b))
    });

    // Only skip a suffix when its contributions cannot be NaN. Reuse the
    // exact rounded sqrt boundary rather than squaring the user's threshold.
    let n = candidates[0].1.len();
    let limit = (n != 0
        && min_angular_rmsd_rad.is_finite()
        && min_angular_rmsd_rad > 0.
        && candidates
            .iter()
            .all(|(_, angles)| angles.len() == n && angles.iter().all(|x| x.is_finite())))
    .then(|| crate::rmsd::exact_threshold_sq_cutoff(min_angular_rmsd_rad, n as f64));
    let distinct = |a: &[f64], b: &[f64]| {
        if a.is_empty() || a.len() != b.len() {
            return 0.0 >= min_angular_rmsd_rad;
        }
        let add = |sum: f64, (&x, &y): (&f64, &f64)| {
            let mut d = (x - y).abs();
            if d > std::f64::consts::PI {
                d = std::f64::consts::TAU - d;
            }
            sum + d * d
        };
        let Some(limit) = limit else {
            let sum = a.iter().zip(b).fold(0., add);
            return (sum / a.len() as f64).sqrt() >= min_angular_rmsd_rad;
        };
        // One branch after a short prefix avoids a hard-to-predict branch per angle.
        let (head_a, tail_a) = a.split_at(a.len().min(6));
        let (head_b, tail_b) = b.split_at(b.len().min(6));
        let sum = head_a.iter().zip(head_b).fold(0., add);
        sum >= limit || tail_a.iter().zip(tail_b).fold(sum, add) >= limit
    };

    let mut selected: Vec<Vec<f64>> = Vec::with_capacity(target_count);
    let mut used = vec![false; order.len()];
    for (pos, &idx) in order.iter().enumerate() {
        if selected.len() >= target_count {
            break;
        }
        let tors = &candidates[idx].1;
        if selected.iter().all(|s| distinct(s, tors)) {
            selected.push(tors.clone());
            used[pos] = true;
        }
    }
    for (pos, &idx) in order.iter().enumerate() {
        if selected.len() >= target_count {
            break;
        }
        if !used[pos] {
            selected.push(candidates[idx].1.clone());
        }
    }
    selected
}

/// Run the opt-in adaptive search controller under a strict hard evaluation cap.
///
/// Each empirical callback costs one evaluation. All non-Vina policies require
/// a finite callback result, including before a late switch. A residual budget
/// too small for a local evaluation and its callback can remain unused.
/// Final rescoring and refinement are external to this controller.
pub fn run_adaptive_search<E, F>(
    evaluator: &E,
    search_box: &SearchBoxBounds,
    cfg: &AdaptiveSearchConfig,
    mut empirical_fn: Option<F>,
) -> Result<AdaptiveSearchResult, SearchError>
where
    E: PoseSearchEvaluator + ?Sized,
    F: FnMut(&[Vec3], PoseEnergy) -> f64,
{
    search_box.validate()?;
    if !search_box.min_corner().is_finite() || !search_box.max_corner().is_finite() {
        return Err(SearchError::InvalidConfig("search box bounds overflow"));
    }
    let n_tors = evaluator.active_torsions();
    let heavy_idxs = evaluator.heavy_atom_indices();
    if heavy_idxs.is_empty() {
        return Err(SearchError::EvaluatorMismatch(
            "evaluator must expose heavy atoms",
        ));
    }
    cfg.validate(n_tors, empirical_fn.is_some())?;
    let clustering = ClusteringConfig {
        max_modes: cfg.pool_modes.unwrap_or(0).max(cfg.num_modes),
        rmsd_cutoff: cfg.rmsd_cutoff,
        ..ClusteringConfig::default()
    };
    clustering.validate()?;
    let evaluator = CheckedEvaluator {
        inner: evaluator,
        atom_count: Cell::new(None),
        failure: Cell::new(None),
    };
    let empirical_cost = usize::from(
        cfg.acceptance_mode != AcceptanceMode::VinaOnly
            || cfg.retention_mode == RetentionMode::Empirical,
    );
    // Screening can reject a proposal in a single call. Otherwise a proposal
    // needs at least one local evaluation and its required acceptance score.
    let minimum = if cfg.clash_filter_threshold.is_some() {
        1
    } else {
        1 + empirical_cost
    };
    let search_limit =
        cfg.max_evaluations
            .checked_sub(cfg.audit_reserve)
            .ok_or(SearchError::InvalidConfig(
                "audit reserve exceeds total budget",
            ))?;
    if cfg.num_chains > search_limit / minimum {
        return Err(SearchError::InvalidConfig(
            "insufficient evaluations for initial chains",
        ));
    }

    struct Chain {
        rng: Pcg64,
        pose: Option<Pose>,
        best_vina: f64,
        current: f64,
        late_current: f64,
    }
    let mut chains = Vec::new();
    chains
        .try_reserve_exact(cfg.num_chains)
        .map_err(|_| SearchError::InvalidConfig("too many adaptive chains"))?;
    chains.extend((0..cfg.num_chains).map(|chain| Chain {
        rng: derive_stream_rng(cfg.seed, 0, chain, RngPhase::Initialization, 0, 0),
        pose: None,
        best_vina: f64::INFINITY,
        current: f64::INFINITY,
        late_current: f64::INFINITY,
    }));

    let mut telemetry = AdaptiveSearchTelemetry::default();
    let mut pool = Vec::with_capacity(ARCHIVE_CAPACITY);
    let mut global_best_energy: Option<PoseEnergy> = None;
    let mut next_cid = 1u64;
    let mut proposal_round = 0;
    'search: loop {
        for (chain_id, chain) in chains.iter_mut().enumerate() {
            let spent = telemetry.search_work() - telemetry.clash_audit_evaluations;
            let remaining = search_limit - spent;
            if remaining < minimum {
                telemetry.unused_search_evaluations = remaining;
                telemetry.unused_audit_evaluations =
                    cfg.audit_reserve - telemetry.clash_audit_evaluations;
                break 'search;
            }
            // Leave enough for each remaining chain to attempt initialization.
            let reserve = if proposal_round == 0 {
                (cfg.num_chains - chain_id - 1) * minimum
            } else {
                0
            };
            let mut available = remaining - reserve;
            let start = match &chain.pose {
                None => {
                    let mut p = random_initial_pose(&mut chain.rng, search_box, n_tors);
                    if let Some(bank) = &cfg.initial_torsions {
                        p.torsions.clone_from(&bank[chain_id % bank.len()]);
                    }
                    p
                }
                Some(cur) => mutate_pose(&mut chain.rng, cur, cfg),
            };
            start.validate()?;
            if proposal_round == 0 {
                let distance = (start.translation - search_box.center).norm();
                telemetry.initial_pivots += 1;
                telemetry.initial_pivot_distance_sum += distance;
                telemetry.initial_pivot_distance_max =
                    telemetry.initial_pivot_distance_max.max(distance);
            }
            telemetry.proposals_total += 1;

            if let Some(threshold) = cfg.clash_filter_threshold {
                let screen = evaluator.evaluate_pose(&start)?;
                telemetry.screen_evaluations += 1;
                available -= 1;
                if screen.energy.search_objective > threshold {
                    telemetry.clash_rejected += 1;
                    telemetry.saved_local_evals_estimate = telemetry
                        .saved_local_evals_estimate
                        .saturating_add(cfg.fast_local_evals.unwrap_or(cfg.full_local_evals));
                    let audit_left = cfg.audit_reserve - telemetry.clash_audit_evaluations;
                    if audit_left > 0
                        && cfg.audit_clash_sample_every > 0
                        && telemetry
                            .clash_rejected
                            .is_multiple_of(cfg.audit_clash_sample_every)
                    {
                        let audit = evaluator.solve(
                            &start,
                            &cfg.local_opt,
                            cfg.full_local_evals.min(audit_left),
                        )?;
                        telemetry.record_solve(&audit);
                        telemetry.clash_audit_checked += 1;
                        telemetry.clash_audit_evaluations += audit.evaluations;
                        if audit.termination.is_eligible()
                            && global_best_energy.is_some_and(|best| {
                                audit.energy.search_objective < best.search_objective
                            })
                            && search_box.max_violation(&extract_heavy_coords(
                                &audit.atom_coords,
                                heavy_idxs,
                            )?) <= search_box.feasibility_tolerance_angstrom
                        {
                            telemetry.clash_audit_recovered_better_than_best += 1;
                        }
                    }
                    continue;
                }
            }
            if available <= empirical_cost {
                continue;
            }
            available -= empirical_cost;

            // The global best is never worse than the chain best, so the
            // chain threshold also covers every global promotion.
            let outcome = evaluator.minimize_proposal(
                &start,
                cfg,
                chain.best_vina,
                available,
                &mut telemetry,
            )?;
            if !outcome.termination.is_eligible() {
                continue;
            }

            let vina = outcome.energy.search_objective;
            let mut retention = vina;
            let mut normal = vina;
            let mut late = vina;
            let mut temperature = cfg.mc_temperature;
            if empirical_cost != 0 {
                let score = empirical_fn.as_mut().ok_or(SearchError::InvalidConfig(
                    "empirical scoring requires a callback",
                ))?(&outcome.atom_coords, outcome.energy);
                telemetry.empirical_evaluations += 1;
                if !score.is_finite() {
                    return Err(EvalError::NonFinite("empirical acceptance score").into());
                }
                if cfg.retention_mode == RetentionMode::Empirical {
                    retention = score;
                }
                match cfg.acceptance_mode {
                    AcceptanceMode::EmpiricalOnly { temperature: temp } => {
                        normal = score;
                        temperature = temp;
                    }
                    AcceptanceMode::Mixed {
                        alpha,
                        temperature: temp,
                    } => {
                        normal = (1.0 - alpha) * vina + alpha * score;
                        temperature = temp;
                    }
                    AcceptanceMode::LateMixed { alpha, .. } => {
                        late = (1.0 - alpha) * vina + alpha * score;
                    }
                    AcceptanceMode::VinaOnly => {}
                }
                if !normal.is_finite() || !late.is_finite() {
                    return Err(EvalError::NonFinite("mixed acceptance score").into());
                }
            }
            // Both scores refer to the same accepted pose across the switch.
            let (acc_val, cur_val) = match cfg.acceptance_mode {
                AcceptanceMode::LateMixed { after_evals, .. } if spent >= after_evals => {
                    (late, chain.late_current)
                }
                _ => (normal, chain.current),
            };
            let accept = chain.pose.is_none()
                || MetropolisMath::Exponential.accepts(acc_val - cur_val, temperature, || {
                    chain.rng.next_f64_open01()
                });
            if accept {
                chain.pose = Some(outcome.pose.clone());
                chain.current = normal;
                chain.late_current = late;
                telemetry.accepted += 1;
            }
            chain.best_vina = chain.best_vina.min(vina);

            let candidate = CandidatePose::from_local(
                outcome,
                heavy_idxs,
                search_box,
                next_cid,
                chain_id,
                proposal_round,
            )?;
            let violation = candidate.max_box_violation_angstrom;
            next_cid += 1;
            telemetry.maximum_local_box_violation =
                telemetry.maximum_local_box_violation.max(violation);
            if !candidate.feasible {
                telemetry.candidates_infeasible += 1;
                continue;
            }
            telemetry
                .first_feasible_proposal
                .get_or_insert(telemetry.proposals_total);
            if global_best_energy.is_none_or(|best| vina < best.search_objective) {
                global_best_energy = Some(candidate.energy);
            }
            if admit(
                &mut pool,
                RankedCandidate {
                    candidate,
                    score: retention,
                },
            ) {
                telemetry.candidates_admitted += 1;
            }
        }
        proposal_round += 1;
    }

    telemetry.total_evaluations = telemetry.search_work();
    telemetry.candidates_archived = pool.len();
    let clustered = cluster_top_k(&pool, &clustering)?;
    telemetry.candidates_clustered = clustered.len();

    Ok(AdaptiveSearchResult {
        retention_scores: clustered.iter().map(|c| c.score).collect(),
        candidates: clustered.into_iter().map(|r| r.candidate).collect(),
        best_energy: global_best_energy,
        telemetry,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mc_search::{LocalTermination, PoseEvaluation};
    use fd_core::EvalError;
    use std::cell::Cell;

    type Score = fn(&[Vec3], PoseEnergy) -> f64;

    struct Probe {
        calls: Cell<usize>,
        heavy: Vec<usize>,
        deny_first: bool,
        fail_at: Option<usize>,
        sample: fn(usize, &Pose) -> Result<PoseEvaluation, EvalError>,
    }

    impl PoseSearchEvaluator for Probe {
        fn active_torsions(&self) -> usize {
            0
        }

        fn heavy_atom_indices(&self) -> &[usize] {
            &self.heavy
        }

        fn evaluate_pose(&self, pose: &Pose) -> Result<PoseEvaluation, EvalError> {
            let call = self.calls.get() + 1;
            self.calls.set(call);
            if self.fail_at == Some(call) {
                return Err(EvalError::InvalidInput("fixture failure"));
            }
            (self.sample)(call, pose)
        }

        fn evaluate_pose_counted(&self, pose: &Pose) -> (Result<PoseEvaluation, EvalError>, bool) {
            if self.deny_first && self.calls.get() == 0 {
                self.calls.set(1);
                return (Err(EvalError::InvalidInput("denied")), false);
            }
            (self.evaluate_pose(pose), true)
        }
    }

    fn flat_evaluation(pose: &Pose) -> PoseEvaluation {
        PoseEvaluation {
            energy: PoseEnergy::default(),
            atom_coords: vec![pose.translation],
            param_gradient: vec![0.0; 6],
        }
    }

    fn probe() -> Probe {
        Probe {
            calls: Cell::new(0),
            heavy: vec![0],
            deny_first: false,
            fail_at: None,
            sample: |_, pose| Ok(flat_evaluation(pose)),
        }
    }

    fn small_config() -> AdaptiveSearchConfig {
        AdaptiveSearchConfig {
            num_chains: 1,
            max_evaluations: 4,
            full_local_evals: 1,
            rmsd_cutoff: 0.0,
            ..Default::default()
        }
    }

    fn bounds() -> SearchBoxBounds {
        SearchBoxBounds::new(Vec3::ZERO, Vec3::new(10.0, 10.0, 10.0)).unwrap()
    }

    #[test]
    fn zero_fast_budget_rejected_before_search() {
        let eval = probe();
        let cfg = AdaptiveSearchConfig {
            fast_local_evals: Some(0),
            ..small_config()
        };
        assert!(matches!(
            run_adaptive_search(&eval, &bounds(), &cfg, None::<Score>),
            Err(SearchError::InvalidConfig(_))
        ));
        assert_eq!(eval.calls.get(), 0);
    }

    #[test]
    fn rejects_invalid_configuration_before_work() {
        let eval = probe();
        let mut cfg = small_config();
        cfg.clash_filter_threshold = Some(-1.0);
        for invalid in [
            AdaptiveSearchConfig {
                num_chains: 0,
                ..cfg.clone()
            },
            AdaptiveSearchConfig {
                max_evaluations: 0,
                ..cfg.clone()
            },
            AdaptiveSearchConfig {
                num_chains: 5,
                ..cfg.clone()
            },
            AdaptiveSearchConfig {
                full_local_evals: 0,
                ..cfg.clone()
            },
            AdaptiveSearchConfig {
                mc_temperature: f64::NAN,
                ..cfg.clone()
            },
            AdaptiveSearchConfig {
                translation_step: f64::INFINITY,
                ..cfg.clone()
            },
            AdaptiveSearchConfig {
                clash_filter_threshold: Some(f64::NAN),
                ..cfg.clone()
            },
            AdaptiveSearchConfig {
                promotion_margin: f64::NAN,
                ..cfg.clone()
            },
            AdaptiveSearchConfig {
                num_modes: 0,
                ..cfg.clone()
            },
            AdaptiveSearchConfig {
                pool_modes: Some(0),
                ..cfg.clone()
            },
            AdaptiveSearchConfig {
                initial_torsions: Some(vec![vec![0.0]]),
                ..cfg.clone()
            },
        ] {
            assert!(run_adaptive_search(&eval, &bounds(), &invalid, None::<Score>).is_err());
            assert_eq!(eval.calls.get(), 0, "{invalid:?}");
        }
        cfg.local_opt.max_line_search_steps = 0;
        assert!(run_adaptive_search(&eval, &bounds(), &cfg, None::<Score>).is_err());
        assert_eq!(eval.calls.get(), 0);
    }

    #[test]
    fn denied_calls_stop_without_retry() {
        for screen in [None, Some(1.0)] {
            let eval = Probe {
                deny_first: true,
                ..probe()
            };
            let cfg = AdaptiveSearchConfig {
                clash_filter_threshold: screen,
                ..small_config()
            };
            assert!(run_adaptive_search(&eval, &bounds(), &cfg, None::<Score>).is_err());
            assert_eq!(eval.calls.get(), 1);
        }
    }

    #[test]
    fn nonfinite_trial_is_not_a_successful_local_solve() {
        let eval = Probe {
            sample: |call, pose| {
                let mut ev = flat_evaluation(pose);
                ev.param_gradient[0] = 1.0;
                if call == 2 {
                    ev.atom_coords[0].x = f64::INFINITY;
                }
                Ok(ev)
            },
            ..probe()
        };
        let cfg = AdaptiveSearchConfig {
            full_local_evals: 2,
            ..small_config()
        };
        assert!(run_adaptive_search(&eval, &bounds(), &cfg, None::<Score>).is_err());
        assert_eq!(eval.calls.get(), 2);
    }

    #[test]
    fn rejects_invalid_acceptance_parameters_before_work() {
        for mode in [
            AcceptanceMode::EmpiricalOnly { temperature: 0.0 },
            AcceptanceMode::Mixed {
                alpha: -0.1,
                temperature: 1.0,
            },
            AcceptanceMode::Mixed {
                alpha: 0.5,
                temperature: f64::INFINITY,
            },
        ] {
            let eval = probe();
            let cfg = AdaptiveSearchConfig {
                acceptance_mode: mode,
                ..small_config()
            };
            assert!(run_adaptive_search(
                &eval,
                &bounds(),
                &cfg,
                Some(|_: &[Vec3], _: PoseEnergy| 0.0)
            )
            .is_err());
            assert_eq!(eval.calls.get(), 0);
        }
    }

    #[test]
    fn rejects_missing_or_nonfinite_empirical_scores() {
        for mode in [
            AcceptanceMode::EmpiricalOnly { temperature: 1.0 },
            AcceptanceMode::Mixed {
                alpha: 0.5,
                temperature: 1.0,
            },
            AcceptanceMode::LateMixed {
                alpha: 0.0,
                after_evals: 1,
            },
        ] {
            let eval = probe();
            let cfg = AdaptiveSearchConfig {
                acceptance_mode: mode,
                ..small_config()
            };
            assert!(run_adaptive_search(&eval, &bounds(), &cfg, None::<Score>).is_err());
            assert_eq!(eval.calls.get(), 0);
            for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                assert!(run_adaptive_search(
                    &eval,
                    &bounds(),
                    &cfg,
                    Some(|_: &[Vec3], _: PoseEnergy| value)
                )
                .is_err());
            }
        }
    }

    #[test]
    fn errors_propagate_at_screen_fast_full_and_audit() {
        for (screen, fast, audit, fail_at) in [
            (None, None, 0, 1),
            (Some(1.0), None, 0, 1),
            (None, Some(1), 0, 1),
            (None, Some(1), 0, 2),
            (Some(-1.0), None, 1, 2),
        ] {
            let eval = Probe {
                fail_at: Some(fail_at),
                ..probe()
            };
            let cfg = AdaptiveSearchConfig {
                clash_filter_threshold: screen,
                fast_local_evals: fast,
                audit_clash_sample_every: audit,
                audit_reserve: audit,
                ..small_config()
            };
            assert_eq!(
                run_adaptive_search(&eval, &bounds(), &cfg, None::<Score>).unwrap_err(),
                SearchError::Evaluation(EvalError::InvalidInput("fixture failure"))
            );
            assert_eq!(eval.calls.get(), fail_at);
        }
    }

    #[test]
    fn rejects_nonfinite_screen_and_invalid_heavy_indices() {
        let cfg = AdaptiveSearchConfig {
            clash_filter_threshold: Some(1.0),
            ..small_config()
        };
        let eval = Probe {
            sample: |_, pose| {
                let mut ev = flat_evaluation(pose);
                ev.energy.intramolecular = f64::NAN;
                Ok(ev)
            },
            ..probe()
        };
        assert!(run_adaptive_search(&eval, &bounds(), &cfg, None::<Score>).is_err());
        assert_eq!(eval.calls.get(), 1);
        let eval = Probe {
            heavy: vec![0, 1],
            ..probe()
        };
        assert!(run_adaptive_search(&eval, &bounds(), &small_config(), None::<Score>).is_err());
        assert_eq!(eval.calls.get(), 1);
    }

    #[test]
    fn audits_obey_hard_cap_even_on_last_screen() {
        for limit in 1..=5 {
            let eval = probe();
            let cfg = AdaptiveSearchConfig {
                max_evaluations: limit,
                clash_filter_threshold: Some(-1.0),
                audit_clash_sample_every: 1,
                audit_reserve: limit / 2,
                ..small_config()
            };
            let result = run_adaptive_search(&eval, &bounds(), &cfg, None::<Score>).unwrap();
            assert_eq!(eval.calls.get(), limit);
            assert_eq!(result.telemetry.total_evaluations, limit);
            assert_eq!(result.telemetry.clash_audit_checked, limit / 2);
            assert_eq!(result.telemetry.clash_audit_evaluations, limit / 2);
            assert_eq!(
                result.telemetry.clash_audit_recovered_better_than_best, 0,
                "audit without an incumbent cannot be an improvement"
            );
            assert_eq!(result.telemetry.screen_evaluations, limit.div_ceil(2));
            assert_eq!(result.telemetry.full_evaluations, 0);
        }
    }

    #[test]
    fn fixed_audit_reserve_does_not_change_search_or_acceptance() {
        let mut cfg = AdaptiveSearchConfig {
            max_evaluations: 128,
            audit_reserve: 20,
            clash_filter_threshold: Some(0.0),
            ..small_config()
        };
        let run = |settings: &AdaptiveSearchConfig| {
            let eval = Probe {
                sample: |_, pose| {
                    let mut ev = flat_evaluation(pose);
                    // Alternate narrow allowed/blocked strips across the box.
                    ev.energy.search_objective = (pose.translation.x * 20.0).sin();
                    Ok(ev)
                },
                ..probe()
            };
            run_adaptive_search(&eval, &bounds(), settings, None::<Score>).unwrap()
        };
        let off = run(&cfg);
        cfg.audit_clash_sample_every = 1;
        let on = run(&cfg);
        assert_eq!(off.telemetry.clash_audit_evaluations, 0);
        assert!(on.telemetry.clash_audit_evaluations > 0);
        assert!(on.telemetry.total_evaluations <= 128);
        assert_eq!(on.telemetry.proposals_total, off.telemetry.proposals_total);
        assert_eq!(on.telemetry.accepted, off.telemetry.accepted);
        assert!(!on.candidates.is_empty());
        assert_eq!(on.candidates, off.candidates);
    }

    #[test]
    fn empirical_acceptance_never_relabels_the_grid_objective() {
        let cfg = AdaptiveSearchConfig {
            acceptance_mode: AcceptanceMode::EmpiricalOnly { temperature: 1.0 },
            ..small_config()
        };
        let result = run_adaptive_search(
            &probe(),
            &bounds(),
            &cfg,
            Some(|_: &[Vec3], _: PoseEnergy| -42.0),
        )
        .unwrap();
        assert!(!result.candidates.is_empty());
        for c in result.candidates {
            assert_eq!(c.energy.search_objective, 0.0);
        }
    }

    #[test]
    fn retention_only_scores_once_and_keeps_local_components() {
        let cfg = AdaptiveSearchConfig {
            retention_mode: RetentionMode::Empirical,
            ..small_config()
        };
        assert!(run_adaptive_search(&probe(), &bounds(), &cfg, None::<Score>).is_err());
        let mut calls = 0;
        let result = run_adaptive_search(
            &probe(),
            &bounds(),
            &cfg,
            Some(|_: &[Vec3], _: PoseEnergy| {
                calls += 1;
                -f64::from(calls)
            }),
        )
        .unwrap();
        assert_eq!(calls, 2);
        assert_eq!(result.telemetry.empirical_evaluations, 2);
        assert_eq!(result.retention_scores, [-2.0, -1.0]);
        assert_eq!(result.candidates[0].candidate_id, 2);
        assert_eq!(result.candidates[0].energy.search_objective, 0.0);
    }

    #[test]
    fn empirical_and_local_work_fit_one_cap() {
        let eval = probe();
        let callbacks = Cell::new(0);
        let cfg = AdaptiveSearchConfig {
            max_evaluations: 8,
            clash_filter_threshold: Some(1.0),
            fast_local_evals: Some(1),
            acceptance_mode: AcceptanceMode::EmpiricalOnly { temperature: 1.0 },
            ..small_config()
        };
        let res = run_adaptive_search(
            &eval,
            &bounds(),
            &cfg,
            Some(|_: &[Vec3], _: PoseEnergy| {
                callbacks.set(callbacks.get() + 1);
                0.0
            }),
        )
        .unwrap();
        let t = res.telemetry;
        assert_eq!(eval.calls.get() + callbacks.get(), cfg.max_evaluations);
        assert_eq!(t.total_evaluations, cfg.max_evaluations);
        assert_eq!(t.final_evaluations, 0);
        assert_eq!(
            (
                t.screen_evaluations,
                t.fast_evaluations,
                t.full_evaluations,
                t.empirical_evaluations
            ),
            (2, 2, 2, 2)
        );
    }

    #[test]
    fn retains_only_feasible_heavy_atoms_with_measured_violation() {
        let eval = Probe {
            sample: |call, pose| {
                let mut ev = flat_evaluation(pose);
                let excess = if call == 1 { 2.0 } else { 0.125 };
                ev.atom_coords = vec![Vec3::new(5.0 + excess, 0.0, 0.0), Vec3::new(30.0, 0.0, 0.0)];
                ev.energy.search_objective = -excess;
                Ok(ev)
            },
            ..probe()
        };
        let mut box_bounds = bounds();
        box_bounds.feasibility_tolerance_angstrom = 0.125;
        let res = run_adaptive_search(&eval, &box_bounds, &small_config(), None::<Score>).unwrap();
        assert_eq!(res.candidates.len(), 3);
        assert_eq!(res.telemetry.candidates_infeasible, 1);
        assert_eq!(res.best_energy.unwrap().search_objective, -0.125);
        assert!(res
            .candidates
            .iter()
            .all(|c| c.feasible && c.max_box_violation_angstrom == 0.125));
    }

    #[test]
    fn promoted_candidate_counts_both_local_passes() {
        let eval = probe();
        let cfg = AdaptiveSearchConfig {
            max_evaluations: 2,
            fast_local_evals: Some(1),
            ..small_config()
        };
        let res = run_adaptive_search(&eval, &bounds(), &cfg, None::<Score>).unwrap();
        assert_eq!(res.candidates.len(), 1);
        assert_eq!(res.candidates[0].local_evaluations, 2);
        assert_eq!(res.telemetry.fast_evaluations, 1);
        assert_eq!(res.telemetry.full_evaluations, 1);
    }

    #[test]
    fn reports_actual_local_truncation() {
        let eval = Probe {
            sample: |_, pose| {
                let mut ev = flat_evaluation(pose);
                ev.param_gradient[0] = 1.0;
                Ok(ev)
            },
            ..probe()
        };
        let res = run_adaptive_search(&eval, &bounds(), &small_config(), None::<Score>).unwrap();
        assert!(!res.candidates.is_empty());
        assert_eq!(res.telemetry.truncated_solves, res.telemetry.full_refined);
        assert_eq!(res.telemetry.failed_solves, 0);
        assert_eq!(
            res.telemetry.search_termination(),
            "search_budget_exhausted"
        );
        for c in res.candidates {
            assert_eq!(c.local_termination, LocalTermination::MaximumEvaluations);
            assert!(c.local_truncated);
        }
    }

    #[test]
    fn unspent_search_and_audit_credits_are_separate() {
        let cfg = AdaptiveSearchConfig {
            max_evaluations: 7,
            audit_reserve: 2,
            acceptance_mode: AcceptanceMode::EmpiricalOnly { temperature: 1.0 },
            ..small_config()
        };
        let result =
            run_adaptive_search(&probe(), &bounds(), &cfg, Some(|_: &[Vec3], _| 0.0)).unwrap();
        let t = result.telemetry;
        assert_eq!(t.total_evaluations, 4);
        assert_eq!(t.unused_search_evaluations, 1);
        assert_eq!(t.unused_audit_evaluations, 2);
        assert_eq!(t.search_termination(), "insufficient_proposal_credit");
    }

    #[test]
    fn archive_retains_best_512_with_stable_ties() {
        let eval = Probe {
            sample: |call, pose| {
                let mut ev = flat_evaluation(pose);
                ev.atom_coords = vec![Vec3::ZERO];
                ev.energy.search_objective = if call == 520 { -1.0 } else { 0.0 };
                Ok(ev)
            },
            ..probe()
        };
        let cfg = AdaptiveSearchConfig {
            max_evaluations: 520,
            num_modes: 520,
            ..small_config()
        };
        let res = run_adaptive_search(&eval, &bounds(), &cfg, None::<Score>).unwrap();
        assert_eq!(res.candidates.len(), 512);
        assert_eq!(res.telemetry.candidates_archived, 512);
        assert_eq!(res.candidates[0].candidate_id, 520);
        assert!(res.candidates[1..]
            .iter()
            .map(|c| c.candidate_id)
            .eq(1..=511));
        assert_eq!(res.telemetry.candidates_admitted, 513);
    }

    struct QuadraticEval {
        box_bounds: SearchBoxBounds,
        heavy: [usize; 1],
    }

    impl PoseSearchEvaluator for QuadraticEval {
        fn active_torsions(&self) -> usize {
            0
        }

        fn heavy_atom_indices(&self) -> &[usize] {
            &self.heavy
        }

        fn evaluate_pose(&self, pose: &Pose) -> Result<PoseEvaluation, fd_core::EvalError> {
            let d = pose.translation - self.box_bounds.center;
            let e = d.norm_sq() - 5.0;
            Ok(PoseEvaluation {
                energy: PoseEnergy {
                    intermolecular: e,
                    intramolecular: 0.0,
                    box_penalty: 0.0,
                    constraint_penalty: 0.0,
                    search_objective: e,
                },
                atom_coords: vec![pose.translation],
                param_gradient: vec![2.0 * d.x, 2.0 * d.y, 2.0 * d.z, 0.0, 0.0, 0.0],
            })
        }
    }

    #[test]
    fn adaptive_search_respects_budget_and_is_deterministic() {
        let bounds = SearchBoxBounds::new(Vec3::ZERO, Vec3::new(10.0, 10.0, 10.0)).unwrap();
        let eval = QuadraticEval {
            box_bounds: bounds,
            heavy: [0],
        };
        let cfg = AdaptiveSearchConfig {
            seed: 7,
            num_chains: 4,
            max_evaluations: 200,
            num_modes: 5,
            clash_filter_threshold: Some(15.0),
            audit_clash_sample_every: 2,
            fast_local_evals: Some(8),
            full_local_evals: 24,
            promotion_margin: 5.0,
            acceptance_mode: AcceptanceMode::Mixed {
                alpha: 0.5,
                temperature: 1.2,
            },
            ..AdaptiveSearchConfig::default()
        };
        let r1 = run_adaptive_search(
            &eval,
            &bounds,
            &cfg,
            Some(|_c: &[Vec3], e: PoseEnergy| e.search_objective),
        )
        .unwrap();
        let r2 = run_adaptive_search(
            &eval,
            &bounds,
            &cfg,
            Some(|_c: &[Vec3], e: PoseEnergy| e.search_objective),
        )
        .unwrap();
        assert!(r1.telemetry.total_evaluations <= cfg.max_evaluations);
        assert_eq!(r1.telemetry, r2.telemetry);
        assert_eq!(r1.candidates.len(), r2.candidates.len());
        assert!(r1.telemetry.fast_minimized > 0);
        assert!(r1.best_energy.unwrap().search_objective < -4.9);
    }

    #[test]
    fn late_acceptance_uses_consistent_incumbent_and_rejects_missing_scores() {
        let bounds = SearchBoxBounds::new(Vec3::ZERO, Vec3::new(10.0, 10.0, 10.0)).unwrap();
        let eval = QuadraticEval {
            box_bounds: bounds,
            heavy: [0],
        };
        let mut cfg = AdaptiveSearchConfig {
            num_chains: 3,
            max_evaluations: 300,
            full_local_evals: 3,
            acceptance_mode: AcceptanceMode::LateMixed {
                after_evals: 117,
                alpha: 1.0,
            },
            ..Default::default()
        };
        let run = |offset: f64| {
            run_adaptive_search(
                &eval,
                &bounds,
                &cfg,
                Some(move |_: &[Vec3], e: PoseEnergy| -e.search_objective + offset),
            )
        };
        assert!(run(f64::NAN).is_err());
        let a = run(0.0).unwrap();
        let b = run(500.0).unwrap();
        assert_eq!(a.telemetry, b.telemetry);
        assert!(a.telemetry.empirical_evaluations > 0);
        cfg.acceptance_mode = AcceptanceMode::LateMixed {
            after_evals: 117,
            alpha: 0.0,
        };
        let control = run_adaptive_search(
            &eval,
            &bounds,
            &cfg,
            Some(|_: &[Vec3], _: PoseEnergy| 1000.0),
        )
        .unwrap();
        cfg.acceptance_mode = AcceptanceMode::VinaOnly;
        // Match the grid work for this trajectory control. The late arm also
        // pays for its callbacks, even at zero empirical weight.
        cfg.max_evaluations = control.telemetry.full_evaluations;
        let vina =
            run_adaptive_search(&eval, &bounds, &cfg, None::<fn(&[Vec3], PoseEnergy) -> f64>)
                .unwrap();
        assert_eq!(control.candidates, vina.candidates);
        assert_eq!(control.telemetry.accepted, vina.telemetry.accepted);
    }

    #[test]
    fn torsion_bank_prefix_preserves_rounded_cutoffs_and_nonfinite_suffixes() {
        // With room for two rows, a rejected middle row must lose to the
        // distant last row. All three have distinct, ordered finite energies.
        for n in [1, 5, 6, 7, 8, 13, 32] {
            for angle in [
                0.0,
                f64::from_bits(1),
                1e-155,
                0.6,
                std::f64::consts::TAU - 0.3,
            ] {
                let mut test = vec![angle; n];
                test[n - 1] = -angle * 0.5;
                let sum: f64 = test
                    .iter()
                    .map(|v| {
                        let d = v.abs().min(std::f64::consts::TAU - v.abs());
                        d * d
                    })
                    .sum();
                let boundary = (sum / n as f64).sqrt();
                let input = [(0., vec![0.; n]), (1., test.clone()), (2., vec![3.; n])];
                for cutoff in [boundary.next_down(), boundary, boundary.next_up(), 0.6] {
                    let got = select_diverse_torsion_bank(&input, 2, cutoff);
                    assert_eq!(got[1], input[if boundary >= cutoff { 1 } else { 2 }].1);
                }
            }
        }
        let mut bad = vec![2.; 7];
        bad[6] = f64::NAN;
        let rows = [(0., vec![0.; 7]), (1., bad), (2., vec![1.; 7])];
        assert_eq!(select_diverse_torsion_bank(&rows, 2, 0.6)[1], rows[2].1);
        let mixed = [(0., vec![0.; 7]), (1., vec![2.; 6]), (2., vec![1.; 7])];
        assert_eq!(select_diverse_torsion_bank(&mixed, 2, 0.6)[1], mixed[2].1);
    }

    #[test]
    fn select_diverse_torsion_bank_picks_low_strain_diverse_and_backfills() {
        let cands = vec![
            (f64::NAN, vec![0.0, 0.0]),
            (2.0, vec![0.0, 0.0]),
            (2.1, vec![0.05, -0.05]), // near duplicate of (2.0)
            (2.5, vec![2.0, -2.0]),   // distinct
            (3.0, vec![-2.5, 2.5]),   // distinct (circular distance checked)
        ];
        let bank = select_diverse_torsion_bank(&cands, 3, 0.6);
        assert_eq!(bank.len(), 3);
        assert_eq!(bank[0], vec![0.0, 0.0]);
        assert_eq!(bank[1], vec![2.0, -2.0]);
        assert_eq!(bank[2], vec![-2.5, 2.5]);

        // Backfills cleanly when target_count exceeds diverse subset
        let bank4 = select_diverse_torsion_bank(&cands, 4, 0.6);
        assert_eq!(bank4.len(), 4);
        assert_eq!(bank4[3], vec![0.05, -0.05]);
    }

    #[test]
    fn adaptive_search_supports_wide_pool_and_initial_torsions() {
        struct MultiDofEval {
            box_bounds: SearchBoxBounds,
            heavy: [usize; 1],
        }
        impl PoseSearchEvaluator for MultiDofEval {
            fn active_torsions(&self) -> usize {
                2
            }
            fn heavy_atom_indices(&self) -> &[usize] {
                &self.heavy
            }
            fn evaluate_pose(&self, pose: &Pose) -> Result<PoseEvaluation, fd_core::EvalError> {
                let d = pose.translation - self.box_bounds.center;
                let t0 = pose.torsions[0];
                let t1 = pose.torsions[1];
                let e = d.norm_sq() + 0.5 * (t0 * t0 + t1 * t1) - 5.0;
                Ok(PoseEvaluation {
                    energy: PoseEnergy {
                        intermolecular: e,
                        intramolecular: 0.0,
                        box_penalty: 0.0,
                        constraint_penalty: 0.0,
                        search_objective: e,
                    },
                    atom_coords: vec![pose.translation],
                    param_gradient: vec![2.0 * d.x, 2.0 * d.y, 2.0 * d.z, 0.0, 0.0, 0.0, t0, t1],
                })
            }
        }
        let bounds = SearchBoxBounds::new(Vec3::ZERO, Vec3::new(10.0, 10.0, 10.0)).unwrap();
        let eval = MultiDofEval {
            box_bounds: bounds,
            heavy: [0],
        };
        let cfg = AdaptiveSearchConfig {
            seed: 11,
            num_chains: 4,
            max_evaluations: 240,
            num_modes: 3,
            pool_modes: Some(12),
            initial_torsions: Some(vec![vec![0.1, -0.1], vec![-0.2, 0.2]]),
            full_local_evals: 24,
            ..AdaptiveSearchConfig::default()
        };
        let res = run_adaptive_search(&eval, &bounds, &cfg, None::<fn(&[Vec3], PoseEnergy) -> f64>)
            .unwrap();
        assert!(res.telemetry.total_evaluations <= cfg.max_evaluations);
        assert!(res.candidates.len() <= 12);
        assert!(res.best_energy.unwrap().search_objective < -4.9);
    }
}
