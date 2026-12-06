//! CPU search runtime shared by the `dock`, `screen` and `research_api` entry
//! points: prepared grid/direct evaluators, heavy-atom selection and local
//! optimizer defaults. Keeping one copy means a capability or accounting change
//! cannot drift between the CLI and the typed API.

use std::cell::{Cell, RefCell};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicUsize, Ordering};

use fd_chem::{Element, PreparedMolecule};
use fd_core::geometry_metric::geometry_diagonal;
use fd_core::{EvalError, LocalChart, Objective, Pose, Vec3};
use fd_optim::geom_precond::{
    minimize_preconditioned_bfgs, minimize_preconditioned_lbfgs, DiagonalMetric,
};
use fd_optim::mc_search::{
    optimize_pose_local_counted, CountedLocalOptResult, LocalOptConfig, LocalOptOutcome,
    LocalOptWork, OptimizerVariant, PoseEnergy, PoseEvaluation, PoseSearchEvaluator,
    SearchBoxBounds, SearchConfig, SearchError,
};
use fd_optim::rmsd::DEFAULT_RMSD_CUTOFF_ANGSTROM;
use fd_optim::{BfgsOptions, LbfgsOptions, MAX_BFGS_DIMENSION};
use fd_scoring::{
    GridEvalScratch, MolecularSystem, PoseEvalView, PreparedDirectEvaluator, PreparedGridEvaluator,
    ReceptorGrid, RestraintSet, MAX_CPU_THREADS,
};

pub fn shift_pose_to_kinematics(system: &MolecularSystem, pose: &Pose) -> Pose {
    Pose {
        translation: pose.translation - system.kinematics.pivot_ref(),
        orientation: pose.orientation,
        torsions: pose.torsions.clone(),
    }
}

pub fn to_pose_evaluation(eval: fd_scoring::MolecularEvaluation) -> PoseEvaluation {
    let b = eval.breakdown;
    PoseEvaluation {
        energy: PoseEnergy {
            intermolecular: b.intermolecular,
            intramolecular: b.intramolecular,
            box_penalty: b.box_penalty,
            constraint_penalty: b.constraint_penalty,
            search_objective: b.search_objective,
        },
        atom_coords: eval.atom_coords,
        param_gradient: eval.param_gradient,
    }
}

/// Metropolis temperature `k_B T` of every CPU Monte Carlo search, kcal/mol.
pub const MC_TEMPERATURE_KCAL_MOL: f64 = 1.2;
/// Box tolerance for pose feasibility, angstrom.
pub const FEASIBILITY_BOX_TOLERANCE_ANGSTROM: f64 = 1e-3;

/// The search configuration fields shared by `dock`, `screen` and
/// `research_api`: box with feasibility tolerance, chain/proposal counts,
/// temperature, archive sizing and the RMSD cutoff. Callers add their own
/// seed-independent extras (RMSD metric, evaluation cap) afterwards.
pub fn base_search_config(
    mut bounds: SearchBoxBounds,
    seed: u64,
    ligand_identity_hash: u64,
    chains: usize,
    proposals_per_chain: usize,
    num_modes: usize,
) -> SearchConfig {
    bounds.feasibility_tolerance_angstrom = FEASIBILITY_BOX_TOLERANCE_ANGSTROM;
    let mut cfg = SearchConfig::new(bounds);
    cfg.seed = seed;
    cfg.ligand_identity_hash = ligand_identity_hash;
    cfg.num_chains = chains;
    cfg.proposals_per_chain = proposals_per_chain;
    cfg.temperature_energy = MC_TEMPERATURE_KCAL_MOL;
    cfg.archive_capacity = num_modes.max(64);
    cfg.archive_rmsd_cutoff = DEFAULT_RMSD_CUTOFF_ANGSTROM;
    cfg.energy_window = None;
    cfg.num_modes = num_modes;
    cfg
}

/// Indices of the non-hydrogen ligand atoms in prepared order; the shared
/// definition of the heavy-atom set used for RMSD and search by every CPU entry
/// point (`dock`, `screen`, `research_api`).
pub fn heavy_atom_indices(ligand: &PreparedMolecule) -> Vec<usize> {
    ligand
        .atoms
        .iter()
        .enumerate()
        .filter(|(_, a)| a.element != Element::H)
        .map(|(idx, _)| idx)
        .collect()
}

/// Local-optimizer budget and variant settings shared by every CPU entry point.
pub fn configure_local_opt(cfg: &mut SearchConfig, variant: OptimizerVariant, local_evals: usize) {
    cfg.local_opt.variant = variant;
    cfg.local_opt.max_evaluations = local_evals;
    cfg.local_opt.max_iterations = local_evals;
    if variant == OptimizerVariant::Opt03Adadelta {
        cfg.local_opt.adadelta_eps = 1e-3;
        cfg.local_opt.adadelta_max_step_norm = 0.5;
    }
}

/// `opt00` keeps a dense BFGS matrix. Check its DOF limit before allocating
/// a grid or optimizer workspace.
pub fn opt00_dof_exceeds_limit(variant: OptimizerVariant, torsions: usize) -> bool {
    variant == OptimizerVariant::Opt00Bfgs && torsions.saturating_add(6) > MAX_BFGS_DIMENSION
}

/// CPU [`ReceptorGrid`] adapter for [`fd_optim::mc_search::PoseSearchEvaluator`].
///
/// `mc_search` represents `pose.translation` directly as the world-frame root
/// anchor position inside the search box, whereas [`fd_core::MolecularKinematics`]
/// defines `pose.translation` as an offset from `pivot_ref()`. Subtracting
/// `pivot_ref()` preserves gradients (`d(t - c0)/dt = I`) and outputs true
/// receptor-frame coordinates.
pub struct CpuGridEvaluator<'a> {
    system: &'a MolecularSystem,
    grid: &'a ReceptorGrid,
    /// Validation hoisted out of the per-evaluation path. `None` when the
    /// system or grid fails validation: evaluations then take the checked path
    /// and report that error exactly as before.
    pub prepared: Option<PreparedGridEvaluator<'a>>,
    /// Opt-in distance restraints (WS18); they enter the search objective only.
    restraints: Option<&'a RestraintSet>,
    /// Opt-in diagonal geometric preconditioning of the local solves (WS10).
    precondition: bool,
    heavy_indices: &'a [usize],
    /// Evaluations executed so far, kept so a failed search still reports spent work.
    pub observed_evaluations: AtomicUsize,
    /// Energy-only batch evaluations (`evaluate_batch`) that failed or returned non-finite energy.
    pub failed_energy_only_evaluations: AtomicUsize,
    num_threads: usize,
}

thread_local! {
    /// Per-thread work buffers for the prepared CPU evaluators; search workers
    /// share one evaluator across threads.
    static CPU_EVAL_SCRATCH: RefCell<GridEvalScratch> = RefCell::new(GridEvalScratch::new());
}

struct CpuWorkerEvaluator<'a, E> {
    inner: &'a E,
    calls: &'a Cell<usize>,
}

impl<E: PoseSearchEvaluator> PoseSearchEvaluator for CpuWorkerEvaluator<'_, E> {
    fn active_torsions(&self) -> usize {
        self.inner.active_torsions()
    }

    fn heavy_atom_indices(&self) -> &[usize] {
        self.inner.heavy_atom_indices()
    }

    fn evaluate_pose(&self, pose: &Pose) -> Result<PoseEvaluation, EvalError> {
        self.calls.set(self.calls.get() + 1);
        self.inner.evaluate_pose(pose)
    }
}

#[derive(Clone, Default)]
struct CpuWorkerSlot {
    started: bool,
    calls: Cell<usize>,
    result: Option<CountedLocalOptResult>,
}

impl CpuWorkerSlot {
    fn optimize<E: PoseSearchEvaluator>(
        &mut self,
        evaluator: &E,
        solve: impl FnOnce(&CpuWorkerEvaluator<'_, E>) -> CountedLocalOptResult,
    ) {
        // The slot belongs to this start, and survives unwind until the worker joins.
        self.started = true;
        let evaluator = CpuWorkerEvaluator {
            inner: evaluator,
            calls: &self.calls,
        };
        self.result = Some(solve(&evaluator));
    }

    fn finish(self, worker_error: &SearchError) -> CountedLocalOptResult {
        match self.result {
            Some(result) => result,
            None if self.started => CountedLocalOptResult::indeterminate(
                worker_error.clone(),
                LocalOptWork::joint(self.calls.get()),
            ),
            None => {
                CountedLocalOptResult::complete(Err(worker_error.clone()), LocalOptWork::default())
            }
        }
    }
}

pub fn pose_evaluation_from_view(view: PoseEvalView<'_>) -> PoseEvaluation {
    let b = view.breakdown;
    PoseEvaluation {
        energy: PoseEnergy {
            intermolecular: b.intermolecular,
            intramolecular: b.intramolecular,
            box_penalty: b.box_penalty,
            constraint_penalty: b.constraint_penalty,
            search_objective: b.search_objective,
        },
        atom_coords: view.atom_coords.to_vec(),
        param_gradient: view.param_gradient.to_vec(),
    }
}

impl<'a> CpuGridEvaluator<'a> {
    /// Attach validated restraints. Evaluations then include `constraint_penalty`.
    pub fn with_restraints(mut self, restraints: &'a RestraintSet) -> Result<Self, EvalError> {
        restraints.validate(self.system)?;
        self.prepared = match self.prepared.take() {
            Some(prepared) => Some(prepared.with_restraints(restraints)?),
            None => None,
        };
        self.restraints = Some(restraints);
        Ok(self)
    }

    /// Solve each local optimization in diagonal geometry-scaled coordinates
    /// (`opt00`/`opt01` only; the caller validates the optimizer).
    pub fn with_diagonal_precondition(mut self) -> Self {
        self.precondition = true;
        self
    }

    fn optimize_one(
        &self,
        evaluator: &impl PoseSearchEvaluator,
        start: &Pose,
        config: &LocalOptConfig,
        budget: usize,
    ) -> CountedLocalOptResult {
        if self.precondition {
            optimize_pose_local_diagonal_counted(evaluator, self.system, start, config, budget)
        } else {
            optimize_pose_local_counted(evaluator, start, config, budget)
        }
    }

    /// Evaluations executed so far, including failed ones.
    pub fn evaluations(&self) -> usize {
        self.observed_evaluations.load(Ordering::Relaxed)
    }

    pub fn new(
        system: &'a MolecularSystem,
        grid: &'a ReceptorGrid,
        heavy_indices: &'a [usize],
        num_threads: usize,
    ) -> Self {
        Self {
            system,
            grid,
            prepared: PreparedGridEvaluator::new(system, grid).ok(),
            restraints: None,
            precondition: false,
            heavy_indices,
            observed_evaluations: AtomicUsize::new(0),
            failed_energy_only_evaluations: AtomicUsize::new(0),
            num_threads,
        }
    }
}

impl PoseSearchEvaluator for CpuGridEvaluator<'_> {
    fn active_torsions(&self) -> usize {
        self.system.kinematics.joints().len()
    }

    fn heavy_atom_indices(&self) -> &[usize] {
        self.heavy_indices
    }

    fn evaluate_pose(&self, pose: &Pose) -> Result<PoseEvaluation, EvalError> {
        self.observed_evaluations.fetch_add(1, Ordering::Relaxed);
        let shifted = shift_pose_to_kinematics(self.system, pose);
        match &self.prepared {
            Some(prepared) => CPU_EVAL_SCRATCH.with(|scratch| {
                let mut scratch = scratch.borrow_mut();
                let view = prepared.evaluate_pose_with_scratch(&shifted, &mut scratch)?;
                Ok(pose_evaluation_from_view(view))
            }),
            None => Ok(to_pose_evaluation(self.system.evaluate_grid_restrained(
                self.restraints,
                self.grid,
                &shifted,
            )?)),
        }
    }

    fn evaluate_batch(&self, poses: &[Pose]) -> Vec<Result<PoseEvaluation, EvalError>> {
        poses
            .iter()
            .map(|pose| {
                let res = self.evaluate_pose(pose);
                match &res {
                    Ok(ev) if ev.energy.is_finite() => {}
                    _ => {
                        self.failed_energy_only_evaluations
                            .fetch_add(1, Ordering::Relaxed);
                    }
                }
                res
            })
            .collect()
    }

    fn optimize_batch(
        &self,
        starts: &[Pose],
        config: &LocalOptConfig,
        max_evaluations_per_pose: &[usize],
    ) -> Result<Vec<Result<LocalOptOutcome, SearchError>>, SearchError> {
        let outcomes = self.optimize_batch_counted(starts, config, max_evaluations_per_pose)?;
        if let Some(interrupted) = outcomes.iter().find(|outcome| outcome.is_indeterminate()) {
            return Err(interrupted.result.as_ref().unwrap_err().clone());
        }
        Ok(outcomes.into_iter().map(|outcome| outcome.result).collect())
    }

    fn optimize_batch_counted(
        &self,
        starts: &[Pose],
        config: &LocalOptConfig,
        max_evaluations_per_pose: &[usize],
    ) -> Result<Vec<CountedLocalOptResult>, SearchError> {
        if starts.len() != max_evaluations_per_pose.len() {
            return Err(SearchError::InvalidConfig(
                "starts and max_evaluations_per_pose lengths must match",
            ));
        }
        let threads = self
            .num_threads
            .clamp(1, MAX_CPU_THREADS)
            .min(starts.len().max(1));
        if threads <= 1 || starts.len() <= 1 {
            return Ok(starts
                .iter()
                .zip(max_evaluations_per_pose)
                .map(|(start, &budget)| self.optimize_one(self, start, config, budget))
                .collect());
        }
        let worker_error = SearchError::InvalidConfig("CPU search worker thread panicked");
        let eval_chunk =
            |pose_chunk: &[Pose], budget_chunk: &[usize], slots: &mut [CpuWorkerSlot]| {
                for ((start, &budget), slot) in pose_chunk.iter().zip(budget_chunk).zip(slots) {
                    slot.optimize(self, |evaluator| {
                        self.optimize_one(evaluator, start, config, budget)
                    });
                }
            };
        let chunk_len = starts.len().div_ceil(threads);
        let mut slots = vec![CpuWorkerSlot::default(); starts.len()];
        let fallback = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(threads);
            let mut fallback = Vec::new();
            for (idx, ((pose_chunk, budget_chunk), slot_chunk)) in starts
                .chunks(chunk_len)
                .zip(max_evaluations_per_pose.chunks(chunk_len))
                .zip(slots.chunks_mut(chunk_len))
                .enumerate()
            {
                match std::thread::Builder::new().spawn_scoped(scope, move || {
                    eval_chunk(pose_chunk, budget_chunk, slot_chunk)
                }) {
                    Ok(handle) => handles.push(handle),
                    Err(_) => fallback.push(idx),
                }
            }
            for handle in handles {
                let _ = handle.join();
            }
            fallback
        });
        for idx in fallback {
            let first = idx * chunk_len;
            let range = first..(first + chunk_len).min(starts.len());
            eval_chunk(
                &starts[range.clone()],
                &max_evaluations_per_pose[range.clone()],
                &mut slots[range],
            );
        }
        Ok(slots
            .into_iter()
            .map(|slot| slot.finish(&worker_error))
            .collect())
    }
}

/// CPU exact direct-mode [`MolecularSystem`] adapter for [`PoseSearchEvaluator`].
pub struct CpuDirectEvaluator<'a> {
    system: &'a MolecularSystem,
    /// See [`CpuGridEvaluator::prepared`]; also bins receptor sites once.
    pub prepared: Option<PreparedDirectEvaluator<'a>>,
    heavy_indices: &'a [usize],
    pub observed_evaluations: Cell<usize>,
}

impl<'a> CpuDirectEvaluator<'a> {
    pub fn new(system: &'a MolecularSystem, heavy_indices: &'a [usize]) -> Self {
        Self {
            system,
            prepared: PreparedDirectEvaluator::new(system).ok(),
            heavy_indices,
            observed_evaluations: Cell::new(0),
        }
    }
}

impl PoseSearchEvaluator for CpuDirectEvaluator<'_> {
    fn active_torsions(&self) -> usize {
        self.system.kinematics.joints().len()
    }

    fn heavy_atom_indices(&self) -> &[usize] {
        self.heavy_indices
    }

    fn evaluate_pose(&self, pose: &Pose) -> Result<PoseEvaluation, EvalError> {
        self.observed_evaluations
            .set(self.observed_evaluations.get().saturating_add(1));
        let shifted = shift_pose_to_kinematics(self.system, pose);
        match &self.prepared {
            Some(prepared) => CPU_EVAL_SCRATCH.with(|scratch| {
                let mut scratch = scratch.borrow_mut();
                let view = prepared.evaluate_pose_with_scratch(&shifted, &mut scratch)?;
                Ok(pose_evaluation_from_view(view))
            }),
            None => Ok(to_pose_evaluation(self.system.evaluate_direct(&shifted)?)),
        }
    }
}

/// Damping added to the geometry diagonal so redundant DOFs stay finite.
const PRECONDITION_DAMPING: f64 = 1e-3;

/// Chart objective over the evaluator in the search's world frame.
struct WorldChartObjective<'a, E: PoseSearchEvaluator + ?Sized> {
    evaluator: &'a E,
    /// Chart based at the start pose expressed in the kinematics frame.
    chart: LocalChart,
    pivot: Vec3,
    calls: &'a Cell<usize>,
    rotation_chart_radius: f64,
    cache_limit: usize,
    /// Most recent evaluations with their chart points, bounded like
    /// `fd_optim`'s `FixedChartObjective`, so an accepted point survives
    /// rejected line-search trials (even ones with a lower raw energy).
    cache: RefCell<VecDeque<(Vec<f64>, PoseEvaluation)>>,
    /// Lowest-objective finite evaluation, checked after the cache.
    best: RefCell<Option<(Vec<f64>, PoseEvaluation)>>,
}

impl<E: PoseSearchEvaluator + ?Sized> WorldChartObjective<'_, E> {
    fn world_pose(&self, z: &[f64]) -> Result<Pose, EvalError> {
        if z.len() >= 6 {
            let radius = Vec3::new(z[3], z[4], z[5]).norm();
            if !radius.is_finite() || radius >= self.rotation_chart_radius {
                return Err(EvalError::OutOfDomain("rotation chart radius exceeded"));
            }
        }
        let mut pose = self.chart.pose_at(z)?;
        pose.translation = pose.translation + self.pivot;
        Ok(pose)
    }
}

impl<E: PoseSearchEvaluator + ?Sized> Objective for WorldChartObjective<'_, E> {
    fn dimension(&self) -> usize {
        self.chart.dimension()
    }

    fn evaluate(&self, z: &[f64], gradient: &mut [f64]) -> Result<f64, EvalError> {
        fd_core::validate_buffers(z, gradient, self.dimension())?;
        let pose = self.world_pose(z)?;
        let (result, started) = self.evaluator.evaluate_pose_counted(&pose);
        self.calls.set(self.calls.get() + usize::from(started));
        let evaluation = result?;
        self.chart
            .pullback_gradient(z, &evaluation.param_gradient, gradient)?;
        let objective = evaluation.energy.search_objective;
        let mut best = self.best.borrow_mut();
        if objective.is_finite()
            && best
                .as_ref()
                .is_none_or(|(_, b)| objective < b.energy.search_objective)
        {
            *best = Some((z.to_vec(), evaluation.clone()));
        }
        let mut cache = self.cache.borrow_mut();
        if cache.len() == self.cache_limit {
            cache.pop_front();
        }
        cache.push_back((z.to_vec(), evaluation));
        Ok(objective)
    }
}

/// Local optimization of one start pose in diagonal geometry-scaled
/// coordinates (`fd_optim::geom_precond`), for `opt00` (BFGS) and `opt01`
/// (L-BFGS). It reproduces the fixed-chart optimizer's contract (same chart,
/// budgets and outcome). `evaluations <= max_evaluations` always holds: the
/// accepted point's energy and coordinates come from the evaluation cache, and
/// only an uncached point costs one counted extra evaluation, never beyond the
/// budget.
pub fn optimize_pose_local_diagonal<E: PoseSearchEvaluator + ?Sized>(
    evaluator: &E,
    system: &MolecularSystem,
    start: &Pose,
    config: &LocalOptConfig,
    max_evaluations: usize,
) -> Result<LocalOptOutcome, SearchError> {
    optimize_pose_local_diagonal_counted(evaluator, system, start, config, max_evaluations).result
}

fn optimize_pose_local_diagonal_counted<E: PoseSearchEvaluator + ?Sized>(
    evaluator: &E,
    system: &MolecularSystem,
    start: &Pose,
    config: &LocalOptConfig,
    max_evaluations: usize,
) -> CountedLocalOptResult {
    let calls = Cell::new(0);
    let result = solve_local_diagonal(evaluator, system, start, config, max_evaluations, &calls);
    CountedLocalOptResult::complete(result, LocalOptWork::joint(calls.get()))
}

fn solve_local_diagonal<E: PoseSearchEvaluator + ?Sized>(
    evaluator: &E,
    system: &MolecularSystem,
    start: &Pose,
    config: &LocalOptConfig,
    max_evaluations: usize,
    calls: &Cell<usize>,
) -> Result<LocalOptOutcome, SearchError> {
    config.validate()?;
    if max_evaluations == 0 {
        return Err(SearchError::InvalidConfig(
            "max_evaluations budget must be positive",
        ));
    }
    start.validate()?;
    if start.torsions.len() != evaluator.active_torsions() {
        return Err(SearchError::EvaluatorMismatch(
            "start_pose torsion count disagrees with evaluator",
        ));
    }
    let pivot = system.kinematics.pivot_ref();
    let mut base = start.clone();
    base.translation = base.translation - pivot;
    let chart = LocalChart::new(base)?;
    let dim = chart.dimension();
    let zeros = vec![0.0; dim];
    let mut weights = vec![0.0; system.kinematics.reference_coords().len()];
    for &index in evaluator.heavy_atom_indices() {
        weights[index] = 1.0;
    }
    let diagonal = geometry_diagonal(
        &system.kinematics,
        &chart,
        &zeros,
        &weights,
        PRECONDITION_DAMPING,
    )?;
    let metric = DiagonalMetric::from_geometry(&diagonal)?;
    let objective = WorldChartObjective {
        evaluator,
        chart,
        pivot,
        calls,
        rotation_chart_radius: config.rotation_chart_radius,
        cache_limit: config.max_line_search_steps.saturating_add(4),
        cache: RefCell::new(VecDeque::new()),
        best: RefCell::new(None),
    };
    let result = match config.variant {
        OptimizerVariant::Opt00Bfgs => minimize_preconditioned_bfgs(
            &objective,
            &metric,
            &zeros,
            &BfgsOptions {
                max_iterations: config.max_iterations,
                max_evaluations,
                max_line_search_steps: config.max_line_search_steps,
                gradient_tolerance: config.gradient_tolerance,
                initial_step: config.initial_step,
                min_step: config.min_step,
                armijo_c1: config.armijo_c1,
                backtrack_factor: config.backtrack_factor,
            },
        )?,
        OptimizerVariant::Opt01Lbfgs => minimize_preconditioned_lbfgs(
            &objective,
            &metric,
            &zeros,
            &LbfgsOptions {
                history_size: config.lbfgs_history,
                max_iterations: config.max_iterations,
                max_evaluations,
                max_line_search_steps: config.max_line_search_steps,
                gradient_tolerance: config.gradient_tolerance,
                initial_step: config.initial_step,
                min_step: config.min_step,
                armijo_c1: config.armijo_c1,
                backtrack_factor: config.backtrack_factor,
            },
        )?,
        OptimizerVariant::Opt02CautiousLbfgs | OptimizerVariant::Opt03Adadelta => {
            return Err(SearchError::InvalidConfig(
                "diagonal preconditioning supports only opt00 and opt01",
            ))
        }
    };
    let pose = objective.world_pose(&result.point)?;
    let same = |z: &[f64]| {
        z.len() == result.point.len()
            && z.iter()
                .zip(&result.point)
                .all(|(a, b)| a.to_bits() == b.to_bits())
    };
    let cached = objective
        .cache
        .borrow()
        .iter()
        .rev()
        .find(|(z, _)| same(z))
        .map(|(_, evaluation)| evaluation.clone())
        .or_else(|| {
            objective
                .best
                .borrow()
                .as_ref()
                .filter(|(z, _)| same(z))
                .map(|(_, evaluation)| evaluation.clone())
        });
    let accepted = match cached {
        Some(evaluation) => evaluation,
        None if objective.calls.get() < max_evaluations => {
            let (result, started) = evaluator.evaluate_pose_counted(&pose);
            objective
                .calls
                .set(objective.calls.get() + usize::from(started));
            result?
        }
        None => {
            return Err(SearchError::EvaluatorMismatch(
                "accepted local-opt point missing from evaluation cache",
            ))
        }
    };
    Ok(LocalOptOutcome {
        pose,
        energy: accepted.energy,
        atom_coords: accepted.atom_coords,
        gradient_norm: result.gradient_norm,
        iterations: result.iterations,
        evaluations: objective.calls.get(),
        termination: result.termination.into(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_worker_panic_keeps_only_the_interrupted_starts_work() {
        struct InterruptedEvaluator {
            fail: bool,
        }

        impl PoseSearchEvaluator for InterruptedEvaluator {
            fn active_torsions(&self) -> usize {
                0
            }

            fn heavy_atom_indices(&self) -> &[usize] {
                &[0]
            }

            fn evaluate_pose(&self, pose: &Pose) -> Result<PoseEvaluation, EvalError> {
                assert!(!self.fail, "interrupted evaluation");
                Ok(PoseEvaluation {
                    energy: PoseEnergy::default(),
                    atom_coords: vec![pose.translation],
                    param_gradient: vec![0.0; 6],
                })
            }
        }

        let mut slots: [CpuWorkerSlot; 3] = Default::default();
        std::thread::scope(|scope| {
            let worker = scope.spawn(|| {
                let start = Pose::identity(0);
                let config = LocalOptConfig::default();
                for (slot, fail) in slots.iter_mut().zip([false, true, false]) {
                    slot.optimize(&InterruptedEvaluator { fail }, |evaluator| {
                        optimize_pose_local_counted(evaluator, &start, &config, 4)
                    });
                }
            });
            assert!(worker.join().is_err());
        });

        let error = SearchError::InvalidConfig("CPU search worker thread panicked");
        let [completed, interrupted, unstarted] = slots.map(|slot| slot.finish(&error));
        assert!(completed.result.is_ok());
        assert!(!completed.is_indeterminate());
        assert_eq!(completed.work, LocalOptWork::joint(1));
        assert!(interrupted.is_indeterminate());
        assert_eq!(interrupted.work, LocalOptWork::joint(1));
        assert_eq!(interrupted.result.unwrap_err(), error);
        assert!(!unstarted.is_indeterminate());
        assert_eq!(unstarted.work, LocalOptWork::default());
        assert_eq!(unstarted.result.unwrap_err(), error);
    }
}
