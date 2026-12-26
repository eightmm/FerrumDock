//! CPU search runtime shared by the `dock`, `screen` and `research_api` entry
//! points: prepared grid/direct evaluators, heavy-atom selection and local
//! optimizer defaults. Keeping one copy means a capability or accounting change
//! cannot drift between the CLI and the typed API.

use std::cell::{Cell, RefCell};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicUsize, Ordering};

use fd_chem::{Element, PreparedMolecule};
use fd_core::geometry_metric::geometry_diagonal;
use fd_core::{wrap_angle_pi, EvalError, LocalChart, Objective, Pose, UnitQuaternion, Vec3};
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
    PreparedStericGridEvaluator, ReceptorGrid, RepulsionGrid, RestraintSet, MAX_CPU_THREADS,
};

/// Overrides for returned modes only. Omitted values inherit the search defaults.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct PoseSelectionOptions {
    pub rmsd_cutoff_angstrom: Option<f64>,
    pub energy_window_kcal_mol: Option<f64>,
}

impl PoseSelectionOptions {
    pub fn parse(values: &std::collections::BTreeMap<String, String>) -> Result<Self, String> {
        let number = |flag: &str| {
            values
                .get(flag)
                .map(|text| {
                    text.parse::<f64>()
                        .map_err(|_| format!("{flag} requires a finite number"))
                })
                .transpose()
        };
        let options = Self {
            rmsd_cutoff_angstrom: number("--rmsd-cutoff")?,
            energy_window_kcal_mol: number("--energy-window")?.map(|v| v + 0.0),
        };
        options.validate()?;
        Ok(options)
    }

    pub fn validate(self) -> Result<(), String> {
        if self
            .rmsd_cutoff_angstrom
            .is_some_and(|v| !v.is_finite() || v <= 0.0)
        {
            return Err("--rmsd-cutoff must be finite and positive".into());
        }
        if self
            .energy_window_kcal_mol
            .is_some_and(|v| !v.is_finite() || v < 0.0)
        {
            return Err("--energy-window must be finite and non-negative".into());
        }
        Ok(())
    }

    pub fn is_default(self) -> bool {
        self == Self::default()
    }

    // Public fields can be mutated after parsing, so canonicalize on read too.
    pub(crate) fn canonical_energy_window(self) -> Option<f64> {
        self.energy_window_kcal_mol.map(|v| v + 0.0)
    }

    pub fn apply(self, config: &mut SearchConfig) {
        config.final_rmsd_cutoff = self.rmsd_cutoff_angstrom;
        config.final_energy_window = self.canonical_energy_window();
    }

    pub fn metadata_json(self) -> String {
        let cutoff = self
            .rmsd_cutoff_angstrom
            .unwrap_or(DEFAULT_RMSD_CUTOFF_ANGSTROM);
        let window = self
            .canonical_energy_window()
            .map_or_else(|| "null".to_string(), |v| v.to_string());
        format!(
            r#"{{"rmsd_cutoff_angstrom":{cutoff},"energy_window_kcal_mol":{window},"energy_basis":"search_objective"}}"#
        )
    }
}

pub fn shift_pose_to_kinematics(system: &MolecularSystem, pose: &Pose) -> Pose {
    system.kinematics.world_pose_to_kinematics(pose)
}

pub fn shift_pose_from_kinematics(system: &MolecularSystem, pose: &Pose) -> Pose {
    system.kinematics.kinematics_pose_to_world(pose)
}

fn shift_pose_into(system: &MolecularSystem, pose: &Pose, out: &mut Pose) {
    system.kinematics.world_pose_to_kinematics_into(pose, out);
}

pub fn to_pose_evaluation(eval: fd_scoring::MolecularEvaluation) -> PoseEvaluation {
    PoseEvaluation {
        energy: eval.breakdown.into(),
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
    steric: Option<(PreparedStericGridEvaluator<'a>, f64)>,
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

struct CpuEvalScratch {
    grid: GridEvalScratch,
    shifted_pose: Pose,
}

impl CpuEvalScratch {
    fn new() -> Self {
        Self {
            grid: GridEvalScratch::new(),
            shifted_pose: Pose::identity(0),
        }
    }
}

thread_local! {
    /// Per-thread work buffers for the prepared CPU evaluators; search workers
    /// share one evaluator across threads.
    static CPU_EVAL_SCRATCH: RefCell<CpuEvalScratch> = RefCell::new(CpuEvalScratch::new());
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

    fn evaluate_pose_into_counted(
        &self,
        pose: &Pose,
        atom_coords: &mut Vec<Vec3>,
        param_gradient: &mut Vec<f64>,
    ) -> (Result<PoseEnergy, EvalError>, bool) {
        let prev = self.calls.get();
        self.calls.set(prev + 1);
        let (result, started) =
            self.inner
                .evaluate_pose_into_counted(pose, atom_coords, param_gradient);
        if !started {
            self.calls.set(prev);
        }
        (result, started)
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
    PoseEvaluation {
        energy: view.breakdown.into(),
        atom_coords: view.atom_coords.to_vec(),
        param_gradient: view.param_gradient.to_vec(),
    }
}

impl<'a> CpuGridEvaluator<'a> {
    /// Bind a fixed cooperative walker to the same reference grid, atom mapping
    /// and counted optimizer as ordinary MC. Never fall back to a hard solve.
    pub fn with_steric(
        mut self,
        repulsion: &'a RepulsionGrid,
        lambda: f64,
    ) -> Result<Self, EvalError> {
        if !fd_optim::search_strategy::REPLICA_LAMBDAS_V2.contains(&lambda)
            || self.restraints.is_some()
            || self.precondition
            || self.steric.is_some()
        {
            return Err(EvalError::InvalidInput("invalid cooperative walker"));
        }
        let hard = self.prepared.ok_or(EvalError::InvalidInput(
            "cooperative search requires a validated reference grid",
        ))?;
        self.steric = Some((PreparedStericGridEvaluator::new(hard, repulsion)?, lambda));
        Ok(self)
    }

    fn prepared_view<'s>(
        &self,
        shifted: &Pose,
        scratch: &'s mut GridEvalScratch,
    ) -> Result<PoseEvalView<'s>, EvalError> {
        if let Some((steric, lambda)) = &self.steric {
            return steric.evaluate_pose_with_scratch(shifted, *lambda, scratch);
        }
        self.prepared
            .as_ref()
            .ok_or(EvalError::InvalidInput("missing reference grid"))?
            .evaluate_pose_with_scratch(shifted, scratch)
    }

    /// Attach validated restraints. Evaluations then include `constraint_penalty`.
    pub fn with_restraints(mut self, restraints: &'a RestraintSet) -> Result<Self, EvalError> {
        if self.steric.is_some() {
            return Err(EvalError::InvalidInput(
                "cooperative search excludes restraints",
            ));
        }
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
            steric: None,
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
        if self.prepared.is_some() || self.steric.is_some() {
            CPU_EVAL_SCRATCH.with(|scratch| {
                let mut scratch = scratch.borrow_mut();
                let CpuEvalScratch { grid, shifted_pose } = &mut *scratch;
                shift_pose_into(self.system, pose, shifted_pose);
                let view = self.prepared_view(shifted_pose, grid)?;
                Ok(pose_evaluation_from_view(view))
            })
        } else {
            let shifted = shift_pose_to_kinematics(self.system, pose);
            Ok(to_pose_evaluation(self.system.evaluate_grid_restrained(
                self.restraints,
                self.grid,
                &shifted,
            )?))
        }
    }

    fn evaluate_pose_into_counted(
        &self,
        pose: &Pose,
        atom_coords: &mut Vec<Vec3>,
        param_gradient: &mut Vec<f64>,
    ) -> (Result<PoseEnergy, EvalError>, bool) {
        self.observed_evaluations.fetch_add(1, Ordering::Relaxed);
        let result = if self.prepared.is_some() || self.steric.is_some() {
            CPU_EVAL_SCRATCH.with(|scratch| {
                let mut scratch = scratch.borrow_mut();
                let CpuEvalScratch { grid, shifted_pose } = &mut *scratch;
                shift_pose_into(self.system, pose, shifted_pose);
                let view = self.prepared_view(shifted_pose, grid)?;
                atom_coords.clear();
                atom_coords.extend_from_slice(view.atom_coords);
                param_gradient.clear();
                param_gradient.extend_from_slice(view.param_gradient);
                Ok(PoseEnergy::from(view.breakdown))
            })
        } else {
            let shifted = shift_pose_to_kinematics(self.system, pose);
            self.system
                .evaluate_grid_restrained(self.restraints, self.grid, &shifted)
                .map(|eval| {
                    atom_coords.clear();
                    atom_coords.extend_from_slice(&eval.atom_coords);
                    param_gradient.clear();
                    param_gradient.extend_from_slice(&eval.param_gradient);
                    PoseEnergy::from(eval.breakdown)
                })
        };
        (result, true)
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
        if self.steric.is_some() && self.precondition {
            return Err(SearchError::InvalidConfig(
                "cooperative search does not support diagonal preconditioning",
            ));
        }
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
        match &self.prepared {
            Some(prepared) => CPU_EVAL_SCRATCH.with(|scratch| {
                let mut scratch = scratch.borrow_mut();
                let CpuEvalScratch { grid, shifted_pose } = &mut *scratch;
                shift_pose_into(self.system, pose, shifted_pose);
                let view = prepared.evaluate_pose_with_scratch(shifted_pose, grid)?;
                Ok(pose_evaluation_from_view(view))
            }),
            None => {
                let shifted = shift_pose_to_kinematics(self.system, pose);
                Ok(to_pose_evaluation(self.system.evaluate_direct(&shifted)?))
            }
        }
    }

    fn evaluate_pose_into_counted(
        &self,
        pose: &Pose,
        atom_coords: &mut Vec<Vec3>,
        param_gradient: &mut Vec<f64>,
    ) -> (Result<PoseEnergy, EvalError>, bool) {
        self.observed_evaluations
            .set(self.observed_evaluations.get().saturating_add(1));
        let result = match &self.prepared {
            Some(prepared) => CPU_EVAL_SCRATCH.with(|scratch| {
                let mut scratch = scratch.borrow_mut();
                let CpuEvalScratch { grid, shifted_pose } = &mut *scratch;
                shift_pose_into(self.system, pose, shifted_pose);
                let view = prepared.evaluate_pose_with_scratch(shifted_pose, grid)?;
                atom_coords.clear();
                atom_coords.extend_from_slice(view.atom_coords);
                param_gradient.clear();
                param_gradient.extend_from_slice(view.param_gradient);
                Ok(PoseEnergy::from(view.breakdown))
            }),
            None => {
                let shifted = shift_pose_to_kinematics(self.system, pose);
                self.system.evaluate_direct(&shifted).map(|eval| {
                    atom_coords.clear();
                    atom_coords.extend_from_slice(&eval.atom_coords);
                    param_gradient.clear();
                    param_gradient.extend_from_slice(&eval.param_gradient);
                    PoseEnergy::from(eval.breakdown)
                })
            }
        };
        (result, true)
    }
}

/// Damping added to the geometry diagonal so redundant DOFs stay finite.
const PRECONDITION_DAMPING: f64 = 1e-3;

type WorldCacheEntry = (Vec<f64>, PoseEnergy, Vec<Vec3>);

static WORLD_CHART_ZEROS: [f64; MAX_BFGS_DIMENSION] = [0.0; MAX_BFGS_DIMENSION];

struct WorldChartScratch {
    trial_pose: Pose,
    trial_coords: Vec<Vec3>,
    trial_param_grad: Vec<f64>,
    cache: VecDeque<WorldCacheEntry>,
    free_cache: Vec<WorldCacheEntry>,
    has_best: bool,
    best_entry: WorldCacheEntry,
}

impl Default for WorldChartScratch {
    fn default() -> Self {
        Self {
            trial_pose: Pose::identity(0),
            trial_coords: Vec::new(),
            trial_param_grad: Vec::new(),
            cache: VecDeque::new(),
            free_cache: Vec::new(),
            has_best: false,
            best_entry: (Vec::new(), PoseEnergy::default(), Vec::new()),
        }
    }
}

impl WorldChartScratch {
    fn reset_for_solve(&mut self) {
        while let Some(entry) = self.cache.pop_front() {
            self.free_cache.push(entry);
        }
        self.has_best = false;
    }
}

thread_local! {
    static WORLD_CHART_SCRATCH: RefCell<Option<WorldChartScratch>> = const { RefCell::new(None) };
    static DIAGONAL_WEIGHTS_SCRATCH: RefCell<Vec<f64>> = const { RefCell::new(Vec::new()) };
}

struct WorldChartScratchGuard {
    scratch: Option<WorldChartScratch>,
}

impl WorldChartScratchGuard {
    fn acquire() -> Self {
        let scratch = WORLD_CHART_SCRATCH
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

    fn get(&self) -> &WorldChartScratch {
        self.scratch
            .as_ref()
            .expect("WorldChartScratchGuard active until Drop")
    }

    fn get_mut(&mut self) -> &mut WorldChartScratch {
        self.scratch
            .as_mut()
            .expect("WorldChartScratchGuard active until Drop")
    }
}

impl Drop for WorldChartScratchGuard {
    fn drop(&mut self) {
        if let Some(mut scratch) = self.scratch.take() {
            scratch.reset_for_solve();
            let _ = WORLD_CHART_SCRATCH.try_with(|cell| {
                if let Ok(mut slot) = cell.try_borrow_mut() {
                    if slot.is_none() {
                        *slot = Some(scratch);
                    }
                }
            });
        }
    }
}

fn assign_world_cache_entry(
    dst: &mut WorldCacheEntry,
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

/// Chart objective over the evaluator in the search's world frame.
struct WorldChartObjective<'a, E: PoseSearchEvaluator + ?Sized> {
    evaluator: &'a E,
    /// Chart based at the start pose expressed in the kinematics frame.
    chart: LocalChart,
    pivot: Vec3,
    calls: &'a Cell<usize>,
    rotation_chart_radius: f64,
    cache_limit: usize,
    scratch: RefCell<WorldChartScratchGuard>,
}

impl<E: PoseSearchEvaluator + ?Sized> WorldChartObjective<'_, E> {
    fn write_world_pose(&self, z: &[f64], out: &mut Pose) -> Result<(), EvalError> {
        if z.len() >= 6 {
            let radius = Vec3::new(z[3], z[4], z[5]).norm();
            if !radius.is_finite() || radius >= self.rotation_chart_radius {
                return Err(EvalError::OutOfDomain("rotation chart radius exceeded"));
            }
        }
        let dim = self.chart.dimension();
        if z.len() != dim {
            return Err(EvalError::Dimension {
                expected: dim,
                actual: z.len(),
            });
        }
        if !z.iter().all(|v| v.is_finite()) {
            return Err(EvalError::NonFinite("chart coordinates"));
        }
        let phi = Vec3::new(z[3], z[4], z[5]);
        if phi.norm() >= LocalChart::ROTATION_RADIUS {
            return Err(EvalError::OutOfDomain(
                "chart rotation must have norm below pi",
            ));
        }
        let base = self.chart.base();
        out.torsions.clear();
        for (&base_t, &eta) in base.torsions.iter().zip(&z[6..]) {
            out.torsions.push(wrap_angle_pi(base_t + eta)?);
        }
        out.translation = base.translation + Vec3::new(z[0], z[1], z[2]);
        out.orientation = UnitQuaternion::from_rotation_vector(phi)?.mul(base.orientation);
        out.validate()?;
        out.translation = out.translation + self.pivot;
        Ok(())
    }

    fn world_pose(&self, z: &[f64]) -> Result<Pose, EvalError> {
        let mut pose = Pose::identity(0);
        pose.torsions.reserve(self.chart.base().torsions.len());
        self.write_world_pose(z, &mut pose)?;
        Ok(pose)
    }
}

impl<E: PoseSearchEvaluator + ?Sized> Objective for WorldChartObjective<'_, E> {
    fn dimension(&self) -> usize {
        self.chart.dimension()
    }

    fn evaluate(&self, z: &[f64], gradient: &mut [f64]) -> Result<f64, EvalError> {
        let dim = self.dimension();
        fd_core::validate_buffers(z, gradient, dim)?;
        let mut guard = self.scratch.borrow_mut();
        let scratch = guard.get_mut();
        self.write_world_pose(z, &mut scratch.trial_pose)?;
        let (result, started) = self.evaluator.evaluate_pose_into_counted(
            &scratch.trial_pose,
            &mut scratch.trial_coords,
            &mut scratch.trial_param_grad,
        );
        self.calls.set(self.calls.get() + usize::from(started));
        let energy = result?;
        self.chart
            .pullback_gradient(z, &scratch.trial_param_grad, gradient)?;
        let objective = energy.search_objective;
        if objective.is_finite()
            && (!scratch.has_best || objective < scratch.best_entry.1.search_objective)
        {
            assign_world_cache_entry(&mut scratch.best_entry, z, energy, &scratch.trial_coords);
            scratch.has_best = true;
        }
        if self.cache_limit > 0 {
            let mut entry = if scratch.cache.len() >= self.cache_limit {
                scratch.cache.pop_front().expect("non-empty cache")
            } else if let Some(recycled) = scratch.free_cache.pop() {
                recycled
            } else {
                (Vec::with_capacity(dim), energy, Vec::new())
            };
            assign_world_cache_entry(&mut entry, z, energy, &scratch.trial_coords);
            scratch.cache.push_back(entry);
        }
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
    let base = shift_pose_to_kinematics(system, start);
    let chart = LocalChart::new(base)?;
    let dim = chart.dimension();
    let zeros_fallback;
    let zeros: &[f64] = if dim <= MAX_BFGS_DIMENSION {
        &WORLD_CHART_ZEROS[..dim]
    } else {
        zeros_fallback = vec![0.0; dim];
        &zeros_fallback
    };
    let n_ref = system.kinematics.reference_coords().len();
    let diagonal = DIAGONAL_WEIGHTS_SCRATCH.with(|cell| {
        let mut weights = cell.borrow_mut();
        weights.clear();
        weights.resize(n_ref, 0.0);
        for &index in evaluator.heavy_atom_indices() {
            weights[index] = 1.0;
        }
        geometry_diagonal(
            &system.kinematics,
            &chart,
            zeros,
            &weights,
            PRECONDITION_DAMPING,
        )
    })?;
    let metric = DiagonalMetric::from_geometry(&diagonal)?;
    let objective = WorldChartObjective {
        evaluator,
        chart,
        pivot,
        calls,
        rotation_chart_radius: config.rotation_chart_radius,
        cache_limit: config.max_line_search_steps.saturating_add(4),
        scratch: RefCell::new(WorldChartScratchGuard::acquire()),
    };
    let result = match config.variant {
        OptimizerVariant::Opt00Bfgs => minimize_preconditioned_bfgs(
            &objective,
            &metric,
            zeros,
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
            zeros,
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
    let cached = {
        let guard = objective.scratch.borrow();
        let scratch = guard.get();
        scratch
            .cache
            .iter()
            .rev()
            .find(|(z, _, _)| same(z))
            .map(|(_, energy, coords)| (*energy, coords.clone()))
            .or_else(|| {
                scratch
                    .has_best
                    .then_some(&scratch.best_entry)
                    .filter(|(z, _, _)| same(z))
                    .map(|(_, energy, coords)| (*energy, coords.clone()))
            })
    };
    let (energy, atom_coords) = match cached {
        Some(pair) => pair,
        None if objective.calls.get() < max_evaluations => {
            let (result, started) = evaluator.evaluate_pose_counted(&pose);
            objective
                .calls
                .set(objective.calls.get() + usize::from(started));
            let eval = result?;
            (eval.energy, eval.atom_coords)
        }
        None => {
            return Err(SearchError::EvaluatorMismatch(
                "accepted local-opt point missing from evaluation cache",
            ))
        }
    };
    Ok(LocalOptOutcome {
        pose,
        energy,
        atom_coords,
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

    /// Reference pre-O1 evaluator: delegates ONLY via `evaluate_pose`, forcing
    /// `shift_pose_to_kinematics`, `pose_evaluation_from_view`, and the default
    /// `evaluate_pose_into_counted` fallback path.
    struct LegacyAllocatingGridEvaluator<'a> {
        system: &'a MolecularSystem,
        prepared: PreparedGridEvaluator<'a>,
        heavy_indices: &'a [usize],
        calls: AtomicUsize,
    }

    impl PoseSearchEvaluator for LegacyAllocatingGridEvaluator<'_> {
        fn active_torsions(&self) -> usize {
            self.system.kinematics.joints().len()
        }

        fn heavy_atom_indices(&self) -> &[usize] {
            self.heavy_indices
        }

        fn evaluate_pose(&self, pose: &Pose) -> Result<PoseEvaluation, EvalError> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            let shifted = shift_pose_to_kinematics(self.system, pose);
            CPU_EVAL_SCRATCH.with(|scratch| {
                let mut scratch = scratch.borrow_mut();
                let view = self
                    .prepared
                    .evaluate_pose_with_scratch(&shifted, &mut scratch.grid)?;
                Ok(pose_evaluation_from_view(view))
            })
        }
    }

    struct LegacyAllocatingDirectEvaluator<'a> {
        system: &'a MolecularSystem,
        prepared: PreparedDirectEvaluator<'a>,
        heavy_indices: &'a [usize],
        calls: Cell<usize>,
    }

    impl PoseSearchEvaluator for LegacyAllocatingDirectEvaluator<'_> {
        fn active_torsions(&self) -> usize {
            self.system.kinematics.joints().len()
        }

        fn heavy_atom_indices(&self) -> &[usize] {
            self.heavy_indices
        }

        fn evaluate_pose(&self, pose: &Pose) -> Result<PoseEvaluation, EvalError> {
            self.calls.set(self.calls.get().saturating_add(1));
            let shifted = shift_pose_to_kinematics(self.system, pose);
            CPU_EVAL_SCRATCH.with(|scratch| {
                let mut scratch = scratch.borrow_mut();
                let view = self
                    .prepared
                    .evaluate_pose_with_scratch(&shifted, &mut scratch.grid)?;
                Ok(pose_evaluation_from_view(view))
            })
        }
    }

    fn assert_pose_bit_exact(a: &Pose, b: &Pose) {
        assert_eq!(a.translation.x.to_bits(), b.translation.x.to_bits());
        assert_eq!(a.translation.y.to_bits(), b.translation.y.to_bits());
        assert_eq!(a.translation.z.to_bits(), b.translation.z.to_bits());
        assert_eq!(a.orientation.w().to_bits(), b.orientation.w().to_bits());
        assert_eq!(a.orientation.x().to_bits(), b.orientation.x().to_bits());
        assert_eq!(a.orientation.y().to_bits(), b.orientation.y().to_bits());
        assert_eq!(a.orientation.z().to_bits(), b.orientation.z().to_bits());
        assert_eq!(a.torsions.len(), b.torsions.len());
        for (ta, tb) in a.torsions.iter().zip(&b.torsions) {
            assert_eq!(ta.to_bits(), tb.to_bits());
        }
    }

    fn assert_energy_bit_exact(a: PoseEnergy, b: PoseEnergy) {
        assert_eq!(a.intermolecular.to_bits(), b.intermolecular.to_bits());
        assert_eq!(a.intramolecular.to_bits(), b.intramolecular.to_bits());
        assert_eq!(a.box_penalty.to_bits(), b.box_penalty.to_bits());
        assert_eq!(
            a.constraint_penalty.to_bits(),
            b.constraint_penalty.to_bits()
        );
        assert_eq!(a.search_objective.to_bits(), b.search_objective.to_bits());
    }

    fn assert_outcome_bit_exact(a: &LocalOptOutcome, b: &LocalOptOutcome) {
        assert_pose_bit_exact(&a.pose, &b.pose);
        assert_energy_bit_exact(a.energy, b.energy);
        assert_eq!(a.atom_coords.len(), b.atom_coords.len());
        for (ca, cb) in a.atom_coords.iter().zip(&b.atom_coords) {
            assert_eq!(ca.x.to_bits(), cb.x.to_bits());
            assert_eq!(ca.y.to_bits(), cb.y.to_bits());
            assert_eq!(ca.z.to_bits(), cb.z.to_bits());
        }
        assert_eq!(a.gradient_norm.to_bits(), b.gradient_norm.to_bits());
        assert_eq!(a.iterations, b.iterations);
        assert_eq!(a.evaluations, b.evaluations);
        assert_eq!(a.termination, b.termination);
    }

    #[test]
    fn scratch_reusing_evaluators_and_charts_are_bit_exact_with_legacy_path() {
        use fd_chem::{build_molecular_system, load_prepared_molecule};
        use fd_optim::mc_search::{run_mc_search, run_mc_search_batch};
        use fd_scoring::{SearchBox, VinaPairScorer};
        use std::path::PathBuf;

        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/pdb_complexes");
        for (name, center, size) in [
            (
                "3ptb",
                Vec3::new(-1.8555, 14.366, 16.748),
                Vec3::new(20.0, 20.0, 20.0),
            ),
            (
                "10gs",
                Vec3::new(10.414, 6.174, 27.5935),
                Vec3::new(20.328, 20.0, 20.0),
            ),
        ] {
            let dir = root.join(name);
            let receptor = load_prepared_molecule(&dir.join("receptor.fdmol")).unwrap();
            let ligand = load_prepared_molecule(&dir.join("ligand.fdmol")).unwrap();
            let search_box = SearchBox::new(center, size).unwrap();
            let system =
                build_molecular_system(&receptor, &ligand, search_box, VinaPairScorer::default())
                    .unwrap();
            let grid = ReceptorGrid::build(
                &system,
                &receptor.provenance.input_sha256,
                &receptor.provenance.typing_policy,
                0.5,
            )
            .unwrap();
            let heavy = heavy_atom_indices(&ligand);
            let fast_grid = CpuGridEvaluator::new(&system, &grid, &heavy, 2);
            let legacy_grid = LegacyAllocatingGridEvaluator {
                system: &system,
                prepared: PreparedGridEvaluator::new(&system, &grid).unwrap(),
                heavy_indices: &heavy,
                calls: AtomicUsize::new(0),
            };
            let fast_direct = CpuDirectEvaluator::new(&system, &heavy);
            let legacy_direct = LegacyAllocatingDirectEvaluator {
                system: &system,
                prepared: PreparedDirectEvaluator::new(&system).unwrap(),
                heavy_indices: &heavy,
                calls: Cell::new(0),
            };

            let start = Pose {
                translation: system.kinematics.pivot_ref() + Vec3::new(0.4, -0.3, 0.25),
                orientation: fd_core::UnitQuaternion::from_rotation_vector(Vec3::new(
                    0.15, -0.2, 0.1,
                ))
                .unwrap(),
                torsions: (0..ligand.active_torsion_count)
                    .map(|i| 0.2 * (i as f64 + 1.0))
                    .collect(),
            };

            // 1. Fixed-chart local optimization parity (grid + direct, Opt00 + Opt01).
            for variant in [OptimizerVariant::Opt00Bfgs, OptimizerVariant::Opt01Lbfgs] {
                let cfg = LocalOptConfig {
                    variant,
                    max_evaluations: 48,
                    max_iterations: 48,
                    ..LocalOptConfig::default()
                };

                let f_res = optimize_pose_local_counted(&fast_grid, &start, &cfg, 48);
                let l_res = optimize_pose_local_counted(&legacy_grid, &start, &cfg, 48);
                assert_eq!(f_res.work, l_res.work);
                assert_outcome_bit_exact(&f_res.result.unwrap(), &l_res.result.unwrap());

                let fd_res = optimize_pose_local_counted(&fast_direct, &start, &cfg, 32);
                let ld_res = optimize_pose_local_counted(&legacy_direct, &start, &cfg, 32);
                assert_eq!(fd_res.work, ld_res.work);
                assert_outcome_bit_exact(&fd_res.result.unwrap(), &ld_res.result.unwrap());

                // 2. Diagonal WorldChartObjective local optimization parity.
                let f_diag =
                    optimize_pose_local_diagonal(&fast_grid, &system, &start, &cfg, 48).unwrap();
                let l_diag =
                    optimize_pose_local_diagonal(&legacy_grid, &system, &start, &cfg, 48).unwrap();
                assert_outcome_bit_exact(&f_diag, &l_diag);
            }

            // 3. Full MC search + batched MC search parity (including multi-thread CpuGridEvaluator).
            let mut bounds = SearchBoxBounds::new(search_box.center, search_box.size).unwrap();
            bounds.feasibility_tolerance_angstrom = FEASIBILITY_BOX_TOLERANCE_ANGSTROM;
            let mut mc_cfg = base_search_config(bounds, 42, 0x1234_5678, 2, 4, 5);
            configure_local_opt(&mut mc_cfg, OptimizerVariant::Opt00Bfgs, 24);
            let fast_mc = run_mc_search(&fast_grid, &mc_cfg).unwrap();
            let legacy_mc = run_mc_search(&legacy_grid, &mc_cfg).unwrap();
            assert_eq!(fast_mc.accounting, legacy_mc.accounting);
            assert_eq!(fast_mc.stop_reason, legacy_mc.stop_reason);
            assert_eq!(fast_mc.candidates.len(), legacy_mc.candidates.len());
            for (fm, lm) in fast_mc.candidates.iter().zip(&legacy_mc.candidates) {
                assert_pose_bit_exact(&fm.pose, &lm.pose);
                assert_energy_bit_exact(fm.energy, lm.energy);
            }

            let mut mc_cfg2 = mc_cfg.clone();
            mc_cfg2.seed = 43;
            let batch_cfgs = [mc_cfg.clone(), mc_cfg2];
            let fast_batch = run_mc_search_batch(&fast_grid, &batch_cfgs, None).unwrap();
            let legacy_batch = run_mc_search_batch(&legacy_grid, &batch_cfgs, None).unwrap();
            assert_eq!(fast_batch.len(), legacy_batch.len());
            for (fb, lb) in fast_batch.iter().zip(&legacy_batch) {
                assert_eq!(fb.accounting, lb.accounting);
                assert_eq!(fb.candidates.len(), lb.candidates.len());
                for (fm, lm) in fb.candidates.iter().zip(&lb.candidates) {
                    assert_pose_bit_exact(&fm.pose, &lm.pose);
                    assert_energy_bit_exact(fm.energy, lm.energy);
                }
            }
            assert_eq!(
                fast_grid.evaluations(),
                legacy_grid.calls.load(Ordering::Relaxed)
            );
            assert_eq!(
                fast_direct.observed_evaluations.get(),
                legacy_direct.calls.get()
            );
        }
    }

    #[test]
    fn world_pose_conversions_restore_coords_gradients_and_box_across_four_complexes() {
        use fd_chem::{build_molecular_system, load_prepared_molecule};
        use fd_scoring::{SearchBox, VinaPairScorer};
        use std::fs;
        use std::path::PathBuf;

        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/pdb_complexes");
        let load_box = |path: &std::path::Path| -> SearchBox {
            let text = fs::read_to_string(path).unwrap();
            let nums = |key: &str| -> [f64; 3] {
                let start = text.find(key).unwrap();
                let lb = text[start..].find('[').unwrap() + start + 1;
                let rb = text[lb..].find(']').unwrap() + lb;
                let vals: Vec<f64> = text[lb..rb]
                    .split(',')
                    .map(|s| s.trim().parse::<f64>().unwrap())
                    .collect();
                [vals[0], vals[1], vals[2]]
            };
            let c = nums("\"center\"");
            let s = nums("\"size\"");
            SearchBox::new(Vec3::new(c[0], c[1], c[2]), Vec3::new(s[0], s[1], s[2])).unwrap()
        };

        for name in ["10gs", "1hsg", "1stp", "3ptb"] {
            let dir = root.join(name);
            let receptor = load_prepared_molecule(&dir.join("receptor.fdmol")).unwrap();
            let ligand = load_prepared_molecule(&dir.join("ligand.fdmol")).unwrap();
            let search_box = load_box(&dir.join("box.json"));
            let system =
                build_molecular_system(&receptor, &ligand, search_box, VinaPairScorer::default())
                    .unwrap();
            let grid = ReceptorGrid::build(
                &system,
                &receptor.provenance.input_sha256,
                &receptor.provenance.typing_policy,
                0.5,
            )
            .unwrap();
            let heavy = heavy_atom_indices(&ligand);
            let grid_eval = CpuGridEvaluator::new(&system, &grid, &heavy, 1);
            let direct_eval = CpuDirectEvaluator::new(&system, &heavy);
            let pivot = system.kinematics.pivot_ref();
            let n_tors = system.kinematics.joints().len();

            // 1. Crystal identity world pose restores exact reference coordinates with zero box penalty.
            let crystal_world = Pose {
                translation: pivot,
                orientation: UnitQuaternion::IDENTITY,
                torsions: vec![0.0; n_tors],
            };
            let crystal_kin = shift_pose_to_kinematics(&system, &crystal_world);
            assert_eq!(crystal_kin.translation, Vec3::ZERO);
            assert_eq!(
                shift_pose_from_kinematics(&system, &crystal_kin),
                crystal_world
            );
            let g_crys = grid_eval.evaluate_pose(&crystal_world).unwrap();
            let d_crys = direct_eval.evaluate_pose(&crystal_world).unwrap();
            assert_eq!(g_crys.atom_coords, system.kinematics.reference_coords());
            assert_eq!(d_crys.atom_coords, system.kinematics.reference_coords());
            assert_eq!(g_crys.energy.box_penalty, 0.0);
            assert_eq!(d_crys.energy.box_penalty, 0.0);

            // 2. Nonzero translation + rotation + torsion + boundary pose:
            //    world-frame round-trip and finite-difference gradient check.
            let max_x_offset = system
                .ligand_sites
                .iter()
                .map(|s| system.kinematics.reference_coords()[s.atom_index].x - pivot.x)
                .fold(f64::NEG_INFINITY, f64::max);
            let poses = [
                Pose {
                    translation: search_box.center + Vec3::new(0.45, -0.35, 0.25),
                    orientation: UnitQuaternion::from_rotation_vector(Vec3::new(0.30, -0.25, 0.20))
                        .unwrap(),
                    torsions: (0..n_tors)
                        .map(|i| wrap_angle_pi(0.18 * ((i % 4) as f64 - 1.5)).unwrap())
                        .collect(),
                },
                Pose {
                    translation: Vec3::new(
                        search_box.max_corner().x - max_x_offset + 0.4,
                        search_box.center.y,
                        search_box.center.z,
                    ),
                    orientation: UnitQuaternion::IDENTITY,
                    torsions: vec![0.0; n_tors],
                },
            ];
            let h = 1e-6;
            for (idx, pose) in poses.iter().enumerate() {
                let shifted = shift_pose_to_kinematics(&system, pose);
                let restored = shift_pose_from_kinematics(&system, &shifted);
                assert!((restored.translation - pose.translation).norm() < 1e-13);

                let ev_direct = direct_eval.evaluate_pose(pose).unwrap();
                let ev_grid = grid_eval.evaluate_pose(pose).unwrap();
                assert_eq!(ev_direct.atom_coords, ev_grid.atom_coords);
                if idx == 1 {
                    assert!(ev_direct.energy.box_penalty > 0.0);
                    assert!(ev_grid.energy.box_penalty > 0.0);
                }

                // Check world-frame tangent gradients against central finite differences.
                for d in 0..pose.dof() {
                    let mut dp = vec![0.0; pose.dof()];
                    dp[d] = h;
                    let mut dm = vec![0.0; pose.dof()];
                    dm[d] = -h;
                    let ep = direct_eval
                        .evaluate_pose(&pose.retract(&dp).unwrap())
                        .unwrap()
                        .energy
                        .search_objective;
                    let em = direct_eval
                        .evaluate_pose(&pose.retract(&dm).unwrap())
                        .unwrap()
                        .energy
                        .search_objective;
                    let fd = (ep - em) / (2.0 * h);
                    let an = ev_direct.param_gradient[d];
                    let abs = (an - fd).abs();
                    let rel = abs / an.abs().max(fd.abs()).max(1.0);
                    assert!(
                        abs <= 1e-5 || rel <= 1e-5,
                        "{name} pose {idx} dof {d}: analytic={an:.10e} fd={fd:.10e} abs={abs:.3e} rel={rel:.3e}"
                    );
                }
            }
        }
    }
}
