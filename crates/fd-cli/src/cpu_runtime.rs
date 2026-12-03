//! CPU search runtime shared by the `dock`, `screen` and `research_api` entry
//! points: prepared grid/direct evaluators, heavy-atom selection and local
//! optimizer defaults. Keeping one copy means a capability or accounting change
//! cannot drift between the CLI and the typed API.

use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicUsize, Ordering};

use fd_chem::{Element, PreparedMolecule};
use fd_core::{EvalError, Pose};
use fd_optim::mc_search::{
    optimize_pose_local, LocalOptConfig, LocalOptOutcome, OptimizerVariant, PoseEnergy,
    PoseEvaluation, PoseSearchEvaluator, SearchConfig, SearchError,
};
use fd_optim::MAX_BFGS_DIMENSION;
use fd_scoring::{
    GridEvalScratch, MolecularSystem, PoseEvalView, PreparedDirectEvaluator, PreparedGridEvaluator,
    ReceptorGrid, MAX_CPU_THREADS,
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

/// `opt00` keeps a dense BFGS matrix, so its DOF count is capped. Callers fail
/// closed with this check before any grid or workspace allocation.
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
            None => Ok(to_pose_evaluation(
                self.system.evaluate_grid(self.grid, &shifted)?,
            )),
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
                .map(|(start, &budget)| optimize_pose_local(self, start, config, budget))
                .collect());
        }
        type ChunkOutcomes = Vec<Result<LocalOptOutcome, SearchError>>;
        let eval_chunk = |pose_chunk: &[Pose], budget_chunk: &[usize]| -> ChunkOutcomes {
            pose_chunk
                .iter()
                .zip(budget_chunk)
                .map(|(start, &budget)| optimize_pose_local(self, start, config, budget))
                .collect()
        };
        let chunk_len = starts.len().div_ceil(threads);
        let num_chunks = starts.len().div_ceil(chunk_len);
        let chunks: Vec<Result<ChunkOutcomes, SearchError>> = std::thread::scope(|scope| {
            let mut slots: Vec<Option<Result<ChunkOutcomes, SearchError>>> =
                (0..num_chunks).map(|_| None).collect();
            let mut handles = Vec::with_capacity(num_chunks);
            for (idx, (pose_chunk, budget_chunk)) in starts
                .chunks(chunk_len)
                .zip(max_evaluations_per_pose.chunks(chunk_len))
                .enumerate()
            {
                match std::thread::Builder::new()
                    .spawn_scoped(scope, move || eval_chunk(pose_chunk, budget_chunk))
                {
                    Ok(handle) => handles.push((idx, handle)),
                    // Fall back serially on caller thread if OS refuses additional threads.
                    Err(_) => slots[idx] = Some(Ok(eval_chunk(pose_chunk, budget_chunk))),
                }
            }
            for (idx, handle) in handles {
                slots[idx] =
                    Some(handle.join().map_err(|_| {
                        SearchError::InvalidConfig("CPU search worker thread panicked")
                    }));
            }
            slots.into_iter().map(|slot| slot.unwrap()).collect()
        });
        let mut out = Vec::with_capacity(starts.len());
        for chunk in chunks {
            out.extend(chunk?);
        }
        Ok(out)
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
