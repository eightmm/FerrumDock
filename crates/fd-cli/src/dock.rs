//! `ferrumdock dock` subcommand: validated CPU and CUDA Monte Carlo + local
//! minimization docking wired directly to [`fd_optim::mc_search`] and
//! [`fd_optim::rmsd`], with atomic run-directory output.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;
use std::time::Instant;

use fd_chem::{build_molecular_system, load_prepared_molecule, Element, PreparedMolecule};
use fd_core::{wrap_angle_pi, EvalError, Pose, UnitQuaternion, Vec3};
use fd_cuda::{
    CudaSession, FdGridHeaderF32, FdIntraPairU32, FdLocalOptAtomF32, FdVinaWeightsF32,
    GpuLocalOptWorkspace, GpuReceptorGrid, LocalOptLigandDesc, LocalOptOptions, LocalOptPoseF32,
    LocalOptTermination, TorsionJointDesc, FD_NO_XS_TYPE,
};
use fd_optim::mc_search::{
    run_mc_search, LocalOptConfig, LocalOptOutcome, LocalTermination, McSearchResult,
    OptimizerVariant, PoseEnergy, PoseEvaluation, PoseSearchEvaluator, SearchBoxBounds,
    SearchConfig, SearchError, SearchStopReason,
};
use fd_optim::rmsd::{direct_rmsd, DEFAULT_RMSD_CUTOFF_ANGSTROM};
use fd_optim::MAX_BFGS_DIMENSION;
use fd_scoring::{
    report_score, EnergyBreakdown, EvaluationMode, MolecularSystem, ReceptorGrid, ReportingMode,
    SearchBox, TorsionAccounting, VinaPairScorer, XsSiteTemplate, VINA_ROTATIONAL_WEIGHT,
    XS_TYPE_COUNT,
};

use crate::manifest::{
    check_output_dir_writable, format_manifest_json, format_scores_tsv, write_atomic_artifact,
    CudaExecutionSummary, EffortSummary, MoleculeInputSummary, RunManifestInput, RunStatus,
    TimingSummaryMs,
};
use crate::writer::{format_poses_pdbqt, format_poses_sdf, OutputMetadata, PoseOutputRecord};

const DEFAULT_SPACING: f64 = 0.375;
const DEFAULT_SEED: u64 = 0;
const DEFAULT_EXHAUSTIVENESS: usize = 8;
const DEFAULT_NUM_MODES: usize = 9;
const DEFAULT_MC_STEPS: usize = 16;
const DEFAULT_LOCAL_EVALS: usize = 128;
const DEFAULT_MC_TEMP_KCAL_MOL: f64 = 1.2;
const FEASIBILITY_BOX_TOLERANCE_ANGSTROM: f64 = 1e-3;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BackendKind {
    Cpu,
    Cuda,
}

impl BackendKind {
    fn as_str(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Cuda => "cuda",
        }
    }
}

struct DockArgs {
    receptor_path: String,
    ligand_path: String,
    out_dir: String,
    box_spec: BoxSpec,
    backend: BackendKind,
    device_ordinal: i32,
    seed: u64,
    exhaustiveness: usize,
    num_modes: usize,
    mc_steps: usize,
    local_evals: usize,
    optimizer: OptimizerVariant,
    spacing: f64,
    overwrite: bool,
}

enum BoxSpec {
    JsonFile(String),
    Explicit { center: Vec3, size: Vec3 },
}

fn usage_err(msg: impl Into<String>) -> (u8, String) {
    (2, msg.into())
}

fn exec_err(msg: impl std::fmt::Display) -> (u8, String) {
    (1, msg.to_string())
}

/// CPU [`ReceptorGrid`] adapter for [`fd_optim::mc_search::PoseSearchEvaluator`].
///
/// `mc_search` represents `pose.translation` directly as the world-frame root
/// anchor position inside the search box, whereas [`fd_core::MolecularKinematics`]
/// defines `pose.translation` as an offset from `pivot_ref()`. Subtracting
/// `pivot_ref()` preserves gradients (`d(t - c0)/dt = I`) and outputs true
/// receptor-frame coordinates.
struct CpuGridEvaluator<'a> {
    system: &'a MolecularSystem,
    grid: &'a ReceptorGrid,
    heavy_indices: &'a [usize],
}

impl PoseSearchEvaluator for CpuGridEvaluator<'_> {
    fn active_torsions(&self) -> usize {
        self.system.kinematics.joints().len()
    }

    fn heavy_atom_indices(&self) -> &[usize] {
        self.heavy_indices
    }

    fn evaluate_pose(&self, pose: &Pose) -> Result<PoseEvaluation, EvalError> {
        let shifted = Pose {
            translation: pose.translation - self.system.kinematics.pivot_ref(),
            orientation: pose.orientation,
            torsions: pose.torsions.clone(),
        };
        let eval = self.system.evaluate_grid(self.grid, &shifted)?;
        let b = eval.breakdown;
        Ok(PoseEvaluation {
            energy: PoseEnergy {
                intermolecular: b.intermolecular,
                intramolecular: b.intramolecular,
                box_penalty: b.box_penalty,
                constraint_penalty: b.constraint_penalty,
                search_objective: b.search_objective,
            },
            atom_coords: eval.atom_coords,
            param_gradient: eval.param_gradient,
        })
    }
}

/// CUDA batched fixed-chart BFGS evaluator backed by [`GpuReceptorGrid`] and
/// [`GpuLocalOptWorkspace`]. Never falls back to CPU execution.
struct GpuGridEvaluator<'a> {
    system: &'a MolecularSystem,
    gpu_grid: &'a GpuReceptorGrid,
    workspace: RefCell<GpuLocalOptWorkspace>,
    heavy_indices: &'a [usize],
    device_ordinal: i32,
    grid_upload_ms: f64,
    timing_acc: RefCell<Option<CudaExecutionSummary>>,
    last_error: RefCell<Option<String>>,
}

impl PoseSearchEvaluator for GpuGridEvaluator<'_> {
    fn active_torsions(&self) -> usize {
        self.system.kinematics.joints().len()
    }

    fn heavy_atom_indices(&self) -> &[usize] {
        self.heavy_indices
    }

    fn evaluate_pose(&self, _pose: &Pose) -> Result<PoseEvaluation, EvalError> {
        Err(EvalError::InvalidInput(
            "GpuGridEvaluator executes batched local solves via optimize_batch",
        ))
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
        if starts.is_empty() {
            return Ok(Vec::new());
        }
        if config.variant != OptimizerVariant::Opt00Bfgs {
            return Err(SearchError::InvalidConfig(
                "CUDA local optimization supports only opt00 (BFGS)",
            ));
        }

        // Group batch indices by evaluation budget so unequal chain quotas stay exact.
        let mut by_budget: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for (idx, &budget) in max_evaluations_per_pose.iter().enumerate() {
            if budget == 0 {
                return Err(SearchError::InvalidConfig(
                    "max_evaluations budget must be positive",
                ));
            }
            by_budget.entry(budget).or_default().push(idx);
        }

        let pivot = self.system.kinematics.pivot_ref();
        let num_atoms = self.system.kinematics.reference_coords().len();
        let mut outcomes: Vec<Option<Result<LocalOptOutcome, SearchError>>> =
            (0..starts.len()).map(|_| None).collect();

        for (budget, indices) in by_budget {
            let max_iterations = u32::try_from(config.max_iterations)
                .map_err(|_| SearchError::InvalidConfig("max_iterations exceeds u32"))?;
            let max_evaluations = u32::try_from(budget)
                .map_err(|_| SearchError::InvalidConfig("max_evaluations exceeds u32"))?;
            let max_line_search_steps = u32::try_from(config.max_line_search_steps)
                .map_err(|_| SearchError::InvalidConfig("max_line_search_steps exceeds u32"))?;

            let initial_step = (config.initial_step as f32).max(1e-6);
            let min_step = (config.min_step as f32).max(1e-10).min(initial_step);
            let gpu_opts = LocalOptOptions {
                max_iterations,
                max_evaluations,
                max_line_search_steps,
                gradient_tolerance: (config.gradient_tolerance as f32).max(1e-7),
                initial_step,
                min_step,
                armijo_c1: config.armijo_c1 as f32,
                backtrack_factor: config.backtrack_factor as f32,
                max_chart_rotation_rad: (config.rotation_chart_radius as f32).min(3.13),
            };
            if let Err(err) = gpu_opts.validate() {
                *self.last_error.borrow_mut() = Some(err.to_string());
                return Err(SearchError::InvalidConfig(
                    "CUDA local optimizer options invalid",
                ));
            }

            let mut gpu_starts = Vec::with_capacity(indices.len());
            for &idx in &indices {
                let start = &starts[idx];
                start.validate()?;
                if start.torsions.len() != self.active_torsions() {
                    return Err(SearchError::EvaluatorMismatch(
                        "start pose torsion count disagrees with evaluator",
                    ));
                }
                let offset = start.translation - pivot;
                let q = start.orientation.canonicalize();
                gpu_starts.push(LocalOptPoseF32 {
                    translation: [offset.x as f32, offset.y as f32, offset.z as f32],
                    orientation: [q.w() as f32, q.x() as f32, q.y() as f32, q.z() as f32],
                    torsions: start.torsions.iter().map(|&t| t as f32).collect(),
                });
            }

            let batch_res = self
                .workspace
                .borrow_mut()
                .minimize_batch(self.gpu_grid, &gpu_starts, gpu_opts)
                .map_err(|err| {
                    *self.last_error.borrow_mut() = Some(err.to_string());
                    SearchError::Evaluation(EvalError::InvalidInput(
                        "CUDA minimize_batch execution failed",
                    ))
                })?;

            {
                let t = &batch_res.timing;
                let mut acc = self.timing_acc.borrow_mut();
                match acc.as_mut() {
                    Some(summary) => {
                        summary.batches_executed += 1;
                        summary.htod_ms += t.htod_ms;
                        summary.kernel_ms += t.kernel_ms;
                        summary.dtoh_ms += t.dtoh_ms;
                    }
                    None => {
                        *acc = Some(CudaExecutionSummary {
                            device_ordinal: self.device_ordinal,
                            device_name: t.device_name.clone(),
                            driver_version: t.driver_version,
                            compute_capability: t.compute_capability,
                            ptx_source: t.ptx_source.to_owned(),
                            batches_executed: 1,
                            grid_upload_ms: self.grid_upload_ms,
                            htod_ms: t.htod_ms,
                            kernel_ms: t.kernel_ms,
                            dtoh_ms: t.dtoh_ms,
                        });
                    }
                }
            }

            if batch_res.results.len() != indices.len() {
                return Err(SearchError::EvaluatorMismatch(
                    "CUDA minimize_batch returned mismatched result count",
                ));
            }

            for (orig_idx, gpu_out) in indices.into_iter().zip(batch_res.results) {
                let outcome = (|| -> Result<LocalOptOutcome, SearchError> {
                    let offset = Vec3::new(
                        f64::from(gpu_out.pose.translation[0]),
                        f64::from(gpu_out.pose.translation[1]),
                        f64::from(gpu_out.pose.translation[2]),
                    );
                    let orientation = UnitQuaternion::new_normalized(
                        f64::from(gpu_out.pose.orientation[0]),
                        f64::from(gpu_out.pose.orientation[1]),
                        f64::from(gpu_out.pose.orientation[2]),
                        f64::from(gpu_out.pose.orientation[3]),
                    )?
                    .canonicalize();
                    let torsions = gpu_out
                        .pose
                        .torsions
                        .iter()
                        .map(|&t| wrap_angle_pi(f64::from(t)))
                        .collect::<Result<Vec<_>, _>>()?;

                    let kinematics_pose = Pose {
                        translation: offset,
                        orientation,
                        torsions: torsions.clone(),
                    };
                    let mut atom_coords = vec![Vec3::ZERO; num_atoms];
                    self.system
                        .kinematics
                        .apply_pose(&kinematics_pose, &mut atom_coords)?;

                    let world_pose = Pose {
                        translation: offset + pivot,
                        orientation,
                        torsions,
                    };
                    let termination = match gpu_out.termination {
                        LocalOptTermination::GradientConverged => {
                            LocalTermination::GradientConverged
                        }
                        LocalOptTermination::BestStateNotConverged => {
                            LocalTermination::BestStateNotConverged
                        }
                        LocalOptTermination::MaximumIterations => {
                            LocalTermination::MaximumIterations
                        }
                        LocalOptTermination::MaximumEvaluations => {
                            LocalTermination::MaximumEvaluations
                        }
                        LocalOptTermination::LineSearchFailed
                        | LocalOptTermination::NumericalFailure => {
                            LocalTermination::LineSearchFailed
                        }
                    };
                    Ok(LocalOptOutcome {
                        pose: world_pose,
                        energy: PoseEnergy {
                            intermolecular: f64::from(gpu_out.inter_energy),
                            intramolecular: f64::from(gpu_out.intra_energy),
                            box_penalty: f64::from(gpu_out.box_penalty),
                            constraint_penalty: 0.0,
                            search_objective: f64::from(gpu_out.total_energy),
                        },
                        atom_coords,
                        gradient_norm: f64::from(gpu_out.gradient_norm),
                        iterations: gpu_out.iterations as usize,
                        evaluations: gpu_out.evaluations as usize,
                        termination,
                    })
                })();
                outcomes[orig_idx] = Some(outcome);
            }
        }

        Ok(outcomes
            .into_iter()
            .map(|entry| entry.expect("all batch entries populated"))
            .collect())
    }
}

/// Entry point for `ferrumdock dock`.
pub fn run(args: &[String]) -> Result<(), (u8, String)> {
    let total_start = Instant::now();
    let cfg = parse_dock_args(args)?;

    let out_dir = Path::new(&cfg.out_dir);
    check_output_dir_writable(
        out_dir,
        &["poses.pdbqt", "poses.sdf", "scores.tsv", "manifest.json"],
        cfg.overwrite,
    )
    .map_err(|e| usage_err(e.to_string()))?;

    // For CUDA, verify device/driver availability before reading large inputs or
    // building receptor grids, and never fall back to CPU on failure.
    let cuda_session = match cfg.backend {
        BackendKind::Cpu => None,
        BackendKind::Cuda => Some(CudaSession::new(cfg.device_ordinal).map_err(|err| {
            exec_err(format!(
                "CUDA backend initialization failed on device {}: {err} (CPU fallback is disabled)",
                cfg.device_ordinal
            ))
        })?),
    };

    let receptor_bytes = fs::read(&cfg.receptor_path)
        .map_err(|e| exec_err(format!("cannot read {}: {e}", cfg.receptor_path)))?;
    let ligand_bytes = fs::read(&cfg.ligand_path)
        .map_err(|e| exec_err(format!("cannot read {}: {e}", cfg.ligand_path)))?;
    let receptor = load_prepared_molecule(Path::new(&cfg.receptor_path))
        .map_err(|e| usage_err(format!("{}: {e}", cfg.receptor_path)))?;
    let ligand = load_prepared_molecule(Path::new(&cfg.ligand_path))
        .map_err(|e| usage_err(format!("{}: {e}", cfg.ligand_path)))?;

    let (search_box, box_source) = match &cfg.box_spec {
        BoxSpec::JsonFile(path) => (load_box_json(path)?, "box-json".to_owned()),
        BoxSpec::Explicit { center, size } => (
            SearchBox::new(*center, *size).map_err(|e| usage_err(format!("invalid box: {e}")))?,
            "cli-flags".to_owned(),
        ),
    };

    let system = build_molecular_system(&receptor, &ligand, search_box, VinaPairScorer::default())
        .map_err(|e| usage_err(format!("cannot construct molecular system: {e}")))?;
    if cfg.optimizer == OptimizerVariant::Opt00Bfgs
        && (6 + ligand.active_torsion_count) > MAX_BFGS_DIMENSION
    {
        return Err(usage_err(format!(
            "ligand DOF {} exceeds opt00 full-BFGS limit {MAX_BFGS_DIMENSION}; use --optimizer opt01|opt02|opt03",
            6 + ligand.active_torsion_count
        )));
    }

    let heavy_indices: Vec<usize> = ligand
        .atoms
        .iter()
        .enumerate()
        .filter(|(_, a)| a.element != Element::H)
        .map(|(idx, _)| idx)
        .collect();
    if heavy_indices.is_empty() {
        return Err(usage_err("ligand contains no heavy atoms"));
    }

    let mut box_bounds = SearchBoxBounds::new(search_box.center, search_box.size)
        .map_err(|e| usage_err(format!("invalid search box: {e}")))?;
    box_bounds.feasibility_tolerance_angstrom = FEASIBILITY_BOX_TOLERANCE_ANGSTROM;
    let ligand_hash = u64::from_str_radix(&ligand.provenance.input_sha256[..16], 16).unwrap_or(0);

    let mut search_cfg = SearchConfig::new(box_bounds);
    search_cfg.seed = cfg.seed;
    search_cfg.ligand_identity_hash = ligand_hash;
    search_cfg.num_chains = cfg.exhaustiveness;
    search_cfg.proposals_per_chain = cfg.mc_steps;
    search_cfg.temperature_energy = DEFAULT_MC_TEMP_KCAL_MOL;
    search_cfg.archive_capacity = cfg.num_modes.max(64);
    search_cfg.archive_rmsd_cutoff = DEFAULT_RMSD_CUTOFF_ANGSTROM;
    search_cfg.energy_window = None;
    search_cfg.num_modes = cfg.num_modes;
    search_cfg.local_opt.variant = cfg.optimizer;
    search_cfg.local_opt.max_evaluations = cfg.local_evals;
    search_cfg.local_opt.max_iterations = cfg.local_evals;
    if cfg.optimizer == OptimizerVariant::Opt03Adadelta {
        search_cfg.local_opt.adadelta_eps = 1e-3;
        search_cfg.local_opt.adadelta_max_step_norm = 0.5;
    }

    let (grid_nodes, grid_build_ms, search_ms, search, cuda_exec) = match cuda_session {
        None => {
            let grid_start = Instant::now();
            let grid = ReceptorGrid::build(
                &system,
                &receptor.provenance.input_sha256,
                &receptor.provenance.typing_policy,
                cfg.spacing,
            )
            .map_err(|e| exec_err(format!("grid build failed: {e}")))?;
            let grid_build_ms = grid_start.elapsed().as_secs_f64() * 1000.0;

            let evaluator = CpuGridEvaluator {
                system: &system,
                grid: &grid,
                heavy_indices: &heavy_indices,
            };
            let search_start = Instant::now();
            let search = run_mc_search(&evaluator, &search_cfg)
                .map_err(|e| exec_err(format!("MC search failed: {e}")))?;
            let search_ms = search_start.elapsed().as_secs_f64() * 1000.0;
            (grid.node_counts(), grid_build_ms, search_ms, search, None)
        }
        Some(session) => run_cuda_search(
            &session,
            &system,
            &ligand,
            &heavy_indices,
            &search_cfg,
            &cfg,
        )?,
    };

    let receptor_summary = MoleculeInputSummary::from_prepared(
        &cfg.receptor_path,
        &receptor_bytes,
        &receptor,
        system.receptor_sites.len(),
    );
    let ligand_summary = MoleculeInputSummary::from_prepared(
        &cfg.ligand_path,
        &ligand_bytes,
        &ligand,
        system.ligand_sites.len(),
    );

    let acc = &search.accounting;
    let total_local_solves = acc.init_attempts + acc.proposals_attempted;
    let failed_local_solves = acc.proposals_rejected_local_failure
        + acc.init_attempts.saturating_sub(acc.chains_initialized);
    let truncated_local_solves = acc.proposals_truncated_local;
    let converged_local_solves =
        total_local_solves.saturating_sub(truncated_local_solves + failed_local_solves);

    if search.candidates.is_empty()
        || matches!(
            search.stop_reason,
            SearchStopReason::NoFeasiblePoses | SearchStopReason::AllChainsFailedInitialization
        )
    {
        let write_start = Instant::now();
        let empty_poses: Vec<PoseOutputRecord> = Vec::new();
        let tsv = format_scores_tsv(&empty_poses, cfg.optimizer.as_str()).map_err(exec_err)?;
        let scores_art = write_atomic_artifact(out_dir, "scores.tsv", "tsv", tsv.as_bytes())
            .map_err(exec_err)?;
        let write_ms = write_start.elapsed().as_secs_f64() * 1000.0;
        let total_ms = total_start.elapsed().as_secs_f64() * 1000.0;

        let manifest_text = format_manifest_json(&RunManifestInput {
            status: RunStatus::NoValidPose,
            exit_code: 1,
            backend: cfg.backend.as_str().to_owned(),
            optimizer: cfg.optimizer.as_str().to_owned(),
            seed: cfg.seed,
            spacing_angstrom: cfg.spacing,
            grid_nodes,
            search_box,
            box_source,
            local_max_evaluations: cfg.local_evals,
            rmsd_cutoff_angstrom: DEFAULT_RMSD_CUTOFF_ANGSTROM,
            mc_temperature_kcal_mol: DEFAULT_MC_TEMP_KCAL_MOL,
            receptor: receptor_summary,
            ligand: ligand_summary,
            effort: EffortSummary {
                chains_requested: acc.chains_requested,
                chains_completed: acc.chains_initialized,
                mc_proposals_requested: cfg.exhaustiveness * cfg.mc_steps,
                mc_proposals_completed: acc.proposals_attempted,
                total_evaluations: acc.total_joint_evaluations,
                total_local_solves,
                converged_local_solves,
                truncated_local_solves,
                failed_local_solves,
                feasible_candidates_observed: 0,
                num_modes_requested: cfg.num_modes,
                num_modes_written: 0,
            },
            timing_ms: TimingSummaryMs {
                grid_build_ms,
                search_ms,
                write_ms,
                total_ms,
            },
            cuda_execution: cuda_exec,
            poses: empty_poses,
            artifacts: vec![scores_art],
            diagnostics: Some(format!(
                "no feasible pose found inside the declared search box ({:?})",
                search.stop_reason
            )),
        })
        .map_err(exec_err)?;
        write_atomic_artifact(out_dir, "manifest.json", "json", manifest_text.as_bytes())
            .map_err(exec_err)?;
        return Err(exec_err(
            "no_valid_pose: search completed with zero feasible candidates inside the search box",
        ));
    }

    let best_intra = search.candidates[0].energy.intramolecular;
    let torsion_acc = TorsionAccounting {
        vina_effective_torsions: ligand.vina_effective_torsions,
        active_torsion_count: ligand.active_torsion_count,
        reported_torsdof: ligand.reported_torsdof,
    };

    let mut pose_records = Vec::with_capacity(search.candidates.len());
    for (idx, cand) in search.candidates.iter().enumerate() {
        let breakdown = EnergyBreakdown {
            intermolecular: cand.energy.intermolecular,
            intramolecular: cand.energy.intramolecular,
            box_penalty: cand.energy.box_penalty,
            constraint_penalty: cand.energy.constraint_penalty,
            search_objective: cand.energy.search_objective,
            evaluation_mode: EvaluationMode::Grid,
        };
        let reported = report_score(
            &breakdown,
            ReportingMode::Docking {
                best_pose_intra_energy: best_intra,
            },
            torsion_acc,
            VINA_ROTATIONAL_WEIGHT,
        )
        .map_err(exec_err)?;
        let rmsd_from_best = if idx == 0 {
            0.0
        } else {
            direct_rmsd(&search.candidates[0].heavy_coords, &cand.heavy_coords).map_err(exec_err)?
        };
        pose_records.push(PoseOutputRecord {
            rank: idx + 1,
            candidate_id: cand.candidate_id as usize,
            chain_id: cand.chain_id,
            proposal_index: cand.proposal_index,
            coords: cand.atom_coords.clone(),
            score: reported,
            rmsd_from_best,
            max_box_violation: cand.max_box_violation_angstrom,
            feasible: cand.feasible,
        });
    }

    let out_meta = OutputMetadata {
        molecule_id: ligand.provenance.molecule_id.clone(),
        hydrogen_policy: ligand.provenance.hydrogen_policy,
        bond_source: ligand.provenance.bond_source,
        typing_policy: ligand.provenance.typing_policy.clone(),
        backend: cfg.backend.as_str().to_owned(),
        optimizer: cfg.optimizer.as_str().to_owned(),
        seed: cfg.seed,
    };

    let write_start = Instant::now();
    let pdbqt_text = format_poses_pdbqt(&ligand, &pose_records, &out_meta).map_err(exec_err)?;
    let sdf_text = format_poses_sdf(&ligand, &pose_records, &out_meta).map_err(exec_err)?;
    let tsv_text = format_scores_tsv(&pose_records, cfg.optimizer.as_str()).map_err(exec_err)?;

    let art_pdbqt = write_atomic_artifact(out_dir, "poses.pdbqt", "pdbqt", pdbqt_text.as_bytes())
        .map_err(exec_err)?;
    let art_sdf = write_atomic_artifact(out_dir, "poses.sdf", "sdf", sdf_text.as_bytes())
        .map_err(exec_err)?;
    let art_tsv = write_atomic_artifact(out_dir, "scores.tsv", "tsv", tsv_text.as_bytes())
        .map_err(exec_err)?;
    let write_ms = write_start.elapsed().as_secs_f64() * 1000.0;
    let total_ms = total_start.elapsed().as_secs_f64() * 1000.0;

    let feasible_observed =
        total_local_solves.saturating_sub(failed_local_solves + acc.proposals_infeasible);
    let manifest_text = format_manifest_json(&RunManifestInput {
        status: RunStatus::Completed,
        exit_code: 0,
        backend: cfg.backend.as_str().to_owned(),
        optimizer: cfg.optimizer.as_str().to_owned(),
        seed: cfg.seed,
        spacing_angstrom: cfg.spacing,
        grid_nodes,
        search_box,
        box_source,
        local_max_evaluations: cfg.local_evals,
        rmsd_cutoff_angstrom: DEFAULT_RMSD_CUTOFF_ANGSTROM,
        mc_temperature_kcal_mol: DEFAULT_MC_TEMP_KCAL_MOL,
        receptor: receptor_summary,
        ligand: ligand_summary,
        effort: EffortSummary {
            chains_requested: acc.chains_requested,
            chains_completed: acc.chains_initialized,
            mc_proposals_requested: cfg.exhaustiveness * cfg.mc_steps,
            mc_proposals_completed: acc.proposals_attempted,
            total_evaluations: acc.total_joint_evaluations,
            total_local_solves,
            converged_local_solves,
            truncated_local_solves,
            failed_local_solves,
            feasible_candidates_observed: feasible_observed,
            num_modes_requested: cfg.num_modes,
            num_modes_written: pose_records.len(),
        },
        timing_ms: TimingSummaryMs {
            grid_build_ms,
            search_ms,
            write_ms,
            total_ms,
        },
        cuda_execution: cuda_exec.clone(),
        poses: pose_records.clone(),
        artifacts: vec![art_pdbqt, art_sdf, art_tsv],
        diagnostics: None,
    })
    .map_err(exec_err)?;
    write_atomic_artifact(out_dir, "manifest.json", "json", manifest_text.as_bytes())
        .map_err(exec_err)?;

    println!(
        "FerrumDock {} docking completed (experimental grid baseline; analytic Vina pair terms, not full Vina/GNINA parity)",
        cfg.backend.as_str().to_uppercase()
    );
    println!("out_dir = {}", cfg.out_dir);
    println!("backend = {}", cfg.backend.as_str());
    println!("optimizer = {}", cfg.optimizer.as_str());
    println!("seed = {}", cfg.seed);
    if let Some(cuda) = &cuda_exec {
        println!(
            "cuda_device = {} ({}, CC {}.{}, driver {}, ptx={})",
            cuda.device_ordinal,
            cuda.device_name,
            cuda.compute_capability.0,
            cuda.compute_capability.1,
            cuda.driver_version,
            cuda.ptx_source
        );
        println!("gpu_kernel_ms = {:.3}", cuda.kernel_ms);
    }
    println!("modes_written = {}", pose_records.len());
    println!(
        "best_reported_score_kcal_mol = {:.6}",
        pose_records[0].score.reported_score
    );
    println!("total_evaluations = {}", acc.total_joint_evaluations);
    println!("total_ms = {:.3}", total_ms);
    Ok(())
}

type CudaRunOutput = (
    [usize; 3],
    f64,
    f64,
    McSearchResult,
    Option<CudaExecutionSummary>,
);

fn run_cuda_search(
    session: &CudaSession,
    system: &MolecularSystem,
    ligand: &PreparedMolecule,
    heavy_indices: &[usize],
    search_cfg: &SearchConfig,
    cfg: &DockArgs,
) -> Result<CudaRunOutput, (u8, String)> {
    let grid_start = Instant::now();
    let (header, grid_values, grid_nodes) = build_cuda_grid(system, cfg.spacing)?;
    let grid_build_ms = grid_start.elapsed().as_secs_f64() * 1000.0;

    let upload_start = Instant::now();
    let gpu_grid = session
        .upload_grid(header, &grid_values)
        .map_err(|e| exec_err(format!("CUDA grid upload failed: {e}")))?;
    let grid_upload_ms = upload_start.elapsed().as_secs_f64() * 1000.0;

    let ligand_desc = build_cuda_ligand_desc(ligand, system)?;
    let w = system.scorer.weights;
    let cuda_weights = FdVinaWeightsF32 {
        gauss1: w.gauss1 as f32,
        gauss2: w.gauss2 as f32,
        repulsion: w.repulsion as f32,
        hydrophobic: w.hydrophobic as f32,
        hydrogen_bond: w.hydrogen_bond as f32,
        cutoff: VinaPairScorer::CUTOFF_ANGSTROM as f32,
    };

    let workspace = session
        .create_local_opt_workspace(&gpu_grid, &ligand_desc, cuda_weights, cfg.exhaustiveness)
        .map_err(|e| exec_err(format!("CUDA local optimizer workspace failed: {e}")))?;

    let evaluator = GpuGridEvaluator {
        system,
        gpu_grid: &gpu_grid,
        workspace: RefCell::new(workspace),
        heavy_indices,
        device_ordinal: cfg.device_ordinal,
        grid_upload_ms,
        timing_acc: RefCell::new(None),
        last_error: RefCell::new(None),
    };

    let search_start = Instant::now();
    let search = run_mc_search(&evaluator, search_cfg).map_err(|err| {
        if let Some(detail) = evaluator.last_error.borrow().as_deref() {
            exec_err(format!("CUDA MC search failed: {err}: {detail}"))
        } else {
            exec_err(format!("CUDA MC search failed: {err}"))
        }
    })?;
    let search_ms = search_start.elapsed().as_secs_f64() * 1000.0;
    let cuda_summary = evaluator.timing_acc.borrow_mut().take();
    Ok((grid_nodes, grid_build_ms, search_ms, search, cuda_summary))
}

type CudaGridData = (FdGridHeaderF32, Vec<f32>, [usize; 3]);

/// Precompute FP32 receptor grid matching [`ReceptorGrid`] layout `[type][k][j][i]`
/// using `system.scorer.evaluate_energy_at_distance` and 8 A bounding pruning.
fn build_cuda_grid(system: &MolecularSystem, spacing: f64) -> Result<CudaGridData, (u8, String)> {
    system
        .validate()
        .map_err(|e| usage_err(format!("invalid molecular system: {e}")))?;
    if !spacing.is_finite() || spacing <= 0.0 {
        return Err(usage_err("grid spacing must be finite and positive"));
    }
    let size = system.search_box.size;
    let mut nodes = [0_usize; 3];
    for (slot, extent) in nodes.iter_mut().zip([size.x, size.y, size.z]) {
        let cells = (extent / spacing).ceil().max(1.0);
        if cells >= ReceptorGrid::MAX_VALUES as f64 {
            return Err(exec_err(
                "grid exceeds value limit; increase spacing or reduce search box",
            ));
        }
        *slot = cells as usize + 1;
    }
    let node_count = nodes[0]
        .checked_mul(nodes[1])
        .and_then(|n| n.checked_mul(nodes[2]))
        .ok_or_else(|| exec_err("grid node count overflow"))?;
    let total_vals = node_count
        .checked_mul(XS_TYPE_COUNT)
        .filter(|&t| t <= ReceptorGrid::MAX_VALUES)
        .ok_or_else(|| {
            exec_err("grid exceeds value limit; increase spacing or reduce search box")
        })?;

    let mut probes = Vec::with_capacity(XS_TYPE_COUNT);
    for type_id in 0..XS_TYPE_COUNT as u8 {
        probes.push(
            XsSiteTemplate::from_type_id(0, type_id)
                .map_err(exec_err)?
                .site_at(Vec3::ZERO),
        );
    }

    let origin = system.search_box.min_corner();
    let max_corner = system.search_box.max_corner();
    let cutoff = VinaPairScorer::CUTOFF_ANGSTROM;
    let cutoff_sq = cutoff * cutoff;
    let mut values = vec![0.0f32; total_vals];
    let mut node_idx = 0usize;

    for k in 0..nodes[2] {
        let z = origin.z + k as f64 * spacing;
        for j in 0..nodes[1] {
            let y = origin.y + j as f64 * spacing;
            for i in 0..nodes[0] {
                let x = origin.x + i as f64 * spacing;
                let mut sums = [0.0f64; XS_TYPE_COUNT];
                for &(pos, receptor) in &system.receptor_sites {
                    let dx = x - pos.x;
                    if dx.abs() >= cutoff {
                        continue;
                    }
                    let dy = y - pos.y;
                    if dy.abs() >= cutoff {
                        continue;
                    }
                    let dz = z - pos.z;
                    if dz.abs() >= cutoff {
                        continue;
                    }
                    let r2 = dx * dx + dy * dy + dz * dz;
                    if r2 >= cutoff_sq {
                        continue;
                    }
                    let r = r2.sqrt();
                    let right = receptor.site_at(pos);
                    for (t, probe) in probes.iter().enumerate() {
                        sums[t] += system
                            .scorer
                            .evaluate_energy_at_distance(r, probe, &right)
                            .map_err(exec_err)?;
                    }
                }
                for (t, &sum) in sums.iter().enumerate() {
                    if !sum.is_finite() {
                        return Err(exec_err("non-finite grid node value"));
                    }
                    values[t * node_count + node_idx] = sum as f32;
                }
                node_idx += 1;
            }
        }
    }

    let origin_f32 = [origin.x as f32, origin.y as f32, origin.z as f32];
    let spacing_f32 = spacing as f32;
    let clamp_max = |max_val: f64, orig_f32: f32, n: usize| -> f32 {
        let end = spacing_f32.mul_add((n - 1) as f32, orig_f32);
        let raw = max_val as f32;
        if raw > end && (raw - end) <= 8.0 * f32::EPSILON * end.abs().max(1.0) {
            end
        } else {
            raw
        }
    };

    let header = FdGridHeaderF32 {
        origin_x: origin_f32[0],
        origin_y: origin_f32[1],
        origin_z: origin_f32[2],
        spacing: spacing_f32,
        nx: nodes[0] as u32,
        ny: nodes[1] as u32,
        nz: nodes[2] as u32,
        num_types: XS_TYPE_COUNT as u32,
        box_min_x: origin_f32[0],
        box_min_y: origin_f32[1],
        box_min_z: origin_f32[2],
        box_max_x: clamp_max(max_corner.x, origin_f32[0], nodes[0]),
        box_max_y: clamp_max(max_corner.y, origin_f32[1], nodes[1]),
        box_max_z: clamp_max(max_corner.z, origin_f32[2], nodes[2]),
        penalty_stiffness: system.search_box.penalty_stiffness as f32,
    };

    Ok((header, values, nodes))
}

fn build_cuda_ligand_desc(
    ligand: &PreparedMolecule,
    system: &MolecularSystem,
) -> Result<LocalOptLigandDesc, (u8, String)> {
    let mut atoms = Vec::with_capacity(ligand.atoms.len());
    for (idx, atom) in ligand.atoms.iter().enumerate() {
        let pos = atom.raw.position_angstrom;
        let entry = match atom.xs_type {
            Some(xs) => {
                let type_id = xs as u8;
                let tmpl = XsSiteTemplate::from_type_id(idx, type_id).map_err(exec_err)?;
                let flags = u32::from(tmpl.hydrophobic)
                    | (u32::from(tmpl.donor) << 1)
                    | (u32::from(tmpl.acceptor) << 2);
                FdLocalOptAtomF32 {
                    ref_x: pos.x as f32,
                    ref_y: pos.y as f32,
                    ref_z: pos.z as f32,
                    radius: tmpl.radius_angstrom as f32,
                    type_id: u32::from(type_id),
                    flags,
                    _pad0: 0,
                    _pad1: 0,
                }
            }
            None => FdLocalOptAtomF32 {
                ref_x: pos.x as f32,
                ref_y: pos.y as f32,
                ref_z: pos.z as f32,
                radius: 0.0,
                type_id: FD_NO_XS_TYPE,
                flags: 0,
                _pad0: 0,
                _pad1: 0,
            },
        };
        atoms.push(entry);
    }

    let p = system.kinematics.pivot_ref();
    let joints = system
        .kinematics
        .joints()
        .iter()
        .map(|j| TorsionJointDesc {
            parent_atom: j.parent_atom as u32,
            child_atom: j.child_atom as u32,
            moving_atoms: j.moving_atoms.iter().map(|&m| m as u32).collect(),
        })
        .collect();

    // `system.intra_pairs` indices refer to `system.ligand_sites`; convert back
    // to full `ligand.atoms` indices expected by `LocalOptLigandDesc`.
    let intra_pairs = system
        .intra_pairs
        .iter()
        .map(|&(a, b)| FdIntraPairU32 {
            atom_a: system.ligand_sites[a].atom_index as u32,
            atom_b: system.ligand_sites[b].atom_index as u32,
        })
        .collect();

    let desc = LocalOptLigandDesc {
        atoms,
        pivot_ref: [p.x as f32, p.y as f32, p.z as f32],
        joints,
        intra_pairs,
    };
    desc.validate()
        .map_err(|e| usage_err(format!("invalid CUDA ligand descriptor: {e}")))?;
    Ok(desc)
}

fn parse_dock_args(args: &[String]) -> Result<DockArgs, (u8, String)> {
    let valued = [
        "--receptor",
        "--ligand",
        "--box-json",
        "--center",
        "--size",
        "--out-dir",
        "--seed",
        "--exhaustiveness",
        "--num-modes",
        "--mc-steps",
        "--local-evals",
        "--optimizer",
        "--backend",
        "--device-ordinal",
        "--spacing",
        "--out",
    ];
    let switches = ["--overwrite"];
    let mut values: BTreeMap<String, String> = BTreeMap::new();
    let mut flag_set: BTreeSet<String> = BTreeSet::new();

    let mut iter = args.iter();
    while let Some(key) = iter.next() {
        if values.contains_key(key) || flag_set.contains(key) {
            return Err(usage_err(format!("duplicate option '{key}'")));
        }
        if valued.contains(&key.as_str()) {
            let val = iter
                .next()
                .filter(|v| !v.starts_with("--"))
                .ok_or_else(|| usage_err(format!("missing value for '{key}'")))?;
            if key == "--out" {
                return Err(usage_err(
                    "single-file --out is not implemented; use --out-dir DIR",
                ));
            }
            values.insert(key.clone(), val.clone());
        } else if switches.contains(&key.as_str()) {
            flag_set.insert(key.clone());
        } else {
            return Err(usage_err(format!("unknown option '{key}'; use --help")));
        }
    }

    let backend = match values.get("--backend").map(String::as_str).unwrap_or("cpu") {
        "cpu" => BackendKind::Cpu,
        "cuda" => BackendKind::Cuda,
        other => {
            return Err(usage_err(format!(
                "unsupported --backend '{other}'; choose cpu, cuda"
            )));
        }
    };

    let device_ordinal = match values.get("--device-ordinal") {
        Some(raw) => {
            if backend != BackendKind::Cuda {
                return Err(usage_err("--device-ordinal applies only to --backend cuda"));
            }
            let ord = raw
                .parse::<i32>()
                .map_err(|_| usage_err("--device-ordinal requires a non-negative integer"))?;
            if ord < 0 {
                return Err(usage_err("--device-ordinal must be non-negative"));
            }
            ord
        }
        None => 0,
    };

    let opt_str = values
        .get("--optimizer")
        .map(String::as_str)
        .unwrap_or("opt00");
    let optimizer = match opt_str {
        "opt00" => OptimizerVariant::Opt00Bfgs,
        "opt01" => OptimizerVariant::Opt01Lbfgs,
        "opt02" => OptimizerVariant::Opt02CautiousLbfgs,
        "opt03" => OptimizerVariant::Opt03Adadelta,
        _ => {
            return Err(usage_err(format!(
                "unsupported --optimizer '{opt_str}'; choose opt00, opt01, opt02, opt03"
            )));
        }
    };
    if backend == BackendKind::Cuda && optimizer != OptimizerVariant::Opt00Bfgs {
        return Err(usage_err(format!(
            "--backend cuda currently supports only --optimizer opt00 (fixed-chart BFGS); \
             '{opt_str}' on CUDA is not implemented"
        )));
    }

    let receptor_path = values
        .get("--receptor")
        .cloned()
        .ok_or_else(|| usage_err("dock requires --receptor PATH"))?;
    let ligand_path = values
        .get("--ligand")
        .cloned()
        .ok_or_else(|| usage_err("dock requires --ligand PATH"))?;
    let out_dir = values
        .get("--out-dir")
        .cloned()
        .ok_or_else(|| usage_err("dock requires --out-dir PATH"))?;

    let has_box_json = values.contains_key("--box-json");
    let has_center = values.contains_key("--center");
    let has_size = values.contains_key("--size");
    let box_spec = match (has_box_json, has_center, has_size) {
        (true, false, false) => BoxSpec::JsonFile(values["--box-json"].clone()),
        (false, true, true) => BoxSpec::Explicit {
            center: parse_triple(&values["--center"], "--center")?,
            size: parse_triple(&values["--size"], "--size")?,
        },
        (true, _, _) => {
            return Err(usage_err(
                "--box-json cannot be combined with --center or --size",
            ));
        }
        _ => {
            return Err(usage_err(
                "dock requires either --box-json PATH or both --center X,Y,Z and --size X,Y,Z",
            ));
        }
    };

    let seed = match values.get("--seed") {
        Some(raw) => raw
            .parse::<u64>()
            .map_err(|_| usage_err("--seed requires an unsigned integer"))?,
        None => DEFAULT_SEED,
    };
    let exhaustiveness = parse_pos_usize(
        values.get("--exhaustiveness"),
        "--exhaustiveness",
        DEFAULT_EXHAUSTIVENESS,
    )?;
    let num_modes = parse_pos_usize(values.get("--num-modes"), "--num-modes", DEFAULT_NUM_MODES)?;
    let mc_steps = parse_pos_usize(values.get("--mc-steps"), "--mc-steps", DEFAULT_MC_STEPS)?;
    let local_evals = parse_pos_usize(
        values.get("--local-evals"),
        "--local-evals",
        DEFAULT_LOCAL_EVALS,
    )?;

    let spacing = match values.get("--spacing") {
        Some(raw) => raw
            .parse::<f64>()
            .map_err(|_| usage_err("--spacing requires a finite positive number"))?,
        None => DEFAULT_SPACING,
    };
    if !spacing.is_finite() || spacing <= 0.0 {
        return Err(usage_err("--spacing must be finite and positive"));
    }

    Ok(DockArgs {
        receptor_path,
        ligand_path,
        out_dir,
        box_spec,
        backend,
        device_ordinal,
        seed,
        exhaustiveness,
        num_modes,
        mc_steps,
        local_evals,
        optimizer,
        spacing,
        overwrite: flag_set.contains("--overwrite"),
    })
}

fn parse_pos_usize(raw: Option<&String>, key: &str, default: usize) -> Result<usize, (u8, String)> {
    match raw {
        Some(text) => {
            let v = text
                .parse::<usize>()
                .map_err(|_| usage_err(format!("{key} requires a positive integer")))?;
            if v == 0 {
                return Err(usage_err(format!("{key} must be greater than zero")));
            }
            Ok(v)
        }
        None => Ok(default),
    }
}

fn parse_triple(raw: &str, key: &str) -> Result<Vec3, (u8, String)> {
    let nums: Result<Vec<f64>, _> = raw.split(',').map(str::parse::<f64>).collect();
    match nums.as_deref() {
        Ok(&[x, y, z]) if Vec3::new(x, y, z).is_finite() => Ok(Vec3::new(x, y, z)),
        _ => Err(usage_err(format!(
            "{key} requires three finite numbers as X,Y,Z"
        ))),
    }
}

fn load_box_json(path: &str) -> Result<SearchBox, (u8, String)> {
    let text =
        fs::read_to_string(path).map_err(|e| exec_err(format!("cannot read {path}: {e}")))?;
    let center = extract_json_vec3(&text, "center")
        .ok_or_else(|| usage_err(format!("{path}: missing or invalid 'center' [x,y,z] array")))?;
    let size = extract_json_vec3(&text, "size").ok_or_else(|| {
        usage_err(format!(
            "{path}: missing or invalid 'size' [sx,sy,sz] array"
        ))
    })?;
    SearchBox::new(center, size).map_err(|e| usage_err(format!("{path}: invalid search box: {e}")))
}

fn extract_json_vec3(text: &str, key: &str) -> Option<Vec3> {
    let needle = format!("\"{key}\"");
    let pos = text.find(&needle)?;
    let after_key = &text[pos + needle.len()..];
    let colon = after_key.find(':')?;
    let after_colon = after_key[colon + 1..].trim_start();
    let rest = after_colon.strip_prefix('[')?;
    let end = rest.find(']')?;
    let parts: Vec<f64> = rest[..end]
        .split(',')
        .map(|s| s.trim().parse::<f64>().ok())
        .collect::<Option<Vec<_>>>()?;
    let [x, y, z] = parts[..] else {
        return None;
    };
    let v = Vec3::new(x, y, z);
    v.is_finite().then_some(v)
}

#[cfg(test)]
mod tests {
    use super::*;
    use fd_core::UnitQuaternion;
    use fd_optim::mc_search::optimize_pose_local;
    use std::path::PathBuf;

    fn fixture(rel: &str) -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures")
            .join(rel)
    }

    #[test]
    fn cpu_grid_evaluator_aligns_world_anchor_and_lowers_energy() {
        let receptor =
            load_prepared_molecule(&fixture("pdb_complexes/3ptb/receptor.fdmol")).unwrap();
        let ligand = load_prepared_molecule(&fixture("pdb_complexes/3ptb/ligand.fdmol")).unwrap();
        let box_path = fixture("pdb_complexes/3ptb/box.json");
        let search_box = load_box_json(box_path.to_str().unwrap()).unwrap();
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
        let heavy_indices: Vec<usize> = ligand
            .atoms
            .iter()
            .enumerate()
            .filter(|(_, a)| a.element != Element::H)
            .map(|(i, _)| i)
            .collect();
        let evaluator = CpuGridEvaluator {
            system: &system,
            grid: &grid,
            heavy_indices: &heavy_indices,
        };
        let crystal_world = Pose {
            translation: system.kinematics.pivot_ref(),
            orientation: UnitQuaternion::IDENTITY,
            torsions: vec![0.0],
        };
        let eval0 = evaluator.evaluate_pose(&crystal_world).unwrap();
        for (actual, atom) in eval0.atom_coords.iter().zip(&ligand.atoms) {
            assert!((*actual - atom.raw.position_angstrom).norm() < 1e-12);
        }
        let outcome =
            optimize_pose_local(&evaluator, &crystal_world, &LocalOptConfig::default(), 64)
                .unwrap();
        assert!(outcome.energy.search_objective <= eval0.energy.search_objective);
    }

    #[test]
    fn cuda_grid_and_ligand_desc_match_cpu_system_contract() {
        let receptor =
            load_prepared_molecule(&fixture("pdb_complexes/3ptb/receptor.fdmol")).unwrap();
        let ligand = load_prepared_molecule(&fixture("pdb_complexes/3ptb/ligand.fdmol")).unwrap();
        let box_path = fixture("pdb_complexes/3ptb/box.json");
        let search_box = load_box_json(box_path.to_str().unwrap()).unwrap();
        let system =
            build_molecular_system(&receptor, &ligand, search_box, VinaPairScorer::default())
                .unwrap();
        let (header, values, nodes) = build_cuda_grid(&system, 0.5).unwrap();
        assert_eq!(header.nx as usize, nodes[0]);
        assert_eq!(values.len(), XS_TYPE_COUNT * nodes[0] * nodes[1] * nodes[2]);
        let desc = build_cuda_ligand_desc(&ligand, &system).unwrap();
        assert_eq!(desc.atoms.len(), ligand.atoms.len());
        let non_xs = desc
            .atoms
            .iter()
            .filter(|a| a.type_id == FD_NO_XS_TYPE)
            .count();
        assert_eq!(non_xs, 3);
        assert_eq!(desc.joints.len(), 1);
    }

    #[test]
    fn unsupported_cuda_optimizer_and_conflicting_box_flags_are_rejected_explicitly() {
        let err = parse_dock_args(&[
            "--receptor".to_owned(),
            "r.fdmol".to_owned(),
            "--ligand".to_owned(),
            "l.fdmol".to_owned(),
            "--out-dir".to_owned(),
            "out".to_owned(),
            "--center".to_owned(),
            "0,0,0".to_owned(),
            "--size".to_owned(),
            "20,20,20".to_owned(),
            "--backend".to_owned(),
            "cuda".to_owned(),
            "--optimizer".to_owned(),
            "opt01".to_owned(),
        ])
        .err()
        .unwrap();
        assert_eq!(err.0, 2);
        assert!(err.1.contains("not implemented"));

        let cpu_ord = parse_dock_args(&[
            "--receptor".to_owned(),
            "r.fdmol".to_owned(),
            "--ligand".to_owned(),
            "l.fdmol".to_owned(),
            "--out-dir".to_owned(),
            "out".to_owned(),
            "--center".to_owned(),
            "0,0,0".to_owned(),
            "--size".to_owned(),
            "20,20,20".to_owned(),
            "--device-ordinal".to_owned(),
            "0".to_owned(),
        ])
        .err()
        .unwrap();
        assert_eq!(cpu_ord.0, 2);

        let conflict = parse_dock_args(&[
            "--receptor".to_owned(),
            "r.fdmol".to_owned(),
            "--ligand".to_owned(),
            "l.fdmol".to_owned(),
            "--out-dir".to_owned(),
            "out".to_owned(),
            "--box-json".to_owned(),
            "b.json".to_owned(),
            "--center".to_owned(),
            "0,0,0".to_owned(),
        ])
        .err()
        .unwrap();
        assert_eq!(conflict.0, 2);
    }
}
