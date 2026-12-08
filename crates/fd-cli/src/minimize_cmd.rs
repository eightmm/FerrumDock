mod ad4_cuda;
mod native;

use std::path::Path;

use fd_cli::capability::{Backend, ObjectiveMode, Operation, Profile};
use fd_cli::cpu_runtime::{
    configure_local_opt, heavy_atom_indices, opt00_dof_exceeds_limit, CpuDirectEvaluator,
    CpuGridEvaluator,
};
use fd_cli::cuda_runtime::{
    build_cuda_grid, build_cuda_ligand_desc, cuda_opt_outcome, solve_cuda_batch,
};
use fd_core::{Pose, Vec3};
use fd_cuda::{CudaSession, GpuLocalOptWorkspace, GridKernelMapping, LocalOptTermination};
use fd_optim::mc_search::{
    optimize_pose_local, LocalOptConfig, LocalTermination, OptimizerVariant, PoseEnergy,
    SearchBoxBounds, SearchConfig,
};
use fd_scoring::{
    profile_for, report_score, EnergyBreakdown, EvaluationMode, MolecularSystem, ReportedScore,
    ReportingMode,
};

use crate::manifest::{json_escape, write_atomic_artifact};
use crate::writer::{format_poses_pdbqt, format_poses_sdf, OutputMetadata, PoseOutputRecord};
use crate::{
    build_cpu_pose_grid, build_pose_system, cuda_pose_breakdown, load_molecule,
    resolve_pose_operation, torsion_accounting, CliError, Options, DEFAULT_GRID_SPACING,
};

pub(crate) fn run(args: &[String]) -> Result<(), CliError> {
    let options = Options::parse(
        args,
        &[
            "--receptor",
            "--ligand",
            "--out-dir",
            "--backend",
            "--mode",
            "--scoring",
            "--device-ordinal",
            "--optimizer",
            "--local-evals",
            "--spacing",
            "--center",
            "--size",
            "--box-json",
            "--ferrum-features",
            "--ferrum-s2-parameters",
        ],
        &[],
    )?;
    let required = |name: &str| {
        options
            .values
            .get(name)
            .filter(|path| !path.is_empty())
            .ok_or_else(|| CliError::usage(format!("minimize requires {name}")))
    };
    let requested_profile: Profile = options
        .value("--scoring", "vina")
        .parse()
        .map_err(CliError::usage)?;
    let (resolved, ordinal) =
        resolve_pose_operation(&options, Operation::Minimize, requested_profile)?;
    let request = resolved.request;
    let features_path = options.values.get("--ferrum-features");
    let parameters_path = options.values.get("--ferrum-s2-parameters");
    if (requested_profile == Profile::FerrumS2) != parameters_path.is_some() {
        return Err(CliError::usage(
            "--ferrum-s2-parameters is required exclusively for ferrum-s2",
        ));
    }
    if matches!(requested_profile, Profile::FerrumS1 | Profile::FerrumS2) != features_path.is_some()
    {
        return Err(CliError::usage(
            "--ferrum-features is required exclusively for ferrum-s1 or ferrum-s2",
        ));
    }
    let (receptor_path, ligand_path) = (required("--receptor")?, required("--ligand")?);
    let out_dir = Path::new(required("--out-dir")?);
    let optimizer: OptimizerVariant = options
        .choice(
            "--optimizer",
            "opt00",
            &["opt00", "opt01", "opt02", "opt03"],
        )?
        .parse()
        .map_err(|error: fd_optim::mc_search::SearchError| CliError::usage(error.to_string()))?;
    if requested_profile.analytic().is_none() && optimizer != OptimizerVariant::Opt00Bfgs {
        return Err(CliError::usage(
            "AD4 and FerrumScore minimization currently supports --optimizer opt00",
        ));
    }
    let cuda_ad4 = requested_profile == Profile::Ad4 && request.backend == Backend::Cuda;
    if cuda_ad4 && !options.values.contains_key("--local-evals") {
        return Err(CliError::usage(
            "CUDA AD4 grid minimization requires an explicit --local-evals cap",
        ));
    }
    let budget =
        crate::dock::parse_pos_usize(options.values.get("--local-evals"), "--local-evals", 128)
            .map_err(cli_error)?;
    if request.backend == Backend::Cuda && u32::try_from(budget).is_err() {
        return Err(CliError::usage("--local-evals exceeds the CUDA u32 limit"));
    }
    if request.mode == ObjectiveMode::Direct && options.values.contains_key("--spacing") {
        return Err(CliError::usage("--spacing applies only to --mode grid"));
    }
    let spacing = options.positive_float("--spacing", DEFAULT_GRID_SPACING)?;
    let (mut center, mut size) = (options.triple("--center")?, options.triple("--size")?);
    if let Some(path) = options.values.get("--box-json") {
        if center.is_some() || size.is_some() {
            return Err(CliError::usage(
                "--box-json cannot be combined with --center or --size",
            ));
        }
        let bounds = crate::dock::load_box_json(path).map_err(cli_error)?;
        center = Some(bounds.center);
        size = Some(bounds.size);
    }
    check_destination(out_dir)?;

    let receptor = load_molecule(receptor_path)?;
    let ligand = load_molecule(ligand_path)?;
    if opt00_dof_exceeds_limit(optimizer, ligand.active_torsion_count) {
        return Err(CliError::usage(
            "ligand exceeds the opt00 full-BFGS dimension limit",
        ));
    }
    let Some(profile) = requested_profile.analytic() else {
        let search_box = crate::ligand_search_box(&ligand, center, size)?;
        if cuda_ad4 {
            return ad4_cuda::minimize(
                out_dir,
                &receptor,
                &ligand,
                &search_box,
                spacing,
                ordinal,
                budget,
            );
        }
        return native::minimize(
            out_dir,
            &receptor,
            &ligand,
            requested_profile,
            (
                features_path.map(String::as_str),
                parameters_path.map(String::as_str),
            ),
            search_box,
            budget,
        );
    };
    let system = build_pose_system(&receptor, &ligand, profile, center, size)?;
    let search_box = system.search_box;
    let mut bounds =
        SearchBoxBounds::new(search_box.center, search_box.size).map_err(CliError::execution)?;
    bounds.feasibility_tolerance_angstrom = fd_cli::cpu_runtime::FEASIBILITY_BOX_TOLERANCE_ANGSTROM;
    let mut config = SearchConfig::new(bounds);
    configure_local_opt(&mut config, optimizer, budget);
    let identity = Pose::identity(ligand.active_torsion_count);
    let mut start = identity.clone();
    start.translation = system.kinematics.pivot_ref();
    let heavy = heavy_atom_indices(&ligand);
    let (initial, outcome, initial_work, termination) = match (request.backend, request.mode) {
        (Backend::Cpu, ObjectiveMode::Direct) => {
            let initial = system
                .evaluate_direct(&identity)
                .map_err(CliError::execution)?
                .breakdown;
            let evaluator = CpuDirectEvaluator::new(&system, &heavy);
            let outcome = optimize_pose_local(&evaluator, &start, &config.local_opt, budget)
                .map_err(CliError::execution)?;
            let termination = termination_label(outcome.termination).to_owned();
            (initial, outcome, InitialWork::CpuJoint, termination)
        }
        (Backend::Cpu, ObjectiveMode::Grid) => {
            let grid = build_cpu_pose_grid(&system, &receptor, spacing)?;
            let initial = system
                .evaluate_grid(&grid, &identity)
                .map_err(CliError::execution)?
                .breakdown;
            let evaluator = CpuGridEvaluator::new(&system, &grid, &heavy, 1);
            let outcome = optimize_pose_local(&evaluator, &start, &config.local_opt, budget)
                .map_err(CliError::execution)?;
            let termination = termination_label(outcome.termination).to_owned();
            (initial, outcome, InitialWork::CpuJoint, termination)
        }
        (Backend::Cuda, ObjectiveMode::Grid) => {
            let session = CudaSession::new(ordinal).map_err(CliError::execution)?;
            let (grid, _, _) =
                build_cuda_grid(&session, &system, spacing, profile).map_err(cli_error)?;
            let desc = build_cuda_ligand_desc(&ligand, &system, profile).map_err(cli_error)?;
            let mut workspace =
                GpuLocalOptWorkspace::new(&grid, &desc, grid.profile().default_weights(), 1)
                    .map_err(CliError::execution)?;
            let initial = cuda_pose_breakdown(&system, &grid, &identity)?;
            let result = solve_one(
                &mut workspace,
                &grid,
                &system,
                &start,
                &config.local_opt,
                budget,
            )?;
            let termination = result.termination.to_string();
            let failed = result.termination == LocalOptTermination::NumericalFailure;
            let mut outcome = cuda_opt_outcome(result, &system).map_err(CliError::execution)?;
            if failed {
                outcome.pose = start;
                outcome.atom_coords = system.kinematics.reference_coords().to_vec();
                outcome.energy = PoseEnergy {
                    intermolecular: initial.intermolecular,
                    intramolecular: initial.intramolecular,
                    box_penalty: initial.box_penalty,
                    constraint_penalty: initial.constraint_penalty,
                    search_objective: initial.search_objective,
                };
            }
            (initial, outcome, InitialWork::CudaEnergy, termination)
        }
        (Backend::Cuda, ObjectiveMode::Direct) => unreachable!("resolver rejects CUDA direct"),
    };
    let final_energy = energy_breakdown(outcome.energy, initial.evaluation_mode);
    let report = |energy: &EnergyBreakdown| {
        report_score(
            energy,
            ReportingMode::ScoreOnly,
            torsion_accounting(&ligand),
            profile_for(profile).rotor_weight(),
        )
        .map_err(CliError::execution)
    };
    let initial_score = report(&initial)?;
    let final_score = report(&final_energy)?;
    let scoring_coordinates: Vec<_> = system
        .ligand_sites
        .iter()
        .map(|site| outcome.atom_coords[site.atom_index])
        .collect();
    let violation = bounds.max_violation(&scoring_coordinates);
    let record = PoseOutputRecord {
        rank: 1,
        candidate_id: 0,
        chain_id: 0,
        proposal_index: 0,
        coords: outcome.atom_coords,
        score: final_score,
        rmsd_from_best: 0.0,
        max_box_violation: violation,
        feasible: violation <= bounds.feasibility_tolerance_angstrom,
    };
    let metadata = OutputMetadata {
        molecule_id: ligand.provenance.input_sha256.clone(),
        hydrogen_policy: ligand.provenance.hydrogen_policy,
        bond_source: ligand.provenance.bond_source,
        typing_policy: ligand.provenance.typing_policy.clone(),
        backend: request.backend.label().into(),
        optimizer: optimizer.to_string(),
        seed: 0,
    };
    let pdbqt = format_poses_pdbqt(&ligand, std::slice::from_ref(&record), &metadata)
        .map_err(CliError::execution)?;
    let sdf = format_poses_sdf(&ligand, std::slice::from_ref(&record), &metadata)
        .map_err(CliError::execution)?;
    let score_json = |score: &ReportedScore| {
        format!(
            concat!(
                r#"{{"intermolecular":{},"intramolecular":{},"box_penalty":{},"constraint_penalty":{},"search_objective":{},"#,
                r#""intramolecular_reference":{},"conformational_divisor":{},"reported_score":{}}}"#
            ),
            score.intermolecular,
            score.intramolecular,
            score.box_penalty,
            score.constraint_penalty,
            score.search_objective,
            score.intramolecular_reference,
            score.conformational_divisor,
            score.reported_score,
        )
    };
    let f3 = |v: Vec3| format!("[{},{},{}]", v.x, v.y, v.z);
    let world = &outcome.pose;
    let q = world.orientation;
    let pose_json = format!(
        r#"{{"world_translation_angstrom":{},"quaternion_wxyz":[{},{},{},{}],"torsions_radians":{:?},"max_box_violation_angstrom":{},"feasible":{}}}"#,
        f3(world.translation),
        q.w(),
        q.x(),
        q.y(),
        q.z(),
        world.torsions,
        violation,
        record.feasible,
    );
    let cuda = if request.backend == Backend::Cuda {
        format!(
            r#"{{"device_ordinal":{ordinal},"ptx_source":{},"ptx_sha256":{},"solver_mapping":"thread-per-pose"}}"#,
            json_escape(crate::dock::CUDA_PTX_SOURCE),
            json_escape(&fd_cuda::grid_ptx_sha256()),
        )
    } else {
        "null".to_owned()
    };
    let grid_spacing = if request.mode == ObjectiveMode::Grid {
        spacing.to_string()
    } else {
        "null".into()
    };
    let (initial_energy_only, initial_joint) = initial_work.counts();

    publish_minimum(out_dir, pdbqt.as_bytes(), sdf.as_bytes(), |pdbqt, sdf| {
        format!(
            concat!(
                "{{\n",
                r#"  "schema_version":"fd-minimize-v1","operation":"minimize","backend":"{}","precision":"{}","scoring":"{}","evaluation_mode":"{}","optimizer":"{}","cuda":{},"#,
                "\n",
                r#"  "receptor_sha256":{},"ligand_sha256":{},"typing_policy":{},"#,
                "\n",
                r#"  "box":{{"center_angstrom":{},"size_angstrom":{},"penalty_stiffness":{}}},"grid_spacing_angstrom":{},"#,
                "\n",
                r#"  "initial_score":{},"final_score":{},"final_pose":{},"#,
                "\n",
                r#"  "termination":"{}","local_evaluation_limit":{},"local_iterations":{},"local_joint_evaluations":{},"initial_evaluation":"{}","initial_energy_only_evaluations":{},"initial_joint_evaluations":{},"total_evaluations":{},"#,
                "\n",
                r#"  "artifacts":[{} , {}]"#,
                "\n}}\n",
            ),
            request.backend.label(),
            if request.backend == Backend::Cuda {
                "fp32"
            } else {
                "fp64"
            },
            requested_profile.label(),
            request.mode.label(),
            optimizer,
            cuda,
            json_escape(&receptor.provenance.input_sha256),
            json_escape(&ligand.provenance.input_sha256),
            json_escape(&ligand.provenance.typing_policy),
            f3(bounds.center),
            f3(bounds.size),
            search_box.penalty_stiffness,
            grid_spacing,
            score_json(&initial_score),
            score_json(&final_score),
            pose_json,
            termination,
            budget,
            outcome.iterations,
            outcome.evaluations,
            initial_work.label(),
            initial_energy_only,
            initial_joint,
            outcome.evaluations + 1,
            artifact_json(pdbqt),
            artifact_json(sdf),
        )
    })?;
    println!("backend = {}", request.backend.label());
    println!("evaluation_mode = {}", request.mode.label());
    println!(
        "initial_reported_score = {:.12}",
        initial_score.reported_score
    );
    println!("final_reported_score = {:.12}", final_score.reported_score);
    println!("local_joint_evaluations = {}", outcome.evaluations);
    println!("termination = {termination}");
    println!("manifest = {}", out_dir.join("manifest.json").display());
    Ok(())
}

fn publish_minimum(
    out_dir: &Path,
    pdbqt_bytes: &[u8],
    sdf_bytes: &[u8],
    manifest: impl FnOnce(&crate::manifest::ArtifactRecord, &crate::manifest::ArtifactRecord) -> String,
) -> Result<(), CliError> {
    reserve_directory(out_dir)?;
    // Publish the manifest last so it marks the completed run.
    let publish = || -> Result<(), CliError> {
        let pdbqt = write_atomic_artifact(out_dir, "poses.pdbqt", "pdbqt", pdbqt_bytes)
            .map_err(CliError::execution)?;
        let sdf = write_atomic_artifact(out_dir, "poses.sdf", "sdf", sdf_bytes)
            .map_err(CliError::execution)?;
        let manifest = manifest(&pdbqt, &sdf);
        write_atomic_artifact(out_dir, "manifest.json", "json", manifest.as_bytes())
            .map_err(CliError::execution)?;
        Ok(())
    };
    if let Err(error) = publish() {
        for name in ["poses.pdbqt", "poses.sdf", "manifest.json"] {
            let _ = std::fs::remove_file(out_dir.join(name));
            let _ =
                std::fs::remove_file(out_dir.join(format!(".tmp.{name}.{}", std::process::id())));
        }
        let _ = std::fs::remove_dir(out_dir);
        return Err(error);
    }
    Ok(())
}

#[derive(Clone, Copy)]
enum InitialWork {
    CpuJoint,
    CudaEnergy,
}
impl InitialWork {
    fn counts(self) -> (usize, usize) {
        match self {
            Self::CudaEnergy => (1, 0),
            Self::CpuJoint => (0, 1),
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::CpuJoint => "cpu-molecular-value-gradient",
            Self::CudaEnergy => "cuda-pose-grid-energy-output",
        }
    }
}

fn solve_one(
    workspace: &mut GpuLocalOptWorkspace,
    grid: &fd_cuda::GpuReceptorGrid,
    system: &MolecularSystem,
    pose: &Pose,
    config: &LocalOptConfig,
    budget: usize,
) -> Result<fd_cuda::LocalOptPoseResult, CliError> {
    let batch = solve_cuda_batch(
        workspace,
        grid,
        system,
        GridKernelMapping::ThreadPerPose,
        std::slice::from_ref(pose),
        config,
        budget,
    )
    .map_err(CliError::execution)?;
    let [result]: [_; 1] = batch
        .results
        .try_into()
        .map_err(|_| CliError::execution("CUDA local optimizer result count mismatch"))?;
    Ok(result)
}

fn energy_breakdown(energy: PoseEnergy, evaluation_mode: EvaluationMode) -> EnergyBreakdown {
    EnergyBreakdown {
        intermolecular: energy.intermolecular,
        intramolecular: energy.intramolecular,
        box_penalty: energy.box_penalty,
        constraint_penalty: energy.constraint_penalty,
        search_objective: energy.search_objective,
        evaluation_mode,
    }
}

fn termination_label(reason: LocalTermination) -> &'static str {
    match reason {
        LocalTermination::GradientConverged => "gradient-converged",
        LocalTermination::BestStateNotConverged => "best-state-not-converged",
        LocalTermination::MaximumIterations => "maximum-iterations",
        LocalTermination::MaximumEvaluations => "maximum-evaluations",
        LocalTermination::LineSearchFailed => "line-search-failed",
    }
}

fn cli_error((code, message): (u8, String)) -> CliError {
    CliError { code, message }
}

fn check_destination(path: &Path) -> Result<(), CliError> {
    match std::fs::symlink_metadata(path) {
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(CliError::execution(error)),
        Ok(_) => Err(CliError::usage(format!(
            "output directory {} already exists",
            path.display()
        ))),
    }
}

fn reserve_directory(path: &Path) -> Result<(), CliError> {
    if let Some(parent) = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
    {
        std::fs::create_dir_all(parent).map_err(CliError::execution)?;
    }
    let mut builder = std::fs::DirBuilder::new();
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        builder.mode(0o700);
    }
    builder.create(path).map_err(|error| {
        if error.kind() == std::io::ErrorKind::AlreadyExists {
            CliError::usage(format!(
                "output directory {} already exists",
                path.display()
            ))
        } else {
            CliError::execution(error)
        }
    })
}

fn artifact_json(artifact: &crate::manifest::ArtifactRecord) -> String {
    format!(
        r#"{{"name":{},"path":{},"format":{},"sha256":{},"bytes":{}}}"#,
        json_escape(&artifact.name),
        json_escape(&artifact.path),
        json_escape(&artifact.format),
        json_escape(&artifact.sha256),
        artifact.bytes,
    )
}
