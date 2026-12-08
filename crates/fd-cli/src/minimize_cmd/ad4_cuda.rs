use std::path::Path;

use fd_chem::{ad4::PreparedAd4, PreparedMolecule};
use fd_cli::cpu_runtime::{
    configure_local_opt, heavy_atom_indices, FEASIBILITY_BOX_TOLERANCE_ANGSTROM,
};
use fd_cli::cuda_runtime::cuda_opt_options;
use fd_core::{Pose, Vec3};
use fd_cuda::ad4::{self, GridOptRequest, GridPoseEvaluation};
use fd_cuda::CudaSession;
use fd_optim::mc_search::{OptimizerVariant, SearchBoxBounds, SearchConfig};
use fd_scoring::{ad4::Ad4Profile, SearchBox};

use super::{artifact_json, publish_minimum};
use crate::manifest::json_escape;
use crate::writer::minimized_structures;
use crate::CliError;

pub(super) fn minimize(
    out_dir: &Path,
    receptor: &PreparedMolecule,
    ligand: &PreparedMolecule,
    search_box: &SearchBox,
    spacing: f64,
    ordinal: i32,
    budget: usize,
) -> Result<(), CliError> {
    let prepared = PreparedAd4::new(receptor, ligand).map_err(CliError::execution)?;
    let kinematics = ligand.to_kinematics().map_err(CliError::execution)?;
    let start = Pose::identity(ligand.active_torsion_count);
    let bounds =
        SearchBoxBounds::new(search_box.center, search_box.size).map_err(CliError::execution)?;
    let mut config = SearchConfig::new(bounds);
    configure_local_opt(&mut config, OptimizerVariant::Opt00Bfgs, budget);
    let options = cuda_opt_options(&config.local_opt, budget).map_err(CliError::execution)?;
    let mut types = Vec::new();
    for site in &prepared.ligand_sites {
        if !types.contains(&site.atom_type) {
            types.push(site.atom_type);
        }
    }

    let profile = Ad4Profile::default();
    let session = CudaSession::new(ordinal).map_err(CliError::execution)?;
    let device = session.device_info();
    let grid = ad4::build_analytic_grid(
        &session,
        &prepared.receptor_sites,
        &types,
        search_box,
        spacing,
        &profile,
    )
    .map_err(CliError::execution)?;
    let mut request = GridOptRequest {
        grid: &grid,
        ligand: &prepared.ligand_sites,
        pairs: &prepared.intra_pairs,
        kinematics: &kinematics,
        pose: &start,
        search_box,
        torsion_count: prepared.torsion_count,
        options,
    };
    let initial =
        ad4::evaluate_grid_pose(&session, &request, false).map_err(CliError::execution)?;
    let result = ad4::minimize_grid_opt00(&session, &request).map_err(CliError::execution)?;
    let evaluations = result.summary.evaluations;
    if evaluations == 0 || evaluations > options.max_evaluations {
        return Err(CliError::execution(
            "CUDA AD4 solver reported invalid evaluation counts",
        ));
    }
    request.pose = &result.pose;
    let final_score =
        ad4::evaluate_grid_pose(&session, &request, false).map_err(CliError::execution)?;

    let mut coords = vec![Vec3::ZERO; ligand.atoms.len()];
    kinematics
        .apply_pose(&result.pose, &mut coords)
        .map_err(CliError::execution)?;
    let heavy: Vec<_> = heavy_atom_indices(ligand)
        .into_iter()
        .map(|i| coords[i])
        .collect();
    let violation = bounds.max_violation(&heavy);
    let (pdbqt, sdf) = minimized_structures(
        ligand,
        &coords,
        "ad4",
        final_score.inter + final_score.torsional_penalty,
    )
    .map_err(CliError::execution)?;
    let vector = |v: Vec3| format!("[{},{},{}]", v.x, v.y, v.z);
    let q = result.pose.orientation;
    let weights = profile.weights();
    let channels = types
        .iter()
        .map(|ty| json_escape(ty.code()))
        .chain(["\"e\"".to_owned(), "\"d\"".to_owned()])
        .collect::<Vec<_>>()
        .join(",");

    publish_minimum(out_dir, pdbqt.as_bytes(), sdf.as_bytes(), |pdbqt, sdf| {
        format!(
            concat!(
                "{{\n",
                r#""schema_version":"fd-minimize-v1","operation":"minimize","backend":"cuda","precision":"fp32","scoring":"ad4","evaluation_mode":"grid","optimizer":"opt00","energy_unit":"kcal/mol","score_direction":"lower-is-better","#,
                "\n",
                r#""cuda":{{"device_ordinal":{},"device_name":{},"compute_capability":[{},{}],"driver_version":{},"ptx_source":{},"ptx_sha256":{}}},"receptor_sha256":{},"ligand_sha256":{},"receptor_prepared_sha256":{},"ligand_prepared_sha256":{},"typing_policy":{},"#,
                "\n",
                r#""grid":{{"source":"native-analytic","profile":"ad4-radial","channels":[{}],"value_count":{},"cutoff_angstrom":{},"weights":{{"vdw":{},"hbond":{},"electrostatic":{},"desolvation":{},"torsion":{}}}}},"grid_spacing_angstrom":{},"box":{{"center_angstrom":{},"size_angstrom":{},"penalty_stiffness":{}}},"#,
                "\n",
                r#""initial_score":{},"final_score":{},"final_pose":{{"world_translation_angstrom":{},"quaternion_wxyz":[{},{},{},{}],"torsions_radians":{:?},"max_box_violation_angstrom":{},"feasible":{}}},"#,
                "\n",
                r#""termination":{},"local_evaluation_limit":{},"local_iterations":{},"local_joint_evaluations":{},"local_line_search_steps":{},"initial_evaluation":"cuda-energy-only","initial_energy_only_evaluations":1,"initial_joint_evaluations":0,"final_energy_only_evaluations":1,"total_evaluations":{},"artifacts":[{},{}]"#,
                "\n}}\n"
            ),
            device.ordinal,
            json_escape(&device.name),
            device.compute_major,
            device.compute_minor,
            device.driver_version,
            json_escape(crate::dock::CUDA_PTX_SOURCE),
            json_escape(&fd_cuda::grid_ptx_sha256()),
            json_escape(&receptor.provenance.input_sha256),
            json_escape(&ligand.provenance.input_sha256),
            json_escape(prepared.receptor_identity()),
            json_escape(prepared.ligand_identity()),
            json_escape(&ligand.provenance.typing_policy),
            channels,
            grid.values().len(),
            profile.cutoff_angstrom(),
            weights.vdw,
            weights.hbond,
            weights.elec,
            weights.desolv,
            weights.tors,
            spacing,
            vector(search_box.center),
            vector(search_box.size),
            search_box.penalty_stiffness,
            score_json(&initial, prepared.torsion_count),
            score_json(&final_score, prepared.torsion_count),
            vector(result.pose.translation + kinematics.pivot_ref()),
            q.w(),
            q.x(),
            q.y(),
            q.z(),
            result.pose.torsions,
            violation,
            violation <= FEASIBILITY_BOX_TOLERANCE_ANGSTROM,
            json_escape(&result.termination.to_string()),
            budget,
            result.summary.iterations,
            evaluations,
            result.summary.line_search_steps,
            u64::from(evaluations) + 2,
            artifact_json(pdbqt),
            artifact_json(sdf),
        )
    })?;
    println!("backend = cuda\nevaluation_mode = grid\nscoring = ad4");
    println!(
        "initial_reported_score = {:.12}",
        initial.inter + initial.torsional_penalty
    );
    println!(
        "final_reported_score = {:.12}",
        final_score.inter + final_score.torsional_penalty
    );
    println!("local_joint_evaluations = {evaluations}");
    println!("termination = {}", result.termination);
    println!("manifest = {}", out_dir.join("manifest.json").display());
    Ok(())
}

fn score_json(score: &GridPoseEvaluation, torsion_count: usize) -> String {
    let reported = score.inter + score.torsional_penalty;
    format!(
        r#"{{"reported_score":{reported},"inter_plus_torsion":{reported},"intermolecular":{},"intramolecular":{},"box_penalty":{},"search_objective":{},"torsdof":{torsion_count},"torsional_penalty":{}}}"#,
        score.inter,
        score.intra,
        score.box_penalty,
        score.inter + score.intra + score.box_penalty,
        score.torsional_penalty,
    )
}
