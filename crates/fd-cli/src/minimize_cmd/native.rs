use super::{artifact_json, publish_minimum};
use crate::manifest::json_escape;
use crate::writer::minimized_structures;
use crate::CliError;
use fd_chem::PreparedMolecule;
use fd_cli::capability::Profile;
use fd_cli::cpu_runtime::{heavy_atom_indices, FEASIBILITY_BOX_TOLERANCE_ANGSTROM};
use fd_cli::research_api::{minimize_direct, DirectMinimizeProfile, DirectScore};
use fd_core::{Pose, Vec3};
use fd_optim::mc_search::SearchBoxBounds;
use fd_scoring::ad4::Ad4Terms;
use fd_scoring::SearchBox;
use std::path::Path;

fn reported(score: DirectScore) -> f64 {
    match score {
        DirectScore::Ad4(e) => e.inter_plus_torsion(),
    }
}

fn ad4_terms(t: Ad4Terms) -> String {
    format!(
        r#"{{"vdw":{},"hbond":{},"electrostatic":{},"desolvation":{}}}"#,
        t.vdw, t.hbond, t.elec, t.desolv
    )
}

fn score_json(score: DirectScore) -> String {
    match score {
        DirectScore::Ad4(e) => format!(
            concat!(
                r#"{{"reported_score":{},"inter_plus_torsion":{},"intermolecular":{},"intramolecular":{},"box_penalty":{},"search_objective":{},"#,
                r#""torsdof":{},"torsional_penalty":{},"weighted_inter_terms":{},"weighted_intra_terms":{}}}"#
            ),
            reported(score),
            e.inter_plus_torsion(),
            e.inter,
            e.intra,
            e.box_penalty,
            e.search_objective(),
            e.torsion_count,
            e.torsional_penalty,
            e.inter_terms
                .map(ad4_terms)
                .unwrap_or_else(|| "null".into()),
            ad4_terms(e.intra_terms)
        ),
    }
}

pub(super) fn minimize(
    out_dir: &Path,
    receptor: &PreparedMolecule,
    ligand: &PreparedMolecule,
    search_box: SearchBox,
    budget: usize,
) -> Result<(), CliError> {
    let result = minimize_direct(
        receptor,
        ligand,
        DirectMinimizeProfile::Ad4,
        search_box,
        &Pose::identity(ligand.active_torsion_count),
        budget,
    )
    .map_err(CliError::execution)?;
    let label = Profile::Ad4.label();
    let (pdbqt, sdf) = minimized_structures(
        ligand,
        &result.coordinates,
        label,
        reported(result.final_score),
    )
    .map_err(CliError::execution)?;
    let f3 = |v: Vec3| format!("[{},{},{}]", v.x, v.y, v.z);
    let q = result.pose.orientation;
    let world = result.pose.translation
        + ligand
            .to_kinematics()
            .map_err(CliError::execution)?
            .pivot_ref();
    let heavy: Vec<_> = heavy_atom_indices(ligand)
        .into_iter()
        .map(|i| result.coordinates[i])
        .collect();
    let bounds =
        SearchBoxBounds::new(search_box.center, search_box.size).map_err(CliError::execution)?;
    let violation = bounds.max_violation(&heavy);
    publish_minimum(out_dir, pdbqt.as_bytes(), sdf.as_bytes(), |pdbqt, sdf| {
        format!(
            concat!(
                "{{\n",
                r#""schema_version":"fd-minimize-direct-v1","operation":"minimize","backend":"cpu","precision":"fp64","scoring":{},"evaluation_mode":"direct","optimizer":"opt00","energy_unit":"kcal/mol","score_direction":"lower-is-better","#,
                "\n",
                r#""receptor_sha256":{},"ligand_sha256":{},"features_sha256":null,"box":{{"center_angstrom":{},"size_angstrom":{},"penalty_stiffness":{}}},"#,
                "\n",
                r#""initial_score":{},"final_score":{},"final_pose":{{"world_translation_angstrom":{},"quaternion_wxyz":[{},{},{},{}],"torsions_radians":{:?},"max_box_violation_angstrom":{},"feasible":{}}},"#,
                "\n",
                r#""termination":{},"local_evaluation_limit":{},"local_iterations":{},"local_joint_evaluations":{},"total_evaluations":{},"initial_evaluation":"included-in-local-budget","artifacts":[{},{}]"#,
                "\n}}\n"
            ),
            json_escape(label),
            json_escape(&receptor.provenance.input_sha256),
            json_escape(&ligand.provenance.input_sha256),
            f3(search_box.center),
            f3(search_box.size),
            search_box.penalty_stiffness,
            score_json(result.initial_score),
            score_json(result.final_score),
            f3(world),
            q.w(),
            q.x(),
            q.y(),
            q.z(),
            result.pose.torsions,
            violation,
            violation <= FEASIBILITY_BOX_TOLERANCE_ANGSTROM,
            json_escape(&result.termination.to_string()),
            budget,
            result.iterations,
            result.evaluations,
            result.evaluations,
            artifact_json(pdbqt),
            artifact_json(sdf)
        )
    })?;
    println!("backend = cpu\nevaluation_mode = direct\nscoring = {label}");
    println!(
        "initial_reported_score = {:.12}",
        reported(result.initial_score)
    );
    println!(
        "final_reported_score = {:.12}",
        reported(result.final_score)
    );
    println!("local_joint_evaluations = {}", result.evaluations);
    println!("termination = {}", result.termination);
    println!("manifest = {}", out_dir.join("manifest.json").display());
    Ok(())
}
