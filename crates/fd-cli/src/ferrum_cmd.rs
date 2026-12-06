//! Explicit CPU direct FerrumScore S0 CLI; does not use Vina reporting.
use crate::CliError;
use fd_chem::ferrum::PreparedFerrum;
use fd_chem::PreparedMolecule;
use fd_scoring::ferrum::{PROFILE_ID, S1_PROFILE_ID};

use crate::ferrum_features::{load_features_file, FEATURES_SCHEMA};

pub(crate) fn score(
    receptor: &PreparedMolecule,
    ligand: &PreparedMolecule,
    cuda_ordinal: Option<i32>,
) -> Result<(), CliError> {
    let prepared =
        PreparedFerrum::new(receptor, ligand).map_err(|e| CliError::usage(e.to_string()))?;
    let evaluated = if let Some(ordinal) = cuda_ordinal {
        let session = fd_cuda::CudaSession::new(ordinal).map_err(CliError::execution)?;
        fd_cuda::ferrum::evaluate_s0(
            &session,
            &prepared.receptor,
            &prepared.ligand,
            &prepared.intra_pairs,
        )
        .map_err(CliError::execution)?
    } else {
        prepared.evaluate().map_err(CliError::execution)?
    };
    let t = evaluated.terms;
    println!("FerrumScore S0 — experimental physical score, not binding affinity");
    if let Some(ordinal) = cuda_ordinal {
        println!("backend = cuda");
        println!("precision = fp32 (fp64 host component sums)");
        println!("device_ordinal = {ordinal}");
        println!("ptx_sha256 = {}", fd_cuda::grid_ptx_sha256());
        println!("ptx_source = {}", crate::dock::CUDA_PTX_SOURCE);
        println!("joint_evaluations = 1");
        println!("local_optimizer_evaluations = 0");
    }
    println!("scoring = ferrum-s0");
    println!("profile_id = {PROFILE_ID}");
    println!("evaluation_mode = direct");
    println!("pose = identity");
    println!("energy_unit = kcal/mol");
    println!("score_direction = lower_is_better");
    println!("receptor_heavy_atoms = {}", prepared.receptor.len());
    println!("ligand_heavy_atoms = {}", prepared.ligand.len());
    println!("intramolecular_pairs = {}", prepared.intra_pairs.len());
    println!("inter_lj_repulsive = {:.12}", t.inter_lj_repulsive);
    println!("inter_lj_attractive = {:.12}", t.inter_lj_attractive);
    println!("inter_steric_barrier = {:.12}", t.inter_steric_barrier);
    println!("intra_lj_repulsive = {:.12}", t.intra_lj_repulsive);
    println!("intra_lj_attractive = {:.12}", t.intra_lj_attractive);
    println!("ferrum_physical_score = {:.12}", t.total());
    Ok(())
}

/// Explicit CPU direct FerrumScore S1 (partial): S0 plus hydrophobic,
/// heavy-atom H-bond cone and screened formal-charge terms. Every feature is
/// declared in an `fd-ferrum-features-v1` file; nothing is perceived.
pub(crate) fn score_s1(
    receptor: &PreparedMolecule,
    ligand: &PreparedMolecule,
    features_path: &str,
) -> Result<(), CliError> {
    let prepared =
        PreparedFerrum::new(receptor, ligand).map_err(|e| CliError::usage(e.to_string()))?;
    let file = load_features_file(features_path).map_err(CliError::usage)?;
    let features = file
        .resolve(&prepared, receptor, ligand)
        .map_err(CliError::usage)?;
    let evaluated = prepared
        .evaluate_s1(&features.receptor, &features.ligand)
        .map_err(|e| CliError::usage(format!("{features_path}: {e}")))?;
    let t = evaluated.terms;
    let p = t.physical;
    let [rh, rc, rd, ra, lh, lc, ld, la] = file.counts();
    println!("FerrumScore S1 (partial) — experimental, not binding affinity");
    println!("scoring = ferrum-s1");
    println!("profile_id = {S1_PROFILE_ID}");
    println!("evaluation_mode = direct");
    println!("pose = identity");
    println!("energy_unit = kcal/mol");
    println!("score_direction = lower_is_better");
    println!("features_schema = {FEATURES_SCHEMA}");
    println!("features_sha256 = {}", file.sha256);
    println!("receptor_features = hydrophobes:{rh} charge_groups:{rc} hbond_donors:{rd} hbond_acceptors:{ra}");
    println!("ligand_features = hydrophobes:{lh} charge_groups:{lc} hbond_donors:{ld} hbond_acceptors:{la}");
    println!("not_included = pi_stacking,cation_pi,halogen_bond,metal_coordination,torsion_strain");
    println!("receptor_heavy_atoms = {}", prepared.receptor.len());
    println!("ligand_heavy_atoms = {}", prepared.ligand.len());
    println!("intramolecular_pairs = {}", prepared.intra_pairs.len());
    println!("inter_lj_repulsive = {:.12}", p.inter_lj_repulsive);
    println!("inter_lj_attractive = {:.12}", p.inter_lj_attractive);
    println!("inter_steric_barrier = {:.12}", p.inter_steric_barrier);
    println!("intra_lj_repulsive = {:.12}", p.intra_lj_repulsive);
    println!("intra_lj_attractive = {:.12}", p.intra_lj_attractive);
    println!("ferrum_physical_score = {:.12}", p.total());
    println!("interaction_hydrophobic = {:.12}", t.hydrophobic);
    println!("interaction_hydrogen_bond = {:.12}", t.hydrogen_bond);
    println!(
        "interaction_screened_formal_charge = {:.12}",
        t.screened_formal_charge
    );
    println!("ferrum_interaction_score = {:.12}", t.interaction_total());
    println!("ferrum_s1_score = {:.12}", t.total());
    Ok(())
}

pub(crate) fn load_s2_evaluator(
    receptor: &PreparedMolecule,
    ligand: &PreparedMolecule,
    features_path: &str,
    parameters_path: &str,
) -> Result<(fd_scoring::ferrum_pose::FerrumPoseEvaluator, String, String), CliError> {
    crate::ferrum_features::s2::load(receptor, ligand, features_path, parameters_path)
        .map_err(CliError::usage)
}

pub(crate) fn score_s2(
    receptor: &PreparedMolecule,
    ligand: &PreparedMolecule,
    features_path: &str,
    parameters_path: &str,
    format: &str,
) -> Result<(), CliError> {
    use fd_scoring::ferrum_pose::FerrumScratch;
    let (evaluator, feature_sha, param_sha) =
        load_s2_evaluator(receptor, ligand, features_path, parameters_path)?;
    let e = evaluator
        .evaluate(
            &fd_core::Pose::identity(ligand.active_torsion_count),
            &mut FerrumScratch::new(),
        )
        .map_err(CliError::execution)?;
    let t = e
        .s2_terms
        .ok_or_else(|| CliError::execution("missing S2 term report"))?;
    let p = e.terms.physical;
    let fields = [
        ("inter_lj_repulsive", p.inter_lj_repulsive),
        ("inter_lj_attractive", p.inter_lj_attractive),
        ("inter_steric_barrier", p.inter_steric_barrier),
        ("intra_lj_repulsive", p.intra_lj_repulsive),
        ("intra_lj_attractive", p.intra_lj_attractive),
        ("hydrophobic", e.terms.hydrophobic),
        ("hydrogen_bond", e.terms.hydrogen_bond),
        ("screened_formal_charge", e.terms.screened_formal_charge),
        ("pi_stacking", t.pi_stacking),
        ("cation_pi", t.cation_pi),
        ("halogen_bond", t.halogen_bond),
        ("ferrum_s1_score", e.terms.total()),
        ("reported_score", e.energy()),
    ];
    let rec_identity = fd_chem::ferrum::molecule_identity(receptor);
    let lig_identity = fd_chem::ferrum::molecule_identity(ligand);
    let labels = [
        ("receptor_prepared_sha256", rec_identity.as_str()),
        ("ligand_prepared_sha256", lig_identity.as_str()),
        ("scoring", "ferrum-s2"),
        ("profile_id", e.profile),
        ("backend", "cpu"),
        ("precision", "fp64"),
        ("mode", "direct"),
        ("pose", "identity"),
        ("energy_unit", "kcal/mol"),
        ("features_sha256", &feature_sha),
        ("parameters_sha256", &param_sha),
        ("receptor_sha256", &receptor.provenance.input_sha256),
        ("ligand_sha256", &ligand.provenance.input_sha256),
    ];
    if format == "tsv" {
        println!(
            "{}",
            labels
                .iter()
                .map(|(k, _)| *k)
                .chain(fields.iter().map(|(k, _)| *k))
                .collect::<Vec<_>>()
                .join("\t")
        );
        println!(
            "{}",
            labels
                .iter()
                .map(|(_, v)| v.to_string())
                .chain(fields.iter().map(|(_, v)| v.to_string()))
                .collect::<Vec<_>>()
                .join("\t")
        );
    } else {
        println!(
            "{{{}}}",
            labels
                .iter()
                .map(|(k, v)| format!("\"{k}\":{}", crate::manifest::json_escape(v)))
                .chain(fields.iter().map(|(k, v)| format!("\"{k}\":{v}")))
                .collect::<Vec<_>>()
                .join(",")
        );
    }
    Ok(())
}
