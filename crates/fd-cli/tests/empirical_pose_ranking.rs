//! Focused CLI integration and finite-difference gradient tests for opt-in
//! `--pose-ranking` (wide-pool empirical ranking and post-search empirical BFGS
//! refinement).

use fd_chem::descriptors::{build_receptor_chem_cache, build_static_chem_topology};
use fd_chem::{build_molecular_system_with_profile, load_prepared_molecule};
use fd_core::{MolecularKinematics, Pose, UnitQuaternion, Vec3};
use fd_scoring::empirical::{
    EmpiricalEvalScratch, EmpiricalPoseEvalScratch, EmpiricalScoringProfile, HydrogenGeometryMode,
    PreparedEmpiricalEvaluator, PreparedEmpiricalPoseEvaluator,
};
use fd_scoring::{PreparedDirectEvaluator, ScoringProfileId, SearchBox, VinaPairScorer};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

#[path = "support/sdf.rs"]
mod sdf;

fn bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_ferrumdock"))
}

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/pdb_complexes")
        .join(name)
}

fn tmp_dir(tag: &str) -> PathBuf {
    let dir =
        std::env::temp_dir().join(format!("fd-pose-ranking-test-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn load_box_json(path: &Path) -> SearchBox {
    let text = fs::read_to_string(path).unwrap();
    let nums = |key: &str| -> [f64; 3] {
        let start = text.find(key).unwrap();
        let bracket = text[start..].find('[').unwrap() + start + 1;
        let end = text[bracket..].find(']').unwrap() + bracket;
        let vals: Vec<f64> = text[bracket..end]
            .split(',')
            .map(|s| s.trim().parse::<f64>().unwrap())
            .collect();
        [vals[0], vals[1], vals[2]]
    };
    let c = nums("\"center\"");
    let s = nums("\"size\"");
    SearchBox::new(Vec3::new(c[0], c[1], c[2]), Vec3::new(s[0], s[1], s[2])).unwrap()
}

fn parse_pdbqt_models(path: &Path) -> Vec<Vec<(u32, Vec3)>> {
    parse_pdbqt_selected(path, false)
}

fn parse_pdbqt_selected(path: &Path, heavy_only: bool) -> Vec<Vec<(u32, Vec3)>> {
    let mut models = Vec::new();
    let mut current: Option<Vec<(u32, Vec3)>> = None;
    for line in fs::read_to_string(path).unwrap().lines() {
        if line.starts_with("MODEL ") {
            current = Some(Vec::new());
        } else if line.starts_with("ENDMDL") {
            if let Some(m) = current.take() {
                models.push(m);
            }
        } else if (line.starts_with("ATOM  ") || line.starts_with("HETATM")) && line.len() >= 54 {
            if heavy_only && matches!(line[77..].trim(), "H" | "HD" | "HS") {
                continue;
            }
            if let Some(m) = current.as_mut() {
                let serial: u32 = line[6..11].trim().parse().unwrap();
                let x: f64 = line[30..38].trim().parse().unwrap();
                let y: f64 = line[38..46].trim().parse().unwrap();
                let z: f64 = line[46..54].trim().parse().unwrap();
                m.push((serial, Vec3::new(x, y, z)));
            }
        }
    }
    models
}

fn score_pdbqt_model_empirical(
    cpx: &str,
    profile: EmpiricalScoringProfile,
    model_atoms: &[(u32, Vec3)],
) -> f64 {
    let f = fixture(cpx);
    let receptor = load_prepared_molecule(&f.join("receptor.fdmol")).unwrap();
    let ligand = load_prepared_molecule(&f.join("ligand.fdmol")).unwrap();
    let search_box = load_box_json(&f.join("box.json"));
    let mut coords = vec![Vec3::ZERO; ligand.atoms.len()];
    for (idx, atom) in ligand.atoms.iter().enumerate() {
        let (_, pos) = model_atoms
            .iter()
            .find(|(s, _)| *s == atom.raw.serial)
            .expect("missing atom serial in PDBQT model");
        coords[idx] = *pos;
    }
    let mut system = build_molecular_system_with_profile(
        &receptor,
        &ligand,
        search_box,
        VinaPairScorer::for_profile(ScoringProfileId::Vina),
        ScoringProfileId::Vina,
    )
    .unwrap();
    system.kinematics = MolecularKinematics::new(coords.clone(), Vec3::ZERO, vec![]).unwrap();
    let direct = PreparedDirectEvaluator::new(&system)
        .unwrap()
        .evaluate_pose(&Pose::identity(0))
        .unwrap();
    let h_mode = HydrogenGeometryMode::Explicit;
    let rec_cache = build_receptor_chem_cache(&receptor, h_mode, 8.0).unwrap();
    let lig_topo = build_static_chem_topology(&ligand, h_mode).unwrap();
    let emp_eval = PreparedEmpiricalEvaluator::new(&rec_cache, &lig_topo, profile, h_mode).unwrap();
    let mut scratch = EmpiricalEvalScratch::new(&lig_topo);
    emp_eval
        .evaluate_energy(&coords, Some(direct.breakdown), &mut scratch)
        .unwrap()
        .empirical_total
}

fn parse_scores_tsv(path: &Path) -> (Vec<String>, Vec<Vec<String>>) {
    let text = fs::read_to_string(path).unwrap();
    let mut lines = text.lines().filter(|l| !l.trim().is_empty());
    let header: Vec<String> = lines
        .next()
        .unwrap()
        .split('\t')
        .map(str::to_owned)
        .collect();
    let rows = lines
        .map(|l| l.split('\t').map(str::to_owned).collect())
        .collect();
    (header, rows)
}

#[test]
fn default_pose_ranking_matches_omitted_flag_byte_for_byte() {
    let f = fixture("1stp");
    let root = tmp_dir("default");
    let out_omitted = root.join("omitted");
    let out_explicit = root.join("explicit");

    for (out, extra) in [
        (&out_omitted, vec![]),
        (&out_explicit, vec!["--pose-ranking", "default"]),
    ] {
        let mut cmd = Command::new(bin());
        cmd.args([
            "dock",
            "--receptor",
            f.join("receptor.fdmol").to_str().unwrap(),
            "--ligand",
            f.join("ligand.fdmol").to_str().unwrap(),
            "--box-json",
            f.join("box.json").to_str().unwrap(),
            "--backend",
            "cpu",
            "--scoring",
            "vina",
            "--seed",
            "42",
            "--exhaustiveness",
            "2",
            "--mc-steps",
            "4",
            "--local-evals",
            "64",
            "--cpu-threads",
            "1",
            "--out-dir",
            out.to_str().unwrap(),
        ])
        .args(extra);
        let status = cmd.status().unwrap();
        assert!(status.success(), "dock failed for {out:?}");
    }

    assert_eq!(
        fs::read_to_string(out_omitted.join("scores.tsv")).unwrap(),
        fs::read_to_string(out_explicit.join("scores.tsv")).unwrap()
    );
    assert_eq!(
        fs::read_to_string(out_omitted.join("poses.pdbqt")).unwrap(),
        fs::read_to_string(out_explicit.join("poses.pdbqt")).unwrap()
    );
    assert_eq!(
        fs::read_to_string(out_omitted.join("poses.sdf")).unwrap(),
        fs::read_to_string(out_explicit.join("poses.sdf")).unwrap()
    );
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn empirical_pose_ranking_profiles_succeed_on_10gs_and_1stp() {
    let root = tmp_dir("emp");
    for cpx in ["10gs", "1stp"] {
        let f = fixture(cpx);
        for profile in [
            "empirical-core-v1",
            "empirical-core-v1-ms3",
            "empirical-rank-v2-fitted",
            "empirical-core-v1-refine",
            "empirical-rank-v2-fitted-refine",
        ] {
            let out = root.join(format!("{cpx}-{profile}"));
            let status = Command::new(bin())
                .args([
                    "dock",
                    "--receptor",
                    f.join("receptor.fdmol").to_str().unwrap(),
                    "--ligand",
                    f.join("ligand.fdmol").to_str().unwrap(),
                    "--box-json",
                    f.join("box.json").to_str().unwrap(),
                    "--backend",
                    "cpu",
                    "--scoring",
                    "vina",
                    "--seed",
                    "42",
                    "--exhaustiveness",
                    "2",
                    "--mc-steps",
                    "4",
                    "--local-evals",
                    "64",
                    "--cpu-threads",
                    "1",
                    "--pose-ranking",
                    profile,
                    "--out-dir",
                    out.to_str().unwrap(),
                ])
                .status()
                .unwrap();
            assert!(status.success(), "dock failed for {cpx} {profile}");
            assert!(out.join("scores.tsv").exists());
            assert!(out.join("poses.pdbqt").exists());
            assert!(out.join("poses.sdf").exists());
            let manifest = fs::read_to_string(out.join("manifest.json")).unwrap();
            assert!(manifest.contains(&format!(
                "\"empirical_policy\": \"{profile};report=final-rank1-intra-v1;pool=20;"
            )));
            if profile == "empirical-core-v1-ms3" {
                let prior = root.join(format!("{cpx}-empirical-core-v1"));
                let base = parse_pdbqt_models(&prior.join("poses.pdbqt"));
                let ms3 = parse_pdbqt_models(&out.join("poses.pdbqt"));
                assert_eq!(base.len(), ms3.len());
                let k = base.len().min(3);
                assert_eq!(base[k..], ms3[k..]);
                assert!(base[..k].iter().all(|p| ms3[..k].contains(p)));
            }
            let (header, rows) = parse_scores_tsv(&out.join("scores.tsv"));
            assert!(!rows.is_empty(), "empty scores.tsv for {cpx} {profile}");
            assert_eq!(rows[0][0], "1", "rank 1 missing for {cpx} {profile}");
            let rmsd_col = header
                .iter()
                .position(|h| h.contains("rmsd_from_best"))
                .expect("scores.tsv missing rmsd_from_best column");
            // 10gs seed 42 / core-v1 changes rank 1 without moving any atoms.
            let intra = header.iter().position(|h| h == "intramolecular").unwrap();
            let reference = header
                .iter()
                .position(|h| h == "intramolecular_reference")
                .unwrap();
            for row in &rows {
                assert_eq!(row[reference], rows[0][intra], "{cpx} {profile}");
            }
            let rmsd0: f64 = rows[0][rmsd_col].parse().unwrap();
            assert!(
                rmsd0.abs() < 1e-9,
                "rank-1 rmsd_from_best must be 0.0, got {rmsd0} for {cpx} {profile}"
            );
        }
    }
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn wide_pool_empirical_ranking_expands_internal_pool_and_truncates_to_num_modes() {
    let f = fixture("10gs");
    let root = tmp_dir("wide-pool");

    let run = |tag: &str, extra: &[&str]| -> PathBuf {
        let out = root.join(tag);
        let status = Command::new(bin())
            .args([
                "dock",
                "--receptor",
                f.join("receptor.fdmol").to_str().unwrap(),
                "--ligand",
                f.join("ligand.fdmol").to_str().unwrap(),
                "--box-json",
                f.join("box.json").to_str().unwrap(),
                "--backend",
                "cpu",
                "--scoring",
                "vina",
                "--seed",
                "42",
                "--exhaustiveness",
                "6",
                "--mc-steps",
                "16",
                "--local-evals",
                "64",
                "--num-modes",
                "3",
                "--cpu-threads",
                "1",
                "--out-dir",
                out.to_str().unwrap(),
            ])
            .args(extra)
            .status()
            .unwrap();
        assert!(status.success(), "dock failed for {tag}");
        out
    };

    let out_narrow = run(
        "narrow3",
        &[
            "--pose-ranking",
            "empirical-core-v1",
            "--pose-ranking-pool",
            "3",
        ],
    );
    let out_default_wide = run("wide_default", &["--pose-ranking", "empirical-core-v1"]);
    let out_explicit_wide20 = run(
        "wide20",
        &[
            "--pose-ranking",
            "empirical-core-v1",
            "--pose-ranking-pool",
            "20",
        ],
    );

    // Default empirical wide pool equals explicit --pose-ranking-pool 20 byte-for-byte.
    assert_eq!(
        fs::read_to_string(out_default_wide.join("scores.tsv")).unwrap(),
        fs::read_to_string(out_explicit_wide20.join("scores.tsv")).unwrap()
    );
    assert_eq!(
        fs::read_to_string(out_default_wide.join("poses.pdbqt")).unwrap(),
        fs::read_to_string(out_explicit_wide20.join("poses.pdbqt")).unwrap()
    );

    // Final output is truncated to requested --num-modes 3 and manifest records requested 3.
    let (_, rows_wide) = parse_scores_tsv(&out_default_wide.join("scores.tsv"));
    let models_wide = parse_pdbqt_models(&out_default_wide.join("poses.pdbqt"));
    assert_eq!(rows_wide.len(), 3);
    assert_eq!(models_wide.len(), 3);
    let manifest_wide = fs::read_to_string(out_default_wide.join("manifest.json")).unwrap();
    assert!(manifest_wide.contains("\"num_modes_requested\": 3"));
    assert!(manifest_wide.contains("\"num_modes_written\": 3"));

    // Wide pool rank-1 empirical score must be <= narrow pool rank-1 empirical score.
    let models_narrow = parse_pdbqt_models(&out_narrow.join("poses.pdbqt"));
    let e_narrow = score_pdbqt_model_empirical(
        "10gs",
        EmpiricalScoringProfile::core_v1(),
        &models_narrow[0],
    );
    let e_wide =
        score_pdbqt_model_empirical("10gs", EmpiricalScoringProfile::core_v1(), &models_wide[0]);
    assert!(
        e_wide <= e_narrow + 1e-9,
        "wide-pool rank-1 score ({e_wide:.6}) should be <= narrow-pool ({e_narrow:.6})"
    );
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn empirical_local_refinement_improves_or_preserves_empirical_score() {
    let root = tmp_dir("refine");
    for (cpx, base_prof, ref_prof, profile_fn) in [
        (
            "10gs",
            "empirical-core-v1",
            "empirical-core-v1-refine",
            EmpiricalScoringProfile::core_v1 as fn() -> EmpiricalScoringProfile,
        ),
        (
            "1stp",
            "empirical-core-v1",
            "empirical-core-v1-refine",
            EmpiricalScoringProfile::core_v1 as fn() -> EmpiricalScoringProfile,
        ),
    ] {
        let f = fixture(cpx);
        let run = |tag: &str, extra: &[&str]| -> PathBuf {
            let out = root.join(format!("{cpx}-{tag}"));
            let status = Command::new(bin())
                .args([
                    "dock",
                    "--receptor",
                    f.join("receptor.fdmol").to_str().unwrap(),
                    "--ligand",
                    f.join("ligand.fdmol").to_str().unwrap(),
                    "--box-json",
                    f.join("box.json").to_str().unwrap(),
                    "--backend",
                    "cpu",
                    "--scoring",
                    "vina",
                    "--seed",
                    "42",
                    "--exhaustiveness",
                    "4",
                    "--mc-steps",
                    "8",
                    "--local-evals",
                    "64",
                    "--num-modes",
                    "5",
                    "--cpu-threads",
                    "1",
                    "--out-dir",
                    out.to_str().unwrap(),
                ])
                .args(extra)
                .status()
                .unwrap();
            assert!(status.success(), "dock failed for {cpx} {tag}");
            out
        };

        let out_rank = run("rank", &["--pose-ranking", base_prof]);
        let out_refine = run(
            "refine",
            &[
                "--pose-ranking",
                ref_prof,
                "--empirical-refine-top-k",
                "10",
                "--empirical-refine-evals",
                "32",
            ],
        );

        let models_rank = parse_pdbqt_models(&out_rank.join("poses.pdbqt"));
        let models_refine = parse_pdbqt_models(&out_refine.join("poses.pdbqt"));
        assert!(!models_refine.is_empty() && models_refine.len() <= 5);

        let e_rank = score_pdbqt_model_empirical(cpx, profile_fn(), &models_rank[0]);
        let e_refine = score_pdbqt_model_empirical(cpx, profile_fn(), &models_refine[0]);
        assert!(
            e_refine <= e_rank + 1e-6,
            "{cpx}: refined rank-1 score ({e_refine:.6}) worse than unrefined ({e_rank:.6})"
        );
    }
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn prepared_empirical_pose_evaluator_matches_fd_on_real_complexes() {
    let h = 1e-6;
    for cpx in ["3ptb", "1stp", "10gs"] {
        let f = fixture(cpx);
        let receptor = load_prepared_molecule(&f.join("receptor.fdmol")).unwrap();
        let ligand = load_prepared_molecule(&f.join("ligand.fdmol")).unwrap();
        let search_box = load_box_json(&f.join("box.json"));
        let system = build_molecular_system_with_profile(
            &receptor,
            &ligand,
            search_box,
            VinaPairScorer::for_profile(ScoringProfileId::Vina),
            ScoringProfileId::Vina,
        )
        .unwrap();
        let h_mode = HydrogenGeometryMode::Explicit;
        let rec_cache = build_receptor_chem_cache(&receptor, h_mode, 8.0).unwrap();
        let lig_topo = build_static_chem_topology(&ligand, h_mode).unwrap();

        let n_tors = system.kinematics.joints().len();
        let torsions: Vec<f64> = (0..n_tors).map(|i| 0.03 * ((i % 5) as f64 - 2.0)).collect();
        let pose = Pose {
            translation: Vec3::new(0.08, -0.06, 0.05),
            orientation: UnitQuaternion::from_rotation_vector(Vec3::new(0.04, -0.05, 0.03))
                .unwrap(),
            torsions,
        };

        let vinardo_system = build_molecular_system_with_profile(
            &receptor,
            &ligand,
            search_box,
            VinaPairScorer::for_profile(ScoringProfileId::Vinardo),
            ScoringProfileId::Vinardo,
        )
        .unwrap();

        for (label, profile) in [
            ("core_v1", EmpiricalScoringProfile::core_v1()),
            ("core_v2", EmpiricalScoringProfile::core_v2()),
            (
                "rank_v2_fitted",
                EmpiricalScoringProfile::rank_v2_fitted().unwrap(),
            ),
        ] {
            let uses_vinardo = profile.uses_vinardo_blend();
            let mut eval = PreparedEmpiricalPoseEvaluator::new(
                &system, &rec_cache, &lig_topo, profile, h_mode,
            )
            .unwrap();
            let mut scratch = EmpiricalPoseEvalScratch::new(&lig_topo);
            if uses_vinardo {
                // Fail-closed check: core_v2 without Vinardo system must return Err.
                assert!(
                    eval.evaluate_pose_with_scratch(&pose, &mut scratch)
                        .is_err(),
                    "{cpx}/{label}: expected Err when Vinardo system is not attached"
                );
                eval = eval.with_vinardo_system(&vinardo_system).unwrap();
            }
            let base = eval
                .evaluate_pose_with_scratch(&pose, &mut scratch)
                .unwrap();
            assert_eq!(base.param_gradient.len(), pose.dof());

            // Exact formula-parity check for Panel-v2-promoted core_v2 (A8_promoted_combined):
            //   core_v2 == 0.75*vina_sum + 0.25*vinardo_sum + (core_v1 - vina_sum) + pb_wall_76
            if label == "core_v2" {
                let core_v1_eval = PreparedEmpiricalEvaluator::new(
                    &rec_cache,
                    &lig_topo,
                    EmpiricalScoringProfile::core_v1(),
                    h_mode,
                )
                .unwrap();
                let mut e_scratch = fd_scoring::empirical::EmpiricalEvalScratch::new(&lig_topo);
                let v1_bd = core_v1_eval
                    .evaluate_energy(
                        &base.atom_coords,
                        Some(base.direct_breakdown),
                        &mut e_scratch,
                    )
                    .unwrap();
                let vina_sum =
                    base.direct_breakdown.intermolecular + base.direct_breakdown.intramolecular;
                let vinardo_sum =
                    base.empirical_breakdown.vinardo_inter + base.empirical_breakdown.vinardo_intra;
                let expected_core_v2 = 0.75 * vina_sum
                    + 0.25 * vinardo_sum
                    + (v1_bd.empirical_total - vina_sum)
                    + base.empirical_breakdown.pb_wall;
                let diff = (base.empirical_breakdown.empirical_total - expected_core_v2).abs();
                assert!(
                    diff < 1e-12,
                    "{cpx}/core_v2 formula parity failed: got={:.12} expected={:.12} diff={diff:.3e}",
                    base.empirical_breakdown.empirical_total,
                    expected_core_v2
                );
                // Also verify fail-closed on PreparedEmpiricalEvaluator::evaluate_energy without Vinardo.
                assert!(
                    eval.empirical()
                        .evaluate_energy(
                            &base.atom_coords,
                            Some(base.direct_breakdown),
                            &mut e_scratch,
                        )
                        .is_err(),
                    "{cpx}/core_v2: evaluate_energy without Vinardo must fail closed"
                );
            }

            for d in 0..pose.dof() {
                let mut dp = vec![0.0; pose.dof()];
                dp[d] = h;
                let mut dm = vec![0.0; pose.dof()];
                dm[d] = -h;
                let ep = eval
                    .evaluate_pose_with_scratch(&pose.retract(&dp).unwrap(), &mut scratch)
                    .unwrap()
                    .total_objective;
                let em = eval
                    .evaluate_pose_with_scratch(&pose.retract(&dm).unwrap(), &mut scratch)
                    .unwrap()
                    .total_objective;
                let fd = (ep - em) / (2.0 * h);
                let an = base.param_gradient[d];
                let abs = (an - fd).abs();
                let rel = abs / an.abs().max(fd.abs()).max(1.0);
                assert!(
                    abs <= 1e-5 || rel <= 1e-5,
                    "{cpx}/{label} dof {d}: analytic={an:.12e} fd={fd:.12e} abs={abs:.3e} rel={rel:.3e}"
                );
            }
        }

        // Also verify R2 PreparedPbClashPolishEvaluator (direct Vina + PB wall + tether)
        // against central finite differences across all pose DOFs.
        let anchor_coords: Vec<Vec3> = ligand
            .atoms
            .iter()
            .map(|a| a.raw.position_angstrom)
            .collect();
        let heavy_idx: Vec<usize> = ligand
            .atoms
            .iter()
            .enumerate()
            .filter(|(_, a)| a.element != fd_chem::Element::H)
            .map(|(i, _)| i)
            .collect();
        let polish_eval = fd_scoring::empirical::PreparedPbClashPolishEvaluator::new(
            &system,
            &rec_cache,
            &lig_topo,
            h_mode,
            anchor_coords,
            heavy_idx,
            1.15, // high gamma so real close contacts activate the smooth Pauli wall
            2.0,
        )
        .unwrap();
        let mut p_scratch = EmpiricalPoseEvalScratch::new(&lig_topo);
        let p_base = polish_eval
            .evaluate_pose_with_scratch(&pose, &mut p_scratch)
            .unwrap();
        assert!(
            p_base.wall_energy > 0.0,
            "{cpx}: expected active wall at gamma=1.15"
        );
        assert!(
            p_base.tether_energy > 0.0,
            "{cpx}: expected active tether at perturbed pose"
        );
        for d in 0..pose.dof() {
            let mut dp = vec![0.0; pose.dof()];
            dp[d] = h;
            let mut dm = vec![0.0; pose.dof()];
            dm[d] = -h;
            let ep = polish_eval
                .evaluate_pose_with_scratch(&pose.retract(&dp).unwrap(), &mut p_scratch)
                .unwrap()
                .total_objective;
            let em = polish_eval
                .evaluate_pose_with_scratch(&pose.retract(&dm).unwrap(), &mut p_scratch)
                .unwrap()
                .total_objective;
            let fd = (ep - em) / (2.0 * h);
            let an = p_base.param_gradient[d];
            let abs = (an - fd).abs();
            let rel = abs / an.abs().max(fd.abs()).max(1.0);
            assert!(
                abs <= 1e-5 || rel <= 1e-5,
                "{cpx}/pb_polish dof {d}: analytic={an:.12e} fd={fd:.12e} abs={abs:.3e} rel={rel:.3e}"
            );
        }
    }
}

#[test]
fn invalid_or_incompatible_pose_ranking_fails_with_exit_2() {
    let f = fixture("1stp");
    let root = tmp_dir("bad");
    let cases: &[(&str, &str, &[&str])] = &[
        ("vina", "nonexistent-profile", &[]),
        ("vina", "empirical-core-v1-ms3", &["--pb-clash-polish"]),
        (
            "vina",
            "empirical-core-v1-ms3",
            &["--pose-ranking-pre-rmsd", "1.5"],
        ),
        ("vinardo", "empirical-core-v1", &[]),
        ("vinardo", "empirical-core-v1-refine", &[]),
        ("ad4", "empirical-core-v1", &[]),
        ("vina", "default", &["--pose-ranking-pool", "20"]),
        ("vina", "default", &["--empirical-refine-evals", "32"]),
        ("vina", "default", &["--empirical-refine-top-k", "10"]),
        (
            "vina",
            "empirical-core-v1",
            &["--empirical-refine-evals", "32"],
        ),
        (
            "vina",
            "empirical-core-v1",
            &["--empirical-refine-top-k", "10"],
        ),
        (
            "vina",
            "empirical-core-v1-refine",
            &["--empirical-refine-evals", "0"],
        ),
        (
            "vina",
            "empirical-core-v1-refine",
            &["--empirical-refine-evals", "300"],
        ),
        ("vina", "empirical-core-v1", &["--pose-ranking-pool", "0"]),
    ];
    for (idx, (scoring, ranking, extra)) in cases.iter().enumerate() {
        let out = root.join(format!("bad-{idx}"));
        let status = Command::new(bin())
            .args([
                "dock",
                "--receptor",
                f.join("receptor.fdmol").to_str().unwrap(),
                "--ligand",
                f.join("ligand.fdmol").to_str().unwrap(),
                "--box-json",
                f.join("box.json").to_str().unwrap(),
                "--backend",
                "cpu",
                "--scoring",
                scoring,
                "--pose-ranking",
                ranking,
                "--out-dir",
                out.to_str().unwrap(),
            ])
            .args(*extra)
            .status()
            .unwrap();
        assert_eq!(
            status.code(),
            Some(2),
            "expected exit 2 for case {idx}: {scoring}/{ranking}/{extra:?}"
        );
    }
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn torsion_bank_is_deterministic_records_manifest_and_combines_with_empirical_ranking() {
    let root = tmp_dir("torsion-bank");
    for cpx in ["10gs", "1stp"] {
        let f = fixture(cpx);
        let run = |tag: &str, extra: &[&str]| -> PathBuf {
            let out = root.join(format!("{cpx}-{tag}"));
            let status = Command::new(bin())
                .args([
                    "dock",
                    "--receptor",
                    f.join("receptor.fdmol").to_str().unwrap(),
                    "--ligand",
                    f.join("ligand.fdmol").to_str().unwrap(),
                    "--box-json",
                    f.join("box.json").to_str().unwrap(),
                    "--backend",
                    "cpu",
                    "--cpu-threads",
                    "1",
                    "--out-dir",
                    out.to_str().unwrap(),
                ])
                .args(extra)
                .status()
                .unwrap();
            assert!(status.success(), "dock failed for {cpx} {tag}");
            out
        };

        // 1. Deterministic CPU Vina MC + empirical-core-v1 across identical repeats
        let base_flags = [
            "--scoring",
            "vina",
            "--seed",
            "42",
            "--exhaustiveness",
            "4",
            "--mc-steps",
            "6",
            "--local-evals",
            "64",
            "--num-modes",
            "5",
            "--init-sampler",
            "torsion-bank",
            "--pose-ranking",
            "empirical-core-v1",
        ];
        let out_a = run("det-a", &base_flags);
        let out_b = run("det-b", &base_flags);
        assert_eq!(
            fs::read_to_string(out_a.join("scores.tsv")).unwrap(),
            fs::read_to_string(out_b.join("scores.tsv")).unwrap()
        );
        assert_eq!(
            fs::read_to_string(out_a.join("poses.pdbqt")).unwrap(),
            fs::read_to_string(out_b.join("poses.pdbqt")).unwrap()
        );
        let manifest_a = fs::read_to_string(out_a.join("manifest.json")).unwrap();
        assert!(
            manifest_a.contains("\"init_sampler\": \"torsion-bank\""),
            "{cpx}: manifest missing init_sampler provenance"
        );

        // 2. Different seed produces distinct trajectory
        let out_s43 = run(
            "seed43",
            &[
                "--scoring",
                "vina",
                "--seed",
                "43",
                "--exhaustiveness",
                "4",
                "--mc-steps",
                "6",
                "--local-evals",
                "64",
                "--num-modes",
                "5",
                "--init-sampler",
                "torsion-bank",
                "--pose-ranking",
                "empirical-core-v1",
            ],
        );
        assert_ne!(
            fs::read_to_string(out_a.join("poses.pdbqt")).unwrap(),
            fs::read_to_string(out_s43.join("poses.pdbqt")).unwrap()
        );

        // 3. Supported with Vinardo CPU MC and steric-cooperative-v1 + empirical-core-v1
        let out_vinardo = run(
            "vinardo",
            &[
                "--scoring",
                "vinardo",
                "--seed",
                "42",
                "--exhaustiveness",
                "2",
                "--mc-steps",
                "4",
                "--local-evals",
                "64",
                "--init-sampler",
                "torsion-bank",
            ],
        );
        assert!(fs::read_to_string(out_vinardo.join("manifest.json"))
            .unwrap()
            .contains("\"init_sampler\": \"torsion-bank\""));

        let out_coop = run(
            "coop",
            &[
                "--scoring",
                "vina",
                "--policy-preset",
                "steric-cooperative-v1",
                "--search-evaluation-budget",
                "1024",
                "--num-modes",
                "5",
                "--seed",
                "42",
                "--init-sampler",
                "torsion-bank",
                "--pose-ranking",
                "empirical-core-v1",
            ],
        );
        assert!(fs::read_to_string(out_coop.join("manifest.json"))
            .unwrap()
            .contains("\"init_sampler\": \"torsion-bank\""));
        let (_, coop_rows) = parse_scores_tsv(&out_coop.join("scores.tsv"));
        assert!(!coop_rows.is_empty() && coop_rows.len() <= 5);
    }

    // 4. Default --init-sampler random matches omitted flag byte-for-byte
    let f = fixture("1stp");
    let out_omit = root.join("1stp-rand-omit");
    let out_rand = root.join("1stp-rand-explicit");
    for (out, extra) in [
        (&out_omit, vec![]),
        (&out_rand, vec!["--init-sampler", "random"]),
    ] {
        let status = Command::new(bin())
            .args([
                "dock",
                "--receptor",
                f.join("receptor.fdmol").to_str().unwrap(),
                "--ligand",
                f.join("ligand.fdmol").to_str().unwrap(),
                "--box-json",
                f.join("box.json").to_str().unwrap(),
                "--backend",
                "cpu",
                "--scoring",
                "vina",
                "--seed",
                "42",
                "--exhaustiveness",
                "2",
                "--mc-steps",
                "4",
                "--local-evals",
                "64",
                "--cpu-threads",
                "1",
                "--out-dir",
                out.to_str().unwrap(),
            ])
            .args(extra)
            .status()
            .unwrap();
        assert!(status.success());
    }
    assert_eq!(
        fs::read_to_string(out_omit.join("scores.tsv")).unwrap(),
        fs::read_to_string(out_rand.join("scores.tsv")).unwrap()
    );
    assert_eq!(
        fs::read_to_string(out_omit.join("poses.pdbqt")).unwrap(),
        fs::read_to_string(out_rand.join("poses.pdbqt")).unwrap()
    );
    assert_eq!(
        fs::read_to_string(out_omit.join("poses.sdf")).unwrap(),
        fs::read_to_string(out_rand.join("poses.sdf")).unwrap()
    );
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn torsion_bank_rejects_unsupported_combinations_with_exit_2() {
    let f = fixture("1stp");
    let root = tmp_dir("torsion-bank-bad");
    let pq_out = root.join("canonical-pq");
    let cases: &[&[&str]] = &[
        &[
            "--backend",
            "cpu",
            "--scoring",
            "vina",
            "--search-strategy",
            "lga",
            "--init-sampler",
            "torsion-bank",
        ],
        &[
            "--backend",
            "cpu",
            "--scoring",
            "vina",
            "--search-strategy",
            "csa",
            "--init-sampler",
            "torsion-bank",
        ],
        &[
            "--backend",
            "cuda",
            "--scoring",
            "vina",
            "--search-strategy",
            "lga",
            "--init-sampler",
            "torsion-bank",
        ],
        &[
            "--backend",
            "cuda",
            "--scoring",
            "vina",
            "--search-strategy",
            "csa",
            "--resident-csa",
            "--init-sampler",
            "torsion-bank",
        ],
        &[
            "--backend",
            "cuda",
            "--scoring",
            "vina",
            "--search-strategy",
            "lga",
            "--resident-lga",
            "--init-sampler",
            "torsion-bank",
        ],
        &[
            "--backend",
            "cpu",
            "--scoring",
            "ad4",
            "--init-sampler",
            "torsion-bank",
        ],
        &[
            "--backend",
            "cuda",
            "--scoring",
            "ad4",
            "--init-sampler",
            "torsion-bank",
        ],
        &[
            "--backend",
            "cpu",
            "--scoring",
            "vina",
            "--search-evaluation-budget",
            "512",
            "--init-sampler",
            "halton",
        ],
        &[
            "--backend",
            "cpu",
            "--scoring",
            "vina",
            "--parquet-dir",
            pq_out.to_str().unwrap(),
            "--result-schema",
            "v1",
            "--pose-ranking",
            "empirical-core-v1",
        ],
    ];
    for (idx, extra) in cases.iter().enumerate() {
        let out = root.join(format!("bad-{idx}"));
        let status = Command::new(bin())
            .args([
                "dock",
                "--receptor",
                f.join("receptor.fdmol").to_str().unwrap(),
                "--ligand",
                f.join("ligand.fdmol").to_str().unwrap(),
                "--box-json",
                f.join("box.json").to_str().unwrap(),
                "--out-dir",
                out.to_str().unwrap(),
            ])
            .args(*extra)
            .status()
            .unwrap();
        assert_eq!(
            status.code(),
            Some(2),
            "expected exit 2 for case {idx}: {extra:?}"
        );
    }
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn torsion_bank_cooperative_search_completes_all_walkers_with_retries() {
    let f = fixture("10gs");
    let root = tmp_dir("torsion-bank-coop-retry");
    let out_coop = root.join("coop-tb");
    let status = Command::new(bin())
        .args([
            "dock",
            "--receptor",
            f.join("receptor.fdmol").to_str().unwrap(),
            "--ligand",
            f.join("ligand.fdmol").to_str().unwrap(),
            "--box-json",
            f.join("box.json").to_str().unwrap(),
            "--backend",
            "cpu",
            "--scoring",
            "vina",
            "--policy-preset",
            "steric-cooperative-v1",
            "--search-evaluation-budget",
            "2048",
            "--seed",
            "42",
            "--num-modes",
            "5",
            "--cpu-threads",
            "1",
            "--init-sampler",
            "torsion-bank",
            "--out-dir",
            out_coop.to_str().unwrap(),
        ])
        .status()
        .unwrap();
    assert!(status.success(), "cooperative torsion-bank dock failed");
    let manifest = fs::read_to_string(out_coop.join("manifest.json")).unwrap();
    assert!(manifest.contains("\"init_sampler\": \"torsion-bank\""));
    assert!(
        manifest.contains("\"chains_requested\": 16")
            && manifest.contains("\"chains_completed\": 16"),
        "expected all 16 cooperative walkers to initialize with retry-safe torsion-bank:\n{manifest}"
    );
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn r1_r2_r4_empirical_core_v2_pre_rmsd_pb_polish_and_pool_dump_end_to_end() {
    let f = fixture("10gs");
    let root = tmp_dir("r1-r2-r4-e2e");

    // 1. Default empirical-core-v1 without new flags writes NO empirical_pool.json
    //    and remains deterministic across runs.
    let out_v1_a = root.join("v1-a");
    let out_v1_b = root.join("v1-b");
    for out in [&out_v1_a, &out_v1_b] {
        let st = Command::new(bin())
            .args([
                "dock",
                "--receptor",
                f.join("receptor.fdmol").to_str().unwrap(),
                "--ligand",
                f.join("ligand.fdmol").to_str().unwrap(),
                "--box-json",
                f.join("box.json").to_str().unwrap(),
                "--backend",
                "cpu",
                "--scoring",
                "vina",
                "--seed",
                "42",
                "--exhaustiveness",
                "6",
                "--mc-steps",
                "10",
                "--local-evals",
                "48",
                "--num-modes",
                "5",
                "--cpu-threads",
                "1",
                "--pose-ranking",
                "empirical-core-v1",
                "--out-dir",
                out.to_str().unwrap(),
            ])
            .status()
            .unwrap();
        assert!(st.success());
        assert!(!out.join("empirical_pool.json").exists());
    }
    assert_eq!(
        fs::read_to_string(out_v1_a.join("scores.tsv")).unwrap(),
        fs::read_to_string(out_v1_b.join("scores.tsv")).unwrap()
    );
    assert_eq!(
        fs::read_to_string(out_v1_a.join("poses.pdbqt")).unwrap(),
        fs::read_to_string(out_v1_b.join("poses.pdbqt")).unwrap()
    );

    // 2. Full R1 + R2 + R4 stack: empirical-core-v2 + fine 1.25 A pre-rerank pool
    //    + PB clash polish + empirical_pool.json dump.
    let out_v2 = root.join("v2-full");
    let st = Command::new(bin())
        .args([
            "dock",
            "--receptor",
            f.join("receptor.fdmol").to_str().unwrap(),
            "--ligand",
            f.join("ligand.fdmol").to_str().unwrap(),
            "--box-json",
            f.join("box.json").to_str().unwrap(),
            "--backend",
            "cpu",
            "--scoring",
            "vina",
            "--seed",
            "42",
            "--exhaustiveness",
            "6",
            "--mc-steps",
            "10",
            "--local-evals",
            "48",
            "--num-modes",
            "5",
            "--cpu-threads",
            "1",
            "--pose-ranking",
            "empirical-core-v2",
            "--pose-ranking-pool",
            "30",
            "--pose-ranking-pre-rmsd",
            "1.25",
            "--pb-clash-polish",
            "--dump-empirical-pool",
            "--out-dir",
            out_v2.to_str().unwrap(),
        ])
        .status()
        .unwrap();
    assert!(st.success(), "empirical-core-v2 full R1-R4 dock failed");

    // Verify canonical 2.0 A re-clustering on final output poses (non-refining path!).
    let ligand = load_prepared_molecule(&f.join("ligand.fdmol")).unwrap();
    let heavy_idx: Vec<usize> = ligand
        .atoms
        .iter()
        .enumerate()
        .filter(|(_, a)| a.element != fd_chem::Element::H)
        .map(|(i, _)| i)
        .collect();
    let models = parse_pdbqt_models(&out_v2.join("poses.pdbqt"));
    assert!(!models.is_empty() && models.len() <= 5);
    for i in 0..models.len() {
        for j in (i + 1)..models.len() {
            let mut sum_sq = 0.0;
            for &h in &heavy_idx {
                let d = models[i][h].1 - models[j][h].1;
                sum_sq += d.x * d.x + d.y * d.y + d.z * d.z;
            }
            let rmsd = (sum_sq / heavy_idx.len() as f64).sqrt();
            assert!(
                rmsd >= 2.0 - 1e-3,
                "canonical 2.0 A re-clustering violated between modes {} and {}: rmsd={rmsd:.4}",
                i + 1,
                j + 1
            );
        }
    }

    // Verify empirical_pool.json schema & R2 0-drift invariant for non-clashing poses.
    let pool_text = fs::read_to_string(out_v2.join("empirical_pool.json")).unwrap();
    assert!(pool_text.contains("\"schema_version\": \"fd-empirical-pool-v1\""));
    assert!(pool_text.contains("\"pose_ranking\": \"empirical-core-v2\""));
    assert!(pool_text.contains("\"pre_rmsd_cutoff\": 1.250000"));
    assert!(pool_text.contains("\"pb_clash_polish\": true"));
    assert!(pool_text.contains("\"candidates\": ["));
    for required_key in [
        "\"pool_index\":",
        "\"vina_inter\":",
        "\"vina_intra\":",
        "\"vinardo_inter\":",
        "\"vinardo_intra\":",
        "\"vina_sum\":",
        "\"vinardo_sum\":",
        "\"core_v1_score\":",
        "\"ionic_attract\":",
        "\"halo_bond\":",
        "\"pi_stack\":",
        "\"metal_coord\":",
        "\"hbond_geom_resid\":",
        "\"torsion_strain\":",
        "\"torsion_strain_hinge\":",
        "\"pb_wall_76\":",
        "\"rho_min\":",
        "\"pre_polish_rho_min\":",
        "\"polished\":",
        "\"polish_rmsd_shift\":",
        "\"polish_delta_vina\":",
        "\"n_unique_chains\":",
        "\"heavy_coords\":",
        "\"heavy_serials\":",
        "\"raw_terms\":",
        "\"hbond\":",
        "\"electrostatic\":",
        "\"vdw\":",
        "\"buried_polar\":",
        "\"halogen_bond\":",
    ] {
        assert!(
            pool_text.contains(required_key),
            "empirical_pool.json missing required key {required_key}"
        );
    }

    // Check every candidate line: if pre_polish_rho_min >= 0.77, polished must be false
    // and polish_rmsd_shift must be 0.000000.
    let mut n_candidates = 0usize;
    for line in pool_text.lines() {
        let trimmed = line.trim();
        if !trimmed.starts_with("{\"pool_index\":") {
            continue;
        }
        n_candidates += 1;
        if let Some(rest) = trimmed.split("\"pre_polish_rho_min\": ").nth(1) {
            let tok = rest.split(',').next().unwrap().trim();
            if tok != "null" {
                let pre_rho: f64 = tok.parse().unwrap();
                if pre_rho >= 0.77 {
                    assert!(
                        trimmed.contains("\"polished\": false")
                            && trimmed.contains("\"polish_rmsd_shift\": 0.000000"),
                        "R2 zero-drift violated for pre_rho={pre_rho}: {trimmed}"
                    );
                }
            }
        }
    }
    assert!(n_candidates >= models.len());
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn r1_r2_r4_r5_screen_cli_end_to_end_and_negative_controls() {
    let f = fixture("3ptb");
    let root = tmp_dir("r1-r5-screen");
    fs::create_dir_all(&root).unwrap();
    let manifest_path = root.join("manifest.json");
    let manifest_json = format!(
        "{{\n  \"schema_version\": \"fd-screen-manifest-v1\",\n  \"tasks\": [\n    {{\n      \"task_id\": \"t1\",\n      \"receptor\": \"{}\",\n      \"ligand\": \"{}\",\n      \"box_json\": \"{}\"\n    }}\n  ]\n}}\n",
        f.join("receptor.fdmol").display(),
        f.join("ligand.fdmol").display(),
        f.join("box.json").display()
    );
    fs::write(&manifest_path, manifest_json).unwrap();

    let out_ok = root.join("screen-v2");
    let st = Command::new(bin())
        .args([
            "screen",
            "--manifest",
            manifest_path.to_str().unwrap(),
            "--out-dir",
            out_ok.to_str().unwrap(),
            "--backend",
            "cpu",
            "--scoring",
            "vina",
            "--seed",
            "7",
            "--exhaustiveness",
            "4",
            "--mc-steps",
            "6",
            "--local-evals",
            "32",
            "--num-modes",
            "3",
            "--cpu-threads",
            "1",
            "--pose-ranking",
            "empirical-core-v2",
            "--pose-ranking-pool",
            "12",
            "--pose-ranking-pre-rmsd",
            "1.25",
            "--pb-clash-polish",
            "--dump-empirical-pool",
        ])
        .status()
        .unwrap();
    assert!(st.success(), "screen with R1-R4 empirical flags failed");
    assert!(out_ok.join("tasks/t1/empirical_pool.json").is_file());
    let batch_manifest = fs::read_to_string(out_ok.join("batch_manifest.json")).unwrap();
    assert!(batch_manifest.contains("\"pose_ranking\": \"empirical-core-v2\""));
    assert!(batch_manifest.contains("\"pose_ranking_pre_rmsd\": 1.25"));
    assert!(batch_manifest.contains("\"pb_clash_polish\": true"));
    assert!(batch_manifest.contains("\"dump_empirical_pool\": true"));

    // The formerly rejected text-DB combination now stores and exports the pool.
    let db = root.join("screen-v2-pool-db");
    let exported = root.join("screen-v2-pool-export");
    assert!(Command::new(bin())
        .args([
            "screen",
            "--manifest",
            manifest_path.to_str().unwrap(),
            "--out-dir",
            db.to_str().unwrap(),
            "--pose-ranking",
            "empirical-core-v2",
            "--dump-empirical-pool",
            "--result-db",
        ])
        .status()
        .unwrap()
        .success());
    assert!(Command::new(bin())
        .args([
            "export",
            db.to_str().unwrap(),
            "--task-id",
            "t1",
            "--out",
            exported.to_str().unwrap(),
        ])
        .status()
        .unwrap()
        .success());
    let pool = fs::read_to_string(exported.join("empirical_pool.json")).unwrap();
    assert!(pool.contains("empirical-core-v2") && pool.contains("\"candidates\""));

    // Negative controls on screen (must exit 2).
    let bad_cases: &[&[&str]] = &[
        &["--backend", "cpu", "--policy-preset", "resident-dof-v2"],
        &[
            "--backend",
            "cuda",
            "--preset",
            "resident-wide@1",
            "--search-policy",
            "resident-dof-v2",
        ],
        &["--pose-ranking-pre-rmsd", "1.25"],
        &[
            "--pose-ranking",
            "empirical-core-v2",
            "--pose-ranking-pre-rmsd",
            "2.5",
        ],
        &["--pb-clash-polish"],
        &["--dump-empirical-pool"],
        &[
            "--pose-ranking",
            "empirical-core-v2",
            "--dump-empirical-pool",
            "--result-db",
            "--pose-store",
            "dof",
        ],
    ];
    for (i, extra) in bad_cases.iter().enumerate() {
        let out_bad = root.join(format!("bad-{i}"));
        let st = Command::new(bin())
            .args([
                "screen",
                "--manifest",
                manifest_path.to_str().unwrap(),
                "--out-dir",
                out_bad.to_str().unwrap(),
            ])
            .args(*extra)
            .status()
            .unwrap();
        assert_eq!(
            st.code(),
            Some(2),
            "expected exit 2 for screen case {i}: {extra:?}"
        );
    }
    let _ = fs::remove_dir_all(&root);
}

fn parse_pdbqt_heavy_models(path: &Path) -> Vec<Vec<Vec3>> {
    parse_pdbqt_selected(path, true)
        .into_iter()
        .map(|model| model.into_iter().map(|(_, xyz)| xyz).collect())
        .collect()
}

fn direct_heavy_rmsd(a: &[Vec3], b: &[Vec3]) -> f64 {
    assert_eq!(a.len(), b.len());
    let sum: f64 = a
        .iter()
        .zip(b)
        .map(|(p, q)| (p.x - q.x).powi(2) + (p.y - q.y).powi(2) + (p.z - q.z).powi(2))
        .sum();
    (sum / a.len() as f64).sqrt()
}

#[test]
fn multistage_refinement_reports_endpoint_rmsd_by_candidate() {
    let root = tmp_dir("refinement-endpoints");
    let f = fixture("10gs");
    let run = |tag: &str, flags: &[&str]| {
        let dest = root.join(tag);
        let result = Command::new(bin())
            .args([
                "dock",
                "--backend",
                "cpu",
                "--cpu-threads",
                "1",
                "--seed",
                "42",
                "--exhaustiveness",
                "2",
                "--mc-steps",
                "4",
                "--local-evals",
                "64",
                "--num-modes",
                // Keep the complete start pool: refinement can promote a
                // candidate from outside the original top six on other CPUs.
                if tag == "base" { "20" } else { "6" },
                "--pose-ranking-pool",
                "20",
            ])
            .arg("--receptor")
            .arg(f.join("receptor.fdmol"))
            .arg("--ligand")
            .arg(f.join("ligand.fdmol"))
            .arg("--box-json")
            .arg(f.join("box.json"))
            .arg("--out-dir")
            .arg(&dest)
            .args(flags)
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        let (header, rows) = parse_scores_tsv(&dest.join("scores.tsv"));
        (
            header,
            rows,
            parse_pdbqt_heavy_models(&dest.join("poses.pdbqt")),
        )
    };
    let (_, start, before) = run("base", &["--pose-ranking", "empirical-core-v1"]);
    let (header, rows, after) = run(
        "combined",
        &[
            "--pose-ranking",
            "empirical-core-v1-refine",
            "--refine-direct",
            "minimize",
        ],
    );
    let delta = header
        .iter()
        .position(|h| h == "refinement_rmsd_delta_angstrom")
        .unwrap();
    assert_eq!(after.len(), rows.len());
    assert_eq!(before.len(), start.len());
    assert!(!rows.is_empty());
    for (row, xyz) in rows.iter().zip(after) {
        let i = start
            .iter()
            .position(|s| s[1..4] == row[1..4])
            .unwrap_or_else(|| panic!("missing start identity {:?} in {start:?}", &row[1..4]));
        let expected = direct_heavy_rmsd(&before[i], &xyz);
        let reported = row[delta].parse::<f64>().unwrap();
        // Each endpoint is rounded independently to 0.001 A per axis.
        assert!(
            (expected - reported).abs() <= 3f64.sqrt() * 0.001 + 0.0000005,
            "candidate {}: {expected} vs {reported}",
            row[1]
        );
    }
    std::fs::remove_dir_all(root).unwrap();
}

/// P0-02: the opt-in pool dump keeps the pre-rerank rank and RMSD of every
/// candidate (taken against the pre-rerank rank 1), so a changed winner stays
/// auditable next to the final, re-referenced `scores.tsv`.
#[test]
fn empirical_pool_dump_preserves_pre_rerank_rank_and_rmsd() {
    let root = tmp_dir("p0-02-dump");
    let f = fixture("10gs");
    let out = root.join("dump");
    let status = Command::new(bin())
        .args([
            "dock",
            "--receptor",
            f.join("receptor.fdmol").to_str().unwrap(),
            "--ligand",
            f.join("ligand.fdmol").to_str().unwrap(),
            "--box-json",
            f.join("box.json").to_str().unwrap(),
            "--backend",
            "cpu",
            "--scoring",
            "vina",
            "--seed",
            "42",
            "--exhaustiveness",
            "2",
            "--mc-steps",
            "4",
            "--local-evals",
            "64",
            "--num-modes",
            "6",
            "--cpu-threads",
            "1",
            "--rmsd-metric",
            "direct",
            "--pose-ranking",
            "empirical-core-v1",
            "--dump-empirical-pool",
            "--out-dir",
            out.to_str().unwrap(),
        ])
        .status()
        .unwrap();
    assert!(status.success());
    let text = fs::read_to_string(out.join("empirical_pool.json")).unwrap();
    for field in [
        "fd-empirical-ranking-v1",
        "original_rank",
        "original_reported_score",
        "final_reported_score",
        "input_rmsd_stage",
        "heavy_coords_stage",
        "final_rank",
        "pose_id",
        "search_score",
        "refined_score",
        "empirical_total",
        "empirical_components",
        "parameter_hash",
        "actual_backend",
    ] {
        assert!(text.contains(field), "missing {field}");
    }
    let field = |line: &str, key: &str| -> f64 {
        line.split(&format!("\"{key}\":"))
            .nth(1)
            .unwrap_or_else(|| panic!("missing {key} in {line}"))
            .split([',', '}'])
            .next()
            .unwrap()
            .trim()
            .parse()
            .unwrap()
    };
    let coords = |line: &str| -> Vec<Vec3> {
        let body = line.split("\"heavy_coords\": [").nth(1).unwrap();
        let nums: Vec<f64> = body
            .split(|c: char| !(c.is_ascii_digit() || matches!(c, '.' | '-' | 'e' | 'E' | '+')))
            .filter(|t| !t.is_empty())
            .map(|t| t.parse().unwrap())
            .collect();
        nums.chunks(3)
            .map(|c| Vec3::new(c[0], c[1], c[2]))
            .collect()
    };
    let lines: Vec<&str> = text
        .lines()
        .map(str::trim)
        .filter(|l| l.starts_with("{\"pool_index\":"))
        .collect();
    assert!(lines.len() >= 2);
    let final_rows: Vec<_> = text
        .lines()
        .filter(|l| l.contains("\"original_rank\":"))
        .collect();
    let (header, scores) = parse_scores_tsv(&out.join("scores.tsv"));
    let col = |key: &str| header.iter().position(|k| k == key).unwrap();
    assert_eq!(final_rows.len(), scores.len());
    assert!(scores.len() >= 2);
    for (metadata, score) in final_rows.iter().zip(&scores) {
        let original = lines[field(metadata, "original_rank") as usize - 1];
        for (name, key) in [
            ("pose_id", "candidate_id"),
            ("chain_id", "chain_id"),
            ("proposal_index", "proposal_index"),
        ] {
            assert_eq!(field(metadata, name), field(original, key));
            assert_eq!(
                field(metadata, name),
                score[col(key)].parse::<f64>().unwrap()
            );
        }
        assert_eq!(
            field(metadata, "final_rank"),
            score[col("rank")].parse::<f64>().unwrap()
        );
        for (name, key) in [
            ("final_reported_score", "reported_score"),
            ("rmsd_from_best", "rmsd_from_best"),
        ] {
            assert!(
                (field(metadata, name) - score[col(key)].parse::<f64>().unwrap()).abs() <= 5.001e-7
            );
        }
    }
    let first = coords(lines[0]);
    for (i, line) in lines.iter().enumerate() {
        assert_eq!(field(line, "pool_index") as usize, i);
        assert_eq!(field(line, "input_rank") as usize, i + 1);
        let rmsd = field(line, "input_rmsd_from_best");
        let expected = direct_heavy_rmsd(&first, &coords(line));
        assert!(
            (rmsd - expected).abs() < 2e-3,
            "pool {i}: {rmsd} vs {expected}"
        );
    }
    let _ = fs::remove_dir_all(&root);
}

/// P0-02: after empirical rerank/refine every written `rmsd_from_best` is
/// measured against the *final* rank-1 pose, and rows, models and candidate
/// ids stay aligned.
#[test]
fn empirical_rerank_reports_rmsd_against_final_rank1_and_keeps_rows_aligned() {
    let root = tmp_dir("p0-02");
    let mut changed_winner = 0usize;
    for (cpx, exhaustiveness, mc_steps) in [
        ("10gs", "6", "16"),
        ("1stp", "6", "16"),
        ("10gs", "2", "4"),
        ("1stp", "2", "4"),
    ] {
        let f = fixture(cpx);
        let cases: [(&str, &[&str]); 8] = [
            ("default", &[]),
            ("symmetry", &["--pose-ranking", "empirical-core-v1"]),
            (
                "polish",
                &[
                    "--pose-ranking",
                    "empirical-core-v1",
                    "--pb-clash-polish",
                    "--dump-empirical-pool",
                ],
            ),
            ("core", &["--pose-ranking", "empirical-core-v1"]),
            (
                "core-minimize",
                &[
                    "--pose-ranking",
                    "empirical-core-v1",
                    "--refine-direct",
                    "minimize",
                ],
            ),
            (
                "core-prermsd",
                &[
                    "--pose-ranking",
                    "empirical-core-v1",
                    "--pose-ranking-pre-rmsd",
                    "1.0",
                ],
            ),
            (
                "refine",
                &[
                    "--pose-ranking",
                    "empirical-core-v1-refine",
                    "--refine-direct",
                    "rescore",
                ],
            ),
            (
                "ms3",
                &[
                    "--pose-ranking",
                    "empirical-core-v1-ms3",
                    "--dump-empirical-pool",
                ],
            ),
        ];
        let mut default_winner = String::new();
        for (tag, extra) in cases {
            let out = root.join(format!("{cpx}-{exhaustiveness}-{tag}"));
            let status = Command::new(bin())
                .args([
                    "dock",
                    "--receptor",
                    f.join("receptor.fdmol").to_str().unwrap(),
                    "--ligand",
                    f.join("ligand.fdmol").to_str().unwrap(),
                    "--box-json",
                    f.join("box.json").to_str().unwrap(),
                    "--backend",
                    "cpu",
                    "--scoring",
                    "vina",
                    "--seed",
                    "42",
                    "--exhaustiveness",
                    exhaustiveness,
                    "--mc-steps",
                    mc_steps,
                    "--local-evals",
                    "64",
                    "--num-modes",
                    "6",
                    "--cpu-threads",
                    "1",
                    "--rmsd-metric",
                    if tag == "symmetry" {
                        "symmetry"
                    } else {
                        "direct"
                    },
                    "--out-dir",
                    out.to_str().unwrap(),
                ])
                .args(extra)
                .status()
                .unwrap();
            assert!(status.success(), "dock failed for {cpx} {tag}");
            let (header, rows) = parse_scores_tsv(&out.join("scores.tsv"));
            let col = |n: &str| header.iter().position(|h| h == n).unwrap();
            if tag == "ms3" {
                let dump = fs::read_to_string(out.join("empirical_pool.json")).unwrap();
                let keys: Vec<_> = dump
                    .lines()
                    .filter_map(|line| line.split_once("\"ms3_key\":"))
                    .map(|(_, rest)| rest.split(',').next().unwrap())
                    .collect();
                assert_eq!(keys.len(), rows.len());
                let head: Vec<f64> = keys
                    .iter()
                    .take_while(|s| **s != "null")
                    .map(|s| s.parse().unwrap())
                    .collect();
                assert!(!head.is_empty() && head.len() <= 3);
                assert!(head.windows(2).all(|w| w[0] <= w[1]));
                assert!(keys[head.len()..].iter().all(|s| *s == "null"));
                assert_eq!(
                    dump.matches("outside-feasible-head").count(),
                    keys.len() - head.len()
                );
            }
            let models = parse_pdbqt_heavy_models(&out.join("poses.pdbqt"));
            assert_eq!(models.len(), rows.len(), "{cpx} {tag}");
            let sdf = fs::read_to_string(out.join("poses.sdf")).unwrap();
            let records = sdf::sdf_records(&sdf);
            let pdbqt = fs::read_to_string(out.join("poses.pdbqt")).unwrap();
            let remarks: Vec<_> = pdbqt
                .lines()
                .filter_map(|s| s.strip_prefix("REMARK FERRUMDOCK RANK="))
                .collect();
            let energies: Vec<_> = pdbqt
                .lines()
                .filter_map(|s| s.strip_prefix("REMARK FERRUMDOCK SCORE_KCAL_MOL="))
                .collect();
            assert_eq!(records.len(), rows.len());
            assert_eq!(remarks.len(), rows.len());
            assert_eq!(energies.len(), rows.len());
            let mut ids = std::collections::BTreeSet::new();
            for (i, row) in rows.iter().enumerate() {
                for (field, column) in [
                    ("RANK", "rank"),
                    ("CANDIDATE_ID", "candidate_id"),
                    ("CHAIN_ID", "chain_id"),
                    ("PROPOSAL_INDEX", "proposal_index"),
                    ("REPORTED_SCORE", "reported_score"),
                    ("INTRA_REFERENCE", "intramolecular_reference"),
                    ("INTERMOLECULAR", "intermolecular"),
                    ("INTRAMOLECULAR", "intramolecular"),
                    ("BOX_PENALTY", "box_penalty"),
                    ("SEARCH_OBJECTIVE", "search_objective"),
                    ("RMSD_FROM_BEST", "rmsd_from_best"),
                ] {
                    assert_eq!(
                        sdf::sdf_field(records[i], &format!("FERRUMDOCK_{field}")),
                        Some(row[col(column)].as_str()),
                        "{cpx} {tag} {i} {field}"
                    );
                }
                let get = |key: &str| row[col(key)].as_str();
                assert_eq!(
                    remarks[i],
                    format!(
                        "{} CANDIDATE_ID={} CHAIN={} PROPOSAL={} FEASIBLE={}",
                        get("rank"),
                        get("candidate_id"),
                        get("chain_id"),
                        get("proposal_index"),
                        get("feasible")
                    )
                );
                assert_eq!(
                    energies[i],
                    format!(
                        "{} INTER={} INTRA={} INTRA_REF={} BOX_PENALTY={} SEARCH_OBJ={}",
                        get("reported_score"),
                        get("intermolecular"),
                        get("intramolecular"),
                        get("intramolecular_reference"),
                        get("box_penalty"),
                        get("search_objective")
                    )
                );
                assert_eq!(row[col("rank")], (i + 1).to_string(), "{cpx} {tag}");
                assert!(ids.insert(row[col("candidate_id")].clone()), "{cpx} {tag}");
                let reported: f64 = row[col("rmsd_from_best")].parse().unwrap();
                let expected = direct_heavy_rmsd(&models[0], &models[i]);
                if tag == "symmetry" {
                    // Identity is always one of the valid permutations.
                    assert!(reported >= 0.0 && reported <= expected + 2e-3);
                    assert!(i != 0 || reported == 0.0);
                    continue;
                }
                assert!(
                    (reported - expected).abs() < 2e-3,
                    "{cpx} {tag} row {i}: rmsd_from_best {reported} but final-rank1 RMSD {expected}"
                );
            }
            let winner = rows[0][col("candidate_id")].clone();
            if tag == "default" {
                default_winner = winner;
            } else if tag == "core" && winner != default_winner {
                changed_winner += 1;
            }
        }
    }
    eprintln!("fixtures whose empirical winner differs from default: {changed_winner}");
    let _ = fs::remove_dir_all(&root);
}
