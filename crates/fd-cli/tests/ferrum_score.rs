use std::{path::Path, process::Command};

#[test]
fn direct_reference_scores_metal_free_fixture_and_rejects_other_modes() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/pdb_complexes/1stp");
    let run = |extra: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_ferrumdock"))
            .arg("score-complex")
            .arg("--receptor")
            .arg(root.join("receptor.fdmol"))
            .arg("--ligand")
            .arg(root.join("ligand.fdmol"))
            .args(["--scoring", "ferrum-s0"])
            .args(extra)
            .output()
            .unwrap()
    };
    let out = run(&[]);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let text = String::from_utf8(out.stdout).unwrap();
    assert!(text.contains("profile_id = ferrum-s0-eff-ff-2.2-v1"));
    let score: f64 = text
        .lines()
        .find_map(|l| l.strip_prefix("ferrum_physical_score = "))
        .unwrap()
        .parse()
        .unwrap();
    assert!(score.is_finite());
    assert_eq!(run(&["--mode", "grid"]).status.code(), Some(2));
    assert_eq!(run(&["--spacing", "0.5"]).status.code(), Some(2));
}

// ---------------------------------------------------------------- S1 (partial)

const S1_FEATURES: &str = r#"{
  "schema": "fd-ferrum-features-v1",
  "receptor": {
    "hydrophobes": [],
    "charge_groups": [],
    "hbond_donors": [
      {"serial": 262, "neighbors": [261], "target_cosine": 0.3333333333333333},
      {"serial": 97, "neighbors": [95], "target_cosine": 0.5},
      {"serial": 686, "neighbors": [685], "target_cosine": 0.3333333333333333}
    ],
    "hbond_acceptors": [
      {"serial": 1060, "neighbors": [1058], "target_cosine": 0.5},
      {"serial": 280, "neighbors": [279], "target_cosine": 0.3333333333333333}
    ]
  },
  "ligand": {
    "hydrophobes": [],
    "charge_groups": [],
    "hbond_donors": [
      {"serial": 14, "neighbors": [11, 16], "target_cosine": 1.0},
      {"serial": 15, "neighbors": [13, 16], "target_cosine": 1.0}
    ],
    "hbond_acceptors": [
      {"serial": 17, "neighbors": [16], "target_cosine": 0.5},
      {"serial": 4, "neighbors": [3], "target_cosine": 0.5}
    ]
  }
}"#;

fn s1_run(features: Option<&Path>, extra: &[&str]) -> std::process::Output {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/pdb_complexes/1stp");
    let mut command = Command::new(env!("CARGO_BIN_EXE_ferrumdock"));
    command
        .arg("score-complex")
        .arg("--receptor")
        .arg(root.join("receptor.fdmol"))
        .arg("--ligand")
        .arg(root.join("ligand.fdmol"))
        .args(["--scoring", "ferrum-s1"]);
    if let Some(path) = features {
        command.arg("--ferrum-features").arg(path);
    }
    command.args(extra).output().unwrap()
}

fn write_features(label: &str, text: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("ferrum-s1-{label}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("features.json");
    std::fs::write(&path, text).unwrap();
    path
}

fn value(text: &str, key: &str) -> f64 {
    text.lines()
        .find_map(|l| l.strip_prefix(&format!("{key} = ")))
        .unwrap_or_else(|| panic!("missing {key}"))
        .parse()
        .unwrap()
}

#[test]
fn s1_reports_components_that_sum_and_keeps_s0_unchanged() {
    let path = write_features("ok", S1_FEATURES);
    let out = s1_run(Some(&path), &[]);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let text = String::from_utf8(out.stdout).unwrap();
    assert!(text.contains("profile_id = ferrum-s1-eff-ff-2.2-int-1.6-partial-v1"));
    assert!(text.contains(&format!(
        "features_sha256 = {}",
        fd_chem::sha256_hex(S1_FEATURES.as_bytes())
    )));
    assert!(text.contains(
        "not_included = pi_stacking,cation_pi,halogen_bond,metal_coordination,torsion_strain"
    ));
    let (physical, hbond) = (
        value(&text, "ferrum_physical_score"),
        value(&text, "interaction_hydrogen_bond"),
    );
    assert!(
        hbond < -0.1,
        "the declared 1stp contacts must register: {hbond}"
    );
    assert_eq!(value(&text, "interaction_hydrophobic"), 0.0);
    assert_eq!(value(&text, "interaction_screened_formal_charge"), 0.0);
    let total = value(&text, "ferrum_s1_score");
    assert!((total - (physical + value(&text, "ferrum_interaction_score"))).abs() < 1e-9);

    // The physical part equals the S0 route on the same inputs.
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/pdb_complexes/1stp");
    let s0 = Command::new(env!("CARGO_BIN_EXE_ferrumdock"))
        .arg("score-complex")
        .arg("--receptor")
        .arg(root.join("receptor.fdmol"))
        .arg("--ligand")
        .arg(root.join("ligand.fdmol"))
        .args(["--scoring", "ferrum-s0"])
        .output()
        .unwrap();
    let s0_text = String::from_utf8(s0.stdout).unwrap();
    assert_eq!(value(&s0_text, "ferrum_physical_score"), physical);
    assert!(s0_text.contains("profile_id = ferrum-s0-eff-ff-2.2-v1"));
}

#[test]
fn s1_rejects_missing_misplaced_and_unresolvable_features_with_exit_2() {
    let ok = write_features("reject-ok", S1_FEATURES);
    assert_eq!(
        s1_run(None, &[]).status.code(),
        Some(2),
        "features are required"
    );
    assert_eq!(
        s1_run(Some(&ok), &["--mode", "grid"]).status.code(),
        Some(2)
    );
    assert_eq!(
        s1_run(Some(&ok), &["--spacing", "0.5"]).status.code(),
        Some(2)
    );

    // S0 and Vina do not consume declared interaction features.
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/pdb_complexes/1stp");
    for scoring in ["vina", "ferrum-s0"] {
        let out = Command::new(env!("CARGO_BIN_EXE_ferrumdock"))
            .arg("score-complex")
            .arg("--receptor")
            .arg(root.join("receptor.fdmol"))
            .arg("--ligand")
            .arg(root.join("ligand.fdmol"))
            .args(["--scoring", scoring, "--ferrum-features"])
            .arg(&ok)
            .output()
            .unwrap();
        assert_eq!(out.status.code(), Some(2), "{scoring}");
    }

    let cases = [
        (
            S1_FEATURES.replace("\"serial\": 262", "\"serial\": 99999"),
            "serial 99999",
        ),
        // Serial 1 of the ligand is a heavy atom, receptor serial for a hydrogen is rejected.
        (
            S1_FEATURES.replace("fd-ferrum-features-v1", "fd-ferrum-features-v0"),
            "unsupported schema",
        ),
        (
            S1_FEATURES.replace("\"neighbors\": [261]", "\"neighbors\": []"),
            "heavy neighbor",
        ),
        (
            S1_FEATURES.replace("\"neighbors\": [261]", "\"neighbors\": [262]"),
            "neighbor",
        ),
        (
            S1_FEATURES.replace("\"target_cosine\": 1.0", "\"target_cosine\": 4.0"),
            "cone target",
        ),
        (
            S1_FEATURES.replace(
                "\"hbond_acceptors\": [\n      {\"serial\": 17",
                "\"x\": [\n      {\"serial\": 17",
            ),
            "hbond_acceptors",
        ),
        ("{ not json".to_owned(), "invalid JSON"),
    ];
    for (n, (text, needle)) in cases.iter().enumerate() {
        let path = write_features(&format!("bad{n}"), text);
        let out = s1_run(Some(&path), &[]);
        assert_eq!(
            out.status.code(),
            Some(2),
            "{needle}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(
            String::from_utf8_lossy(&out.stderr).contains(needle),
            "{needle}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

#[test]
fn s1_rejects_endless_special_feature_files() {
    if !Path::new("/dev/zero").exists() {
        return;
    }
    let out = s1_run(Some(Path::new("/dev/zero")), &[]);
    assert_eq!(out.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&out.stderr).contains("exceeds"));
}

#[test]
fn minimize_publishes_native_profile_terms_and_charges_only_the_solver_budget() {
    use std::fs;
    #[allow(dead_code)]
    #[path = "../src/json_min.rs"]
    mod json_min;
    use json_min::{into_object, take, take_number, take_string, Parser};

    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/pdb_complexes/1stp");
    let features = write_features("minimize", S1_FEATURES);
    let root = features.parent().unwrap();
    for (profile, score_name) in [
        ("ad4", "ad4_inter_plus_tors_kcal_mol"),
        ("ferrum-s0", "ferrum_physical_score"),
        ("ferrum-s1", "ferrum_s1_score"),
    ] {
        let command = |cmd: &str| {
            let mut c = Command::new(env!("CARGO_BIN_EXE_ferrumdock"));
            c.arg(cmd)
                .arg("--scoring")
                .arg(profile)
                .arg("--receptor")
                .arg(fixture.join("receptor.fdmol"))
                .arg("--ligand")
                .arg(fixture.join("ligand.fdmol"));
            if profile == "ferrum-s1" {
                c.arg("--ferrum-features").arg(&features);
            }
            c
        };
        let initial = command("score-complex").output().unwrap();
        assert!(
            initial.status.success(),
            "{}",
            String::from_utf8_lossy(&initial.stderr)
        );
        let expected = value(&String::from_utf8(initial.stdout).unwrap(), score_name);
        let out = root.join(profile);
        let output = command("minimize")
            .arg("--out-dir")
            .arg(&out)
            .args(["--local-evals", "1"])
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let raw = fs::read_to_string(out.join("manifest.json")).unwrap();
        let mut doc = into_object(Parser::new(&raw).parse_document().unwrap(), "manifest").unwrap();
        assert_eq!(
            take_string(&mut doc, "schema_version").unwrap(),
            "fd-minimize-direct-v1"
        );
        assert_eq!(take_string(&mut doc, "scoring").unwrap(), profile);
        assert_eq!(
            take_number(&mut doc, "local_joint_evaluations").unwrap(),
            1.
        );
        assert_eq!(take_number(&mut doc, "total_evaluations").unwrap(), 1.);
        for key in ["initial_score", "final_score"] {
            let mut score = into_object(take(&mut doc, key).unwrap(), key).unwrap();
            let e = take_number(&mut score, "reported_score").unwrap();
            assert!((e - expected).abs() < 1e-7, "{profile} {e} {expected}");
        }
        assert!(!raw.contains("conformational_divisor"));
        if profile == "ferrum-s1" {
            assert_eq!(
                take_string(&mut doc, "features_sha256").unwrap(),
                fd_chem::sha256_hex(S1_FEATURES.as_bytes())
            );
        }
        let pdbqt = fs::read_to_string(out.join("poses.pdbqt")).unwrap();
        assert!(pdbqt.contains(&format!("PROFILE={profile}")));
        assert!(!pdbqt.contains("VINA RESULT"));
        let original = fs::read_to_string(fixture.join("ligand.pdbqt")).unwrap();
        let atoms = |text: &str| {
            text.lines()
                .filter(|l| l.starts_with("ATOM") || l.starts_with("HETATM"))
                .map(|l| fd_chem::parse_atom_record(l).unwrap())
                .collect::<Vec<_>>()
        };
        let original = atoms(&original);
        let final_atoms = atoms(&pdbqt);
        assert_eq!(original.len(), final_atoms.len());
        for (a, b) in original.iter().zip(&final_atoms) {
            assert_eq!(
                (a.serial, a.ad_type, a.partial_charge, a.position_angstrom),
                (b.serial, b.ad_type, b.partial_charge, b.position_angstrom)
            );
        }
        let sdf = fs::read(out.join("poses.sdf")).unwrap();
        let document = fd_chem::gateway::parse_sdf_v2000(&sdf).unwrap();
        assert_eq!(document.records[0].atoms.len(), original.len());
        assert!(document.records[0]
            .data_items
            .iter()
            .any(|p| p.name == "FERRUMDOCK_PROFILE" && p.value_lines == [profile]));
        let bad = command("minimize")
            .arg("--out-dir")
            .arg(root.join("wrong-optimizer"))
            .args(["--optimizer", "opt01"])
            .output()
            .unwrap();
        assert_eq!(bad.status.code(), Some(2));
        assert!(!root.join("wrong-optimizer").exists());
    }
    fs::remove_dir_all(root).unwrap();
}

const TEST_PARAMETERS: &str = include_str!("data/ferrum_s2_synthetic_parameters.json");

// These declared subsets are integration fixtures. Each supplied cycle follows
// aromatic fdmol bonds in order. The omitted sites are outside the test model.
fn s2_features(root: &Path, rec_rings: &str, lig_rings: &str) -> String {
    let side = |role: &str, rings: &str| {
        let molecule =
            fd_chem::load_prepared_molecule(&root.join(format!("{role}.fdmol"))).unwrap();
        let prepared = fd_chem::ferrum::molecule_identity(&molecule);
        let text = std::fs::read_to_string(root.join(format!("{role}.fdmol"))).unwrap();
        let hash = text
            .lines()
            .find_map(|l| l.strip_prefix("input_sha256 "))
            .unwrap();
        format!(
            r#"{{"input_sha256":"{hash}","prepared_sha256":"{prepared}","hydrophobes":[],"charge_groups":[],"hbond_donors":[],"hbond_acceptors":[],"ring_systems":{rings},"halogen_donors":[]}}"#
        )
    };
    format!(
        r#"{{"schema":"fd-ferrum-features-v2","source":"Selected cycles from checked-in prepared aromatic bonds, numerical test subset","receptor":{},"ligand":{}}}"#,
        side("receptor", rec_rings),
        side("ligand", lig_rings)
    )
}
fn s2_run(root: &Path, args: &[&str], op: &str) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_ferrumdock"))
        .arg(op)
        .arg("--receptor")
        .arg(root.join("receptor.fdmol"))
        .arg("--ligand")
        .arg(root.join("ligand.fdmol"))
        .args(["--mode", "direct", "--scoring", "ferrum-s2"])
        .args(args)
        .output()
        .unwrap()
}

#[test]
fn s2_fixture_score_and_minimize_all_four_with_bound_files() {
    for (id, rec, lig) in [
        (
            "10gs",
            "[[[358,359,361,362,360]]]",
            "[[[30,31,33,35,34,32]]]",
        ),
        (
            "1hsg",
            "[[[483,484,486,488,487,485]]]",
            "[[[10,11,13,15,14,12]]]",
        ),
        ("1stp", "[[[65,66,68,69,67]]]", "[]"),
        ("3ptb", "[[[348,349,351,352,350]]]", "[[[7,8,10,12,11,9]]]"),
    ] {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures/pdb_complexes")
            .join(id);
        let doc = s2_features(&root, rec, lig);
        let f = write_features(&format!("s2-{id}"), &doc);
        let directory = f.parent().unwrap();
        let p = directory.join("parameters.json");
        std::fs::write(&p, TEST_PARAMETERS).unwrap();
        let out = directory.join("minimized");
        let mut args = vec![
            "--ferrum-features",
            f.to_str().unwrap(),
            "--ferrum-s2-parameters",
            p.to_str().unwrap(),
        ];
        let score = s2_run(&root, &args, "score-complex");
        args.extend(["--out-dir", out.to_str().unwrap(), "--local-evals", "3"]);
        let minimum = s2_run(&root, &args, "minimize");
        if id == "3ptb" {
            for run in [score, minimum] {
                assert_eq!(run.status.code(), Some(2));
                assert!(String::from_utf8_lossy(&run.stderr).contains("element"));
            }
            assert!(!out.exists());
        } else {
            for run in [&score, &minimum] {
                assert!(
                    run.status.success(),
                    "{id}: {}",
                    String::from_utf8_lossy(&run.stderr)
                );
            }
            let score = String::from_utf8(score.stdout).unwrap();
            let manifest = std::fs::read_to_string(out.join("manifest.json")).unwrap();
            for text in [&score, &manifest] {
                assert!(text.contains(&fd_chem::sha256_hex(doc.as_bytes())));
                assert!(text.contains(&fd_chem::sha256_hex(TEST_PARAMETERS.as_bytes())));
                for key in ["pi_stacking", "cation_pi", "halogen_bond"] {
                    assert!(text.contains(&format!("\"{key}\":")));
                }
            }
            if id != "1stp" {
                assert!(
                    score.contains("\"pi_stacking\":-0.") || score.contains("\"pi_stacking\":-1.")
                );
            }
            let mut tsv_args = args[..4].to_vec();
            tsv_args.extend(["--format", "tsv"]);
            let tsv = s2_run(&root, &tsv_args, "score-complex");
            let tsv = String::from_utf8(tsv.stdout).unwrap();
            let rows: Vec<_> = tsv.lines().collect();
            assert_eq!(rows.len(), 2);
            assert_eq!(rows[0].split('\t').count(), rows[1].split('\t').count());
            assert!(rows[0].contains("pi_stacking\tcation_pi\thalogen_bond"));
            let report = rows[1].split('\t').next_back().unwrap();
            assert!(manifest.contains(&format!("\"initial_score\":{{\"reported_score\":{report},")));
        }
        std::fs::remove_dir_all(directory).unwrap();
    }
}

#[test]
fn s2_rejects_missing_parameters_incomplete_features_mismatched_inputs_and_invalid_cycles() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/pdb_complexes/1stp");
    let doc = s2_features(&root, "[[[65,66,68,69,67]]]", "[]");
    let f = write_features("s2-input", &doc);
    let p = f.parent().unwrap().join("params.json");
    let args = [
        "--ferrum-features",
        f.to_str().unwrap(),
        "--ferrum-s2-parameters",
        p.to_str().unwrap(),
    ];
    assert_eq!(
        s2_run(&root, &args[..2], "score-complex").status.code(),
        Some(2)
    );
    std::fs::write(&p, TEST_PARAMETERS.replace("\"Cl\"", "\"wrong\"")).unwrap();
    assert_eq!(s2_run(&root, &args, "score-complex").status.code(), Some(2));
    std::fs::write(&p, TEST_PARAMETERS).unwrap();
    for (value, message) in [
        (
            doc.replace("prepared_sha256\":\"", "prepared_sha256\":\"bad"),
            "prepared_sha256",
        ),
        (doc.replace("ring_systems", "wrong"), "ring_systems"),
        (
            doc.replace("\"input_sha256\":\"", "\"input_sha256\":\"bad"),
            "input_sha256",
        ),
        (
            doc.replace("65,66,68,69,67", "65,68,69,67"),
            "aromatic fixed bonds",
        ),
        (
            doc.replace(
                "\"halogen_donors\":[]",
                r#""halogen_donors":[{"carbon":65,"halogen":69}]"#,
            ),
            "C-X bond",
        ),
    ] {
        std::fs::write(&f, value).unwrap();
        let out = s2_run(&root, &args, "score-complex");
        assert_eq!(out.status.code(), Some(2));
        assert!(
            String::from_utf8_lossy(&out.stderr).contains(message),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
    std::fs::remove_dir_all(f.parent().unwrap()).unwrap();
}
