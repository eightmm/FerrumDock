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

    // --ferrum-features belongs to ferrum-s1 only.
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
