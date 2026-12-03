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
