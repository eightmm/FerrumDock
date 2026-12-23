//! Focused CLI integration tests for opt-in `--pose-ranking`.

use std::fs;
use std::path::PathBuf;
use std::process::Command;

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
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn empirical_pose_ranking_profiles_succeed_on_10gs_and_1stp() {
    let root = tmp_dir("emp");
    for cpx in ["10gs", "1stp"] {
        let f = fixture(cpx);
        for profile in ["empirical-core-v1", "empirical-rank-v2-fitted"] {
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
        }
    }
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn invalid_or_incompatible_pose_ranking_fails_with_exit_2() {
    let f = fixture("1stp");
    let root = tmp_dir("bad");
    for (scoring, ranking) in [
        ("vina", "nonexistent-profile"),
        ("vinardo", "empirical-core-v1"),
        ("ad4", "empirical-core-v1"),
    ] {
        let out = root.join(format!("{scoring}-{ranking}"));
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
            .status()
            .unwrap();
        assert_eq!(
            status.code(),
            Some(2),
            "expected exit 2 for {scoring}/{ranking}"
        );
    }
    let _ = fs::remove_dir_all(&root);
}
