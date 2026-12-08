use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn run(out_dir: &Path, extra: &[&str]) -> Output {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/pdb_complexes/3ptb");
    Command::new(env!("CARGO_BIN_EXE_ferrumdock"))
        .args([
            "minimize",
            "--scoring",
            "ad4",
            "--mode",
            "grid",
            "--backend",
            "cuda",
        ])
        .arg("--receptor")
        .arg(fixture.join("receptor.fdmol"))
        .arg("--ligand")
        .arg(fixture.join("ligand.fdmol"))
        .arg("--out-dir")
        .arg(out_dir)
        .args(extra)
        .output()
        .unwrap()
}

fn destination(case: &str) -> PathBuf {
    std::env::temp_dir().join(format!(
        "fd-ad4-cuda-minimize-{}-{case}",
        std::process::id()
    ))
}

#[test]
fn cuda_ad4_grid_requires_explicit_opt00_budget_before_creating_output() {
    for (case, extra, message) in [
        ("cap", &[][..], "requires an explicit --local-evals"),
        (
            "optimizer",
            &["--optimizer", "opt01", "--local-evals", "1"][..],
            "supports --optimizer opt00",
        ),
        (
            "device",
            &["--device-ordinal", "2147483647", "--local-evals", "1"][..],
            "",
        ),
    ] {
        let out_dir = destination(case);
        let result = run(&out_dir, extra);
        assert!(!result.status.success());
        assert!(String::from_utf8_lossy(&result.stderr).contains(message));
        assert!(!out_dir.exists());
    }
}

#[test]
#[ignore = "requires a live NVIDIA GPU and bundled Rust PTX"]
fn live_cuda_ad4_grid_budget_one_publishes_replayed_pose() {
    let out_dir = destination("live");
    let result = run(&out_dir, &["--local-evals", "1", "--spacing", "0.5"]);
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let manifest = std::fs::read_to_string(out_dir.join("manifest.json")).unwrap();
    for fragment in [
        r#""backend":"cuda""#,
        r#""source":"native-analytic""#,
        r#""local_joint_evaluations":1"#,
        r#""initial_energy_only_evaluations":1"#,
        r#""final_energy_only_evaluations":1"#,
        r#""total_evaluations":3"#,
    ] {
        assert!(
            manifest.contains(fragment),
            "missing {fragment} in {manifest}"
        );
    }
    assert!(out_dir.join("poses.pdbqt").is_file());
    assert!(out_dir.join("poses.sdf").is_file());
    std::fs::remove_dir_all(out_dir).unwrap();
}
