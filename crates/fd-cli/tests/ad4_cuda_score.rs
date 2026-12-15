use std::process::Command;

mod support;
use support::{assert_success, run};

fn score_command(complex: &str, size: &str, backend: &str) -> Command {
    let fixture = format!(
        "{}/../../fixtures/pdb_complexes/{complex}",
        env!("CARGO_MANIFEST_DIR")
    );
    let mut command = Command::new(env!("CARGO_BIN_EXE_ferrumdock"));
    command.args([
        "score-complex",
        "--receptor",
        &format!("{fixture}/receptor.fdmol"),
        "--ligand",
        &format!("{fixture}/ligand.fdmol"),
        "--scoring",
        "ad4",
        "--mode",
        "grid",
        "--size",
        size,
        "--backend",
        backend,
    ]);
    command
}

#[test]
fn ad4_cuda_grid_score_fails_closed_without_a_device() {
    let output = score_command("3ptb", "10,10,10", "cuda")
        .env("CUDA_VISIBLE_DEVICES", "")
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(1), "{stderr}");
    assert!(output.stdout.is_empty());
    assert!(
        stderr.contains("CUDA driver library unavailable")
            || stderr.contains("no CUDA devices found")
            || stderr.contains("cuInit failed with CUDA error"),
        "{stderr}"
    );
}

#[test]
fn ad4_cuda_grid_score_rejects_imported_maps() {
    let output = run(&[
        "score-complex",
        "--ad4-maps",
        "unused",
        "--ligand",
        "unused",
        "--backend",
        "cuda",
    ]);
    assert_eq!(output.status.code(), Some(2));
    assert!(output.stdout.is_empty());
    assert!(String::from_utf8_lossy(&output.stderr)
        .contains("--ad4-maps requires CPU grid AD4 scoring"));
}

#[test]
#[ignore = "requires live NVIDIA GPU and libcuda.so.1"]
fn live_ad4_cuda_grid_score_matches_cpu_fp64() {
    let field = |stdout: &str, name: &str| -> f64 {
        let prefix = format!("{name} = ");
        stdout
            .lines()
            .find_map(|line| line.strip_prefix(&prefix))
            .unwrap_or_else(|| panic!("missing {name} in {stdout}"))
            .parse()
            .unwrap()
    };
    for (complex, size) in [("3ptb", "10,10,10"), ("10gs", "14,12,12")] {
        let score = |backend| {
            let output = score_command(complex, size, backend).output().unwrap();
            assert_success(&output);
            String::from_utf8(output.stdout).unwrap()
        };
        let cpu = score("cpu");
        let cuda = score("cuda");
        for line in [
            "backend = cuda",
            "precision = mixed (fp64 grid geometry and lattice lookup, fp32 radial terms, map samples, interpolation, and compensated intermolecular summation)",
            "pose = identity",
            "evaluation_mode = grid",
            "grid_source = native-analytic",
            "grid_geometry_precision = fp64",
            "grid_spacing_angstrom = 0.375",
            "energy_only_evaluations = 1",
            "joint_evaluations = 0",
            "local_optimizer_evaluations = 0",
        ] {
            assert!(cuda.lines().any(|text| text == line), "{complex}: {line}");
        }
        assert!(!cuda.contains("unweighted_vdw = "));
        assert!(field(&cuda, "intramolecular_ad4_kcal_mol").is_finite());
        assert_eq!(field(&cuda, "box_penalty_kcal_mol"), 0.0);
        for name in [
            "intermolecular_ad4_kcal_mol",
            "ad4_inter_plus_tors_kcal_mol",
        ] {
            let reference = field(&cpu, name);
            let observed = field(&cuda, name);
            let abs_error = (observed - reference).abs();
            assert!(
                abs_error <= 1e-3,
                "{complex} {name}: CUDA {observed}, CPU {reference}, absolute error {abs_error}"
            );
        }
        for name in ["torsdof_used", "torsional_entropy_kcal_mol"] {
            assert_eq!(field(&cuda, name), field(&cpu, name), "{complex}: {name}");
        }
        let reported = field(&cuda, "ad4_inter_plus_tors_kcal_mol");
        let inter_plus_tors = field(&cuda, "intermolecular_ad4_kcal_mol")
            + field(&cuda, "torsional_entropy_kcal_mol");
        assert!((reported - inter_plus_tors).abs() < 1e-10, "{complex}");
    }
}
