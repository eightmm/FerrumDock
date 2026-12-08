use std::path::Path;
use std::process::Command;

fn command() -> Command {
    let fixtures =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../fd-chem/tests/fixtures/native_score");
    let mut command = Command::new(env!("CARGO_BIN_EXE_ferrumdock"));
    command
        .env_clear()
        .args(["score-complex", "--native", "--receptor"])
        .arg(fixtures.join("glycine.pdb"))
        .arg("--ligand")
        .arg(fixtures.join("butanol.sdf"));
    command
}

#[test]
fn offline_native_inputs_reach_cpu_direct_scoring() {
    // Scalar pair sums independently evaluated over the fixture's declared XS sites.
    for (profile, inter, intra, reported) in [
        (
            "vina",
            -0.271005829968946,
            -0.002615410654296,
            -0.242636742084434,
        ),
        (
            "vinardo",
            -0.369272392233108,
            -0.002724761360955,
            -0.330616688959915,
        ),
    ] {
        let output = command().args(["--scoring", profile]).output().unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let text = String::from_utf8(output.stdout).unwrap();
        for value in [
            "preparation = fd-native-xs-prototype-v1",
            "partial_charges = unavailable",
            "active_torsion_count = 2",
            "vina_effective_torsions = 2.0",
            "intramolecular_pairs = 1",
            "reported_torsdof = not_applicable",
            "receptor_xs_sites = 5",
            "ligand_xs_sites = 5",
        ] {
            assert!(text.contains(value), "{text}");
        }
        assert!(text.contains(&format!("scoring = {profile}")));
        assert!(text.contains("ligand_source_sha256 = "));
        assert!(text.contains("receptor_source_sha256 = "));
        for (key, expected) in [
            ("intermolecular = ", inter),
            ("intramolecular = ", intra),
            ("search_objective = ", inter + intra),
            ("reported_score = ", reported),
        ] {
            let actual: f64 = text
                .lines()
                .find_map(|line| line.strip_prefix(key))
                .unwrap()
                .parse()
                .unwrap();
            assert!((actual - expected).abs() < 1e-12, "{profile} {key}{actual}");
        }
    }
}

#[test]
fn unsupported_native_modes_fail_before_input_access() {
    for options in [
        ["--scoring", "ad4"],
        ["--mode", "grid"],
        ["--backend", "cuda"],
    ] {
        let output = Command::new(env!("CARGO_BIN_EXE_ferrumdock"))
            .args([
                "score-complex",
                "--native",
                "--receptor",
                "missing.pdb",
                "--ligand",
                "missing.sdf",
            ])
            .args(options)
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(2));
        assert!(output.stdout.is_empty());
        let error = String::from_utf8(output.stderr).unwrap();
        assert!(
            error.contains("--native requires CPU direct vina or vinardo scoring"),
            "{error}"
        );
    }
}

#[test]
#[cfg(target_os = "linux")]
fn native_source_rejects_special_files_before_reading() {
    let output = Command::new(env!("CARGO_BIN_EXE_ferrumdock"))
        .args([
            "score-complex",
            "--native",
            "--receptor",
            "/dev/zero",
            "--ligand",
            "missing.sdf",
        ])
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(2));
    assert!(output.stdout.is_empty());
    let error = String::from_utf8(output.stderr).unwrap();
    assert!(
        error.contains("native preparation requires a regular file"),
        "{error}"
    );
}
