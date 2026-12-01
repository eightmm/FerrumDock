use std::process::{Command, Output};

fn run(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_ferrumdock"))
        .args(args)
        .output()
        .unwrap()
}

#[test]
fn default_demo_converges_and_identifies_its_scope() {
    let output = run(&["demo"]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let text = String::from_utf8(output.stdout).unwrap();
    assert!(text.contains("Synthetic CPU quadratic"));
    let norm: f64 = text
        .lines()
        .find_map(|line| line.strip_prefix("gradient_norm = "))
        .unwrap()
        .parse()
        .unwrap();
    assert!(norm < 1e-6);
}

#[test]
fn pair_reference_matches_a_contact_fixture() {
    let output = run(&["score-pair", "--distance", "3.8", "--hydrophobic"]);
    assert!(output.status.success());
    let text = String::from_utf8(output.stdout).unwrap();
    let energy: f64 = text
        .lines()
        .find_map(|line| line.strip_prefix("energy_kcal_per_mol = "))
        .unwrap()
        .parse()
        .unwrap();
    let expected = -0.035579 - 0.005156 * (-2.25_f64).exp() - 0.035069;
    assert!((energy - expected).abs() < 1e-10);
}

#[test]
fn unavailable_docking_cannot_create_an_output_or_report_success() {
    let directory =
        std::env::temp_dir().join(format!("ferrumdock-cli-test-{}", std::process::id()));
    std::fs::create_dir_all(&directory).unwrap();
    let output_path = directory.join("poses.sdf");
    assert!(!output_path.exists());
    let output = run(&["dock", "--out", output_path.to_str().unwrap()]);
    assert_eq!(output.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&output.stderr).contains("not implemented"));
    assert!(!output_path.exists());
    std::fs::remove_dir(directory).unwrap();
}

#[test]
fn valid_plans_never_claim_execution() {
    let output = run(&[
        "plan",
        "--backend",
        "cuda",
        "--optimizer",
        "lbfgs",
        "--seed",
        "0",
    ]);
    assert!(output.status.success());
    let text = String::from_utf8(output.stdout).unwrap();
    assert!(text.contains("executable = false"));
    assert!(text.contains("optimizer = lbfgs"));
    assert!(text.contains("seed = 0"));
}

#[test]
fn invalid_requests_fail_without_silent_defaults() {
    for args in [
        vec!["score-pair"],
        vec!["score-pair", "--distance", "NaN"],
        vec!["score-pair", "--distance", "0"],
        vec!["score-pair", "--distance", "4", "--radius-a", "-1"],
        vec!["plan", "--optimizer", "adam"],
        vec!["plan", "--chains", "0"],
        vec!["plan", "--seed", "-1"],
        vec!["plan", "--backend"],
        vec!["plan", "--backend", "cuda", "--backend", "cpu"],
        vec!["status", "--json"],
        vec!["missing-command"],
    ] {
        let output = run(&args);
        assert_eq!(output.status.code(), Some(2), "arguments: {args:?}");
        assert!(output.stdout.is_empty(), "arguments: {args:?}");
    }
}

#[test]
fn budget_limited_demo_reports_nonconvergence() {
    let output = run(&["demo", "--max-iterations", "1"]);
    assert_eq!(output.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&output.stderr).contains("before gradient convergence"));
}

#[test]
fn explicit_xs_pair_uses_the_same_registered_parameters_as_manual_reference() {
    let typed = run(&[
        "score-pair",
        "--distance",
        "3.4",
        "--xs-a",
        "N_D",
        "--xs-b",
        "O_A",
    ]);
    let manual = run(&[
        "score-pair",
        "--distance",
        "3.4",
        "--radius-a",
        "1.8",
        "--radius-b",
        "1.7",
        "--hbond",
    ]);
    assert!(typed.status.success());
    assert!(manual.status.success());
    let typed = String::from_utf8(typed.stdout).unwrap();
    let manual = String::from_utf8(manual.stdout).unwrap();
    let energy = |text: &str| -> f64 {
        text.lines()
            .find_map(|line| line.strip_prefix("energy_kcal_per_mol = "))
            .unwrap()
            .parse()
            .unwrap()
    };
    assert!((energy(&typed) - energy(&manual)).abs() < 1e-12);
    assert!(typed.contains("explicit XS types N_D, O_A"));
    for args in [
        vec!["score-pair", "--distance", "3.4", "--xs-a", "N_D"],
        vec![
            "score-pair",
            "--distance",
            "3.4",
            "--xs-a",
            "N_D",
            "--xs-b",
            "OA",
        ],
        vec![
            "score-pair",
            "--distance",
            "3.4",
            "--xs-a",
            "N_D",
            "--xs-b",
            "O_A",
            "--hbond",
        ],
        vec![
            "score-pair",
            "--distance",
            "3.4",
            "--xs-a",
            "N_D",
            "--xs-b",
            "O_A",
            "--radius-a",
            "2.0",
        ],
    ] {
        assert_eq!(run(&args).status.code(), Some(2), "{args:?}");
    }
}

#[test]
fn atom_record_inspection_preserves_type_distinctions_without_claiming_import() {
    let fixture = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../examples/atom-records.pdbqt"
    );
    let output = run(&["inspect-pdbqt", fixture]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let text = String::from_utf8(output.stdout).unwrap();
    assert!(text.contains("atom_records = 4"));
    assert!(text.contains("raw_ad_type.Cl = 1"));
    assert!(text.contains("raw_ad_type.HD = 1"));
    assert!(text.contains("not a molecular importer"));

    let directory =
        std::env::temp_dir().join(format!("ferrumdock-inspect-test-{}", std::process::id()));
    std::fs::create_dir_all(&directory).unwrap();
    let bad = directory.join("bad.pdbqt");
    let original = std::fs::read_to_string(fixture).unwrap();
    let first = original
        .lines()
        .find(|line| line.starts_with("ATOM"))
        .unwrap();
    for contents in [
        format!("{first}\n{first}\n"),
        format!("MODEL        1\n{first}\nENDMDL\n"),
        "REMARK no atoms\n".to_owned(),
    ] {
        std::fs::write(&bad, contents).unwrap();
        let output = run(&["inspect-pdbqt", bad.to_str().unwrap()]);
        assert_eq!(output.status.code(), Some(2));
        assert!(output.stdout.is_empty());
    }
    std::fs::remove_file(&bad).unwrap();
    std::fs::remove_dir(directory).unwrap();
}

#[test]
fn status_separates_prepared_import_from_unimplemented_stages() {
    let output = run(&["status"]);
    assert!(output.status.success());
    let text = String::from_utf8(output.stdout).unwrap();
    for line in [
        "Prepared-molecule import (.fdmol + PDBQT, declared chemistry only): available",
        "Contextual AD4 -> Vina XS typing from a declared graph: available",
        "SE(3)-torsion kinematics and LocalChart: available",
        "Molecular scoring / grids: available",
        "CPU grid MC + local molecular docking (opt00..opt03): available",
        "CUDA grid + batched BFGS local opt (--backend cuda --optimizer opt00): available (requires CUDA driver/GPU; never falls back to CPU)",
        "CUDA opt01/opt02/opt03, multi-receptor streaming CLI, external AI rescoring: not implemented in CLI",
    ] {
        assert!(text.lines().any(|found| found == line), "{line}");
    }
}

fn fixture(name: &str) -> String {
    format!("{}/../../fixtures/{name}", env!("CARGO_MANIFEST_DIR"))
}

#[test]
fn inspect_prepared_reports_all_golden_fixtures() {
    // name, role, atoms, active, TORSDOF, effective, (serial, AD, XS) row
    for (name, role, atoms, active, torsdof, effective, row) in [
        ("rigid_ligand", "ligand", 13, 0, "0", "0.0", "18\tNA\tN_DA"),
        (
            "one_torsion_ligand",
            "ligand",
            5,
            1,
            "1",
            "1.0",
            "11\tOA\tO_DA",
        ),
        (
            "two_torsion_ligand",
            "ligand",
            5,
            2,
            "1",
            "1.5",
            "19\tC\tC_P",
        ),
        (
            "mini_receptor",
            "receptor",
            12,
            0,
            "not_applicable",
            "0.0",
            "200\tZn\tMet_D",
        ),
    ] {
        let output = run(&["inspect-prepared", &fixture(&format!("{name}.fdmol"))]);
        assert!(
            output.status.success(),
            "{name}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let text = String::from_utf8(output.stdout).unwrap();
        let manifest = std::fs::read_to_string(fixture(&format!("{name}.fdmol"))).unwrap();
        let hash = text
            .lines()
            .find_map(|line| line.strip_prefix("input_sha256 = "))
            .unwrap();
        assert!(
            manifest.contains(&format!("input_sha256 {hash}\n")),
            "{name}"
        );
        for expected in [
            format!("molecule_id = synthetic-{}", name.replace('_', "-")),
            format!("role = {role}"),
            "preparation_tool = hand-authored-synthetic".to_owned(),
            "preparation_version = 1".to_owned(),
            "typing_policy = vina-xs-bb64e5e-v1".to_owned(),
            format!("atom_count = {atoms}"),
            "serial_round_trip = ok".to_owned(),
            format!("active_torsion_count = {active}"),
            format!("reported_torsdof = {torsdof}"),
            format!("vina_effective_torsions = {effective}"),
        ] {
            assert!(
                text.lines().any(|line| line == expected),
                "{name}: {expected}"
            );
        }
        assert!(text.contains("hydrogen_policy = "));
        assert!(text.contains(row), "{name}: {row}");
        assert!(text.contains("no docking energy was computed by inspect-prepared"));
    }
}

#[test]
fn inspect_prepared_rejects_malformed_inputs_without_partial_output() {
    let directory =
        std::env::temp_dir().join(format!("ferrumdock-prepared-test-{}", std::process::id()));
    std::fs::create_dir_all(&directory).unwrap();
    let manifest_path = directory.join("case.fdmol");
    let pdbqt_path = directory.join("one_torsion_ligand.pdbqt");
    let manifest = std::fs::read_to_string(fixture("one_torsion_ligand.fdmol")).unwrap();
    let pdbqt = std::fs::read_to_string(fixture("one_torsion_ligand.pdbqt")).unwrap();
    let unhashed: String = manifest
        .lines()
        .filter(|line| !line.starts_with("input_sha256 "))
        .collect::<Vec<_>>()
        .join("\n");
    for (manifest, pdbqt, expected) in [
        ("not a manifest\n".to_owned(), pdbqt.clone(), "manifest"),
        (
            manifest.clone(),
            format!("{pdbqt}REMARK altered\n"),
            "input_sha256 mismatch",
        ),
        (
            unhashed.clone(),
            pdbqt.replace("TORSDOF 1", ""),
            "missing TORSDOF",
        ),
        (
            format!("{unhashed}\nbond 2 11 single aromatic=false rotatable=false\n"),
            pdbqt.clone(),
            "UnsupportedCyclicTorsion",
        ),
    ] {
        std::fs::write(&manifest_path, manifest).unwrap();
        std::fs::write(&pdbqt_path, pdbqt).unwrap();
        let output = run(&["inspect-prepared", manifest_path.to_str().unwrap()]);
        assert_eq!(output.status.code(), Some(2), "{expected}");
        assert!(output.stdout.is_empty(), "{expected}");
        let error = String::from_utf8_lossy(&output.stderr);
        assert!(error.contains(expected), "{expected}: {error}");
    }
    std::fs::remove_file(&pdbqt_path).unwrap();
    std::fs::write(&manifest_path, manifest).unwrap();
    let missing = run(&["inspect-prepared", manifest_path.to_str().unwrap()]);
    assert_eq!(missing.status.code(), Some(1));
    assert!(missing.stdout.is_empty());
    assert_eq!(run(&["inspect-prepared"]).status.code(), Some(2));
    std::fs::remove_file(&manifest_path).unwrap();
    std::fs::remove_dir(directory).unwrap();
}

fn field(text: &str, name: &str) -> f64 {
    text.lines()
        .find_map(|line| line.strip_prefix(&format!("{name} = ")))
        .unwrap_or_else(|| panic!("missing {name}"))
        .parse()
        .unwrap()
}

fn score(ligand: &str, extra: &[&str]) -> Output {
    let receptor = fixture("mini_receptor.fdmol");
    let mut args = vec!["score-complex", "--receptor", &receptor, "--ligand", ligand];
    args.extend_from_slice(extra);
    run(&args)
}

fn check_report(output: Output, mode: &str) -> String {
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let text = String::from_utf8(output.stdout).unwrap();
    assert!(text.contains(&format!("evaluation_mode = {mode}\n")));
    assert!(text.contains("reporting_mode = ScoreOnly\n"));
    assert!(text.contains("not docking"));
    let inter = field(&text, "intermolecular");
    let intra = field(&text, "intramolecular");
    let penalty = field(&text, "box_penalty");
    assert!((field(&text, "search_objective") - inter - intra - penalty).abs() < 1e-9);
    // One effective torsion; the box penalty must not enter the reported score.
    assert!((field(&text, "reported_score") - inter / 1.05846).abs() < 1e-9);
    text
}

#[test]
fn score_complex_grid_mode_scores_the_identity_pose() {
    let ligand = fixture("one_torsion_ligand.fdmol");
    let text = check_report(score(&ligand, &["--mode", "grid"]), "grid");
    assert_eq!(field(&text, "grid_spacing_angstrom"), 0.375);
    assert_eq!(field(&text, "box_penalty"), 0.0);

    let outside = ["--mode", "grid", "--spacing", "0.5"];
    let moved = [&outside[..], &["--center", "-1,0,0", "--size", "4,6,6"]].concat();
    let text = check_report(score(&ligand, &moved), "grid");
    assert!(field(&text, "box_penalty") > 0.0);
}

/// Receptor and ligand fixtures both place an atom at the origin.
#[test]
fn score_complex_direct_mode_reports_the_fixture_overlap_without_output() {
    let ligand = fixture("one_torsion_ligand.fdmol");
    for extra in [&[][..], &["--mode", "direct"]] {
        let output = score(&ligand, extra);
        assert_eq!(output.status.code(), Some(1));
        assert!(output.stdout.is_empty());
        assert!(String::from_utf8_lossy(&output.stderr).contains("coincident atom centers"));
    }
}

#[test]
fn score_complex_direct_mode_scores_a_non_overlapping_ligand() {
    let directory =
        std::env::temp_dir().join(format!("ferrumdock-score-test-{}", std::process::id()));
    std::fs::create_dir_all(&directory).unwrap();
    let manifest_path = directory.join("one_torsion_ligand.fdmol");
    let pdbqt_path = directory.join("one_torsion_ligand.pdbqt");
    let manifest: String = std::fs::read_to_string(fixture("one_torsion_ligand.fdmol"))
        .unwrap()
        .lines()
        .filter(|line| !line.starts_with("input_sha256 "))
        .flat_map(|line| [line, "\n"])
        .collect();
    // Translate every atom by -3.5 angstroms in y.
    let pdbqt: String = std::fs::read_to_string(fixture("one_torsion_ligand.pdbqt"))
        .unwrap()
        .lines()
        .map(|line| {
            if line.starts_with("ATOM") {
                let y: f64 = line[38..46].trim().parse().unwrap();
                [&line[..38], &format!("{:>8.3}", y - 3.5), &line[46..], "\n"].concat()
            } else {
                [line, "\n"].concat()
            }
        })
        .collect();
    std::fs::write(&manifest_path, manifest).unwrap();
    std::fs::write(&pdbqt_path, pdbqt).unwrap();
    let ligand = manifest_path.to_str().unwrap();
    let text = check_report(score(ligand, &[]), "direct");
    assert!(!text.contains("grid_spacing_angstrom"));
    assert!(field(&text, "intermolecular") != 0.0);
    // Grid mode uses the same box and approaches the direct value.
    let grid = check_report(
        score(ligand, &["--mode", "grid", "--spacing", "0.2"]),
        "grid",
    );
    assert!((field(&grid, "intermolecular") - field(&text, "intermolecular")).abs() < 0.1);
    std::fs::remove_file(manifest_path).unwrap();
    std::fs::remove_file(pdbqt_path).unwrap();
    std::fs::remove_dir(directory).unwrap();
}

#[test]
fn score_complex_rejects_invalid_requests_without_output() {
    let ligand = fixture("one_torsion_ligand.fdmol");
    let receptor = fixture("mini_receptor.fdmol");
    for extra in [
        &["--mode", "cuda"][..],
        &["--spacing", "0.5"],
        &["--mode", "grid", "--spacing", "0"],
        &["--center", "0,0"],
        &["--center", "0,0,NaN"],
        &["--size", "4,0,4"],
        &["--size", "4,4,4,4"],
    ] {
        let output = score(&ligand, extra);
        assert_eq!(output.status.code(), Some(2), "{extra:?}");
        assert!(output.stdout.is_empty());
    }
    // Swapped roles and a missing argument.
    for args in [
        vec![
            "score-complex",
            "--receptor",
            &ligand,
            "--ligand",
            &receptor,
        ],
        vec!["score-complex", "--receptor", &receptor],
    ] {
        assert_eq!(run(&args).status.code(), Some(2), "{args:?}");
    }
    // A grid beyond the memory bound is an execution error.
    let output = score(&ligand, &["--mode", "grid", "--spacing", "0.001"]);
    assert_eq!(output.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&output.stderr).contains("value limit"));
}
