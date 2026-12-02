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
    let default_plan = run(&["plan"]);
    assert!(default_plan.status.success());
    let default_text = String::from_utf8(default_plan.stdout).unwrap();
    assert!(default_text.contains("executable = false"));
    assert!(default_text.contains("optimizer = opt00\n"));
    assert!(!default_text.contains("remain unimplemented"));
    assert!(default_text.contains("ferrumdock dock"));
    assert!(default_text.contains("ferrumdock screen"));

    for opt in ["opt00", "opt01", "opt02", "opt03"] {
        let output = run(&[
            "plan",
            "--backend",
            "cuda",
            "--optimizer",
            opt,
            "--seed",
            "0",
        ]);
        assert!(output.status.success(), "{opt}");
        let text = String::from_utf8(output.stdout).unwrap();
        assert!(text.contains("executable = false"));
        assert!(text.contains(&format!("optimizer = {opt}\n")));
        assert!(text.contains("seed = 0"));
    }

    for (alias, canonical) in [("bfgs", "opt00"), ("lbfgs", "opt01"), ("adadelta", "opt03")] {
        let output = run(&[
            "plan",
            "--backend",
            "cuda",
            "--optimizer",
            alias,
            "--seed",
            "0",
        ]);
        assert!(output.status.success(), "{alias}");
        let text = String::from_utf8(output.stdout).unwrap();
        assert!(text.contains("executable = false"));
        assert!(text.contains(&format!(
            "optimizer = {alias} (legacy alias for {canonical})\n"
        )));
        assert!(text.contains("seed = 0"));
    }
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
        "CUDA grid build + batched opt00..opt03 (--backend cuda --optimizer opt00|opt01|opt02|opt03): available (requires CUDA driver/GPU; never falls back to CPU)",
        "Vinardo scoring profile (--scoring vinardo): available",
        "Raw input gateway inspection (inspect-input): available",
        "Single-device receptor-cached streaming screening CLI (screen): available",
        "CUDA backend build status: implemented=true, reason=\"experimental CUDA grid build and batched opt00..opt03 local optimization compiled (requires CUDA driver/GPU at runtime; never falls back to CPU)\"",
        "CUDA hardware probed by status: false",
        "Multi-GPU live hardware scaling, upstream Vina spline tables, external AI rescoring, project license (D-015): not implemented / open",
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

#[test]
fn help_lists_wave2_commands_and_options() {
    let text = String::from_utf8(run(&["--help"]).stdout).unwrap();
    for needle in [
        "ferrumdock inspect-input PATH",
        "ferrumdock screen --manifest PATH --out-dir DIR",
        "[--optimizer opt00|opt01|opt02|opt03|bfgs|lbfgs|adadelta]",
        "[--scoring vina|vinardo]",
        "--grid-cache-entries N",
    ] {
        assert!(text.contains(needle), "{needle}");
    }
}

#[test]
fn plan_accepts_vinardo_and_rejects_other_profiles() {
    let output = run(&["plan", "--scoring", "vinardo", "--backend", "cpu"]);
    assert!(output.status.success());
    let text = String::from_utf8(output.stdout).unwrap();
    assert!(text.contains("scoring = vinardo\n"));
    assert!(text.contains("executable = false"));
    assert_eq!(run(&["plan", "--scoring", "gnina"]).status.code(), Some(2));
}

#[test]
fn score_complex_vinardo_changes_the_energy_in_both_modes_and_reports_the_profile() {
    let ligand = fixture("one_torsion_ligand.fdmol");
    let grid = ["--mode", "grid", "--spacing", "0.5"];
    let vina = check_report(score(&ligand, &grid), "grid");
    assert!(vina.contains("scoring = vina\n"));
    let vinardo_args = [&grid[..], &["--scoring", "vinardo"]].concat();
    let vinardo = check_report(score(&ligand, &vinardo_args), "grid");
    assert!(vinardo.contains("scoring = vinardo\n"));
    assert_ne!(
        field(&vina, "intermolecular"),
        field(&vinardo, "intermolecular")
    );
    // Direct mode shares the fixture overlap rejection of the Vina profile.
    let direct = score(&ligand, &["--scoring", "vinardo"]);
    assert_eq!(direct.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&direct.stderr).contains("coincident atom centers"));
    assert_eq!(
        score(&ligand, &["--scoring", "gnina"]).status.code(),
        Some(2)
    );
}

fn scratch(label: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("ferrumdock-wave2-{label}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn pdb_atom(serial: usize, name: &str, altloc: char, chain: char, seq: usize, x: f64) -> String {
    format!(
        "ATOM  {serial:>5} {name:<4}{altloc}{:>3} {chain}{seq:>4}    {x:>8.3}{:>8.3}{:>8.3}{:>6.2}{:>6.2}          {:>2}  \n",
        "ALA", 1.0, 2.0, 1.0, 10.0, "C"
    )
}

fn write(dir: &std::path::Path, name: &str, text: &str) -> String {
    let path = dir.join(name);
    std::fs::write(&path, text).unwrap();
    path.to_str().unwrap().to_owned()
}

fn sdf_text(atoms: usize) -> String {
    let mut text = String::from("ligand\n  FerrumD 01012600003D\n\n");
    text.push_str(&format!(
        "{atoms:>3}{:>3}  0  0  0  0  0  0  0  0999 V2000\n",
        atoms - 1
    ));
    for index in 0..atoms {
        text.push_str(&format!(
            "{:>10.4}{:>10.4}{:>10.4} C   0  0  0  0  0  0  0  0  0  0  0  0\n",
            index as f64 * 1.5,
            0.0,
            0.0
        ));
    }
    for index in 1..atoms {
        text.push_str(&format!("{index:>3}{:>3}  1  0\n", index + 1));
    }
    text.push_str("M  END\n$$$$\n");
    text
}

#[test]
fn inspect_input_reports_clean_pdb_sdf_and_pdbqt_inputs() {
    let dir = scratch("inspect-ok");
    let pdb = format!(
        "{}{}TER\nEND\n",
        pdb_atom(1, " CA ", ' ', 'A', 1, 1.0),
        pdb_atom(2, " CB ", ' ', 'A', 1, 2.5)
    );
    let pdb_path = write(&dir, "clean.pdb", &pdb);
    let output = run(&["inspect-input", &pdb_path]);
    let text = String::from_utf8_lossy(&output.stdout).to_string();
    assert!(
        output.status.success(),
        "{text}{}",
        String::from_utf8_lossy(&output.stderr)
    );
    for line in [
        "format = pdb",
        "input.atom_records = 2",
        "input.chains.A = 2",
        "status = policy-satisfied",
        "policy.policy_id = inspect-input-strict-v1",
    ] {
        assert!(text.lines().any(|l| l == line), "{line}\n{text}");
    }
    assert!(text.contains("adapter_cache_key = not computed"));

    let json = run(&["inspect-input", &pdb_path, "--json", "--policy", "auto"]);
    assert!(json.status.success());
    let body = String::from_utf8(json.stdout).unwrap();
    assert!(body.starts_with("{\n") && body.trim_end().ends_with('}'));
    assert!(body.contains("\"policy_mode\": \"auto\""));
    assert!(body.contains("\"status\": \"policy-satisfied\""));
    assert!(body.contains("\"atom_records\": 2"));

    let sdf_path = write(&dir, "lig.sdf", &sdf_text(3));
    let output = run(&["inspect-input", &sdf_path, "--format", "sdf"]);
    let text = String::from_utf8_lossy(&output.stdout).to_string();
    assert!(
        output.status.success(),
        "{text}{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(text.contains("format = sdf-v2000"));
    assert!(text.contains("input.record_count = 1"));
    assert!(text.contains("input.records[0].atoms = 3"));
    assert!(text.contains("source_state.connectivity = complete-declared"));

    let pdbqt = fixture("pdb_complexes/3ptb/ligand.pdbqt");
    let output = run(&["inspect-input", &pdbqt, "--format", "pdbqt"]);
    assert!(output.status.success());
    assert!(String::from_utf8_lossy(&output.stdout).contains("input.atom_records = 12"));
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn inspect_input_selects_models_and_chains_explicitly() {
    let dir = scratch("inspect-select");
    let mut pdb = String::new();
    for model in 1..=2 {
        pdb.push_str(&format!("MODEL     {model:>4}\n"));
        pdb.push_str(&pdb_atom(1, " CA ", ' ', 'A', 1, 1.0));
        pdb.push_str(&pdb_atom(2, " CA ", ' ', 'B', 2, 3.0));
        pdb.push_str("ENDMDL\n");
    }
    pdb.push_str("END\n");
    let path = write(&dir, "multi.pdb", &pdb);

    // Several models never select implicitly, in either policy.
    for policy in ["strict", "auto"] {
        let output = run(&["inspect-input", &path, "--policy", policy]);
        assert_eq!(output.status.code(), Some(2), "{policy}");
        assert!(output.stdout.is_empty());
        assert!(String::from_utf8_lossy(&output.stderr).contains("--model"));
    }
    // Strict also needs an explicit chain choice; with one it is satisfied.
    let output = run(&["inspect-input", &path, "--model", "2"]);
    assert_eq!(output.status.code(), Some(2));
    let text = String::from_utf8_lossy(&output.stdout);
    assert!(text.contains("status = policy-not-satisfied"));
    assert!(text.contains("issues[0].choice = Chains"));
    let output = run(&["inspect-input", &path, "--model", "2", "--chains", "A"]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let text = String::from_utf8_lossy(&output.stdout);
    assert!(text.contains("retained.atoms = 1"));
    assert!(text.contains("retained.atoms_removed = 1"));
    assert!(text.contains("source_state.selection = pdb-model-2"));
    // An absent model or chain is rejected, not ignored.
    assert_eq!(
        run(&["inspect-input", &path, "--model", "9"]).status.code(),
        Some(2)
    );
    assert_eq!(
        run(&["inspect-input", &path, "--model", "1", "--chains", "Z"])
            .status
            .code(),
        Some(2)
    );
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn inspect_input_rejects_ambiguous_truncated_and_conflicting_inputs() {
    let dir = scratch("inspect-bad");
    // Alternate locations stay unresolved: strict rejects, auto asks to choose.
    let alt = format!(
        "{}{}END\n",
        pdb_atom(1, " CA ", 'A', 'A', 1, 1.0),
        pdb_atom(2, " CA ", 'B', 'A', 1, 1.4)
    );
    let alt_path = write(&dir, "alt.pdb", &alt);
    for policy in ["strict", "auto"] {
        let output = run(&["inspect-input", &alt_path, "--policy", policy]);
        assert_eq!(output.status.code(), Some(2), "{policy}");
        let text = String::from_utf8_lossy(&output.stdout);
        assert!(text.contains("status = policy-not-satisfied"), "{policy}");
        assert!(text.contains("choice = Altloc"), "{policy}");
    }
    // Truncated records fail before any report.
    let truncated = pdb_atom(1, " CA ", ' ', 'A', 1, 1.0);
    let truncated_path = write(&dir, "cut.pdb", &truncated[..40]);
    let output = run(&["inspect-input", &truncated_path]);
    assert_eq!(output.status.code(), Some(2));
    assert!(output.stdout.is_empty());
    let short_sdf = sdf_text(3).replace("M  END\n$$$$\n", "");
    let short_sdf = &short_sdf[..short_sdf.len() - 30];
    let sdf_path = write(&dir, "cut.sdf", short_sdf);
    let output = run(&["inspect-input", &sdf_path]);
    assert_eq!(output.status.code(), Some(2));
    assert!(output.stdout.is_empty());
    // Conflicting or inapplicable flags, unknown formats, missing files.
    let good_sdf = write(&dir, "ok.sdf", &sdf_text(3));
    let good_pdb = write(&dir, "ok.pdb", &pdb_atom(1, " CA ", ' ', 'A', 1, 1.0));
    for args in [
        vec!["inspect-input", &good_pdb, "--format", "sdf"],
        vec!["inspect-input", &good_sdf, "--format", "pdb"],
        vec!["inspect-input", &good_sdf, "--model", "1"],
        vec!["inspect-input", &good_sdf, "--chains", "A"],
        vec!["inspect-input", &good_pdb, "--chains", "AB"],
        vec!["inspect-input", &good_pdb, "--format", "mol2"],
        vec!["inspect-input", &good_pdb, "--policy", "lenient"],
        vec!["inspect-input", &good_pdb, "--json", "--json"],
        vec!["inspect-input"],
        vec!["inspect-input", &good_pdb, &good_sdf],
    ] {
        let output = run(&args);
        assert_eq!(output.status.code(), Some(2), "{args:?}");
        assert!(output.stdout.is_empty(), "{args:?}");
    }
    let unsupported = write(&dir, "x.cif", "data_x\n");
    assert_eq!(run(&["inspect-input", &unsupported]).status.code(), Some(2));
    let missing = dir.join("missing.pdb");
    assert_eq!(
        run(&["inspect-input", missing.to_str().unwrap()])
            .status
            .code(),
        Some(1)
    );
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn inspect_input_rejects_oversized_file_before_reading_it() {
    let path = std::env::temp_dir().join(format!("fd-oversized-{}.pdb", std::process::id()));
    // Sparse file one byte over the 512 MiB gateway limit; never read in full.
    let file = std::fs::File::create(&path).unwrap();
    file.set_len(512 * 1024 * 1024 + 1).unwrap();
    drop(file);
    let output = run(&["inspect-input", path.to_str().unwrap()]);
    std::fs::remove_file(&path).unwrap();
    assert_eq!(output.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&output.stderr).contains("limit"));
}

#[test]
fn inspect_input_selects_blank_chain_id_explicitly_under_strict_policy() {
    let dir = scratch("inspect-blank-chain");
    let pdb = format!(
        "{}{}END\n",
        pdb_atom(1, " CA ", ' ', ' ', 1, 1.0),
        pdb_atom(2, " CA ", ' ', 'A', 2, 3.0)
    );
    let path = write(&dir, "blank.pdb", &pdb);

    let ambiguous = run(&["inspect-input", &path, "--policy", "strict"]);
    assert_eq!(ambiguous.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&ambiguous.stdout).contains("status = policy-not-satisfied"));

    for chains in [" ", " ,A"] {
        let output = run(&[
            "inspect-input",
            &path,
            "--policy",
            "strict",
            "--chains",
            chains,
        ]);
        assert_eq!(
            output.status.code(),
            Some(0),
            "{chains:?}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
    }
    let blank_only = run(&[
        "inspect-input",
        &path,
        "--policy",
        "strict",
        "--chains",
        " ",
    ]);
    let text = String::from_utf8_lossy(&blank_only.stdout);
    assert!(text.contains("policy.chains = Only({' '})"), "{text}");
    let both = run(&[
        "inspect-input",
        &path,
        "--policy",
        "strict",
        "--chains",
        " ,A",
    ]);
    assert!(String::from_utf8_lossy(&both.stdout).contains("policy.chains = Only({' ', 'A'})"));
    std::fs::remove_dir_all(dir).unwrap();
}
