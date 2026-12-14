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
fn removed_options_report_replacements_before_validation_or_io() {
    let directory =
        std::env::temp_dir().join(format!("ferrumdock-cli-test-{}", std::process::id()));
    std::fs::create_dir_all(&directory).unwrap();
    let out_dir = directory.join("output");
    let single_file = directory.join("poses.sdf");
    let missing = directory.join("missing");
    let out_dir_arg = out_dir.to_str().unwrap();
    let missing_arg = missing.to_str().unwrap();
    let dock = [
        "dock",
        "--receptor",
        missing_arg,
        "--ligand",
        missing_arg,
        "--out-dir",
        out_dir_arg,
        "--cpu-threads",
        "1",
        "--restraints-json",
        missing_arg,
    ];
    let ensemble = [
        "dock",
        "--receptor-ensemble",
        missing_arg,
        "--ligand-ensemble",
        missing_arg,
        "--out-dir",
        out_dir_arg,
        "--cpu-threads",
        "1",
    ];
    let screen = [
        "screen",
        "--manifest",
        missing_arg,
        "--out-dir",
        out_dir_arg,
        "--backend",
        "cuda",
        "--devices",
        "0,999",
        "--cpu-threads",
        "1",
    ];

    // Removed spellings are intentional. Exercise both an absent and a supplied
    // value, including calls that already supply the canonical option.
    for (base, removed, replacement, value) in [
        (&dock[..], "--cpu", "--cpu-threads", "2"),
        (&ensemble[..], "--cpu", "--cpu-threads", "2"),
        (&screen[..], "--cpu", "--cpu-threads", "2"),
        (&screen[..], "--device-ordinals", "--devices", "0,0"),
        (
            &dock[..],
            "--out",
            "--out-dir",
            single_file.to_str().unwrap(),
        ),
        (
            &ensemble[..],
            "--out",
            "--out-dir",
            single_file.to_str().unwrap(),
        ),
    ] {
        let first_line_prefix = if base == ensemble {
            "error: ensemble dock: "
        } else {
            "error: "
        };
        let expected = format!(
            "{first_line_prefix}unknown option '{removed}'; use --help\nHint: use {replacement} instead.\n"
        );
        let mut args = base.to_vec();
        args.push(removed);
        for trailing in [&[][..], &[value][..]] {
            let output = run(&[args.as_slice(), trailing].concat());
            assert_eq!(output.status.code(), Some(2), "{args:?}");
            assert!(output.stdout.is_empty(), "{args:?}");
            assert_eq!(String::from_utf8_lossy(&output.stderr), expected);
            assert!(!out_dir.exists());
            assert!(!single_file.exists());
        }
    }
    std::fs::remove_dir(directory).unwrap();
}

#[test]
fn valid_plans_never_claim_execution() {
    let default_plan = run(&["plan"]);
    assert!(default_plan.status.success());
    let default_text = String::from_utf8(default_plan.stdout).unwrap();
    assert!(default_text.contains("executable = false"));
    assert!(default_text.contains("optimizer = auto (resolved during ligand preparation)\n"));
    assert!(default_text.contains("cuda_kernels = rust\n"));
    assert!(default_text.contains("ptx_source = rust-bundled\n"));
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
        vec!["status", "--json", "--json"],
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
        "CUDA grid build and batched local solvers (--backend cuda): available (uses bundled Rust PTX and requires a CUDA driver and GPU)",
        "CUDA local kernel mapping: selected internally and recorded per run",
        "Vinardo scoring profile (--scoring vinardo): available",
        "Raw input gateway inspection (inspect-input): available",
        "Receptor-cached streaming screening CLI (screen): available",
        "CUDA hardware probed by status: false",
        "Open gaps: sustained/dynamic and four-GPU runtime qualification; upstream Vina spline tables; AD4 screening and multi-seed or resident AD4 docking; release qualification (FD-013), plus CUDA-resident cooperative policy and two-sidechain CLI, and full PB2 cohort qualification of native preparation",
        "Native prepared SMILES library (prepared-library build|inspect|verify): experimental. build uses bounded --prepare-workers N CPU threads, one by default, and writes rows in source order. A successful build produces a row result for each physical row and hard failures abort. Plain inspect opens the directory and manifest, inspect --row checks the containing shard and verify checks all shards. Prepared-library has no resume or screen intake",
        "Native complex preparation (prepare-complex-native): one PDB or mmCIF protein receptor and one SDF or SMILES ligand to separate PDBQT and .fdmol files. Report schema ferrumdock-native-complex-preparation-v1",
        "Native preparation coverage: only supported chemistry is accepted and other input is rejected. These prepared inputs are separate from the restricted raw score-complex --native prototype",
        "Native receptor retention options (prepare-receptor-native and prepare-complex-native, off by default): --allow-fixed-zinc or --allow-fixed-divalent-ions, --retain-edo-gol, --retain-sulfate, --retain-dms, --model-gol-oh and --retain-peg. PDB input with vina or vinardo scoring only, and not with --drop-hetero",
        "Native V2000 observed stereo (prepare-ligand-native and prepare-complex-native, off by default): 3D V2000 SDF only. --observed-v2000-carbon-stereo covers coordinate-confirmed neutral carbon parity. --observed-v2000-phosphorus-stereo covers neutral all-oxygen P(V) parity and also requires explicit hydrogens, --hydrogens keep and vina or vinardo scoring",
        "Native preparation cache (--cache-dir DIR on all three native preparation commands, off by default): verified content-addressed reuse of each prepared molecule",
        "CPU FP64 fixed-atom opt00 conformer minimization and sample-relative GeometryModel energies (minimize_geometry_fixed, relative_energy): library-only",
        "CPU FP64 joint two-sidechain oracle (JointSidechainOracle new_groups): library-only. The dock --ensemble-joint-refine CLI stays CPU one-sidechain and counts attempted optimizer and oracle evaluations on rejected rows",
        "Automatic pocket proposal (dock --pocket auto): opt-in CPU Vina for 1 to 8 bounded enclosed receptor cavities with explicit MC start allocation",
        "CPU reference steric-cooperative-v1 search (run_steric_cooperative): library-only 16-slot soft-to-hard bank promotion within the bank cap",
        "Input gateway formats (inspect-input): PDB, PDBQT, SDF V2000/V3000, mmCIF atom_site, XYZ",
        "Direct-sum pose refinement (dock/screen --refine-direct none|rescore|minimize [--refine-top-k N]): available",
        "Search strategies (--search-strategy mc|lga|csa) and symmetry RMSD (--rmsd-metric symmetry): available",
        "CPU dock/screen evaluators reuse validated systems and receptor grids (prepared evaluators): available",
        "AutoDock 4.2 pair scoring (score-pair --ad4): available (CPU pair reference only)",
        "Device list validation and multi-device shard runtime (screen --devices): available (one thread-owned CUDA session per ordinal; historical two-GPU static-shard validation recorded; hardware not probed)",
        "Screen scheduler: bounded prepared-input and output workers with nominal memory budgets",
        "CPU Independent MC search budget (dock --search-evaluation-budget N): available for a single-pair, single-seed CPU Vina/Vinardo MC dock. N is a positive search-only quota of at least --exhaustiveness. Direct refinement is counted separately. Not combined with --parquet-dir",
        "CUDA screen grouping: single-device host-controlled MC with the default local solver automatically packs an eligible mixed subset when the planned group count falls",
        "Unresolved historical check: CR-06 1hsg batch=16 aggregate mean-energy gate failed in a recorded run on RTX 4070 Ti SUPER at 3ff0aa7 and remains unresolved on that device",
        #[cfg(target_os = "linux")]
        "Canonical fd-result-v1 TSV export (export DATASET_DIR --out NEW.tsv [--top-k N]): available for one chunk of dock tasks with primary ranked results per task (N is positive and applies per task). Canonical datasets have no SDF, PDBQT or screen export",
    ] {
        assert!(text.lines().any(|found| found == line), "{line}");
    }
    let license = format!("Project license (D-015): {}", env!("CARGO_PKG_LICENSE"));
    assert!(text.lines().any(|line| line == license));

    let cuda_status = format!(
        "CUDA backend build status: implemented=true, reason=\"{}\"",
        fd_cuda::status().reason
    );
    assert!(text.lines().any(|line| line == cuda_status));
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
        "[--scoring vina|vinardo]",
        "[--format pdb|pdbqt|sdf|mmcif|xyz]",
        "[--observed-v2000-phosphorus-stereo]",
        "ferrumdock prepare-input --input PATH --role receptor|ligand",
        "ferrumdock score-pair --ad4 --ad4-a TYPE --ad4-b TYPE --distance ANGSTROM",
        "[--refine-direct none|rescore|minimize]",
        "[--refine-top-k N]",
        "[--device-ordinal N | --devices N[,N...]]",
        "[--host-budget-mib N] [--device-budget-mib N]",
        "default to 0.0 e; they affect electrostatics",
        "inspected-only",
        "printed to stdout",
        "AD4 reports\n            intermolecular + torsional entropy only. Direct CUDA supports AD4.\n            Direct AD4 is not available in dock/screen.\n            dock --scoring ad4 runs experimental single-seed AD4 grid docking.\n            AD4 screening is not available.\n",
    ] {
        assert!(text.contains(needle), "{needle}");
    }
    assert!(!text.contains("--cuda-kernels"));
    for command in ["prepare-ligand-native", "prepare-receptor-native"] {
        let output = run(&[command, "--help"]);
        assert!(output.status.success(), "{command}");
        let detail = String::from_utf8(output.stdout).unwrap();
        let synopsis = detail.lines().next().unwrap();
        assert!(
            text.lines().any(|line| line.trim() == synopsis),
            "{synopsis}"
        );
    }
}

#[test]
fn plan_accepts_vinardo_and_rejects_other_profiles() {
    let output = run(&["plan", "--scoring", "vinardo", "--backend", "cpu"]);
    assert!(output.status.success());
    let text = String::from_utf8(output.stdout).unwrap();
    assert!(text.contains("scoring = vinardo\n"));
    assert!(text.contains("executable = false"));
    assert!(!text.contains("cuda_kernels = "));
    assert!(!text.contains("ptx_source = "));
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
    let unsupported = write(&dir, "x.inchi", "InChI=1S/CH4/h1H4\n");
    assert_eq!(run(&["inspect-input", &unsupported]).status.code(), Some(2));
    let compressed = write(&dir, "x.gz", "not decompressed\n");
    assert_eq!(run(&["inspect-input", &compressed]).status.code(), Some(2));
    let bad_cif = write(&dir, "x.cif", "data_x\n");
    assert_eq!(run(&["inspect-input", &bad_cif]).status.code(), Some(2));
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

const V3000_ETHANOL: &str = "ethanol
     RDKit          3D

  0  0  0     0  0            999 V3000
M  V30 BEGIN CTAB
M  V30 COUNTS 3 2 0 0 0
M  V30 BEGIN ATOM
M  V30 1 C 0.0 0.0 0.0 0
M  V30 2 C 1.5 0.0 0.0 0
M  V30 3 O 2.1 1.2 0.0 0
M  V30 END ATOM
M  V30 BEGIN BOND
M  V30 1 1 1 2
M  V30 2 1 2 3
M  V30 END BOND
M  V30 END CTAB
M  END
$$$$
";

const MMCIF_MINIMAL: &str = "data_TEST
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.B_iso_or_equiv
_atom_site.pdbx_formal_charge
_atom_site.auth_seq_id
_atom_site.auth_asym_id
_atom_site.pdbx_PDB_model_num
ATOM 1 N N . GLY A 1 ? 1.000 2.000 3.000 1.00 10.50 ? 7 A 1
ATOM 2 C CA . GLY A 1 ? 1.500 2.500 3.500 1.00 11.00 ? 7 A 1
#
";

const XYZ_WATER: &str =
    "3\nwater\nO 0.000 0.000 0.000\nH 0.757 0.586 0.000\nH -0.757 0.586 0.000\n";

fn field_text<'a>(text: &'a str, name: &str) -> &'a str {
    text.lines()
        .find_map(|line| line.strip_prefix(&format!("{name} = ")))
        .unwrap_or_else(|| panic!("missing {name} in {text}"))
}

#[test]
fn inspect_input_reads_sdf_v3000_mmcif_and_xyz() {
    let dir = scratch("inspect-wave-f");
    let sdf = write(&dir, "eth.sdf", V3000_ETHANOL);
    let output = run(&["inspect-input", &sdf]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let text = String::from_utf8(output.stdout).unwrap();
    assert_eq!(field_text(&text, "format"), "sdf-v3000");
    assert_eq!(field_text(&text, "parse_support"), "raw-record-reader");
    assert_eq!(field_text(&text, "source_state.atoms"), "3");
    assert_eq!(field_text(&text, "source_state.bonds"), "2");
    // --format sdf accepts V3000 as well as V2000.
    assert!(run(&["inspect-input", &sdf, "--format", "sdf"])
        .status
        .success());
    assert_eq!(
        run(&["inspect-input", &sdf, "--format", "pdb"])
            .status
            .code(),
        Some(2)
    );
    let json = String::from_utf8(run(&["inspect-input", &sdf, "--json"]).stdout).unwrap();
    assert!(json.contains("\"format\": \"sdf-v3000\""), "{json}");

    let cif = write(&dir, "x.cif", MMCIF_MINIMAL);
    let output = run(&["inspect-input", &cif, "--format", "mmcif", "--model", "1"]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let text = String::from_utf8(output.stdout).unwrap();
    assert_eq!(field_text(&text, "format"), "mmcif");
    assert_eq!(field_text(&text, "input.atom_records"), "2");
    assert_eq!(
        field_text(&text, "input.connectivity"),
        "mmCIF _atom_site only (connectivity records skipped)"
    );
    let json =
        String::from_utf8(run(&["inspect-input", &cif, "--json", "--model", "1"]).stdout).unwrap();
    assert!(json.contains("\"format\": \"mmcif\""), "{json}");
    assert!(!json.contains("CONECT only"), "{json}");

    // CIF data-block keywords are case-insensitive.
    let upper = write(
        &dir,
        "upper.cif",
        &MMCIF_MINIMAL.replacen("data_", "DATA_", 1),
    );
    let output = run(&["inspect-input", &upper, "--model", "1"]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let text = String::from_utf8(output.stdout).unwrap();
    assert_eq!(field_text(&text, "format"), "mmcif");
    assert_eq!(
        run(&["inspect-input", &cif, "--format", "xyz"])
            .status
            .code(),
        Some(2)
    );

    let xyz = write(&dir, "water.xyz", XYZ_WATER);
    let output = run(&["inspect-input", &xyz, "--format", "xyz"]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let text = String::from_utf8(output.stdout).unwrap();
    assert_eq!(field_text(&text, "format"), "xyz");
    assert_eq!(field_text(&text, "input.atom_count"), "3");
    assert_eq!(field_text(&text, "input.elements.H"), "2");
    let json = String::from_utf8(run(&["inspect-input", &xyz, "--json"]).stdout).unwrap();
    assert!(
        json.contains("\"format\": \"xyz\"") && json.contains("\"atom_count\": 3"),
        "{json}"
    );
    // XYZ has no models or chains.
    assert_eq!(
        run(&["inspect-input", &xyz, "--chains", "A"]).status.code(),
        Some(2)
    );
    let truncated = write(&dir, "bad.xyz", "3\nwater\nO 0 0 0\n");
    assert_eq!(run(&["inspect-input", &truncated]).status.code(), Some(2));
    std::fs::remove_dir_all(dir).unwrap();
}

fn pair_field(text: &str, name: &str) -> f64 {
    field_text(text, name).parse().unwrap()
}

#[test]
fn score_pair_ad4_reports_terms_gradient_and_rejects_vina_options() {
    let output = run(&[
        "score-pair",
        "--ad4",
        "--ad4-a",
        "C",
        "--ad4-b",
        "OA",
        "--distance",
        "3.6",
        "--charge-a",
        "0.2",
        "--charge-b",
        "-0.4",
    ]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let text = String::from_utf8(output.stdout).unwrap();
    let sum = ["vdw", "hbond", "elec", "desolv"]
        .iter()
        .map(|term| pair_field(&text, term))
        .sum::<f64>();
    let total = pair_field(&text, "total");
    assert!((sum - total).abs() < 1e-9, "{sum} vs {total}");
    assert!(pair_field(&text, "vdw") != 0.0 && pair_field(&text, "elec") != 0.0);
    assert!(
        text.lines().any(|line| line == "charges_e = (0.2, -0.4)"),
        "{text}"
    );
    // Full-precision display: a tiny charge never prints as zero.
    let tiny = run(&[
        "score-pair",
        "--ad4",
        "--ad4-a",
        "C",
        "--ad4-b",
        "OA",
        "--distance",
        "3.6",
        "--charge-a",
        "1e-9",
        "--charge-b",
        "-1e-9",
    ]);
    assert!(tiny.status.success());
    let tiny = String::from_utf8(tiny.stdout).unwrap();
    assert!(
        tiny.lines().any(|line| line == "charge_a_e = 0.000000001"),
        "{tiny}"
    );
    assert!(
        tiny.lines().any(|line| line == "charge_b_e = -0.000000001"),
        "{tiny}"
    );
    assert!(
        tiny.lines()
            .any(|line| line == "charges_e = (0.000000001, -0.000000001)"),
        "{tiny}"
    );
    // 1-D pair along x: the Cartesian gradient norm is |dE/dr|.
    let derivative = pair_field(&text, "dE_dr_kcal_per_mol_angstrom");
    assert!((pair_field(&text, "gradient_norm") - derivative.abs()).abs() < 1e-9);

    // Beyond the AD4 cutoff everything is exactly zero.
    let far = String::from_utf8(
        run(&[
            "score-pair",
            "--ad4",
            "--ad4-a",
            "C",
            "--ad4-b",
            "C",
            "--distance",
            "9",
        ])
        .stdout,
    )
    .unwrap();
    assert_eq!(pair_field(&far, "total"), 0.0);

    for args in [
        vec![
            "score-pair",
            "--ad4",
            "--ad4-a",
            "C",
            "--ad4-b",
            "C",
            "--distance",
            "3",
            "--xs-a",
            "C_H",
        ],
        vec![
            "score-pair",
            "--ad4",
            "--ad4-a",
            "C",
            "--ad4-b",
            "C",
            "--distance",
            "3",
            "--hydrophobic",
        ],
        vec![
            "score-pair",
            "--ad4",
            "--ad4-a",
            "C",
            "--ad4-b",
            "C",
            "--distance",
            "3",
            "--hbond",
        ],
        vec![
            "score-pair",
            "--ad4",
            "--ad4-a",
            "C",
            "--ad4-b",
            "C",
            "--distance",
            "3",
            "--radius-a",
            "1.9",
        ],
        vec!["score-pair", "--ad4", "--ad4-a", "C", "--distance", "3"],
        vec![
            "score-pair",
            "--ad4",
            "--ad4-a",
            "C",
            "--ad4-b",
            "Xx",
            "--distance",
            "3",
        ],
        vec![
            "score-pair",
            "--ad4",
            "--ad4-a",
            "C",
            "--ad4-b",
            "C",
            "--distance",
            "3",
            "--charge-a",
            "nan",
        ],
        vec!["score-pair", "--ad4-a", "C", "--distance", "3"],
        vec![
            "score-pair",
            "--ad4",
            "--ad4-a",
            "C",
            "--ad4-b",
            "C",
            "--distance",
            "0",
        ],
    ] {
        let output = run(&args);
        assert_eq!(output.status.code(), Some(2), "{args:?}");
        assert!(output.stdout.is_empty(), "{args:?}");
    }
}

#[cfg(unix)]
mod external {
    use super::*;

    fn complex(name: &str) -> String {
        format!("{}/../../fixtures/{name}", env!("CARGO_MANIFEST_DIR"))
    }

    /// Mock adapter run as `/bin/sh <script> ...`; no executable bit is needed.
    fn script(dir: &std::path::Path, name: &str, body: &str) -> String {
        write(dir, name, body)
    }

    #[test]
    fn prepare_input_publishes_pinned_files_in_a_nested_subdirectory_without_leftovers() {
        let dir = scratch("prepare-pinned");
        let input = write(
            &dir,
            "lig.xyz",
            "9\nsource\nC 0 0 0\nC 1.5 0 0\nO 2 1 0\nN 2 -1 0\nH 1.6 -2 0\nS 3.8 -1 0\nC 4.4 0.5 0\nCl 6 0.5 0\nH -0.3 1 0\n",
        );
        let fdmol = std::fs::read_to_string(complex("rigid_ligand.fdmol")).unwrap();
        let nested = script(
            &dir,
            "nested.sh",
            &format!(
                "mkdir -p \"$2/sub\"\ncp '{}' \"$2/sub/rigid_ligand.pdbqt\"\nsed 's#rigid_ligand.pdbqt#sub/rigid_ligand.pdbqt#' '{}' > \"$2/molecule.fdmol\"\n",
                complex("rigid_ligand.pdbqt"),
                complex("rigid_ligand.fdmol")
            ),
        );
        assert!(fdmol.contains("rigid_ligand.pdbqt"));
        let out_dir = dir.join("a").join("b");
        let output = run(&[
            "prepare-input",
            "--input",
            input.as_str(),
            "--role",
            "ligand",
            "--adapter-exe",
            "/bin/sh",
            "--adapter-version",
            "mock-1",
            "--adapter-arg",
            nested.as_str(),
            "--out-dir",
            out_dir.to_str().unwrap(),
        ]);
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(out_dir.join("molecule.fdmol").is_file());
        assert!(out_dir.join("sub/rigid_ligand.pdbqt").is_file());
        let names = |folder: std::path::PathBuf| {
            let mut names: Vec<String> = std::fs::read_dir(folder)
                .unwrap()
                .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
                .collect();
            names.sort();
            names
        };
        assert_eq!(names(out_dir.clone()), vec!["molecule.fdmol", "sub"]);
        assert_eq!(names(out_dir.join("sub")), vec!["rigid_ligand.pdbqt"]);
    }

    #[test]
    fn prepare_input_validates_adapter_output_and_never_fabricates_chemistry() {
        let dir = scratch("prepare");
        // Heavy atoms must equal the fixture's C C O N S C Cl; hydrogens are free.
        let input = write(
            &dir,
            "lig.xyz",
            "9\nsource\nC 0 0 0\nC 1.5 0 0\nO 2 1 0\nN 2 -1 0\nH 1.6 -2 0\nS 3.8 -1 0\nC 4.4 0.5 0\nCl 6 0.5 0\nH -0.3 1 0\n",
        );
        let mismatched = write(&dir, "water.xyz", XYZ_WATER);
        let good = script(
            &dir,
            "good.sh",
            &format!(
                "cp '{}' \"$2/molecule.fdmol\"\ncp '{}' \"$2/rigid_ligand.pdbqt\"\n",
                complex("rigid_ligand.fdmol"),
                complex("rigid_ligand.pdbqt")
            ),
        );
        let out_dir = dir.join("prepared");
        let base = |out: &std::path::Path, script: &str, extra: &[&str]| {
            let mut args = vec![
                "prepare-input",
                "--input",
                input.as_str(),
                "--role",
                "ligand",
                "--adapter-exe",
                "/bin/sh",
                "--adapter-version",
                "mock-1",
                "--adapter-arg",
                script,
                "--out-dir",
                out.to_str().unwrap(),
            ];
            args.extend_from_slice(extra);
            run(&args)
        };
        let output = base(&out_dir, &good, &[]);
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let text = String::from_utf8(output.stdout).unwrap();
        assert_eq!(field_text(&text, "cache_key").len(), 64);
        assert_eq!(field_text(&text, "adapter_version"), "mock-1");
        assert_eq!(field_text(&text, "atom_count"), "13");
        assert!(out_dir.join("molecule.fdmol").is_file());
        assert!(out_dir.join("rigid_ligand.pdbqt").is_file());
        // The kept output is importable by the existing prepared importer.
        let kept = out_dir.join("molecule.fdmol");
        assert!(run(&["inspect-prepared", kept.to_str().unwrap()])
            .status
            .success());
        // Never overwrites a previous result.
        assert_eq!(base(&out_dir, &good, &[]).status.code(), Some(2));

        // Source heavy-atom identity: an adapter that returns another molecule fails.
        let mismatch_out = dir.join("mismatch");
        let output = run(&[
            "prepare-input",
            "--input",
            &mismatched,
            "--role",
            "ligand",
            "--adapter-exe",
            "/bin/sh",
            "--adapter-version",
            "mock-1",
            "--adapter-arg",
            &good,
            "--out-dir",
            mismatch_out.to_str().unwrap(),
        ]);
        assert_eq!(output.status.code(), Some(2));
        assert!(
            String::from_utf8_lossy(&output.stderr).contains("AtomMappingMismatch"),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(!mismatch_out.exists());

        // A symbolic-link --out-dir is refused and its target stays untouched.
        let real = dir.join("real-target");
        std::fs::create_dir(&real).unwrap();
        let link = dir.join("link-out");
        std::os::unix::fs::symlink(&real, &link).unwrap();
        assert_eq!(base(&link, &good, &[]).status.code(), Some(2));
        assert_eq!(std::fs::read_dir(&real).unwrap().count(), 0);

        // Nested nonexistent --out-dir is created; a symlinked ancestor is refused.
        let nested = dir.join("a").join("b").join("c");
        let output = base(&nested, &good, &[]);
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(nested.join("molecule.fdmol").is_file());
        assert_eq!(
            std::fs::read_dir(&nested).unwrap().count(),
            2,
            "no staging files may remain"
        );
        let through_link = dir.join("link-out").join("sub").join("out");
        assert_eq!(base(&through_link, &good, &[]).status.code(), Some(2));
        assert_eq!(std::fs::read_dir(&real).unwrap().count(), 0);

        // A pre-existing PDBQT target blocks the run before anything is written.
        let partial = dir.join("partial");
        std::fs::create_dir(&partial).unwrap();
        std::fs::write(partial.join("rigid_ligand.pdbqt"), "old").unwrap();
        assert_eq!(base(&partial, &good, &[]).status.code(), Some(2));
        assert!(!partial.join("molecule.fdmol").exists());
        assert_eq!(
            std::fs::read_to_string(partial.join("rigid_ligand.pdbqt")).unwrap(),
            "old"
        );

        let json = String::from_utf8(
            base(
                &dir.join("prepared-json"),
                &good,
                &["--json", "--timeout-secs", "30"],
            )
            .stdout,
        )
        .unwrap();
        assert!(
            json.contains("\"cache_key\"") && json.contains("\"atom_count\": 13"),
            "{json}"
        );

        // Wrong role, non-zero exit, garbage output and a missing executable.
        let wrong_role = dir.join("wrong-role");
        let args = [
            "prepare-input",
            "--input",
            input.as_str(),
            "--role",
            "receptor",
            "--adapter-exe",
            "/bin/sh",
            "--adapter-version",
            "mock-1",
            "--adapter-arg",
            good.as_str(),
            "--out-dir",
            wrong_role.to_str().unwrap(),
        ];
        assert_eq!(run(&args).status.code(), Some(2));
        assert!(!wrong_role.exists());
        let failing = script(&dir, "fail.sh", "echo boom >&2\nexit 3\n");
        let failed = dir.join("failed");
        let output = base(&failed, &failing, &[]);
        assert_eq!(output.status.code(), Some(1));
        assert!(String::from_utf8_lossy(&output.stderr).contains("boom"));
        assert!(!failed.exists());
        let garbage = script(
            &dir,
            "garbage.sh",
            "echo nonsense > \"$2/molecule.fdmol\"\n",
        );
        let invalid = dir.join("invalid");
        assert_eq!(base(&invalid, &garbage, &[]).status.code(), Some(2));
        assert!(!invalid.exists());
        let missing = dir.join("missing");
        let output = run(&[
            "prepare-input",
            "--input",
            &input,
            "--role",
            "ligand",
            "--adapter-exe",
            "/nonexistent/ferrumdock-adapter",
            "--adapter-version",
            "1",
            "--out-dir",
            missing.to_str().unwrap(),
        ]);
        assert_eq!(output.status.code(), Some(1));
        // Usage errors.
        for args in [
            vec!["prepare-input"],
            vec![
                "prepare-input",
                "--input",
                &input,
                "--role",
                "solvent",
                "--adapter-exe",
                "x",
                "--adapter-version",
                "1",
                "--out-dir",
                "o",
            ],
            vec![
                "prepare-input",
                "--input",
                &input,
                "--role",
                "ligand",
                "--adapter-exe",
                "x",
                "--adapter-version",
                "1",
                "--out-dir",
                "o",
                "--timeout-secs",
                "0",
            ],
            vec!["prepare-input", "--bogus"],
        ] {
            assert_eq!(run(&args).status.code(), Some(2), "{args:?}");
        }
        std::fs::remove_dir_all(dir).unwrap();
    }
}

#[test]
fn help_scopes_historical_two_gpu_evidence() {
    let output = run(&["--help"]);
    assert!(output.status.success());
    let help = String::from_utf8(output.stdout).unwrap();
    let help = help.split_whitespace().collect::<Vec<_>>().join(" ");
    for claim in [
        "Historical two-GPU static-shard validation of screen --devices was recorded on 2026-12-10",
        "one prepared Vina resident-MC workload",
        "two paired 32-task repeats on one node each of 2x RTX 5070 Ti and 2x RTX 4070 Ti SUPER",
        "Broader workloads, other GPU types, sustained and dynamic-schedule throughput and four-GPU scaling remain unqualified.",
        "A separate single-GPU CR-06 cooperative optimizer check on RTX 4070 Ti SUPER failed and is unresolved.",
        "Help and status do not probe hardware.",
        "do not claim full Vina/GNINA parity",
    ] {
        assert!(help.contains(claim), "{claim}");
    }
    assert!(!help.contains("unverified on physical multi-GPU hardware"));
    assert!(!help.contains("measured multi-GPU scaling"));
}

#[test]
fn help_scopes_export_search_budget_and_screen_grouping() {
    let help = |args: &[&str]| {
        let output = run(args);
        assert!(output.status.success(), "{args:?}");
        let text = String::from_utf8(output.stdout).unwrap();
        text.split_whitespace().collect::<Vec<_>>().join(" ")
    };
    let export = "Preview datasets export .sdf, .pdbqt or .tsv. Canonical fd-result-v1 datasets from dock --result-schema v1 export .tsv only. That path covers one chunk of dock tasks and writes the primary ranked results of each task. --top-k applies to each task separately. Canonical datasets have no SDF, PDBQT or screen export.";
    for args in [&["--help"][..], &["export", "--help"]] {
        let text = help(args);
        assert!(text.contains("--top-k N must be positive."), "{args:?}");
        assert!(text.contains(export), "{args:?}");
    }

    let usage = "[--search-evaluation-budget N] (search budget is for single-pair, single-seed CPU Vina or Vinardo MC only. N is a positive search-only quota of at least --exhaustiveness)";
    for args in [&["--help"][..], &["dock", "--help"], &["help", "dock"]] {
        assert!(help(args).contains(usage), "{args:?}");
    }
    let dock = help(&["dock", "--help"]);
    for claim in [
        "It requires --backend cpu, --search-strategy mc, one seed and Vina or Vinardo.",
        "Direct refinement is counted separately and is outside N.",
        "Dock rejects the flag with several incompatible options.",
        "These include --parquet-dir, --pocket-set, ensemble inputs, resident search, --policy-preset, --restraints-json and --init-sampler halton.",
        "Search preconditioning is also incompatible. This list is not exhaustive.",
        "Screen does not accept the flag.",
    ] {
        assert!(dock.contains(claim), "{claim}");
    }

    let grouping = "Single-device host-controlled CUDA MC with the default local solver automatically packs an eligible mixed subset when that lowers the planned group count.";
    for args in [&["screen", "--help"][..], &["help", "screen"]] {
        let text = help(args);
        assert!(text.contains(grouping), "{args:?}");
        assert!(!text.contains("--search-evaluation-budget"), "{args:?}");
    }
    assert!(!help(&["minimize", "--help"]).contains("--search-evaluation-budget"));
}

#[test]
fn removed_external_rescore_command_is_rejected() {
    let output = run(&["rescore", "--run-dir", "missing"]);
    assert_eq!(output.status.code(), Some(2));
    let help = String::from_utf8(run(&["--help"]).stdout).unwrap();
    assert!(!help.contains("ferrumdock rescore --"));
    assert!(help.contains("--refine-direct none|rescore|minimize"));
}

#[test]
fn removed_cuda_kernel_option_is_rejected_before_input_access() {
    for (command, input_args) in [
        (
            "dock",
            &[
                "--receptor",
                "missing",
                "--ligand",
                "missing",
                "--box-json",
                "missing",
            ][..],
        ),
        ("screen", &["--manifest", "missing"][..]),
    ] {
        for (backend, kernels) in [
            ("cpu", "rust"),
            ("cuda", "rust"),
            ("cuda", "cpp"),
            ("cuda", "bad"),
        ] {
            let mut args = vec![
                command,
                "--backend",
                backend,
                "--cuda-kernels",
                kernels,
                "--out-dir",
                "missing",
            ];
            args.extend_from_slice(input_args);
            let output = run(&args);
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert_eq!(output.status.code(), Some(2), "{args:?}: {stderr}");
            assert!(
                stderr.contains("unknown option '--cuda-kernels'"),
                "{stderr}"
            );
            assert!(output.stdout.is_empty());
        }
    }
}

#[test]
fn public_help_leaves_execution_tuning_to_the_runtime() {
    for args in [
        &["--help"][..],
        &["dock", "--help"],
        &["screen", "-h"],
        &["help", "dock"],
        &["help", "screen"],
    ] {
        let output = run(args);
        assert!(output.status.success(), "{args:?}");
        let help = String::from_utf8(output.stdout).unwrap();
        for flag in [
            "--optimizer",
            "--cuda-mapping",
            "--resident-mc",
            "--ragged-mc",
            "--device-diversity",
            "--device-schedule",
            "--ensemble-workers",
            "--grid-cache-entries",
            "--max-inflight",
            "--prep-prefetch",
            "--output-worker",
            "--precondition",
        ] {
            assert!(!help.contains(flag), "{args:?} advertises {flag}");
        }
        let shows_dock = args == ["--help"] || args.contains(&"dock");
        let shows_screen = args == ["--help"] || args.contains(&"screen");
        assert_eq!(help.contains("ferrumdock dock --receptor"), shows_dock);
        assert_eq!(help.contains("ferrumdock screen --manifest"), shows_screen);
        assert!(help.contains("--scoring vina|vinardo"));
    }
    let minimize_help = run(&["minimize", "--help"]);
    assert!(minimize_help.status.success());
    let help = String::from_utf8(minimize_help.stdout).unwrap();
    assert!(help.contains("--optimizer opt00|opt01|opt02|opt03"));
    assert!(help.contains("--local-evals N"));
}

#[test]
fn resident_mc_compatibility_override_rejects_incompatible_options() {
    for (args, expected) in [
        (
            vec!["dock", "--backend", "cpu", "--resident-mc"],
            "--resident-mc requires --backend cuda",
        ),
        (
            vec![
                "dock",
                "--backend",
                "cuda",
                "--cuda-mapping",
                "thread",
                "--resident-mc",
            ],
            "--cuda-mapping thread is unsupported with --resident-mc",
        ),
        (
            vec![
                "dock",
                "--backend",
                "cuda",
                "--optimizer",
                "opt02",
                "--resident-mc",
            ],
            "--resident-mc supports only --optimizer opt00 or opt01",
        ),
        (
            vec![
                "dock",
                "--backend",
                "cuda",
                "--optimizer",
                "opt03",
                "--resident-mc",
            ],
            "--resident-mc supports only --optimizer opt00 or opt01",
        ),
    ] {
        let result = run(&args);
        assert_eq!(result.status.code(), Some(2));
        assert!(String::from_utf8_lossy(&result.stderr).contains(expected));
    }
}

#[test]
fn dock_multiseed_validation_and_conflicts() {
    let help = run(&["--help"]);
    let help_text = String::from_utf8_lossy(&help.stdout);
    assert!(help_text.contains("--seeds"));
    assert!(help_text.contains("--num-seeds"));

    let base = [
        "dock",
        "--receptor",
        "r",
        "--ligand",
        "l",
        "--out-dir",
        "o",
        "--center",
        "0,0,0",
        "--size",
        "10,10,10",
    ];
    for (extra, expected) in [
        (
            vec!["--seed", "42", "--seeds", "42,43"],
            "--seeds cannot be combined with --seed",
        ),
        (
            vec!["--seeds", "42,43", "--num-seeds", "2"],
            "--seeds cannot be combined with --num-seeds",
        ),
        (vec!["--seeds", "42,42"], "duplicate seed 42 in --seeds"),
        (
            vec!["--seeds", "42,abc"],
            "--seeds requires comma-separated unsigned integers",
        ),
        (
            vec!["--num-seeds", "0"],
            "--num-seeds must be greater than zero",
        ),
    ] {
        let mut args = base.to_vec();
        args.extend(extra);
        let result = run(&args);
        assert_eq!(
            result.status.code(),
            Some(2),
            "expected exit 2 for {args:?}: {}",
            String::from_utf8_lossy(&result.stderr)
        );
        assert!(String::from_utf8_lossy(&result.stderr).contains(expected));
    }
}

const AD4_CPU_SCOPE: &str = "No pose was searched or optimized and CUDA is not used. Direct AD4 is not available in dock/screen. dock --scoring ad4 runs experimental single-seed AD4 grid docking. AD4 screening is not available.";

#[test]
fn score_complex_ad4_direct_and_grid_on_3ptb() {
    let help = run(&["--help"]);
    assert!(help.status.success());
    assert!(String::from_utf8_lossy(&help.stdout).contains("[--scoring vina|vinardo|ad4]"));

    let receptor = fixture("pdb_complexes/3ptb/receptor.fdmol");
    let ligand = fixture("pdb_complexes/3ptb/ligand.fdmol");

    let direct_out = run(&[
        "score-complex",
        "--receptor",
        &receptor,
        "--ligand",
        &ligand,
        "--scoring",
        "ad4",
        "--mode",
        "direct",
    ]);
    assert!(
        direct_out.status.success(),
        "{}",
        String::from_utf8_lossy(&direct_out.stderr)
    );
    let direct_text = String::from_utf8(direct_out.stdout).unwrap();
    assert!(direct_text.contains("scoring = ad4\n"));
    assert!(direct_text.contains("evaluation_mode = direct\n"));
    assert!(direct_text.contains("receptor_ad4_sites = 2010\n"));
    assert!(direct_text.contains("ligand_ad4_sites = 12\n"));
    assert!(direct_text.contains("torsdof_used = 1\n"));
    assert!(direct_text.contains("intramolecular/unbound corrections"));
    assert!(direct_text.contains("AutoGrid smoothing"));
    assert!(direct_text.contains("AD4 is not available in dock/screen"));
    assert!(direct_text.lines().any(|line| line == AD4_CPU_SCOPE));

    let vdw = field(&direct_text, "vdw");
    let hbond = field(&direct_text, "hbond");
    let elec = field(&direct_text, "elec");
    let desolv = field(&direct_text, "desolv");
    let direct_inter = field(&direct_text, "intermolecular_ad4_kcal_mol");
    let direct_tors = field(&direct_text, "torsional_entropy_kcal_mol");
    let direct_total = field(&direct_text, "ad4_inter_plus_tors_kcal_mol");
    for v in [
        vdw,
        hbond,
        elec,
        desolv,
        direct_inter,
        direct_tors,
        direct_total,
    ] {
        assert!(v.is_finite(), "non-finite AD4 direct value");
    }
    assert!(((vdw + hbond + elec + desolv) - direct_inter).abs() < 1e-9);
    assert!((direct_tors - 0.2983).abs() < 1e-12);
    assert!((direct_total - (direct_inter + direct_tors)).abs() < 1e-9);

    let run_grid = |spacing: &str| -> f64 {
        let out = run(&[
            "score-complex",
            "--receptor",
            &receptor,
            "--ligand",
            &ligand,
            "--scoring",
            "ad4",
            "--mode",
            "grid",
            "--spacing",
            spacing,
        ]);
        assert!(
            out.status.success(),
            "spacing={spacing}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let text = String::from_utf8(out.stdout).unwrap();
        assert!(text.contains("scoring = ad4\n"));
        assert!(text.contains("evaluation_mode = grid\n"));
        assert!(text.contains("receptor_ad4_sites = 2010\n"));
        assert!(text.contains("ligand_ad4_sites = 12\n"));
        assert!(text.contains("torsdof_used = 1\n"));
        assert!(text.contains("AD4 is not available in dock/screen"));
        assert!(text.lines().any(|line| line == AD4_CPU_SCOPE));
        let inter = field(&text, "intermolecular_ad4_kcal_mol");
        let tors = field(&text, "torsional_entropy_kcal_mol");
        let total = field(&text, "ad4_inter_plus_tors_kcal_mol");
        assert!(inter.is_finite() && tors.is_finite() && total.is_finite());
        assert!((tors - 0.2983).abs() < 1e-12);
        assert!((total - (inter + tors)).abs() < 1e-9);
        inter
    };

    let grid_0375 = run_grid("0.375");
    let grid_025 = run_grid("0.25");
    let err_0375 = (grid_0375 - direct_inter).abs();
    let err_025 = (grid_025 - direct_inter).abs();
    assert!(
        err_0375 < 1.5,
        "0.375 A AD4 grid error too large: {grid_0375} vs {direct_inter}"
    );
    assert!(
        err_025 < 0.25,
        "0.25 A AD4 grid error too large: {grid_025} vs {direct_inter}"
    );
    assert!(
        err_025 < err_0375,
        "finer AD4 grid should be closer to direct: err_025={err_025}, err_0375={err_0375}"
    );
}

#[test]
fn score_complex_ad4_rejects_unknown_type_and_unsupported_ad4_search_modes() {
    let dir = scratch("ad4-unknown-type");
    let manifest_path = dir.join("si_ligand.fdmol");
    let pdbqt_path = dir.join("one_torsion_ligand.pdbqt");
    let manifest: String = std::fs::read_to_string(fixture("one_torsion_ligand.fdmol"))
        .unwrap()
        .lines()
        .filter(|line| !line.starts_with("input_sha256 "))
        .flat_map(|line| [line, "\n"])
        .collect();
    // Replace the first atom's raw AD type with `Si`, which fd-chem parses as a
    // valid AdAtomType but fd-scoring's Ad4AtomType rejects explicitly.
    let mut replaced = false;
    let pdbqt: String = std::fs::read_to_string(fixture("one_torsion_ligand.pdbqt"))
        .unwrap()
        .lines()
        .map(|line| {
            if !replaced && line.starts_with("ATOM") && line.len() >= 78 {
                replaced = true;
                format!("{}Si\n", &line[..77])
            } else {
                format!("{line}\n")
            }
        })
        .collect();
    assert!(replaced);
    std::fs::write(&manifest_path, manifest).unwrap();
    std::fs::write(&pdbqt_path, pdbqt).unwrap();

    let receptor = fixture("mini_receptor.fdmol");
    let bad_type = run(&[
        "score-complex",
        "--receptor",
        &receptor,
        "--ligand",
        manifest_path.to_str().unwrap(),
        "--scoring",
        "ad4",
    ]);
    assert_eq!(bad_type.status.code(), Some(2));
    assert!(bad_type.stdout.is_empty());
    let stderr = String::from_utf8_lossy(&bad_type.stderr);
    assert!(
        stderr.contains("unsupported AD4 type"),
        "unexpected stderr: {stderr}"
    );

    // Swapped roles must still exit 2 under --scoring ad4.
    let ligand = fixture("one_torsion_ligand.fdmol");
    let swapped = run(&[
        "score-complex",
        "--receptor",
        &ligand,
        "--ligand",
        &receptor,
        "--scoring",
        "ad4",
    ]);
    assert_eq!(swapped.status.code(), Some(2));
    assert!(swapped.stdout.is_empty());

    // Coincident centers in direct mode propagate SingularGeometry (exit 1, no stdout).
    let overlap = run(&[
        "score-complex",
        "--receptor",
        &receptor,
        "--ligand",
        &ligand,
        "--scoring",
        "ad4",
        "--mode",
        "direct",
    ]);
    assert_eq!(overlap.status.code(), Some(1));
    assert!(overlap.stdout.is_empty());
    assert!(String::from_utf8_lossy(&overlap.stderr).contains("coincident atom centers"));

    // AD4 dock is single-seed grid MC only; multi-seed and screen reject with exit 2.
    let dock_ad4 = run(&[
        "dock",
        "--receptor",
        &receptor,
        "--ligand",
        &ligand,
        "--center",
        "0,0,0",
        "--size",
        "10,10,10",
        "--out-dir",
        dir.join("out").to_str().unwrap(),
        "--scoring",
        "ad4",
        "--seeds",
        "1,2",
    ]);
    assert_eq!(dock_ad4.status.code(), Some(2));
    assert!(dock_ad4.stdout.is_empty());

    let screen_ad4 = run(&[
        "screen",
        "--manifest",
        "missing.json",
        "--out-dir",
        dir.join("screen-out").to_str().unwrap(),
        "--scoring",
        "ad4",
    ]);
    assert_eq!(screen_ad4.status.code(), Some(2));
    assert!(screen_ad4.stdout.is_empty());

    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn search_strategy_and_rmsd_metric_help_and_invalid_options() {
    let help = run(&["--help"]);
    assert!(help.status.success());
    let help_text = String::from_utf8_lossy(&help.stdout);
    assert!(help_text.contains("--search-strategy mc|lga|csa"));
    assert!(help_text.contains("--rmsd-metric direct|symmetry"));

    for (args, expected) in [
        (
            vec!["dock", "--search-strategy", "bad"],
            "unsupported --search-strategy 'bad'",
        ),
        (
            vec!["dock", "--rmsd-metric", "bad"],
            "unsupported --rmsd-metric 'bad'",
        ),
        (
            vec![
                "dock",
                "--backend",
                "cuda",
                "--resident-mc",
                "--search-strategy",
                "lga",
            ],
            "--resident-mc supports only --search-strategy mc",
        ),
        (
            vec![
                "dock",
                "--backend",
                "cuda",
                "--resident-mc",
                "--search-strategy",
                "csa",
            ],
            "--resident-mc supports only --search-strategy mc",
        ),
        (
            vec!["screen", "--search-strategy", "bad"],
            "unsupported --search-strategy 'bad'",
        ),
        (
            vec!["screen", "--rmsd-metric", "bad"],
            "unsupported --rmsd-metric 'bad'",
        ),
        (
            vec![
                "screen",
                "--backend",
                "cuda",
                "--resident-mc",
                "--search-strategy",
                "lga",
            ],
            "--resident-mc supports only --search-strategy mc",
        ),
    ] {
        let result = run(&args);
        assert_eq!(result.status.code(), Some(2), "args={args:?}");
        assert!(
            String::from_utf8_lossy(&result.stderr).contains(expected),
            "stderr={}",
            String::from_utf8_lossy(&result.stderr)
        );
    }
}

#[test]
fn score_imported_autogrid_channels_from_a_prefix() {
    let dir = scratch("imported-autogrid");
    let prefix = dir.join("target");
    let ligand = fixture("two_torsion_ligand.fdmol");
    let args = [
        "score-complex",
        "--ad4-maps",
        prefix.to_str().unwrap(),
        "--ligand",
        &ligand,
    ];
    let header = "GRID_PARAMETER_FILE target.gpf\nGRID_DATA_FILE target.maps.fld\nMACROMOLECULE target.pdbqt\nSPACING 3\nNELEMENTS 4 4 4\nCENTER 0 0 0\n";
    let map = |kind: &str, value: i64, header: &str| {
        let bytes = format!("{header}{}", format!("{value}\n").repeat(125));
        std::fs::write(dir.join(format!("target.{kind}.map")), bytes).unwrap();
    };
    for (kind, value) in [("C", 1), ("OA", 2), ("HD", 3), ("e", 4), ("d", 5)] {
        map(kind, value, header);
    }
    let okay = run(&args);
    assert!(
        okay.status.success(),
        "{}",
        String::from_utf8_lossy(&okay.stderr)
    );
    let text = String::from_utf8(okay.stdout).unwrap();
    assert!(text.contains("evaluation_mode = imported-autogrid4"));
    for channel in ["C", "OA", "HD", "e", "d"] {
        let bytes = std::fs::read(dir.join(format!("target.{channel}.map"))).unwrap();
        assert!(text.contains(&format!(
            "map_sha256[{channel}] = {}",
            fd_chem::sha256_hex(&bytes)
        )));
    }
    // 3 carbons, one OA, one HD; signed charges sum to zero,
    // |q| sum is .78 elementary charge units.
    assert!(text.contains("intermolecular_ad4_kcal_mol = 11.900000000000"));
    let mut wrong_box = args.to_vec();
    wrong_box.extend(["--size", "20,20,20"]);
    assert!(!run(&wrong_box).status.success());
    map("d", 5, &header.replace("target.gpf", "other.gpf"));
    assert!(!run(&args).status.success());
    std::fs::remove_file(dir.join("target.HD.map")).unwrap();
    assert!(!run(&args).status.success());
    std::fs::remove_dir_all(dir).unwrap();
}

#[cfg(target_os = "linux")]
#[test]
fn canonical_wave_two_help_and_status() {
    let stdout = |args: &[&str]| {
        let output = run(args);
        assert!(output.status.success(), "{args:?}");
        String::from_utf8(output.stdout).unwrap()
    };

    let status = stdout(&["status"]);
    for line in [
        "Canonical fd-result-v1 dock (dock --parquet-dir NEW_DIR --result-schema v1): available for single-seed Vina/Vinardo dock and CPU multi-seed independent MC (--seeds or --num-seeds), with --refine-direct none|rescore. Multi-seed excludes --refine-top-k, --restraints-json and search preconditioning. Preview remains the default",
        "Canonical fd-result-v1 screen (screen --parquet-dir NEW_DIR --result-schema v1): available for unsharded CPU Vina/Vinardo independent MC (--search-strategy mc) with explicit --refine-direct rescore, without --refine-top-k. With --parquet-dir, --resume requires v1. Preview remains the default and needs a fresh run",
        "Canonical fd-result-v1 gaps: CUDA screen and CUDA multi-seed dock; LGA/CSA multi-seed dock and non-MC screen; sharded screen; screen --refine-direct none|minimize and --refine-top-k; minimize refinement; ensemble, score and minimize result adapters; multi-chunk datasets; SDF, PDBQT and screen export; default-schema cutover. Supported paths stay limited: dock with --refine-direct none has no final geometry check, and screen resume recovery is tested only at named journal checkpoints",
    ] {
        assert!(status.lines().any(|found| found == line), "{line}");
    }

    let help = |args: &[&str]| {
        stdout(args)
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
    };
    let usage = "[--parquet-dir NEW_DIR [--result-schema preview|v1]]";
    assert!(help(&["--help"]).contains(usage));
    for args in [&["screen", "--help"][..], &["help", "screen"]] {
        let text = help(args);
        for claim in [
            usage,
            "Parquet preview is available for fresh, unsharded runs.",
            "--result-schema requires --parquet-dir; preview is the default.",
            "On Linux, v1 writes canonical fd-result-v1 for unsharded CPU Vina or Vinardo independent MC (--search-strategy mc).",
            "It requires an explicit --refine-direct rescore and does not accept --refine-top-k.",
            "With --parquet-dir, --resume requires --result-schema v1; preview needs a fresh run.",
            "CUDA, shards, --refine-direct none or minimize and non-MC search are unsupported with v1.",
            "Canonical screen datasets cannot be exported.",
        ] {
            assert!(text.contains(claim), "{args:?}: {claim}");
        }
    }
    for args in [&["dock", "--help"][..], &["help", "dock"]] {
        let text = help(args);
        for claim in [
            "single seed, or CPU multi-seed with one task per seed and per-seed ranks); the default preview schema is unchanged.",
            "Multi-seed v1 requires --search-strategy mc and excludes --refine-top-k, --restraints-json and search preconditioning.",
        ] {
            assert!(text.contains(claim), "{args:?}: {claim}");
        }
    }
}
