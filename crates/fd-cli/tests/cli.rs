use std::process::{Command, Output};

#[path = "../../test-support/scratch.rs"]
mod scratch;
use scratch::Scratch;

mod support;
use support::{assert_success, run};

#[test]
fn default_demo_converges_and_identifies_its_scope() {
    let output = run(&["demo"]);
    assert_success(&output);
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
    let scratch = Scratch::new("ferrumdock-cli-test");
    let directory = &scratch.0;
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
    assert_eq!(std::fs::read_dir(directory).unwrap().count(), 0);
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

    let plan_cuda = |optimizer: &str| {
        run(&[
            "plan",
            "--backend",
            "cuda",
            "--optimizer",
            optimizer,
            "--seed",
            "0",
        ])
    };
    for opt in ["opt00", "opt01", "opt02", "opt03"] {
        let output = plan_cuda(opt);
        assert!(output.status.success(), "{opt}");
        let text = String::from_utf8(output.stdout).unwrap();
        assert!(text.contains("executable = false"));
        assert!(text.contains(&format!("optimizer = {opt}\n")));
        assert!(text.contains("seed = 0"));
    }

    for (alias, canonical) in [("bfgs", "opt00"), ("lbfgs", "opt01"), ("adadelta", "opt03")] {
        let output = plan_cuda(alias);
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
    let only_a = ["score-pair", "--distance", "3.4", "--xs-a", "N_D"];
    let xs = [&only_a[..], &["--xs-b", "O_A"]].concat();
    let typed = run(&xs);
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
        only_a.to_vec(),
        [&only_a[..], &["--xs-b", "OA"]].concat(),
        [&xs[..], &["--hbond"]].concat(),
        [&xs[..], &["--radius-a", "2.0"]].concat(),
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
    assert_success(&output);
    let text = String::from_utf8(output.stdout).unwrap();
    assert!(text.contains("atom_records = 4"));
    assert!(text.contains("raw_ad_type.Cl = 1"));
    assert!(text.contains("raw_ad_type.HD = 1"));
    assert!(text.contains("not a molecular importer"));

    let scratch = Scratch::new("ferrumdock-inspect-test");
    let directory = &scratch.0;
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
    assert_eq!(std::fs::read_dir(directory).unwrap().count(), 0);
}

fn status(args: &[&str]) -> String {
    let out = Command::new(env!("CARGO_BIN_EXE_ferrumdock"))
        .arg("status")
        .args(args)
        .env("CUDA_VISIBLE_DEVICES", "")
        .output()
        .unwrap();
    assert_success(&out);
    String::from_utf8(out.stdout).unwrap()
}

#[test]
fn status_json_is_single_line_deterministic_and_unprobed() {
    let first = status(&["--json"]);
    assert_eq!(first, status(&["--json"]));
    assert_eq!(first.lines().count(), 1);
    for needle in [
        "\"schema\":\"ferrumdock-capability-registry-v1\"",
        "\"cuda_hardware_probed\":false",
        "\"build_support\":",
        "\"live_evidence\":\"cpu-ci-reference\"",
        "\"release_status\":\"supported-preview\"",
        "\"operation\":\"research API\"",
    ] {
        assert!(first.contains(needle), "missing {needle}");
    }
    assert!(!first.contains("\"cuda_hardware_probed\":true"));
}

#[test]
fn status_separates_prepared_import_from_unimplemented_stages() {
    let text = status(&[]);
    assert_eq!(run(&["status", "--bogus"]).status.code(), Some(2));
    for line in [
        "Prepared-molecule import (.fdmol + PDBQT, declared chemistry only): available",
        "Contextual AD4 -> Vina XS typing from a declared graph: available",
        "SE(3)-torsion kinematics and LocalChart: available",
        "Molecular scoring / grids: available",
        "CPU grid MC + local molecular docking (opt00..opt03): available",
        "CUDA grid build and batched local solvers (--backend cuda): available (uses bundled Rust PTX and requires a CUDA driver and GPU)",
        "CUDA local kernel mapping: selected internally and recorded per run",
        "Vinardo scoring profile (--scoring vinardo): available",
        "Input: externally prepared fdmol-v1 + PDBQT. Ligand packing: prepared-library build --fdmol-list PATH --out DIR",
        "Receptor-cached streaming screening CLI (screen): available",
        "CUDA hardware probed by status: false",
        "Open gaps: sustained/dynamic and four-GPU runtime qualification; upstream Vina spline tables; AD4 screening and multi-seed or resident AD4 docking; release qualification (FD-013), plus CUDA-resident cooperative policy and two-sidechain CLI",
        "CPU FP64 joint side-chain refinement (JointSidechainOracle new_groups): the dock --ensemble-joint-refine CLI is CPU only and refines the ligand with one or two qualified single-chi SER, CYS, THR or VAL side chains, and counts attempted optimizer and oracle evaluations on rejected rows",
        "Automatic pocket proposal (dock --pocket auto): opt-in CPU Vina for 1 to 8 bounded enclosed receptor cavities with explicit MC start allocation",
        "Experimental steric-cooperative-v1 search supports one prepared Vina pair, one seed and 16 opt00 walkers on CPU or one CUDA device. Hard-reference promotion shares the search budget. CUDA uses resident epochs on 64-bit Linux. Screen is unsupported",
        "Direct-sum pose refinement (dock/screen --refine-direct none|rescore|minimize [--refine-top-k N]): available",
        "Search strategies (--search-strategy mc|lga|csa) and symmetry RMSD (--rmsd-metric symmetry): available",
        "CPU dock/screen evaluators reuse validated systems and receptor grids (prepared evaluators): available",
        "AutoDock 4.2 pair scoring (score-pair --ad4): available (CPU pair reference only)",
        "Device list validation and multi-device shard runtime (screen --devices): available (one thread-owned CUDA session per ordinal; historical two-GPU static-shard validation recorded; hardware not probed)",
        "Screen scheduler: bounded prepared-input and output workers with nominal memory budgets",
        "Independent MC search budget (dock --search-evaluation-budget N): available for a single-pair, single-seed CPU Vina/Vinardo MC dock, or explicitly selected CUDA resident MC with Vina opt00, direct RMSD, random starts and no direct refinement (N below 4294967295). N is a positive search-only quota of at least --exhaustiveness. Direct refinement is counted separately. Not combined with --parquet-dir",
        "CUDA screen grouping: single-device host-controlled MC with the default local solver automatically packs an eligible mixed subset when the planned group count falls",
        "Unresolved historical check: CR-06 1hsg batch=16 aggregate mean-energy gate failed in a recorded run on RTX 4070 Ti SUPER at 3ff0aa7 and remains unresolved on that device",
        #[cfg(target_os = "linux")]
        "Canonical fd-result-v1 TSV export (export DATASET_DIR --out NEW.tsv [--top-k N]): available for one chunk of dock tasks with primary ranked results per task (N is positive and applies per task). Canonical datasets have no SDF, PDBQT or screen export",
        #[cfg(target_os = "linux")]
        "Canonical fd-result-v1 dock (dock --parquet-dir NEW_DIR --result-schema v1): available for single-seed Vina/Vinardo dock and CPU multi-seed independent MC (--seeds or --num-seeds), with --refine-direct none|rescore. Multi-seed excludes --refine-top-k, --restraints-json and search preconditioning. Preview remains the default",
        #[cfg(target_os = "linux")]
        "Canonical fd-result-v1 screen (screen --parquet-dir NEW_DIR --result-schema v1): available for unsharded CPU Vina/Vinardo independent MC (--search-strategy mc) with explicit --refine-direct rescore, without --refine-top-k. With --parquet-dir, --resume requires v1. Preview remains the default and needs a fresh run",
        #[cfg(target_os = "linux")]
        "Canonical fd-result-v1 gaps: CUDA screen and CUDA multi-seed dock; LGA/CSA multi-seed dock and non-MC screen; sharded screen; screen --refine-direct none|minimize and --refine-top-k; minimize refinement; ensemble, score and minimize result adapters; multi-chunk datasets; SDF, PDBQT and screen export; default-schema cutover. Supported paths stay limited: dock with --refine-direct none has no final geometry check, and screen resume recovery is tested only at named journal checkpoints",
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
    let scratch = Scratch::new("ferrumdock-prepared-test");
    let directory = &scratch.0;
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
    assert_eq!(std::fs::read_dir(directory).unwrap().count(), 0);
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
    assert_success(&output);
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
    let scratch = Scratch::new("ferrumdock-score-test");
    let directory = &scratch.0;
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
    assert_eq!(std::fs::read_dir(directory).unwrap().count(), 0);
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

fn help_text(args: &[&str]) -> String {
    let output = run(args);
    assert_success(&output);
    String::from_utf8(output.stdout).unwrap()
}

fn normalized(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

#[test]
fn public_help_scopes_commands_and_execution_options() {
    let text = help_text(&["--help"]);
    for needle in [
        "ferrumdock prepared-library build --fdmol-list PATH --out DIR",
        "ferrumdock screen --manifest PATH --out-dir DIR",
        "[--scoring vina|vinardo]",
        "ferrumdock score-pair --ad4 --ad4-a TYPE --ad4-b TYPE --distance ANGSTROM",
        "[--refine-direct none|rescore|minimize]",
        "[--refine-top-k N]",
        "[--device-ordinal N | --devices N[,N...]]",
        "[--host-budget-mib N] [--device-budget-mib N]",
        "default to 0.0 e; they affect electrostatics",
        "AD4 reports\n            intermolecular + torsional entropy only. Direct CUDA supports AD4.\n            Direct AD4 is not available in dock/screen.\n            dock --scoring ad4 runs experimental single-seed AD4 grid docking.\n            AD4 screening is not available.\n",
        "--seeds", "--num-seeds", "--search-strategy mc|lga|csa", "--rmsd-metric direct|symmetry",
    ] {
        assert!(text.contains(needle), "{needle}");
    }
    assert!(!text.contains("--cuda-kernels"));
    for command in [
        "prepare-ligand-native",
        "prepare-receptor-native",
        "prepare-complex-native",
        "inspect-input",
        "prepare-input",
        "conformers",
        "receptor-sidechains",
    ] {
        assert!(!text.contains(&format!("ferrumdock {command} ")));
        assert_eq!(run(&[command]).status.code(), Some(2), "{command}");
    }
    assert_eq!(run(&["score-complex", "--native"]).status.code(), Some(2));
    let output = run(&["rescore", "--run-dir", "missing"]);
    assert_eq!(output.status.code(), Some(2));
    assert!(!text.contains("ferrumdock rescore --"));
    let dock = help_text(&["dock", "--help"]);
    let screen = help_text(&["screen", "--help"]);
    assert_eq!(dock, help_text(&["help", "dock"]));
    assert_eq!(screen, help_text(&["help", "screen"]));
    assert_eq!(screen, help_text(&["screen", "-h"]));
    for (help, shows_dock, shows_screen) in [
        (&text, true, true),
        (&dock, true, false),
        (&screen, false, true),
    ] {
        for flag in [
            "--optimizer",
            "--cuda-mapping",
            "--resident-mc",
            "--ragged-mc",
            "--opt01-trial",
            "--ordered-pair-gradients",
            "--staged-opt00-workspace",
            "--device-diversity",
            "--device-schedule",
            "--ensemble-workers",
            "--grid-cache-entries",
            "--max-inflight",
            "--verify-overlap",
            "--prep-prefetch",
            "--output-worker",
            "--precondition",
        ] {
            assert!(!help.contains(flag), "unexpected public flag {flag}");
        }
        assert_eq!(help.contains("ferrumdock dock --receptor"), shows_dock);
        assert_eq!(help.contains("ferrumdock screen --manifest"), shows_screen);
        assert!(help.contains("--scoring vina|vinardo"));
    }
    let help = help_text(&["minimize", "--help"]);
    assert!(help.contains("--optimizer opt00|opt01|opt02|opt03"));
    assert!(help.contains("--local-evals N"));
    assert!(!help.contains("--search-evaluation-budget"));
    check_help_claims(&normalized(&text), &normalized(&dock), &normalized(&screen));
}

fn check_help_claims(help: &str, dock: &str, screen: &str) {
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
    let export = "Preview datasets export .sdf, .pdbqt or .tsv. Canonical fd-result-v1 datasets from dock --result-schema v1 export .tsv only. That path covers one chunk of dock tasks and writes the primary ranked results of each task. --top-k applies to each task separately. Canonical datasets have no SDF, PDBQT or screen export.";
    for text in [help, &normalized(&help_text(&["export", "--help"]))] {
        assert!(text.contains("--top-k N must be positive."));
        assert!(text.contains(export));
    }
    let usage = "[--search-evaluation-budget N] (search budget is for single-pair, single-seed CPU Vina or Vinardo MC, or explicitly selected CUDA resident MC with Vina. N is a positive search-only quota of at least --exhaustiveness)";
    assert!(help.contains(usage) && dock.contains(usage));
    for claim in [
        "It requires --search-strategy mc, one seed and either --backend cpu with Vina or Vinardo, or --backend cuda with explicitly selected resident MC, Vina, opt00, direct RMSD, --refine-direct none and random starts.",
        "on CUDA it must be below 4294967295.",
        "Direct refinement is counted separately and is outside N.",
        "Dock rejects the flag with several incompatible options.",
        "These include --parquet-dir, --pocket-set, ensemble inputs, other resident or CUDA population search, candidate tracing, --policy-preset legacy@1 or resident-wide@1, --restraints-json and --init-sampler halton.",
        "Experimental --policy-preset steric-cooperative-v1 requires an explicit --search-evaluation-budget N of at least 37.",
        "The cooperative preset selects resident CUDA execution automatically.",
        "Only the hard objective admits poses to the output.",
        "Search preconditioning is also incompatible. This list is not exhaustive.",
        "Screen does not accept the flag.",
    ] {
        assert!(dock.contains(claim), "{claim}");
    }
    let grouping = "Single-device host-controlled CUDA MC with the default local solver automatically packs an eligible mixed subset when that lowers the planned group count.";
    assert!(screen.contains(grouping));
    assert!(!screen.contains("--search-evaluation-budget"));
    #[cfg(target_os = "linux")]
    {
        let usage = "[--parquet-dir NEW_DIR [--result-schema preview|v1]]";
        assert!(help.contains(usage));
        for claim in [
            usage,
            "Parquet preview is available for fresh, unsharded runs.",
            "--result-schema requires --parquet-dir; preview is the default.",
            "On Linux, v1 writes canonical fd-result-v1 for unsharded CPU Vina or Vinardo independent MC (--search-strategy mc).",
            "It requires an explicit --refine-direct rescore and does not accept --refine-top-k.",
            "With --parquet-dir, --resume requires --result-schema v1; preview needs a fresh run.",
            "CUDA, shards, --refine-direct none or minimize and non-MC search are unsupported with v1.",
            "Canonical screen datasets cannot be exported.",
] {assert!(screen.contains(claim),"{claim}");}
        for claim in [
            "single seed, or CPU multi-seed with one task per seed and per-seed ranks); the default preview schema is unchanged.",
            "Multi-seed v1 requires --search-strategy mc and excludes --refine-top-k, --restraints-json and search preconditioning.",
] {assert!(dock.contains(claim),"{claim}");}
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

fn field_text<'a>(text: &'a str, name: &str) -> &'a str {
    text.lines()
        .find_map(|line| line.strip_prefix(&format!("{name} = ")))
        .unwrap_or_else(|| panic!("missing {name} in {text}"))
}

fn pair_field(text: &str, name: &str) -> f64 {
    field_text(text, name).parse().unwrap()
}

/// `score-pair --ad4` for one typed pair at one distance, then `options`.
fn ad4_pair<'a>(a: &'a str, b: &'a str, distance: &'a str, options: &[&'a str]) -> Vec<&'a str> {
    let pair = [
        "score-pair",
        "--ad4",
        "--ad4-a",
        a,
        "--ad4-b",
        b,
        "--distance",
        distance,
    ];
    [&pair[..], options].concat()
}

#[test]
fn score_pair_ad4_reports_terms_gradient_and_rejects_vina_options() {
    let charged = ["--charge-a", "0.2", "--charge-b", "-0.4"];
    let output = run(&ad4_pair("C", "OA", "3.6", &charged));
    assert_success(&output);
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
    let charged = ["--charge-a", "1e-9", "--charge-b", "-1e-9"];
    let tiny = run(&ad4_pair("C", "OA", "3.6", &charged));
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
    let far = String::from_utf8(run(&ad4_pair("C", "C", "9", &[])).stdout).unwrap();
    assert_eq!(pair_field(&far, "total"), 0.0);

    let carbons = |options: &[&'static str]| ad4_pair("C", "C", "3", options);
    for args in [
        carbons(&["--xs-a", "C_H"]),
        carbons(&["--hydrophobic"]),
        carbons(&["--hbond"]),
        carbons(&["--radius-a", "1.9"]),
        vec!["score-pair", "--ad4", "--ad4-a", "C", "--distance", "3"],
        ad4_pair("C", "Xx", "3", &[]),
        carbons(&["--charge-a", "nan"]),
        vec!["score-pair", "--ad4-a", "C", "--distance", "3"],
        ad4_pair("C", "C", "0", &[]),
    ] {
        let output = run(&args);
        assert_eq!(output.status.code(), Some(2), "{args:?}");
        assert!(output.stdout.is_empty(), "{args:?}");
    }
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

#[track_caller]
fn usage_error(args: &[&str], expected: &str) {
    let result = run(args);
    let stderr = String::from_utf8_lossy(&result.stderr);
    assert_eq!(result.status.code(), Some(2), "{args:?}: {stderr}");
    assert!(stderr.contains(expected), "{args:?}: {stderr}");
}

#[test]
fn search_options_reject_incompatible_requests() {
    for command in ["dock", "screen"] {
        for flag in ["--search-strategy", "--rmsd-metric"] {
            usage_error(
                &[command, flag, "bad"],
                &format!("unsupported {flag} 'bad'"),
            );
        }
        for strategy in ["lga", "csa"] {
            usage_error(
                &[
                    command,
                    "--backend",
                    "cuda",
                    "--resident-mc",
                    "--search-strategy",
                    strategy,
                ],
                "--resident-mc supports only --search-strategy mc",
            );
        }
    }
    usage_error(
        &["dock", "--backend", "cpu", "--resident-mc"],
        "--resident-mc requires --backend cuda",
    );
    for (flag, value, expected) in [
        (
            "--cuda-mapping",
            "thread",
            "--cuda-mapping thread is unsupported with --resident-mc",
        ),
        (
            "--optimizer",
            "opt02",
            "--resident-mc supports only --optimizer opt00 or opt01",
        ),
        (
            "--optimizer",
            "opt03",
            "--resident-mc supports only --optimizer opt00 or opt01",
        ),
    ] {
        usage_error(
            &["dock", "--backend", "cuda", flag, value, "--resident-mc"],
            expected,
        );
    }
}

#[test]
fn dock_multiseed_validation_and_conflicts() {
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
        usage_error(&args, expected);
    }
}

#[test]
fn cli_rejects_bad_presets_with_usage_exit_before_any_work() {
    let dock = |extra: &[&str]| {
        let base = [
            "dock",
            "--receptor",
            "/nonexistent/r.pdbqt",
            "--ligand",
            "/nonexistent/l.pdbqt",
            "--center",
            "0,0,0",
            "--size",
            "10,10,10",
            "--out-dir",
            "/nonexistent/out",
        ];
        run(&[base.as_slice(), extra].concat())
    };
    let coop = ["--policy-preset", fd_optim::STERIC_COOPERATIVE_V1];
    assert_eq!(dock(&coop).status.code(), Some(2));
    usage_error(
        &["screen", coop[0], coop[1]],
        "unsupported --preset 'steric-cooperative-v1'",
    );
    for invalid in [
        &["--backend", "cuda", "--scoring", "vinardo"][..],
        &["--backend", "cuda", "--resident-mc"],
        &["--backend", "cuda", "--cuda-mapping", "thread"],
        &["--backend", "cuda", "--optimizer", "opt01"],
        &["--scoring", "vinardo"],
        &["--scoring", "ad4"],
        &["--search-strategy", "lga"],
        &["--exhaustiveness", "15"],
        &["--optimizer", "opt01"],
        &["--mc-steps", "8"],
        &["--init-sampler", "halton"],
        &["--precondition", "diagonal"],
        &["--rmsd-metric", "symmetry"],
        &["--refine-direct", "rescore"],
        &["--seeds", "42,43"],
        &["--num-seeds", "2"],
        &["--parquet-dir", "/nonexistent"],
        &["--device-ordinal", "0"],
        &["--resident-mc"],
    ] {
        let args = [&coop[..], &["--search-evaluation-budget", "4096"], invalid].concat();
        let out = dock(&args);
        assert_eq!(out.status.code(), Some(2), "{args:?}: {out:?}");
    }
    let too_small = dock(&[&coop[..], &["--search-evaluation-budget", "36"]].concat());
    assert_eq!(too_small.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&too_small.stderr).contains("two exploration evaluations"));
    for (preset, flags, needle) in [
        ("nope@9", &[][..], "unsupported policy preset"),
        ("resident-wide@1", &[], "requires --backend cuda"),
        (
            "resident-wide@1",
            &["--backend", "cuda", "--search-strategy", "lga"],
            "requires --search-strategy mc",
        ),
        (
            "legacy@1",
            &["--backend", "cuda", "--resident-mc"],
            "conflicts with resident MC",
        ),
    ] {
        let extra = [&["--policy-preset", preset][..], flags].concat();
        let out = dock(&extra);
        assert_eq!(out.status.code(), Some(2), "{extra:?}");
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(err.contains(needle), "{extra:?}: {err}");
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

    let ad4 = |mode: &[&str]| {
        let prefix = [
            "score-complex",
            "--receptor",
            &receptor,
            "--ligand",
            &ligand,
            "--scoring",
            "ad4",
        ];
        run(&[&prefix[..], mode].concat())
    };
    let direct_out = ad4(&["--mode", "direct"]);
    assert_success(&direct_out);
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
        let out = ad4(&["--mode", "grid", "--spacing", spacing]);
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
    let scratch = Scratch::new("ferrumdock-wave2-ad4-unknown-type");
    let dir = &scratch.0;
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
    let bad_type = score(manifest_path.to_str().unwrap(), &["--scoring", "ad4"]);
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
    let overlap = score(&ligand, &["--scoring", "ad4", "--mode", "direct"]);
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
}

#[test]
fn inspect_prepared_and_score_complex_ad4_enforce_unassigned_charge_domain_guards() {
    let scratch = Scratch::new("ferrumdock-cli-charge-domain-guard");
    let dir = &scratch.0;
    let base_manifest: String = std::fs::read_to_string(fixture("mini_receptor.fdmol"))
        .unwrap()
        .lines()
        .filter(|line| !line.starts_with("input_sha256 "))
        .flat_map(|line| [line, "\n"])
        .collect();
    let base_pdbqt = std::fs::read_to_string(fixture("mini_receptor.pdbqt")).unwrap();
    let ligand = fixture("one_torsion_ligand.fdmol");

    for (case_name, domain, add_remark, add_option, append_bonded_metal) in [
        ("sf4_remark", "sf4-unassigned-v1", true, false, None),
        ("sf4_option", "sf4-unassigned-v1", false, true, None),
        ("sf4_both", "sf4-unassigned-v1", true, true, None),
        (
            "cofactor_bonded_co",
            "cofactor-unassigned-v1",
            true,
            true,
            Some(
                "HETATM  201 CO   B12 B 301      14.527   3.575  42.309  1.00 13.69    +0.000 Co\n",
            ),
        ),
        (
            "cofactor_bonded_ni",
            "cofactor-unassigned-v1",
            true,
            true,
            Some(
                "HETATM  201 NI   F43 A 602      14.527   3.575  42.309  1.00 10.00    +0.000 Ni\n",
            ),
        ),
        (
            "vina_se",
            "vina-se-v1",
            true,
            true,
            Some(
                "ATOM    201 SE   MSE A  10      14.527   3.575  42.309  1.00 10.00    -0.125 Se\n",
            ),
        ),
        (
            "experimental_mo",
            "experimental-mo-metd-v1",
            true,
            true,
            Some(
                "HETATM  201 MO   MOS A 901      14.527   3.575  42.309  1.00 10.00    +0.000 Mo\n",
            ),
        ),
    ] {
        let pdbqt_name = format!("{case_name}.pdbqt");
        let manifest_path = dir.join(format!("{case_name}.fdmol"));
        let pdbqt_path = dir.join(&pdbqt_name);
        let mut manifest = base_manifest.replace("mini_receptor.pdbqt", &pdbqt_name);
        if add_option {
            manifest = manifest.replace(
                "preparation_options ",
                &format!("preparation_options charge-domain={domain} "),
            );
        }
        let mut pdbqt = String::new();
        if add_remark {
            pdbqt.push_str(&format!("REMARK FerrumDock charge-domain {domain}\n"));
        }
        pdbqt.push_str(&base_pdbqt);
        if let Some(metal_line) = append_bonded_metal {
            pdbqt.push_str(metal_line);
            manifest.push_str("bond 201 122 single aromatic=false rotatable=false\n");
        }
        std::fs::write(&manifest_path, &manifest).unwrap();
        std::fs::write(&pdbqt_path, &pdbqt).unwrap();
        let rec_arg = manifest_path.to_str().unwrap();

        // inspect-prepared succeeds and explicitly reports the AD4 charge-domain rejection.
        let inspected = run(&["inspect-prepared", rec_arg]);
        assert_success(&inspected);
        let stdout = String::from_utf8(inspected.stdout).unwrap();
        assert!(
            stdout
                .lines()
                .any(|line| line.starts_with("AD4 charge domain rejected: ")
                    && line.contains(domain)),
            "{case_name}: missing AD4 charge-domain rejection line in:\n{stdout}"
        );

        // score-complex --scoring ad4 rejects both direct and grid modes.
        for mode in ["direct", "grid"] {
            let ad4 = run(&[
                "score-complex",
                "--receptor",
                rec_arg,
                "--ligand",
                &ligand,
                "--scoring",
                "ad4",
                "--mode",
                mode,
            ]);
            assert_eq!(ad4.status.code(), Some(2), "{case_name} ad4 {mode}");
            assert!(ad4.stdout.is_empty(), "{case_name} ad4 {mode}");
            let stderr = String::from_utf8_lossy(&ad4.stderr);
            assert!(
                stderr.contains(domain),
                "{case_name} ad4 {mode}: unexpected stderr: {stderr}"
            );
        }

        // Positive control: Vina grid scoring still accepts the Vina-only receptor.
        let vina = run(&[
            "score-complex",
            "--receptor",
            rec_arg,
            "--ligand",
            &ligand,
            "--scoring",
            "vina",
            "--mode",
            "grid",
        ]);
        assert_success(&vina);
    }
}

#[test]
fn score_imported_autogrid_channels_from_a_prefix() {
    let scratch = Scratch::new("ferrumdock-wave2-imported-autogrid");
    let dir = &scratch.0;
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
    assert_success(&okay);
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
}

#[test]
fn stderr_failure_preserves_dispatch_exit_status() {
    use std::process::{Command, Stdio};
    let args = ["dock", "--invalid-argument-routing-check"];
    let control = run(&args);
    assert_eq!(control.status.code(), Some(2));
    assert!(control.stdout.is_empty());
    let message = String::from_utf8_lossy(&control.stderr);
    assert!(
        message.starts_with("error: ") && message.ends_with('\n'),
        "{message}"
    );

    let full = std::fs::OpenOptions::new()
        .write(true)
        .open("/dev/full")
        .unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_ferrumdock"))
        .args(args)
        .stderr(Stdio::from(full))
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(2));
    assert!(output.stdout.is_empty());
}
