use fd_chem::sha256_hex;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

struct RunDir(PathBuf);
impl RunDir {
    fn new(label: &str) -> Self {
        let path = std::env::temp_dir().join(format!("fd-mp1-{label}-{}", std::process::id()));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
}
impl Drop for RunDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures")
}
fn run(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_ferrumdock"))
        .args(args)
        .output()
        .unwrap()
}
fn pocket(
    root: &Path,
    name: &str,
    rows: &str,
    receptor: &Path,
    ligand: &Path,
    extra: &[&str],
) -> (Output, PathBuf) {
    let input = root.join(format!("{name}.pockets"));
    fs::write(&input, format!("fd-pockets-v1\n{rows}\n")).unwrap();
    let out = root.join(name);
    let mut args = vec![
        "dock",
        "--pocket-set",
        input.to_str().unwrap(),
        "--receptor",
        receptor.to_str().unwrap(),
        "--ligand",
        ligand.to_str().unwrap(),
        "--out-dir",
        out.to_str().unwrap(),
        "--mc-steps",
        "2",
        "--local-evals",
        "8",
        "--spacing",
        "1",
    ];
    if !extra.contains(&"--exhaustiveness") {
        args.extend(["--exhaustiveness", "3"]);
    }
    args.extend(extra);
    let output = Command::new(env!("CARGO_BIN_EXE_ferrumdock"))
        .args(args)
        .env("SLURM_CPUS_PER_TASK", "1")
        .output()
        .unwrap();
    (output, out)
}
fn require_code(result: Output, code: i32) {
    assert_eq!(
        result.status.code(),
        Some(code),
        "stdout={} stderr={}",
        String::from_utf8_lossy(&result.stdout),
        String::from_utf8_lossy(&result.stderr)
    );
}
fn text(root: &Path, name: &str) -> String {
    fs::read_to_string(root.join(name)).unwrap()
}
fn one_atom(root: &Path) -> PathBuf {
    let fixtures = fixtures();
    let pdbqt = fs::read_to_string(fixtures.join("rigid_ligand.pdbqt")).unwrap();
    let carbon = pdbqt.lines().find(|s| s.starts_with("ATOM")).unwrap();
    let pdbqt = format!("ROOT\n{carbon}\nENDROOT\nTORSDOF 0\n");
    fs::write(root.join("single.pdbqt"), &pdbqt).unwrap();
    let source = fs::read_to_string(fixtures.join("rigid_ligand.fdmol")).unwrap();
    let (header, _) = source.split_once("atom 10").unwrap();
    let header = header
        .replace("rigid_ligand.pdbqt", "single.pdbqt")
        .replace(
            "f82c7e19f1aa3002e2dc4d0bae47849540f167ea3f5044c356e323cf2e2a6691",
            &sha256_hex(pdbqt.as_bytes()),
        );
    let out = root.join("single.fdmol");
    fs::write(&out, header).unwrap();
    out
}

#[test]
fn overlapping_synthetic_boxes_pool_by_direct_score_and_survive_reordering() {
    let root = RunDir::new("overlap");
    let lig = one_atom(&root.0);
    let rec = fixtures().join("mini_receptor.fdmol");
    let a = "pocket A 30,30,30 0.5,0.5,0.5";
    let b = "pocket b 30.1,30,30 0.5,0.5,0.5";
    let (r, first) = pocket(
        &root.0,
        "first",
        &format!("{b}\n{a}"),
        &rec,
        &lig,
        &["--cpu-threads", "2"],
    );
    require_code(r, 0);
    let (r, second) = pocket(&root.0, "second", &format!("{a}\n{b}"), &rec, &lig, &[]);
    require_code(r, 0);
    let manifest = text(&first, "manifest.json");
    for artifact in ["plan.json", "manifest.json"] {
        let explicit = text(&first, artifact);
        assert!(explicit.contains(r#""cpu_threads": 2,"#));
        assert!(explicit.contains(r#""cpu_threads_source": "explicit","#));
        let default = text(&second, artifact);
        assert!(default.contains(r#""cpu_threads": 1,"#));
        assert!(default.contains(r#""cpu_threads_source": "slurm-cpus-per-task","#));
    }
    assert!(manifest.contains(r#""contributing_pocket_ids":["A","b"]"#));
    assert!(manifest.contains(r#""common_score":0"#));
    let pdb = text(&first, "pose-000001.pdbqt");
    assert_eq!(pdb, text(&second, "pose-000001.pdbqt"));
    assert!(pdb.contains("POCKET_ID=A") && pdb.contains("CONTRIBUTING_POCKETS=A,b"));
    assert!(!first.join("pose-000002.pdbqt").exists());
    let ledger = text(&first, "work-ledger.jsonl");
    assert_eq!(ledger.matches(r#""event":"terminal""#).count(), 3);
    assert_eq!(ledger.matches(r#""event":"dispatch""#).count(), 3);
    assert!(text(&first, "plan.json").contains(r#""overlap_pairs":[["A","b"]]"#));
    let (r, _) = pocket(&root.0, "first", &format!("{a}\n{b}"), &rec, &lig, &[]);
    require_code(r, 2);
    assert_eq!(manifest, text(&first, "manifest.json"));
}

#[test]
fn pocket_start_allocation_preserves_effort_and_shared_start_identity() {
    let root = RunDir::new("start-allocation");
    let ligand = one_atom(&root.0);
    let receptor = fixtures().join("mini_receptor.fdmol");
    let a = "pocket A 30,30,30 1,1,1";
    let b = "pocket B 40,40,40 1,1,1";
    let c = "pocket C 50,50,50 1,1,1";
    let rows = format!("{c}\n{a}\n{b}");
    let reordered = format!("{b}\n{c}\n{a}");

    let run_allocation = |name, rows: &str, policy| {
        let mut extra = vec!["--exhaustiveness", "18", "--seed", "42"];
        if let Some(policy) = policy {
            extra.extend(["--pocket-start-allocation", policy]);
        }
        let (result, out) = pocket(&root.0, name, rows, &receptor, &ligand, &extra);
        require_code(result, 0);
        out
    };
    let default = run_allocation("default", &rows, None);
    let equal = run_allocation("equal", &rows, Some("equal"));
    let weighted = run_allocation("weighted", &rows, Some("primary-weighted:B"));
    let reordered = run_allocation("reordered", &reordered, Some("primary-weighted:B"));

    let allocation = |out: &Path, policy, primary_id, starts| {
        let plan = text(out, "plan.json");
        let manifest = text(out, "manifest.json");
        let expected_policy = format!(
            r#""start_allocation":{{"policy":"{policy}","primary_pocket_id":{primary_id}}}"#
        );
        for artifact in [&plan, &manifest] {
            assert!(artifact.contains(&expected_policy), "{artifact}");
        }
        for (id, starts) in ["A", "B", "C"].into_iter().zip(starts) {
            let prefix = format!(r#""pocket_id":"{id}","#);
            let (_, row) = plan.split_once(&prefix).unwrap();
            let row = row.split_once('}').unwrap().0;
            assert!(row.contains(&format!(r#""starts":{starts},"#)), "{row}");

            let (_, receipt) = manifest.split_once(&prefix).unwrap();
            let receipt = receipt.split(r#",{"pocket_id":"#).next().unwrap();
            assert!(
                receipt.contains(&format!(r#""work":{{"reserved_starts":{starts},"#)),
                "{receipt}"
            );
        }
        assert!(manifest.contains(
            r#""work":{"reserved_starts":18,"reserved_proposals":36,"reserved_joint_evaluations":1008,"reserved_direct_rank":18,"#
        ));
    };
    allocation(&default, "equal", "null", [6, 6, 6]);
    allocation(&equal, "equal", "null", [6, 6, 6]);
    allocation(&weighted, "primary-weighted", r#""B""#, [4, 11, 3]);
    allocation(&reordered, "primary-weighted", r#""B""#, [4, 11, 3]);

    assert_eq!(text(&default, "plan.json"), text(&equal, "plan.json"));
    let weighted_plan = text(&weighted, "plan.json");
    let reordered_plan = text(&reordered, "plan.json");
    let plan_field_after_pocket_set_digest = r#","receptor_manifest_sha256":"#;
    let (weighted_source_digest, weighted_science) = weighted_plan
        .split_once(plan_field_after_pocket_set_digest)
        .unwrap();
    let (reordered_source_digest, reordered_science) = reordered_plan
        .split_once(plan_field_after_pocket_set_digest)
        .unwrap();
    assert_ne!(weighted_source_digest, reordered_source_digest);
    assert_eq!(weighted_science, reordered_science);
    let equal_ledger = text(&equal, "work-ledger.jsonl");
    let weighted_ledger = text(&weighted, "work-ledger.jsonl");
    assert_eq!(text(&default, "work-ledger.jsonl"), equal_ledger);
    let reordered_ledger = text(&reordered, "work-ledger.jsonl");
    let (weighted_reservation, weighted_events) = weighted_ledger.split_once('\n').unwrap();
    let (reordered_reservation, reordered_events) = reordered_ledger.split_once('\n').unwrap();
    assert!(weighted_reservation.contains(r#""event":"reserved""#));
    assert!(reordered_reservation.contains(r#""event":"reserved""#));
    assert_eq!(weighted_events, reordered_events);
    let equal_terminals = equal_ledger
        .lines()
        .filter(|row| row.contains(r#""event":"terminal""#))
        .collect::<Vec<_>>();
    let weighted_terminals = weighted_ledger
        .lines()
        .filter(|row| row.contains(r#""event":"terminal""#))
        .collect::<Vec<_>>();
    assert_eq!(equal_terminals.len(), 18);
    assert_eq!(weighted_terminals.len(), 18);
    for (id, shared_starts) in [("A", 4), ("B", 6), ("C", 3)] {
        for ordinal in 0..shared_starts {
            let identity = format!(r#""pocket_id":"{id}","start_ordinal":{ordinal},"#);
            let equal_row = equal_terminals.iter().find(|row| row.contains(&identity));
            let weighted_row = weighted_terminals
                .iter()
                .find(|row| row.contains(&identity));
            assert_eq!(equal_row.unwrap(), weighted_row.unwrap(), "{identity}");
        }
    }
}

#[test]
fn invalid_pocket_start_allocation_fails_before_creating_output() {
    let root = RunDir::new("invalid-start-allocation");
    let ligand = one_atom(&root.0);
    let receptor = fixtures().join("mini_receptor.fdmol");
    let rows = "pocket A 30,30,30 1,1,1\npocket B 40,40,40 1,1,1";
    for (name, extra, diagnostic) in [
        (
            "missing-value",
            &["--pocket-start-allocation"][..],
            "missing value for '--pocket-start-allocation'",
        ),
        (
            "missing-primary",
            &["--pocket-start-allocation", "primary-weighted:"][..],
            "--pocket-start-allocation",
        ),
        (
            "malformed",
            &["--pocket-start-allocation", "primary-weighted:A:B"][..],
            "--pocket-start-allocation",
        ),
        (
            "unknown",
            &["--pocket-start-allocation", "primary-weighted:C"][..],
            "unknown primary pocket ID",
        ),
    ] {
        let (result, out) = pocket(&root.0, name, rows, &receptor, &ligand, extra);
        let stderr = String::from_utf8_lossy(&result.stderr);
        assert!(stderr.contains(diagnostic), "{stderr}");
        require_code(result, 2);
        assert!(!out.exists());
    }
}

#[test]
fn bounded_misses_impossible_boxes_and_grid_failures_settle_admitted_starts() {
    let root = RunDir::new("failures");
    let f = fixtures();
    let rec = f.join("mini_receptor.fdmol");
    let boxes = "pocket A 0,0,0 0.01,0.01,0.01\npocket B 1,0,0 0.01,0.01,0.01";
    let (r, out) = pocket(
        &root.0,
        "rigid",
        boxes,
        &rec,
        &f.join("rigid_ligand.fdmol"),
        &[],
    );
    require_code(r, 1);
    let ledger = text(&out, "work-ledger.jsonl");
    assert_eq!(ledger.matches(r#""status":"fit_impossible""#).count(), 3);
    assert!(!ledger.contains(r#""event":"dispatch""#));
    assert!(text(&out, "manifest.json").contains(r#""poses":[]"#));
    assert!(!out.join("pose-000001.pdbqt").exists());

    let (r, out) = pocket(
        &root.0,
        "flex",
        boxes,
        &rec,
        &f.join("one_torsion_ligand.fdmol"),
        &[],
    );
    require_code(r, 1);
    let ledger = text(&out, "work-ledger.jsonl");
    assert_eq!(ledger.matches(r#""event":"dispatch""#).count(), 3);
    assert_eq!(ledger.matches(r#""event":"terminal""#).count(), 3);
    assert!(ledger.contains(r#""status":"no_feasible_pose""#));
    assert!(!ledger.contains(r#""status":"fit_impossible""#));
    assert!(text(&out, "manifest.json").contains(r#""status":"no_feasible_pose""#));

    let ligand = one_atom(&root.0);
    let (r, out) = pocket(
        &root.0,
        "partial",
        "pocket A 0,0,0 99999,99999,99999\npocket B 30,30,30 1,1,1",
        &rec,
        &ligand,
        &[],
    );
    require_code(r, 1);
    let ledger = text(&out, "work-ledger.jsonl");
    assert_eq!(ledger.matches(r#""status":"grid_error""#).count(), 2);
    assert_eq!(ledger.matches(r#""event":"dispatch""#).count(), 1);
    assert!(out.join("pose-000001.pdbqt").exists());
    let manifest = text(&out, "manifest.json");
    assert!(manifest.contains(r#""status":"incomplete""#));
    assert!(manifest.contains(r#""reserved_joint_evaluations":168"#));
}

#[test]
fn unsupported_flags_fail_before_opening_inputs_and_3ptb_runs_with_a_decoy() {
    let help = run(&["dock", "--help"]);
    let usage = String::from_utf8_lossy(&help.stdout);
    let pocket_usage = usage.split("--pocket-set").nth(1).unwrap();
    let pocket_usage = pocket_usage.split("ferrumdock dock").next().unwrap();
    assert!(pocket_usage.contains("[--cpu-threads N]"));
    assert!(!pocket_usage.split_ascii_whitespace().any(|s| s == "--cpu"));
    require_code(help, 0);

    let legacy_cpu = run(&["dock", "--pocket-set", "unreadable", "--cpu", "1"]);
    assert!(String::from_utf8_lossy(&legacy_cpu.stderr)
        .contains("unknown option '--cpu'; use --help\nHint: use --cpu-threads instead."));
    require_code(legacy_cpu, 2);

    for flag in [
        ["--backend", "cuda"],
        ["--center", "1,1,1"],
        ["--box-json", "x"],
        ["--seeds", "1"],
        ["--receptor-ensemble", "r"],
        ["--parquet-dir", "p"],
        ["--refine-direct", "rescore"],
    ] {
        let output = run(&[
            "dock",
            "--pocket-set",
            "unreadable",
            "--mc-steps",
            "1",
            "--local-evals",
            "8",
            "--exhaustiveness",
            "2",
            flag[0],
            flag[1],
        ]);
        assert!(String::from_utf8_lossy(&output.stderr).contains(flag[0]));
        require_code(output, 2);
    }
    let root = RunDir::new("3ptb");
    let f = fixtures().join("pdb_complexes/3ptb");
    let (r, out) = pocket(
        &root.0,
        "real",
        "pocket active -1.8555,14.366,16.748 20,20,20\npocket decoy 85,85,85 20,20,20",
        &f.join("receptor.fdmol"),
        &f.join("ligand.fdmol"),
        &[],
    );
    require_code(r, 0);
    let plan = text(&out, "plan.json");
    assert!(plan.contains(r#""reserved_joint_evaluations":112,"reserved_direct_rank":2"#));
    assert!(plan.contains(r#""reserved_joint_evaluations":56,"reserved_direct_rank":1"#));
    let ledger = text(&out, "work-ledger.jsonl");
    assert_eq!(ledger.matches(r#""event":"terminal""#).count(), 3);
    let manifest = text(&out, "manifest.json");
    assert!(manifest.contains(r#""status":"success""#));
    assert!(manifest.contains(r#""grids_built":1"#));
}

#[test]
fn source_limits_and_retained_atom_tail_bytes_apply_before_dispatch() {
    let root = RunDir::new("bounded-input");
    let ligand = one_atom(&root.0);
    let receptor = fixtures().join("mini_receptor.fdmol");
    let boxes = "pocket A 30,30,30 1,1,1\npocket B 50,50,50 1,1,1";
    let (r, original) = pocket(&root.0, "base", boxes, &receptor, &ligand, &[]);
    require_code(r, 0);
    let pdbqt = root.0.join("single.pdbqt");
    let source = fs::read_to_string(&pdbqt).unwrap();
    let original_manifest = fs::read_to_string(&ligand).unwrap();
    let tail = " ".repeat(3000);
    let padded = source.replace("\nENDROOT", &format!("{tail}\nENDROOT"));
    fs::write(&pdbqt, &padded).unwrap();
    fs::write(
        &ligand,
        original_manifest.replace(
            &sha256_hex(source.as_bytes()),
            &sha256_hex(padded.as_bytes()),
        ),
    )
    .unwrap();
    let (r, padded_run) = pocket(&root.0, "tail", boxes, &receptor, &ligand, &[]);
    require_code(r, 0);
    let estimate = |dir: &Path| -> usize {
        text(dir, "plan.json")
            .split_once("\"estimated_output_bytes\":")
            .unwrap()
            .1
            .split(',')
            .next()
            .unwrap()
            .parse()
            .unwrap()
    };
    assert_eq!(estimate(&padded_run) - estimate(&original), 3 * tail.len());
    assert!(text(&padded_run, "pose-000001.pdbqt").contains(&tail));
    let original_search = fs::read_to_string(&pdbqt).unwrap();
    fs::write(&pdbqt, original_search.replace(&tail, &" ".repeat(4096))).unwrap();
    let (r, out) = pocket(&root.0, "line-limit", boxes, &receptor, &ligand, &[]);
    assert!(String::from_utf8_lossy(&r.stderr).contains("4096"));
    require_code(r, 2);
    assert!(!out.exists());

    fs::write(
        &pdbqt,
        "ATOM\n".repeat(fd_chem::ensemble::MAX_LIGAND_ATOMS_PER_MEMBER + 1),
    )
    .unwrap();
    let (r, out) = pocket(&root.0, "atom-limit", boxes, &receptor, &ligand, &[]);
    assert!(String::from_utf8_lossy(&r.stderr).contains("atom or active branch count"));
    require_code(r, 2);
    assert!(!out.exists());

    fs::File::create(&pdbqt)
        .unwrap()
        .set_len(fd_chem::ensemble::MAX_MEMBER_PDBQT_BYTES as u64 + 1)
        .unwrap();
    let (r, out) = pocket(&root.0, "bytes-limit", boxes, &receptor, &ligand, &[]);
    assert!(String::from_utf8_lossy(&r.stderr).contains("per-file limit"));
    require_code(r, 2);
    assert!(!out.exists());
}

#[test]
fn single_box_scientific_artifacts_match_pinned_pre_pocket_binary() {
    let root = RunDir::new("legacy");
    let f = fixtures().join("pdb_complexes/3ptb");
    let out = root.0.join("single");
    require_code(
        run(&[
            "dock",
            "--receptor",
            f.join("receptor.fdmol").to_str().unwrap(),
            "--ligand",
            f.join("ligand.fdmol").to_str().unwrap(),
            "--box-json",
            f.join("box.json").to_str().unwrap(),
            "--out-dir",
            out.to_str().unwrap(),
            "--seed",
            "42",
            "--cpu-threads",
            "1",
            "--exhaustiveness",
            "2",
            "--mc-steps",
            "3",
            "--local-evals",
            "32",
            "--num-modes",
            "3",
            "--spacing",
            "0.75",
        ]),
        0,
    );
    // b2c0965, pinned Rust 1.85.1, x86_64 Linux. Wall-clock manifest fields vary.
    for (name, digest) in [
        (
            "poses.pdbqt",
            "f215988d8fce4a9e5e223caf1be3ad1a4bb76b67fb20cac2b3a0e5cf3498017d",
        ),
        (
            "poses.sdf",
            "46e5003f7af88d4e74b5179ef92a211f6cd810b0a33417589f0e666136128a73",
        ),
        (
            "scores.tsv",
            "7ac149e795a955cda3358dea46338aba540ddbf16b9594e96ce85cca681ed39f",
        ),
    ] {
        assert_eq!(
            sha256_hex(&fs::read(out.join(name)).unwrap()),
            digest,
            "{name}"
        );
    }
}

/// Hollow cubes of unbonded carbons (3 Å lattice, half-width 6 Å) centred at
/// `(x, 0, 0)`: each encloses one probe-accessible cavity.
fn cavity_receptor(root: &Path, centers: &[f64]) -> PathBuf {
    let mut pdbqt = String::from("REMARK  synthetic hollow receptor; not a protein\n");
    let mut serial = 0;
    for &cx in centers {
        for i in -2..=2i32 {
            for j in -2..=2i32 {
                for k in -2..=2i32 {
                    if [i, j, k].iter().any(|v| v.abs() == 2) {
                        serial += 1;
                        pdbqt.push_str(&format!(
                            "ATOM  {serial:>5}  C   ALA A{serial:>4}    {:>8.3}{:>8.3}{:>8.3}  1.00  0.00     0.000 C\n",
                            cx + 3.0 * f64::from(i),
                            3.0 * f64::from(j),
                            3.0 * f64::from(k),
                        ));
                    }
                }
            }
        }
    }
    fs::write(root.join("cavity.pdbqt"), &pdbqt).unwrap();
    let source = fs::read_to_string(fixtures().join("mini_receptor.fdmol")).unwrap();
    let header: String = source
        .lines()
        .take_while(|l| !l.starts_with("bond "))
        .filter(|l| !l.starts_with("# The "))
        .map(|l| {
            if l.starts_with("pdbqt ") {
                "pdbqt cavity.pdbqt".to_owned()
            } else if l.starts_with("input_sha256 ") {
                format!("input_sha256 {}", sha256_hex(pdbqt.as_bytes()))
            } else {
                l.to_owned()
            }
        })
        .collect::<Vec<_>>()
        .join("\n");
    let out = root.join("cavity.fdmol");
    fs::write(&out, format!("{header}\n")).unwrap();
    out
}

fn auto(
    root: &Path,
    name: &str,
    receptor: &Path,
    ligand: &Path,
    extra: &[&str],
) -> (Output, PathBuf) {
    let out = root.join(name);
    let mut args = vec![
        "dock",
        "--pocket",
        "auto",
        "--receptor",
        receptor.to_str().unwrap(),
        "--ligand",
        ligand.to_str().unwrap(),
        "--out-dir",
        out.to_str().unwrap(),
        "--mc-steps",
        "2",
        "--local-evals",
        "8",
        "--spacing",
        "1",
    ];
    if !extra.contains(&"--exhaustiveness") {
        args.extend(["--exhaustiveness", "3"]);
    }
    args.extend(extra);
    let output = Command::new(env!("CARGO_BIN_EXE_ferrumdock"))
        .args(args)
        .env("SLURM_CPUS_PER_TASK", "1")
        .output()
        .unwrap();
    (output, out)
}

#[test]
fn auto_pocket_routes_one_cavity_through_the_existing_budget() {
    let root = RunDir::new("auto-one");
    let lig = one_atom(&root.0);
    let rec = cavity_receptor(&root.0, &[0.0]);
    let (r, out) = auto(&root.0, "run", &rec, &lig, &[]);
    require_code(r, 0);
    let plan = text(&out, "plan.json");
    for expected in [
        r#""pocket_source":"auto""#,
        r#""detector":"fd-scoring-enclosed-voxel-cavity""#,
        r#""frame":"receptor-pdbqt-sha256:"#,
        r#""profile":"Vina""#,
        r#""grid_spacing_angstrom":1"#,
        r#""max_candidates":3"#,
        r#""truncated":0"#,
        r#""pocket_id":"cavity-000""#,
        r#""starts":3"#,
        r#""reserved_direct_rank":3"#,
    ] {
        assert!(plan.contains(expected), "{expected} missing from {plan}");
    }
    assert_eq!(plan.matches(r#""pocket_id":"cavity-000""#).count(), 2);
    let ledger = text(&out, "work-ledger.jsonl");
    assert_eq!(ledger.matches(r#""event":"terminal""#).count(), 3);
    assert!(text(&out, "manifest.json").contains(r#""schema":"fd-dock-pockets-v1""#));
}

#[test]
fn auto_pocket_caps_proposals_by_starts_and_keeps_total_budget() {
    let root = RunDir::new("auto-cap");
    let lig = one_atom(&root.0);
    let rec = cavity_receptor(&root.0, &[0.0, 30.0]);
    let (r, out) = auto(&root.0, "two", &rec, &lig, &["--exhaustiveness", "5"]);
    require_code(r, 0);
    let plan = text(&out, "plan.json");
    assert!(plan.contains(r#""truncated":0"#) && plan.contains(r#""starts":5,"mc_steps""#));
    assert!(plan.contains(r#""pocket_id":"cavity-001""#));
    let ledger = text(&out, "work-ledger.jsonl");
    assert_eq!(ledger.matches(r#""event":"terminal""#).count(), 5);

    let (r, out) = auto(&root.0, "one", &rec, &lig, &["--exhaustiveness", "1"]);
    assert!(String::from_utf8_lossy(&r.stderr).contains("kept 1 of 2 enclosed cavities"));
    require_code(r, 0);
    let plan = text(&out, "plan.json");
    assert!(plan.contains(r#""truncated":1"#) && plan.contains(r#""max_candidates":1"#));
    assert!(!plan.contains("cavity-001"));
    assert_eq!(
        text(&out, "work-ledger.jsonl")
            .matches(r#""event":"terminal""#)
            .count(),
        1
    );
}

#[test]
fn auto_pocket_without_cavity_or_with_conflicting_sources_reserves_nothing() {
    let root = RunDir::new("auto-none");
    let lig = one_atom(&root.0);
    let (r, out) = auto(
        &root.0,
        "none",
        &fixtures().join("mini_receptor.fdmol"),
        &lig,
        &[],
    );
    assert!(String::from_utf8_lossy(&r.stderr).contains("no enclosed receptor cavity"));
    require_code(r, 2);
    assert!(!out.exists());

    let rec = cavity_receptor(&root.0, &[0.0]);
    let set = root.0.join("auto");
    fs::write(&set, "fd-pockets-v1\npocket A 0,0,0 2,2,2\n").unwrap();
    let (r, out) = auto(
        &root.0,
        "both",
        &rec,
        &lig,
        &["--pocket-set", set.to_str().unwrap()],
    );
    assert!(String::from_utf8_lossy(&r.stderr).contains("mutually exclusive"));
    require_code(r, 2);
    assert!(!out.exists());
    let (r, out) = auto(
        &root.0,
        "bad",
        &rec,
        &lig,
        &["--pocket-start-allocation", "primary-weighted:zzz"],
    );
    assert!(String::from_utf8_lossy(&r.stderr).contains("unknown primary pocket ID"));
    require_code(r, 2);
    assert!(!out.exists());

    // A manual set file literally named `auto` keeps the 2–8 box contract.
    let out = root.0.join("manual");
    let r = run(&[
        "dock",
        "--pocket-set",
        set.to_str().unwrap(),
        "--receptor",
        rec.to_str().unwrap(),
        "--ligand",
        lig.to_str().unwrap(),
        "--out-dir",
        out.to_str().unwrap(),
        "--mc-steps",
        "2",
        "--local-evals",
        "8",
        "--exhaustiveness",
        "3",
    ]);
    assert!(String::from_utf8_lossy(&r.stderr).contains("expected 2–8 pockets"));
    require_code(r, 2);
    assert!(!out.exists());
}

#[test]
fn auto_pocket_rejects_invalid_requests_before_publication() {
    let root = RunDir::new("auto-reject");
    let lig = one_atom(&root.0);
    let rec = fixtures().join("mini_receptor.fdmol");

    let out = root.0.join("mode");
    let r = run(&[
        "dock",
        "--pocket",
        "manual",
        "--receptor",
        rec.to_str().unwrap(),
        "--ligand",
        lig.to_str().unwrap(),
        "--out-dir",
        out.to_str().unwrap(),
        "--mc-steps",
        "2",
        "--local-evals",
        "8",
        "--exhaustiveness",
        "3",
    ]);
    let stderr = String::from_utf8_lossy(&r.stderr).into_owned();
    assert!(stderr.contains("expected --pocket auto"), "{stderr}");
    require_code(r, 2);
    assert!(!out.exists());

    let (r, out) = auto(&root.0, "cuda", &rec, &lig, &["--backend", "cuda"]);
    let stderr = String::from_utf8_lossy(&r.stderr).into_owned();
    assert!(
        stderr.contains("multi-pocket dock requires --backend cpu"),
        "{stderr}"
    );
    require_code(r, 2);
    assert!(!out.exists());

    // Two distant shells span more than the default `max_voxels`; the detector
    // rejects the extent before allocating its grid.
    let wide = cavity_receptor(&root.0, &[-900.0, 9900.0]);
    let (r, out) = auto(&root.0, "grid", &wide, &lig, &[]);
    let stderr = String::from_utf8_lossy(&r.stderr).into_owned();
    assert!(
        stderr.contains("--pocket auto: voxel grid exceeds max_voxels or is unrepresentable"),
        "{stderr}"
    );
    require_code(r, 2);
    assert!(!out.exists());
}

#[test]
fn pocket_modes_reject_search_evaluation_budget_before_inputs() {
    let help = run(&["dock", "--help"]);
    let usage = String::from_utf8_lossy(&help.stdout).into_owned();
    assert!(
        usage.contains("(--pocket-set PATH | --pocket auto)"),
        "{usage}"
    );
    require_code(help, 0);

    let root = RunDir::new("pocket-budget");
    let missing = root.0.join("missing");
    let (rec, lig) = (missing.join("r.fdmol"), missing.join("l.fdmol"));
    let set = missing.join("sites.pockets");
    let kept = root.0.join("kept");
    fs::create_dir(&kept).unwrap();
    fs::write(kept.join("sentinel"), "keep").unwrap();
    let fresh = root.0.join("fresh");
    let single = "--search-evaluation-budget supports only single-pair Vina or Vinardo dock";
    let invoke = |source: &[&str], scoring: &[&str], budget: bool, out: &Path| {
        let mut args = vec!["dock"];
        args.extend(scoring);
        args.extend(source);
        args.extend([
            "--receptor",
            rec.to_str().unwrap(),
            "--ligand",
            lig.to_str().unwrap(),
            "--out-dir",
            out.to_str().unwrap(),
            "--mc-steps",
            "2",
            "--local-evals",
            "8",
            "--exhaustiveness",
            "3",
        ]);
        if budget {
            args.extend(["--search-evaluation-budget", "10"]);
        }
        let r = run(&args);
        let stderr = String::from_utf8_lossy(&r.stderr).into_owned();
        require_code(r, 2);
        stderr
    };
    let unchanged = || {
        assert!(!fresh.exists());
        let entries: Vec<_> = fs::read_dir(&kept).unwrap().collect();
        assert_eq!(entries.len(), 1);
        assert_eq!(text(&kept, "sentinel"), "keep");
    };

    let auto = ["--pocket", "auto"];
    let manual = ["--pocket-set", set.to_str().unwrap()];
    for source in [&auto, &manual] {
        for out in [&fresh, &kept] {
            let stderr = invoke(source, &[], true, out);
            assert!(stderr.contains(single), "{source:?}: {stderr}");
            unchanged();
        }
    }

    // Fixed-parameter scorers keep their own option handling and refuse
    // `--pocket auto` before opening the missing inputs.
    for scoring in ["ad4", "ferrum-s0"] {
        for budget in [false, true] {
            let stderr = invoke(&auto, &["--scoring", scoring], budget, &fresh);
            let expected = if budget { single } else { "'--pocket'" };
            assert!(stderr.contains(expected), "{scoring}: {stderr}");
            assert!(!stderr.contains("r.fdmol"), "{scoring}: {stderr}");
            unchanged();
        }
    }
}
