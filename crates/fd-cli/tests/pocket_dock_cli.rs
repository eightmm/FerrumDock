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
        "--exhaustiveness",
        "3",
        "--mc-steps",
        "2",
        "--local-evals",
        "8",
        "--spacing",
        "1",
    ];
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
