#![cfg(target_os = "linux")]
//! `dock --result-schema v1`: canonical `fd-result-v1` published by the
//! production writer and accepted by the independent `validate-results`.

use std::fs;
use std::os::unix::fs::DirBuilderExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use arrow_array::{Array, ArrayRef, ListArray, StringArray, StructArray, UInt64Array};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

struct Scratch(PathBuf);

impl Scratch {
    fn new(tag: &str) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        // A successful non-recursive create proves this invocation owns the path.
        for _ in 0..64 {
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos();
            let root = std::env::temp_dir().join(format!(
                "fd-ws28c-dock-{tag}-{}-{nanos}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            match fs::DirBuilder::new().mode(0o700).create(&root) {
                Ok(()) => return Self(root),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
                Err(e) => panic!("cannot create scratch directory: {e}"),
            }
        }
        panic!("no unused scratch directory name");
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn invoke(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_ferrumdock"))
        .args(args)
        .output()
        .unwrap()
}

fn fixture() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/pdb_complexes/3ptb")
}

fn dock(root: &Path, dataset: &Path, extra: &[&str]) -> Output {
    run_dock(root, dataset, "-1.8555,14.366,16.748", "20,20,20", extra)
}

fn dock_with_box(root: &Path, dataset: &Path, center: &str, size: &str) -> Output {
    run_dock(root, dataset, center, size, &["--result-schema", "v1"])
}

fn run_dock(root: &Path, dataset: &Path, center: &str, size: &str, extra: &[&str]) -> Output {
    let f = fixture();
    let (receptor, ligand) = (f.join("receptor.fdmol"), f.join("ligand.fdmol"));
    let out_dir = root.join("legacy");
    let mut args = vec![
        "dock",
        "--receptor",
        receptor.to_str().unwrap(),
        "--ligand",
        ligand.to_str().unwrap(),
        "--center",
        center,
        "--size",
        size,
        "--seed",
        "42",
        "--exhaustiveness",
        "2",
        "--mc-steps",
        "2",
        "--local-evals",
        "48",
        "--spacing",
        "1",
        "--cpu-threads",
        "1",
        "--num-modes",
        "2",
        "--out-dir",
        out_dir.to_str().unwrap(),
        "--parquet-dir",
        dataset.to_str().unwrap(),
    ];
    // Options the caller overrides replace the helper's defaults.
    for (flag, overridden_by) in [
        ("--seed", "--seeds"),
        ("--seed", "--seed"),
        ("--num-modes", "--num-modes"),
    ] {
        if extra.contains(&overridden_by) {
            let at = args.iter().position(|a| *a == flag).unwrap();
            args.drain(at..at + 2);
        }
    }
    args.extend_from_slice(extra);
    invoke(&args)
}

fn schema_of(dataset: &Path) -> String {
    fs::read_to_string(dataset.join("manifest.json")).unwrap()
}

fn evaluation_stages(dataset: &Path) -> Vec<Vec<String>> {
    let file = fs::File::open(dataset.join("chunks/000000/poses.parquet")).unwrap();
    let mut out = Vec::new();
    for batch in ParquetRecordBatchReaderBuilder::try_new(file)
        .unwrap()
        .build()
        .unwrap()
    {
        let batch = batch.unwrap();
        let list = batch
            .column_by_name("evaluations")
            .unwrap()
            .as_any()
            .downcast_ref::<ListArray>()
            .unwrap();
        for row in 0..list.len() {
            let items = list.value(row);
            let items = items.as_any().downcast_ref::<StructArray>().unwrap();
            let stages = items
                .column_by_name("stage")
                .unwrap()
                .as_any()
                .downcast_ref::<StringArray>()
                .unwrap();
            out.push(
                (0..stages.len())
                    .map(|i| stages.value(i).to_owned())
                    .collect(),
            );
        }
    }
    out
}

fn task_statuses(dataset: &Path) -> Vec<String> {
    let file = fs::File::open(dataset.join("chunks/000000/tasks.parquet")).unwrap();
    let mut out = Vec::new();
    for batch in ParquetRecordBatchReaderBuilder::try_new(file)
        .unwrap()
        .build()
        .unwrap()
    {
        let batch = batch.unwrap();
        let status = batch
            .column_by_name("status")
            .unwrap()
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        out.extend((0..status.len()).map(|i| status.value(i).to_owned()));
    }
    out
}

fn validated_poses(dataset: &Path) -> usize {
    let out = invoke(&["validate-results", dataset.to_str().unwrap()]);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout)
        .trim()
        .strip_prefix("validated_poses = ")
        .unwrap()
        .parse()
        .unwrap()
}

#[test]
fn canonical_cpu_dock_validates() {
    let s = Scratch::new("v1");
    let dataset = s.0.join("dataset");
    let out = dock(&s.0, &dataset, &["--result-schema", "v1"]);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(schema_of(&dataset).contains("\"schema\":\"fd-result-v1\""));
    assert!(validated_poses(&dataset) >= 1);
    let inspect = invoke(&["inspect-results", dataset.to_str().unwrap()]);
    assert!(String::from_utf8_lossy(&inspect.stdout).contains("schema = fd-result-v1"));
    assert!(evaluation_stages(&dataset).iter().all(|s| s == &["final"]));
    // No clobber.
    let again = dock(&s.0, &dataset, &["--result-schema", "v1", "--overwrite"]);
    assert!(!again.status.success());
}

#[test]
fn canonical_rescore_records_search_and_direct_stages() {
    let s = Scratch::new("rescore");
    let dataset = s.0.join("dataset");
    let out = dock(
        &s.0,
        &dataset,
        &["--result-schema", "v1", "--refine-direct", "rescore"],
    );
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(validated_poses(&dataset) >= 1);
    let stages = evaluation_stages(&dataset);
    assert!(!stages.is_empty());
    assert!(stages.iter().all(|s| s == &["search", "direct_rescored"]));
}

#[test]
fn canonical_no_valid_pose_publishes_a_terminal_task_without_poses() {
    let s = Scratch::new("empty");
    let dataset = s.0.join("dataset");
    let out = dock_with_box(&s.0, &dataset, "-1.8555,14.366,16.748", "1,1,1");
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("no_valid_pose"));
    assert_eq!(task_statuses(&dataset), ["no_valid_pose"]);
    assert_eq!(validated_poses(&dataset), 0);
}

#[test]
fn preview_stays_the_default_and_explicit_preview_matches() {
    for (tag, extra) in [
        ("default", &[][..]),
        ("preview", &["--result-schema", "preview"][..]),
    ] {
        let s = Scratch::new(tag);
        let dataset = s.0.join("dataset");
        let out = dock(&s.0, &dataset, extra);
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(schema_of(&dataset).contains("fd-single-dock-parquet-preview-1"));
    }
}

#[test]
fn invalid_or_unsupported_result_schema_fails_before_docking() {
    for (extra, message) in [
        (
            &["--result-schema", "bogus"][..],
            "unsupported --result-schema",
        ),
        (
            &["--result-schema", "v1", "--refine-direct", "minimize"][..],
            "not implemented",
        ),
    ] {
        let s = Scratch::new("bad");
        let dataset = s.0.join("dataset");
        let out = dock(&s.0, &dataset, extra);
        assert!(!out.status.success());
        assert!(String::from_utf8_lossy(&out.stderr).contains(message));
        assert!(!dataset.exists());
        assert!(!s.0.join("legacy").exists());
    }
    let out = invoke(&[
        "dock",
        "--result-schema",
        "v1",
        "--receptor",
        "r",
        "--ligand",
        "l",
        "--center",
        "0,0,0",
        "--size",
        "1,1,1",
        "--out-dir",
        "o",
    ]);
    assert!(String::from_utf8_lossy(&out.stderr).contains("requires --parquet-dir"));
}

fn string_column(dataset: &Path, table: &str, column: &str) -> Vec<String> {
    let file = fs::File::open(dataset.join(format!("chunks/000000/{table}.parquet"))).unwrap();
    let mut out = Vec::new();
    for batch in ParquetRecordBatchReaderBuilder::try_new(file)
        .unwrap()
        .build()
        .unwrap()
    {
        let batch = batch.unwrap();
        let values = batch
            .column_by_name(column)
            .unwrap()
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        out.extend((0..values.len()).map(|i| values.value(i).to_owned()));
    }
    out
}

/// A column of the first chunk with its nulls preserved.
fn column(dataset: &Path, table: &str, column: &str) -> ArrayRef {
    let file = fs::File::open(dataset.join(format!("chunks/000000/{table}.parquet"))).unwrap();
    let batches: Vec<_> = ParquetRecordBatchReaderBuilder::try_new(file)
        .unwrap()
        .build()
        .unwrap()
        .map(Result::unwrap)
        .collect();
    assert_eq!(batches.len(), 1, "{table}");
    batches[0].column_by_name(column).unwrap().clone()
}

fn u64_values(array: &ArrayRef) -> Vec<Option<u64>> {
    let values = array.as_any().downcast_ref::<UInt64Array>().unwrap();
    values.iter().collect()
}

fn unique(values: &[String]) -> bool {
    values
        .iter()
        .collect::<std::collections::BTreeSet<_>>()
        .len()
        == values.len()
}

#[test]
fn canonical_multiseed_publishes_one_terminal_task_per_seed_in_order() {
    let s = Scratch::new("multi");
    let dataset = s.0.join("dataset");
    let out = dock(
        &s.0,
        &dataset,
        &["--result-schema", "v1", "--seeds", "7,3,11"],
    );
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    // The legacy per-seed and pooled artifacts are unchanged and still written.
    assert!(s.0.join("legacy/multi_seed_manifest.json").is_file());
    assert!(s.0.join("legacy/seeds/seed_3/manifest.json").is_file());
    assert!(schema_of(&dataset).contains("\"schema\":\"fd-result-v1\""));
    assert!(schema_of(&dataset).contains("\"status\":\"completed\""));
    let tasks = string_column(&dataset, "tasks", "task_id");
    assert_eq!(tasks, ["task-0-seed-7", "task-1-seed-3", "task-2-seed-11"]);
    assert_eq!(task_statuses(&dataset), ["completed"; 3]);
    let digests = string_column(&dataset, "tasks", "request_digest");
    assert!(
        unique(&digests),
        "seed must be part of the request identity"
    );
    let pose_ids = string_column(&dataset, "poses", "pose_id");
    assert!(unique(&pose_ids));
    let pose_tasks = string_column(&dataset, "poses", "task_id");
    assert_eq!(validated_poses(&dataset), pose_ids.len());
    // Per-seed ranks: every task owns its own final scope, never a pooled one.
    for task in &tasks {
        assert!(pose_tasks.contains(task));
    }
    let scopes = string_column(&dataset, "poses", "rank_scope_id");
    assert!(scopes.iter().all(|s| s.ends_with("/final")));
    for (scope, task) in scopes.iter().zip(&pose_tasks) {
        assert_eq!(scope, &format!("{task}/final"));
    }
    let ranks = u64_values(&column(&dataset, "poses", "rank"));
    for task in &tasks {
        let own: Vec<_> = pose_tasks
            .iter()
            .zip(&ranks)
            .filter(|(owner, _)| *owner == task)
            .map(|(_, rank)| *rank)
            .collect();
        let restarted: Vec<_> = (1..=own.len() as u64).map(Some).collect();
        assert_eq!(own, restarted, "{task}");
    }
    // One shared receptor and ligand row/conformer, not one per seed.
    assert_eq!(string_column(&dataset, "molecules", "molecule_id").len(), 2);
    assert_eq!(
        string_column(&dataset, "conformers", "conformer_id").len(),
        2
    );
}

#[test]
fn canonical_multiseed_rescore_validates() {
    let s = Scratch::new("multi-rescore");
    let dataset = s.0.join("dataset");
    let out = dock(
        &s.0,
        &dataset,
        &[
            "--result-schema",
            "v1",
            "--num-seeds",
            "2",
            "--refine-direct",
            "rescore",
        ],
    );
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(validated_poses(&dataset) >= 2);
    assert!(evaluation_stages(&dataset)
        .iter()
        .all(|s| s == &["search", "direct_rescored"]));
}

#[test]
fn canonical_multiseed_without_a_pose_publishes_terminal_tasks_once() {
    let s = Scratch::new("multi-empty");
    let dataset = s.0.join("dataset");
    let out = run_dock(
        &s.0,
        &dataset,
        "-1.8555,14.366,16.748",
        "1,1,1",
        &["--result-schema", "v1", "--num-seeds", "2"],
    );
    assert!(!out.status.success());
    assert_eq!(task_statuses(&dataset), ["no_valid_pose"; 2]);
    assert_eq!(
        string_column(&dataset, "tasks", "task_id"),
        ["task-0-seed-42", "task-1-seed-43"]
    );
    assert_eq!(validated_poses(&dataset), 0);
    assert!(schema_of(&dataset).contains("\"status\":\"completed\""));
}

#[test]
fn canonical_multiseed_unsupported_or_oversized_requests_fail_before_work() {
    for (extra, message) in [
        (
            &["--result-schema", "preview", "--num-seeds", "2"][..],
            "--parquet-dir currently requires a single seed",
        ),
        (
            &["--num-seeds", "2"][..],
            "--parquet-dir currently requires a single seed",
        ),
        (
            &[
                "--result-schema",
                "v1",
                "--num-seeds",
                "2",
                "--backend",
                "cuda",
            ][..],
            "supports only --backend cpu",
        ),
        (
            &[
                "--result-schema",
                "v1",
                "--num-seeds",
                "2",
                "--refine-direct",
                "minimize",
            ][..],
            "not implemented",
        ),
        (
            &["--result-schema", "v1", "--num-seeds", "4097"][..],
            "at most 4096 seeds",
        ),
        (
            &[
                "--result-schema",
                "v1",
                "--num-seeds",
                "18446744073709551615",
            ][..],
            "at most 4096 seeds",
        ),
        (
            &[
                "--result-schema",
                "v1",
                "--num-seeds",
                "2",
                "--search-strategy",
                "lga",
            ][..],
            "independent MC search",
        ),
        (
            &[
                "--result-schema",
                "v1",
                "--num-seeds",
                "2",
                "--search-strategy",
                "csa",
            ][..],
            "independent MC search",
        ),
        (
            &[
                "--result-schema",
                "v1",
                "--num-seeds",
                "2",
                "--refine-direct",
                "rescore",
                "--refine-top-k",
                "1",
            ][..],
            "independent MC search",
        ),
        (
            &[
                "--result-schema",
                "v1",
                "--num-seeds",
                "2",
                "--num-modes",
                "20000",
            ][..],
            "capacity exceeded",
        ),
        (
            &[
                "--result-schema",
                "v1",
                "--num-seeds",
                "2",
                "--num-modes",
                "18446744073709551615",
            ][..],
            "capacity exceeded",
        ),
    ] {
        let s = Scratch::new("multi-bad");
        let dataset = s.0.join("dataset");
        let out = dock(&s.0, &dataset, extra);
        assert!(!out.status.success(), "{extra:?}");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(stderr.contains(message), "{extra:?}: {stderr}");
        assert!(!dataset.exists());
        assert!(!s.0.join("legacy").exists());
    }
}

#[test]
fn canonical_multiseed_request_digest_matches_single_seed_for_same_seed() {
    let single = Scratch::new("digest-single");
    let single_ds = single.0.join("dataset");
    let out = dock(
        &single.0,
        &single_ds,
        &["--result-schema", "v1", "--seed", "11"],
    );
    assert!(out.status.success());
    let multi = Scratch::new("digest-multi");
    let multi_ds = multi.0.join("dataset");
    let out = dock(
        &multi.0,
        &multi_ds,
        &["--result-schema", "v1", "--seeds", "7,11"],
    );
    assert!(out.status.success());
    let single_digest = string_column(&single_ds, "tasks", "request_digest");
    let multi_digests = string_column(&multi_ds, "tasks", "request_digest");
    assert_eq!(multi_digests[1], single_digest[0]);
    assert_ne!(multi_digests[0], multi_digests[1]);
}

#[test]
fn canonical_explicit_seed_list_over_the_cap_is_rejected_before_work() {
    let list = (0..4097)
        .map(|n| n.to_string())
        .collect::<Vec<_>>()
        .join(",");
    let s = Scratch::new("multi-seed-list-cap");
    let dataset = s.0.join("dataset");
    let out = dock(&s.0, &dataset, &["--result-schema", "v1", "--seeds", &list]);
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("at most 4096 seeds"));
    assert!(!dataset.exists());
    assert!(!s.0.join("legacy").exists());
}

#[test]
fn canonical_multiseed_grid_build_failure_records_zero_work_tasks_in_seed_order() {
    let s = Scratch::new("multi-grid-fail");
    let dataset = s.0.join("dataset");
    let out = run_dock(
        &s.0,
        &dataset,
        "-1.8555,14.366,16.748",
        "4000,4000,4000",
        &["--result-schema", "v1", "--seeds", "9,3"],
    );
    assert!(!out.status.success());
    assert_eq!(task_statuses(&dataset), ["execution_failed"; 2]);
    assert_eq!(
        string_column(&dataset, "tasks", "task_id"),
        ["task-0-seed-9", "task-1-seed-3"]
    );
    assert_eq!(validated_poses(&dataset), 0);
    assert_eq!(
        u64_values(&column(&dataset, "tasks", "logical_ordinal")),
        [Some(0), Some(1)]
    );
    for name in ["work_evaluations", "retained_count"] {
        assert_eq!(
            u64_values(&column(&dataset, "tasks", name)),
            [Some(0); 2],
            "{name}"
        );
    }
    assert_eq!(
        column(&dataset, "tasks", "execution_identity_id").null_count(),
        2
    );
    assert_eq!(
        string_column(&dataset, "tasks", "error_code"),
        ["seed_execution_failed"; 2]
    );
    let attempts = column(&dataset, "tasks", "attempts");
    let attempts = attempts.as_any().downcast_ref::<ListArray>().unwrap();
    for task in 0..2 {
        let attempt = attempts.value(task);
        let attempt = attempt.as_any().downcast_ref::<StructArray>().unwrap();
        assert_eq!(attempt.len(), 1);
        let status = attempt.column_by_name("status").unwrap();
        let status = status.as_any().downcast_ref::<StringArray>().unwrap();
        assert_eq!(status.value(0), "failed");
        let spent = attempt.column_by_name("spent_evaluations").unwrap();
        assert_eq!(u64_values(spent), [Some(0)]);
        let identity = attempt.column_by_name("execution_identity_id").unwrap();
        assert_eq!(identity.null_count(), 1);
    }
    let published = schema_of(&dataset);
    for expected in [
        "\"status\":\"completed\"",
        "\"table\":\"tasks\",\"rows\":2,",
        "\"table\":\"poses\",\"rows\":0,",
    ] {
        assert!(published.contains(expected), "{expected}: {published}");
    }
    let legacy = fs::read_to_string(s.0.join("legacy/multi_seed_manifest.json")).unwrap();
    for expected in [
        "\"seeds_total\": 2,",
        "\"seeds_completed\": 0,",
        "\"seeds_failed\": 2,",
        "\"total_evaluations\": 0,",
    ] {
        assert!(legacy.contains(expected), "{expected}: {legacy}");
    }
    let row = |seed| {
        legacy
            .find(&format!(
                "{{\"seed\": {seed}, \"status\": \"failed\", \"best_reported_score\": null, \"modes_written\": 0, \"total_evaluations\": 0,"
            ))
            .unwrap_or_else(|| panic!("seed {seed}: {legacy}"))
    };
    assert!(row(9) < row(3));
}

/// Every file below `root` with its bytes, keyed by path.
fn tree_bytes(root: &Path) -> std::collections::BTreeMap<PathBuf, Vec<u8>> {
    let mut files = std::collections::BTreeMap::new();
    let mut pending = vec![root.to_path_buf()];
    while let Some(dir) = pending.pop() {
        for entry in fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                pending.push(path);
            } else {
                files.insert(path.clone(), fs::read(path).unwrap());
            }
        }
    }
    files
}

#[test]
fn canonical_multiseed_rejected_overwrite_keeps_previous_outputs() {
    let per_seed = ["manifest.json", "poses.pdbqt", "poses.sdf", "scores.tsv"];
    let parent = ["multi_seed_manifest.json", "multi_seed_summary.tsv"];
    // 2 x 16000 poses passes the pose cap, so only the ligand atom count overflows.
    for (size, modes, message) in [
        (
            "20,20,20",
            "16000",
            "canonical multi-seed capacity exceeded",
        ),
        ("0,0,0", "2", "invalid box"),
    ] {
        let s = Scratch::new("multi-keep");
        let dataset = s.0.join("dataset");
        let legacy = s.0.join("legacy");
        let mut targets: Vec<_> = parent
            .iter()
            .chain(&per_seed)
            .map(|name| legacy.join(name))
            .collect();
        for seed in ["7", "3"] {
            let dir = legacy.join(format!("seeds/seed_{seed}"));
            fs::create_dir_all(&dir).unwrap();
            targets.extend(per_seed.iter().map(|name| dir.join(name)));
        }
        for target in &targets {
            fs::write(target, format!("previous {}", target.display())).unwrap();
        }
        let before = tree_bytes(&legacy);
        assert_eq!(before.len(), 14);

        let out = run_dock(
            &s.0,
            &dataset,
            "-1.8555,14.366,16.748",
            size,
            &[
                "--result-schema",
                "v1",
                "--seeds",
                "7,3",
                "--num-modes",
                modes,
                "--overwrite",
            ],
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(2), "{stderr}");
        assert!(stderr.contains(message), "{stderr}");
        assert_eq!(tree_bytes(&legacy), before, "{message}");
        assert!(!dataset.exists());
    }
}

#[test]
fn canonical_multiseed_accepted_overwrite_removes_stale_artifacts() {
    let s = Scratch::new("multi-replace");
    let dataset = s.0.join("dataset");
    let legacy = s.0.join("legacy");
    let seed_dir = legacy.join("seeds/seed_7");
    fs::create_dir_all(&seed_dir).unwrap();
    let stale = [legacy.join("poses.sdf"), seed_dir.join("poses.sdf")];
    let unrelated = legacy.join("notes.txt");
    for target in stale.iter().chain([&unrelated]) {
        fs::write(target, "previous").unwrap();
    }
    let out = dock(
        &s.0,
        &dataset,
        &["--result-schema", "v1", "--seeds", "7,3", "--overwrite"],
    );
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    // The parent pose file is a stale name that multi-seed does not rewrite.
    assert!(!stale[0].exists());
    assert_ne!(fs::read(&stale[1]).unwrap(), b"previous");
    assert_eq!(fs::read(&unrelated).unwrap(), b"previous");
    assert_eq!(task_statuses(&dataset), ["completed"; 2]);
}

fn write_checksum_free_dock_member(
    dest_dir: &Path,
    fdmol_name: &str,
    pdbqt_name: &str,
    dx: f64,
) -> PathBuf {
    fs::create_dir_all(dest_dir).unwrap();
    let src = fixture();
    let raw_manifest = fs::read_to_string(src.join(fdmol_name)).unwrap();
    let mut manifest = String::with_capacity(raw_manifest.len());
    for line in raw_manifest.lines() {
        if !line.starts_with("input_sha256 ") {
            manifest.push_str(line);
            manifest.push('\n');
        }
    }
    assert!(!manifest.contains("input_sha256"));
    let fdmol = dest_dir.join(fdmol_name);
    fs::write(&fdmol, &manifest).unwrap();

    let raw_pdbqt = fs::read_to_string(src.join(pdbqt_name)).unwrap();
    let mut pdbqt = String::with_capacity(raw_pdbqt.len() + 64);
    for line in raw_pdbqt.lines() {
        if line.starts_with("ATOM  ") || line.starts_with("HETATM") {
            let x: f64 = line[30..38].trim().parse().unwrap();
            pdbqt.push_str(&line[..30]);
            pdbqt.push_str(&format!("{:8.3}", x + dx));
            pdbqt.push_str(&line[38..]);
        } else {
            pdbqt.push_str(line);
        }
        pdbqt.push('\n');
    }
    fs::write(dest_dir.join(pdbqt_name), &pdbqt).unwrap();
    fdmol
}

#[test]
fn canonical_dock_request_digest_distinguishes_checksum_free_coordinates_and_replays_across_paths()
{
    let s = Scratch::new("checksum-free-dock");
    let rec_a = write_checksum_free_dock_member(
        &s.0.join("rec-a"),
        "receptor.fdmol",
        "receptor.pdbqt",
        0.0,
    );
    let rec_b = write_checksum_free_dock_member(
        &s.0.join("rec-b"),
        "receptor.fdmol",
        "receptor.pdbqt",
        0.5,
    );
    let rec_a_moved = write_checksum_free_dock_member(
        &s.0.join("moved/rec-a"),
        "receptor.fdmol",
        "receptor.pdbqt",
        0.0,
    );
    let lig_a =
        write_checksum_free_dock_member(&s.0.join("lig-a"), "ligand.fdmol", "ligand.pdbqt", 0.0);
    let lig_b =
        write_checksum_free_dock_member(&s.0.join("lig-b"), "ligand.fdmol", "ligand.pdbqt", 0.75);
    let lig_a_moved = write_checksum_free_dock_member(
        &s.0.join("moved/lig-a"),
        "ligand.fdmol",
        "ligand.pdbqt",
        0.0,
    );
    assert_eq!(fs::read(&rec_a).unwrap(), fs::read(&rec_b).unwrap());
    assert_eq!(fs::read(&lig_a).unwrap(), fs::read(&lig_b).unwrap());

    let run_pair = |tag: &str, rec: &Path, lig: &Path, seed_args: &[&str]| -> PathBuf {
        let out_dir = s.0.join(format!("legacy-{tag}"));
        let dataset = s.0.join(format!("ds-{tag}"));
        let mut args = vec![
            "dock",
            "--receptor",
            rec.to_str().unwrap(),
            "--ligand",
            lig.to_str().unwrap(),
            "--center",
            "-1.8555,14.366,16.748",
            "--size",
            "20,20,20",
            "--exhaustiveness",
            "1",
            "--mc-steps",
            "1",
            "--local-evals",
            "16",
            "--spacing",
            "1",
            "--cpu-threads",
            "1",
            "--num-modes",
            "1",
            "--out-dir",
            out_dir.to_str().unwrap(),
            "--parquet-dir",
            dataset.to_str().unwrap(),
            "--result-schema",
            "v1",
        ];
        args.extend_from_slice(seed_args);
        let out = invoke(&args);
        assert!(
            out.status.success(),
            "{tag}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(validated_poses(&dataset) >= 1);
        dataset
    };

    let ds_base = run_pair("base", &rec_a, &lig_a, &["--seed", "11"]);
    let ds_lig_b = run_pair("lig-b", &rec_a, &lig_b, &["--seed", "11"]);
    let ds_rec_b = run_pair("rec-b", &rec_b, &lig_a, &["--seed", "11"]);
    let ds_moved = run_pair("moved", &rec_a_moved, &lig_a_moved, &["--seed", "11"]);
    let ds_multi_lig_b = run_pair("multi-lig-b", &rec_a, &lig_b, &["--seeds", "7,11"]);

    let d_base = &string_column(&ds_base, "tasks", "request_digest")[0];
    let d_lig_b = &string_column(&ds_lig_b, "tasks", "request_digest")[0];
    let d_rec_b = &string_column(&ds_rec_b, "tasks", "request_digest")[0];
    let d_moved = &string_column(&ds_moved, "tasks", "request_digest")[0];
    let d_multi_lig_b = string_column(&ds_multi_lig_b, "tasks", "request_digest");

    assert_ne!(d_base, d_lig_b);
    assert_ne!(d_base, d_rec_b);
    assert_ne!(d_lig_b, d_rec_b);
    assert_eq!(d_base, d_moved);
    assert_eq!(&d_multi_lig_b[1], d_lig_b);
    assert_ne!(&d_multi_lig_b[1], d_base);
}
