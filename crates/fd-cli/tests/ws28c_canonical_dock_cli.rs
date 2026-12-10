#![cfg(target_os = "linux")]
//! `dock --result-schema v1`: canonical `fd-result-v1` published by the
//! production writer and accepted by the independent `validate-results`.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use arrow_array::{Array, ListArray, StringArray, StructArray};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

struct Scratch(PathBuf);

impl Scratch {
    fn new(tag: &str) -> Self {
        let root = std::env::temp_dir().join(format!("fd-ws28c-dock-{tag}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        Self(root)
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
