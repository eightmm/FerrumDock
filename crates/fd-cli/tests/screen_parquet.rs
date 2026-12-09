#![cfg(target_os = "linux")]

use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

use arrow_array::{Array, BooleanArray, RecordBatch, StringArray, UInt64Array};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

struct Scratch(PathBuf);

impl Scratch {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "fd-screen-parquet-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed),
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}

fn fixture(complex: &str, file: &str) -> String {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/pdb_complexes")
        .join(complex)
        .join(file)
        .to_str()
        .unwrap()
        .to_owned()
}

fn task(id: &str, complex: &str, settings: &str) -> String {
    format!(
        r#"{{"task_id":"{id}","receptor":"{}","ligand":"{}"{settings}}}"#,
        fixture(complex, "receptor.fdmol"),
        fixture(complex, "ligand.fdmol"),
    )
}

fn task_with_box(id: &str, complex: &str) -> String {
    task(
        id,
        complex,
        &format!(r#","box_json":"{}""#, fixture(complex, "box.json")),
    )
}

fn write_manifest(root: &Path, tasks: &[String]) -> PathBuf {
    let path = root.join("tasks.json");
    fs::write(&path, format!("[{}]", tasks.join(","))).unwrap();
    path
}

fn invoke(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_ferrumdock"))
        .args(args)
        .output()
        .unwrap()
}

fn screen(manifest: &Path, native: &Path, preview: &Path, options: &[&str]) -> Output {
    let mut args = vec![
        "screen",
        "--manifest",
        manifest.to_str().unwrap(),
        "--out-dir",
        native.to_str().unwrap(),
        "--parquet-dir",
        preview.to_str().unwrap(),
        "--seed",
        "2",
        "--exhaustiveness",
        "3",
        "--mc-steps",
        "2",
        "--local-evals",
        "48",
        "--spacing",
        "1",
        "--cpu-threads",
        "1",
        "--num-modes",
        "3",
    ];
    args.extend_from_slice(options);
    invoke(&args)
}

fn expect_code(run: Output, code: i32) -> String {
    assert_eq!(
        run.status.code(),
        Some(code),
        "stdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );
    String::from_utf8(if code == 0 { run.stdout } else { run.stderr }).unwrap()
}

fn table(preview: &Path, name: &str) -> Vec<RecordBatch> {
    let file = preview
        .join("chunks/000000")
        .join(format!("{name}.parquet"));
    ParquetRecordBatchReaderBuilder::try_new(File::open(file).unwrap())
        .unwrap()
        .build()
        .unwrap()
        .map(|batch| batch.unwrap())
        .collect()
}

fn texts<'a>(batch: &'a RecordBatch, name: &str) -> &'a StringArray {
    batch
        .column_by_name(name)
        .unwrap()
        .as_any()
        .downcast_ref()
        .unwrap()
}

fn numbers<'a>(batch: &'a RecordBatch, name: &str) -> &'a UInt64Array {
    batch
        .column_by_name(name)
        .unwrap()
        .as_any()
        .downcast_ref()
        .unwrap()
}

#[test]
fn cpu_screen_round_trips_multiple_ligands_and_task_local_ranks() {
    let root = Scratch::new();
    let manifest = write_manifest(
        &root.0,
        &[
            task_with_box("zeta", "10gs"),
            task_with_box("second", "1stp"),
            task_with_box("repeat", "10gs"),
        ],
    );

    for (name, flags) in [
        ("vina", &[][..]),
        (
            "mixed",
            &[
                "--scoring",
                "vinardo",
                "--refine-direct",
                "rescore",
                "--refine-scoring",
                "ferrum-s0",
                "--output-worker",
            ][..],
        ),
    ] {
        let preview = root.0.join(name);
        let native = root.0.join(format!("native-{name}"));
        expect_code(screen(&manifest, &native, &preview, flags), 0);
        assert!(native.join("batch_manifest.json").is_file());
        for id in ["zeta", "second", "repeat"] {
            assert!(native.join("tasks").join(id).join("poses.sdf").is_file());
        }
        let path = preview.to_str().unwrap();
        let inspection = expect_code(invoke(&["inspect-results", path]), 0);
        let version = if name == "mixed" { 2 } else { 1 };
        assert!(inspection.contains(&format!("schema = fd-screen-parquet-preview-{version}")));
        assert!(inspection.contains("tasks = 3 rows"));
        assert!(inspection.contains("molecules = 4 rows"));
        assert!(inspection.contains("conformers = 4 rows"));
        assert_eq!(inspection.contains("scientific = "), name == "mixed");
        expect_code(invoke(&["validate-results", path]), 0);

        let tasks = table(&preview, "tasks");
        assert_eq!(tasks.len(), 1);
        assert_eq!(
            texts(&tasks[0], "task_id").iter().collect::<Vec<_>>(),
            [Some("zeta"), Some("second"), Some("repeat")]
        );
        assert_eq!(
            numbers(&tasks[0], "logical_ordinal").values().as_ref(),
            [0, 1, 2]
        );

        let mut models = Vec::new();
        for suffix in ["sdf", "pdbqt", "tsv"] {
            let file = root.0.join(format!("{name}.{suffix}"));
            expect_code(
                invoke(&[
                    "export",
                    path,
                    "--out",
                    file.to_str().unwrap(),
                    "--top-k",
                    "1",
                ]),
                0,
            );
            models.push(fs::read_to_string(file).unwrap());
        }
        let [sdf, pdbqt, tsv] = models.as_slice() else {
            unreachable!()
        };
        assert_eq!(sdf.lines().filter(|line| *line == "$$$$").count(), 3);
        assert_eq!(
            pdbqt
                .lines()
                .filter(|line| line.starts_with("MODEL "))
                .count(),
            3
        );
        let rows = tsv
            .lines()
            .skip(1)
            .map(|line| line.split('\t').collect::<Vec<_>>())
            .collect::<Vec<_>>();
        assert_eq!(rows.len(), 3);
        for (row, id) in rows.iter().zip(["zeta", "second", "repeat"]) {
            assert_eq!(row[1], id);
            let scope = format!("{id}/final");
            assert_eq!(row[2], scope);
            assert_eq!(row[3], "1");
            assert!(sdf.contains(row[0]) && sdf.contains(&scope));
            assert!(pdbqt.contains(&format!("POSE_ID={} RANK_SCOPE={scope}", row[0])));
        }
        assert_eq!(rows[0][4], rows[2][4]);
        assert_ne!(rows[0][0], rows[2][0]);
        if name == "mixed" {
            assert!(tsv.starts_with("pose_id\ttask_id\t"));
            assert!(tsv
                .lines()
                .next()
                .unwrap()
                .contains("search_scoring_profile"));
            assert!(rows.iter().all(|row| row[15] == "vinardo"));
        }
    }
}

#[test]
fn terminal_failures_and_no_pose_rows_survive_without_structures() {
    let root = Scratch::new();
    let tiny = task(
        "tiny",
        "3ptb",
        r#","box":{"center":[-1.8555,14.366,16.748],"size":[0.5,0.5,0.5]}"#,
    );
    let missing = format!(
        r#"{{"task_id":"missing","receptor":"missing.fdmol","ligand":"{}","box_json":"{}"}}"#,
        fixture("3ptb", "ligand.fdmol"),
        fixture("3ptb", "box.json"),
    );
    let manifest = write_manifest(
        &root.0,
        &[tiny, missing.clone(), task_with_box("good", "3ptb")],
    );
    let native = root.0.join("native");
    let preview = root.0.join("preview");
    let diagnostic = expect_code(screen(&manifest, &native, &preview, &[]), 1);
    assert!(diagnostic.contains("task tiny: failed (no_valid_pose)"));
    assert!(diagnostic.contains("task missing: failed (preparation)"));
    assert!(native.join("tasks/tiny/manifest.json").is_file());
    assert!(!native.join("tasks/tiny/poses.sdf").exists());
    let inspection = expect_code(invoke(&["inspect-results", preview.to_str().unwrap()]), 0);
    assert!(inspection.contains("status = failed"));
    assert!(inspection.contains("tasks = 3 rows"));
    expect_code(invoke(&["validate-results", preview.to_str().unwrap()]), 0);

    let tasks = table(&preview, "tasks");
    let rows = &tasks[0];
    assert_eq!(
        texts(rows, "status").iter().collect::<Vec<_>>(),
        [Some("no_valid_pose"), Some("failed"), Some("completed")]
    );
    assert_eq!(texts(rows, "failure_kind").value(1), "preparation");
    assert!(rows
        .column_by_name("evaluations_complete")
        .unwrap()
        .as_any()
        .downcast_ref::<BooleanArray>()
        .unwrap()
        .value(1));
    assert!(texts(rows, "legacy_run_manifest").is_valid(0));
    assert!(texts(rows, "receptor_conformer_id").is_null(1));
    let poses = table(&preview, "poses");
    assert!(poses.iter().map(RecordBatch::num_rows).sum::<usize>() > 0);
    assert!(poses
        .iter()
        .flat_map(|p| texts(p, "task_id").iter())
        .all(|id| id == Some("good")));

    let manifest = write_manifest(&root.0, &[missing]);
    let empty = root.0.join("empty-preview");
    expect_code(
        screen(
            &manifest,
            &root.0.join("empty-native"),
            &empty,
            &[
                "--refine-direct",
                "rescore",
                "--refine-scoring",
                "ferrum-s0",
            ],
        ),
        1,
    );
    let path = empty.to_str().unwrap();
    expect_code(invoke(&["validate-results", path]), 0);
    for name in ["molecules", "conformers", "poses", "scientific"] {
        assert!(table(&empty, name).is_empty());
    }
    let scores = root.0.join("empty.tsv");
    expect_code(
        invoke(&["export", path, "--out", scores.to_str().unwrap()]),
        0,
    );
    assert_eq!(fs::read_to_string(scores).unwrap().lines().count(), 1);
    let sdf = root.0.join("empty.sdf");
    let diagnostic = expect_code(invoke(&["export", path, "--out", sdf.to_str().unwrap()]), 1);
    assert!(diagnostic.contains("no retained structures"));
    assert!(!sdf.exists());
}

#[test]
fn screen_parquet_usage_errors_precede_native_output() {
    let root = Scratch::new();
    let manifest = write_manifest(&root.0, &[task_with_box("valid", "3ptb")]);
    let native = root.0.join("native");
    let existing = root.0.join("exists");
    fs::create_dir(&existing).unwrap();
    let preview = root.0.join("preview");

    for (path, flags, message) in [
        (&native, &[][..], "separate directories"),
        (&existing, &[][..], "new directory"),
        (&preview, &["--backend", "cuda"][..], "requires CPU"),
        (&preview, &["--resume"][..], "resume or shards"),
        (
            &preview,
            &["--shard-index", "0", "--shard-count", "1"][..],
            "resume or shards",
        ),
        (
            &preview,
            &[
                "--refine-direct",
                "minimize",
                "--refine-scoring",
                "ferrum-s0",
            ][..],
            "only ferrum-s0",
        ),
        (
            &preview,
            &[
                "--refine-direct",
                "rescore",
                "--refine-scoring",
                "ferrum-s0",
                "--refine-top-k",
                "1",
            ][..],
            "full archive",
        ),
        (
            &preview,
            &[
                "--refine-direct",
                "rescore",
                "--refine-scoring",
                "ferrum-s1",
            ][..],
            "only ferrum-s0",
        ),
    ] {
        let diagnostic = expect_code(screen(&manifest, &native, path, flags), 2);
        assert!(diagnostic.contains(message), "{diagnostic}");
        assert!(!native.exists());
        assert!(!preview.exists());
        assert_eq!(fs::read_dir(&existing).unwrap().count(), 0);
    }

    let tasks = (0..2)
        .map(|index| {
            task(
                &format!("large-{index}"),
                "3ptb",
                &format!(
                    r#","box_json":"{}","num_modes":10000"#,
                    fixture("3ptb", "box.json")
                ),
            )
        })
        .collect::<Vec<_>>();
    let manifest = write_manifest(&root.0, &tasks);
    let diagnostic = expect_code(screen(&manifest, &native, &preview, &[]), 2);
    assert!(diagnostic.contains("task 'large-1'"), "{diagnostic}");
    assert!(diagnostic.contains("Parquet preview capacity"));
    assert!(!native.exists());
    assert!(!preview.exists());
}
