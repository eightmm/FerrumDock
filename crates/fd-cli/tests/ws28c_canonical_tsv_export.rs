#![cfg(target_os = "linux")]
//! `export` of a canonical `fd-result-v1` single-dock dataset to TSV.
//! Multi-task ordering, per-task top-k and mixed operations are covered by the
//! pure seam tests in `result_dataset/export.rs`.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use arrow_array::{Array, Float64Array, UInt64Array};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

#[path = "../../test-support/scratch.rs"]
mod scratch;
use scratch::Scratch;

#[test]
fn same_tag_scratch_keeps_the_other_owners_content() {
    use std::os::unix::fs::PermissionsExt;
    let private = |dir: &Path| fs::symlink_metadata(dir).unwrap().permissions().mode() & 0o077;
    // Every collision entry lives in this owned parent, which removes them
    // all on drop, including after a setup panic.
    let outer = Scratch::new("fd-ws28c-tsv-owner");
    let name = |n: usize| outer.0.join(format!("owner-{}-{n}", std::process::id()));
    let first = Scratch::new_in(&outer.0, "owner");
    assert_eq!(first.0, name(0));
    let marker = first.0.join("marker");
    fs::write(&marker, "first").unwrap();
    // Occupy the next two names with a file and a dangling symlink.
    let (file, link, target) = (name(1), name(2), first.0.join("absent"));
    fs::write(&file, "occupied").unwrap();
    std::os::unix::fs::symlink(&target, &link).unwrap();
    let second = Scratch::new_in(&outer.0, "owner");
    assert_eq!(second.0, name(3));
    assert_ne!(first.0, second.0);
    assert!(![&first.0, &file, &link].contains(&&second.0));
    assert_eq!([&outer.0, &first.0, &second.0].map(|d| private(d)), [0; 3]);
    let second_root = second.0.clone();
    let unchanged = || {
        assert_eq!(fs::read_to_string(&file).unwrap(), "occupied");
        assert_eq!(fs::read_link(&link).unwrap(), target);
        assert!(fs::symlink_metadata(&target).is_err());
        assert_eq!(fs::read_to_string(&marker).unwrap(), "first");
    };
    unchanged();
    drop(second);
    assert!(fs::symlink_metadata(&second_root).is_err());
    unchanged();
}

fn invoke(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_ferrumdock"))
        .args(args)
        .output()
        .unwrap()
}

fn stderr(out: &Output) -> String {
    String::from_utf8_lossy(&out.stderr).into_owned()
}

fn dock(root: &Path, dataset: &Path, size: &str) -> Output {
    let f = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/pdb_complexes/3ptb");
    let out_dir = root.join("legacy");
    invoke(&[
        "dock",
        "--receptor",
        f.join("receptor.fdmol").to_str().unwrap(),
        "--ligand",
        f.join("ligand.fdmol").to_str().unwrap(),
        "--center",
        "-1.8555,14.366,16.748",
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
        "--result-schema",
        "v1",
    ])
}

fn export(dataset: &Path, out: &Path, extra: &[&str]) -> Output {
    let mut args = vec![
        "export",
        dataset.to_str().unwrap(),
        "--out",
        out.to_str().unwrap(),
    ];
    args.extend_from_slice(extra);
    invoke(&args)
}

fn published(s: &Scratch) -> PathBuf {
    let dataset = s.0.join("dataset");
    let out = dock(&s.0, &dataset, "20,20,20");
    assert!(out.status.success(), "{}", stderr(&out));
    dataset
}

fn lines(path: &Path) -> Vec<Vec<String>> {
    fs::read_to_string(path)
        .unwrap()
        .lines()
        .map(|l| l.split('\t').map(str::to_owned).collect())
        .collect()
}

/// Flat stored `(rank, reported_score)` pairs from the pose table.
fn stored_scores(dataset: &Path) -> Vec<(u64, f64)> {
    let file = fs::File::open(dataset.join("chunks/000000/poses.parquet")).unwrap();
    let mut rows = Vec::new();
    for batch in ParquetRecordBatchReaderBuilder::try_new(file)
        .unwrap()
        .build()
        .unwrap()
    {
        let batch = batch.unwrap();
        let rank = batch.column_by_name("rank").unwrap();
        let rank = rank.as_any().downcast_ref::<UInt64Array>().unwrap();
        let score = batch.column_by_name("reported_score").unwrap();
        let score = score.as_any().downcast_ref::<Float64Array>().unwrap();
        for i in 0..batch.num_rows() {
            assert!(rank.is_valid(i) && score.is_valid(i));
            rows.push((rank.value(i), score.value(i)));
        }
    }
    rows.sort_by_key(|r| r.0);
    rows
}

#[test]
fn exports_stored_ranks_and_scores_in_rank_order() {
    let s = Scratch::new("fd-ws28c-tsv-happy");
    let dataset = published(&s);
    let tsv = s.0.join("out.tsv");
    let out = export(&dataset, &tsv, &[]);
    assert!(out.status.success(), "{}", stderr(&out));
    let rows = lines(&tsv);
    let header = &rows[0];
    let col = |name: &str| header.iter().position(|h| h == name).unwrap();
    assert!(header.iter().all(|h| !h.is_empty()));
    let stored = stored_scores(&dataset);
    assert_eq!(rows.len() - 1, stored.len());
    for (row, (rank, score)) in rows[1..].iter().zip(&stored) {
        assert_eq!(row.len(), header.len());
        assert_eq!(row[col("rank")], rank.to_string());
        // Shortest round-trip text parses back to the exact stored bits.
        let parsed: f64 = row[col("reported_score")].parse().unwrap();
        assert_eq!(parsed.to_bits(), score.to_bits());
        assert_eq!(row[col("scoring_profile")], "vina");
        assert_eq!(row[col("stage")], "final");
        assert_eq!(row[col("score_direction")], "lower_is_better");
        assert!(!row[col("unit")].is_empty());
        assert_eq!(
            row[col("rank_scope_id")],
            format!("{}/final", row[col("task_id")])
        );
    }
}

#[test]
fn top_k_keeps_original_ranks_and_validates_everything_first() {
    let s = Scratch::new("fd-ws28c-tsv-topk");
    let dataset = published(&s);
    let all = s.0.join("all.tsv");
    assert!(export(&dataset, &all, &[]).status.success());
    let one = s.0.join("one.tsv");
    let out = export(&dataset, &one, &["--top-k", "1"]);
    assert!(out.status.success(), "{}", stderr(&out));
    let (all, one) = (lines(&all), lines(&one));
    assert_eq!(one.len(), 2);
    assert_eq!(one[..2], all[..2]);
    let rank = one[0].iter().position(|h| h == "rank").unwrap();
    assert_eq!(one[1][rank], "1");

    // A corrupt pose file must fail even with `--top-k 1` and publish nothing.
    let poses = dataset.join("chunks/000000/poses.parquet");
    let mut bytes = fs::read(&poses).unwrap();
    let mid = bytes.len() / 2;
    bytes[mid] ^= 0xff;
    fs::write(&poses, bytes).unwrap();
    let bad = s.0.join("bad.tsv");
    assert!(!export(&dataset, &bad, &["--top-k", "1"]).status.success());
    assert!(!bad.exists());
}

#[test]
fn existing_output_is_never_clobbered_and_other_formats_fail_closed() {
    let s = Scratch::new("fd-ws28c-tsv-clobber");
    let dataset = published(&s);
    let tsv = s.0.join("out.tsv");
    fs::write(&tsv, "keep\n").unwrap();
    assert!(!export(&dataset, &tsv, &[]).status.success());
    assert_eq!(fs::read_to_string(&tsv).unwrap(), "keep\n");
    for name in ["out.sdf", "out.pdbqt"] {
        let path = s.0.join(name);
        let out = export(&dataset, &path, &[]);
        assert!(!out.status.success());
        assert!(stderr(&out).contains("not implemented"), "{}", stderr(&out));
        assert!(!path.exists());
    }
}

#[test]
fn dataset_without_poses_exports_only_the_header() {
    let s = Scratch::new("fd-ws28c-tsv-empty");
    let dataset = s.0.join("dataset");
    let out = dock(&s.0, &dataset, "1,1,1");
    assert!(!out.status.success());
    let tsv = s.0.join("out.tsv");
    let out = export(&dataset, &tsv, &[]);
    assert!(out.status.success(), "{}", stderr(&out));
    let rows = lines(&tsv);
    assert_eq!(rows.len(), 1);
    assert!(rows[0].contains(&"pose_id".to_owned()));
}
