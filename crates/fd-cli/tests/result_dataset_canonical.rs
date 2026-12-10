#![cfg(target_os = "linux")]
//! `fd-result-v1`: datasets written by an independent test-side writer (the
//! shared Arrow codec, not the production publisher) are accepted or rejected
//! by the `validate-results` / `inspect-results` binary.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

use arrow_array::RecordBatch;
use arrow_schema::Field;
use fd_core::result_schema::{self as rs, TableKind, TaskStatus};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::arrow::ArrowWriter;

#[path = "../src/result_dataset/canonical_codec.rs"]
mod codec;
use codec::fixture;
use codec::Chunk;

struct Scratch(PathBuf);
impl Scratch {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "fd-result-canonical-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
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

fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    bytes.iter().fold(String::new(), |mut out, b| {
        write!(out, "{b:02x}").unwrap();
        out
    })
}

/// Write `chunk` as `root/chunks/000000/*.parquet` + manifest. `tamper` may
/// replace a table's batches (e.g. its schema metadata) before encoding.
fn write(
    root: &Path,
    chunk: &Chunk,
    tamper: impl Fn(TableKind, RecordBatch) -> RecordBatch,
) -> PathBuf {
    let dir = root.join("results");
    let chunk_dir = dir.join("chunks/000000");
    fs::create_dir_all(&chunk_dir).unwrap();
    let mut tables = Vec::new();
    for kind in TableKind::ALL {
        let rows = chunk.table_rows(*kind, "000000");
        let batches = codec::table_batches(*kind, &rows, fixture::RUN, "000000").unwrap();
        let schema = tamper(*kind, batches[0].clone()).schema();
        let mut writer = ArrowWriter::try_new(
            Vec::new(),
            schema,
            Some(codec::writer_properties().unwrap()),
        )
        .unwrap();
        for batch in batches {
            writer.write(&tamper(*kind, batch)).unwrap();
        }
        let bytes = writer.into_inner().unwrap();
        fs::write(chunk_dir.join(format!("{}.parquet", kind.as_str())), &bytes).unwrap();
        tables.push(format!(
            "{{\"table\":\"{}\",\"rows\":{},\"bytes\":{},\"sha256\":\"{}\"}}",
            kind.as_str(),
            rows.len(),
            bytes.len(),
            hex(&rs::sha256(&bytes))
        ));
    }
    fs::write(
        dir.join("manifest.json"),
        format!(
            "{{\"schema\":\"fd-result-v1\",\"run_id\":\"{}\",\"chunk_id\":\"000000\",\"status\":\"completed\",\"tables\":[{}]}}\n",
            fixture::RUN,
            tables.join(",")
        ),
    )
    .unwrap();
    dir
}

fn plain(chunk: &Chunk, root: &Path) -> PathBuf {
    write(root, chunk, |_, b| b)
}

fn cli(command: &str, dir: &Path) -> Output {
    Command::new(env!("CARGO_BIN_EXE_ferrumdock"))
        .args([command, dir.to_str().unwrap()])
        .output()
        .unwrap()
}

fn rejects(chunk: &Chunk, expected: &str) {
    let scratch = Scratch::new();
    let out = cli("validate-results", &plain(chunk, &scratch.0));
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success(), "accepted an invalid dataset");
    assert!(stderr.contains(expected), "{expected:?} not in {stderr:?}");
}

#[test]
fn canonical_round_trip_with_terminal_tasks_without_poses() {
    let scratch = Scratch::new();
    let chunk = fixture::chunk();
    let dir = plain(&chunk, &scratch.0);
    let out = cli("validate-results", &dir);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&out.stdout).trim(),
        "validated_poses = 2"
    );
    let inspect = String::from_utf8(cli("inspect-results", &dir).stdout).unwrap();
    assert!(inspect.contains("schema = fd-result-v1"));
    assert!(inspect.contains("poses = 2 rows"));

    // Independent read-back: bit-exact coordinates, ranks and terminal rows.
    let mut back = Chunk::default();
    for kind in TableKind::ALL {
        let file = fs::read(dir.join(format!("chunks/000000/{}.parquet", kind.as_str()))).unwrap();
        let reader = ParquetRecordBatchReaderBuilder::try_new(bytes::Bytes::from(file)).unwrap();
        codec::check_file_schema(*kind, reader.schema(), fixture::RUN, "000000").unwrap();
        for batch in reader.build().unwrap() {
            back.push_batch(*kind, &batch.unwrap(), "000000").unwrap();
        }
    }
    back.validate(fixture::RUN).unwrap();
    for (a, b) in chunk.poses.iter().zip(&back.poses) {
        assert_eq!(a.record, b.record);
        let bits = |p: &codec::PoseRow| {
            p.record
                .coordinates_xyz
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>()
        };
        assert_eq!(bits(a), bits(b));
    }
    let statuses: Vec<_> = back.tasks.iter().map(|t| t.record.status).collect();
    assert_eq!(
        statuses,
        [
            TaskStatus::Completed,
            TaskStatus::ExecutionFailed,
            TaskStatus::NoValidPose
        ]
    );
    assert!(back.poses.iter().all(|p| p.record.task_id == "task-0"));
}

#[test]
fn dataset_of_only_failed_tasks_has_a_schema_correct_empty_poses_file() {
    let scratch = Scratch::new();
    let mut chunk = fixture::chunk();
    chunk.tasks.remove(0);
    chunk.poses.clear();
    let dir = plain(&chunk, &scratch.0);
    let out = cli("validate-results", &dir);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&out.stdout).trim(),
        "validated_poses = 0"
    );
}

#[test]
fn orphan_foreign_keys_are_rejected() {
    let mut chunk = fixture::chunk();
    chunk.poses[0].record.task_id = "ghost".into();
    rejects(&chunk, "task missing from its chunk");

    let mut chunk = fixture::chunk();
    chunk.poses[1].record.ligand_conformer_id = "sha256:nowhere".into();
    rejects(&chunk, "conformer missing from its chunk");

    // A conformer whose identity is valid but whose molecule is not in the chunk.
    let mut chunk = fixture::chunk();
    chunk.conformers[1] = codec::ConformerRow::new(
        "sha256:nowhere",
        fixture::FRAME,
        vec![0.0, 0.0, 0.0, 1.5, 0.0, 0.0],
        &"1".repeat(64),
    )
    .unwrap();
    rejects(&chunk, "molecule missing from its chunk");

    let mut chunk = fixture::chunk();
    chunk.conformers[1].parent_conformer_id = Some("sha256:nowhere".into());
    rejects(&chunk, "conformer parent");
}

#[test]
fn duplicate_primary_keys_are_rejected() {
    let mut chunk = fixture::chunk();
    let copy = codec::MoleculeRow::new(
        chunk.molecules[0].identity.clone(),
        &chunk.molecules[0].source_sha256,
        "atom-order",
    )
    .unwrap();
    chunk.molecules.push(copy);
    rejects(&chunk, "duplicate molecule id");

    let mut chunk = fixture::chunk();
    let id = chunk.tasks[1].record.task_id.clone();
    chunk.tasks[2].record.task_id = id;
    rejects(&chunk, "duplicate task id");
}

#[test]
fn score_and_rank_invariants_are_enforced() {
    let mut chunk = fixture::chunk();
    chunk.poses[0].record.evaluations[0].rank_score = Some(f64::NAN);
    rejects(&chunk, "non-finite");

    // Rank 1 now has the worse (higher) score under lower-is-better.
    let mut chunk = fixture::chunk();
    chunk.poses[0].record.evaluations[0].rank_score = Some(-1.0);
    rejects(&chunk, "worse score");

    let mut chunk = fixture::chunk();
    chunk.poses[1].record.rank = Some(3);
    rejects(&chunk, "contiguous");

    let mut chunk = fixture::chunk();
    chunk.poses[1].record.rank = Some(1);
    rejects(&chunk, "contiguous");

    let mut chunk = fixture::chunk();
    chunk.poses[0].record.coordinates_xyz.pop();
    rejects(&chunk, "coordinates_xyz");
}

#[test]
fn failed_tasks_cannot_carry_fabricated_poses() {
    let mut chunk = fixture::chunk();
    let mut fake = fixture::pose(&chunk, "task-1", 0, 1, -9.0);
    fake.record.rank = None;
    fake.record.rank_scope_id = None;
    fake.comparison_group_id = None;
    chunk.poses.push(fake);
    rejects(&chunk, "retained_count differs");

    // Even a non-retained candidate cannot hang off a failed attempt.
    let mut chunk = fixture::chunk();
    let mut fake = fixture::pose(&chunk, "task-1", 0, 1, -9.0);
    fake.record.role = rs::PoseRole::Candidate;
    fake.record.rank = None;
    fake.record.rank_scope_id = None;
    fake.comparison_group_id = None;
    chunk.poses.push(fake);
    rejects(&chunk, "failed or cancelled attempt");
}

#[test]
fn schema_and_fingerprint_mismatches_are_rejected() {
    let scratch = Scratch::new();
    let chunk = fixture::chunk();
    let dir = write(&scratch.0, &chunk, |kind, batch| {
        if kind != TableKind::Poses {
            return batch;
        }
        let mut meta: HashMap<String, String> = batch.schema().metadata().clone();
        meta.insert("fd.schema_fingerprint".into(), "sha256:bad".into());
        RecordBatch::try_new(
            std::sync::Arc::new(batch.schema().as_ref().clone().with_metadata(meta)),
            batch.columns().to_vec(),
        )
        .unwrap()
    });
    let out = cli("validate-results", &dir);
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("fingerprint"));

    // A required column relaxed to nullable is a different physical schema.
    let scratch = Scratch::new();
    let dir = write(&scratch.0, &chunk, |kind, batch| {
        if kind != TableKind::Tasks {
            return batch;
        }
        let mut fields: Vec<Field> = batch
            .schema()
            .fields()
            .iter()
            .map(|f| f.as_ref().clone())
            .collect();
        fields[2] = fields[2].clone().with_nullable(true);
        let schema =
            arrow_schema::Schema::new(fields).with_metadata(batch.schema().metadata().clone());
        RecordBatch::try_new(std::sync::Arc::new(schema), batch.columns().to_vec()).unwrap()
    });
    let out = cli("validate-results", &dir);
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("physical schema"));

    // A flipped byte fails the manifest SHA-256 before any decoding.
    let scratch = Scratch::new();
    let dir = plain(&chunk, &scratch.0);
    let file = dir.join("chunks/000000/poses.parquet");
    let mut bytes = fs::read(&file).unwrap();
    bytes[10] ^= 1;
    fs::write(&file, bytes).unwrap();
    let out = cli("validate-results", &dir);
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("SHA-256"));
}
