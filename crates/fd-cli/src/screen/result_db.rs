//! Single-file compressed result database: one row per screen task in
//! `<root>/results.parquet`, streamed to a temporary sibling and published
//! atomically without replacing an existing file.

use fd_optim::cache::{sha256_reader, Digest256};
use std::collections::{BTreeMap, HashSet};
use std::fmt::Write as _;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use arrow_array::builder::{
    Float32Builder, Float64Builder, StringBuilder, UInt32Builder, UInt64Builder,
};
use arrow_array::{ArrayRef, Float32Array, ListArray, RecordBatch};
use arrow_buffer::OffsetBuffer;
use arrow_schema::{DataType, Field, Schema, SchemaRef};
use parquet::arrow::ArrowWriter;
use parquet::basic::Compression;
use parquet::file::properties::{EnabledStatistics, WriterProperties};

use crate::dock::DofTaskPayload;

const FILE_NAME: &str = "results.parquet";
const TASKS_FILE: &str = "tasks.parquet";
const MOLECULES_FILE: &str = "molecules.parquet";
const POSES_FILE: &str = "poses.parquet";
pub(super) const DOF_FORMAT: &str = "dof-v1";
const GROUP_ROWS: usize = 1024;
const DOF_GROUP_ROWS: usize = 4096;
/// Buffered string bytes per row group; only a larger single row exceeds it.
const GROUP_BYTES: usize = 8 << 20;
const MAX_ROW_BYTES: usize = 256 << 20;
/// Artifact map keys, in column order.
pub(super) const POOL_FORMAT: &str = "text-empirical-pool-v1";
const ARTIFACTS: [(&str, &str); 5] = [
    ("poses.sdf", "poses_sdf"),
    ("poses.pdbqt", "poses_pdbqt"),
    ("scores.tsv", "scores_tsv"),
    ("manifest.json", "manifest_json"),
    ("empirical_pool.json", "empirical_pool_json"),
];

fn artifact_count(pool: bool) -> usize {
    4 + usize::from(pool)
}

pub(super) type Shared = Arc<Mutex<Writer>>;

/// Temporary file that is removed when dropped.
struct Temp(PathBuf);

impl Drop for Temp {
    fn drop(&mut self) {
        // Best effort: there is no caller left to report a failure to.
        let _ = fs::remove_file(&self.0);
    }
}

#[derive(Default)]
struct Columns {
    /// task_id, status, failure_kind, message
    text: [StringBuilder; 4],
    best_score: Float64Builder,
    /// modes_written, total_evaluations
    counts: [UInt64Builder; 2],
    artifacts: [StringBuilder; 5],
    rows: usize,
    bytes: usize,
}

struct Sink {
    // Declared before `temp` so the handle closes before the file is removed.
    writer: ArrowWriter<File>,
    temp: Temp,
    schema: SchemaRef,
    columns: Columns,
    pool: bool,
    rows: usize,
}

struct CheckpointSpan {
    offset: u64,
    length: usize,
    sha256: Digest256,
}

impl Sink {
    fn flush(&mut self) -> Result<(), String> {
        if self.columns.rows == 0 {
            return Ok(());
        }
        let columns = &mut self.columns;
        let rows = columns.rows;
        let mut arrays: Vec<ArrayRef> = Vec::with_capacity(self.schema.fields().len());
        for builder in &mut columns.text {
            let bytes = builder.values_slice().len().min(GROUP_BYTES);
            let mut next = StringBuilder::with_capacity(rows, bytes);
            std::mem::swap(builder, &mut next);
            arrays.push(Arc::new(next.finish()));
        }
        arrays.push(Arc::new(columns.best_score.finish()));
        for builder in &mut columns.counts {
            arrays.push(Arc::new(builder.finish()));
        }
        for builder in &mut columns.artifacts[..artifact_count(self.pool)] {
            let bytes = builder.values_slice().len().min(GROUP_BYTES);
            let mut next = StringBuilder::with_capacity(rows, bytes);
            std::mem::swap(builder, &mut next);
            arrays.push(Arc::new(next.finish()));
        }
        columns.rows = 0;
        columns.bytes = 0;
        let batch = RecordBatch::try_new(self.schema.clone(), arrays).map_err(error)?;
        self.writer.write(&batch).map_err(error)?;
        self.writer.flush().map_err(error)
    }

    fn append(
        &mut self,
        row: &super::TaskRecord,
        artifacts: [Option<&str>; 5],
    ) -> Result<(), String> {
        let poses = row.status == "completed";
        let diagnostics = poses || row.failure_kind == "no_valid_pose";
        if artifacts.map(|a| a.is_some())
            != [poses, poses, diagnostics, diagnostics, poses && self.pool]
        {
            return Err(format!(
                "task '{}': artifacts do not match its status",
                row.id
            ));
        }
        let text = [&row.id, row.status, row.failure_kind, &row.message];
        let bytes = text
            .iter()
            .map(|value| value.len())
            .chain(artifacts.into_iter().flatten().map(str::len))
            .fold(0usize, usize::saturating_add);
        if bytes > MAX_ROW_BYTES {
            return Err(format!(
                "task '{}': result row exceeds {MAX_ROW_BYTES} bytes",
                row.id
            ));
        }
        if self.columns.bytes.saturating_add(bytes) > GROUP_BYTES {
            self.flush()?;
        }
        let columns = &mut self.columns;
        for (builder, value) in columns.text.iter_mut().zip(text) {
            builder.append_value(value);
        }
        columns.best_score.append_option(row.best_score);
        columns.counts[0].append_value(row.modes_written as u64);
        columns.counts[1].append_value(row.total_evaluations as u64);
        for (builder, value) in columns.artifacts[..artifact_count(self.pool)]
            .iter_mut()
            .zip(artifacts)
        {
            builder.append_option(value);
        }
        columns.rows += 1;
        columns.bytes += bytes;
        self.rows += 1;
        if columns.rows >= GROUP_ROWS || columns.bytes >= GROUP_BYTES {
            self.flush()?;
        }
        Ok(())
    }

    fn publish(mut self, destination: &Path, expected: usize) -> Result<Digest256, String> {
        if self.rows != expected {
            return Err(format!(
                "result database has {} rows, expected {expected}",
                self.rows
            ));
        }
        self.flush()?;
        let mut file = self.writer.into_inner().map_err(error)?;
        file.sync_all().map_err(error)?;
        file.rewind().map_err(error)?;
        let digest = sha256_reader(&file).map_err(error)?;
        // A hard link is atomic and fails if the destination exists.
        fs::hard_link(&self.temp.0, destination)
            .map_err(|e| format!("cannot publish {}: {e}", destination.display()))?;
        drop(self.temp);
        let parent = destination
            .parent()
            .ok_or("result database has no parent")?;
        File::open(parent)
            .and_then(|dir| dir.sync_all())
            .map_err(|e| format!("cannot sync {}: {e}", parent.display()))?;
        Ok(digest)
    }
}

pub(super) struct Writer {
    destination: PathBuf,
    checkpoint: Option<File>,
    checkpoint_offset: u64,
    checkpoint_buf: Vec<u8>,
    checkpoint_dirty: bool,
    pending: BTreeMap<String, CheckpointSpan>,
    /// `None` once published or after any error.
    sink: Option<Sink>,
}

fn error(e: impl std::fmt::Display) -> String {
    format!("result database: {e}")
}

fn schema(pool: bool) -> SchemaRef {
    let text = |name: &str| Field::new(name, DataType::Utf8, false);
    let count = |name: &str| Field::new(name, DataType::UInt64, false);
    let mut fields = vec![
        text("task_id"),
        text("status"),
        text("failure_kind"),
        text("message"),
        Field::new("best_score", DataType::Float64, true),
        count("modes_written"),
        count("total_evaluations"),
    ];
    fields.extend(
        ARTIFACTS
            .into_iter()
            .take(artifact_count(pool))
            .map(|(_, name)| Field::new(name, DataType::Utf8, true)),
    );
    Arc::new(Schema::new(fields))
}

#[cfg(test)]
fn open(root: &Path) -> Result<Shared, String> {
    open_text(root, false)
}

pub(super) fn open_text(root: &Path, pool: bool) -> Result<Shared, String> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let destination = root.join(FILE_NAME);
    // Fail before any work; `publish` enforces no-clobber atomically.
    match fs::symlink_metadata(&destination) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Ok(_) => return Err(format!("{} already exists", destination.display())),
        Err(e) => return Err(format!("cannot inspect {}: {e}", destination.display())),
    }
    let path = root.join(format!(
        ".{FILE_NAME}.{}.{}.tmp",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    open_at(destination, path, pool)
}

fn open_at(destination: PathBuf, path: PathBuf, pool: bool) -> Result<Shared, String> {
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .open(&path)
        .map_err(|e| format!("cannot create {}: {e}", path.display()))?;
    let temp = Temp(path);
    // Statistics and dictionaries would copy whole artifacts.
    let properties = WriterProperties::builder()
        .set_compression(Compression::ZSTD(Default::default()))
        .set_statistics_enabled(EnabledStatistics::None)
        .set_dictionary_enabled(false)
        .build();
    let schema = schema(pool);
    let writer = ArrowWriter::try_new(file, schema.clone(), Some(properties)).map_err(error)?;
    Ok(Arc::new(Mutex::new(Writer {
        destination,
        checkpoint: None,
        checkpoint_offset: 0,
        checkpoint_buf: Vec::new(),
        checkpoint_dirty: false,
        pending: BTreeMap::new(),
        sink: Some(Sink {
            writer,
            temp,
            schema,
            pool,
            columns: Columns::default(),
            rows: 0,
        }),
    })))
}

fn lock(db: &Shared) -> Result<MutexGuard<'_, Writer>, String> {
    db.lock()
        .map_err(|_| "result database lock is poisoned".to_owned())
}

const CLOSED: &str = "result database is closed (published or failed earlier)";

pub(super) fn append(
    db: &Shared,
    row: &super::TaskRecord,
    artifacts: &BTreeMap<String, String>,
) -> Result<(), String> {
    let mut guard = lock(db)?;
    let Writer {
        checkpoint,
        checkpoint_offset,
        checkpoint_buf,
        checkpoint_dirty,
        pending,
        sink: sink_slot,
        ..
    } = &mut *guard;
    // Taking the sink poisons on error or unwind and removes the temporary.
    let mut sink = sink_slot.take().ok_or(CLOSED)?;
    let fields = ARTIFACTS.map(|(name, _)| artifacts.get(name).map(String::as_str));
    if fields.iter().flatten().count() != artifacts.len() {
        return Err("unexpected database artifact".into());
    }
    sink.append(row, fields)?;
    if let Some(file) = checkpoint.as_mut().filter(|_| row.has_artifacts()) {
        let count = artifact_count(sink.pool);
        let needed = 8 * count
            + fields
                .iter()
                .take(count)
                .flatten()
                .map(|v| v.len())
                .sum::<usize>();
        checkpoint_buf.clear();
        // reserve counts from the current length, which is zero after clear.
        checkpoint_buf.reserve(needed);
        for field in fields.into_iter().take(count) {
            let text = field.unwrap_or_default();
            checkpoint_buf.extend_from_slice(&(text.len() as u64).to_le_bytes());
            checkpoint_buf.extend_from_slice(text.as_bytes());
        }
        let offset = *checkpoint_offset;
        file.write_all(checkpoint_buf).map_err(error)?;
        *checkpoint_offset = offset
            .checked_add(checkpoint_buf.len() as u64)
            .ok_or("database checkpoint offset overflow")?;
        *checkpoint_dirty = true;
        let span = CheckpointSpan {
            offset,
            length: checkpoint_buf.len(),
            sha256: fd_optim::cache::sha256(checkpoint_buf),
        };
        if pending.insert(row.id.clone(), span).is_some() {
            return Err("duplicate checkpoint task".into());
        }
    }
    *sink_slot = Some(sink);
    Ok(())
}

pub(super) fn seal_group<'a>(
    db: &Shared,
    rows: impl Iterator<Item = (&'a str, &'a mut String)>,
    profile: &super::RecoveryProfile,
) -> Result<(), String> {
    // A queued writer reply is not a durable acknowledgement. One barrier
    // covers all spans appended under this lock before the first db_commit.
    let mut rows = rows.peekable();
    if rows.peek().is_none() {
        return Ok(());
    }
    let mut guard = lock(db)?;
    if guard.sink.is_none() {
        return Err(CLOSED.into());
    }
    if guard.checkpoint_dirty {
        let file = guard.checkpoint.as_ref().ok_or(CLOSED)?;
        #[cfg(test)]
        if let Err(e) = super::journal::boundary("before_checkpoint_sync") {
            guard.sink = None;
            return Err(e);
        }
        if let Err(e) = profile.measure("checkpoint_sync", || file.sync_data()) {
            guard.sink = None;
            return Err(error(e));
        }
        guard.checkpoint_dirty = false;
    }
    for (id, record) in rows {
        let span = guard
            .pending
            .remove(id)
            .ok_or("missing database checkpoint")?;
        record.pop();
        let _ = write!(
            record,
            r#","db_offset":{},"db_length":{},"db_sha256":"{}"}}"#,
            span.offset, span.length, span.sha256
        );
    }
    Ok(())
}

/// Restore authenticated terminal rows before launching any more work. Only
/// the journal's sealed offsets are authoritative, never a scanned file tail.
pub(super) fn resume(
    journal: &super::journal::Journal,
    records: &BTreeMap<usize, (super::TaskRecord, Option<i32>)>,
) -> Result<Shared, String> {
    let (mut file, destination) = journal.db_checkpoint()?;
    let tmp = destination.with_extension("tmp");
    // This exact private path belongs to the locked run. Never glob or
    // remove an unrelated process's temporary file from the output root.
    if super::journal::exists(&tmp)? {
        fs::remove_file(&tmp).map_err(error)?;
    }
    let pool = journal.db_has_pool();
    let prefix_bytes = 8 * artifact_count(pool);
    let db = open_at(destination, tmp, pool)?;
    let mut guard = lock(&db)?;
    let mut bytes = Vec::new();
    for (&ordinal, (row, _)) in records {
        if !row.has_artifacts() {
            continue;
        }
        let obj = journal
            .terminal(ordinal)
            .ok_or("missing sealed row")?
            .record()?;
        let len = obj.usize("db_length")?;
        if !(prefix_bytes..=MAX_ROW_BYTES + prefix_bytes).contains(&len) {
            return Err("invalid database checkpoint length".into());
        }
        file.seek(SeekFrom::Start(obj.usize("db_offset")? as u64))
            .map_err(error)?;
        bytes.resize(len, 0);
        file.read_exact(&mut bytes).map_err(error)?;
        if Some(fd_optim::cache::sha256(&bytes)) != Digest256::from_hex(obj.string("db_sha256")?) {
            return Err(format!("database checkpoint mismatch for {}", row.id));
        }
        let mut cursor = bytes.as_slice();
        let mut files = [None; 5];
        for field in &mut files[..artifact_count(pool)] {
            let mut n = [0; 8];
            cursor.read_exact(&mut n).map_err(error)?;
            let (text, rest) = cursor
                .split_at_checked(u64::from_le_bytes(n) as usize)
                .ok_or("invalid checkpoint field length")?;
            cursor = rest;
            if !text.is_empty() {
                *field = Some(std::str::from_utf8(text).map_err(error)?);
            }
        }
        if !cursor.is_empty() {
            return Err("trailing checkpoint bytes".into());
        }
        guard.sink.as_mut().ok_or(CLOSED)?.append(row, files)?;
    }
    guard.checkpoint_offset = file.seek(SeekFrom::End(0)).map_err(error)?;
    guard.checkpoint = Some(file);
    drop(guard);
    Ok(db)
}

pub(super) fn publish(db: &Shared, expected: usize) -> Result<Digest256, String> {
    let mut guard = lock(db)?;
    let sink = guard.sink.take().ok_or(CLOSED)?;
    if !guard.pending.is_empty() {
        return Err("unsealed database checkpoint".into());
    }
    sink.publish(&guard.destination, expected)
}

pub(crate) enum Selection<'a> {
    Task(&'a str),
    Top { count: usize, sdf: bool },
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct ExportFilter {
    pub(crate) modes_per_ligand: Option<usize>,
    pub(crate) max_score: Option<f64>,
}

impl ExportFilter {
    fn is_empty(self) -> bool {
        self.modes_per_ligand.is_none() && self.max_score.is_none()
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct DofDigests {
    pub(super) tasks: Digest256,
    pub(super) molecules: Digest256,
    pub(super) poses: Digest256,
}

pub(super) type DofShared = Arc<Mutex<DofWriter>>;

fn dof_tasks_schema() -> SchemaRef {
    let text = |name: &str| Field::new(name, DataType::Utf8, false);
    let count = |name: &str| Field::new(name, DataType::UInt64, false);
    Arc::new(Schema::new(vec![
        text("task_id"),
        text("status"),
        text("failure_kind"),
        text("message"),
        Field::new("ligand_key", DataType::Utf8, true),
        Field::new("best_score", DataType::Float64, true),
        count("modes_written"),
        count("total_evaluations"),
        count("seed"),
        text("backend"),
        text("optimizer"),
    ]))
}

fn dof_molecules_schema() -> SchemaRef {
    let text = |name: &str| Field::new(name, DataType::Utf8, false);
    Arc::new(Schema::new(vec![
        text("ligand_key"),
        text("molecule_id"),
        text("fdmol_text"),
        text("pdbqt_text"),
        Field::new("atom_count", DataType::UInt32, false),
        Field::new("active_torsion_count", DataType::UInt32, false),
    ]))
}

fn dof_poses_schema() -> SchemaRef {
    let text = |name: &str| Field::new(name, DataType::Utf8, false);
    let f64_f = |name: &str| Field::new(name, DataType::Float64, false);
    let f32_f = |name: &str| Field::new(name, DataType::Float32, false);
    Arc::new(Schema::new(vec![
        text("task_id"),
        text("status"),
        text("ligand_key"),
        Field::new("rank", DataType::UInt32, false),
        f64_f("reported_score"),
        f64_f("vina_inter"),
        f64_f("vina_intra"),
        Field::new("empirical_score", DataType::Float64, true),
        f64_f("rmsd_from_best"),
        f32_f("tx"),
        f32_f("ty"),
        f32_f("tz"),
        f32_f("qx"),
        f32_f("qy"),
        f32_f("qz"),
        f32_f("qw"),
        Field::new(
            "torsions",
            DataType::List(Arc::new(Field::new("item", DataType::Float32, false))),
            false,
        ),
        Field::new("total_evaluations", DataType::UInt64, false),
    ]))
}

#[derive(Default)]
struct DofTaskCols {
    task_id: StringBuilder,
    status: StringBuilder,
    failure_kind: StringBuilder,
    message: StringBuilder,
    ligand_key: StringBuilder,
    best_score: Float64Builder,
    modes_written: UInt64Builder,
    total_evaluations: UInt64Builder,
    seed: UInt64Builder,
    backend: StringBuilder,
    optimizer: StringBuilder,
    rows: usize,
}

#[derive(Default)]
struct DofMoleculeCols {
    ligand_key: StringBuilder,
    molecule_id: StringBuilder,
    fdmol_text: StringBuilder,
    pdbqt_text: StringBuilder,
    atom_count: UInt32Builder,
    active_torsion_count: UInt32Builder,
    rows: usize,
    bytes: usize,
}

#[derive(Default)]
struct DofPoseCols {
    task_id: StringBuilder,
    status: StringBuilder,
    ligand_key: StringBuilder,
    rank: UInt32Builder,
    reported_score: Float64Builder,
    vina_inter: Float64Builder,
    vina_intra: Float64Builder,
    empirical_score: Float64Builder,
    rmsd_from_best: Float64Builder,
    tx: Float32Builder,
    ty: Float32Builder,
    tz: Float32Builder,
    qx: Float32Builder,
    qy: Float32Builder,
    qz: Float32Builder,
    qw: Float32Builder,
    torsion_values: Vec<f32>,
    torsion_lengths: Vec<usize>,
    total_evaluations: UInt64Builder,
    rows: usize,
}

struct DofSink {
    tasks_writer: ArrowWriter<File>,
    tasks_temp: Temp,
    tasks_dest: PathBuf,
    tasks_schema: SchemaRef,
    tasks_cols: DofTaskCols,
    task_rows: usize,

    mol_writer: ArrowWriter<File>,
    mol_temp: Temp,
    mol_dest: PathBuf,
    mol_schema: SchemaRef,
    mol_cols: DofMoleculeCols,
    seen_molecules: HashSet<String>,

    poses_writer: ArrowWriter<File>,
    poses_temp: Temp,
    poses_dest: PathBuf,
    poses_schema: SchemaRef,
    poses_cols: DofPoseCols,
}

impl DofSink {
    fn flush_tasks(&mut self) -> Result<(), String> {
        if self.tasks_cols.rows == 0 {
            return Ok(());
        }
        let c = &mut self.tasks_cols;
        let arrays: Vec<ArrayRef> = vec![
            Arc::new(c.task_id.finish()),
            Arc::new(c.status.finish()),
            Arc::new(c.failure_kind.finish()),
            Arc::new(c.message.finish()),
            Arc::new(c.ligand_key.finish()),
            Arc::new(c.best_score.finish()),
            Arc::new(c.modes_written.finish()),
            Arc::new(c.total_evaluations.finish()),
            Arc::new(c.seed.finish()),
            Arc::new(c.backend.finish()),
            Arc::new(c.optimizer.finish()),
        ];
        c.rows = 0;
        let batch = RecordBatch::try_new(self.tasks_schema.clone(), arrays).map_err(error)?;
        self.tasks_writer.write(&batch).map_err(error)?;
        self.tasks_writer.flush().map_err(error)
    }

    fn flush_molecules(&mut self) -> Result<(), String> {
        if self.mol_cols.rows == 0 {
            return Ok(());
        }
        let c = &mut self.mol_cols;
        let arrays: Vec<ArrayRef> = vec![
            Arc::new(c.ligand_key.finish()),
            Arc::new(c.molecule_id.finish()),
            Arc::new(c.fdmol_text.finish()),
            Arc::new(c.pdbqt_text.finish()),
            Arc::new(c.atom_count.finish()),
            Arc::new(c.active_torsion_count.finish()),
        ];
        c.rows = 0;
        c.bytes = 0;
        let batch = RecordBatch::try_new(self.mol_schema.clone(), arrays).map_err(error)?;
        self.mol_writer.write(&batch).map_err(error)?;
        self.mol_writer.flush().map_err(error)
    }

    fn flush_poses(&mut self) -> Result<(), String> {
        if self.poses_cols.rows == 0 {
            return Ok(());
        }
        let c = &mut self.poses_cols;
        let len_cap = c.torsion_lengths.len();
        let val_cap = c.torsion_values.len();
        let torsions = ListArray::try_new(
            Arc::new(Field::new("item", DataType::Float32, false)),
            OffsetBuffer::from_lengths(std::mem::replace(
                &mut c.torsion_lengths,
                Vec::with_capacity(len_cap),
            )),
            Arc::new(Float32Array::from(std::mem::replace(
                &mut c.torsion_values,
                Vec::with_capacity(val_cap),
            ))),
            None,
        )
        .map_err(error)?;
        let arrays: Vec<ArrayRef> = vec![
            Arc::new(c.task_id.finish()),
            Arc::new(c.status.finish()),
            Arc::new(c.ligand_key.finish()),
            Arc::new(c.rank.finish()),
            Arc::new(c.reported_score.finish()),
            Arc::new(c.vina_inter.finish()),
            Arc::new(c.vina_intra.finish()),
            Arc::new(c.empirical_score.finish()),
            Arc::new(c.rmsd_from_best.finish()),
            Arc::new(c.tx.finish()),
            Arc::new(c.ty.finish()),
            Arc::new(c.tz.finish()),
            Arc::new(c.qx.finish()),
            Arc::new(c.qy.finish()),
            Arc::new(c.qz.finish()),
            Arc::new(c.qw.finish()),
            Arc::new(torsions),
            Arc::new(c.total_evaluations.finish()),
        ];
        c.rows = 0;
        let batch = RecordBatch::try_new(self.poses_schema.clone(), arrays).map_err(error)?;
        self.poses_writer.write(&batch).map_err(error)?;
        self.poses_writer.flush().map_err(error)
    }

    fn append(
        &mut self,
        row: &super::TaskRecord,
        payload: Option<&DofTaskPayload>,
        seed: u64,
        backend: &str,
        optimizer: &str,
    ) -> Result<(), String> {
        let completed = row.status == "completed";
        if completed != payload.is_some() {
            return Err(format!(
                "task '{}': DOF payload does not match its status",
                row.id
            ));
        }
        let ligand_key = payload.map(|p| p.molecule.ligand_key.as_str());
        let tc = &mut self.tasks_cols;
        tc.task_id.append_value(&row.id);
        tc.status.append_value(row.status);
        tc.failure_kind.append_value(row.failure_kind);
        tc.message.append_value(&row.message);
        tc.ligand_key.append_option(ligand_key);
        tc.best_score.append_option(row.best_score);
        tc.modes_written.append_value(row.modes_written as u64);
        tc.total_evaluations
            .append_value(row.total_evaluations as u64);
        tc.seed.append_value(payload.map_or(seed, |p| p.seed));
        tc.backend
            .append_value(payload.map_or(backend, |p| p.backend));
        tc.optimizer
            .append_value(payload.map_or(optimizer, |p| p.optimizer));
        tc.rows += 1;
        self.task_rows += 1;
        if tc.rows >= DOF_GROUP_ROWS {
            self.flush_tasks()?;
        }

        if let Some(p) = payload {
            if self.seen_molecules.insert(p.molecule.ligand_key.clone()) {
                let bytes = p.molecule.ligand_key.len()
                    + p.molecule.molecule_id.len()
                    + p.molecule.fdmol_text.len()
                    + p.molecule.pdbqt_text.len();
                if self.mol_cols.bytes.saturating_add(bytes) > GROUP_BYTES {
                    self.flush_molecules()?;
                }
                let mc = &mut self.mol_cols;
                mc.ligand_key.append_value(&p.molecule.ligand_key);
                mc.molecule_id.append_value(&p.molecule.molecule_id);
                mc.fdmol_text.append_value(&p.molecule.fdmol_text);
                mc.pdbqt_text.append_value(&p.molecule.pdbqt_text);
                mc.atom_count.append_value(p.molecule.atom_count);
                mc.active_torsion_count
                    .append_value(p.molecule.active_torsion_count);
                mc.rows += 1;
                mc.bytes += bytes;
                if mc.rows >= GROUP_ROWS || mc.bytes >= GROUP_BYTES {
                    self.flush_molecules()?;
                }
            }
            for pose in &p.poses {
                let pc = &mut self.poses_cols;
                pc.task_id.append_value(&row.id);
                pc.status.append_value(row.status);
                pc.ligand_key.append_value(&p.molecule.ligand_key);
                pc.rank.append_value(pose.rank);
                pc.reported_score.append_value(pose.reported_score);
                pc.vina_inter.append_value(pose.vina_inter);
                pc.vina_intra.append_value(pose.vina_intra);
                pc.empirical_score.append_option(pose.empirical_score);
                pc.rmsd_from_best.append_value(pose.rmsd_from_best);
                pc.tx.append_value(pose.tx);
                pc.ty.append_value(pose.ty);
                pc.tz.append_value(pose.tz);
                pc.qx.append_value(pose.qx);
                pc.qy.append_value(pose.qy);
                pc.qz.append_value(pose.qz);
                pc.qw.append_value(pose.qw);
                pc.torsion_lengths.push(pose.torsions.len());
                pc.torsion_values.extend_from_slice(&pose.torsions);
                pc.total_evaluations
                    .append_value(row.total_evaluations as u64);
                pc.rows += 1;
                if pc.rows >= DOF_GROUP_ROWS {
                    self.flush_poses()?;
                }
            }
        }
        Ok(())
    }

    fn finish_file(
        writer: ArrowWriter<File>,
        temp: Temp,
        dest: &Path,
    ) -> Result<Digest256, String> {
        let mut file = writer.into_inner().map_err(error)?;
        file.sync_all().map_err(error)?;
        file.rewind().map_err(error)?;
        let digest = sha256_reader(&file).map_err(error)?;
        fs::hard_link(&temp.0, dest)
            .map_err(|e| format!("cannot publish {}: {e}", dest.display()))?;
        drop(temp);
        Ok(digest)
    }

    fn publish(mut self, expected: usize) -> Result<DofDigests, String> {
        if self.task_rows != expected {
            return Err(format!(
                "result database has {} tasks, expected {expected}",
                self.task_rows
            ));
        }
        self.flush_tasks()?;
        self.flush_molecules()?;
        self.flush_poses()?;
        let parent = self
            .tasks_dest
            .parent()
            .ok_or("result database has no parent")?
            .to_path_buf();
        let tasks = Self::finish_file(self.tasks_writer, self.tasks_temp, &self.tasks_dest)?;
        let molecules = Self::finish_file(self.mol_writer, self.mol_temp, &self.mol_dest)?;
        let poses = Self::finish_file(self.poses_writer, self.poses_temp, &self.poses_dest)?;
        File::open(&parent)
            .and_then(|dir| dir.sync_all())
            .map_err(|e| format!("cannot sync {}: {e}", parent.display()))?;
        Ok(DofDigests {
            tasks,
            molecules,
            poses,
        })
    }
}

pub(super) struct DofWriter {
    sink: Option<DofSink>,
}

fn check_absent(path: &Path) -> Result<(), String> {
    match fs::symlink_metadata(path) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Ok(_) => Err(format!("{} already exists", path.display())),
        Err(e) => Err(format!("cannot inspect {}: {e}", path.display())),
    }
}

fn open_zstd_parquet(
    root: &Path,
    name: &str,
    schema: SchemaRef,
    dict: bool,
) -> Result<(ArrowWriter<File>, Temp, PathBuf), String> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let dest = root.join(name);
    check_absent(&dest)?;
    let path = root.join(format!(
        ".{name}.{}.{}.tmp",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .open(&path)
        .map_err(|e| format!("cannot create {}: {e}", path.display()))?;
    let temp = Temp(path);
    let properties = WriterProperties::builder()
        .set_compression(Compression::ZSTD(Default::default()))
        .set_statistics_enabled(EnabledStatistics::None)
        .set_dictionary_enabled(dict)
        .build();
    let writer = ArrowWriter::try_new(file, schema, Some(properties)).map_err(error)?;
    Ok((writer, temp, dest))
}

pub(super) fn open_dof(root: &Path) -> Result<DofShared, String> {
    let tasks_schema = dof_tasks_schema();
    let mol_schema = dof_molecules_schema();
    let poses_schema = dof_poses_schema();
    let (tasks_writer, tasks_temp, tasks_dest) =
        open_zstd_parquet(root, TASKS_FILE, tasks_schema.clone(), true)?;
    let (mol_writer, mol_temp, mol_dest) =
        open_zstd_parquet(root, MOLECULES_FILE, mol_schema.clone(), false)?;
    let (poses_writer, poses_temp, poses_dest) =
        open_zstd_parquet(root, POSES_FILE, poses_schema.clone(), true)?;
    Ok(Arc::new(Mutex::new(DofWriter {
        sink: Some(DofSink {
            tasks_writer,
            tasks_temp,
            tasks_dest,
            tasks_schema,
            tasks_cols: DofTaskCols::default(),
            task_rows: 0,
            mol_writer,
            mol_temp,
            mol_dest,
            mol_schema,
            mol_cols: DofMoleculeCols::default(),
            seen_molecules: HashSet::new(),
            poses_writer,
            poses_temp,
            poses_dest,
            poses_schema,
            poses_cols: DofPoseCols::default(),
        }),
    })))
}

pub(super) fn append_dof(
    db: &DofShared,
    row: &super::TaskRecord,
    payload: Option<&DofTaskPayload>,
    seed: u64,
    backend: &str,
    optimizer: &str,
) -> Result<(), String> {
    let mut guard = db
        .lock()
        .map_err(|_| "result database lock is poisoned".to_owned())?;
    let mut sink = guard.sink.take().ok_or(CLOSED)?;
    sink.append(row, payload, seed, backend, optimizer)?;
    guard.sink = Some(sink);
    Ok(())
}

pub(super) fn publish_dof(db: &DofShared, expected: usize) -> Result<DofDigests, String> {
    let mut guard = db
        .lock()
        .map_err(|_| "result database lock is poisoned".to_owned())?;
    let sink = guard.sink.take().ok_or(CLOSED)?;
    sink.publish(expected)
}

/// Rank only compact metadata, never holding a batch of poses in the ranking.
fn top_tasks(file: File, n: usize) -> Result<Vec<(f64, String)>, Box<dyn std::error::Error>> {
    use arrow_array::{Array, Float64Array, StringArray};
    use parquet::arrow::{arrow_reader::ParquetRecordBatchReaderBuilder, ProjectionMask};
    let reader = ParquetRecordBatchReaderBuilder::try_new(file)?;
    let mask = ProjectionMask::leaves(reader.parquet_schema(), [0, 1, 4]);
    // Keep only the best N from each accumulated window of metadata.
    let compare = |a: &(f64, String), b: &(f64, String)| a.partial_cmp(b).expect("finite scores");
    let mut rows = Vec::new();
    for batch in reader.with_projection(mask).build()? {
        let batch = batch?;
        let strings = |i| {
            batch
                .column(i)
                .as_any()
                .downcast_ref::<StringArray>()
                .ok_or("invalid screen metadata")
        };
        let ids = strings(0)?;
        let status = strings(1)?;
        let scores = batch
            .column(2)
            .as_any()
            .downcast_ref::<Float64Array>()
            .ok_or("invalid best_score column")?;
        for i in 0..batch.num_rows() {
            if status.value(i) != "completed" {
                continue;
            }
            let id = ids.value(i);
            let score = scores.value(i);
            if !super::valid_task_id(id) || scores.is_null(i) || !score.is_finite() {
                return Err("invalid completed screen row".into());
            }
            rows.push((score, id.to_owned()));
            if rows.len() == n.saturating_mul(2) {
                rows.select_nth_unstable_by(n, compare);
                rows.truncate(n);
            }
        }
    }
    if rows.is_empty() {
        return Err("no completed screen tasks".into());
    }
    // Compare finite scores numerically (including equal signed zeros), then ID.
    rows.sort_unstable_by(compare);
    rows.truncate(n);
    Ok(rows)
}

fn sdf_reported_score(record: &str) -> Option<f64> {
    let mut lines = record.lines();
    while let Some(line) = lines.next() {
        if line
            .strip_prefix('>')
            .is_some_and(|s| s.trim() == "<FERRUMDOCK_REPORTED_SCORE>")
        {
            return lines.next()?.trim().parse::<f64>().ok();
        }
    }
    None
}

fn filter_legacy_artifacts(
    sdf_text: Option<&str>,
    pdbqt_text: Option<&str>,
    scores_text: Option<&str>,
    filter: ExportFilter,
) -> Result<[Option<String>; 3], Box<dyn std::error::Error>> {
    if filter.is_empty() {
        return Ok([
            sdf_text.map(str::to_owned),
            pdbqt_text.map(str::to_owned),
            scores_text.map(str::to_owned),
        ]);
    }
    let Some(scores) = scores_text else {
        return Ok([
            sdf_text.map(str::to_owned),
            pdbqt_text.map(str::to_owned),
            None,
        ]);
    };
    let mut lines = scores.lines();
    let header = lines.next().ok_or("empty scores.tsv")?;
    let score_col = header
        .split('\t')
        .position(|c| c == "reported_score")
        .ok_or("scores.tsv missing reported_score")?;
    let mut kept_indices = Vec::new();
    let mut out_scores = String::from(header);
    out_scores.push('\n');
    for (idx, line) in lines.filter(|l| !l.trim().is_empty()).enumerate() {
        let mode = idx + 1;
        if filter.modes_per_ligand.is_some_and(|k| mode > k) {
            break;
        }
        if let Some(max_s) = filter.max_score {
            let val: f64 = line
                .split('\t')
                .nth(score_col)
                .ok_or("truncated scores.tsv row")?
                .parse()?;
            if val > max_s {
                continue;
            }
        }
        kept_indices.push(idx);
        out_scores.push_str(line);
        out_scores.push('\n');
    }
    let out_sdf = if let Some(sdf) = sdf_text {
        let body = sdf
            .strip_suffix("\n$$$$\n")
            .ok_or("missing SDF terminator")?;
        let records: Vec<&str> = body.split("\n$$$$\n").collect();
        let mut s = String::new();
        for &idx in &kept_indices {
            let rec = records.get(idx).ok_or("SDF/scores mode mismatch")?;
            s.push_str(rec);
            s.push_str("\n$$$$\n");
        }
        Some(s)
    } else {
        None
    };
    let out_pdbqt = if let Some(pdbqt) = pdbqt_text {
        let mut models = Vec::new();
        let mut cur = String::new();
        for line in pdbqt.lines() {
            cur.push_str(line);
            cur.push('\n');
            if line.starts_with("ENDMDL") {
                models.push(std::mem::take(&mut cur));
            }
        }
        let mut p = String::new();
        for &idx in &kept_indices {
            let m = models.get(idx).ok_or("PDBQT/scores mode mismatch")?;
            p.push_str(m);
        }
        Some(p)
    } else {
        None
    };
    Ok([out_sdf, out_pdbqt, Some(out_scores)])
}

/// Parquet rows arrive in completion order. Keep only spans in RAM; copy
/// the original SDF records in score order, adding explicit task provenance.
fn publish_sdf(
    stage: &Path,
    dest: &Path,
    mut spool: File,
    rows: &[(f64, String)],
    spans: &BTreeMap<String, (u64, u64, u64)>,
    filter: ExportFilter,
) -> Result<(), Box<dyn std::error::Error>> {
    let path = stage.join("hits.sdf");
    let mut out = std::io::BufWriter::new(File::create(&path)?);
    let mut text = String::new();
    let mut emitted_total = 0usize;
    for (rank, (_, id)) in rows.iter().enumerate() {
        let &(offset, len, modes) = spans.get(id).ok_or("missing SDF row")?;
        spool.seek(SeekFrom::Start(offset))?;
        text.clear();
        if Read::by_ref(&mut spool)
            .take(len)
            .read_to_string(&mut text)? as u64
            != len
            || modes == 0
        {
            return Err("invalid SDF row".into());
        }
        let body = text
            .strip_suffix("\n$$$$\n")
            .ok_or("missing SDF terminator")?;
        let mut count = 0u64;
        for record in body.split("\n$$$$\n") {
            count += 1;
            if filter.modes_per_ligand.is_some_and(|k| count as usize > k) {
                continue;
            }
            if let Some(max_s) = filter.max_score {
                let score = sdf_reported_score(record).ok_or("SDF record missing score tag")?;
                if score > max_s {
                    continue;
                }
            }
            emitted_total += 1;
            writeln!(out,"{record}\n>  <FD_TASK_ID>\n{id}\n\n>  <FD_TASK_RANK>\n{}\n\n>  <FD_MODE>\n{count}\n\n$$$$",rank+1)?;
        }
        if count != modes {
            return Err("SDF mode count mismatch".into());
        }
    }
    if emitted_total == 0 {
        return Err("no poses matched export filters".into());
    }
    out.flush()?;
    out.get_ref().sync_all()?;
    fs::hard_link(&path, dest)?;
    File::open(
        stage
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new(".")),
    )?
    .sync_all()?;
    Ok(())
}

fn header_field(header: &str, key: &str) -> Option<String> {
    let prefix = format!("\"{key}\": \"");
    header.lines().take(12).find_map(|line| {
        line.trim()
            .strip_prefix(&prefix)?
            .strip_suffix("\",")
            .map(str::to_owned)
    })
}

struct StoredDofPose<'a> {
    task_id: &'a str,
    ligand_key: String,
    rank: u32,
    reported_score: f64,
    vina_inter: f64,
    vina_intra: f64,
    empirical_score: Option<f64>,
    rmsd_from_best: f64,
    tx: f32,
    ty: f32,
    tz: f32,
    qx: f32,
    qy: f32,
    qz: f32,
    qw: f32,
    torsions: Vec<f32>,
}

struct StoredDofTask {
    status: String,
    best_score: Option<f64>,
    seed: u64,
    backend: String,
    optimizer: String,
}

/// Order the best `count` DOF rows by (score `total_cmp`, task ID), partitioning
/// first so that rows outside the requested prefix are never sorted.
fn select_top_dof(rows: &mut Vec<(f64, &str)>, count: usize) {
    let compare = |a: &(f64, &str), b: &(f64, &str)| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(b.1));
    if count < rows.len() {
        rows.select_nth_unstable_by(count, compare);
        rows.truncate(count);
    }
    rows.sort_unstable_by(compare);
}

fn extract_dof(
    root: &Path,
    header: &str,
    selection: Selection<'_>,
    dest: &Path,
    filter: ExportFilter,
) -> Result<(), Box<dyn std::error::Error>> {
    use crate::result_dataset::screen::{random_id, Staging};
    use crate::writer::{format_pose_sdf_with_tags, format_poses_pdbqt, OutputMetadata};
    use arrow_array::{
        Array, Float32Array, Float64Array, ListArray, StringArray, UInt32Array, UInt64Array,
    };
    use fd_chem::molecule::open_snapshot_file;
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
    use std::collections::{BTreeSet, HashMap};

    let verify = |name: &str, key: &str| -> Result<File, Box<dyn std::error::Error>> {
        let digest = header_field(header, key)
            .and_then(|s| Digest256::from_hex(&s))
            .ok_or_else(|| format!("missing {key} in batch_manifest.json"))?;
        let mut f = open_snapshot_file(root, Path::new(name))?;
        if sha256_reader(&f)? != digest {
            return Err(format!("{name} SHA-256 mismatch").into());
        }
        f.rewind()?;
        Ok(f)
    };
    let tasks_file = verify(TASKS_FILE, "result_db_tasks_sha256")?;
    let mols_file = verify(MOLECULES_FILE, "result_db_molecules_sha256")?;
    let poses_file = verify(POSES_FILE, "result_db_poses_sha256")?;

    let tasks_reader = ParquetRecordBatchReaderBuilder::try_new(tasks_file)?;
    if tasks_reader.schema() != &dof_tasks_schema() {
        return Err("unexpected DOF tasks.parquet schema".into());
    }
    let mols_reader = ParquetRecordBatchReaderBuilder::try_new(mols_file)?;
    if mols_reader.schema() != &dof_molecules_schema() {
        return Err("unexpected DOF molecules.parquet schema".into());
    }
    let poses_reader = ParquetRecordBatchReaderBuilder::try_new(poses_file)?;
    if poses_reader.schema() != &dof_poses_schema() {
        return Err("unexpected DOF poses.parquet schema".into());
    }

    let parent = dest
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let ranked = matches!(selection, Selection::Top { .. });
    let sdf_only = matches!(selection, Selection::Top { sdf: true, .. });
    if ranked && parent.canonicalize()?.starts_with(root) {
        return Err("ranked export must be outside the screen directory".into());
    }

    // 1. Read task metadata (compact) and check uniqueness.
    let mut tasks_by_id: HashMap<String, StoredDofTask> = HashMap::new();
    for batch in tasks_reader.build()? {
        let batch = batch?;
        let s = |name: &str| {
            batch
                .column_by_name(name)
                .and_then(|c| c.as_any().downcast_ref::<StringArray>())
                .ok_or("missing tasks column")
        };
        let u = |name: &str| {
            batch
                .column_by_name(name)
                .and_then(|c| c.as_any().downcast_ref::<UInt64Array>())
                .ok_or("missing tasks u64 column")
        };
        let ids = s("task_id")?;
        let statuses = s("status")?;
        let backends = s("backend")?;
        let optimizers = s("optimizer")?;
        let seeds = u("seed")?;
        let scores = batch
            .column_by_name("best_score")
            .and_then(|c| c.as_any().downcast_ref::<Float64Array>())
            .ok_or("missing best_score column")?;
        for i in 0..batch.num_rows() {
            let id = ids.value(i);
            if !super::valid_task_id(id) {
                return Err("invalid task ID in tasks.parquet".into());
            }
            let status = statuses.value(i).to_owned();
            let best_score = (!scores.is_null(i)).then(|| scores.value(i));
            if status == "completed" && !best_score.is_some_and(f64::is_finite) {
                return Err("invalid completed score in tasks.parquet".into());
            }
            if tasks_by_id
                .insert(
                    id.to_owned(),
                    StoredDofTask {
                        status,
                        best_score,
                        seed: seeds.value(i),
                        backend: backends.value(i).to_owned(),
                        optimizer: optimizers.value(i).to_owned(),
                    },
                )
                .is_some()
            {
                return Err("duplicate task ID".into());
            }
        }
    }

    // Ranked rows and everything keyed by them borrow the IDs owned by `tasks_by_id`.
    let wanted_order: Vec<(f64, &str)> = match selection {
        Selection::Task(id) => {
            let (id, t) = tasks_by_id
                .get_key_value(id)
                .ok_or("unknown screen task ID")?;
            if t.status != "completed" {
                return Err("task has no poses; see batch_summary.tsv".into());
            }
            vec![(t.best_score.unwrap_or(0.0), id.as_str())]
        }
        Selection::Top { count, .. } => {
            let mut completed_scores: Vec<(f64, &str)> = tasks_by_id
                .iter()
                .filter(|(_, t)| t.status == "completed")
                .filter_map(|(id, t)| Some((t.best_score?, id.as_str())))
                .collect();
            if completed_scores.is_empty() {
                return Err("no completed screen tasks".into());
            }
            if let Some(max_s) = filter.max_score {
                completed_scores.retain(|(sc, _)| *sc <= max_s);
                if completed_scores.is_empty() {
                    return Err("no poses matched export filters".into());
                }
            }
            select_top_dof(&mut completed_scores, count);
            completed_scores
        }
    };
    let wanted_ids: BTreeSet<&str> = wanted_order.iter().map(|&(_, id)| id).collect();

    // 2. Scan poses.parquet and retain ONLY poses matching wanted_ids + ExportFilter.
    let mut poses_by_task: BTreeMap<&str, Vec<StoredDofPose<'_>>> = BTreeMap::new();
    let mut needed_ligands: BTreeSet<String> = BTreeSet::new();
    for batch in poses_reader.build()? {
        let batch = batch?;
        let s = |name: &str| {
            batch
                .column_by_name(name)
                .and_then(|c| c.as_any().downcast_ref::<StringArray>())
                .ok_or("missing poses string column")
        };
        let f64c = |name: &str| {
            batch
                .column_by_name(name)
                .and_then(|c| c.as_any().downcast_ref::<Float64Array>())
                .ok_or("missing poses f64 column")
        };
        let f32c = |name: &str| {
            batch
                .column_by_name(name)
                .and_then(|c| c.as_any().downcast_ref::<Float32Array>())
                .ok_or("missing poses f32 column")
        };
        let ids = s("task_id")?;
        let lig_keys = s("ligand_key")?;
        let ranks = batch
            .column_by_name("rank")
            .and_then(|c| c.as_any().downcast_ref::<UInt32Array>())
            .ok_or("missing rank column")?;
        let rep = f64c("reported_score")?;
        let inter = f64c("vina_inter")?;
        let intra = f64c("vina_intra")?;
        let emp = f64c("empirical_score")?;
        let rmsd = f64c("rmsd_from_best")?;
        let tx = f32c("tx")?;
        let ty = f32c("ty")?;
        let tz = f32c("tz")?;
        let qx = f32c("qx")?;
        let qy = f32c("qy")?;
        let qz = f32c("qz")?;
        let qw = f32c("qw")?;
        let torsions_col = batch
            .column_by_name("torsions")
            .and_then(|c| c.as_any().downcast_ref::<ListArray>())
            .ok_or("missing torsions column")?;
        for i in 0..batch.num_rows() {
            let Some(&tid) = wanted_ids.get(ids.value(i)) else {
                continue;
            };
            let rank = ranks.value(i);
            if filter.modes_per_ligand.is_some_and(|k| rank as usize > k) {
                continue;
            }
            let reported_score = rep.value(i);
            if filter.max_score.is_some_and(|m| reported_score > m) {
                continue;
            }
            let t_arr = torsions_col.value(i);
            let t_f32 = t_arr
                .as_any()
                .downcast_ref::<Float32Array>()
                .ok_or("invalid torsions element type")?;
            let torsions: Vec<f32> = (0..t_f32.len()).map(|j| t_f32.value(j)).collect();
            let lk = lig_keys.value(i).to_owned();
            needed_ligands.insert(lk.clone());
            poses_by_task.entry(tid).or_default().push(StoredDofPose {
                task_id: tid,
                ligand_key: lk,
                rank,
                reported_score,
                vina_inter: inter.value(i),
                vina_intra: intra.value(i),
                empirical_score: (!emp.is_null(i)).then(|| emp.value(i)),
                rmsd_from_best: rmsd.value(i),
                tx: tx.value(i),
                ty: ty.value(i),
                tz: tz.value(i),
                qx: qx.value(i),
                qy: qy.value(i),
                qz: qz.value(i),
                qw: qw.value(i),
                torsions,
            });
        }
    }
    if poses_by_task.is_empty() {
        return Err("no poses matched export filters".into());
    }

    // 3. Lazily load ONLY referenced unique molecules and prepare kinematics once each.
    let mut prepared_mols: HashMap<
        String,
        (fd_chem::PreparedMolecule, fd_core::MolecularKinematics),
    > = HashMap::new();
    for batch in mols_reader.build()? {
        let batch = batch?;
        let s = |name: &str| {
            batch
                .column_by_name(name)
                .and_then(|c| c.as_any().downcast_ref::<StringArray>())
                .ok_or("missing molecules column")
        };
        let keys = s("ligand_key")?;
        let fdmols = s("fdmol_text")?;
        let pdbqts = s("pdbqt_text")?;
        for i in 0..batch.num_rows() {
            let key = keys.value(i);
            if !needed_ligands.contains(key) || prepared_mols.contains_key(key) {
                continue;
            }
            let mol = fd_chem::prepare_molecule(fdmols.value(i), pdbqts.value(i))?;
            let kin = mol.to_kinematics()?;
            prepared_mols.insert(key.to_owned(), (mol, kin));
        }
    }

    // 4. Reconstruct 3D coordinates and publish atomically.
    let stage = Staging::new(parent, &random_id()?)?;
    if sdf_only {
        let path = stage.path.join("hits.sdf");
        let mut out = std::io::BufWriter::new(File::create(&path)?);
        let mut emitted = 0usize;
        for (task_rank_0, &(_, tid)) in wanted_order.iter().enumerate() {
            let Some(poses) = poses_by_task.get_mut(tid) else {
                continue;
            };
            poses.sort_by_key(|p| p.rank);
            let task = &tasks_by_id[tid];
            for (mode_0, p) in poses.iter().enumerate() {
                let (mol, kin) = prepared_mols
                    .get(&p.ligand_key)
                    .ok_or("missing molecule in molecules.parquet")?;
                let rec = reconstruct_pose_record(mol, kin, p)?;
                let meta = OutputMetadata {
                    molecule_id: mol.provenance.molecule_id.clone(),
                    hydrogen_policy: mol.provenance.hydrogen_policy,
                    bond_source: mol.provenance.bond_source,
                    typing_policy: mol.provenance.typing_policy.clone(),
                    backend: task.backend.clone(),
                    optimizer: task.optimizer.clone(),
                    seed: task.seed,
                };
                let mut tags = dof_sd_tags(p);
                tags.push(("FD_TASK_ID", p.task_id.to_owned()));
                tags.push(("FD_TASK_RANK", (task_rank_0 + 1).to_string()));
                tags.push(("FD_MODE", (mode_0 + 1).to_string()));
                let sdf = format_pose_sdf_with_tags(mol, &rec, &meta, &tags)?;
                out.write_all(sdf.as_bytes())?;
                emitted += 1;
            }
        }
        if emitted == 0 {
            return Err("no poses matched export filters".into());
        }
        out.flush()?;
        out.get_ref().sync_all()?;
        fs::hard_link(&path, dest)?;
        File::open(parent)?.sync_all()?;
        return Ok(());
    }

    if ranked {
        let mut index = std::io::BufWriter::new(File::create(stage.path.join("index.tsv"))?);
        writeln!(index, "rank\ttask_id\tbest_score")?;
        for (i, (score, id)) in wanted_order.iter().enumerate() {
            if poses_by_task.contains_key(id) {
                writeln!(index, "{}\t{id}\t{score}", i + 1)?;
            }
        }
        index.flush()?;
        fs::create_dir(stage.path.join("tasks"))?;
    }

    for &(_, tid) in &wanted_order {
        let Some(poses) = poses_by_task.get_mut(tid) else {
            continue;
        };
        poses.sort_by_key(|p| p.rank);
        let task = &tasks_by_id[tid];
        let (mol, kin) = prepared_mols
            .get(&poses[0].ligand_key)
            .ok_or("missing molecule in molecules.parquet")?;
        let meta = OutputMetadata {
            molecule_id: mol.provenance.molecule_id.clone(),
            hydrogen_policy: mol.provenance.hydrogen_policy,
            bond_source: mol.provenance.bond_source,
            typing_policy: mol.provenance.typing_policy.clone(),
            backend: task.backend.clone(),
            optimizer: task.optimizer.clone(),
            seed: task.seed,
        };
        let mut records = Vec::with_capacity(poses.len());
        let mut sdf_all = String::new();
        let mut scores_tsv = String::from(
            "rank\treported_score\tvina_inter\tvina_intra\tempirical_score\trmsd_from_best\n",
        );
        for p in poses.iter() {
            let rec = reconstruct_pose_record(mol, kin, p)?;
            let tags = dof_sd_tags(p);
            sdf_all.push_str(&format_pose_sdf_with_tags(mol, &rec, &meta, &tags)?);
            let emp_str = p
                .empirical_score
                .map_or_else(String::new, |v| format!("{v:.6}"));
            use std::fmt::Write as _;
            let _ = writeln!(
                scores_tsv,
                "{}\t{:.6}\t{:.6}\t{:.6}\t{emp_str}\t{:.6}",
                p.rank, p.reported_score, p.vina_inter, p.vina_intra, p.rmsd_from_best
            );
            records.push(rec);
        }
        let pdbqt_all = format_poses_pdbqt(mol, &records, &meta)?;
        let dir = if ranked {
            let d = stage.path.join("tasks").join(tid);
            fs::create_dir(&d)?;
            d
        } else {
            stage.path.clone()
        };
        fs::write(dir.join("poses.sdf"), sdf_all)?;
        fs::write(dir.join("poses.pdbqt"), pdbqt_all)?;
        fs::write(dir.join("scores.tsv"), scores_tsv)?;
    }
    stage.publish(dest)?;
    Ok(())
}

fn dof_sd_tags(p: &StoredDofPose<'_>) -> Vec<(&'static str, String)> {
    let mut tags = vec![
        ("task_id", p.task_id.to_owned()),
        ("rank", p.rank.to_string()),
        ("reported_score", format!("{:.6}", p.reported_score)),
        ("vina_inter", format!("{:.6}", p.vina_inter)),
        ("vina_intra", format!("{:.6}", p.vina_intra)),
        ("rmsd_from_best", format!("{:.6}", p.rmsd_from_best)),
    ];
    if let Some(emp) = p.empirical_score {
        tags.push(("empirical_score", format!("{emp:.6}")));
    }
    tags
}

fn reconstruct_pose_record(
    mol: &fd_chem::PreparedMolecule,
    kin: &fd_core::MolecularKinematics,
    p: &StoredDofPose<'_>,
) -> Result<crate::writer::PoseOutputRecord, Box<dyn std::error::Error>> {
    use fd_core::{Pose, ScoreDirection, UnitQuaternion, Vec3};
    use fd_scoring::{EvaluationMode, ReportedScore};

    if p.torsions.len() != kin.joints().len() {
        return Err(format!(
            "task '{}' rank {}: stored torsion count {} != ligand torsion count {}",
            p.task_id,
            p.rank,
            p.torsions.len(),
            kin.joints().len()
        )
        .into());
    }
    let q = UnitQuaternion::new_normalized(p.qw as f64, p.qx as f64, p.qy as f64, p.qz as f64)?;
    let shifted = Pose {
        translation: Vec3::new(p.tx as f64, p.ty as f64, p.tz as f64) - kin.pivot_ref(),
        orientation: q,
        torsions: p.torsions.iter().map(|&v| v as f64).collect(),
    };
    let mut coords = vec![Vec3::ZERO; mol.atoms.len()];
    kin.apply_pose(&shifted, &mut coords)?;
    Ok(crate::writer::PoseOutputRecord {
        rank: p.rank as usize,
        candidate_id: 0,
        chain_id: 0,
        proposal_index: 0,
        coords,
        score: ReportedScore {
            intermolecular: p.vina_inter,
            intramolecular: p.vina_intra,
            intramolecular_reference: p.vina_intra,
            box_penalty: 0.0,
            constraint_penalty: 0.0,
            search_objective: p.vina_inter + p.vina_intra,
            vina_effective_torsions: mol.active_torsion_count as f64,
            active_torsion_count: mol.active_torsion_count,
            reported_torsdof: mol.reported_torsdof,
            rotational_weight: 0.0,
            conformational_divisor: 1.0,
            reported_score: p.reported_score,
            direction: ScoreDirection::LowerIsBetter,
            evaluation_mode: EvaluationMode::Grid,
        },
        rmsd_from_best: p.rmsd_from_best,
        max_box_violation: 0.0,
        feasible: true,
    })
}

/// Extract selected tasks from a trusted local screen. Check the published digest
/// before handing any bytes to the Parquet decoder. No paths come from rows.
pub(crate) fn extract(
    root: &Path,
    selection: Selection<'_>,
    dest: &Path,
    filter: ExportFilter,
) -> Result<(), Box<dyn std::error::Error>> {
    use crate::result_dataset::screen::{random_id, Staging};
    use arrow_array::{Array, StringArray};
    use fd_chem::molecule::open_snapshot_file;
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
    use parquet::arrow::{
        arrow_reader::{ArrowPredicateFn, RowFilter},
        ProjectionMask,
    };
    if matches!(selection,Selection::Task(id) if !super::valid_task_id(id)) {
        return Err("invalid task ID".into());
    }
    let root = root.canonicalize()?;
    let mut header = Vec::new();
    open_snapshot_file(&root, Path::new("batch_manifest.json"))?
        .take(2048)
        .read_to_end(&mut header)?;
    // Read only the fixed receipt prefix, not the potentially huge task list.
    let header = String::from_utf8_lossy(&header);
    let pool = match header_field(&header, "result_db_format").as_deref() {
        Some(DOF_FORMAT) => return extract_dof(&root, &header, selection, dest, filter),
        Some(POOL_FORMAT) => true,
        None => false,
        Some(_) => return Err("unsupported result database format".into()),
    };
    let mut file = open_snapshot_file(&root, Path::new(FILE_NAME))?;
    let digest = header
        .lines()
        .take(5)
        .find_map(|line| {
            line.trim()
                .strip_prefix("\"result_db_sha256\": \"")?
                .strip_suffix("\",")
                .and_then(Digest256::from_hex)
        })
        .ok_or("missing result database digest")?;
    if sha256_reader(&file)? != digest {
        return Err("result database SHA-256 mismatch".into());
    }
    file.rewind()?;
    let reader = ParquetRecordBatchReaderBuilder::try_new(file.try_clone()?)?;
    if reader.schema() != &schema(pool) {
        return Err("unexpected screen result schema".into());
    }
    let parent = dest
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let ranked = matches!(selection, Selection::Top { .. });
    let sdf = matches!(selection, Selection::Top { sdf: true, .. });
    if ranked && parent.canonicalize()?.starts_with(&root) {
        return Err("ranked export must be outside the screen directory".into());
    }
    let stage = Staging::new(parent, &random_id()?)?;
    // Scan only task IDs first. A rejected row group need not decompress its
    // SDF/PDBQT payloads. Keep scanning to reject duplicate matches.
    let mask = ProjectionMask::leaves(reader.parquet_schema(), [0]);
    let mut rows = Vec::new();
    let wanted = match selection {
        Selection::Task(id) => std::collections::BTreeSet::from([id.to_owned()]),
        Selection::Top { count, .. } => {
            rows = top_tasks(file, count)?;
            rows.iter().map(|(_, id)| id.clone()).collect()
        }
    };
    let mut spans = BTreeMap::new();
    let mut spool = if sdf {
        Some(
            File::options()
                .create_new(true)
                .read(true)
                .write(true)
                .open(stage.path.join("spool"))?,
        )
    } else {
        None
    };
    if ranked && !sdf {
        let mut index = std::io::BufWriter::new(File::create(stage.path.join("index.tsv"))?);
        writeln!(index, "rank\ttask_id\tbest_score")?;
        for (i, (score, id)) in rows.iter().enumerate() {
            writeln!(index, "{}\t{id}\t{score}", i + 1)?;
        }
        index.flush()?;
        fs::create_dir(stage.path.join("tasks"))?;
    }
    let reader = if sdf {
        let mask = ProjectionMask::leaves(reader.parquet_schema(), [0, 5, 7]);
        reader.with_projection(mask)
    } else {
        reader
    };
    let expected = wanted.len();
    let predicate = ArrowPredicateFn::new(mask, move |batch| {
        let ids = batch
            .column(0)
            .as_any()
            .downcast_ref::<StringArray>()
            .ok_or_else(|| {
                arrow_schema::ArrowError::SchemaError("invalid task_id column".into())
            })?;
        Ok(ids
            .iter()
            .map(|id| Some(id.is_some_and(|s| wanted.contains(s))))
            .collect())
    });
    let mut found = std::collections::BTreeSet::new();
    for batch in reader
        .with_row_filter(RowFilter::new(vec![Box::new(predicate)]))
        .with_batch_size(64)
        .build()?
    {
        let batch = batch?;
        let column = |name: &str| {
            batch
                .column_by_name(name)
                .and_then(|a| a.as_any().downcast_ref::<StringArray>())
                .ok_or("missing result column")
        };
        let ids = column("task_id")?;
        for i in 0..batch.num_rows() {
            let id = ids.value(i);
            if !found.insert(id.to_owned()) {
                return Err("duplicate task ID".into());
            }
            if let Some(file) = &mut spool {
                let values = column("poses_sdf")?;
                let modes = batch
                    .column_by_name("modes_written")
                    .and_then(|c| c.as_any().downcast_ref::<arrow_array::UInt64Array>())
                    .ok_or("missing mode count")?;
                if values.is_null(i) || modes.is_null(i) {
                    return Err("missing SDF payload".into());
                }
                let text = values.value(i);
                spans.insert(
                    id.to_owned(),
                    (file.stream_position()?, text.len() as u64, modes.value(i)),
                );
                file.write_all(text.as_bytes())?;
                continue;
            }
            let dir = if ranked {
                let dir = stage.path.join("tasks").join(id);
                fs::create_dir(&dir)?;
                dir
            } else {
                stage.path.clone()
            };
            let complete = column("status")?.value(i) == "completed";
            if !complete && column("failure_kind")?.value(i) != "no_valid_pose" {
                return Err("task has no artifacts; see batch_summary.tsv".into());
            }
            let mut raw = [None; 5];
            for (idx, (name, key)) in ARTIFACTS.iter().take(artifact_count(pool)).enumerate() {
                let values = column(key)?;
                if values.is_null(i) {
                    if !complete && (name.starts_with("poses.") || *name == "empirical_pool.json") {
                        continue;
                    }
                    return Err("missing stored artifact".into());
                }
                raw[idx] = Some(values.value(i));
            }
            let [sdf_f, pdbqt_f, scores_f] =
                filter_legacy_artifacts(raw[0], raw[1], raw[2], filter)?;
            for (name, content) in [
                ("poses.sdf", sdf_f.as_deref()),
                ("poses.pdbqt", pdbqt_f.as_deref()),
                ("scores.tsv", scores_f.as_deref()),
                ("manifest.json", raw[3]),
                ("empirical_pool.json", raw[4]),
            ] {
                if let Some(text) = content {
                    fs::write(dir.join(name), text)?;
                }
            }
        }
    }
    if found.len() != expected {
        return Err("unknown screen task ID".into());
    }
    if let Some(file) = spool {
        return publish_sdf(&stage.path, dest, file, &rows, &spans, filter);
    }
    stage.publish(dest)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::{Cache, TaskRecord};
    use super::*;
    use arrow_array::{Array, StringArray};
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

    fn root(name: &str) -> PathBuf {
        let path = std::env::temp_dir().join(format!("fd-result-db-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).unwrap();
        path
    }

    fn entries(root: &Path) -> usize {
        fs::read_dir(root).unwrap().count()
    }

    #[test]
    fn checkpoint_bytes_and_spans_match_across_buffer_growth_and_reuse() {
        for pool in [false, true] {
            let dir = root("checkpoint");
            let db = open_text(&dir, pool).unwrap();
            let path = dir.join("checkpoint");
            lock(&db).unwrap().checkpoint = Some(File::create(&path).unwrap());
            let mut expected = Vec::new();
            let profile = super::super::RecoveryProfile(Some(Default::default()));
            let seal = |id: &str, syncs| {
                let mut record = r#"{"status":"completed"}"#.to_owned();
                let digest = lock(&db).unwrap().pending[id].sha256;
                seal_group(&db, std::iter::once((id, &mut record)), &profile).unwrap();
                let samples = profile.0.as_ref().unwrap().lock().unwrap();
                assert_eq!(samples["checkpoint_sync"].count, syncs);
                assert!(record.contains(&format!(r#""db_sha256":"{digest}""#)));
            };
            for (id, size) in [("first", 256), ("larger", 384), ("short", 1)] {
                let mut row = TaskRecord::failed(id, "search", "", Cache::None);
                row.status = "completed";
                row.failure_kind = "";
                let fields = [
                    ("poses.sdf", "s".repeat(size)),
                    ("poses.pdbqt", "p".repeat(size)),
                    ("scores.tsv", "é".to_owned()),
                    ("manifest.json", "{}".to_owned()),
                    ("empirical_pool.json", "[]".to_owned()),
                ];
                let start = expected.len();
                let mut artifacts = BTreeMap::new();
                for (name, text) in fields.into_iter().take(if pool { 5 } else { 4 }) {
                    expected.extend_from_slice(&(text.len() as u64).to_le_bytes());
                    expected.extend_from_slice(text.as_bytes());
                    artifacts.insert(name.to_owned(), text);
                }
                append(&db, &row, &artifacts).unwrap();
                let guard = lock(&db).unwrap();
                let span = &guard.pending[id];
                assert_eq!(span.offset, start as u64);
                assert_eq!(span.length, expected.len() - start);
                assert_eq!(span.sha256, fd_optim::cache::sha256(&expected[start..]));
                drop(guard);
                // The first barrier covers both pending spans, even when their
                // acknowledgements are handled in separate journal groups.
                if id == "larger" {
                    seal("first", 1);
                    seal("larger", 1);
                }
            }
            // A subsequent append must make the checkpoint dirty again.
            seal("short", 2);
            assert!(lock(&db).unwrap().pending.is_empty());
            drop(db);
            assert_eq!(fs::read(path).unwrap(), expected);
            fs::remove_dir_all(dir).unwrap();
        }
    }

    #[test]
    fn publishes_bounded_groups_without_clobbering() {
        let root = root("publish");
        let db = open(&root).unwrap();
        let racing = open(&root).unwrap();
        let mut row = TaskRecord::failed("a", "no_valid_pose", "none", Cache::None);
        let artifacts = BTreeMap::from([
            ("scores.tsv".to_owned(), "x".repeat(GROUP_BYTES)),
            ("manifest.json".to_owned(), "{}".to_owned()),
        ]);
        append(&db, &row, &artifacts).unwrap();
        row = TaskRecord::failed("b", "search", "boom", Cache::None);
        append(&db, &row, &BTreeMap::new()).unwrap();
        publish(&db, 2).unwrap();
        assert!(publish(&db, 2).is_err());
        assert!(publish(&racing, 0).is_err());
        assert!(open(&root).is_err());
        assert_eq!(entries(&root), 1);

        let file = File::open(root.join(FILE_NAME)).unwrap();
        let builder = ParquetRecordBatchReaderBuilder::try_new(file).unwrap();
        assert_eq!(builder.metadata().num_row_groups(), 2);
        assert_eq!(builder.schema(), &schema(false));
        let batches: Vec<_> = builder.build().unwrap().map(Result::unwrap).collect();
        assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 2);
        let sdf = batches[0].column(7).as_any();
        assert!(sdf.downcast_ref::<StringArray>().unwrap().is_null(0));
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn filtered_export_checks_duplicates_across_groups() {
        let dir = root("filtered");
        let db = open(&dir).unwrap();
        let files = BTreeMap::from([
            ("scores.tsv".to_owned(), "scores".to_owned()),
            ("manifest.json".to_owned(), "{}".to_owned()),
        ]);
        let row = TaskRecord::failed("dup", "no_valid_pose", "none", Cache::None);
        append(&db, &row, &files).unwrap();
        for i in 1..GROUP_ROWS {
            let unavailable =
                TaskRecord::failed(&format!("missing{i}"), "search", "failed", Cache::None);
            append(&db, &unavailable, &BTreeMap::new()).unwrap();
        }
        append(&db, &row, &files).unwrap();
        let last = TaskRecord::failed("last", "no_valid_pose", "none", Cache::None);
        append(&db, &last, &files).unwrap();
        let hash = publish(&db, GROUP_ROWS + 2).unwrap();
        fs::write(
            dir.join("batch_manifest.json"),
            format!("{{\n  \"result_db_sha256\": \"{hash}\",\n  \"test\": true\n}}\n"),
        )
        .unwrap();
        let dest = dir.join("extracted");
        assert!(
            extract(&dir, Selection::Task("dup"), &dest, ExportFilter::default())
                .unwrap_err()
                .to_string()
                .contains("duplicate task ID")
        );
        assert!(!dest.exists());
        extract(
            &dir,
            Selection::Task("last"),
            &dest,
            ExportFilter::default(),
        )
        .unwrap();
        assert_eq!(
            fs::read_to_string(dest.join("scores.tsv")).unwrap(),
            "scores"
        );
        fs::remove_dir_all(dir).unwrap();
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn db_process_recovery() {
        let run = |root: &Path| {
            let input = root.join("input.json");
            let fixtures = Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../fixtures/pdb_complexes/3ptb")
                .canonicalize()
                .unwrap();
            let tasks=["first","second"].map(|id|format!(r#"{{"task_id":"{id}","ligand":"{0}/ligand.fdmol","receptor":"{0}/receptor.fdmol","box_json":"{0}/box.json"}}"#,fixtures.display()));
            fs::write(&input, format!("[{}]", tasks.join(","))).unwrap();
            let mut args = vec![
                "--manifest",
                input.to_str().unwrap(),
                "--out-dir",
                root.to_str().unwrap(),
                "--resume",
                "--result-db",
                "--store-modes",
                "1",
                "--output-worker",
                "--backend",
                "cpu",
                "--exhaustiveness",
                "2",
                "--local-evals",
                "32",
                "--mc-steps",
                "2",
                "--spacing",
                "1",
            ];
            if root.join("pool-case").exists() {
                args.extend([
                    "--pose-ranking",
                    "empirical-core-v1",
                    "--dump-empirical-pool",
                ]);
            }
            super::super::run(&args.into_iter().map(String::from).collect::<Vec<_>>())
        };
        if let Some(path) = std::env::var_os("FD_DB_CRASH_ROOT") {
            run(Path::new(&path)).unwrap();
            return;
        }
        // Like the other recovery tests, serialize the parent across both
        // spawn and reopen: a sibling child can inherit a locked descriptor
        // until exec closes it, even after the original owner drops it.
        let _guard = super::super::journal::JOURNAL_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        for point in [
            "after_intent",
            "after_observed",
            "before_checkpoint_sync",
            "before_seal",
            "before_db_commit_sync",
            "after_commit",
            "torn_commit",
            "before_finalized",
            "after_finalized",
            "after_dataset",
            "pool_after_commit",
        ] {
            let path = root(point);
            let crash = if point == "pool_after_commit" {
                fs::write(path.join("pool-case"), b"").unwrap();
                "after_commit"
            } else if point == "torn_commit" {
                "before_finalized"
            } else {
                point
            };
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "screen::result_db::tests::db_process_recovery"])
                .env("FD_DB_CRASH_ROOT", &path)
                .env("FD_TEST_SCREEN_JOURNAL_CRASH", crash)
                .output()
                .unwrap();
            assert_eq!(output.status.code(), Some(91), "{point} {output:?}");
            if crash == "after_commit" {
                let spool = fs::read_dir(&path)
                    .unwrap()
                    .flatten()
                    .filter(|e| e.path().is_dir())
                    .flat_map(|e| fs::read_dir(e.path()).unwrap().flatten())
                    .find(|e| e.file_name().to_string_lossy().ends_with("-rows"))
                    .unwrap()
                    .path();
                let mut bytes = fs::read(&spool).unwrap();
                let flip = if point == "pool_after_commit" {
                    let mut pos = 0;
                    for _ in 0..4 {
                        let len = u64::from_le_bytes(bytes[pos..pos + 8].try_into().unwrap());
                        pos += 8 + len as usize;
                    }
                    assert_eq!(bytes[pos + 8], b'{');
                    pos + 8
                } else {
                    0
                };
                bytes[flip] ^= 1;
                fs::write(&spool, &bytes).unwrap();
                assert!(run(&path).unwrap_err().1.contains("checkpoint mismatch"));
                bytes[flip] ^= 1;
                fs::write(&spool, bytes).unwrap();
            }
            let log = path.join("journal.jsonl");
            let committed_before = fs::read_to_string(&log)
                .unwrap()
                .matches(r#""kind":"db_commit""#)
                .count();
            if point == "before_checkpoint_sync" {
                assert_eq!(committed_before, 0);
            }
            if point == "after_intent" {
                let before = fs::read_to_string(&log).unwrap();
                assert_eq!(before.matches(r#""kind":"intent""#).count(), 1);
                assert_eq!(before.matches(r#""kind":"db_commit""#).count(), 0);
                assert!(!path.join(FILE_NAME).exists());
            }
            if point == "torn_commit" {
                // Cut the real last commit, leaving its synced payload unreferenced.
                let mut bytes = fs::read(&log).unwrap();
                assert_eq!(bytes.pop(), Some(b'\n'));
                let last = bytes.rsplit(|&b| b == b'\n').next().unwrap();
                assert!(std::str::from_utf8(last)
                    .unwrap()
                    .contains(r#""kind":"db_commit""#));
                let tail = &last[..last.len() / 2];
                fs::write(&log, &bytes[..bytes.len() - last.len() + tail.len()]).unwrap();
                run(&path).unwrap();
                let archived = fs::read_dir(path.join(".screen-journal"))
                    .unwrap()
                    .flatten()
                    .find(|e| e.file_name().to_string_lossy().starts_with("torn-tail-"))
                    .unwrap();
                assert_eq!(fs::read(archived.path()).unwrap(), tail);
            } else {
                run(&path).unwrap();
            }
            let journal = fs::read_to_string(&log).unwrap();
            run(&path).unwrap();
            assert_eq!(fs::read_to_string(&log).unwrap(), journal);
            let batch = fs::read_to_string(path.join("batch_manifest.json")).unwrap();
            if matches!(crash, "after_commit" | "before_db_commit_sync") {
                assert!((1..=2).contains(&committed_before));
                assert!(batch.contains(&format!("\"verified_tasks_reused\": {committed_before}")));
            }
            if point == "torn_commit" {
                assert!(batch.contains("\"verified_tasks_reused\": 1"));
            }
            if matches!(point, "after_intent" | "torn_commit") {
                assert_eq!(batch.matches("\"attempts\": 2").count(), 1);
                assert_eq!(batch.matches("\"attempts\": 1").count(), 1);
            }
            if point == "after_intent" {
                assert!(batch.contains("\"verified_tasks_reused\": 0"));
                assert_eq!(journal.matches(r#""kind":"intent""#).count(), 3);
            }
            assert_eq!(journal.matches(r#""kind":"db_commit""#).count(), 2);
            let db_rows =
                ParquetRecordBatchReaderBuilder::try_new(File::open(path.join(FILE_NAME)).unwrap())
                    .unwrap()
                    .metadata()
                    .file_metadata()
                    .num_rows();
            assert_eq!(db_rows, 2, "{point}");
            for entry in fs::read_dir(path.join(".screen-journal")).unwrap() {
                let entry = entry.unwrap();
                let name = entry.file_name().to_string_lossy().into_owned();
                // These crashes leave an uncommitted staging directory with
                // real files. Never delete an unbound stage during replay.
                if matches!(point, "before_finalized" | "torn_commit") && name.starts_with("batch-")
                {
                    assert!(entry.path().join("batch_manifest.json").is_file());
                    assert!(entry.path().join("batch_summary.tsv").is_file());
                } else {
                    assert!(
                        point == "torn_commit" && name.starts_with("torn-tail-"),
                        "{point}: {name}"
                    );
                }
            }
            for id in ["first", "second"] {
                extract(
                    &path,
                    Selection::Task(id),
                    &path.join(id),
                    ExportFilter::default(),
                )
                .unwrap();
                assert_eq!(
                    path.join(id).join("empirical_pool.json").is_file(),
                    point == "pool_after_commit"
                );
            }
            fs::remove_dir_all(path).unwrap();
        }
    }

    #[test]
    fn errors_poison_and_remove_the_temporary() {
        let root = root("poison");
        let mut row = TaskRecord::failed("a", "search", "boom", Cache::None);
        row.status = "completed";
        let db = open(&root).unwrap();
        assert!(append(&db, &row, &BTreeMap::new()).is_err());
        assert_eq!(entries(&root), 0);
        assert!(publish(&db, 0).is_err());
        assert!(publish(&open(&root).unwrap(), 1).is_err());
        drop(open(&root).unwrap());
        assert_eq!(entries(&root), 0);
        fs::remove_dir_all(root).unwrap();
    }

    fn next_random(state: &mut u64) -> u64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state
    }

    /// Unique IDs in an order unrelated to their lexicographic order.
    fn shuffled_ids(n: usize, state: &mut u64) -> Vec<String> {
        let mut ids: Vec<String> = (0..n).map(|i| format!("task-{i}")).collect();
        for i in (1..n).rev() {
            ids.swap(i, next_random(state) as usize % (i + 1));
        }
        ids
    }

    /// Reference ranking: full sort, then truncate.
    fn full_sort_top(rows: &mut Vec<(f64, String)>, count: usize) {
        rows.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        rows.truncate(count);
    }

    #[test]
    fn dof_top_selection_matches_full_sort_oracle() {
        // Heavy ties and both signed zeros, so the ID order and total_cmp matter.
        const SCORES: [f64; 7] = [-7.5, -1.0, -0.0, 0.0, 1.0, f64::MIN, f64::MAX];
        let mut state = 0x9e37_79b9_7f4a_7c15;
        for n in [0, 1, 2, 3, 7, 32, 257, 1000] {
            for round in 0..8 {
                let ids = shuffled_ids(n, &mut state);
                let rows: Vec<(f64, &str)> = ids
                    .iter()
                    .map(|id| {
                        let r = next_random(&mut state) as usize;
                        // Even rounds are tie-heavy; odd rounds are mostly distinct.
                        let score = if round % 2 == 0 {
                            SCORES[r % SCORES.len()]
                        } else {
                            (r % 100_000) as f64 / -100.0
                        };
                        (score, id.as_str())
                    })
                    .collect();
                for count in [0, 1, 2, n / 2, n.saturating_sub(1), n, n + 1, usize::MAX] {
                    let mut actual = rows.clone();
                    select_top_dof(&mut actual, count);
                    let mut expected: Vec<_> = rows
                        .iter()
                        .map(|&(score, id)| (score, id.to_owned()))
                        .collect();
                    full_sort_top(&mut expected, count);
                    let actual: Vec<_> = actual.iter().map(|&(s, id)| (s.to_bits(), id)).collect();
                    let expected: Vec<_> = expected
                        .iter()
                        .map(|(s, id)| (s.to_bits(), id.as_str()))
                        .collect();
                    assert_eq!(actual, expected, "n={n} round={round} count={count}");
                }
            }
        }
        let mut zeros = vec![(0.0, "a"), (-0.0, "c"), (0.0, "b"), (-0.0, "d")];
        select_top_dof(&mut zeros, 3);
        let ids: Vec<_> = zeros.iter().map(|&(_, id)| id).collect();
        assert_eq!(ids, ["c", "d", "a"]);
    }

    /// CPU-only: cargo test --release -p fd-cli --bin ferrumdock
    /// dof_top_selection_microbenchmark -- --ignored --nocapture
    #[test]
    #[ignore = "synthetic timing, run manually in release mode"]
    fn dof_top_selection_microbenchmark() {
        use std::collections::BTreeSet;
        use std::hint::black_box;
        use std::time::{Duration, Instant};
        const ROUNDS: usize = 15;
        let median = |run: &dyn Fn() -> Duration| {
            let mut times: Vec<_> = (0..ROUNDS).map(|_| run()).collect();
            times.sort_unstable();
            times[ROUNDS / 2]
        };
        for n in [10_000, 100_000, 1_000_000] {
            let mut state = 0x2545_f491_4f6c_dd1d;
            let source: Vec<(f64, String)> = shuffled_ids(n, &mut state)
                .into_iter()
                .map(|id| ((next_random(&mut state) % 2000) as f64 / -100.0, id))
                .collect();
            for count in [1, 100, 10_000] {
                // Previous strategy: owned IDs, full sort, cloned wanted set.
                let full = median(&|| {
                    let start = Instant::now();
                    let mut rows = black_box(&source).clone();
                    full_sort_top(&mut rows, count);
                    let wanted: BTreeSet<String> = rows.iter().map(|(_, id)| id.clone()).collect();
                    black_box((&rows, &wanted));
                    start.elapsed()
                });
                let partition = median(&|| {
                    let start = Instant::now();
                    let mut rows: Vec<(f64, &str)> = black_box(&source)
                        .iter()
                        .map(|(score, id)| (*score, id.as_str()))
                        .collect();
                    select_top_dof(&mut rows, count);
                    let wanted: BTreeSet<&str> = rows.iter().map(|&(_, id)| id).collect();
                    black_box((&rows, &wanted));
                    start.elapsed()
                });
                println!("n={n} count={count} full_sort={full:?} partition={partition:?}");
            }
        }
    }
}
