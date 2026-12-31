//! Canonical `fd-result-v1` rows of a fresh CPU `screen` (`--result-schema v1`).
//!
//! Finalized tasks reuse the shared `canonical_dock` per-task rows, captured
//! from the finalized run record (no legacy pose or JSON file is read back).
//! A task without a run record gets a terminal row built only from facts the
//! screen observed. Rows leave in manifest order, whatever order tasks finish.
use std::borrow::Borrow;
use std::collections::BTreeMap;
use std::path::PathBuf;

use super::canonical_codec::{Chunk, ConformerRow, MoleculeRow, PoseRow, TaskRow};
use super::screen::{Capacity, InputSize};
use super::*;
use fd_core::result_schema::{
    self as rs, AttemptRecord, AttemptStatus, Operation, TaskRecord, TaskStatus,
};

use crate::manifest::RunStatus;

/// Domain of the request digest of a task whose inputs never resolved.
const UNRESOLVED_DOMAIN: &str = "fd-screen/unresolved-request-v3";
const BOX_DOMAIN: &str = "fd-screen/box-v1";
/// A box file larger than this is unavailable evidence, never read.
const MAX_BOX_FILE_BYTES: u64 = 64 * 1024;
/// Directory of a sealed task's single-task dataset inside its journal task
/// directory; the journal's artifact names must list exactly its files.
pub(crate) const TASK_DATASET_DIR: &str = "canonical";
/// Marker of request evidence preflight could not verify.
const UNAVAILABLE: &str = "unavailable";

/// Identities verified at preflight, keyed by the manifest's input paths. They
/// only look up evidence; no path is stored in the dataset.
#[derive(Default)]
pub(crate) struct Admitted {
    /// Measurement of each prepared input as loaded and digest-verified at
    /// preflight, `None` when it did not load. Metadata only, never bodies.
    pub prepared: BTreeMap<String, Option<InputSize>>,
    /// Identity of each box file's values, `None` when unreadable or invalid.
    pub boxes: BTreeMap<String, Option<String>>,
}

/// Box a task requested.
pub(crate) enum RequestedBox<'a> {
    Json(&'a str),
    Explicit([f64; 6]),
}

fn box_identity(values: [f64; 6]) -> String {
    let bits: Vec<[u8; 8]> = values.iter().map(|v| v.to_bits().to_le_bytes()).collect();
    let refs: Vec<&[u8]> = bits.iter().map(|b| b.as_slice()).collect();
    format!("sha256:{}", identity(BOX_DOMAIN, &refs))
}

/// Identity of the validated center and size in a bounded box file.
pub(crate) fn json_box_identity(path: &str) -> Option<String> {
    let meta = std::fs::metadata(path).ok()?;
    if !meta.is_file() || meta.len() > MAX_BOX_FILE_BYTES {
        return None;
    }
    let b = crate::dock::load_box_json(path).ok()?;
    Some(box_identity([
        b.center.x, b.center.y, b.center.z, b.size.x, b.size.y, b.size.z,
    ]))
}

/// What the screen knows of a task at publication. Failure text is never
/// persisted: only a stable category derived from `kind`.
pub(crate) struct Terminal<'a> {
    pub id: &'a str,
    pub ordinal: usize,
    pub completed: bool,
    pub cancelled: bool,
    pub kind: &'a str,
    pub search_evaluations: usize,
    pub direct_evaluations: usize,
    pub evaluations_complete: bool,
    /// Journal effort of the attempts before the final one (`None` = unknown).
    pub prior_attempts: Vec<Option<u64>>,
    pub receptor_path: &'a str,
    pub ligand_path: &'a str,
    pub requested_box: RequestedBox<'a>,
    pub seed: u64,
    pub requested_modes: usize,
    /// Effective requested policy by name; independent of any path or order.
    pub policy: BTreeMap<String, String>,
}

type Order = (usize, usize);

/// Capacity and identity of a loaded input, verified against the exact digest
/// and byte count recorded when `PreparedDock::prepare` read the snapshot.
fn loaded_size((mol, manifest, verified): CanonicalSource<'_>) -> Result<InputSize> {
    verified.verified_size(mol, manifest)
}

/// Rows of one finalized task waiting to be sealed in the journal.
struct Captured {
    chunk: Chunk,
    prior: Vec<Option<u64>>,
    status: RunStatus,
    sizes: (InputSize, InputSize),
}

/// One task read back from its sealed single-task dataset.
pub(crate) struct Adopted {
    chunk: Chunk,
    sizes: Option<(InputSize, InputSize)>,
}

/// Facts of the journal's legacy terminal record a sealed task must agree with.
pub(crate) struct Expected<'a> {
    pub id: &'a str,
    pub ordinal: usize,
    pub completed: bool,
    pub cancelled: bool,
    pub kind: &'a str,
    pub modes_written: usize,
    /// Effort of every journal attempt of the task, final one included.
    pub attempts: Vec<Option<u64>>,
    /// Receptor and ligand as measured at preflight, `None` for an input that
    /// did not load. A task with catalog rows requires both.
    pub preflight: (Option<InputSize>, Option<InputSize>),
}

pub(crate) struct Collector {
    admitted: Admitted,
    capacity: Capacity,
    molecules: BTreeMap<String, (Order, MoleculeRow)>,
    conformers: BTreeMap<String, (Order, ConformerRow)>,
    tasks: BTreeMap<usize, (TaskRow, Option<RunStatus>)>,
    poses: BTreeMap<usize, Vec<PoseRow>>,
    /// Durable mode: finalized tasks wait here until the journal seals them,
    /// so memory never holds more than the tasks in flight.
    durable: bool,
    pending: BTreeMap<usize, Captured>,
}

impl Collector {
    pub(crate) fn new(admitted: Admitted) -> Self {
        Self {
            admitted,
            capacity: Capacity::default(),
            molecules: BTreeMap::new(),
            conformers: BTreeMap::new(),
            tasks: BTreeMap::new(),
            poses: BTreeMap::new(),
            durable: false,
            pending: BTreeMap::new(),
        }
    }

    pub(crate) fn preflight_size(&self, path: &str) -> Option<InputSize> {
        self.admitted.prepared.get(path).cloned().flatten()
    }

    /// The inputs a finalized task actually loaded must be the very files
    /// measured at preflight, by role: digest, frame, bytes and every count.
    fn bind_preflight(&self, t: &Terminal<'_>, sizes: &(InputSize, InputSize)) -> Result<()> {
        let measured = |path: &str| self.admitted.prepared.get(path).and_then(Option::as_ref);
        if measured(t.receptor_path) != Some(&sizes.0) || measured(t.ligand_path) != Some(&sizes.1)
        {
            return Err(format!(
                "task '{}': loaded inputs disagree with the inputs measured at preflight",
                t.id
            )
            .into());
        }
        Ok(())
    }

    pub(crate) fn make_durable(&mut self) {
        self.durable = true;
    }

    /// Recheck the retained catalog and pose limits against the sources and run
    /// that actually finished, which may differ from the preflight snapshots.
    /// The shared capacity changes only when the whole task fits.
    fn admit(
        &mut self,
        rec: &InputSize,
        lig: &InputSize,
        poses: usize,
    ) -> std::result::Result<(), String> {
        let mut next = self.capacity.clone();
        next.add_pair(rec, lig, poses).map_err(|e| {
            format!("canonical screen capacity exceeded by the finalized task ({e})")
        })?;
        self.capacity = next;
        Ok(())
    }

    /// Keep the rows of one finalized task. Nothing is stored on error.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn capture(
        &mut self,
        run_id: &str,
        task_id: &str,
        ordinal: usize,
        prior: &[Option<u64>],
        run: &RunManifestInput,
        profile_tag: &str,
        rec: CanonicalSource<'_>,
        lig: CanonicalSource<'_>,
    ) -> Result<()> {
        if self.tasks.contains_key(&ordinal) || self.pending.contains_key(&ordinal) {
            return Err("duplicate canonical screen task".into());
        }
        if !run.opt_ins.pose_selection.is_default() {
            return Err(
                "canonical screen results do not support --rmsd-cutoff or --energy-window".into(),
            );
        }
        let rec_size = loaded_size(rec)?;
        let lig_size = loaded_size(lig)?;
        let saved = self.capacity.clone();
        if self.durable {
            // The task alone must fit; the whole batch is charged, in manifest
            // order, when the sealed tasks are assembled.
            Capacity::default().add_pair(&rec_size, &lig_size, run.poses.len())?;
        } else {
            self.admit(&rec_size, &lig_size, run.poses.len())?;
        }
        let chunk = match canonical_dock::task_chunk(
            run_id,
            task_id,
            ordinal as u64,
            prior,
            run,
            profile_tag,
            rec,
            lig,
        ) {
            Ok(chunk)
                if chunk.tasks.len() == 1
                    && chunk.poses.len() == run.poses.len()
                    && chunk
                        .poses
                        .iter()
                        .all(|p| p.record.atom_count as usize == lig.0.atoms.len()) =>
            {
                chunk
            }
            other => {
                self.capacity = saved;
                return Err(other.err().unwrap_or_else(|| {
                    "canonical screen rows disagree with the finalized run".into()
                }));
            }
        };
        if self.durable {
            self.pending.insert(
                ordinal,
                Captured {
                    chunk,
                    prior: prior.to_vec(),
                    status: run.status,
                    sizes: (rec_size, lig_size),
                },
            );
            return Ok(());
        }
        self.retain(ordinal, chunk, Some(run.status))
    }

    fn retain(&mut self, ordinal: usize, chunk: Chunk, status: Option<RunStatus>) -> Result<()> {
        let Chunk {
            molecules,
            conformers,
            mut tasks,
            poses,
        } = chunk;
        for (slot, row) in molecules.into_iter().enumerate() {
            let order = (ordinal, slot);
            let entry = self
                .molecules
                .entry(row.molecule_id.clone())
                .or_insert((order, row));
            entry.0 = entry.0.min(order);
        }
        for (slot, row) in conformers.into_iter().enumerate() {
            let order = (ordinal, slot);
            let entry = self
                .conformers
                .entry(row.conformer_id.clone())
                .or_insert((order, row));
            entry.0 = entry.0.min(order);
        }
        let task = tasks.pop().ok_or("canonical screen task row is missing")?;
        self.tasks.insert(ordinal, (task, status));
        self.poses.insert(ordinal, poses);
        Ok(())
    }

    /// Write the task's single-task dataset into `stage/canonical`, ahead of
    /// the journal seal. A task without a captured run gets a terminal row built
    /// only from facts the screen observed. Returns the loaded input sizes
    /// that must be persisted with the seal for the captured case.
    pub(crate) fn seal_task(
        &mut self,
        run_id: &str,
        stage: &Path,
        t: &Terminal<'_>,
    ) -> Result<Option<(InputSize, InputSize)>> {
        let captured = self.pending.remove(&t.ordinal);
        if let Some(c) = &captured {
            if c.prior != t.prior_attempts {
                return Err(format!(
                    "task '{}': journal attempt history changed between capture and seal",
                    t.id
                )
                .into());
            }
        }
        let (chunk, sizes) = match (captured, t.completed, t.cancelled, t.kind) {
            (Some(c), true, false, "") if c.status == RunStatus::Completed => {
                (c.chunk, Some(c.sizes))
            }
            (Some(c), false, false, "no_valid_pose") if c.status == RunStatus::NoValidPose => {
                (c.chunk, Some(c.sizes))
            }
            (Some(_), ..) => {
                return Err(format!(
                    "task '{}': screen terminal record disagrees with its captured run",
                    t.id
                )
                .into())
            }
            (None, true, ..) | (None, false, false, "no_valid_pose") => {
                return Err(format!(
                    "task '{}': canonical publication invariant violated: no captured run record",
                    t.id
                )
                .into())
            }
            (None, ..) => (
                Chunk {
                    tasks: vec![self.unresolved(run_id, t)?],
                    ..Chunk::default()
                },
                None,
            ),
        };
        if let Some(sizes) = &sizes {
            self.bind_preflight(t, sizes)?;
        }
        canonical::write(&stage.join(TASK_DATASET_DIR), run_id, &chunk)?;
        Ok(sizes)
    }

    /// Charge and keep one task read back from the journal.
    pub(crate) fn adopt(&mut self, ordinal: usize, task: Adopted) -> Result<()> {
        if self.tasks.contains_key(&ordinal) {
            return Err("duplicate canonical screen task".into());
        }
        if let Some((rec, lig)) = &task.sizes {
            self.admit(rec, lig, task.chunk.poses.len())?;
        }
        self.retain(ordinal, task.chunk, None)
    }

    /// The assembled chunk of exactly `expected` adopted tasks in manifest order.
    pub(crate) fn assemble(self, expected: usize) -> Result<Chunk> {
        if self.tasks.len() != expected || self.tasks.keys().copied().ne(0..expected) {
            return Err("sealed canonical tasks do not cover the manifest".into());
        }
        let mut tasks = Vec::with_capacity(expected);
        let mut poses = Vec::new();
        let mut rows = self.tasks;
        let mut by_task = self.poses;
        for index in 0..expected {
            tasks.push(rows.remove(&index).expect("covered task").0);
            poses.extend(by_task.remove(&index).unwrap_or_default());
        }
        Ok(Self::chunk(self.molecules, self.conformers, tasks, poses))
    }

    fn chunk(
        molecules: BTreeMap<String, (Order, MoleculeRow)>,
        conformers: BTreeMap<String, (Order, ConformerRow)>,
        tasks: Vec<TaskRow>,
        poses: Vec<PoseRow>,
    ) -> Chunk {
        let mut molecules: Vec<_> = molecules.into_values().collect();
        molecules.sort_by(|a, b| (a.0, &a.1.molecule_id).cmp(&(b.0, &b.1.molecule_id)));
        let mut conformers: Vec<_> = conformers.into_values().collect();
        conformers.sort_by(|a, b| (a.0, &a.1.conformer_id).cmp(&(b.0, &b.1.conformer_id)));
        Chunk {
            molecules: molecules.into_iter().map(|(_, row)| row).collect(),
            conformers: conformers.into_iter().map(|(_, row)| row).collect(),
            tasks,
            poses,
        }
    }

    /// Terminal row of a task that has no captured run record.
    fn unresolved(&self, run_id: &str, t: &Terminal<'_>) -> Result<TaskRow> {
        use TaskStatus::{Cancelled, ExecutionFailed, Rejected};
        // Effort is known (possibly zero) only when the run reported it complete.
        let spent = t
            .evaluations_complete
            .then(|| (t.search_evaluations as u64).checked_add(t.direct_evaluations as u64))
            .flatten();
        let rejection = rejection_attempt(t.prior_attempts.len(), spent);
        let (status, code, attempt) = if t.cancelled {
            (Cancelled, None, Some(AttemptStatus::Cancelled))
        } else {
            match t.kind {
                "preparation" => (Rejected, Some("preparation_failed"), rejection),
                "admission" => (Rejected, Some("admission_rejected"), rejection),
                // The schema needs an attempt for every task that is not a
                // preparation rejection, so the shared grid build is one.
                "receptor-grid" => (
                    ExecutionFailed,
                    Some("receptor_grid_failed"),
                    Some(AttemptStatus::Failed),
                ),
                "search" => (
                    ExecutionFailed,
                    Some("search_failed"),
                    Some(AttemptStatus::Failed),
                ),
                "write" => (
                    ExecutionFailed,
                    Some("result_write_failed"),
                    Some(AttemptStatus::Failed),
                ),
                other => {
                    return Err(format!(
                        "task '{}': failure kind '{other}' has no canonical terminal status",
                        t.id
                    )
                    .into())
                }
            }
        };
        // Interrupted attempts come first, each with the effort the journal
        // saw; the terminal attempt (when the schema needs one) follows.
        let mut attempts = canonical_dock::prior_attempts(t.id, &t.prior_attempts);
        if let Some(status) = attempt {
            attempts.push(AttemptRecord {
                attempt_id: rs::attempt_id(t.id, attempts.len() as u64),
                retry_ordinal: attempts.len() as u64,
                status,
                spent_evaluations: spent,
                execution_identity_id: None,
            });
        }
        let work = if attempts.is_empty() {
            spent
        } else {
            canonical_dock::attempts_work(&attempts)
        };
        // Legacy diagnostics may quote local paths; the dataset keeps only a
        // stable category.
        let message = match (t.cancelled, t.kind) {
            (true, _) => "task cancelled before a result was produced",
            (_, "preparation") => "an input could not be prepared",
            (_, "admission") => "the task was rejected at admission",
            (_, "receptor-grid") => "the shared receptor grid could not be built",
            (_, "search") => "the search did not complete",
            _ => "the result could not be written",
        };
        let mut row = TaskRow::new(TaskRecord {
            task_id: t.id.to_owned(),
            run_id: run_id.to_owned(),
            logical_ordinal: t.ordinal as u64,
            operation: Operation::Screen,
            request_digest: self.unresolved_request_digest(t),
            execution_identity_id: None,
            status,
            error_code: code.map(str::to_owned),
            requested_modes: t.requested_modes as u64,
            retained_count: 0,
            work_evaluations: work,
            attempts,
            rank_scopes: Vec::new(),
        });
        row.error_message = Some(message.to_owned());
        Ok(row)
    }

    /// Request digest for a task whose molecule identity does not exist (its
    /// inputs never reached a run). It lives in its own requested/preflight
    /// domain, so it can never equal a resolved request digest, and binds the
    /// task label, the seed, the effective requested policy, the requested box
    /// values and the digests of the prepared files verified at preflight.
    /// These are request fingerprints, not observations: a later failure never
    /// rewrites them or claims an input changed. Only evidence preflight could
    /// not verify is marked `unavailable`. No path is hashed.
    fn unresolved_request_digest(&self, t: &Terminal<'_>) -> String {
        let prepared = |path: &str| match self.admitted.prepared.get(path) {
            Some(Some(size)) => Some(format!("prepared:{}", size.digest())),
            _ => None,
        };
        let requested_box = match &t.requested_box {
            RequestedBox::Explicit(values) => Some(format!("explicit:{}", box_identity(*values))),
            RequestedBox::Json(path) => match self.admitted.boxes.get(*path) {
                Some(Some(id)) => Some(format!("json:{id}")),
                _ => None,
            },
        };
        let evidence = [
            prepared(t.receptor_path),
            prepared(t.ligand_path),
            requested_box,
        ];
        let label = |e: Option<String>| e.unwrap_or_else(|| UNAVAILABLE.to_owned());
        let mut fields: Vec<Vec<u8>> = vec![
            t.id.as_bytes().to_vec(),
            t.seed.to_le_bytes().to_vec(),
            (t.policy.len() as u64).to_le_bytes().to_vec(),
        ];
        for e in evidence {
            fields.push(label(e).into_bytes());
        }
        for (k, v) in &t.policy {
            fields.push(k.as_bytes().to_vec());
            fields.push(v.as_bytes().to_vec());
        }
        let refs: Vec<&[u8]> = fields.iter().map(Vec::as_slice).collect();
        format!("sha256:{}", identity(UNRESOLVED_DOMAIN, &refs))
    }

    /// Publish one canonical chunk with one terminal row per `terminals` entry.
    pub(crate) fn publish<'a, T: Borrow<Terminal<'a>>>(
        mut self,
        path: &Path,
        run_id: &str,
        terminals: impl IntoIterator<Item = T>,
    ) -> Result<()> {
        let terminals = terminals.into_iter();
        let mut tasks = Vec::with_capacity(terminals.size_hint().0);
        let mut poses = Vec::new();
        for (index, item) in terminals.enumerate() {
            let t: &Terminal<'_> = item.borrow();
            if t.ordinal != index {
                return Err("screen terminal rows must cover the manifest in order".into());
            }
            match (self.tasks.remove(&index), t.completed, t.kind) {
                (Some((row, Some(RunStatus::Completed))), true, _)
                | (Some((row, Some(RunStatus::NoValidPose))), false, "no_valid_pose") => {
                    tasks.push(row)
                }
                (Some(_), ..) => {
                    return Err(format!(
                        "task '{}': screen terminal record disagrees with its captured run",
                        t.id
                    )
                    .into())
                }
                (None, true, _) | (None, false, "no_valid_pose") => {
                    return Err(format!(
                    "task '{}': canonical publication invariant violated: no captured run record",
                    t.id
                )
                    .into())
                }
                (None, ..) => tasks.push(self.unresolved(run_id, t)?),
            }
            poses.extend(self.poses.remove(&index).unwrap_or_default());
        }
        if !self.tasks.is_empty() {
            return Err("canonical screen captured a task outside the manifest".into());
        }
        let chunk = Self::chunk(self.molecules, self.conformers, tasks, poses);
        canonical::write(path, run_id, &chunk)
    }
}

/// Assemble the manifest-ordered chunk from `count` sealed tasks, loading and
/// charging them one at a time against the shared caps.
pub(crate) fn assemble_sealed(
    count: usize,
    mut load: impl FnMut(usize) -> Result<Adopted>,
) -> Result<Chunk> {
    let mut collector = Collector::new(Admitted::default());
    for ordinal in 0..count {
        collector.adopt(ordinal, load(ordinal)?)?;
    }
    collector.assemble(count)
}

/// Read one sealed single-task dataset back through the strict reader and
/// check that it describes exactly the task the journal terminal committed.
pub(crate) fn read_task(
    dir: &Path,
    run_id: &str,
    expected: &Expected<'_>,
    sizes: Option<(InputSize, InputSize)>,
) -> Result<Adopted> {
    let dataset = super::reader::open(&dir.join(TASK_DATASET_DIR))?;
    if !dataset.is_canonical() || dataset.run_id != run_id {
        return Err("sealed task dataset belongs to another run or schema".into());
    }
    let chunk = canonical::read(dataset)?;
    let [row] = chunk.tasks.as_slice() else {
        return Err("sealed task dataset must hold exactly one task".into());
    };
    let record = &row.record;
    if record.task_id != expected.id
        || record.run_id != run_id
        || record.logical_ordinal != expected.ordinal as u64
        || record.operation != Operation::Screen
        || chunk.poses.iter().any(|p| p.record.task_id != expected.id)
    {
        return Err("sealed task dataset identity disagrees with the journal terminal".into());
    }
    let (status, expected_code, _) = outcome(expected)?;
    let status_ok = record.status == status
        && record.error_code.as_deref() == expected_code
        && match status {
            TaskStatus::Completed => {
                record.retained_count == expected.modes_written as u64
                    && chunk.poses.len() == expected.modes_written
            }
            TaskStatus::NoValidPose => {
                expected.modes_written == 0 && record.retained_count == 0 && chunk.poses.is_empty()
            }
            _ => {
                expected.modes_written == 0
                    && record.retained_count == 0
                    && chunk.poses.is_empty()
                    && chunk.molecules.is_empty()
                    && chunk.conformers.is_empty()
            }
        };
    let captured = !expected.cancelled && (expected.completed || expected.kind == "no_valid_pose");
    if captured && sizes.is_none() {
        return Err(
            "sealed task has no measured input sizes (journal record predates them)".into(),
        );
    }
    if !status_ok || captured != sizes.is_some() {
        return Err("sealed task dataset status disagrees with the journal terminal".into());
    }
    check_attempts(record, &chunk, expected)?;
    if let Some(sizes) = &sizes {
        check_sizes(&chunk, sizes, expected)?;
    }
    Ok(Adopted { chunk, sizes })
}

/// Final attempt of a preparation or admission rejection, shared by the
/// writer and the reader. With no interrupted attempt before it the rejection
/// is task-level only. After interrupted attempts its own effort is real
/// spent work: only a proven zero may be omitted; unknown or positive effort
/// keeps a failed attempt so the task total cannot drop or invent it.
fn rejection_attempt(prior: usize, current: Option<u64>) -> Option<AttemptStatus> {
    (prior > 0 && current != Some(0)).then_some(AttemptStatus::Failed)
}

/// Terminal status and final attempt the journal's terminal record implies.
/// A preparation or admission rejection has a final attempt only per
/// `rejection_attempt`.
fn outcome(
    expected: &Expected<'_>,
) -> Result<(TaskStatus, Option<&'static str>, Option<AttemptStatus>)> {
    use AttemptStatus::{Cancelled as AttemptCancelled, Failed, Succeeded};
    if expected.completed && expected.cancelled {
        return Err("sealed task dataset status disagrees with the journal terminal".into());
    }
    Ok(
        match (expected.completed, expected.cancelled, expected.kind) {
            (true, false, "") => (TaskStatus::Completed, None, Some(Succeeded)),
            (true, false, _) => {
                return Err("sealed task dataset status disagrees with the journal terminal".into())
            }
            (false, true, _) => (TaskStatus::Cancelled, None, Some(AttemptCancelled)),
            (false, false, "no_valid_pose") => (TaskStatus::NoValidPose, None, Some(Succeeded)),
            (false, false, kind @ ("preparation" | "admission")) => {
                let (current, prior) = expected
                    .attempts
                    .split_last()
                    .ok_or("sealed task attempts disagree with the journal")?;
                let code = if kind == "preparation" {
                    "preparation_failed"
                } else {
                    "admission_rejected"
                };
                (
                    TaskStatus::Rejected,
                    Some(code),
                    rejection_attempt(prior.len(), *current),
                )
            }
            (false, false, kind @ ("receptor-grid" | "search" | "write")) => {
                let code = match kind {
                    "receptor-grid" => "receptor_grid_failed",
                    "search" => "search_failed",
                    _ => "result_write_failed",
                };
                (TaskStatus::ExecutionFailed, Some(code), Some(Failed))
            }
            (false, false, other) => {
                return Err(format!(
                    "task '{}': failure kind '{other}' has no canonical terminal status",
                    expected.id
                )
                .into())
            }
            (true, true, _) => unreachable!(),
        },
    )
}

/// The sealed attempts must be exactly the journal's: same order and IDs, the
/// same effort (unknown stays distinct from zero) for every attempt, the final
/// status the terminal implies, writer-equivalent execution identities, and
/// poses owned by the final attempt. A preparation or admission rejection
/// records an attempt for the journal's last one only per `rejection_attempt`.
fn check_attempts(record: &TaskRecord, chunk: &Chunk, expected: &Expected<'_>) -> Result<()> {
    const MISMATCH: &str = "sealed task attempts disagree with the journal";
    let journal = &expected.attempts;
    let (status, _, final_status) = outcome(expected)?;
    let sealed = journal
        .len()
        .saturating_sub(usize::from(final_status.is_none()));
    if journal.is_empty() || record.status != status || record.attempts.len() != sealed {
        return Err(MISMATCH.into());
    }
    // Unexecuted tasks record no observed execution; captured `Completed` and
    // `NoValidPose` tasks carry the writer's observed execution on the task row
    // and final attempt only, never on prior interrupted attempts.
    let expected_execution = match status {
        TaskStatus::Completed | TaskStatus::NoValidPose => Some(
            canonical_dock::execution_identity("cpu", None, "pcg64-host-v1")?,
        ),
        TaskStatus::Rejected | TaskStatus::ExecutionFailed | TaskStatus::Cancelled => None,
    };
    if record.execution_identity_id != expected_execution {
        return Err(MISMATCH.into());
    }
    let last = journal.len() - 1;
    for (i, attempt) in record.attempts.iter().enumerate() {
        let (status_ok, exec_ok, spent_ok) = if i < last {
            (
                attempt.status == AttemptStatus::Failed,
                attempt.execution_identity_id.is_none(),
                attempt.spent_evaluations == journal[i],
            )
        } else {
            (
                Some(attempt.status) == final_status,
                attempt.execution_identity_id == expected_execution,
                attempt.spent_evaluations == journal[i]
                    && (expected_execution.is_none() || attempt.spent_evaluations.is_some()),
            )
        };
        if attempt.retry_ordinal != i as u64
            || attempt.attempt_id != rs::attempt_id(expected.id, i as u64)
            || !status_ok
            || !exec_ok
            || !spent_ok
        {
            return Err(MISMATCH.into());
        }
    }
    // Task effort is the checked sum of its attempts; with none sealed it is
    // exactly the rejecting journal attempt's own effort (known zero stays
    // distinct from unknown).
    let work_ok = if record.attempts.is_empty() {
        record.work_evaluations == journal[last]
    } else {
        record.work_evaluations == canonical_dock::attempts_work(&record.attempts)
    };
    let final_id = rs::attempt_id(expected.id, last as u64);
    if !work_ok || chunk.poses.iter().any(|p| p.record.attempt_id != final_id) {
        return Err(MISMATCH.into());
    }
    Ok(())
}

/// Verify prepared branch topology over the authoritative covalent graph:
/// every torsion axis is a distinct single bond in `bonds`, cuts a bridge
/// separating `child_atom` from `parent_atom`, follows parent-before-child
/// laminar tree orientation, and moves the exact connected child-side component
/// in strictly ascending atom-index order. Rigid fragments are built once;
/// each later walk is bounded by that torsion's recorded moving-atom count.
fn check_prepared_torsions(
    atoms: usize,
    bonds: &[rs::BondIdentity],
    torsions: &[rs::TorsionIdentity],
    expected_subtree: usize,
) -> bool {
    if atoms == 0 {
        return false;
    }
    let total = torsions.iter().try_fold(0usize, |sum, t| {
        (!t.moving_atoms.is_empty())
            .then_some(t.moving_atoms.len())
            .and_then(|len| sum.checked_add(len))
    });
    if total != Some(expected_subtree) {
        return false;
    }
    let edge_of = |a: u64, b: u64| -> Option<(usize, usize)> {
        let a = usize::try_from(a).ok().filter(|&i| i < atoms)?;
        let b = usize::try_from(b).ok().filter(|&i| i < atoms)?;
        (a != b).then(|| (a.min(b), a.max(b)))
    };
    let mut all_edges = Vec::with_capacity(bonds.len());
    for b in bonds {
        if !matches!(
            b.order.as_str(),
            "single" | "double" | "triple" | "aromatic"
        ) {
            return false;
        }
        let Some(edge) = edge_of(b.atom_a, b.atom_b) else {
            return false;
        };
        all_edges.push((edge, b.order.as_str()));
    }
    all_edges.sort_unstable_by_key(|&(edge, _)| edge);
    if all_edges.windows(2).any(|w| w[0].0 == w[1].0) {
        return false;
    }
    if torsions.is_empty() {
        return true;
    }

    let mut is_axis = vec![false; all_edges.len()];
    let mut endpoints = Vec::with_capacity(torsions.len());
    for t in torsions {
        let (Ok(parent), Ok(child)) = (
            usize::try_from(t.parent_atom),
            usize::try_from(t.child_atom),
        ) else {
            return false;
        };
        let Some(axis) = edge_of(t.parent_atom, t.child_atom) else {
            return false;
        };
        let Ok(pos) = all_edges.binary_search_by_key(&axis, |&(edge, _)| edge) else {
            return false;
        };
        if all_edges[pos].1 != "single" || is_axis[pos] {
            return false;
        }
        is_axis[pos] = true;
        endpoints.push((parent, child));
    }

    let mut non_axis_adj = vec![Vec::new(); atoms];
    for (&((a, b), _), &axis) in all_edges.iter().zip(&is_axis) {
        if !axis {
            non_axis_adj[a].push(b);
            non_axis_adj[b].push(a);
        }
    }
    let mut frag_of = vec![usize::MAX; atoms];
    let mut frag_size = Vec::new();
    let mut stack = Vec::new();
    for start in 0..atoms {
        if frag_of[start] != usize::MAX {
            continue;
        }
        let frag = frag_size.len();
        frag_of[start] = frag;
        stack.push(start);
        let mut count = 0usize;
        while let Some(u) = stack.pop() {
            count += 1;
            for &v in &non_axis_adj[u] {
                if frag_of[v] == usize::MAX {
                    frag_of[v] = frag;
                    stack.push(v);
                }
            }
        }
        frag_size.push(count);
    }

    let num_frags = frag_size.len();
    let mut frag_adj = vec![Vec::new(); num_frags];
    let mut incoming = vec![None; num_frags];
    for (idx, &(parent, child)) in endpoints.iter().enumerate() {
        let (pf, cf) = (frag_of[parent], frag_of[child]);
        if pf == cf || incoming[cf].is_some() {
            return false;
        }
        incoming[cf] = Some(idx);
        frag_adj[pf].push((cf, idx));
        frag_adj[cf].push((pf, idx));
    }
    for (idx, &(parent, _)) in endpoints.iter().enumerate() {
        if incoming[frag_of[parent]].is_some_and(|enclosing| enclosing >= idx) {
            return false;
        }
    }

    let mut seen_frag = vec![0u32; num_frags];
    for (idx, (t, &(parent, child))) in torsions.iter().zip(&endpoints).enumerate() {
        let Ok(stamp) = u32::try_from(idx + 1) else {
            return false;
        };
        let (pf, cf) = (frag_of[parent], frag_of[child]);
        seen_frag[cf] = stamp;
        stack.clear();
        stack.push(cf);
        let mut expected_atoms = 0usize;
        while let Some(f) = stack.pop() {
            expected_atoms = match expected_atoms.checked_add(frag_size[f]) {
                Some(n) if n <= t.moving_atoms.len() => n,
                _ => return false,
            };
            for &(nf, edge_idx) in &frag_adj[f] {
                if edge_idx == idx {
                    continue;
                }
                if nf == pf {
                    return false;
                }
                if seen_frag[nf] != stamp {
                    seen_frag[nf] = stamp;
                    stack.push(nf);
                }
            }
        }
        if expected_atoms != t.moving_atoms.len() {
            return false;
        }
        let mut prev = None;
        for &raw in &t.moving_atoms {
            let Some(a) = usize::try_from(raw).ok().filter(|&i| i < atoms) else {
                return false;
            };
            if prev.is_some_and(|p| p >= a) || seen_frag[frag_of[a]] != stamp {
                return false;
            }
            prev = Some(a);
        }
    }
    true
}

/// Reconcile the sealed input evidence with the exact preflight measurement of
/// the same two inputs and with the validated rows of the same dataset, by
/// role. Both inputs of a task with catalog rows must have been measured at
/// preflight; absence is never evidence and no count floor can stand in for it.
fn check_sizes(
    chunk: &Chunk,
    sizes: &(InputSize, InputSize),
    expected: &Expected<'_>,
) -> Result<()> {
    const MISMATCH: &str = "sealed input evidence disagrees with the dataset rows";
    let (Some(receptor), Some(ligand)) = (&expected.preflight.0, &expected.preflight.1) else {
        return Err("sealed task inputs were not measured at preflight".into());
    };
    if receptor != &sizes.0 || ligand != &sizes.1 {
        return Err("sealed input evidence disagrees with the preflight measurement".into());
    };
    if chunk.molecules.len() != 2 || chunk.conformers.len() != 2 {
        return Err(MISMATCH.into());
    }
    let mut receptor_source = None;
    for (role, size) in [("receptor", &sizes.0), ("ligand", &sizes.1)] {
        let mut rows = chunk.molecules.iter().filter(|m| m.identity.role == role);
        let (Some(row), None) = (rows.next(), rows.next()) else {
            return Err(MISMATCH.into());
        };
        let m = &row.identity;
        let (_, frame, [_, atoms, bonds, _, subtree]) = size.parts();
        // The measured frame is the one of this catalog row's own source.
        if row.source_sha256.is_empty()
            || frame != identity("fd-preview/frame", &[row.source_sha256.as_bytes()])
        {
            return Err(MISMATCH.into());
        }
        if role == "receptor" {
            receptor_source = Some(row.source_sha256.as_str());
        }
        // Captured inputs come from the prepared lane, whose rows always carry
        // the authoritative graph and a validated prepared torsion topology.
        let graph_ok = atoms > 0
            && m.atoms.len() == atoms
            && m.bond_source == "authoritative-graph"
            && m.bonds.as_deref().zip(m.torsions.as_deref()).is_some_and(
                |(bond_list, torsion_list)| {
                    bond_list.len() == bonds
                        && check_prepared_torsions(atoms, bond_list, torsion_list, subtree)
                },
            );
        let mut owned = chunk
            .conformers
            .iter()
            .filter(|c| c.molecule_id == row.molecule_id);
        let conformer_ok = matches!(
            (owned.next(), owned.next()),
            (Some(c), None) if c.atom_count as usize == atoms
                && c.source_digest == row.source_sha256
        );
        if !graph_ok || !conformer_ok {
            return Err(MISMATCH.into());
        }
    }
    // Both conformers live in the receptor's frame.
    let frame = format!("receptor-frame:{}", receptor_source.unwrap_or_default());
    if chunk.conformers.iter().any(|c| c.frame_id != frame) {
        return Err(MISMATCH.into());
    }
    Ok(())
}

/// Private staging path of the final dataset of `run_id` next to `path`. The
/// run id is checked before any filesystem operation.
fn final_stage_path(path: &Path, run_id: &str) -> Result<PathBuf> {
    if !canonical::valid_run_id(run_id) {
        return Err("run_id must be 1-64 characters of [A-Za-z0-9._-]".into());
    }
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    Ok(publication::Staging::path_of(parent, run_id)?)
}

/// `dir` is a real directory holding exactly `names`, nothing else.
fn exact_entries(dir: &Path, names: &[&str]) -> Result<()> {
    if !fs::symlink_metadata(dir)?.is_dir() {
        return Err(format!("{} is not a real directory", dir.display()).into());
    }
    let mut seen = std::collections::BTreeSet::new();
    for entry in fs::read_dir(dir)? {
        let name = entry?.file_name();
        match name.to_str().filter(|name| names.contains(name)) {
            Some(name) => seen.insert(name.to_owned()),
            None => return Err(format!("unexpected entry {name:?} in {}", dir.display()).into()),
        };
    }
    if seen.len() != names.len() {
        return Err(format!("incomplete staged dataset in {}", dir.display()).into());
    }
    Ok(())
}

/// A stage file that another name also reaches (symbolic or hard link) is not
/// private to the stage.
fn require_unlinked_file(path: &Path) -> Result<()> {
    let meta = fs::symlink_metadata(path)?;
    #[cfg(unix)]
    let shared = std::os::unix::fs::MetadataExt::nlink(&meta) != 1;
    #[cfg(not(unix))]
    let shared = false;
    if !meta.is_file() || shared {
        return Err(format!("{} is not a regular single-link file", path.display()).into());
    }
    Ok(())
}

/// Prove that `stage` is a complete canonical dataset staged for `run_id`: a
/// real directory holding only `manifest.json` and the `chunks/000000` tables,
/// each a regular single-link file, whose strict read names this run and whose
/// rows pass canonical validation. The name alone proves nothing, and a partial
/// stage cannot be attributed to any run.
fn prove_own_stage(stage: &Path, run_id: &str) -> Result<()> {
    let tables: Vec<String> = rs::TableKind::ALL
        .iter()
        .map(|kind| format!("{}.parquet", kind.as_str()))
        .collect();
    let chunks = stage.join("chunks");
    exact_entries(stage, &["manifest.json", "chunks"])?;
    exact_entries(&chunks, &[CHUNK])?;
    exact_entries(
        &chunks.join(CHUNK),
        &tables.iter().map(String::as_str).collect::<Vec<_>>(),
    )?;
    require_unlinked_file(&stage.join("manifest.json"))?;
    for table in &tables {
        require_unlinked_file(&chunks.join(CHUNK).join(table))?;
    }
    let dataset = super::reader::open(stage)?;
    if !dataset.is_canonical() || dataset.run_id != run_id {
        return Err("staged dataset belongs to another run".into());
    }
    super::canonical::validate(dataset)?;
    Ok(())
}

fn require_own_stage(stage: &Path, run_id: &str) -> Result<()> {
    prove_own_stage(stage, run_id).map_err(|e| {
        format!(
            "{}: cannot prove this private staging directory belongs to run {run_id}; it was left untouched, inspect and remove it to continue ({e})",
            stage.display()
        )
        .into()
    })
}

/// Remove an abandoned stage of this run only once it is proven complete and
/// owned. Removal is by the proven names and non-recursive, so anything that
/// appears after the proof makes it fail instead of disappearing.
fn discard_own_stage(stage: &Path, run_id: &str) -> Result<()> {
    require_own_stage(stage, run_id)?;
    let chunks = stage.join("chunks");
    let chunk = chunks.join(CHUNK);
    fs::remove_file(stage.join("manifest.json"))?;
    for kind in rs::TableKind::ALL {
        fs::remove_file(chunk.join(format!("{}.parquet", kind.as_str())))?;
    }
    fs::remove_dir(&chunk)?;
    fs::remove_dir(&chunks)?;
    fs::remove_dir(stage)?;
    Ok(())
}

/// Stage the final dataset next to `path`, replacing only a proven complete
/// staging directory of this same run. Returns the staged manifest digest.
pub(crate) fn stage_final(path: &Path, run_id: &str, chunk: &Chunk) -> Result<String> {
    let stage = final_stage_path(path, run_id)?;
    match fs::symlink_metadata(&stage) {
        Ok(_) => discard_own_stage(&stage, run_id)?,
        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
        Err(e) => return Err(e.into()),
    }
    let staged = canonical::stage(path, run_id, chunk)?.persist();
    super::reader::manifest_sha256(&staged)
}

/// Make the dataset at `path` the one committed by `commitment` (the SHA-256
/// of its manifest) and return. An existing destination must already be that
/// exact validated dataset; otherwise the staged copy is verified and renamed
/// without replacement, or, only when no stage exists, `rebuild` reproduces it
/// from the sealed tasks. A staging entry not proven to be this run's complete
/// stage, or a proven stage whose digest differs from `commitment`, is refused
/// untouched without calling `rebuild`. A failed rename of an existing stage
/// leaves it in place for a later attempt.
pub(crate) fn adopt_final(
    path: &Path,
    run_id: &str,
    commitment: &str,
    rebuild: impl FnOnce() -> Result<Chunk>,
) -> Result<()> {
    let staged = final_stage_path(path, run_id)?;
    match fs::symlink_metadata(path) {
        Ok(meta) => {
            if !meta.is_dir() {
                return Err("committed dataset destination is not a real directory".into());
            }
            if super::reader::manifest_sha256(path)? != commitment {
                return Err(
                    "existing dataset does not match the durable commitment; refusing to adopt it"
                        .into(),
                );
            }
            validate(path)?;
            return Ok(());
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
        Err(e) => return Err(e.into()),
    }
    match fs::symlink_metadata(&staged) {
        Ok(_) => {
            require_own_stage(&staged, run_id)?;
            let digest = super::reader::manifest_sha256(&staged)?;
            // Rebuilding would first discard this stage, which may be the only
            // intact copy of the run's results.
            if digest != commitment {
                return Err(format!(
                    "{}: commitment mismatch: the staged dataset of run {run_id} has manifest digest {digest} but the durable commitment is {commitment}; it was left untouched and not rebuilt, inspect and remove it to continue",
                    staged.display()
                )
                .into());
            }
            publication::Staging::publish_retained(staged, path)?;
            return Ok(());
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
        Err(e) => return Err(e.into()),
    }
    let chunk = rebuild()?;
    let digest = stage_final(path, run_id, &chunk)?;
    // This process just created the stage, so dropping it removes only that.
    let stage = publication::Staging::adopt(staged);
    if digest != commitment {
        drop(stage);
        return Err("rebuilt dataset does not match the durable commitment".into());
    }
    stage.publish(path)?;
    Ok(())
}

/// Attempt history of one task read back from a published dataset.
#[cfg(test)]
#[derive(Debug, PartialEq)]
pub(crate) struct TaskHistory {
    pub task_id: String,
    pub status: String,
    pub work: Option<u64>,
    /// `(attempt id, retry ordinal, status, spent evaluations)` in order.
    pub attempts: Vec<(String, u64, String, Option<u64>)>,
    /// `(pose id, attempt id)` of every retained pose.
    pub poses: Vec<(String, String)>,
}

/// Read a published canonical dataset through the strict reader.
#[cfg(test)]
pub(crate) fn read_histories(path: &Path) -> Vec<TaskHistory> {
    let chunk = canonical::read(super::reader::open(path).unwrap()).unwrap();
    chunk
        .tasks
        .iter()
        .map(|t| TaskHistory {
            task_id: t.record.task_id.clone(),
            status: format!("{:?}", t.record.status),
            work: t.record.work_evaluations,
            attempts: t
                .record
                .attempts
                .iter()
                .map(|a| {
                    (
                        a.attempt_id.clone(),
                        a.retry_ordinal,
                        format!("{:?}", a.status),
                        a.spent_evaluations,
                    )
                })
                .collect(),
            poses: chunk
                .poses
                .iter()
                .filter(|p| p.record.task_id == t.record.task_id)
                .map(|p| (p.record.pose_id.clone(), p.record.attempt_id.clone()))
                .collect(),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scratch::Scratch;
    use fd_core::result_schema::TorsionIdentity;

    fn rejected(prior: &[Option<u64>]) -> TaskRecord {
        TaskRecord {
            task_id: "t".into(),
            run_id: "r".into(),
            logical_ordinal: 0,
            operation: Operation::Screen,
            request_digest: "d".into(),
            execution_identity_id: None,
            status: TaskStatus::Rejected,
            error_code: Some("preparation_failed".into()),
            requested_modes: 1,
            retained_count: 0,
            work_evaluations: canonical_dock::attempts_work(&canonical_dock::prior_attempts(
                "t", prior,
            )),
            attempts: canonical_dock::prior_attempts("t", prior),
            rank_scopes: Vec::new(),
        }
    }

    fn expected(attempts: Vec<Option<u64>>) -> Expected<'static> {
        Expected {
            id: "t",
            ordinal: 0,
            completed: false,
            cancelled: false,
            kind: "preparation",
            modes_written: 0,
            attempts,
            preflight: (None, None),
        }
    }

    #[test]
    fn sealed_attempts_must_equal_the_journal_attempts() {
        let chunk = Chunk::default();
        // A rejection after a real interrupted attempt that itself proved no
        // work keeps the interrupted attempt only.
        let record = rejected(&[Some(5)]);
        assert!(check_attempts(&record, &chunk, &expected(vec![Some(5), Some(0)])).is_ok());
        assert_eq!(record.work_evaluations, Some(5));
        for journal in [
            vec![Some(5), None],             // unknown rejecting effort needs its own row
            vec![Some(5), Some(7)],          // positive rejecting effort needs its own row
            vec![Some(6), Some(0)],          // earlier effort changed
            vec![None, Some(0)],             // unknown journal effort recorded as known
            vec![Some(5)],                   // journal lost the rejecting attempt
            vec![Some(5), Some(0), Some(0)], // journal has an attempt the dataset lost
        ] {
            assert!(check_attempts(&record, &chunk, &expected(journal)).is_err());
        }
        // Unknown prior effort stays unknown, and the task total with it.
        let unknown = rejected(&[None]);
        assert_eq!(unknown.work_evaluations, None);
        assert!(check_attempts(&unknown, &chunk, &expected(vec![None, Some(0)])).is_ok());
        assert!(check_attempts(&unknown, &chunk, &expected(vec![Some(0), Some(0)])).is_err());
    }

    /// Seal the rejection a screen would write for `prior` + `current` effort
    /// and read it back against the journal those efforts form.
    fn rejection_roundtrip(
        kind: &'static str,
        prior: &[Option<u64>],
        current: Option<u64>,
    ) -> (TaskRecord, Expected<'static>) {
        let c = Collector::new(admitted(&[]));
        let mut t = terminal("/r", "/l", RequestedBox::Explicit([0.0; 6]));
        t.kind = kind;
        t.prior_attempts = prior.to_vec();
        t.evaluations_complete = current.is_some();
        t.search_evaluations = current.unwrap_or(0) as usize;
        let record = c.unresolved("run", &t).unwrap().record;
        let mut journal = prior.to_vec();
        journal.push(current);
        let mut e = expected(journal);
        e.id = "same";
        e.kind = kind;
        (record, e)
    }

    #[test]
    fn rejection_after_interrupted_attempts_keeps_exact_spent_work() {
        let chunk = Chunk::default();
        let ok = |kind, prior: &[Option<u64>], current, rows: usize, work: Option<u64>| {
            let (r, e) = rejection_roundtrip(kind, prior, current);
            assert_eq!(r.status, TaskStatus::Rejected);
            assert_eq!(r.attempts.len(), rows, "{prior:?}+{current:?}");
            assert_eq!(r.work_evaluations, work, "{prior:?}+{current:?}");
            assert!(
                check_attempts(&r, &chunk, &e).is_ok(),
                "{prior:?}+{current:?}"
            );
            (r, e)
        };
        for kind in ["preparation", "admission"] {
            // No prior attempt: task-level work only, as before.
            ok(kind, &[], None, 0, None);
            ok(kind, &[], Some(0), 0, Some(0));
            ok(kind, &[], Some(9), 0, Some(9));
            // Prior attempts: proven zero is omitted; anything else is a row.
            ok(kind, &[Some(5)], Some(0), 1, Some(5));
            let (r, _) = ok(kind, &[Some(5)], None, 2, None);
            assert_eq!(r.attempts[1].status, AttemptStatus::Failed);
            assert_eq!(r.attempts[1].retry_ordinal, 1);
            assert_eq!(r.attempts[1].attempt_id, rs::attempt_id("same", 1));
            assert_eq!(r.attempts[1].execution_identity_id, None);
            ok(kind, &[Some(5)], Some(7), 2, Some(12));
            // Unknown earlier effort absorbs the sum, even with a known row.
            ok(kind, &[None], Some(7), 2, None);
            ok(kind, &[Some(2), Some(3)], Some(4), 3, Some(9));
            // A checked-sum overflow is unknown, never wrapped or saturated.
            ok(kind, &[Some(u64::MAX)], Some(1), 2, None);
        }
        // Corruption is rejected by readback: attempt count, id and effort.
        let (r, e) = rejection_roundtrip("admission", &[Some(5)], Some(7));
        let bad = |f: &dyn Fn(&mut TaskRecord)| {
            let mut r = r.clone();
            f(&mut r);
            check_attempts(&r, &chunk, &e).is_err()
        };
        assert!(bad(&|r| {
            r.attempts.pop();
        }));
        assert!(bad(
            &|r| r.attempts[1].attempt_id = rs::attempt_id("same", 7)
        ));
        assert!(bad(&|r| r.attempts[1].spent_evaluations = Some(8)));
        assert!(bad(&|r| r.attempts[1].spent_evaluations = None));
        assert!(bad(&|r| r.attempts[0].spent_evaluations = Some(4)));
        assert!(bad(&|r| r.attempts[1].status = AttemptStatus::Succeeded));
        assert!(bad(&|r| r.work_evaluations = Some(5)));
        assert!(bad(&|r| r.work_evaluations = None));
        // A rejection never executed: no task or attempt execution identity.
        assert!(bad(
            &|r| r.execution_identity_id = Some("sha256:exec".into())
        ));
        assert!(bad(
            &|r| r.attempts[0].execution_identity_id = Some("sha256:exec".into())
        ));
        assert!(bad(
            &|r| r.attempts[1].execution_identity_id = Some("sha256:exec".into())
        ));
        let (r_task, e_task) = rejection_roundtrip("preparation", &[], Some(0));
        let mut fabricated = r_task;
        fabricated.execution_identity_id = Some("sha256:exec".into());
        assert!(check_attempts(&fabricated, &chunk, &e_task).is_err());
        // A dropped zero-effort journal tail still reads back as known work.
        let (r0, e0) = rejection_roundtrip("admission", &[Some(5)], Some(0));
        let mut extra = r0.clone();
        extra.attempts.push(r.attempts[1].clone());
        assert!(check_attempts(&extra, &chunk, &e0).is_err());
    }

    fn sealed(
        status: TaskStatus,
        attempts: &[(AttemptStatus, Option<u64>)],
        work: Option<u64>,
    ) -> TaskRecord {
        let mut r = rejected(&[]);
        r.status = status;
        r.work_evaluations = work;
        r.attempts = attempts
            .iter()
            .enumerate()
            .map(|(i, (status, spent))| AttemptRecord {
                attempt_id: rs::attempt_id("t", i as u64),
                retry_ordinal: i as u64,
                status: *status,
                spent_evaluations: *spent,
                execution_identity_id: None,
            })
            .collect();
        r
    }

    #[test]
    fn terminal_status_and_final_effort_are_bound_to_the_journal_kind() {
        use AttemptStatus::{Cancelled as AC, Failed, Succeeded};
        let chunk = Chunk::default();
        let check = |r: &TaskRecord, kind: &'static str, cancelled: bool, j: Vec<Option<u64>>| {
            let mut e = expected(j);
            e.kind = kind;
            e.cancelled = cancelled;
            check_attempts(r, &chunk, &e).is_ok()
        };
        // Valid terminals, with a known final effort and an unknown one.
        let failed = sealed(TaskStatus::ExecutionFailed, &[(Failed, Some(3))], Some(3));
        assert!(check(&failed, "search", false, vec![Some(3)]));
        let unknown = sealed(TaskStatus::ExecutionFailed, &[(Failed, None)], None);
        assert!(check(&unknown, "write", false, vec![None]));
        let cancel = sealed(TaskStatus::Cancelled, &[(AC, Some(0))], Some(0));
        assert!(check(&cancel, "search", true, vec![Some(0)]));
        let mut nvp = sealed(TaskStatus::NoValidPose, &[(Succeeded, Some(9))], Some(9));
        nvp.execution_identity_id =
            Some(canonical_dock::execution_identity("cpu", None, "pcg64-host-v1").unwrap());
        nvp.attempts[0].execution_identity_id = nvp.execution_identity_id.clone();
        assert!(check(&nvp, "no_valid_pose", false, vec![Some(9)]));
        // A rejection with no sealed attempt keeps truthful work only.
        let none = sealed(TaskStatus::Rejected, &[], None);
        assert!(check(&none, "admission", false, vec![None]));
        let zero = sealed(TaskStatus::Rejected, &[], Some(0));
        assert!(check(&zero, "preparation", false, vec![Some(0)]));
        assert!(!check(&zero, "admission", false, vec![None]));
        assert!(!check(&none, "admission", false, vec![Some(0)]));
        assert!(!check(&zero, "admission", false, vec![Some(4)]));
        assert!(!check(
            &sealed(TaskStatus::Rejected, &[], Some(4)),
            "admission",
            false,
            vec![None]
        ));
        // Unknown final effort must not become zero or any known value.
        let forged = sealed(TaskStatus::ExecutionFailed, &[(Failed, Some(0))], Some(0));
        assert!(!check(&forged, "write", false, vec![None]));
        // Known effort must not become unknown.
        assert!(!check(&unknown, "write", false, vec![Some(0)]));
        // Swapped or unsupported status for the journal's failure kind.
        let as_rejected = sealed(TaskStatus::Rejected, &[], Some(3));
        assert!(!check(&as_rejected, "search", false, vec![Some(3)]));
        let as_failed = sealed(TaskStatus::ExecutionFailed, &[(Failed, None)], None);
        assert!(!check(&as_failed, "preparation", false, vec![None]));
        assert!(!check(&failed, "search", true, vec![Some(3)]));
        assert!(!check(&failed, "mystery", false, vec![Some(3)]));
        // Wrong final attempt status.
        let wrong = sealed(
            TaskStatus::ExecutionFailed,
            &[(Succeeded, Some(3))],
            Some(3),
        );
        assert!(!check(&wrong, "search", false, vec![Some(3)]));
        // Wrong task total.
        let total = sealed(
            TaskStatus::ExecutionFailed,
            &[(Failed, Some(2)), (Failed, Some(3))],
            Some(4),
        );
        assert!(!check(&total, "search", false, vec![Some(2), Some(3)]));
    }

    #[test]
    fn actual_capacity_is_all_or_nothing() {
        let mut c = Collector::new(Admitted::default());
        let rec = InputSize::synthetic("rec", 1000, 1 << 20);
        let lig = InputSize::synthetic("lig", 50, 1 << 10);
        c.admit(&rec, &lig, 4).unwrap();
        // A finalized source that outgrew its preflight snapshot is refused
        // without changing the shared capacity.
        let huge = InputSize::synthetic("huge", MAX_CATALOG_ATOMS, 1 << 20);
        assert!(c.admit(&huge, &lig, 1).is_err());
        let too_many_poses = c.admit(&rec, &lig, usize::MAX);
        assert!(too_many_poses.is_err());
        c.admit(&rec, &lig, 4).unwrap();
        assert!(c.admit(&rec, &lig, MAX_POSE_ATOMS / 50).is_err());
    }

    #[test]
    fn checksum_free_manifest_over_different_coordinates_is_charged_twice() {
        let scratch = Scratch::new("fd-canon-screen-checksum-free-pair");
        let fixture_dir =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/pdb_complexes/3ptb");
        let (path_a, expected_a) =
            write_checksum_free_ligand(&fixture_dir, &scratch.0.join("a"), 0.0, 0);
        let (path_b, expected_b) =
            write_checksum_free_ligand(&fixture_dir, &scratch.0.join("b"), 0.5, 4096);
        let snap_a = fd_chem::molecule::load_prepared_files(&path_a).unwrap();
        let snap_b = fd_chem::molecule::load_prepared_files(&path_b).unwrap();
        assert_eq!(snap_a.manifest_bytes, snap_b.manifest_bytes);
        assert_ne!(snap_a.pdbqt_bytes, snap_b.pdbqt_bytes);

        // The former empty-PDBQT identity could not tell them apart.
        let blind = |s: &PreparedSnapshot| InputSize::new((&s.molecule, &s.manifest_bytes, &[]));
        assert_eq!(blind(&snap_a).digest(), blind(&snap_b).digest());

        let ver_a = VerifiedInput::from_snapshot(&snap_a);
        let ver_b = VerifiedInput::from_snapshot(&snap_b);
        let size_a = loaded_size((&snap_a.molecule, &snap_a.manifest_bytes, &ver_a)).unwrap();
        let size_b = loaded_size((&snap_b.molecule, &snap_b.manifest_bytes, &ver_b)).unwrap();
        assert_ne!(size_a.digest(), size_b.digest());
        assert_eq!(size_a.digest(), InputSize::from_snapshot(&snap_a).digest());
        assert_eq!(size_b.digest(), InputSize::from_snapshot(&snap_b).digest());
        assert_eq!(size_a.bytes(), expected_a);
        assert_eq!(size_b.bytes(), expected_b);
        assert!(size_b.bytes() > snap_b.manifest_bytes.len() + 64);

        // Mismatched metadata fails closed rather than mischarging another input.
        assert!(loaded_size((&snap_a.molecule, &snap_b.manifest_bytes, &ver_b)).is_err());

        // `InputSize::with_identity` keeps identity independent from byte count.
        let rec = InputSize::synthetic("rec", 100, MAX_INPUT_BYTES - expected_a - 100);
        let mut c = Collector::new(Admitted::default());
        c.admit(&rec, &size_a, 1).unwrap();
        assert!(c.admit(&rec, &size_b, 1).is_err());
    }

    fn write_checksum_free_ligand(
        fixture_dir: &Path,
        dest_dir: &Path,
        dx: f64,
        target_total_bytes: usize,
    ) -> (std::path::PathBuf, usize) {
        write_checksum_free_pair_member(
            fixture_dir,
            dest_dir,
            "ligand.fdmol",
            "ligand.pdbqt",
            dx,
            target_total_bytes,
        )
    }

    fn canonical_cpu_args(
        receptor: &Path,
        ligand: &Path,
        out_dir: &Path,
        box_path: &Path,
        dataset: &Path,
    ) -> crate::dock::DockArgs {
        use crate::dock::{
            BackendKind, BoxSpec, BudgetValue, CudaMappingKind, DockArgs, RmsdMetricKind,
            ScoringKind, SearchOptIns, SearchStrategyKind,
        };
        use fd_optim::mc_search::OptimizerVariant;
        use fd_scoring::{CpuThreadBudget, CpuThreadSource};

        DockArgs {
            receptor_path: receptor.to_string_lossy().into_owned(),
            ligand_path: ligand.to_string_lossy().into_owned(),
            out_dir: out_dir.to_string_lossy().into_owned(),
            box_spec: BoxSpec::JsonFile(box_path.to_string_lossy().into_owned()),
            backend: BackendKind::Cpu,
            cuda_mapping: CudaMappingKind::Auto,
            resident_mc: false,
            search_strategy: SearchStrategyKind::Mc,
            rmsd_metric: RmsdMetricKind::Direct,
            device_ordinal: 0,
            seed: 7,
            exhaustiveness: 1,
            num_modes: 1,
            mc_steps: BudgetValue::Explicit(1),
            local_evals: BudgetValue::Explicit(16),
            cpu_budget: CpuThreadBudget {
                threads: 1,
                source: CpuThreadSource::Explicit,
            },
            optimizer: OptimizerVariant::Opt00Bfgs,
            auto_optimizer: false,
            scoring: ScoringKind::Vina,
            spacing: 1.0,
            overwrite: true,
            opt_ins: SearchOptIns {
                parquet_dir: Some(dataset.to_path_buf()),
                canonical_results: true,
                ..SearchOptIns::default()
            },
        }
    }

    #[test]
    fn loaded_byte_cap_rolls_back_and_retains_distinct_checksum_free_conformers() {
        use crate::dock::{
            DockGrid, EnsemblePoses, PreparedDock, RefineDirectMode, RefinementSpend, TotalClock,
        };

        let scratch = Scratch::new("fd-canon-screen-bytecap");
        let root = &scratch.0;

        let fixture_dir =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/pdb_complexes/3ptb");
        let rec_path = fixture_dir.join("receptor.fdmol");
        let rec_snap = fd_chem::molecule::load_prepared_files(&rec_path).unwrap();
        let rec_bytes = rec_snap.manifest_bytes.len() + rec_snap.pdbqt_bytes.len();
        let box_path = fixture_dir.join("box.json");

        // Four ligands sharing byte-identical checksum-free `ligand.fdmol`:
        // - `a` (9 MiB): fits alongside the receptor (`rec_bytes + a <= 16 MiB`).
        // - `b` (`16 MiB + 1 - rec_bytes - a`): fits single-task `prepare`, exceeds
        //   the 16 MiB batch input cap by 1 byte, and must roll back cleanly.
        // - `c` (`16 MiB - rec_bytes - a`): reaches the exact 16 MiB cap only if
        //   `b` rolled back its bytes and conformer.
        // - `d` (unpadded): exceeds the now-full 16 MiB cap, proving `c` charged
        //   its actual loaded bytes up to `MAX_INPUT_BYTES`.
        let a_target = 9 * 1024 * 1024;
        let exact_remaining = MAX_INPUT_BYTES - rec_bytes - a_target;
        let (lig_a, a_bytes) =
            write_checksum_free_ligand(&fixture_dir, &root.join("a"), 0.0, a_target);
        let (lig_b, b_bytes) =
            write_checksum_free_ligand(&fixture_dir, &root.join("b"), 0.5, exact_remaining + 1);
        let (lig_c, c_bytes) =
            write_checksum_free_ligand(&fixture_dir, &root.join("c"), 1.0, exact_remaining);
        let (lig_d, _d_bytes) = write_checksum_free_ligand(&fixture_dir, &root.join("d"), 1.5, 0);
        assert_eq!(rec_bytes + a_bytes + b_bytes, MAX_INPUT_BYTES + 1);
        assert_eq!(rec_bytes + a_bytes + c_bytes, MAX_INPUT_BYTES);
        assert!(rec_bytes + b_bytes < MAX_INPUT_BYTES);

        let fdmol_a = std::fs::read(&lig_a).unwrap();
        assert_eq!(fdmol_a, std::fs::read(&lig_b).unwrap());
        assert_eq!(fdmol_a, std::fs::read(&lig_c).unwrap());
        assert_eq!(fdmol_a, std::fs::read(&lig_d).unwrap());

        let dataset = root.join("dataset");
        let preview =
            super::screen::Preview::new_canonical(dataset.clone(), Admitted::default()).unwrap();

        let make_cfg = |id: &str, lig: &Path| {
            let out_dir = root.join(format!("out-{id}"));
            std::fs::create_dir_all(&out_dir).unwrap();
            canonical_cpu_args(&rec_path, lig, &out_dir, &box_path, &dataset)
        };

        let prep_a = PreparedDock::prepare(&make_cfg("a", &lig_a)).unwrap();
        let prep_b = PreparedDock::prepare(&make_cfg("b", &lig_b)).unwrap();
        let prep_c = PreparedDock::prepare(&make_cfg("c", &lig_c)).unwrap();
        let prep_d = PreparedDock::prepare(&make_cfg("d", &lig_d)).unwrap();
        let grid = DockGrid::build_for_dock(&prep_a, None).unwrap();

        let finish_one = |ordinal: usize, id: &str, prep: &PreparedDock| {
            let run = prep.search(&grid, None, grid.charge).unwrap();
            let evals = run.total_evaluations();
            let mut spend = RefinementSpend::default();
            let res = super::screen::with_task(&preview, id, ordinal, &[], || {
                prep.finish_nodes_with_refinement_spend(
                    grid.nodes(),
                    run,
                    "hit",
                    TotalClock::Phases,
                    RefineDirectMode::Rescore,
                    None,
                    EnsemblePoses::Omit,
                    &mut spend,
                )
            });
            (res, evals, spend.direct_evaluations)
        };

        let (res_a, evals_a, direct_a) = finish_one(0, "t-a", &prep_a);
        res_a.expect("9 MiB task fits under 16 MiB");

        let (res_b, evals_b, direct_b) = finish_one(1, "t-b", &prep_b);
        let err_b = res_b
            .err()
            .expect("16 MiB + 1 input total must be rejected");
        assert!(
            err_b.1.contains("canonical screen capacity exceeded"),
            "{}",
            err_b.1
        );

        let (res_c, evals_c, direct_c) = finish_one(2, "t-c", &prep_c);
        res_c.expect("exact 16 MiB task must succeed after task b rolled back");

        let (res_d, evals_d, direct_d) = finish_one(3, "t-d", &prep_d);
        let err_d = res_d
            .err()
            .expect("any further distinct conformer over 16 MiB must be rejected");
        assert!(
            err_d.1.contains("canonical screen capacity exceeded"),
            "{}",
            err_d.1
        );

        let rec_str = rec_path.to_string_lossy().into_owned();
        let box_str = box_path.to_string_lossy().into_owned();
        let lig_strs = [
            lig_a.to_string_lossy().into_owned(),
            lig_b.to_string_lossy().into_owned(),
            lig_c.to_string_lossy().into_owned(),
            lig_d.to_string_lossy().into_owned(),
        ];
        let specs = [
            ("t-a", 0, true, "", evals_a, direct_a, &lig_strs[0]),
            ("t-b", 1, false, "write", evals_b, direct_b, &lig_strs[1]),
            ("t-c", 2, true, "", evals_c, direct_c, &lig_strs[2]),
            ("t-d", 3, false, "write", evals_d, direct_d, &lig_strs[3]),
        ];
        let terminals: Vec<_> = specs
            .iter()
            .map(
                |(id, ordinal, completed, kind, search_ev, direct_ev, lig_s)| Terminal {
                    id,
                    ordinal: *ordinal,
                    completed: *completed,
                    cancelled: false,
                    kind,
                    search_evaluations: *search_ev,
                    direct_evaluations: *direct_ev,
                    evaluations_complete: true,
                    prior_attempts: Vec::new(),
                    receptor_path: &rec_str,
                    ligand_path: lig_s,
                    requested_box: RequestedBox::Json(&box_str),
                    seed: 7,
                    requested_modes: 1,
                    policy: BTreeMap::new(),
                },
            )
            .collect();

        Arc::try_unwrap(preview)
            .ok()
            .expect("no active writers")
            .into_inner()
            .unwrap()
            .publish_canonical(&terminals)
            .unwrap();
        super::validate(&dataset).unwrap();
        let chunk = super::canonical::read(super::reader::open(&dataset).unwrap()).unwrap();

        // One receptor + one shared ligand topology, two distinct retained ligand
        // conformers (`a` and `c`), none leaked from rolled-back `b` or `d`.
        assert_eq!(chunk.molecules.len(), 2);
        assert_eq!(chunk.conformers.len(), 3);
        let lig_mol_id = &chunk
            .molecules
            .iter()
            .find(|m| m.identity.role == "ligand")
            .unwrap()
            .molecule_id;
        let lig_conformers: Vec<_> = chunk
            .conformers
            .iter()
            .filter(|c| &c.molecule_id == lig_mol_id)
            .collect();
        assert_eq!(lig_conformers.len(), 2);
        assert_ne!(
            lig_conformers[0].conformer_id,
            lig_conformers[1].conformer_id
        );
        assert_ne!(
            lig_conformers[0].coordinates_xyz,
            lig_conformers[1].coordinates_xyz
        );
        for (a_xyz, c_xyz) in lig_conformers[0]
            .coordinates_xyz
            .as_chunks::<3>()
            .0
            .iter()
            .zip(lig_conformers[1].coordinates_xyz.as_chunks::<3>().0)
        {
            assert!((c_xyz[0] - a_xyz[0] - 1.0).abs() < 1e-6);
            assert!((c_xyz[1] - a_xyz[1]).abs() < 1e-6);
            assert!((c_xyz[2] - a_xyz[2]).abs() < 1e-6);
        }

        let statuses: Vec<_> = chunk.tasks.iter().map(|t| t.record.status).collect();
        assert_eq!(
            statuses,
            [
                TaskStatus::Completed,
                TaskStatus::ExecutionFailed,
                TaskStatus::Completed,
                TaskStatus::ExecutionFailed,
            ]
        );
        assert_eq!(
            chunk.tasks[1].record.error_code.as_deref(),
            Some("result_write_failed")
        );
        assert_eq!(
            chunk.tasks[3].record.error_code.as_deref(),
            Some("result_write_failed")
        );
        assert_ne!(
            chunk.tasks[0].record.request_digest,
            chunk.tasks[2].record.request_digest,
            "distinct starting conformers sharing a checksum-free fdmol must not share a request_digest"
        );
    }

    fn write_checksum_free_pair_member(
        fixture_dir: &Path,
        dest_dir: &Path,
        fdmol_name: &str,
        pdbqt_name: &str,
        dx: f64,
        target_total_bytes: usize,
    ) -> (std::path::PathBuf, usize) {
        std::fs::create_dir_all(dest_dir).unwrap();
        let raw_manifest = std::fs::read_to_string(fixture_dir.join(fdmol_name)).unwrap();
        let mut manifest = String::with_capacity(raw_manifest.len());
        for line in raw_manifest.lines() {
            if !line.starts_with("input_sha256 ") {
                manifest.push_str(line);
                manifest.push('\n');
            }
        }
        assert!(!manifest.contains("input_sha256"));
        let fdmol_path = dest_dir.join(fdmol_name);
        std::fs::write(&fdmol_path, &manifest).unwrap();

        let raw_pdbqt = std::fs::read_to_string(fixture_dir.join(pdbqt_name)).unwrap();
        let mut pdbqt = String::with_capacity(
            target_total_bytes
                .saturating_sub(manifest.len())
                .max(raw_pdbqt.len())
                + 64,
        );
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
        let base_total = manifest.len() + pdbqt.len();
        if base_total < target_total_bytes {
            let mut remaining = target_total_bytes - base_total;
            let blank_line = format!("{}\n", " ".repeat(2047));
            while remaining >= blank_line.len() {
                pdbqt.push_str(&blank_line);
                remaining -= blank_line.len();
            }
            if remaining > 0 {
                pdbqt.push_str(&" ".repeat(remaining - 1));
                pdbqt.push('\n');
            }
        }
        std::fs::write(dest_dir.join(pdbqt_name), &pdbqt).unwrap();
        (fdmol_path, manifest.len() + pdbqt.len())
    }

    #[test]
    fn resolved_request_digest_distinguishes_checksum_free_coordinates_and_pdbqt_bytes() {
        use crate::dock::{
            DockGrid, EnsemblePoses, PreparedDock, RefineDirectMode, RefinementSpend, TotalClock,
        };

        let scratch = Scratch::new("fd-canon-screen-resolved-req-digest");
        let root = &scratch.0;
        let fixture_dir =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/pdb_complexes/3ptb");
        let box_path = fixture_dir.join("box.json");

        let (rec_a, _) = write_checksum_free_pair_member(
            &fixture_dir,
            &root.join("rec-a"),
            "receptor.fdmol",
            "receptor.pdbqt",
            0.0,
            0,
        );
        let (rec_b, _) = write_checksum_free_pair_member(
            &fixture_dir,
            &root.join("rec-b"),
            "receptor.fdmol",
            "receptor.pdbqt",
            0.5,
            0,
        );
        let (rec_a_moved, _) = write_checksum_free_pair_member(
            &fixture_dir,
            &root.join("moved/rec-a"),
            "receptor.fdmol",
            "receptor.pdbqt",
            0.0,
            0,
        );
        assert_eq!(
            std::fs::read(&rec_a).unwrap(),
            std::fs::read(&rec_b).unwrap()
        );

        let (lig_a, _) = write_checksum_free_ligand(&fixture_dir, &root.join("lig-a"), 0.0, 0);
        let (lig_b, _) = write_checksum_free_ligand(&fixture_dir, &root.join("lig-b"), 0.5, 0);
        // Same coordinates as `lig_a`, different trailing PDBQT bytes (changes `input_sha256` RNG).
        let (lig_a_padded, _) =
            write_checksum_free_ligand(&fixture_dir, &root.join("lig-a-pad"), 0.0, 4096);
        let (lig_a_moved, _) =
            write_checksum_free_ligand(&fixture_dir, &root.join("moved/lig-a"), 0.0, 0);
        assert_eq!(
            std::fs::read(&lig_a).unwrap(),
            std::fs::read(&lig_b).unwrap()
        );
        assert_eq!(
            std::fs::read(&lig_a).unwrap(),
            std::fs::read(&lig_a_padded).unwrap()
        );

        let run_single = |tag: &str, rec: &Path, lig: &Path| {
            let dataset = root.join(format!("ds-{tag}"));
            let preview =
                super::screen::Preview::new_canonical(dataset.clone(), Admitted::default())
                    .unwrap();
            let out_dir = root.join(format!("out-{tag}"));
            std::fs::create_dir_all(&out_dir).unwrap();
            let cfg = canonical_cpu_args(rec, lig, &out_dir, &box_path, &dataset);
            let prep = PreparedDock::prepare(&cfg).unwrap();
            let grid = DockGrid::build_for_dock(&prep, None).unwrap();
            let run = prep.search(&grid, None, grid.charge).unwrap();
            let evals = run.total_evaluations();
            let mut spend = RefinementSpend::default();
            super::screen::with_task(&preview, "same-task", 0, &[], || {
                prep.finish_nodes_with_refinement_spend(
                    grid.nodes(),
                    run,
                    "miss",
                    TotalClock::Phases,
                    RefineDirectMode::Rescore,
                    None,
                    EnsemblePoses::Omit,
                    &mut spend,
                )
            })
            .unwrap();
            let rec_s = rec.to_string_lossy().into_owned();
            let lig_s = lig.to_string_lossy().into_owned();
            let box_s = box_path.to_string_lossy().into_owned();
            let terminals = [Terminal {
                id: "same-task",
                ordinal: 0,
                completed: true,
                cancelled: false,
                kind: "",
                search_evaluations: evals,
                direct_evaluations: spend.direct_evaluations,
                evaluations_complete: true,
                prior_attempts: Vec::new(),
                receptor_path: &rec_s,
                ligand_path: &lig_s,
                requested_box: RequestedBox::Json(&box_s),
                seed: 7,
                requested_modes: 1,
                policy: BTreeMap::new(),
            }];
            Arc::try_unwrap(preview)
                .ok()
                .expect("no active writers")
                .into_inner()
                .unwrap()
                .publish_canonical(&terminals)
                .unwrap();
            super::canonical::read(super::reader::open(&dataset).unwrap()).unwrap()
        };

        let base = run_single("base", &rec_a, &lig_a);
        let shifted_lig = run_single("lig-b", &rec_a, &lig_b);
        let padded_lig = run_single("lig-pad", &rec_a, &lig_a_padded);
        let shifted_rec = run_single("rec-b", &rec_b, &lig_a);
        let moved = run_single("moved", &rec_a_moved, &lig_a_moved);

        let lig_conformer = |c: &Chunk| {
            let lig_mol = &c
                .molecules
                .iter()
                .find(|m| m.identity.role == "ligand")
                .unwrap()
                .molecule_id;
            c.conformers
                .iter()
                .find(|cf| &cf.molecule_id == lig_mol)
                .unwrap()
                .conformer_id
                .clone()
        };

        // Padded PDBQT with identical coordinates keeps the same ligand conformer ID
        // yet changes `input_sha256` (RNG `ligand_hash`), so its request digest must differ.
        assert_eq!(lig_conformer(&base), lig_conformer(&padded_lig));
        assert_ne!(lig_conformer(&base), lig_conformer(&shifted_lig));

        let d_base = &base.tasks[0].record.request_digest;
        assert_ne!(d_base, &shifted_lig.tasks[0].record.request_digest);
        assert_ne!(d_base, &padded_lig.tasks[0].record.request_digest);
        assert_ne!(d_base, &shifted_rec.tasks[0].record.request_digest);
        // Relocating identical bytes preserves the exact request digest.
        assert_eq!(d_base, &moved.tasks[0].record.request_digest);
    }

    fn terminal<'a>(
        receptor: &'a str,
        ligand: &'a str,
        requested_box: RequestedBox<'a>,
    ) -> Terminal<'a> {
        Terminal {
            id: "same",
            ordinal: 0,
            completed: false,
            cancelled: false,
            kind: "preparation",
            search_evaluations: 0,
            direct_evaluations: 0,
            evaluations_complete: false,
            prior_attempts: Vec::new(),
            receptor_path: receptor,
            ligand_path: ligand,
            requested_box,
            seed: 7,
            requested_modes: 1,
            policy: BTreeMap::new(),
        }
    }

    fn measured(digest: &str, atoms: usize, bonds: usize, subtree: usize) -> InputSize {
        InputSize::from_parts(
            digest.to_owned(),
            identity("fd-preview/frame", &[digest.as_bytes()]),
            [atoms * 64, atoms, bonds, bonds + 1, subtree],
        )
    }

    fn admitted(boxes: &[(&str, &str)]) -> Admitted {
        let mut a = Admitted::default();
        a.prepared
            .insert("/r".into(), Some(measured("sha256:rec", 40, 3, 2)));
        a.prepared
            .insert("/l".into(), Some(measured("sha256:lig", 12, 1, 0)));
        for (path, id) in boxes {
            a.boxes.insert((*path).into(), Some((*id).into()));
        }
        a
    }

    #[test]
    fn preparation_failure_after_full_preflight_keeps_request_evidence() {
        // Same failed request and inputs; only the verified box differs.
        let c = Collector::new(admitted(&[("/b1", "sha256:b1"), ("/b2", "sha256:b2")]));
        let d1 = c.unresolved_request_digest(&terminal("/r", "/l", RequestedBox::Json("/b1")));
        let d2 = c.unresolved_request_digest(&terminal("/r", "/l", RequestedBox::Json("/b2")));
        assert_ne!(d1, d2);
        let e = |v| c.unresolved_request_digest(&terminal("/r", "/l", RequestedBox::Explicit(v)));
        assert_ne!(
            e([0.0, 0.0, 0.0, 9.0, 9.0, 9.0]),
            e([0.0, 0.0, 0.0, 9.0, 9.0, 8.0])
        );
        // Unavailable evidence is an explicit marker, not the verified one.
        let missing = c.unresolved_request_digest(&terminal("/r", "/l", RequestedBox::Json("/x")));
        assert!(missing != d1 && missing != d2);
        // Other kinds bind identically: the failure kind never rewrites evidence.
        let mut other = terminal("/r", "/l", RequestedBox::Json("/b1"));
        other.kind = "search";
        assert_eq!(c.unresolved_request_digest(&other), d1);
    }

    #[test]
    fn unresolved_digest_binds_verified_identities_never_paths() {
        let mut a = admitted(&[("/b1", "sha256:b1")]);
        a.prepared
            .insert("/moved/r".into(), Some(measured("sha256:rec", 40, 3, 2)));
        a.boxes.insert("/moved/b".into(), Some("sha256:b1".into()));
        let c = Collector::new(a);
        let here = c.unresolved_request_digest(&terminal("/r", "/l", RequestedBox::Json("/b1")));
        let there = c.unresolved_request_digest(&terminal(
            "/moved/r",
            "/l",
            RequestedBox::Json("/moved/b"),
        ));
        assert_eq!(here, there);
    }

    #[test]
    fn box_identity_binds_values_not_paths() {
        assert_ne!(
            box_identity([0.0, 0.0, 0.0, 1.0, 1.0, 1.0]),
            box_identity([0.0, 0.0, 0.0, 1.0, 1.0, 2.0])
        );
        assert!(json_box_identity("/nonexistent/box.json").is_none());
    }

    #[test]
    fn cancelled_task_retains_one_cancelled_attempt_and_honors_effort_evidence() {
        let scratch = Scratch::new("fd-canon-screen-cancelled-effort");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&scratch.0).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o700);
        }
        let pid = std::process::id();
        let candidate = |n: u32| scratch.0.join(format!("collide-{pid}-{n}"));
        let existing = candidate(0);
        std::fs::create_dir(&existing).unwrap();
        let sentinel = existing.join("keep.txt");
        std::fs::write(&sentinel, b"intact").unwrap();
        let owned_path = {
            let inner = Scratch::new_in(&scratch.0, "collide");
            assert_eq!(inner.0, candidate(1));
            assert!(inner.0.is_dir());
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let mode = std::fs::metadata(&inner.0).unwrap().permissions().mode() & 0o777;
                assert_eq!(mode, 0o700);
            }
            inner.0.clone()
        };
        assert!(!owned_path.exists());
        assert_eq!(std::fs::read(&sentinel).unwrap(), b"intact");

        // Complete zero-work evidence publishes zero while incomplete accounting stays unknown.
        let mut known_zero = terminal("/r", "/l", RequestedBox::Json("/b1"));
        known_zero.id = "cancel-known-zero";
        known_zero.ordinal = 0;
        known_zero.cancelled = true;
        known_zero.kind = "";
        known_zero.search_evaluations = 0;
        known_zero.direct_evaluations = 0;
        known_zero.evaluations_complete = true;

        let mut unknown_zero = terminal("/r", "/l", RequestedBox::Json("/b1"));
        unknown_zero.id = "cancel-unknown-zero";
        unknown_zero.ordinal = 1;
        unknown_zero.cancelled = true;
        unknown_zero.kind = "search";
        unknown_zero.search_evaluations = 0;
        unknown_zero.direct_evaluations = 0;
        unknown_zero.evaluations_complete = false;

        let mut unknown_partial = terminal("/r", "/l", RequestedBox::Json("/b1"));
        unknown_partial.id = "cancel-unknown-partial";
        unknown_partial.ordinal = 2;
        unknown_partial.cancelled = true;
        unknown_partial.kind = "search";
        unknown_partial.search_evaluations = 19;
        unknown_partial.direct_evaluations = 2;
        unknown_partial.evaluations_complete = false;

        let dataset = scratch.0.join("dataset");
        Collector::new(admitted(&[("/b1", "sha256:b1")]))
            .publish(
                &dataset,
                "run-cancelled",
                &[known_zero, unknown_zero, unknown_partial],
            )
            .unwrap();
        super::validate(&dataset).unwrap();
        let chunk = super::canonical::read(super::reader::open(&dataset).unwrap()).unwrap();

        assert!(chunk.molecules.is_empty());
        assert!(chunk.conformers.is_empty());
        assert!(chunk.poses.is_empty());
        assert_eq!(chunk.tasks.len(), 3);

        for (task, expected_id, expected_work) in [
            (&chunk.tasks[0], "cancel-known-zero", Some(0)),
            (&chunk.tasks[1], "cancel-unknown-zero", None),
            (&chunk.tasks[2], "cancel-unknown-partial", None),
        ] {
            let rec = &task.record;
            assert_eq!(rec.task_id, expected_id);
            assert_eq!(rec.status, TaskStatus::Cancelled);
            assert_eq!(rec.error_code, None);
            assert_eq!(rec.retained_count, 0);
            assert_eq!(rec.execution_identity_id, None);
            assert_eq!(rec.work_evaluations, expected_work);
            assert!(rec.rank_scopes.is_empty());
            assert_eq!(rec.attempts.len(), 1);
            let attempt = &rec.attempts[0];
            assert_eq!(attempt.attempt_id, rs::attempt_id(expected_id, 0));
            assert_eq!(attempt.retry_ordinal, 0);
            assert_eq!(attempt.status, AttemptStatus::Cancelled);
            assert_eq!(attempt.spent_evaluations, expected_work);
            assert_eq!(attempt.execution_identity_id, None);
            assert_eq!(
                task.error_message.as_deref(),
                Some("task cancelled before a result was produced")
            );
        }

        let mut collector = Collector::new(admitted(&[("/b1", "sha256:b1")]));
        collector.make_durable();
        let preflight = (
            collector.preflight_size("/r"),
            collector.preflight_size("/l"),
        );
        for (tag, id, ordinal, complete, search_ev, direct_ev, final_spent, total_work) in [
            (
                "seal-known",
                "cancel-resumed-known",
                0,
                true,
                0,
                0,
                Some(0),
                Some(5),
            ),
            (
                "seal-unknown",
                "cancel-resumed-unknown",
                1,
                false,
                19,
                2,
                None,
                None,
            ),
        ] {
            let mut resumed = terminal("/r", "/l", RequestedBox::Json("/b1"));
            resumed.id = id;
            resumed.ordinal = ordinal;
            resumed.cancelled = true;
            resumed.kind = "cancelled";
            resumed.search_evaluations = search_ev;
            resumed.direct_evaluations = direct_ev;
            resumed.evaluations_complete = complete;
            resumed.prior_attempts = vec![Some(5)];
            let stage = scratch.0.join(tag);
            std::fs::create_dir(&stage).unwrap();
            assert_eq!(
                collector
                    .seal_task("run-cancelled", &stage, &resumed)
                    .unwrap(),
                None
            );
            let exp = Expected {
                id,
                ordinal,
                completed: false,
                cancelled: true,
                kind: "cancelled",
                modes_written: 0,
                attempts: vec![Some(5), final_spent],
                preflight: preflight.clone(),
            };
            let adopted = read_task(&stage, "run-cancelled", &exp, None).unwrap();
            let rec = &adopted.chunk.tasks[0].record;
            assert_eq!(rec.status, TaskStatus::Cancelled);
            assert_eq!(rec.work_evaluations, total_work);
            assert_eq!(rec.attempts.len(), 2);
            assert_eq!(rec.attempts[0].status, AttemptStatus::Failed);
            assert_eq!(rec.attempts[0].spent_evaluations, Some(5));
            assert_eq!(rec.attempts[1].status, AttemptStatus::Cancelled);
            assert_eq!(rec.attempts[1].spent_evaluations, final_spent);
            if !complete {
                let mut forged_exp = Expected {
                    attempts: vec![Some(5), Some(21)],
                    ..exp
                };
                assert!(read_task(&stage, "run-cancelled", &forged_exp, None).is_err());
                forged_exp.attempts = vec![Some(5), Some(0)];
                assert!(read_task(&stage, "run-cancelled", &forged_exp, None).is_err());
            }
        }
    }

    fn atom() -> fd_core::result_schema::AtomIdentity {
        fd_core::result_schema::AtomIdentity {
            element: "C".into(),
            atom_name: None,
            serial: None,
            formal_charge: None,
            partial_charge: Some(0.0),
            raw_type: "C".into(),
            isotope: None,
            h_state: "explicit".into(),
        }
    }

    /// Molecule row of `role` with `atoms` atoms, `bonds` known bonds (`None`
    /// is an unknown graph) and one torsion moving `subtree` atoms.
    fn molecule(
        role: &str,
        source: &str,
        atoms: usize,
        bonds: Option<usize>,
        subtree: usize,
    ) -> MoleculeRow {
        use fd_core::result_schema::{BondIdentity, MoleculeIdentity, TorsionIdentity};
        let bonds = bonds.map(|n| {
            let rigid: Vec<_> = (0..atoms as u64)
                .filter(|&i| i == 0 || i > subtree as u64)
                .collect();
            // The moving component connects to the rigid graph only at 0--1.
            let moving = (subtree > 0)
                .then_some((0, 1))
                .into_iter()
                .chain((2..=subtree as u64).map(|i| (1, i)));
            let rigid_edges = rigid
                .iter()
                .enumerate()
                .flat_map(|(i, &a)| rigid[i + 1..].iter().map(move |&b| (a, b)));
            moving
                .chain(rigid_edges)
                .take(n)
                .map(|(a, b)| BondIdentity {
                    atom_a: a,
                    atom_b: b,
                    order: "single".into(),
                    stereo: None,
                })
                .collect()
        });
        let torsions = Some(if subtree == 0 {
            Vec::new()
        } else {
            vec![TorsionIdentity {
                parent_atom: 0,
                child_atom: 1,
                moving_atoms: (1..=subtree as u64).collect(),
            }]
        });
        MoleculeRow::new(
            MoleculeIdentity {
                role: role.into(),
                prepared_schema: "fdmol-v1".into(),
                chemical_state_id: format!("state-{role}-{atoms}"),
                net_charge: None,
                hydrogen_policy: "explicit".into(),
                bond_source: if bonds.is_some() {
                    "authoritative-graph"
                } else {
                    "unknown"
                }
                .into(),
                atoms: vec![atom(); atoms],
                bonds,
                torsions,
            },
            source,
            "test",
        )
        .unwrap()
    }

    fn pair_chunk(rec: (usize, Option<usize>, usize), lig: (usize, Option<usize>, usize)) -> Chunk {
        pair_chunk_from(("sha256:rec", "sha256:lig"), rec, lig)
    }

    /// Rows whose catalog sources are `sources` and whose conformers sit in
    /// the receptor frame, as the writer builds them.
    fn pair_chunk_from(
        sources: (&str, &str),
        rec: (usize, Option<usize>, usize),
        lig: (usize, Option<usize>, usize),
    ) -> Chunk {
        let molecules = vec![
            molecule("receptor", sources.0, rec.0, rec.1, rec.2),
            molecule("ligand", sources.1, lig.0, lig.1, lig.2),
        ];
        let frame = format!("receptor-frame:{}", sources.0);
        let conformers = molecules
            .iter()
            .map(|m| {
                ConformerRow::new(
                    &m.molecule_id,
                    &frame,
                    vec![0.0; 3 * m.identity.atoms.len()],
                    &m.source_sha256,
                )
                .unwrap()
            })
            .collect();
        Chunk {
            molecules,
            conformers,
            ..Chunk::default()
        }
    }

    fn captured_expected(pre: &(InputSize, InputSize)) -> Expected<'static> {
        let mut e = expected(vec![Some(1)]);
        e.completed = true;
        e.preflight = (Some(pre.0.clone()), Some(pre.1.clone()));
        e
    }

    fn with_count(size: &InputSize, index: usize, value: usize) -> InputSize {
        let (digest, frame, mut counts) = size.parts();
        counts[index] = value;
        InputSize::from_parts(digest.to_owned(), frame.to_owned(), counts)
    }

    #[test]
    fn sealed_sizes_must_equal_the_preflight_measurement_by_role() {
        let rec = measured("sha256:rec", 5, 4, 2);
        let lig = measured("sha256:lig", 3, 2, 1);
        let pre = (rec.clone(), lig.clone());
        let chunk = pair_chunk((5, Some(4), 2), (3, Some(2), 1));
        let e = captured_expected(&pre);
        check_sizes(&chunk, &pre, &e).unwrap();

        // Any forged field of either role differs from the measurement.
        for index in 0..5 {
            let (_, _, counts) = rec.parts();
            for forged in [
                (with_count(&rec, index, counts[index] + 1), lig.clone()),
                (rec.clone(), with_count(&lig, index, 0)),
            ] {
                assert!(check_sizes(&chunk, &forged, &e).is_err(), "count {index}");
            }
        }
        let (digest, frame, counts) = rec.parts();
        let other_digest = InputSize::from_parts("sha256:x".into(), frame.into(), counts);
        let other_frame = InputSize::from_parts(digest.into(), "frame:x".into(), counts);
        for forged in [other_digest, other_frame] {
            assert!(check_sizes(&chunk, &(forged, lig.clone()), &e).is_err());
        }

        // A measurement that agrees with a forged seal but not the rows.
        for rows in [
            pair_chunk((6, Some(4), 2), (3, Some(2), 1)),
            pair_chunk((5, Some(5), 2), (3, Some(2), 1)),
            pair_chunk((5, Some(4), 3), (3, Some(2), 1)),
            pair_chunk((5, Some(4), 2), (3, Some(2), 0)),
        ] {
            assert!(check_sizes(&rows, &pre, &e).is_err());
        }
        let mut rows = pair_chunk((5, Some(4), 2), (3, Some(2), 1));
        rows.conformers[1].atom_count = 4;
        assert!(check_sizes(&rows, &pre, &e).is_err());
        rows.conformers.pop();
        assert!(check_sizes(&rows, &pre, &e).is_err());
    }

    #[test]
    fn same_count_foreign_sources_and_frames_are_rejected() {
        let rec = measured("sha256:rec", 5, 4, 2);
        let lig = measured("sha256:lig", 3, 2, 1);
        let pre = (rec, lig);
        let e = captured_expected(&pre);
        let (r, l) = ((5, Some(4), 2), (3, Some(2), 1));
        check_sizes(&pair_chunk(r, l), &pre, &e).unwrap();
        // A self-consistent row set of the same counts from foreign sources.
        for sources in [
            ("sha256:foreign", "sha256:lig"),
            ("sha256:rec", "sha256:foreign"),
        ] {
            assert!(check_sizes(&pair_chunk_from(sources, r, l), &pre, &e).is_err());
        }
        // Conformer provenance and frame bindings.
        let mut rows = pair_chunk(r, l);
        rows.conformers[1].source_digest = "sha256:rec".into();
        assert!(check_sizes(&rows, &pre, &e).is_err());
        for index in 0..2 {
            let mut rows = pair_chunk(r, l);
            let c = &rows.conformers[index];
            rows.conformers[index] = ConformerRow::new(
                &c.molecule_id,
                "receptor-frame:sha256:foreign",
                c.coordinates_xyz.clone(),
                &c.source_digest,
            )
            .unwrap();
            assert!(check_sizes(&rows, &pre, &e).is_err(), "frame {index}");
        }
    }

    #[test]
    fn unknown_graphs_and_equal_sized_graphs_are_valid_but_role_swaps_are_not() {
        // Equal atom counts never make the roles interchangeable.
        let rec = measured("sha256:rec", 4, 4, 1);
        let lig = measured("sha256:lig", 4, 2, 1);
        let pre = (rec.clone(), lig.clone());
        let chunk = pair_chunk((4, Some(4), 1), (4, Some(2), 1));
        check_sizes(&chunk, &pre, &captured_expected(&pre)).unwrap();
        // Honest equal counts with different graphs.
        let same = (measured("sha256:a", 4, 2, 1), measured("sha256:b", 4, 2, 1));
        check_sizes(
            &pair_chunk_from(("sha256:a", "sha256:b"), (4, Some(2), 1), (4, Some(2), 1)),
            &same,
            &captured_expected(&same),
        )
        .unwrap();
        // Swapped roles fail both against the preflight and the rows.
        let swapped = (lig.clone(), rec.clone());
        assert!(check_sizes(&chunk, &swapped, &captured_expected(&pre)).is_err());
        assert!(check_sizes(&chunk, &swapped, &captured_expected(&swapped)).is_err());
        assert!(check_sizes(&chunk, &swapped, &captured_expected(&swapped)).is_err());
    }

    #[test]
    fn captured_rows_need_the_authoritative_bond_and_torsion_catalog() {
        let rec = measured("sha256:rec", 4, 4, 1);
        let lig = measured("sha256:lig", 4, 2, 0);
        let pre = (rec, lig);
        let e = captured_expected(&pre);
        let good = || pair_chunk((4, Some(4), 1), (4, Some(2), 0));
        check_sizes(&good(), &pre, &e).unwrap();
        // An honest torsion-free ligand has exactly empty torsions.
        let mut rows = good();
        rows.molecules[1].identity.torsions = Some(Vec::new());
        check_sizes(&rows, &pre, &e).unwrap();

        // Erased or changed catalogs of either role are not evidence.
        type Mutation = (&'static str, fn(&mut MoleculeRow));
        let mutations: [Mutation; 6] = [
            ("bonds erased", |m| m.identity.bonds = None),
            ("torsions erased", |m| m.identity.torsions = None),
            ("unknown source", |m| {
                m.identity.bond_source = "unknown".into()
            }),
            ("foreign source", |m| m.identity.bond_source = "test".into()),
            ("bond dropped", |m| {
                m.identity.bonds.as_mut().unwrap().pop();
            }),
            ("torsion changed", |m| {
                m.identity.torsions.as_mut().unwrap().clear()
            }),
        ];
        for (name, mutate) in mutations {
            for index in 0..2 {
                let mut rows = good();
                mutate(&mut rows.molecules[index]);
                let ligand_empty = index == 1 && name == "torsion changed";
                // A ligand measured with subtree 0 stays honest when emptied.
                if ligand_empty {
                    continue;
                }
                assert!(check_sizes(&rows, &pre, &e).is_err(), "{name} role {index}");
            }
        }
        // A torsion list summing past the measured subtree total is rejected.
        let mut rows = good();
        let t = rows.molecules[0].identity.torsions.as_mut().unwrap();
        t[0].moving_atoms = vec![0];
        t.push(t[0].clone());
        assert!(check_sizes(&rows, &pre, &e).is_err());

        // Torsions must be real prepared branches: a zero-member torsion can
        // not hide beside the true one, nor swap the child for the parent.
        type Torsions = fn(&mut Vec<TorsionIdentity>);
        let bad: [(&str, Torsions); 4] = [
            ("empty extra torsion", |t| {
                t.push(TorsionIdentity {
                    parent_atom: 0,
                    child_atom: 2,
                    moving_atoms: Vec::new(),
                })
            }),
            ("child missing", |t| t[0].moving_atoms = vec![2]),
            ("parent moves", |t| t[0].moving_atoms = vec![0]),
            ("empty only", |t| t[0].moving_atoms.clear()),
        ];
        for (name, mutate) in bad {
            let mut rows = good();
            mutate(rows.molecules[0].identity.torsions.as_mut().unwrap());
            assert!(check_sizes(&rows, &pre, &e).is_err(), "{name}");
        }
        // A zero-subtree ligand with a degenerate torsion is not Some(empty).
        let mut rows = good();
        rows.molecules[1].identity.torsions = Some(vec![TorsionIdentity {
            parent_atom: 0,
            child_atom: 1,
            moving_atoms: Vec::new(),
        }]);
        assert!(check_sizes(&rows, &pre, &e).is_err());
    }

    #[test]
    fn prepared_topology_checks_nested_components_without_rescanning_rigid_atoms() {
        let bond = |a, b| rs::BondIdentity {
            atom_a: a,
            atom_b: b,
            order: "single".into(),
            stereo: None,
        };
        let joint = |parent, child, moving| TorsionIdentity {
            parent_atom: parent,
            child_atom: child,
            moving_atoms: moving,
        };
        let bonds = vec![bond(0, 1), bond(1, 2), bond(2, 3), bond(1, 4)];
        let good = vec![joint(0, 1, vec![1, 2, 3, 4]), joint(1, 2, vec![2, 3])];
        assert!(check_prepared_torsions(5, &bonds, &good, 6));
        let mut reversed = good.clone();
        reversed.reverse();
        assert!(!check_prepared_torsions(5, &bonds, &reversed, 6));
        let mut wrong = good.clone();
        wrong[1].moving_atoms = vec![2, 4]; // Same count, wrong connected component.
        assert!(!check_prepared_torsions(5, &bonds, &wrong, 6));
        let mut cycle = bonds;
        cycle.push(bond(0, 3));
        assert!(!check_prepared_torsions(5, &cycle, &good, 6));

        // Many tiny child components on one large rigid component: only one
        // rigid-graph pass is needed, with 256 moving members in total.
        let rigid = 20_000u64;
        let leaves = 256u64;
        let bonds: Vec<_> = (1..rigid)
            .map(|a| bond(a - 1, a))
            .chain((rigid..rigid + leaves).map(|a| bond(0, a)))
            .collect();
        let torsions: Vec<_> = (rigid..rigid + leaves)
            .map(|a| joint(0, a, vec![a]))
            .collect();
        assert!(check_prepared_torsions(
            (rigid + leaves) as usize,
            &bonds,
            &torsions,
            leaves as usize,
        ));
    }

    #[test]
    fn captured_tasks_need_both_measured_preflight_inputs() {
        let rec = measured("sha256:rec", 5, 4, 2);
        let lig = measured("sha256:lig", 3, 2, 1);
        let pre = (rec.clone(), lig.clone());
        let chunk = pair_chunk((5, Some(4), 2), (3, Some(2), 1));
        for absent in [
            (None, None),
            (Some(rec.clone()), None),
            (None, Some(lig.clone())),
        ] {
            let mut e = captured_expected(&pre);
            e.preflight = absent;
            assert!(check_sizes(&chunk, &pre, &e).is_err());
        }
    }

    #[test]
    fn finalized_inputs_must_be_the_measured_preflight_inputs() {
        let c = Collector::new(admitted(&[]));
        let t = terminal("/r", "/l", RequestedBox::Explicit([0.0; 6]));
        let rec = measured("sha256:rec", 40, 3, 2);
        let lig = measured("sha256:lig", 12, 1, 0);
        c.bind_preflight(&t, &(rec.clone(), lig.clone())).unwrap();
        // Swapped roles, a changed byte count or an unmeasured path all fail.
        assert!(c.bind_preflight(&t, &(lig.clone(), rec.clone())).is_err());
        assert!(c
            .bind_preflight(&t, &(with_count(&rec, 0, 1), lig.clone()))
            .is_err());
        let t = terminal("/r", "/unmeasured", RequestedBox::Explicit([0.0; 6]));
        assert!(c.bind_preflight(&t, &(rec, lig)).is_err());
    }

    #[test]
    fn canonical_capture_rejects_custom_pose_selection_before_retaining_rows() {
        use super::canonical_dock::tests::{load_fixture_pair, run_record};
        let ((rec, rec_ver), (lig, lig_ver)) = load_fixture_pair();
        let mut run = run_record(7, lig.molecule.atoms.len(), 1);
        run.opt_ins.pose_selection.energy_window_kcal_mol = Some(0.0);
        let mut collector = Collector::new(Admitted::default());
        let err = collector
            .capture(
                "run",
                "task",
                0,
                &[],
                &run,
                "vina",
                (&rec.molecule, &rec.manifest_bytes, &rec_ver),
                (&lig.molecule, &lig.manifest_bytes, &lig_ver),
            )
            .unwrap_err();
        assert!(err.to_string().contains("--energy-window"));
        assert!(collector.tasks.is_empty() && collector.pending.is_empty());
    }

    fn real_sealed_task(
        poses: usize,
        prior: &[Option<u64>],
    ) -> (Scratch, Expected<'static>, (InputSize, InputSize), Chunk) {
        use super::canonical_dock::tests::{load_fixture_pair, run_record};
        let kind = if poses > 0 { "" } else { "no_valid_pose" };
        let scratch = Scratch::new(&format!("fd-canon-screen-real-readback-{poses}"));
        let ((rec, rec_ver), (lig, lig_ver)) = load_fixture_pair();
        let sizes = (
            loaded_size((&rec.molecule, &rec.manifest_bytes, &rec_ver)).unwrap(),
            loaded_size((&lig.molecule, &lig.manifest_bytes, &lig_ver)).unwrap(),
        );
        let mut admitted = Admitted::default();
        admitted.prepared.insert("/r".into(), Some(sizes.0.clone()));
        admitted.prepared.insert("/l".into(), Some(sizes.1.clone()));
        let run = run_record(7, lig.molecule.atoms.len(), poses);
        let mut collector = Collector::new(admitted);
        collector.make_durable();
        collector
            .capture(
                "run",
                "task",
                0,
                prior,
                &run,
                "vina",
                (&rec.molecule, &rec.manifest_bytes, &rec_ver),
                (&lig.molecule, &lig.manifest_bytes, &lig_ver),
            )
            .unwrap();
        let mut t = terminal("/r", "/l", RequestedBox::Explicit([0.0; 6]));
        t.id = "task";
        t.completed = poses > 0;
        t.kind = kind;
        t.prior_attempts = prior.to_vec();
        let sealed_sizes = collector
            .seal_task("run", &scratch.0, &t)
            .unwrap()
            .expect("captured task carries measured sizes");
        let mut e = captured_expected(&sizes);
        e.id = "task";
        e.completed = poses > 0;
        e.kind = kind;
        e.modes_written = poses;
        e.attempts = prior.iter().copied().chain([Some(107)]).collect();
        assert_eq!(sealed_sizes, sizes);
        let adopted = read_task(&scratch.0, "run", &e, Some(sealed_sizes)).unwrap();
        (scratch, e, sizes, adopted.chunk)
    }

    fn read_sealed(dir: &Path) -> Chunk {
        canonical::read(reader::open(&dir.join(TASK_DATASET_DIR)).unwrap()).unwrap()
    }

    /// Write a fresh dataset with content IDs and file digests intact, and
    /// prove the rejection belongs to journal reconciliation after decoding.
    fn assert_sealed_rejection(
        chunk: &Chunk,
        expected: &Expected<'_>,
        sizes: &(InputSize, InputSize),
        message: &str,
    ) {
        let scratch = Scratch::new("fd-canon-screen-forged-seal");
        let dataset = scratch.0.join(TASK_DATASET_DIR);
        canonical::write(&dataset, "run", chunk).unwrap();
        assert_eq!(
            reader::manifest_sha256(&dataset).unwrap(),
            sha256_hex(&fs::read(dataset.join("manifest.json")).unwrap())
        );
        // The strict generic reader checks identities, FKs and file digests.
        read_sealed(&scratch.0);
        let error = read_task(&scratch.0, "run", expected, Some(sizes.clone()))
            .err()
            .expect("schema-valid forgery must fail journal reconciliation");
        assert_eq!(error.to_string(), message);
    }

    /// Refresh the content identities affected by a catalog forgery, including
    /// pose references, so generic integrity checks cannot mask the regression.
    fn reidentify_ligand(chunk: &mut Chunk) {
        let row = chunk
            .molecules
            .iter_mut()
            .find(|m| m.identity.role == "ligand")
            .unwrap();
        let old_molecule = row.molecule_id.clone();
        row.molecule_id = rs::molecule_id(&row.identity).unwrap();
        assert_ne!(old_molecule, row.molecule_id);
        for c in &mut chunk.conformers {
            if c.molecule_id != old_molecule {
                continue;
            }
            c.molecule_id = row.molecule_id.clone();
            let old_conformer = c.conformer_id.clone();
            c.conformer_id = rs::conformer_id(
                &c.molecule_id,
                &c.frame_id,
                c.atom_count,
                &c.coordinates_xyz,
            )
            .unwrap();
            for p in &mut chunk.poses {
                if p.record.ligand_conformer_id == old_conformer {
                    p.record.ligand_conformer_id = c.conformer_id.clone();
                }
            }
        }
    }

    #[test]
    fn sealed_real_fixture_rejects_nonbonded_axis_and_same_count_wrong_component() {
        for poses in [2, 0] {
            let (_original, e, sizes, honest) = real_sealed_task(poses, &[]);
            for wrong_axis in [true, false] {
                let mut forged = honest.clone();
                let ligand = forged
                    .molecules
                    .iter_mut()
                    .find(|m| m.identity.role == "ligand")
                    .unwrap();
                let index = |serial| {
                    ligand
                        .identity
                        .atoms
                        .iter()
                        .position(|a| a.serial == Some(serial))
                        .unwrap() as u64
                };
                let (parent, child, nonbonded, outside) = (index(1), index(7), index(2), index(6));
                let t = &mut ligand.identity.torsions.as_mut().unwrap()[0];
                assert_eq!((t.parent_atom, t.child_atom), (parent, child));
                let moving = t.moving_atoms.clone();
                if wrong_axis {
                    assert!(!ligand
                        .identity
                        .bonds
                        .as_ref()
                        .unwrap()
                        .iter()
                        .any(|b| (b.atom_a == nonbonded && b.atom_b == child)
                            || (b.atom_a == child && b.atom_b == nonbonded)));
                    // Serial 1 -> 2, keeping child 7 and its exact moving list.
                    t.parent_atom = nonbonded;
                    assert_eq!(t.moving_atoms, moving);
                } else {
                    assert!(!moving.contains(&outside));
                    *t.moving_atoms.last_mut().unwrap() = outside;
                    t.moving_atoms.sort_unstable();
                    assert_ne!(t.moving_atoms, moving);
                }
                assert_eq!(t.child_atom, child);
                assert_eq!(t.moving_atoms.len(), moving.len());
                assert!(t.moving_atoms.contains(&child));
                reidentify_ligand(&mut forged);
                assert_sealed_rejection(
                    &forged,
                    &e,
                    &sizes,
                    "sealed input evidence disagrees with the dataset rows",
                );
            }
        }
    }

    #[test]
    fn sealed_real_fixture_rejects_execution_on_every_prior_interrupted_attempt() {
        let fake = rs::execution_identity(&rs::ObservedExecution {
            backend: "cpu".into(),
            device_name: None,
            driver_version: None,
            kernel_digest: None,
            binary_version: env!("CARGO_PKG_VERSION").into(),
            observed_precision: rs::Precision::Fp64,
            rng_policy: "fabricated-policy".into(),
        })
        .unwrap();
        let prior = [Some(5), None, Some(0)];
        for poses in [2, 0] {
            let (_original, e, sizes, honest) = real_sealed_task(poses, &prior);
            let task = &honest.tasks[0].record;
            let observed =
                canonical_dock::execution_identity("cpu", None, "pcg64-host-v1").unwrap();
            assert_eq!(
                task.execution_identity_id.as_deref(),
                Some(observed.as_str())
            );
            assert_eq!(
                task.attempts.last().unwrap().execution_identity_id,
                task.execution_identity_id
            );
            assert_eq!(task.work_evaluations, None); // Unknown prior work stays unknown.
            assert_ne!(observed, fake);
            for (index, spent) in prior.iter().enumerate() {
                assert!(task.attempts[index].execution_identity_id.is_none());
                assert_eq!(&task.attempts[index].spent_evaluations, spent);
                let mut forged = honest.clone();
                forged.tasks[0].record.attempts[index].execution_identity_id = Some(fake.clone());
                assert_sealed_rejection(
                    &forged,
                    &e,
                    &sizes,
                    "sealed task attempts disagree with the journal",
                );
            }
            // Even a matching task/final pair must be the writer's identity.
            for (task_fake, final_fake) in [(true, false), (false, true), (true, true)] {
                let mut forged = honest.clone();
                let record = &mut forged.tasks[0].record;
                if task_fake {
                    record.execution_identity_id = Some(fake.clone());
                }
                if final_fake {
                    record.attempts.last_mut().unwrap().execution_identity_id = Some(fake.clone());
                }
                assert_sealed_rejection(
                    &forged,
                    &e,
                    &sizes,
                    "sealed task attempts disagree with the journal",
                );
            }
        }
    }

    /// Capture, seal and read back a real 3ptb run through the production
    /// helpers, then forge the sealed catalog: honest rows pass, any erased or
    /// swapped graph or torsion evidence fails the same readback gate.
    #[test]
    fn real_fixture_captured_tasks_seal_read_back_and_reject_forged_catalogs() {
        for poses in [2, 0] {
            let (_scratch, e, sizes, chunk) = real_sealed_task(poses, &[]);
            assert_eq!(chunk.poses.len(), poses);
            for row in &chunk.molecules {
                // The real prepared lane records the full catalog.
                assert_eq!(row.identity.bond_source, "authoritative-graph");
            }
            check_sizes(&chunk, &sizes, &e).unwrap();
            type Forge = (&'static str, fn(&mut MoleculeRow));
            let forges: [Forge; 4] = [
                ("bonds erased", |m| m.identity.bonds = None),
                ("torsions erased", |m| m.identity.torsions = None),
                ("source unknown", |m| {
                    m.identity.bond_source = "unknown".into()
                }),
                ("bond dropped", |m| {
                    m.identity.bonds.as_mut().unwrap().pop();
                }),
            ];
            for (name, forge) in forges {
                for role in ["receptor", "ligand"] {
                    let mut forged = chunk.clone();
                    let row = forged
                        .molecules
                        .iter_mut()
                        .find(|m| m.identity.role == role)
                        .unwrap();
                    forge(row);
                    assert!(
                        check_sizes(&forged, &sizes, &e).is_err(),
                        "{name} {role} poses={poses}"
                    );
                }
            }
            // A torsion of the real ligand losing its moving subtree is caught.
            let mut forged = chunk.clone();
            let ligand = forged
                .molecules
                .iter_mut()
                .find(|m| m.identity.role == "ligand")
                .unwrap();
            if let Some(torsion) = ligand
                .identity
                .torsions
                .as_mut()
                .and_then(|t| t.first_mut())
            {
                torsion.moving_atoms.clear();
                assert!(check_sizes(&forged, &sizes, &e).is_err(), "emptied torsion");
            }
        }
    }

    #[test]
    fn read_task_binds_error_code_and_zero_modes_on_non_completed_terminals() {
        let (nvp_dir, mut nvp_exp, nvp_sizes, _) = real_sealed_task(0, &[]);
        nvp_exp.modes_written = 1;
        assert!(read_task(&nvp_dir.0, "run", &nvp_exp, Some(nvp_sizes)).is_err());

        let scratch = Scratch::new("fd-canon-screen-unresolved-bind");
        let mut collector = Collector::new(admitted(&[]));
        collector.make_durable();
        for (tag, kind, wrong_kind) in [
            ("prep", "preparation", "admission"),
            ("search", "search", "write"),
        ] {
            let stage = scratch.0.join(tag);
            std::fs::create_dir(&stage).unwrap();
            let mut t = terminal("/r", "/l", RequestedBox::Explicit([0.0; 6]));
            t.kind = kind;
            t.evaluations_complete = true;
            assert_eq!(collector.seal_task("run", &stage, &t).unwrap(), None);

            let mut exp = expected(vec![Some(0)]);
            exp.id = "same";
            exp.kind = kind;
            read_task(&stage, "run", &exp, None).unwrap();

            exp.kind = wrong_kind;
            assert!(read_task(&stage, "run", &exp, None).is_err());

            exp.kind = kind;
            exp.modes_written = 1;
            assert!(read_task(&stage, "run", &exp, None).is_err());
        }
    }

    #[cfg(target_os = "linux")]
    fn listing(dir: &Path) -> Vec<String> {
        let mut names: Vec<String> = std::fs::read_dir(dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        names
    }

    #[cfg(target_os = "linux")]
    fn no_rebuild() -> Result<Chunk> {
        panic!("an unproven stage must be refused before any rebuild")
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn final_stage_rejects_unsafe_run_ids_before_any_filesystem_operation() {
        let scratch = Scratch::new("fd-canon-screen-unsafe-id");
        let parent = &scratch.0;
        let nested = parent.join(".fd-stage-a").join("b");
        std::fs::create_dir_all(&nested).unwrap();
        std::fs::write(nested.join("keep"), b"unrelated").unwrap();
        let chunk = super::super::canonical_codec::fixture::chunk();
        let dest = parent.join("ds");
        for bad in ["a/b", "", "../x", "a/../../b"] {
            assert!(stage_final(&dest, bad, &chunk).is_err(), "{bad}");
            assert!(adopt_final(&dest, bad, &"0".repeat(64), no_rebuild).is_err());
        }
        assert_eq!(std::fs::read(nested.join("keep")).unwrap(), b"unrelated");
        assert_eq!(listing(parent), [".fd-stage-a"]);
        assert_eq!(listing(&nested), ["keep"]);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn final_stage_refuses_unproven_entries_untouched_and_keeps_same_run_recovery() {
        use super::super::canonical_codec::fixture::{chunk as fixture, RUN};
        let scratch = Scratch::new("fd-canon-screen-ownership");
        let root = &scratch.0;
        let chunk = fixture();
        let stage_name = format!(".fd-stage-{RUN}");
        let case = |name: &str| {
            let parent = root.join(name);
            std::fs::create_dir(&parent).unwrap();
            parent
        };
        let refused = |parent: &Path| {
            let before = listing(parent);
            let dest = parent.join("ds");
            let err = stage_final(&dest, RUN, &chunk).unwrap_err().to_string();
            assert!(err.contains("left untouched"), "{err}");
            let err = adopt_final(&dest, RUN, &"0".repeat(64), no_rebuild)
                .unwrap_err()
                .to_string();
            assert!(err.contains("left untouched"), "{err}");
            assert_eq!(listing(parent), before);
        };

        // An unrelated directory that merely has the stage name.
        let foreign = case("foreign");
        std::fs::create_dir(foreign.join(&stage_name)).unwrap();
        std::fs::write(foreign.join(&stage_name).join("keep.txt"), b"mine").unwrap();
        refused(&foreign);
        assert_eq!(
            std::fs::read(foreign.join(&stage_name).join("keep.txt")).unwrap(),
            b"mine"
        );

        // A link to a genuine stage of this run is never followed or claimed.
        let target = case("target");
        let digest = stage_final(&target.join("ds"), RUN, &chunk).unwrap();
        let linked = case("linked");
        std::os::unix::fs::symlink(target.join(&stage_name), linked.join(&stage_name)).unwrap();
        refused(&linked);
        assert!(std::fs::symlink_metadata(linked.join(&stage_name))
            .unwrap()
            .file_type()
            .is_symlink());
        assert_eq!(
            super::super::reader::manifest_sha256(&target.join(&stage_name)).unwrap(),
            digest
        );

        // A genuine stage with unexpected extra content is not removed.
        let extra = case("extra");
        stage_final(&extra.join("ds"), RUN, &chunk).unwrap();
        std::fs::write(extra.join(&stage_name).join("notes.txt"), b"keep").unwrap();
        refused(&extra);
        assert_eq!(
            std::fs::read(extra.join(&stage_name).join("notes.txt")).unwrap(),
            b"keep"
        );

        // A partial stage without its manifest cannot be attributed to a run.
        let partial = case("partial");
        stage_final(&partial.join("ds"), RUN, &chunk).unwrap();
        std::fs::remove_file(partial.join(&stage_name).join("manifest.json")).unwrap();
        let tables = listing(&partial.join(&stage_name).join("chunks").join(CHUNK));
        refused(&partial);
        assert_eq!(
            listing(&partial.join(&stage_name).join("chunks").join(CHUNK)),
            tables
        );

        // A complete stage that another run id staged is not this run's.
        let other = case("other");
        stage_final(&other.join("ds"), RUN, &chunk).unwrap();
        std::fs::rename(other.join(&stage_name), other.join(".fd-stage-run-x")).unwrap();
        let err = stage_final(&other.join("ds"), "run-x", &chunk)
            .unwrap_err()
            .to_string();
        assert!(err.contains("another run"), "{err}");
        assert_eq!(listing(&other), [".fd-stage-run-x"]);

        // A proven same-run stage is replaced deterministically, then adopted.
        let same = case("same");
        let dest = same.join("ds");
        assert_eq!(stage_final(&dest, RUN, &chunk).unwrap(), digest);
        assert_eq!(stage_final(&dest, RUN, &chunk).unwrap(), digest);
        adopt_final(&dest, RUN, &digest, no_rebuild).unwrap();
        assert_eq!(listing(&same), ["ds"]);
        adopt_final(&dest, RUN, &digest, no_rebuild).unwrap();
        assert_eq!(super::super::validate(&dest).unwrap(), chunk.poses.len());

        // Without any stage the sealed rebuild must match the commitment.
        let rebuilt = case("rebuilt");
        adopt_final(&rebuilt.join("ds"), RUN, &digest, || Ok(fixture())).unwrap();
        assert_eq!(listing(&rebuilt), ["ds"]);
        // A stage beside another destination is never inspected or removed.
        assert_eq!(listing(&target), [stage_name.as_str()]);
        let mismatch = case("mismatch");
        assert!(adopt_final(&mismatch.join("ds"), RUN, &"0".repeat(64), || Ok(fixture())).is_err());
        assert!(listing(&mismatch).is_empty());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn adopt_final_preserves_mismatched_commitment() {
        use super::super::canonical_codec::fixture::{chunk as fixture, RUN};
        let scratch = Scratch::new("fd-canon-screen-mismatched-commitment");
        // A structurally valid dataset of the same run whose coordinates, and
        // therefore manifest digest, differ from the committed one.
        let committed = || {
            let mut chunk = fixture();
            chunk.poses[1].record.coordinates_xyz[5] = 2.5;
            chunk
        };
        let elsewhere = scratch.0.join("committed");
        std::fs::create_dir(&elsewhere).unwrap();
        let commitment = stage_final(&elsewhere.join("ds"), RUN, &committed()).unwrap();

        let parent = scratch.0.join("recovery");
        std::fs::create_dir(&parent).unwrap();
        let dest = parent.join("ds");
        let staged = stage_final(&dest, RUN, &fixture()).unwrap();
        assert_ne!(staged, commitment);
        let before = snapshot(&parent);

        // A rebuild would succeed and match, yet it is never invoked.
        let rebuilt = std::cell::Cell::new(false);
        let err = adopt_final(&dest, RUN, &commitment, || {
            rebuilt.set(true);
            Ok(committed())
        })
        .unwrap_err()
        .to_string();
        assert!(err.contains("commitment mismatch"), "{err}");
        assert!(err.contains("left untouched"), "{err}");
        assert!(!rebuilt.get());
        assert_eq!(snapshot(&parent), before);
        assert!(!dest.exists());

        // The preserved stage is still adopted under its own commitment.
        adopt_final(&dest, RUN, &staged, no_rebuild).unwrap();
        assert_eq!(listing(&parent), ["ds"]);
        assert_eq!(
            super::super::reader::manifest_sha256(&dest).unwrap(),
            staged
        );
        assert_eq!(
            super::super::validate(&dest).unwrap(),
            fixture().poses.len()
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn adopt_final_keeps_the_stage_when_publication_fails() {
        use super::super::canonical_codec::fixture::{chunk as fixture, RUN};
        use std::os::unix::fs::PermissionsExt;
        let scratch = Scratch::new("fd-canon-screen-publish-failure");
        let parent = scratch.0.join("recovery");
        std::fs::create_dir(&parent).unwrap();
        let dest = parent.join("ds");
        let staged = stage_final(&dest, RUN, &fixture()).unwrap();
        let before = snapshot(&parent);
        let mode = |bits| {
            std::fs::set_permissions(&parent, std::fs::Permissions::from_mode(bits)).unwrap()
        };
        // The stage stays readable and provably owned, but cannot be renamed.
        mode(0o500);
        let probe = parent.join("probe");
        if std::fs::create_dir(&probe).is_ok() {
            // Privileged users can bypass directory permissions. Reproduce
            // the no-replace collision after verification instead.
            mode(0o700);
            let existing = final_stage_path(&dest, RUN).unwrap();
            assert!(publication::Staging::publish_retained(existing, &probe).is_err());
            std::fs::remove_dir(probe).unwrap();
        } else {
            let result = adopt_final(&dest, RUN, &staged, no_rebuild);
            mode(0o700);
            assert!(result.is_err());
        }
        assert_eq!(snapshot(&parent), before);

        // The next attempt adopts the same stage without any rebuild.
        adopt_final(&dest, RUN, &staged, no_rebuild).unwrap();
        assert_eq!(listing(&parent), ["ds"]);
        assert_eq!(
            super::super::reader::manifest_sha256(&dest).unwrap(),
            staged
        );
    }

    /// Every entry under `dir` without following links: relative path, link
    /// target or file bytes, and hard-link count.
    #[cfg(target_os = "linux")]
    fn snapshot(dir: &Path) -> Vec<(PathBuf, Vec<u8>, u64)> {
        use std::os::unix::{ffi::OsStrExt, fs::MetadataExt};
        let mut entries = Vec::new();
        let mut pending = vec![dir.to_path_buf()];
        while let Some(current) = pending.pop() {
            for entry in std::fs::read_dir(current).unwrap() {
                let path = entry.unwrap().path();
                let meta = std::fs::symlink_metadata(&path).unwrap();
                let content = if meta.is_dir() {
                    pending.push(path.clone());
                    Vec::new()
                } else if meta.is_file() {
                    std::fs::read(&path).unwrap()
                } else {
                    std::fs::read_link(&path)
                        .unwrap()
                        .as_os_str()
                        .as_bytes()
                        .to_vec()
                };
                let name = path.strip_prefix(dir).unwrap().to_path_buf();
                entries.push((name, content, meta.nlink()));
            }
        }
        entries.sort();
        entries
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn final_stage_rejects_linked_or_invalid_tables() {
        use super::super::canonical_codec::{self as codec, fixture};
        use super::super::{canonical, reader};
        let scratch = Scratch::new("fd-canon-screen-linked-invalid");
        let chunk = fixture::chunk();
        let run = fixture::RUN;
        let stage_name = format!(".fd-stage-{run}");
        let table = format!("chunks/{CHUNK}/poses.parquet");
        let staged = |name: &str| {
            let parent = scratch.0.join(name);
            std::fs::create_dir(&parent).unwrap();
            let digest = stage_final(&parent.join("ds"), run, &chunk).unwrap();
            let stage = parent.join(&stage_name);
            (parent, stage, digest)
        };
        // The commitment is the stage's own manifest digest, so only the
        // ownership proof stands between the stage and adoption.
        let refused = |parent: &Path, commitment: &str| {
            let before = snapshot(parent);
            let dest = parent.join("ds");
            let err = stage_final(&dest, run, &chunk).unwrap_err().to_string();
            assert!(err.contains("left untouched"), "{err}");
            assert_eq!(snapshot(parent), before);
            let err = adopt_final(&dest, run, commitment, no_rebuild)
                .unwrap_err()
                .to_string();
            assert!(err.contains("left untouched"), "{err}");
            assert_eq!(snapshot(parent), before);
            assert!(!dest.exists());
        };

        for (tag, file) in [("manifest", "manifest.json"), ("table", table.as_str())] {
            // A second hard link outside the stage leaves its content valid.
            let (parent, stage, digest) = staged(&format!("hard-{tag}"));
            std::fs::hard_link(stage.join(file), parent.join("alias")).unwrap();
            assert!(reader::open(&stage).is_ok());
            refused(&parent, &digest);

            let (parent, stage, digest) = staged(&format!("soft-{tag}"));
            std::fs::rename(stage.join(file), parent.join("target")).unwrap();
            std::os::unix::fs::symlink(parent.join("target"), stage.join(file)).unwrap();
            refused(&parent, &digest);
        }

        // Matching footers, lengths and digests around rows that break the
        // rank invariant. The writer refuses such rows, so assemble the stage
        // from its table writer directly.
        let parent = scratch.0.join("rows");
        let stage = parent.join(&stage_name);
        let tables = stage.join("chunks").join(CHUNK);
        std::fs::create_dir_all(&tables).unwrap();
        let mut bad = fixture::chunk();
        bad.poses[0].record.rank = Some(3);
        let descriptors: Vec<String> = rs::TableKind::ALL
            .iter()
            .map(|kind| {
                let rows = bad.table_rows(*kind, CHUNK);
                let batches = codec::table_batches(*kind, &rows, run, CHUNK).unwrap();
                let path = tables.join(format!("{}.parquet", kind.as_str()));
                super::super::write_table(&path, kind.as_str(), &batches).unwrap()
            })
            .collect();
        std::fs::write(
            stage.join("manifest.json"),
            format!(
                "{{\"schema\":\"{}\",\"run_id\":\"{run}\",\"chunk_id\":\"{CHUNK}\",\
                 \"status\":\"completed\",\"tables\":[{}]}}\n",
                canonical::SCHEMA_ID,
                descriptors.join(",")
            ),
        )
        .unwrap();
        let opened = reader::open(&stage).unwrap();
        assert!(canonical::validate(opened).is_err());
        let digest = reader::manifest_sha256(&stage).unwrap();
        refused(&parent, &digest);
    }
}
