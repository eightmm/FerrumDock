//! Canonical `fd-result-v1` rows of a fresh CPU `screen` (`--result-schema v1`).
//!
//! Finalized tasks reuse the shared `canonical_dock` per-task rows, captured
//! from the finalized run record (no legacy pose or JSON file is read back).
//! A task without a run record gets a terminal row built only from facts the
//! screen observed. Rows leave in manifest order, whatever order tasks finish.
use std::collections::BTreeMap;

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
/// Marker of request evidence preflight could not verify.
const UNAVAILABLE: &str = "unavailable";

/// Identities verified at preflight, keyed by the manifest's input paths. They
/// only look up evidence; no path is stored in the dataset.
#[derive(Default)]
pub(crate) struct Admitted {
    /// Digest of each prepared input, `None` when it did not load.
    pub prepared: BTreeMap<String, Option<String>>,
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

pub(crate) struct Collector {
    admitted: Admitted,
    capacity: Capacity,
    molecules: BTreeMap<String, (Order, MoleculeRow)>,
    conformers: BTreeMap<String, (Order, ConformerRow)>,
    tasks: BTreeMap<usize, (TaskRow, RunStatus)>,
    poses: BTreeMap<usize, Vec<PoseRow>>,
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
        }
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
        next.add_pair(rec, lig, poses, false).map_err(|e| {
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
        run: &RunManifestInput,
        profile_tag: &str,
        rec: CanonicalSource<'_>,
        lig: CanonicalSource<'_>,
    ) -> Result<()> {
        if self.tasks.contains_key(&ordinal) {
            return Err("duplicate canonical screen task".into());
        }
        let rec_size = loaded_size(rec)?;
        let lig_size = loaded_size(lig)?;
        let saved = self.capacity.clone();
        self.admit(&rec_size, &lig_size, run.poses.len())?;
        let chunk = match canonical_dock::task_chunk(
            run_id,
            task_id,
            ordinal as u64,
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
        self.tasks.insert(ordinal, (task, run.status));
        self.poses.insert(ordinal, poses);
        Ok(())
    }

    /// Terminal row of a task that has no captured run record.
    fn unresolved(&self, run_id: &str, t: &Terminal<'_>) -> Result<TaskRow> {
        use TaskStatus::{Cancelled, ExecutionFailed, Rejected};
        let (status, code, attempt) = if t.cancelled {
            (Cancelled, None, Some(AttemptStatus::Cancelled))
        } else {
            match t.kind {
                "preparation" => (Rejected, Some("preparation_failed"), None),
                "admission" => (Rejected, Some("admission_rejected"), None),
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
        // Effort is known (possibly zero) only when the run reported it complete.
        let spent = t
            .evaluations_complete
            .then(|| (t.search_evaluations as u64).checked_add(t.direct_evaluations as u64))
            .flatten();
        let attempts: Vec<_> = attempt
            .map(|status| AttemptRecord {
                attempt_id: rs::attempt_id(t.id, 0),
                retry_ordinal: 0,
                status,
                spent_evaluations: spent,
                execution_identity_id: None,
            })
            .into_iter()
            .collect();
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
            work_evaluations: spent,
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
            Some(Some(d)) => Some(format!("prepared:{d}")),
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
    pub(crate) fn publish(
        mut self,
        path: &Path,
        run_id: &str,
        terminals: &[Terminal<'_>],
    ) -> Result<()> {
        let mut tasks = Vec::with_capacity(terminals.len());
        let mut poses = Vec::new();
        for (index, t) in terminals.iter().enumerate() {
            if t.ordinal != index {
                return Err("screen terminal rows must cover the manifest in order".into());
            }
            match (self.tasks.remove(&index), t.completed, t.kind) {
                (Some((row, RunStatus::Completed)), true, _)
                | (Some((row, RunStatus::NoValidPose)), false, "no_valid_pose") => tasks.push(row),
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
        let mut molecules: Vec<_> = self.molecules.into_values().collect();
        molecules.sort_by(|a, b| (a.0, &a.1.molecule_id).cmp(&(b.0, &b.1.molecule_id)));
        let mut conformers: Vec<_> = self.conformers.into_values().collect();
        conformers.sort_by(|a, b| (a.0, &a.1.conformer_id).cmp(&(b.0, &b.1.conformer_id)));
        let chunk = Chunk {
            molecules: molecules.into_iter().map(|(_, row)| row).collect(),
            conformers: conformers.into_iter().map(|(_, row)| row).collect(),
            tasks,
            poses,
        };
        canonical::write(path, run_id, &chunk)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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

    struct Scratch(std::path::PathBuf);
    impl Scratch {
        fn new(tag: &str) -> Self {
            static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let pid = std::process::id();
            Self::create_in(&std::env::temp_dir(), |_| {
                let nanos = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map_or(0, |d| d.as_nanos());
                let seq = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                format!("fd-canon-screen-{tag}-{pid}-{nanos}-{seq}")
            })
        }

        fn create_in(base: &Path, mut next_name: impl FnMut(u32) -> String) -> Self {
            for attempt in 0..64 {
                let path = base.join(next_name(attempt));
                let mut builder = std::fs::DirBuilder::new();
                #[cfg(unix)]
                std::os::unix::fs::DirBuilderExt::mode(&mut builder, 0o700);
                match builder.create(&path) {
                    Ok(()) => return Self(path),
                    Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                    Err(e) => panic!("cannot create scratch directory ({e})"),
                }
            }
            panic!("no unused scratch directory name");
        }
    }
    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn checksum_free_manifest_over_different_coordinates_is_charged_twice() {
        let scratch = Scratch::new("checksum-free-pair");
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

    #[test]
    fn loaded_byte_cap_rolls_back_and_retains_distinct_checksum_free_conformers() {
        use crate::dock::{
            BackendKind, BoxSpec, BudgetValue, CudaMappingKind, DockArgs, DockGrid, EnsemblePoses,
            PreparedDock, RefineDirectMode, RefinementSpend, RmsdMetricKind, ScoringKind,
            SearchOptIns, SearchStrategyKind, TotalClock,
        };
        use fd_optim::mc_search::OptimizerVariant;
        use fd_scoring::{CpuThreadBudget, CpuThreadSource};

        let scratch = Scratch::new("bytecap");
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
            DockArgs {
                receptor_path: rec_path.to_string_lossy().into_owned(),
                ligand_path: lig.to_string_lossy().into_owned(),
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
                    parquet_dir: Some(dataset.clone()),
                    canonical_results: true,
                    ..SearchOptIns::default()
                },
            }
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
            let res = super::screen::with_task(&preview, id, ordinal, || {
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
            .chunks_exact(3)
            .zip(lig_conformers[1].coordinates_xyz.chunks_exact(3))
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
            BackendKind, BoxSpec, BudgetValue, CudaMappingKind, DockArgs, DockGrid, EnsemblePoses,
            PreparedDock, RefineDirectMode, RefinementSpend, RmsdMetricKind, ScoringKind,
            SearchOptIns, SearchStrategyKind, TotalClock,
        };
        use fd_optim::mc_search::OptimizerVariant;
        use fd_scoring::{CpuThreadBudget, CpuThreadSource};

        let scratch = Scratch::new("resolved-req-digest");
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
            let cfg = DockArgs {
                receptor_path: rec.to_string_lossy().into_owned(),
                ligand_path: lig.to_string_lossy().into_owned(),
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
                    parquet_dir: Some(dataset.clone()),
                    canonical_results: true,
                    ..SearchOptIns::default()
                },
            };
            let prep = PreparedDock::prepare(&cfg).unwrap();
            let grid = DockGrid::build_for_dock(&prep, None).unwrap();
            let run = prep.search(&grid, None, grid.charge).unwrap();
            let evals = run.total_evaluations();
            let mut spend = RefinementSpend::default();
            super::screen::with_task(&preview, "same-task", 0, || {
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
            receptor_path: receptor,
            ligand_path: ligand,
            requested_box,
            seed: 7,
            requested_modes: 1,
            policy: BTreeMap::new(),
        }
    }

    fn admitted(boxes: &[(&str, &str)]) -> Admitted {
        let mut a = Admitted::default();
        a.prepared.insert("/r".into(), Some("sha256:rec".into()));
        a.prepared.insert("/l".into(), Some("sha256:lig".into()));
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
            .insert("/moved/r".into(), Some("sha256:rec".into()));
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
        let scratch = Scratch::new("cancelled-effort");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&scratch.0).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o700);
        }
        let existing = scratch.0.join("collide");
        std::fs::create_dir(&existing).unwrap();
        let sentinel = existing.join("keep.txt");
        std::fs::write(&sentinel, b"intact").unwrap();
        let owned_path = {
            let inner = Scratch::create_in(&scratch.0, |attempt| {
                if attempt == 0 {
                    "collide".to_owned()
                } else {
                    format!("fresh-{attempt}")
                }
            });
            assert_eq!(inner.0, scratch.0.join("fresh-1"));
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
    }
}
