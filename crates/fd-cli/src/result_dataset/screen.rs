//! Bounded batch collection through the native task publication hook.

use super::*;
use arrow_array::new_null_array;
use fd_optim::mc_search::CandidatePose;
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Mutex;

/// Atomic no-replace staging shared with the prepared-library snapshot writer.
pub(crate) use super::publication::{random_id, Staging};

pub(crate) const MAX_TASKS: usize = 1024;
pub(super) const MAX_POSES: usize = 16_384;
const MAX_RECEIPT_BYTES: usize = 32 * 1024 * 1024;

#[derive(Clone)]
pub(crate) struct InputSize {
    prepared: String,
    frame: String,
    bytes: usize,
    atoms: usize,
    bonds: usize,
    exclusions: usize,
    subtree_members: usize,
}

impl InputSize {
    pub(super) fn new((mol, manifest, pdbqt): Source<'_>) -> Self {
        Self {
            prepared: identity("fd-preview/prepared", &[manifest, pdbqt]),
            frame: identity(
                "fd-preview/frame",
                &[mol.provenance.input_sha256.as_bytes()],
            ),
            bytes: manifest.len().saturating_add(pdbqt.len()),
            atoms: mol.atoms.len(),
            bonds: mol.bonds.len(),
            exclusions: mol.bonded_exclusions.len(),
            subtree_members: mol.branches.iter().fold(0usize, |total, b| {
                total.saturating_add(b.subtree_atom_indices.len())
            }),
        }
    }

    pub(crate) fn from_snapshot(source: &PreparedSnapshot) -> Self {
        Self::new((
            &source.molecule,
            &source.manifest_bytes,
            &source.pdbqt_bytes,
        ))
    }
}

#[derive(Default)]
pub(crate) struct Capacity {
    molecules: BTreeSet<String>,
    conformers: BTreeSet<String>,
    bytes: usize,
    atoms: usize,
    bonds: usize,
    exclusions: usize,
    subtree_members: usize,
    pose_atoms: usize,
    poses: usize,
    replay_pairs: usize,
}

impl Capacity {
    pub(crate) fn add_pair(
        &mut self,
        receptor: &InputSize,
        ligand: &InputSize,
        modes: usize,
        mixed: bool,
    ) -> std::result::Result<(), String> {
        self.add_source(receptor, &receptor.frame)?;
        self.add_source(ligand, &receptor.frame)?;
        self.add_poses(receptor, ligand, modes, mixed)
    }

    pub(super) fn add_source(
        &mut self,
        source: &InputSize,
        frame: &str,
    ) -> std::result::Result<(), String> {
        if self.molecules.insert(source.prepared.clone()) {
            self.bonds = self.bonds.saturating_add(source.bonds);
            self.exclusions = self.exclusions.saturating_add(source.exclusions);
            self.subtree_members = self.subtree_members.saturating_add(source.subtree_members);
        }
        if self
            .conformers
            .insert(conformer_id(&source.prepared, frame))
        {
            self.bytes = self.bytes.saturating_add(source.bytes);
            self.atoms = self.atoms.saturating_add(source.atoms);
        }
        self.check()
    }

    pub(super) fn add_poses(
        &mut self,
        receptor: &InputSize,
        ligand: &InputSize,
        modes: usize,
        mixed: bool,
    ) -> std::result::Result<(), String> {
        self.pose_atoms = self.pose_atoms.saturating_add(
            modes
                .saturating_mul(ligand.atoms)
                .saturating_mul(1 + usize::from(mixed)),
        );
        self.poses = self.poses.saturating_add(modes);
        if mixed {
            let intra = ligand.atoms.saturating_mul(ligand.atoms.saturating_sub(1)) / 2;
            if modes != 0 && intra > 1_000_000 {
                return Err("mixed Parquet ligand pair capacity exceeded".into());
            }
            self.replay_pairs = self.replay_pairs.saturating_add(mixed::replay_pairs(
                receptor.atoms,
                ligand.atoms,
                modes,
            ));
        }
        self.check()
    }

    fn check(&self) -> std::result::Result<(), String> {
        if self.bytes > MAX_INPUT_BYTES
            || self.atoms > MAX_CATALOG_ATOMS
            || self.pose_atoms > MAX_POSE_ATOMS
            || self.poses > MAX_POSES
            || self.bonds > limits::MAX_LEAF_VALUES - 2 * MAX_TASKS
            || self.exclusions > MAX_GRAPH_ENTRIES
            || self.subtree_members > MAX_GRAPH_ENTRIES
            || self.replay_pairs > mixed::MAX_REPLAY_PAIRS
        {
            return Err("screen Parquet preview capacity exceeded (inputs, catalog, requested poses or FP64 replay)".into());
        }
        Ok(())
    }
}

pub(crate) type Shared = Arc<Mutex<Preview>>;

pub(crate) struct Preview {
    path: PathBuf,
    run_id: String,
    version: &'static str,
    capacity: Capacity,
    receipt_bytes: usize,
    molecules: BTreeMap<String, RecordBatch>,
    conformers: BTreeMap<String, RecordBatch>,
    tasks: BTreeMap<usize, RecordBatch>,
    poses: BTreeMap<usize, RecordBatch>,
    scientific: BTreeMap<usize, RecordBatch>,
    capture_error: Option<String>,
}

struct Capture {
    preview: Shared,
    task_id: String,
    ordinal: usize,
}

thread_local! {
    // PreparedDock invokes the same manifest sink for dock and screen. Scope
    // the screen receiver to the finishing task, including on a writer thread.
    static CAPTURE: RefCell<Option<Capture>> = const { RefCell::new(None) };
}

pub(crate) fn with_task<T>(
    preview: &Shared,
    task_id: &str,
    ordinal: usize,
    finish: impl FnOnce() -> T,
) -> T {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            CAPTURE.with(|slot| slot.replace(None));
        }
    }

    CAPTURE.with(|slot| {
        assert!(slot.borrow().is_none());
        slot.replace(Some(Capture {
            preview: Arc::clone(preview),
            task_id: task_id.to_owned(),
            ordinal,
        }));
    });
    let _reset = Reset;
    finish()
}

pub(super) fn capture(
    path: &Path,
    run: &RunManifestInput,
    legacy: &str,
    receptor: Source<'_>,
    ligand: Source<'_>,
    searched: &[CandidatePose],
) -> Option<Result<()>> {
    CAPTURE.with(|slot| {
        let active = slot.borrow();
        let active = active.as_ref()?;
        let key = TaskKey::new(&active.task_id, active.ordinal, "screen");
        let mut preview = match active.preview.lock() {
            Ok(preview) => preview,
            Err(_) => return Some(Err("screen Parquet collector failed".into())),
        };
        let result = if preview.path == path {
            preview.capture(&key, run, legacy, receptor, ligand, searched)
        } else {
            Err("screen task attempted to publish to an unexpected Parquet destination".into())
        };
        if let Err(error) = &result {
            preview.capture_error = Some(error.to_string());
        }
        Some(result)
    })
}

impl Preview {
    pub(crate) fn new(path: PathBuf, mixed: bool) -> Result<Shared> {
        Ok(Arc::new(Mutex::new(Self {
            path,
            run_id: publication::random_id()?,
            version: if mixed {
                MIXED_SCREEN_SCHEMA
            } else {
                SCREEN_SCHEMA
            },
            capacity: Capacity::default(),
            receipt_bytes: 0,
            molecules: BTreeMap::new(),
            conformers: BTreeMap::new(),
            tasks: BTreeMap::new(),
            poses: BTreeMap::new(),
            scientific: BTreeMap::new(),
            capture_error: None,
        })))
    }

    fn capture(
        &mut self,
        key: &TaskKey<'_>,
        run: &RunManifestInput,
        legacy: &str,
        rec: Source<'_>,
        lig: Source<'_>,
        searched: &[CandidatePose],
    ) -> Result<()> {
        let mixed = self.version == MIXED_SCREEN_SCHEMA;
        if self.tasks.contains_key(&key.ordinal) || mixed != run.refine_profile.is_some() {
            return Err("duplicate task or inconsistent screen Parquet profile".into());
        }
        self.add_receipt_bytes(legacy.len())?;
        let rec_size = InputSize::new(rec);
        let lig_size = InputSize::new(lig);
        self.capacity
            .add_pair(&rec_size, &lig_size, run.effort.num_modes_requested, mixed)?;
        let frame = rec_size.frame;
        let receptor = Catalog::with_id(rec, rec_size.prepared, &frame);
        let ligand = Catalog::with_id(lig, lig_size.prepared, &frame);
        for catalog in [&receptor, &ligand] {
            if !self.molecules.contains_key(&catalog.prepared) {
                self.molecules.insert(
                    catalog.prepared.clone(),
                    catalog.molecule(self.version, &self.run_id)?,
                );
            }
            if !self.conformers.contains_key(&catalog.conformer) {
                self.conformers.insert(
                    catalog.conformer.clone(),
                    catalog.geometry(self.version, &self.run_id, &frame)?,
                );
            }
        }
        self.tasks.insert(
            key.ordinal,
            task(
                self.version,
                run,
                legacy,
                &self.run_id,
                &receptor,
                &ligand,
                key,
            )?,
        );
        self.poses.insert(
            key.ordinal,
            poses(
                self.version,
                run,
                &self.run_id,
                &frame,
                &receptor,
                &ligand,
                key,
            )?,
        );
        if mixed {
            self.scientific.insert(
                key.ordinal,
                mixed::record(
                    self.version,
                    run,
                    searched,
                    &self.run_id,
                    &frame,
                    (&receptor, &ligand),
                    key,
                )?,
            );
        }
        Ok(())
    }

    fn add_receipt_bytes(&mut self, bytes: usize) -> Result<()> {
        self.receipt_bytes = self.receipt_bytes.saturating_add(bytes);
        if self.receipt_bytes > MAX_RECEIPT_BYTES {
            return Err("screen Parquet task receipts exceed 32 MiB".into());
        }
        Ok(())
    }

    pub(crate) fn failed(
        &mut self,
        ordinal: usize,
        columns: Vec<Column>,
        evaluations_complete: bool,
        kind: &str,
        message: &str,
    ) -> Result<()> {
        self.add_receipt_bytes(kind.len().saturating_add(message.len()))?;
        let row = task_record(
            self.version,
            &self.run_id,
            columns,
            evaluations_complete,
            Some((kind, message)),
        )?;
        if self.tasks.insert(ordinal, row).is_some() {
            return Err("duplicate failed screen task".into());
        }
        Ok(())
    }

    pub(crate) fn publish(self, task_count: usize, all_completed: bool) -> Result<()> {
        if let Some(error) = self.capture_error {
            return Err(error.into());
        }
        if !self.tasks.keys().copied().eq(0..task_count) {
            return Err("screen Parquet collector is missing terminal task rows".into());
        }
        let mut tables = vec![
            (
                "molecules",
                self.molecules.into_values().collect::<Vec<_>>(),
            ),
            ("conformers", self.conformers.into_values().collect()),
            ("tasks", self.tasks.into_values().collect()),
            ("poses", self.poses.into_values().collect()),
        ];
        if self.version == MIXED_SCREEN_SCHEMA {
            tables.push((mixed::TABLE, self.scientific.into_values().collect()));
        }
        for (name, batches) in &mut tables {
            if batches.is_empty() {
                let columns = schema::fields(self.version, name)?
                    .into_iter()
                    .map(|field| {
                        let values = new_null_array(field.data_type(), 0);
                        (field, values)
                    })
                    .collect();
                batches.push(record(self.version, name, &self.run_id, columns)?);
            }
        }
        let status = if all_completed { "completed" } else { "failed" };
        publish_dataset(&self.path, self.version, &self.run_id, status, tables)
    }
}

pub(super) fn task_record(
    version: &str,
    run_id: &str,
    columns: Vec<Column>,
    evaluations_complete: bool,
    failure: Option<(&str, &str)>,
) -> Result<RecordBatch> {
    let mut values: BTreeMap<_, _> = columns
        .into_iter()
        .map(|(field, values)| (field.name().clone(), values))
        .collect();
    values.insert(
        "evaluations_complete".into(),
        Arc::new(BooleanArray::from(vec![evaluations_complete])),
    );
    if let Some((kind, message)) = failure {
        values.insert(
            "failure_kind".into(),
            Arc::new(StringArray::from(vec![kind])),
        );
        values.insert(
            "failure_message".into(),
            Arc::new(StringArray::from(vec![message])),
        );
    }
    let columns = schema::fields(version, "tasks")?
        .into_iter()
        .map(|field| {
            let values = values
                .remove(field.name())
                .unwrap_or_else(|| new_null_array(field.data_type(), 1));
            (field, values)
        })
        .collect();
    record(version, "tasks", run_id, columns)
}

pub(crate) struct FailedTask<'a> {
    pub id: &'a str,
    pub ordinal: usize,
    pub status: &'a str,
    pub scoring: &'a str,
    pub optimizer: &'a str,
    pub strategy: &'a str,
    pub refine_direct: &'a str,
    pub rmsd_metric: &'a str,
    pub seed: u64,
    pub spacing: f64,
    pub modes: usize,
    pub chains: usize,
    pub search_evaluations: usize,
    pub evaluations_complete: bool,
    pub refine_evaluations: usize,
    pub grid_ms: f64,
    pub search_ms: f64,
    pub refine_ms: f64,
    pub kind: &'a str,
    pub message: &'a str,
}

impl FailedTask<'_> {
    pub(crate) fn record(&self, preview: &mut Preview) -> Result<()> {
        let key = TaskKey::new(self.id, self.ordinal, "screen");
        let columns = vec![
            string("chunk_id", CHUNK),
            string("task_id", key.id),
            count("logical_ordinal", key.ordinal as u64),
            string("operation", key.operation),
            string("attempt_id", &key.attempt),
            string("rank_scope", &key.rank_scope),
            string("status", self.status),
            string("scoring_profile", self.scoring),
            string("backend", "cpu"),
            string("optimizer", self.optimizer),
            string("search_strategy", self.strategy),
            string("refine_direct", self.refine_direct),
            string("rmsd_metric", self.rmsd_metric),
            count("seed", self.seed),
            real("grid_spacing_angstrom", self.spacing),
            count("requested_modes", self.modes as u64),
            count("retained_count", 0),
            count("chains_requested", self.chains as u64),
            count("search_evaluations", self.search_evaluations as u64),
            count("refine_evaluations", self.refine_evaluations as u64),
            real("grid_build_ms", self.grid_ms),
            real("search_ms", self.search_ms),
            real("refine_ms", self.refine_ms),
        ];
        preview.failed(
            self.ordinal,
            columns,
            self.evaluations_complete,
            self.kind,
            self.message,
        )
    }
}
