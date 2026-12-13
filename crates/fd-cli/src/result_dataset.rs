//! Experimental Parquet migration sink. The schema tag deliberately
//! stays distinct from the proposed canonical v1 until all operation adapters exist.

mod canonical;
mod canonical_codec;
mod canonical_dock;
mod canonical_screen;
mod export;
mod limits;
mod mixed;
mod publication;
mod reader;
mod schema;
pub(super) mod screen;
pub(super) use export::{export, validate};
pub(super) use reader::inspect;

use std::collections::{BTreeSet, HashMap};
use std::error::Error;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::Path;
use std::sync::Arc;

use arrow_array::{
    Array, ArrayRef, BinaryArray, BooleanArray, Float64Array, Int32Array, ListArray, RecordBatch,
    StringArray, StructArray, UInt64Array,
};
use arrow_buffer::OffsetBuffer;
use arrow_schema::{Field, FieldRef, Schema};
use fd_chem::{molecule::PreparedSnapshot, sha256_hex, BondOrder, MoleculeRole, PreparedMolecule};
use fd_core::Vec3;
use fd_scoring::EvaluationMode;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::arrow::ArrowWriter;
#[cfg(test)]
use parquet::basic::{Compression, ZstdLevel};
#[cfg(test)]
use parquet::file::properties::WriterProperties;

use crate::manifest::{json_escape, PoseRefinementRecord, RunManifestInput};
use crate::writer::{bond_source_label, hydrogen_policy_label, PoseOutputRecord};

const SCHEMA: &str = "fd-single-dock-parquet-preview-1";
const MIXED_SCHEMA: &str = "fd-single-dock-parquet-preview-2";
const SCREEN_SCHEMA: &str = "fd-screen-parquet-preview-1";
const MIXED_SCREEN_SCHEMA: &str = "fd-screen-parquet-preview-2";
const CHUNK: &str = "000000";
const MAX_INPUT_BYTES: usize = 16 * 1024 * 1024;
const MAX_POSE_ATOMS: usize = 256 * 1024;
const MAX_CATALOG_ATOMS: usize = 100_000;
const MAX_FILE_BYTES: u64 = 64 * 1024 * 1024;
const MAX_GRAPH_ENTRIES: usize = 2_000_000;
pub(crate) use screen::VerifiedInput;
type Result<T> = std::result::Result<T, Box<dyn Error>>;
type Source<'a> = (&'a PreparedMolecule, &'a [u8], &'a [u8]);
type CanonicalSource<'a> = (&'a PreparedMolecule, &'a [u8], &'a VerifiedInput);
type Column = (FieldRef, ArrayRef);

/// Opt-in canonical `fd-result-v1` publication of one single-seed dock run.
pub(super) fn write_canonical_dock(
    path: &Path,
    run: &RunManifestInput,
    profile_tag: &str,
    rec: CanonicalSource<'_>,
    lig: CanonicalSource<'_>,
) -> Result<()> {
    // A canonical screen task finishes through the same sink; its collector
    // keeps the rows and publishes one dataset for the whole batch.
    if let Some(captured) = screen::capture_canonical(path, run, profile_tag, rec, lig) {
        return captured;
    }
    canonical_dock::write(path, run, profile_tag, rec, lig)
}

pub(super) use canonical_dock::{FailedSeed, RequestInputs, SeedTerminal};

/// Opt-in canonical publication of a fresh CPU multi-seed dock: one terminal
/// task per requested seed in the original order.
pub(super) fn write_canonical_multiseed(
    path: &Path,
    inputs: &RequestInputs,
    profile_tag: &str,
    rec: CanonicalSource<'_>,
    lig: CanonicalSource<'_>,
    terminals: &[SeedTerminal],
) -> Result<()> {
    canonical_dock::write_multiseed(path, inputs, profile_tag, rec, lig, terminals)
}

/// Canonical task-row cap, i.e. the largest declarable seed count.
pub(super) fn canonical_max_seeds() -> usize {
    canonical_codec::MAX_TASKS
}

/// Canonical row caps for a multi-seed request, with checked arithmetic and
/// before any docking work. Molecule and conformer rows are shared (2 each).
pub(super) fn check_canonical_multiseed(
    seeds: usize,
    modes: usize,
    ligand_atoms: Option<usize>,
) -> std::result::Result<(), String> {
    use canonical_codec::{MAX_POSES, MAX_TASKS};
    let capacity = || {
        format!(
            "canonical multi-seed capacity exceeded (at most {MAX_TASKS} seeds, {MAX_POSES} poses and {MAX_POSE_ATOMS} retained pose atoms)"
        )
    };
    if seeds > MAX_TASKS {
        return Err(capacity());
    }
    let poses = seeds.checked_mul(modes).filter(|&n| n <= MAX_POSES);
    let Some(poses) = poses else {
        return Err(capacity());
    };
    if let Some(atoms) = ligand_atoms {
        if atoms.checked_mul(poses).is_none_or(|n| n > MAX_POSE_ATOMS) {
            return Err(capacity());
        }
    }
    Ok(())
}

pub(super) fn check_size(
    r: &PreparedSnapshot,
    l: &PreparedSnapshot,
    modes: usize,
    mixed_profile: bool,
) -> std::result::Result<(), (u8, String)> {
    if mixed_profile {
        mixed::check_capacity(&r.molecule, &l.molecule, modes)
            .map_err(|error| (2, error.to_string()))?;
    }
    let inputs = [
        r.manifest_bytes.len(),
        r.pdbqt_bytes.len(),
        l.manifest_bytes.len(),
        l.pdbqt_bytes.len(),
    ];
    for mol in [&r.molecule, &l.molecule] {
        if mol.bonded_exclusions.len() > MAX_GRAPH_ENTRIES
            || mol
                .branches
                .iter()
                .map(|b| b.subtree_atom_indices.len())
                .try_fold(0usize, usize::checked_add)
                .is_none_or(|n| n > MAX_GRAPH_ENTRIES)
            || mol.bonds.len() > limits::MAX_LEAF_VALUES
        {
            return Err((2, "graph exceeds the Parquet preview capacity".into()));
        }
    }
    if inputs
        .into_iter()
        .try_fold(0usize, usize::checked_add)
        .is_none_or(|n| n > MAX_INPUT_BYTES)
        || r.molecule
            .atoms
            .len()
            .saturating_add(l.molecule.atoms.len())
            > MAX_CATALOG_ATOMS
        || l.molecule
            .atoms
            .len()
            .checked_mul(modes)
            .is_none_or(|n| n > MAX_POSE_ATOMS)
    {
        return Err((2, "Parquet preview capacity exceeded (16 MiB inputs, 100000 catalog atoms, 262144 retained pose atoms)".into()));
    }
    Ok(())
}

pub(super) fn check_destination_separate(
    path: &Path,
    out: &Path,
) -> std::result::Result<(), String> {
    check_destination_with(path, out, false)
}

pub(super) fn check_destination(path: &Path, out: &Path) -> std::result::Result<(), String> {
    check_destination_with(path, out, true)
}

fn check_destination_with(
    path: &Path,
    out: &Path,
    must_be_new: bool,
) -> std::result::Result<(), String> {
    if !cfg!(target_os = "linux") {
        return Err("--parquet-dir requires Linux no-replace directory publication".into());
    }
    fn resolved(path: &Path) -> io::Result<std::path::PathBuf> {
        match path.canonicalize() {
            Ok(p) => Ok(p),
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                let parent = path
                    .parent()
                    .filter(|p| !p.as_os_str().is_empty())
                    .unwrap_or(Path::new("."));
                let name = path.file_name().ok_or(e)?;
                Ok(resolved(parent)?.join(name))
            }
            Err(e) => Err(e),
        }
    }
    let destination = resolved(path).map_err(|e| e.to_string())?;
    let legacy = resolved(out).map_err(|e| e.to_string())?;
    if destination.starts_with(&legacy) || legacy.starts_with(&destination) {
        return Err("--parquet-dir and --out-dir must be separate directories".into());
    }
    match fs::symlink_metadata(path) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
        Ok(_) if !must_be_new => Ok(()),
        Ok(_) => Err(format!(
            "--parquet-dir must name a new directory: {}",
            path.display()
        )),
        Err(e) => Err(e.to_string()),
    }
}

fn column(name: &str, nullable: bool, values: impl Array + 'static) -> Column {
    (
        Arc::new(Field::new(name, values.data_type().clone(), nullable)),
        Arc::new(values),
    )
}

fn string(name: &str, value: &str) -> Column {
    column(name, false, StringArray::from(vec![value]))
}

fn count(name: &str, value: u64) -> Column {
    column(name, false, UInt64Array::from(vec![value]))
}

fn real(name: &str, value: f64) -> Column {
    column(name, false, Float64Array::from(vec![value]))
}

fn list(name: &str, values: ArrayRef, lengths: Vec<usize>) -> Result<Column> {
    let total = lengths
        .iter()
        .try_fold(0usize, |sum, &n| sum.checked_add(n))
        .ok_or("list length overflow")?;
    if total != values.len() || total > i32::MAX as usize {
        return Err("Parquet list offsets exceed the preview limits".into());
    }
    Ok(column(
        name,
        false,
        ListArray::try_new(
            Arc::new(Field::new("item", values.data_type().clone(), false)),
            OffsetBuffer::from_lengths(lengths),
            values,
            None,
        )?,
    ))
}

fn xyz(coords: impl Iterator<Item = Vec3>, lengths: Vec<usize>) -> Result<Column> {
    let values: Float64Array = coords.flat_map(|p| [p.x, p.y, p.z]).map(Some).collect();
    if values.values().iter().any(|x| !x.is_finite()) {
        return Err("non-finite Cartesian coordinate".into());
    }
    list("coordinates_xyz", Arc::new(values), lengths)
}

fn record(version: &str, table: &str, run_id: &str, cols: Vec<Column>) -> Result<RecordBatch> {
    let (fields, data): (Vec<_>, Vec<_>) = cols.into_iter().unzip();
    let schema = Schema::new(fields);
    let meta = HashMap::from([
        (
            "fd.schema_sha256".into(),
            schema::fingerprint(version, table, schema.fields())?,
        ),
        ("fd.schema".into(), version.into()),
        ("fd.table".into(), table.into()),
        ("fd.run_id".into(), run_id.into()),
        ("fd.chunk_id".into(), CHUNK.into()),
        ("fd.coordinate_unit".into(), "angstrom".into()),
        ("fd.score_unit".into(), "kcal/mol".into()),
    ]);
    Ok(RecordBatch::try_new(
        Arc::new(schema.with_metadata(meta)),
        data,
    )?)
}

fn identity(domain: &str, fields: &[&[u8]]) -> String {
    let mut framed = Vec::new();
    for value in std::iter::once(domain.as_bytes()).chain(fields.iter().copied()) {
        framed.extend_from_slice(&(value.len() as u64).to_le_bytes());
        framed.extend_from_slice(value);
    }
    sha256_hex(&framed)
}

fn order(value: BondOrder) -> &'static str {
    match value {
        BondOrder::Single => "single",
        BondOrder::Double => "double",
        BondOrder::Triple => "triple",
        BondOrder::Aromatic => "aromatic",
    }
}

struct Catalog<'a> {
    mol: &'a PreparedMolecule,
    manifest: &'a [u8],
    pdbqt: &'a [u8],
    // The preview identifies exact prepared artifacts; normalized topology
    // dedup across independent preparations belongs to the canonical schema.
    prepared: String,
    conformer: String,
}

fn conformer_id(prepared: &str, frame: &str) -> String {
    identity(
        "fd-preview/conformer",
        &[prepared.as_bytes(), frame.as_bytes()],
    )
}

impl<'a> Catalog<'a> {
    fn new(source: Source<'a>, frame: &str) -> Self {
        Self::with_id(
            source,
            identity("fd-preview/prepared", &[source.1, source.2]),
            frame,
        )
    }

    fn with_id((mol, manifest, pdbqt): Source<'a>, prepared: String, frame: &str) -> Self {
        let conformer = conformer_id(&prepared, frame);
        Self {
            mol,
            manifest,
            pdbqt,
            prepared,
            conformer,
        }
    }

    fn molecule(&self, version: &str, run_id: &str) -> Result<RecordBatch> {
        let m = self.mol;
        let atoms = &m.atoms;
        let strings = |name, vals: Vec<&str>| column(name, false, StringArray::from(vals));
        let atom_rows = StructArray::from(vec![
            column(
                "serial",
                false,
                UInt64Array::from_iter_values(atoms.iter().map(|a| u64::from(a.raw.serial))),
            ),
            strings(
                "atom_name",
                atoms.iter().map(|a| a.raw.atom_name.as_str()).collect(),
            ),
            strings(
                "element",
                atoms.iter().map(|a| a.element.symbol()).collect(),
            ),
            strings(
                "ad_type",
                atoms.iter().map(|a| a.raw.raw_ad_type.as_str()).collect(),
            ),
            column(
                "xs_type",
                true,
                StringArray::from_iter(atoms.iter().map(|a| a.xs_type.map(|t| t.code()))),
            ),
            column(
                "formal_charge",
                true,
                Int32Array::from_iter(atoms.iter().map(|a| a.formal_charge.map(i32::from))),
            ),
            column(
                "partial_charge",
                false,
                Float64Array::from_iter_values(atoms.iter().map(|a| a.raw.partial_charge)),
            ),
            column(
                "isotope",
                true,
                UInt64Array::from_iter(atoms.iter().map(|a| a.isotope.map(u64::from))),
            ),
            column(
                "retained_parent_serial",
                true,
                UInt64Array::from_iter(
                    atoms
                        .iter()
                        .map(|a| a.retained_parent_serial.map(u64::from)),
                ),
            ),
            column(
                "rigid_fragment",
                false,
                UInt64Array::from_iter_values(atoms.iter().map(|a| a.rigid_fragment as u64)),
            ),
        ]);
        let bonds = &m.bonds;
        let bond_rows = StructArray::from(vec![
            column(
                "atom_a",
                false,
                UInt64Array::from_iter_values(bonds.iter().map(|b| b.atom_a as u64)),
            ),
            column(
                "atom_b",
                false,
                UInt64Array::from_iter_values(bonds.iter().map(|b| b.atom_b as u64)),
            ),
            strings("order", bonds.iter().map(|b| order(b.order)).collect()),
            column(
                "aromatic",
                false,
                BooleanArray::from_iter(bonds.iter().map(|b| Some(b.aromatic))),
            ),
            column(
                "rotatable",
                false,
                BooleanArray::from_iter(bonds.iter().map(|b| Some(b.rotatable))),
            ),
        ]);
        let provenance = &m.provenance;
        record(
            version,
            "molecules",
            run_id,
            vec![
                string("chunk_id", CHUNK),
                string("prepared_id", &self.prepared),
                string("display_id", &provenance.molecule_id),
                string(
                    "role",
                    match provenance.role {
                        MoleculeRole::Receptor => "receptor",
                        MoleculeRole::Ligand => "ligand",
                    },
                ),
                string("prepared_schema", &provenance.schema_version),
                string("typing_policy", &provenance.typing_policy),
                string(
                    "hydrogen_policy",
                    hydrogen_policy_label(provenance.hydrogen_policy),
                ),
                string("bond_source", bond_source_label(provenance.bond_source)),
                count("atom_count", atoms.len() as u64),
                list("atoms", Arc::new(atom_rows), vec![atoms.len()])?,
                list("bonds", Arc::new(bond_rows), vec![bonds.len()])?,
            ],
        )
    }

    fn geometry(&self, version: &str, run_id: &str, frame: &str) -> Result<RecordBatch> {
        let atoms = &self.mol.atoms;
        record(
            version,
            "conformers",
            run_id,
            vec![
                string("chunk_id", CHUNK),
                string("conformer_id", &self.conformer),
                string("prepared_id", &self.prepared),
                string("frame_id", frame),
                count("atom_count", atoms.len() as u64),
                xyz(
                    atoms.iter().map(|a| a.raw.position_angstrom),
                    vec![3 * atoms.len()],
                )?,
                string("fdmol_sha256", &sha256_hex(self.manifest)),
                string("pdbqt_sha256", &self.mol.provenance.input_sha256),
                column("fdmol", false, BinaryArray::from(vec![self.manifest])),
                column("pdbqt", false, BinaryArray::from(vec![self.pdbqt])),
            ],
        )
    }
}

struct TaskKey<'a> {
    id: &'a str,
    ordinal: usize,
    operation: &'static str,
    attempt: String,
    rank_scope: String,
}

impl<'a> TaskKey<'a> {
    fn new(id: &'a str, ordinal: usize, operation: &'static str) -> Self {
        Self {
            id,
            ordinal,
            operation,
            attempt: format!("{id}/0"),
            rank_scope: format!("{id}/final"),
        }
    }
}

fn task(
    version: &str,
    run: &RunManifestInput,
    manifest_text: &str,
    run_id: &str,
    receptor: &Catalog<'_>,
    ligand: &Catalog<'_>,
    key: &TaskKey<'_>,
) -> Result<RecordBatch> {
    let e = &run.effort;
    let cols = vec![
        string("chunk_id", CHUNK),
        string("task_id", key.id),
        count("logical_ordinal", key.ordinal as u64),
        string("operation", key.operation),
        string("attempt_id", &key.attempt),
        string("rank_scope", &key.rank_scope),
        string("status", run.status.as_str()),
        string("receptor_conformer_id", &receptor.conformer),
        string("ligand_conformer_id", &ligand.conformer),
        string("scoring_profile", &run.scoring_profile),
        string("backend", &run.backend),
        string("optimizer", &run.optimizer),
        string("search_strategy", &run.search_strategy),
        string("refine_direct", &run.refine_direct),
        string("rmsd_metric", &run.rmsd_metric_name),
        count("seed", run.seed),
        real("grid_spacing_angstrom", run.spacing_angstrom),
        list(
            "box_center_xyz",
            Arc::new(Float64Array::from(vec![
                run.search_box.center.x,
                run.search_box.center.y,
                run.search_box.center.z,
            ])),
            vec![3],
        )?,
        list(
            "box_size_xyz",
            Arc::new(Float64Array::from(vec![
                run.search_box.size.x,
                run.search_box.size.y,
                run.search_box.size.z,
            ])),
            vec![3],
        )?,
        count("local_max_evaluations", run.local_max_evaluations as u64),
        count("requested_modes", e.num_modes_requested as u64),
        count("retained_count", run.poses.len() as u64),
        count("chains_requested", e.chains_requested as u64),
        count("chains_completed", e.chains_completed as u64),
        count("proposals_requested", e.mc_proposals_requested as u64),
        count("proposals_completed", e.mc_proposals_completed as u64),
        count("search_evaluations", e.total_evaluations as u64),
        count("refine_evaluations", run.direct_refine_evaluations as u64),
        real("grid_build_ms", run.timing_ms.grid_build_ms),
        real("search_ms", run.timing_ms.search_ms),
        real("refine_ms", run.refine_direct_ms),
        // Preserve legacy fields during migration, alongside queryable science columns.
        string("legacy_run_manifest", manifest_text),
    ];
    if key.operation == "screen" {
        screen::task_record(version, run_id, cols, true, None)
    } else {
        record(version, "tasks", run_id, cols)
    }
}

fn poses(
    version: &str,
    run: &RunManifestInput,
    run_id: &str,
    frame: &str,
    receptor: &Catalog<'_>,
    ligand: &Catalog<'_>,
    key: &TaskKey<'_>,
) -> Result<RecordBatch> {
    let p = &run.poses;
    let mut unique = BTreeSet::new();
    let n = ligand.mol.atoms.len();
    for (index, pose) in p.iter().enumerate() {
        if pose.rank != index + 1 || !unique.insert(pose.candidate_id) || pose.coords.len() != n {
            return Err("invalid rank, repeated candidate or mismatched ligand atom count".into());
        }
    }
    let repeated = |name, value: &str| column(name, false, StringArray::from(vec![value; p.len()]));
    let integers = |name, f: fn(&PoseOutputRecord) -> usize| {
        column(
            name,
            false,
            UInt64Array::from_iter_values(p.iter().map(|v| f(v) as u64)),
        )
    };
    let numbers = |name, f: fn(&PoseOutputRecord) -> f64| {
        column(name, false, Float64Array::from_iter_values(p.iter().map(f)))
    };
    let ids: Vec<_> = p
        .iter()
        .map(|v| {
            identity(
                "fd-preview/pose",
                &[
                    run_id.as_bytes(),
                    key.attempt.as_bytes(),
                    &(v.candidate_id as u64).to_le_bytes(),
                    run.refine_direct.as_bytes(),
                ],
            )
        })
        .collect();
    let mut columns = vec![
        repeated("chunk_id", CHUNK),
        repeated("task_id", key.id),
        repeated("attempt_id", &key.attempt),
        column("pose_id", false, StringArray::from(ids)),
        integers("candidate_id", |v| v.candidate_id),
        integers("chain_id", |v| v.chain_id),
        integers("proposal_index", |v| v.proposal_index),
        repeated("role", "retained"),
        repeated("rank_scope", &key.rank_scope),
        integers("rank", |v| v.rank),
        repeated("receptor_conformer_id", &receptor.conformer),
        repeated("ligand_conformer_id", &ligand.conformer),
        repeated("ligand_prepared_id", &ligand.prepared),
        repeated("frame_id", frame),
        integers("atom_count", |v| v.coords.len()),
        xyz(
            p.iter().flat_map(|v| v.coords.iter().copied()),
            vec![3 * n; p.len()],
        )?,
        repeated(
            "scoring_profile",
            run.refine_profile
                .as_ref()
                .map_or(run.scoring_profile.as_str(), |p| p.profile_id),
        ),
        repeated("score_direction", "lower-is-better"),
        column(
            "evaluation_mode",
            false,
            StringArray::from_iter_values(p.iter().map(|v| match v.score.evaluation_mode {
                EvaluationMode::Grid => "grid",
                EvaluationMode::Direct => "direct",
            })),
        ),
        numbers("reported_score", |v| v.score.reported_score),
        numbers("intermolecular", |v| v.score.intermolecular),
        numbers("intramolecular", |v| v.score.intramolecular),
        numbers("intramolecular_reference", |v| {
            v.score.intramolecular_reference
        }),
        numbers("box_penalty", |v| v.score.box_penalty),
        numbers("constraint_penalty", |v| v.score.constraint_penalty),
        numbers("search_objective", |v| v.score.search_objective),
        numbers("rotational_weight", |v| v.score.rotational_weight),
        numbers("conformational_divisor", |v| v.score.conformational_divisor),
        numbers("effective_torsions", |v| v.score.vina_effective_torsions),
        integers("active_torsion_count", |v| v.score.active_torsion_count),
        column(
            "reported_torsdof",
            true,
            UInt64Array::from_iter(p.iter().map(|v| v.score.reported_torsdof.map(|n| n as u64))),
        ),
        numbers("rmsd_from_best", |v| v.rmsd_from_best),
        numbers("max_box_violation", |v| v.max_box_violation),
    ];
    columns.push(column(
        "feasible",
        false,
        BooleanArray::from_iter(p.iter().map(|v| Some(v.feasible))),
    ));
    for (index, name) in PoseRefinementRecord::COLUMNS.iter().enumerate() {
        let scores = Float64Array::from_iter(
            (0..p.len()).map(|i| run.pose_refinements.get(i).map(|r| r.values()[index])),
        );
        columns.push(column(name, true, scores));
    }
    record(version, "poses", run_id, columns)
}

fn write_table(path: &Path, kind: &str, batches: &[RecordBatch]) -> Result<String> {
    let file = OpenOptions::new().create_new(true).write(true).open(path)?;
    let props = canonical_codec::writer_properties()?;
    let schema = batches[0].schema();
    let mut writer = ArrowWriter::try_new(&file, schema.clone(), Some(props))?;
    for batch in batches {
        writer.write(batch)?;
    }
    writer.close()?;
    file.sync_all()?;
    let length = file.metadata()?.len();
    if length > MAX_FILE_BYTES {
        return Err("Parquet preview file exceeds size limit".into());
    }
    let rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
    let bytes = bytes::Bytes::from(fs::read(path)?);
    limits::preflight(&bytes, rows)?;
    let digest = sha256_hex(&bytes);
    let reader = ParquetRecordBatchReaderBuilder::try_new(bytes)?;
    if reader.schema() != &schema || reader.metadata().file_metadata().num_rows() != rows as i64 {
        return Err("written Parquet schema or row count mismatch".into());
    }
    let mut decoded = 0usize;
    for batch in reader.with_batch_size(64).build()? {
        decoded += batch?.num_rows();
    }
    if decoded != rows {
        return Err("incomplete Parquet readback".into());
    }
    Ok(format!(
        "{{\"table\":\"{kind}\",\"rows\":{rows},\"bytes\":{length},\"sha256\":\"{digest}\"}}"
    ))
}

pub(super) fn write_dataset(
    path: &Path,
    run: &RunManifestInput,
    legacy: &str,
    rec: Source<'_>,
    lig: Source<'_>,
    searched: &[fd_optim::mc_search::CandidatePose],
) -> Result<()> {
    if let Some(result) = screen::capture(path, run, legacy, rec, lig, searched) {
        return result;
    }
    let run_id = publication::random_id()?;
    let frame = identity(
        "fd-preview/frame",
        &[rec.0.provenance.input_sha256.as_bytes()],
    );
    let receptor = Catalog::new(rec, &frame);
    let ligand = Catalog::new(lig, &frame);
    let dataset_schema = if run.refine_profile.is_some() {
        MIXED_SCHEMA
    } else {
        SCHEMA
    };
    let key = TaskKey::new("0", 0, "dock");
    let mut tables = vec![
        (
            "molecules",
            vec![
                receptor.molecule(dataset_schema, &run_id)?,
                ligand.molecule(dataset_schema, &run_id)?,
            ],
        ),
        (
            "conformers",
            vec![
                receptor.geometry(dataset_schema, &run_id, &frame)?,
                ligand.geometry(dataset_schema, &run_id, &frame)?,
            ],
        ),
        (
            "tasks",
            vec![task(
                dataset_schema,
                run,
                legacy,
                &run_id,
                &receptor,
                &ligand,
                &key,
            )?],
        ),
        (
            "poses",
            vec![poses(
                dataset_schema,
                run,
                &run_id,
                &frame,
                &receptor,
                &ligand,
                &key,
            )?],
        ),
    ];
    if dataset_schema == MIXED_SCHEMA {
        let batch = mixed::record(
            dataset_schema,
            run,
            searched,
            &run_id,
            &frame,
            (&receptor, &ligand),
            &key,
        )?;
        tables.push((mixed::TABLE, vec![batch]));
    }
    publish_dataset(path, dataset_schema, &run_id, run.status.as_str(), tables)
}

fn publish_dataset(
    path: &Path,
    dataset_schema: &str,
    run_id: &str,
    status: &str,
    batches: Vec<(&str, Vec<RecordBatch>)>,
) -> Result<()> {
    stage_dataset(path, dataset_schema, run_id, status, batches)?.publish(path)?;
    Ok(())
}

/// Complete and validate a dataset in a private sibling directory of `path`
/// without publishing it.
fn stage_dataset(
    path: &Path,
    dataset_schema: &str,
    run_id: &str,
    status: &str,
    batches: Vec<(&str, Vec<RecordBatch>)>,
) -> Result<publication::Staging> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    fs::create_dir_all(parent)?;
    let staging = publication::Staging::new(parent, run_id)?;
    let chunks = staging.path.join("chunks");
    let chunk = chunks.join(CHUNK);
    fs::create_dir(&chunks)?;
    fs::create_dir(&chunk)?;
    let tables = batches
        .into_iter()
        .map(|(kind, batches)| write_table(&chunk.join(format!("{kind}.parquet")), kind, &batches))
        .collect::<Result<Vec<_>>>()?;
    File::open(&chunk)?.sync_all()?;
    File::open(&chunks)?.sync_all()?;
    let manifest=format!("{{\"schema\":\"{dataset_schema}\",\"run_id\":\"{run_id}\",\"chunk_id\":\"{CHUNK}\",\"status\":{},\"tables\":[{}]}}\n",json_escape(status),tables.join(","));
    let temp = staging.path.join("manifest.json");
    let mut marker = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(&temp)?;
    marker.write_all(manifest.as_bytes())?;
    marker.sync_all()?;
    File::open(&staging.path)?.sync_all()?;
    if dataset_schema != SCHEMA {
        validate(&staging.path)?;
    }
    Ok(staging)
}
