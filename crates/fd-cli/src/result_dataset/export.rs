//! Rebuild selected molecular exports from verified embedded inputs and stored
//! Cartesian poses. No external preparation files or rescoring are needed.
use super::canonical_codec;
use super::reader::Dataset;
use super::*;
use crate::writer::{
    format_dataset_pdbqt, format_dataset_sdf, DatasetPoseTag, DatasetSdfTag, OutputMetadata,
};
use fd_chem::molecule::prepare_molecule_bounded;
use fd_core::result_schema::EvaluationRecord;
use fd_core::ScoreDirection;
use fd_scoring::ReportedScore;
use std::collections::BTreeMap;
use std::fmt::Write as _;

pub(super) struct Row<'a>(pub(super) &'a RecordBatch, pub(super) usize);
impl<'a> Row<'a> {
    pub(super) fn array<T: Array + 'static>(&self, name: &str) -> Result<&'a T> {
        self.0
            .column_by_name(name)
            .and_then(|c| c.as_any().downcast_ref::<T>())
            .ok_or_else(|| format!("missing or wrongly typed column {name}").into())
    }

    pub(super) fn required<T: Array + 'static>(&self, name: &str) -> Result<&'a T> {
        let a = self.array::<T>(name)?;
        if a.is_null(self.1) {
            return Err(format!("null {name}").into());
        }
        Ok(a)
    }

    pub(super) fn text(&self, name: &str) -> Result<&'a str> {
        Ok(self.required::<StringArray>(name)?.value(self.1))
    }
    fn binary(&self, name: &str) -> Result<&[u8]> {
        Ok(self.required::<BinaryArray>(name)?.value(self.1))
    }
    fn unsigned(&self, name: &str) -> Result<u64> {
        Ok(self.required::<UInt64Array>(name)?.value(self.1))
    }
    pub(super) fn index(&self, name: &str) -> Result<usize> {
        Ok(self.unsigned(name)?.try_into()?)
    }
    pub(super) fn number(&self, name: &str) -> Result<f64> {
        let n = self.required::<Float64Array>(name)?.value(self.1);
        if n.is_finite() {
            Ok(n)
        } else {
            Err(format!("non-finite {name}").into())
        }
    }
    pub(super) fn matches(&self, name: &str, expected: &str) -> Result<()> {
        if self.text(name)? != expected {
            return Err(format!("inconsistent {name}").into());
        }
        Ok(())
    }

    pub(super) fn coords(&self, name: &str, atoms: usize) -> Result<Vec<Vec3>> {
        let values = self.required::<ListArray>(name)?.value(self.1);
        let coords = values
            .as_any()
            .downcast_ref::<Float64Array>()
            .ok_or("coordinates_xyz must contain Float64")?;
        if coords.len() != 3 * atoms
            || coords.null_count() != 0
            || coords.values().iter().any(|v| !v.is_finite())
        {
            return Err("invalid pose coordinates".into());
        }
        Ok(coords
            .values()
            .chunks_exact(3)
            .map(|v| Vec3::new(v[0], v[1], v[2]))
            .collect())
    }

    fn pose(&self, atoms: usize) -> Result<PoseOutputRecord> {
        if self.index("atom_count")? != atoms {
            return Err("incorrect ligand atom_count".into());
        }
        let torsdof = self.array::<UInt64Array>("reported_torsdof")?;
        let entry = PoseOutputRecord {
            rank: self.index("rank")?,
            candidate_id: self.index("candidate_id")?,
            chain_id: self.index("chain_id")?,
            proposal_index: self.index("proposal_index")?,
            coords: self.coords("coordinates_xyz", atoms)?,
            rmsd_from_best: self.number("rmsd_from_best")?,
            max_box_violation: self.number("max_box_violation")?,
            feasible: self.required::<BooleanArray>("feasible")?.value(self.1),
            score: ReportedScore {
                intermolecular: self.number("intermolecular")?,
                intramolecular: self.number("intramolecular")?,
                intramolecular_reference: self.number("intramolecular_reference")?,
                box_penalty: self.number("box_penalty")?,
                constraint_penalty: self.number("constraint_penalty")?,
                search_objective: self.number("search_objective")?,
                vina_effective_torsions: self.number("effective_torsions")?,
                active_torsion_count: self.index("active_torsion_count")?,
                reported_torsdof: if torsdof.is_null(self.1) {
                    None
                } else {
                    Some(self.index("reported_torsdof")?)
                },
                rotational_weight: self.number("rotational_weight")?,
                conformational_divisor: self.number("conformational_divisor")?,
                reported_score: self.number("reported_score")?,
                direction: ScoreDirection::LowerIsBetter,
                evaluation_mode: match self.text("evaluation_mode")? {
                    "grid" => EvaluationMode::Grid,
                    "direct" => EvaluationMode::Direct,
                    _ => return Err("unknown evaluation mode".into()),
                },
            },
        };
        Ok(entry)
    }
}

impl Dataset {
    fn take_table(&mut self, kind: &str) -> Result<reader::Table> {
        let idx = self
            .tables
            .iter()
            .position(|t| t.kind == kind)
            .ok_or("missing table")?;
        Ok(self.tables.swap_remove(idx))
    }

    fn catalog_rows(&mut self, kind: &str) -> Result<Vec<RecordBatch>> {
        let table = self.take_table(kind)?;
        let mut rows = Vec::new();
        for batch in table.reader.with_batch_size(2).build()? {
            let b = batch?;
            for i in 0..b.num_rows() {
                rows.push(b.slice(i, 1));
            }
        }
        if rows.len() != table.rows {
            return Err(format!("readback row count differs for {kind}").into());
        }
        Ok(rows)
    }
}

enum Format {
    Pdbqt,
    Sdf,
    Tsv,
}

type IndexedRow = (RecordBatch, usize);

fn rows_by_task(
    table: reader::Table,
    task_column: bool,
) -> Result<BTreeMap<String, Vec<IndexedRow>>> {
    let mut tasks: BTreeMap<String, Vec<_>> = BTreeMap::new();
    let mut rows = 0;
    for batch in table.reader.with_batch_size(16).build()? {
        let batch = batch?;
        for index in 0..batch.num_rows() {
            let key = if task_column {
                Row(&batch, index).text("task_id")?
            } else {
                "0"
            };
            tasks
                .entry(key.into())
                .or_default()
                .push((batch.clone(), index));
            rows += 1;
        }
    }
    if rows != table.rows {
        return Err(format!("readback row count differs for {}", table.kind).into());
    }
    Ok(tasks)
}

fn catalog_index(rows: Vec<RecordBatch>, key: &str) -> Result<BTreeMap<String, RecordBatch>> {
    let mut index = BTreeMap::new();
    for batch in rows {
        let id = Row(&batch, 0).text(key)?.to_owned();
        if index.insert(id, batch).is_some() {
            return Err(format!("duplicate catalog {key}").into());
        }
    }
    Ok(index)
}

fn verify_catalog_row(expected: RecordBatch, stored: &RecordBatch) -> Result<()> {
    // File-level metadata was verified by open().
    if expected.schema().fields() != stored.schema().fields() {
        return Err("typed catalog schema differs from the expected fields".into());
    }
    for ((field, a), b) in expected
        .schema()
        .fields()
        .iter()
        .zip(expected.columns())
        .zip(stored.columns())
    {
        if a.as_ref() != b.as_ref() {
            return Err(format!(
                "typed catalog column {} differs from embedded source bytes",
                field.name()
            )
            .into());
        }
    }
    Ok(())
}

struct ArchivedMolecule {
    molecule: PreparedMolecule,
    size: screen::InputSize,
}

fn restore_catalog(
    d: &Dataset,
    conformers: &BTreeMap<String, RecordBatch>,
    mut molecules: BTreeMap<String, RecordBatch>,
    capacity: &mut screen::Capacity,
) -> Result<BTreeMap<String, ArchivedMolecule>> {
    let mut prepared: BTreeMap<String, ArchivedMolecule> = BTreeMap::new();
    let mut bytes = 0usize;
    let mut atoms = 0usize;
    for batch in conformers.values() {
        let row = Row(batch, 0);
        let fdmol = row.binary("fdmol")?;
        let pdbqt = row.binary("pdbqt")?;
        bytes = bytes
            .saturating_add(fdmol.len())
            .saturating_add(pdbqt.len());
        atoms = atoms.saturating_add(row.index("atom_count")?);
        if bytes > MAX_INPUT_BYTES || atoms > MAX_CATALOG_ATOMS {
            return Err("embedded catalog exceeds the Parquet preview capacity".into());
        }
        let id = identity("fd-preview/prepared", &[fdmol, pdbqt]);
        row.matches("prepared_id", &id)?;
        let frame = row.text("frame_id")?;
        if !prepared.contains_key(&id) {
            let manifest = std::str::from_utf8(fdmol)?;
            let template = std::str::from_utf8(pdbqt)?;
            limits::archived_source(manifest, template)?;
            let molecule = prepare_molecule_bounded(manifest, template, MAX_GRAPH_ENTRIES)?;
            let source = (&molecule, fdmol, pdbqt);
            let size = screen::InputSize::new(source);
            if d.is_screen() {
                capacity.add_source(&size, frame)?;
            }
            let catalog = Catalog::with_id(source, id.clone(), frame);
            let stored = molecules.remove(&id).ok_or("missing prepared topology")?;
            verify_catalog_row(catalog.molecule(&d.schema, &d.run_id)?, &stored)?;
            prepared.insert(id.clone(), ArchivedMolecule { molecule, size });
        }
        let archive = &prepared[&id];
        if d.is_screen() {
            capacity.add_source(&archive.size, frame)?;
        }
        let source = (&archive.molecule, fdmol, pdbqt);
        let catalog = Catalog::with_id(source, id, frame);
        verify_catalog_row(catalog.geometry(&d.schema, &d.run_id, frame)?, batch)?;
    }
    if !molecules.is_empty() {
        return Err("unreferenced prepared topology".into());
    }
    Ok(prepared)
}

fn valid_task_id(id: &str) -> bool {
    (1..=64).contains(&id.len())
        && !matches!(id, "." | "..")
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
}

fn visit(path: &Path, format: Option<&Format>, top: usize, out: &mut dyn Write) -> Result<usize> {
    let mut d = reader::open(path)?;
    if d.is_canonical() {
        return match format {
            None => canonical::validate(d),
            Some(Format::Tsv) => canonical_tsv(&canonical::read(d)?, top, out),
            Some(_) => Err(
                "export of fd-result-v1 datasets is not implemented (WS28-C) for .sdf/.pdbqt; only .tsv is supported"
                    .into(),
            ),
        };
    }
    let topology = catalog_index(d.catalog_rows("molecules")?, "prepared_id")?;
    let conformers = catalog_index(d.catalog_rows("conformers")?, "conformer_id")?;
    let mut capacity = screen::Capacity::default();
    let prepared = restore_catalog(&d, &conformers, topology, &mut capacity)?;
    let tasks = d.catalog_rows("tasks")?;
    let mut ordinals = BTreeMap::new();
    let mut task_ids = BTreeSet::new();
    for batch in &tasks {
        let task = Row(batch, 0);
        let id = task.text("task_id")?;
        if !valid_task_id(id)
            || !task_ids.insert(id)
            || ordinals
                .insert(task.index("logical_ordinal")?, task)
                .is_some()
        {
            return Err("invalid or duplicate task identity".into());
        }
    }
    if !ordinals.keys().copied().eq(0..tasks.len()) {
        return Err("invalid task ordinals".into());
    }
    let screen = d.is_screen();
    let mixed = d.is_mixed();
    let mut poses = rows_by_task(d.take_table("poses")?, true)?;
    let mut scientific = if mixed {
        rows_by_task(d.take_table(mixed::TABLE)?, screen)?
    } else {
        BTreeMap::new()
    };
    if matches!(format, Some(Format::Tsv)) {
        write!(out,"pose_id\ttask_id\trank_scope\trank\tcandidate_id\tscoring_profile\tevaluation_mode\treported_score\tintermolecular\tintramolecular\tintramolecular_reference\tbox_penalty\tconstraint_penalty\tsearch_objective\trmsd_from_best")?;
        if mixed {
            write!(
                out,
                "\tsearch_scoring_profile\tsearch_reported_score\tgrid_search_objective"
            )?;
        }
        writeln!(out)?;
    }
    let mut count = 0;
    let mut all_completed = true;
    let mut used_conformers = BTreeSet::new();
    for (ordinal, task) in ordinals {
        let id = task.text("task_id")?;
        let key = TaskKey::new(id, ordinal, if screen { "screen" } else { "dock" });
        task.matches("operation", key.operation)?;
        task.matches("chunk_id", CHUNK)?;
        task.matches("attempt_id", &key.attempt)?;
        task.matches("rank_scope", &key.rank_scope)?;
        let status = task.text("status")?;
        if !screen {
            task.matches("task_id", "0")?;
            task.matches("status", &d.status)?;
        }
        let pose_rows = poses.remove(id).unwrap_or_default();
        let scientific_rows = scientific.remove(id).unwrap_or_default();
        let retained = task.index("retained_count")?;
        let requested = task.index("requested_modes")?;
        if pose_rows.len() != retained
            || retained > requested
            || (retained != 0) != (status == "completed")
        {
            return Err("task status or effort disagrees with retained pose rows".into());
        }
        all_completed &= status == "completed";
        if screen {
            task.matches("backend", "cpu")?;
            if !matches!(task.text("scoring_profile")?, "vina" | "vinardo") {
                return Err("unsupported screen scoring profile".into());
            }
            if mixed {
                task.matches("refine_direct", "rescore")?;
            }
            if matches!(status, "failed" | "cancelled") {
                if !scientific_rows.is_empty() || task.text("failure_kind")?.is_empty() {
                    return Err("invalid failed task receipt".into());
                }
                task.text("failure_message")?;
                for name in [
                    "receptor_conformer_id",
                    "ligand_conformer_id",
                    "legacy_run_manifest",
                ] {
                    if !task.array::<StringArray>(name)?.is_null(0) {
                        return Err("failed task contains a docking receipt".into());
                    }
                }
                continue;
            }
            if !matches!(status, "completed" | "no_valid_pose")
                || !task
                    .required::<BooleanArray>("evaluations_complete")?
                    .value(0)
                || ["failure_kind", "failure_message"].into_iter().any(|name| {
                    task.array::<StringArray>(name)
                        .map_or(true, |a| a.is_valid(0))
                })
            {
                return Err("invalid screen terminal task receipt".into());
            }
            task.text("legacy_run_manifest")?;
        }
        let find_conformer = |name| -> Result<_> {
            let id = task.text(name)?;
            let stored = conformers.get(id).ok_or("missing referenced conformer")?;
            let row = Row(stored, 0);
            Ok((id, row.text("prepared_id")?, row.text("frame_id")?))
        };
        let (receptor_id, rec_prepared, rec_frame) = find_conformer("receptor_conformer_id")?;
        let (ligand_id, lig_prepared, lig_frame) = find_conformer("ligand_conformer_id")?;
        let rec = &prepared[rec_prepared];
        let lig = &prepared[lig_prepared];
        let frame = identity(
            "fd-preview/frame",
            &[rec.molecule.provenance.input_sha256.as_bytes()],
        );
        if rec.molecule.provenance.role != MoleculeRole::Receptor
            || lig.molecule.provenance.role != MoleculeRole::Ligand
            || rec_frame != frame
            || lig_frame != frame
        {
            return Err("invalid roles or frames in paired conformers".into());
        }
        used_conformers.extend([receptor_id, ligand_id]);
        if screen {
            capacity.add_poses(&rec.size, &lig.size, requested, mixed)?;
        }
        let scientific = if mixed {
            let mut by_candidate = BTreeMap::new();
            for (batch, index) in scientific_rows {
                let candidate = Row(&batch, index).index("candidate_id")?;
                if by_candidate.insert(candidate, (batch, index)).is_some() {
                    return Err("duplicate scientific candidate ID".into());
                }
            }
            Some(mixed::Validator::new(
                by_candidate,
                (&rec.molecule, &lig.molecule),
                &task,
                lig_prepared,
                &d.run_id,
                &frame,
            )?)
        } else {
            if retained
                .checked_mul(lig.molecule.atoms.len())
                .is_none_or(|n| n > MAX_POSE_ATOMS)
            {
                return Err("pose atom limit exceeded".into());
            }
            None
        };
        count += visit_poses(
            &d,
            &task,
            &key,
            (&lig.molecule, lig_prepared, &frame),
            pose_rows,
            scientific,
            (format, top, out),
        )?;
    }
    if !poses.is_empty() || !scientific.is_empty() || used_conformers.len() != conformers.len() {
        return Err("unreferenced pose, scientific or conformer rows".into());
    }
    if screen && (d.status == "completed") != all_completed {
        return Err("screen manifest disagrees with terminal task statuses".into());
    }
    if count == 0 && matches!(format, Some(Format::Sdf | Format::Pdbqt)) {
        return Err("no retained structures to export".into());
    }
    Ok(count)
}

const CANONICAL_TSV_HEADER: &str = "pose_id\ttask_id\trank_scope_id\trank\tcandidate_id\tstage\tscoring_profile\tprofile_version\tevaluation_mode\tprecision\tscore_direction\tunit\trank_score\treported_score\tsearch_objective";

/// Metadata is written verbatim, so a value that could start a new row or
/// column (any control character, including TAB/CR/LF, or a Unicode line
/// separator) is rejected rather than escaped. A string whose first
/// non-whitespace character is `=`, `+`, `-` or `@` is also rejected because
/// spreadsheets evaluate it as a formula. This applies to metadata strings
/// only; stored numeric scores go through `score_cell` and may be negative.
fn safe_cell(value: &str) -> Result<&str> {
    if value
        .chars()
        .any(|c| c.is_control() || matches!(c, '\u{2028}' | '\u{2029}'))
    {
        return Err(
            "stored metadata contains a control character that cannot be exported to TSV".into(),
        );
    }
    if value.trim_start().starts_with(['=', '+', '-', '@']) {
        return Err(
            "stored metadata starts with a spreadsheet formula character and cannot be exported to TSV"
                .into(),
        );
    }
    Ok(value)
}

fn score_cell(value: Option<f64>) -> Result<String> {
    match value {
        None => Ok("unavailable".into()),
        Some(v) if v.is_finite() => Ok(v.to_string()),
        Some(_) => Err("non-finite stored score".into()),
    }
}

/// Export the final retained rows of every task of a fully validated canonical
/// dock chunk. Tasks follow `logical_ordinal`; rows within a task follow the
/// stored rank of its primary `task_final` scope, and `top` bounds each task
/// separately. Scores of different tasks are never compared. Failed and
/// no-pose tasks have no primary scope and contribute no row. Stored values are
/// copied; nothing is rescored.
fn canonical_tsv(chunk: &canonical_codec::Chunk, top: usize, out: &mut dyn Write) -> Result<usize> {
    use fd_core::result_schema::{Operation, RankScopeKind};
    if chunk
        .tasks
        .iter()
        .any(|t| t.record.operation != Operation::Dock)
    {
        return Err(
            "fd-result-v1 export of non-dock operations is not implemented (WS28-C)".into(),
        );
    }
    let mut order: Vec<&canonical_codec::TaskRow> = chunk.tasks.iter().collect();
    order.sort_by(|a, b| {
        (a.record.logical_ordinal, &a.record.task_id)
            .cmp(&(b.record.logical_ordinal, &b.record.task_id))
    });
    // One pass over the poses: `slot` maps a task to its position and primary
    // scope, so grouping is O(tasks + poses) rather than O(tasks * poses).
    let mut slot: BTreeMap<&str, (usize, Option<&str>)> = BTreeMap::new();
    for (i, t) in order.iter().enumerate() {
        let primary = t.record.rank_scopes.iter().find(|s| s.primary);
        if primary.is_some_and(|s| s.kind != RankScopeKind::TaskFinal) {
            return Err("unsupported primary rank scope kind for TSV export".into());
        }
        slot.insert(
            t.record.task_id.as_str(),
            (i, primary.map(|s| s.scope_id.as_str())),
        );
    }
    let mut groups: Vec<Vec<(u64, &canonical_codec::PoseRow, &EvaluationRecord)>> =
        vec![Vec::new(); order.len()];
    for pose in &chunk.poses {
        let p = &pose.record;
        let Some(&(i, Some(scope))) = slot.get(p.task_id.as_str()) else {
            continue;
        };
        if p.rank_scope_id.as_deref() != Some(scope) {
            continue;
        }
        let (Some(rank), true, Some(e)) = (
            p.rank,
            p.valid,
            p.designated_evaluation.and_then(|i| p.evaluations.get(i)),
        ) else {
            return Err(
                "primary-scope pose lacks a rank, validity or designated evaluation".into(),
            );
        };
        groups[i].push((rank, pose, e));
    }
    let mut rows = Vec::new();
    for mut group in groups {
        group.sort_by_key(|(rank, ..)| *rank);
        group.truncate(top);
        rows.extend(group);
    }
    writeln!(out, "{CANONICAL_TSV_HEADER}")?;
    let mut count = 0;
    for (rank, pose, e) in rows {
        let p = &pose.record;
        let scope = p.rank_scope_id.as_deref().unwrap_or_default();
        writeln!(
            out,
            "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            safe_cell(&p.pose_id)?,
            safe_cell(&p.task_id)?,
            safe_cell(scope)?,
            rank,
            p.candidate_id,
            e.stage.as_str(),
            safe_cell(&e.profile_id)?,
            safe_cell(&e.profile_version)?,
            e.evaluation_mode.as_str(),
            e.precision.as_str(),
            fd_core::result_schema::score_direction_label(e.direction),
            safe_cell(&e.unit)?,
            score_cell(e.rank_score)?,
            score_cell(e.reported_score)?,
            score_cell(e.search_objective)?,
        )?;
        count += 1;
    }
    Ok(count)
}

fn visit_poses(
    d: &Dataset,
    task: &Row<'_>,
    key: &TaskKey<'_>,
    (ligand, ligand_prepared, frame): (&PreparedMolecule, &str, &str),
    rows: Vec<IndexedRow>,
    mut scientific: Option<mixed::Validator<'_>>,
    (format, top, out): (Option<&Format>, usize, &mut dyn Write),
) -> Result<usize> {
    let meta = OutputMetadata {
        molecule_id: ligand.provenance.molecule_id.clone(),
        hydrogen_policy: ligand.provenance.hydrogen_policy,
        bond_source: ligand.provenance.bond_source,
        typing_policy: ligand.provenance.typing_policy.clone(),
        backend: task.text("backend")?.into(),
        optimizer: task.text("optimizer")?.into(),
        seed: task.unsigned("seed")?,
    };
    let final_profile = if scientific.is_some() {
        fd_scoring::ferrum::PROFILE_ID
    } else {
        task.text("scoring_profile")?
    };
    let mut seen = BTreeSet::new();
    let mut count = 0;
    for (batch, i) in rows {
        let r = Row(&batch, i);
        for (name, expected) in [
            ("chunk_id", CHUNK),
            ("task_id", key.id),
            ("attempt_id", &key.attempt),
            ("rank_scope", &key.rank_scope),
            ("role", "retained"),
            ("frame_id", frame),
            ("score_direction", "lower-is-better"),
            ("scoring_profile", final_profile),
            ("ligand_conformer_id", task.text("ligand_conformer_id")?),
            ("receptor_conformer_id", task.text("receptor_conformer_id")?),
            ("ligand_prepared_id", ligand_prepared),
        ] {
            r.matches(name, expected)?;
        }
        for name in PoseRefinementRecord::COLUMNS {
            let values = r.array::<Float64Array>(name)?;
            if values.is_null(i) != (task.text("refine_direct")? == "none") {
                return Err("refinement fields disagree with the declared stage".into());
            }
            if values.is_valid(i) {
                r.number(name)?;
            }
        }
        let pose = r.pose(ligand.atoms.len())?;
        count += 1;
        let id = identity(
            "fd-preview/pose",
            &[
                d.run_id.as_bytes(),
                key.attempt.as_bytes(),
                &(pose.candidate_id as u64).to_le_bytes(),
                task.text("refine_direct")?.as_bytes(),
            ],
        );
        if pose.rank != count || !seen.insert(pose.candidate_id) || r.text("pose_id")? != id {
            return Err("invalid final rank or pose identity".into());
        }
        if let Some(scientific) = &mut scientific {
            scientific.validate(&pose, &r)?;
        }
        if count > top {
            continue;
        }
        match format {
            Some(Format::Pdbqt) => {
                let tag = DatasetPoseTag {
                    pose_id: &id,
                    metric: task.text("rmsd_metric")?,
                    scoring_profile: scientific.as_ref().map(|_| final_profile),
                };
                let model = format_dataset_pdbqt(ligand, &pose, &meta, tag)?;
                if d.is_screen() {
                    // The single-dock formatter emits a fixed scope in its pose remark.
                    let dock_remark = format!("REMARK FERRUMDOCK POSE_ID={id} RANK_SCOPE=0/final ");
                    let task_remark = format!(
                        "REMARK FERRUMDOCK POSE_ID={id} RANK_SCOPE={} ",
                        key.rank_scope
                    );
                    out.write_all(model.replacen(&dock_remark, &task_remark, 1).as_bytes())?;
                } else {
                    out.write_all(model.as_bytes())?;
                }
            }
            Some(Format::Sdf) => {
                let mut refinement = Vec::new();
                if task.text("refine_direct")? != "none" {
                    for name in PoseRefinementRecord::COLUMNS.iter().copied() {
                        refinement.push((name.to_owned(), optional_number(&r, name, i)?));
                    }
                }
                let tag = DatasetSdfTag {
                    pose_id: &id,
                    run_id: &d.run_id,
                    metric: task.text("rmsd_metric")?,
                    task_id: r.text("task_id")?,
                    attempt_id: r.text("attempt_id")?,
                    rank_scope: r.text("rank_scope")?,
                    receptor_conformer_id: r.text("receptor_conformer_id")?,
                    ligand_conformer_id: r.text("ligand_conformer_id")?,
                    ligand_prepared_id: r.text("ligand_prepared_id")?,
                    frame_id: r.text("frame_id")?,
                    scoring_profile: r.text("scoring_profile")?,
                    score_direction: r.text("score_direction")?,
                    evaluation_mode: r.text("evaluation_mode")?,
                    refinement: &refinement,
                };
                out.write_all(format_dataset_sdf(ligand, &pose, &meta, tag)?.as_bytes())?
            }
            Some(Format::Tsv) => {
                let mut line = format!(
                    "{}\t{}\t{}\t{}\t{}\t{}\t{}",
                    id,
                    key.id,
                    key.rank_scope,
                    pose.rank,
                    pose.candidate_id,
                    r.text("scoring_profile")?,
                    r.text("evaluation_mode")?
                );
                for name in [
                    "reported_score",
                    "intermolecular",
                    "intramolecular",
                    "intramolecular_reference",
                    "box_penalty",
                    "constraint_penalty",
                    "search_objective",
                    "rmsd_from_best",
                ] {
                    write!(line, "\t{}", r.number(name)?)?;
                }
                if scientific.is_some() {
                    write!(
                        line,
                        "\t{}\t{}\t{}",
                        task.text("scoring_profile")?,
                        r.number("grid_reported_score")?,
                        r.number("search_score")?,
                    )?;
                }
                writeln!(out, "{line}")?;
            }
            None => (),
        }
    }
    if let Some(scientific) = scientific {
        scientific.finish()?;
    }
    Ok(count)
}

fn optional_number(row: &Row<'_>, name: &str, index: usize) -> Result<Option<f64>> {
    let values = row.array::<Float64Array>(name)?;
    if values.is_null(index) {
        Ok(None)
    } else {
        row.number(name).map(Some)
    }
}

pub(crate) fn validate(root: &Path) -> Result<usize> {
    visit(root, None, usize::MAX, &mut io::sink())
}

pub(crate) fn export(root: &Path, path: &Path, top: usize) -> Result<()> {
    let format = match path.extension().and_then(|s| s.to_str()) {
        Some("sdf") => Format::Sdf,
        Some("pdbqt") => Format::Pdbqt,
        Some("tsv") => Format::Tsv,
        _ => return Err("export suffix must be .sdf, .pdbqt or .tsv".into()),
    };
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    if parent.canonicalize()?.starts_with(root.canonicalize()?) {
        return Err("export destination must be outside dataset".into());
    }
    let staging = publication::Staging::new(parent, &publication::random_id()?)?;
    let staged = staging.path.join("export");
    let mut f = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&staged)?;
    visit(root, Some(&format), top, &mut f)?;
    f.sync_all()?;
    fs::hard_link(&staged, path)?;
    File::open(parent)?.sync_all()?;
    Ok(())
}

#[cfg(test)]
mod canonical_tsv_tests {
    use super::*;

    #[test]
    fn metadata_that_could_inject_cells_or_rows_is_rejected() {
        assert_eq!(safe_cell("vina-1.2").unwrap(), "vina-1.2");
        for bad in ["a\tb", "a\nb", "a\rb", "a\u{85}b", "a\u{2028}b", "a\0b"] {
            assert!(safe_cell(bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn formula_capable_metadata_is_rejected_but_regular_text_is_verbatim() {
        for bad in [
            "=1+1",
            "+x",
            "-x",
            "@sum",
            "  =x",
            " \u{a0}-x",
            "\u{3000}@x",
        ] {
            assert!(safe_cell(bad).is_err(), "{bad:?}");
        }
        for ok in ["vina-1.2", "kcal/mol", "a=b", "x+y", "u@h", "1.0", ""] {
            assert_eq!(safe_cell(ok).unwrap(), ok);
        }
    }

    #[test]
    fn negative_and_signed_zero_scores_are_not_treated_as_formulas() {
        assert_eq!(score_cell(Some(-7.1)).unwrap(), "-7.1");
        assert_eq!(score_cell(Some(-0.0)).unwrap(), "-0");
        assert_eq!(score_cell(Some(-1e-9)).unwrap(), "-0.000000001");
    }

    #[test]
    fn scores_are_shortest_round_trip_or_explicitly_unavailable() {
        assert_eq!(score_cell(None).unwrap(), "unavailable");
        assert_eq!(score_cell(Some(-0.0)).unwrap(), "-0");
        assert_eq!(score_cell(Some(-7.1)).unwrap(), "-7.1");
        assert!(score_cell(Some(f64::NAN)).is_err());
        assert!(score_cell(Some(f64::INFINITY)).is_err());
    }

    use crate::result_dataset::canonical_codec::{fixture, Chunk};
    use fd_core::result_schema::{
        AttemptStatus, Operation, RankScope, RankScopeKind, ScoreStage, TaskStatus, TiePolicy,
    };

    /// Fixture plus a second ranked task `task-3` (ordinal 0, scores worse than
    /// `task-0`) whose poses are interleaved out of rank order.
    fn two_ranked_chunk() -> Chunk {
        let mut chunk = fixture::chunk();
        chunk.tasks[0].record.logical_ordinal = 2;
        let mut t = fixture::task("task-3", 0, TaskStatus::Completed, AttemptStatus::Succeeded);
        t.record.requested_modes = 3;
        t.record.retained_count = 3;
        let poses = [(2, -4.0), (3, -3.0), (1, -5.0)]
            .map(|(rank, score)| fixture::pose(&chunk, "task-3", rank - 1, rank, score));
        t.record.rank_scopes.push(RankScope {
            scope_id: "task-3/final".into(),
            kind: RankScopeKind::TaskFinal,
            comparison_group_id: poses[0].comparison_group_id.clone().unwrap(),
            final_stage: ScoreStage::Final,
            direction: fd_core::ScoreDirection::LowerIsBetter,
            tie_policy: TiePolicy::StableOrdinal,
            primary: true,
        });
        chunk.tasks.push(t);
        let [a, b, c] = poses;
        let first = chunk.poses.remove(0);
        chunk.poses.extend([a, first, b, c]);
        chunk.validate(fixture::RUN).unwrap();
        chunk
    }

    fn export_rows(chunk: &Chunk, top: usize) -> Result<Vec<Vec<String>>> {
        let mut buf = Vec::new();
        canonical_tsv(chunk, top, &mut buf)?;
        Ok(String::from_utf8(buf)?
            .lines()
            .skip(1)
            .map(|l| l.split('\t').map(str::to_owned).collect())
            .collect())
    }

    #[test]
    fn multi_task_rows_follow_ordinal_then_rank_and_skip_failures() {
        let chunk = two_ranked_chunk();
        let rows = export_rows(&chunk, usize::MAX).unwrap();
        let got: Vec<_> = rows
            .iter()
            .map(|r| (r[1].as_str(), r[3].as_str(), r[13].as_str()))
            .collect();
        // Ordinal order beats score order: task-3 (-5) precedes task-0 (-7).
        assert_eq!(
            got,
            [
                ("task-3", "1", "-5"),
                ("task-3", "2", "-4"),
                ("task-3", "3", "-3"),
                ("task-0", "1", "-7"),
                ("task-0", "2", "-6.5"),
            ]
        );
        assert!(rows.iter().all(|r| r[5] == "final" && r.len() == 15));
    }

    #[test]
    fn top_k_is_per_task_and_keeps_original_ranks() {
        let chunk = two_ranked_chunk();
        let rows = export_rows(&chunk, 2).unwrap();
        let got: Vec<_> = rows
            .iter()
            .map(|r| (r[1].as_str(), r[3].as_str()))
            .collect();
        assert_eq!(
            got,
            [
                ("task-3", "1"),
                ("task-3", "2"),
                ("task-0", "1"),
                ("task-0", "2")
            ]
        );
        assert_eq!(export_rows(&chunk, 1).unwrap().len(), 2);
        assert!(export_rows(&chunk, 0).unwrap().is_empty());
    }

    #[test]
    fn hidden_row_beyond_top_k_still_fails() {
        let mut chunk = two_ranked_chunk();
        // A duplicate rank on the hidden third pose is a dataset-level error.
        let hidden = chunk
            .poses
            .iter_mut()
            .find(|p| p.record.rank == Some(3))
            .unwrap();
        hidden.record.rank = Some(1);
        assert!(chunk.validate(fixture::RUN).is_err());
        // A primary-scope row without a valid designated evaluation fails the
        // exporter itself even when `--top-k` would hide it.
        let mut chunk = two_ranked_chunk();
        let hidden = chunk
            .poses
            .iter_mut()
            .find(|p| p.record.rank == Some(3))
            .unwrap();
        hidden.record.designated_evaluation = None;
        assert!(export_rows(&chunk, 1).is_err());
    }

    #[test]
    fn non_dock_tasks_are_unsupported_even_beside_dock_tasks() {
        let mut chunk = two_ranked_chunk();
        chunk.tasks[2].record.operation = Operation::ScoreOnly;
        let err = export_rows(&chunk, 1).unwrap_err().to_string();
        assert!(err.contains("not implemented"), "{err}");
    }
}
