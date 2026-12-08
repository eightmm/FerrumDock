//! Rebuild selected molecular exports from verified embedded inputs and stored
//! Cartesian poses. No external preparation files or rescoring are needed.
use super::reader::Dataset;
use super::*;
use crate::writer::{
    format_dataset_pdbqt, format_dataset_sdf, DatasetPoseTag, DatasetSdfTag, OutputMetadata,
};
use fd_chem::molecule::prepare_molecule_bounded;
use fd_core::ScoreDirection;
use fd_scoring::ReportedScore;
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

fn visit(path: &Path, format: Option<&Format>, top: usize, out: &mut dyn Write) -> Result<usize> {
    let mut d = reader::open(path)?;
    let raw = d.catalog_rows("conformers")?;
    let molecules = d.catalog_rows("molecules")?;
    let tasks = d.catalog_rows("tasks")?;
    let task = Row(&tasks[0], 0);
    task.matches("operation", "dock")?;
    task.matches("chunk_id", CHUNK)?;
    task.matches("task_id", "0")?;
    task.matches("attempt_id", "0/0")?;
    task.matches("rank_scope", "0/final")?;
    task.matches("status", &d.status)?;
    if task.index("logical_ordinal")? != 0 {
        return Err("invalid task ordinal".into());
    }
    let original = |row: &RecordBatch| -> Result<PreparedMolecule> {
        let r = Row(row, 0);
        let m = std::str::from_utf8(r.binary("fdmol")?)?;
        let p = std::str::from_utf8(r.binary("pdbqt")?)?;
        limits::archived_source(m, p)?;
        Ok(prepare_molecule_bounded(m, p, MAX_GRAPH_ENTRIES)?)
    };
    // Physical order has no identity semantics. Match geometry by the task's
    // foreign key, and typed topology by its prepared artifact key.
    let mut paired = Vec::new();
    for key in ["receptor_conformer_id", "ligand_conformer_id"] {
        let id = task.text(key)?;
        let row = raw
            .iter()
            .find(|r| Row(r, 0).text("conformer_id").is_ok_and(|c| c == id))
            .ok_or("missing referenced conformer")?;
        paired.push((row, original(row)?));
    }
    let [(receptor_row, receptor), (ligand_row, ligand)] = paired.as_slice() else {
        return Err("incomplete input pair".into());
    };
    if receptor.provenance.role != MoleculeRole::Receptor
        || ligand.provenance.role != MoleculeRole::Ligand
    {
        return Err("invalid roles in paired conformers".into());
    }
    let frame = identity(
        "fd-preview/frame",
        &[receptor.provenance.input_sha256.as_bytes()],
    );
    for (row, mol) in [(*receptor_row, receptor), (*ligand_row, ligand)] {
        let r = Row(row, 0);
        let c = Catalog::new((mol, r.binary("fdmol")?, r.binary("pdbqt")?), &frame);
        let actual = molecules
            .iter()
            .find(|b| {
                Row(b, 0)
                    .text("prepared_id")
                    .is_ok_and(|id| id == c.prepared)
            })
            .ok_or("missing prepared topology")?;
        for (expected, stored) in [
            (c.geometry(&d.schema, &d.run_id, &frame)?, row),
            (c.molecule(&d.schema, &d.run_id)?, actual),
        ] {
            // The batch reader removes file-level key/value metadata, already
            // verified by open(). Compare the scientific fields and arrays.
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
        }
    }
    let meta = OutputMetadata {
        molecule_id: ligand.provenance.molecule_id.clone(),
        hydrogen_policy: ligand.provenance.hydrogen_policy,
        bond_source: ligand.provenance.bond_source,
        typing_policy: ligand.provenance.typing_policy.clone(),
        backend: task.text("backend")?.into(),
        optimizer: task.text("optimizer")?.into(),
        seed: task.unsigned("seed")?,
    };
    let p = d.take_table("poses")?;
    let mut scientific = if d.schema == MIXED_SCHEMA {
        Some(mixed::Validator::new(
            d.take_table(mixed::TABLE)?,
            (receptor, ligand),
            &task,
            Row(ligand_row, 0).text("prepared_id")?,
            &d.run_id,
            &frame,
        )?)
    } else {
        None
    };
    let final_profile = if scientific.is_some() {
        fd_scoring::ferrum::PROFILE_ID
    } else {
        task.text("scoring_profile")?
    };
    if p.rows != task.index("retained_count")?
        || p.rows
            .checked_mul(ligand.atoms.len())
            .is_none_or(|n| n > MAX_POSE_ATOMS)
    {
        return Err("retained count mismatch or pose atom limit exceeded".into());
    }
    let expected = p.rows;
    let mut seen = BTreeSet::new();
    let mut count = 0;
    if matches!(format, Some(Format::Tsv)) {
        write!(out,"pose_id\ttask_id\trank_scope\trank\tcandidate_id\tscoring_profile\tevaluation_mode\treported_score\tintermolecular\tintramolecular\tintramolecular_reference\tbox_penalty\tconstraint_penalty\tsearch_objective\trmsd_from_best")?;
        if scientific.is_some() {
            write!(
                out,
                "\tsearch_scoring_profile\tsearch_reported_score\tgrid_search_objective"
            )?;
        }
        writeln!(out)?;
    }
    for batch in p.reader.with_batch_size(16).build()? {
        let batch = batch?;
        for i in 0..batch.num_rows() {
            let r = Row(&batch, i);
            for (name, expected) in [
                ("chunk_id", CHUNK),
                ("task_id", "0"),
                ("attempt_id", "0/0"),
                ("rank_scope", "0/final"),
                ("role", "retained"),
                ("frame_id", &frame),
                ("score_direction", "lower-is-better"),
                ("scoring_profile", final_profile),
                ("ligand_conformer_id", task.text("ligand_conformer_id")?),
                ("receptor_conformer_id", task.text("receptor_conformer_id")?),
                (
                    "ligand_prepared_id",
                    Row(ligand_row, 0).text("prepared_id")?,
                ),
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
                    b"0/0",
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
                    out.write_all(format_dataset_pdbqt(ligand, &pose, &meta, tag)?.as_bytes())?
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
                        "{}\t0\t0/final\t{}\t{}\t{}\t{}",
                        id,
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
    }
    if let Some(scientific) = scientific {
        scientific.finish()?;
    }
    if expected != count {
        return Err("pose row count mismatch".into());
    }
    if count == 0 && matches!(format, Some(Format::Sdf | Format::Pdbqt)) {
        return Err("no retained structures to export".into());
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
