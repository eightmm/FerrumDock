//! Deterministic PDBQT and SDF V2000 pose output writers.
//!
//! Outputs preserve exact [`PreparedMolecule`] atom order, serial numbers,
//! atom names, elements, formal charges, isotopes, authoritative bond tables,
//! and torsion tree hierarchy without inventing missing chemistry.

use std::borrow::Cow;
use std::collections::BTreeSet;
use std::fmt::Write as _;

use fd_chem::{BondOrder, BondSource, HydrogenPolicy, MoleculeRole, PreparedMolecule};
use fd_core::Vec3;
use fd_scoring::ReportedScore;

/// One ranked docking pose ready for serialization.
#[derive(Clone, Debug)]
pub struct PoseOutputRecord {
    pub rank: usize,
    pub candidate_id: usize,
    pub chain_id: usize,
    pub proposal_index: usize,
    pub coords: Vec<Vec3>,
    pub score: ReportedScore,
    pub rmsd_from_best: f64,
    pub max_box_violation: f64,
    pub feasible: bool,
}

/// Run-level metadata recorded in pose headers and tags.
#[derive(Clone, Debug)]
pub struct OutputMetadata {
    pub molecule_id: String,
    pub hydrogen_policy: HydrogenPolicy,
    pub bond_source: BondSource,
    pub typing_policy: String,
    pub backend: String,
    pub optimizer: String,
    pub seed: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WriterError {
    InvalidMolecule(&'static str),
    MissingAuthoritativeGraph,
    InvalidPose(String),
    SdfLimitExceeded {
        atoms: usize,
        bonds: usize,
    },
    CoordinateOutOfRange {
        atom_index: usize,
        axis: &'static str,
    },
}

impl std::fmt::Display for WriterError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidMolecule(msg) => f.write_str(msg),
            Self::MissingAuthoritativeGraph => f.write_str(
                "cannot write SDF output without an authoritative chemical bond graph (bond_source=unknown)",
            ),
            Self::InvalidPose(msg) => f.write_str(msg),
            Self::SdfLimitExceeded { atoms, bonds } => write!(
                f,
                "SDF V2000 supports at most 999 atoms and 999 bonds; got {atoms} atoms and {bonds} bonds"
            ),
            Self::CoordinateOutOfRange { atom_index, axis } => write!(
                f,
                "atom index {atom_index} {axis} coordinate exceeds fixed-column format range"
            ),
        }
    }
}

impl std::error::Error for WriterError {}

pub fn hydrogen_policy_label(policy: HydrogenPolicy) -> &'static str {
    match policy {
        HydrogenPolicy::ExplicitAll => "explicit-all",
        HydrogenPolicy::UnitedNonpolarPolarRetained => "united-nonpolar-polar-retained",
        HydrogenPolicy::Unknown => "unknown",
    }
}

pub fn bond_source_label(source: BondSource) -> &'static str {
    match source {
        BondSource::AuthoritativeGraph => "authoritative-graph",
        BondSource::Unknown => "unknown",
    }
}

fn validate_ligand_and_poses(
    ligand: &PreparedMolecule,
    poses: &[PoseOutputRecord],
) -> Result<(), WriterError> {
    if ligand.provenance.role != MoleculeRole::Ligand {
        return Err(WriterError::InvalidMolecule(
            "pose writer requires a prepared ligand molecule",
        ));
    }
    if ligand.atoms.is_empty() {
        return Err(WriterError::InvalidMolecule("ligand has no atoms"));
    }
    for pose in poses {
        if pose.coords.len() != ligand.atoms.len() {
            return Err(WriterError::InvalidPose(format!(
                "pose rank {} coordinate count {} does not match ligand atom count {}",
                pose.rank,
                pose.coords.len(),
                ligand.atoms.len()
            )));
        }
        for (idx, pos) in pose.coords.iter().enumerate() {
            if !pos.is_finite() {
                return Err(WriterError::InvalidPose(format!(
                    "pose rank {} atom index {idx} has non-finite coordinates",
                    pose.rank
                )));
            }
        }
        let s = &pose.score;
        if ![
            s.intermolecular,
            s.intramolecular,
            s.intramolecular_reference,
            s.box_penalty,
            s.constraint_penalty,
            s.search_objective,
            s.reported_score,
            pose.rmsd_from_best,
            pose.max_box_violation,
        ]
        .iter()
        .all(|v| v.is_finite())
        {
            return Err(WriterError::InvalidPose(format!(
                "pose rank {} has non-finite score or metric values",
                pose.rank
            )));
        }
    }
    Ok(())
}

fn clean_zero(val: f64, eps: f64) -> f64 {
    if val.abs() < eps {
        0.0
    } else {
        val
    }
}

pub(crate) fn format_pdbqt_coord(
    val: f64,
    atom_index: usize,
    axis: &'static str,
) -> Result<String, WriterError> {
    let cleaned = clean_zero(val, 0.0005);
    let formatted = format!("{cleaned:8.3}");
    if formatted.len() != 8 {
        return Err(WriterError::CoordinateOutOfRange { atom_index, axis });
    }
    Ok(formatted)
}

pub(crate) fn format_pdbqt_atom_line(
    raw_record: &str,
    pos: Vec3,
    atom_index: usize,
) -> Result<String, WriterError> {
    if raw_record.len() < 78 || !raw_record.is_ascii() {
        return Err(WriterError::InvalidMolecule(
            "prepared atom raw_record is not a valid >=78-column ASCII PDBQT record",
        ));
    }
    let x = format_pdbqt_coord(pos.x, atom_index, "x")?;
    let y = format_pdbqt_coord(pos.y, atom_index, "y")?;
    let z = format_pdbqt_coord(pos.z, atom_index, "z")?;
    let mut line = String::with_capacity(raw_record.len());
    line.push_str(&raw_record[..30]);
    line.push_str(&x);
    line.push_str(&y);
    line.push_str(&z);
    line.push_str(&raw_record[54..]);
    Ok(line)
}

#[derive(Clone, Copy)]
pub(crate) struct DatasetPoseTag<'a> {
    pub pose_id: &'a str,
    pub metric: &'a str,
    pub scoring_profile: Option<&'a str>,
}

#[derive(Clone, Copy)]
pub(crate) struct DatasetSdfTag<'a> {
    pub pose_id: &'a str,
    pub run_id: &'a str,
    pub metric: &'a str,
    pub task_id: &'a str,
    pub attempt_id: &'a str,
    pub rank_scope: &'a str,
    pub receptor_conformer_id: &'a str,
    pub ligand_conformer_id: &'a str,
    pub ligand_prepared_id: &'a str,
    pub frame_id: &'a str,
    pub scoring_profile: &'a str,
    pub score_direction: &'a str,
    pub evaluation_mode: &'a str,
    pub refinement: &'a [(String, Option<f64>)],
}

#[derive(Clone, Copy)]
struct RefinedTags<'a> {
    search: &'a str,
    profile: &'a str,
    rows: &'a [crate::manifest::PoseRefinementRecord],
}

pub(crate) fn ferrum_refined_structures(
    ligand: &PreparedMolecule,
    poses: &[PoseOutputRecord],
    meta: &OutputMetadata,
    (search, profile): (&str, &str),
    rows: &[crate::manifest::PoseRefinementRecord],
) -> Result<(String, String), WriterError> {
    if rows.len() != poses.len() {
        return Err(WriterError::InvalidPose(
            "refinement and pose counts differ".into(),
        ));
    }
    let tags = Some(RefinedTags {
        search,
        profile,
        rows,
    });
    Ok((
        format_pdbqt(ligand, poses, meta, None, tags)?,
        format_sdf(ligand, poses, meta, None, tags)?,
    ))
}

/// Format ranked poses as a deterministic multi-MODEL PDBQT document.
///
/// Each `MODEL` preserves the original `ROOT`/`ENDROOT`/`BRANCH`/`ENDBRANCH`/
/// `TORSDOF` structure, verbatim `REMARK` lines, atom order, serials, names,
/// charges, and AD4 atom types while substituting only the pose coordinates.
pub fn format_poses_pdbqt(
    ligand: &PreparedMolecule,
    poses: &[PoseOutputRecord],
    meta: &OutputMetadata,
) -> Result<String, WriterError> {
    format_pdbqt(ligand, poses, meta, None, None)
}

pub(crate) fn format_dataset_pdbqt(
    ligand: &PreparedMolecule,
    pose: &PoseOutputRecord,
    meta: &OutputMetadata,
    tag: DatasetPoseTag<'_>,
) -> Result<String, WriterError> {
    format_pdbqt(ligand, std::slice::from_ref(pose), meta, Some(tag), None)
}

fn format_pdbqt(
    ligand: &PreparedMolecule,
    poses: &[PoseOutputRecord],
    meta: &OutputMetadata,
    dataset: Option<DatasetPoseTag<'_>>,
    refined: Option<RefinedTags<'_>>,
) -> Result<String, WriterError> {
    validate_ligand_and_poses(ligand, poses)?;

    let root_set: BTreeSet<_> = ligand.root_atom_indices.iter().copied().collect();
    let branch_bounds = branch_bounds(ligand)?;
    let mut out = String::new();
    let torsdof = ligand
        .reported_torsdof
        .unwrap_or(ligand.active_torsion_count);

    let [molecule_id, typing_policy, backend, optimizer] = if dataset.is_some() {
        [
            dataset_pdbqt_value(&meta.molecule_id)?,
            dataset_pdbqt_value(&meta.typing_policy)?,
            dataset_pdbqt_value(&meta.backend)?,
            dataset_pdbqt_value(&meta.optimizer)?,
        ]
    } else {
        [
            &meta.molecule_id,
            &meta.typing_policy,
            &meta.backend,
            &meta.optimizer,
        ]
        .map(String::as_str)
    };

    for (i, pose) in poses.iter().enumerate() {
        let s = &pose.score;
        let _ = writeln!(out, "MODEL {:>4}", pose.rank);
        if let Some(tag) = refined {
            let r = &tag.rows[i];
            let _ = writeln!(
                out,
                "REMARK FERRUMDOCK SEARCH_SCORING_PROFILE={} SEARCH_REPORTED_SCORE_SEARCH_STAGE={:.6} SEARCH_OBJECTIVE_SEARCH_STAGE={:.6}",
                tag.search, r.grid_reported_score, r.search_score,
            );
        } else if let Some(tag) = dataset {
            let pose_id = dataset_pdbqt_value(tag.pose_id)?;
            let metric = dataset_pdbqt_value(tag.metric)?;
            if let Some(profile) = tag.scoring_profile {
                let profile = dataset_pdbqt_value(profile)?;
                let _ = writeln!(out, "REMARK FERRUMDOCK SCORING_PROFILE={profile}");
            }
            let _ = writeln!(
                out,
                "REMARK FERRUMDOCK POSE_ID={pose_id} RANK_SCOPE=0/final RMSD_METRIC={metric} RMSD_FROM_BEST_ANGSTROM={}",
                pose.rmsd_from_best
            );
        } else {
            let _ = writeln!(
                out,
                "REMARK VINA RESULT: {:9.3}  {:8.3}  {:8.3}",
                clean_zero(s.reported_score, 0.0005),
                clean_zero(pose.rmsd_from_best, 0.0005),
                clean_zero(pose.rmsd_from_best, 0.0005),
            );
        }
        let _ = writeln!(
            out,
            "REMARK FERRUMDOCK RANK={} CANDIDATE_ID={} CHAIN={} PROPOSAL={} FEASIBLE={}",
            pose.rank, pose.candidate_id, pose.chain_id, pose.proposal_index, pose.feasible,
        );
        if let Some(tag) = refined {
            let r = &tag.rows[i];
            let _ = writeln!(
                out,
                "REMARK FERRUMDOCK REFINE_PROFILE_ID={} REFINED_REPORTED_SCORE={:.6} INTER={:.6} INTRA={:.6} INTRA_REF={:.6} BOX_PENALTY={:.6} REFINED_OBJECTIVE={:.6}",
                tag.profile, s.reported_score, s.intermolecular, s.intramolecular,
                s.intramolecular_reference, s.box_penalty, s.search_objective,
            );
            let _ = writeln!(
                out,
                "REMARK FERRUMDOCK REFINE_OBJECTIVE_AT_SEARCH_POSE={:.6} REFINED_OBJECTIVE_DELTA={:.6} REFINEMENT_RMSD_DELTA_ANGSTROM={:.6}",
                r.direct_pre_score, r.energy_delta, r.refinement_rmsd_delta_angstrom,
            );
        } else {
            let _ = writeln!(
                out,
                "REMARK FERRUMDOCK SCORE_KCAL_MOL={:.6} INTER={:.6} INTRA={:.6} INTRA_REF={:.6} BOX_PENALTY={:.6} SEARCH_OBJ={:.6}",
                s.reported_score,
                s.intermolecular,
                s.intramolecular,
                s.intramolecular_reference,
                s.box_penalty,
                s.search_objective,
            );
        }
        let _ = writeln!(
            out,
            "REMARK FERRUMDOCK MOLECULE_ID={molecule_id} TYPING={typing_policy} H_POLICY={} BACKEND={backend} OPTIMIZER={optimizer} SEED={}",
            hydrogen_policy_label(meta.hydrogen_policy),
            meta.seed,
        );
        for remark in &ligand.remarks {
            if dataset.is_some() {
                let remark = if remark.chars().any(is_unicode_format) {
                    Cow::Owned(
                        remark
                            .chars()
                            .filter(|&ch| !is_unicode_format(ch))
                            .collect(),
                    )
                } else {
                    Cow::Borrowed(remark.as_str())
                };
                let remark = dataset_text_line(&remark, "PDBQT REMARK")?.trim_start_matches(' ');
                // Parsed templates carry ASCII REMARK lines. Check the record again
                // at emission because PreparedMolecule also exposes mutable remarks.
                if !remark.is_ascii() || remark.split_ascii_whitespace().next() != Some("REMARK") {
                    return Err(unsafe_dataset_text("PDBQT REMARK"));
                }
                if is_score_remark(remark) {
                    continue;
                }
                let _ = writeln!(out, "{remark}");
            } else if refined.is_none() || !is_score_remark(remark.trim_start()) {
                let _ = writeln!(out, "{remark}");
            }
        }
        write_pdbqt_body(
            &mut out,
            ligand,
            &pose.coords,
            &root_set,
            &branch_bounds,
            torsdof,
        )?;
        let _ = writeln!(out, "ENDMDL");
    }

    Ok(out)
}

fn branch_bounds(ligand: &PreparedMolecule) -> Result<Vec<(usize, usize)>, WriterError> {
    ligand
        .branches
        .iter()
        .map(|b| {
            let first = b
                .subtree_atom_indices
                .first()
                .copied()
                .ok_or(WriterError::InvalidMolecule("empty PDBQT branch subtree"))?;
            let last = b
                .subtree_atom_indices
                .last()
                .copied()
                .ok_or(WriterError::InvalidMolecule("empty PDBQT branch subtree"))?;
            Ok((first, last))
        })
        .collect()
}

fn write_pdbqt_body(
    out: &mut String,
    ligand: &PreparedMolecule,
    coords: &[Vec3],
    root_set: &BTreeSet<usize>,
    branch_bounds: &[(usize, usize)],
    torsdof: usize,
) -> Result<(), WriterError> {
    let mut emitted = 0_usize;
    let _ = writeln!(out, "ROOT");
    for &atom_index in &ligand.root_atom_indices {
        let line = format_pdbqt_atom_line(
            &ligand.atoms[atom_index].raw.raw_record,
            coords[atom_index],
            atom_index,
        )?;
        let _ = writeln!(out, "{line}");
        emitted += 1;
    }
    let _ = writeln!(out, "ENDROOT");

    let mut open_branches: Vec<usize> = Vec::new();
    for (atom_index, &coord) in coords.iter().enumerate() {
        if root_set.contains(&atom_index) {
            continue;
        }
        while let Some(&top) = open_branches.last() {
            if branch_bounds[top].1 < atom_index {
                open_branches.pop();
                let branch = &ligand.branches[top];
                let _ = writeln!(
                    out,
                    "ENDBRANCH {:>3} {:>3}",
                    branch.parent_serial, branch.child_serial
                );
            } else {
                break;
            }
        }
        for (branch_idx, &(first, _)) in branch_bounds.iter().enumerate() {
            if first == atom_index {
                let branch = &ligand.branches[branch_idx];
                let _ = writeln!(
                    out,
                    "BRANCH {:>3} {:>3}",
                    branch.parent_serial, branch.child_serial
                );
                open_branches.push(branch_idx);
            }
        }
        let line =
            format_pdbqt_atom_line(&ligand.atoms[atom_index].raw.raw_record, coord, atom_index)?;
        let _ = writeln!(out, "{line}");
        emitted += 1;
    }
    while let Some(top) = open_branches.pop() {
        let branch = &ligand.branches[top];
        let _ = writeln!(
            out,
            "ENDBRANCH {:>3} {:>3}",
            branch.parent_serial, branch.child_serial
        );
    }
    if emitted != ligand.atoms.len() {
        return Err(WriterError::InvalidMolecule(
            "PDBQT torsion tree does not cover all atoms exactly once",
        ));
    }
    let _ = writeln!(out, "TORSDOF {torsdof}");
    Ok(())
}

fn format_sdf_coord(
    val: f64,
    atom_index: usize,
    axis: &'static str,
) -> Result<String, WriterError> {
    let cleaned = clean_zero(val, 0.00005);
    let formatted = format!("{cleaned:10.4}");
    if formatted.len() != 10 {
        return Err(WriterError::CoordinateOutOfRange { atom_index, axis });
    }
    Ok(formatted)
}

fn sdf_atom_charge_code(formal_charge: Option<i8>) -> u8 {
    match formal_charge {
        Some(3) => 1,
        Some(2) => 2,
        Some(1) => 3,
        Some(-1) => 5,
        Some(-2) => 6,
        Some(-3) => 7,
        _ => 0,
    }
}

fn sdf_bond_type(order: BondOrder) -> u8 {
    match order {
        BondOrder::Single => 1,
        BondOrder::Double => 2,
        BondOrder::Triple => 3,
        BondOrder::Aromatic => 4,
    }
}

fn write_sdf_property_chunks(out: &mut String, tag: &str, entries: &[(usize, i32)]) {
    for chunk in entries.chunks(8) {
        let _ = write!(out, "M  {tag}{:>3}", chunk.len());
        for &(atom_1based, value) in chunk {
            let _ = write!(out, " {atom_1based:>3} {value:>3}");
        }
        let _ = writeln!(out);
    }
}

/// Format ranked poses as a deterministic SDF V2000 file.
///
/// Fails explicitly if [`BondSource::Unknown`] (no invented bond orders).
/// Preserves exact [`PreparedMolecule`] atom order, authoritative bond orders,
/// formal charges, isotopes, hydrogen policy metadata, and a reversible
/// 1-based SDF index to PDBQT serial map (`FERRUMDOCK_ATOM_SERIAL_MAP`).
pub fn format_poses_sdf(
    ligand: &PreparedMolecule,
    poses: &[PoseOutputRecord],
    meta: &OutputMetadata,
) -> Result<String, WriterError> {
    if ligand.provenance.bond_source != BondSource::AuthoritativeGraph {
        return Err(WriterError::MissingAuthoritativeGraph);
    }
    format_sdf(ligand, poses, meta, None, None)
}

pub(crate) fn format_dataset_sdf(
    ligand: &PreparedMolecule,
    pose: &PoseOutputRecord,
    meta: &OutputMetadata,
    tag: DatasetSdfTag<'_>,
) -> Result<String, WriterError> {
    dataset_sdf_value(&ligand.provenance.molecule_id)?;
    format_sdf(ligand, std::slice::from_ref(pose), meta, Some(tag), None)
}

fn is_unicode_format(ch: char) -> bool {
    // Unicode 16.0.0 General_Category=Cf, generated from Python's unicodedata.
    matches!(
        ch,
        '\u{ad}'
            | '\u{600}'..='\u{605}'
            | '\u{61c}'
            | '\u{6dd}'
            | '\u{70f}'
            | '\u{890}'..='\u{891}'
            | '\u{8e2}'
            | '\u{180e}'
            | '\u{200b}'..='\u{200f}'
            | '\u{202a}'..='\u{202e}'
            | '\u{2060}'..='\u{2064}'
            | '\u{2066}'..='\u{206f}'
            | '\u{feff}'
            | '\u{fff9}'..='\u{fffb}'
            | '\u{110bd}'
            | '\u{110cd}'
            | '\u{13430}'..='\u{1343f}'
            | '\u{1bca0}'..='\u{1bca3}'
            | '\u{1d173}'..='\u{1d17a}'
            | '\u{e0001}'
            | '\u{e0020}'..='\u{e007f}'
    )
}

fn unsafe_dataset_text(field: &str) -> WriterError {
    WriterError::InvalidPose(format!("dataset {field} contains unsafe text"))
}

fn dataset_text_line<'a>(value: &'a str, field: &str) -> Result<&'a str, WriterError> {
    if value
        .chars()
        .any(|ch| ch.is_control() || is_unicode_format(ch) || matches!(ch, '\u{2028}' | '\u{2029}'))
    {
        return Err(unsafe_dataset_text(field));
    }
    Ok(value)
}

fn dataset_sdf_value(value: &str) -> Result<&str, WriterError> {
    let value = dataset_text_line(value, "SDF metadata")?;
    let trimmed = value.trim_start();
    if trimmed.is_empty() || trimmed.starts_with('>') || value.contains("$$$$") {
        return Err(unsafe_dataset_text("SDF metadata"));
    }
    Ok(value)
}

fn contains_extra_dataset_field(value: &str) -> bool {
    // Spaces can occur within a value, but a following key=value would
    // introduce another field in the generated metadata line.
    value
        .split_once(char::is_whitespace)
        .is_some_and(|(_, tail)| tail.split_whitespace().any(|word| word.contains('=')))
}

fn dataset_sdf_execution_value(value: &str) -> Result<&str, WriterError> {
    let value = dataset_sdf_value(value)?;
    if contains_extra_dataset_field(value) {
        return Err(unsafe_dataset_text("SDF execution metadata"));
    }
    Ok(value)
}

fn dataset_pdbqt_value(value: &str) -> Result<&str, WriterError> {
    let value = dataset_text_line(value, "PDBQT metadata")?;
    if !value.is_ascii() || value.trim().is_empty() || contains_extra_dataset_field(value) {
        return Err(unsafe_dataset_text("PDBQT metadata"));
    }
    Ok(value)
}

fn dataset_sdf_number(value: f64) -> String {
    let decimal = value.to_string();
    if decimal.len() > 200 {
        format!("{value:e}")
    } else {
        decimal
    }
}

fn sdf_score_number(value: f64, dataset: Option<DatasetSdfTag<'_>>) -> String {
    if dataset.is_some() {
        dataset_sdf_number(value)
    } else {
        format!("{value:.6}")
    }
}

fn format_sdf(
    ligand: &PreparedMolecule,
    poses: &[PoseOutputRecord],
    meta: &OutputMetadata,
    dataset: Option<DatasetSdfTag<'_>>,
    refined: Option<RefinedTags<'_>>,
) -> Result<String, WriterError> {
    if ligand.provenance.bond_source != BondSource::AuthoritativeGraph {
        return Err(WriterError::MissingAuthoritativeGraph);
    }
    validate_ligand_and_poses(ligand, poses)?;
    if ligand.atoms.len() > 999 || ligand.bonds.len() > 999 {
        return Err(WriterError::SdfLimitExceeded {
            atoms: ligand.atoms.len(),
            bonds: ligand.bonds.len(),
        });
    }

    let atom_serial_map: String = ligand
        .atoms
        .iter()
        .enumerate()
        .map(|(idx, atom)| format!("{}:{}", idx + 1, atom.raw.serial))
        .collect::<Vec<_>>()
        .join(",");

    let (chg_entries, iso_entries) = atom_properties(ligand);

    let h_policy = hydrogen_policy_label(meta.hydrogen_policy);
    let b_source = bond_source_label(meta.bond_source);
    let [molecule_id, backend, optimizer] = if dataset.is_some() {
        [
            dataset_sdf_value(&meta.molecule_id)?,
            dataset_sdf_execution_value(&meta.backend)?,
            dataset_sdf_execution_value(&meta.optimizer)?,
        ]
    } else {
        [&meta.molecule_id, &meta.backend, &meta.optimizer].map(String::as_str)
    };

    let mut out = String::new();
    for (i, pose) in poses.iter().enumerate() {
        let s = &pose.score;
        let title = format!("{molecule_id}_mode_{}", pose.rank);
        let title_trimmed: String = title.chars().take(80).collect();
        let _ = writeln!(out, "{title_trimmed}");
        let _ = writeln!(out, "  FerrumDk          3D");
        let _ = writeln!(
            out,
            "hydrogen_policy={h_policy} bond_source={b_source} rank={}",
            pose.rank
        );
        write_sdf_body(&mut out, ligand, &pose.coords, &chg_entries, &iso_entries)?;

        if let Some(tag) = dataset {
            for (name, value) in [
                ("FERRUMDOCK_POSE_ID", tag.pose_id),
                ("FERRUMDOCK_RUN_ID", tag.run_id),
                ("FERRUMDOCK_TASK_ID", tag.task_id),
                ("FERRUMDOCK_ATTEMPT_ID", tag.attempt_id),
                ("FERRUMDOCK_RANK_SCOPE", tag.rank_scope),
                ("FERRUMDOCK_RMSD_METRIC", tag.metric),
                (
                    "FERRUMDOCK_RECEPTOR_CONFORMER_ID",
                    tag.receptor_conformer_id,
                ),
                ("FERRUMDOCK_LIGAND_CONFORMER_ID", tag.ligand_conformer_id),
                ("FERRUMDOCK_LIGAND_PREPARED_ID", tag.ligand_prepared_id),
                ("FERRUMDOCK_FRAME_ID", tag.frame_id),
                ("FERRUMDOCK_SCORING_PROFILE", tag.scoring_profile),
                ("FERRUMDOCK_SCORE_DIRECTION", tag.score_direction),
                ("FERRUMDOCK_SCORE_UNIT", "kcal/mol"),
                ("FERRUMDOCK_EVALUATION_MODE", tag.evaluation_mode),
                ("FERRUMDOCK_RANK_ROLE", "retained"),
            ] {
                let value = dataset_sdf_value(value)?;
                let _ = writeln!(out, ">  <{name}>\n{value}\n");
            }
        }
        if let Some(tag) = refined {
            let r = &tag.rows[i];
            let _ = writeln!(
                out,
                ">  <FERRUMDOCK_SEARCH_SCORING_PROFILE>\n{}\n",
                tag.search
            );
            let _ = writeln!(out, ">  <FERRUMDOCK_REFINE_PROFILE_ID>\n{}\n", tag.profile);
            for (name, value) in r.ferrum_fields() {
                let name = name.to_ascii_uppercase();
                let _ = writeln!(out, ">  <FERRUMDOCK_{name}>\n{value:.6}\n");
            }
        }
        let tags: [(&str, String); 15] = [
            ("FERRUMDOCK_MOLECULE_ID", molecule_id.to_string()),
            ("FERRUMDOCK_RANK", pose.rank.to_string()),
            ("FERRUMDOCK_CANDIDATE_ID", pose.candidate_id.to_string()),
            ("FERRUMDOCK_CHAIN_ID", pose.chain_id.to_string()),
            ("FERRUMDOCK_PROPOSAL_INDEX", pose.proposal_index.to_string()),
            (
                "FERRUMDOCK_REPORTED_SCORE",
                sdf_score_number(s.reported_score, dataset),
            ),
            (
                "FERRUMDOCK_INTERMOLECULAR",
                sdf_score_number(s.intermolecular, dataset),
            ),
            (
                "FERRUMDOCK_INTRAMOLECULAR",
                sdf_score_number(s.intramolecular, dataset),
            ),
            (
                "FERRUMDOCK_INTRA_REFERENCE",
                sdf_score_number(s.intramolecular_reference, dataset),
            ),
            (
                "FERRUMDOCK_BOX_PENALTY",
                sdf_score_number(s.box_penalty, dataset),
            ),
            (
                if refined.is_some() {
                    "FERRUMDOCK_REFINED_OBJECTIVE"
                } else {
                    "FERRUMDOCK_SEARCH_OBJECTIVE"
                },
                sdf_score_number(s.search_objective, dataset),
            ),
            (
                "FERRUMDOCK_RMSD_FROM_BEST",
                sdf_score_number(pose.rmsd_from_best, dataset),
            ),
            ("FERRUMDOCK_HYDROGEN_POLICY", h_policy.to_owned()),
            ("FERRUMDOCK_ATOM_SERIAL_MAP", atom_serial_map.clone()),
            (
                "FERRUMDOCK_EXECUTION",
                format!("backend={backend} optimizer={optimizer} seed={}", meta.seed),
            ),
        ];
        for (name, value) in tags {
            let _ = writeln!(out, ">  <{name}>");
            let _ = writeln!(out, "{value}");
            let _ = writeln!(out);
        }
        if let Some(tag) = dataset {
            for (name, value) in [
                (
                    "FERRUMDOCK_CONSTRAINT_PENALTY",
                    dataset_sdf_number(s.constraint_penalty),
                ),
                (
                    "FERRUMDOCK_ROTATIONAL_WEIGHT",
                    dataset_sdf_number(s.rotational_weight),
                ),
                (
                    "FERRUMDOCK_CONFORMATIONAL_DIVISOR",
                    dataset_sdf_number(s.conformational_divisor),
                ),
                (
                    "FERRUMDOCK_EFFECTIVE_TORSIONS",
                    dataset_sdf_number(s.vina_effective_torsions),
                ),
                (
                    "FERRUMDOCK_ACTIVE_TORSION_COUNT",
                    s.active_torsion_count.to_string(),
                ),
                (
                    "FERRUMDOCK_REPORTED_TORSDOF",
                    s.reported_torsdof
                        .map_or_else(|| "unavailable".to_owned(), |n| n.to_string()),
                ),
                (
                    "FERRUMDOCK_MAX_BOX_VIOLATION",
                    dataset_sdf_number(pose.max_box_violation),
                ),
                ("FERRUMDOCK_FEASIBLE", pose.feasible.to_string()),
            ] {
                let _ = writeln!(out, ">  <{name}>\n{value}\n");
            }
            for (name, value) in tag.refinement {
                let serialized = value.map_or_else(|| "unavailable".to_owned(), dataset_sdf_number);
                let _ = writeln!(
                    out,
                    ">  <FERRUMDOCK_HISTORICAL_{}>\n{serialized}\n",
                    name.to_ascii_uppercase()
                );
            }
        }
        let _ = writeln!(out, "$$$$");
    }

    Ok(out)
}

type AtomPropertyEntries = Vec<(usize, i32)>;
fn atom_properties(ligand: &PreparedMolecule) -> (AtomPropertyEntries, AtomPropertyEntries) {
    let mut chg_entries = Vec::new();
    let mut iso_entries = Vec::new();
    for (idx, atom) in ligand.atoms.iter().enumerate() {
        if let Some(q) = atom.formal_charge {
            if q != 0 {
                chg_entries.push((idx + 1, i32::from(q)));
            }
        }
        if let Some(iso) = atom.isotope {
            iso_entries.push((idx + 1, i32::from(iso)));
        }
    }

    (chg_entries, iso_entries)
}

fn write_sdf_body(
    out: &mut String,
    ligand: &PreparedMolecule,
    coords: &[Vec3],
    chg_entries: &[(usize, i32)],
    iso_entries: &[(usize, i32)],
) -> Result<(), WriterError> {
    let _ = writeln!(
        out,
        "{:>3}{:>3}  0  0  0  0  0  0  0  0999 V2000",
        ligand.atoms.len(),
        ligand.bonds.len()
    );

    for (idx, (atom, &pos)) in ligand.atoms.iter().zip(coords).enumerate() {
        let x = format_sdf_coord(pos.x, idx, "x")?;
        let y = format_sdf_coord(pos.y, idx, "y")?;
        let z = format_sdf_coord(pos.z, idx, "z")?;
        let sym = atom.element.symbol();
        let chg = sdf_atom_charge_code(atom.formal_charge);
        let _ = writeln!(
            out,
            "{x}{y}{z} {sym:<3} 0{chg:>3}  0  0  0  0  0  0  0  0  0  0"
        );
    }

    for bond in &ligand.bonds {
        let _ = writeln!(
            out,
            "{:>3}{:>3}{:>3}  0  0  0  0",
            bond.atom_a + 1,
            bond.atom_b + 1,
            sdf_bond_type(bond.order)
        );
    }

    write_sdf_property_chunks(out, "CHG", chg_entries);
    write_sdf_property_chunks(out, "ISO", iso_entries);
    let _ = writeln!(out, "M  END");

    Ok(())
}

fn is_score_remark(remark: &str) -> bool {
    let payload = remark.strip_prefix("REMARK").unwrap_or(remark).trim_start();
    [
        "VINA RESULT:",
        "FERRUMDOCK ",
        "INTER:",
        "INTRA:",
        "INTER + INTRA:",
        "UNBOUND:",
    ]
    .iter()
    .any(|prefix| payload.starts_with(prefix))
}

/// Serialize an isolated minimization using its native profile label and score.
/// The PDBQT body and V2000 connection table use the docking writer's exact
/// atom-order, topology, hydrogen and coordinate-formatting logic.
pub(crate) fn minimized_structures(
    ligand: &PreparedMolecule,
    coords: &[Vec3],
    profile: &str,
    score: f64,
) -> Result<(String, String), WriterError> {
    profile_structures(ligand, coords, profile, score, None)
}

#[derive(Clone, Copy)]
pub(crate) struct DockPoseTags {
    pub rank: usize,
    pub candidate_id: u64,
    pub chain_id: usize,
    pub proposal_index: usize,
    pub box_penalty: f64,
    pub search_objective: f64,
}

pub(crate) fn profile_structures(
    ligand: &PreparedMolecule,
    coords: &[Vec3],
    profile: &str,
    score: f64,
    dock: Option<DockPoseTags>,
) -> Result<(String, String), WriterError> {
    if ligand.provenance.bond_source != BondSource::AuthoritativeGraph {
        return Err(WriterError::MissingAuthoritativeGraph);
    }
    if ligand.atoms.len() > 999 || ligand.bonds.len() > 999 {
        return Err(WriterError::SdfLimitExceeded {
            atoms: ligand.atoms.len(),
            bonds: ligand.bonds.len(),
        });
    }
    if coords.len() != ligand.atoms.len()
        || !score.is_finite()
        || coords.iter().any(|p| !p.is_finite())
    {
        return Err(WriterError::InvalidPose(
            "invalid minimized coordinates or score".to_owned(),
        ));
    }
    let rank = dock.map_or(1, |pose| pose.rank);
    let mut pdbqt = format!(
        "MODEL    {rank}\nREMARK FERRUMDOCK PROFILE={profile} REPORTED_SCORE_KCAL_MOL={score:.8}\n"
    );
    if let Some(pose) = dock {
        writeln!(pdbqt, "REMARK FERRUMDOCK RANK={rank} CANDIDATE_ID={} CHAIN_ID={} PROPOSAL_INDEX={} BOX_PENALTY={:.8} SEARCH_OBJECTIVE={:.8}",pose.candidate_id,pose.chain_id,pose.proposal_index,pose.box_penalty,pose.search_objective).unwrap();
    }
    for remark in &ligand.remarks {
        if !is_score_remark(remark) {
            let _ = writeln!(pdbqt, "{remark}");
        }
    }
    write_pdbqt_body(
        &mut pdbqt,
        ligand,
        coords,
        &ligand.root_atom_indices.iter().copied().collect(),
        &branch_bounds(ligand)?,
        ligand
            .reported_torsdof
            .unwrap_or(ligand.active_torsion_count),
    )?;
    pdbqt.push_str("ENDMDL\n");
    let title: String = ligand.provenance.molecule_id.chars().take(80).collect();
    let policy = hydrogen_policy_label(ligand.provenance.hydrogen_policy);
    let mut sdf =
        format!("{title}\n  FerrumDk          3D\nhydrogen_policy={policy} profile={profile}\n");
    let (charge, isotope) = atom_properties(ligand);
    write_sdf_body(&mut sdf, ligand, coords, &charge, &isotope)?;
    let serials: Vec<_> = ligand
        .atoms
        .iter()
        .enumerate()
        .map(|(i, a)| format!("{}:{}", i + 1, a.raw.serial))
        .collect();
    let _ = writeln!(sdf, ">  <FERRUMDOCK_PROFILE>\n{profile}\n");
    let _ = writeln!(sdf, ">  <FERRUMDOCK_REPORTED_SCORE_KCAL_MOL>\n{score:.8}\n");
    if let Some(pose) = dock {
        writeln!(sdf, ">  <FERRUMDOCK_RANK>\n{rank}\n").unwrap();
        writeln!(sdf, ">  <FERRUMDOCK_CANDIDATE_ID>\n{}\n", pose.candidate_id).unwrap();
        writeln!(sdf, ">  <FERRUMDOCK_CHAIN_ID>\n{}\n", pose.chain_id).unwrap();
        writeln!(
            sdf,
            ">  <FERRUMDOCK_PROPOSAL_INDEX>\n{}\n",
            pose.proposal_index
        )
        .unwrap();
        writeln!(
            sdf,
            ">  <FERRUMDOCK_BOX_PENALTY>\n{:.8}\n",
            pose.box_penalty
        )
        .unwrap();
        writeln!(
            sdf,
            ">  <FERRUMDOCK_SEARCH_OBJECTIVE>\n{:.8}\n",
            pose.search_objective
        )
        .unwrap();
    }
    let _ = writeln!(
        sdf,
        ">  <FERRUMDOCK_ATOM_SERIAL_MAP>\n{}\n\n$$$$",
        serials.join(",")
    );
    Ok((pdbqt, sdf))
}

#[cfg(test)]
mod tests {
    use super::*;
    use fd_chem::{load_prepared_molecule, parse_ligand_pdbqt, prepare_molecule};
    use fd_core::ScoreDirection;
    use fd_scoring::EvaluationMode;
    use std::path::PathBuf;

    fn fixture(rel: &str) -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures")
            .join(rel)
    }

    fn dummy_score() -> ReportedScore {
        ReportedScore {
            intermolecular: -6.1,
            intramolecular: -0.2,
            intramolecular_reference: -0.2,
            box_penalty: 0.0,
            constraint_penalty: 0.0,
            search_objective: -6.3,
            vina_effective_torsions: 0.5,
            active_torsion_count: 1,
            reported_torsdof: Some(1),
            rotational_weight: 0.05846,
            conformational_divisor: 1.02923,
            reported_score: -6.1 / 1.02923,
            direction: ScoreDirection::LowerIsBetter,
            evaluation_mode: EvaluationMode::Grid,
        }
    }

    fn meta(ligand: &PreparedMolecule) -> OutputMetadata {
        OutputMetadata {
            molecule_id: ligand.provenance.molecule_id.clone(),
            hydrogen_policy: ligand.provenance.hydrogen_policy,
            bond_source: ligand.provenance.bond_source,
            typing_policy: ligand.provenance.typing_policy.clone(),
            backend: "cpu".to_owned(),
            optimizer: "opt00".to_owned(),
            seed: 0,
        }
    }

    #[test]
    fn ferrum_docked_modes_match_candidate_identity_and_objective() {
        let ligand = load_prepared_molecule(&fixture("pdb_complexes/1stp/ligand.fdmol")).unwrap();
        let coords: Vec<_> = ligand
            .atoms
            .iter()
            .map(|atom| atom.raw.position_angstrom)
            .collect();
        for (rank, candidate_id) in [(1, 41), (2, 15)] {
            let tags = DockPoseTags {
                rank,
                candidate_id,
                chain_id: rank + 2,
                proposal_index: 7,
                box_penalty: 0.25,
                search_objective: -6.25,
            };
            let (model, sdf) =
                profile_structures(&ligand, &coords, "ferrum-s0", -6.5, Some(tags)).unwrap();
            assert!(model.starts_with(&format!("MODEL    {rank}\n")));
            assert!(model.contains(&format!(
                "RANK={rank} CANDIDATE_ID={candidate_id} CHAIN_ID={} PROPOSAL_INDEX=7",
                rank + 2
            )));
            assert!(sdf.contains(&format!(">  <FERRUMDOCK_RANK>\n{rank}\n")));
            assert!(sdf.contains(&format!(">  <FERRUMDOCK_CANDIDATE_ID>\n{candidate_id}\n")));
            for (key, value) in [
                ("REPORTED_SCORE_KCAL_MOL", "-6.50000000"),
                ("BOX_PENALTY", "0.25000000"),
                ("SEARCH_OBJECTIVE", "-6.25000000"),
            ] {
                assert!(model.contains(&format!("{key}={value}")));
                assert!(sdf.contains(&format!(">  <FERRUMDOCK_{key}>\n{value}\n")));
            }
        }
    }

    #[test]
    fn ferrum_structures_separate_box_penalized_objective_from_reported_energy() {
        let ligand = load_prepared_molecule(&fixture("pdb_complexes/1stp/ligand.fdmol")).unwrap();
        let score = ReportedScore {
            intermolecular: -6.0,
            intramolecular: -0.5,
            intramolecular_reference: 0.0,
            box_penalty: 0.25,
            search_objective: -6.25,
            reported_score: -6.5,
            evaluation_mode: EvaluationMode::Direct,
            ..dummy_score()
        };
        let pose = PoseOutputRecord {
            rank: 1,
            candidate_id: 0,
            chain_id: 0,
            proposal_index: 0,
            coords: ligand
                .atoms
                .iter()
                .map(|a| a.raw.position_angstrom)
                .collect(),
            score,
            rmsd_from_best: 0.0,
            max_box_violation: 0.01,
            feasible: false,
        };
        let row = crate::manifest::PoseRefinementRecord {
            search_rank_rmsd: Some((1, 0.0)),
            direct_intermolecular: -6.0,
            direct_intramolecular: -0.5,
            direct_reported_score: -6.5,
            grid_intermolecular: -2.5,
            grid_intramolecular: -0.5,
            grid_reported_score: -2.0,
            search_score: -3.0,
            direct_pre_score: -6.125,
            direct_post_score: -6.25,
            energy_delta: -0.125,
            refinement_rmsd_delta_angstrom: 0.125,
        };
        let (pdbqt, sdf) = ferrum_refined_structures(
            &ligand,
            &[pose],
            &meta(&ligand),
            ("vina", fd_scoring::ferrum::PROFILE_ID),
            &[row],
        )
        .unwrap();

        let field = |key: &str| {
            let prefix = format!("{key}=");
            pdbqt
                .split_ascii_whitespace()
                .find_map(|token| token.strip_prefix(&prefix))
                .unwrap()
                .parse::<f64>()
                .unwrap()
        };
        assert_eq!(field("SEARCH_OBJECTIVE_SEARCH_STAGE"), -3.0);
        assert_eq!(field("REFINED_REPORTED_SCORE"), -6.5);
        assert_eq!(field("INTER") + field("INTRA"), -6.5);
        assert_eq!(field("BOX_PENALTY"), 0.25);
        assert_eq!(field("REFINED_OBJECTIVE"), -6.25);
        assert_eq!(
            field("REFINED_REPORTED_SCORE") + field("BOX_PENALTY"),
            -6.25
        );
        for (name, value) in [
            ("SEARCH_OBJECTIVE_SEARCH_STAGE", -3.0),
            ("REFINED_REPORTED_SCORE", -6.5),
            ("BOX_PENALTY", 0.25),
            ("REFINED_OBJECTIVE", -6.25),
        ] {
            assert!(sdf.contains(&format!(">  <FERRUMDOCK_{name}>\n{value:.6}\n")));
        }
    }

    #[test]
    fn pdbqt_writer_round_trips_nested_branches_and_noncontiguous_serials() {
        let ligand = load_prepared_molecule(&fixture("two_torsion_ligand.fdmol")).unwrap();
        let coords: Vec<Vec3> = ligand
            .atoms
            .iter()
            .map(|a| a.raw.position_angstrom + Vec3::new(1.25, -0.5, 0.25))
            .collect();
        let pose = PoseOutputRecord {
            rank: 1,
            candidate_id: 0,
            chain_id: 0,
            proposal_index: 3,
            coords: coords.clone(),
            score: dummy_score(),
            rmsd_from_best: 0.0,
            max_box_violation: 0.0,
            feasible: true,
        };
        let pdbqt_text = format_poses_pdbqt(&ligand, &[pose], &meta(&ligand)).unwrap();
        assert!(pdbqt_text.contains("MODEL    1\n"));
        assert!(pdbqt_text.contains("REMARK VINA RESULT:"));
        assert!(pdbqt_text.contains("ENDMDL\n"));

        // Strip MODEL/ENDMDL and verify the pose body round-trips through parse_ligand_pdbqt.
        let inner: String = pdbqt_text
            .lines()
            .filter(|l| !l.starts_with("MODEL") && !l.starts_with("ENDMDL"))
            .flat_map(|l| [l, "\n"])
            .collect();
        let reparsed = parse_ligand_pdbqt(&inner).unwrap();
        assert_eq!(reparsed.atoms.len(), ligand.atoms.len());
        assert_eq!(reparsed.torsdof, ligand.reported_torsdof.unwrap());
        assert_eq!(reparsed.branches, ligand.branches);
        for (orig, back) in ligand.atoms.iter().zip(&reparsed.atoms) {
            assert_eq!(orig.raw.serial, back.serial);
            assert_eq!(orig.raw.atom_name, back.atom_name);
            assert_eq!(orig.raw.ad_type, back.ad_type);
            assert_eq!(orig.raw.partial_charge, back.partial_charge);
        }
        for (expected, back) in coords.iter().zip(&reparsed.atoms) {
            assert!((*expected - back.position_angstrom).norm() < 1e-3);
        }
    }

    #[test]
    fn minimized_structure_preserves_preparation_and_drops_old_score_remarks() {
        let mut ligand =
            load_prepared_molecule(&fixture("pdb_complexes/3ptb/ligand.fdmol")).unwrap();
        ligand.remarks.extend([
            "REMARK VINA RESULT: -123.0".to_owned(),
            "REMARK INTER + INTRA: -400.0".to_owned(),
            "REMARK FERRUMDOCK PROFILE=old".to_owned(),
            "REMARK preparation trace".to_owned(),
        ]);
        let coords: Vec<_> = ligand
            .atoms
            .iter()
            .map(|a| a.raw.position_angstrom)
            .collect();
        let (pdbqt, _) = minimized_structures(&ligand, &coords, "ad4", -1.0).unwrap();
        assert!(pdbqt.contains("PROFILE=ad4"));
        assert!(pdbqt.contains("REMARK preparation trace"));
        assert!(!pdbqt.contains("VINA RESULT"));
        assert!(!pdbqt.contains("INTER + INTRA:"));
        assert!(!pdbqt.contains("PROFILE=old"));
    }

    #[test]
    fn sdf_writer_preserves_order_serial_map_bonds_and_rejects_unknown_graph() {
        let ligand = load_prepared_molecule(&fixture("pdb_complexes/3ptb/ligand.fdmol")).unwrap();
        let coords: Vec<Vec3> = ligand
            .atoms
            .iter()
            .map(|a| a.raw.position_angstrom)
            .collect();
        let pose = PoseOutputRecord {
            rank: 1,
            candidate_id: 7,
            chain_id: 2,
            proposal_index: 4,
            coords,
            score: dummy_score(),
            rmsd_from_best: 0.0,
            max_box_violation: 0.0,
            feasible: true,
        };
        let sdf = format_poses_sdf(&ligand, &[pose.clone()], &meta(&ligand)).unwrap();
        assert!(sdf.contains("3ptb-ligand-BEN_mode_1\n"));
        assert!(sdf.contains(" 12 12  0  0  0  0  0  0  0  0999 V2000\n"));
        assert!(sdf.contains(">  <FERRUMDOCK_ATOM_SERIAL_MAP>\n1:1,2:2,3:3,4:4,5:5,6:6,7:7,8:8,9:9,10:10,11:11,12:12\n"));
        assert!(sdf.contains(">  <FERRUMDOCK_HYDROGEN_POLICY>\nunited-nonpolar-polar-retained\n"));
        assert!(sdf.ends_with("$$$$\n"));

        // Unknown bond_source must be rejected rather than inventing bond orders.
        let mut unknown = ligand.clone();
        unknown.provenance.bond_source = BondSource::Unknown;
        let err = format_poses_sdf(&unknown, &[pose], &meta(&unknown)).unwrap_err();
        assert_eq!(err, WriterError::MissingAuthoritativeGraph);

        // Also check PDBQT round-trip for 10gs (16 nested branches).
        let g10 = load_prepared_molecule(&fixture("pdb_complexes/10gs/ligand.fdmol")).unwrap();
        let g10_pose = PoseOutputRecord {
            rank: 1,
            candidate_id: 0,
            chain_id: 0,
            proposal_index: 0,
            coords: g10.atoms.iter().map(|a| a.raw.position_angstrom).collect(),
            score: dummy_score(),
            rmsd_from_best: 0.0,
            max_box_violation: 0.0,
            feasible: true,
        };
        let g10_pdbqt = format_poses_pdbqt(&g10, &[g10_pose], &meta(&g10)).unwrap();
        let inner: String = g10_pdbqt
            .lines()
            .filter(|l| !l.starts_with("MODEL") && !l.starts_with("ENDMDL"))
            .flat_map(|l| [l, "\n"])
            .collect();
        let fdmol_text =
            std::fs::read_to_string(fixture("pdb_complexes/10gs/ligand.fdmol")).unwrap();
        let unhashed: String = fdmol_text
            .lines()
            .filter(|l| !l.starts_with("input_sha256 "))
            .flat_map(|l| [l, "\n"])
            .collect();
        let reparsed = prepare_molecule(&unhashed, &inner).unwrap();
        assert_eq!(reparsed.atoms.len(), g10.atoms.len());
        assert_eq!(reparsed.branches, g10.branches);
    }

    fn dataset_pose(ligand: &PreparedMolecule) -> PoseOutputRecord {
        PoseOutputRecord {
            rank: 1,
            candidate_id: 1,
            chain_id: 0,
            proposal_index: 1,
            coords: ligand
                .atoms
                .iter()
                .map(|a| a.raw.position_angstrom)
                .collect(),
            score: dummy_score(),
            rmsd_from_best: -0.0,
            max_box_violation: 0.0,
            feasible: true,
        }
    }

    fn dataset_sdf_tag() -> DatasetSdfTag<'static> {
        DatasetSdfTag {
            pose_id: "pose-1",
            run_id: "run-1",
            metric: "heavy-atom-rmsd",
            task_id: "task-1",
            attempt_id: "attempt-1",
            rank_scope: "scope-1",
            receptor_conformer_id: "receptor-1",
            ligand_conformer_id: "ligand-1",
            ligand_prepared_id: "prepared-1",
            frame_id: "frame-1",
            scoring_profile: "vina",
            score_direction: "lower-is-better",
            evaluation_mode: "direct",
            refinement: &[],
        }
    }

    fn sdf_property<'a>(sdf: &'a str, name: &str) -> &'a str {
        sdf.split_once(&format!(">  <FERRUMDOCK_{name}>\n"))
            .unwrap()
            .1
            .lines()
            .next()
            .unwrap()
    }

    #[test]
    fn dataset_sdf_rejects_unsafe_property_values() {
        let ligand = load_prepared_molecule(&fixture("pdb_complexes/3ptb/ligand.fdmol")).unwrap();
        let pose = dataset_pose(&ligand);
        let mut metadata = meta(&ligand);
        let tag = dataset_sdf_tag();

        for unsafe_value in [
            "ligand\n$$$$\n>  <INJECTED>",
            "$$\u{200d}$$",
            "\u{feff}> (17) <INJECTED>",
            " >  DT123",
            "metric\u{2028}continuation",
            "metric\u{2029}continuation",
            "metric\tcontinuation",
            "\u{200b}",
        ] {
            metadata.molecule_id = unsafe_value.to_owned();
            assert!(format_dataset_sdf(&ligand, &pose, &metadata, tag).is_err());
            let unsafe_tag = DatasetSdfTag {
                metric: unsafe_value,
                ..tag
            };
            assert!(format_dataset_sdf(&ligand, &pose, &meta(&ligand), unsafe_tag).is_err());
        }
    }

    #[test]
    fn dataset_structure_exports_preserve_or_reject_identifiers() {
        let mut ligand =
            load_prepared_molecule(&fixture("pdb_complexes/3ptb/ligand.fdmol")).unwrap();
        let pose = dataset_pose(&ligand);
        let mut metadata = meta(&ligand);
        let sdf_tag = dataset_sdf_tag();
        let pdbqt_tag = DatasetPoseTag {
            pose_id: sdf_tag.pose_id,
            metric: sdf_tag.metric,
            scoring_profile: None,
        };

        for unsafe_id in [
            "liga\u{200c}nd",
            "liga\u{200d}nd",
            "liga\u{202e}nd",
            "liga\tnd",
        ] {
            metadata.molecule_id = unsafe_id.to_owned();
            assert!(format_dataset_sdf(&ligand, &pose, &metadata, sdf_tag).is_err());
            assert!(format_dataset_pdbqt(&ligand, &pose, &metadata, pdbqt_tag).is_err());
            assert!(format_dataset_sdf(
                &ligand,
                &pose,
                &meta(&ligand),
                DatasetSdfTag {
                    pose_id: unsafe_id,
                    ..sdf_tag
                },
            )
            .is_err());
            assert!(format_dataset_pdbqt(
                &ligand,
                &pose,
                &meta(&ligand),
                DatasetPoseTag {
                    pose_id: unsafe_id,
                    ..pdbqt_tag
                },
            )
            .is_err());
        }

        ligand.provenance.molecule_id = "ligand<Aé".to_owned();
        let metadata = meta(&ligand);
        let sdf = format_dataset_sdf(&ligand, &pose, &metadata, sdf_tag).unwrap();
        assert!(sdf.starts_with("ligand<Aé_mode_1\n"));
        assert_eq!(sdf_property(&sdf, "MOLECULE_ID"), "ligand<Aé");
        assert_eq!(sdf_property(&sdf, "POSE_ID"), sdf_tag.pose_id);
        assert!(!sdf.contains("FERRUMDOCK_HISTORICAL_"));
        assert!(format_dataset_pdbqt(&ligand, &pose, &metadata, pdbqt_tag).is_err());
    }

    #[test]
    fn dataset_sdf_execution_values_reject_extra_fields() {
        let ligand = load_prepared_molecule(&fixture("pdb_complexes/3ptb/ligand.fdmol")).unwrap();
        let pose = dataset_pose(&ligand);
        let tag = dataset_sdf_tag();

        for metadata in [
            OutputMetadata {
                backend: "cpu optimizer=spoofed".to_owned(),
                ..meta(&ligand)
            },
            OutputMetadata {
                optimizer: "opt00 seed=1".to_owned(),
                ..meta(&ligand)
            },
            OutputMetadata {
                optimizer: "opt00\u{a0}seed=1".to_owned(),
                ..meta(&ligand)
            },
        ] {
            assert_eq!(
                format_dataset_sdf(&ligand, &pose, &metadata, tag),
                Err(unsafe_dataset_text("SDF execution metadata")),
            );
        }

        let sdf = format_dataset_sdf(&ligand, &pose, &meta(&ligand), tag).unwrap();
        assert_eq!(
            sdf_property(&sdf, "EXECUTION"),
            "backend=cpu optimizer=opt00 seed=0"
        );
    }

    #[test]
    fn dataset_sdf_numbers_roundtrip_bits_within_data_line_limit() {
        let ligand = load_prepared_molecule(&fixture("pdb_complexes/3ptb/ligand.fdmol")).unwrap();
        let mut pose = dataset_pose(&ligand);
        let smallest = f64::from_bits(1);
        pose.score.reported_score = f64::MAX;
        pose.score.intermolecular = -f64::MAX;
        pose.score.intramolecular = smallest;
        pose.score.intramolecular_reference = -smallest;
        pose.score.box_penalty = 1.234_567_890_123_456_7e200;
        pose.score.search_objective = -1.234_567_890_123_456_7e200;
        pose.score.constraint_penalty = smallest;
        pose.score.rotational_weight = f64::MAX;
        pose.score.conformational_divisor = f64::MIN_POSITIVE;
        pose.score.vina_effective_torsions = 1.234_567_890_123_456_7e-200;
        pose.max_box_violation = smallest;
        let refinement = [
            ("direct_post_score".to_owned(), Some(-0.0)),
            ("direct_pre_score".to_owned(), None),
            ("search_score".to_owned(), Some(-f64::MIN_POSITIVE)),
        ];
        let tag = DatasetSdfTag {
            refinement: &refinement,
            ..dataset_sdf_tag()
        };

        let sdf = format_dataset_sdf(&ligand, &pose, &meta(&ligand), tag).unwrap();
        let score = &pose.score;
        for (name, expected) in [
            ("REPORTED_SCORE", score.reported_score),
            ("INTERMOLECULAR", score.intermolecular),
            ("INTRAMOLECULAR", score.intramolecular),
            ("INTRA_REFERENCE", score.intramolecular_reference),
            ("BOX_PENALTY", score.box_penalty),
            ("SEARCH_OBJECTIVE", score.search_objective),
            ("CONSTRAINT_PENALTY", score.constraint_penalty),
            ("ROTATIONAL_WEIGHT", score.rotational_weight),
            ("CONFORMATIONAL_DIVISOR", score.conformational_divisor),
            ("EFFECTIVE_TORSIONS", score.vina_effective_torsions),
            ("MAX_BOX_VIOLATION", pose.max_box_violation),
            ("HISTORICAL_SEARCH_SCORE", -f64::MIN_POSITIVE),
        ] {
            let serialized = sdf_property(&sdf, name);
            assert!(
                serialized.len() <= 200 && serialized.contains('e'),
                "{name}: {serialized}"
            );
            assert_eq!(
                serialized.parse::<f64>().unwrap().to_bits(),
                expected.to_bits(),
                "{name}"
            );
        }
        for name in ["RMSD_FROM_BEST", "HISTORICAL_DIRECT_POST_SCORE"] {
            assert_eq!(
                sdf_property(&sdf, name).parse::<f64>().unwrap().to_bits(),
                (-0.0_f64).to_bits()
            );
        }
        assert_eq!(
            sdf_property(&sdf, "HISTORICAL_DIRECT_PRE_SCORE"),
            "unavailable"
        );
        assert_eq!(dataset_sdf_number(-6.123_456_789), "-6.123456789");
        assert_eq!(sdf_score_number(-6.123_456_789, None), "-6.123457");
    }

    #[test]
    fn dataset_pdbqt_checks_metadata_and_sanitizes_emitted_remarks() {
        let mut ligand =
            load_prepared_molecule(&fixture("pdb_complexes/3ptb/ligand.fdmol")).unwrap();
        let pose = dataset_pose(&ligand);
        let mut metadata = meta(&ligand);
        let tag = DatasetPoseTag {
            pose_id: "pose-1",
            metric: "heavy-atom-rmsd",
            scoring_profile: None,
        };
        metadata.molecule_id = "benzamidine ligand".to_owned();
        metadata.typing_policy = "vina-xs".to_owned();
        metadata.backend = "cpu".to_owned();
        metadata.optimizer = "opt00".to_owned();
        ligand.remarks.extend([
            " REMARK preparation\u{202e} trace".to_owned(),
            "REMARK VI\u{200b}NA RESULT: -123.0".to_owned(),
            "REMARK FERRUMDOCK SCORE_KCAL_MOL=-400.0".to_owned(),
            "REMARK INTER + INTRA: -400.0".to_owned(),
        ]);
        let pdbqt = format_dataset_pdbqt(&ligand, &pose, &metadata, tag).unwrap();
        assert!(pdbqt.contains("POSE_ID=pose-1 RANK_SCOPE=0/final RMSD_METRIC=heavy-atom-rmsd"));
        assert!(pdbqt.contains("MOLECULE_ID=benzamidine ligand TYPING=vina-xs"));
        assert!(pdbqt.contains("BACKEND=cpu OPTIMIZER=opt00"));
        assert!(pdbqt.contains("\nREMARK preparation trace\n"));
        assert!(!pdbqt.contains("VINA RESULT:"));
        assert!(!pdbqt.contains("-400.0"));
        let (_, body) = pdbqt.split_once('\n').unwrap();
        let body = body.strip_suffix("ENDMDL\n").unwrap();
        assert!(parse_ligand_pdbqt(body).is_ok());

        for unsafe_value in [
            "value\nENDMDL",
            "value\rMODEL 2",
            "value\u{85}ROOT",
            "value\u{2029}ROOT",
            "value SEED\u{200b}=9",
            "value SEED=9",
        ] {
            let unsafe_tag = DatasetPoseTag {
                metric: unsafe_value,
                ..tag
            };
            assert!(format_dataset_pdbqt(&ligand, &pose, &metadata, unsafe_tag).is_err());
            for bad_meta in [
                OutputMetadata {
                    molecule_id: unsafe_value.to_owned(),
                    ..meta(&ligand)
                },
                OutputMetadata {
                    typing_policy: unsafe_value.to_owned(),
                    ..meta(&ligand)
                },
                OutputMetadata {
                    backend: unsafe_value.to_owned(),
                    ..meta(&ligand)
                },
                OutputMetadata {
                    optimizer: unsafe_value.to_owned(),
                    ..meta(&ligand)
                },
            ] {
                assert!(format_dataset_pdbqt(&ligand, &pose, &bad_meta, tag).is_err());
            }
        }
        for remark in [
            "REMARK text\nENDMDL",
            "EN\u{200b}DMDL",
            "REMARK\u{2028}ROOT",
        ] {
            ligand.remarks.push(remark.to_owned());
            assert!(format_dataset_pdbqt(&ligand, &pose, &metadata, tag).is_err());
            ligand.remarks.pop();
        }
    }
}
