//! Deterministic PDBQT and SDF V2000 pose output writers.
//!
//! Outputs preserve exact [`PreparedMolecule`] atom order, serial numbers,
//! atom names, elements, formal charges, isotopes, authoritative bond tables,
//! and torsion tree hierarchy without inventing missing chemistry.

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

fn format_pdbqt_coord(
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
    format_pdbqt(ligand, poses, meta, None)
}

pub(crate) fn format_dataset_pdbqt(
    ligand: &PreparedMolecule,
    pose: &PoseOutputRecord,
    meta: &OutputMetadata,
    tag: DatasetPoseTag<'_>,
) -> Result<String, WriterError> {
    format_pdbqt(ligand, std::slice::from_ref(pose), meta, Some(tag))
}

fn format_pdbqt(
    ligand: &PreparedMolecule,
    poses: &[PoseOutputRecord],
    meta: &OutputMetadata,
    dataset: Option<DatasetPoseTag<'_>>,
) -> Result<String, WriterError> {
    validate_ligand_and_poses(ligand, poses)?;

    let root_set: BTreeSet<_> = ligand.root_atom_indices.iter().copied().collect();
    let branch_bounds = branch_bounds(ligand)?;
    let mut out = String::new();
    let torsdof = ligand
        .reported_torsdof
        .unwrap_or(ligand.active_torsion_count);

    for pose in poses {
        let s = &pose.score;
        let _ = writeln!(out, "MODEL {:>4}", pose.rank);
        if let Some(tag) = dataset {
            let _=writeln!(out, "REMARK FERRUMDOCK POSE_ID={} RANK_SCOPE=0/final RMSD_METRIC={} RMSD_FROM_BEST_ANGSTROM={}",tag.pose_id,tag.metric,pose.rmsd_from_best);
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
        let _ = writeln!(
            out,
            "REMARK FERRUMDOCK MOLECULE_ID={} TYPING={} H_POLICY={} BACKEND={} OPTIMIZER={} SEED={}",
            meta.molecule_id,
            meta.typing_policy,
            hydrogen_policy_label(meta.hydrogen_policy),
            meta.backend,
            meta.optimizer,
            meta.seed,
        );
        for remark in &ligand.remarks {
            let _ = writeln!(out, "{remark}");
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
    format_sdf(ligand, poses, meta, None)
}

pub(crate) fn format_dataset_sdf(
    ligand: &PreparedMolecule,
    pose: &PoseOutputRecord,
    meta: &OutputMetadata,
    tag: DatasetPoseTag<'_>,
) -> Result<String, WriterError> {
    format_sdf(ligand, std::slice::from_ref(pose), meta, Some(tag))
}

fn format_sdf(
    ligand: &PreparedMolecule,
    poses: &[PoseOutputRecord],
    meta: &OutputMetadata,
    dataset: Option<DatasetPoseTag<'_>>,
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

    let mut out = String::new();
    for pose in poses {
        let s = &pose.score;
        let title = format!("{}_mode_{}", meta.molecule_id, pose.rank);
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
                ("FERRUMDOCK_RANK_SCOPE", "0/final"),
                ("FERRUMDOCK_RMSD_METRIC", tag.metric),
            ] {
                let _ = writeln!(out, ">  <{name}>\n{value}\n");
            }
        }
        let tags: [(&str, String); 15] = [
            ("FERRUMDOCK_MOLECULE_ID", meta.molecule_id.clone()),
            ("FERRUMDOCK_RANK", pose.rank.to_string()),
            ("FERRUMDOCK_CANDIDATE_ID", pose.candidate_id.to_string()),
            ("FERRUMDOCK_CHAIN_ID", pose.chain_id.to_string()),
            ("FERRUMDOCK_PROPOSAL_INDEX", pose.proposal_index.to_string()),
            (
                "FERRUMDOCK_REPORTED_SCORE",
                format!("{:.6}", s.reported_score),
            ),
            (
                "FERRUMDOCK_INTERMOLECULAR",
                format!("{:.6}", s.intermolecular),
            ),
            (
                "FERRUMDOCK_INTRAMOLECULAR",
                format!("{:.6}", s.intramolecular),
            ),
            (
                "FERRUMDOCK_INTRA_REFERENCE",
                format!("{:.6}", s.intramolecular_reference),
            ),
            ("FERRUMDOCK_BOX_PENALTY", format!("{:.6}", s.box_penalty)),
            (
                "FERRUMDOCK_SEARCH_OBJECTIVE",
                format!("{:.6}", s.search_objective),
            ),
            (
                "FERRUMDOCK_RMSD_FROM_BEST",
                format!("{:.6}", pose.rmsd_from_best),
            ),
            ("FERRUMDOCK_HYDROGEN_POLICY", h_policy.to_owned()),
            ("FERRUMDOCK_ATOM_SERIAL_MAP", atom_serial_map.clone()),
            (
                "FERRUMDOCK_EXECUTION",
                format!(
                    "backend={} optimizer={} seed={}",
                    meta.backend, meta.optimizer, meta.seed
                ),
            ),
        ];
        for (name, value) in tags {
            let _ = writeln!(out, ">  <{name}>");
            let _ = writeln!(out, "{value}");
            let _ = writeln!(out);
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

/// Serialize an isolated minimization using its native profile label and score.
/// The PDBQT body and V2000 connection table use the docking writer's exact
/// atom-order, topology, hydrogen and coordinate-formatting logic.
pub(crate) fn minimized_structures(
    ligand: &PreparedMolecule,
    coords: &[Vec3],
    profile: &str,
    score: f64,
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
    let mut pdbqt = format!(
        "MODEL    1\nREMARK FERRUMDOCK PROFILE={profile} REPORTED_SCORE_KCAL_MOL={score:.8}\n"
    );
    for remark in &ligand.remarks {
        let payload = remark.strip_prefix("REMARK").unwrap_or(remark).trim_start();
        if ![
            "VINA RESULT:",
            "FERRUMDOCK ",
            "INTER:",
            "INTRA:",
            "INTER + INTRA:",
            "UNBOUND:",
        ]
        .iter()
        .any(|prefix| payload.starts_with(prefix))
        {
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
}
