//! Read-only severe-geometry check for an authoritative prepared receptor.
//!
//! The check reports the first protein `ATOM` heavy-atom pair (`C`/`N`/`O`/`S`)
//! that is closer than the single-bond covalent range (Cordero et al. 2008,
//! DOI 10.1039/B801115J radii plus the 0.20 A receptor bond tolerance) yet is
//! more than three bonds apart in the prepared graph. Bond distance is derived
//! from `PreparedMolecule::bonds` alone (all records, so `HETATM` atoms may be
//! path intermediates); the cached `bonded_exclusions` is neither trusted nor
//! repaired. A graph that is not a simple valid undirected graph is rejected. It never infers a bond,
//! edits a coordinate or models solvent, metals or cofactors, and it is neither
//! a clashscore (cf. DOI 10.1002/pro.3330) nor evidence of real covalency.
//! `Ok(None)` only means this severe subset was not observed.

use super::{NativeReceptorError, MAX_RECEPTOR_ATOMS};
use crate::ensemble::single_bond_covalent_range;
use crate::molecule::MoleculeRole;
use crate::{BondSource, Element, PreparedMolecule, RecordKind};
use std::collections::{HashMap, HashSet};

/// Largest accepted absolute coordinate; bounds spatial-cell indices.
pub const MAX_SEVERE_CONTACT_COORDINATE_ANGSTROM: f64 = 1.0e6;
/// Cap on bonds in the checked graph.
pub const MAX_SEVERE_CONTACT_BONDS: usize = 4 * MAX_RECEPTOR_ATOMS;
/// Aggregate cap on candidate pairs examined plus adjacency (neighbor) entries
/// visited by the bounded bond search; each visit counts, not each atom expanded.
pub const MAX_SEVERE_CONTACT_VISITS: usize = 16_000_000;

/// First severe undeclared contact; `atom_a < atom_b` are prepared atom indices.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SevereContact {
    pub atom_a: usize,
    pub atom_b: usize,
    pub serial_a: u32,
    pub serial_b: u32,
    pub distance_angstrom: f64,
    /// Inclusive covalent-range bound that `distance_angstrom` does not exceed.
    pub limit_angstrom: f64,
}

const HEAVY: [Element; 4] = [Element::C, Element::N, Element::O, Element::S];
/// Cell width margin over the largest cutoff so FP64 rounding in
/// `floor(coordinate / width)` can never separate an in-range pair by two cells.
const CELL_SLACK_ANGSTROM: f64 = 1.0e-6;

fn heavy_candidate(element: Element) -> bool {
    HEAVY.contains(&element)
}

fn cell_of(p: [f64; 3], width: f64) -> [i64; 3] {
    p.map(|v| (v / width).floor() as i64)
}

fn over_budget(visits: &mut usize, max_visits: usize) -> Result<(), NativeReceptorError> {
    *visits += 1;
    if *visits > max_visits {
        return Err(NativeReceptorError::Limit(
            "severe-contact visit limit exceeded".into(),
        ));
    }
    Ok(())
}

/// Whether `target` is within three declared bonds of `source`.
fn within_three_bonds(
    adjacency: &[Vec<usize>],
    source: usize,
    target: usize,
    visits: &mut usize,
    max_visits: usize,
) -> Result<bool, NativeReceptorError> {
    let mut seen = HashSet::from([source]);
    let mut frontier = vec![source];
    for _ in 0..3 {
        let mut next = Vec::new();
        for &atom in &frontier {
            for &neighbor in &adjacency[atom] {
                over_budget(visits, max_visits)?;
                if neighbor == target {
                    return Ok(true);
                }
                if seen.insert(neighbor) {
                    next.push(neighbor);
                }
            }
        }
        frontier = next;
    }
    Ok(false)
}

/// Return the contact with the smallest `(atom_a, atom_b)` prepared indices.
///
/// Fails explicitly for a non-receptor role, non-authoritative connectivity,
/// an invalid, duplicate or excessive
/// bond list, non-finite or out-of-range coordinates, or an exceeded size limit.
pub fn find_severe_undeclared_contact(
    mol: &PreparedMolecule,
) -> Result<Option<SevereContact>, NativeReceptorError> {
    find_with_budget(mol, MAX_SEVERE_CONTACT_VISITS)
}

fn find_with_budget(
    mol: &PreparedMolecule,
    max_visits: usize,
) -> Result<Option<SevereContact>, NativeReceptorError> {
    if mol.provenance.role != MoleculeRole::Receptor {
        return Err(NativeReceptorError::Policy(
            "severe-contact check requires a receptor-role prepared molecule".into(),
        ));
    }
    if mol.provenance.bond_source != BondSource::AuthoritativeGraph {
        return Err(NativeReceptorError::Policy(
            "severe-contact check requires an authoritative receptor bond graph".into(),
        ));
    }
    let n = mol.atoms.len();
    if n > MAX_RECEPTOR_ATOMS || mol.bonds.len() > MAX_SEVERE_CONTACT_BONDS {
        return Err(NativeReceptorError::Limit(
            "severe-contact check exceeds receptor atom or bond limit".into(),
        ));
    }
    let mut adjacency = vec![Vec::new(); n];
    let mut declared = HashSet::with_capacity(mol.bonds.len());
    for bond in &mol.bonds {
        let (a, b) = (bond.atom_a, bond.atom_b);
        if a >= n || b >= n || a == b || !declared.insert((a.min(b), a.max(b))) {
            return Err(NativeReceptorError::Chemistry(format!(
                "prepared graph bond {a}-{b} is out of range, self-referential or duplicated"
            )));
        }
        adjacency[a].push(b);
        adjacency[b].push(a);
    }
    let width = HEAVY
        .iter()
        .flat_map(|&a| HEAVY.iter().map(move |&b| single_bond_covalent_range(a, b)))
        .fold(0.0, f64::max)
        + CELL_SLACK_ANGSTROM;
    let mut cells: HashMap<[i64; 3], Vec<usize>> = HashMap::new();
    let mut candidates = Vec::new();
    for (i, atom) in mol.atoms.iter().enumerate() {
        let p = atom.raw.position_angstrom;
        let c = [p.x, p.y, p.z];
        if !c
            .iter()
            .all(|v| v.is_finite() && v.abs() <= MAX_SEVERE_CONTACT_COORDINATE_ANGSTROM)
        {
            return Err(NativeReceptorError::Geometry(format!(
                "atom serial {} has non-finite or out-of-range coordinates",
                atom.raw.serial
            )));
        }
        if atom.raw.record_kind == RecordKind::Atom && heavy_candidate(atom.element) {
            cells.entry(cell_of(c, width)).or_default().push(i);
            candidates.push(i);
        }
    }
    let mut visits = 0usize;
    for &i in &candidates {
        let (ai, pi) = (&mol.atoms[i], mol.atoms[i].raw.position_angstrom);
        let home = cell_of([pi.x, pi.y, pi.z], width);
        let mut best: Option<SevereContact> = None;
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    let key = [home[0] + dx, home[1] + dy, home[2] + dz];
                    for &j in cells.get(&key).into_iter().flatten().filter(|&&j| j > i) {
                        over_budget(&mut visits, max_visits)?;
                        let aj = &mol.atoms[j];
                        let limit = single_bond_covalent_range(ai.element, aj.element);
                        let distance = (pi - aj.raw.position_angstrom).norm();
                        if distance <= limit
                            && best.is_none_or(|b| j < b.atom_b)
                            && !within_three_bonds(&adjacency, i, j, &mut visits, max_visits)?
                        {
                            best = Some(SevereContact {
                                atom_a: i,
                                atom_b: j,
                                serial_a: ai.raw.serial,
                                serial_b: aj.raw.serial,
                                distance_angstrom: distance,
                                limit_angstrom: limit,
                            });
                        }
                    }
                }
            }
        }
        if best.is_some() {
            return Ok(best);
        }
    }
    Ok(None)
}

/// Error form of [`find_severe_undeclared_contact`] for explicit callers.
pub fn validate_no_severe_undeclared_contact(
    mol: &PreparedMolecule,
) -> Result<(), NativeReceptorError> {
    match find_severe_undeclared_contact(mol)? {
        None => Ok(()),
        Some(c) => Err(NativeReceptorError::Geometry(format!(
            "undeclared heavy-atom contact serial {}-{} at {:.4} A is within the {:.4} A single-bond covalent range but not within three declared bonds",
            c.serial_a, c.serial_b, c.distance_angstrom, c.limit_angstrom
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native_receptor::prepare_pdb_receptor;

    #[test]
    fn aggregate_visit_cap_fails_closed() {
        let pdb = "\
ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00 10.00           N
ATOM      2  CA  ALA A   1       1.450   0.000   0.000  1.00 10.00           C
ATOM      3  C   ALA A   1       2.000   1.420   0.000  1.00 10.00           C
ATOM      4  O   ALA A   1       1.250   2.400   0.000  1.00 10.00           O
ATOM      5  CB  ALA A   1       1.950  -0.750   1.250  1.00 10.00           C
";
        let mol = prepare_pdb_receptor(pdb.as_bytes(), &Default::default())
            .unwrap()
            .prepared;
        assert_eq!(find_with_budget(&mol, MAX_SEVERE_CONTACT_VISITS), Ok(None));
        assert!(matches!(
            find_with_budget(&mol, 0),
            Err(NativeReceptorError::Limit(_))
        ));
    }
}
