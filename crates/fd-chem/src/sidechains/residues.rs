//! A template declares the heavy graph it can rotate. Edges through aromatic
//! rings are validated in full, even though the ring moves as a rigid unit.
use super::wrap;
use crate::ensemble::{
    bond_angle_degrees, plausible_receptor_angle, plausible_receptor_bond, residue_label,
};
use crate::{
    Bond, BondOrder, BondSource, Element, ElementCategory, HydrogenPolicy, MoleculeRole,
    PreparedMolecule, RecordKind, XsAtomType,
};
use fd_core::Vec3;
use fd_scoring::SearchBox;
use std::collections::{BTreeMap, BTreeSet};

struct Template {
    path: &'static str,
    branches: &'static str,
}
fn template(name: &str) -> Option<Template> {
    let (path, branches) = match name {
        "ARG" => ("CG CD NE CZ", "CZ-NH1 CZ-NH2"),
        "ASN" => ("CG OD1", "CG-ND2"),
        "ASP" => ("CG OD1", "CG-OD2"),
        "CYS" => ("SG", ""),
        "GLN" => ("CG CD OE1", "CD-NE2"),
        "GLU" => ("CG CD OE1", "CD-OE2"),
        "HIS" => ("CG ND1", "ND1-CE1 CE1-NE2 NE2-CD2 CD2-CG"),
        "ILE" => ("CG1 CD1", "CB-CG2"),
        "LEU" => ("CG CD1", "CG-CD2"),
        "LYS" => ("CG CD CE NZ", ""),
        "MET" => ("CG SD CE", ""),
        "PHE" => ("CG CD1", "CD1-CE1 CE1-CZ CZ-CE2 CE2-CD2 CD2-CG"),
        "SER" => ("OG", ""),
        "THR" => ("OG1", "CB-CG2"),
        "TRP" => (
            "CG CD1",
            "CD1-NE1 NE1-CE2 CE2-CD2 CD2-CG CD2-CE3 CE3-CZ3 CZ3-CH2 CH2-CZ2 CZ2-CE2",
        ),
        "TYR" => ("CG CD1", "CD1-CE1 CE1-CZ CZ-CE2 CE2-CD2 CD2-CG CZ-OH"),
        "VAL" => ("CG1", "CB-CG2"),
        _ => return None,
    };
    Some(Template { path, branches })
}

pub(super) struct Chi {
    pub quad: [usize; 4],
    pub moving: Vec<usize>,
}
impl Chi {
    fn check_len(&self, len: usize, moving: bool) -> Result<(), String> {
        let largest = self
            .quad
            .iter()
            .chain(if moving {
                self.moving.iter()
            } else {
                [].iter()
            })
            .copied()
            .max()
            .unwrap_or(0);
        if largest >= len {
            return Err(format!(
                "coordinates have {len} atoms but the group uses atom index {largest}"
            ));
        }
        Ok(())
    }
    pub fn value(&self, xyz: &[Vec3]) -> Result<f64, String> {
        self.check_len(xyz.len(), false)?;
        let [a, b, c, d] = self.quad.map(|i| xyz[i]);
        let unit = |v: Vec3| {
            v.try_normalize(1e-9)
                .map_err(|_| "indeterminate-chi-axis".to_string())
        };
        let axis = unit(c - b)?;
        let left = unit((a - b) - axis * axis.dot(a - b))?;
        let right = unit((d - c) - axis * axis.dot(d - c))?;
        Ok(axis.dot(left.cross(right)).atan2(left.dot(right)))
    }
    pub fn rotate(&self, xyz: &mut [Vec3], target: f64) -> Result<(), String> {
        if !target.is_finite() {
            return Err("chi target must be finite".into());
        }
        self.check_len(xyz.len(), true)?;
        let angle = wrap(target - self.value(xyz)?);
        let pivot = xyz[self.quad[2]];
        let axis = (pivot - xyz[self.quad[1]])
            .try_normalize(1e-9)
            .map_err(|e| e.to_string())?;
        let (sin, cos) = angle.sin_cos();
        let rotated: Vec<Vec3> = self
            .moving
            .iter()
            .map(|&i| {
                let r = xyz[i] - pivot;
                pivot + r * cos + axis.cross(r) * sin + axis * (axis.dot(r) * (1. - cos))
            })
            .collect();
        if rotated
            .iter()
            .any(|p| !(p.x.is_finite() && p.y.is_finite() && p.z.is_finite()))
        {
            return Err("rotation produced non-finite coordinates".into());
        }
        for (&i, p) in self.moving.iter().zip(rotated) {
            xyz[i] = p;
        }
        Ok(())
    }
}

pub(super) struct Residue {
    pub id: String,
    pub name: String,
    pub chis: Vec<Chi>,
    pub original: Vec<f64>,
    pub members: Vec<usize>,
}

/// Metal atoms for the joint paths. A metal element without the metal XS type
/// would be silently skipped by the contact check, so it is rejected instead.
pub(super) fn joint_metals(mol: &PreparedMolecule) -> Result<Vec<usize>, String> {
    if let Some(atom) = mol.atoms.iter().find(|a| {
        a.element.category() == ElementCategory::Metal && a.xs_type != Some(XsAtomType::MetD)
    }) {
        return Err(format!(
            "metal atom {} lacks the metal XS type; contact checks would skip it",
            atom.raw.serial
        ));
    }
    Ok(metals(mol))
}

/// The joint caller's receptor-role check followed by `validate_indices`, which
/// also enforces the authoritative bond graph and rigidity for SC-0 callers.
pub(super) fn validate_graph(mol: &PreparedMolecule) -> Result<(), String> {
    if mol.provenance.role != MoleculeRole::Receptor {
        return Err("joint side-chain refinement requires a receptor".into());
    }
    validate_indices(mol)
}

/// Graph facts every residue lookup indexes through, shared by SC-0 and the
/// joint API: fixed-column records, bond endpoints, the serial map and finite
/// coordinates are public fields, so a hand-built molecule must fail here
/// rather than panic or skip a metal contact.
pub(super) fn validate_indices(mol: &PreparedMolecule) -> Result<(), String> {
    if mol.provenance.bond_source != BondSource::AuthoritativeGraph {
        return Err("side-chain generation requires an authoritative bond graph".into());
    }
    if mol.provenance.hydrogen_policy == HydrogenPolicy::Unknown {
        return Err("side-chain generation requires a known hydrogen policy".into());
    }
    if !mol.branches.is_empty()
        || mol.active_torsion_count != 0
        || mol.reported_torsdof.is_some_and(|t| t != 0)
        || mol.bonds.iter().any(|b| b.rotatable)
    {
        return Err("side-chain generation requires a rigid receptor".into());
    }
    let count = mol.atoms.len();
    if mol.serial_to_index.len() != count {
        return Err("serial map does not cover every prepared atom".into());
    }
    let mut seen = BTreeSet::new();
    for (&serial, &i) in &mol.serial_to_index {
        if i >= count || mol.atoms[i].raw.serial != serial || !seen.insert(i) {
            return Err(format!(
                "serial {serial} is inconsistent with the prepared atoms"
            ));
        }
    }
    for atom in &mol.atoms {
        let record = &atom.raw.raw_record;
        if record.len() < 27 || !record.is_ascii() {
            return Err(format!(
                "atom {} lacks a fixed-column PDB record",
                atom.raw.serial
            ));
        }
        if !atom.raw.position_angstrom.is_finite() {
            return Err(format!(
                "atom {} has non-finite coordinates",
                atom.raw.serial
            ));
        }
        let metal = atom.element.category() == ElementCategory::Metal;
        if atom.raw.ad_type.element() != atom.element {
            return Err(format!(
                "atom {} element disagrees with its AD type",
                atom.raw.serial
            ));
        }
        if metal && atom.xs_type != Some(XsAtomType::MetD) {
            return Err(format!(
                "metal atom {} lacks the metal XS type; contact checks would skip it",
                atom.raw.serial
            ));
        }
        if !metal && atom.xs_type == Some(XsAtomType::MetD) {
            return Err(format!(
                "atom {} has the metal XS type without a metal element",
                atom.raw.serial
            ));
        }
        if (atom.element == Element::H) != atom.xs_type.is_none() {
            return Err(format!(
                "atom {} XS typing disagrees with its hydrogen/heavy status",
                atom.raw.serial
            ));
        }
    }
    if let Some(bond) = mol
        .bonds
        .iter()
        .find(|b| b.atom_a >= count || b.atom_b >= count || b.atom_a == b.atom_b)
    {
        return Err(format!(
            "bond {}-{} has an invalid endpoint",
            bond.atom_a, bond.atom_b
        ));
    }
    let mut edges = BTreeSet::new();
    if let Some(bond) = mol
        .bonds
        .iter()
        .find(|b| !edges.insert(edge(b.atom_a, b.atom_b)))
    {
        return Err(format!(
            "bond {}-{} is declared more than once",
            bond.atom_a, bond.atom_b
        ));
    }
    Ok(())
}

/// Digest of the atom order, residue identity (record columns before the
/// coordinates), elements, types and bonds, excluding coordinates so rigid
/// members with the same topology share it.
pub(super) fn topology_digest(mol: &PreparedMolecule) -> String {
    let mut text = format!(
        "fd-sidechain-topology-v1\n{}\n{:?}|{:?}|{}|{}|{:?}\n",
        mol.atoms.len(),
        mol.provenance.role,
        mol.provenance.bond_source,
        mol.branches.len(),
        mol.active_torsion_count,
        mol.reported_torsdof
    );
    for atom in &mol.atoms {
        text.push_str(&format!(
            "{}|{}|{:?}|{:?}\n",
            atom.raw.serial,
            &atom.raw.raw_record[..30.min(atom.raw.raw_record.len())],
            atom.element,
            atom.xs_type
        ));
    }
    for b in &mol.bonds {
        text.push_str(&format!(
            "{}-{}|{:?}|{}|{}\n",
            b.atom_a, b.atom_b, b.order, b.aromatic, b.rotatable
        ));
    }
    fd_core::sha256::sha256_hex(text.as_bytes())
}

pub(super) fn metals(mol: &PreparedMolecule) -> Vec<usize> {
    mol.atoms
        .iter()
        .enumerate()
        .filter(|(_, a)| {
            a.element.category() == ElementCategory::Metal && a.xs_type == Some(XsAtomType::MetD)
        })
        .map(|(i, _)| i)
        .collect()
}

pub(super) fn metal_contact(
    mol: &PreparedMolecule,
    xyz: &[Vec3],
    moving: &[usize],
    metals: &[usize],
) -> Option<String> {
    for &i in moving
        .iter()
        .filter(|&&i| mol.atoms[i].element != Element::H)
    {
        for &m in metals {
            // PDBQT decimal endpoints at exactly 3 Å can subtract to one ulp
            // above the cutoff. Widen only by binary coordinate roundoff.
            if !(xyz[i].is_finite() && xyz[m].is_finite()) {
                return Some(format!(
                    "metal-proximity-indeterminate atom={} metal={}",
                    mol.atoms[i].raw.serial, mol.atoms[m].raw.serial
                ));
            }
            // Finite scale and distance, so overflowed squares never compare.
            let scale = |v: Vec3| {
                let norm = v.norm();
                if norm.is_finite() {
                    norm
                } else {
                    f64::MAX / 16.
                }
            };
            let tolerance = 4. * f64::EPSILON * scale(xyz[i]).max(scale(xyz[m])).max(3.);
            let distance = (xyz[i] - xyz[m]).norm();
            if distance <= 3. + tolerance {
                return Some(format!(
                    "metal-proximity atom={} metal={}",
                    mol.atoms[i].raw.serial, mol.atoms[m].raw.serial
                ));
            }
        }
    }
    None
}

type Adj<'a> = Vec<Vec<(usize, &'a Bond)>>;

#[derive(Eq, PartialEq, Ord, PartialOrd, Clone)]
struct Key {
    chain: u8,
    number: Option<i32>,
    raw_number: String,
    insertion: u8,
    name: String,
}
impl Key {
    fn new(record: &str) -> Self {
        let text = record[22..26].trim();
        let number: Option<i32> = text.parse().ok();
        let raw_number = number.map_or_else(|| text.to_owned(), |n| n.to_string());
        Self {
            chain: record.as_bytes()[21],
            number,
            raw_number,
            insertion: record.as_bytes()[26],
            name: record[17..20].trim().to_owned(),
        }
    }
    fn id(&self) -> String {
        // Hex encodes the single-column chain and insertion identifiers, including blanks.
        format!(
            "{:02x}/{}/{:02x}/{}",
            self.chain, self.raw_number, self.insertion, self.name
        )
    }
}

fn edge(a: usize, b: usize) -> (usize, usize) {
    (a.min(b), a.max(b))
}

fn build(
    mol: &PreparedMolecule,
    xyz: &[Vec3],
    adj: &Adj<'_>,
    key: &Key,
    atoms: &[usize],
    sites: &[usize],
) -> Result<Residue, String> {
    let name = key.name.as_str();
    if name == "PRO" {
        return Err("cyclic-proline".into());
    }
    let template = template(name).ok_or_else(|| "unsupported-residue".to_string())?;
    let members: BTreeSet<_> = atoms.iter().copied().collect();
    let mut named = BTreeMap::new();
    let raw_residue = residue_label(&mol.atoms[atoms[0]].raw.raw_record);
    for &i in atoms {
        let atom = &mol.atoms[i];
        if raw_residue != residue_label(&atom.raw.raw_record) {
            return Err("ambiguous-residue-identity".into());
        }
        if atom.raw.record_kind != RecordKind::Atom
            || atom.raw.raw_record.as_bytes()[16] != b' '
            || key.number.is_none()
        {
            return Err("ambiguous-residue-record".into());
        }
        let label = atom.raw.atom_name.trim();
        if named.insert(label, i).is_some() {
            return Err(format!("duplicate-atom-name {label}"));
        }
        if atom.element != Element::H && !label.starts_with(atom.element.symbol()) {
            return Err(format!("unexpected-element {label}"));
        }
    }
    let lookup = |s: &str| {
        named
            .get(s)
            .copied()
            .ok_or_else(|| format!("missing-heavy-atom {s}"))
    };
    let path: Vec<_> = ["N", "CA", "CB"]
        .into_iter()
        .chain(template.path.split_whitespace())
        .map(lookup)
        .collect::<Result<_, _>>()?;
    let mut expected = BTreeSet::new();
    for atoms in path.windows(2) {
        expected.insert(edge(atoms[0], atoms[1]));
    }
    for token in ["CA-C", "C-O"]
        .into_iter()
        .chain(template.branches.split_whitespace())
        .chain(named.contains_key("OXT").then_some("C-OXT"))
    {
        let (a, b) = token.split_once('-').unwrap();
        expected.insert(edge(lookup(a)?, lookup(b)?));
    }
    let mut actual = BTreeSet::new();
    for &i in atoms {
        let atom = &mol.atoms[i];
        if atom.element == Element::H {
            if !matches!(adj[i].as_slice(),[(j,_)] if members.contains(j)) {
                return Err(format!("invalid-hydrogen-parent {}", atom.raw.serial));
            }
            continue;
        }
        if !expected.iter().any(|&(a, b)| i == a || i == b) {
            return Err(format!(
                "unexpected-heavy-atom {}",
                atom.raw.atom_name.trim()
            ));
        }
        for &(j, bond) in &adj[i] {
            if !members.contains(&j) {
                let partner = &mol.atoms[j];
                if name == "CYS"
                    && atom.raw.atom_name.trim() == "SG"
                    && partner.element == Element::S
                {
                    return Err(format!(
                        "disulfide-cys {} {}",
                        atom.raw.serial, partner.raw.serial
                    ));
                }
                // Only ordinary peptide attachment at the backbone is supported.
                let peptide = matches!(
                    (atom.raw.atom_name.trim(), partner.raw.atom_name.trim()),
                    ("C", "N") | ("N", "C")
                ) && bond.order == BondOrder::Single
                    && !bond.aromatic
                    && partner.raw.record_kind == RecordKind::Atom
                    && partner.raw.raw_record.as_bytes()[21] == key.chain
                    && template_for_partner(&partner.raw.raw_record);
                if !peptide {
                    return Err(format!(
                        "cross-residue-bond {} {}",
                        atom.raw.serial, partner.raw.serial
                    ));
                }
            } else if mol.atoms[j].element != Element::H {
                actual.insert(edge(i, j));
            }
        }
    }
    if actual != expected {
        return Err("unsupported-heavy-graph".into());
    }
    let mut chis = Vec::new();
    for quad in path.windows(4) {
        let quad: [usize; 4] = quad.try_into().unwrap();
        let [_, b, c, _] = quad;
        if !adj[b]
            .iter()
            .any(|&(i, bond)| i == c && bond.order == BondOrder::Single && !bond.aromatic)
        {
            return Err("non-single-chi-axis".into());
        }
        let mut seen = BTreeSet::from([c]);
        let mut queue = vec![c];
        while let Some(i) = queue.pop() {
            for &(j, _) in &adj[i] {
                if i == c && j == b {
                    continue;
                }
                if !members.contains(&j)
                    || j == b
                    || matches!(
                        mol.atoms[j].raw.atom_name.trim(),
                        "N" | "CA" | "C" | "O" | "OXT"
                    )
                {
                    return Err("cyclic-or-cross-residue-chi".into());
                }
                if seen.insert(j) {
                    queue.push(j);
                }
            }
        }
        seen.remove(&c);
        chis.push(Chi {
            quad,
            moving: seen.into_iter().collect(),
        });
    }
    if let Some(reason) = metal_contact(mol, xyz, &chis[0].moving, sites) {
        return Err(reason);
    }
    check_mobile_geometry(mol, xyz, adj, &members, &chis[0].moving)?;
    let original = chis
        .iter()
        .map(|c| c.value(xyz))
        .collect::<Result<_, _>>()?;
    Ok(Residue {
        id: key.id(),
        name: key.name.clone(),
        chis,
        original,
        members: atoms.to_vec(),
    })
}

// Eligibility checks the same absolute bond/angle limits as the ensemble
// loader, only where this residue could move. Cross-residue neighbors are fixed.
fn check_mobile_geometry(
    mol: &PreparedMolecule,
    xyz: &[Vec3],
    adj: &Adj<'_>,
    members: &BTreeSet<usize>,
    moving: &[usize],
) -> Result<(), String> {
    let mobile: BTreeSet<_> = moving.iter().copied().collect();
    let serial = |i: usize| mol.atoms[i].raw.serial;
    for &i in members {
        let adjacent: Vec<_> = adj[i]
            .iter()
            .copied()
            .filter(|(j, _)| members.contains(j))
            .collect();
        for (n, &(j, bond)) in adjacent.iter().enumerate() {
            if i < j && (mobile.contains(&i) || mobile.contains(&j)) {
                let length = (xyz[i] - xyz[j]).norm();
                if !plausible_receptor_bond(
                    mol.atoms[i].element,
                    mol.atoms[j].element,
                    bond,
                    length,
                ) {
                    return Err(format!(
                        "input-mobile-bond-length {} {} {length:.3}",
                        serial(i),
                        serial(j)
                    ));
                }
            }
            for &(k, _) in &adjacent[n + 1..] {
                if (mobile.contains(&i) || mobile.contains(&j) || mobile.contains(&k))
                    && !bond_angle_degrees(xyz, i, j, k).is_some_and(plausible_receptor_angle)
                {
                    return Err(format!(
                        "input-mobile-bond-angle {} {} {}",
                        serial(j),
                        serial(i),
                        serial(k)
                    ));
                }
            }
        }
    }
    Ok(())
}

fn template_for_partner(record: &str) -> bool {
    let name = record[17..20].trim();
    matches!(name, "ALA" | "PRO" | "GLY") || template(name).is_some()
}

type Identity = (u8, String, u8);

struct Index<'a> {
    adj: Adj<'a>,
    groups: BTreeMap<Key, Vec<usize>>,
    /// Residue names seen per normalized chain/number/insertion.
    identities: BTreeMap<Identity, BTreeSet<String>>,
}

fn identity(key: &Key) -> Identity {
    (key.chain, key.raw_number.clone(), key.insertion)
}

fn index(mol: &PreparedMolecule) -> Index<'_> {
    let mut adj = vec![Vec::new(); mol.atoms.len()];
    for b in &mol.bonds {
        adj[b.atom_a].push((b.atom_b, b));
        adj[b.atom_b].push((b.atom_a, b));
    }
    let mut groups: BTreeMap<Key, Vec<usize>> = BTreeMap::new();
    let mut identities = BTreeMap::new();
    for (&serial, &i) in &mol.serial_to_index {
        debug_assert_eq!(serial, mol.atoms[i].raw.serial);
        let key = Key::new(&mol.atoms[i].raw.raw_record);
        identities
            .entry(identity(&key))
            .or_insert_with(BTreeSet::new)
            .insert(key.name.clone());
        groups.entry(key).or_default().push(i);
    }
    Index {
        adj,
        groups,
        identities,
    }
}

pub(super) fn eligible(
    mol: &PreparedMolecule,
    xyz: &[Vec3],
    region: &SearchBox,
    sites: &[usize],
) -> (Vec<Residue>, Vec<(String, String)>) {
    let Index {
        adj,
        groups,
        identities,
    } = index(mol);
    let mut ordered: Vec<_> = groups
        .into_iter()
        .map(|(key, atoms)| {
            let d = atoms
                .iter()
                .copied()
                .filter(|&i| {
                    mol.atoms[i].element != Element::H
                        && !matches!(
                            mol.atoms[i].raw.atom_name.trim(),
                            "N" | "C" | "CA" | "O" | "OXT"
                        )
                })
                .map(|i| {
                    // An overflowing square is still a (huge) finite distance,
                    // not an absent side chain.
                    let squared = (xyz[i] - region.clamp(xyz[i])).norm_sq();
                    if squared.is_finite() {
                        squared
                    } else {
                        f64::MAX
                    }
                })
                .min_by(f64::total_cmp);
            (d, key, atoms)
        })
        .collect();
    ordered.sort_by(|a, b| {
        a.0.unwrap_or(f64::INFINITY)
            .total_cmp(&b.0.unwrap_or(f64::INFINITY))
            .then(a.1.cmp(&b.1))
    });
    let mut eligible = Vec::new();
    let mut skipped = Vec::new();
    for (d, key, atoms) in ordered {
        let result = if identities[&identity(&key)].len() > 1 {
            Err("ambiguous-residue-identity".into())
        } else if d.is_none() {
            Err("no-side-chain-heavy-atom".into())
        } else if d.is_some_and(|d| d > 36.) {
            Err("outside-6-angstrom".into())
        } else {
            build(mol, xyz, &adj, &key, &atoms, sites)
        };
        match result {
            Ok(r) => eligible.push(r),
            Err(reason) => skipped.push((key.id(), reason)),
        }
    }
    (eligible, skipped)
}

/// Exact single-chi residues for explicitly declared mobile atoms, in
/// chain/number/insertion order. Every declared atom must belong to a residue
/// that passes the SC-0 eligibility checks, and the declaration must equal the
/// atoms the CA-CB cut moves (the CB axis atom itself may also be declared).
pub(super) fn declared(
    mol: &PreparedMolecule,
    xyz: &[Vec3],
    declared: &BTreeSet<usize>,
    supported: &[&str],
) -> Result<Vec<Residue>, String> {
    let Index {
        adj,
        groups,
        identities,
    } = index(mol);
    let metals = joint_metals(mol)?;
    let keys: BTreeSet<Key> = declared
        .iter()
        .map(|&i| Key::new(&mol.atoms[i].raw.raw_record))
        .collect();
    let mut residues = Vec::with_capacity(keys.len());
    for key in keys {
        let describe = |reason: String| format!("residue {}: {reason}", key.id());
        if !supported.contains(&key.name.as_str()) {
            let (last, rest) = supported.split_last().ok_or("no supported residues")?;
            return Err(format!(
                "joint refinement supports single-chi {} and {last}, not {}",
                rest.join(", "),
                key.name
            ));
        }
        if identities[&identity(&key)].len() > 1 {
            return Err(describe("ambiguous-residue-identity".into()));
        }
        let residue = build(mol, xyz, &adj, &key, &groups[&key], &metals).map_err(describe)?;
        let [chi] = residue.chis.as_slice() else {
            return Err(describe("not a single-chi residue".into()));
        };
        let moving: BTreeSet<usize> = chi.moving.iter().copied().collect();
        let axis = chi.quad[2];
        let own: BTreeSet<usize> = declared
            .iter()
            .copied()
            .filter(|i| residue.members.contains(i))
            .collect();
        let serial = |i: &usize| mol.atoms[*i].raw.serial.to_string();
        // The shared template edge set drops bond order; the saturated CB
        // side chain must be all single, non-aromatic bonds.
        if let Some(b) = mol.bonds.iter().find(|b| {
            let touches = |i: usize| i == axis || moving.contains(&i);
            (touches(b.atom_a) || touches(b.atom_b)) && (b.order != BondOrder::Single || b.aromatic)
        }) {
            return Err(describe(format!(
                "bond {}-{} on the mobile side chain is not a saturated single bond",
                serial(&b.atom_a),
                serial(&b.atom_b)
            )));
        }
        if let Some(missing) = moving.difference(&own).next() {
            return Err(describe(format!(
                "declared mobile atoms omit moved atom {} (every atom beyond the CA-CB cut, including hydrogens, must be declared)",
                serial(missing)
            )));
        }
        if let Some(extra) = own.iter().find(|i| !moving.contains(i) && **i != axis) {
            return Err(describe(format!(
                "declared mobile atom {} does not move with the CA-CB chi",
                serial(extra)
            )));
        }
        residues.push(residue);
    }
    Ok(residues)
}

/// Qualified metal-contact and covalent-geometry checks for `xyz` after the
/// residue's chi motion.
pub(super) fn verify(
    mol: &PreparedMolecule,
    xyz: &[Vec3],
    residue: &Residue,
) -> Result<(), String> {
    if xyz.len() != mol.atoms.len() {
        return Err(format!(
            "coordinates have {} atoms but the molecule has {}",
            xyz.len(),
            mol.atoms.len()
        ));
    }
    if let Some(&index) = residue
        .members
        .iter()
        .chain(&residue.chis[0].moving)
        .chain(&residue.chis[0].quad)
        .find(|&&i| i >= mol.atoms.len())
    {
        return Err(format!(
            "residue atom index {index} is outside the {} prepared atoms",
            mol.atoms.len()
        ));
    }
    let mut adj = vec![Vec::new(); mol.atoms.len()];
    for b in &mol.bonds {
        adj[b.atom_a].push((b.atom_b, b));
        adj[b.atom_b].push((b.atom_a, b));
    }
    let moving = &residue.chis[0].moving;
    if xyz.iter().any(|p| !p.is_finite()) {
        return Err("coordinates are not finite".into());
    }
    if let Some(reason) = metal_contact(mol, xyz, moving, &joint_metals(mol)?) {
        return Err(reason);
    }
    let members = residue.members.iter().copied().collect();
    check_mobile_geometry(mol, xyz, &adj, &members, moving)
}
