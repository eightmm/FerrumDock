//! A template declares the heavy graph it can rotate. Edges through aromatic
//! rings are validated in full, even though the ring moves as a rigid unit.
use super::wrap;
use crate::ensemble::{
    bond_angle_degrees, plausible_receptor_angle, plausible_receptor_bond, residue_label,
};
use crate::{Bond, BondOrder, Element, ElementCategory, PreparedMolecule, RecordKind, XsAtomType};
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
    quad: [usize; 4],
    pub moving: Vec<usize>,
}
impl Chi {
    pub fn value(&self, xyz: &[Vec3]) -> Result<f64, String> {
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
        let angle = wrap(target - self.value(xyz)?);
        let pivot = xyz[self.quad[2]];
        let axis = (pivot - xyz[self.quad[1]])
            .try_normalize(1e-9)
            .map_err(|e| e.to_string())?;
        let (sin, cos) = angle.sin_cos();
        for &i in &self.moving {
            let r = xyz[i] - pivot;
            xyz[i] = pivot + r * cos + axis.cross(r) * sin + axis * (axis.dot(r) * (1. - cos));
        }
        Ok(())
    }
}

pub(super) struct Residue {
    pub id: String,
    pub name: String,
    pub chis: Vec<Chi>,
    pub original: Vec<f64>,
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
            let tolerance = 4. * f64::EPSILON * xyz[i].norm().max(xyz[m].norm()).max(3.);
            if (xyz[i] - xyz[m]).norm_sq() <= (3. + tolerance).powi(2) {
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

#[derive(Eq, PartialEq, Ord, PartialOrd)]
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

pub(super) fn eligible(
    mol: &PreparedMolecule,
    xyz: &[Vec3],
    region: &SearchBox,
    sites: &[usize],
) -> (Vec<Residue>, Vec<(String, String)>) {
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
            .entry((key.chain, key.raw_number.clone(), key.insertion))
            .or_insert_with(BTreeSet::new)
            .insert(key.name.clone());
        groups.entry(key).or_default().push(i);
    }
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
                .map(|i| (xyz[i] - region.clamp(xyz[i])).norm_sq())
                .fold(f64::INFINITY, f64::min);
            (d, key, atoms)
        })
        .collect();
    ordered.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    let mut eligible = Vec::new();
    let mut skipped = Vec::new();
    for (d, key, atoms) in ordered {
        let result = if identities[&(key.chain, key.raw_number.clone(), key.insertion)].len() > 1 {
            Err("ambiguous-residue-identity".into())
        } else if !d.is_finite() {
            Err("no-side-chain-heavy-atom".into())
        } else if d > 36. {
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
