use super::{bounded, label, Digest, RotamerError, MAX_ATOMS, MIN_GEOMETRY};
use crate::gateway::{
    parse_pdb_raw_records, AtomId, AtomRecordKind, PdbAtomRecord, PdbDialect, ResidueKey,
};
use crate::{
    BondOrder, BondSource, Element, ElementCategory, HydrogenPolicy, MoleculeRole, PreparedMolecule,
};
use fd_core::Vec3;
use std::collections::{BTreeMap, BTreeSet};

const MAX_NEIGHBORS: usize = 8;
pub(super) const MAX_RESIDUE_ATOMS: usize = 64;
const MAX_BOND_LENGTH_ANGSTROM: f64 = 4.0;

#[derive(Clone, Debug, PartialEq)]
pub struct ReceptorAtom {
    pub id: AtomId,
    pub residue: ResidueKey,
    pub residue_name: String,
    pub name: String,
    pub element: Element,
    pub position: Vec3,
    pub formal_charge: Option<i8>,
    pub kind: AtomRecordKind,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReceptorBond {
    pub atoms: [AtomId; 2],
    pub order: BondOrder,
    pub aromatic: bool,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Neighbor {
    pub index: usize,
    pub single: bool,
}

/// Immutable, validated receptor geometry. Member coordinates use the input
/// order; chart and scoring operations use ascending stable atom IDs internally.
#[derive(Debug)]
pub struct Receptor {
    pub(super) atoms: Vec<ReceptorAtom>,
    pub(super) coordinates: Vec<Vec3>,
    pub(super) neighbors: Vec<Vec<Neighbor>>,
    pub(super) residues: BTreeMap<ResidueKey, Vec<usize>>,
    output_order: Vec<usize>,
    state_digest: String,
}

impl Receptor {
    /// Accept a receptor-only atom view and its complete covalent graph. The
    /// caller supplies an identity for the source chemistry and preprocessing
    /// (including information outside this view, such as charge/H policy).
    /// This profile admits standard protein atoms, CYX, and fixed water and
    /// monoatomic metal records; other components require upstream policy.
    pub fn new(
        atoms: Vec<ReceptorAtom>,
        bonds: &[ReceptorBond],
        source_state_id: &str,
    ) -> Result<Self, RotamerError> {
        validate_size(atoms.len(), bonds.len())?;
        if !label(source_state_id, 256) {
            return Err(RotamerError::InvalidInput("invalid source state ID"));
        }
        let output_ids: Vec<_> = atoms.iter().map(|atom| atom.id).collect();
        let mut atoms = atoms;
        atoms.sort_unstable_by_key(|atom| atom.id);
        let model = atoms[0].residue.model;
        let mut indices = BTreeMap::new();
        let mut residues: BTreeMap<_, Vec<usize>> = BTreeMap::new();
        let mut names = BTreeSet::new();
        for (index, atom) in atoms.iter().enumerate() {
            if atom.id.0 == 0 || indices.insert(atom.id, index).is_some() {
                return Err(RotamerError::InvalidInput("duplicate or zero atom ID"));
            }
            if atom.residue.model != model
                || !label(&atom.name, 16)
                || !label(&atom.residue_name, 16)
                || !bounded(atom.position)
            {
                return Err(RotamerError::InvalidInput(
                    "invalid atom label, model or coordinates",
                ));
            }
            if !names.insert((atom.residue, atom.name.as_str())) {
                return Err(RotamerError::InvalidInput(
                    "duplicate atom name within a residue",
                ));
            }
            let group = residues.entry(atom.residue).or_default();
            if group.len() == MAX_RESIDUE_ATOMS {
                return Err(RotamerError::InputLimit("atoms per residue"));
            }
            if let Some(&first) = group.first() {
                if atoms[first].residue_name != atom.residue_name || atoms[first].kind != atom.kind
                {
                    return Err(RotamerError::InvalidInput(
                        "inconsistent residue identities",
                    ));
                }
            }
            group.push(index);
        }

        let mut graph = BTreeMap::new();
        let mut neighbors = vec![Vec::new(); atoms.len()];
        for &bond in bonds {
            let [Some(&first), Some(&second)] = bond.atoms.map(|id| indices.get(&id)) else {
                return Err(RotamerError::InvalidInput("unknown bond endpoint"));
            };
            let pair = if first < second {
                (first, second)
            } else {
                (second, first)
            };
            let length = (atoms[first].position - atoms[second].position).norm();
            if first == second
                || length <= MIN_GEOMETRY
                || length > MAX_BOND_LENGTH_ANGSTROM
                || (bond.order == BondOrder::Aromatic && !bond.aromatic)
                || graph.insert(pair, (bond.order, bond.aromatic)).is_some()
            {
                return Err(RotamerError::InvalidInput(
                    "invalid bond length, duplicate bond or inconsistent order",
                ));
            }
            let single = bond.order == BondOrder::Single && !bond.aromatic;
            for (a, b) in [(first, second), (second, first)] {
                if neighbors[a].len() == MAX_NEIGHBORS {
                    return Err(RotamerError::InputLimit("bonded neighbors per atom"));
                }
                neighbors[a].push(Neighbor { index: b, single });
            }
        }
        for (atom, neighbors) in atoms.iter().zip(&mut neighbors) {
            neighbors.sort_unstable_by_key(|edge| edge.index);
            if atom.element == Element::H
                && (neighbors.len() != 1
                    || !neighbors[0].single
                    || atoms[neighbors[0].index].element == Element::H)
            {
                return Err(RotamerError::InvalidInput(
                    "hydrogen requires one heavy-atom parent",
                ));
            }
        }
        for indices in residues.values() {
            validate_component(&atoms, &neighbors, indices)?;
        }
        let mut digest = Digest::new("fd-pocket-receptor-state-v1");
        digest.text(source_state_id);
        digest.u64(atoms.len() as u64);
        for atom in &atoms {
            digest.u64(atom.id.0 as u64);
            digest.residue(atom.residue);
            digest.text(&atom.residue_name);
            digest.text(&atom.name);
            digest.text(atom.element.symbol());
            digest.u64(u64::from(atom.kind == AtomRecordKind::Hetatm));
            digest.u64(
                atom.formal_charge
                    .map_or(0, |charge| (i16::from(charge) + 129) as u64),
            );
        }
        digest.u64(graph.len() as u64);
        for ((first, second), (order, aromatic)) in graph {
            digest.u64(atoms[first].id.0 as u64);
            digest.u64(atoms[second].id.0 as u64);
            digest.text(match order {
                BondOrder::Single => "single",
                BondOrder::Double => "double",
                BondOrder::Triple => "triple",
                BondOrder::Aromatic => "aromatic",
            });
            digest.u64(u64::from(aromatic));
        }
        Ok(Self {
            coordinates: atoms.iter().map(|atom| atom.position).collect(),
            output_order: output_ids.iter().map(|id| indices[id]).collect(),
            atoms,
            neighbors,
            residues,
            state_digest: digest.finish(),
        })
    }

    /// Translate already selected PDB/mmCIF atom rows with declared elements.
    /// Supply authoritative bonds keyed by source ordinals, including peptide
    /// bonds. This adapter leaves connectivity, model and altloc policy upstream.
    pub fn from_gateway(
        records: &[PdbAtomRecord],
        bonds: &[ReceptorBond],
        source_state_id: &str,
    ) -> Result<Self, RotamerError> {
        validate_size(records.len(), bonds.len())?;
        let atoms = records
            .iter()
            .map(|record| {
                let element = record
                    .element
                    .known()
                    .and_then(|symbol| element(symbol))
                    .ok_or(RotamerError::InvalidInput(
                        "unknown or unsupported gateway element",
                    ))?;
                from_record(
                    record,
                    AtomId(record.ordinal),
                    element,
                    record.formal_charge.known().copied(),
                )
            })
            .collect::<Result<_, _>>()?;
        Self::new(atoms, bonds, source_state_id)
    }

    /// Read residue identities from the original PDBQT records and reuse
    /// prepared elements, coordinates, atom order and authoritative bonds.
    pub fn from_prepared(molecule: &PreparedMolecule) -> Result<Self, RotamerError> {
        validate_size(molecule.atoms.len(), molecule.bonds.len())?;
        if molecule.provenance.role != MoleculeRole::Receptor
            || molecule.provenance.bond_source != BondSource::AuthoritativeGraph
            || molecule.provenance.hydrogen_policy == HydrogenPolicy::Unknown
            || !molecule.branches.is_empty()
            || molecule.bonds.iter().any(|bond| bond.rotatable)
        {
            return Err(RotamerError::InvalidInput(
                "expected an authoritative prepared receptor",
            ));
        }
        let mut identity = Digest::new("fd-pocket-prepared-receptor-v1");
        identity.text(&format!("{:?}", molecule.provenance));
        let mut raw = String::new();
        for atom in &molecule.atoms {
            if atom.raw.raw_record.len() > 256 || atom.raw.raw_record.contains(['\n', '\r']) {
                return Err(RotamerError::InvalidInput("invalid prepared atom record"));
            }
            raw.push_str(&atom.raw.raw_record);
            raw.push('\n');
        }
        let records = parse_pdb_raw_records(raw.as_bytes(), PdbDialect::PdbqtCoordinatesOnly)
            .map_err(RotamerError::Gateway)?;
        if records.atoms.len() != molecule.atoms.len() {
            return Err(RotamerError::InvalidInput(
                "prepared atom record count mismatch",
            ));
        }
        let atoms = records
            .atoms
            .iter()
            .zip(&molecule.atoms)
            .map(|(record, atom)| {
                if record.info.serial != i64::from(atom.raw.serial)
                    || record.info.name != atom.raw.atom_name.trim()
                    || record.position != atom.raw.position_angstrom
                    || atom.raw.ad_type.code() != atom.raw.raw_ad_type
                    || atom.raw.ad_type.element() != atom.element
                    || !atom.raw.partial_charge.is_finite()
                {
                    return Err(RotamerError::InvalidInput(
                        "prepared atom identity mismatch",
                    ));
                }
                from_record(
                    record,
                    AtomId(atom.raw.serial as usize),
                    atom.element,
                    atom.formal_charge,
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut atom_order: Vec<_> = molecule.atoms.iter().collect();
        atom_order.sort_unstable_by_key(|atom| atom.raw.serial);
        for atom in atom_order {
            identity.u64(u64::from(atom.raw.serial));
            identity.float(atom.raw.partial_charge);
            identity.text(&atom.raw.raw_ad_type);
            identity.text(&format!(
                "{:?} {:?} {:?}",
                atom.isotope, atom.retained_parent_serial, atom.xs_type
            ));
        }
        let bonds = molecule
            .bonds
            .iter()
            .map(|bond| {
                let [Some(a), Some(b)] = [bond.atom_a, bond.atom_b].map(|index| atoms.get(index))
                else {
                    return Err(RotamerError::InvalidInput("unknown prepared bond endpoint"));
                };
                Ok(ReceptorBond {
                    atoms: [a.id, b.id],
                    order: bond.order,
                    aromatic: bond.aromatic,
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        Self::new(atoms, &bonds, &identity.finish())
    }

    pub fn atom_ids(&self) -> impl ExactSizeIterator<Item = AtomId> + '_ {
        self.output_order.iter().map(|&index| self.atoms[index].id)
    }

    pub fn state_digest(&self) -> &str {
        &self.state_digest
    }

    pub(super) fn in_input_order(&self, coordinates: &[Vec3]) -> Vec<Vec3> {
        self.output_order
            .iter()
            .map(|&index| coordinates[index])
            .collect()
    }

    pub(super) fn structure_digest(&self, coordinates: &[Vec3]) -> String {
        let mut digest = Digest::new("fd-pocket-structure-v1");
        digest.text(self.state_digest());
        for &position in coordinates {
            digest.point(position);
        }
        digest.finish()
    }
}

fn validate_component(
    atoms: &[ReceptorAtom],
    neighbors: &[Vec<Neighbor>],
    indices: &[usize],
) -> Result<(), RotamerError> {
    let first = &atoms[indices[0]];
    let name = first.residue_name.as_str();
    let supported = first.kind == AtomRecordKind::Atom
        && (matches!(name, "ALA" | "GLY" | "PRO" | "CYX")
            || super::topology::SUPPORTED_NAMES.contains(&name));
    let monoatomic_metal = indices.len() == 1 && first.element.category() == ElementCategory::Metal;
    let water = matches!(name, "HOH" | "WAT")
        && indices.len() <= 3
        && indices
            .iter()
            .filter(|&&i| atoms[i].element == Element::O)
            .count()
            == 1
        && indices.iter().all(|&i| {
            matches!(atoms[i].element, Element::O | Element::H)
                && neighbors[i]
                    .iter()
                    .all(|edge| atoms[edge.index].residue == first.residue)
        });
    if supported || monoatomic_metal || water {
        Ok(())
    } else {
        Err(RotamerError::InvalidInput("unsupported receptor component"))
    }
}

fn validate_size(atoms: usize, bonds: usize) -> Result<(), RotamerError> {
    if atoms == 0 {
        return Err(RotamerError::InvalidInput("empty receptor"));
    }
    if atoms > MAX_ATOMS || bonds > atoms * (MAX_NEIGHBORS / 2) {
        return Err(RotamerError::InputLimit("receptor atoms or bonds"));
    }
    Ok(())
}

fn from_record(
    record: &PdbAtomRecord,
    id: AtomId,
    element: Element,
    formal_charge: Option<i8>,
) -> Result<ReceptorAtom, RotamerError> {
    let info = &record.info;
    if info.altloc.is_some() {
        return Err(RotamerError::InvalidInput(
            "alternate location requires upstream resolution",
        ));
    }
    // ResidueKey does not distinguish segments. Refuse identifiers that would
    // collapse different segment identities onto the same chart.
    if !info.segment.is_empty() {
        return Err(RotamerError::InvalidInput(
            "segmented residue identity is unsupported",
        ));
    }
    Ok(ReceptorAtom {
        id,
        residue: ResidueKey {
            model: info.model,
            chain: info.chain,
            residue_seq: info.residue_seq,
            insertion_code: info.insertion_code,
        },
        residue_name: info.residue_name.clone(),
        name: info.name.clone(),
        element,
        position: record.position,
        formal_charge,
        kind: info.kind,
    })
}

fn element(symbol: &str) -> Option<Element> {
    use Element::*;
    [H, C, N, O, P, S, F, I, Mg, Mn, Zn, Ca, Fe, Cl, Br, Si, At]
        .into_iter()
        .find(|element| element.symbol() == symbol)
}
