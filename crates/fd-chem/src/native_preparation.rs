//! Experimental native explicit-state preparation for analytic XS scoring.
//! Source records carry coordinates and identity without AD or PDBQT fields.

use crate::gateway::{
    parse_pdb_raw_records, parse_sdf_v2000, parse_sdf_v3000, AtomOrigin, AtomRecordKind,
    ChemicalState, Declared, DeclaredBondOrder, Isotope, NativeLigandError, NativeTorsionError,
    NativeTorsions, OtherRecordClass, PdbDialect, PdbError, PdbModelSelection, SdfError,
    SdfVersion, StateError, ValidatedChemicalState, NATIVE_TORSION_POLICY_ID,
};
use crate::molecule::{
    bonded_exclusions, check_torsion_tree, effective_torsions, ordered, rigid_fragments,
    PreparedAtomCoordinates,
};
use crate::typing::{assign_xs_from_roles, XsTypingRole};
use crate::{
    Bond, BondOrder, BondSource, Element, HydrogenPolicy, MoleculeRole, PdbqtBranch,
    PreparationProvenance, PrepareError, PreparedAtom, PreparedMolecule,
};
use fd_core::Vec3;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

pub const NATIVE_PREPARATION_POLICY: &str = "fd-native-xs-prototype-v1";
pub const MAX_NATIVE_SOURCE_BYTES: usize = 256 * 1024;
const MAX_LIGAND_ATOMS: usize = 256;

#[derive(Clone, Debug, PartialEq)]
pub struct NativeAtomRecord {
    pub serial: u32,
    pub position_angstrom: Vec3,
    pub source_line: usize,
    pub origin: AtomOrigin,
    pub source_formal_charge: Declared<i8>,
}

impl PreparedAtomCoordinates for NativeAtomRecord {
    fn position_angstrom(&self) -> Vec3 {
        self.position_angstrom
    }
}

#[derive(Debug)]
pub enum NativePreparationError {
    Unsupported(String),
    Sdf(SdfError),
    Ligand(NativeLigandError),
    Pdb(PdbError),
    State(StateError),
    Torsions(NativeTorsionError),
    Prepared(PrepareError),
}

impl fmt::Display for NativePreparationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{NATIVE_PREPARATION_POLICY}: ")?;
        match self {
            Self::Unsupported(reason) => f.write_str(reason),
            Self::Sdf(error) => error.fmt(f),
            Self::Ligand(error) => error.fmt(f),
            Self::Pdb(error) => error.fmt(f),
            Self::State(error) => error.fmt(f),
            Self::Torsions(error) => error.fmt(f),
            Self::Prepared(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for NativePreparationError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Unsupported(_) => None,
            Self::Sdf(error) => Some(error),
            Self::Ligand(error) => Some(error),
            Self::Pdb(error) => Some(error),
            Self::State(error) => Some(error),
            Self::Torsions(error) => Some(error),
            Self::Prepared(error) => Some(error),
        }
    }
}

fn unsupported(reason: impl Into<String>) -> NativePreparationError {
    NativePreparationError::Unsupported(reason.into())
}

fn check_source_size(bytes: &[u8]) -> Result<(), NativePreparationError> {
    if bytes.len() > MAX_NATIVE_SOURCE_BYTES {
        return Err(unsupported(format!(
            "source exceeds {MAX_NATIVE_SOURCE_BYTES} bytes"
        )));
    }
    Ok(())
}

/// Prepares one neutral, acyclic, saturated, explicit-H 3D SDF record containing C/O/H.
pub fn prepare_native_ligand(
    bytes: &[u8],
    version: SdfVersion,
) -> Result<PreparedMolecule<NativeAtomRecord>, NativePreparationError> {
    check_source_size(bytes)?;
    let document = match version {
        SdfVersion::V2000 => parse_sdf_v2000(bytes),
        SdfVersion::V3000 => parse_sdf_v3000(bytes),
    }
    .map_err(NativePreparationError::Sdf)?;
    let record = document
        .single()
        .map_err(|_| unsupported("requires a single SDF record"))?;
    if record.atoms.len() > MAX_LIGAND_ATOMS {
        return Err(unsupported(format!(
            "ligand exceeds {MAX_LIGAND_ATOMS} atoms"
        )));
    }
    let admitted = ValidatedChemicalState::from_document(&document, 1)
        .map_err(NativePreparationError::Ligand)?;
    let state = admitted.as_state();
    if admitted.bond_in_ring().iter().any(|&cyclic| cyclic)
        || state
            .bonds
            .iter()
            .any(|bond| bond.order != Declared::Known(DeclaredBondOrder::Single))
    {
        return Err(unsupported(
            "ligand requires an acyclic graph with only single bonds",
        ));
    }
    let mut input_atoms = Vec::with_capacity(state.atoms.len());
    for atom in &state.atoms {
        let element = match atom.element.known().map(String::as_str) {
            Some("H") => Element::H,
            Some("C") => Element::C,
            Some("O") => Element::O,
            _ => {
                return Err(unsupported(format!(
                    "atom {}: ligand elements must be C, O or H",
                    atom.id.0
                )))
            }
        };
        if atom.formal_charge != Declared::Known(0)
            || atom.isotope != Declared::Known(Isotope::Default)
        {
            return Err(unsupported(format!(
                "atom {}: ligand must be neutral and use default isotope encoding",
                atom.id.0
            )));
        }
        input_atoms.push((element, 0));
    }
    if !input_atoms
        .iter()
        .any(|&(element, _)| element == Element::C)
    {
        return Err(unsupported("ligand requires at least one carbon atom"));
    }
    let torsions =
        NativeTorsions::from_state(&admitted).map_err(NativePreparationError::Torsions)?;
    let joints = torsions.kinematics().joints();
    let axes: BTreeSet<_> = joints
        .iter()
        .map(|joint| ordered(joint.parent_atom, joint.child_atom))
        .collect();
    let bonds = state
        .bonds
        .iter()
        .map(|bond| {
            let atom_a = bond.first.0 - 1;
            let atom_b = bond.second.0 - 1;
            Bond {
                atom_a,
                atom_b,
                order: BondOrder::Single,
                aromatic: false,
                rotatable: axes.contains(&ordered(atom_a, atom_b)),
            }
        })
        .collect();
    let branches = joints
        .iter()
        .enumerate()
        .map(|(i, joint)| PdbqtBranch {
            parent_serial: state.atoms[joint.parent_atom].id.0 as u32,
            child_serial: state.atoms[joint.child_atom].id.0 as u32,
            parent_atom_index: joint.parent_atom,
            child_atom_index: joint.child_atom,
            parent_branch: joints[..i]
                .iter()
                .rposition(|parent| parent.moving_atoms.contains(&joint.parent_atom)),
            subtree_atom_indices: joint.moving_atoms.clone(),
        })
        .collect();
    let molecule = assemble(
        state,
        input_atoms,
        bonds,
        branches,
        torsions.root_atom_indices().to_vec(),
        MoleculeRole::Ligand,
        NATIVE_TORSION_POLICY_ID,
    )?;
    molecule
        .to_kinematics()
        .map_err(NativePreparationError::Prepared)?;
    Ok(molecule)
}

const GLYCINE_STATE: &str = "explicit-zwitterionic-glycine-pdb-v1";
const GLYCINE_ATOMS: [(&str, Element, i8); 10] = [
    ("N", Element::N, 1),
    ("CA", Element::C, 0),
    ("C", Element::C, 0),
    ("O", Element::O, 0),
    ("OXT", Element::O, -1),
    ("H1", Element::H, 0),
    ("H2", Element::H, 0),
    ("H3", Element::H, 0),
    ("HA2", Element::H, 0),
    ("HA3", Element::H, 0),
];
const GLYCINE_BONDS: [(&str, &str, BondOrder); 9] = [
    ("N", "CA", BondOrder::Single),
    ("CA", "C", BondOrder::Single),
    ("C", "O", BondOrder::Double),
    ("C", "OXT", BondOrder::Single),
    ("N", "H1", BondOrder::Single),
    ("N", "H2", BondOrder::Single),
    ("N", "H3", BondOrder::Single),
    ("CA", "HA2", BondOrder::Single),
    ("CA", "HA3", BondOrder::Single),
];

/// Prepares a rigid one-residue PDB with the exact explicit zwitterionic glycine template.
pub fn prepare_native_receptor(
    bytes: &[u8],
) -> Result<PreparedMolecule<NativeAtomRecord>, NativePreparationError> {
    check_source_size(bytes)?;
    let records =
        parse_pdb_raw_records(bytes, PdbDialect::Pdb).map_err(NativePreparationError::Pdb)?;
    if !records.models.is_empty()
        || !records.conect.is_empty()
        || records
            .other
            .iter()
            .any(|record| record.class == OtherRecordClass::ChemistryDeclaration)
    {
        return Err(unsupported(
            "receptor requires no MODEL, CONECT or chemistry declarations",
        ));
    }
    if records.atoms.len() != GLYCINE_ATOMS.len() {
        return Err(unsupported(
            "receptor requires the ten explicit atoms of zwitterionic GLY",
        ));
    }
    let first = &records.atoms[0].info;
    if !matches!(records.ter_lines.as_slice(), [] | [_])
        || records
            .ter_lines
            .first()
            .is_some_and(|&line| line <= records.atoms[9].line)
    {
        return Err(unsupported("receptor accepts a single trailing TER"));
    }
    let mut by_name = BTreeMap::new();
    let mut input_atoms = Vec::with_capacity(records.atoms.len());
    for (index, atom) in records.atoms.iter().enumerate() {
        let info = &atom.info;
        if info.kind != AtomRecordKind::Atom {
            return Err(unsupported("receptor requires ATOM-only records"));
        }
        if info.residue_name != "GLY"
            || info.chain != first.chain
            || info.residue_seq != first.residue_seq
            || info.insertion_code != first.insertion_code
            || info.segment != first.segment
        {
            return Err(unsupported("receptor requires exactly one GLY residue"));
        }
        if info.altloc.is_some() || info.occupancy != Some(1.0) {
            return Err(unsupported(
                "receptor requires full occupancy without alternate locations",
            ));
        }
        let Some(&(_, element, charge)) = GLYCINE_ATOMS
            .iter()
            .find(|&&(name, _, _)| name == info.name)
        else {
            return Err(unsupported(format!("unexpected GLY atom {}", info.name)));
        };
        if by_name.insert(info.name.as_str(), index).is_some() {
            return Err(unsupported(format!("duplicate GLY atom {}", info.name)));
        }
        if u32::try_from(info.serial).map_or(true, |serial| serial == 0)
            || atom.element.known().map(String::as_str) != Some(element.symbol())
        {
            return Err(unsupported(format!(
                "GLY atom {} requires a positive serial and element {element}",
                info.name
            )));
        }
        let matching_charge = match atom.formal_charge {
            Declared::Known(declared) => declared == charge,
            Declared::Unknown => charge == 0,
        };
        if !matching_charge {
            return Err(unsupported(format!(
                "GLY atom {} requires formal charge {charge}",
                info.name
            )));
        }
        input_atoms.push((element, charge));
    }
    let mut bonds = Vec::with_capacity(GLYCINE_BONDS.len());
    for (a, b, order) in GLYCINE_BONDS {
        let (atom_a, atom_b) = (by_name[a], by_name[b]);
        let distance = (records.atoms[atom_a].position - records.atoms[atom_b].position).norm();
        if !(0.5..=2.0).contains(&distance) {
            return Err(unsupported(format!(
                "GLY template bond {a}–{b} has unsupported length"
            )));
        }
        bonds.push(Bond {
            atom_a,
            atom_b,
            order,
            aromatic: false,
            rotatable: false,
        });
    }
    let state = ChemicalState::from_pdb_records(&records, PdbModelSelection::NoModelRecords)
        .map_err(NativePreparationError::State)?;
    let roots = (0..state.atoms.len()).collect();
    assemble(
        &state,
        input_atoms,
        bonds,
        Vec::new(),
        roots,
        MoleculeRole::Receptor,
        GLYCINE_STATE,
    )
}

fn assemble(
    state: &ChemicalState,
    input_atoms: Vec<(Element, i8)>,
    bonds: Vec<Bond>,
    branches: Vec<PdbqtBranch>,
    root_atom_indices: Vec<usize>,
    role: MoleculeRole,
    options: &str,
) -> Result<PreparedMolecule<NativeAtomRecord>, NativePreparationError> {
    let serial = |index: usize| match &state.atoms[index].origin {
        AtomOrigin::Smiles { .. } | AtomOrigin::Sdf { .. } => state.atoms[index].id.0 as u32,
        AtomOrigin::Pdb(info) => info.serial as u32,
    };
    let element = |index: usize| input_atoms[index].0;
    let mut adjacency = vec![Vec::new(); state.atoms.len()];
    let mut bond_by_pair = BTreeMap::new();
    for bond in &bonds {
        adjacency[bond.atom_a].push(bond.atom_b);
        adjacency[bond.atom_b].push(bond.atom_a);
        bond_by_pair.insert(ordered(bond.atom_a, bond.atom_b), bond.rotatable);
    }
    check_torsion_tree(serial, &adjacency, &bonds, &bond_by_pair, &branches, role)
        .map_err(NativePreparationError::Prepared)?;
    if role == MoleculeRole::Ligand
        && input_atoms.iter().enumerate().any(|(i, &(kind, _))| {
            kind == Element::O && adjacency[i].iter().any(|&j| element(j) == Element::O)
        })
    {
        return Err(unsupported(
            "ligand oxygen is limited to alcohol and ether groups",
        ));
    }
    let mut typing_roles = Vec::with_capacity(state.atoms.len());
    let mut parents = Vec::with_capacity(state.atoms.len());
    for (i, &(element, _)) in input_atoms.iter().enumerate() {
        let parent = if element == Element::H {
            match adjacency[i].as_slice() {
                [parent] if input_atoms[*parent].0 != Element::H => Some(*parent),
                _ => {
                    return Err(unsupported(format!(
                        "hydrogen {} requires one heavy parent",
                        serial(i)
                    )))
                }
            }
        } else {
            None
        };
        typing_roles.push(XsTypingRole {
            element,
            acceptor: element == Element::O,
            donor_hydrogen: parent
                .is_some_and(|parent| matches!(input_atoms[parent].0, Element::N | Element::O)),
        });
        parents.push(parent);
    }
    let xs_types = assign_xs_from_roles(&typing_roles, &bonds)
        .map_err(|error| NativePreparationError::Prepared(error.into()))?;
    let fragments = rigid_fragments(&adjacency, &bond_by_pair);
    let atoms = state
        .atoms
        .iter()
        .enumerate()
        .map(|(i, atom)| PreparedAtom {
            raw: NativeAtomRecord {
                serial: serial(i),
                position_angstrom: atom.position,
                source_line: atom.source_line,
                origin: atom.origin.clone(),
                source_formal_charge: atom.formal_charge,
            },
            element: element(i),
            formal_charge: Some(input_atoms[i].1),
            isotope: None,
            retained_parent_serial: parents[i].map(serial),
            xs_type: xs_types[i],
            rigid_fragment: fragments[i],
        })
        .collect();
    let serial_to_index = (0..state.atoms.len())
        .map(|index| (serial(index), index))
        .collect();
    Ok(PreparedMolecule {
        provenance: PreparationProvenance {
            schema_version: NATIVE_PREPARATION_POLICY.to_owned(),
            molecule_id: state.state_id.clone(),
            role,
            coordinate_unit: "angstrom".to_owned(),
            charge_unit: "e".to_owned(),
            preparation_tool: "ferrumdock-native".to_owned(),
            preparation_version: NATIVE_PREPARATION_POLICY.to_owned(),
            preparation_options: options.to_owned(),
            typing_policy: NATIVE_PREPARATION_POLICY.to_owned(),
            hydrogen_policy: HydrogenPolicy::ExplicitAll,
            bond_source: BondSource::AuthoritativeGraph,
            input_sha256: state.provenance.source_sha256.clone(),
        },
        atoms,
        serial_to_index,
        remarks: Vec::new(),
        bonds,
        active_torsion_count: branches.len(),
        branches,
        root_atom_indices,
        reported_torsdof: None,
        vina_effective_torsions: effective_torsions(
            |index| element(index) != Element::H,
            &adjacency,
            &bond_by_pair,
        ),
        bonded_exclusions: bonded_exclusions(&adjacency, None)
            .map_err(NativePreparationError::Prepared)?,
    })
}
