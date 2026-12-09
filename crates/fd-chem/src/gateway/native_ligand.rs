use super::{
    parse_sdf_records, AtomId, BondStereo, ChemicalState, DeclaredBondOrder, Dimensionality,
    Radical, SdfAtom, SdfDocument, SdfError, SdfRecord, SdfVersion, StateError,
};
use crate::native_ligand::{self, AdmittedGeometry, HydrogenAddition};
use crate::Element;
use std::fmt;

/// A source chemical state admitted by the native 3D SDF rules.
#[derive(Clone, Debug, PartialEq)]
pub struct ValidatedChemicalState {
    state: ChemicalState,
    bond_in_ring: Vec<bool>,
}

impl ValidatedChemicalState {
    /// Parses strict SDF/MOL bytes and admits the one-based record selected by
    /// the caller. Taking source bytes binds the record to its source digest
    /// and ensures all parser invariants hold before checking chemistry.
    ///
    /// Requires declared 3D, one component containing a heavy atom, distinct
    /// bonded positions, supported closed-shell valences satisfied by explicit
    /// bonds, and unambiguous local stereo.
    pub fn from_sdf(
        bytes: &[u8],
        version: SdfVersion,
        ordinal: usize,
    ) -> Result<Self, NativeLigandError> {
        let document = parse_sdf_records(bytes, version).map_err(NativeLigandError::Parse)?;
        Self::from_document(&document, ordinal)
    }

    pub(crate) fn from_document(
        document: &SdfDocument,
        ordinal: usize,
    ) -> Result<Self, NativeLigandError> {
        let record = document
            .record(ordinal)
            .map_err(NativeLigandError::Selection)?;
        let checks = validate_source(record, AdmissionPolicy::Explicit)?;
        Self::bind(document, ordinal, checks.bond_in_ring)
    }

    /// The geometry lane can resolve explicit aromaticity, hydrogen deficits
    /// and stereo only while preparing its conformer. Bind the source state
    /// after all of those checks succeed, keeping the public entry point strict.
    pub(crate) fn from_preparation_document(
        document: &SdfDocument,
        addition: HydrogenAddition,
    ) -> Result<(Self, AdmittedGeometry), native_ligand::NativeLigandError> {
        let record = document
            .single()
            .map_err(native_ligand::NativeLigandError::State)?;
        if record.atoms.len() > native_ligand::MAX_SOURCE_ATOMS
            || record.bonds.len() > native_ligand::MAX_SOURCE_BONDS
        {
            return Err(native_ligand::NativeLigandError::Limit(
                "native SDF atom or bond limit exceeded",
            ));
        }
        let checks = validate_source(record, AdmissionPolicy::Perceive3d)
            .map_err(native_ligand::NativeLigandError::Admission)?;
        let geometry = native_ligand::admit_geometry(
            record,
            document.version,
            addition,
            &checks.bond_in_ring,
            &checks.atoms,
        )?;
        let state = Self::bind(document, record.ordinal, checks.bond_in_ring)
            .map_err(native_ligand::NativeLigandError::Admission)?;
        Ok((state, geometry))
    }

    fn bind(
        document: &SdfDocument,
        ordinal: usize,
        bond_in_ring: Vec<bool>,
    ) -> Result<Self, NativeLigandError> {
        let state = ChemicalState::from_sdf_record(document, ordinal)
            .map_err(NativeLigandError::Selection)?;
        Ok(Self {
            state,
            bond_in_ring,
        })
    }

    pub fn as_state(&self) -> &ChemicalState {
        &self.state
    }

    pub(crate) fn bond_in_ring(&self) -> &[bool] {
        &self.bond_in_ring
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NativeLigandError {
    Parse(SdfError),
    Selection(StateError),
    Rejected {
        record: usize,
        line: usize,
        reason: NativeLigandRejection,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NativeLigandRejection {
    RequiresDeclared3d(Dimensionality),
    Disconnected {
        components: usize,
    },
    NoHeavyAtoms,
    InvalidTopology(&'static str),
    UnsupportedElement {
        atom: AtomId,
        symbol: String,
    },
    UnsupportedCharge {
        atom: AtomId,
        charge: i8,
    },
    Radical {
        atom: AtomId,
        radical: Radical,
    },
    AromaticBond {
        first: AtomId,
        second: AtomId,
    },
    CoincidentBondedAtoms {
        first: AtomId,
        second: AtomId,
    },
    UnsatisfiedValence {
        atom: AtomId,
        bond_order_sum: usize,
        expected: usize,
    },
    ConflictingValence {
        atom: AtomId,
        bond_order_sum: usize,
        declared: u8,
    },
    ChiralFlag,
    AtomStereo {
        atom: AtomId,
        parity: u8,
    },
    BondStereo {
        first: AtomId,
        second: AtomId,
        stereo: BondStereo,
    },
    PotentialTetrahedralStereo {
        atom: AtomId,
    },
    PotentialDoubleBondStereo {
        first: AtomId,
        second: AtomId,
    },
    CumulatedDoubleBonds {
        atom: AtomId,
    },
}

impl fmt::Display for NativeLigandError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Parse(error) => error.fmt(f),
            Self::Selection(error) => error.fmt(f),
            Self::Rejected {
                record,
                line,
                reason,
            } => write!(
                f,
                "native SDF ligand record {record}, line {line} rejected ({reason:?})"
            ),
        }
    }
}

impl std::error::Error for NativeLigandError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Parse(error) => Some(error),
            Self::Selection(error) => Some(error),
            Self::Rejected { .. } => None,
        }
    }
}

#[derive(Clone, Copy)]
struct Neighbor {
    index: usize,
    order: usize,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum AdmissionPolicy {
    Explicit,
    Perceive3d,
}

struct SourceChecks {
    bond_in_ring: Vec<bool>,
    atoms: Vec<AtomValence>,
}

#[derive(Clone, Copy)]
pub(crate) struct AtomValence {
    pub(crate) element: Element,
    expected: u8,
}

impl AtomValence {
    pub(crate) fn hydrogen_deficit(
        self,
        atom: &SdfAtom,
        used: usize,
        complete: bool,
    ) -> Result<u8, NativeLigandRejection> {
        let expected = usize::from(self.expected);
        if used > expected
            || (used < expected
                && !(complete
                    && matches!(
                        self.element,
                        Element::C | Element::N | Element::O | Element::S
                    )))
        {
            return Err(NativeLigandRejection::UnsatisfiedValence {
                atom: AtomId(atom.number),
                bond_order_sum: used,
                expected,
            });
        }
        if atom.declared_valence != 0 && atom.declared_valence != self.expected {
            return Err(NativeLigandRejection::ConflictingValence {
                atom: AtomId(atom.number),
                bond_order_sum: used,
                declared: atom.declared_valence,
            });
        }
        Ok((expected - used) as u8)
    }
}

fn validate_source(
    record: &SdfRecord,
    policy: AdmissionPolicy,
) -> Result<SourceChecks, NativeLigandError> {
    use NativeLigandRejection as Reject;

    let reject = |line, reason| NativeLigandError::Rejected {
        record: record.ordinal,
        line,
        reason,
    };
    if record.dimensionality != Dimensionality::Declared3d {
        return Err(reject(
            record.first_line + 1,
            Reject::RequiresDeclared3d(record.dimensionality),
        ));
    }
    if policy == AdmissionPolicy::Explicit && record.chiral_flag {
        return Err(reject(record.first_line, Reject::ChiralFlag));
    }
    let topology = record
        .ring_topology()
        .map_err(|reason| reject(record.first_line, Reject::InvalidTopology(reason)))?;
    if topology.components != 1 {
        return Err(reject(
            record.first_line,
            Reject::Disconnected {
                components: topology.components,
            },
        ));
    }
    if record.atoms.iter().all(|atom| atom.symbol == "H") {
        return Err(reject(record.first_line, Reject::NoHeavyAtoms));
    }

    // The strict readers guarantee contiguous atom ids and valid endpoints.
    let mut adjacency = vec![Vec::new(); record.atoms.len()];
    for bond in &record.bonds {
        let first = AtomId(bond.first);
        let second = AtomId(bond.second);
        let order = match bond.order {
            DeclaredBondOrder::Single => 1,
            DeclaredBondOrder::Double => 2,
            DeclaredBondOrder::Triple => 3,
            DeclaredBondOrder::Aromatic if policy == AdmissionPolicy::Perceive3d => 1,
            DeclaredBondOrder::Aromatic => {
                return Err(reject(bond.line, Reject::AromaticBond { first, second }));
            }
        };
        if bond.stereo != BondStereo::None {
            return Err(reject(
                bond.line,
                Reject::BondStereo {
                    first,
                    second,
                    stereo: bond.stereo,
                },
            ));
        }
        let (a, b) = (bond.first - 1, bond.second - 1);
        if record.atoms[a].position == record.atoms[b].position {
            return Err(reject(
                bond.line,
                Reject::CoincidentBondedAtoms { first, second },
            ));
        }
        adjacency[a].push(Neighbor { index: b, order });
        adjacency[b].push(Neighbor { index: a, order });
    }

    let mut atoms = Vec::with_capacity(record.atoms.len());
    for (atom, neighbors) in record.atoms.iter().zip(&adjacency) {
        if atom.radical != Radical::Absent {
            return Err(reject(
                atom.line,
                Reject::Radical {
                    atom: AtomId(atom.number),
                    radical: atom.radical,
                },
            ));
        }
        if policy == AdmissionPolicy::Explicit && atom.stereo_parity != 0 {
            return Err(reject(
                atom.line,
                Reject::AtomStereo {
                    atom: AtomId(atom.number),
                    parity: atom.stereo_parity,
                },
            ));
        }
        let valence = atom_valence(atom).map_err(|reason| reject(atom.line, reason))?;
        if policy == AdmissionPolicy::Explicit {
            let used = neighbors.iter().map(|neighbor| neighbor.order).sum();
            valence
                .hydrogen_deficit(atom, used, false)
                .map_err(|reason| reject(atom.line, reason))?;
        }
        if neighbors
            .iter()
            .filter(|neighbor| neighbor.order == 2)
            .count()
            > 1
        {
            return Err(reject(
                atom.line,
                Reject::CumulatedDoubleBonds {
                    atom: AtomId(atom.number),
                },
            ));
        }
        atoms.push(valence);
    }
    if policy == AdmissionPolicy::Explicit {
        validate_explicit_stereo(record, &adjacency)?;
    }
    Ok(SourceChecks {
        bond_in_ring: topology.bond_in_ring,
        atoms,
    })
}

fn validate_explicit_stereo(
    record: &SdfRecord,
    adjacency: &[Vec<Neighbor>],
) -> Result<(), NativeLigandError> {
    use NativeLigandRejection as Reject;
    let reject = |line, reason| NativeLigandError::Rejected {
        record: record.ordinal,
        line,
        reason,
    };
    for (atom, neighbors) in record.atoms.iter().zip(adjacency) {
        if neighbors.len() >= 3
            && neighbors.iter().all(|neighbor| neighbor.order == 1)
            && !equivalent_terminal_pair(neighbors, None, &record.atoms, adjacency)
        {
            return Err(reject(
                atom.line,
                Reject::PotentialTetrahedralStereo {
                    atom: AtomId(atom.number),
                },
            ));
        }
    }
    for bond in &record.bonds {
        if bond.order == DeclaredBondOrder::Double
            && possible_double_bond_stereo(
                bond.first - 1,
                bond.second - 1,
                &record.atoms,
                adjacency,
            )
            && possible_double_bond_stereo(
                bond.second - 1,
                bond.first - 1,
                &record.atoms,
                adjacency,
            )
        {
            return Err(reject(
                bond.line,
                Reject::PotentialDoubleBondStereo {
                    first: AtomId(bond.first),
                    second: AtomId(bond.second),
                },
            ));
        }
    }
    Ok(())
}

fn atom_valence(atom: &SdfAtom) -> Result<AtomValence, NativeLigandRejection> {
    use NativeLigandRejection as Reject;
    let id = AtomId(atom.number);
    let (element, neutral) = match atom.symbol.as_str() {
        "H" => (Element::H, 1),
        "F" => (Element::F, 1),
        "Cl" => (Element::Cl, 1),
        "Br" => (Element::Br, 1),
        "I" => (Element::I, 1),
        "O" => (Element::O, 2),
        "S" => (Element::S, 2),
        "N" => (Element::N, 3),
        "C" => (Element::C, 4),
        _ => {
            return Err(Reject::UnsupportedElement {
                atom: id,
                symbol: atom.symbol.clone(),
            })
        }
    };
    let expected = match (element, atom.formal_charge) {
        (_, 0) => neutral,
        (Element::N, 1) => 4,
        (Element::O, -1) => 1,
        (_, charge) => return Err(Reject::UnsupportedCharge { atom: id, charge }),
    };
    Ok(AtomValence { element, expected })
}

fn possible_double_bond_stereo(
    index: usize,
    partner: usize,
    atoms: &[SdfAtom],
    adjacency: &[Vec<Neighbor>],
) -> bool {
    let neighbors = &adjacency[index];
    // Validated neutral imine-like nitrogen contributes a lone pair
    // alongside its single covalent substituent.
    (neighbors.len() > 1) && !equivalent_terminal_pair(neighbors, Some(partner), atoms, adjacency)
}

fn equivalent_terminal_pair(
    neighbors: &[Neighbor],
    excluded: Option<usize>,
    atoms: &[SdfAtom],
    adjacency: &[Vec<Neighbor>],
) -> bool {
    let terminal = |index| Some(index) != excluded && adjacency[index].len() == 1;
    // Swapping matching terminal atoms preserves the declared graph, even
    // when the other branches involve rings. No coordinate or CIP inference.
    for (offset, first) in neighbors.iter().enumerate() {
        if !terminal(first.index) {
            continue;
        }
        let a = &atoms[first.index];
        for second in &neighbors[offset + 1..] {
            if !terminal(second.index) || first.order != second.order {
                continue;
            }
            let b = &atoms[second.index];
            if a.symbol == b.symbol && a.isotope == b.isotope && a.formal_charge == b.formal_charge
            {
                return true;
            }
        }
    }
    false
}
