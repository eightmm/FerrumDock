use super::{
    parse_sdf_records, AtomId, BondStereo, ChemicalState, DeclaredBondOrder, Dimensionality,
    Radical, SdfAtom, SdfDocument, SdfError, SdfRecord, SdfVersion, StateError,
};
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
        let bond_in_ring = validate(record)?;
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

fn validate(record: &SdfRecord) -> Result<Vec<bool>, NativeLigandError> {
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
    if record.chiral_flag {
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

    for (atom, neighbors) in record.atoms.iter().zip(&adjacency) {
        check_atom(atom, neighbors).map_err(|reason| reject(atom.line, reason))?;
    }
    for (atom, neighbors) in record.atoms.iter().zip(&adjacency) {
        if neighbors.len() >= 3
            && neighbors.iter().all(|neighbor| neighbor.order == 1)
            && !equivalent_terminal_pair(neighbors, None, &record.atoms, &adjacency)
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
                &adjacency,
            )
            && possible_double_bond_stereo(
                bond.second - 1,
                bond.first - 1,
                &record.atoms,
                &adjacency,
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
    Ok(topology.bond_in_ring)
}

fn check_atom(atom: &SdfAtom, neighbors: &[Neighbor]) -> Result<(), NativeLigandRejection> {
    use NativeLigandRejection as Reject;

    let id = AtomId(atom.number);
    if atom.radical != Radical::Absent {
        return Err(Reject::Radical {
            atom: id,
            radical: atom.radical,
        });
    }
    if atom.stereo_parity != 0 {
        return Err(Reject::AtomStereo {
            atom: id,
            parity: atom.stereo_parity,
        });
    }
    let neutral_valence = match atom.symbol.as_str() {
        "H" | "F" | "Cl" | "Br" | "I" => 1,
        "O" | "S" => 2,
        "N" => 3,
        "C" => 4,
        _ => {
            return Err(Reject::UnsupportedElement {
                atom: id,
                symbol: atom.symbol.clone(),
            })
        }
    };
    let expected = match (atom.symbol.as_str(), atom.formal_charge) {
        (_, 0) => neutral_valence,
        ("N", 1) => 4,
        ("O", -1) => 1,
        (_, charge) => return Err(Reject::UnsupportedCharge { atom: id, charge }),
    };
    let bond_order_sum = neighbors.iter().map(|neighbor| neighbor.order).sum();
    if bond_order_sum != expected {
        return Err(Reject::UnsatisfiedValence {
            atom: id,
            bond_order_sum,
            expected,
        });
    }
    if atom.declared_valence != 0 && usize::from(atom.declared_valence) != bond_order_sum {
        return Err(Reject::ConflictingValence {
            atom: id,
            bond_order_sum,
            declared: atom.declared_valence,
        });
    }
    if neighbors
        .iter()
        .filter(|neighbor| neighbor.order == 2)
        .count()
        > 1
    {
        return Err(Reject::CumulatedDoubleBonds { atom: id });
    }
    Ok(())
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
