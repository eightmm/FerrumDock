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
        stereo_policy: native_ligand::NativeStereoPolicy,
        observed_phosphorus: Option<native_ligand::NativeProfile>,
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
        let state = Self::bind(document, record.ordinal, checks.bond_in_ring)
            .map_err(native_ligand::NativeLigandError::Admission)?;
        let geometry = native_ligand::admit_geometry(
            state.as_state(),
            record,
            document.version,
            addition,
            state.bond_in_ring(),
            stereo_policy,
            observed_phosphorus,
        )?;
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
}

#[derive(Clone, Copy)]
pub(crate) struct AtomValence {
    pub(crate) element: Element,
    expected: u8,
}

impl AtomValence {
    /// Valence of a sulfonyl sulfur, `S(=O)(=O)(-X)-Y`.
    pub(crate) fn hexavalent(self) -> Self {
        Self {
            expected: 6,
            ..self
        }
    }

    /// Valence of a neutral phosphorus with a P=X bond (phosphate,
    /// phosphonate, phosphine oxide); other phosphorus stays trivalent.
    pub(crate) fn pentavalent(self) -> Self {
        Self {
            expected: 5,
            ..self
        }
    }

    pub(crate) fn hydrogen_deficit(
        self,
        id: AtomId,
        declared_valence: u8,
        used: usize,
        complete: bool,
    ) -> Result<u8, NativeLigandRejection> {
        let expected = usize::from(self.expected);
        if used > expected
            || (used < expected
                && !(complete
                    && matches!(
                        self.element,
                        Element::C | Element::N | Element::O | Element::S | Element::P
                    )))
        {
            return Err(NativeLigandRejection::UnsatisfiedValence {
                atom: id,
                bond_order_sum: used,
                expected,
            });
        }
        if declared_valence != 0 && declared_valence != self.expected {
            return Err(NativeLigandRejection::ConflictingValence {
                atom: id,
                bond_order_sum: used,
                declared: declared_valence,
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
        // 3D perception derives parity from coordinates, so wedge direction
        // is redundant there; undefined ("either") marks stay rejected.
        let admitted_stereo = match bond.stereo {
            BondStereo::None => true,
            BondStereo::Up | BondStereo::Down => policy == AdmissionPolicy::Perceive3d,
            BondStereo::Either | BondStereo::CisTransEither => false,
        };
        if !admitted_stereo {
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
        // Neutral sulfonyl sulfur (`S(=O)(=O)` with a further single bond) is the
        // only admitted cumulation; other multiple-bond cumulations stay rejected.
        let sulfonyl = atom.symbol == "S"
            && atom.formal_charge == 0
            && neighbors.len() == 4
            && neighbors.iter().all(|n| n.order == 1 || n.order == 2)
            && neighbors
                .iter()
                .filter(|n| {
                    n.order == 2
                        && record.atoms[n.index].symbol == "O"
                        && record.atoms[n.index].formal_charge == 0
                        && adjacency[n.index].len() == 1
                })
                .count()
                == 2
            && neighbors.iter().filter(|n| n.order == 1).count() == 2;
        if policy == AdmissionPolicy::Explicit {
            // Public source admission has no phosphorus stereo model. Native
            // preparation resolves its supported P states in Perceive3d.
            if atom.symbol == "P" {
                return Err(reject(
                    atom.line,
                    Reject::UnsupportedElement {
                        atom: AtomId(atom.number),
                        symbol: atom.symbol.clone(),
                    },
                ));
            }
            let mut valence = atom_valence(AtomId(atom.number), &atom.symbol, atom.formal_charge)
                .map_err(|reason| reject(atom.line, reason))?;
            if sulfonyl {
                valence = valence.hexavalent();
            }
            let used = neighbors.iter().map(|neighbor| neighbor.order).sum();
            valence
                .hydrogen_deficit(AtomId(atom.number), atom.declared_valence, used, false)
                .map_err(|reason| reject(atom.line, reason))?;
        }
        if !sulfonyl
            && neighbors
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
    }
    if policy == AdmissionPolicy::Explicit {
        validate_explicit_stereo(record, &adjacency)?;
    }
    Ok(SourceChecks {
        bond_in_ring: topology.bond_in_ring,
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

pub(crate) fn atom_valence(
    id: AtomId,
    symbol: &str,
    formal_charge: i8,
) -> Result<AtomValence, NativeLigandRejection> {
    use NativeLigandRejection as Reject;
    let (element, neutral) = match symbol {
        "H" => (Element::H, 1),
        "F" => (Element::F, 1),
        "Cl" => (Element::Cl, 1),
        "Br" => (Element::Br, 1),
        "I" => (Element::I, 1),
        "O" => (Element::O, 2),
        "S" => (Element::S, 2),
        "P" => (Element::P, 3),
        "N" => (Element::N, 3),
        "C" => (Element::C, 4),
        _ => {
            return Err(Reject::UnsupportedElement {
                atom: id,
                symbol: symbol.to_owned(),
            })
        }
    };
    let expected = match (element, formal_charge) {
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
