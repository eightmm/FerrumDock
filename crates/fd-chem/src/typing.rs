//! Topology-dependent AD4-label to Vina XS assignment, following the table in
//! `docs/chemistry-and-scoring.md` section 4. No chemistry is perceived: the
//! covalent graph and hydrogen state must be declared by the caller.

use crate::molecule::{Bond, BondSource, HydrogenPolicy};
use crate::{AdAtomType, Element, XsAtomType};
use std::fmt;

/// Name of the only supported typing profile.
pub const TYPING_POLICY: &str = "vina-xs-bb64e5e-v1";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TypingError {
    /// Adjacency is unknown. It is never treated as "no neighbors".
    NeedsConnectivity,
    NeedsHydrogenState,
    /// A bond refers to a missing atom index or joins an atom to itself.
    InvalidBond {
        atom_a: usize,
        atom_b: usize,
    },
}

impl fmt::Display for TypingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NeedsConnectivity => {
                f.write_str("XS typing needs connectivity: bond_source is unknown")
            }
            Self::NeedsHydrogenState => {
                f.write_str("XS typing needs a hydrogen state: hydrogen_policy is unknown")
            }
            Self::InvalidBond { atom_a, atom_b } => {
                write!(f, "invalid bond between atom indices {atom_a} and {atom_b}")
            }
        }
    }
}

impl std::error::Error for TypingError {}

/// Assign one XS type per atom, in input order. `H`/`HD` yield `None` because
/// they are not ordinary XS pair sites. `bonds` is taken to be the complete
/// adjacency; this function does not validate valence or graph completeness.
pub fn assign_xs_types(
    ad_types: &[AdAtomType],
    bonds: &[Bond],
    bond_source: BondSource,
    hydrogen_policy: HydrogenPolicy,
) -> Result<Vec<Option<XsAtomType>>, TypingError> {
    if bond_source == BondSource::Unknown {
        return Err(TypingError::NeedsConnectivity);
    }
    if hydrogen_policy == HydrogenPolicy::Unknown {
        return Err(TypingError::NeedsHydrogenState);
    }
    let roles: Vec<_> = ad_types
        .iter()
        .map(|&ad_type| XsTypingRole {
            element: ad_type.element(),
            acceptor: matches!(ad_type, AdAtomType::NA | AdAtomType::OA),
            donor_hydrogen: ad_type == AdAtomType::HD,
        })
        .collect();
    assign_xs_from_roles(&roles, bonds)
}

pub(crate) struct XsTypingRole {
    pub element: Element,
    pub acceptor: bool,
    pub donor_hydrogen: bool,
}

pub(crate) fn assign_xs_from_roles(
    roles: &[XsTypingRole],
    bonds: &[Bond],
) -> Result<Vec<Option<XsAtomType>>, TypingError> {
    let mut has_hetero = vec![false; roles.len()];
    let mut has_donor_hydrogen = vec![false; roles.len()];
    for bond in bonds {
        let (a, b) = (bond.atom_a, bond.atom_b);
        if a == b || a >= roles.len() || b >= roles.len() {
            return Err(TypingError::InvalidBond {
                atom_a: a,
                atom_b: b,
            });
        }
        for (atom, neighbor) in [(a, &roles[b]), (b, &roles[a])] {
            has_hetero[atom] |= !matches!(neighbor.element, Element::C | Element::H);
            has_donor_hydrogen[atom] |= neighbor.donor_hydrogen;
        }
    }
    let assigned = roles.iter().enumerate().map(|(index, role)| {
        let donor = has_donor_hydrogen[index];
        let pick = |with, without| if donor { with } else { without };
        Some(match role.element {
            Element::C => pick_carbon(has_hetero[index]),
            Element::N if role.acceptor => pick(XsAtomType::NDA, XsAtomType::NA),
            Element::N => pick(XsAtomType::ND, XsAtomType::NP),
            Element::O if role.acceptor => pick(XsAtomType::ODA, XsAtomType::OA),
            Element::O => pick(XsAtomType::OD, XsAtomType::OP),
            Element::S | Element::Se => XsAtomType::SP,
            Element::P => XsAtomType::PP,
            Element::F => XsAtomType::FH,
            Element::Cl => XsAtomType::ClH,
            Element::Br => XsAtomType::BrH,
            Element::I => XsAtomType::IH,
            Element::Si => XsAtomType::Si,
            Element::At => XsAtomType::At,
            Element::Mg
            | Element::Mn
            | Element::Zn
            | Element::Ca
            | Element::Fe
            | Element::Na
            | Element::K
            | Element::Co
            | Element::Ni
            | Element::Cu
            | Element::Cd
            // Mo is NOT in upstream Vina 1.2.7; guarded in molecule.rs behind
            // opt-in experimental-mo-metd-v1 spherical Met_D approximation.
            | Element::Mo => XsAtomType::MetD,
            Element::H => return None,
        })
    });
    Ok(assigned.collect())
}

fn pick_carbon(has_hetero: bool) -> XsAtomType {
    if has_hetero {
        XsAtomType::CP
    } else {
        XsAtomType::CH
    }
}
