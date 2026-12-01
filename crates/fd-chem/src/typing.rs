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
    let mut has_hetero = vec![false; ad_types.len()];
    let mut has_donor_hydrogen = vec![false; ad_types.len()];
    for bond in bonds {
        let (a, b) = (bond.atom_a, bond.atom_b);
        if a == b || a >= ad_types.len() || b >= ad_types.len() {
            return Err(TypingError::InvalidBond {
                atom_a: a,
                atom_b: b,
            });
        }
        for (atom, neighbor) in [(a, ad_types[b]), (b, ad_types[a])] {
            has_hetero[atom] |= !matches!(neighbor.element(), Element::C | Element::H);
            has_donor_hydrogen[atom] |= neighbor == AdAtomType::HD;
        }
    }
    let assigned = ad_types.iter().enumerate().map(|(index, kind)| {
        let donor = has_donor_hydrogen[index];
        let pick = |with: XsAtomType, without: XsAtomType| if donor { with } else { without };
        Some(match kind {
            AdAtomType::C | AdAtomType::A => {
                if has_hetero[index] {
                    XsAtomType::CP
                } else {
                    XsAtomType::CH
                }
            }
            AdAtomType::N => pick(XsAtomType::ND, XsAtomType::NP),
            AdAtomType::NA => pick(XsAtomType::NDA, XsAtomType::NA),
            AdAtomType::O => pick(XsAtomType::OD, XsAtomType::OP),
            AdAtomType::OA => pick(XsAtomType::ODA, XsAtomType::OA),
            AdAtomType::S | AdAtomType::SA => XsAtomType::SP,
            AdAtomType::P => XsAtomType::PP,
            AdAtomType::F => XsAtomType::FH,
            AdAtomType::Cl => XsAtomType::ClH,
            AdAtomType::Br => XsAtomType::BrH,
            AdAtomType::I => XsAtomType::IH,
            AdAtomType::Si => XsAtomType::Si,
            AdAtomType::At => XsAtomType::At,
            AdAtomType::Mg | AdAtomType::Mn | AdAtomType::Zn | AdAtomType::Ca | AdAtomType::Fe => {
                XsAtomType::MetD
            }
            AdAtomType::H | AdAtomType::HD => return None,
        })
    });
    Ok(assigned.collect())
}
