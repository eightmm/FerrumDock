use super::{AtomId, Declared, DeclaredBondOrder, StateBond, ValidatedChemicalState};
use fd_core::{EvalError, MolecularKinematics, TorsionJoint, Vec3};
use std::fmt;

pub const NATIVE_TORSION_POLICY_ID: &str = "fd-native-torsions-v1";

const MAX_ATOMS: usize = 4096;
const MAX_ACTIVE_TORSIONS: usize = 64;
const MAX_MOVING_ATOM_ENTRIES: usize = 65_536;

/// An in-memory geometry artifact over one admitted native ligand state.
#[derive(Clone, Debug, PartialEq)]
pub struct NativeTorsions {
    source_state_id: String,
    atom_ids: Vec<AtomId>,
    root_atom_indices: Vec<usize>,
    kinematics: MolecularKinematics,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NativeTorsionError {
    UnknownBondOrder { first: AtomId, second: AtomId },
    TooManyAtoms { count: usize, limit: usize },
    TooManyActiveTorsions { count: usize, limit: usize },
    TooManyMovingAtomEntries { count: usize, limit: usize },
    Kinematics(EvalError),
}

impl fmt::Display for NativeTorsionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Kinematics(error) => write!(f, "{NATIVE_TORSION_POLICY_ID}: {error}"),
            other => write!(f, "{NATIVE_TORSION_POLICY_ID}: {other:?}"),
        }
    }
}

impl std::error::Error for NativeTorsionError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Kinematics(error) => Some(error),
            _ => None,
        }
    }
}

#[derive(Clone, Copy)]
struct Neighbor {
    atom: usize,
    bond: usize,
}

struct BranchSpan {
    parent: usize,
    child: usize,
    start: usize,
    end: usize,
}

impl NativeTorsions {
    /// Construct geometry using declared single-bond bridges with a heavy
    /// substituent at each end. Declared C(=O/S)–N links, bridges next to
    /// declared triple bonds, and bridges flanked by declared multiple bonds
    /// remain rigid. Source atom IDs determine the root and traversal order.
    pub fn from_state(admitted: &ValidatedChemicalState) -> Result<Self, NativeTorsionError> {
        use DeclaredBondOrder::{Double, Single, Triple};

        let state = admitted.as_state();
        let n = state.atoms.len();
        if n > MAX_ATOMS {
            return Err(NativeTorsionError::TooManyAtoms {
                count: n,
                limit: MAX_ATOMS,
            });
        }
        let element: Vec<_> = state
            .atoms
            .iter()
            .map(|atom| {
                atom.element
                    .known()
                    .expect("admitted atom has a declared element")
                    .as_str()
            })
            .collect();

        // Admission guarantees contiguous, one-based IDs, valid bond
        // endpoints and a single connected component with a heavy atom.
        let mut adjacency = vec![Vec::new(); n];
        let mut endpoints = Vec::with_capacity(state.bonds.len());
        let mut orders = Vec::with_capacity(state.bonds.len());
        for (i, bond) in state.bonds.iter().enumerate() {
            orders.push(declared_order(bond)?);
            let (a, b) = (bond.first.0 - 1, bond.second.0 - 1);
            endpoints.push((a, b));
            adjacency[a].push(Neighbor { atom: b, bond: i });
            adjacency[b].push(Neighbor { atom: a, bond: i });
        }
        for neighbors in &mut adjacency {
            neighbors.sort_unstable_by_key(|neighbor| neighbor.atom);
        }

        let has_heavy_substituent = |index: usize, partner: usize| {
            adjacency[index]
                .iter()
                .any(|neighbor| neighbor.atom != partner && element[neighbor.atom] != "H")
        };
        let has_multiple_bond = |index: usize| {
            adjacency[index]
                .iter()
                .any(|neighbor| matches!(orders[neighbor.bond], Double | Triple))
        };
        let incident_orders = |index: usize| {
            adjacency[index]
                .iter()
                .map(|neighbor| orders[neighbor.bond])
        };
        let is_amide = |carbon: usize, nitrogen: usize| {
            element[carbon] == "C"
                && element[nitrogen] == "N"
                && adjacency[carbon].iter().any(|neighbor| {
                    orders[neighbor.bond] == Double && matches!(element[neighbor.atom], "O" | "S")
                })
        };
        let rotors: Vec<_> = endpoints
            .iter()
            .enumerate()
            .map(|(i, &(a, b))| {
                orders[i] == Single
                    && !admitted.bond_in_ring()[i]
                    && element[a] != "H"
                    && element[b] != "H"
                    && has_heavy_substituent(a, b)
                    && has_heavy_substituent(b, a)
                    && !touches_triple_bond(incident_orders(a).chain(incident_orders(b)))
                    && !(has_multiple_bond(a) && has_multiple_bond(b))
                    && !is_amide(a, b)
                    && !is_amide(b, a)
            })
            .collect();
        let rotor_count = rotors.iter().filter(|&&rotor| rotor).count();
        if rotor_count > MAX_ACTIVE_TORSIONS {
            return Err(NativeTorsionError::TooManyActiveTorsions {
                count: rotor_count,
                limit: MAX_ACTIVE_TORSIONS,
            });
        }

        let root = element
            .iter()
            .position(|symbol| *symbol != "H")
            .expect("admitted state has a heavy atom");
        let (root_atom_indices, joints) = build_tree(&adjacency, &rotors, root, rotor_count)?;
        let coords: Vec<_> = state.atoms.iter().map(|atom| atom.position).collect();
        let (sum, count) = root_atom_indices
            .iter()
            .filter(|&&atom| element[atom] != "H")
            .fold((Vec3::ZERO, 0), |(sum, count), &atom| {
                (sum + coords[atom], count + 1)
            });
        let pivot = sum * (1.0 / f64::from(count));
        let kinematics = MolecularKinematics::new(coords, pivot, joints)
            .map_err(NativeTorsionError::Kinematics)?;
        Ok(Self {
            source_state_id: state.state_id.clone(),
            atom_ids: state.atoms.iter().map(|atom| atom.id).collect(),
            root_atom_indices,
            kinematics,
        })
    }

    pub fn policy_id(&self) -> &'static str {
        NATIVE_TORSION_POLICY_ID
    }

    pub fn source_state_id(&self) -> &str {
        &self.source_state_id
    }

    /// Source atom IDs in the same order as the kinematics reference coordinates.
    pub fn atom_ids(&self) -> &[AtomId] {
        &self.atom_ids
    }

    /// Indices of the root rigid fragment's atoms, in source order.
    pub fn root_atom_indices(&self) -> &[usize] {
        &self.root_atom_indices
    }

    pub fn kinematics(&self) -> &MolecularKinematics {
        &self.kinematics
    }

    pub fn active_torsion_count(&self) -> usize {
        self.kinematics.joints().len()
    }

    /// PDBQT TORSDOF is unavailable for this in-memory source state.
    pub fn reported_torsdof(&self) -> Option<usize> {
        None
    }

    /// Effective torsions require a scorer-specific reporting policy.
    pub fn effective_torsions(&self) -> Option<f64> {
        None
    }
}

pub(crate) fn touches_triple_bond(
    mut incident_orders: impl Iterator<Item = DeclaredBondOrder>,
) -> bool {
    // Single bonds at a linear triple-bond endpoint share its axis.
    incident_orders.any(|order| order == DeclaredBondOrder::Triple)
}

fn declared_order(bond: &StateBond) -> Result<DeclaredBondOrder, NativeTorsionError> {
    match bond.order {
        Declared::Known(order) => Ok(order),
        Declared::Unknown => Err(NativeTorsionError::UnknownBondOrder {
            first: bond.first,
            second: bond.second,
        }),
    }
}

fn build_tree(
    adjacency: &[Vec<Neighbor>],
    rotors: &[bool],
    root: usize,
    rotor_count: usize,
) -> Result<(Vec<usize>, Vec<TorsionJoint>), NativeTorsionError> {
    // Each rotor is a bridge, so the DFS interval below its child is
    // exactly the child-side component after cutting that bond.
    let mut stack = vec![(root, 0)];
    let mut visit_order = Vec::with_capacity(adjacency.len());
    visit_order.push(root);
    let mut fragment = vec![None; adjacency.len()];
    fragment[root] = Some(0);
    let mut spans: Vec<BranchSpan> = Vec::with_capacity(rotor_count);
    while let Some((atom, next)) = stack.last_mut() {
        let parent = *atom;
        let fragment_id = fragment[parent].expect("visited atom has a fragment");
        if let Some(&Neighbor { atom: child, bond }) = adjacency[parent].get(*next) {
            *next += 1;
            if fragment[child].is_some() {
                continue;
            }
            if rotors[bond] {
                spans.push(BranchSpan {
                    parent,
                    child,
                    start: visit_order.len(),
                    end: 0,
                });
                fragment[child] = Some(spans.len());
            } else {
                fragment[child] = Some(fragment_id);
            }
            visit_order.push(child);
            stack.push((child, 0));
        } else {
            if fragment_id != 0 {
                let span = &mut spans[fragment_id - 1];
                if span.child == parent {
                    span.end = visit_order.len();
                }
            }
            stack.pop();
        }
    }

    let root_atoms = fragment
        .iter()
        .enumerate()
        .filter_map(|(atom, id)| (*id == Some(0)).then_some(atom))
        .collect();
    // The atom and rotor limits above also bound the sum without overflow.
    let moving_entries = spans.iter().map(|span| span.end - span.start).sum();
    if moving_entries > MAX_MOVING_ATOM_ENTRIES {
        return Err(NativeTorsionError::TooManyMovingAtomEntries {
            count: moving_entries,
            limit: MAX_MOVING_ATOM_ENTRIES,
        });
    }
    let joints = spans
        .into_iter()
        .map(|span| {
            let mut moving_atoms = visit_order[span.start..span.end].to_vec();
            moving_atoms.sort_unstable();
            TorsionJoint {
                parent_atom: span.parent,
                child_atom: span.child,
                moving_atoms,
            }
        })
        .collect();
    Ok((root_atoms, joints))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gateway::BondOrigin;

    #[test]
    fn aggregate_moving_set_limit_applies_before_lists_are_materialized() {
        let mut adjacency = vec![Vec::new(); MAX_ATOMS];
        let rotors: Vec<_> = (0..MAX_ATOMS - 1)
            .map(|bond| bond < MAX_ACTIVE_TORSIONS)
            .collect();
        for atom in 1..MAX_ATOMS {
            adjacency[atom - 1].push(Neighbor {
                atom,
                bond: atom - 1,
            });
            adjacency[atom].push(Neighbor {
                atom: atom - 1,
                bond: atom - 1,
            });
        }
        assert_eq!(
            build_tree(&adjacency, &rotors, 0, MAX_ACTIVE_TORSIONS),
            Err(NativeTorsionError::TooManyMovingAtomEntries {
                count: (1..=MAX_ACTIVE_TORSIONS).map(|i| MAX_ATOMS - i).sum(),
                limit: MAX_MOVING_ATOM_ENTRIES,
            })
        );
    }

    #[test]
    fn absent_order_cannot_be_treated_as_single() {
        let bond = StateBond {
            first: AtomId(2),
            second: AtomId(7),
            order: Declared::Unknown,
            aromatic: Declared::Unknown,
            stereo: Declared::Unknown,
            source_line: 1,
            origin: BondOrigin::SdfBondBlock,
        };
        assert_eq!(
            declared_order(&bond),
            Err(NativeTorsionError::UnknownBondOrder {
                first: AtomId(2),
                second: AtomId(7),
            })
        );
    }
}
