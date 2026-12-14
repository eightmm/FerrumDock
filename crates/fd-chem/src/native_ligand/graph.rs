use super::{
    scoring, HydrogenAddition, NativeAtom, NativeAtomId, NativeLigandError as Error, NativeProfile,
    PreparedLigandSystem, SourceBondPerception, TorsionCounts,
};
use crate::gateway::{
    self, touches_triple_bond, AtomId, AtomOrigin, ChemicalState, DeclaredBondOrder, Isotope,
    SourceSelection,
};
use crate::molecule::{bonded_exclusions, effective_torsions, ordered, rigid_fragments};
use crate::{Bond, BondOrder, Element};
use fd_core::{MolecularKinematics, TorsionJoint, Vec3};
use std::collections::{BTreeMap, VecDeque};

#[derive(Clone, Debug)]
pub(crate) struct Graph<A = NativeAtom> {
    pub atoms: Vec<A>,
    pub bonds: Vec<Bond>,
    pub adj: Vec<Vec<(usize, usize)>>,
    pub missing_hydrogens: Vec<u8>,
    pub hybrid: Vec<Hybrid>,
    pub delocalized_nitrogen: Vec<bool>,
    pub aromatic_donor: Vec<bool>,
}

/// Neutral four-coordinate sulfonyl sulfur: two terminal neutral `=O` and two
/// single bonds. This is the only admitted multiple-bond cumulation.
pub(super) fn is_sulfonyl(
    adj: &[Vec<(usize, usize)>],
    bonds: &[Bond],
    atom: impl Fn(usize) -> (Element, i8),
    i: usize,
) -> bool {
    let edges = &adj[i];
    atom(i) == (Element::S, 0)
        && edges.len() == 4
        && edges
            .iter()
            .filter(|&&(j, e)| {
                bonds[e].order == BondOrder::Double
                    && atom(j) == (Element::O, 0)
                    && adj[j].len() == 1
            })
            .count()
            == 2
        && edges
            .iter()
            .filter(|&&(_, e)| bonds[e].order == BondOrder::Single)
            .count()
            == 2
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Hybrid {
    Linear,
    Planar,
    Tetrahedral,
}

#[derive(Clone, Debug)]
pub(crate) struct TopologyAtom {
    pub id: AtomId,
    pub element: Element,
    pub formal_charge: i8,
    pub isotope: Isotope,
    declared_valence: u8,
    bracket_hydrogens: Option<u8>,
}

impl Graph<TopologyAtom> {
    pub(crate) fn from_state<P>(
        state: &ChemicalState<P>,
        addition: HydrogenAddition,
        ring: Option<&[bool]>,
    ) -> Result<(Self, Vec<SourceBondPerception>), Error> {
        if state.atoms.is_empty()
            || state.atoms.len() > super::MAX_SOURCE_ATOMS
            || state.bonds.len() > super::MAX_SOURCE_BONDS
        {
            return Err(Error::Limit(
                "native source atom or bond count outside bounds",
            ));
        }
        let rejected = |line, reason| match state.provenance.selection {
            SourceSelection::SdfRecord(record) => {
                Error::Admission(gateway::NativeLigandError::Rejected {
                    record,
                    line,
                    reason,
                })
            }
            _ => Error::Source(reason),
        };
        let mut atoms = Vec::with_capacity(state.atoms.len());
        let mut valences = Vec::with_capacity(state.atoms.len());
        for (i, atom) in state.atoms.iter().enumerate() {
            if atom.id != AtomId(i + 1) {
                return Err(Error::Limit(
                    "source atom IDs must be contiguous in source order",
                ));
            }
            let (declared_valence, bracket_hydrogens) = match atom.origin {
                AtomOrigin::Sdf {
                    declared_valence, ..
                } => (declared_valence, None),
                AtomOrigin::Smiles {
                    bracket_hydrogens, ..
                } => (0, bracket_hydrogens),
                _ => return Err(Error::Limit("expected complete ligand source declarations")),
            };
            let formal_charge = *atom
                .formal_charge
                .known()
                .ok_or(Error::Atom(atom.id, "unknown formal charge"))?;
            let symbol = atom
                .element
                .known()
                .ok_or(Error::Atom(atom.id, "unknown element"))?;
            if atom.radical.known() != Some(&gateway::Radical::Absent) {
                return Err(Error::Atom(
                    atom.id,
                    "unsupported or undeclared radical state",
                ));
            }
            let valence = gateway::atom_valence(atom.id, symbol, formal_charge)
                .map_err(|reason| rejected(atom.source_line, reason))?;
            // Distance-geometry embedding (the only caller without a source
            // ring table) has no phosphorus bounds; fail closed there.
            if ring.is_none() && valence.element == Element::P {
                return Err(rejected(
                    atom.source_line,
                    gateway::NativeLigandRejection::UnsupportedElement {
                        atom: atom.id,
                        symbol: symbol.to_owned(),
                    },
                ));
            }
            atoms.push(TopologyAtom {
                id: atom.id,
                element: valence.element,
                formal_charge,
                isotope: *atom
                    .isotope
                    .known()
                    .ok_or(Error::Atom(atom.id, "unknown isotope state"))?,
                bracket_hydrogens,
                declared_valence,
            });
            valences.push(valence);
        }
        let n = atoms.len();
        let mut bonds = Vec::with_capacity(state.bonds.len());
        let mut adj = vec![Vec::new(); n];
        let mut orders = Vec::with_capacity(state.bonds.len());
        for (e, bond) in state.bonds.iter().enumerate() {
            let (a, b) = (bond.first.0, bond.second.0);
            if a == 0 || b == 0 || a > n || b > n || a == b {
                return Err(Error::Limit("invalid ligand source bond endpoints"));
            }
            let (a, b) = (a - 1, b - 1);
            if adj[a].iter().any(|&(j, _)| j == b) {
                return Err(Error::Limit("duplicate ligand source bond"));
            }
            let order = *bond.order.known().ok_or(Error::Bond(
                bond.first,
                bond.second,
                "unknown bond order",
            ))?;
            orders.push(order);
            bonds.push(Bond {
                atom_a: a,
                atom_b: b,
                order: match order {
                    DeclaredBondOrder::Single => BondOrder::Single,
                    DeclaredBondOrder::Double => BondOrder::Double,
                    DeclaredBondOrder::Triple => BondOrder::Triple,
                    DeclaredBondOrder::Aromatic => BondOrder::Aromatic,
                },
                aromatic: false,
                rotatable: false,
            });
            adj[a].push((b, e));
            adj[b].push((a, e));
        }
        for row in &mut adj {
            row.sort_unstable();
        }
        let classified;
        let ring = match ring {
            Some(ring) => ring,
            None => {
                classified = gateway::classify(&adj, bonds.len());
                if classified.components != 1 {
                    return Err(Error::Limit("expected one connected ligand component"));
                }
                &classified.bond_in_ring
            }
        };
        let mut g = Self {
            atoms,
            bonds,
            adj,
            missing_hydrogens: vec![0; n],
            hybrid: vec![Hybrid::Tetrahedral; n],
            delocalized_nitrogen: vec![false; n],
            aromatic_donor: vec![false; n],
        };
        let perception = g.perceive(ring, &orders)?;
        for (i, (source, valence)) in state.atoms.iter().zip(valences).enumerate() {
            let aromatic = g.adj[i].iter().any(|&(_, e)| perception[e].aromatic);
            let used: usize = g.adj[i]
                .iter()
                .map(|&(_, e)| match g.bonds[e].order {
                    BondOrder::Single | BondOrder::Aromatic => 1,
                    BondOrder::Double => 2,
                    BondOrder::Triple => 3,
                })
                .sum::<usize>()
                + usize::from(aromatic && !g.aromatic_donor[i]);
            let atom = &g.atoms[i];
            let valence = if g.is_sulfonyl(i) {
                valence.hexavalent()
            } else if atom.element == Element::P
                && g.adj[i]
                    .iter()
                    .any(|&(_, e)| g.bonds[e].order == BondOrder::Double)
            {
                valence.pentavalent()
            } else {
                valence
            };
            let deficit = valence
                .hydrogen_deficit(
                    atom.id,
                    atom.declared_valence,
                    used,
                    addition == HydrogenAddition::CompleteValence,
                )
                .map_err(|reason| rejected(source.source_line, reason))?;
            if atom.bracket_hydrogens.is_some_and(|h| h != deficit) {
                return Err(Error::Atom(
                    atom.id,
                    "bracket hydrogen count conflicts with closed-shell valence",
                ));
            }
            if matches!(source.origin, AtomOrigin::Smiles { aromatic: true, .. }) && !aromatic {
                return Err(Error::Atom(
                    atom.id,
                    "aromatic atom outside a supported aromatic circuit",
                ));
            }
            g.missing_hydrogens[i] = deficit;
        }
        Ok((g, perception))
    }

    pub(crate) fn with_positions(&self, positions: &[Vec3]) -> Result<Graph, Error> {
        if positions.len() != self.atoms.len() {
            return Err(Error::Limit("coordinates and source atom counts differ"));
        }
        let mut atoms = Vec::with_capacity(self.atoms.len());
        for (atom, &position) in self.atoms.iter().zip(positions) {
            if !position.is_finite() || position.norm_sq() > 1.0e12 {
                return Err(Error::Atom(
                    atom.id,
                    "coordinates outside the native finite-coordinate domain",
                ));
            }
            atoms.push(NativeAtom {
                id: NativeAtomId::Source(atom.id),
                element: atom.element,
                position_angstrom: position,
                formal_charge: atom.formal_charge,
                isotope: atom.isotope,
                partial_charge_e: f64::NAN,
                rigid_fragment: 0,
            });
        }
        for bond in &self.bonds {
            let distance = (positions[bond.atom_a] - positions[bond.atom_b]).norm();
            if !(0.5..=3.0).contains(&distance) {
                return Err(self.bond_error(bond, "bond distance outside the native 3D domain"));
            }
        }
        Ok(Graph {
            atoms,
            bonds: self.bonds.clone(),
            adj: self.adj.clone(),
            missing_hydrogens: self.missing_hydrogens.clone(),
            hybrid: self.hybrid.clone(),
            delocalized_nitrogen: self.delocalized_nitrogen.clone(),
            aromatic_donor: self.aromatic_donor.clone(),
        })
    }

    fn perceive(
        &mut self,
        ring: &[bool],
        orders: &[DeclaredBondOrder],
    ) -> Result<Vec<SourceBondPerception>, Error> {
        if self.atoms.iter().all(|atom| atom.element != Element::C) {
            return Err(Error::Atom(
                self.atoms[0].id,
                "native ligand must contain carbon",
            ));
        }
        for (i, atom) in self.atoms.iter().enumerate() {
            if self.adj[i].len() > 4 {
                return Err(Error::Atom(atom.id, "unsupported coordination number"));
            }
        }
        let aromatic = self.aromaticity(ring)?;
        // Source declarations stay in the SDF record and ChemicalState. Use
        // the perceived order for every downstream decision on the working graph.
        for (bond, &is_aromatic) in self.bonds.iter_mut().zip(&aromatic) {
            if is_aromatic {
                bond.order = BondOrder::Aromatic;
                bond.aromatic = true;
            }
        }
        let aromatic_atoms: Vec<_> = self
            .adj
            .iter()
            .map(|edges| edges.iter().any(|&(_, e)| aromatic[e]))
            .collect();
        let mut perception = Vec::with_capacity(self.bonds.len());
        // Sulfonyl sulfur is sp3 with no lone pair: its S=O bonds do not conjugate.
        let sulfonyl: Vec<_> = (0..self.atoms.len()).map(|i| self.is_sulfonyl(i)).collect();
        let pi: Vec<_> = self
            .adj
            .iter()
            .enumerate()
            .map(|(i, edges)| {
                // Phosphorus is sp3 even with P=O/P=S: no conjugation.
                !sulfonyl[i]
                    && self.atoms[i].element != Element::P
                    && edges
                        .iter()
                        .any(|&(_, e)| self.bonds[e].order != BondOrder::Single)
            })
            .collect();
        let heavy_degree: Vec<_> = self
            .adj
            .iter()
            .map(|edges| {
                edges
                    .iter()
                    .filter(|&&(neighbor, _)| self.atoms[neighbor].element != Element::H)
                    .count()
            })
            .collect();
        for (edge, bond) in self.bonds.iter().enumerate() {
            let (a, b) = (bond.atom_a, bond.atom_b);
            let amide = bond.order == BondOrder::Single
                && [(a, b), (b, a)].into_iter().any(|(n, c)| {
                    self.atoms[n].element == Element::N
                        && self.atoms[c].element == Element::C
                        && self.adj[c].iter().any(|&(x, e)| {
                            self.bonds[e].order == BondOrder::Double
                                && matches!(
                                    self.atoms[x].element,
                                    Element::O | Element::S | Element::N
                                )
                        })
                });
            let lone_pair = |i: usize| {
                !sulfonyl[i]
                    && self.atoms[i].formal_charge <= 0
                    && matches!(self.atoms[i].element, Element::N | Element::O | Element::S)
            };
            let conjugated_single = bond.order == BondOrder::Single
                && ((pi[a] && (pi[b] || lone_pair(b))) || (pi[b] && lone_pair(a)));
            if !ring[edge] && bond.order == BondOrder::Single && self.hindered_axis(a, b, &aromatic)
            {
                return Err(self.bond_error(bond, "potential axial stereochemistry"));
            }
            perception.push(SourceBondPerception {
                ring: ring[edge],
                aromatic: aromatic[edge],
                amide,
                conjugated_single,
            });
        }
        let incident_orders = |i: usize| self.adj[i].iter().map(|&(_, e)| orders[e]);
        for (bond, perceived) in self.bonds.iter_mut().zip(&perception) {
            let (a, b) = (bond.atom_a, bond.atom_b);
            bond.rotatable = bond.order == BondOrder::Single
                && !perceived.ring
                && !perceived.amide
                && !perceived.conjugated_single
                && heavy_degree[a] > 1
                && heavy_degree[b] > 1
                && !touches_triple_bond(incident_orders(a).chain(incident_orders(b)));
        }
        for (i, &aromatic) in aromatic_atoms.iter().enumerate() {
            // A neutral amine lone pair can conjugate across an amide bond
            // or directly into an aromatic system (e.g. 2-aminopyridine).
            self.delocalized_nitrogen[i] = self.atoms[i].element == Element::N
                && self.atoms[i].formal_charge == 0
                && !pi[i]
                && self.adj[i]
                    .iter()
                    .any(|&(j, e)| perception[e].amide || aromatic_atoms[j]);
            let multiple: Vec<_> = self.adj[i]
                .iter()
                .filter_map(|&(_, e)| {
                    let order = self.bonds[e].order;
                    matches!(order, BondOrder::Double | BondOrder::Triple).then_some(order)
                })
                .collect();
            let sulfonyl = sulfonyl[i];
            if !sulfonyl && (multiple.len() > 1 || (aromatic && !multiple.is_empty())) {
                return Err(Error::Atom(
                    self.atoms[i].id,
                    "unsupported cumulated or exocyclic aromatic multiple bond",
                ));
            }
            self.hybrid[i] = match multiple.as_slice() {
                _ if sulfonyl || self.atoms[i].element == Element::P => Hybrid::Tetrahedral,
                [BondOrder::Triple] => Hybrid::Linear,
                [BondOrder::Double] => Hybrid::Planar,
                _ if aromatic || self.delocalized_nitrogen[i] => Hybrid::Planar,
                // A neutral hydroxyl/ether oxygen next to a pi system (phenol,
                // ester, acid) is sp2 in the RDKit Gasteiger assignment.
                [] if self.atoms[i].element == Element::O
                    && self.atoms[i].formal_charge == 0
                    && self.adj[i].iter().any(|&(j, _)| pi[j]) =>
                {
                    Hybrid::Planar
                }
                _ => Hybrid::Tetrahedral,
            };
        }
        Ok(perception)
    }

    fn is_sulfonyl(&self, i: usize) -> bool {
        is_sulfonyl(
            &self.adj,
            &self.bonds,
            |j| (self.atoms[j].element, self.atoms[j].formal_charge),
            i,
        )
    }

    fn bond_error(&self, bond: &Bond, why: &'static str) -> Error {
        Error::Bond(self.atoms[bond.atom_a].id, self.atoms[bond.atom_b].id, why)
    }

    fn hindered_axis(&self, a: usize, b: usize, aromatic: &[bool]) -> bool {
        let ortho_substituted = |i: usize| {
            self.adj[i].iter().any(|&(n, e)| {
                aromatic[e]
                    && self.adj[n]
                        .iter()
                        .filter(|&&(s, _)| self.atoms[s].element != Element::H)
                        .count()
                        > 2
            })
        };
        ortho_substituted(a) && ortho_substituted(b)
    }

    fn aromaticity(&mut self, ring: &[bool]) -> Result<Vec<bool>, Error> {
        let mut electrons = vec![0; self.atoms.len()];
        for (i, edges) in self.adj.iter().enumerate() {
            let n = |order| {
                edges
                    .iter()
                    .filter(|&&(_, e)| self.bonds[e].order == order)
                    .count()
            };
            let doubles = n(BondOrder::Double);
            let aromatic = n(BondOrder::Aromatic) != 0;
            let cyclic_pi = aromatic
                || (doubles == 1
                    && edges
                        .iter()
                        .any(|&(_, e)| ring[e] && self.bonds[e].order == BondOrder::Double));
            if n(BondOrder::Triple) != 0 || (doubles != 0 && !cyclic_pi) {
                continue;
            }
            let atom = &self.atoms[i];
            electrons[i] = match (atom.element, atom.formal_charge) {
                (Element::C, 0) | (Element::N, 1) if cyclic_pi => 1,
                (Element::N, 0) if doubles == 1 => 1,
                (Element::N, 0)
                    if aromatic
                        && edges.len() == 2
                        && atom.declared_valence != 3
                        && atom.bracket_hydrogens != Some(1) =>
                {
                    1
                }
                (Element::N, 0 | -1) | (Element::O | Element::S, 0) if doubles == 0 => 2,
                _ => 0,
            };
        }
        let mut aromatic = vec![false; self.bonds.len()];
        let mut path = Vec::with_capacity(7);
        for start in 0..self.atoms.len() {
            if electrons[start] == 0 {
                continue;
            }
            let mut cycles = RingCircuits {
                graph: self,
                ring,
                electrons: &electrons,
                aromatic: &mut aromatic,
            };
            path.push((start, usize::MAX));
            cycles.visit(start, &mut path, electrons[start]);
            path.clear();
        }
        let mut needed = vec![false; self.atoms.len()];
        for (i, edges) in self.adj.iter().enumerate() {
            let aromatic_edges = edges.iter().filter(|&&(_, e)| aromatic[e]);
            let mut degree = 0;
            let mut double_count = 0;
            for &(_, e) in aromatic_edges {
                degree += 1;
                double_count += usize::from(self.bonds[e].order == BondOrder::Double);
            }
            if degree == 0 {
                continue;
            }
            self.aromatic_donor[i] = electrons[i] == 2;
            needed[i] = electrons[i] == 1 && double_count == 0;
            if double_count > 1 || (double_count > 0 && self.aromatic_donor[i]) {
                return Err(Error::Atom(
                    self.atoms[i].id,
                    "inconsistent aromatic valence",
                ));
            }
        }
        for (i, bond) in self.bonds.iter().enumerate() {
            if bond.order == BondOrder::Aromatic && !aromatic[i] {
                return Err(self.bond_error(bond, "unsupported or inconsistent aromatic circuit"));
            }
        }
        // Preserve Kekulé bonds. Only type-4 edges may supply the remaining
        // double bonds; matching proves existence without assigning resonance truth.
        if !self.match_aromatic(&mut needed, &aromatic, &mut 20_000) {
            return Err(Error::Limit(
                "no supported Kekulé assignment within native aromaticity bounds",
            ));
        }
        Ok(aromatic)
    }

    fn match_aromatic(&self, needed: &mut [bool], aromatic: &[bool], budget: &mut usize) -> bool {
        let Some(i) = needed.iter().position(|&needed| needed) else {
            return true;
        };
        if *budget == 0 {
            return false;
        }
        *budget -= 1;
        needed[i] = false;
        for &(j, edge) in &self.adj[i] {
            if needed[j] && aromatic[edge] && self.bonds[edge].order == BondOrder::Aromatic {
                needed[j] = false;
                if self.match_aromatic(needed, aromatic, budget) {
                    return true;
                }
                needed[j] = true;
            }
        }
        needed[i] = true;
        false
    }
}

impl Graph {
    pub(super) fn into_prepared(
        mut self,
        profile: NativeProfile,
        charge_model: super::PartialChargeModel,
    ) -> Result<PreparedLigandSystem, Error> {
        let neighbors: Vec<Vec<usize>> = self
            .adj
            .iter()
            .map(|edges| edges.iter().map(|&(next, _)| next).collect())
            .collect();
        let rotatable: BTreeMap<_, _> = self
            .bonds
            .iter()
            .map(|b| (ordered(b.atom_a, b.atom_b), b.rotatable))
            .collect();
        let fragments = rigid_fragments(&neighbors, &rotatable);
        let mut roots = vec![Vec::new(); fragments.iter().max().copied().unwrap_or(0) + 1];
        for (i, &fragment) in fragments.iter().enumerate() {
            self.atoms[i].rigid_fragment = fragment;
            roots[fragment].push(i);
        }
        let root = roots
            .iter()
            .min_by_key(|atoms| {
                (
                    std::cmp::Reverse(
                        atoms
                            .iter()
                            .filter(|&&i| self.atoms[i].element != Element::H)
                            .count(),
                    ),
                    atoms.iter().map(|&i| self.atoms[i].id).min(),
                )
            })
            .expect("graph has heavy atoms")
            .clone();
        let mut pending = VecDeque::from([fragments[root[0]]]);
        let mut seen = vec![false; roots.len()];
        seen[fragments[root[0]]] = true;
        let mut joints = Vec::new();
        while let Some(fragment) = pending.pop_front() {
            let mut branches = Vec::new();
            for &i in &roots[fragment] {
                for &(j, edge) in &self.adj[i] {
                    if self.bonds[edge].rotatable && !seen[fragments[j]] {
                        branches.push((self.atoms[i].id, self.atoms[j].id, i, j, edge));
                    }
                }
            }
            branches.sort_unstable();
            for (_, _, i, j, edge) in branches {
                seen[fragments[j]] = true;
                pending.push_back(fragments[j]);
                let mut moving_atoms = reachable(&self.adj, j, |e| e != edge);
                moving_atoms.sort_unstable();
                joints.push(TorsionJoint {
                    parent_atom: i,
                    child_atom: j,
                    moving_atoms,
                });
            }
        }
        let mut count = 0;
        let mut centroid = Vec3::ZERO;
        for &i in &root {
            if self.atoms[i].element != Element::H {
                centroid = centroid + self.atoms[i].position_angstrom;
                count += 1;
            }
        }
        let active = joints.len();
        let torsions = TorsionCounts {
            active,
            torsdof: active,
            vina_effective: effective_torsions(
                |i| self.atoms[i].element != Element::H,
                &neighbors,
                &rotatable,
            ),
        };
        let kinematics = MolecularKinematics::new(
            self.atoms.iter().map(|a| a.position_angstrom).collect(),
            centroid * (1.0 / f64::from(count)),
            joints,
        )
        .map_err(Error::Evaluation)?;
        let bonded_exclusions = bonded_exclusions(&neighbors, None)
            .expect("unbounded exclusion construction has no count limit");
        let typing = scoring::type_graph(&self, profile, charge_model)?;
        Ok(PreparedLigandSystem {
            atoms: self.atoms,
            bonds: self.bonds,
            kinematics,
            root_atoms: root,
            torsions,
            bonded_exclusions,
            charge_model,
            typing,
        })
    }
}

struct RingCircuits<'g> {
    graph: &'g Graph<TopologyAtom>,
    ring: &'g [bool],
    electrons: &'g [u8],
    aromatic: &'g mut [bool],
}

impl RingCircuits<'_> {
    fn visit(&mut self, start: usize, path: &mut Vec<(usize, usize)>, count: u8) {
        let current = path.last().expect("nonempty cycle path").0;
        for &(next, edge) in &self.graph.adj[current] {
            if !self.ring[edge] || self.electrons[next] == 0 {
                continue;
            }
            if next == start {
                if (5..=7).contains(&path.len()) && count == 6 {
                    self.aromatic[edge] = true;
                    for &(_, e) in &path[1..] {
                        self.aromatic[e] = true;
                    }
                }
            } else if next > start && path.len() < 7 && !path.iter().any(|&(i, _)| i == next) {
                path.push((next, edge));
                self.visit(start, path, count + self.electrons[next]);
                path.pop();
            }
        }
    }
}

pub(super) fn source_id(atom: &NativeAtom) -> AtomId {
    match atom.id {
        NativeAtomId::Source(id) => id,
        NativeAtomId::GeneratedHydrogen { parent, .. } => parent,
    }
}

pub(super) fn adjacency(atoms: &[NativeAtom], bonds: &[Bond]) -> Vec<Vec<(usize, usize)>> {
    let mut adj = vec![Vec::new(); atoms.len()];
    for (e, bond) in bonds.iter().enumerate() {
        adj[bond.atom_a].push((bond.atom_b, e));
        adj[bond.atom_b].push((bond.atom_a, e));
    }
    for neighbors in &mut adj {
        neighbors.sort_unstable_by_key(|&(next, _)| atoms[next].id);
    }
    adj
}

fn reachable(
    adj: &[Vec<(usize, usize)>],
    start: usize,
    allow: impl Fn(usize) -> bool,
) -> Vec<usize> {
    let mut seen = vec![false; adj.len()];
    let mut atoms = vec![start];
    seen[start] = true;
    let mut cursor = 0;
    while cursor < atoms.len() {
        for &(next, edge) in &adj[atoms[cursor]] {
            if !seen[next] && allow(edge) {
                seen[next] = true;
                atoms.push(next);
            }
        }
        cursor += 1;
    }
    atoms
}
