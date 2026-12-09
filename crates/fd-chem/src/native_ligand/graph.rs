use super::{
    scoring, NativeAtom, NativeAtomId, NativeLigandError as Error, NativeProfile,
    PreparedLigandSystem, SourceBondPerception, TorsionCounts,
};
use crate::gateway::{AtomId, AtomOrigin, ChemicalState, Declared, DeclaredBondOrder, Radical};
use crate::{Bond, BondOrder, Element};
use fd_core::{MolecularKinematics, TorsionJoint, Vec3};
use std::collections::{BTreeMap, VecDeque};

pub(super) struct Graph {
    pub atoms: Vec<NativeAtom>,
    pub bonds: Vec<Bond>,
    pub adj: Vec<Vec<(usize, usize)>>,
    pub missing_hydrogens: Vec<u8>,
    pub hybrid: Vec<Hybrid>,
    pub amide_nitrogen: Vec<bool>,
    pub aromatic_donor: Vec<bool>,
    pub declared_valence: Vec<u8>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Hybrid {
    Linear,
    Planar,
    Tetrahedral,
}

impl Graph {
    pub(super) fn from_state(state: &ChemicalState) -> Result<Self, Error> {
        let mut atoms = Vec::with_capacity(state.atoms.len());
        let mut declared_valence = Vec::with_capacity(state.atoms.len());
        let mut indices = BTreeMap::new();
        for atom in &state.atoms {
            let error = |detail| Error::Atom(atom.id, detail);
            let Declared::Known(symbol) = &atom.element else {
                return Err(error("missing element"));
            };
            let element = match symbol.as_str() {
                "H" => Element::H,
                "C" => Element::C,
                "N" => Element::N,
                "O" => Element::O,
                "S" => Element::S,
                "F" => Element::F,
                "Cl" => Element::Cl,
                "Br" => Element::Br,
                "I" => Element::I,
                _ => return Err(error("unsupported element")),
            };
            if !atom.position.is_finite() || atom.position.norm_sq() > 1.0e12 {
                return Err(error(
                    "coordinates outside the native finite-coordinate domain",
                ));
            }
            if atom.radical != Declared::Known(Radical::Absent) {
                return Err(error("radical or undeclared spin state"));
            }
            let (
                Declared::Known(formal_charge),
                Declared::Known(isotope),
                AtomOrigin::Sdf {
                    declared_valence: valence,
                    ..
                },
            ) = (&atom.formal_charge, &atom.isotope, &atom.origin)
            else {
                return Err(error("missing SDF chemical state"));
            };
            if indices.insert(atom.id, atoms.len()).is_some() {
                return Err(error("duplicate atom identifier"));
            }
            atoms.push(NativeAtom {
                id: NativeAtomId::Source(atom.id),
                element,
                position_angstrom: atom.position,
                formal_charge: *formal_charge,
                isotope: *isotope,
                partial_charge_e: f64::NAN,
                rigid_fragment: 0,
            });
            declared_valence.push(*valence);
        }
        let mut bonds = Vec::with_capacity(state.bonds.len());
        for source in &state.bonds {
            let error = |detail| Error::Bond(source.first, source.second, detail);
            let order = match source.order {
                Declared::Known(DeclaredBondOrder::Single) => BondOrder::Single,
                Declared::Known(DeclaredBondOrder::Double) => BondOrder::Double,
                Declared::Known(DeclaredBondOrder::Triple) => BondOrder::Triple,
                Declared::Known(DeclaredBondOrder::Aromatic) => BondOrder::Aromatic,
                Declared::Unknown => return Err(error("missing bond order")),
            };
            let a = *indices
                .get(&source.first)
                .ok_or_else(|| error("bond endpoint missing from atom table"))?;
            let b = *indices
                .get(&source.second)
                .ok_or_else(|| error("bond endpoint missing from atom table"))?;
            let distance = (atoms[a].position_angstrom - atoms[b].position_angstrom).norm();
            if !(0.5..=3.0).contains(&distance) {
                return Err(error("bond distance outside the native 3D domain"));
            }
            bonds.push(Bond {
                atom_a: a,
                atom_b: b,
                order,
                aromatic: false,
                rotatable: false,
            });
        }
        let adj = adjacency(&atoms, &bonds);
        let n = atoms.len();
        Ok(Self {
            atoms,
            bonds,
            adj,
            declared_valence,
            missing_hydrogens: vec![0; n],
            hybrid: vec![Hybrid::Tetrahedral; n],
            amide_nitrogen: vec![false; n],
            aromatic_donor: vec![false; n],
        })
    }

    pub(super) fn perceive(&mut self) -> Result<Vec<SourceBondPerception>, Error> {
        if self.atoms.iter().all(|atom| atom.element != Element::C) {
            return Err(Error::Atom(
                source_id(&self.atoms[0]),
                "native ligand must contain carbon",
            ));
        }
        for (i, atom) in self.atoms.iter().enumerate() {
            if self.adj[i].len() > 4 {
                return Err(Error::Atom(
                    source_id(atom),
                    "unsupported coordination number",
                ));
            }
        }
        let ring: Vec<_> = self
            .bonds
            .iter()
            .enumerate()
            .map(|(edge, bond)| {
                reachable(&self.adj, bond.atom_a, |e| e != edge).contains(&bond.atom_b)
            })
            .collect();
        let aromatic = self.aromaticity(&ring)?;
        let mut perception = Vec::with_capacity(self.bonds.len());
        let pi: Vec<_> = self
            .adj
            .iter()
            .map(|edges| {
                edges
                    .iter()
                    .any(|&(_, e)| aromatic[e] || self.bonds[e].order != BondOrder::Single)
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
                self.atoms[i].formal_charge <= 0
                    && matches!(self.atoms[i].element, Element::N | Element::O | Element::S)
            };
            let conjugated_single = bond.order == BondOrder::Single
                && !aromatic[edge]
                && ((pi[a] && (pi[b] || lone_pair(b))) || (pi[b] && lone_pair(a)));
            if !ring[edge] && bond.order == BondOrder::Single && self.hindered_axis(a, b, &aromatic)
            {
                return Err(self.bond_error(bond, "potential axial stereochemistry"));
            }
            if amide {
                self.amide_nitrogen[if self.atoms[a].element == Element::N {
                    a
                } else {
                    b
                }] = true;
            }
            perception.push(SourceBondPerception {
                ring: ring[edge],
                aromatic: aromatic[edge],
                amide,
                conjugated_single,
            });
        }
        for (bond, perceived) in self.bonds.iter_mut().zip(&perception) {
            let (a, b) = (bond.atom_a, bond.atom_b);
            bond.aromatic = perceived.aromatic;
            bond.rotatable = bond.order == BondOrder::Single
                && !perceived.ring
                && !perceived.amide
                && !perceived.conjugated_single
                && heavy_degree[a] > 1
                && heavy_degree[b] > 1;
        }
        for i in 0..self.atoms.len() {
            let aromatic = self.adj[i].iter().any(|&(_, e)| self.bonds[e].aromatic);
            let multiple: Vec<_> = self.adj[i]
                .iter()
                .filter_map(|&(_, e)| {
                    let b = self.bonds[e];
                    (!b.aromatic && matches!(b.order, BondOrder::Double | BondOrder::Triple))
                        .then_some(b.order)
                })
                .collect();
            if multiple.len() > 1 || (aromatic && !multiple.is_empty()) {
                return Err(Error::Atom(
                    source_id(&self.atoms[i]),
                    "unsupported cumulated or exocyclic aromatic multiple bond",
                ));
            }
            self.hybrid[i] = match multiple.as_slice() {
                [BondOrder::Triple] => Hybrid::Linear,
                [BondOrder::Double] => Hybrid::Planar,
                _ if aromatic || (self.amide_nitrogen[i] && self.atoms[i].formal_charge <= 0) => {
                    Hybrid::Planar
                }
                _ => Hybrid::Tetrahedral,
            };
            let used: u8 = self.adj[i]
                .iter()
                .map(|&(_, e)| {
                    let b = self.bonds[e];
                    if b.aromatic {
                        1
                    } else {
                        match b.order {
                            BondOrder::Single | BondOrder::Aromatic => 1,
                            BondOrder::Double => 2,
                            BondOrder::Triple => 3,
                        }
                    }
                })
                .sum::<u8>()
                + u8::from(aromatic && !self.aromatic_donor[i]);
            self.missing_hydrogens[i] = self.target_valence(i, used)? - used;
        }
        Ok(perception)
    }

    fn bond_error(&self, bond: &Bond, why: &'static str) -> Error {
        Error::Bond(
            source_id(&self.atoms[bond.atom_a]),
            source_id(&self.atoms[bond.atom_b]),
            why,
        )
    }

    fn target_valence(&self, i: usize, used: u8) -> Result<u8, Error> {
        let atom = &self.atoms[i];
        let error = |reason| Error::Atom(source_id(atom), reason);
        let target = match (atom.element, atom.formal_charge) {
            (Element::H | Element::F | Element::Cl | Element::Br | Element::I, 0)
                if used == 1
                    && self.adj[i].len() == 1
                    && self.bonds[self.adj[i][0].1].order == BondOrder::Single
                    && self.atoms[self.adj[i][0].0].element != Element::H =>
            {
                1
            }
            (Element::C | Element::N, 0) => {
                if atom.element == Element::C {
                    4
                } else {
                    3
                }
            }
            (Element::N, 1) => 4,
            (Element::N, -1) | (Element::O | Element::S, 0) => 2,
            (Element::O, -1) => 1,
            (Element::O, 1) => 3,
            _ => return Err(error("unsupported element, charge or valence combination")),
        };
        if used > target
            || (self.declared_valence[i] != 0 && self.declared_valence[i] != target)
            || self.adj[i].len() + usize::from(target - used) > 4
        {
            return Err(error("inconsistent or unresolved valence"));
        }
        Ok(target)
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
                    if aromatic && edges.len() == 2 && self.declared_valence[i] != 3 =>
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
                    source_id(&self.atoms[i]),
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

    pub(super) fn into_prepared(
        mut self,
        profile: NativeProfile,
    ) -> Result<PreparedLigandSystem, Error> {
        let mut fragments = vec![usize::MAX; self.atoms.len()];
        let mut roots: Vec<(NativeAtomId, Vec<usize>)> = Vec::new();
        for start in 0..self.atoms.len() {
            if fragments[start] != usize::MAX {
                continue;
            }
            let mut fragment = reachable(&self.adj, start, |e| !self.bonds[e].rotatable);
            fragment.sort_unstable();
            for &i in &fragment {
                fragments[i] = roots.len();
                self.atoms[i].rigid_fragment = roots.len();
            }
            let id = fragment.iter().map(|&i| self.atoms[i].id).min().unwrap();
            roots.push((id, fragment));
        }
        let root = roots
            .iter()
            .min_by_key(|(id, atoms)| {
                (
                    std::cmp::Reverse(
                        atoms
                            .iter()
                            .filter(|&&i| self.atoms[i].element != Element::H)
                            .count(),
                    ),
                    *id,
                )
            })
            .expect("graph has heavy atoms")
            .1
            .clone();
        let mut pending = VecDeque::from([fragments[root[0]]]);
        let mut seen = vec![false; roots.len()];
        seen[fragments[root[0]]] = true;
        let mut joints = Vec::new();
        while let Some(fragment) = pending.pop_front() {
            let mut branches = Vec::new();
            for &i in &roots[fragment].1 {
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
        // Each selected heavy-heavy rotor has >1 heavy neighbor at both ends.
        let torsions = TorsionCounts {
            active,
            torsdof: active,
            vina_effective: active as f64,
        };
        let kinematics = MolecularKinematics::new(
            self.atoms.iter().map(|a| a.position_angstrom).collect(),
            centroid * (1.0 / f64::from(count)),
            joints,
        )
        .map_err(Error::Evaluation)?;
        let bonded_exclusions = bonded_exclusions(&self.adj);
        let typing = scoring::type_graph(&self, profile)?;
        Ok(PreparedLigandSystem {
            atoms: self.atoms,
            bonds: self.bonds,
            kinematics,
            root_atoms: root,
            torsions,
            bonded_exclusions,
            typing,
        })
    }
}

struct RingCircuits<'g> {
    graph: &'g Graph,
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

fn bonded_exclusions(adj: &[Vec<(usize, usize)>]) -> BTreeMap<(usize, usize), u8> {
    let mut pairs = BTreeMap::new();
    for start in 0..adj.len() {
        let mut depths = vec![u8::MAX; adj.len()];
        depths[start] = 0;
        let mut pending = VecDeque::from([start]);
        while let Some(i) = pending.pop_front() {
            if depths[i] == 3 {
                continue;
            }
            for &(j, _) in &adj[i] {
                if depths[j] != u8::MAX {
                    continue;
                }
                let depth = depths[i] + 1;
                depths[j] = depth;
                pending.push_back(j);
                if start < j {
                    pairs.insert((start, j), depth);
                }
            }
        }
    }
    pairs
}
