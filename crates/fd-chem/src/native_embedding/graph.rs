use super::{Error, MAX_DG_ATOMS};
use crate::gateway::DeclaredBondOrder as Order;
use crate::stereo::{ChiralParity, DoubleBondStereo, StereoMetadata, TetrahedralCenter};
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Origin {
    Source(usize),
    AddedHydrogen { parent: usize },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Atom {
    pub element: &'static str,
    pub isotope: Option<u16>,
    pub formal_charge: i8,
    pub aromatic: bool,
    pub origin: Origin,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Edge {
    pub a: usize,
    pub b: usize,
    pub order: Order,
}

#[derive(Clone, Debug)]
pub struct Graph {
    pub(super) atoms: Vec<Atom>,
    pub(super) bonds: Vec<Edge>,
    pub(super) adj: Vec<Vec<(usize, Order)>>,
    pub(super) stereo: StereoMetadata,
}

impl Graph {
    pub fn atoms(&self) -> &[Atom] {
        &self.atoms
    }
    pub fn bonds(&self) -> &[Edge] {
        &self.bonds
    }
    pub fn stereo(&self) -> &StereoMetadata {
        &self.stereo
    }

    pub(super) fn new() -> Self {
        Self {
            atoms: vec![],
            bonds: vec![],
            adj: vec![],
            stereo: StereoMetadata::default(),
        }
    }
    pub(super) fn add_atom(&mut self, atom: Atom) -> Result<usize, Error> {
        if self.atoms.len() == MAX_DG_ATOMS {
            return Err(Error::AtomLimit);
        }
        self.atoms.push(atom);
        self.adj.push(vec![]);
        Ok(self.atoms.len() - 1)
    }
    pub(super) fn connect(&mut self, a: usize, b: usize, order: Order) -> Result<(), Error> {
        if a == b || self.adj[a].iter().any(|e| e.0 == b) {
            return Err(Error::Input("self bond or duplicate bond"));
        }
        if self.adj[a].len() >= 4 || self.adj[b].len() >= 4 {
            return Err(Error::Input("unsupported coordination above four"));
        }
        self.adj[a].push((b, order));
        self.adj[b].push((a, order));
        self.bonds.push(Edge { a, b, order });
        Ok(())
    }

    // Distances with one excluded atom or bond also distinguish short ring
    // paths from angles and substituents on opposite sides of a ring.
    pub(super) fn hops(
        &self,
        start: usize,
        skip_atom: Option<usize>,
        skip_edge: Option<(usize, usize)>,
        aromatic_only: bool,
    ) -> Vec<usize> {
        let mut distances = vec![usize::MAX; self.atoms.len()];
        distances[start] = 0;
        let mut queue = std::collections::VecDeque::from([start]);
        while let Some(i) = queue.pop_front() {
            for &(j, order) in &self.adj[i] {
                if distances[j] == usize::MAX
                    && Some(j) != skip_atom
                    && skip_edge != Some((i, j))
                    && skip_edge != Some((j, i))
                    && (!aromatic_only || order == Order::Aromatic)
                {
                    distances[j] = distances[i] + 1;
                    queue.push_back(j);
                }
            }
        }
        distances
    }

    // Reference substituents along a shortest cycle and its size. They lie
    // cis across aromatic bonds and across endocyclic small-ring alkenes.
    pub(super) fn ring_refs(
        &self,
        a: usize,
        b: usize,
        aromatic_only: bool,
    ) -> Option<(usize, usize, usize)> {
        let distance = self.hops(a, None, Some((a, b)), aromatic_only);
        if distance[b] == usize::MAX {
            return None;
        }
        let previous = |i: usize| {
            self.adj[i].iter().find_map(|&(j, order)| {
                ((!aromatic_only || order == Order::Aromatic)
                    && (i, j) != (b, a)
                    && distance[j] == distance[i] - 1)
                    .then_some(j)
            })
        };
        let right = previous(b)?;
        let mut left = right;
        while distance[left] > 1 {
            left = previous(left)?;
        }
        Some((left, right, distance[b] + 1))
    }

    pub(super) fn expand(&mut self, h_counts: &[Option<usize>]) -> Result<(), Error> {
        if self.atoms.is_empty() || self.hops(0, None, None, false).contains(&usize::MAX) {
            return Err(Error::Input("expected one connected component"));
        }
        for &Edge { a, b, order } in &self.bonds {
            if order == Order::Aromatic
                && (!self.atoms[a].aromatic
                    || !self.atoms[b].aromatic
                    || self.hops(a, None, Some((a, b)), true)[b] == usize::MAX)
            {
                return Err(Error::Input(
                    "aromatic bond outside declared aromatic cycle",
                ));
            }
        }
        let mut needs_pi = Vec::new();
        for (i, &declared) in h_counts.iter().enumerate() {
            let a = &self.atoms[i];
            let bonds = &self.adj[i];
            let degree = bonds.len();
            let used: usize = bonds.iter().map(|e| order_value(e.1)).sum();
            let (count, pi) = if a.aromatic {
                let ring_degree = bonds.iter().filter(|e| e.1 == Order::Aromatic).count();
                if !(2..=3).contains(&ring_degree) || used != degree {
                    return Err(Error::Input("unsupported aromatic coordination"));
                }
                let (target, pi) = match (a.element, a.formal_charge) {
                    ("C", 0) => (3, true),
                    ("N", 0) if declared == Some(1) || degree == 3 => (3, false),
                    ("N", 0) => (2, true),
                    ("N", 1) => (3, true),
                    ("N", -1) | ("O" | "S", 0) => (2, false),
                    _ => return Err(Error::Input("unsupported aromatic atom state")),
                };
                (target as isize - degree as isize, pi)
            } else {
                let target = match (a.element, a.formal_charge) {
                    ("H" | "F" | "Cl" | "Br" | "I", 0) | ("O", -1) => 1,
                    ("O" | "S", 0) | ("N", -1) => 2,
                    ("B" | "N" | "P", 0) | ("C", -1 | 1) | ("O", 1) => 3,
                    ("C", 0) | ("N", 1) | ("B", -1) => 4,
                    ("F" | "Cl" | "Br" | "I", -1) => 0,
                    _ => return Err(Error::Input("unsupported charge or valence")),
                };
                (target as isize - used as isize, false)
            };
            if count < 0
                || declared.is_some_and(|h| h != count as usize)
                || (a.element == "H" && count != 0)
            {
                return Err(Error::Input(
                    "inconsistent valence, radical or hydrogen count",
                ));
            }
            needs_pi.push(pi);
            for _ in 0..count {
                let h = self.add_atom(Atom {
                    element: "H",
                    formal_charge: 0,
                    isotope: None,
                    aromatic: false,
                    origin: Origin::AddedHydrogen { parent: i },
                })?;
                self.connect(i, h, Order::Single)?;
            }
        }
        if !match_aromatic(self, &mut needs_pi, &mut 20000) {
            return Err(Error::Input(
                "no validated aromatic valence assignment within budget",
            ));
        }
        self.stereo.atom_count = self.atoms.len();
        Ok(())
    }

    // Refine atom environments until the partition stabilizes. Equal labels
    // cannot establish that two substituents are distinguishable.
    pub(super) fn classes(&self) -> Vec<usize> {
        fn label<K: Ord>(keys: impl Iterator<Item = K>) -> Vec<usize> {
            let mut map = BTreeMap::new();
            keys.map(|key| {
                let id = map.len();
                *map.entry(key).or_insert(id)
            })
            .collect()
        }
        let mut ids = label(
            self.atoms
                .iter()
                .map(|a| (a.element, a.formal_charge, a.isotope, a.aromatic)),
        );
        loop {
            let next = label(self.adj.iter().enumerate().map(|(i, neighbors)| {
                let mut env: Vec<_> = neighbors.iter().map(|&(j, o)| (ids[j], o as u8)).collect();
                env.sort_unstable();
                (ids[i], env)
            }));
            if next == ids {
                return ids;
            }
            ids = next;
        }
    }
    fn check_tetrahedral_sites(&self, classes: &[usize]) -> Result<(), Error> {
        let mut ring_edges = vec![vec![]; self.atoms.len()];
        for &Edge { a, b, .. } in &self.bonds {
            if self.adj[a].len() > 1
                && self.adj[b].len() > 1
                && self.hops(a, None, Some((a, b)), false)[b] != usize::MAX
            {
                ring_edges[a].push(b);
                ring_edges[b].push(a);
            }
        }
        let mut sites = vec![false; self.atoms.len()];
        let mut specified = vec![false; self.atoms.len()];
        for c in &self.stereo.tetrahedral_centers {
            specified[c.center_atom] = true;
        }
        for (i, edges) in self.adj.iter().enumerate() {
            let distinct = edges
                .iter()
                .enumerate()
                .all(|(k, (j, _))| edges[..k].iter().all(|(l, _)| classes[*l] != classes[*j]));
            if (edges.len() == 4 && distinct) != specified[i]
                || (edges.len() == 3 && distinct && self.atoms[i].element == "P")
            {
                return Err(Error::Input(
                    "unspecified or indistinguishable tetrahedral stereo",
                ));
            }
            if edges.len() == 4 && ring_edges[i].len() >= 2 {
                let outside: Vec<_> = edges
                    .iter()
                    .filter(|e| !ring_edges[i].contains(&e.0))
                    .map(|e| classes[e.0])
                    .collect();
                sites[i] = outside.len() < 2 || outside[0] != outside[1];
            }
        }
        // Two substituted saturated sites can specify relative cis/trans
        // stereo even when the two paths around a ring have identical labels.
        let mut seen = vec![false; sites.len()];
        for i in 0..sites.len() {
            if !sites[i] || seen[i] {
                continue;
            }
            let mut stack = vec![i];
            seen[i] = true;
            let (mut count, mut missing) = (0, false);
            while let Some(j) = stack.pop() {
                if sites[j] {
                    count += 1;
                    missing |= !specified[j];
                }
                for &k in &ring_edges[j] {
                    if !seen[k] {
                        seen[k] = true;
                        stack.push(k);
                    }
                }
            }
            if count > 1 && missing {
                return Err(Error::Input("unresolved relative ring stereochemistry"));
            }
        }
        Ok(())
    }

    pub(super) fn finish(&mut self) -> Result<(), Error> {
        let classes = self.classes();
        self.check_tetrahedral_sites(&classes)?;
        for Edge { a, b, order } in self.bonds.clone() {
            if order != Order::Double {
                continue;
            }
            if [a, b].iter().any(|&i| {
                self.adj[i].iter().filter(|e| e.1 == Order::Double).count() > 1
                    && self.atoms[i].element == "C"
            }) && self.adj[a].len() > 1
                && self.adj[b].len() > 1
            {
                return Err(Error::Input(
                    "cumulated double bonds outside stereo profile",
                ));
            }
            if self.adj[a].len() > 1
                && self.adj[b].len() > 1
                && (self.atoms[a].element != "C" || self.atoms[b].element != "C")
            {
                return Err(Error::Input(
                    "internal heteroatom double-bond stereo unsupported",
                ));
            }
            let possible = self.alkene_substituents(a, b, &classes).is_some();
            let declared = self
                .stereo
                .double_bonds
                .iter()
                .find(|d| d.atom_a == a && d.atom_b == b);
            if !possible {
                if declared.is_some() {
                    return Err(Error::Input("indistinguishable alkene stereo"));
                }
                continue;
            }
            if let Some((left, right, _)) = self.ring_refs(a, b, false).filter(|r| r.2 <= 7) {
                if let Some(s) = declared {
                    if (s.stereo == crate::stereo::BondStereo::Trans)
                        ^ (s.ref_a != Some(left))
                        ^ (s.ref_b != Some(right))
                    {
                        return Err(Error::Input("trans small-ring double bond unsupported"));
                    }
                } else {
                    self.alkene(a, b, left, right, false);
                }
            } else if declared.is_none() {
                return Err(Error::Input("unspecified alkene stereo"));
            }
        }
        self.stereo
            .validate()
            .map_err(|_| Error::Input("inconsistent stereo references"))
    }
    pub(super) fn alkene_substituents(
        &self,
        a: usize,
        b: usize,
        classes: &[usize],
    ) -> Option<[usize; 2]> {
        let side = |i: usize, other: usize| {
            let mut edges = self.adj[i].iter().filter(|e| e.0 != other);
            let first = edges.next()?.0;
            let second = edges.next()?.0;
            (edges.next().is_none() && classes[first] != classes[second]).then_some(first)
        };
        Some([side(a, b)?, side(b, a)?])
    }
    pub(super) fn tetra(
        &mut self,
        i: usize,
        neighbors: Vec<usize>,
        parity: ChiralParity,
    ) -> Result<(), Error> {
        if neighbors.len() != 4
            || !matches!(
                (self.atoms[i].element, self.atoms[i].formal_charge),
                ("C", 0) | ("N", 1)
            )
        {
            return Err(Error::Input("unsupported tetrahedral center"));
        }
        self.stereo.tetrahedral_centers.push(TetrahedralCenter {
            center_atom: i,
            neighbors,
            parity,
            implicit_hydrogen: false,
        });
        Ok(())
    }
    pub(super) fn alkene(&mut self, a: usize, b: usize, left: usize, right: usize, trans: bool) {
        use crate::stereo::BondStereo;
        self.stereo.double_bonds.push(DoubleBondStereo {
            atom_a: a,
            atom_b: b,
            ref_a: Some(left),
            ref_b: Some(right),
            stereo: if trans {
                BondStereo::Trans
            } else {
                BondStereo::Cis
            },
        });
    }
}

pub(super) fn order_value(order: Order) -> usize {
    match order {
        Order::Single | Order::Aromatic => 1,
        Order::Double => 2,
        Order::Triple => 3,
    }
}

fn match_aromatic(graph: &Graph, pending: &mut [bool], budget: &mut usize) -> bool {
    let Some(i) = pending.iter().position(|&v| v) else {
        return true;
    };
    if *budget == 0 {
        return false;
    }
    *budget -= 1;
    pending[i] = false;
    for &(j, order) in &graph.adj[i] {
        if order == Order::Aromatic && pending[j] {
            pending[j] = false;
            if match_aromatic(graph, pending, budget) {
                return true;
            }
            pending[j] = true;
        }
    }
    pending[i] = true;
    false
}

pub(super) fn symbol(s: &str) -> Result<&'static str, Error> {
    ["H", "B", "C", "N", "O", "P", "S", "F", "Cl", "Br", "I"]
        .into_iter()
        .find(|&e| e == s)
        .ok_or(Error::Input("unsupported element"))
}
