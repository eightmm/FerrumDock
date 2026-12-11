use super::{Error, MAX_DG_ATOMS};
use crate::gateway::{ChemicalState, DeclaredBondOrder as Order, Isotope};
use crate::native_ligand::{HydrogenAddition, NativeGraph, SourceBondPerception, TopologyAtom};
use crate::stereo::{
    induced_permutation_sign, BondStereo, ChiralParity, DoubleBondStereo, StereoMetadata,
    TetrahedralCenter,
};
use crate::BondOrder;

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

/// The ordered declarations supplied to embedding. SMILES has no source positions.
#[derive(Clone, Debug)]
pub enum EmbeddingSource {
    Sdf(ChemicalState),
    Smiles {
        text: String,
        state: ChemicalState<()>,
    },
}

impl EmbeddingSource {
    pub fn state_id(&self) -> &str {
        match self {
            Self::Sdf(state) => &state.state_id,
            Self::Smiles { state, .. } => &state.state_id,
        }
    }
}

/// Explicit-H geometry view derived from the admitted native ligand topology.
#[derive(Clone, Debug)]
pub struct Graph {
    source: EmbeddingSource,
    pub(super) topology: NativeGraph<TopologyAtom>,
    perception: Vec<SourceBondPerception>,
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

    pub fn source(&self) -> &EmbeddingSource {
        &self.source
    }

    /// Coordinate-free identity of the finalized explicit-H chemical graph.
    ///
    /// It covers ordered atoms (element, isotope, formal charge, aromaticity),
    /// undirected bonds with declared orders and the declared stereo. Source
    /// bytes, paths, [`Origin`], the 2D/SMILES declaration, member identities
    /// and coordinates are excluded, so it is distinct from
    /// [`EmbeddingSource::state_id`] and from conformer identities. Atom order
    /// is significant; no isomorphism, tautomer or protomer equivalence is
    /// applied. Tetrahedral neighbor lists are sorted with the parity flipped
    /// for an odd permutation, and double bonds are keyed by sorted endpoints
    /// carrying their own references. E/Z, cis/trans and reference choices are
    /// never converted into one another.
    pub fn chemical_graph_id(&self) -> Result<String, Error> {
        self.stereo
            .validate()
            .map_err(|_| Error::Input("inconsistent stereo references"))?;
        let mut e = fd_core::result_schema::CanonicalEncoder::new("fd-native-chemical-graph-v1");
        e.list(self.atoms.len());
        for a in &self.atoms {
            e.str(a.element)
                .opt_u64(a.isotope.map(u64::from))
                .i32(i32::from(a.formal_charge))
                .bool(a.aromatic);
        }
        let mut bonds: Vec<_> = self
            .bonds
            .iter()
            .map(|b| (b.a.min(b.b), b.a.max(b.b), b.order))
            .collect();
        bonds.sort_by_key(|&(a, b, _)| (a, b));
        e.list(bonds.len());
        for (a, b, order) in bonds {
            e.u64(a as u64).u64(b as u64).str(match order {
                Order::Single => "single",
                Order::Double => "double",
                Order::Triple => "triple",
                Order::Aromatic => "aromatic",
            });
        }
        let mut centers = Vec::with_capacity(self.stereo.tetrahedral_centers.len());
        for c in &self.stereo.tetrahedral_centers {
            let mut sorted = c.neighbors.clone();
            sorted.sort_unstable();
            let sign = induced_permutation_sign(&c.neighbors, &sorted)
                .ok_or(Error::Input("inconsistent stereo references"))?;
            let parity = if sign < 0 {
                c.parity.flipped()
            } else {
                c.parity
            };
            centers.push((c.center_atom, sorted, parity, c.implicit_hydrogen));
        }
        centers.sort();
        e.list(centers.len());
        for (center, neighbors, parity, implicit_hydrogen) in centers {
            e.u64(center as u64)
                .bool(implicit_hydrogen)
                .str(match parity {
                    ChiralParity::Cw => "cw",
                    ChiralParity::Ccw => "ccw",
                    ChiralParity::Unspecified => "unspecified",
                })
                .list(neighbors.len());
            for n in neighbors {
                e.u64(n as u64);
            }
        }
        let mut alkenes: Vec<_> = self
            .stereo
            .double_bonds
            .iter()
            .map(|d| {
                if d.atom_a <= d.atom_b {
                    (d.atom_a, d.atom_b, d.ref_a, d.ref_b, d.stereo)
                } else {
                    (d.atom_b, d.atom_a, d.ref_b, d.ref_a, d.stereo)
                }
            })
            .collect();
        alkenes.sort();
        e.list(alkenes.len());
        for (a, b, ref_a, ref_b, stereo) in alkenes {
            e.u64(a as u64)
                .u64(b as u64)
                .opt_u64(ref_a.map(|i| i as u64))
                .opt_u64(ref_b.map(|i| i as u64))
                .str(match stereo {
                    BondStereo::E => "e",
                    BondStereo::Z => "z",
                    BondStereo::Cis => "cis",
                    BondStereo::Trans => "trans",
                    BondStereo::None => "none",
                    BondStereo::Unspecified => "unspecified",
                });
        }
        e.finish_sha256()
            .map_err(|_| Error::Input("chemical graph identity encoding failed"))
    }
    pub fn perception(&self) -> &[SourceBondPerception] {
        &self.perception
    }

    pub(super) fn from_source(source: EmbeddingSource) -> Result<Self, Error> {
        let (topology, perception) = match &source {
            EmbeddingSource::Sdf(state) => {
                NativeGraph::from_state(state, HydrogenAddition::CompleteValence, None)
            }
            EmbeddingSource::Smiles { state, .. } => {
                NativeGraph::from_state(state, HydrogenAddition::CompleteValence, None)
            }
        }
        .map_err(Error::chemistry)?;
        let count = topology.atoms.len()
            + topology
                .missing_hydrogens
                .iter()
                .map(|&n| usize::from(n))
                .sum::<usize>();
        if count > MAX_DG_ATOMS {
            return Err(Error::AtomLimit);
        }
        let mut atoms = Vec::with_capacity(count);
        for (i, atom) in topology.atoms.iter().enumerate() {
            atoms.push(Atom {
                element: atom.element.symbol(),
                isotope: match atom.isotope {
                    Isotope::Default => None,
                    Isotope::MassNumber(m) => Some(m),
                    Isotope::MassDifference(_) => {
                        return Err(Error::Input("relative isotope mass unsupported"))
                    }
                },
                formal_charge: atom.formal_charge,
                aromatic: topology.adj[i].iter().any(|&(_, e)| perception[e].aromatic),
                origin: Origin::Source(i),
            });
        }
        let mut bonds: Vec<_> = topology
            .bonds
            .iter()
            .map(|b| Edge {
                a: b.atom_a,
                b: b.atom_b,
                order: match b.order {
                    BondOrder::Single => Order::Single,
                    BondOrder::Double => Order::Double,
                    BondOrder::Triple => Order::Triple,
                    BondOrder::Aromatic => Order::Aromatic,
                },
            })
            .collect();
        for (parent, &deficit) in topology.missing_hydrogens.iter().enumerate() {
            for _ in 0..deficit {
                bonds.push(Edge {
                    a: parent,
                    b: atoms.len(),
                    order: Order::Single,
                });
                atoms.push(Atom {
                    element: "H",
                    isotope: None,
                    formal_charge: 0,
                    aromatic: false,
                    origin: Origin::AddedHydrogen { parent },
                });
            }
        }
        let mut adj = vec![Vec::new(); count];
        for edge in &bonds {
            adj[edge.a].push((edge.b, edge.order));
            adj[edge.b].push((edge.a, edge.order));
        }
        let stereo = StereoMetadata {
            atom_count: count,
            formal_charges: atoms.iter().map(|a| Some(a.formal_charge)).collect(),
            aromatic_atoms: atoms.iter().map(|a| a.aromatic).collect(),
            isotopes: atoms.iter().map(|a| a.isotope).collect(),
            ..StereoMetadata::default()
        };
        Ok(Self {
            source,
            topology,
            perception,
            atoms,
            bonds,
            adj,
            stereo,
        })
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

    // Refine atom environments until the partition stabilizes. Equal labels
    // cannot establish that two substituents are distinguishable.
    pub(super) fn classes(&self) -> Vec<usize> {
        let atoms = self.atoms.iter().enumerate().map(|(i, a)| {
            let element = self
                .topology
                .atoms
                .get(i)
                .map_or(crate::Element::H, |atom| atom.element);
            (
                element,
                a.isotope.map_or(Isotope::Default, Isotope::MassNumber),
                a.formal_charge,
            )
        });
        crate::native_ligand::constitutional_classes(atoms, |i| {
            self.adj[i]
                .iter()
                .map(|&(j, order)| (j, order as u8))
                .collect()
        })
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
        super::stereo_guard::reject_unresolved_stereo(self, &classes)?;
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

#[cfg(test)]
mod tests {
    use super::super::parse_smiles;

    #[test]
    fn declared_stereo_equivalences_are_normalized_but_not_guessed() {
        let id = |g: &super::Graph| g.chemical_graph_id().unwrap();
        let base = parse_smiles("F[C@H](Cl)Br").unwrap();
        let mut odd = base.clone();
        odd.stereo.tetrahedral_centers[0].neighbors.swap(0, 1);
        assert_ne!(id(&base), id(&odd));
        let center = &mut odd.stereo.tetrahedral_centers[0];
        center.parity = center.parity.flipped();
        assert_eq!(id(&base), id(&odd));
        let mut even = base.clone();
        even.stereo.tetrahedral_centers[0].neighbors[..3].rotate_left(1);
        assert_eq!(id(&base), id(&even), "an even permutation keeps parity");

        let alkene = parse_smiles("F/C=C/F").unwrap();
        let mut swapped = alkene.clone();
        let d = &mut swapped.stereo.double_bonds[0];
        (d.atom_a, d.atom_b, d.ref_a, d.ref_b) = (d.atom_b, d.atom_a, d.ref_b, d.ref_a);
        assert_eq!(id(&alkene), id(&swapped));
        let mut relabeled = alkene.clone();
        relabeled.stereo.double_bonds[0].stereo = crate::stereo::BondStereo::Z;
        assert_ne!(id(&alkene), id(&relabeled), "no cis/trans to E/Z guessing");
    }
}
