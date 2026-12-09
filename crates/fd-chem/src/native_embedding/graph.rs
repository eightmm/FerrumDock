use super::{Error, MAX_DG_ATOMS};
use crate::gateway::{ChemicalState, DeclaredBondOrder as Order, Isotope};
use crate::native_ligand::{HydrogenAddition, NativeGraph, SourceBondPerception, TopologyAtom};
use crate::stereo::{ChiralParity, DoubleBondStereo, StereoMetadata, TetrahedralCenter};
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
