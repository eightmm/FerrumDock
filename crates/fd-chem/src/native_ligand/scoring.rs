use super::graph::Graph;
use super::{NativeLigandError as Error, NativeProfile, PartialChargeModel, PreparedLigandSystem};
use crate::{
    assign_xs_types, AdAtomType, BondSource, Element, MoleculeRole, PreparedMolecule, XsAtomType,
};
use fd_core::EvalError;
use fd_scoring::ad4::{Ad4AtomType, Ad4Profile, Ad4Site};
use fd_scoring::ad4_pose::{Ad4DirectPoseEvaluator, Ad4LigandModel};
use fd_scoring::ferrum::{FerrumAtom, IntraPair, IntraScale};
use fd_scoring::ferrum_pose::FerrumPoseEvaluator;
use fd_scoring::{MolecularSystem, ScoringProfileId, SearchBox, VinaPairScorer, XsSiteTemplate};

#[derive(Clone, Debug)]
pub(super) enum Typing {
    Xs(ScoringProfileId, Vec<Option<XsAtomType>>),
    Ad4(Vec<Ad4Site>),
    Ad4TypesOnly(Vec<Ad4AtomType>),
    FerrumS0(Vec<(usize, FerrumAtom)>),
}

pub(super) fn atomic_number(element: Element) -> u8 {
    match element {
        Element::H => 1,
        Element::C => 6,
        Element::N => 7,
        Element::O => 8,
        Element::F => 9,
        Element::P => 15,
        Element::S => 16,
        Element::Cl => 17,
        Element::Br => 35,
        Element::I => 53,
        _ => unreachable!("native graph element"),
    }
}

fn ad_labels(graph: &Graph, profile: NativeProfile) -> Vec<AdAtomType> {
    graph
        .atoms
        .iter()
        .enumerate()
        .map(|(i, atom)| {
            let aromatic = graph.adj[i].iter().any(|&(_, e)| graph.bonds[e].aromatic);
            match atom.element {
                Element::H => match graph.atoms[graph.adj[i][0].0].element {
                    Element::N | Element::O => AdAtomType::HD,
                    Element::S if profile == NativeProfile::Ad4 => AdAtomType::HD,
                    _ => AdAtomType::H,
                },
                Element::C if aromatic => AdAtomType::A,
                Element::C => AdAtomType::C,
                Element::N
                    if atom.formal_charge <= 0
                        && !graph.delocalized_nitrogen[i]
                        && !graph.aromatic_donor[i] =>
                {
                    AdAtomType::NA
                }
                Element::N => AdAtomType::N,
                Element::O if atom.formal_charge <= 0 => AdAtomType::OA,
                Element::O => AdAtomType::O,
                // Sulfur with at most two neighbours accepts; sulfonyl S stays `S`.
                Element::S
                    if graph.adj[i].len() <= 2
                        && graph.adj[i]
                            .iter()
                            .all(|&(j, _)| graph.atoms[j].element != Element::H) =>
                {
                    AdAtomType::SA
                }
                Element::S => AdAtomType::S,
                Element::F => AdAtomType::F,
                Element::P => AdAtomType::P,
                Element::Cl => AdAtomType::Cl,
                Element::Br => AdAtomType::Br,
                Element::I => AdAtomType::I,
                _ => unreachable!("native graph element"),
            }
        })
        .collect()
}

pub(super) fn type_graph(
    graph: &Graph,
    profile: NativeProfile,
    charge_model: PartialChargeModel,
) -> Result<Typing, Error> {
    match profile {
        NativeProfile::Vina | NativeProfile::Vinardo => {
            let xs_profile = match profile {
                NativeProfile::Vina => ScoringProfileId::Vina,
                _ => ScoringProfileId::Vinardo,
            };
            let sites = assign_xs_types(
                &ad_labels(graph, profile),
                &graph.bonds,
                BondSource::AuthoritativeGraph,
                profile.hydrogen_policy(),
            )
            .map_err(Error::Typing)?;
            Ok(Typing::Xs(xs_profile, sites))
        }
        NativeProfile::Ad4 => {
            let types = graph
                .atoms
                .iter()
                .zip(ad_labels(graph, profile))
                .map(|(atom, label)| {
                    // AD4's published registry uses OA for oxygen. It has no
                    // registered nonaccepting O type for positive oxygen.
                    label.code().parse::<Ad4AtomType>().map_err(|_| {
                        Error::Atom(
                            super::graph::source_id(atom),
                            "unsupported native AD4 atom type",
                        )
                    })
                })
                .collect::<Result<Vec<_>, _>>()?;
            if charge_model != PartialChargeModel::RdkitGasteiger12V1 {
                return Ok(Typing::Ad4TypesOnly(types));
            }
            Ok(Typing::Ad4(
                types
                    .into_iter()
                    .zip(&graph.atoms)
                    .map(|(atom_type, atom)| Ad4Site {
                        atom_type,
                        charge: atom.partial_charge_e,
                        position: atom.position_angstrom,
                    })
                    .collect(),
            ))
        }
        NativeProfile::FerrumS0 => Ok(Typing::FerrumS0(
            graph
                .atoms
                .iter()
                .enumerate()
                .filter(|(_, atom)| atom.element != Element::H)
                .map(|(i, atom)| {
                    (
                        i,
                        FerrumAtom {
                            atomic_number: atomic_number(atom.element),
                            position: atom.position_angstrom,
                        },
                    )
                })
                .collect(),
        )),
    }
}

impl PreparedLigandSystem {
    pub fn xs_types(&self) -> Option<(ScoringProfileId, &[Option<XsAtomType>])> {
        match &self.typing {
            Typing::Xs(profile, types) => Some((*profile, types)),
            _ => None,
        }
    }
    /// AD4 type inspection also works for ligands with approximate native charges.
    pub fn ad4_atom_type(&self, atom_index: usize) -> Option<Ad4AtomType> {
        match &self.typing {
            Typing::Ad4(sites) => sites.get(atom_index).map(|site| site.atom_type),
            Typing::Ad4TypesOnly(types) => types.get(atom_index).copied(),
            _ => None,
        }
    }

    /// Scoring sites are available only for AD4-qualified charge environments.
    pub fn ad4_sites(&self) -> Option<&[Ad4Site]> {
        match &self.typing {
            Typing::Ad4(sites) => Some(sites),
            _ => None,
        }
    }
    /// `(prepared atom index, heavy site)` in prepared order.
    pub fn ferrum_sites(&self) -> Option<&[(usize, FerrumAtom)]> {
        match &self.typing {
            Typing::FerrumS0(sites) => Some(sites),
            _ => None,
        }
    }

    fn variable_distance(&self, a: usize, b: usize) -> bool {
        self.atoms[a].rigid_fragment != self.atoms[b].rigid_fragment
            && self.kinematics.joints().iter().any(|joint| {
                let on_axis = |i| i == joint.parent_atom || i == joint.child_atom;
                let moves = |i| joint.moving_atoms.binary_search(&i).is_ok();
                !on_axis(a) && !on_axis(b) && moves(a) != moves(b)
            })
    }

    fn is_variable_nonbonded_pair(&self, a: usize, b: usize) -> bool {
        !self.bonded_exclusions.contains_key(&(a, b)) && self.variable_distance(a, b)
    }

    /// Build the existing XS scoring system with a legacy prepared receptor.
    /// The ligand keeps its full-precision native geometry throughout.
    pub fn xs_system(
        &self,
        receptor: &PreparedMolecule,
        search_box: SearchBox,
    ) -> Result<MolecularSystem, EvalError> {
        let (profile, types) = self.xs_types().ok_or(EvalError::InvalidInput(
            "native ligand requires an XS profile",
        ))?;
        if receptor.provenance.role != MoleculeRole::Receptor {
            return Err(EvalError::InvalidInput(
                "native XS scoring requires a prepared receptor",
            ));
        }
        let template = |index, kind: XsAtomType| {
            XsSiteTemplate::from_type_id_with_profile(index, kind as u8, profile)
        };
        let receptor_sites = receptor
            .to_scoring_sites()
            .into_iter()
            .map(|(i, kind)| Ok((receptor.atoms[i].raw.position_angstrom, template(i, kind)?)))
            .collect::<Result<_, EvalError>>()?;
        let ligand_sites: Vec<_> = types
            .iter()
            .enumerate()
            .filter_map(|(i, kind)| kind.map(|k| template(i, k)))
            .collect::<Result<_, _>>()?;
        let intra_pairs = pairs(ligand_sites.len())
            .filter(|&(a, b)| {
                self.is_variable_nonbonded_pair(
                    ligand_sites[a].atom_index,
                    ligand_sites[b].atom_index,
                )
            })
            .collect();
        let system = MolecularSystem {
            receptor_sites,
            ligand_sites,
            intra_pairs,
            kinematics: self.kinematics.clone(),
            scorer: VinaPairScorer::for_profile(profile),
            search_box,
        };
        system.validate()?;
        Ok(system)
    }

    pub fn ad4_model(
        &self,
        profile: Ad4Profile,
        search_box: SearchBox,
    ) -> Result<Ad4LigandModel, EvalError> {
        if matches!(self.typing, Typing::Ad4TypesOnly(_)) {
            return Err(EvalError::InvalidInput("native AD4 scoring requires validated ligand charges; this chemical environment has approximate charges"));
        }
        let sites = self.ad4_sites().ok_or(EvalError::InvalidInput(
            "native ligand requires the AD4 profile",
        ))?;
        let intra = pairs(sites.len())
            .filter(|&(a, b)| self.is_variable_nonbonded_pair(a, b))
            .collect();
        Ad4LigandModel::new(
            self.kinematics.clone(),
            sites.to_vec(),
            intra,
            self.torsions.torsdof,
            profile,
            search_box,
        )
    }

    pub fn ad4_evaluator(
        &self,
        receptor: Vec<Ad4Site>,
        profile: Ad4Profile,
        search_box: SearchBox,
    ) -> Result<Ad4DirectPoseEvaluator, EvalError> {
        Ad4DirectPoseEvaluator::new(self.ad4_model(profile, search_box)?, receptor)
    }

    pub fn ferrum_s0_evaluator(
        &self,
        receptor: &[FerrumAtom],
    ) -> Result<FerrumPoseEvaluator, EvalError> {
        let sites = self.ferrum_sites().ok_or(EvalError::InvalidInput(
            "native ligand requires the FerrumScore S0 profile",
        ))?;
        let (heavy, ligand): (Vec<_>, Vec<_>) = sites.iter().copied().unzip();
        let intra: Vec<_> = pairs(ligand.len())
            .filter_map(|(a, b)| {
                let (i, j) = (heavy[a], heavy[b]);
                if !self.variable_distance(i, j) {
                    return None;
                }
                let scale = match self.bonded_exclusions.get(&(i, j)) {
                    Some(1 | 2) => return None,
                    Some(3) => IntraScale::OneFour,
                    _ => IntraScale::Nonbonded,
                };
                Some(IntraPair { a, b, scale })
            })
            .collect();
        FerrumPoseEvaluator::new(receptor, &ligand, &heavy, &intra, self.kinematics.clone())
    }
}

fn pairs(n: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..n).flat_map(move |a| (a + 1..n).map(move |b| (a, b)))
}
