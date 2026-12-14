//! Bridge validated prepared chemistry to the independent FerrumScore reference.
use crate::{sha256_hex, BondSource, Element, MoleculeRole, PreparedMolecule};
use fd_core::EvalError;
use fd_scoring::ferrum::{FerrumAtom, IntraPair, IntraScale, PhysicalEvaluation, S1Evaluation};
use fd_scoring::ferrum_interactions::{
    ChargeGroup, HbondFeatures, HbondSite, InteractionFeatures, PreparedInteractions,
    INTERACTION_ID,
};
use fd_scoring::ferrum_pose::FerrumPoseEvaluator;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

#[derive(Clone, Debug, PartialEq)]
pub struct PreparedFerrum {
    pub receptor: Vec<FerrumAtom>,
    pub ligand: Vec<FerrumAtom>,
    /// Map from the receptor heavy-atom array back to prepared atom indices.
    pub receptor_atom_indices: Vec<usize>,
    /// Map from heavy-atom arrays back to prepared atom indices.
    pub ligand_atom_indices: Vec<usize>,
    pub intra_pairs: Vec<IntraPair>,
    /// Digest of the complete prepared receptor/ligand state these arrays
    /// were derived from; see [`molecule_identity`].
    receptor_digest: String,
    ligand_digest: String,
    /// Digest over the derived public arrays so any post-construction mutation
    /// fails closed alongside the molecule digests.
    derived_digest: String,
}

fn derived_identity(
    receptor: &[FerrumAtom],
    receptor_atom_indices: &[usize],
    ligand: &[FerrumAtom],
    ligand_atom_indices: &[usize],
    intra_pairs: &[IntraPair],
) -> String {
    let mut text = format!(
        "ferrum-derived-v1\nrec {} {} lig {} {} intra {}\n",
        receptor.len(),
        receptor_atom_indices.len(),
        ligand.len(),
        ligand_atom_indices.len(),
        intra_pairs.len(),
    );
    for &idx in receptor_atom_indices {
        text.push_str(&format!("ri {idx}\n"));
    }
    for atom in receptor {
        text.push_str(&format!(
            "ra {} {} {} {}\n",
            atom.atomic_number,
            atom.position.x.to_bits(),
            atom.position.y.to_bits(),
            atom.position.z.to_bits()
        ));
    }
    for &idx in ligand_atom_indices {
        text.push_str(&format!("li {idx}\n"));
    }
    for atom in ligand {
        text.push_str(&format!(
            "la {} {} {} {}\n",
            atom.atomic_number,
            atom.position.x.to_bits(),
            atom.position.y.to_bits(),
            atom.position.z.to_bits()
        ));
    }
    for pair in intra_pairs {
        text.push_str(&format!("{} {} {:?}\n", pair.a, pair.b, pair.scale));
    }
    sha256_hex(text.as_bytes())
}

/// SHA-256 over the whole prepared molecule: provenance and input digest,
/// every atom (identity, element, charges, isotope, types, coordinates,
/// rigid fragment), the covalent graph with orders and rotatability, torsion
/// branches, root, bonded exclusions and torsion accounting. It is the derived
/// `Debug` rendering, so a new field is covered automatically; the digest is
/// for equality within a build, not a cross-version file format.
pub fn molecule_identity(molecule: &PreparedMolecule) -> String {
    sha256_hex(format!("ferrum-molecule-identity-v1\n{molecule:#?}").as_bytes())
}

fn heavy(m: &PreparedMolecule) -> Result<(Vec<FerrumAtom>, Vec<usize>), EvalError> {
    let mut atoms = Vec::new();
    let mut indices = Vec::new();
    for (i, a) in m.atoms.iter().enumerate() {
        let atomic_number = match a.element {
            Element::H => continue,
            Element::C => 6,
            Element::N => 7,
            Element::O => 8,
            Element::F => 9,
            Element::Si => 14,
            Element::P => 15,
            Element::S => 16,
            Element::Cl => 17,
            Element::Br => 35,
            Element::I => 53,
            _ => {
                return Err(EvalError::InvalidInput(
                    "FerrumScore S0 unsupported prepared element or metal",
                ))
            }
        };
        atoms.push(FerrumAtom {
            atomic_number,
            position: a.raw.position_angstrom,
        });
        indices.push(i);
    }
    Ok((atoms, indices))
}

impl PreparedFerrum {
    pub fn new(receptor: &PreparedMolecule, ligand: &PreparedMolecule) -> Result<Self, EvalError> {
        if receptor.provenance.role != MoleculeRole::Receptor
            || ligand.provenance.role != MoleculeRole::Ligand
            || ligand.provenance.bond_source != BondSource::AuthoritativeGraph
        {
            return Err(EvalError::InvalidInput(
                "FerrumScore requires receptor/ligand roles and authoritative ligand graph",
            ));
        }
        if crate::native_receptor::export::is_native_sulfate_receptor(receptor) {
            return Err(EvalError::InvalidInput(
                "FerrumScore does not support native fixed-sulfate receptors (approximate sulfate charge domain)",
            ));
        }
        if crate::native_receptor::export::is_native_dms_receptor(receptor) {
            return Err(EvalError::InvalidInput(
                "FerrumScore does not support native fixed-DMS receptors (approximate DMS charge domain)",
            ));
        }
        if crate::native_receptor::export::is_native_peg_receptor(receptor) {
            return Err(EvalError::InvalidInput(
                "FerrumScore does not support native fixed-PEG receptors (generic Gasteiger charges, unqualified for FerrumScore)",
            ));
        }
        if crate::native_receptor::export::is_native_modeled_gol_oh_receptor(receptor) {
            return Err(EvalError::InvalidInput(
                "FerrumScore does not support native receptors with a modelled GOL hydroxyl hydrogen",
            ));
        }
        let receptor_molecule = receptor;
        let (receptor, receptor_indices) = heavy(receptor)?;
        let (ligand_atoms, indices) = heavy(ligand)?;
        let mut intra_pairs = Vec::new();
        for (a, &i) in indices.iter().enumerate() {
            for (b, &j) in indices.iter().enumerate().skip(a + 1) {
                if ligand.is_fixed_distance_pair(i, j) {
                    continue;
                }
                let scale = match ligand.bonded_exclusions.get(&(i, j)) {
                    Some(1 | 2) => continue,
                    Some(3) => IntraScale::OneFour,
                    None => IntraScale::Nonbonded,
                    Some(_) => return Err(EvalError::InvalidInput("invalid bonded path distance")),
                };
                intra_pairs.push(IntraPair { a, b, scale });
            }
        }
        let derived_digest = derived_identity(
            &receptor,
            &receptor_indices,
            &ligand_atoms,
            &indices,
            &intra_pairs,
        );
        Ok(Self {
            receptor,
            receptor_atom_indices: receptor_indices,
            ligand: ligand_atoms,
            ligand_atom_indices: indices,
            intra_pairs,
            receptor_digest: molecule_identity(receptor_molecule),
            ligand_digest: molecule_identity(ligand),
            derived_digest,
        })
    }

    fn verify_derived_state(&self) -> Result<(), EvalError> {
        let current = derived_identity(
            &self.receptor,
            &self.receptor_atom_indices,
            &self.ligand,
            &self.ligand_atom_indices,
            &self.intra_pairs,
        );
        if current != self.derived_digest {
            return Err(EvalError::InvalidInput(
                "PreparedFerrum derived arrays were modified after construction",
            ));
        }
        Ok(())
    }

    /// Fixed-parameter S1 with caller-declared interaction features in
    /// heavy-atom indices. Nothing is perceived from the prepared molecules.
    pub fn evaluate_s1(
        &self,
        receptor_features: &InteractionFeatures,
        ligand_features: &InteractionFeatures,
    ) -> Result<S1Evaluation, EvalError> {
        self.verify_derived_state()?;
        fd_scoring::ferrum::evaluate_s1(
            &self.receptor,
            &self.ligand,
            &self.intra_pairs,
            receptor_features,
            ligand_features,
        )
    }

    pub fn evaluate(&self) -> Result<PhysicalEvaluation, EvalError> {
        self.verify_derived_state()?;
        fd_scoring::ferrum::evaluate_s0(&self.receptor, &self.ligand, &self.intra_pairs)
    }

    /// The very ligand this plan was built from must be passed again for its
    /// kinematics. Both the complete prepared molecule identity and the derived
    /// heavy/intra arrays are checked so topology or post-construction mutations
    /// reject rather than evaluate mismatched parameters and kinematics.
    fn kinematics_for(
        &self,
        ligand: &PreparedMolecule,
    ) -> Result<fd_core::MolecularKinematics, EvalError> {
        self.verify_derived_state()?;
        if molecule_identity(ligand) != self.ligand_digest {
            return Err(EvalError::InvalidInput(
                "FerrumScore ligand differs from the prepared ligand state",
            ));
        }
        ligand
            .to_kinematics()
            .map_err(|_| EvalError::InvalidInput("FerrumScore ligand kinematics unavailable"))
    }

    /// Pose-dependent S0 evaluator over `ligand`'s torsion tree. The receptor,
    /// element mixing and intra-pair membership are prepared once.
    pub fn pose_evaluator_s0(
        &self,
        ligand: &PreparedMolecule,
    ) -> Result<FerrumPoseEvaluator, EvalError> {
        FerrumPoseEvaluator::new(
            &self.receptor,
            &self.ligand,
            &self.ligand_atom_indices,
            &self.intra_pairs,
            self.kinematics_for(ligand)?,
        )
    }

    /// Pose-dependent S1 evaluator. `plan` must be complete (no `Unknown`
    /// category) and built for exactly this heavy-atom map.
    pub fn pose_evaluator_s1(
        &self,
        ligand: &PreparedMolecule,
        plan: &FerrumFeaturePlan,
    ) -> Result<FerrumPoseEvaluator, EvalError> {
        if plan.binding != self.binding() {
            return Err(EvalError::InvalidInput(
                "FerrumScore feature plan belongs to a different heavy-atom map",
            ));
        }
        let (receptor, ligand_features) = plan
            .interaction_features()
            .map_err(|_| EvalError::InvalidInput("FerrumScore feature plan is incomplete"))?;
        FerrumPoseEvaluator::new_s1(
            &self.receptor,
            &self.ligand,
            &self.ligand_atom_indices,
            &self.intra_pairs,
            self.kinematics_for(ligand)?,
            &receptor,
            &ligand_features,
        )
    }

    /// Hash of the complete prepared receptor and ligand state plus the two
    /// heavy-atom maps: what a feature plan is bound to.
    fn binding(&self) -> String {
        let mut text = format!(
            "ferrum-binding-v2\nreceptor {}\nligand {}\n",
            self.receptor_digest, self.ligand_digest
        );
        for (side, atoms, indices) in [
            ("receptor", &self.receptor, &self.receptor_atom_indices),
            ("ligand", &self.ligand, &self.ligand_atom_indices),
        ] {
            text.push_str(&format!("{side} {}\n", atoms.len()));
            for (atom, index) in atoms.iter().zip(indices) {
                text.push_str(&format!("{index} {}\n", atom.atomic_number));
            }
        }
        sha256_hex(text.as_bytes())
    }
}

/// Status of one interaction-feature category. `Confirmed(vec![])` is a
/// positive assertion that the category is absent; `Unknown` means nobody has
/// determined it, and S1 refuses to evaluate with it.
#[derive(Clone, Debug, PartialEq)]
pub enum FeatureSet<T> {
    Unknown,
    Confirmed(Vec<T>),
}

/// One side's declarations in heavy-atom rows (indices into
/// [`PreparedFerrum::receptor`] or [`PreparedFerrum::ligand`]).
#[derive(Clone, Debug, PartialEq)]
pub struct SideFeatures {
    pub hydrophobes: FeatureSet<usize>,
    pub charge_groups: FeatureSet<ChargeGroup>,
    pub hbond_donors: FeatureSet<HbondSite>,
    pub hbond_acceptors: FeatureSet<HbondSite>,
}

impl SideFeatures {
    pub fn unknown() -> Self {
        Self {
            hydrophobes: FeatureSet::Unknown,
            charge_groups: FeatureSet::Unknown,
            hbond_donors: FeatureSet::Unknown,
            hbond_acceptors: FeatureSet::Unknown,
        }
    }

    /// Every category confirmed, as the `fd-ferrum-features-v1` file asserts.
    pub fn confirmed(features: &InteractionFeatures) -> Self {
        Self {
            hydrophobes: FeatureSet::Confirmed(features.hydrophobes.clone()),
            charge_groups: FeatureSet::Confirmed(features.charge_groups.clone()),
            hbond_donors: FeatureSet::Confirmed(features.hbond.donors.clone()),
            hbond_acceptors: FeatureSet::Confirmed(features.hbond.acceptors.clone()),
        }
    }

    /// The confirmed categories, with `Unknown` ones read as empty. Only for
    /// validating what is known; never an assertion of absence.
    fn known(&self) -> InteractionFeatures {
        fn list<T: Clone>(set: &FeatureSet<T>) -> Vec<T> {
            match set {
                FeatureSet::Confirmed(v) => v.clone(),
                FeatureSet::Unknown => Vec::new(),
            }
        }
        InteractionFeatures {
            hydrophobes: list(&self.hydrophobes),
            charge_groups: list(&self.charge_groups),
            hbond: HbondFeatures {
                donors: list(&self.hbond_donors),
                acceptors: list(&self.hbond_acceptors),
            },
        }
    }

    pub fn unknown_categories(&self) -> Vec<&'static str> {
        let mut out = Vec::new();
        if self.hydrophobes == FeatureSet::Unknown {
            out.push("hydrophobes");
        }
        if self.charge_groups == FeatureSet::Unknown {
            out.push("charge_groups");
        }
        if self.hbond_donors == FeatureSet::Unknown {
            out.push("hbond_donors");
        }
        if self.hbond_acceptors == FeatureSet::Unknown {
            out.push("hbond_acceptors");
        }
        out
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum FeaturePlanError {
    /// A feature category is `Unknown` where a score needs a determination.
    Unknown {
        side: &'static str,
        category: &'static str,
    },
    /// A bounded-size, graph or index rule is violated.
    Invalid(String),
    Eval(EvalError),
}

impl fmt::Display for FeaturePlanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unknown { side, category } => {
                write!(f, "{side} feature category {category} is unknown")
            }
            Self::Invalid(message) => f.write_str(message),
            Self::Eval(error) => write!(f, "{error}"),
        }
    }
}

impl std::error::Error for FeaturePlanError {}

impl From<EvalError> for FeaturePlanError {
    fn from(error: EvalError) -> Self {
        Self::Eval(error)
    }
}

/// Upper bounds that keep a declaration, its hash and device spans finite.
pub const MAX_FEATURES_PER_CATEGORY: usize = 1 << 16;
pub const MAX_GROUP_MEMBERS: usize = 16;
pub const MAX_SITE_NEIGHBORS: usize = 4;
/// Largest bond-path length between two members of one charge group
/// (carboxylate, guanidinium and phosphate oxygens are two bonds apart).
pub const MAX_GROUP_PATH_BONDS: usize = 3;

/// Validated, canonical and immutable interaction-feature plan bound to one
/// [`PreparedFerrum`] heavy-atom map. It is host-side preparation: it records
/// *which* atoms take part in which feature; every coordinate-dependent axis,
/// center and quality is computed from the evaluated pose.
#[derive(Clone, Debug, PartialEq)]
pub struct FerrumFeaturePlan {
    receptor: SideFeatures,
    ligand: SideFeatures,
    receptor_graph_verified: bool,
    binding: String,
    id: String,
}

fn bond_adjacency(molecule: &PreparedMolecule) -> BTreeMap<usize, BTreeSet<usize>> {
    let mut adjacency: BTreeMap<usize, BTreeSet<usize>> = BTreeMap::new();
    for bond in &molecule.bonds {
        adjacency
            .entry(bond.atom_a)
            .or_default()
            .insert(bond.atom_b);
        adjacency
            .entry(bond.atom_b)
            .or_default()
            .insert(bond.atom_a);
    }
    adjacency
}

fn within_bonds(
    adjacency: &BTreeMap<usize, BTreeSet<usize>>,
    from: usize,
    to: usize,
    limit: usize,
) -> bool {
    let mut frontier = vec![from];
    let mut seen = BTreeSet::from([from]);
    for _ in 0..limit {
        let mut next = Vec::new();
        for atom in frontier {
            for &n in adjacency.get(&atom).into_iter().flatten() {
                if n == to {
                    return true;
                }
                if seen.insert(n) {
                    next.push(n);
                }
            }
        }
        frontier = next;
    }
    false
}

fn canonical_sites(sites: &[HbondSite]) -> Vec<HbondSite> {
    let mut out: Vec<HbondSite> = sites
        .iter()
        .map(|s| HbondSite {
            neighbors: {
                let mut n = s.neighbors.clone();
                n.sort_unstable();
                n
            },
            ..s.clone()
        })
        .collect();
    out.sort_by_key(|s| s.atom);
    out
}

fn canonical_side(side: &SideFeatures) -> SideFeatures {
    let hydrophobes = match &side.hydrophobes {
        FeatureSet::Confirmed(v) => {
            let mut v = v.clone();
            v.sort_unstable();
            FeatureSet::Confirmed(v)
        }
        FeatureSet::Unknown => FeatureSet::Unknown,
    };
    let charge_groups = match &side.charge_groups {
        FeatureSet::Confirmed(groups) => {
            let mut groups: Vec<ChargeGroup> = groups
                .iter()
                .map(|g| {
                    let mut members = g.members.clone();
                    members.sort_by_key(|m| m.0);
                    ChargeGroup {
                        members,
                        charge: g.charge,
                    }
                })
                .collect();
            groups.sort_by_key(|g| g.members.first().map(|m| m.0));
            FeatureSet::Confirmed(groups)
        }
        FeatureSet::Unknown => FeatureSet::Unknown,
    };
    let sites = |set: &FeatureSet<HbondSite>| match set {
        FeatureSet::Confirmed(v) => FeatureSet::Confirmed(canonical_sites(v)),
        FeatureSet::Unknown => FeatureSet::Unknown,
    };
    SideFeatures {
        hydrophobes,
        charge_groups,
        hbond_donors: sites(&side.hbond_donors),
        hbond_acceptors: sites(&side.hbond_acceptors),
    }
}

fn canonical_text(side_name: &str, side: &SideFeatures, text: &mut String) {
    text.push_str(&format!("side {side_name}\n"));
    match &side.hydrophobes {
        FeatureSet::Unknown => text.push_str("hydrophobes unknown\n"),
        FeatureSet::Confirmed(v) => text.push_str(&format!("hydrophobes {v:?}\n")),
    }
    match &side.charge_groups {
        FeatureSet::Unknown => text.push_str("charge_groups unknown\n"),
        FeatureSet::Confirmed(groups) => {
            text.push_str(&format!("charge_groups {}\n", groups.len()));
            for g in groups {
                let members: Vec<String> = g
                    .members
                    .iter()
                    .map(|(i, w)| format!("{i}:{:016x}", w.to_bits()))
                    .collect();
                text.push_str(&format!("group {} {}\n", g.charge, members.join(",")));
            }
        }
    }
    for (name, set) in [
        ("donors", &side.hbond_donors),
        ("acceptors", &side.hbond_acceptors),
    ] {
        match set {
            FeatureSet::Unknown => text.push_str(&format!("{name} unknown\n")),
            FeatureSet::Confirmed(sites) => {
                text.push_str(&format!("{name} {}\n", sites.len()));
                for s in sites {
                    text.push_str(&format!(
                        "site {} {:?} {:016x}\n",
                        s.atom,
                        s.neighbors,
                        s.target_cosine.to_bits()
                    ));
                }
            }
        }
    }
}

impl FerrumFeaturePlan {
    /// Validate and canonicalize declarations against `prepared`'s heavy-atom
    /// map and the covalent graphs of `receptor` and `ligand`.
    ///
    /// * counts are bounded and every row index is a heavy atom of its side;
    /// * every H-bond neighbor is covalently bonded to its site in the graph
    ///   (always for the authoritative ligand graph; for the receptor only when
    ///   its graph is authoritative, recorded in
    ///   [`Self::receptor_graph_verified`]);
    /// * charge-group members lie within [`MAX_GROUP_PATH_BONDS`] bonds of each
    ///   other on a graph that is verified in the same way;
    /// * membership, weights and cone targets pass the scorer's own checks.
    ///
    /// `Unknown` categories are kept and reported, never read as absence.
    pub fn new(
        prepared: &PreparedFerrum,
        receptor: &PreparedMolecule,
        ligand: &PreparedMolecule,
        receptor_features: SideFeatures,
        ligand_features: SideFeatures,
    ) -> Result<Self, FeaturePlanError> {
        if prepared.verify_derived_state().is_err()
            || molecule_identity(receptor) != prepared.receptor_digest
            || molecule_identity(ligand) != prepared.ligand_digest
        {
            return Err(FeaturePlanError::Invalid(
                "receptor/ligand are not the prepared molecules of this PreparedFerrum".into(),
            ));
        }
        let receptor_features = canonical_side(&receptor_features);
        let ligand_features = canonical_side(&ligand_features);
        let receptor_graph_verified =
            receptor.provenance.bond_source == BondSource::AuthoritativeGraph;
        for (side, features, indices, molecule, verified) in [
            (
                "receptor",
                &receptor_features,
                &prepared.receptor_atom_indices,
                receptor,
                receptor_graph_verified,
            ),
            (
                "ligand",
                &ligand_features,
                &prepared.ligand_atom_indices,
                ligand,
                true,
            ),
        ] {
            Self::check_side(side, features, indices, molecule, verified)?;
        }
        // The scorer's own membership/weight/target validation, once, now. An
        // unknown category is checked as empty here only; it stays unknown.
        PreparedInteractions::new(
            &prepared.receptor,
            prepared.ligand.len(),
            &receptor_features.known(),
            &ligand_features.known(),
        )?;
        let binding = prepared.binding();
        let mut text = format!(
            "ferrum-feature-plan-v1\n{INTERACTION_ID}\nbinding {binding}\nreceptor_graph_verified {receptor_graph_verified}\n"
        );
        canonical_text("receptor", &receptor_features, &mut text);
        canonical_text("ligand", &ligand_features, &mut text);
        Ok(Self {
            receptor: receptor_features,
            ligand: ligand_features,
            receptor_graph_verified,
            binding,
            id: sha256_hex(text.as_bytes()),
        })
    }

    fn check_side(
        side: &'static str,
        features: &SideFeatures,
        indices: &[usize],
        molecule: &PreparedMolecule,
        graph_verified: bool,
    ) -> Result<(), FeaturePlanError> {
        let invalid = |m: &str| FeaturePlanError::Invalid(format!("{side}: {m}"));
        let rows = indices.len();
        let adjacency = bond_adjacency(molecule);
        if let FeatureSet::Confirmed(v) = &features.hydrophobes {
            if v.len() > MAX_FEATURES_PER_CATEGORY || v.iter().any(|&i| i >= rows) {
                return Err(invalid("hydrophobe count or row out of range"));
            }
        }
        if let FeatureSet::Confirmed(groups) = &features.charge_groups {
            if groups.len() > MAX_FEATURES_PER_CATEGORY {
                return Err(invalid("too many charge groups"));
            }
            for group in groups {
                if group.members.is_empty() || group.members.len() > MAX_GROUP_MEMBERS {
                    return Err(invalid("charge group member count out of bounds"));
                }
                if group.members.iter().any(|m| m.0 >= rows) {
                    return Err(invalid("charge group row out of range"));
                }
                if graph_verified {
                    for (k, &(a, _)) in group.members.iter().enumerate() {
                        for &(b, _) in &group.members[k + 1..] {
                            if !within_bonds(
                                &adjacency,
                                indices[a],
                                indices[b],
                                MAX_GROUP_PATH_BONDS,
                            ) {
                                return Err(invalid(
                                    "charge group members are not all bonded within the group radius",
                                ));
                            }
                        }
                    }
                }
            }
        }
        for sites in [&features.hbond_donors, &features.hbond_acceptors] {
            let FeatureSet::Confirmed(sites) = sites else {
                continue;
            };
            if sites.len() > MAX_FEATURES_PER_CATEGORY {
                return Err(invalid("too many H-bond sites"));
            }
            for site in sites {
                if site.atom >= rows || site.neighbors.iter().any(|&n| n >= rows) {
                    return Err(invalid("H-bond site row out of range"));
                }
                if site.neighbors.is_empty() || site.neighbors.len() > MAX_SITE_NEIGHBORS {
                    return Err(invalid("H-bond site neighbor count out of bounds"));
                }
                if graph_verified {
                    let a = indices[site.atom];
                    for &n in &site.neighbors {
                        if !adjacency.get(&a).is_some_and(|s| s.contains(&indices[n])) {
                            return Err(invalid(
                                "H-bond cone neighbor is not covalently bonded to its site",
                            ));
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn collect(
        receptor: &SideFeatures,
        ligand: &SideFeatures,
    ) -> Result<(InteractionFeatures, InteractionFeatures), FeaturePlanError> {
        let side = |name: &'static str, s: &SideFeatures| {
            let unknown = |category| FeaturePlanError::Unknown {
                side: name,
                category,
            };
            let FeatureSet::Confirmed(hydrophobes) = &s.hydrophobes else {
                return Err(unknown("hydrophobes"));
            };
            let FeatureSet::Confirmed(charge_groups) = &s.charge_groups else {
                return Err(unknown("charge_groups"));
            };
            let FeatureSet::Confirmed(donors) = &s.hbond_donors else {
                return Err(unknown("hbond_donors"));
            };
            let FeatureSet::Confirmed(acceptors) = &s.hbond_acceptors else {
                return Err(unknown("hbond_acceptors"));
            };
            Ok(InteractionFeatures {
                hydrophobes: hydrophobes.clone(),
                charge_groups: charge_groups.clone(),
                hbond: HbondFeatures {
                    donors: donors.clone(),
                    acceptors: acceptors.clone(),
                },
            })
        };
        Ok((side("receptor", receptor)?, side("ligand", ligand)?))
    }

    /// Canonical `(receptor, ligand)` features for the S1 evaluator. An
    /// `Unknown` category is an error, not an empty list.
    pub fn interaction_features(
        &self,
    ) -> Result<(InteractionFeatures, InteractionFeatures), FeaturePlanError> {
        Self::collect(&self.receptor, &self.ligand)
    }

    pub fn is_complete(&self) -> bool {
        self.interaction_features().is_ok()
    }

    pub fn receptor(&self) -> &SideFeatures {
        &self.receptor
    }

    pub fn ligand(&self) -> &SideFeatures {
        &self.ligand
    }

    /// `false` when the receptor graph is not authoritative: its H-bond
    /// neighbors and charge groups were then checked only for index range.
    pub fn receptor_graph_verified(&self) -> bool {
        self.receptor_graph_verified
    }

    /// SHA-256 over the canonical declaration, heavy-atom binding, interaction
    /// parameter id and graph-verification state.
    pub fn id(&self) -> &str {
        &self.id
    }
}
