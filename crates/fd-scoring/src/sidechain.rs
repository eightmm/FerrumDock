//! FP64 direct objective for one fixed-backbone, fixed-chemical-state sidechain.
//! Input atom names, XS types, covalent bonds and chi definitions come from
//! prepared chemistry. Coordinates are in Å and absolute, signed chis in radians.
//! The oracle evaluates only mobile–environment and mobile–fixed receptor pairs.
//! Mobile–mobile terms and fixed receptor–ligand constants are outside its objective.

use crate::molecular::SearchBox;
use crate::profiles::TypedSite;
use crate::{profile_for, ScorerProfile, ScorerSiteType, ScoringProfileId};
use fd_core::{
    validate_buffers, wrap_angle_pi, EvalError, LocalChart, MolecularKinematics, Objective, Pose,
    TorsionJoint, Vec3,
};
use std::collections::BTreeSet;

/// A named-atom mode, e.g. from `fd_chem::sidechains::rotamer_modes("LYS")`.
/// Frequencies are positive relative weights (the pinned CSVs use percentages).
#[derive(Clone, Debug)]
pub struct RotamerMode {
    pub frequency: f64,
    pub center_radians: Vec<f64>,
}

/// One residue's XS-active atoms and its covalently connected anchor sites.
/// Bonds and chi_path use offsets into receptor. Supply the complete induced
/// heavy-atom bond graph, including branches and ring closures. Hydrogens
/// have no XS pair term. Each central chi bond must be a rotatable single
/// bond validated by the caller's chemistry preparation.
pub struct SidechainInput<'a> {
    pub receptor: &'a [TypedSite],
    /// Prepared offsets authorized to move, including off-path side branches
    /// and excluding the stationary CB hinge. Every other receptor site is fixed.
    pub mobile_atoms: &'a [usize],
    /// Allowed (mobile, fixed) offsets into receptor, supplied by chemistry
    /// after excluding every prepared 1–2, 1–3 and 1–4 covalent neighbor.
    pub strain_pairs: &'a [(usize, usize)],
    pub bonds: &'a [(usize, usize)],
    /// Ordered, distinct atoms N, CA, CB, ... . Each sliding quartet defines
    /// one absolute chi, matching the named terminal atom in the rotamer table.
    pub chi_path: &'a [usize],
    /// Disjoint ligand or rigid-environment sites with no covalent connections
    /// to the mobile group. Atom identities must be unique across both slices.
    pub environment: &'a [TypedSite],
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SidechainTerms {
    pub interaction: f64,
    pub strain: f64,
    pub rotamer_prior: f64,
    /// Sum of interaction, strain and the explicitly scaled statistical prior.
    pub total: f64,
}

impl SidechainTerms {
    fn new(interaction: f64, strain: f64, rotamer_prior: f64) -> Result<Self, EvalError> {
        let total = interaction + strain + rotamer_prior;
        if !total.is_finite() {
            return Err(EvalError::NonFinite("sidechain objective or gradient"));
        }
        Ok(Self {
            interaction,
            strain,
            rotamer_prior,
            total,
        })
    }
}

#[derive(Debug)]
pub struct SidechainEvaluation {
    /// Objective contributions in kcal/mol.
    pub energy: SidechainTerms,
    /// One set of partial derivatives in kcal/(mol radian) per absolute chi.
    pub d_energy_d_chi: Vec<SidechainTerms>,
}

pub struct SidechainOracle<'a> {
    sc: ValidatedSidechain<'a>,
    environment: &'a [TypedSite],
}

/// Shared receptor side-chain chemistry, kinematics, exclusions and rotamer prior.
struct ValidatedSidechain<'a> {
    profile: &'static ScorerProfile,
    receptor: &'a [TypedSite],
    geometry: MolecularKinematics,
    reference_chis: Vec<f64>,
    strain_pairs: &'a [(usize, usize)],
    modes: Vec<RotamerMode>,
    kt: f64,
    max_receptor_atom_id: usize,
}

struct SidechainSpec<'a> {
    receptor: &'a [TypedSite],
    mobile_atoms: &'a [usize],
    strain_pairs: &'a [(usize, usize)],
    bonds: &'a [(usize, usize)],
    chi_path: &'a [usize],
}

fn parse_sidechain_profile(profile: &str) -> Result<&'static ScorerProfile, EvalError> {
    Ok(profile_for(match profile {
        "vina" => ScoringProfileId::Vina,
        "vinardo" => ScoringProfileId::Vinardo,
        _ => {
            return Err(EvalError::InvalidInput(
                "unsupported sidechain scoring profile",
            ))
        }
    }))
}

impl<'a> ValidatedSidechain<'a> {
    fn new(
        profile: &str,
        spec: SidechainSpec<'a>,
        modes: &[RotamerMode],
        kt: f64,
    ) -> Result<Self, EvalError> {
        let profile = parse_sidechain_profile(profile)?;
        let SidechainSpec {
            receptor,
            mobile_atoms,
            strain_pairs,
            bonds,
            chi_path,
        } = spec;
        let mut ids = BTreeSet::new();
        let mut max_receptor_atom_id = 0usize;
        for site in receptor {
            if !site.position.is_finite() {
                return Err(EvalError::NonFinite("sidechain site position"));
            }
            if !ids.insert(site.atom_index) {
                return Err(EvalError::InvalidInput(
                    "duplicate sidechain system atom identity",
                ));
            }
            max_receptor_atom_id = max_receptor_atom_id.max(site.atom_index);
        }
        let neighbors = adjacency(receptor.len(), bonds)?;
        if !(4..=7).contains(&chi_path.len())
            || chi_path.iter().any(|&i| i >= receptor.len())
            || chi_path.iter().collect::<BTreeSet<_>>().len() != chi_path.len()
            || chi_path
                .windows(2)
                .any(|p| !neighbors[p[0]].contains(&p[1]))
        {
            return Err(EvalError::InvalidInput("invalid bonded sidechain chi path"));
        }
        let coordinates: Vec<_> = receptor.iter().map(|s| s.position).collect();
        let mut joints = Vec::new();
        let mut reference_chis = Vec::new();
        for q in chi_path.windows(4) {
            joints.push(chi_joint(&neighbors, q[1], q[2])?);
            reference_chis.push(absolute_chi(&coordinates, q)?);
        }
        // A bridge into another residue can be acyclic. Require the chemical
        // selection and the graph cut to agree before rotating any coordinates.
        let mut selected = mobile_atoms.to_vec();
        selected.sort_unstable();
        if selected != joints[0].moving_atoms {
            return Err(EvalError::InvalidInput(
                "chi subtree disagrees with the declared mobile sidechain atoms",
            ));
        }
        let pivot = coordinates[chi_path[1]];
        let geometry = MolecularKinematics::new(coordinates, pivot, joints)?;
        let mut seen = BTreeSet::new();
        for &(mobile, fixed) in strain_pairs {
            if fixed >= receptor.len()
                || selected.binary_search(&mobile).is_err()
                || selected.binary_search(&fixed).is_ok()
                || !seen.insert((mobile, fixed))
            {
                return Err(EvalError::InvalidInput(
                    "invalid or duplicate mobile–fixed strain pair",
                ));
            }
        }
        let sum: f64 = modes.iter().map(|m| m.frequency).sum();
        if !kt.is_finite() || kt < 0.0 || !sum.is_finite() || sum <= 0.0 {
            return Err(EvalError::InvalidInput(
                "invalid rotamer energy scale or frequencies",
            ));
        }
        let mut normalized_modes = modes.to_vec();
        for m in &mut normalized_modes {
            if m.center_radians.len() != reference_chis.len() || m.frequency <= 0.0 {
                return Err(EvalError::InvalidInput("invalid sidechain rotamer mode"));
            }
            m.frequency /= sum;
            for center in &mut m.center_radians {
                *center = wrap_angle_pi(*center)?;
            }
        }
        Ok(Self {
            profile,
            receptor,
            geometry,
            reference_chis,
            strain_pairs,
            modes: normalized_modes,
            kt,
            max_receptor_atom_id,
        })
    }

    fn apply_chis(&self, chi_radians: &[f64]) -> Result<(Vec<f64>, Pose, Vec<Vec3>), EvalError> {
        if chi_radians.len() != self.reference_chis.len() {
            return Err(EvalError::Dimension {
                expected: self.reference_chis.len(),
                actual: chi_radians.len(),
            });
        }
        let chis: Vec<_> = chi_radians
            .iter()
            .copied()
            .map(wrap_angle_pi)
            .collect::<Result<_, _>>()?;
        let mut pose = Pose::identity(chis.len());
        for ((offset, &angle), &reference) in pose
            .torsions
            .iter_mut()
            .zip(&chis)
            .zip(&self.reference_chis)
        {
            *offset = angle - reference;
        }
        let mut coords = vec![Vec3::ZERO; self.receptor.len()];
        self.geometry.apply_pose_reference(&pose, &mut coords)?;
        Ok((chis, pose, coords))
    }

    fn prior(&self, chis: &[f64]) -> (f64, [f64; 4]) {
        const KAPPA: f64 = 8.0;
        let mut sum = 0.0;
        let mut gradient = [0.0; 4];
        for mode in &self.modes {
            let mut slope = [0.0; 4];
            let mut log_kernel = 0.0;
            for (k, (&angle, &center)) in chis.iter().zip(&mode.center_radians).enumerate() {
                let (sin, cos) = (angle - center).sin_cos();
                log_kernel += KAPPA * (cos - 1.0);
                slope[k] = KAPPA * sin;
            }
            // At four chis the smallest possible kernel is exp(-64).
            let weight = mode.frequency * log_kernel.exp();
            sum += weight;
            for (g, s) in gradient.iter_mut().zip(slope) {
                *g += weight * s;
            }
        }
        (-self.kt * sum.ln(), gradient.map(|g| self.kt * (g / sum)))
    }
}

fn adjacency(count: usize, bonds: &[(usize, usize)]) -> Result<Vec<Vec<usize>>, EvalError> {
    let mut neighbors = vec![Vec::new(); count];
    for &(a, b) in bonds {
        if a >= count || b >= count || a == b || neighbors[a].contains(&b) {
            return Err(EvalError::InvalidInput(
                "invalid or duplicate sidechain bond",
            ));
        }
        neighbors[a].push(b);
        neighbors[b].push(a);
    }
    Ok(neighbors)
}

fn chi_joint(
    neighbors: &[Vec<usize>],
    parent: usize,
    child: usize,
) -> Result<TorsionJoint, EvalError> {
    let mut visited = BTreeSet::from([child]);
    let mut stack = vec![child];
    while let Some(i) = stack.pop() {
        for &j in &neighbors[i] {
            if j == parent {
                if i != child {
                    return Err(EvalError::InvalidInput("cyclic sidechain chi bond"));
                }
            } else if visited.insert(j) {
                stack.push(j);
            }
        }
    }
    visited.remove(&child);
    Ok(TorsionJoint {
        parent_atom: parent,
        child_atom: child,
        moving_atoms: visited.into_iter().collect(),
    })
}

fn absolute_chi(x: &[Vec3], q: &[usize]) -> Result<f64, EvalError> {
    let axis = (x[q[2]] - x[q[1]]).try_normalize(1e-6)?;
    let radial = |v: Vec3| (v - axis * axis.dot(v)).try_normalize(1e-9);
    let left = radial(x[q[0]] - x[q[1]])?;
    let right = radial(x[q[3]] - x[q[2]])?;
    Ok(axis.dot(left.cross(right)).atan2(left.dot(right)))
}

impl<'a> SidechainOracle<'a> {
    /// Validates the prepared pair list and builds the anchored chi chart for `vina` or
    /// `vinardo`. Strain scores mobile sidechain × fixed receptor atom pairs,
    /// omitting all 1–2, 1–3 and 1–4 pairs (variable mobile–mobile pairs
    /// within the sidechain are excluded in this baseline).
    ///
    /// The prior uses P = Σ_m w_m exp(8 Σ_k (cos(chi_k - center_mk) - 1)),
    /// with weights normalized over the supplied modes. This periodic
    /// product-von-Mises mixture uses a common dimensionless concentration
    /// of 8 and unit peak kernels (a chi-independent choice of energy zero).
    /// The statistical penalty is -kT ln(P), with caller-specified kT in
    /// kcal/mol. Centers are for fixed atom labels with period 2π (symmetric
    /// terminal chis such as ASP/GLU/PHE/TYR require π-mirrored modes, as
    /// emitted by `fd_chem::sidechains::rotamer_modes`). The width is an
    /// oracle parameter, independent of the tabulated ESDs.
    pub fn new(
        profile: &str,
        input: SidechainInput<'a>,
        modes: &[RotamerMode],
        kt: f64,
    ) -> Result<Self, EvalError> {
        let SidechainInput {
            receptor,
            mobile_atoms,
            strain_pairs,
            environment,
            bonds,
            chi_path,
        } = input;
        let sc = ValidatedSidechain::new(
            profile,
            SidechainSpec {
                receptor,
                mobile_atoms,
                strain_pairs,
                bonds,
                chi_path,
            },
            modes,
            kt,
        )?;
        let mut ids: BTreeSet<usize> = receptor.iter().map(|s| s.atom_index).collect();
        for site in environment {
            if !site.position.is_finite() {
                return Err(EvalError::NonFinite("sidechain site position"));
            }
            if !ids.insert(site.atom_index) {
                return Err(EvalError::InvalidInput(
                    "duplicate sidechain system atom identity",
                ));
            }
        }
        Ok(Self { sc, environment })
    }

    pub fn evaluate(&self, chi_radians: &[f64]) -> Result<SidechainEvaluation, EvalError> {
        let (chis, pose, coords) = self.sc.apply_chis(chi_radians)?;
        let site = |i: usize| TypedSite {
            position: coords[i],
            ..self.sc.receptor[i]
        };
        let mut interaction = 0.;
        let mut strain = 0.;
        let mut interaction_grad = vec![Vec3::ZERO; coords.len()];
        let mut strain_grad = vec![Vec3::ZERO; coords.len()];
        for &i in &self.sc.geometry.joints()[0].moving_atoms {
            for neighbor in self.environment {
                let pair = self.sc.profile.evaluate_pair(&site(i), neighbor)?;
                interaction += pair.energy;
                interaction_grad[i] = interaction_grad[i] + pair.gradient_left;
            }
        }
        for &(i, j) in self.sc.strain_pairs {
            let pair = self.sc.profile.evaluate_pair(&site(i), &site(j))?;
            strain += pair.energy;
            strain_grad[i] = strain_grad[i] + pair.gradient_left;
        }
        let project = |grad: &[Vec3]| {
            let mut result = vec![0.; pose.dof()];
            self.sc
                .geometry
                .project_gradient_reference(&pose, &coords, grad, &mut result)?;
            Ok::<_, EvalError>(result)
        };
        let di = project(&interaction_grad)?;
        let ds = project(&strain_grad)?;
        let (prior, dp) = self.sc.prior(&chis);
        let d_energy_d_chi = (0..chis.len())
            .map(|k| SidechainTerms::new(di[6 + k], ds[6 + k], dp[k]))
            .collect::<Result<_, _>>()?;
        Ok(SidechainEvaluation {
            energy: SidechainTerms::new(interaction, strain, prior)?,
            d_energy_d_chi,
        })
    }
}

/// Heavy XS-active site on a movable ligand referencing an atom index inside
/// [`JointSidechainInput::ligand_kinematics`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct JointLigandSite {
    pub atom_index: usize,
    pub site_type: ScorerSiteType,
}

/// Inputs for WS20 E20-06 continuous joint optimization of one flexible ligand and
/// one fixed-backbone receptor side chain.
pub struct JointSidechainInput<'a> {
    pub receptor: &'a [TypedSite],
    pub mobile_atoms: &'a [usize],
    pub strain_pairs: &'a [(usize, usize)],
    pub receptor_bonds: &'a [(usize, usize)],
    pub chi_path: &'a [usize],
    pub ligand_kinematics: &'a MolecularKinematics,
    pub ligand_sites: &'a [JointLigandSite],
    /// Pairs of offsets into `ligand_sites`, with the smaller offset first.
    pub ligand_intra_pairs: &'a [(usize, usize)],
    pub search_box: Option<SearchBox>,
}

/// One independent single-χ receptor side-chain group of
/// [`JointSidechainGroupsInput`]. Fields follow [`JointSidechainInput`]. The
/// `strain_pairs` partners must be fixed for every group; varying cross-group
/// mobile–mobile pairs are generated by the oracle.
#[derive(Clone, Copy, Debug)]
pub struct JointSidechainGroup<'a> {
    pub mobile_atoms: &'a [usize],
    pub strain_pairs: &'a [(usize, usize)],
    pub chi_path: &'a [usize],
    pub modes: &'a [RotamerMode],
}

/// Inputs for exactly two disjoint single-χ side-chain groups on one fixed
/// backbone, sharing one receptor and its complete heavy-atom bond graph.
/// Group order fixes the chi order of every evaluation, chart and gradient.
pub struct JointSidechainGroupsInput<'a> {
    pub receptor: &'a [TypedSite],
    pub receptor_bonds: &'a [(usize, usize)],
    pub groups: &'a [JointSidechainGroup<'a>],
    pub ligand_kinematics: &'a MolecularKinematics,
    pub ligand_sites: &'a [JointLigandSite],
    pub ligand_intra_pairs: &'a [(usize, usize)],
    pub search_box: Option<SearchBox>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct JointSidechainTerms {
    pub ligand_fixed_inter: f64,
    pub ligand_mobile_inter: f64,
    pub ligand_intra: f64,
    pub ligand_box_penalty: f64,
    /// Mobile–fixed receptor pair energy plus, for two groups, each varying
    /// cross-group mobile–mobile pair once. Within one single-chi group,
    /// mobile–mobile distances are constant and their energy is omitted.
    pub sidechain_strain: f64,
    pub sidechain_rotamer_prior: f64,
    pub total: f64,
}

impl JointSidechainTerms {
    fn from_parts(
        ligand_fixed_inter: f64,
        ligand_mobile_inter: f64,
        ligand_intra: f64,
        ligand_box_penalty: f64,
        sidechain_strain: f64,
        sidechain_rotamer_prior: f64,
    ) -> Result<Self, EvalError> {
        let total = ligand_fixed_inter
            + ligand_mobile_inter
            + ligand_intra
            + ligand_box_penalty
            + sidechain_strain
            + sidechain_rotamer_prior;
        if !total.is_finite() {
            return Err(EvalError::NonFinite("joint sidechain objective"));
        }
        Ok(Self {
            ligand_fixed_inter,
            ligand_mobile_inter,
            ligand_intra,
            ligand_box_penalty,
            sidechain_strain,
            sidechain_rotamer_prior,
            total,
        })
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct JointSidechainEvaluation {
    pub energy: JointSidechainTerms,
    pub d_energy_d_ligand_pose: Vec<f64>,
    pub d_energy_d_chi: Vec<f64>,
    pub ligand_coords: Vec<Vec3>,
    pub receptor_coords: Vec<Vec3>,
}

/// FP64 continuous direct objective coupling ligand SE(3)+torsions with one
/// single-chi receptor side chain on a fixed backbone, or with two disjoint
/// single-chi groups ([`Self::new_groups`]). Within a group, mobile–mobile
/// distances are constant. Cross-group mobile–mobile pairs vary and are scored
/// as strain. Multi-chi groups would need further terms and are rejected.
pub struct JointSidechainOracle<'a> {
    groups: Vec<ValidatedSidechain<'a>>,
    reference_chis: Vec<f64>,
    fixed_atoms: Vec<usize>,
    cross_pairs: Vec<(usize, usize)>,
    ligand_kinematics: &'a MolecularKinematics,
    ligand_sites: &'a [JointLigandSite],
    ligand_intra_pairs: &'a [(usize, usize)],
    search_box: Option<SearchBox>,
    ligand_id_base: usize,
}

impl<'a> JointSidechainOracle<'a> {
    pub fn new(
        profile: &str,
        input: JointSidechainInput<'a>,
        modes: &[RotamerMode],
        kt: f64,
    ) -> Result<Self, EvalError> {
        let sc = ValidatedSidechain::new(
            profile,
            SidechainSpec {
                receptor: input.receptor,
                mobile_atoms: input.mobile_atoms,
                strain_pairs: input.strain_pairs,
                bonds: input.receptor_bonds,
                chi_path: input.chi_path,
            },
            modes,
            kt,
        )?;
        if sc.reference_chis.len() > 1 {
            return Err(EvalError::InvalidInput(
                "joint sidechain optimization supports at most one chi",
            ));
        }
        Self::assemble(
            vec![sc],
            Vec::new(),
            input.ligand_kinematics,
            input.ligand_sites,
            input.ligand_intra_pairs,
            input.search_box,
        )
    }

    /// Two independent single-χ groups. Each group is validated like
    /// [`Self::new`] against the shared bond graph. Mobile sets must be
    /// disjoint, no χ path atom may be mobile in the other group, and strain
    /// partners must be globally fixed. The graph-cut check then rules out any
    /// bond that couples the two motions. Cross-group mobile–mobile pairs
    /// within three bonds are omitted; same-group pairs are constant and are
    /// never included. Chi order follows `groups`.
    pub fn new_groups(
        profile: &str,
        input: JointSidechainGroupsInput<'a>,
        kt: f64,
    ) -> Result<Self, EvalError> {
        if input.groups.len() != 2 {
            return Err(EvalError::InvalidInput(
                "joint sidechain groups require exactly two side chains",
            ));
        }
        let mut groups = Vec::with_capacity(2);
        for g in input.groups {
            let sc = ValidatedSidechain::new(
                profile,
                SidechainSpec {
                    receptor: input.receptor,
                    mobile_atoms: g.mobile_atoms,
                    strain_pairs: g.strain_pairs,
                    bonds: input.receptor_bonds,
                    chi_path: g.chi_path,
                },
                g.modes,
                kt,
            )?;
            if sc.reference_chis.len() != 1 {
                return Err(EvalError::InvalidInput(
                    "joint sidechain groups support exactly one chi each",
                ));
            }
            groups.push(sc);
        }
        let moving = |g: &ValidatedSidechain<'_>| g.geometry.joints()[0].moving_atoms.clone();
        let (mobile_a, mobile_b) = (moving(&groups[0]), moving(&groups[1]));
        let cross_overlap = |mobile: &[usize], chi_path: &[usize]| {
            chi_path.iter().any(|a| mobile.binary_search(a).is_ok())
        };
        if mobile_a.iter().any(|a| mobile_b.binary_search(a).is_ok())
            || cross_overlap(&mobile_b, input.groups[0].chi_path)
            || cross_overlap(&mobile_a, input.groups[1].chi_path)
        {
            return Err(EvalError::InvalidInput(
                "joint sidechain groups overlap in mobile atoms or anchors",
            ));
        }
        for (g, other) in [(0, &mobile_b), (1, &mobile_a)] {
            if input.groups[g]
                .strain_pairs
                .iter()
                .any(|&(_, fixed)| other.binary_search(&fixed).is_ok())
            {
                return Err(EvalError::InvalidInput(
                    "joint sidechain strain partner is mobile in the other group",
                ));
            }
        }
        let neighbors = adjacency(input.receptor.len(), input.receptor_bonds)?;
        let mut cross_pairs = Vec::new();
        for &a in &mobile_a {
            // Topological distance ≤ 3 marks 1–2, 1–3 and 1–4 neighbors.
            let mut near = BTreeSet::from([a]);
            let mut frontier = vec![a];
            for _ in 0..3 {
                let mut next = Vec::new();
                for i in frontier {
                    for &j in &neighbors[i] {
                        if near.insert(j) {
                            next.push(j);
                        }
                    }
                }
                frontier = next;
            }
            cross_pairs.extend(
                mobile_b
                    .iter()
                    .filter(|b| !near.contains(b))
                    .map(|&b| (a, b)),
            );
        }
        Self::assemble(
            groups,
            cross_pairs,
            input.ligand_kinematics,
            input.ligand_sites,
            input.ligand_intra_pairs,
            input.search_box,
        )
    }

    fn assemble(
        groups: Vec<ValidatedSidechain<'a>>,
        cross_pairs: Vec<(usize, usize)>,
        ligand_kinematics: &'a MolecularKinematics,
        ligand_sites: &'a [JointLigandSite],
        ligand_intra_pairs: &'a [(usize, usize)],
        search_box: Option<SearchBox>,
    ) -> Result<Self, EvalError> {
        let ligand_atoms = ligand_kinematics.reference_coords().len();
        let mut seen_ligand_atoms = BTreeSet::new();
        for site in ligand_sites {
            if site.atom_index >= ligand_atoms {
                return Err(EvalError::InvalidInput(
                    "joint sidechain ligand site index out of range",
                ));
            }
            if !seen_ligand_atoms.insert(site.atom_index) {
                return Err(EvalError::InvalidInput(
                    "duplicate joint sidechain ligand site atom",
                ));
            }
        }
        let mut seen_intra = BTreeSet::new();
        for &(a, b) in ligand_intra_pairs {
            if a >= ligand_sites.len()
                || b >= ligand_sites.len()
                || a >= b
                || !seen_intra.insert((a, b))
            {
                return Err(EvalError::InvalidInput(
                    "invalid or duplicate joint sidechain ligand intra pair",
                ));
            }
        }
        if let Some(search_box) = &search_box {
            search_box.validate()?;
        }
        let max_receptor_atom_id = groups[0].max_receptor_atom_id;
        let ligand_id_base = max_receptor_atom_id
            .checked_add(1)
            .and_then(|b| b.checked_add(ligand_atoms))
            .map(|_| max_receptor_atom_id + 1)
            .ok_or(EvalError::InvalidInput(
                "joint sidechain atom identifier space overflow",
            ))?;
        let reference_chis = groups
            .iter()
            .flat_map(|g| g.reference_chis.iter().copied())
            .collect();
        let fixed_atoms = (0..groups[0].receptor.len())
            .filter(|i| {
                groups.iter().all(|g| {
                    g.geometry.joints()[0]
                        .moving_atoms
                        .binary_search(i)
                        .is_err()
                })
            })
            .collect();
        Ok(Self {
            groups,
            reference_chis,
            fixed_atoms,
            cross_pairs,
            ligand_kinematics,
            ligand_sites,
            ligand_intra_pairs,
            search_box,
            ligand_id_base,
        })
    }

    pub fn ligand_dof(&self) -> usize {
        6 + self.ligand_kinematics.joints().len()
    }

    pub fn chi_count(&self) -> usize {
        self.reference_chis.len()
    }

    pub fn total_dof(&self) -> usize {
        self.ligand_dof() + self.chi_count()
    }

    pub fn reference_chis(&self) -> &[f64] {
        &self.reference_chis
    }

    pub fn evaluate(
        &self,
        ligand_pose: &Pose,
        chi_radians: &[f64],
    ) -> Result<JointSidechainEvaluation, EvalError> {
        ligand_pose.validate()?;
        if ligand_pose.torsions.len() != self.ligand_kinematics.joints().len() {
            return Err(EvalError::Dimension {
                expected: self.ligand_kinematics.joints().len(),
                actual: ligand_pose.torsions.len(),
            });
        }
        if chi_radians.len() != self.reference_chis.len() {
            return Err(EvalError::Dimension {
                expected: self.reference_chis.len(),
                actual: chi_radians.len(),
            });
        }
        let mut receptor_coords = Vec::new();
        let mut applied = Vec::with_capacity(self.groups.len());
        let mut offset = 0;
        for group in &self.groups {
            let n = group.reference_chis.len();
            let (chis, pose, coords) = group.apply_chis(&chi_radians[offset..offset + n])?;
            offset += n;
            if receptor_coords.is_empty() {
                receptor_coords = coords;
            } else {
                for &i in &group.geometry.joints()[0].moving_atoms {
                    receptor_coords[i] = coords[i];
                }
            }
            applied.push((chis, pose));
        }
        let receptor = self.groups[0].receptor;
        let profile = self.groups[0].profile;
        let ligand_atom_count = self.ligand_kinematics.reference_coords().len();
        let mut ligand_coords = vec![Vec3::ZERO; ligand_atom_count];
        self.ligand_kinematics
            .apply_pose(ligand_pose, &mut ligand_coords)?;

        let mut ligand_cart_grad = vec![Vec3::ZERO; ligand_atom_count];
        let mut rec_cart_grad = vec![Vec3::ZERO; receptor_coords.len()];
        let rec_site = |i: usize| TypedSite {
            position: receptor_coords[i],
            ..receptor[i]
        };
        let lig_site = |s: JointLigandSite| TypedSite {
            atom_index: self.ligand_id_base + s.atom_index,
            site_type: s.site_type,
            position: ligand_coords[s.atom_index],
        };

        let mut ligand_fixed_inter = 0.0;
        let mut ligand_mobile_inter = 0.0;
        let mut ligand_box_penalty = 0.0;
        for &site in self.ligand_sites {
            let left = lig_site(site);
            for &fixed_idx in &self.fixed_atoms {
                let pair = profile.evaluate_pair(&left, &rec_site(fixed_idx))?;
                ligand_fixed_inter += pair.energy;
                ligand_cart_grad[site.atom_index] =
                    ligand_cart_grad[site.atom_index] + pair.gradient_left;
            }
            for group in &self.groups {
                for &mobile_idx in &group.geometry.joints()[0].moving_atoms {
                    let pair = profile.evaluate_pair(&left, &rec_site(mobile_idx))?;
                    ligand_mobile_inter += pair.energy;
                    ligand_cart_grad[site.atom_index] =
                        ligand_cart_grad[site.atom_index] + pair.gradient_left;
                    rec_cart_grad[mobile_idx] = rec_cart_grad[mobile_idx] + pair.gradient_right;
                }
            }
            if let Some(search_box) = &self.search_box {
                let (penalty, grad) = search_box.penalty(left.position);
                ligand_box_penalty += penalty;
                ligand_cart_grad[site.atom_index] = ligand_cart_grad[site.atom_index] + grad;
            }
        }

        let mut ligand_intra = 0.0;
        for &(a, b) in self.ligand_intra_pairs {
            let sa = self.ligand_sites[a];
            let sb = self.ligand_sites[b];
            let pair = profile.evaluate_pair(&lig_site(sa), &lig_site(sb))?;
            ligand_intra += pair.energy;
            ligand_cart_grad[sa.atom_index] = ligand_cart_grad[sa.atom_index] + pair.gradient_left;
            ligand_cart_grad[sb.atom_index] = ligand_cart_grad[sb.atom_index] + pair.gradient_right;
        }

        let mut sidechain_strain = 0.0;
        for group in &self.groups {
            for &(mobile_idx, fixed_idx) in group.strain_pairs {
                let pair = profile.evaluate_pair(&rec_site(mobile_idx), &rec_site(fixed_idx))?;
                sidechain_strain += pair.energy;
                rec_cart_grad[mobile_idx] = rec_cart_grad[mobile_idx] + pair.gradient_left;
            }
        }
        for &(a, b) in &self.cross_pairs {
            let pair = profile.evaluate_pair(&rec_site(a), &rec_site(b))?;
            sidechain_strain += pair.energy;
            rec_cart_grad[a] = rec_cart_grad[a] + pair.gradient_left;
            rec_cart_grad[b] = rec_cart_grad[b] + pair.gradient_right;
        }

        let mut d_energy_d_ligand_pose = vec![0.0; ligand_pose.dof()];
        self.ligand_kinematics.project_gradient(
            ligand_pose,
            &ligand_coords,
            &ligand_cart_grad,
            &mut d_energy_d_ligand_pose,
        )?;
        let mut sidechain_rotamer_prior = 0.0;
        let mut d_energy_d_chi = Vec::with_capacity(self.reference_chis.len());
        for (group, (chis, sc_pose)) in self.groups.iter().zip(&applied) {
            let mut sc_tangent = vec![0.0; sc_pose.dof()];
            group.geometry.project_gradient_reference(
                sc_pose,
                &receptor_coords,
                &rec_cart_grad,
                &mut sc_tangent,
            )?;
            let (prior, dp) = group.prior(chis);
            sidechain_rotamer_prior += prior;
            d_energy_d_chi.extend((0..chis.len()).map(|k| sc_tangent[6 + k] + dp[k]));
        }
        if !d_energy_d_ligand_pose.iter().all(|v| v.is_finite())
            || !d_energy_d_chi.iter().all(|v| v.is_finite())
        {
            return Err(EvalError::NonFinite("joint sidechain derivative"));
        }

        Ok(JointSidechainEvaluation {
            energy: JointSidechainTerms::from_parts(
                ligand_fixed_inter,
                ligand_mobile_inter,
                ligand_intra,
                ligand_box_penalty,
                sidechain_strain,
                sidechain_rotamer_prior,
            )?,
            d_energy_d_ligand_pose,
            d_energy_d_chi,
            ligand_coords,
            receptor_coords,
        })
    }
}

/// Fixed-chart Euclidean objective over `[delta_t, phi, eta_lig..., delta_chi...]` for
/// continuous joint ligand + flexible side-chain local optimization (`E20-06`).
pub struct JointSidechainChart<'a> {
    oracle: &'a JointSidechainOracle<'a>,
    ligand_chart: LocalChart,
    base_chis: Vec<f64>,
}

impl<'a> JointSidechainChart<'a> {
    pub fn new(
        oracle: &'a JointSidechainOracle<'a>,
        base_ligand_pose: Pose,
        base_chis: Vec<f64>,
    ) -> Result<Self, EvalError> {
        let ligand_chart = LocalChart::new(base_ligand_pose)?;
        if ligand_chart.dimension() != oracle.ligand_dof() {
            return Err(EvalError::Dimension {
                expected: oracle.ligand_dof(),
                actual: ligand_chart.dimension(),
            });
        }
        if base_chis.len() != oracle.chi_count() {
            return Err(EvalError::Dimension {
                expected: oracle.chi_count(),
                actual: base_chis.len(),
            });
        }
        let wrapped_chis = base_chis
            .into_iter()
            .map(wrap_angle_pi)
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            oracle,
            ligand_chart,
            base_chis: wrapped_chis,
        })
    }

    pub fn decode(&self, point: &[f64]) -> Result<(Pose, Vec<f64>), EvalError> {
        if point.len() != self.dimension() {
            return Err(EvalError::Dimension {
                expected: self.dimension(),
                actual: point.len(),
            });
        }
        if !point.iter().all(|v| v.is_finite()) {
            return Err(EvalError::NonFinite("joint sidechain point"));
        }
        let lig_dof = self.ligand_chart.dimension();
        let ligand_pose = self.ligand_chart.pose_at(&point[..lig_dof])?;
        let chis = self
            .base_chis
            .iter()
            .zip(&point[lig_dof..])
            .map(|(&base, &delta)| wrap_angle_pi(base + delta))
            .collect::<Result<Vec<_>, _>>()?;
        Ok((ligand_pose, chis))
    }
}

impl Objective for JointSidechainChart<'_> {
    fn dimension(&self) -> usize {
        self.oracle.total_dof()
    }

    fn evaluate(&self, point: &[f64], gradient: &mut [f64]) -> Result<f64, EvalError> {
        validate_buffers(point, gradient, self.dimension())?;
        let (ligand_pose, chis) = self.decode(point)?;
        let eval = self.oracle.evaluate(&ligand_pose, &chis)?;
        let lig_dof = self.ligand_chart.dimension();
        self.ligand_chart.pullback_gradient(
            &point[..lig_dof],
            &eval.d_energy_d_ligand_pose,
            &mut gradient[..lig_dof],
        )?;
        gradient[lig_dof..].copy_from_slice(&eval.d_energy_d_chi);
        Ok(eval.energy.total)
    }
}
