//! FP64 direct objective for one fixed-backbone, fixed-chemical-state sidechain.
//! Input atom names, XS types, covalent bonds and chi definitions come from
//! prepared chemistry. Coordinates are in Å and absolute, signed chis in radians.
//! The oracle evaluates only mobile–environment and mobile–fixed receptor pairs.
//! Mobile–mobile terms and fixed receptor–ligand constants are outside its objective.

use crate::profiles::TypedSite;
use crate::{profile_for, ScorerProfile, ScoringProfileId};
use fd_core::{wrap_angle_pi, EvalError, MolecularKinematics, Pose, TorsionJoint, Vec3};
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
    profile: &'static ScorerProfile,
    receptor: &'a [TypedSite],
    environment: &'a [TypedSite],
    geometry: MolecularKinematics,
    reference_chis: Vec<f64>,
    strain_pairs: Vec<(usize, usize)>,
    modes: Vec<RotamerMode>,
    kt: f64,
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

fn strain_pairs(neighbors: &[Vec<usize>], joints: &[TorsionJoint]) -> Vec<(usize, usize)> {
    let mobile = &joints[0].moving_atoms;
    let mut pairs = Vec::new();
    for &i in mobile {
        let mut distance = vec![usize::MAX; neighbors.len()];
        distance[i] = 0;
        let mut queue = std::collections::VecDeque::from([i]);
        while let Some(a) = queue.pop_front() {
            if distance[a] == 3 {
                break;
            }
            for &b in &neighbors[a] {
                if distance[b] == usize::MAX {
                    distance[b] = distance[a] + 1;
                    queue.push_back(b);
                }
            }
        }
        for (j, depth) in distance.into_iter().enumerate() {
            if depth <= 2 || mobile.binary_search(&j).is_ok() {
                continue;
            }
            // j is fixed. A chi can change this distance only if it moves i
            // and j is off that chi's axis. This is topological rigidity.
            if depth == 3
                && !joints.iter().any(|chi| {
                    chi.moving_atoms.binary_search(&i).is_ok()
                        && j != chi.parent_atom
                        && j != chi.child_atom
                })
            {
                continue;
            }
            pairs.push((i, j));
        }
    }
    pairs
}

impl<'a> SidechainOracle<'a> {
    /// Builds the immutable pair list and anchored chi chart for `vina` or
    /// `vinardo`. Strain scores mobile sidechain × fixed receptor atom pairs,
    /// omitting 1–2, 1–3 and rigid 1–4 pairs (variable mobile–mobile pairs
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
        let profile = profile_for(match profile {
            "vina" => ScoringProfileId::Vina,
            "vinardo" => ScoringProfileId::Vinardo,
            _ => {
                return Err(EvalError::InvalidInput(
                    "unsupported sidechain scoring profile",
                ))
            }
        });
        let SidechainInput {
            receptor,
            mobile_atoms,
            environment,
            bonds,
            chi_path,
        } = input;
        let mut ids = BTreeSet::new();
        for site in receptor.iter().chain(environment) {
            if !site.position.is_finite() {
                return Err(EvalError::NonFinite("sidechain site position"));
            }
            if !ids.insert(site.atom_index) {
                return Err(EvalError::InvalidInput(
                    "duplicate sidechain system atom identity",
                ));
            }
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
        let strain_pairs = strain_pairs(&neighbors, geometry.joints());
        let sum: f64 = modes.iter().map(|m| m.frequency).sum();
        if !kt.is_finite() || kt < 0.0 || !sum.is_finite() || sum <= 0.0 {
            return Err(EvalError::InvalidInput(
                "invalid rotamer energy scale or frequencies",
            ));
        }
        let mut modes = modes.to_vec();
        for m in &mut modes {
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
            environment,
            geometry,
            reference_chis,
            strain_pairs,
            modes,
            kt,
        })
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

    pub fn evaluate(&self, chi_radians: &[f64]) -> Result<SidechainEvaluation, EvalError> {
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
        let site = |i: usize| TypedSite {
            position: coords[i],
            ..self.receptor[i]
        };
        let mut interaction = 0.;
        let mut strain = 0.;
        let mut interaction_grad = vec![Vec3::ZERO; coords.len()];
        let mut strain_grad = vec![Vec3::ZERO; coords.len()];
        for &i in &self.geometry.joints()[0].moving_atoms {
            for neighbor in self.environment {
                let pair = self.profile.evaluate_pair(&site(i), neighbor)?;
                interaction += pair.energy;
                interaction_grad[i] = interaction_grad[i] + pair.gradient_left;
            }
        }
        for &(i, j) in &self.strain_pairs {
            let pair = self.profile.evaluate_pair(&site(i), &site(j))?;
            strain += pair.energy;
            strain_grad[i] = strain_grad[i] + pair.gradient_left;
        }
        let project = |grad: &[Vec3]| {
            let mut result = vec![0.; pose.dof()];
            self.geometry
                .project_gradient_reference(&pose, &coords, grad, &mut result)?;
            Ok::<_, EvalError>(result)
        };
        let di = project(&interaction_grad)?;
        let ds = project(&strain_grad)?;
        let (prior, dp) = self.prior(&chis);
        let d_energy_d_chi = (0..chis.len())
            .map(|k| SidechainTerms::new(di[6 + k], ds[6 + k], dp[k]))
            .collect::<Result<_, _>>()?;
        Ok(SidechainEvaluation {
            energy: SidechainTerms::new(interaction, strain, prior)?,
            d_energy_d_chi,
        })
    }
}
