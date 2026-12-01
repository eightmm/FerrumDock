//! CPU molecular objective over explicit interaction lists.
//!
//! `search_objective = intermolecular + intramolecular + box_penalty +
//! constraint_penalty`, each reported separately in kcal/mol. The receptor is
//! rigid. This crate does not derive chemistry: the caller supplies typed sites
//! and the complete intramolecular pair list.
//!
//! Direct mode evaluates analytic pairs at the actual atom positions, also
//! outside the search box. A zero center distance in any evaluated pair is an
//! [`EvalError::SingularGeometry`] error and is never regularized.

use crate::profiles::{profile_for, ScorerSiteType};
use crate::{AtomSite, ReceptorGrid, ScoringProfileId, VinaPairScorer, VinaWeights};
use fd_core::{
    validate_buffers, EvalError, LocalChart, MolecularKinematics, Objective, Pose, Vec3,
};
use std::collections::BTreeSet;

/// Number of ordinary Vina XS probe types.
pub const XS_TYPE_COUNT: usize = 19;

/// `(radius_angstrom, hydrophobic, donor, acceptor)` by XS type ID under the
/// **Vina** profile, in the order of `fd_chem::XsAtomType::ALL` (`C_H` first,
/// `Met_D` last). A test in `fd-chem` checks the two registries against each
/// other. Use [`probe_parameters_for_profile`] for another profile.
pub const XS_PROBE_PARAMETERS: [(f64, bool, bool, bool); XS_TYPE_COUNT] = [
    (1.9, true, false, false),  // C_H
    (1.9, false, false, false), // C_P
    (1.8, false, false, false), // N_P
    (1.8, false, true, false),  // N_D
    (1.8, false, false, true),  // N_A
    (1.8, false, true, true),   // N_DA
    (1.7, false, false, false), // O_P
    (1.7, false, true, false),  // O_D
    (1.7, false, false, true),  // O_A
    (1.7, false, true, true),   // O_DA
    (2.0, false, false, false), // S_P
    (2.1, false, false, false), // P_P
    (1.5, true, false, false),  // F_H
    (1.8, true, false, false),  // Cl_H
    (2.0, true, false, false),  // Br_H
    (2.2, true, false, false),  // I_H
    (2.2, false, false, false), // Si
    (2.3, false, false, false), // At
    (1.2, false, true, false),  // Met_D
];

/// The XS probe table of `profile`: `(radius_angstrom, hydrophobic, donor,
/// acceptor)` by XS type ID. Radii come from the profile; flags are
/// profile-independent. For `Vina` this equals [`XS_PROBE_PARAMETERS`].
pub fn probe_parameters_for_profile(
    profile: ScoringProfileId,
) -> [(f64, bool, bool, bool); XS_TYPE_COUNT] {
    let profile = profile_for(profile);
    ScorerSiteType::ALL.map(|site| {
        (
            profile.radius_angstrom(site),
            site.hydrophobic(),
            site.donor(),
            site.acceptor(),
        )
    })
}

/// Radius of the XS type with ID `index` under `profile`; `None` if the ID is
/// out of range.
pub fn xs_probe_radius(profile: ScoringProfileId, index: usize) -> Option<f64> {
    ScorerSiteType::ALL
        .get(index)
        .map(|&site| profile_for(profile).radius_angstrom(site))
}

/// An XS-typed atom without a position.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct XsSiteTemplate {
    /// Index in the original prepared molecule.
    pub atom_index: usize,
    /// Index into [`XS_PROBE_PARAMETERS`].
    pub xs_type_id: u8,
    pub radius_angstrom: f64,
    pub hydrophobic: bool,
    pub donor: bool,
    pub acceptor: bool,
}

impl XsSiteTemplate {
    /// The registered template of one XS type under the Vina profile.
    pub fn from_type_id(atom_index: usize, xs_type_id: u8) -> Result<Self, EvalError> {
        Self::from_type_id_with_profile(atom_index, xs_type_id, ScoringProfileId::Vina)
    }

    /// The registered template of one XS type with the radius of `profile`.
    pub fn from_type_id_with_profile(
        atom_index: usize,
        xs_type_id: u8,
        profile: ScoringProfileId,
    ) -> Result<Self, EvalError> {
        let &(radius_angstrom, hydrophobic, donor, acceptor) =
            probe_parameters_for_profile(profile)
                .get(usize::from(xs_type_id))
                .ok_or(EvalError::InvalidInput("unknown XS type ID"))?;
        Ok(Self {
            atom_index,
            xs_type_id,
            radius_angstrom,
            hydrophobic,
            donor,
            acceptor,
        })
    }

    pub fn site_at(&self, position: Vec3) -> AtomSite {
        AtomSite {
            position,
            radius_angstrom: self.radius_angstrom,
            hydrophobic: self.hydrophobic,
            donor: self.donor,
            acceptor: self.acceptor,
        }
    }

    /// Parameters must equal the registry, otherwise grid and direct scoring
    /// would silently describe different atoms.
    fn validate(&self, profile: ScoringProfileId) -> Result<(), EvalError> {
        if *self != Self::from_type_id_with_profile(self.atom_index, self.xs_type_id, profile)? {
            return Err(EvalError::InvalidInput(
                "XS site parameters disagree with their XS type ID",
            ));
        }
        Ok(())
    }
}

/// Axis-aligned search region with a one-sided harmonic penalty.
///
/// Per axis, `delta = x - clamp(x, min, max)`, the energy is
/// `0.5 * k * sum delta^2` and its derivative is `k * delta`. It is applied to
/// each XS-active ligand atom center; hydrogens are not penalized.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SearchBox {
    pub center: Vec3,
    /// Full edge lengths in angstroms.
    pub size: Vec3,
    /// kcal/(mol angstrom^2).
    pub penalty_stiffness: f64,
}

impl SearchBox {
    pub const DEFAULT_PENALTY_STIFFNESS: f64 = 1000.0;

    /// A validated box with the default penalty stiffness.
    pub fn new(center: Vec3, size: Vec3) -> Result<Self, EvalError> {
        let search_box = Self {
            center,
            size,
            penalty_stiffness: Self::DEFAULT_PENALTY_STIFFNESS,
        };
        search_box.validate()?;
        Ok(search_box)
    }

    pub fn validate(&self) -> Result<(), EvalError> {
        if !self.center.is_finite() || !self.size.is_finite() {
            return Err(EvalError::NonFinite("search box"));
        }
        if self.size.x <= 0.0 || self.size.y <= 0.0 || self.size.z <= 0.0 {
            return Err(EvalError::InvalidInput(
                "search box size must be positive on every axis",
            ));
        }
        if !self.penalty_stiffness.is_finite() || self.penalty_stiffness < 0.0 {
            return Err(EvalError::InvalidInput(
                "box penalty stiffness must be finite and non-negative",
            ));
        }
        if !self.min_corner().is_finite() || !self.max_corner().is_finite() {
            return Err(EvalError::NonFinite("search box corners"));
        }
        Ok(())
    }

    pub fn min_corner(&self) -> Vec3 {
        self.center - self.size * 0.5
    }

    pub fn max_corner(&self) -> Vec3 {
        self.center + self.size * 0.5
    }

    /// The nearest point of the box. The box and finiteness of `x` must have
    /// been validated.
    pub fn clamp(&self, x: Vec3) -> Vec3 {
        let (low, high) = (self.min_corner(), self.max_corner());
        Vec3::new(
            x.x.max(low.x).min(high.x),
            x.y.max(low.y).min(high.y),
            x.z.max(low.z).min(high.z),
        )
    }

    /// Penalty energy and its Cartesian derivative at `x`.
    pub fn penalty(&self, x: Vec3) -> (f64, Vec3) {
        let delta = x - self.clamp(x);
        (
            0.5 * self.penalty_stiffness * delta.norm_sq(),
            delta * self.penalty_stiffness,
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EvaluationMode {
    /// Analytic receptor-ligand pairs.
    Direct,
    /// Trilinearly interpolated receptor grid; intramolecular pairs stay analytic.
    Grid,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EnergyBreakdown {
    pub intermolecular: f64,
    pub intramolecular: f64,
    pub box_penalty: f64,
    /// No constraint terms exist yet, so evaluators report zero.
    pub constraint_penalty: f64,
    pub search_objective: f64,
    pub evaluation_mode: EvaluationMode,
}

#[derive(Clone, Debug, PartialEq)]
pub struct MolecularEvaluation {
    pub breakdown: EnergyBreakdown,
    /// All ligand atoms in prepared order, hydrogens included.
    pub atom_coords: Vec<Vec3>,
    /// Derivatives (not forces) of the search objective; zero for atoms without
    /// an XS site.
    pub atom_gradients: Vec<Vec3>,
    /// Derivative with respect to the [`Pose::retract`] increment at zero.
    pub param_gradient: Vec<f64>,
}

/// A rigid receptor, a flexible ligand and their explicit interaction lists.
#[derive(Clone, Debug)]
pub struct MolecularSystem {
    pub receptor_sites: Vec<(Vec3, XsSiteTemplate)>,
    /// XS-active ligand atoms only.
    pub ligand_sites: Vec<XsSiteTemplate>,
    /// Interacting index pairs `(a, b)`, `a < b`, into `ligand_sites`.
    pub intra_pairs: Vec<(usize, usize)>,
    /// Covers every ligand atom, including hydrogens.
    pub kinematics: MolecularKinematics,
    /// Weights must be the profile's pinned weights unless the profile is
    /// `Vina`, whose weights remain freely adjustable.
    pub scorer: VinaPairScorer,
    pub search_box: SearchBox,
}

impl MolecularSystem {
    /// Profile carried by the scorer.
    pub fn scoring_profile(&self) -> ScoringProfileId {
        self.scorer.profile()
    }

    /// Check indices, uniqueness, site parameters, weights and the box. Fields
    /// are public, so every evaluation repeats this check.
    pub fn validate(&self) -> Result<(), EvalError> {
        self.search_box.validate()?;
        self.scorer.validate_weights()?;
        if self.scoring_profile() != ScoringProfileId::Vina
            && self.scorer.weights
                != VinaWeights::from(profile_for(self.scoring_profile()).weights())
        {
            return Err(EvalError::InvalidInput(
                "scorer weights disagree with the pinned weights of the scoring profile",
            ));
        }
        if self.receptor_sites.is_empty() || self.ligand_sites.is_empty() {
            return Err(EvalError::InvalidInput(
                "receptor and ligand each need at least one XS site",
            ));
        }
        for (position, site) in &self.receptor_sites {
            if !position.is_finite() {
                return Err(EvalError::NonFinite("receptor coordinates"));
            }
            site.validate(self.scoring_profile())?;
        }
        let mut atoms = BTreeSet::new();
        for site in &self.ligand_sites {
            site.validate(self.scoring_profile())?;
            if site.atom_index >= self.kinematics.reference_coords().len()
                || !atoms.insert(site.atom_index)
            {
                return Err(EvalError::InvalidInput(
                    "ligand site atom indices must be unique and in range",
                ));
            }
        }
        let mut pairs = BTreeSet::new();
        for &(a, b) in &self.intra_pairs {
            if a >= b || b >= self.ligand_sites.len() || !pairs.insert((a, b)) {
                return Err(EvalError::InvalidInput(
                    "intramolecular pairs must be unique, in range and ordered a < b",
                ));
            }
        }
        Ok(())
    }

    /// Objective with analytic receptor-ligand pairs.
    pub fn evaluate_direct(&self, pose: &Pose) -> Result<MolecularEvaluation, EvalError> {
        self.evaluate_with(pose, EvaluationMode::Direct, |ligand, position| {
            let left = ligand.site_at(position);
            let mut energy = 0.0;
            let mut gradient = Vec3::ZERO;
            for (receptor_position, receptor) in &self.receptor_sites {
                let pair = self.scorer.evaluate_profile_pair(
                    self.scoring_profile(),
                    &left,
                    &receptor.site_at(*receptor_position),
                )?;
                energy += pair.energy;
                gradient = gradient + pair.gradient_left;
            }
            let (box_energy, box_gradient) = self.search_box.penalty(position);
            Ok(SiteEnergy {
                intermolecular: energy,
                box_penalty: box_energy,
                gradient: gradient + box_gradient,
            })
        })
    }

    /// Objective with receptor-ligand energy and box penalty from `grid`, which
    /// must have been built for this receptor, scorer and search box.
    pub fn evaluate_grid(
        &self,
        grid: &ReceptorGrid,
        pose: &Pose,
    ) -> Result<MolecularEvaluation, EvalError> {
        grid.check_matches(self)?;
        self.evaluate_with(pose, EvaluationMode::Grid, |ligand, position| {
            grid.sample(ligand.xs_type_id, position)
        })
    }

    fn evaluate_with(
        &self,
        pose: &Pose,
        evaluation_mode: EvaluationMode,
        external: impl Fn(&XsSiteTemplate, Vec3) -> Result<SiteEnergy, EvalError>,
    ) -> Result<MolecularEvaluation, EvalError> {
        self.validate()?;
        let atom_count = self.kinematics.reference_coords().len();
        let mut atom_coords = vec![Vec3::ZERO; atom_count];
        self.kinematics.apply_pose(pose, &mut atom_coords)?;
        let mut atom_gradients = vec![Vec3::ZERO; atom_count];

        let mut intermolecular = 0.0;
        let mut box_penalty = 0.0;
        for ligand in &self.ligand_sites {
            let atom = ligand.atom_index;
            let value = external(ligand, atom_coords[atom])?;
            intermolecular += value.intermolecular;
            box_penalty += value.box_penalty;
            atom_gradients[atom] = atom_gradients[atom] + value.gradient;
        }

        let mut intramolecular = 0.0;
        for &(a, b) in &self.intra_pairs {
            let (left, right) = (&self.ligand_sites[a], &self.ligand_sites[b]);
            let pair = self.scorer.evaluate_profile_pair(
                self.scoring_profile(),
                &left.site_at(atom_coords[left.atom_index]),
                &right.site_at(atom_coords[right.atom_index]),
            )?;
            intramolecular += pair.energy;
            atom_gradients[left.atom_index] = atom_gradients[left.atom_index] + pair.gradient_left;
            atom_gradients[right.atom_index] =
                atom_gradients[right.atom_index] + pair.gradient_right;
        }

        let constraint_penalty = 0.0;
        let search_objective = intermolecular + intramolecular + box_penalty + constraint_penalty;
        if !search_objective.is_finite() {
            return Err(EvalError::NonFinite("molecular objective"));
        }
        let mut param_gradient = vec![0.0; pose.dof()];
        self.kinematics.project_gradient(
            pose,
            &atom_coords,
            &atom_gradients,
            &mut param_gradient,
        )?;
        Ok(MolecularEvaluation {
            breakdown: EnergyBreakdown {
                intermolecular,
                intramolecular,
                box_penalty,
                constraint_penalty,
                search_objective,
                evaluation_mode,
            },
            atom_coords,
            atom_gradients,
            param_gradient,
        })
    }
}

/// External (non-intramolecular) contribution of one ligand site.
pub(crate) struct SiteEnergy {
    pub(crate) intermolecular: f64,
    pub(crate) box_penalty: f64,
    pub(crate) gradient: Vec3,
}

/// The search objective as a function on poses.
///
/// This is deliberately not [`fd_core::Objective`]: the gradient is the
/// derivative with respect to a [`Pose::retract`] increment at zero, which is
/// not the gradient of a fixed Euclidean rotation chart away from zero. Use
/// [`FixedChartObjective`] with Euclidean optimizers.
#[derive(Clone, Copy, Debug)]
pub struct PoseObjective<'a> {
    system: &'a MolecularSystem,
    grid: Option<&'a ReceptorGrid>,
}

impl<'a> PoseObjective<'a> {
    pub fn direct(system: &'a MolecularSystem) -> Self {
        Self { system, grid: None }
    }

    pub fn grid(system: &'a MolecularSystem, grid: &'a ReceptorGrid) -> Self {
        Self {
            system,
            grid: Some(grid),
        }
    }

    pub fn dimension(&self) -> usize {
        6 + self.system.kinematics.joints().len()
    }

    /// Overwrite `gradient` and return the search objective. `gradient` is left
    /// unchanged on error.
    pub fn evaluate_pose(&self, pose: &Pose, gradient: &mut [f64]) -> Result<f64, EvalError> {
        if gradient.len() != self.dimension() {
            return Err(EvalError::Dimension {
                expected: self.dimension(),
                actual: gradient.len(),
            });
        }
        let evaluation = match self.grid {
            Some(grid) => self.system.evaluate_grid(grid, pose)?,
            None => self.system.evaluate_direct(pose)?,
        };
        gradient.copy_from_slice(&evaluation.param_gradient);
        Ok(evaluation.breakdown.search_objective)
    }

    pub fn retract(&self, pose: &Pose, delta: &[f64]) -> Result<Pose, EvalError> {
        pose.retract(delta)
    }
}

/// The search objective in the fixed coordinates of a [`LocalChart`], usable
/// with Euclidean optimizers. One chart lasts for one local solve: the base is
/// never moved, so optimizer history needs no transport.
///
/// Points have the layout `[delta_t (angstrom), phi (radian), eta (radian)]`
/// documented on [`LocalChart`]. `||phi|| >= pi` is [`EvalError::OutOfDomain`],
/// which the `fd-optim` line searches treat as a rejected trial. The value is
/// the search objective, including the box penalty; it is not a reported score.
#[derive(Clone, Debug)]
pub struct FixedChartObjective<'a> {
    objective: PoseObjective<'a>,
    chart: LocalChart,
}

impl<'a> FixedChartObjective<'a> {
    /// Analytic receptor-ligand pairs around `base`.
    pub fn direct(system: &'a MolecularSystem, base: Pose) -> Result<Self, EvalError> {
        Self::new(PoseObjective::direct(system), base)
    }

    /// Interpolated receptor-ligand energy around `base`.
    pub fn grid(
        system: &'a MolecularSystem,
        grid: &'a ReceptorGrid,
        base: Pose,
    ) -> Result<Self, EvalError> {
        grid.check_matches(system)?;
        Self::new(PoseObjective::grid(system, grid), base)
    }

    fn new(objective: PoseObjective<'a>, base: Pose) -> Result<Self, EvalError> {
        let chart = LocalChart::new(base)?;
        if chart.dimension() != objective.dimension() {
            return Err(EvalError::Dimension {
                expected: objective.dimension(),
                actual: chart.dimension(),
            });
        }
        Ok(Self { objective, chart })
    }

    pub fn chart(&self) -> &LocalChart {
        &self.chart
    }
}

impl Objective for FixedChartObjective<'_> {
    fn dimension(&self) -> usize {
        self.chart.dimension()
    }

    fn evaluate(&self, point: &[f64], gradient: &mut [f64]) -> Result<f64, EvalError> {
        validate_buffers(point, gradient, self.dimension())?;
        let pose = self.chart.pose_at(point)?;
        let mut tangent = vec![0.0; self.dimension()];
        let energy = self.objective.evaluate_pose(&pose, &mut tangent)?;
        self.chart.pullback_gradient(point, &tangent, gradient)?;
        Ok(energy)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn system() -> MolecularSystem {
        let carbon = |index| XsSiteTemplate::from_type_id(index, 0).unwrap();
        MolecularSystem {
            receptor_sites: vec![(Vec3::new(0.0, 4.0, 0.0), carbon(0))],
            ligand_sites: vec![carbon(0), carbon(1)],
            intra_pairs: vec![(0, 1)],
            kinematics: MolecularKinematics::new(
                vec![Vec3::ZERO, Vec3::new(4.2, 0.0, 0.0)],
                Vec3::new(2.1, 0.0, 0.0),
                vec![],
            )
            .unwrap(),
            scorer: VinaPairScorer::default(),
            search_box: SearchBox::new(Vec3::ZERO, Vec3::new(4.0, 6.0, 6.0)).unwrap(),
        }
    }

    #[test]
    fn terms_are_separated_and_sum_to_the_objective() {
        let system = system();
        let value = system.evaluate_direct(&Pose::identity(0)).unwrap();
        let b = value.breakdown;
        // The second atom is 2.2 A beyond the +x face.
        assert!((b.box_penalty - 500.0 * 2.2 * 2.2).abs() < 1e-9);
        let scorer = VinaPairScorer::default();
        let site = |x| system.ligand_sites[0].site_at(x);
        let receptor = site(Vec3::new(0.0, 4.0, 0.0));
        let first = site(Vec3::ZERO);
        let second = site(Vec3::new(4.2, 0.0, 0.0));
        let inter = scorer.evaluate(&first, &receptor).unwrap().energy
            + scorer.evaluate(&second, &receptor).unwrap().energy;
        assert!((b.intermolecular - inter).abs() < 1e-12);
        assert_eq!(
            b.intramolecular,
            scorer.evaluate(&first, &second).unwrap().energy
        );
        assert_eq!(
            b.search_objective,
            b.intermolecular + b.intramolecular + b.box_penalty
        );
        assert_eq!(b.evaluation_mode, EvaluationMode::Direct);

        let objective = PoseObjective::direct(&system);
        let mut gradient = vec![0.0; objective.dimension()];
        let energy = objective
            .evaluate_pose(&Pose::identity(0), &mut gradient)
            .unwrap();
        assert_eq!(energy, b.search_objective);
        assert_eq!(gradient, value.param_gradient);
        assert!(objective
            .evaluate_pose(&Pose::identity(0), &mut [0.0])
            .is_err());
    }

    #[test]
    fn invalid_lists_boxes_and_templates_are_rejected() {
        for pairs in [vec![(1, 0)], vec![(0, 0)], vec![(0, 2)], vec![(0, 1); 2]] {
            let mut bad = system();
            bad.intra_pairs = pairs;
            assert!(bad.validate().is_err());
        }
        let mut bad = system();
        bad.ligand_sites[1].atom_index = 0;
        assert!(bad.validate().is_err());
        let mut bad = system();
        bad.ligand_sites[1].radius_angstrom = 1.5;
        assert!(bad.validate().is_err());
        assert!(XsSiteTemplate::from_type_id(0, XS_TYPE_COUNT as u8).is_err());
        for size in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(SearchBox::new(Vec3::ZERO, Vec3::new(size, 1.0, 1.0)).is_err());
        }
        let mut bad = system();
        bad.search_box.penalty_stiffness = -1.0;
        assert!(bad.evaluate_direct(&Pose::identity(0)).is_err());
    }
}
