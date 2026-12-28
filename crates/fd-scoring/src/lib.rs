//! Analytic f64 Vina and Vinardo pair terms, rigid-receptor grids, molecular
//! objectives, and Vina-form score reporting.
//!
//! This is **not** Vina/GNINA scoring parity: energies use analytic pair terms
//! rather than upstream spline tables, and chemical perception/preparation are
//! not implemented here (`fd-chem` imports externally prepared molecules with
//! declared covalent graphs and assigns XS types; `fd-scoring` consumes already
//! typed sites and explicit intramolecular pair lists).
//! The functional forms and default weights are documented in AutoDock Vina:
//! <https://github.com/forlilab/AutoDock-Vina/blob/bb64e5e26b520569a86360d69248069b5e665b3f/src/lib/potentials.h>
//! and `src/lib/vina.h`. This code independently implements those equations.

#![forbid(unsafe_code)]

pub mod ad4;
pub mod ad4_grid;
pub mod ad4_map;
pub mod ad4_pose;
pub mod bonded;
mod cpu_budget;
pub mod custom;
pub mod empirical;
pub mod ferrumscore;
pub mod grid;
pub mod grid_binning;
pub mod hbond_competition;
pub mod interaction_fingerprint;
pub mod molecular;
pub mod oracle;
pub mod pocket_detection;
pub mod profiles;
pub mod reporting;
pub mod restraints;
pub mod sidechain;
pub mod vina127;

pub use ad4_grid::{Ad4GridEvaluation, Ad4ReceptorGrid};
pub use cpu_budget::{
    default_cpu_thread_budget, default_cpu_threads, CpuThreadBudget, CpuThreadSource,
    MAX_CPU_THREADS,
};
pub use grid::{ligand_xs_type_mask, GridCacheKey, ReceptorGrid, RepulsionGrid, ALL_XS_TYPES_MASK};
pub use molecular::{
    probe_parameters_for_profile, xs_probe_radius, EnergyBreakdown, EvaluationMode,
    FixedChartObjective, GridEvalScratch, MolecularEvaluation, MolecularSystem, PoseEvalView,
    PoseObjective, PreparedDirectEvaluator, PreparedGridEvaluator, PreparedStericGridEvaluator,
    RepulsionEvaluation, SearchBox, XsSiteTemplate, XS_PROBE_PARAMETERS, XS_TYPE_COUNT,
};
pub use profiles::{
    profile_for, ProfileWeights, ScorerProfile, ScorerProfileId, ScorerSiteType, TermShapes,
};
pub use reporting::{
    report_score, ReportedScore, ReportingMode, TorsionAccounting, VINA_ROTATIONAL_WEIGHT,
};
pub use restraints::{DistanceRestraint, RestraintSet, RestraintTarget};

/// The pinned pair-potential profile a scorer, grid and system agree on.
/// Same type as [`profiles::ScorerProfileId`].
pub type ScoringProfileId = ScorerProfileId;

use fd_core::{
    validate_buffers, EvalError, GradientSupport, Objective, ScoreDirection, ScoreMetadata,
    ScoreUnit, Vec3,
};
use profiles::GaussianShape;

/// Atom radius and features must come from a separately validated typing step.
/// Element identity alone is insufficient to assign these values correctly.
#[derive(Clone, Copy, Debug)]
pub struct AtomSite {
    pub position: Vec3,
    pub radius_angstrom: f64,
    pub hydrophobic: bool,
    pub donor: bool,
    pub acceptor: bool,
}

impl AtomSite {
    pub fn validate(&self) -> Result<(), EvalError> {
        if !self.position.is_finite() {
            return Err(EvalError::NonFinite("atom coordinates"));
        }
        self.validate_radius()
    }

    fn validate_radius(&self) -> Result<(), EvalError> {
        if !self.radius_angstrom.is_finite() || self.radius_angstrom <= 0.0 {
            return Err(EvalError::InvalidInput(
                "atom radius must be finite and positive",
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PairTerms {
    pub gauss1: f64,
    pub gauss2: f64,
    pub repulsion: f64,
    pub hydrophobic: f64,
    pub hydrogen_bond: f64,
}

impl PairTerms {
    fn radial_weighted_sum(self, weights: VinaWeights) -> f64 {
        self.gauss1 * weights.gauss1
            + self.gauss2 * weights.gauss2
            + self.repulsion * weights.repulsion
    }

    fn weighted_sum(self, weights: VinaWeights) -> f64 {
        self.radial_weighted_sum(weights)
            + self.hydrophobic * weights.hydrophobic
            + self.hydrogen_bond * weights.hydrogen_bond
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VinaWeights {
    pub gauss1: f64,
    pub gauss2: f64,
    pub repulsion: f64,
    pub hydrophobic: f64,
    pub hydrogen_bond: f64,
}

impl Default for VinaWeights {
    fn default() -> Self {
        Self {
            gauss1: -0.035579,
            gauss2: -0.005156,
            repulsion: 0.840245,
            hydrophobic: -0.035069,
            hydrogen_bond: -0.587439,
        }
    }
}

impl From<ProfileWeights> for VinaWeights {
    fn from(w: ProfileWeights) -> Self {
        Self {
            gauss1: w.gauss1,
            gauss2: w.gauss2,
            repulsion: w.repulsion,
            hydrophobic: w.hydrophobic,
            hydrogen_bond: w.hydrogen_bond,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct VinaPairScorer {
    pub weights: VinaWeights,
    /// Selects term shapes, cutoff and the radii every site template must carry.
    profile: ScoringProfileId,
}

impl Default for VinaPairScorer {
    fn default() -> Self {
        Self::vina()
    }
}

#[derive(Clone, Copy, Debug)]
pub struct PairEvaluation {
    /// Weighted pair contribution in kcal/mol, not a binding free energy.
    pub energy: f64,
    /// Radial derivative dE/dr in kcal/(mol angstrom).
    pub d_energy_dr: f64,
    /// Derivatives with respect to each Cartesian position; not forces.
    pub gradient_left: Vec3,
    pub gradient_right: Vec3,
    /// Unweighted pair terms for inspection and fixture construction.
    pub terms: PairTerms,
}

impl VinaPairScorer {
    /// Vina profile with freely adjustable weights.
    pub fn vina() -> Self {
        Self {
            weights: VinaWeights::default(),
            profile: ScoringProfileId::Vina,
        }
    }

    pub fn profile(&self) -> ScoringProfileId {
        self.profile
    }

    pub const CUTOFF_ANGSTROM: f64 = 8.0;

    /// A scorer with exactly the pinned weights of `profile`.
    pub fn for_profile(profile: ScoringProfileId) -> Self {
        Self {
            weights: profile_for(profile).weights().into(),
            profile,
        }
    }

    pub const METADATA: ScoreMetadata = ScoreMetadata {
        name: "vina-pair-reference",
        direction: ScoreDirection::LowerIsBetter,
        unit: ScoreUnit::KcalPerMol,
        gradient: GradientSupport::Cartesian,
    };

    /// Evaluate a single radial interaction at center distance `r`.
    ///
    /// Uses surface distance `d = r - radius_left - radius_right`. At r >= 8 A
    /// all terms are zero (a hard, generally discontinuous cutoff). The gradient
    /// at an exact hydrophobic/H-bond kink uses its adjacent plateau's zero
    /// derivative; no unique classical derivative exists at those kinks.
    /// Coincident centers are rejected because their radial Cartesian gradient
    /// is undefined. Analytic gradients are not upstream grid-interpolated ones.
    pub fn evaluate(&self, left: &AtomSite, right: &AtomSite) -> Result<PairEvaluation, EvalError> {
        self.evaluate_profile_pair(self.profile, left, right)
    }

    /// [`Self::evaluate`] with the term shapes and cutoff of `profile`. The
    /// caller supplies radii that belong to `profile` and weights that match it
    /// (see [`MolecularSystem::validate`]); this method does not look them up.
    pub fn evaluate_profile_pair(
        &self,
        profile: ScoringProfileId,
        left: &AtomSite,
        right: &AtomSite,
    ) -> Result<PairEvaluation, EvalError> {
        let profile = profile_for(profile);
        left.validate()?;
        right.validate()?;
        self.validate_weights()?;

        let displacement = left.position - right.position;
        let r = displacement.norm();
        if !r.is_finite() {
            return Err(EvalError::NonFinite("pair distance"));
        }
        if r == 0.0 {
            return Err(EvalError::SingularGeometry(
                "coincident atom centers have no defined radial Cartesian gradient",
            ));
        }
        if r >= profile.cutoff_angstrom() {
            return Ok(PairEvaluation {
                energy: 0.0,
                d_energy_dr: 0.0,
                gradient_left: Vec3::ZERO,
                gradient_right: Vec3::ZERO,
                terms: PairTerms::default(),
            });
        }

        let d = r - left.radius_angstrom - right.radius_angstrom;
        if !d.is_finite() {
            return Err(EvalError::NonFinite("surface distance"));
        }
        let (terms, derivatives) = pair_terms(&profile.shapes(), d, left, right, None);
        let energy = terms.weighted_sum(self.weights);
        let d_energy_dr = derivatives.weighted_sum(self.weights);
        // Divide components first; dE/dr divided by a tiny r could overflow even
        // when the final Cartesian derivative is representable.
        let unit = Vec3::new(displacement.x / r, displacement.y / r, displacement.z / r);
        let gradient_left = unit * d_energy_dr;
        if !energy.is_finite() || !d_energy_dr.is_finite() || !gradient_left.is_finite() {
            return Err(EvalError::NonFinite("pair energy or gradient"));
        }
        Ok(PairEvaluation {
            energy,
            d_energy_dr,
            gradient_left,
            gradient_right: -gradient_left,
            terms,
        })
    }

    /// Energy of one pair at center distance `r`, without a derivative.
    ///
    /// Uses the same terms and hard cutoff as [`Self::evaluate`], but accepts
    /// `r == 0`: the energy is finite there and only the radial Cartesian
    /// direction is undefined. Atom positions are ignored. Receptor grid
    /// precomputation uses this when a lattice node coincides with an atom.
    pub fn evaluate_energy_at_distance(
        &self,
        r: f64,
        left: &AtomSite,
        right: &AtomSite,
    ) -> Result<f64, EvalError> {
        self.evaluate_profile_energy_at_distance(self.profile, r, left, right)
    }

    /// [`Self::evaluate_energy_at_distance`] under `profile`.
    pub fn evaluate_profile_energy_at_distance(
        &self,
        profile: ScoringProfileId,
        r: f64,
        left: &AtomSite,
        right: &AtomSite,
    ) -> Result<f64, EvalError> {
        self.energy_at_distance(profile, r, left, right, false)
    }

    fn energy_at_distance(
        &self,
        profile: ScoringProfileId,
        r: f64,
        left: &AtomSite,
        right: &AtomSite,
        cpp: bool,
    ) -> Result<f64, EvalError> {
        let profile = profile_for(profile);
        if !r.is_finite() {
            return Err(EvalError::NonFinite("pair distance"));
        }
        if r < 0.0 {
            return Err(EvalError::InvalidInput(
                "pair distance must be non-negative",
            ));
        }
        left.validate_radius()?;
        right.validate_radius()?;
        self.validate_weights()?;
        if r >= profile.cutoff_angstrom() {
            return Ok(0.0);
        }
        // Vina 1.2.7 potentials.h subtracts the sum, not each radius in turn.
        let optimal = left.radius_angstrom + right.radius_angstrom;
        let d = if cpp {
            r - optimal
        } else {
            r - left.radius_angstrom - right.radius_angstrom
        };
        if !d.is_finite() {
            return Err(EvalError::NonFinite("surface distance"));
        }
        let energy = pair_terms(
            &profile.shapes(),
            d,
            left,
            right,
            cpp.then_some((r, optimal)),
        )
        .0
        .weighted_sum(self.weights);
        if !energy.is_finite() {
            return Err(EvalError::NonFinite("pair energy"));
        }
        Ok(energy)
    }

    pub(crate) fn validate_weights(&self) -> Result<(), EvalError> {
        if ![
            self.weights.gauss1,
            self.weights.gauss2,
            self.weights.repulsion,
            self.weights.hydrophobic,
            self.weights.hydrogen_bond,
        ]
        .iter()
        .all(|w| w.is_finite())
        {
            return Err(EvalError::NonFinite("pair weights"));
        }
        Ok(())
    }
}

#[inline]
fn pair_energy_terms_at_surface_distance(
    shapes: &TermShapes,
    d: f64,
    hydrophobic: bool,
    hbond: bool,
) -> PairTerms {
    let gaussian = |shape: GaussianShape| {
        let x = d - shape.offset;
        (-(x / shape.width).powi(2)).exp()
    };
    let gauss1 = gaussian(shapes.gauss1);
    let gauss2 = shapes.gauss2.map_or(0.0, gaussian);
    let (repulsion, _) = repulsion_terms(shapes, d);
    let hydrophobic_val = if hydrophobic {
        descending_ramp(d, shapes.hydrophobic.full, shapes.hydrophobic.zero).0
    } else {
        0.0
    };
    let hbond_val = if hbond {
        descending_ramp(d, shapes.hydrogen_bond.full, shapes.hydrogen_bond.zero).0
    } else {
        0.0
    };
    PairTerms {
        gauss1,
        gauss2,
        repulsion,
        hydrophobic: hydrophobic_val,
        hydrogen_bond: hbond_val,
    }
}

/// Squared overlap and its radial derivative, both zero at the contact kink.
#[inline]
fn repulsion_terms(shapes: &TermShapes, d: f64) -> (f64, f64) {
    let x = d - shapes.repulsion_offset;
    if x < 0.0 {
        (x * x, 2.0 * x)
    } else {
        (0.0, 0.0)
    }
}

/// Unweighted terms and their `d`-derivatives at surface distance `d`.
fn pair_terms(
    shapes: &TermShapes,
    d: f64,
    left: &AtomSite,
    right: &AtomSite,
    cpp_distances: Option<(f64, f64)>,
) -> (PairTerms, PairTerms) {
    let gaussian = |shape: GaussianShape| {
        let x = match cpp_distances {
            Some((r, optimal)) => r - (optimal + shape.offset),
            None => d - shape.offset,
        };
        let value = (-(x / shape.width).powi(2)).exp();
        (value, -2.0 * x / (shape.width * shape.width) * value)
    };
    let (gauss1, gauss1_grad) = gaussian(shapes.gauss1);
    let (gauss2, gauss2_grad) = shapes.gauss2.map_or((0.0, 0.0), gaussian);
    let (repulsion, repulsion_grad) = repulsion_terms(shapes, d);
    let (hydrophobic, hydrophobic_grad) = if left.hydrophobic && right.hydrophobic {
        descending_ramp(d, shapes.hydrophobic.full, shapes.hydrophobic.zero)
    } else {
        (0.0, 0.0)
    };
    let (hydrogen_bond, hydrogen_bond_grad) =
        if (left.donor && right.acceptor) || (right.donor && left.acceptor) {
            descending_ramp(d, shapes.hydrogen_bond.full, shapes.hydrogen_bond.zero)
        } else {
            (0.0, 0.0)
        };
    let terms = PairTerms {
        gauss1,
        gauss2,
        repulsion,
        hydrophobic,
        hydrogen_bond,
    };
    let derivatives = PairTerms {
        gauss1: gauss1_grad,
        gauss2: gauss2_grad,
        repulsion: repulsion_grad,
        hydrophobic: hydrophobic_grad,
        hydrogen_bond: hydrogen_bond_grad,
    };
    (terms, derivatives)
}

fn descending_ramp(x: f64, full: f64, zero: f64) -> (f64, f64) {
    if x <= full {
        (1.0, 0.0)
    } else if x >= zero {
        (0.0, 0.0)
    } else {
        ((zero - x) / (zero - full), -1.0 / (zero - full))
    }
}

/// Synthetic positive diagonal quadratic: E = 0.5 sum w_i (x_i - c_i)^2.
/// Only for optimizer verification; it is not a molecular scoring function.
#[derive(Clone, Debug)]
pub struct Quadratic {
    center: Vec<f64>,
    weights: Vec<f64>,
}

impl Quadratic {
    pub fn new(center: Vec<f64>, weights: Vec<f64>) -> Result<Self, EvalError> {
        if center.is_empty() {
            return Err(EvalError::InvalidInput(
                "quadratic dimension must be positive",
            ));
        }
        if weights.len() != center.len() {
            return Err(EvalError::Dimension {
                expected: center.len(),
                actual: weights.len(),
            });
        }
        if !center.iter().all(|x| x.is_finite()) {
            return Err(EvalError::NonFinite("quadratic center"));
        }
        if !weights.iter().all(|w| w.is_finite() && *w > 0.0) {
            return Err(EvalError::InvalidInput(
                "quadratic weights must be finite and positive",
            ));
        }
        Ok(Self { center, weights })
    }
}

impl Objective for Quadratic {
    fn dimension(&self) -> usize {
        self.center.len()
    }

    fn evaluate(&self, point: &[f64], gradient: &mut [f64]) -> Result<f64, EvalError> {
        validate_buffers(point, gradient, self.dimension())?;
        let mut energy = 0.0;
        for (((x, center), weight), g) in point
            .iter()
            .zip(&self.center)
            .zip(&self.weights)
            .zip(gradient.iter_mut())
        {
            let delta = x - center;
            *g = weight * delta;
            energy += 0.5 * delta * *g;
        }
        if !energy.is_finite() || !gradient.iter().all(|g| g.is_finite()) {
            return Err(EvalError::NonFinite("quadratic energy or gradient"));
        }
        Ok(energy)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn atom(position: Vec3) -> AtomSite {
        AtomSite {
            position,
            radius_angstrom: 1.9,
            hydrophobic: true,
            donor: true,
            acceptor: true,
        }
    }

    #[test]
    fn profile_scorer_dispatches_through_its_own_profile() {
        let mut left = atom(Vec3::ZERO);
        let mut right = atom(Vec3::new(5.0, 0.0, 0.0));
        left.radius_angstrom = 2.0;
        right.radius_angstrom = 2.0;
        left.donor = false;
        left.acceptor = false;
        right.donor = false;
        right.acceptor = false;
        let profile = ScoringProfileId::Vinardo;
        let scorer = VinaPairScorer::for_profile(profile);
        let want = scorer
            .evaluate_profile_pair(profile, &left, &right)
            .unwrap();
        let got = scorer.evaluate(&left, &right).unwrap();
        assert_eq!(got.energy, want.energy);
        assert_eq!(got.gradient_left, want.gradient_left);
        assert_eq!(got.gradient_right, want.gradient_right);
        let vina = scorer
            .evaluate_profile_pair(ScoringProfileId::Vina, &left, &right)
            .unwrap();
        assert_ne!(got.energy, vina.energy);
        let e_want = scorer
            .evaluate_profile_energy_at_distance(profile, 5.0, &left, &right)
            .unwrap();
        assert_eq!(
            scorer
                .evaluate_energy_at_distance(5.0, &left, &right)
                .unwrap(),
            e_want
        );
    }

    #[test]
    fn contact_terms_match_independent_values() {
        let left = atom(Vec3::ZERO);
        let right = atom(Vec3::new(3.8, 0.0, 0.0));
        let value = VinaPairScorer::default().evaluate(&left, &right).unwrap();
        assert!((value.terms.gauss1 - 1.0).abs() < 1e-14);
        assert!((value.terms.gauss2 - (-2.25_f64).exp()).abs() < 1e-14);
        let expected = -0.035579 - 0.005156 * (-2.25_f64).exp() - 0.035069;
        assert!((value.energy - expected).abs() < 1e-13);
        assert_eq!(value.terms.repulsion, 0.0);
        assert_eq!(value.terms.hydrogen_bond, 0.0);
    }

    #[test]
    fn analytic_cartesian_gradient_matches_finite_differences() {
        let scorer = VinaPairScorer::default();
        // Interior samples cover overlap, the H-bond ramp, hydrophobic ramp,
        // Gaussian tails, and inactive features; avoid non-differentiable knots.
        for distance in [2.9, 3.45, 4.1, 4.8, 6.2] {
            for features in [false, true] {
                let mut left = atom(Vec3::new(0.2, -0.4, 0.7));
                let right = atom(left.position + Vec3::new(distance * 0.6, distance * 0.8, 0.0));
                left.hydrophobic = features;
                left.donor = features;
                left.acceptor = features;
                let result = scorer.evaluate(&left, &right).unwrap();
                let expected = [
                    result.gradient_left.x,
                    result.gradient_left.y,
                    result.gradient_left.z,
                ];
                for (axis, analytical) in expected.iter().enumerate() {
                    let mut plus = left;
                    let mut minus = left;
                    let epsilon = 1e-6;
                    match axis {
                        0 => {
                            plus.position.x += epsilon;
                            minus.position.x -= epsilon;
                        }
                        1 => {
                            plus.position.y += epsilon;
                            minus.position.y -= epsilon;
                        }
                        _ => {
                            plus.position.z += epsilon;
                            minus.position.z -= epsilon;
                        }
                    }
                    let numerical = (scorer.evaluate(&plus, &right).unwrap().energy
                        - scorer.evaluate(&minus, &right).unwrap().energy)
                        / (2.0 * epsilon);
                    assert!(
                        (analytical - numerical).abs() < 1e-7,
                        "distance={distance}, axis={axis}"
                    );
                }
                assert_eq!(result.gradient_right, -result.gradient_left);
                let swapped = scorer.evaluate(&right, &left).unwrap();
                assert_eq!(swapped.energy, result.energy);
                assert_eq!(swapped.gradient_left, result.gradient_right);
            }
        }
    }

    #[test]
    fn cutoffs_kinks_and_coincident_centers_are_explicit() {
        let scorer = VinaPairScorer::default();
        let left = atom(Vec3::ZERO);
        for distance in [8.0, 9.0] {
            let value = scorer
                .evaluate(&left, &atom(Vec3::new(distance, 0.0, 0.0)))
                .unwrap();
            assert_eq!(value.energy, 0.0);
            assert_eq!(value.gradient_left, Vec3::ZERO);
        }
        assert_eq!(descending_ramp(-0.7, -0.7, 0.0), (1.0, 0.0));
        assert_eq!(descending_ramp(0.0, -0.7, 0.0), (0.0, 0.0));
        assert_eq!(descending_ramp(0.5, 0.5, 1.5), (1.0, 0.0));
        assert_eq!(descending_ramp(1.5, 0.5, 1.5), (0.0, 0.0));
        assert!(matches!(
            scorer.evaluate(&left, &left),
            Err(EvalError::SingularGeometry(_))
        ));
    }

    #[test]
    fn scalar_energy_matches_evaluate_and_is_defined_at_zero_distance() {
        let scorer = VinaPairScorer::default();
        let left = atom(Vec3::ZERO);
        for distance in [0.4, 2.9, 3.1, 3.8, 4.8, 7.999, 8.0, 12.0] {
            let right = atom(Vec3::new(distance, 0.0, 0.0));
            assert_eq!(
                scorer
                    .evaluate_energy_at_distance(distance, &left, &right)
                    .unwrap(),
                scorer.evaluate(&left, &right).unwrap().energy
            );
        }
        // d = -3.8: overlap repulsion, both feature ramps saturated.
        let d: f64 = -3.8;
        let weights = scorer.weights;
        let expected = weights.gauss1 * (-(d / 0.5).powi(2)).exp()
            + weights.gauss2 * (-((d - 3.0) / 2.0).powi(2)).exp()
            + weights.repulsion * d * d
            + weights.hydrophobic
            + weights.hydrogen_bond;
        let at_zero = scorer
            .evaluate_energy_at_distance(0.0, &left, &left)
            .unwrap();
        assert!((at_zero - expected).abs() < 1e-12);
        for r in [-1e-12, f64::NAN, f64::INFINITY] {
            assert!(scorer.evaluate_energy_at_distance(r, &left, &left).is_err());
        }
        let mut bad = left;
        bad.radius_angstrom = 0.0;
        assert!(scorer
            .evaluate_energy_at_distance(9.0, &bad, &left)
            .is_err());
        let mut scorer = scorer;
        scorer.weights.gauss2 = f64::NAN;
        assert!(scorer
            .evaluate_energy_at_distance(9.0, &left, &left)
            .is_err());
    }

    #[test]
    fn invalid_inputs_fail_without_nan_results() {
        let scorer = VinaPairScorer::default();
        let left = atom(Vec3::ZERO);
        let mut right = atom(Vec3::new(2.0, 0.0, 0.0));
        right.radius_angstrom = f64::NAN;
        assert!(scorer.evaluate(&left, &right).is_err());
        right.radius_angstrom = 1.9;
        right.position.x = f64::INFINITY;
        assert!(scorer.evaluate(&left, &right).is_err());
        assert!(Quadratic::new(vec![0.0], vec![-1.0]).is_err());
        let objective = Quadratic::new(vec![0.0], vec![1.0]).unwrap();
        assert!(objective.evaluate(&[1.0, 2.0], &mut [0.0]).is_err());
        assert!(objective.evaluate(&[f64::MAX], &mut [0.0]).is_err());
    }
}
