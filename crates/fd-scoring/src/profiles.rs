//! Versioned analytic pair profiles (Vina, Vinardo) and a differential oracle.
//!
//! Both profiles share one parameterized evaluator over the surface distance
//! `d = r - R_left - R_right`, where each radius comes from the profile's own
//! table. Callers supply a [`ScorerSiteType`] and a position, never a radius.
//! [`crate::VinaPairScorer`] reads its term shapes and cutoff from the same
//! tables (`ScoringProfileId` in the crate root is an alias of
//! [`ScorerProfileId`]); the Vina profile reproduces its previous values.
//!
//! **Agreement is analytic only.** Constants were read from AutoDock Vina
//! commit `bb64e5e26b520569a86360d69248069b5e665b3f`; no upstream binary was
//! built or run, so no upstream parity is established. The numeric tables of
//! the Vinardo paper (doi:10.1371/journal.pone.0155183) were not verified.
//! The smina Vinardo variant (aromatic carbon radius 1.9, rotor weight 0.02)
//! is not claimed. Macrocycle closure types (`*_CG0..3`, glue `G0..G3`) and
//! `W` are excluded, as is upstream's glue linear-attraction term.
//!
//! # Energies, gradients and what is not included
//!
//! Energies are sums of weighted analytic pair terms. Gradients are derivatives
//! of that reported energy with respect to Cartesian positions, **not** forces.
//! A pair sum is **not** an affinity or a reported score: there is no
//! intramolecular reference subtraction, no conformational (rotor) correction
//! (the rotor weight is recorded but never applied), no receptor grid or spline
//! interpolation, no box or constraint penalty, and no derivation of which
//! pairs interact (exclusions are the caller's responsibility).
//!
//! # Derivative convention at nonsmooth points
//!
//! Identical to [`crate::VinaPairScorer`]:
//!
//! * A ramp is 1 with derivative 0 for `d <= full`, and 0 with derivative 0
//!   for `d >= zero`. At both knots the plateau derivative is reported.
//! * Repulsion is `(d - offset)^2` only for `d - offset < 0`. At the knot value
//!   and derivative are 0; the term is C1 there (only its second derivative
//!   jumps).
//! * For center distance `r >= 8` A every term, energy and gradient is zero.
//!   The energy is generally discontinuous there.
//!
//! Kinks in `d`: Vina has -0.7 and 0 (H-bond), 0.5 and 1.5 (hydrophobic) and 0
//! (repulsion). Vinardo has -0.6 and 0 (H-bond), 0 and 2.5 (hydrophobic) and 0
//! (repulsion), so `d = 0` is a boundary of three Vinardo terms. Knot behaviour
//! is exact for a literal `d`; a `d` computed from positions is subject to
//! floating-point rounding and may fall on either side. For the same reason,
//! swapping the two atoms of a pair reproduces values only to rounding.

use crate::{descending_ramp, PairTerms};
use fd_core::{EvalError, Vec3};
use std::collections::{BTreeMap, BTreeSet};
use std::str::FromStr;

/// Pinned AutoDock Vina source revision of both profiles.
pub const VINA_SOURCE_COMMIT: &str = "bb64e5e26b520569a86360d69248069b5e665b3f";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScorerProfileId {
    Vina,
    Vinardo,
}

/// Standard XS site types supported by both profiles. It mirrors
/// `fd_chem::XsAtomType` without depending on that crate. It carries no radius:
/// ask a [`ScorerProfile`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScorerSiteType {
    CH,
    CP,
    NP,
    ND,
    NA,
    NDA,
    OP,
    OD,
    OA,
    ODA,
    SP,
    PP,
    FH,
    ClH,
    BrH,
    IH,
    Si,
    At,
    MetD,
}

impl ScorerSiteType {
    pub const ALL: [Self; 19] = [
        Self::CH,
        Self::CP,
        Self::NP,
        Self::ND,
        Self::NA,
        Self::NDA,
        Self::OP,
        Self::OD,
        Self::OA,
        Self::ODA,
        Self::SP,
        Self::PP,
        Self::FH,
        Self::ClH,
        Self::BrH,
        Self::IH,
        Self::Si,
        Self::At,
        Self::MetD,
    ];

    pub const fn code(self) -> &'static str {
        match self {
            Self::CH => "C_H",
            Self::CP => "C_P",
            Self::NP => "N_P",
            Self::ND => "N_D",
            Self::NA => "N_A",
            Self::NDA => "N_DA",
            Self::OP => "O_P",
            Self::OD => "O_D",
            Self::OA => "O_A",
            Self::ODA => "O_DA",
            Self::SP => "S_P",
            Self::PP => "P_P",
            Self::FH => "F_H",
            Self::ClH => "Cl_H",
            Self::BrH => "Br_H",
            Self::IH => "I_H",
            Self::Si => "Si",
            Self::At => "At",
            Self::MetD => "Met_D",
        }
    }

    pub const fn hydrophobic(self) -> bool {
        matches!(self, Self::CH | Self::FH | Self::ClH | Self::BrH | Self::IH)
    }

    pub const fn donor(self) -> bool {
        matches!(
            self,
            Self::ND | Self::NDA | Self::OD | Self::ODA | Self::MetD
        )
    }

    pub const fn acceptor(self) -> bool {
        matches!(self, Self::NA | Self::NDA | Self::OA | Self::ODA)
    }
}

/// Parses the exact, case-sensitive [`ScorerSiteType::code`] strings. Anything
/// else, including macrocycle types, is an error.
impl FromStr for ScorerSiteType {
    type Err = EvalError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        Self::ALL
            .into_iter()
            .find(|kind| kind.code() == value)
            .ok_or(EvalError::InvalidInput("unsupported scorer site type code"))
    }
}

/// `exp(-((d - offset) / width)^2)`, both in angstroms.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GaussianShape {
    pub offset: f64,
    pub width: f64,
}

/// 1 for `d <= full`, 0 for `d >= zero`, linear in between (angstroms).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RampShape {
    pub full: f64,
    pub zero: f64,
}

/// Term weights. `gauss2` is 0 for a profile without a second Gaussian.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ProfileWeights {
    pub gauss1: f64,
    pub gauss2: f64,
    pub repulsion: f64,
    pub hydrophobic: f64,
    pub hydrogen_bond: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TermShapes {
    pub gauss1: GaussianShape,
    /// `None` means the term does not exist and is reported as 0.
    pub gauss2: Option<GaussianShape>,
    pub repulsion_offset: f64,
    pub hydrophobic: RampShape,
    pub hydrogen_bond: RampShape,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Provenance {
    pub repository: &'static str,
    pub commit: &'static str,
    pub files: &'static [&'static str],
    pub paper_doi: Option<&'static str>,
    /// Whether numeric tables were checked against the paper.
    pub paper_tables_verified: bool,
}

/// What a profile does not establish. [`Self::code`] is stable.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProfileLimitation {
    NoUpstreamBinaryParity,
    NoGridOrSplineInterpolation,
    NoIntramolecularReference,
    NoConformationalCorrection,
    NoPairSelectionOrChemistryAssignment,
    NoMacrocycleTypesOrGlue,
    PaperTablesUnverified,
    SminaVariantNotClaimed,
}

impl ProfileLimitation {
    pub const fn code(self) -> &'static str {
        match self {
            Self::NoUpstreamBinaryParity => "no-upstream-binary-parity",
            Self::NoGridOrSplineInterpolation => "no-grid-or-spline-interpolation",
            Self::NoIntramolecularReference => "no-intramolecular-reference",
            Self::NoConformationalCorrection => "no-conformational-correction",
            Self::NoPairSelectionOrChemistryAssignment => {
                "no-pair-selection-or-chemistry-assignment"
            }
            Self::NoMacrocycleTypesOrGlue => "no-macrocycle-types-or-glue",
            Self::PaperTablesUnverified => "paper-tables-unverified",
            Self::SminaVariantNotClaimed => "smina-variant-not-claimed",
        }
    }
}

const PROVENANCE_FILES: &[&str] = &[
    "src/lib/scoring_function.h",
    "src/lib/potentials.h",
    "src/lib/vina.h",
    "src/lib/atom_constants.h",
];

/// Immutable parameters of one pinned profile. Obtain it with [`profile_for`];
/// fields are private so altered parameters cannot carry a pinned tag.
#[derive(Debug, PartialEq)]
pub struct ScorerProfile {
    id: ScorerProfileId,
    tag: &'static str,
    weights: ProfileWeights,
    shapes: TermShapes,
    cutoff_angstrom: f64,
    rotor_weight: f64,
    provenance: Provenance,
    limitations: &'static [ProfileLimitation],
}

static VINA: ScorerProfile = ScorerProfile {
    id: ScorerProfileId::Vina,
    tag: "vina-vina-bb64e5e2",
    weights: ProfileWeights {
        gauss1: -0.035579,
        gauss2: -0.005156,
        repulsion: 0.840245,
        hydrophobic: -0.035069,
        hydrogen_bond: -0.587439,
    },
    shapes: TermShapes {
        gauss1: GaussianShape {
            offset: 0.0,
            width: 0.5,
        },
        gauss2: Some(GaussianShape {
            offset: 3.0,
            width: 2.0,
        }),
        repulsion_offset: 0.0,
        hydrophobic: RampShape {
            full: 0.5,
            zero: 1.5,
        },
        hydrogen_bond: RampShape {
            full: -0.7,
            zero: 0.0,
        },
    },
    cutoff_angstrom: 8.0,
    rotor_weight: 0.05846,
    provenance: Provenance {
        repository: "https://github.com/forlilab/AutoDock-Vina",
        commit: VINA_SOURCE_COMMIT,
        files: PROVENANCE_FILES,
        paper_doi: None,
        paper_tables_verified: false,
    },
    limitations: &[
        ProfileLimitation::NoUpstreamBinaryParity,
        ProfileLimitation::NoGridOrSplineInterpolation,
        ProfileLimitation::NoIntramolecularReference,
        ProfileLimitation::NoConformationalCorrection,
        ProfileLimitation::NoPairSelectionOrChemistryAssignment,
        ProfileLimitation::NoMacrocycleTypesOrGlue,
    ],
};

static VINARDO: ScorerProfile = ScorerProfile {
    id: ScorerProfileId::Vinardo,
    tag: "vinardo-vina-bb64e5e2",
    weights: ProfileWeights {
        gauss1: -0.045,
        gauss2: 0.0,
        repulsion: 0.8,
        hydrophobic: -0.035,
        hydrogen_bond: -0.600,
    },
    shapes: TermShapes {
        gauss1: GaussianShape {
            offset: 0.0,
            width: 0.8,
        },
        gauss2: None,
        repulsion_offset: 0.0,
        hydrophobic: RampShape {
            full: 0.0,
            zero: 2.5,
        },
        hydrogen_bond: RampShape {
            full: -0.6,
            zero: 0.0,
        },
    },
    cutoff_angstrom: 8.0,
    rotor_weight: 0.05846,
    provenance: Provenance {
        repository: "https://github.com/forlilab/AutoDock-Vina",
        commit: VINA_SOURCE_COMMIT,
        files: PROVENANCE_FILES,
        paper_doi: Some("10.1371/journal.pone.0155183"),
        paper_tables_verified: false,
    },
    limitations: &[
        ProfileLimitation::NoUpstreamBinaryParity,
        ProfileLimitation::NoGridOrSplineInterpolation,
        ProfileLimitation::NoIntramolecularReference,
        ProfileLimitation::NoConformationalCorrection,
        ProfileLimitation::NoPairSelectionOrChemistryAssignment,
        ProfileLimitation::NoMacrocycleTypesOrGlue,
        ProfileLimitation::PaperTablesUnverified,
        ProfileLimitation::SminaVariantNotClaimed,
    ],
};

pub fn profile_for(id: ScorerProfileId) -> &'static ScorerProfile {
    match id {
        ScorerProfileId::Vina => &VINA,
        ScorerProfileId::Vinardo => &VINARDO,
    }
}

/// A typed atom with a caller-assigned stable identity.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TypedSite {
    pub atom_index: usize,
    pub site_type: ScorerSiteType,
    pub position: Vec3,
}

/// Pair terms at one surface distance, before any center-distance cutoff.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SurfaceEvaluation {
    /// Unweighted terms.
    pub terms: PairTerms,
    /// Weighted terms in kcal/mol.
    pub weighted_terms: PairTerms,
    pub energy: f64,
    /// `dE/dd` in kcal/(mol angstrom), equal to `dE/dr` inside the cutoff.
    pub d_energy_dd: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ProfilePairEvaluation {
    pub center_distance: f64,
    /// Computed with this profile's radii, also beyond the cutoff.
    pub surface_distance: f64,
    /// `center_distance < cutoff`; otherwise all values below are zero.
    pub within_cutoff: bool,
    pub terms: PairTerms,
    pub weighted_terms: PairTerms,
    pub energy: f64,
    pub d_energy_dr: f64,
    pub gradient_left: Vec3,
    pub gradient_right: Vec3,
}

impl TermShapes {
    #[inline]
    pub(crate) fn surface_terms(
        &self,
        d: f64,
        hydrophobic: bool,
        hbond: bool,
    ) -> (PairTerms, PairTerms) {
        let gaussian = |shape: GaussianShape| {
            let x = d - shape.offset;
            let value = (-(x / shape.width).powi(2)).exp();
            (value, -2.0 * x / (shape.width * shape.width) * value)
        };
        let (gauss1, gauss1_grad) = gaussian(self.gauss1);
        let (gauss2, gauss2_grad) = self.gauss2.map_or((0.0, 0.0), gaussian);
        let x = d - self.repulsion_offset;
        let (repulsion, repulsion_grad) = if x < 0.0 {
            (x * x, 2.0 * x)
        } else {
            (0.0, 0.0)
        };
        let ramp = |active: bool, shape: RampShape| {
            if active {
                descending_ramp(d, shape.full, shape.zero)
            } else {
                (0.0, 0.0)
            }
        };
        let (hydrophobic, hydrophobic_grad) = ramp(hydrophobic, self.hydrophobic);
        let (hydrogen_bond, hydrogen_bond_grad) = ramp(hbond, self.hydrogen_bond);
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
}

impl ScorerProfile {
    pub fn id(&self) -> ScorerProfileId {
        self.id
    }

    pub fn tag(&self) -> &'static str {
        self.tag
    }

    pub fn weights(&self) -> ProfileWeights {
        self.weights
    }

    pub fn shapes(&self) -> TermShapes {
        self.shapes
    }

    /// Center-distance cutoff in angstroms; `r >= cutoff` contributes zero.
    pub fn cutoff_angstrom(&self) -> f64 {
        self.cutoff_angstrom
    }

    /// Recorded for provenance. Nothing in this module applies it.
    pub fn rotor_weight(&self) -> f64 {
        self.rotor_weight
    }

    pub fn provenance(&self) -> Provenance {
        self.provenance
    }

    pub fn limitations(&self) -> &'static [ProfileLimitation] {
        self.limitations
    }

    /// Van der Waals radius of `site_type` under this profile, in angstroms.
    pub fn radius_angstrom(&self, site_type: ScorerSiteType) -> f64 {
        use ScorerProfileId::{Vina, Vinardo};
        use ScorerSiteType as T;
        match (self.id, site_type) {
            (Vina, T::CH | T::CP) => 1.9,
            (Vinardo, T::CH | T::CP) => 2.0,
            (Vina, T::NP | T::ND | T::NA | T::NDA) => 1.8,
            (Vinardo, T::NP | T::ND | T::NA | T::NDA) => 1.7,
            (Vina, T::OP | T::OD | T::OA | T::ODA) => 1.7,
            (Vinardo, T::OP | T::OD | T::OA | T::ODA) => 1.6,
            (_, T::SP | T::BrH) => 2.0,
            (_, T::PP) => 2.1,
            (_, T::FH) => 1.5,
            (_, T::ClH) => 1.8,
            (_, T::IH | T::Si) => 2.2,
            (_, T::At) => 2.3,
            (_, T::MetD) => 1.2,
        }
    }

    /// Terms at an exact surface distance. The cutoff is defined on center
    /// distance and is **not** applied here; use [`Self::evaluate_pair`].
    ///
    /// `surface_distance` is `center_distance - (radius_left + radius_right)`
    /// with both radii from **this** profile's table (up to rounding of the
    /// subtraction order), not a center distance and not a distance computed
    /// with another profile's radii. The value bypasses the radius table, so
    /// such a mistake is not detected. This is for inspecting terms; evaluate
    /// geometry with [`Self::evaluate_pair`].
    pub fn evaluate_surface_distance(
        &self,
        surface_distance: f64,
        left: ScorerSiteType,
        right: ScorerSiteType,
    ) -> Result<SurfaceEvaluation, EvalError> {
        let d = surface_distance;
        if !d.is_finite() {
            return Err(EvalError::NonFinite("surface distance"));
        }
        let (terms, derivatives) = self.shapes.surface_terms(
            d,
            hydrophobic_pair(left, right),
            hydrogen_bond_pair(left, right),
        );
        let weights = self.weights;
        let weigh = |t: PairTerms| PairTerms {
            gauss1: t.gauss1 * weights.gauss1,
            gauss2: t.gauss2 * weights.gauss2,
            repulsion: t.repulsion * weights.repulsion,
            hydrophobic: t.hydrophobic * weights.hydrophobic,
            hydrogen_bond: t.hydrogen_bond * weights.hydrogen_bond,
        };
        let weighted_terms = weigh(terms);
        let energy = term_sum(weighted_terms);
        let d_energy_dd = term_sum(weigh(derivatives));
        if !energy.is_finite() || !d_energy_dd.is_finite() {
            return Err(EvalError::NonFinite("pair energy or derivative"));
        }
        Ok(SurfaceEvaluation {
            terms,
            weighted_terms,
            energy,
            d_energy_dd,
        })
    }

    /// Evaluate one pair of distinct atoms. Equal `atom_index` values,
    /// non-finite coordinates and coincident centers are errors, also where
    /// every term would vanish.
    pub fn evaluate_pair(
        &self,
        left: &TypedSite,
        right: &TypedSite,
    ) -> Result<ProfilePairEvaluation, EvalError> {
        if left.atom_index == right.atom_index {
            return Err(EvalError::InvalidInput("a pair needs two distinct atoms"));
        }
        if !left.position.is_finite() || !right.position.is_finite() {
            return Err(EvalError::NonFinite("atom coordinates"));
        }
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
        let d = r - self.radius_angstrom(left.site_type) - self.radius_angstrom(right.site_type);
        if r >= self.cutoff_angstrom {
            return Ok(ProfilePairEvaluation {
                center_distance: r,
                surface_distance: d,
                within_cutoff: false,
                terms: PairTerms::default(),
                weighted_terms: PairTerms::default(),
                energy: 0.0,
                d_energy_dr: 0.0,
                gradient_left: Vec3::ZERO,
                gradient_right: Vec3::ZERO,
            });
        }
        let surface = self.evaluate_surface_distance(d, left.site_type, right.site_type)?;
        let gradient_left = radial_gradient(displacement, r, surface.d_energy_dd);
        if !gradient_left.is_finite() {
            return Err(EvalError::NonFinite("pair gradient"));
        }
        Ok(ProfilePairEvaluation {
            center_distance: r,
            surface_distance: d,
            within_cutoff: true,
            terms: surface.terms,
            weighted_terms: surface.weighted_terms,
            energy: surface.energy,
            d_energy_dr: surface.d_energy_dd,
            gradient_left,
            gradient_right: -gradient_left,
        })
    }
}

/// Divide the displacement first so subnormal distances still have a
/// representable unit vector when the radial derivative is large.
#[inline]
pub(crate) fn radial_gradient(delta: Vec3, r: f64, derivative: f64) -> Vec3 {
    Vec3::new(delta.x / r, delta.y / r, delta.z / r) * derivative
}

fn hydrophobic_pair(left: ScorerSiteType, right: ScorerSiteType) -> bool {
    left.hydrophobic() && right.hydrophobic()
}

fn hydrogen_bond_pair(left: ScorerSiteType, right: ScorerSiteType) -> bool {
    (left.donor() && right.acceptor()) || (right.donor() && left.acceptor())
}

fn term_sum(t: PairTerms) -> f64 {
    t.gauss1 + t.gauss2 + t.repulsion + t.hydrophobic + t.hydrogen_bond
}

fn combine_terms(a: PairTerms, b: PairTerms, op: impl Fn(f64, f64) -> f64) -> PairTerms {
    PairTerms {
        gauss1: op(a.gauss1, b.gauss1),
        gauss2: op(a.gauss2, b.gauss2),
        repulsion: op(a.repulsion, b.repulsion),
        hydrophobic: op(a.hydrophobic, b.hydrophobic),
        hydrogen_bond: op(a.hydrogen_bond, b.hydrogen_bond),
    }
}

/// Every difference is **Vinardo minus Vina**.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PairDifference {
    pub weighted_terms: PairTerms,
    pub energy: f64,
    pub d_energy_dr: f64,
    pub gradient_left: Vec3,
    pub gradient_right: Vec3,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PairComparison {
    pub left_atom_index: usize,
    pub right_atom_index: usize,
    pub vina: ProfilePairEvaluation,
    pub vinardo: ProfilePairEvaluation,
    pub difference: PairDifference,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AtomGradient {
    pub atom_index: usize,
    pub gradient: Vec3,
}

/// Sums over the listed pairs only. Not an affinity or reported score.
#[derive(Clone, Debug, PartialEq)]
pub struct PairSum {
    pub profile_tag: &'static str,
    pub pair_sum_energy: f64,
    pub terms: PairTerms,
    pub weighted_terms: PairTerms,
    /// One entry per input site, in input order; zero for unpaired sites.
    pub gradients: Vec<AtomGradient>,
}

/// Every difference is **Vinardo minus Vina**.
#[derive(Clone, Debug, PartialEq)]
pub struct PairSumDifference {
    pub pair_sum_energy: f64,
    pub weighted_terms: PairTerms,
    pub gradients: Vec<AtomGradient>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SystemComparison {
    /// In input pair order, keeping each pair's left/right orientation.
    pub pairs: Vec<PairComparison>,
    pub vina: PairSum,
    pub vinardo: PairSum,
    pub difference: PairSumDifference,
}

/// Resolve atom-index pairs to site positions. The whole input is rejected if
/// anything in it is invalid; nothing is skipped.
fn resolve_pairs(
    sites: &[TypedSite],
    pairs: &[(usize, usize)],
) -> Result<Vec<(usize, usize)>, EvalError> {
    let mut slots = BTreeMap::new();
    for (slot, site) in sites.iter().enumerate() {
        if !site.position.is_finite() {
            return Err(EvalError::NonFinite("atom coordinates"));
        }
        if slots.insert(site.atom_index, slot).is_some() {
            return Err(EvalError::InvalidInput("duplicate atom index"));
        }
    }
    if pairs.is_empty() {
        return Err(EvalError::InvalidInput("pair list must not be empty"));
    }
    let mut seen = BTreeSet::new();
    pairs
        .iter()
        .map(|&(a, b)| {
            if a == b {
                return Err(EvalError::InvalidInput("a pair needs two distinct atoms"));
            }
            if !seen.insert((a.min(b), a.max(b))) {
                return Err(EvalError::InvalidInput("duplicate pair"));
            }
            match (slots.get(&a), slots.get(&b)) {
                (Some(&left), Some(&right)) => Ok((left, right)),
                _ => Err(EvalError::InvalidInput(
                    "pair refers to an unknown atom index",
                )),
            }
        })
        .collect()
}

/// Side-by-side evaluation of the Vina and Vinardo profiles on identical typed
/// geometry. It compares two analytic FerrumDock evaluators with each other; it
/// is not a reference against upstream software.
#[derive(Clone, Copy, Debug, Default)]
pub struct DifferentialOracle;

impl DifferentialOracle {
    pub fn compare_pair_profiles(
        &self,
        left: &TypedSite,
        right: &TypedSite,
    ) -> Result<PairComparison, EvalError> {
        let vina = profile_for(ScorerProfileId::Vina).evaluate_pair(left, right)?;
        let vinardo = profile_for(ScorerProfileId::Vinardo).evaluate_pair(left, right)?;
        Ok(PairComparison {
            left_atom_index: left.atom_index,
            right_atom_index: right.atom_index,
            vina,
            vinardo,
            difference: PairDifference {
                weighted_terms: combine_terms(
                    vinardo.weighted_terms,
                    vina.weighted_terms,
                    |a, b| a - b,
                ),
                energy: vinardo.energy - vina.energy,
                d_energy_dr: vinardo.d_energy_dr - vina.d_energy_dr,
                gradient_left: vinardo.gradient_left - vina.gradient_left,
                gradient_right: vinardo.gradient_right - vina.gradient_right,
            },
        })
    }

    /// Compare sums over exactly the listed pairs.
    ///
    /// `pairs` contains `atom_index` values, not slice positions. It is a set of
    /// unordered pairs: `(b, a)` after `(a, b)` is a duplicate. Nothing is added
    /// or excluded, so intermolecular and intramolecular pairs are whatever the
    /// caller lists. Pairs beyond the cutoff are returned with zero values.
    /// Duplicate atom indices, an empty list, self, duplicate or unknown pairs,
    /// non-finite coordinates of any site and coincident listed pairs fail the
    /// whole call. Distances between unlisted pairs are not examined.
    ///
    /// No intramolecular reference, conformational correction, receptor grid or
    /// penalty is included.
    pub fn compare_system_profiles(
        &self,
        sites: &[TypedSite],
        pairs: &[(usize, usize)],
    ) -> Result<SystemComparison, EvalError> {
        let resolved = resolve_pairs(sites, pairs)?;
        let comparisons = resolved
            .iter()
            .map(|&(a, b)| self.compare_pair_profiles(&sites[a], &sites[b]))
            .collect::<Result<Vec<_>, _>>()?;
        let sum = |id| {
            let mut total = PairSum {
                profile_tag: profile_for(id).tag(),
                pair_sum_energy: 0.0,
                terms: PairTerms::default(),
                weighted_terms: PairTerms::default(),
                gradients: sites
                    .iter()
                    .map(|site| AtomGradient {
                        atom_index: site.atom_index,
                        gradient: Vec3::ZERO,
                    })
                    .collect(),
            };
            for (&(a, b), comparison) in resolved.iter().zip(&comparisons) {
                let pair = match id {
                    ScorerProfileId::Vina => &comparison.vina,
                    ScorerProfileId::Vinardo => &comparison.vinardo,
                };
                total.pair_sum_energy += pair.energy;
                total.terms = combine_terms(total.terms, pair.terms, |x, y| x + y);
                total.weighted_terms =
                    combine_terms(total.weighted_terms, pair.weighted_terms, |x, y| x + y);
                total.gradients[a].gradient = total.gradients[a].gradient + pair.gradient_left;
                total.gradients[b].gradient = total.gradients[b].gradient + pair.gradient_right;
            }
            let finite = total.pair_sum_energy.is_finite()
                && term_sum(total.terms).is_finite()
                && term_sum(total.weighted_terms).is_finite()
                && total.gradients.iter().all(|g| g.gradient.is_finite());
            if finite {
                Ok(total)
            } else {
                Err(EvalError::NonFinite("pair sum"))
            }
        };
        let vina = sum(ScorerProfileId::Vina)?;
        let vinardo = sum(ScorerProfileId::Vinardo)?;
        let difference = PairSumDifference {
            pair_sum_energy: vinardo.pair_sum_energy - vina.pair_sum_energy,
            weighted_terms: combine_terms(vinardo.weighted_terms, vina.weighted_terms, |a, b| {
                a - b
            }),
            gradients: vinardo
                .gradients
                .iter()
                .zip(&vina.gradients)
                .map(|(new, old)| AtomGradient {
                    atom_index: new.atom_index,
                    gradient: new.gradient - old.gradient,
                })
                .collect(),
        };
        Ok(SystemComparison {
            pairs: comparisons,
            vina,
            vinardo,
            difference,
        })
    }
}

/// Why a central difference would straddle or touch a nonsmooth point.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum NonsmoothBoundary {
    /// Repulsion knot in `d`. The term is C1; skipping is conservative.
    Repulsion {
        d: f64,
    },
    HydrophobicRamp {
        d: f64,
    },
    HydrogenBondRamp {
        d: f64,
    },
    /// Hard cutoff in center distance `r`.
    Cutoff {
        r: f64,
    },
    /// `r = 0`, where the radial direction is undefined.
    CoincidentCenters,
}

/// A pair within one finite-difference step of a boundary.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BoundaryHit {
    pub pair: (usize, usize),
    pub boundary: NonsmoothBoundary,
}

#[derive(Clone, Debug, PartialEq)]
pub enum FiniteDifferenceOutcome {
    Checked { analytic: f64, numerical: f64 },
    Skipped { hits: Vec<BoundaryHit> },
}

#[derive(Clone, Debug, PartialEq)]
pub struct FiniteDifferenceComponent {
    pub atom_index: usize,
    /// 0, 1, 2 for x, y, z.
    pub axis: usize,
    pub outcome: FiniteDifferenceOutcome,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FiniteDifferenceVerdict {
    /// Every component was checked and is within tolerance.
    Passed,
    /// At least one checked component exceeds tolerance.
    Failed,
    /// No checked component failed, but this many were skipped.
    Incomplete { skipped: usize },
}

/// Three components for every atom that occurs in the pair list.
#[must_use = "a finite-difference report is only useful if its verdict is inspected"]
#[derive(Clone, Debug, PartialEq)]
pub struct FiniteDifferenceReport {
    pub profile_tag: &'static str,
    pub step_angstrom: f64,
    pub components: Vec<FiniteDifferenceComponent>,
}

impl FiniteDifferenceReport {
    pub fn checked_count(&self) -> usize {
        self.components.len() - self.skipped_count()
    }

    pub fn skipped_count(&self) -> usize {
        self.components
            .iter()
            .filter(|c| matches!(c.outcome, FiniteDifferenceOutcome::Skipped { .. }))
            .count()
    }

    /// Largest absolute error over checked components; `None` if none.
    pub fn max_abs_error(&self) -> Option<f64> {
        self.components
            .iter()
            .filter_map(|c| match c.outcome {
                FiniteDifferenceOutcome::Checked {
                    analytic,
                    numerical,
                } => Some((analytic - numerical).abs()),
                FiniteDifferenceOutcome::Skipped { .. } => None,
            })
            .reduce(f64::max)
    }

    /// `tolerance` is absolute, in kcal/(mol angstrom). A NaN tolerance fails.
    pub fn verdict(&self, tolerance: f64) -> FiniteDifferenceVerdict {
        let failed = self.components.iter().any(|c| match c.outcome {
            FiniteDifferenceOutcome::Checked {
                analytic,
                numerical,
            } => {
                let error = (analytic - numerical).abs();
                error.is_nan() || tolerance.is_nan() || error > tolerance
            }
            FiniteDifferenceOutcome::Skipped { .. } => false,
        });
        match self.skipped_count() {
            _ if failed => FiniteDifferenceVerdict::Failed,
            0 if !self.components.is_empty() => FiniteDifferenceVerdict::Passed,
            skipped => FiniteDifferenceVerdict::Incomplete { skipped },
        }
    }
}

/// Boundaries of one pair that a coordinate step of `step` could reach. Moving
/// one coordinate by `step` changes `r`, and hence `d`, by at most `step`.
fn boundaries_within(
    profile: &ScorerProfile,
    left: &TypedSite,
    right: &TypedSite,
    value: &ProfilePairEvaluation,
    step: f64,
) -> Vec<NonsmoothBoundary> {
    let (r, d) = (value.center_distance, value.surface_distance);
    let cutoff = profile.cutoff_angstrom;
    // `d` comes from `r` and two radii, so a stencil that mathematically just
    // misses a knot can still touch it after rounding of `r +- step`.
    let slack = 4.0 * f64::EPSILON * r.abs().max(d.abs()).max(cutoff).max(step);
    let step = step + slack;
    let mut found = Vec::new();
    if r <= step {
        found.push(NonsmoothBoundary::CoincidentCenters);
    }
    if (r - cutoff).abs() <= step {
        found.push(NonsmoothBoundary::Cutoff { r: cutoff });
    } else if r > cutoff {
        return found; // identically zero in the whole neighbourhood
    }
    let near = |knot: f64| (d - knot).abs() <= step;
    let shapes = profile.shapes;
    if near(shapes.repulsion_offset) {
        found.push(NonsmoothBoundary::Repulsion {
            d: shapes.repulsion_offset,
        });
    }
    if hydrophobic_pair(left.site_type, right.site_type) {
        for knot in [shapes.hydrophobic.full, shapes.hydrophobic.zero] {
            if near(knot) {
                found.push(NonsmoothBoundary::HydrophobicRamp { d: knot });
            }
        }
    }
    if hydrogen_bond_pair(left.site_type, right.site_type) {
        for knot in [shapes.hydrogen_bond.full, shapes.hydrogen_bond.zero] {
            if near(knot) {
                found.push(NonsmoothBoundary::HydrogenBondRamp { d: knot });
            }
        }
    }
    found
}

/// Central-difference check of one profile's analytic pair-sum gradient, with
/// the same input rules as
/// [`DifferentialOracle::compare_system_profiles`]. For one pair, pass two sites.
///
/// If any pair of an atom is within `step_angstrom` of a boundary, all three of
/// that atom's components are reported as skipped. Only the atom's own pairs
/// are differenced. Inspect [`FiniteDifferenceReport::verdict`]: skipped
/// components never yield `Passed`.
pub fn verify_gradient_finite_difference(
    id: ScorerProfileId,
    sites: &[TypedSite],
    pairs: &[(usize, usize)],
    step_angstrom: f64,
) -> Result<FiniteDifferenceReport, EvalError> {
    if !step_angstrom.is_finite() || step_angstrom <= 0.0 {
        return Err(EvalError::InvalidInput(
            "finite-difference step must be finite and positive",
        ));
    }
    let profile = profile_for(id);
    let resolved = resolve_pairs(sites, pairs)?;
    let values = resolved
        .iter()
        .map(|&(a, b)| profile.evaluate_pair(&sites[a], &sites[b]))
        .collect::<Result<Vec<_>, _>>()?;
    let mut components = Vec::new();
    for (slot, site) in sites.iter().enumerate() {
        let mut incident = Vec::new();
        let mut analytic = Vec3::ZERO;
        let mut hits = Vec::new();
        for (&(a, b), value) in resolved.iter().zip(&values) {
            let (other, gradient) = if a == slot {
                (b, value.gradient_left)
            } else if b == slot {
                (a, value.gradient_right)
            } else {
                continue;
            };
            incident.push(other);
            analytic = analytic + gradient;
            hits.extend(
                boundaries_within(profile, &sites[a], &sites[b], value, step_angstrom)
                    .into_iter()
                    .map(|boundary| BoundaryHit {
                        pair: (sites[a].atom_index, sites[b].atom_index),
                        boundary,
                    }),
            );
        }
        if incident.is_empty() {
            continue;
        }
        for (axis, analytic) in [analytic.x, analytic.y, analytic.z].into_iter().enumerate() {
            let outcome = if hits.is_empty() {
                let displaced = |shift: f64| -> Result<(f64, f64), EvalError> {
                    let mut moved = *site;
                    let coordinate = match axis {
                        0 => &mut moved.position.x,
                        1 => &mut moved.position.y,
                        _ => &mut moved.position.z,
                    };
                    *coordinate += shift;
                    let at = *coordinate;
                    let mut energy = 0.0;
                    for &other in &incident {
                        energy += profile.evaluate_pair(&moved, &sites[other])?.energy;
                    }
                    Ok((at, energy))
                };
                let (high, plus) = displaced(step_angstrom)?;
                let (low, minus) = displaced(-step_angstrom)?;
                // The realized spacing differs from 2 * step by rounding.
                let numerical = (plus - minus) / (high - low);
                if !numerical.is_finite() || !analytic.is_finite() {
                    return Err(EvalError::NonFinite("finite-difference gradient"));
                }
                FiniteDifferenceOutcome::Checked {
                    analytic,
                    numerical,
                }
            } else {
                FiniteDifferenceOutcome::Skipped { hits: hits.clone() }
            };
            components.push(FiniteDifferenceComponent {
                atom_index: site.atom_index,
                axis,
                outcome,
            });
        }
    }
    Ok(FiniteDifferenceReport {
        profile_tag: profile.tag(),
        step_angstrom,
        components,
    })
}
