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

use crate::grid_binning::{conservative_cutoff, ReceptorCellList};
use crate::profiles::{profile_for, radial_gradient, ScorerSiteType};
use crate::restraints::RestraintSet;
use crate::{AtomSite, ReceptorGrid, ScoringProfileId, VinaPairScorer, VinaWeights};
use fd_core::{
    validate_buffers, EvalError, LocalChart, MolecularKinematics, Objective, Pose, Vec3,
};
use std::cell::RefCell;
use std::collections::BTreeSet;

#[path = "molecular_steric.rs"]
mod steric;
pub use steric::{PreparedStericGridEvaluator, RepulsionEvaluation};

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

// Feature compatibility is fixed by XS type for both profiles. Radii stay
// separate because the two ordered subtractions determine surface distance.
const PAIR_FEATURES: [[(bool, bool); XS_TYPE_COUNT]; XS_TYPE_COUNT] = {
    let types = ScorerSiteType::ALL;
    let mut table = [[(false, false); XS_TYPE_COUNT]; XS_TYPE_COUNT];
    let mut i = 0;
    while i < types.len() {
        let mut j = 0;
        while j < types.len() {
            let (a, b) = (types[i], types[j]);
            table[i][j] = (
                a.hydrophobic() && b.hydrophobic(),
                (a.donor() && b.acceptor()) || (b.donor() && a.acceptor()),
            );
            j += 1;
        }
        i += 1;
    }
    table
};

/// The XS probe table of `profile`: `(radius_angstrom, hydrophobic, donor,
/// acceptor)` by XS type ID. Radii come from the profile; flags are
/// profile-independent. For `Vina` this equals [`XS_PROBE_PARAMETERS`].
pub fn probe_parameters_for_profile(
    profile: ScoringProfileId,
) -> [(f64, bool, bool, bool); XS_TYPE_COUNT] {
    ScorerSiteType::ALL.map(|site| probe_parameters(profile, site))
}

// A single template lookup must not build the other 18 probes.
fn probe_parameters(profile: ScoringProfileId, site: ScorerSiteType) -> (f64, bool, bool, bool) {
    (
        profile_for(profile).radius_angstrom(site),
        site.hydrophobic(),
        site.donor(),
        site.acceptor(),
    )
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
    pub(crate) fn pair_features(&self, right_type: usize) -> (bool, bool) {
        PAIR_FEATURES[self.xs_type_id as usize][right_type]
    }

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
        let &site = ScorerSiteType::ALL
            .get(usize::from(xs_type_id))
            .ok_or(EvalError::InvalidInput("unknown XS type ID"))?;
        let (radius_angstrom, hydrophobic, donor, acceptor) = probe_parameters(profile, site);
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
    /// Sum of opt-in [`RestraintSet`] energies; zero without restraints.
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
        const MASK_LIMIT: usize = u64::BITS as usize;

        self.search_box.validate()?;
        self.scorer.validate_weights()?;
        let profile = self.scoring_profile();
        if profile != ScoringProfileId::Vina
            && self.scorer.weights != VinaWeights::from(profile_for(profile).weights())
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
            site.validate(profile)?;
        }
        let atom_count = self.kinematics.reference_coords().len();
        if atom_count <= MASK_LIMIT {
            let mut seen = 0u64;
            validate_ligand_sites(&self.ligand_sites, profile, atom_count, |index| {
                let bit = 1u64 << index;
                let fresh = (seen & bit) == 0;
                seen |= bit;
                fresh
            })?;
        } else {
            let mut seen = BTreeSet::new();
            validate_ligand_sites(&self.ligand_sites, profile, atom_count, |index| {
                seen.insert(index)
            })?;
        }
        if !self.intra_pairs.is_empty() {
            let site_count = self.ligand_sites.len();
            if site_count <= MASK_LIMIT {
                let mut seen = [0u64; MASK_LIMIT];
                validate_intra_pairs(&self.intra_pairs, site_count, |a, b| {
                    let bit = 1u64 << b;
                    let row = &mut seen[a];
                    let fresh = (*row & bit) == 0;
                    *row |= bit;
                    fresh
                })?;
            } else {
                let mut seen = BTreeSet::new();
                validate_intra_pairs(&self.intra_pairs, site_count, |a, b| seen.insert((a, b)))?;
            }
        }
        Ok(())
    }

    /// Objective with analytic receptor-ligand pairs.
    pub fn evaluate_direct(&self, pose: &Pose) -> Result<MolecularEvaluation, EvalError> {
        self.evaluate_direct_restrained(None, pose)
    }

    /// [`Self::evaluate_direct`] plus optional distance restraints, which enter
    /// `constraint_penalty`, the search objective and every gradient.
    pub fn evaluate_direct_restrained(
        &self,
        restraints: Option<&RestraintSet>,
        pose: &Pose,
    ) -> Result<MolecularEvaluation, EvalError> {
        self.evaluate_with(
            pose,
            EvaluationMode::Direct,
            restraints,
            |ligand, position, _| {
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
            },
        )
    }

    /// Objective with receptor-ligand energy and box penalty from `grid`, which
    /// must have been built for this receptor, scorer and search box.
    pub fn evaluate_grid(
        &self,
        grid: &ReceptorGrid,
        pose: &Pose,
    ) -> Result<MolecularEvaluation, EvalError> {
        self.evaluate_grid_restrained(None, grid, pose)
    }

    /// [`Self::evaluate_grid`] plus optional distance restraints.
    pub fn evaluate_grid_restrained(
        &self,
        restraints: Option<&RestraintSet>,
        grid: &ReceptorGrid,
        pose: &Pose,
    ) -> Result<MolecularEvaluation, EvalError> {
        grid.check_matches(self)?;
        self.evaluate_with(
            pose,
            EvaluationMode::Grid,
            restraints,
            |ligand, position, _| grid.sample(ligand.xs_type_id, position),
        )
    }

    fn evaluate_with(
        &self,
        pose: &Pose,
        evaluation_mode: EvaluationMode,
        restraints: Option<&RestraintSet>,
        external: impl FnMut(&XsSiteTemplate, Vec3, &mut Vec<u32>) -> Result<SiteEnergy, EvalError>,
    ) -> Result<MolecularEvaluation, EvalError> {
        self.validate()?;
        if let Some(set) = restraints {
            set.validate(self)?;
        }
        let mut scratch = GridEvalScratch::new();
        let breakdown = self.evaluate_unchecked(
            &self.kinematics,
            pose,
            evaluation_mode,
            restraints,
            &mut scratch,
            external,
        )?;
        Ok(MolecularEvaluation {
            breakdown,
            atom_coords: scratch.atom_coords,
            atom_gradients: scratch.atom_gradients,
            param_gradient: scratch.param_gradient,
        })
    }

    /// Evaluation core without [`Self::validate`]; the caller has validated
    /// `self` and must not have mutated it since. Outputs land in `scratch`,
    /// whose buffers are reused across calls.
    ///
    /// `kinematics` is normally `self.kinematics`; the Cartesian-coordinate
    /// entry point of [`PreparedDirectEvaluator`] supplies a rigid
    /// zero-torsion one built from the candidate coordinates.
    fn evaluate_unchecked(
        &self,
        kinematics: &MolecularKinematics,
        pose: &Pose,
        evaluation_mode: EvaluationMode,
        restraints: Option<&RestraintSet>,
        scratch: &mut GridEvalScratch,
        mut external: impl FnMut(&XsSiteTemplate, Vec3, &mut Vec<u32>) -> Result<SiteEnergy, EvalError>,
    ) -> Result<EnergyBreakdown, EvalError> {
        let atom_count = kinematics.reference_coords().len();
        scratch.atom_coords.resize(atom_count, Vec3::ZERO);
        kinematics.apply_pose(pose, &mut scratch.atom_coords)?;
        scratch.atom_gradients.clear();
        scratch.atom_gradients.resize(atom_count, Vec3::ZERO);
        let atom_coords = &scratch.atom_coords;
        let atom_gradients = &mut scratch.atom_gradients;

        let mut intermolecular = 0.0;
        let mut box_penalty = 0.0;
        for ligand in &self.ligand_sites {
            let atom = ligand.atom_index;
            let value = external(ligand, atom_coords[atom], &mut scratch.neighbors)?;
            intermolecular += value.intermolecular;
            box_penalty += value.box_penalty;
            atom_gradients[atom] = atom_gradients[atom] + value.gradient;
        }

        let profile = self.scoring_profile();
        let mut intramolecular = 0.0;
        for &(a, b) in &self.intra_pairs {
            let (left, right) = (&self.ligand_sites[a], &self.ligand_sites[b]);
            let delta = atom_coords[left.atom_index] - atom_coords[right.atom_index];
            if let Some((energy, gradient)) =
                molecular_pair(&self.scorer, profile, delta, left, right)?
            {
                intramolecular += energy;
                atom_gradients[left.atom_index] = atom_gradients[left.atom_index] + gradient;
                atom_gradients[right.atom_index] = atom_gradients[right.atom_index] - gradient;
            }
        }

        let constraint_penalty = match restraints {
            Some(set) => set.accumulate(self, atom_coords, atom_gradients)?,
            None => 0.0,
        };
        let search_objective = intermolecular + intramolecular + box_penalty + constraint_penalty;
        if !search_objective.is_finite() {
            return Err(EvalError::NonFinite("molecular objective"));
        }
        scratch.param_gradient.resize(pose.dof(), 0.0);
        kinematics.project_gradient(
            pose,
            atom_coords,
            atom_gradients,
            &mut scratch.param_gradient,
        )?;
        Ok(EnergyBreakdown {
            intermolecular,
            intramolecular,
            box_penalty,
            constraint_penalty,
            search_objective,
            evaluation_mode,
        })
    }
}

fn validate_ligand_sites(
    sites: &[XsSiteTemplate],
    profile: ScoringProfileId,
    atom_count: usize,
    mut mark_seen: impl FnMut(usize) -> bool,
) -> Result<(), EvalError> {
    for site in sites {
        site.validate(profile)?;
        if site.atom_index >= atom_count || !mark_seen(site.atom_index) {
            return Err(EvalError::InvalidInput(
                "ligand site atom indices must be unique and in range",
            ));
        }
    }
    Ok(())
}

fn validate_intra_pairs(
    intra_pairs: &[(usize, usize)],
    site_count: usize,
    mut mark_seen: impl FnMut(usize, usize) -> bool,
) -> Result<(), EvalError> {
    for &(a, b) in intra_pairs {
        if a >= b || b >= site_count || !mark_seen(a, b) {
            return Err(EvalError::InvalidInput(
                "intramolecular pairs must be unique, in range and ordered a < b",
            ));
        }
    }
    Ok(())
}

/// Both sites and the weights have been validated, and pose coordinates are
/// finite. Keep the oracle's hypot, radius subtraction and component division
/// order for every contributing pair.
#[inline]
fn molecular_pair(
    scorer: &VinaPairScorer,
    profile: ScoringProfileId,
    delta: Vec3,
    left: &XsSiteTemplate,
    right: &XsSiteTemplate,
) -> Result<Option<(f64, Vec3)>, EvalError> {
    let cutoff = profile_for(profile).cutoff_angstrom();
    let r2 = delta.norm_sq();
    // The widened test only prunes unambiguous misses. Overflow must take
    // the hypot path: a large finite distance and an infinite one differ.
    let padded = conservative_cutoff(cutoff);
    if r2 > padded * padded && r2.is_finite() {
        return Ok(None);
    }
    let r = delta.norm();
    if !r.is_finite() {
        return Err(EvalError::NonFinite("pair distance"));
    }
    if r >= cutoff {
        return Ok(None);
    }
    if r == 0.0 {
        return Err(EvalError::SingularGeometry(
            "coincident atom centers have no defined radial Cartesian gradient",
        ));
    }
    let d = r - left.radius_angstrom - right.radius_angstrom;
    if !d.is_finite() {
        return Err(EvalError::NonFinite("surface distance"));
    }
    let (hydrophobic, hbond) = left.pair_features(right.xs_type_id as usize);
    // The separate calls expose the fixed Gaussian widths and ramp endpoints
    // to the compiler, including the absent second Gaussian in Vinardo.
    let (terms, derivatives) = match profile {
        ScoringProfileId::Vina => {
            profile_for(ScoringProfileId::Vina)
                .shapes()
                .surface_terms(d, hydrophobic, hbond)
        }
        ScoringProfileId::Vinardo => profile_for(ScoringProfileId::Vinardo)
            .shapes()
            .surface_terms(d, hydrophobic, hbond),
    };
    let energy = terms.weighted_sum(scorer.weights);
    let radial = derivatives.weighted_sum(scorer.weights);
    let gradient = radial_gradient(delta, r, radial);
    if !energy.is_finite() || !radial.is_finite() || !gradient.is_finite() {
        return Err(EvalError::NonFinite("pair energy or gradient"));
    }
    Ok(Some((energy, gradient)))
}

/// Reusable output and work buffers for [`PreparedGridEvaluator`] and
/// [`PreparedDirectEvaluator`]. The coordinate and gradient buffers grow only to
/// the largest ligand atom count and DOF count seen, so grid evaluation stops
/// allocating after the first call. Direct evaluation also keeps a neighbor
/// list that grows to the largest local receptor neighborhood encountered and
/// allocates no more once that capacity stabilizes.
#[derive(Clone, Debug, Default)]
pub struct GridEvalScratch {
    atom_coords: Vec<Vec3>,
    atom_gradients: Vec<Vec3>,
    param_gradient: Vec<f64>,
    neighbors: Vec<u32>,
    repulsion: RepulsionEvaluation,
}

impl GridEvalScratch {
    pub fn new() -> Self {
        Self::default()
    }
}

/// Borrowed result of a scratch evaluation; valid until the next call that
/// reuses the same [`GridEvalScratch`].
#[derive(Clone, Copy, Debug)]
pub struct PoseEvalView<'s> {
    pub breakdown: EnergyBreakdown,
    pub atom_coords: &'s [Vec3],
    pub atom_gradients: &'s [Vec3],
    /// Derivative with respect to the [`Pose::retract`] increment at zero.
    pub param_gradient: &'s [f64],
}

impl GridEvalScratch {
    fn view(&self, breakdown: EnergyBreakdown) -> PoseEvalView<'_> {
        PoseEvalView {
            breakdown,
            atom_coords: &self.atom_coords,
            atom_gradients: &self.atom_gradients,
            param_gradient: &self.param_gradient,
        }
    }
}

/// [`MolecularSystem::evaluate_grid`] with the per-call validation hoisted.
///
/// [`MolecularSystem::validate`] and the grid/receptor fingerprint check run
/// once in [`Self::new`]. The shared borrows keep both inputs immutable for the
/// evaluator's lifetime, so results equal `evaluate_grid` bit for bit.
#[derive(Clone, Copy, Debug)]
pub struct PreparedGridEvaluator<'a> {
    system: &'a MolecularSystem,
    grid: &'a ReceptorGrid,
    restraints: Option<&'a RestraintSet>,
}

impl<'a> PreparedGridEvaluator<'a> {
    pub fn new(system: &'a MolecularSystem, grid: &'a ReceptorGrid) -> Result<Self, EvalError> {
        system.validate()?;
        grid.check_matches(system)?;
        Ok(Self {
            system,
            grid,
            restraints: None,
        })
    }

    /// Add distance restraints, validated once against the system.
    pub fn with_restraints(mut self, restraints: &'a RestraintSet) -> Result<Self, EvalError> {
        restraints.validate(self.system)?;
        self.restraints = Some(restraints);
        Ok(self)
    }

    pub fn system(&self) -> &'a MolecularSystem {
        self.system
    }

    /// Allocating form, equal to [`MolecularSystem::evaluate_grid`].
    pub fn evaluate_pose(&self, pose: &Pose) -> Result<MolecularEvaluation, EvalError> {
        let mut scratch = GridEvalScratch::new();
        let breakdown = self.evaluate_into(pose, &mut scratch)?;
        Ok(MolecularEvaluation {
            breakdown,
            atom_coords: scratch.atom_coords,
            atom_gradients: scratch.atom_gradients,
            param_gradient: scratch.param_gradient,
        })
    }

    pub fn evaluate_pose_with_scratch<'s>(
        &self,
        pose: &Pose,
        scratch: &'s mut GridEvalScratch,
    ) -> Result<PoseEvalView<'s>, EvalError> {
        let breakdown = self.evaluate_into(pose, scratch)?;
        Ok(scratch.view(breakdown))
    }

    fn evaluate_into(
        &self,
        pose: &Pose,
        scratch: &mut GridEvalScratch,
    ) -> Result<EnergyBreakdown, EvalError> {
        let grid = self.grid;
        self.system.evaluate_unchecked(
            &self.system.kinematics,
            pose,
            EvaluationMode::Grid,
            self.restraints,
            scratch,
            |ligand, position, _| grid.sample(ligand.xs_type_id, position),
        )
    }
}

/// [`MolecularSystem::evaluate_direct`] with validation hoisted and receptor
/// sites binned into a cell list.
///
/// Only sites inside the scorer cutoff are visited, in ascending receptor
/// index order. Pairs beyond the cutoff contribute exactly `+0.0`, so the sums
/// equal `evaluate_direct` bit for bit.
#[derive(Clone, Debug)]
pub struct PreparedDirectEvaluator<'a> {
    system: &'a MolecularSystem,
    cells: Option<ReceptorCellList>,
    restraints: Option<&'a RestraintSet>,
}

impl<'a> PreparedDirectEvaluator<'a> {
    pub fn new(system: &'a MolecularSystem) -> Result<Self, EvalError> {
        system.validate()?;
        let positions: Vec<Vec3> = system.receptor_sites.iter().map(|(p, _)| *p).collect();
        let cutoff = profile_for(system.scoring_profile()).cutoff_angstrom();
        let cells = match ReceptorCellList::new(&positions, conservative_cutoff(cutoff)) {
            Ok(list) => Some(list),
            // Same fallbacks as `ReceptorGrid::build`: degenerate extents use the
            // linear scan, which is what `evaluate_direct` always does.
            Err(EvalError::NonFinite(
                "binning extent/cutoff ratio too large" | "binning cell index",
            )) => None,
            Err(error) => return Err(error),
        };
        Ok(Self {
            system,
            cells,
            restraints: None,
        })
    }

    /// Add distance restraints, validated once against the system.
    pub fn with_restraints(mut self, restraints: &'a RestraintSet) -> Result<Self, EvalError> {
        restraints.validate(self.system)?;
        self.restraints = Some(restraints);
        Ok(self)
    }

    pub fn evaluate_pose(&self, pose: &Pose) -> Result<MolecularEvaluation, EvalError> {
        let mut scratch = GridEvalScratch::new();
        let breakdown = self.evaluate_into(pose, &mut scratch)?;
        Ok(MolecularEvaluation {
            breakdown,
            atom_coords: scratch.atom_coords,
            atom_gradients: scratch.atom_gradients,
            param_gradient: scratch.param_gradient,
        })
    }

    pub fn evaluate_pose_with_scratch<'s>(
        &self,
        pose: &Pose,
        scratch: &'s mut GridEvalScratch,
    ) -> Result<PoseEvalView<'s>, EvalError> {
        let breakdown = self.evaluate_into(pose, scratch)?;
        Ok(scratch.view(breakdown))
    }

    /// Evaluate caller-supplied Cartesian ligand coordinates in prepared atom
    /// order, reusing this evaluator's receptor cell list.
    ///
    /// Requires the original atom count, including non-XS restraint endpoints.
    /// For that domain the reference replaces the system's kinematics by
    /// `MolecularKinematics::new(coords.to_vec(), Vec3::ZERO, vec![])` and
    /// evaluates `Pose::identity(0)` on a fresh evaluator, including the
    /// errors, the atom/parameter gradients (a rigid 6-DOF projection about the
    /// origin) and any restraints attached to this evaluator. The receptor
    /// cell list depends only on the receptor and profile, never on the ligand
    /// coordinates, so one evaluator serves any number of candidates. The
    /// system's own torsion tree is not used.
    pub fn evaluate_cartesian_with_scratch<'s>(
        &self,
        coords: &[Vec3],
        scratch: &'s mut GridEvalScratch,
    ) -> Result<PoseEvalView<'s>, EvalError> {
        let expected = self.system.kinematics.reference_coords().len();
        if coords.len() != expected {
            return Err(EvalError::Dimension {
                expected,
                actual: coords.len(),
            });
        }
        let kinematics = MolecularKinematics::new(coords.to_vec(), Vec3::ZERO, Vec::new())?;
        let breakdown = self.evaluate_with_kinematics(&kinematics, &Pose::identity(0), scratch)?;
        Ok(scratch.view(breakdown))
    }

    fn evaluate_into(
        &self,
        pose: &Pose,
        scratch: &mut GridEvalScratch,
    ) -> Result<EnergyBreakdown, EvalError> {
        self.evaluate_with_kinematics(&self.system.kinematics, pose, scratch)
    }

    fn evaluate_with_kinematics(
        &self,
        kinematics: &MolecularKinematics,
        pose: &Pose,
        scratch: &mut GridEvalScratch,
    ) -> Result<EnergyBreakdown, EvalError> {
        let system = self.system;
        let profile = system.scoring_profile();
        system.evaluate_unchecked(
            kinematics,
            pose,
            EvaluationMode::Direct,
            self.restraints,
            scratch,
            |ligand, position, neighbors| {
                let mut energy = 0.0;
                let mut gradient = Vec3::ZERO;
                let mut add = |index: usize| -> Result<(), EvalError> {
                    let (receptor_position, receptor) = &system.receptor_sites[index];
                    if let Some((e, g)) = molecular_pair(
                        &system.scorer,
                        profile,
                        position - *receptor_position,
                        ligand,
                        receptor,
                    )? {
                        energy += e;
                        gradient = gradient + g;
                    }
                    Ok(())
                };
                // A non-finite probe falls back to the linear scan so the error
                // is the one `evaluate_direct` reports.
                let binned = match &self.cells {
                    Some(cells) if position.is_finite() => {
                        match cells.neighbors_into(position, neighbors) {
                            Ok(()) => true,
                            // Probe too far from the receptor to bin.
                            Err(EvalError::NonFinite("binning cell index")) => false,
                            Err(error) => return Err(error),
                        }
                    }
                    _ => false,
                };
                if binned {
                    for &index in neighbors.iter() {
                        add(index as usize)?;
                    }
                } else {
                    for index in 0..system.receptor_sites.len() {
                        add(index)?;
                    }
                }
                let (box_energy, box_gradient) = system.search_box.penalty(position);
                Ok(SiteEnergy {
                    intermolecular: energy,
                    box_penalty: box_energy,
                    gradient: gradient + box_gradient,
                })
            },
        )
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
    restraints: Option<&'a RestraintSet>,
}

impl<'a> PoseObjective<'a> {
    pub fn direct(system: &'a MolecularSystem) -> Self {
        Self {
            system,
            grid: None,
            restraints: None,
        }
    }

    pub fn grid(system: &'a MolecularSystem, grid: &'a ReceptorGrid) -> Self {
        Self {
            system,
            grid: Some(grid),
            restraints: None,
        }
    }

    /// Add distance restraints, validated against the system.
    pub fn with_restraints(mut self, restraints: &'a RestraintSet) -> Result<Self, EvalError> {
        restraints.validate(self.system)?;
        self.restraints = Some(restraints);
        Ok(self)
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
            Some(grid) => self
                .system
                .evaluate_grid_restrained(self.restraints, grid, pose)?,
            None => self
                .system
                .evaluate_direct_restrained(self.restraints, pose)?,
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
    /// Set by [`Self::prepared_grid`]: validation hoisted, buffers reused.
    prepared: Option<(PreparedKind<'a>, RefCell<GridEvalScratch>)>,
}

#[derive(Clone, Debug)]
enum PreparedKind<'a> {
    Grid(PreparedGridEvaluator<'a>),
    Direct(&'a PreparedDirectEvaluator<'a>),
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
        Ok(Self {
            objective,
            chart,
            prepared: None,
        })
    }

    /// Same values and gradients as [`Self::grid`], bit for bit, but the
    /// system/grid validation runs once and evaluations reuse their buffers.
    /// The objective is not `Sync`; give each thread its own.
    pub fn prepared_grid(
        evaluator: PreparedGridEvaluator<'a>,
        base: Pose,
    ) -> Result<Self, EvalError> {
        let mut objective = Self::new(PoseObjective::grid(evaluator.system, evaluator.grid), base)?;
        objective.prepared = Some((
            PreparedKind::Grid(evaluator),
            RefCell::new(GridEvalScratch::new()),
        ));
        Ok(objective)
    }

    /// Same values and gradients as [`Self::direct`], bit for bit, with the
    /// system validated once and receptor sites binned into a cell list.
    pub fn prepared_direct(
        evaluator: &'a PreparedDirectEvaluator<'a>,
        base: Pose,
    ) -> Result<Self, EvalError> {
        let mut objective = Self::new(PoseObjective::direct(evaluator.system), base)?;
        objective.prepared = Some((
            PreparedKind::Direct(evaluator),
            RefCell::new(GridEvalScratch::new()),
        ));
        Ok(objective)
    }

    /// Add distance restraints to an unprepared objective. Prepared objectives
    /// take them from their evaluator ([`PreparedGridEvaluator::with_restraints`]).
    pub fn with_restraints(mut self, restraints: &'a RestraintSet) -> Result<Self, EvalError> {
        if self.prepared.is_some() {
            return Err(EvalError::InvalidInput(
                "attach restraints to the prepared evaluator instead",
            ));
        }
        self.objective = self.objective.with_restraints(restraints)?;
        Ok(self)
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
        if let Some((evaluator, scratch)) = &self.prepared {
            let scratch = &mut *scratch.borrow_mut();
            let view = match evaluator {
                PreparedKind::Grid(e) => e.evaluate_pose_with_scratch(&pose, scratch)?,
                PreparedKind::Direct(e) => e.evaluate_pose_with_scratch(&pose, scratch)?,
            };
            if view.param_gradient.len() != self.dimension() {
                return Err(EvalError::Dimension {
                    expected: self.dimension(),
                    actual: view.param_gradient.len(),
                });
            }
            self.chart
                .pullback_gradient(point, view.param_gradient, gradient)?;
            return Ok(view.breakdown.search_objective);
        }
        let mut tangent = vec![0.0; self.dimension()];
        let energy = self.objective.evaluate_pose(&pose, &mut tangent)?;
        self.chart.pullback_gradient(point, &tangent, gradient)?;
        Ok(energy)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::restraints::{DistanceRestraint, RestraintTarget};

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

    /// 5x5x5 receptor lattice (5 A apart) and a four-atom, one-torsion ligand,
    /// so cell-list neighbors, cutoff exclusions and torsion projection all occur.
    fn lattice_system() -> MolecularSystem {
        let site = |index, type_id| XsSiteTemplate::from_type_id(index, type_id).unwrap();
        let mut receptor_sites = Vec::new();
        for i in 0..125usize {
            let p = Vec3::new(
                (i % 5) as f64 * 5.0 - 10.0 + 0.13 * (i % 3) as f64,
                ((i / 5) % 5) as f64 * 5.0 - 10.0 + 0.07 * (i % 7) as f64,
                (i / 25) as f64 * 5.0 - 10.0 + 0.11 * (i % 4) as f64,
            );
            receptor_sites.push((p, site(i, [0, 4, 9, 7, 12][i % 5])));
        }
        MolecularSystem {
            receptor_sites,
            ligand_sites: vec![site(0, 0), site(1, 8), site(2, 0), site(3, 3)],
            intra_pairs: vec![(0, 2), (0, 3), (1, 3)],
            kinematics: MolecularKinematics::new(
                vec![
                    Vec3::new(0.0, 0.0, 0.0),
                    Vec3::new(1.5, 0.0, 0.0),
                    Vec3::new(2.2, 1.3, 0.0),
                    Vec3::new(3.6, 1.4, 0.8),
                ],
                Vec3::new(1.5, 0.0, 0.0),
                vec![fd_core::TorsionJoint {
                    parent_atom: 1,
                    child_atom: 2,
                    moving_atoms: vec![3],
                }],
            )
            .unwrap(),
            scorer: VinaPairScorer::default(),
            search_box: SearchBox::new(Vec3::ZERO, Vec3::new(18.0, 18.0, 18.0)).unwrap(),
        }
    }

    fn lattice_poses() -> Vec<Pose> {
        (0..40)
            .map(|k| {
                let t = k as f64;
                Pose {
                    translation: Vec3::new(
                        -9.0 + 0.9 * t % 18.0,
                        -7.0 + 1.3 * t % 16.0,
                        -8.0 + 0.7 * t % 14.0,
                    ),
                    orientation: fd_core::UnitQuaternion::from_rotation_vector(Vec3::new(
                        0.3 * t.sin(),
                        0.2 * t.cos(),
                        0.1 * t,
                    ))
                    .unwrap(),
                    torsions: vec![0.37 * t - 3.0],
                }
            })
            .collect()
    }

    fn assert_bit_equal(a: &MolecularEvaluation, b: PoseEvalView<'_>) {
        let bits = |v: f64| v.to_bits();
        assert_eq!(a.breakdown.evaluation_mode, b.breakdown.evaluation_mode);
        for (x, y) in [
            (a.breakdown.intermolecular, b.breakdown.intermolecular),
            (a.breakdown.intramolecular, b.breakdown.intramolecular),
            (a.breakdown.box_penalty, b.breakdown.box_penalty),
            (
                a.breakdown.constraint_penalty,
                b.breakdown.constraint_penalty,
            ),
            (a.breakdown.search_objective, b.breakdown.search_objective),
        ] {
            assert_eq!(bits(x), bits(y));
        }
        assert_eq!(a.atom_coords.as_slice(), b.atom_coords);
        assert_eq!(a.atom_gradients.as_slice(), b.atom_gradients);
        assert_eq!(a.param_gradient.len(), b.param_gradient.len());
        for (x, y) in a.param_gradient.iter().zip(b.param_gradient) {
            assert_eq!(bits(*x), bits(*y));
        }
    }

    #[test]
    fn steric_gradients_follow_the_fixed_chart_for_both_profiles() {
        for profile in [ScoringProfileId::Vina, ScoringProfileId::Vinardo] {
            let mut system = lattice_system();
            let site = |i, t| XsSiteTemplate::from_type_id_with_profile(i, t, profile).unwrap();
            system.search_box = SearchBox::new(Vec3::ZERO, Vec3::new(6.0, 6.0, 5.0)).unwrap();
            system.scorer = VinaPairScorer::for_profile(profile);
            system.receptor_sites = vec![(Vec3::new(0.34, 2.13, 0.97), site(0, 8))];
            for ligand in &mut system.ligand_sites {
                *ligand = site(ligand.atom_index, ligand.xs_type_id);
            }
            let grid =
                ReceptorGrid::build_for_ligand_types(&system, "hash", "policy", 0.125, profile, 1)
                    .unwrap();
            let repulsion_grid = crate::RepulsionGrid::build(&system, &grid, 2).unwrap();
            let restraint = RestraintSet::new(vec![restraint(
                3,
                RestraintTarget::Point(Vec3::new(-1.0, -1.0, 1.0)),
                0.6,
                2.0,
                0.0,
            )]);
            let reference = PreparedGridEvaluator::new(&system, &grid)
                .unwrap()
                .with_restraints(&restraint)
                .unwrap();
            let steric = PreparedStericGridEvaluator::new(reference, &repulsion_grid).unwrap();
            let chart = LocalChart::new(Pose::identity(1)).unwrap();
            let point = [-0.711, 0.333, -0.187, 0.157, -0.174, 0.227, 0.312];
            let pose = chart.pose_at(&point).unwrap();
            let direct_baseline = system
                .evaluate_direct_restrained(Some(&restraint), &pose)
                .unwrap();
            let grid_baseline = reference.evaluate_pose(&pose).unwrap();
            let direct_rep = system.evaluate_direct_repulsion(&pose).unwrap();
            let grid_rep = steric.evaluate_repulsion(&pose).unwrap();
            assert!(direct_rep.energy > 0.0);
            assert!(direct_baseline
                .atom_coords
                .iter()
                .all(|&p| system.search_box.clamp(p) == p));
            assert!(
                (direct_rep.energy - grid_rep.energy).abs() < 0.02,
                "{profile:?}: {} vs {}",
                direct_rep.energy,
                grid_rep.energy
            );
            for lambda in [1.0, 0.8, 0.6, 0.4] {
                for grid_mode in [false, true] {
                    let baseline = if grid_mode {
                        &grid_baseline
                    } else {
                        &direct_baseline
                    };
                    let rep = if grid_mode { &grid_rep } else { &direct_rep };
                    let evaluate = |point: &[f64]| {
                        let pose = chart.pose_at(point).unwrap();
                        if grid_mode {
                            let mut scratch = GridEvalScratch::new();
                            let view = steric
                                .evaluate_pose_with_scratch(&pose, lambda, &mut scratch)
                                .unwrap();
                            (view.breakdown, view.param_gradient.to_vec())
                        } else {
                            let result = system
                                .evaluate_direct_steric(Some(&restraint), &pose, lambda)
                                .unwrap();
                            (result.breakdown, result.param_gradient)
                        }
                    };
                    let (energy, tangent) = evaluate(&point);
                    let factor = lambda - 1.0;
                    assert_eq!(
                        energy.intramolecular.to_bits(),
                        baseline.breakdown.intramolecular.to_bits()
                    );
                    assert_eq!(
                        energy.constraint_penalty.to_bits(),
                        baseline.breakdown.constraint_penalty.to_bits()
                    );
                    assert_eq!(
                        energy.box_penalty.to_bits(),
                        baseline.breakdown.box_penalty.to_bits()
                    );
                    let expected = if lambda == 1.0 {
                        baseline.breakdown.search_objective
                    } else {
                        baseline.breakdown.search_objective + factor * rep.energy
                    };
                    assert_eq!(energy.search_objective.to_bits(), expected.to_bits());
                    let mut pulled = [0.0; 7];
                    chart
                        .pullback_gradient(&point, &tangent, &mut pulled)
                        .unwrap();
                    for i in 0..point.len() {
                        let expected = if lambda == 1.0 {
                            baseline.param_gradient[i]
                        } else {
                            baseline.param_gradient[i] + factor * rep.param_gradient[i]
                        };
                        assert_eq!(tangent[i].to_bits(), expected.to_bits());
                        let mut plus = point;
                        let mut minus = point;
                        plus[i] += 1e-6;
                        minus[i] -= 1e-6;
                        let numerical = (evaluate(&plus).0.search_objective
                            - evaluate(&minus).0.search_objective)
                            / 2e-6;
                        assert!((pulled[i] - numerical).abs() < 1e-6,
                            "{profile:?}, grid={grid_mode}, lambda={lambda}, dof={i}: {} vs {numerical}", pulled[i]);
                    }
                }
                let direct = system
                    .evaluate_direct_steric(Some(&restraint), &pose, lambda)
                    .unwrap();
                let mut scratch = GridEvalScratch::new();
                let interpolated = steric
                    .evaluate_pose_with_scratch(&pose, lambda, &mut scratch)
                    .unwrap();
                if lambda == 1.0 {
                    assert_bit_equal(&grid_baseline, interpolated);
                    let direct_view = PoseEvalView {
                        breakdown: direct.breakdown,
                        atom_coords: &direct.atom_coords,
                        atom_gradients: &direct.atom_gradients,
                        param_gradient: &direct.param_gradient,
                    };
                    assert_bit_equal(&direct_baseline, direct_view);
                }
                assert!(
                    (direct.breakdown.search_objective - interpolated.breakdown.search_objective)
                        .abs()
                        < 0.03
                );
                for (&a, &b) in direct
                    .param_gradient
                    .iter()
                    .zip(interpolated.param_gradient)
                {
                    assert!(
                        (a - b).abs() < 0.3,
                        "{profile:?}, lambda={lambda}: {a} vs {b}"
                    );
                }
            }
        }
    }

    #[test]
    fn steric_clamping_and_checked_component_identity() {
        let mut system = system();
        system.receptor_sites[0].0 = Vec3::ZERO;
        let grid = ReceptorGrid::build(&system, "hash", "policy", 0.5).unwrap();
        let rep = crate::RepulsionGrid::build(&system, &grid, 1).unwrap();
        let (edge, _) = rep.evaluate_point(0, Vec3::new(2.0, 0.3, 0.2)).unwrap();
        let (held, gradient) = rep.evaluate_point(0, Vec3::new(2.2, 0.3, 0.2)).unwrap();
        assert!(edge > 0.0);
        assert_eq!(edge.to_bits(), held.to_bits());
        assert_eq!(gradient.x, 0.0);

        // The second atom is outside +x: its repulsion is held at the face, while
        // the box penalty and other unscaled terms must pass through untouched.
        let target = RestraintTarget::Point(Vec3::new(2.0, 1.0, 1.0));
        let restraints = RestraintSet::new(vec![restraint(1, target, 0.0, 0.5, 2.0)]);
        let reference = PreparedGridEvaluator::new(&system, &grid)
            .unwrap()
            .with_restraints(&restraints)
            .unwrap();
        let steric = PreparedStericGridEvaluator::new(reference, &rep).unwrap();
        let mut outside = Pose::identity(0);
        outside.translation = Vec3::new(0.1, 0.3, 0.2);
        let base = reference.evaluate_pose(&outside).unwrap();
        let soft = steric.evaluate_repulsion(&outside).unwrap();
        let held_coord = system.search_box.clamp(base.atom_coords[1]);
        assert_ne!(held_coord, base.atom_coords[1]);
        assert!(base.breakdown.box_penalty > 0.0);
        assert!(base.breakdown.intramolecular != 0.0);
        assert!(base.breakdown.constraint_penalty > 0.0);
        let inside_energy = rep.evaluate_point(0, base.atom_coords[0]).unwrap().0;
        let held_energy = rep.evaluate_point(0, held_coord).unwrap().0;
        assert!(inside_energy > 0.0 && held_energy > 0.0);
        assert!((soft.energy - inside_energy - held_energy).abs() < 1e-12);
        // Atoms accumulate in ligand-site order, so the sum is exact.
        assert_eq!(
            soft.energy.to_bits(),
            (inside_energy + held_energy).to_bits()
        );
        assert_eq!(soft.atom_gradients[1].x, 0.0);
        // The repulsion grid has no box term, so a clamped axis is exactly +0.
        assert_eq!(soft.atom_gradients[1].x.to_bits(), 0.0_f64.to_bits());
        assert!(soft.atom_gradients[1].y != 0.0);
        assert!(soft.param_gradient.iter().any(|&g| g != 0.0));
        let mut scratch = GridEvalScratch::new();
        // Lambda 1 runs last to show that reused scratch keeps no soft terms.
        for lambda in [0.8, 0.6, 0.4, 1.0] {
            let view = steric
                .evaluate_pose_with_scratch(&outside, lambda, &mut scratch)
                .unwrap();
            if lambda == 1.0 {
                assert_bit_equal(&base, view);
                continue;
            }
            let factor = lambda - 1.0;
            let b = view.breakdown;
            for (actual, expected) in [
                (b.intramolecular, base.breakdown.intramolecular),
                (b.box_penalty, base.breakdown.box_penalty),
                (b.constraint_penalty, base.breakdown.constraint_penalty),
                (
                    b.intermolecular,
                    base.breakdown.intermolecular + factor * soft.energy,
                ),
                (
                    b.search_objective,
                    base.breakdown.search_objective + factor * soft.energy,
                ),
            ] {
                assert_eq!(actual.to_bits(), expected.to_bits(), "lambda={lambda}");
            }
            for (i, &actual) in view.atom_gradients.iter().enumerate() {
                let expected = base.atom_gradients[i] + soft.atom_gradients[i] * factor;
                assert_eq!(actual, expected, "lambda={lambda}, atom={i}");
            }
            for (i, &actual) in view.param_gradient.iter().enumerate() {
                let expected = base.param_gradient[i] + soft.param_gradient[i] * factor;
                assert_eq!(actual.to_bits(), expected.to_bits(), "lambda={lambda}");
            }
            assert_eq!(
                view.atom_gradients[1].x.to_bits(),
                base.atom_gradients[1].x.to_bits()
            );
        }
        for lambda in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -0.1, 1.1] {
            assert!(matches!(
                steric.evaluate_pose_with_scratch(&outside, lambda, &mut scratch),
                Err(EvalError::InvalidInput(_))
            ));
        }

        let other = ReceptorGrid::build(&system, "hash", "policy", 0.4).unwrap();
        assert!(PreparedStericGridEvaluator::new(
            PreparedGridEvaluator::new(&system, &other).unwrap(),
            &rep
        )
        .is_err());
        let singular = Pose::identity(0);
        assert!(matches!(
            system.evaluate_direct_repulsion(&singular),
            Err(EvalError::SingularGeometry(_))
        ));
        assert!(rep.evaluate_point(0, Vec3::ZERO).unwrap().0 > 0.0);
        for lambda in [f64::NAN, f64::INFINITY, -0.1, 1.1] {
            assert!(matches!(
                system.evaluate_direct_steric(None, &singular, lambda),
                Err(EvalError::InvalidInput(_))
            ));
        }
        system.scorer.weights.repulsion = -1.0;
        assert!(matches!(
            system.evaluate_direct_repulsion(&singular),
            Err(EvalError::InvalidInput(_))
        ));
    }

    #[test]
    fn molecular_pairs_match_checked_pairs_across_types_and_distance_limits() {
        let mut custom = VinaPairScorer::vina();
        custom.weights.gauss2 = 0.175;
        for scorer in [
            VinaPairScorer::vina(),
            custom,
            VinaPairScorer::for_profile(ScoringProfileId::Vinardo),
        ] {
            let profile = scorer.profile();
            let cutoff = profile_for(profile).cutoff_angstrom();
            for a in 0..XS_TYPE_COUNT as u8 {
                for b in 0..XS_TYPE_COUNT as u8 {
                    let left = XsSiteTemplate::from_type_id_with_profile(0, a, profile).unwrap();
                    let right = XsSiteTemplate::from_type_id_with_profile(1, b, profile).unwrap();
                    let radii = left.radius_angstrom + right.radius_angstrom;
                    let shapes = profile_for(profile).shapes();
                    let distances = [
                        0.0,
                        f64::from_bits(1),
                        radii + shapes.repulsion_offset,
                        radii + shapes.hydrophobic.full,
                        radii + shapes.hydrophobic.zero,
                        radii + shapes.hydrogen_bond.full,
                        radii + shapes.hydrogen_bond.zero,
                        f64::from_bits(cutoff.to_bits() - 1),
                        cutoff,
                        f64::from_bits(cutoff.to_bits() + 1),
                        1e200,
                    ];
                    for delta in distances
                        .map(|x| Vec3::new(x, 0.0, 0.0))
                        .into_iter()
                        .chain([
                            Vec3::new(1.1, -2.3, 3.7),
                            Vec3::new(f64::MAX, f64::MAX, 0.0),
                        ])
                    {
                        let expected = scorer
                            .evaluate(&left.site_at(delta), &right.site_at(Vec3::ZERO))
                            .map(|p| (p.energy, p.gradient_left));
                        let actual = molecular_pair(&scorer, profile, delta, &left, &right)
                            .map(|pair| pair.unwrap_or((0.0, Vec3::ZERO)));
                        let bits = |(e, g): (f64, Vec3)| [e, g.x, g.y, g.z].map(f64::to_bits);
                        assert_eq!(
                            actual.map(bits),
                            expected.map(bits),
                            "{profile:?} {a} {b} {delta:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn prepared_evaluators_match_the_checked_paths_bit_for_bit() {
        let system = lattice_system();
        let grid = ReceptorGrid::build(&system, "hash", "policy", 0.75).unwrap();
        let prepared_grid = PreparedGridEvaluator::new(&system, &grid).unwrap();
        let prepared_direct = PreparedDirectEvaluator::new(&system).unwrap();
        assert!(prepared_direct.cells.is_some());
        let mut scratch = GridEvalScratch::new();
        let mut excluded_receptor_sites = false;
        for pose in lattice_poses() {
            let reference = system.evaluate_grid(&grid, &pose).unwrap();
            assert_bit_equal(
                &reference,
                prepared_grid
                    .evaluate_pose_with_scratch(&pose, &mut scratch)
                    .unwrap(),
            );
            assert_eq!(prepared_grid.evaluate_pose(&pose).unwrap(), reference);

            // Direct mode includes poses outside the box and far from receptors.
            let reference = system.evaluate_direct(&pose);
            let fast = prepared_direct.evaluate_pose_with_scratch(&pose, &mut scratch);
            match (reference, fast) {
                (Ok(reference), Ok(view)) => {
                    assert_bit_equal(&reference, view);
                    excluded_receptor_sites |=
                        scratch.neighbors.len() < system.receptor_sites.len();
                }
                (Err(a), Err(b)) => assert_eq!(a, b),
                (a, b) => panic!("direct paths disagree: {a:?} / {b:?}"),
            }
        }
        assert!(excluded_receptor_sites, "cutoff never excluded a site");
    }

    /// Reference for Cartesian reranking: a fresh system whose kinematics is the
    /// candidate itself, evaluated at the identity pose.
    fn cartesian_reference(
        system: &MolecularSystem,
        coords: &[Vec3],
    ) -> Result<MolecularEvaluation, EvalError> {
        let mut rigid = system.clone();
        rigid.kinematics = MolecularKinematics::new(coords.to_vec(), Vec3::ZERO, vec![])?;
        PreparedDirectEvaluator::new(&rigid)?.evaluate_pose(&Pose::identity(0))
    }

    #[test]
    fn cartesian_direct_matches_fresh_rigid_evaluator_bit_for_bit() {
        for profile in [ScoringProfileId::Vina, ScoringProfileId::Vinardo] {
            let mut system = lattice_system();
            if profile == ScoringProfileId::Vinardo {
                for (_, site) in &mut system.receptor_sites {
                    *site = XsSiteTemplate::from_type_id_with_profile(
                        site.atom_index,
                        site.xs_type_id,
                        profile,
                    )
                    .unwrap();
                }
                for site in &mut system.ligand_sites {
                    *site = XsSiteTemplate::from_type_id_with_profile(
                        site.atom_index,
                        site.xs_type_id,
                        profile,
                    )
                    .unwrap();
                }
                system.scorer = VinaPairScorer::for_profile(profile);
            }
            let shared = PreparedDirectEvaluator::new(&system).unwrap();
            assert!(shared.cells.is_some());
            let mut scratch = GridEvalScratch::new();
            let mut compared = 0;
            for pose in lattice_poses() {
                // Arbitrary Cartesian candidates, including ones that leave
                // the box and the receptor neighborhood.
                let mut coords = vec![Vec3::ZERO; 4];
                system.kinematics.apply_pose(&pose, &mut coords).unwrap();
                let expected = cartesian_reference(&system, &coords).unwrap();
                let view = shared
                    .evaluate_cartesian_with_scratch(&coords, &mut scratch)
                    .unwrap();
                assert_bit_equal(&expected, view);
                compared += 1;
            }
            assert_eq!(compared, 40);
        }
    }

    #[test]
    fn cartesian_direct_preserves_non_xs_restraint_endpoints() {
        let mut system = lattice_system();
        system.ligand_sites.pop();
        system.intra_pairs.retain(|&(_, b)| b < 3);
        let set = RestraintSet::new(vec![DistanceRestraint {
            ligand_atom: 3,
            target: RestraintTarget::Point(Vec3::ZERO),
            lower_angstrom: 0.0,
            upper_angstrom: 1.0,
            force_constant: 2.0,
        }]);
        let shared = PreparedDirectEvaluator::new(&system)
            .unwrap()
            .with_restraints(&set)
            .unwrap();
        let coords = system.kinematics.reference_coords();
        let mut scratch = GridEvalScratch::new();
        assert!(matches!(
            shared.evaluate_cartesian_with_scratch(&coords[..3], &mut scratch),
            Err(EvalError::Dimension {
                expected: 4,
                actual: 3
            })
        ));
        let mut rigid = system.clone();
        rigid.kinematics = MolecularKinematics::new(coords.to_vec(), Vec3::ZERO, vec![]).unwrap();
        let expected = PreparedDirectEvaluator::new(&rigid)
            .unwrap()
            .with_restraints(&set)
            .unwrap()
            .evaluate_pose(&Pose::identity(0))
            .unwrap();
        assert!(expected.breakdown.constraint_penalty > 0.0);
        assert_bit_equal(
            &expected,
            shared
                .evaluate_cartesian_with_scratch(coords, &mut scratch)
                .unwrap(),
        );
    }

    #[test]
    fn cartesian_direct_checks_all_coordinates_and_resets_scratch() {
        let system = lattice_system();
        let shared = PreparedDirectEvaluator::new(&system).unwrap();
        let mut scratch = GridEvalScratch::new();
        let good: Vec<Vec3> = system.kinematics.reference_coords().to_vec();

        let mut nan = good.clone();
        nan[2].y = f64::NAN;
        let mut inf = good.clone();
        inf[1].x = f64::INFINITY;
        let mut on_site = good.clone();
        on_site[0] = system.receptor_sites[7].0;
        let mut far = good.clone();
        far[0].x = 1e13;
        let too_short = good[..3].to_vec();
        let mut too_long = good.clone();
        too_long.push(Vec3::new(1.0, 2.0, 3.0));
        for coords in [too_short, too_long, Vec::new()] {
            assert!(matches!(
                shared.evaluate_cartesian_with_scratch(&coords, &mut scratch),
                Err(EvalError::Dimension { .. })
            ));
        }
        for coords in [nan, inf, on_site, far] {
            let expected = cartesian_reference(&system, &coords);
            let actual = shared.evaluate_cartesian_with_scratch(&coords, &mut scratch);
            match (expected, actual) {
                (Ok(expected), Ok(view)) => assert_bit_equal(&expected, view),
                (Err(a), Err(b)) => assert_eq!(a, b),
                (a, b) => panic!("cartesian paths disagree: {a:?} / {b:?}"),
            }
        }

        // A failed candidate must not poison the reused scratch.
        let expected = cartesian_reference(&system, &good).unwrap();
        assert_bit_equal(
            &expected,
            shared
                .evaluate_cartesian_with_scratch(&good, &mut scratch)
                .unwrap(),
        );
    }

    #[test]
    fn prepared_evaluators_keep_the_checked_error_behavior() {
        let system = lattice_system();
        let grid = ReceptorGrid::build(&system, "hash", "policy", 0.75).unwrap();
        let prepared_grid = PreparedGridEvaluator::new(&system, &grid).unwrap();
        let prepared_direct = PreparedDirectEvaluator::new(&system).unwrap();
        let mut scratch = GridEvalScratch::new();

        let mut nan = lattice_poses().remove(3);
        nan.translation.x = f64::NAN;
        assert_eq!(
            prepared_grid
                .evaluate_pose_with_scratch(&nan, &mut scratch)
                .err(),
            system.evaluate_grid(&grid, &nan).err()
        );
        assert_eq!(
            prepared_direct
                .evaluate_pose_with_scratch(&nan, &mut scratch)
                .err(),
            system.evaluate_direct(&nan).err()
        );
        let wrong_dof = Pose::identity(2);
        assert!(prepared_grid.evaluate_pose(&wrong_dof).is_err());
        assert!(prepared_direct.evaluate_pose(&wrong_dof).is_err());

        // A ligand atom placed exactly on a receptor site is a singular pair.
        let mut on_site = Pose::identity(1);
        on_site.translation = system.receptor_sites[62].0 - system.kinematics.pivot_ref();
        let expected = system.evaluate_direct(&on_site);
        assert!(expected.is_err());
        assert_eq!(
            prepared_direct.evaluate_pose(&on_site).err(),
            expected.err()
        );

        // Invalid systems and mismatched grids are rejected at construction.
        let mut broken = lattice_system();
        broken.intra_pairs.push((3, 1));
        assert!(PreparedDirectEvaluator::new(&broken).is_err());
        assert!(PreparedGridEvaluator::new(&broken, &grid).is_err());
        let mut moved = lattice_system();
        moved.receptor_sites[1].0.x += 0.1;
        assert!(PreparedGridEvaluator::new(&moved, &grid).is_err());
    }

    #[test]
    fn scratch_evaluation_reuses_buffers() {
        let system = lattice_system();
        let grid = ReceptorGrid::build(&system, "hash", "policy", 0.75).unwrap();
        let prepared = PreparedGridEvaluator::new(&system, &grid).unwrap();
        let mut scratch = GridEvalScratch::new();
        let poses = lattice_poses();
        prepared
            .evaluate_pose_with_scratch(&poses[0], &mut scratch)
            .unwrap();
        let pointers = (
            scratch.atom_coords.as_ptr(),
            scratch.atom_gradients.as_ptr(),
            scratch.param_gradient.as_ptr(),
        );
        for pose in &poses {
            prepared
                .evaluate_pose_with_scratch(pose, &mut scratch)
                .unwrap();
        }
        assert_eq!(
            pointers,
            (
                scratch.atom_coords.as_ptr(),
                scratch.atom_gradients.as_ptr(),
                scratch.param_gradient.as_ptr(),
            )
        );
    }

    #[test]
    fn prepared_fixed_chart_objective_matches_the_checked_one() {
        let system = lattice_system();
        let grid = ReceptorGrid::build(&system, "hash", "policy", 0.75).unwrap();
        let base = lattice_poses().remove(5);
        let checked = FixedChartObjective::grid(&system, &grid, base.clone()).unwrap();
        let prepared = FixedChartObjective::prepared_grid(
            PreparedGridEvaluator::new(&system, &grid).unwrap(),
            base.clone(),
        )
        .unwrap();
        let prepared_direct_evaluator = PreparedDirectEvaluator::new(&system).unwrap();
        let checked_direct = FixedChartObjective::direct(&system, base.clone()).unwrap();
        let prepared_direct =
            FixedChartObjective::prepared_direct(&prepared_direct_evaluator, base).unwrap();
        let mut g3 = vec![0.0; checked.dimension()];
        let mut g4 = g3.clone();
        let dim = checked.dimension();
        let (mut g1, mut g2) = (vec![0.0; dim], vec![0.0; dim]);
        for k in 0..20 {
            let z: Vec<f64> = (0..dim)
                .map(|j| 0.05 * (((k * 7 + j) as f64) * 0.37).sin())
                .collect();
            let a = checked.evaluate(&z, &mut g1).unwrap();
            let b = prepared.evaluate(&z, &mut g2).unwrap();
            assert_eq!(a.to_bits(), b.to_bits());
            assert!(g1.iter().zip(&g2).all(|(x, y)| x.to_bits() == y.to_bits()));
            let c = checked_direct.evaluate(&z, &mut g3);
            let d = prepared_direct.evaluate(&z, &mut g4);
            match (c, d) {
                (Ok(c), Ok(d)) => {
                    assert_eq!(c.to_bits(), d.to_bits());
                    assert!(g3.iter().zip(&g4).all(|(x, y)| x.to_bits() == y.to_bits()));
                }
                (c, d) => assert_eq!(c.err(), d.err()),
            }
        }
        let mut short = vec![0.0; dim - 1];
        assert!(prepared.evaluate(&vec![0.0; dim], &mut short).is_err());
    }

    #[test]
    fn prepared_direct_falls_back_to_the_linear_scan_for_unbinnable_geometry() {
        let system = lattice_system();
        let evaluator = PreparedDirectEvaluator::new(&system).unwrap();
        // Receptor is binnable; only the probe is not.
        assert!(evaluator.cells.is_some());
        let mut far = lattice_poses().remove(2);
        far.translation.x = 1e13;
        let expected = system.evaluate_direct(&far);
        let actual = evaluator.evaluate_pose(&far);
        assert_eq!(actual.is_ok(), expected.is_ok());
        assert_eq!(actual.unwrap(), expected.unwrap());

        let base = lattice_poses().remove(2);
        let checked = FixedChartObjective::direct(&system, base.clone()).unwrap();
        let prepared = FixedChartObjective::prepared_direct(&evaluator, base).unwrap();
        let dim = checked.dimension();
        let mut z = vec![0.0; dim];
        z[0] = 1e13;
        let (mut g1, mut g2) = (vec![0.0; dim], vec![0.0; dim]);
        let a = checked.evaluate(&z, &mut g1);
        let b = prepared.evaluate(&z, &mut g2);
        assert_eq!(a.is_ok(), b.is_ok());
        if let (Ok(a), Ok(b)) = (a, b) {
            assert_eq!(a.to_bits(), b.to_bits());
            assert!(g1.iter().zip(&g2).all(|(x, y)| x.to_bits() == y.to_bits()));
        }
    }

    #[test]
    fn prepared_direct_accepts_receptors_too_spread_out_to_bin() {
        let mut system = lattice_system();
        system.receptor_sites[7].0.x = 1e13;
        let evaluator = PreparedDirectEvaluator::new(&system).unwrap();
        assert!(evaluator.cells.is_none());
        for pose in lattice_poses().iter().take(10) {
            let expected = system.evaluate_direct(pose);
            let actual = evaluator.evaluate_pose(pose);
            assert_eq!(actual.is_ok(), expected.is_ok());
            assert_eq!(actual.unwrap(), expected.unwrap());
        }
    }

    fn restraint(
        atom: usize,
        target: RestraintTarget,
        lo: f64,
        hi: f64,
        k: f64,
    ) -> DistanceRestraint {
        DistanceRestraint {
            ligand_atom: atom,
            target,
            lower_angstrom: lo,
            upper_angstrom: hi,
            force_constant: k,
        }
    }

    /// Restraints around the current positions so that each regime is hit.
    fn restraint_cases(system: &MolecularSystem, pose: &Pose) -> Vec<(&'static str, RestraintSet)> {
        let coords = system.evaluate_direct(pose).unwrap().atom_coords;
        let anchor = Vec3::new(1.0, -2.0, 0.5);
        let d = |atom: usize| (coords[atom] - anchor).norm();
        let point = RestraintTarget::Point(anchor);
        let site = RestraintTarget::ReceptorSite(7);
        let ds = (coords[2] - system.receptor_sites[7].0).norm();
        vec![
            (
                "interior",
                RestraintSet::new(vec![restraint(0, point, d(0) - 1.0, d(0) + 1.0, 30.0)]),
            ),
            (
                "lower",
                RestraintSet::new(vec![restraint(1, point, d(1) + 0.7, d(1) + 2.0, 12.5)]),
            ),
            (
                "upper",
                RestraintSet::new(vec![restraint(3, point, 0.0, d(3) - 0.6, 7.0)]),
            ),
            (
                "site-upper",
                RestraintSet::new(vec![restraint(2, site, 0.0, ds - 1.1, 20.0)]),
            ),
            (
                "multiple",
                RestraintSet::new(vec![
                    restraint(0, point, d(0) + 0.4, d(0) + 1.4, 11.0),
                    restraint(0, site, 0.5, 1.0, 3.0),
                    restraint(3, point, 0.0, d(3) - 0.3, 5.0),
                    restraint(2, point, d(2) - 1.0, d(2) + 1.0, 50.0),
                ]),
            ),
        ]
    }

    #[test]
    fn restraint_gradients_match_central_finite_differences() {
        let system = lattice_system();
        let grid = ReceptorGrid::build(&system, "hash", "policy", 0.75).unwrap();
        for pose in lattice_poses().into_iter().skip(3).step_by(9) {
            for (name, set) in restraint_cases(&system, &pose) {
                let plain = system.evaluate_direct(&pose).unwrap();
                let with = system
                    .evaluate_direct_restrained(Some(&set), &pose)
                    .unwrap();
                let penalty = with.breakdown.constraint_penalty;
                assert_eq!(
                    with.breakdown.intermolecular,
                    plain.breakdown.intermolecular
                );
                assert_eq!(
                    with.breakdown.search_objective,
                    plain.breakdown.search_objective + penalty
                );
                if name == "interior" {
                    assert_eq!(penalty, 0.0, "{name}");
                } else {
                    assert!(penalty > 0.0, "{name}");
                }
                let analytic: Vec<f64> = with
                    .param_gradient
                    .iter()
                    .zip(&plain.param_gradient)
                    .map(|(a, b)| a - b)
                    .collect();
                let h = 1e-6;
                for dof in 0..pose.dof() {
                    let shifted = |step: f64| {
                        let mut delta = vec![0.0; pose.dof()];
                        delta[dof] = step;
                        let p = pose.retract(&delta).unwrap();
                        system
                            .evaluate_direct_restrained(Some(&set), &p)
                            .unwrap()
                            .breakdown
                            .constraint_penalty
                    };
                    let numeric = (shifted(h) - shifted(-h)) / (2.0 * h);
                    assert!(
                        (numeric - analytic[dof]).abs() < 1e-6,
                        "{name} dof {dof}: {numeric} vs {}",
                        analytic[dof]
                    );
                }
                // The grid path adds the identical restraint term.
                let g_plain = system.evaluate_grid(&grid, &pose).unwrap();
                let g_with = system
                    .evaluate_grid_restrained(Some(&set), &grid, &pose)
                    .unwrap();
                assert_eq!(g_with.breakdown.constraint_penalty, penalty);
                for ((a, b), c) in g_with
                    .param_gradient
                    .iter()
                    .zip(&g_plain.param_gradient)
                    .zip(&analytic)
                {
                    assert!((a - b - c).abs() < 1e-9);
                }
            }
        }
    }

    #[test]
    fn cartesian_restraint_gradient_matches_finite_differences() {
        let system = lattice_system();
        let pose = lattice_poses()[11].clone();
        let coords = system.evaluate_direct(&pose).unwrap().atom_coords;
        for (name, set) in restraint_cases(&system, &pose) {
            let energy = |c: &[Vec3]| {
                let mut g = vec![Vec3::ZERO; c.len()];
                set.accumulate(&system, c, &mut g).unwrap()
            };
            let mut grad = vec![Vec3::ZERO; coords.len()];
            set.accumulate(&system, &coords, &mut grad).unwrap();
            let h = 1e-6;
            for atom in 0..coords.len() {
                for axis in 0..3 {
                    let moved = |step: f64| {
                        let mut c = coords.clone();
                        let v = &mut c[atom];
                        match axis {
                            0 => v.x += step,
                            1 => v.y += step,
                            _ => v.z += step,
                        }
                        energy(&c)
                    };
                    let numeric = (moved(h) - moved(-h)) / (2.0 * h);
                    let g = [grad[atom].x, grad[atom].y, grad[atom].z][axis];
                    assert!((numeric - g).abs() < 1e-6, "{name} atom {atom} axis {axis}");
                }
            }
        }
    }

    #[test]
    fn empty_or_absent_restraints_change_nothing_bit_for_bit() {
        let system = lattice_system();
        let grid = ReceptorGrid::build(&system, "hash", "policy", 0.75).unwrap();
        let empty = RestraintSet::default();
        for pose in lattice_poses() {
            let direct = system.evaluate_direct(&pose).unwrap();
            let grid_eval = system.evaluate_grid(&grid, &pose).unwrap();
            assert_eq!(
                system
                    .evaluate_direct_restrained(Some(&empty), &pose)
                    .unwrap(),
                direct
            );
            assert_eq!(
                system
                    .evaluate_grid_restrained(Some(&empty), &grid, &pose)
                    .unwrap(),
                grid_eval
            );
            assert_eq!(direct.breakdown.constraint_penalty, 0.0);
        }
    }

    #[test]
    fn zero_force_restraint_at_its_target_is_inert() {
        let system = lattice_system();
        let pose = Pose::identity(1);
        let plain = system.evaluate_direct(&pose).unwrap();
        let at_atom = RestraintTarget::Point(plain.atom_coords[0]);
        let set = RestraintSet::new(vec![restraint(0, at_atom, 1.0, 2.0, 0.0)]);
        let with = system
            .evaluate_direct_restrained(Some(&set), &pose)
            .unwrap();
        assert_eq!(with, plain);
        assert_eq!(with.breakdown.constraint_penalty, 0.0);
    }

    #[test]
    fn final_restraints_require_every_inclusive_window_even_at_zero_weight() {
        let system = lattice_system();
        let mut coords = system.kinematics.reference_coords().to_vec();
        let point = RestraintTarget::Point(Vec3::ZERO);
        let site = RestraintTarget::ReceptorSite(0);
        coords[0] = Vec3::new(2.0, 0.0, 0.0);
        coords[1] = system.receptor_sites[0].0 + Vec3::new(3.0, 0.0, 0.0);
        let set = RestraintSet::new(vec![
            restraint(0, point, 2.0, 3.0, 1.0),
            restraint(1, site, 2.0, 3.0, 0.0),
        ]);
        assert!(set.all_satisfied(&system, &coords).unwrap());
        coords[1].x += 0.01;
        assert!(!set.all_satisfied(&system, &coords).unwrap());
        coords[0].x = f64::NAN;
        assert!(set.all_satisfied(&system, &coords).is_err());
        assert!(set.all_satisfied(&system, &[]).is_err());
    }

    #[test]
    fn restraints_are_validated() {
        let system = lattice_system();
        let pose = Pose::identity(1);
        let anchor = RestraintTarget::Point(Vec3::ZERO);
        let bad = |r: DistanceRestraint| {
            system
                .evaluate_direct_restrained(Some(&RestraintSet::new(vec![r])), &pose)
                .unwrap_err()
        };
        assert!(matches!(
            bad(restraint(4, anchor, 0.0, 1.0, 1.0)),
            EvalError::InvalidInput(_)
        ));
        assert!(matches!(
            bad(restraint(
                0,
                RestraintTarget::ReceptorSite(125),
                0.0,
                1.0,
                1.0
            )),
            EvalError::InvalidInput(_)
        ));
        assert!(matches!(
            bad(restraint(0, anchor, 2.0, 1.0, 1.0)),
            EvalError::InvalidInput(_)
        ));
        assert!(matches!(
            bad(restraint(0, anchor, -0.5, 1.0, 1.0)),
            EvalError::InvalidInput(_)
        ));
        assert!(matches!(
            bad(restraint(0, anchor, 0.0, 1.0, -1.0)),
            EvalError::InvalidInput(_)
        ));
        assert!(matches!(
            bad(restraint(0, anchor, 0.0, 1.0, f64::NAN)),
            EvalError::NonFinite(_)
        ));
        assert!(matches!(
            bad(restraint(0, anchor, 0.0, f64::INFINITY, 1.0)),
            EvalError::NonFinite(_)
        ));
        let nan_target = RestraintTarget::Point(Vec3::new(f64::NAN, 0.0, 0.0));
        assert!(matches!(
            bad(restraint(0, nan_target, 0.0, 1.0, 1.0)),
            EvalError::NonFinite(_)
        ));
        // An active lower bound at the target has no direction.
        let at_atom = RestraintTarget::Point(system.evaluate_direct(&pose).unwrap().atom_coords[0]);
        assert!(matches!(
            bad(restraint(0, at_atom, 1.0, 2.0, 1.0)),
            EvalError::SingularGeometry(_)
        ));
        let grid = ReceptorGrid::build(&system, "hash", "policy", 0.75).unwrap();
        let set = RestraintSet::new(vec![restraint(9, anchor, 0.0, 1.0, 1.0)]);
        assert!(PreparedGridEvaluator::new(&system, &grid)
            .unwrap()
            .with_restraints(&set)
            .is_err());
        assert!(PreparedDirectEvaluator::new(&system)
            .unwrap()
            .with_restraints(&set)
            .is_err());
        assert!(FixedChartObjective::direct(&system, pose)
            .unwrap()
            .with_restraints(&set)
            .is_err());
    }

    #[test]
    fn prepared_and_fixed_chart_paths_include_restraints_bit_for_bit() {
        let system = lattice_system();
        let grid = ReceptorGrid::build(&system, "hash", "policy", 0.75).unwrap();
        let base = lattice_poses()[6].clone();
        let (_, set) = restraint_cases(&system, &base).remove(4);
        let prepared_grid = PreparedGridEvaluator::new(&system, &grid)
            .unwrap()
            .with_restraints(&set)
            .unwrap();
        let prepared_direct = PreparedDirectEvaluator::new(&system)
            .unwrap()
            .with_restraints(&set)
            .unwrap();
        for pose in lattice_poses() {
            let g = system
                .evaluate_grid_restrained(Some(&set), &grid, &pose)
                .unwrap();
            assert_eq!(prepared_grid.evaluate_pose(&pose).unwrap(), g);
            let d = system.evaluate_direct_restrained(Some(&set), &pose);
            assert_eq!(prepared_direct.evaluate_pose(&pose).ok(), d.ok());
        }
        let plain = FixedChartObjective::grid(&system, &grid, base.clone()).unwrap();
        let checked = FixedChartObjective::grid(&system, &grid, base.clone())
            .unwrap()
            .with_restraints(&set)
            .unwrap();
        let fast = FixedChartObjective::prepared_grid(prepared_grid, base.clone()).unwrap();
        let z = vec![0.05; checked.dimension()];
        let (mut g0, mut g1, mut g2) = (vec![0.0; z.len()], vec![0.0; z.len()], vec![0.0; z.len()]);
        let e0 = plain.evaluate(&z, &mut g0).unwrap();
        let e1 = checked.evaluate(&z, &mut g1).unwrap();
        let e2 = fast.evaluate(&z, &mut g2).unwrap();
        assert_ne!(e0, e1);
        assert_eq!((e1.to_bits(), &g1), (e2.to_bits(), &g2));
    }

    /// Reference `BTreeSet` validation matching the original implementation
    /// order and error messages verbatim.
    fn reference_validate(system: &MolecularSystem) -> Result<(), EvalError> {
        system.search_box.validate()?;
        system.scorer.validate_weights()?;
        if system.scoring_profile() != ScoringProfileId::Vina
            && system.scorer.weights
                != VinaWeights::from(profile_for(system.scoring_profile()).weights())
        {
            return Err(EvalError::InvalidInput(
                "scorer weights disagree with the pinned weights of the scoring profile",
            ));
        }
        if system.receptor_sites.is_empty() || system.ligand_sites.is_empty() {
            return Err(EvalError::InvalidInput(
                "receptor and ligand each need at least one XS site",
            ));
        }
        for (position, site) in &system.receptor_sites {
            if !position.is_finite() {
                return Err(EvalError::NonFinite("receptor coordinates"));
            }
            site.validate(system.scoring_profile())?;
        }
        let mut atoms = BTreeSet::new();
        for site in &system.ligand_sites {
            site.validate(system.scoring_profile())?;
            if site.atom_index >= system.kinematics.reference_coords().len()
                || !atoms.insert(site.atom_index)
            {
                return Err(EvalError::InvalidInput(
                    "ligand site atom indices must be unique and in range",
                ));
            }
        }
        let mut pairs = BTreeSet::new();
        for &(a, b) in &system.intra_pairs {
            if a >= b || b >= system.ligand_sites.len() || !pairs.insert((a, b)) {
                return Err(EvalError::InvalidInput(
                    "intramolecular pairs must be unique, in range and ordered a < b",
                ));
            }
        }
        Ok(())
    }

    fn sized_system(
        atom_count: usize,
        site_indices: &[usize],
        intra_pairs: Vec<(usize, usize)>,
    ) -> MolecularSystem {
        let site =
            |index| XsSiteTemplate::from_type_id(index, (index % XS_TYPE_COUNT) as u8).unwrap();
        let coords: Vec<Vec3> = (0..atom_count)
            .map(|i| Vec3::new(i as f64 * 0.5, 0.0, 0.0))
            .collect();
        MolecularSystem {
            receptor_sites: vec![(Vec3::new(0.0, 4.0, 0.0), site(0))],
            ligand_sites: site_indices.iter().copied().map(site).collect(),
            intra_pairs,
            kinematics: MolecularKinematics::new(coords, Vec3::ZERO, vec![]).unwrap(),
            scorer: VinaPairScorer::default(),
            search_box: SearchBox::new(Vec3::ZERO, Vec3::new(10.0, 10.0, 10.0)).unwrap(),
        }
    }

    #[test]
    fn validate_matches_btreeset_reference_across_mask_boundaries_and_precedence() {
        // Valid systems at and around the 64-bit mask boundary, including mixed
        // sparse-atoms / mask-pairs (atom_count > 64, site_count <= 64).
        for (atom_count, site_count) in [
            (1, 1),
            (2, 2),
            (63, 63),
            (64, 64),
            (65, 64),
            (65, 65),
            (70, 64),
            (70, 66),
        ] {
            let indices: Vec<usize> = (0..site_count).map(|i| atom_count - 1 - i).collect();
            let mut full_pairs = Vec::new();
            for a in 0..site_count {
                for b in (a + 1)..site_count {
                    full_pairs.push((a, b));
                }
            }
            for pairs in [
                Vec::new(),
                full_pairs.clone(),
                full_pairs.into_iter().rev().collect(),
            ] {
                let sys = sized_system(atom_count, &indices, pairs);
                assert_eq!(sys.validate(), reference_validate(&sys));
                assert_eq!(sys.validate(), Ok(()));
            }
        }

        // Boundary duplicates, out-of-range indices, and malformed pairs for both
        // fast-path (<= 64) and sparse-fallback (> 64) regimes.
        for n in [1usize, 2, 63, 64, 65, 66] {
            let valid_indices: Vec<usize> = (0..n).collect();
            let base = sized_system(n, &valid_indices, vec![]);

            // Duplicate atom index at start, end, and non-adjacent positions.
            if n >= 2 {
                for (dst, src) in [(1, 0), (n - 1, 0), (n - 1, n - 2)] {
                    let mut sys = base.clone();
                    sys.ligand_sites[dst].atom_index = sys.ligand_sites[src].atom_index;
                    assert_eq!(sys.validate(), reference_validate(&sys));
                    assert!(sys.validate().is_err());
                }
            }

            // Out-of-range atom indices.
            for bad_index in [n, n + 1, usize::MAX] {
                let mut sys = base.clone();
                sys.ligand_sites[n - 1].atom_index = bad_index;
                assert_eq!(sys.validate(), reference_validate(&sys));
                assert!(sys.validate().is_err());
            }

            // More ligand sites than reference atoms (e.g. 65 sites with 64 atoms).
            let mut extra_site = base.clone();
            extra_site
                .ligand_sites
                .push(XsSiteTemplate::from_type_id(0, 0).unwrap());
            assert_eq!(extra_site.validate(), reference_validate(&extra_site));
            assert!(extra_site.validate().is_err());

            // Error precedence: invalid site template must beat duplicate/out-of-range
            // atom index on the same site, and ligand atom error must beat pair error.
            let mut site_precedence = base.clone();
            site_precedence.ligand_sites[n - 1].atom_index = usize::MAX;
            site_precedence.ligand_sites[n - 1].xs_type_id = XS_TYPE_COUNT as u8;
            site_precedence.intra_pairs = vec![(0, 0)];
            assert_eq!(
                site_precedence.validate(),
                reference_validate(&site_precedence)
            );
            assert_eq!(
                site_precedence.validate(),
                Err(EvalError::InvalidInput("unknown XS type ID"))
            );

            let mut radius_precedence = base.clone();
            radius_precedence.ligand_sites[n - 1].atom_index = 0;
            radius_precedence.ligand_sites[n - 1].radius_angstrom = 99.0;
            radius_precedence.intra_pairs = vec![(0, 0)];
            assert_eq!(
                radius_precedence.validate(),
                reference_validate(&radius_precedence)
            );
            assert_eq!(
                radius_precedence.validate(),
                Err(EvalError::InvalidInput(
                    "XS site parameters disagree with their XS type ID"
                ))
            );

            let mut atom_before_pair = base.clone();
            atom_before_pair.ligand_sites[0].atom_index = n;
            atom_before_pair.intra_pairs = vec![(0, 0)];
            assert_eq!(
                atom_before_pair.validate(),
                reference_validate(&atom_before_pair)
            );
            assert_eq!(
                atom_before_pair.validate(),
                Err(EvalError::InvalidInput(
                    "ligand site atom indices must be unique and in range"
                ))
            );

            // Pair edge cases: self, reversed, out-of-range, and duplicate pairs.
            let mut bad_pairs = vec![
                vec![(0, 0)],
                vec![(n - 1, n - 1)],
                vec![(0, n)],
                vec![(n - 1, n)],
                vec![(usize::MAX, usize::MAX)],
            ];
            if n >= 2 {
                bad_pairs.push(vec![(1, 0)]);
                bad_pairs.push(vec![(n - 1, n - 2)]);
                bad_pairs.push(vec![(0, 1), (0, 1)]);
                bad_pairs.push(vec![(0, n - 1), (0, n - 1)]);
                bad_pairs.push(vec![(n - 2, n - 1), (n - 2, n - 1)]);
            }
            if n >= 3 {
                bad_pairs.push(vec![(0, n - 1), (1, 2), (0, n - 1)]);
            }
            for pairs in bad_pairs {
                let mut sys = base.clone();
                sys.intra_pairs = pairs;
                assert_eq!(sys.validate(), reference_validate(&sys));
                assert_eq!(
                    sys.validate(),
                    Err(EvalError::InvalidInput(
                        "intramolecular pairs must be unique, in range and ordered a < b"
                    ))
                );
            }
        }
    }

    #[test]
    fn validate_matches_btreeset_reference_on_deterministic_fuzz() {
        let mut state = 0x5EED_CAFE_1234_5678u64;
        let mut next_u64 = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            state
        };
        let sizes = [1usize, 3, 16, 63, 64, 65, 72];
        for case in 0..200 {
            let atom_count = sizes[(next_u64() as usize) % sizes.len()];
            let site_count = 1 + (next_u64() as usize) % (atom_count + 2);
            let mut indices = Vec::with_capacity(site_count);
            for i in 0..site_count {
                let idx = if case % 3 == 0 && i < atom_count {
                    i
                } else {
                    (next_u64() as usize) % (atom_count + 2)
                };
                indices.push(idx);
            }
            let pair_count = (next_u64() as usize) % 24;
            let mut pairs = Vec::with_capacity(pair_count);
            for _ in 0..pair_count {
                let a = (next_u64() as usize) % (site_count + 2);
                let b = (next_u64() as usize) % (site_count + 2);
                pairs.push((a, b));
            }
            let mut sys = sized_system(atom_count, &indices, pairs);
            if case % 17 == 0 {
                let bad_pos = (next_u64() as usize) % sys.ligand_sites.len();
                sys.ligand_sites[bad_pos].radius_angstrom = -1.0;
            }
            assert_eq!(sys.validate(), reference_validate(&sys), "case {case}");
        }
    }
}
