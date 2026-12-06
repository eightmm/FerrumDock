//! Pose-dependent FerrumScore evaluation (WS23 F02/F03, CPU FP64 reference).
//!
//! A [`FerrumPoseEvaluator`] owns everything that does not depend on the pose:
//! the rigid receptor, element-pair mixing, checked intra-pair membership,
//! H-bond/charge/hydrophobe membership with the receptor frames, and the
//! ligand [`MolecularKinematics`]. One call then maps a [`Pose`] to ligand
//! coordinates, evaluates S0 and the selected S1/S2 interactions on the heavy
//! atoms, scatters the heavy-atom derivatives into prepared atom order and
//! projects them through the existing SE(3)+torsion kinematics. Cone axes,
//! group centers and bond qualities come from the coordinates of that pose.
//!
//! The box penalty is reported and differentiated separately from the physical
//! energy: [`FerrumPoseEvaluation::search_objective`] adds it, the score does
//! not. All derivatives are `dE/dx` (not forces), in kcal/mol per angstrom,
//! radian, or per [`LocalChart`] coordinate.
use crate::ferrum::{FerrumAtom, IntraPair, PreparedPhysical, S1Terms, PROFILE_ID, S1_PROFILE_ID};
use crate::ferrum_interactions::{InteractionFeatures, PreparedInteractions};
use crate::ferrum_s2::{PreparedS2, S2Parameters, S2Side, S2Terms, S2_PROFILE_ID};
use crate::molecular::SearchBox;
use fd_core::{EvalError, LocalChart, MolecularKinematics, Pose, Vec3};
use std::collections::BTreeSet;

/// Largest disagreement, in angstroms, between a ligand heavy atom and the
/// kinematics reference coordinate it is mapped to.
const REFERENCE_TOLERANCE_ANGSTROM: f64 = 1e-6;

#[derive(Clone, Debug, PartialEq)]
pub struct FerrumPoseEvaluator {
    kinematics: MolecularKinematics,
    /// Heavy-atom row -> prepared (kinematics) atom index.
    heavy_atoms: Vec<usize>,
    physical: PreparedPhysical,
    interactions: Option<PreparedInteractions>,
    s2: Option<Box<PreparedS2>>,
    search_box: Option<SearchBox>,
}

/// Reusable output and work buffers; sized on first use and kept afterwards.
#[derive(Clone, Debug, Default)]
pub struct FerrumScratch {
    coords: Vec<Vec3>,
    heavy: Vec<Vec3>,
    physical_gradients: Vec<Vec3>,
    interaction_gradients: Vec<Vec3>,
    heavy_gradients: Vec<Vec3>,
    box_atom_gradients: Vec<Vec3>,
    box_full_gradients: Vec<Vec3>,
    atom_gradients: Vec<Vec3>,
    box_param_gradient: Vec<f64>,
    energy_gradient: Vec<f64>,
    objective_gradient: Vec<f64>,
}

impl FerrumScratch {
    pub fn new() -> Self {
        Self::default()
    }
    /// Prepared-atom-order ligand coordinates of the last pose evaluation.
    pub fn coordinates(&self) -> &[Vec3] {
        &self.coords
    }
    /// `dE/dx` of the score (no box penalty) per heavy atom.
    pub fn heavy_gradients(&self) -> &[Vec3] {
        &self.heavy_gradients
    }
    /// `dE/dx` of the score per prepared atom; hydrogens are exactly zero.
    pub fn atom_gradients(&self) -> &[Vec3] {
        &self.atom_gradients
    }
    /// Derivative of the score with respect to a [`Pose::retract`] increment at
    /// zero: `[translation, world rotation, torsions]`.
    pub fn energy_gradient(&self) -> &[f64] {
        &self.energy_gradient
    }
    /// Same layout for [`FerrumPoseEvaluation::search_objective`].
    pub fn objective_gradient(&self) -> &[f64] {
        &self.objective_gradient
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FerrumPoseEvaluation {
    pub profile: &'static str,
    /// Interaction terms are exactly zero for the S0 profile.
    pub terms: S1Terms,
    /// Present only for the explicitly parameterized S2 profile.
    pub s2_terms: Option<S2Terms>,
    /// Zero without a box. Not part of [`Self::energy`].
    pub box_penalty: f64,
}

impl FerrumPoseEvaluation {
    /// Physical energy plus the declared profile’s interaction terms.
    pub fn energy(&self) -> f64 {
        self.s2_terms
            .map_or_else(|| self.terms.total(), |s| self.terms.total() + s.total())
    }
    pub fn search_objective(&self) -> f64 {
        self.energy() + self.box_penalty
    }
}

impl FerrumPoseEvaluator {
    /// S0 evaluator. `ligand` holds the heavy atoms in row order at the
    /// reference conformer of `kinematics`; `heavy_atoms[row]` is that atom's
    /// index in the kinematics (prepared) order.
    pub fn new(
        receptor: &[FerrumAtom],
        ligand: &[FerrumAtom],
        heavy_atoms: &[usize],
        intra_pairs: &[IntraPair],
        kinematics: MolecularKinematics,
    ) -> Result<Self, EvalError> {
        Self::build(receptor, ligand, heavy_atoms, intra_pairs, kinematics, None)
    }

    /// S1 evaluator with caller-declared features in heavy-atom rows.
    pub fn new_s1(
        receptor: &[FerrumAtom],
        ligand: &[FerrumAtom],
        heavy_atoms: &[usize],
        intra_pairs: &[IntraPair],
        kinematics: MolecularKinematics,
        receptor_features: &InteractionFeatures,
        ligand_features: &InteractionFeatures,
    ) -> Result<Self, EvalError> {
        Self::build(
            receptor,
            ligand,
            heavy_atoms,
            intra_pairs,
            kinematics,
            Some((receptor_features, ligand_features)),
        )
    }

    /// Caller-declared cumulative S2. Both sides use the same heavy-atom order
    /// for S1 and S2 features. This coordinate-level API cannot inspect bonds,
    /// aromaticity or atom formal charges. Callers must validate cycles against
    /// authoritative aromatic edges (including closure), C–X donor connectivity
    /// and acceptor/group chemistry against the exact prepared molecular graph
    /// before passing either side. The CLI performs these checks for v2 files.
    pub fn new_s2(
        receptor: &[FerrumAtom],
        ligand: &[FerrumAtom],
        heavy_atoms: &[usize],
        intra_pairs: &[IntraPair],
        kinematics: MolecularKinematics,
        sides: (&S2Side, &S2Side),
        parameters: S2Parameters,
    ) -> Result<Self, EvalError> {
        let mut evaluator = Self::new_s1(
            receptor,
            ligand,
            heavy_atoms,
            intra_pairs,
            kinematics,
            &sides.0.s1,
            &sides.1.s1,
        )?;
        evaluator.s2 = Some(Box::new(PreparedS2::new(
            receptor, ligand, sides.0, sides.1, parameters,
        )?));
        Ok(evaluator)
    }

    fn build(
        receptor: &[FerrumAtom],
        ligand: &[FerrumAtom],
        heavy_atoms: &[usize],
        intra_pairs: &[IntraPair],
        kinematics: MolecularKinematics,
        features: Option<(&InteractionFeatures, &InteractionFeatures)>,
    ) -> Result<Self, EvalError> {
        if heavy_atoms.len() != ligand.len() {
            return Err(EvalError::InvalidInput(
                "FerrumScore heavy-atom map length differs from ligand heavy atoms",
            ));
        }
        let reference = kinematics.reference_coords();
        let mut seen = BTreeSet::new();
        for (atom, &prepared) in ligand.iter().zip(heavy_atoms) {
            if prepared >= reference.len() || !seen.insert(prepared) {
                return Err(EvalError::InvalidInput(
                    "FerrumScore heavy-atom map is out of range or repeats an atom",
                ));
            }
            let gap = (reference[prepared] - atom.position).norm();
            if gap.is_nan() || gap > REFERENCE_TOLERANCE_ANGSTROM {
                return Err(EvalError::InvalidInput(
                    "FerrumScore heavy-atom map disagrees with the kinematics reference",
                ));
            }
        }
        let physical = PreparedPhysical::new(receptor, ligand, intra_pairs)?;
        let interactions = features
            .map(|(rec, lig)| PreparedInteractions::new(receptor, ligand.len(), rec, lig))
            .transpose()?;
        Ok(Self {
            kinematics,
            heavy_atoms: heavy_atoms.to_vec(),
            physical,
            interactions,
            s2: None,
            search_box: None,
        })
    }

    /// Add a box penalty on every ligand heavy atom center, reported apart from
    /// the score.
    pub fn with_search_box(mut self, search_box: SearchBox) -> Result<Self, EvalError> {
        search_box.validate()?;
        self.search_box = Some(search_box);
        Ok(self)
    }

    pub fn profile_id(&self) -> &'static str {
        if self.s2.is_some() {
            S2_PROFILE_ID
        } else if self.interactions.is_some() {
            S1_PROFILE_ID
        } else {
            PROFILE_ID
        }
    }

    pub fn kinematics(&self) -> &MolecularKinematics {
        &self.kinematics
    }

    /// Number of tangent parameters `6 + torsions`.
    pub fn dof(&self) -> usize {
        6 + self.kinematics.joints().len()
    }

    pub fn heavy_atoms(&self) -> &[usize] {
        &self.heavy_atoms
    }

    /// Cartesian core: score, box penalty and heavy-atom `dE/dx` at explicit
    /// heavy-atom coordinates. Results land in `scratch`; the projected
    /// gradients are untouched.
    pub fn evaluate_heavy(
        &self,
        heavy: &[Vec3],
        scratch: &mut FerrumScratch,
    ) -> Result<FerrumPoseEvaluation, EvalError> {
        let n = self.heavy_atoms.len();
        scratch.physical_gradients.resize(n, Vec3::ZERO);
        let physical = self
            .physical
            .evaluate_into(heavy, &mut scratch.physical_gradients)?;
        let mut terms = S1Terms {
            physical,
            ..S1Terms::default()
        };
        scratch.heavy_gradients.clear();
        match &self.interactions {
            None => scratch
                .heavy_gradients
                .extend_from_slice(&scratch.physical_gradients),
            Some(plan) => {
                scratch.interaction_gradients.resize(n, Vec3::ZERO);
                let t = plan.evaluate_into(heavy, &mut scratch.interaction_gradients)?;
                terms.hydrophobic = t.hydrophobic;
                terms.hydrogen_bond = t.hydrogen_bond;
                terms.screened_formal_charge = t.screened_formal_charge;
                scratch.heavy_gradients.extend(
                    scratch
                        .physical_gradients
                        .iter()
                        .zip(&scratch.interaction_gradients)
                        .map(|(a, b)| *a + *b),
                );
            }
        }
        let mut box_penalty = 0.0;
        scratch.box_atom_gradients.clear();
        if let Some(search_box) = &self.search_box {
            scratch.box_atom_gradients.resize(n, Vec3::ZERO);
            for (row, &position) in heavy.iter().enumerate() {
                let (energy, gradient) = search_box.penalty(position);
                box_penalty += energy;
                scratch.box_atom_gradients[row] = gradient;
            }
        }
        let evaluation = FerrumPoseEvaluation {
            profile: self.profile_id(),
            terms,
            s2_terms: self
                .s2
                .as_ref()
                .map(|plan| plan.accumulate(heavy, &mut scratch.heavy_gradients))
                .transpose()?,
            box_penalty,
        };
        if !evaluation.search_objective().is_finite()
            || scratch.heavy_gradients.iter().any(|g| !g.is_finite())
            || scratch.box_atom_gradients.iter().any(|g| !g.is_finite())
        {
            return Err(EvalError::NonFinite("FerrumScore pose evaluation"));
        }
        Ok(evaluation)
    }

    /// Evaluate `pose`: kinematics, heavy-atom gather, [`Self::evaluate_heavy`],
    /// scatter into prepared order and projection of both the score and the
    /// search objective through [`MolecularKinematics::project_gradient`].
    pub fn evaluate(
        &self,
        pose: &Pose,
        scratch: &mut FerrumScratch,
    ) -> Result<FerrumPoseEvaluation, EvalError> {
        let atoms = self.kinematics.reference_coords().len();
        scratch.coords.resize(atoms, Vec3::ZERO);
        self.kinematics.apply_pose(pose, &mut scratch.coords)?;
        let mut heavy = std::mem::take(&mut scratch.heavy);
        heavy.clear();
        heavy.extend(self.heavy_atoms.iter().map(|&i| scratch.coords[i]));
        let result = self.evaluate_heavy(&heavy, scratch);
        scratch.heavy = heavy;
        let evaluation = result?;

        scratch.atom_gradients.clear();
        scratch.atom_gradients.resize(atoms, Vec3::ZERO);
        for (row, &atom) in self.heavy_atoms.iter().enumerate() {
            scratch.atom_gradients[atom] = scratch.heavy_gradients[row];
        }
        scratch.energy_gradient.resize(pose.dof(), 0.0);
        self.kinematics.project_gradient(
            pose,
            &scratch.coords,
            &scratch.atom_gradients,
            &mut scratch.energy_gradient,
        )?;
        scratch.objective_gradient.clear();
        scratch
            .objective_gradient
            .extend_from_slice(&scratch.energy_gradient);
        if self.search_box.is_some() {
            // Projection is linear, so the box part is projected on its own.
            scratch.box_full_gradients.clear();
            scratch.box_full_gradients.resize(atoms, Vec3::ZERO);
            for (row, &atom) in self.heavy_atoms.iter().enumerate() {
                scratch.box_full_gradients[atom] = scratch.box_atom_gradients[row];
            }
            scratch.box_param_gradient.resize(pose.dof(), 0.0);
            self.kinematics.project_gradient(
                pose,
                &scratch.coords,
                &scratch.box_full_gradients,
                &mut scratch.box_param_gradient,
            )?;
            for (o, b) in scratch
                .objective_gradient
                .iter_mut()
                .zip(&scratch.box_param_gradient)
            {
                *o += *b;
            }
        }
        if scratch.objective_gradient.iter().any(|g| !g.is_finite()) {
            return Err(EvalError::NonFinite("FerrumScore projected gradient"));
        }
        Ok(evaluation)
    }

    /// Evaluate at chart coordinates `z` around `chart.base()` and write the
    /// derivative of the score (`score_out`) and of the search objective
    /// (`objective_out`) with respect to `z`, using the exact SO(3) left
    /// Jacobian away from the chart origin.
    pub fn evaluate_chart(
        &self,
        chart: &LocalChart,
        z: &[f64],
        scratch: &mut FerrumScratch,
        score_out: &mut [f64],
        objective_out: &mut [f64],
    ) -> Result<FerrumPoseEvaluation, EvalError> {
        let pose = chart.pose_at(z)?;
        let evaluation = self.evaluate(&pose, scratch)?;
        chart.pullback_gradient(z, &scratch.energy_gradient, score_out)?;
        chart.pullback_gradient(z, &scratch.objective_gradient, objective_out)?;
        Ok(evaluation)
    }
}
