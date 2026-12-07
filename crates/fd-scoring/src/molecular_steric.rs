//! Additive FP64 intermolecular repulsion for steric Hamiltonian exchange.

use super::*;
use crate::{repulsion_terms, RepulsionGrid};

/// Weighted intermolecular repulsion and its derivatives, with no intramolecular,
/// box, or distance-restraint contribution.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RepulsionEvaluation {
    pub energy: f64,
    /// Cartesian gradient in prepared atom order.
    pub atom_gradients: Vec<Vec3>,
    /// Pose tangent derivative at zero retraction.
    pub param_gradient: Vec<f64>,
}

impl MolecularSystem {
    pub(crate) fn validate_repulsion_weight(&self) -> Result<(), EvalError> {
        if !self.scorer.weights.repulsion.is_finite() || self.scorer.weights.repulsion < 0.0 {
            return Err(EvalError::InvalidInput(
                "steric exchange requires a finite nonnegative repulsion weight",
            ));
        }
        Ok(())
    }

    /// Direct weighted repulsion, with the baseline cutoff and contact derivative.
    /// Coincident centers reject because their Cartesian derivative is undefined.
    pub fn evaluate_direct_repulsion(&self, pose: &Pose) -> Result<RepulsionEvaluation, EvalError> {
        self.validate()?;
        self.validate_repulsion_weight()?;
        let mut coords = vec![Vec3::ZERO; self.kinematics.reference_coords().len()];
        self.kinematics.apply_pose(pose, &mut coords)?;
        let mut result = RepulsionEvaluation::default();
        self.repulsion_into(pose, &coords, &mut result, |site, position| {
            self.direct_site_repulsion(site, position)
        })?;
        Ok(result)
    }

    /// Evaluate the analytic soft objective. Lambda 1 uses the reference
    /// evaluator directly, including its exact energy and gradient bits.
    pub fn evaluate_direct_steric(
        &self,
        restraints: Option<&RestraintSet>,
        pose: &Pose,
        lambda: f64,
    ) -> Result<MolecularEvaluation, EvalError> {
        validate_lambda(lambda)?;
        let mut evaluation = self.evaluate_direct_restrained(restraints, pose)?;
        if lambda != 1.0 {
            self.validate_repulsion_weight()?;
            let mut repulsion = RepulsionEvaluation::default();
            self.repulsion_into(
                pose,
                &evaluation.atom_coords,
                &mut repulsion,
                |site, position| self.direct_site_repulsion(site, position),
            )?;
            apply_repulsion(
                lambda,
                &mut evaluation.breakdown,
                &mut evaluation.atom_gradients,
                &mut evaluation.param_gradient,
                &repulsion,
            )?;
        }
        Ok(evaluation)
    }

    fn direct_site_repulsion(
        &self,
        ligand: &XsSiteTemplate,
        position: Vec3,
    ) -> Result<(f64, Vec3), EvalError> {
        let profile = profile_for(self.scoring_profile());
        let shapes = profile.shapes();
        let weight = self.scorer.weights.repulsion;
        let mut energy = 0.0;
        let mut gradient = Vec3::ZERO;
        for (position_receptor, receptor) in &self.receptor_sites {
            let delta = position - *position_receptor;
            let r = delta.norm();
            if !r.is_finite() {
                return Err(EvalError::NonFinite("pair distance"));
            }
            if r == 0.0 {
                return Err(EvalError::SingularGeometry(
                    "coincident atom centers have no defined radial Cartesian gradient",
                ));
            }
            if r < profile.cutoff_angstrom() {
                let d = r - ligand.radius_angstrom - receptor.radius_angstrom;
                let (e, radial) = repulsion_terms(&shapes, d);
                energy += e * weight;
                gradient = gradient + radial_gradient(delta, r, radial * weight);
            }
        }
        Ok((energy, gradient))
    }

    fn repulsion_into(
        &self,
        pose: &Pose,
        coords: &[Vec3],
        result: &mut RepulsionEvaluation,
        mut site_value: impl FnMut(&XsSiteTemplate, Vec3) -> Result<(f64, Vec3), EvalError>,
    ) -> Result<(), EvalError> {
        result.energy = 0.0;
        result.atom_gradients.clear();
        result.atom_gradients.resize(coords.len(), Vec3::ZERO);
        for ligand in &self.ligand_sites {
            let atom = ligand.atom_index;
            let (energy, gradient) = site_value(ligand, coords[atom])?;
            result.energy += energy;
            result.atom_gradients[atom] = gradient;
        }
        if !result.energy.is_finite() || result.energy < 0.0 {
            return Err(EvalError::NonFinite("intermolecular repulsion"));
        }
        result.param_gradient.resize(pose.dof(), 0.0);
        self.kinematics.project_gradient(
            pose,
            coords,
            &result.atom_gradients,
            &mut result.param_gradient,
        )
    }
}

/// Reference grid and its separately interpolated weighted repulsion on the
/// same lattice. At an interior cell face the existing cell-selection rule
/// chooses the derivative. Outside a box face the clamped component has zero
/// derivative on that axis. The reference box penalty still applies in full.
#[derive(Clone, Copy, Debug)]
pub struct PreparedStericGridEvaluator<'a> {
    reference: PreparedGridEvaluator<'a>,
    repulsion: &'a RepulsionGrid,
}

impl<'a> PreparedStericGridEvaluator<'a> {
    pub fn new(
        reference: PreparedGridEvaluator<'a>,
        repulsion: &'a RepulsionGrid,
    ) -> Result<Self, EvalError> {
        repulsion.check_matches(reference.grid)?;
        Ok(Self {
            reference,
            repulsion,
        })
    }

    /// Isolated interpolated repulsion in the same pose coordinates as the
    /// reference evaluator.
    pub fn evaluate_repulsion(&self, pose: &Pose) -> Result<RepulsionEvaluation, EvalError> {
        let system = self.reference.system;
        let mut coords = vec![Vec3::ZERO; system.kinematics.reference_coords().len()];
        system.kinematics.apply_pose(pose, &mut coords)?;
        let mut result = RepulsionEvaluation::default();
        self.repulsion_into(pose, &coords, &mut result)?;
        Ok(result)
    }

    pub fn evaluate_pose_with_scratch<'s>(
        &self,
        pose: &Pose,
        lambda: f64,
        scratch: &'s mut GridEvalScratch,
    ) -> Result<PoseEvalView<'s>, EvalError> {
        validate_lambda(lambda)?;
        let mut breakdown = self.reference.evaluate_into(pose, scratch)?;
        if lambda != 1.0 {
            self.repulsion_into(pose, &scratch.atom_coords, &mut scratch.repulsion)?;
            apply_repulsion(
                lambda,
                &mut breakdown,
                &mut scratch.atom_gradients,
                &mut scratch.param_gradient,
                &scratch.repulsion,
            )?;
        }
        Ok(scratch.view(breakdown))
    }

    fn repulsion_into(
        &self,
        pose: &Pose,
        coords: &[Vec3],
        result: &mut RepulsionEvaluation,
    ) -> Result<(), EvalError> {
        self.reference
            .system
            .repulsion_into(pose, coords, result, |site, position| {
                self.repulsion.evaluate_point(site.xs_type_id, position)
            })
    }
}

fn validate_lambda(lambda: f64) -> Result<(), EvalError> {
    if !lambda.is_finite() || !(0.0..=1.0).contains(&lambda) {
        return Err(EvalError::InvalidInput("steric lambda must be in [0, 1]"));
    }
    Ok(())
}

fn apply_repulsion(
    lambda: f64,
    breakdown: &mut EnergyBreakdown,
    atoms: &mut [Vec3],
    params: &mut [f64],
    repulsion: &RepulsionEvaluation,
) -> Result<(), EvalError> {
    let factor = lambda - 1.0;
    let correction = factor * repulsion.energy;
    breakdown.intermolecular += correction;
    breakdown.search_objective += correction;
    for (gradient, &repulsive) in atoms.iter_mut().zip(&repulsion.atom_gradients) {
        *gradient = *gradient + repulsive * factor;
    }
    for (gradient, &repulsive) in params.iter_mut().zip(&repulsion.param_gradient) {
        *gradient += repulsive * factor;
    }
    if !breakdown.intermolecular.is_finite()
        || !breakdown.search_objective.is_finite()
        || !atoms.iter().all(|g| g.is_finite())
        || !params.iter().all(|g| g.is_finite())
    {
        return Err(EvalError::NonFinite("soft steric energy or gradient"));
    }
    Ok(())
}
