//! Opt-in flat-bottom distance restraints between a ligand atom and a fixed
//! point or receptor atom. They feed `EnergyBreakdown::constraint_penalty` and
//! the search objective only; they are not part of any scoring profile or of a
//! reported score. Distances are in angstroms, energies in kcal/mol.
use crate::molecular::MolecularSystem;
use fd_core::{EvalError, Vec3};

/// What the ligand atom is held relative to.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RestraintTarget {
    /// A fixed point in the receptor frame (pharmacophore anchor, catalytic atom).
    Point(Vec3),
    /// An index into `MolecularSystem::receptor_sites`.
    ReceptorSite(usize),
}

/// `E = 0.5 k (lower - d)^2` for `d < lower`, `0.5 k (d - upper)^2` for
/// `d > upper` and zero in between, where `d` is the distance from the ligand
/// atom to the target. The atom index addresses the prepared ligand atom order
/// (hydrogens included), the order of `MolecularEvaluation::atom_coords`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DistanceRestraint {
    pub ligand_atom: usize,
    pub target: RestraintTarget,
    pub lower_angstrom: f64,
    pub upper_angstrom: f64,
    /// kcal/(mol angstrom^2).
    pub force_constant: f64,
}

impl DistanceRestraint {
    // Both paths use the same validated atom order and receptor frame.
    fn displacement(
        &self,
        system: &MolecularSystem,
        coords: &[Vec3],
    ) -> Result<(Vec3, f64), EvalError> {
        let target = match self.target {
            RestraintTarget::Point(p) => p,
            RestraintTarget::ReceptorSite(i) => system.receptor_sites[i].0,
        };
        let delta = coords[self.ligand_atom] - target;
        let distance = delta.norm();
        if !distance.is_finite() {
            return Err(EvalError::NonFinite("restraint distance"));
        }
        Ok((delta, distance))
    }

    fn validate(&self, ligand_atoms: usize, receptor_sites: usize) -> Result<(), EvalError> {
        if self.ligand_atom >= ligand_atoms {
            return Err(EvalError::InvalidInput(
                "restraint ligand atom out of range",
            ));
        }
        match self.target {
            RestraintTarget::Point(p) if !p.is_finite() => {
                return Err(EvalError::NonFinite("restraint target"));
            }
            RestraintTarget::ReceptorSite(i) if i >= receptor_sites => {
                return Err(EvalError::InvalidInput(
                    "restraint receptor site out of range",
                ));
            }
            _ => {}
        }
        if !self.lower_angstrom.is_finite()
            || !self.upper_angstrom.is_finite()
            || !self.force_constant.is_finite()
        {
            return Err(EvalError::NonFinite("restraint parameters"));
        }
        if self.lower_angstrom < 0.0 || self.lower_angstrom > self.upper_angstrom {
            return Err(EvalError::InvalidInput(
                "restraint bounds need 0 <= lower <= upper",
            ));
        }
        if self.force_constant < 0.0 {
            return Err(EvalError::InvalidInput(
                "restraint force constant must be non-negative",
            ));
        }
        Ok(())
    }
}

/// An ordered, possibly empty list of restraints. Empty sets add exactly `0.0`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RestraintSet {
    restraints: Vec<DistanceRestraint>,
}

impl RestraintSet {
    pub fn new(restraints: Vec<DistanceRestraint>) -> Self {
        Self { restraints }
    }

    pub fn restraints(&self) -> &[DistanceRestraint] {
        &self.restraints
    }

    pub fn is_empty(&self) -> bool {
        self.restraints.is_empty()
    }

    /// Check indices, bounds and force constants against `system`. Receptor
    /// coordinates were already checked by [`MolecularSystem::validate`].
    pub fn validate(&self, system: &MolecularSystem) -> Result<(), EvalError> {
        let atoms = system.kinematics.reference_coords().len();
        self.restraints
            .iter()
            .try_for_each(|r| r.validate(atoms, system.receptor_sites.len()))
    }

    /// Test every inclusive distance window on unrounded final coordinates.
    /// This is a geometric predicate, not a zero-energy test: a zero-weight
    /// window still applies. The empty set imposes no conditions.
    pub fn all_satisfied(
        &self,
        system: &MolecularSystem,
        coords: &[Vec3],
    ) -> Result<bool, EvalError> {
        self.validate(system)?;
        if coords.len() != system.kinematics.reference_coords().len() {
            return Err(EvalError::InvalidInput(
                "restraint coordinate count mismatch",
            ));
        }
        let mut passed = true;
        for r in &self.restraints {
            let (_, distance) = r.displacement(system, coords)?;
            passed &= (r.lower_angstrom..=r.upper_angstrom).contains(&distance);
        }
        Ok(passed)
    }

    /// Add every restraint's Cartesian derivative (not force) onto
    /// `atom_gradients` and return the total energy. The caller has validated
    /// the set against `system`; `atom_coords` are the current ligand atoms.
    pub(crate) fn accumulate(
        &self,
        system: &MolecularSystem,
        atom_coords: &[Vec3],
        atom_gradients: &mut [Vec3],
    ) -> Result<f64, EvalError> {
        let mut total = 0.0;
        for r in &self.restraints {
            let (delta, distance) = r.displacement(system, atom_coords)?;
            let excess = if distance < r.lower_angstrom {
                distance - r.lower_angstrom
            } else if distance > r.upper_angstrom {
                distance - r.upper_angstrom
            } else {
                continue;
            };
            if r.force_constant == 0.0 {
                continue;
            }
            if distance == 0.0 {
                // Active lower bound with an undefined direction.
                return Err(EvalError::SingularGeometry("restraint at its target"));
            }
            total += 0.5 * r.force_constant * excess * excess;
            let slope = r.force_constant * excess / distance;
            atom_gradients[r.ligand_atom] = atom_gradients[r.ligand_atom] + delta * slope;
        }
        Ok(total)
    }
}
