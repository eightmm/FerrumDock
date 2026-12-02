//! CPU analytical sums over caller-selected atom pairs. Surface terms use
//! Vina XS radii and flags. The other terms use AD4 parameters or explicitly
//! provided partial charges, as required by each term.

use crate::ad4::{desolvation, electrostatic, lj12_6, pair_geometry, validate_cutoff, Ad4AtomType};
use crate::profiles::{profile_for, ScorerProfileId, ScorerSiteType};
use fd_core::{EvalError, Vec3};
use std::collections::HashSet;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CustomTerm {
    Gauss {
        offset: f64,
        width: f64,
    },
    Repulsion {
        offset: f64,
    },
    Hydrophobic {
        full: f64,
        zero: f64,
    },
    HBond {
        full: f64,
        zero: f64,
    },
    /// Uses the AD4 12-6 potential for every selected pair.
    Lj12_6,
    Electrostatic,
    Desolvation,
}

impl CustomTerm {
    fn validate(self) -> Result<(), EvalError> {
        let valid = match self {
            Self::Gauss { offset, width } => offset.is_finite() && width.is_finite() && width > 0.0,
            Self::Repulsion { offset } => offset.is_finite(),
            Self::Hydrophobic { full, zero } | Self::HBond { full, zero } => {
                let span = zero - full;
                span.is_finite() && span > 0.0
            }
            Self::Lj12_6 | Self::Electrostatic | Self::Desolvation => true,
        };
        if !valid {
            return Err(EvalError::InvalidInput("invalid custom term shape"));
        }
        Ok(())
    }

    fn evaluate(self, a: &CustomSite, b: &CustomSite, r: f64) -> Result<(f64, f64), EvalError> {
        let xs = || {
            a.xs_type.zip(b.xs_type).ok_or(EvalError::InvalidInput(
                "custom surface terms require XS types",
            ))
        };
        let surface = |left, right| {
            let vina = profile_for(ScorerProfileId::Vina);
            r - (vina.radius_angstrom(left) + vina.radius_angstrom(right))
        };
        let ad4 = || {
            a.ad4_type
                .zip(b.ad4_type)
                .map(|(left, right)| (left.parameters(), right.parameters()))
                .ok_or(EvalError::InvalidInput("custom term requires AD4 types"))
        };
        let charges = || {
            a.charge.zip(b.charge).ok_or(EvalError::InvalidInput(
                "custom term requires partial charges",
            ))
        };

        Ok(match self {
            Self::Gauss { offset, width } => {
                let (left, right) = xs()?;
                let scaled = (surface(left, right) - offset) / width;
                let value = (-scaled.powi(2)).exp();
                let derivative = if value == 0.0 {
                    0.0
                } else {
                    -2.0 * scaled * value / width
                };
                (value, derivative)
            }
            Self::Repulsion { offset } => {
                let (left, right) = xs()?;
                let overlap = (surface(left, right) - offset).min(0.0);
                (overlap * overlap, 2.0 * overlap)
            }
            Self::Hydrophobic { full, zero } => {
                let (left, right) = xs()?;
                if left.hydrophobic() && right.hydrophobic() {
                    crate::descending_ramp(surface(left, right), full, zero)
                } else {
                    (0.0, 0.0)
                }
            }
            Self::HBond { full, zero } => {
                let (left, right) = xs()?;
                if (left.donor() && right.acceptor()) || (right.donor() && left.acceptor()) {
                    crate::descending_ramp(surface(left, right), full, zero)
                } else {
                    (0.0, 0.0)
                }
            }
            Self::Lj12_6 => {
                let (left, right) = ad4()?;
                lj12_6(r, left, right)
            }
            Self::Electrostatic => {
                let (left, right) = charges()?;
                electrostatic(r, left, right)
            }
            Self::Desolvation => {
                let (left, right) = ad4()?;
                let (left_charge, right_charge) = charges()?;
                desolvation(r, left, right, left_charge, right_charge)
            }
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CustomSite {
    pub position: Vec3,
    pub xs_type: Option<ScorerSiteType>,
    pub ad4_type: Option<Ad4AtomType>,
    /// Partial charge in units of elementary charge, when supplied.
    pub charge: Option<f64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CustomProfile {
    terms: Vec<(CustomTerm, f64)>,
    cutoff: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CustomEvaluation {
    pub energy: f64,
    /// Derivatives of the total with respect to positions, in input atom order.
    pub gradients: Vec<Vec3>,
}

impl CustomProfile {
    /// Terms are summed in the given order. Signed finite weights are allowed.
    /// Zero-weight entries are validated and contribute no data requirements.
    pub fn new(mut terms: Vec<(CustomTerm, f64)>, cutoff: f64) -> Result<Self, EvalError> {
        validate_cutoff(cutoff)?;
        for &(term, weight) in &terms {
            term.validate()?;
            if !weight.is_finite() {
                return Err(EvalError::NonFinite("custom term weight"));
            }
        }
        terms.retain(|&(_, weight)| weight != 0.0);
        Ok(Self { terms, cutoff })
    }

    /// Pairs must be unique, regardless of order. At and beyond the hard
    /// center-distance cutoff a pair contributes zero. At a ramp endpoint the
    /// radial derivative is defined as zero. Coincident centers are rejected.
    /// Nonzero terms require their corresponding site data for in-range pairs.
    pub fn evaluate(
        &self,
        atoms: &[CustomSite],
        pairs: &[(usize, usize)],
    ) -> Result<CustomEvaluation, EvalError> {
        for atom in atoms {
            if !atom.position.is_finite() || atom.charge.is_some_and(|q| !q.is_finite()) {
                return Err(EvalError::NonFinite("custom site coordinates or charge"));
            }
        }
        let mut energy = 0.0;
        let mut gradients = vec![Vec3::ZERO; atoms.len()];
        let mut seen = HashSet::with_capacity(pairs.len());
        for &(left, right) in pairs {
            let (a, b) = atoms
                .get(left)
                .zip(atoms.get(right))
                .ok_or(EvalError::InvalidInput("custom pair index out of bounds"))?;
            if !seen.insert((left.min(right), left.max(right))) {
                return Err(EvalError::InvalidInput("duplicate custom pair"));
            }
            let (distance, direction) = pair_geometry(a.position, b.position)?;
            if distance >= self.cutoff {
                continue;
            }
            let mut radial = 0.0;
            for &(term, weight) in &self.terms {
                let (value, derivative) = term.evaluate(a, b, distance)?;
                energy += weight * value;
                radial += weight * derivative;
            }
            let gradient = direction * radial;
            gradients[left] = gradients[left] + gradient;
            gradients[right] = gradients[right] - gradient;
        }
        if !energy.is_finite() || gradients.iter().any(|gradient| !gradient.is_finite()) {
            return Err(EvalError::NonFinite("custom energy or derivative"));
        }
        Ok(CustomEvaluation { energy, gradients })
    }
}
