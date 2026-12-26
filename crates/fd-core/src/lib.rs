//! Small, CPU-reference contracts shared by the FerrumDock bootstrap.
//!
//! Molecular coordinates use angstroms and angles use radians. [`Objective`] is
//! an ordinary Euclidean numerical interface, **not** a CUDA ABI or a stable
//! plugin interface. It knows nothing about SE(3) or torsions: molecular code
//! reaches it only through a coordinate map such as [`LocalChart`].
//!
//! # Pose tangent parameters
//!
//! A molecule with `T` torsions has `D = 6 + T` tangent parameters, in this
//! order. Derivative units assume an energy in kcal/mol.
//!
//! | Index | Increment | Unit | Derivative unit |
//! | --- | --- | --- | --- |
//! | `0..3` | translation | angstrom | kcal/(mol angstrom) |
//! | `3..6` | world-frame rotation vector | radian | kcal/(mol radian) |
//! | `6..6+T` | torsion offsets in joint order | radian | kcal/(mol radian) |
//!
//! [`Pose::retract`] applies such an increment (`Q <- Exp(delta) * Q`) and
//! [`MolecularKinematics::project_gradient`] returns the derivative with
//! respect to that increment **at zero**. [`LocalChart`] instead gives fixed
//! coordinates around one base pose, whose rotational derivative away from the
//! base needs [`left_jacobian_transpose_mul`].

#![forbid(unsafe_code)]

mod pose;
pub use pose::*;

pub mod geometry_metric;
pub mod result_schema;
#[doc(hidden)]
#[path = "runtime_digest.rs"]
pub mod sha256;
pub mod stereo;

use std::fmt;
use std::ops::{Add, Mul, Neg, Sub};

/// A Cartesian vector. Molecular position values are in angstroms.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Vec3 {
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

impl Vec3 {
    pub const ZERO: Self = Self::new(0.0, 0.0, 0.0);

    pub const fn new(x: f64, y: f64, z: f64) -> Self {
        Self { x, y, z }
    }

    pub fn is_finite(self) -> bool {
        self.x.is_finite() && self.y.is_finite() && self.z.is_finite()
    }

    pub fn norm(self) -> f64 {
        self.x.hypot(self.y).hypot(self.z)
    }

    pub fn cross(self, rhs: Self) -> Self {
        Self::new(
            self.y * rhs.z - self.z * rhs.y,
            self.z * rhs.x - self.x * rhs.z,
            self.x * rhs.y - self.y * rhs.x,
        )
    }

    pub fn norm_sq(self) -> f64 {
        self.dot(self)
    }

    /// The unit vector along `self`, if its norm exceeds `min_norm`.
    ///
    /// Components are first divided by the largest magnitude, so subnormal and
    /// near-overflow vectors neither lose precision nor produce non-finite
    /// results. Non-finite components are [`EvalError::NonFinite`], a negative
    /// or non-finite `min_norm` is [`EvalError::InvalidInput`], and a zero or
    /// too short vector is [`EvalError::SingularGeometry`].
    pub fn try_normalize(self, min_norm: f64) -> Result<Self, EvalError> {
        if !self.is_finite() {
            return Err(EvalError::NonFinite("vector"));
        }
        if !min_norm.is_finite() || min_norm < 0.0 {
            return Err(EvalError::InvalidInput(
                "minimum norm must be finite and non-negative",
            ));
        }
        let scale = self.x.abs().max(self.y.abs()).max(self.z.abs());
        if scale == 0.0 {
            return Err(EvalError::SingularGeometry("zero vector norm"));
        }
        let scaled = Self::new(self.x / scale, self.y / scale, self.z / scale);
        // In [1, sqrt(3)]. `scale * length` may overflow to infinity, which
        // still compares correctly against a finite `min_norm`.
        let length = scaled.norm();
        if scale * length <= min_norm {
            return Err(EvalError::SingularGeometry("vector is too short"));
        }
        Ok(Self::new(
            scaled.x / length,
            scaled.y / length,
            scaled.z / length,
        ))
    }

    pub fn dot(self, rhs: Self) -> f64 {
        self.x * rhs.x + self.y * rhs.y + self.z * rhs.z
    }
}

impl Add for Vec3 {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self::new(self.x + rhs.x, self.y + rhs.y, self.z + rhs.z)
    }
}

impl Sub for Vec3 {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        Self::new(self.x - rhs.x, self.y - rhs.y, self.z - rhs.z)
    }
}

impl Mul<f64> for Vec3 {
    type Output = Self;
    fn mul(self, rhs: f64) -> Self {
        Self::new(self.x * rhs, self.y * rhs, self.z * rhs)
    }
}

impl Neg for Vec3 {
    type Output = Self;
    fn neg(self) -> Self {
        self * -1.0
    }
}

/// Scorer output conventions must be explicit; energies and probabilities are
/// not interchangeable and must not be added without a documented model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScoreDirection {
    LowerIsBetter,
    HigherIsBetter,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScoreUnit {
    KcalPerMol,
    Dimensionless,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GradientSupport {
    None,
    Cartesian,
    Parameters,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScoreMetadata {
    pub name: &'static str,
    pub direction: ScoreDirection,
    pub unit: ScoreUnit,
    pub gradient: GradientSupport,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EvalError {
    Dimension {
        expected: usize,
        actual: usize,
    },
    NonFinite(&'static str),
    InvalidInput(&'static str),
    /// Finite parameters outside the domain of a coordinate map, such as a
    /// [`LocalChart`] rotation of `pi` or more. Optimizers reject such a trial
    /// point and shorten the step; for an initial point it is a hard error.
    OutOfDomain(&'static str),
    SingularGeometry(&'static str),
}

impl fmt::Display for EvalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Dimension { expected, actual } => {
                write!(f, "dimension mismatch: expected {expected}, got {actual}")
            }
            Self::NonFinite(name) => write!(f, "non-finite {name}"),
            Self::InvalidInput(message)
            | Self::OutOfDomain(message)
            | Self::SingularGeometry(message) => f.write_str(message),
        }
    }
}

impl std::error::Error for EvalError {}

/// Differentiable, deterministic CPU objective to minimize in Euclidean space.
///
/// Each call must overwrite every gradient element and return the energy at
/// exactly `point`. Gradients are derivatives, **not** negative forces. The
/// interface intentionally evaluates energy and gradient together; counters
/// therefore report joint evaluations. Device buffers and batched scorers will
/// need a separate execution contract rather than callbacks inside CUDA loops.
pub trait Objective {
    fn dimension(&self) -> usize;
    fn evaluate(&self, point: &[f64], gradient: &mut [f64]) -> Result<f64, EvalError>;
}

pub fn validate_buffers(
    point: &[f64],
    gradient: &[f64],
    dimension: usize,
) -> Result<(), EvalError> {
    for actual in [point.len(), gradient.len()] {
        if actual != dimension {
            return Err(EvalError::Dimension {
                expected: dimension,
                actual,
            });
        }
    }
    if !point.iter().all(|x| x.is_finite()) {
        return Err(EvalError::NonFinite("objective parameters"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalization_survives_extreme_magnitudes() {
        for scale in [5e-324, 1e-320, f64::MIN_POSITIVE, 1.0, 1e200, f64::MAX] {
            let unit = Vec3::new(scale, -scale, scale).try_normalize(0.0).unwrap();
            assert!(unit.is_finite(), "{scale}: {unit:?}");
            assert!((unit.norm() - 1.0).abs() < 1e-14, "{scale}: {unit:?}");
            assert!(unit.x > 0.0 && unit.y < 0.0);
        }
        let axis = Vec3::new(0.0, 1e-320, 0.0).try_normalize(0.0).unwrap();
        assert_eq!(axis, Vec3::new(0.0, 1.0, 0.0));
    }

    #[test]
    fn normalization_reports_distinct_errors() {
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(matches!(
                Vec3::new(1.0, bad, 0.0).try_normalize(0.0),
                Err(EvalError::NonFinite(_))
            ));
        }
        for bad in [f64::NAN, f64::INFINITY, -1.0] {
            assert!(matches!(
                Vec3::new(1.0, 0.0, 0.0).try_normalize(bad),
                Err(EvalError::InvalidInput(_))
            ));
        }
        for (v, minimum) in [(Vec3::ZERO, 0.0), (Vec3::new(1e-7, 0.0, 0.0), 1e-6)] {
            assert!(matches!(
                v.try_normalize(minimum),
                Err(EvalError::SingularGeometry(_))
            ));
        }
    }
}
