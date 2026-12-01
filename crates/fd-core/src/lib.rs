//! Small, CPU-reference contracts shared by the FerrumDock bootstrap.
//!
//! Molecular coordinates use angstroms; angles will use radians. The current
//! [`Objective`] is an ordinary Euclidean numerical interface, **not** an
//! SE(3)/torsion optimizer, a CUDA ABI, or a stable plugin interface. A future
//! molecular pose implementation supplies a separate retraction and projection.

#![forbid(unsafe_code)]

mod pose;
pub use pose::*;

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

    pub fn try_normalize(self, min_norm: f64) -> Result<Self, EvalError> {
        let n = self.norm();
        if !self.is_finite()
            || !n.is_finite()
            || !min_norm.is_finite()
            || min_norm < 0.0
            || n <= min_norm
            || n == 0.0
        {
            return Err(EvalError::SingularGeometry("invalid vector norm"));
        }
        Ok(self * (1.0 / n))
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
    Dimension { expected: usize, actual: usize },
    NonFinite(&'static str),
    InvalidInput(&'static str),
    SingularGeometry(&'static str),
}

impl fmt::Display for EvalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Dimension { expected, actual } => {
                write!(f, "dimension mismatch: expected {expected}, got {actual}")
            }
            Self::NonFinite(name) => write!(f, "non-finite {name}"),
            Self::InvalidInput(message) | Self::SingularGeometry(message) => f.write_str(message),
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
