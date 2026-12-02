//! Opt-in geometry-preconditioned L-BFGS (experimental CPU reference).
//!
//! Solves in `y = z / s` with `s_i = 1 / sqrt(G_ii)` for a diagonal chart
//! metric `G` (see `fd_core::geometry_metric`). The scale is constant for the
//! whole solve, so quasi-Newton history stays consistent. With an identity
//! metric this reduces exactly to [`crate::minimize_lbfgs`]. The default
//! optimizer (`opt00`) is untouched; no evaluation overhead is added beyond
//! the per-call scaling.
//!
//! `gradient_tolerance` applies to the *scaled* gradient `s .* g`; the
//! returned `gradient` and `gradient_norm` are in chart coordinates.

use crate::{minimize_lbfgs, LbfgsOptions, OptimizationResult, OptimizeError};
use fd_core::geometry_metric::GeometryDiagonal;
use fd_core::{validate_buffers, EvalError, Objective};

/// Validated positive diagonal metric.
#[derive(Clone, Debug, PartialEq)]
pub struct DiagonalMetric {
    scale: Vec<f64>,
}

impl DiagonalMetric {
    pub fn new(diagonal: &[f64]) -> Result<Self, OptimizeError> {
        if diagonal.is_empty() {
            return Err(OptimizeError::InvalidOptions("metric must be non-empty"));
        }
        if !diagonal.iter().all(|v| v.is_finite() && *v > 0.0) {
            return Err(OptimizeError::InvalidOptions(
                "metric entries must be finite and positive",
            ));
        }
        let scale: Vec<f64> = diagonal.iter().map(|v| 1.0 / v.sqrt()).collect();
        if !scale.iter().all(|v| v.is_finite() && *v > 0.0) {
            return Err(OptimizeError::InvalidOptions(
                "metric entries produce an unrepresentable scale",
            ));
        }
        Ok(Self { scale })
    }

    pub fn identity(dimension: usize) -> Result<Self, OptimizeError> {
        Self::new(&vec![1.0; dimension])
    }

    pub fn from_geometry(metric: &GeometryDiagonal) -> Result<Self, OptimizeError> {
        Self::new(metric.values())
    }

    pub fn dimension(&self) -> usize {
        self.scale.len()
    }
}

struct Scaled<'a, O: Objective + ?Sized> {
    objective: &'a O,
    scale: &'a [f64],
}

impl<O: Objective + ?Sized> Objective for Scaled<'_, O> {
    fn dimension(&self) -> usize {
        self.scale.len()
    }

    fn evaluate(&self, point: &[f64], gradient: &mut [f64]) -> Result<f64, EvalError> {
        validate_buffers(point, gradient, self.scale.len())?;
        let z: Vec<f64> = point.iter().zip(self.scale).map(|(y, s)| y * s).collect();
        let mut g = vec![0.0; z.len()];
        let energy = self.objective.evaluate(&z, &mut g)?;
        for ((out, g), s) in gradient.iter_mut().zip(&g).zip(self.scale) {
            *out = g * s;
        }
        Ok(energy)
    }
}

/// L-BFGS in metric-scaled coordinates; point and gradient are returned in
/// chart coordinates.
pub fn minimize_preconditioned_lbfgs<O: Objective + ?Sized>(
    objective: &O,
    metric: &DiagonalMetric,
    initial: &[f64],
    options: &LbfgsOptions,
) -> Result<OptimizationResult, OptimizeError> {
    options.validate()?;
    if objective.dimension() != metric.dimension() || initial.len() != metric.dimension() {
        return Err(OptimizeError::Evaluation(EvalError::Dimension {
            expected: metric.dimension(),
            actual: if objective.dimension() != metric.dimension() {
                objective.dimension()
            } else {
                initial.len()
            },
        }));
    }
    let y0: Vec<f64> = initial
        .iter()
        .zip(&metric.scale)
        .map(|(z, s)| z / s)
        .collect();
    let scaled = Scaled {
        objective,
        scale: &metric.scale,
    };
    let mut result = minimize_lbfgs(&scaled, &y0, options)?;
    for (v, s) in result.point.iter_mut().zip(&metric.scale) {
        *v *= s;
    }
    for (g, s) in result.gradient.iter_mut().zip(&metric.scale) {
        *g /= s;
    }
    result.gradient_norm = result.gradient.iter().map(|g| g * g).sum::<f64>().sqrt();
    Ok(result)
}
