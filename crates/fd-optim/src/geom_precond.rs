//! Opt-in geometry-preconditioned BFGS and L-BFGS (experimental CPU reference).
//!
//! Solves in `y = z / s` with `s_i = 1 / sqrt(G_ii)` for a diagonal chart
//! metric `G` (see `fd_core::geometry_metric`). The scale is constant for the
//! whole solve, so quasi-Newton history stays consistent. With an identity
//! metric this reduces exactly to [`crate::minimize_lbfgs`]. The default
//! optimizer (`opt00`) is untouched. Evaluations reuse two work vectors, so
//! the per-call overhead is the scaling only and no heap allocation.
//!
//! `gradient_tolerance` applies to the *scaled* gradient `s .* g`; the
//! returned `gradient` and `gradient_norm` are in chart coordinates.

use crate::{
    minimize, minimize_lbfgs, BfgsOptions, LbfgsOptions, OptimizationResult, OptimizeError,
};
use fd_core::geometry_metric::GeometryDiagonal;
use fd_core::{validate_buffers, EvalError, Objective};
use std::cell::RefCell;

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

/// Chart-coordinate objective seen through the scale. Buffers are reused
/// across evaluations, so the type is deliberately not `Sync`; each solve
/// builds its own.
struct Scaled<'a, O: Objective + ?Sized> {
    objective: &'a O,
    scale: &'a [f64],
    /// `(chart point, chart gradient)` work vectors.
    scratch: RefCell<(Vec<f64>, Vec<f64>)>,
}

impl<'a, O: Objective + ?Sized> Scaled<'a, O> {
    fn new(objective: &'a O, scale: &'a [f64]) -> Self {
        Self {
            objective,
            scale,
            scratch: RefCell::new((vec![0.0; scale.len()], vec![0.0; scale.len()])),
        }
    }
}

impl<O: Objective + ?Sized> Objective for Scaled<'_, O> {
    fn dimension(&self) -> usize {
        self.scale.len()
    }

    fn evaluate(&self, point: &[f64], gradient: &mut [f64]) -> Result<f64, EvalError> {
        validate_buffers(point, gradient, self.scale.len())?;
        let mut scratch = self.scratch.borrow_mut();
        let (z, g) = &mut *scratch;
        for ((z, y), s) in z.iter_mut().zip(point).zip(self.scale) {
            *z = y * s;
        }
        if !z.iter().all(|v| v.is_finite()) {
            return Err(EvalError::NonFinite("unscaled point"));
        }
        let energy = self.objective.evaluate(z, g)?;
        for ((out, g), s) in gradient.iter_mut().zip(g.iter()).zip(self.scale) {
            *out = g * s;
        }
        if !gradient.iter().all(|v| v.is_finite()) {
            return Err(EvalError::NonFinite("scaled gradient"));
        }
        Ok(energy)
    }
}

fn check_dimensions<O: Objective + ?Sized>(
    objective: &O,
    metric: &DiagonalMetric,
    initial: &[f64],
) -> Result<(), OptimizeError> {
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
    Ok(())
}

/// Run `solve` in `y = z / s` coordinates and map the result back to chart
/// coordinates, rejecting any value that overflows on the way.
fn solve_scaled<O: Objective + ?Sized>(
    objective: &O,
    metric: &DiagonalMetric,
    initial: &[f64],
    solve: impl FnOnce(&Scaled<'_, O>, &[f64]) -> Result<OptimizationResult, OptimizeError>,
) -> Result<OptimizationResult, OptimizeError> {
    check_dimensions(objective, metric, initial)?;
    let nonfinite = |what| OptimizeError::Evaluation(EvalError::NonFinite(what));
    let y0: Vec<f64> = initial
        .iter()
        .zip(&metric.scale)
        .map(|(z, s)| z / s)
        .collect();
    if !y0.iter().all(|v| v.is_finite()) {
        return Err(nonfinite("scaled initial point"));
    }
    let scaled = Scaled::new(objective, &metric.scale);
    let mut result = solve(&scaled, &y0)?;
    for (v, s) in result.point.iter_mut().zip(&metric.scale) {
        *v *= s;
    }
    for (g, s) in result.gradient.iter_mut().zip(&metric.scale) {
        *g /= s;
    }
    result.gradient_norm = result.gradient.iter().map(|g| g * g).sum::<f64>().sqrt();
    if !result.point.iter().all(|v| v.is_finite()) {
        return Err(nonfinite("unscaled point"));
    }
    if !result.gradient.iter().all(|v| v.is_finite()) || !result.gradient_norm.is_finite() {
        return Err(nonfinite("unscaled gradient"));
    }
    Ok(result)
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
    solve_scaled(objective, metric, initial, |scaled, y0| {
        minimize_lbfgs(scaled, y0, options)
    })
}

/// BFGS (`opt00`'s optimizer) in metric-scaled coordinates, with the same
/// chart contract as [`minimize_preconditioned_lbfgs`].
pub fn minimize_preconditioned_bfgs<O: Objective + ?Sized>(
    objective: &O,
    metric: &DiagonalMetric,
    initial: &[f64],
    options: &BfgsOptions,
) -> Result<OptimizationResult, OptimizeError> {
    options.validate()?;
    solve_scaled(objective, metric, initial, |scaled, y0| {
        minimize(scaled, y0, options)
    })
}
