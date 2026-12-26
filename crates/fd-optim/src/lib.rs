//! Euclidean CPU optimizer references: full BFGS and L-BFGS with Armijo
//! backtracking, cautious L-BFGS with weak-Wolfe bracketing, and ADADELTA.
//!
//! These references validate future implementations; they do not reproduce
//! GNINA's local optimizer, transform molecular torsions, optimize quaternions,
//! or execute on a GPU. Trials evaluate energy and gradient together, and all
//! trial calls count toward the evaluation budget.

#![forbid(unsafe_code)]

pub mod adaptive_search;
pub mod alignment;
pub mod cache;
pub mod csa;
pub use csa::{
    run_csa_child_trajectory_counted, CsaChildTrajectoryConfig, CsaChildTrajectoryDiagnostics,
    CsaChildTrajectoryMode,
};
pub mod geom_precond;
pub mod illumination;
pub mod lga;
pub mod mc_search;
pub mod vina127;
pub use mc_search::steric_bank::{
    run_steric_bank_factorial, run_steric_cooperative, StericBankCell, StericBankDiagnostics,
    STERIC_COOPERATIVE_V1,
};
pub mod rmsd;
pub mod search_strategy;
pub mod slurm_shard;
pub mod stratified_init;

mod references;
pub mod streaming;
pub use references::{
    minimize_adadelta, minimize_cautious_lbfgs, minimize_cautious_lbfgs_normalized_first_step,
    minimize_lbfgs, AdadeltaOptions, CautiousLbfgsOptions, LbfgsOptions,
};

use fd_core::{EvalError, Objective};
use std::fmt;

/// A deliberate reference-implementation bound: the inverse Hessian occupies
/// at most 512 KiB. Future large-dimensional optimizers need a separate design.
pub const MAX_BFGS_DIMENSION: usize = 256;

#[derive(Clone, Debug)]
pub struct BfgsOptions {
    pub max_iterations: usize,
    pub max_evaluations: usize,
    pub max_line_search_steps: usize,
    pub gradient_tolerance: f64,
    pub initial_step: f64,
    pub min_step: f64,
    pub armijo_c1: f64,
    pub backtrack_factor: f64,
}

impl Default for BfgsOptions {
    fn default() -> Self {
        Self {
            max_iterations: 200,
            max_evaluations: 4000,
            max_line_search_steps: 40,
            gradient_tolerance: 1e-6,
            initial_step: 1.0,
            min_step: 1e-12,
            armijo_c1: 1e-4,
            backtrack_factor: 0.5,
        }
    }
}

impl BfgsOptions {
    pub fn validate(&self) -> Result<(), OptimizeError> {
        if self.max_evaluations == 0 {
            return Err(OptimizeError::InvalidOptions(
                "max_evaluations must be positive",
            ));
        }
        if self.max_line_search_steps == 0 {
            return Err(OptimizeError::InvalidOptions(
                "max_line_search_steps must be positive",
            ));
        }
        if !self.gradient_tolerance.is_finite() || self.gradient_tolerance <= 0.0 {
            return Err(OptimizeError::InvalidOptions(
                "gradient_tolerance must be finite and positive",
            ));
        }
        if !self.initial_step.is_finite()
            || self.initial_step <= 0.0
            || !self.min_step.is_finite()
            || self.min_step <= 0.0
            || self.min_step > self.initial_step
        {
            return Err(OptimizeError::InvalidOptions(
                "steps must be finite and 0 < min_step <= initial_step",
            ));
        }
        if !self.armijo_c1.is_finite() || self.armijo_c1 <= 0.0 || self.armijo_c1 >= 1.0 {
            return Err(OptimizeError::InvalidOptions(
                "armijo_c1 must be finite and in (0, 1)",
            ));
        }
        if !self.backtrack_factor.is_finite()
            || self.backtrack_factor <= 0.0
            || self.backtrack_factor >= 1.0
        {
            return Err(OptimizeError::InvalidOptions(
                "backtrack_factor must be finite and in (0, 1)",
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Termination {
    /// The returned state satisfies the gradient tolerance.
    GradientConverged,
    /// ADADELTA only: the last iterate met the gradient tolerance, but an
    /// earlier state with lower energy, which does not meet it, is returned.
    BestStateNotConverged,
    MaximumIterations,
    MaximumEvaluations,
    LineSearchFailed,
}

impl fmt::Display for Termination {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::GradientConverged => "gradient-converged",
            Self::BestStateNotConverged => "best-state-not-converged",
            Self::MaximumIterations => "maximum-iterations",
            Self::MaximumEvaluations => "maximum-evaluations",
            Self::LineSearchFailed => "line-search-failed",
        })
    }
}

#[derive(Clone, Debug)]
pub struct OptimizationResult {
    /// Best valid state. For the line-search methods, whose accepted energies
    /// never increase, this is the last accepted point; ADADELTA returns its
    /// lowest-energy evaluated point. Rejected line-search trials are never
    /// returned.
    pub point: Vec<f64>,
    pub energy: f64,
    pub gradient: Vec<f64>,
    pub gradient_norm: f64,
    /// Number of accepted updates (not rejected line-search attempts).
    pub iterations: usize,
    /// Number of objective calls, including the initial point and rejected or
    /// non-finite trials. Each call computes energy and gradient together.
    pub evaluations: usize,
    pub termination: Termination,
}

impl OptimizationResult {
    pub fn converged(&self) -> bool {
        self.termination == Termination::GradientConverged
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OptimizeError {
    InvalidOptions(&'static str),
    DimensionLimit { dimension: usize, maximum: usize },
    Evaluation(EvalError),
    NumericalFailure(&'static str),
}

impl fmt::Display for OptimizeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidOptions(message) | Self::NumericalFailure(message) => f.write_str(message),
            Self::DimensionLimit { dimension, maximum } => write!(
                f,
                "BFGS reference dimension {dimension} is outside 1..={maximum}"
            ),
            Self::Evaluation(error) => write!(f, "objective evaluation failed: {error}"),
        }
    }
}

impl std::error::Error for OptimizeError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Evaluation(error) => Some(error),
            _ => None,
        }
    }
}

impl From<EvalError> for OptimizeError {
    fn from(error: EvalError) -> Self {
        Self::Evaluation(error)
    }
}

/// Minimize a deterministic Euclidean objective with full inverse-Hessian BFGS.
///
/// Armijo backtracking does not guarantee positive BFGS curvature. When the
/// curvature pair is unsuitable or the matrix update overflows, this reference
/// resets to the identity rather than using a non-descent matrix. Non-finite
/// and [`EvalError::OutOfDomain`] trial evaluations are rejected and the step
/// is shortened; the same failure at the initial point is an error.
/// Budget exhaustion and failed line search are returned with a distinct
/// termination reason, never labelled convergence.
pub fn minimize<O: Objective + ?Sized>(
    objective: &O,
    initial: &[f64],
    options: &BfgsOptions,
) -> Result<OptimizationResult, OptimizeError> {
    options.validate()?;
    let n = objective.dimension();
    if n == 0 || n > MAX_BFGS_DIMENSION {
        return Err(OptimizeError::DimensionLimit {
            dimension: n,
            maximum: MAX_BFGS_DIMENSION,
        });
    }
    if initial.len() != n {
        return Err(EvalError::Dimension {
            expected: n,
            actual: initial.len(),
        }
        .into());
    }
    if !initial.iter().all(|x| x.is_finite()) {
        return Err(EvalError::NonFinite("initial parameters").into());
    }

    let mut point = initial.to_vec();
    let mut gradient = vec![0.0; n];
    let mut evaluations = 1;
    let mut energy = evaluate_checked(objective, &point, &mut gradient)?;
    let mut inverse_hessian = vec![0.0; n * n];
    reset_identity(&mut inverse_hessian, n);
    let mut iterations = 0;
    // Scratch buffers are reused across iterations; each is fully rewritten
    // before use, so results are bit-identical to per-iteration allocation.
    let mut direction = vec![0.0; n];
    let mut trial = vec![0.0; n];
    let mut trial_gradient = vec![0.0; n];
    let mut s = vec![0.0; n];
    let mut y = vec![0.0; n];
    let mut hy = vec![0.0; n];

    let termination = 'optimization: loop {
        let gradient_norm = norm(&gradient);
        if !gradient_norm.is_finite() {
            return Err(OptimizeError::NumericalFailure("gradient norm overflow"));
        }
        if gradient_norm <= options.gradient_tolerance {
            break Termination::GradientConverged;
        }
        if iterations >= options.max_iterations {
            break Termination::MaximumIterations;
        }
        if evaluations >= options.max_evaluations {
            break Termination::MaximumEvaluations;
        }

        matrix_vector(&inverse_hessian, &gradient, &mut direction, n);
        for value in &mut direction {
            *value = -*value;
        }
        let mut directional_derivative = dot(&gradient, &direction);
        if !direction.iter().all(|p| p.is_finite())
            || !directional_derivative.is_finite()
            || directional_derivative >= 0.0
        {
            reset_identity(&mut inverse_hessian, n);
            for (p, g) in direction.iter_mut().zip(&gradient) {
                *p = -*g;
            }
            directional_derivative = dot(&gradient, &direction);
        }
        if !directional_derivative.is_finite() || directional_derivative >= 0.0 {
            return Err(OptimizeError::NumericalFailure(
                "could not construct a finite descent direction",
            ));
        }

        let mut step = options.initial_step;
        let mut accepted_energy = None;
        for _ in 0..options.max_line_search_steps {
            if step < options.min_step {
                break;
            }
            if evaluations >= options.max_evaluations {
                break 'optimization Termination::MaximumEvaluations;
            }
            for ((candidate, x), p) in trial.iter_mut().zip(&point).zip(&direction) {
                *candidate = *x + step * p;
            }
            if trial.iter().all(|x| x.is_finite()) {
                evaluations += 1;
                match evaluate_checked(objective, &trial, &mut trial_gradient) {
                    Ok(trial_energy) => {
                        let armijo_bound =
                            energy + options.armijo_c1 * step * directional_derivative;
                        if trial_energy <= armijo_bound && trial != point {
                            accepted_energy = Some(trial_energy);
                            break;
                        }
                    }
                    Err(EvalError::NonFinite(_) | EvalError::OutOfDomain(_)) => {}
                    Err(error) => return Err(error.into()),
                }
            }
            step *= options.backtrack_factor;
        }
        let Some(trial_energy) = accepted_energy else {
            break if evaluations >= options.max_evaluations {
                Termination::MaximumEvaluations
            } else {
                Termination::LineSearchFailed
            };
        };

        for ((d, new), old) in s.iter_mut().zip(&trial).zip(&point) {
            *d = new - old;
        }
        for ((d, new), old) in y.iter_mut().zip(&trial_gradient).zip(&gradient) {
            *d = new - old;
        }
        update_inverse_hessian(&mut inverse_hessian, &s, &y, &mut hy, n);
        std::mem::swap(&mut point, &mut trial);
        std::mem::swap(&mut gradient, &mut trial_gradient);
        energy = trial_energy;
        iterations += 1;
    };

    Ok(OptimizationResult {
        point,
        energy,
        gradient_norm: norm(&gradient),
        gradient,
        iterations,
        evaluations,
        termination,
    })
}

fn evaluate_checked<O: Objective + ?Sized>(
    objective: &O,
    point: &[f64],
    gradient: &mut [f64],
) -> Result<f64, EvalError> {
    // Detect implementations that forget to fill part of the output buffer.
    gradient.fill(f64::NAN);
    let energy = objective.evaluate(point, gradient)?;
    if !energy.is_finite() || !gradient.iter().all(|g| g.is_finite()) {
        return Err(EvalError::NonFinite("objective energy or gradient"));
    }
    Ok(energy)
}

/// Overflow- and underflow-safe Euclidean norm shared by all optimizers.
pub(crate) fn norm(values: &[f64]) -> f64 {
    values.iter().fold(0.0_f64, |acc, x| acc.hypot(*x))
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn reset_identity(matrix: &mut [f64], n: usize) {
    matrix.fill(0.0);
    for i in 0..n {
        matrix[i * n + i] = 1.0;
    }
}

fn matrix_vector(matrix: &[f64], vector: &[f64], output: &mut [f64], n: usize) {
    for (row, result) in matrix.chunks_exact(n).zip(output) {
        *result = dot(row, vector);
    }
}

fn update_inverse_hessian(matrix: &mut [f64], s: &[f64], y: &[f64], hy: &mut [f64], n: usize) {
    let ys = dot(y, s);
    let curvature_floor = 1e-12 * norm(s) * norm(y);
    if !ys.is_finite() || !curvature_floor.is_finite() || ys <= curvature_floor {
        reset_identity(matrix, n);
        return;
    }
    apply_inverse_update(matrix, s, y, hy, n, ys);
}

fn apply_inverse_update(
    matrix: &mut [f64],
    s: &[f64],
    y: &[f64],
    hy: &mut [f64],
    n: usize,
    ys: f64,
) {
    matrix_vector(matrix, y, hy, n);
    let yhy = dot(y, hy);
    let coefficient = (1.0 + yhy / ys) / ys;
    for ((row, &si), &hi) in matrix.chunks_exact_mut(n).zip(s).zip(hy.iter()) {
        let scale = coefficient * si;
        for ((entry, &sj), &hj) in row.iter_mut().zip(s).zip(hy.iter()) {
            *entry += scale * sj - (hi * sj + si * hj) / ys;
        }
    }
    if !matrix.iter().all(|x| x.is_finite()) {
        reset_identity(matrix, n);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fd_core::validate_buffers;
    use fd_scoring::Quadratic;
    use std::cell::Cell;

    #[test]
    fn converges_on_anisotropic_quadratic() {
        let objective = Quadratic::new(vec![1.0, -2.0, 0.5], vec![1.0, 10.0, 100.0]).unwrap();
        let result = minimize(&objective, &[7.0, 4.0, -3.0], &BfgsOptions::default()).unwrap();
        assert!(result.converged(), "{result:?}");
        assert!(result.energy < 1e-12);
        for (actual, expected) in result.point.iter().zip([1.0, -2.0, 0.5]) {
            assert!((actual - expected).abs() < 1e-6);
        }
        assert!(result.evaluations > result.iterations);
    }

    struct Rosenbrock;
    impl Objective for Rosenbrock {
        fn dimension(&self) -> usize {
            2
        }
        fn evaluate(&self, x: &[f64], gradient: &mut [f64]) -> Result<f64, EvalError> {
            validate_buffers(x, gradient, 2)?;
            let residual = x[1] - x[0] * x[0];
            gradient[0] = -400.0 * x[0] * residual + 2.0 * (x[0] - 1.0);
            gradient[1] = 200.0 * residual;
            Ok(100.0 * residual * residual + (1.0 - x[0]).powi(2))
        }
    }

    #[test]
    fn converges_on_curved_rosenbrock_valley() {
        let result = minimize(&Rosenbrock, &[-1.2, 1.0], &BfgsOptions::default()).unwrap();
        assert!(result.converged(), "{result:?}");
        assert!(result.energy < 1e-12);
        assert!(result.point.iter().all(|x| (x - 1.0).abs() < 1e-5));
    }

    struct CountedQuadratic {
        calls: Cell<usize>,
    }
    impl Objective for CountedQuadratic {
        fn dimension(&self) -> usize {
            1
        }
        fn evaluate(&self, point: &[f64], gradient: &mut [f64]) -> Result<f64, EvalError> {
            self.calls.set(self.calls.get() + 1);
            gradient[0] = 100.0 * point[0];
            Ok(50.0 * point[0] * point[0])
        }
    }

    #[test]
    fn evaluation_budget_preserves_last_accepted_point() {
        let objective = CountedQuadratic {
            calls: Cell::new(0),
        };
        let options = BfgsOptions {
            max_evaluations: 3,
            ..BfgsOptions::default()
        };
        let result = minimize(&objective, &[1.0], &options).unwrap();
        assert_eq!(result.termination, Termination::MaximumEvaluations);
        assert_eq!(result.evaluations, objective.calls.get());
        assert_eq!(result.evaluations, 3);
        assert_eq!(result.iterations, 0);
        assert_eq!(result.point, [1.0]);
        assert_eq!(result.energy, 50.0);
    }

    #[test]
    fn failed_line_search_is_not_convergence() {
        let objective = CountedQuadratic {
            calls: Cell::new(0),
        };
        let options = BfgsOptions {
            max_line_search_steps: 1,
            ..BfgsOptions::default()
        };
        let result = minimize(&objective, &[1.0], &options).unwrap();
        assert_eq!(result.termination, Termination::LineSearchFailed);
        assert!(!result.converged());
        assert_eq!(result.point, [1.0]);
        assert_eq!(result.evaluations, 2);
    }

    #[test]
    fn huge_lbfgs_history_size_does_not_preallocate() {
        let objective = Quadratic::new(vec![1.0, -2.0], vec![1.0, 3.0]).unwrap();
        let lbfgs = LbfgsOptions {
            history_size: usize::MAX,
            ..LbfgsOptions::default()
        };
        let cautious = CautiousLbfgsOptions {
            history_size: usize::MAX,
            ..CautiousLbfgsOptions::default()
        };
        // Already at the minimum: must stop on the gradient, not on a capacity panic.
        let a = minimize_lbfgs(&objective, &[1.0, -2.0], &lbfgs).unwrap();
        let b = minimize_cautious_lbfgs(&objective, &[1.0, -2.0], &cautious).unwrap();
        assert_eq!(a.termination, Termination::GradientConverged);
        assert_eq!(b.termination, Termination::GradientConverged);
        // And a real solve with the same history bound still converges.
        let c = minimize_lbfgs(&objective, &[5.0, 4.0], &lbfgs).unwrap();
        assert!(c.converged(), "{c:?}");
    }

    struct PositiveDomainQuadratic;
    impl Objective for PositiveDomainQuadratic {
        fn dimension(&self) -> usize {
            1
        }
        fn evaluate(&self, point: &[f64], gradient: &mut [f64]) -> Result<f64, EvalError> {
            if point[0] <= 0.0 {
                return Err(EvalError::NonFinite("fixture outside positive domain"));
            }
            gradient[0] = 2.0 * (point[0] - 0.25);
            Ok((point[0] - 0.25).powi(2))
        }
    }

    #[test]
    fn nonfinite_trial_is_rejected_and_counted_before_recovery() {
        let result = minimize(&PositiveDomainQuadratic, &[1.0], &BfgsOptions::default()).unwrap();
        assert!(result.converged());
        assert_eq!(result.point, [0.25]);
        assert_eq!(result.iterations, 1);
        // Initial x=1, rejected x=-0.5, accepted x=0.25.
        assert_eq!(result.evaluations, 3);
    }

    struct NegativeCurvature;
    impl Objective for NegativeCurvature {
        fn dimension(&self) -> usize {
            1
        }
        fn evaluate(&self, point: &[f64], gradient: &mut [f64]) -> Result<f64, EvalError> {
            gradient[0] = -point[0];
            Ok(-0.5 * point[0] * point[0])
        }
    }

    #[test]
    fn negative_curvature_remains_bounded_without_false_convergence() {
        let options = BfgsOptions {
            max_iterations: 2,
            ..BfgsOptions::default()
        };
        let result = minimize(&NegativeCurvature, &[1.0], &options).unwrap();
        assert_eq!(result.termination, Termination::MaximumIterations);
        assert_eq!(result.iterations, 2);
        assert_eq!(result.evaluations, 3);
        assert!(result.energy.is_finite() && result.energy < -0.5);
        assert!(result.gradient_norm.is_finite());
        assert!(result.point[0].is_finite());
        assert!(!result.converged());
    }

    struct InvalidObjective;
    impl Objective for InvalidObjective {
        fn dimension(&self) -> usize {
            1
        }
        fn evaluate(&self, _: &[f64], _: &mut [f64]) -> Result<f64, EvalError> {
            Ok(0.0)
        }
    }

    #[test]
    fn configuration_dimensions_and_nonfinite_outputs_are_guarded() {
        let objective = Quadratic::new(vec![0.0], vec![1.0]).unwrap();
        let options = BfgsOptions {
            backtrack_factor: 1.0,
            ..BfgsOptions::default()
        };
        assert!(matches!(
            minimize(&objective, &[1.0], &options),
            Err(OptimizeError::InvalidOptions(_))
        ));
        assert!(minimize(&objective, &[1.0, 2.0], &BfgsOptions::default()).is_err());
        assert!(minimize(&objective, &[f64::NAN], &BfgsOptions::default()).is_err());
        assert!(matches!(
            minimize(&InvalidObjective, &[1.0], &BfgsOptions::default()),
            Err(OptimizeError::Evaluation(EvalError::NonFinite(_)))
        ));
        let oversized = Quadratic::new(vec![0.0; 257], vec![1.0; 257]).unwrap();
        assert!(matches!(
            minimize(&oversized, &[0.0; 257], &BfgsOptions::default()),
            Err(OptimizeError::DimensionLimit { .. })
        ));
    }

    #[test]
    fn initial_optimum_and_iteration_budget_have_distinct_statuses() {
        let objective = Quadratic::new(vec![0.0], vec![1.0]).unwrap();
        let optimum = minimize(&objective, &[0.0], &BfgsOptions::default()).unwrap();
        assert_eq!(optimum.termination, Termination::GradientConverged);
        assert_eq!(optimum.iterations, 0);
        assert_eq!(optimum.evaluations, 1);
        let options = BfgsOptions {
            max_iterations: 0,
            ..BfgsOptions::default()
        };
        let stopped = minimize(&objective, &[1.0], &options).unwrap();
        assert_eq!(stopped.termination, Termination::MaximumIterations);
        assert_eq!(stopped.evaluations, 1);
    }
    #[test]
    fn new_references_converge_on_quadratic_and_rosenbrock() {
        let quadratic = Quadratic::new(vec![1.0, -2.0], vec![1.0, 10.0]).unwrap();
        for result in [
            minimize_lbfgs(&quadratic, &[3.0, 2.0], &LbfgsOptions::default()).unwrap(),
            minimize_cautious_lbfgs(&quadratic, &[3.0, 2.0], &CautiousLbfgsOptions::default())
                .unwrap(),
            minimize_adadelta(
                &quadratic,
                &[3.0, 2.0],
                &AdadeltaOptions {
                    max_iterations: 100_000,
                    max_evaluations: 100_001,
                    gradient_tolerance: 1e-3,
                    ..AdadeltaOptions::default()
                },
            )
            .unwrap(),
        ] {
            assert!(result.converged(), "{result:?}");
        }
        for result in [
            minimize_lbfgs(
                &Rosenbrock,
                &[-1.2, 1.0],
                &LbfgsOptions {
                    max_iterations: 2000,
                    ..LbfgsOptions::default()
                },
            )
            .unwrap(),
            minimize_cautious_lbfgs(&Rosenbrock, &[-1.2, 1.0], &CautiousLbfgsOptions::default())
                .unwrap(),
            minimize_adadelta(
                &Rosenbrock,
                &[-1.2, 1.0],
                &AdadeltaOptions {
                    max_iterations: 200_000,
                    max_evaluations: 200_001,
                    epsilon: 1e-8,
                    max_step_norm: 0.001,
                    gradient_tolerance: 0.5,
                    ..AdadeltaOptions::default()
                },
            )
            .unwrap(),
        ] {
            assert!(result.converged(), "{result:?}");
        }
    }

    #[test]
    fn new_references_preserve_state_on_budget_exhaustion() {
        let objective = CountedQuadratic {
            calls: Cell::new(0),
        };
        let runs: [Box<dyn Fn() -> OptimizationResult>; 3] = [
            Box::new(|| {
                minimize_lbfgs(
                    &objective,
                    &[1.0],
                    &LbfgsOptions {
                        max_evaluations: 1,
                        ..LbfgsOptions::default()
                    },
                )
                .unwrap()
            }),
            Box::new(|| {
                minimize_cautious_lbfgs(
                    &objective,
                    &[1.0],
                    &CautiousLbfgsOptions {
                        max_evaluations: 1,
                        ..CautiousLbfgsOptions::default()
                    },
                )
                .unwrap()
            }),
            Box::new(|| {
                minimize_adadelta(
                    &objective,
                    &[1.0],
                    &AdadeltaOptions {
                        max_evaluations: 1,
                        ..AdadeltaOptions::default()
                    },
                )
                .unwrap()
            }),
        ];
        for run in runs {
            let before = objective.calls.get();
            let r = run();
            assert_eq!(r.termination, Termination::MaximumEvaluations);
            assert_eq!(r.point, [1.0]);
            assert_eq!(r.evaluations, objective.calls.get() - before);
        }
    }

    #[test]
    fn new_references_reject_invalid_trials_and_negative_curvature() {
        let a = minimize_lbfgs(&PositiveDomainQuadratic, &[1.0], &LbfgsOptions::default()).unwrap();
        let b = minimize_cautious_lbfgs(
            &PositiveDomainQuadratic,
            &[1.0],
            &CautiousLbfgsOptions::default(),
        )
        .unwrap();
        assert!(a.converged() && b.converged());
        assert!(a.evaluations >= 3 && b.evaluations >= 3);
        let c = minimize_adadelta(
            &PositiveDomainQuadratic,
            &[0.00001],
            &AdadeltaOptions {
                epsilon: 1e6,
                ..AdadeltaOptions::default()
            },
        )
        .unwrap();
        // This initial point moves toward the valid minimizer; force a crossing from above instead.
        assert!(c.point[0] > 0.0);
        let c = minimize_adadelta(
            &PositiveDomainQuadratic,
            &[1.0],
            &AdadeltaOptions {
                epsilon: 1e6,
                max_step_norm: 2.0,
                ..AdadeltaOptions::default()
            },
        )
        .unwrap();
        assert_eq!(c.termination, Termination::LineSearchFailed);
        assert_eq!(c.point, [1.0]);
        assert_eq!(c.evaluations, 2);
        let results = [
            minimize_lbfgs(
                &NegativeCurvature,
                &[1.0],
                &LbfgsOptions {
                    max_iterations: 2,
                    ..LbfgsOptions::default()
                },
            )
            .unwrap(),
            minimize_cautious_lbfgs(
                &NegativeCurvature,
                &[1.0],
                &CautiousLbfgsOptions {
                    max_iterations: 2,
                    max_step: 2.0,
                    ..CautiousLbfgsOptions::default()
                },
            )
            .unwrap(),
            minimize_adadelta(
                &NegativeCurvature,
                &[1.0],
                &AdadeltaOptions {
                    max_iterations: 2,
                    ..AdadeltaOptions::default()
                },
            )
            .unwrap(),
        ];
        for r in results {
            assert_eq!(r.termination, Termination::MaximumIterations);
            assert_eq!(r.iterations, 2);
            assert!(!r.converged());
            assert!(r.point[0].is_finite());
            assert!(r.point[0].abs() < 10.0);
        }
    }

    #[test]
    fn cautious_search_recovers_armijo_and_rounding_stalls() {
        let flat = Quadratic::new(vec![0.0], vec![1e-8]).unwrap();
        let r =
            minimize_cautious_lbfgs(&flat, &[1000.0], &CautiousLbfgsOptions::default()).unwrap();
        assert!(r.converged(), "{r:?}");
        let shifted = Quadratic::new(vec![1e16], vec![0.01]).unwrap();
        let r =
            minimize_cautious_lbfgs(&shifted, &[1e16 + 100.0], &CautiousLbfgsOptions::default())
                .unwrap();
        assert!(r.iterations > 0 && r.evaluations > 1, "{r:?}");
    }

    #[test]
    fn cautious_search_accepts_armijo_when_search_budget_ends() {
        let q = Quadratic::new(vec![0.0], vec![1e-8]).unwrap();
        for options in [
            CautiousLbfgsOptions {
                max_line_search_steps: 1,
                max_iterations: 1,
                ..CautiousLbfgsOptions::default()
            },
            CautiousLbfgsOptions {
                max_evaluations: 2,
                ..CautiousLbfgsOptions::default()
            },
        ] {
            let r = minimize_cautious_lbfgs(&q, &[1000.0], &options).unwrap();
            assert_eq!(r.iterations, 1, "{r:?}");
            assert!(r.point[0] < 1000.0);
        }
    }

    struct RecordedQuadratic(std::cell::RefCell<Vec<f64>>);
    impl Objective for RecordedQuadratic {
        fn dimension(&self) -> usize {
            1
        }
        fn evaluate(&self, point: &[f64], gradient: &mut [f64]) -> Result<f64, EvalError> {
            self.0.borrow_mut().push(point[0]);
            gradient[0] = 100.0 * point[0];
            Ok(50.0 * point[0] * point[0])
        }
    }

    #[test]
    fn normalized_first_step_changes_only_the_first_trial() {
        let run = |normalized: bool, options: &CautiousLbfgsOptions| {
            let q = RecordedQuadratic(Default::default());
            let r = if normalized {
                minimize_cautious_lbfgs_normalized_first_step(&q, &[3.0], options)
            } else {
                minimize_cautious_lbfgs(&q, &[3.0], options)
            }
            .unwrap();
            (r, q.0.take())
        };
        let options = CautiousLbfgsOptions::default();
        let (plain, plain_points) = run(false, &options);
        let (norm, norm_points) = run(true, &options);
        // ||direction|| = |g| = 300, so the first trial moves by exactly 1.
        assert!((norm_points[1] - 2.0).abs() < 1e-12, "{norm_points:?}");
        assert!((plain_points[1] - 3.0).abs() > 1e-3 && plain_points[1] != norm_points[1]);
        assert_eq!(norm.evaluations, norm_points.len());
        assert!(norm.converged() && plain.converged());
        // Bounds apply to the normalized step only.
        let capped = CautiousLbfgsOptions {
            initial_step: 1e-4,
            max_step: 1e-4,
            ..options
        };
        let (_, points) = run(true, &capped);
        assert!((points[1] - 2.97).abs() < 1e-12, "{points:?}");
        let (_, plain_capped) = run(false, &capped);
        assert_eq!(points[1], plain_capped[1]);
    }

    struct SingularTrial;
    impl Objective for SingularTrial {
        fn dimension(&self) -> usize {
            1
        }
        fn evaluate(&self, point: &[f64], gradient: &mut [f64]) -> Result<f64, EvalError> {
            if point[0] != 1.0 {
                return Err(EvalError::SingularGeometry("trial"));
            }
            gradient[0] = 1.0;
            Ok(1.0)
        }
    }

    #[test]
    fn adadelta_reports_accumulator_overflow_and_objective_errors() {
        let q = Quadratic::new(vec![0.0, 0.0], vec![1e80, 1.0]).unwrap();
        assert!(matches!(
            minimize_adadelta(&q, &[1e80, 1.0], &AdadeltaOptions::default()),
            Err(OptimizeError::NumericalFailure(
                "adadelta accumulator overflow"
            ))
        ));
        assert!(matches!(
            minimize_adadelta(&SingularTrial, &[1.0], &AdadeltaOptions::default()),
            Err(OptimizeError::Evaluation(EvalError::SingularGeometry(
                "trial"
            )))
        ));
    }

    #[test]
    fn new_references_validate_options_and_dimensions() {
        let q = Quadratic::new(vec![0.0], vec![1.0]).unwrap();
        assert!(LbfgsOptions {
            history_size: 0,
            ..LbfgsOptions::default()
        }
        .validate()
        .is_err());
        assert!(CautiousLbfgsOptions {
            curvature_c2: 1e-4,
            ..CautiousLbfgsOptions::default()
        }
        .validate()
        .is_err());
        assert!(CautiousLbfgsOptions {
            cautious_eps: 0.0,
            ..CautiousLbfgsOptions::default()
        }
        .validate()
        .is_err());
        assert!(AdadeltaOptions {
            rho: 1.0,
            ..AdadeltaOptions::default()
        }
        .validate()
        .is_err());
        assert!(AdadeltaOptions {
            epsilon: 0.0,
            ..AdadeltaOptions::default()
        }
        .validate()
        .is_err());
        assert!(minimize_lbfgs(&q, &[], &LbfgsOptions::default()).is_err());
        assert!(minimize_cautious_lbfgs(&q, &[], &CautiousLbfgsOptions::default()).is_err());
        assert!(minimize_adadelta(&q, &[], &AdadeltaOptions::default()).is_err());
    }

    #[test]
    fn adadelta_returns_the_best_valid_state() {
        // With a huge epsilon the first step is about -g: x -> -2x, energy x4.
        let q = Quadratic::new(vec![0.0], vec![3.0]).unwrap();
        let options = AdadeltaOptions {
            epsilon: 1e6,
            max_iterations: 1,
            ..AdadeltaOptions::default()
        };
        let r = minimize_adadelta(&q, &[0.001], &options).unwrap();
        assert_eq!(r.point, [0.001], "{r:?}");
        assert_eq!(r.energy, 0.5 * 0.001 * (3.0 * 0.001));
        assert_eq!(r.gradient, [3.0 * 0.001]);
        assert_eq!(r.gradient_norm, 3.0 * 0.001);
        assert_eq!((r.iterations, r.evaluations), (1, 2));
        assert_eq!(r.termination, Termination::MaximumIterations);
    }

    /// Scripted values: the start, an improvement, then a worse flat point.
    struct Scripted {
        calls: Cell<usize>,
        steps: &'static [(f64, f64)],
    }
    impl Objective for Scripted {
        fn dimension(&self) -> usize {
            1
        }
        fn evaluate(&self, _: &[f64], gradient: &mut [f64]) -> Result<f64, EvalError> {
            let call = self.calls.get();
            self.calls.set(call + 1);
            let Some(&(energy, g)) = self.steps.get(call) else {
                return Err(EvalError::NonFinite("end of script"));
            };
            gradient[0] = g;
            Ok(energy)
        }
    }

    #[test]
    fn adadelta_keeps_an_earlier_best_state_on_every_exit() {
        // Exit by a rejected candidate.
        let objective = Scripted {
            calls: Cell::new(0),
            steps: &[(3.0, 1.0), (1.0, 2.0), (2.0, 1.0)],
        };
        let r = minimize_adadelta(&objective, &[0.0], &AdadeltaOptions::default()).unwrap();
        assert_eq!(r.termination, Termination::LineSearchFailed);
        assert_eq!((r.energy, r.gradient_norm), (1.0, 2.0));
        assert_eq!(r.gradient, [2.0]);
        assert!(r.point[0] < 0.0);
        assert_eq!((r.iterations, r.evaluations), (2, 4));
        // A higher-energy converged iterate is not reported as convergence.
        let objective = Scripted {
            calls: Cell::new(0),
            steps: &[(3.0, 1.0), (5.0, 0.0)],
        };
        let r = minimize_adadelta(&objective, &[0.0], &AdadeltaOptions::default()).unwrap();
        assert_eq!(r.termination, Termination::BestStateNotConverged);
        assert!(!r.converged());
        assert_eq!((r.point[0], r.energy, r.gradient_norm), (0.0, 3.0, 1.0));
        assert_eq!((r.iterations, r.evaluations), (1, 2));
    }

    /// A shifted parabola defined only for `x < 1`.
    struct BoundedDomain;
    impl Objective for BoundedDomain {
        fn dimension(&self) -> usize {
            1
        }
        fn evaluate(&self, point: &[f64], gradient: &mut [f64]) -> Result<f64, EvalError> {
            if point[0] >= 1.0 {
                return Err(EvalError::OutOfDomain("fixture domain"));
            }
            gradient[0] = 10.0 * (point[0] - 0.5);
            Ok(5.0 * (point[0] - 0.5).powi(2))
        }
    }

    #[test]
    fn out_of_domain_trials_backtrack_and_initial_points_fail() {
        for result in [
            minimize(&BoundedDomain, &[0.0], &BfgsOptions::default()),
            minimize_lbfgs(&BoundedDomain, &[0.0], &LbfgsOptions::default()),
            minimize_cautious_lbfgs(&BoundedDomain, &[0.0], &CautiousLbfgsOptions::default()),
        ] {
            let result = result.unwrap();
            assert!(result.converged(), "{result:?}");
            assert!((result.point[0] - 0.5).abs() < 1e-6);
            assert!(result.evaluations > result.iterations + 1);
        }
        let r = minimize_adadelta(
            &BoundedDomain,
            &[0.0],
            &AdadeltaOptions {
                epsilon: 1e6,
                max_step_norm: 10.0,
                ..AdadeltaOptions::default()
            },
        )
        .unwrap();
        assert_eq!(r.termination, Termination::LineSearchFailed);
        assert_eq!(r.point, [0.0]);
        assert!(matches!(
            minimize(&BoundedDomain, &[2.0], &BfgsOptions::default()),
            Err(OptimizeError::Evaluation(EvalError::OutOfDomain(_)))
        ));
    }
}
