use crate::{dot, evaluate_checked, norm, OptimizationResult, OptimizeError, Termination};
use fd_core::{EvalError, Objective};
use std::collections::VecDeque;

#[derive(Clone, Debug)]
pub struct LbfgsOptions {
    pub history_size: usize,
    pub max_iterations: usize,
    pub max_evaluations: usize,
    pub max_line_search_steps: usize,
    pub gradient_tolerance: f64,
    pub initial_step: f64,
    pub min_step: f64,
    pub armijo_c1: f64,
    pub backtrack_factor: f64,
}
impl Default for LbfgsOptions {
    fn default() -> Self {
        let b = crate::BfgsOptions::default();
        Self {
            history_size: 10,
            max_iterations: b.max_iterations,
            max_evaluations: b.max_evaluations,
            max_line_search_steps: b.max_line_search_steps,
            gradient_tolerance: b.gradient_tolerance,
            initial_step: b.initial_step,
            min_step: b.min_step,
            armijo_c1: b.armijo_c1,
            backtrack_factor: b.backtrack_factor,
        }
    }
}
impl LbfgsOptions {
    pub fn validate(&self) -> Result<(), OptimizeError> {
        if self.history_size == 0 {
            return Err(OptimizeError::InvalidOptions(
                "history_size must be positive",
            ));
        }
        crate::BfgsOptions {
            max_iterations: self.max_iterations,
            max_evaluations: self.max_evaluations,
            max_line_search_steps: self.max_line_search_steps,
            gradient_tolerance: self.gradient_tolerance,
            initial_step: self.initial_step,
            min_step: self.min_step,
            armijo_c1: self.armijo_c1,
            backtrack_factor: self.backtrack_factor,
        }
        .validate()
    }
}

#[derive(Clone, Debug)]
pub struct CautiousLbfgsOptions {
    pub history_size: usize,
    pub cautious_eps: f64,
    pub armijo_c1: f64,
    pub curvature_c2: f64,
    pub max_iterations: usize,
    pub max_evaluations: usize,
    pub max_line_search_steps: usize,
    pub gradient_tolerance: f64,
    pub initial_step: f64,
    pub min_step: f64,
    pub max_step: f64,
}
impl Default for CautiousLbfgsOptions {
    fn default() -> Self {
        let b = LbfgsOptions::default();
        Self {
            history_size: b.history_size,
            cautious_eps: 1e-6,
            armijo_c1: b.armijo_c1,
            curvature_c2: 0.9,
            max_iterations: b.max_iterations,
            max_evaluations: b.max_evaluations,
            max_line_search_steps: b.max_line_search_steps,
            gradient_tolerance: b.gradient_tolerance,
            initial_step: b.initial_step,
            min_step: b.min_step,
            max_step: 1e6,
        }
    }
}
impl CautiousLbfgsOptions {
    pub fn validate(&self) -> Result<(), OptimizeError> {
        self.common().validate()?;
        if !self.cautious_eps.is_finite() || self.cautious_eps <= 0.0 {
            return Err(OptimizeError::InvalidOptions(
                "cautious_eps must be finite and positive",
            ));
        }
        if !self.curvature_c2.is_finite()
            || self.curvature_c2 <= self.armijo_c1
            || self.curvature_c2 >= 1.0
        {
            return Err(OptimizeError::InvalidOptions(
                "curvature_c2 must be between armijo_c1 and 1",
            ));
        }
        if !self.max_step.is_finite() || self.max_step < self.initial_step {
            return Err(OptimizeError::InvalidOptions(
                "max_step must be finite and at least initial_step",
            ));
        }
        Ok(())
    }
    fn common(&self) -> LbfgsOptions {
        LbfgsOptions {
            history_size: self.history_size,
            max_iterations: self.max_iterations,
            max_evaluations: self.max_evaluations,
            max_line_search_steps: self.max_line_search_steps,
            gradient_tolerance: self.gradient_tolerance,
            initial_step: self.initial_step,
            min_step: self.min_step,
            armijo_c1: self.armijo_c1,
            backtrack_factor: 0.5,
        }
    }
}

#[derive(Clone, Debug)]
pub struct AdadeltaOptions {
    pub rho: f64,
    pub epsilon: f64,
    pub max_step_norm: f64,
    pub max_iterations: usize,
    pub max_evaluations: usize,
    pub gradient_tolerance: f64,
}
impl Default for AdadeltaOptions {
    fn default() -> Self {
        Self {
            rho: 0.95,
            epsilon: 1e-6,
            max_step_norm: 1.0,
            max_iterations: 200,
            max_evaluations: 4000,
            gradient_tolerance: 1e-6,
        }
    }
}
impl AdadeltaOptions {
    pub fn validate(&self) -> Result<(), OptimizeError> {
        if !self.rho.is_finite() || self.rho <= 0.0 || self.rho >= 1.0 {
            return Err(OptimizeError::InvalidOptions(
                "rho must be finite and in (0, 1)",
            ));
        }
        if !self.epsilon.is_finite()
            || self.epsilon <= 0.0
            || !self.max_step_norm.is_finite()
            || self.max_step_norm <= 0.0
            || !self.gradient_tolerance.is_finite()
            || self.gradient_tolerance <= 0.0
            || self.max_evaluations == 0
        {
            return Err(OptimizeError::InvalidOptions("epsilon, max_step_norm, gradient_tolerance and max_evaluations must be positive and finite"));
        }
        Ok(())
    }
}

fn initialize<O: Objective + ?Sized>(
    objective: &O,
    initial: &[f64],
) -> Result<OptimizationResult, OptimizeError> {
    let n = objective.dimension();
    if n == 0 {
        return Err(OptimizeError::DimensionLimit {
            dimension: 0,
            maximum: usize::MAX,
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
    let mut gradient = vec![0.0; n];
    let energy = evaluate_checked(objective, initial, &mut gradient)?;
    Ok(OptimizationResult {
        point: initial.to_vec(),
        energy,
        gradient_norm: norm(&gradient),
        gradient,
        iterations: 0,
        evaluations: 1,
        termination: Termination::MaximumIterations,
    })
}
fn stopping(
    state: &OptimizationResult,
    tolerance: f64,
    iterations: usize,
    evaluations: usize,
) -> Result<Option<Termination>, OptimizeError> {
    if !state.gradient_norm.is_finite() {
        return Err(OptimizeError::NumericalFailure("gradient norm overflow"));
    }
    Ok(if state.gradient_norm <= tolerance {
        Some(Termination::GradientConverged)
    } else if state.iterations >= iterations {
        Some(Termination::MaximumIterations)
    } else if state.evaluations >= evaluations {
        Some(Termination::MaximumEvaluations)
    } else {
        None
    })
}
struct Pair {
    s: Vec<f64>,
    y: Vec<f64>,
    rho: f64,
}
/// Two-loop recursion into `q` (the descent direction); `alphas` is scratch.
fn direction(gradient: &[f64], history: &VecDeque<Pair>, q: &mut Vec<f64>, alphas: &mut Vec<f64>) {
    q.clear();
    q.extend_from_slice(gradient);
    alphas.clear();
    for pair in history.iter().rev() {
        let alpha = pair.rho * dot(&pair.s, q);
        alphas.push(alpha);
        for (v, y) in q.iter_mut().zip(&pair.y) {
            *v -= alpha * y;
        }
    }
    let gamma = history
        .back()
        .map(|p| dot(&p.s, &p.y) / dot(&p.y, &p.y))
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(1.0);
    for v in q.iter_mut() {
        *v *= gamma;
    }
    for (pair, &alpha) in history.iter().zip(alphas.iter().rev()) {
        let beta = pair.rho * dot(&pair.y, q);
        for (v, s) in q.iter_mut().zip(&pair.s) {
            *v += s * (alpha - beta);
        }
    }
    for v in q.iter_mut() {
        *v = -*v;
    }
}

/// Minimize with limited-memory BFGS and Armijo backtracking.
pub fn minimize_lbfgs<O: Objective + ?Sized>(
    objective: &O,
    initial: &[f64],
    options: &LbfgsOptions,
) -> Result<OptimizationResult, OptimizeError> {
    options.validate()?;
    lbfgs(objective, initial, options, None, false)
}
/// Minimize with cautious updates and a bounded weak-Wolfe bracketing search.
///
/// **Armijo fallback:** if the search ends (step-count, evaluation budget,
/// step bounds or an exhausted bracket) without a trial meeting both the
/// Armijo and weak-Wolfe curvature conditions, the lowest-energy trial that
/// met Armijo is accepted. Such a step carries no curvature guarantee; its
/// pair enters the history only if it passes the cautious test
/// `s'y > cautious_eps * ||g|| * ||s||^2`. This is therefore not a pure
/// weak-Wolfe method. Without any Armijo trial the solve stops with
/// `LineSearchFailed` or `MaximumEvaluations`.
pub fn minimize_cautious_lbfgs<O: Objective + ?Sized>(
    objective: &O,
    initial: &[f64],
    options: &CautiousLbfgsOptions,
) -> Result<OptimizationResult, OptimizeError> {
    options.validate()?;
    lbfgs(objective, initial, &options.common(), Some(options), false)
}
/// Experimental RILC-inspired variant (not the published RILC algorithm) of
/// [`minimize_cautious_lbfgs`]: only the first trial step of the first
/// iteration is `1 / ||direction||`, clamped to `[min_step, max_step]`. All
/// later steps, the Armijo fallback and the evaluation accounting are shared
/// with the cautious solver; no coordinates are scaled.
pub fn minimize_cautious_lbfgs_normalized_first_step<O: Objective + ?Sized>(
    objective: &O,
    initial: &[f64],
    options: &CautiousLbfgsOptions,
) -> Result<OptimizationResult, OptimizeError> {
    options.validate()?;
    lbfgs(objective, initial, &options.common(), Some(options), true)
}
fn lbfgs<O: Objective + ?Sized>(
    objective: &O,
    initial: &[f64],
    options: &LbfgsOptions,
    cautious: Option<&CautiousLbfgsOptions>,
    normalize_first_step: bool,
) -> Result<OptimizationResult, OptimizeError> {
    let mut state = initialize(objective, initial)?;
    let mut history = VecDeque::new();
    // Line-search scratch, fully rewritten before each use.
    let mut trial = vec![0.0; state.point.len()];
    let mut grad = vec![0.0; state.point.len()];
    let mut p: Vec<f64> = Vec::with_capacity(state.point.len());
    // `history_size` is caller-controlled and may be huge; grow on demand.
    let mut alphas: Vec<f64> = Vec::new();
    let mut best_point = Vec::new();
    let mut best_gradient = Vec::new();
    let mut s = Vec::new();
    let mut y = Vec::new();
    loop {
        if let Some(reason) = stopping(
            &state,
            options.gradient_tolerance,
            options.max_iterations,
            options.max_evaluations,
        )? {
            state.termination = reason;
            return Ok(state);
        }
        direction(&state.gradient, &history, &mut p, &mut alphas);
        let mut slope = dot(&state.gradient, &p);
        if !p.iter().all(|v| v.is_finite()) || !slope.is_finite() || slope >= 0.0 {
            history.clear();
            p.clear();
            p.extend(state.gradient.iter().map(|g| -g));
            slope = dot(&state.gradient, &p);
        }
        if !slope.is_finite() || slope >= 0.0 {
            return Err(OptimizeError::NumericalFailure(
                "could not construct a finite descent direction",
            ));
        }
        let mut step = match cautious {
            Some(c) if normalize_first_step && state.iterations == 0 => {
                (1.0 / norm(&p)).max(options.min_step).min(c.max_step)
            }
            _ => options.initial_step,
        };
        let mut lo = 0.0;
        let mut hi: Option<f64> = None;
        let mut accepted = None;
        let mut best_armijo = None;
        for _ in 0..options.max_line_search_steps {
            if step < options.min_step || state.evaluations >= options.max_evaluations {
                break;
            }
            for ((t, x), d) in trial.iter_mut().zip(&state.point).zip(&p) {
                *t = x + step * d;
            }
            let mut armijo = false;
            if trial.iter().all(|x| x.is_finite()) && trial != state.point {
                state.evaluations += 1;
                match evaluate_checked(objective, &trial, &mut grad) {
                    Ok(energy) => {
                        armijo = energy <= state.energy + options.armijo_c1 * step * slope;
                        if armijo {
                            if cautious.is_none_or(|c| dot(&grad, &p) >= c.curvature_c2 * slope) {
                                accepted = Some(energy);
                                break;
                            }
                            if best_armijo.is_none_or(|best| energy < best) {
                                best_armijo = Some(energy);
                                best_point.clone_from(&trial);
                                best_gradient.clone_from(&grad);
                            }
                        }
                    }
                    Err(EvalError::NonFinite(_) | EvalError::OutOfDomain(_)) => {}
                    Err(error) => return Err(error.into()),
                }
            }
            if let Some(c) = cautious {
                if armijo || trial == state.point {
                    lo = step;
                } else {
                    hi = Some(step);
                }
                let next = if let Some(upper) = hi {
                    lo + (upper - lo) * 0.5
                } else {
                    (step * 2.0).min(c.max_step)
                };
                if next == step || hi.is_some_and(|upper| next == lo || next == upper) {
                    break;
                }
                step = next;
            } else {
                step *= options.backtrack_factor;
            }
        }
        if accepted.is_none() && best_armijo.is_some() {
            std::mem::swap(&mut trial, &mut best_point);
            std::mem::swap(&mut grad, &mut best_gradient);
            accepted = best_armijo;
        }
        let Some(energy) = accepted else {
            state.termination = if state.evaluations >= options.max_evaluations {
                Termination::MaximumEvaluations
            } else {
                Termination::LineSearchFailed
            };
            return Ok(state);
        };
        s.clear();
        y.clear();
        s.extend(trial.iter().zip(&state.point).map(|(a, b)| a - b));
        y.extend(grad.iter().zip(&state.gradient).map(|(a, b)| a - b));
        let sy = dot(&s, &y);
        let floor = if let Some(c) = cautious {
            c.cautious_eps * state.gradient_norm * norm(&s).powi(2)
        } else {
            1e-12 * norm(&s) * norm(&y)
        };
        let rho = 1.0 / sy;
        if sy.is_finite() && floor.is_finite() && sy > floor && rho.is_finite() {
            let oldest = if history.len() == options.history_size {
                history.pop_front()
            } else {
                None
            };
            history.push_back(Pair { s, y, rho });
            // Refill the evicted pair on the next iteration. Skipped
            // curvature updates leave every live history entry intact.
            (s, y) = oldest.map_or_else(Default::default, |pair| (pair.s, pair.y));
        }
        std::mem::swap(&mut state.point, &mut trial);
        std::mem::swap(&mut state.gradient, &mut grad);
        state.energy = energy;
        state.gradient_norm = norm(&state.gradient);
        state.iterations += 1;
    }
}

/// Minimize with ADADELTA and a step-norm cap. It has no line search, so the
/// energy may increase between iterates; the update sequence continues from
/// the current iterate, while the **returned** point, energy, gradient and
/// gradient norm all belong to the best valid state seen: the lowest energy,
/// ties broken by the smaller gradient norm. The result is therefore never
/// above the initial energy.
///
/// `iterations` and `evaluations` count the whole trajectory. The gradient
/// tolerance is tested on the current iterate; if it is met there but not by
/// the returned best state, the termination is `BestStateNotConverged`. A
/// non-finite or out-of-domain candidate stops with `LineSearchFailed`; other
/// objective errors, including accumulator overflow, return no state.
pub fn minimize_adadelta<O: Objective + ?Sized>(
    objective: &O,
    initial: &[f64],
    options: &AdadeltaOptions,
) -> Result<OptimizationResult, OptimizeError> {
    options.validate()?;
    let mut state = initialize(objective, initial)?;
    let mut best = state.clone();
    let mut eg = vec![0.0; initial.len()];
    let mut edx = vec![0.0_f64; initial.len()];
    let mut delta = vec![0.0; initial.len()];
    let mut trial = vec![0.0; initial.len()];
    let mut grad = vec![0.0; initial.len()];
    let termination = loop {
        if let Some(reason) = stopping(
            &state,
            options.gradient_tolerance,
            options.max_iterations,
            options.max_evaluations,
        )? {
            break reason;
        }
        for i in 0..initial.len() {
            eg[i] = options.rho * eg[i] + (1.0 - options.rho) * state.gradient[i].powi(2);
            if !eg[i].is_finite() || !edx[i].is_finite() {
                return Err(OptimizeError::NumericalFailure(
                    "adadelta accumulator overflow",
                ));
            }
            delta[i] = -((edx[i] + options.epsilon) / (eg[i] + options.epsilon)).sqrt()
                * state.gradient[i];
        }
        let size = norm(&delta);
        if !size.is_finite() {
            break Termination::LineSearchFailed;
        }
        if size > options.max_step_norm {
            for d in &mut delta {
                *d *= options.max_step_norm / size;
            }
        }
        for ((t, x), d) in trial.iter_mut().zip(&state.point).zip(&delta) {
            *t = x + d;
        }
        if !trial.iter().all(|v| v.is_finite()) || trial == state.point {
            break Termination::LineSearchFailed;
        }
        state.evaluations += 1;
        let energy = match evaluate_checked(objective, &trial, &mut grad) {
            Ok(energy) => energy,
            Err(EvalError::NonFinite(_) | EvalError::OutOfDomain(_)) => {
                break Termination::LineSearchFailed;
            }
            Err(error) => return Err(error.into()),
        };
        for (acc, d) in edx.iter_mut().zip(&delta) {
            *acc = options.rho * *acc + (1.0 - options.rho) * d * d;
            if !acc.is_finite() {
                return Err(OptimizeError::NumericalFailure(
                    "adadelta accumulator overflow",
                ));
            }
        }
        std::mem::swap(&mut state.point, &mut trial);
        std::mem::swap(&mut state.gradient, &mut grad);
        state.energy = energy;
        state.gradient_norm = norm(&state.gradient);
        state.iterations += 1;
        if state.energy < best.energy
            || (state.energy == best.energy && state.gradient_norm < best.gradient_norm)
        {
            best = state.clone();
        }
    };
    best.iterations = state.iterations;
    best.evaluations = state.evaluations;
    best.termination = if termination == Termination::GradientConverged
        && best.gradient_norm > options.gradient_tolerance
    {
        Termination::BestStateNotConverged
    } else if best.gradient_norm <= options.gradient_tolerance {
        Termination::GradientConverged
    } else {
        termination
    };
    Ok(best)
}
