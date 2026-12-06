//! CPU FP64 minimization of one specified pose with the AD4 or FerrumScore
//! direct objective. The request uses the kinematics frame of the supplied
//! ligand; the identity pose leaves its prepared coordinates unchanged.

use fd_chem::ad4::PreparedAd4;
use fd_chem::ferrum::{FerrumFeaturePlan, PreparedFerrum};
use fd_chem::PreparedMolecule;
use fd_core::{EvalError, LocalChart, MolecularKinematics, Objective, Pose, Vec3};
use fd_optim::{minimize, BfgsOptions, OptimizeError, Termination};
use fd_scoring::ad4::Ad4Profile;
use fd_scoring::ad4_pose::{Ad4PoseEvaluation, Ad4Scratch};
use fd_scoring::ferrum_pose::{FerrumPoseEvaluation, FerrumPoseEvaluator, FerrumScratch};
use fd_scoring::SearchBox;
use std::cell::RefCell;
use std::collections::VecDeque;

#[derive(Clone, Copy, Debug)]
pub enum DirectMinimizeProfile<'a> {
    Ad4,
    FerrumS0,
    /// Explicit declared feature plan for this exact prepared pair.
    FerrumS1(&'a FerrumFeaturePlan),
}

/// Each branch retains the profile's native terms, units and reporting rule.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DirectScore {
    Ad4(Ad4PoseEvaluation),
    Ferrum(FerrumPoseEvaluation),
}

impl DirectScore {
    /// Includes the heavy-atom box penalty and variable intraligand energy.
    pub fn search_objective(self) -> f64 {
        match self {
            Self::Ad4(e) => e.search_objective(),
            Self::Ferrum(e) => e.search_objective(),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct DirectMinimum {
    pub pose: Pose,
    /// Every prepared ligand atom, in input order and in angstroms.
    pub coordinates: Vec<Vec3>,
    pub initial_score: DirectScore,
    pub final_score: DirectScore,
    pub termination: Termination,
    pub iterations: usize,
    /// Initial joint value/gradient call plus all line-search trials.
    pub evaluations: usize,
}

struct ChartObjective<'a, F> {
    chart: &'a LocalChart,
    evaluate: RefCell<F>,
    initial_score: RefCell<Option<DirectScore>>,
    history: RefCell<VecDeque<(Vec<f64>, DirectScore)>>,
    history_limit: usize,
}

impl<F> Objective for ChartObjective<'_, F>
where
    F: FnMut(&LocalChart, &[f64], &mut [f64]) -> Result<DirectScore, EvalError>,
{
    fn dimension(&self) -> usize {
        self.chart.dimension()
    }

    fn evaluate(&self, point: &[f64], gradient: &mut [f64]) -> Result<f64, EvalError> {
        let score = (self.evaluate.borrow_mut())(self.chart, point, gradient)?;
        self.initial_score.borrow_mut().get_or_insert(score);
        let mut history = self.history.borrow_mut();
        if history.len() == self.history_limit {
            history.pop_front();
        }
        history.push_back((point.to_owned(), score));
        Ok(score.search_objective())
    }
}

/// Run opt00 (full BFGS with Armijo backtracking) from exactly `start`.
/// `max_evaluations` includes failed trials. There is no final uncounted
/// rescore, alternate start, file I/O or backend fallback. Returning budget
/// exhaustion or an unsuccessful line search preserves the last accepted pose.
pub fn minimize_direct(
    receptor: &PreparedMolecule,
    ligand: &PreparedMolecule,
    profile: DirectMinimizeProfile<'_>,
    search_box: SearchBox,
    start: &Pose,
    max_evaluations: usize,
) -> Result<DirectMinimum, OptimizeError> {
    if max_evaluations == 0 {
        return Err(OptimizeError::InvalidOptions(
            "evaluation budget must be positive",
        ));
    }
    if start.torsions.len() != ligand.active_torsion_count {
        return Err(
            EvalError::InvalidInput("start torsion count differs from prepared ligand").into(),
        );
    }
    match profile {
        DirectMinimizeProfile::Ad4 => {
            let chart = LocalChart::new(start.clone())?;
            let mut score_gradient = vec![0.; chart.dimension()];
            let prepared = PreparedAd4::new(receptor, ligand)?;
            let eval = prepared.direct_evaluator(ligand, Ad4Profile::default(), search_box)?;
            let mut scratch = Ad4Scratch::new();
            run(
                &chart,
                eval.model().kinematics(),
                max_evaluations,
                |chart, point, gradient| {
                    eval.evaluate_chart(chart, point, &mut scratch, &mut score_gradient, gradient)
                        .map(DirectScore::Ad4)
                },
            )
        }
        DirectMinimizeProfile::FerrumS0 | DirectMinimizeProfile::FerrumS1(_) => {
            let prepared = PreparedFerrum::new(receptor, ligand)?;
            let evaluator = if let DirectMinimizeProfile::FerrumS1(plan) = profile {
                prepared.pose_evaluator_s1(ligand, plan)?
            } else {
                prepared.pose_evaluator_s0(ligand)?
            }
            .with_search_box(search_box)?;
            minimize_ferrum_evaluator(&evaluator, start, max_evaluations)
        }
    }
}

/// Minimize the supplied Ferrum evaluator with the same bounded opt00
/// controller used by the prepared AD4/S0/S1 entry point. The evaluator owns
/// the ligand kinematics and optional box. Coordinates are in prepared order.
pub fn minimize_ferrum_evaluator(
    evaluator: &FerrumPoseEvaluator,
    start: &Pose,
    max_evaluations: usize,
) -> Result<DirectMinimum, OptimizeError> {
    if max_evaluations == 0 {
        return Err(OptimizeError::InvalidOptions(
            "evaluation budget must be positive",
        ));
    }
    if start.dof() != evaluator.dof() {
        return Err(
            EvalError::InvalidInput("start torsion count differs from prepared ligand").into(),
        );
    }
    let chart = LocalChart::new(start.clone())?;
    let mut score_gradient = vec![0.; chart.dimension()];
    let mut scratch = FerrumScratch::new();
    run(
        &chart,
        evaluator.kinematics(),
        max_evaluations,
        |chart, point, gradient| {
            evaluator
                .evaluate_chart(chart, point, &mut scratch, &mut score_gradient, gradient)
                .map(DirectScore::Ferrum)
        },
    )
}

fn run(
    chart: &LocalChart,
    kinematics: &MolecularKinematics,
    budget: usize,
    evaluate: impl FnMut(&LocalChart, &[f64], &mut [f64]) -> Result<DirectScore, EvalError>,
) -> Result<DirectMinimum, OptimizeError> {
    let options = BfgsOptions {
        max_evaluations: budget,
        max_iterations: budget,
        ..Default::default()
    };
    // During one line search BFGS retains the previous accepted point. A
    // window of its trial limit plus one retains that point even on failure.
    let objective = ChartObjective {
        chart,
        evaluate: RefCell::new(evaluate),
        initial_score: RefCell::new(None),
        history: RefCell::new(VecDeque::new()),
        history_limit: options.max_line_search_steps + 1,
    };
    let result = minimize(&objective, &vec![0.; chart.dimension()], &options)?;
    let initial_score = objective
        .initial_score
        .into_inner()
        .ok_or(OptimizeError::NumericalFailure("missing starting score"))?;
    let final_score = objective
        .history
        .into_inner()
        .into_iter()
        .rev()
        .find(|(p, _)| p == &result.point)
        .map(|(_, score)| score)
        .ok_or(OptimizeError::NumericalFailure("missing accepted score"))?;
    let pose = chart.pose_at(&result.point)?;
    let mut coordinates = vec![Vec3::ZERO; kinematics.reference_coords().len()];
    kinematics.apply_pose(&pose, &mut coordinates)?;
    Ok(DirectMinimum {
        pose,
        coordinates,
        initial_score,
        final_score,
        termination: result.termination,
        iterations: result.iterations,
        evaluations: result.evaluations,
    })
}
