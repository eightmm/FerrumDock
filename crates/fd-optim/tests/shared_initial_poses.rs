//! Controlled initialization contracts, not molecular docking benchmarks.

use fd_core::{EvalError, Pose, Vec3};
use fd_optim::csa::CsaConfig;
use fd_optim::lga::LgaConfig;
use fd_optim::mc_search::{
    run_mc_search_batch, LocalOptConfig, LocalOptOutcome, LocalTermination, PoseEnergy,
    PoseEvaluation, PoseSearchEvaluator, SearchBoxBounds, SearchConfig, SearchError,
};
use fd_optim::search_strategy::{run_strategy, StrategyConfig};
use std::cell::RefCell;

#[derive(Default)]
struct RecordingEvaluator {
    batches: RefCell<Vec<Vec<Pose>>>,
    failed_x: Option<f64>,
}

impl PoseSearchEvaluator for RecordingEvaluator {
    fn active_torsions(&self) -> usize {
        1
    }

    fn heavy_atom_indices(&self) -> &[usize] {
        &[0]
    }

    fn evaluate_pose(&self, _: &Pose) -> Result<PoseEvaluation, EvalError> {
        unreachable!("mechanics fixture overrides optimize_batch")
    }

    fn optimize_batch(
        &self,
        starts: &[Pose],
        _: &LocalOptConfig,
        budgets: &[usize],
    ) -> Result<Vec<Result<LocalOptOutcome, SearchError>>, SearchError> {
        assert_eq!(starts.len(), budgets.len());
        assert!(budgets.iter().all(|&b| b == 1));
        self.batches.borrow_mut().push(starts.to_vec());
        Ok(starts
            .iter()
            .map(|pose| {
                Ok(LocalOptOutcome {
                    pose: pose.clone(),
                    energy: PoseEnergy {
                        search_objective: pose.translation.norm_sq(),
                        ..PoseEnergy::default()
                    },
                    atom_coords: vec![pose.translation],
                    gradient_norm: 0.0,
                    iterations: 0,
                    evaluations: 1,
                    termination: if self.failed_x == Some(pose.translation.x) {
                        LocalTermination::LineSearchFailed
                    } else {
                        LocalTermination::GradientConverged
                    },
                })
            })
            .collect())
    }
}

fn config() -> SearchConfig {
    let b = SearchBoxBounds::new(Vec3::ZERO, Vec3::new(40.0, 40.0, 40.0)).unwrap();
    let mut c = SearchConfig::new(b);
    c.num_chains = 3;
    c.max_init_retries_per_chain = 0;
    c.max_total_evaluations = Some(3);
    c.local_opt.max_evaluations = 1;
    c.energy_window = None;
    c.initial_poses = Some(
        [-6.0, 0.0, 6.0]
            .into_iter()
            .map(|x| Pose {
                translation: Vec3::new(x, 0.0, 0.0),
                ..Pose::identity(1)
            })
            .collect(),
    );
    c
}

fn strategies() -> [StrategyConfig; 3] {
    [
        StrategyConfig::McChains,
        StrategyConfig::Csa(CsaConfig {
            bank_size: 3,
            ..CsaConfig::default()
        }),
        StrategyConfig::Lga(LgaConfig {
            population_size: 3,
            local_search_rate: 1.0,
            ..LgaConfig::default()
        }),
    ]
}

#[test]
fn all_strategies_receive_the_same_ordered_raw_starts() {
    let c = config();
    let expected = c.initial_poses.as_ref().unwrap();
    for strategy in strategies() {
        let e = RecordingEvaluator::default();
        let r = run_strategy(&e, &c, &strategy, None).unwrap();
        assert_eq!(&*e.batches.borrow(), &[expected.clone()]);
        assert_eq!(r.accounting.init_attempts, expected.len());
        assert_eq!(r.accounting.total_joint_evaluations, expected.len());
        assert_eq!(r.accounting.chains_initialized, expected.len());
    }
}

#[test]
fn invalid_cohorts_are_rejected_before_backend_work() {
    for bad_case in 0..4 {
        let mut c = config();
        match bad_case {
            0 => {
                c.initial_poses.as_mut().unwrap().pop();
            }
            1 => c.initial_poses.as_mut().unwrap()[2].translation.x = f64::NAN,
            2 => c.initial_poses.as_mut().unwrap()[2].torsions.clear(),
            3 => c.max_init_retries_per_chain = 1,
            _ => unreachable!(),
        }
        for strategy in strategies() {
            let e = RecordingEvaluator::default();
            assert!(run_strategy(&e, &c, &strategy, None).is_err());
            assert!(e.batches.borrow().is_empty());
        }
    }
}

#[test]
fn partial_initialization_budget_consumes_only_the_same_prefix() {
    let mut c = config();
    c.max_total_evaluations = Some(2);
    for strategy in strategies() {
        let e = RecordingEvaluator::default();
        let r = run_strategy(&e, &c, &strategy, None).unwrap();
        assert_eq!(
            e.batches.borrow()[0],
            c.initial_poses.as_ref().unwrap()[..2]
        );
        assert_eq!(e.batches.borrow().len(), 1);
        assert_eq!(r.accounting.init_attempts, 2);
        assert_eq!(r.accounting.total_joint_evaluations, 2);
        assert_eq!(r.accounting.chains_initialized, 2);
    }
}

#[test]
fn failed_initial_pose_does_not_trigger_hidden_random_replacement() {
    let c = config();
    for strategy in strategies() {
        let e = RecordingEvaluator {
            failed_x: Some(0.0),
            ..RecordingEvaluator::default()
        };
        let r = run_strategy(&e, &c, &strategy, None).unwrap();
        assert_eq!(
            &*e.batches.borrow(),
            &[c.initial_poses.as_ref().unwrap().clone()]
        );
        assert_eq!(r.accounting.chains_initialized, 2);
        assert_eq!(r.accounting.chains_failed_initialization, 1);
        assert_eq!(r.accounting.total_joint_evaluations, 3);
    }
}

#[test]
fn mc_batch_preserves_each_tasks_cohort_and_separate_results() {
    let a = config();
    let mut b = config();
    b.seed += 1;
    for pose in b.initial_poses.as_mut().unwrap() {
        pose.translation.y += 1.0;
    }
    let e = RecordingEvaluator::default();
    let batch = run_mc_search_batch(&e, &[a.clone(), b.clone()], None).unwrap();
    let expected: Vec<Pose> = a
        .initial_poses
        .as_ref()
        .unwrap()
        .iter()
        .chain(b.initial_poses.as_ref().unwrap())
        .cloned()
        .collect();
    assert_eq!(e.batches.borrow()[0], expected);
    for (result, c) in batch.iter().zip([a, b]) {
        let separate = run_strategy(
            &RecordingEvaluator::default(),
            &c,
            &StrategyConfig::McChains,
            None,
        )
        .unwrap();
        assert_eq!(result, &separate);
    }
}
