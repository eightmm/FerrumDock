//! Controlled initialization contracts, not molecular docking benchmarks.

use fd_core::{EvalError, Pose, Vec3};
use fd_optim::csa::CsaConfig;
use fd_optim::lga::LgaConfig;
use fd_optim::mc_search::{
    optimize_pose_batch_local_counted, optimize_pose_local_counted, run_mc_search_batch,
    run_mc_search_batch_counted, run_mc_search_with_cancel, CountedLocalOptResult, LocalOptConfig,
    LocalOptOutcome, LocalOptWork, LocalTermination, PoseEnergy, PoseEvaluation,
    PoseSearchEvaluator, SearchBoxBounds, SearchConfig, SearchError, SearchStopReason,
};
use fd_optim::search_strategy::{run_strategy, StrategyConfig};
use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicBool, Ordering};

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
        assert_eq!(&*e.batches.borrow(), std::slice::from_ref(expected));
        assert_eq!(r.accounting.init_attempts, expected.len());
        assert_eq!(r.accounting.total_joint_evaluations, expected.len());
        assert_eq!(r.accounting.chains_initialized, expected.len());
    }
}

#[test]
fn final_selection_preserves_search_work_and_resolves_overrides_independently() {
    let mut base = config();
    assert_eq!(base.final_clustering().energy_window, None);
    base.energy_window = Some(-0.0);
    assert_eq!(base.final_clustering().energy_window.unwrap().to_bits(), 0);
    base.energy_window = Some(36.0);
    base.archive_rmsd_cutoff = 6.0;
    let mut wide = base.clone();
    wide.final_rmsd_cutoff = Some(7.0);
    let mut narrow = base.clone();
    narrow.final_energy_window = Some(-0.0);
    assert_eq!(
        narrow.final_clustering().energy_window.unwrap().to_bits(),
        0
    );
    assert_eq!(narrow.final_clustering().rmsd_cutoff, 6.0);
    assert_eq!(wide.final_clustering().energy_window, Some(36.0));

    let configs = [base, wide, narrow];
    let mixed = run_mc_search_batch(&RecordingEvaluator::default(), &configs, None).unwrap();
    for strategy in strategies() {
        let results = configs.each_ref().map(|c| {
            let e = RecordingEvaluator::default();
            let result = run_strategy(&e, c, &strategy, None).unwrap();
            assert_eq!(
                &*e.batches.borrow(),
                std::slice::from_ref(c.initial_poses.as_ref().unwrap())
            );
            result
        });
        if matches!(strategy, StrategyConfig::McChains) {
            assert_eq!(mixed, results);
        }
        let [default, cutoff, window] = results;
        assert_eq!(default.candidates.len(), 3);
        for selected in [cutoff, window] {
            assert_eq!(selected.candidates, default.candidates[..1]);
            assert_eq!(selected.candidate_supports, default.candidate_supports[..1]);
            assert_eq!(selected.accounting, default.accounting);
            assert_eq!(selected.best_search_pose, default.best_search_pose);
        }
    }
}

#[test]
fn invalid_final_selection_is_rejected_before_backend_work() {
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -1.0, -0.0, 0.0] {
        let mut c = config();
        c.final_rmsd_cutoff = Some(value);
        for strategy in strategies() {
            let e = RecordingEvaluator::default();
            assert!(run_strategy(&e, &c, &strategy, None).is_err());
            assert!(e.batches.borrow().is_empty());
        }
        c.final_rmsd_cutoff = None;
        c.final_energy_window = Some(value);
        assert_eq!(c.validate().is_ok(), value == 0.0);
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

#[derive(Default)]
struct ScriptedEvaluator<'a> {
    calls: Cell<usize>,
    evaluations: &'a [Option<EvalError>],
    cancel_after: Option<(usize, &'a AtomicBool)>,
    cancel_on_completed_call: Option<(usize, &'a AtomicBool)>,
}

impl PoseSearchEvaluator for ScriptedEvaluator<'_> {
    fn active_torsions(&self) -> usize {
        1
    }

    fn heavy_atom_indices(&self) -> &[usize] {
        &[0]
    }

    fn evaluate_pose(&self, pose: &Pose) -> Result<PoseEvaluation, EvalError> {
        let call = self.calls.get();
        self.calls.set(call + 1);
        if let Some(Some(error)) = self.evaluations.get(call) {
            return Err(error.clone());
        }
        if let Some((completed, cancel)) = self.cancel_on_completed_call {
            if self.calls.get() == completed {
                cancel.store(true, Ordering::Relaxed);
            }
        }
        let x = pose.translation;
        Ok(PoseEvaluation {
            energy: PoseEnergy {
                search_objective: x.norm_sq(),
                ..PoseEnergy::default()
            },
            atom_coords: vec![x],
            param_gradient: vec![2.0 * x.x, 2.0 * x.y, 2.0 * x.z, 0.0, 0.0, 0.0, 0.0],
        })
    }

    fn evaluate_pose_counted(&self, pose: &Pose) -> (Result<PoseEvaluation, EvalError>, bool) {
        if let Some((limit, cancel)) = self.cancel_after {
            if self.calls.get() >= limit {
                cancel.store(true, Ordering::Relaxed);
                return (Err(EvalError::InvalidInput("scripted cancellation")), false);
            }
        }
        (self.evaluate_pose(pose), true)
    }

    fn optimize_batch_counted(
        &self,
        starts: &[Pose],
        config: &LocalOptConfig,
        budgets: &[usize],
    ) -> Result<Vec<CountedLocalOptResult>, SearchError> {
        optimize_pose_batch_local_counted(self, starts, config, budgets)
    }
}

fn one_start(x: f64, budget: usize) -> SearchConfig {
    let mut c = config();
    c.num_chains = 1;
    c.max_total_evaluations = Some(budget);
    c.local_opt.max_evaluations = budget;
    c.initial_poses.as_mut().unwrap().truncate(1);
    c.initial_poses.as_mut().unwrap()[0].translation.x = x;
    c
}

#[test]
fn rejected_trials_and_fatal_initialization_charge_each_backend_call() {
    let evaluations = [
        None,
        Some(EvalError::OutOfDomain("reject this line-search trial")),
        Some(EvalError::SingularGeometry("abort this solve")),
    ];
    let c = one_start(6.0, 8);
    let e = ScriptedEvaluator {
        evaluations: &evaluations,
        ..Default::default()
    };
    let start = &c.initial_poses.as_ref().unwrap()[0];
    let local = optimize_pose_local_counted(&e, start, &c.local_opt, 8);
    assert!(local.result.is_err());
    assert_eq!(local.work, LocalOptWork::joint(e.calls.get()));
    assert_eq!(e.calls.replace(0), 3);

    let result = run_mc_search_with_cancel(&e, &c, None).unwrap();
    assert_eq!(result.accounting.total_joint_evaluations, e.calls.get());
    assert_eq!(e.calls.replace(0), 3);
    assert_eq!(
        result.stop_reason,
        SearchStopReason::AllChainsFailedInitialization
    );

    let rejected = optimize_pose_local_counted(&e, start, &c.local_opt, 0);
    assert!(rejected.result.is_err());
    assert_eq!(rejected.work, LocalOptWork::default());
    assert_eq!(e.calls.get(), 0);

    let mut invalid = start.clone();
    invalid.translation.x = f64::NAN;
    let rejected = optimize_pose_local_counted(&e, &invalid, &c.local_opt, 8);
    assert!(matches!(rejected.result, Err(SearchError::Evaluation(_))));
    assert_eq!(rejected.work, LocalOptWork::default());
    assert_eq!(e.calls.get(), 0);
    assert_eq!(
        e.optimize_batch(&[invalid], &c.local_opt, &[8]).unwrap(),
        [rejected.result],
    );

    // With implicit starts, an authorized retry can use only the one credit
    // left after the failed solve spent three of its four reserved calls.
    let mut retry = one_start(6.0, 4);
    retry.initial_poses = None;
    retry.max_init_retries_per_chain = 1;
    let result = run_mc_search_with_cancel(&e, &retry, None).unwrap();
    assert_eq!(result.accounting.init_attempts, 2);
    assert_eq!(result.accounting.total_joint_evaluations, e.calls.get());
    assert_eq!(e.calls.get(), 4);
    assert_eq!(result.accounting.proposals_attempted, 0);
}

#[test]
fn failed_proposal_consumes_its_remaining_chain_quota() {
    let e = ScriptedEvaluator {
        evaluations: &[
            None,
            None,
            Some(EvalError::OutOfDomain("reject this line-search trial")),
            Some(EvalError::SingularGeometry("abort this solve")),
        ],
        ..Default::default()
    };
    let mut c = one_start(0.0, 4);
    c.proposals_per_chain = 5;
    c.mutation_probs.translation = 1.0;
    c.mutation_probs.rotation = 0.0;
    c.mutation_probs.torsion = 0.0;
    let result = run_mc_search_with_cancel(&e, &c, None).unwrap();
    assert_eq!(result.accounting.total_joint_evaluations, e.calls.get());
    assert_eq!(e.calls.get(), 4);
    assert_eq!(result.accounting.proposals_attempted, 1);
    assert_eq!(result.accounting.proposals_rejected_local_failure, 1);
    assert_eq!(
        result.stop_reason,
        SearchStopReason::EvaluationBudgetExhausted
    );
}

#[test]
fn cancellation_charges_only_work_completed_before_the_guard() {
    for limit in [0, 2] {
        let cancel = AtomicBool::new(false);
        let e = ScriptedEvaluator {
            cancel_after: Some((limit, &cancel)),
            ..Default::default()
        };
        let mut c = one_start(6.0, 8);
        c.proposals_per_chain = 0;
        let result = run_mc_search_with_cancel(&e, &c, Some(&cancel)).unwrap();
        assert_eq!(result.stop_reason, SearchStopReason::Cancelled);
        assert_eq!(result.accounting.init_attempts, 1);
        assert_eq!(result.accounting.proposals_attempted, 0);
        assert_eq!(result.accounting.total_joint_evaluations, e.calls.get());
        assert_eq!(e.calls.get(), limit);
    }
}

#[test]
fn cancellation_during_a_completed_batch_preserves_its_stop_reason() {
    for (budget, proposals, calls, expected) in [
        (4, 0, 1, SearchStopReason::Completed),
        (4, 1, 2, SearchStopReason::Completed),
        (1, 1, 1, SearchStopReason::EvaluationBudgetExhausted),
        (4, 1, 1, SearchStopReason::Cancelled),
    ] {
        let cancel = AtomicBool::new(false);
        let e = ScriptedEvaluator {
            cancel_on_completed_call: Some((calls, &cancel)),
            ..Default::default()
        };
        let mut c = one_start(0.0, budget);
        c.proposals_per_chain = proposals;
        c.mutation_probs.translation = 0.0;
        c.mutation_probs.rotation = 1.0;
        c.mutation_probs.torsion = 0.0;
        let result = run_mc_search_with_cancel(&e, &c, Some(&cancel)).unwrap();
        assert_eq!(result.stop_reason, expected);
        assert_eq!(
            result.accounting.cancelled,
            expected == SearchStopReason::Cancelled
        );
        assert_eq!(result.accounting.init_attempts, 1);
        assert_eq!(result.accounting.proposals_attempted, calls - 1);
        assert_eq!(result.accounting.total_joint_evaluations, e.calls.get());
        assert_eq!(e.calls.get(), calls);
        assert_eq!(result.candidates.len(), 1);
    }
}

#[test]
fn partial_batch_keeps_completed_work_and_the_unresolved_reservation() {
    #[derive(Default)]
    struct PartialBatch<'a> {
        evaluators: [ScriptedEvaluator<'static>; 3],
        cancel: Option<&'a AtomicBool>,
    }

    impl PoseSearchEvaluator for PartialBatch<'_> {
        fn active_torsions(&self) -> usize {
            1
        }

        fn heavy_atom_indices(&self) -> &[usize] {
            &[0]
        }

        fn evaluate_pose(&self, _: &Pose) -> Result<PoseEvaluation, EvalError> {
            unreachable!("each start has its own evaluator")
        }

        fn optimize_batch_counted(
            &self,
            starts: &[Pose],
            config: &LocalOptConfig,
            budgets: &[usize],
        ) -> Result<Vec<CountedLocalOptResult>, SearchError> {
            assert_eq!(budgets, &[4, 4, 4]);
            let mut receipts = Vec::new();
            for (i, (evaluator, start)) in self.evaluators.iter().zip(starts).enumerate() {
                assert_eq!(evaluator.calls.get(), 0, "no redispatch after failure");
                if i == 1 {
                    evaluator.evaluate_pose(start).unwrap();
                    // Inject mixed work categories that the fixed-chart scorer does
                    // not produce. Only joint backend calls are observed here.
                    let work = LocalOptWork {
                        energy_only_evaluations: 1,
                        joint_evaluations: 1,
                        other_evaluations: 1,
                    };
                    let error = SearchError::EvaluatorMismatch("simulated batch interruption");
                    receipts.push(match self.cancel {
                        Some(cancel) => {
                            cancel.store(true, Ordering::Relaxed);
                            CountedLocalOptResult::complete(Err(error), work)
                        }
                        None => CountedLocalOptResult::indeterminate(error, work),
                    });
                } else {
                    receipts.push(optimize_pose_local_counted(
                        evaluator, start, config, budgets[i],
                    ));
                }
            }
            Ok(receipts)
        }
    }

    let e = PartialBatch::default();
    let configs = vec![one_start(0.0, 4); 3];
    let error = run_mc_search_batch_counted(&e, &configs, None).unwrap_err();
    let expected_work = |e: &PartialBatch<'_>| {
        let [first, middle, last] = e
            .evaluators
            .each_ref()
            .map(|evaluator| evaluator.calls.get());
        assert_eq!([first, middle, last], [1, 1, 1]);
        [
            LocalOptWork::joint(first),
            LocalOptWork {
                energy_only_evaluations: 1,
                joint_evaluations: middle,
                other_evaluations: 1,
            },
            LocalOptWork::joint(last),
        ]
    };
    assert_eq!(error.task_work, expected_work(&e));
    assert_eq!(error.task_unresolved_evaluations, [0, 1, 0]);
    assert_eq!(
        error.error,
        SearchError::EvaluatorMismatch("simulated batch interruption")
    );

    let cancel = AtomicBool::new(false);
    let e = PartialBatch {
        cancel: Some(&cancel),
        ..PartialBatch::default()
    };
    let results = run_mc_search_batch_counted(&e, &configs, Some(&cancel)).unwrap();
    let stop_reasons = [
        SearchStopReason::Cancelled,
        SearchStopReason::AllChainsFailedInitialization,
        SearchStopReason::Cancelled,
    ];
    for ((counted, expected), stop_reason) in
        results.iter().zip(expected_work(&e)).zip(stop_reasons)
    {
        assert_eq!(counted.work, expected);
        assert_eq!(counted.result.stop_reason, stop_reason);
        assert_eq!(
            counted.result.accounting.total_energy_only_evaluations,
            expected.energy_only_evaluations,
        );
        assert_eq!(
            counted.result.accounting.total_joint_evaluations,
            expected.joint_evaluations,
        );
        assert_eq!(counted.result.accounting.proposals_attempted, 0);
    }
}

#[test]
fn counted_and_legacy_paths_match_fixed_work_candidates_and_accounting() {
    #[derive(Default)]
    struct LegacyEvaluator(ScriptedEvaluator<'static>);

    impl PoseSearchEvaluator for LegacyEvaluator {
        fn active_torsions(&self) -> usize {
            self.0.active_torsions()
        }

        fn heavy_atom_indices(&self) -> &[usize] {
            self.0.heavy_atom_indices()
        }

        fn evaluate_pose(&self, pose: &Pose) -> Result<PoseEvaluation, EvalError> {
            self.0.evaluate_pose(pose)
        }
    }

    let mut c = one_start(6.0, 24);
    c.proposals_per_chain = 3;
    let legacy_evaluator = LegacyEvaluator::default();
    let counted_evaluator = ScriptedEvaluator::default();
    let legacy = run_mc_search_with_cancel(&legacy_evaluator, &c, None).unwrap();
    let mut results =
        run_mc_search_batch_counted(&counted_evaluator, std::slice::from_ref(&c), None).unwrap();
    let counted = results.pop().unwrap();
    assert_eq!(legacy.stop_reason, SearchStopReason::Completed);
    assert_eq!(legacy.accounting.proposals_attempted, c.proposals_per_chain);
    assert!(!legacy.candidates.is_empty());
    assert_eq!(legacy, counted.result);
    assert_eq!(
        legacy_evaluator.0.calls.get(),
        counted_evaluator.calls.get()
    );
    assert_eq!(
        counted.work,
        LocalOptWork::joint(counted_evaluator.calls.get())
    );
}
