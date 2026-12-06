use fd_core::{EvalError, Pose, Vec3};
use fd_optim::csa::{run_csa_search_counted, CsaConfig};
use fd_optim::lga::{run_lga_search_counted, LgaConfig};
use fd_optim::mc_search::{
    optimize_pose_batch_local_counted, CountedBatchSearchError, CountedLocalOptResult,
    CountedMcSearchResult, LocalOptConfig, LocalOptWork, PoseEnergy, PoseEvaluation,
    PoseSearchEvaluator, SearchBoxBounds, SearchConfig, SearchError, SearchStopReason,
};
use std::cell::Cell;
use std::sync::atomic::{AtomicBool, Ordering};

#[derive(Clone, Copy, Debug)]
enum Strategy {
    Csa,
    Lga,
}

impl Strategy {
    fn run(
        self,
        evaluator: &impl PoseSearchEvaluator,
        search: &SearchConfig,
        cancel: Option<&AtomicBool>,
    ) -> Result<CountedMcSearchResult, CountedBatchSearchError> {
        let starts = search.initial_poses.as_ref().unwrap().len();
        match self {
            Self::Csa => run_csa_search_counted(
                evaluator,
                search,
                &CsaConfig {
                    bank_size: starts,
                    seeds_per_round: 1,
                    children_per_seed: 1,
                    rounds: 1,
                    ..CsaConfig::default()
                },
                cancel,
            ),
            Self::Lga => run_lga_search_counted(
                evaluator,
                search,
                &LgaConfig {
                    population_size: starts,
                    elite_count: 1,
                    tournament_size: 1,
                    generations: 1,
                    local_search_rate: 1.0,
                    ..LgaConfig::default()
                },
                cancel,
            ),
        }
    }
}

fn search(xs: &[f64], total: usize, per_start: usize) -> SearchConfig {
    let bounds = SearchBoxBounds::new(Vec3::ZERO, Vec3::new(20.0, 20.0, 20.0)).unwrap();
    let mut search = SearchConfig::new(bounds);
    search.initial_poses = Some(
        xs.iter()
            .map(|&x| {
                let mut pose = Pose::identity(0);
                pose.translation.x = x;
                pose
            })
            .collect(),
    );
    search.max_total_evaluations = Some(total);
    search.max_init_retries_per_chain = 0;
    search.local_opt.max_evaluations = per_start;
    search
}

#[derive(Default)]
struct Observed<'a> {
    backend_calls: Cell<usize>,
    failures: &'a [Option<EvalError>],
    cancel_after: Option<(usize, &'a AtomicBool)>,
    signal_on_call: Option<(usize, &'a AtomicBool)>,
    missing_coords_on_call: Option<usize>,
}

impl PoseSearchEvaluator for Observed<'_> {
    fn active_torsions(&self) -> usize {
        0
    }

    fn heavy_atom_indices(&self) -> &[usize] {
        &[0]
    }

    fn evaluate_pose(&self, pose: &Pose) -> Result<PoseEvaluation, EvalError> {
        let index = self.backend_calls.get();
        self.backend_calls.set(index + 1);
        if let Some((call, signal)) = self.signal_on_call {
            if call == index + 1 {
                signal.store(true, Ordering::Relaxed);
            }
        }
        if let Some(Some(error)) = self.failures.get(index) {
            return Err(error.clone());
        }
        let x = pose.translation.x;
        Ok(PoseEvaluation {
            energy: PoseEnergy {
                search_objective: x * x,
                ..PoseEnergy::default()
            },
            atom_coords: if self.missing_coords_on_call == Some(index + 1) {
                Vec::new()
            } else {
                vec![pose.translation]
            },
            param_gradient: vec![2.0 * x, 0.0, 0.0, 0.0, 0.0, 0.0],
        })
    }

    fn evaluate_pose_counted(&self, pose: &Pose) -> (Result<PoseEvaluation, EvalError>, bool) {
        if let Some((limit, cancel)) = self.cancel_after {
            if self.backend_calls.get() == limit {
                cancel.store(true, Ordering::Relaxed);
                return (Err(EvalError::InvalidInput("evaluation cancelled")), false);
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

#[test]
fn failed_solve_charges_each_observed_call_including_rejected_trial() {
    for strategy in [Strategy::Csa, Strategy::Lga] {
        let evaluator = Observed {
            failures: &[
                None,
                Some(EvalError::OutOfDomain("reject this trial")),
                Some(EvalError::SingularGeometry("abort this solve")),
            ],
            ..Observed::default()
        };
        let result = strategy
            .run(&evaluator, &search(&[6.0, 6.0], 8, 8), None)
            .unwrap();
        assert_eq!(evaluator.backend_calls.get(), 3, "{strategy:?}");
        assert_eq!(
            result.work,
            LocalOptWork::joint(evaluator.backend_calls.get())
        );
        assert_eq!(result.result.accounting.total_joint_evaluations, 3);
        assert_eq!(result.result.accounting.proposals_rejected_local_failure, 1);
        assert_eq!(result.result.accounting.init_attempts, 1);
        assert_eq!(
            result.result.stop_reason,
            SearchStopReason::AllChainsFailedInitialization
        );
    }
}

#[derive(Clone, Copy)]
enum Batch {
    CompletedWithFailure,
    OverBudget,
    Indeterminate,
    IndeterminateFull,
    Short,
    OuterError,
}

struct BatchEvaluator {
    batch: Batch,
    joint: Observed<'static>,
    value_calls: Cell<usize>,
    other_calls: Cell<usize>,
    batches: Cell<usize>,
}

const INTERRUPTED: SearchError = SearchError::EvaluatorMismatch("interrupted local launch");

impl PoseSearchEvaluator for BatchEvaluator {
    fn active_torsions(&self) -> usize {
        0
    }

    fn heavy_atom_indices(&self) -> &[usize] {
        &[0]
    }

    fn evaluate_pose(&self, pose: &Pose) -> Result<PoseEvaluation, EvalError> {
        self.joint.evaluate_pose(pose)
    }

    fn optimize_batch_counted(
        &self,
        starts: &[Pose],
        config: &LocalOptConfig,
        budgets: &[usize],
    ) -> Result<Vec<CountedLocalOptResult>, SearchError> {
        let batch = self.batches.replace(self.batches.get() + 1);
        if batch != 0 {
            // A complete receipt gives unused work back. A fatal receipt must
            // never be retried, even when another start has a completed result.
            assert!(matches!(self.batch, Batch::CompletedWithFailure));
            assert!(matches!(budgets, [4] | [4, 1]), "work refunded incorrectly");
            return optimize_pose_batch_local_counted(self, starts, config, budgets);
        }
        assert_eq!(budgets, [4, 4, 2]);
        if matches!(self.batch, Batch::OuterError) {
            self.evaluate_pose(&starts[0]).unwrap();
            return Err(INTERRUPTED);
        }
        let mut receipts =
            optimize_pose_batch_local_counted(self, &starts[..1], config, &budgets[..1])?;
        if matches!(self.batch, Batch::Short) {
            return Ok(receipts);
        }
        let joint_before = self.joint.backend_calls.get();
        let joint_calls = match self.batch {
            Batch::OverBudget => 3,
            Batch::IndeterminateFull => 2,
            _ => 1,
        };
        for _ in 0..joint_calls {
            self.evaluate_pose(&starts[1]).unwrap();
        }
        // Synthetic extra categories. Each evaluation is independently
        // observed before it is reported by the local solver.
        self.value_calls.set(self.value_calls.get() + 1);
        self.other_calls.set(self.other_calls.get() + 1);
        let work = LocalOptWork {
            joint_evaluations: self.joint.backend_calls.get() - joint_before,
            energy_only_evaluations: self.value_calls.get(),
            other_evaluations: self.other_calls.get(),
        };
        receipts.push(
            if matches!(self.batch, Batch::Indeterminate | Batch::IndeterminateFull) {
                CountedLocalOptResult::indeterminate(INTERRUPTED, work)
            } else {
                CountedLocalOptResult::complete(Err(INTERRUPTED), work)
            },
        );
        receipts.extend(optimize_pose_batch_local_counted(
            self,
            &starts[2..],
            config,
            &budgets[2..],
        )?);
        Ok(receipts)
    }
}

impl BatchEvaluator {
    fn observed(&self) -> LocalOptWork {
        LocalOptWork {
            joint_evaluations: self.joint.backend_calls.get(),
            energy_only_evaluations: self.value_calls.get(),
            other_evaluations: self.other_calls.get(),
        }
    }
}

#[test]
fn settles_all_completed_work_and_quarantines_unknown_reservations() {
    for strategy in [Strategy::Csa, Strategy::Lga] {
        for (batch, unresolved, known_joint, expected_error) in [
            (Batch::Indeterminate, 1, 3, INTERRUPTED),
            (Batch::IndeterminateFull, 0, 4, INTERRUPTED),
            (
                Batch::OverBudget,
                0,
                5,
                SearchError::EvaluatorMismatch("local solve exceeded its evaluation reservation"),
            ),
            (
                Batch::Short,
                6,
                1,
                SearchError::EvaluatorMismatch("optimize_batch returned mismatched result count"),
            ),
            (Batch::OuterError, 10, 0, INTERRUPTED),
        ] {
            let evaluator = BatchEvaluator {
                batch,
                joint: Observed::default(),
                value_calls: Cell::new(0),
                other_calls: Cell::new(0),
                batches: Cell::new(0),
            };
            let search = search(&[0.0; 3], 10, 4);
            let failure = strategy.run(&evaluator, &search, None).unwrap_err();
            assert_eq!(evaluator.batches.get(), 1);
            assert_eq!(failure.task_unresolved_evaluations, [unresolved]);
            assert_eq!(
                failure.task_indeterminate_evaluations,
                [!matches!(batch, Batch::OverBudget)]
            );
            assert_eq!(failure.error, expected_error);
            let mut expected = evaluator.observed();
            if matches!(batch, Batch::OuterError) {
                assert_eq!(expected.joint_evaluations, 1);
                // The evaluator did work but gave the controller no receipt.
                expected.joint_evaluations = 0;
            }
            assert_eq!(expected.joint_evaluations, known_joint);
            assert_eq!(failure.task_work, [expected], "{strategy:?}");
        }
    }
}

#[test]
fn complete_failure_receipt_keeps_all_work_categories_and_releases_unused_budget() {
    for strategy in [Strategy::Csa, Strategy::Lga] {
        let evaluator = BatchEvaluator {
            batch: Batch::CompletedWithFailure,
            joint: Observed::default(),
            value_calls: Cell::new(0),
            other_calls: Cell::new(0),
            batches: Cell::new(0),
        };
        let result = strategy
            .run(&evaluator, &search(&[0.0; 3], 10, 4), None)
            .unwrap();
        assert!(evaluator.batches.get() > 1);
        assert_eq!(result.work, evaluator.observed());
        assert_eq!(
            result.result.accounting.total_joint_evaluations,
            result.work.joint_evaluations
        );
        assert_eq!(result.result.accounting.total_energy_only_evaluations, 1);
        assert_eq!(result.work.other_evaluations, 1);
        assert_eq!(result.result.accounting.proposals_rejected_local_failure, 1);
        assert!(
            result.work.joint_evaluations
                + result.work.energy_only_evaluations
                + result.work.other_evaluations
                <= 10
        );
    }
}

#[test]
fn guarded_local_dispatch_charges_only_started_evaluations() {
    for strategy in [Strategy::Csa, Strategy::Lga] {
        for limit in [0, 2] {
            let cancel = AtomicBool::new(false);
            let evaluator = Observed {
                cancel_after: Some((limit, &cancel)),
                ..Observed::default()
            };
            let result = strategy
                .run(&evaluator, &search(&[6.0, 6.0], 8, 8), Some(&cancel))
                .unwrap();
            assert!(cancel.load(Ordering::Relaxed));
            assert_eq!(evaluator.backend_calls.get(), limit);
            assert_eq!(result.work, LocalOptWork::joint(limit), "{strategy:?}");
            assert_eq!(result.result.accounting.total_joint_evaluations, limit);
            assert_eq!(result.result.accounting.init_attempts, 1);
            assert_eq!(result.result.accounting.proposals_attempted, 0);
            assert_eq!(result.result.stop_reason, SearchStopReason::Cancelled);
            assert!(result.result.accounting.cancelled);
        }
    }
}

#[test]
fn final_local_batch_marks_cancellation_only_if_work_is_denied() {
    let backend_failure = [
        None,
        None,
        Some(EvalError::SingularGeometry("backend failed")),
    ];
    for strategy in [Strategy::Csa, Strategy::Lga] {
        for (deny, failures, total, expected_calls, expected_stop) in [
            (true, &[][..], 3, 2, SearchStopReason::Cancelled),
            (
                false,
                &backend_failure[..],
                4,
                3,
                SearchStopReason::Completed,
            ),
            (
                false,
                &[][..],
                3,
                3,
                SearchStopReason::EvaluationBudgetExhausted,
            ),
        ] {
            let cancel = AtomicBool::new(false);
            let evaluator = Observed {
                failures,
                cancel_after: deny.then_some((2, &cancel)),
                signal_on_call: (!deny).then_some((3, &cancel)),
                ..Observed::default()
            };
            let result = strategy
                .run(&evaluator, &search(&[0.0, 0.0], total, 1), Some(&cancel))
                .unwrap();
            assert!(cancel.load(Ordering::Relaxed));
            assert_eq!(evaluator.backend_calls.get(), expected_calls);
            assert_eq!(result.work, LocalOptWork::joint(expected_calls));
            assert_eq!(result.result.stop_reason, expected_stop, "{strategy:?}");
            let accounting = &result.result.accounting;
            assert_eq!(accounting.cancelled, deny);
            assert_eq!(accounting.total_joint_evaluations, expected_calls);
            assert_eq!(accounting.init_attempts, 2);
            assert_eq!(accounting.proposals_attempted, 1);
            assert_eq!(
                accounting.proposals_rejected_local_failure,
                usize::from(deny || !failures.is_empty())
            );
            assert!(!result.result.candidates.is_empty());
        }
    }
}

#[test]
fn final_local_trial_denial_keeps_work_done_in_that_solve() {
    for strategy in [Strategy::Csa, Strategy::Lga] {
        let cancel = AtomicBool::new(false);
        let evaluator = Observed {
            cancel_after: Some((5, &cancel)),
            ..Observed::default()
        };
        // The two initial solves use two calls each. The last solve starts
        // and the guard denies its line-search trial.
        let result = strategy
            .run(&evaluator, &search(&[6.0, 6.0], 6, 2), Some(&cancel))
            .unwrap();
        assert!(cancel.load(Ordering::Relaxed), "{strategy:?}");
        assert_eq!(evaluator.backend_calls.get(), 5);
        assert_eq!(result.work, LocalOptWork::joint(5));
        assert_eq!(result.result.stop_reason, SearchStopReason::Cancelled);
        let accounting = &result.result.accounting;
        assert!(accounting.cancelled);
        assert_eq!(accounting.total_joint_evaluations, 5);
        assert_eq!(accounting.init_attempts, 2);
        assert_eq!(accounting.proposals_attempted, 1);
        assert_eq!(accounting.proposals_rejected_local_failure, 1);
        assert!(!result.result.candidates.is_empty());
    }
}

fn lga_without_local_search() -> LgaConfig {
    LgaConfig {
        population_size: 2,
        elite_count: 1,
        tournament_size: 1,
        generations: 1,
        local_search_rate: 0.0,
        ..LgaConfig::default()
    }
}

#[test]
fn lga_charges_failed_value_calls_and_skips_denied_calls() {
    for limit in [0, 1] {
        let cancel = AtomicBool::new(false);
        let evaluator = Observed {
            failures: &[Some(EvalError::SingularGeometry(
                "backend evaluation failed",
            ))],
            cancel_after: Some((limit, &cancel)),
            ..Observed::default()
        };
        let result = run_lga_search_counted(
            &evaluator,
            &search(&[0.0, 0.0], 2, 4),
            &lga_without_local_search(),
            Some(&cancel),
        )
        .unwrap();
        assert_eq!(evaluator.backend_calls.get(), limit);
        assert_eq!(
            result.work,
            LocalOptWork {
                energy_only_evaluations: evaluator.backend_calls.get(),
                ..LocalOptWork::default()
            },
        );
        assert_eq!(result.result.stop_reason, SearchStopReason::Cancelled);
        assert_eq!(
            result.result.accounting.total_energy_only_evaluations,
            limit
        );
        assert_eq!(result.result.accounting.proposals_rejected_local_failure, 0);
        assert_eq!(result.result.accounting.init_attempts, 2);
        assert_eq!(result.result.accounting.proposals_attempted, 0);
    }
}

#[test]
fn lga_rejects_failed_value_proposals_without_counting_local_failures() {
    let third_call_failure = [
        None,
        None,
        Some(EvalError::SingularGeometry("backend evaluation failed")),
    ];
    for missing_coords_on_call in [None, Some(3)] {
        let evaluator = Observed {
            failures: if missing_coords_on_call.is_some() {
                &[]
            } else {
                &third_call_failure
            },
            missing_coords_on_call,
            ..Observed::default()
        };
        let result = run_lga_search_counted(
            &evaluator,
            &search(&[0.0, 1.0], 4, 4),
            &lga_without_local_search(),
            None,
        )
        .unwrap();
        assert_eq!(result.result.stop_reason, SearchStopReason::Completed);
        let accounting = &result.result.accounting;
        assert_eq!(accounting.init_attempts, 2);
        assert_eq!(accounting.chains_initialized, 2);
        assert_eq!(accounting.proposals_attempted, 1);
        assert_eq!(accounting.proposals_accepted_mc, 0);
        assert_eq!(accounting.proposals_rejected_mc, 1);
        assert_eq!(accounting.proposals_rejected_local_failure, 0);
        assert_eq!(evaluator.backend_calls.get(), 3);
        assert_eq!(
            result.work,
            LocalOptWork {
                energy_only_evaluations: evaluator.backend_calls.get(),
                ..LocalOptWork::default()
            }
        );
    }
}

#[test]
fn lga_final_value_batch_marks_cancellation_only_if_work_is_denied() {
    for (deny, expected_calls, expected_stop) in [
        (false, 3, SearchStopReason::Completed),
        (true, 2, SearchStopReason::Cancelled),
    ] {
        let cancel = AtomicBool::new(false);
        let evaluator = Observed {
            cancel_after: deny.then_some((2, &cancel)),
            signal_on_call: (!deny).then_some((3, &cancel)),
            ..Observed::default()
        };
        let result = run_lga_search_counted(
            &evaluator,
            &search(&[0.0, 1.0], 4, 4),
            &lga_without_local_search(),
            Some(&cancel),
        )
        .unwrap();
        assert!(cancel.load(Ordering::Relaxed));
        assert_eq!(result.result.stop_reason, expected_stop);
        let accounting = &result.result.accounting;
        assert_eq!(accounting.proposals_attempted, 1);
        assert_eq!(accounting.proposals_accepted_mc, usize::from(!deny));
        assert_eq!(accounting.proposals_rejected_mc, usize::from(deny));
        assert_eq!(accounting.proposals_rejected_local_failure, 0);
        assert_eq!(
            result.work.energy_only_evaluations,
            evaluator.backend_calls.get()
        );
        assert_eq!(evaluator.backend_calls.get(), expected_calls);
    }
}
