#![cfg(test)]
use super::*;
use crate::mc_search::{
    ChainState, CountedLocalOptResult, LocalOptWork, LocalTermination, PoseEnergy,
    SearchAccounting, SearchBoxBounds, SearchStopReason, WalkerState,
};
use fd_core::{Pose, Vec3};

fn config(rounds: usize) -> SearchConfig {
    let bounds = SearchBoxBounds::new(Vec3::ZERO, Vec3::new(500.0, 500.0, 500.0)).unwrap();
    let mut cfg = SearchConfig::new(bounds);
    cfg.num_chains = SLOTS;
    cfg.initial_poses = Some(
        (0..SLOTS)
            .map(|i| Pose {
                translation: Vec3::new(i as f64, 0.0, 0.0),
                ..Pose::identity(1)
            })
            .collect(),
    );
    cfg.max_init_retries_per_chain = 0;
    cfg.proposals_per_chain = rounds;
    cfg.local_opt.max_evaluations = 2;
    cfg
}

fn receipt(pose: &Pose, objective: f64) -> CountedLocalOptResult {
    let outcome = LocalOptOutcome {
        pose: pose.clone(),
        energy: PoseEnergy {
            search_objective: objective,
            ..Default::default()
        },
        atom_coords: vec![pose.translation],
        gradient_norm: 0.0,
        iterations: 0,
        evaluations: 1,
        termination: LocalTermination::GradientConverged,
    };
    CountedLocalOptResult::complete(Ok(outcome), LocalOptWork::joint(1))
}

type Trace = Vec<(usize, usize, Pose, usize)>;

// Model different physical batch widths behind the same ordered counted
// evaluator boundary. Only a logical slot and round determine a receipt.
fn simulate(
    cfg: &SearchConfig,
    controller: Option<&mut ReplicaController>,
    chunk_size: usize,
    mut solve: impl FnMut(usize, usize, &Pose) -> CountedLocalOptResult,
) -> (CountedMcSearchResult, Trace) {
    let mut trace = Vec::new();
    let mut round = 0;
    let layout = McTaskLayout {
        active_torsions: 1,
        heavy_atom_indices: &[0],
    };
    let mut result = run_mc_search_mixed_batch_counted(
        std::slice::from_ref(cfg),
        &[layout],
        None,
        controller,
        None,
        |owners, starts, budgets| {
            let mut outcomes = Vec::new();
            for ((slots, poses), caps) in owners
                .chunks(chunk_size)
                .zip(starts.chunks(chunk_size))
                .zip(budgets.chunks(chunk_size))
            {
                for ((&(_, slot), pose), &cap) in slots.iter().zip(poses).zip(caps) {
                    trace.push((round, slot, pose.clone(), cap));
                    outcomes.push(solve(round, slot, pose));
                }
            }
            round += 1;
            Ok(outcomes)
        },
    )
    .unwrap();
    (result.pop().unwrap(), trace)
}

#[test]
fn algebra_open_interval_and_extreme_arithmetic() {
    assert_eq!(exchange_log_alpha(0.6, 2.4, -10.0, -6.0), Some(-5.0));
    assert_eq!(exchange_log_alpha(0.6, 2.4, -6.0, -10.0), Some(0.0));
    assert_eq!(exchange_log_alpha(1.2, 1.2, f64::MAX, -f64::MAX), Some(0.0));
    for bad in [0.0, -1.0, f64::INFINITY, f64::NAN] {
        assert_eq!(exchange_log_alpha(bad, 2.0, 1.0, 2.0), None);
        assert_eq!(exchange_log_alpha(2.0, bad, 1.0, 2.0), None);
    }
    assert_eq!(exchange_log_alpha(1.0, 2.0, f64::MAX, -f64::MAX), None);
    assert_eq!(exchange_log_alpha(1.0, 2.0, f64::NAN, 0.0), None);
    assert_eq!(exchange_log_alpha(f64::from_bits(1), 2.0, 2.0, 3.0), None);
    for bits in [0, 1, u64::MAX - 1, u64::MAX] {
        assert!(accept(0.0, open_uniform(bits)));
    }
    assert!(accept(-5.0, 0.006));
    assert!(!accept(-5.0, 0.007));
    for u in [-1.0, 0.0, 1.0, f64::INFINITY, f64::NAN] {
        assert!(!accept(0.0, u));
    }
    let mut policy = ReplicaController::new(true);
    assert!(!policy.accept_proposal(&config(1), 0, 1, -f64::MAX));
}

#[test]
fn same_temperature_no_swap_replays_mc_and_swaps_do_not_shift_mutations() {
    let cfg = config(65);
    let landscape = |_: usize, _: usize, pose: &Pose| receipt(pose, pose.translation.norm());
    let mut reference = ReplicaController::new(false);
    reference.temperatures = [cfg.temperature_energy; WIDTH];
    assert_eq!(
        simulate(&cfg, None, SLOTS, landscape),
        simulate(&cfg, Some(&mut reference), 3, landscape)
    );

    // All relaxed poses are identical, so the post-swap mutation inputs
    // compare bit-for-bit even while the walker identities move.
    let flat = |_: usize, _: usize, _: &Pose| receipt(&Pose::identity(1), 0.0);
    let mut swaps = ReplicaController::new(true);
    let mut control = ReplicaController::new(false);
    let a = simulate(&cfg, Some(&mut swaps), 3, flat);
    assert_eq!(a, simulate(&cfg, Some(&mut control), 4, flat));
    assert_eq!(swaps.diagnostics.edge_attempts, [[4; 3]; 4]);
    assert_eq!(
        swaps.diagnostics.edge_attempts,
        swaps.diagnostics.edge_accepts
    );
    assert!(swaps.diagnostics.walker_round_trips.iter().sum::<usize>() >= 4);
    assert_eq!(control.diagnostics, ReplicaDiagnostics::default());

    let mut split = ReplicaController::new(true);
    let mut full = ReplicaController::new(true);
    assert_eq!(
        simulate(&cfg, Some(&mut split), 1, landscape),
        simulate(&cfg, Some(&mut full), SLOTS, landscape)
    );
    assert_eq!(split.diagnostics, full.diagnostics);
}

#[test]
fn swap_moves_whole_walker_within_ladder_and_leaves_quota_attached() {
    let cfg = config(8);
    let mut task = TaskSearchState {
        config: &cfg,
        chains: (0..SLOTS)
            .map(|i| ChainState {
                initialized: true,
                walker: WalkerState {
                    pose: cfg.initial_poses.as_ref().unwrap()[i].clone(),
                    energy: PoseEnergy {
                        intermolecular: i as f64,
                        search_objective: -(i as f64),
                        ..Default::default()
                    },
                    feasible: true,
                    id: i,
                },
                remaining_quota: i + 1,
                unresolved_evaluations: 0,
            })
            .collect(),
        accounting: SearchAccounting::default(),
        archive_pool: Vec::new(),
        best_search_pose: None,
        next_candidate_id: 0,
        budget_exhausted: false,
        cancelled: false,
        work: LocalOptWork::default(),
        indeterminate_evaluations: false,
    };
    let mut policy = ReplicaController::new(true);
    policy.round.fill(RoundStatus::Completed);
    policy.exchange(&mut task, 7);
    assert_eq!(policy.diagnostics, ReplicaDiagnostics::default());
    policy.exchange(&mut task, 8);
    for (slot, chain) in task.chains.iter().enumerate() {
        let original = slot ^ 1;
        assert_eq!(chain.walker.id, original);
        assert_eq!(
            chain.walker.pose,
            cfg.initial_poses.as_ref().unwrap()[original]
        );
        assert_eq!(chain.walker.energy.search_objective, -(original as f64));
        assert_eq!(chain.walker.energy.intermolecular, original as f64);
        assert_eq!(chain.remaining_quota, slot + 1);
    }
    policy.exchange(&mut task, 16);
    assert_eq!(policy.diagnostics.edge_attempts, [[1; 3]; 4]);
    assert_eq!(policy.diagnostics.edge_accepts, [[1; 3]; 4]);
    for (id, chain) in task.chains.iter().enumerate() {
        assert_eq!(chain.walker.id / WIDTH, id / WIDTH);
    }
}

#[test]
fn incomplete_round_and_ineligible_edges_are_skipped_with_counted_costs() {
    let mut cfg = config(8);
    cfg.max_total_evaluations = Some(10 * SLOTS);
    let mut controller = ReplicaController::new(true);
    let (counted, trace) = simulate(&cfg, Some(&mut controller), 3, |round, slot, pose| {
        let mut r = receipt(pose, 0.0);
        if (slot == 0 && round == 7) || (slot == 4 && (1..=2).contains(&round)) {
            r.work.other_evaluations = 1;
        }
        if slot == 8 && round == 8 {
            r.result = Err(SearchError::EvaluatorMismatch("failed local solve"));
        }
        if slot == 12 {
            r.result.as_mut().unwrap().atom_coords[0].x = 1000.0;
        }
        r
    });
    let d = controller.diagnostics;
    assert_eq!(
        (
            d.skipped_exhausted,
            d.skipped_partial_round,
            d.skipped_failed,
            d.skipped_invalid
        ),
        (1, 2, 1, 1)
    );
    assert_eq!(d.edge_attempts.iter().flatten().sum::<usize>(), 3);
    assert_eq!(counted.work.joint_evaluations, trace.len());
    assert_eq!(counted.work.other_evaluations, 3);
    assert!(counted.work.checked_total().unwrap() <= cfg.max_total_evaluations.unwrap());
}

#[test]
fn failed_initialization_and_guard_denial_cannot_swap() {
    for valid in [0, 1] {
        let cfg = config(8);
        let mut controller = ReplicaController::new(true);
        let (counted, _) = simulate(&cfg, Some(&mut controller), SLOTS, |_, slot, pose| {
            let mut r = receipt(pose, 0.0);
            if slot >= valid {
                r.result = Err(SearchError::EvaluatorMismatch("invalid start"));
            }
            r
        });
        assert_eq!(counted.result.accounting.chains_initialized, valid);
        assert_eq!(controller.diagnostics.edge_attempts, [[0; 3]; 4]);
        assert_eq!(controller.diagnostics.skipped_failed, valid * 8);
        assert_eq!(counted.work.joint_evaluations, SLOTS + valid * 8);
    }
    let mut controller = ReplicaController::new(true);
    let (counted, _) = simulate(
        &config(12),
        Some(&mut controller),
        SLOTS,
        |round, slot, pose| {
            let mut r = receipt(pose, 0.0);
            if slot == 2 && round == 8 {
                r.evaluation_denied = true;
                r.work = LocalOptWork::joint(0);
                r.result = Err(SearchError::EvaluatorMismatch("guard denial"));
            }
            r
        },
    );
    assert_eq!(counted.result.stop_reason, SearchStopReason::Cancelled);
    assert_eq!(counted.work.joint_evaluations, 9 * SLOTS - 1);
    assert_eq!(controller.diagnostics.skipped_cancelled, 8);
    assert_eq!(controller.diagnostics.edge_attempts, [[0; 3]; 4]);

    let mut controller = ReplicaController::new(true);
    let (counted, _) = simulate(
        &config(1),
        Some(&mut controller),
        SLOTS,
        |round, slot, pose| {
            assert_eq!(round, 0);
            let mut r = receipt(pose, 0.0);
            if slot == 0 {
                r.evaluation_denied = true;
                r.result.as_mut().unwrap().iterations = 2;
            }
            r
        },
    );
    assert_eq!(counted.result.stop_reason, SearchStopReason::Cancelled);
    assert_eq!(counted.result.accounting.chains_initialized, SLOTS - 1);
    assert_eq!(counted.result.accounting.total_local_iterations, 2);
    assert_eq!(counted.work.joint_evaluations, SLOTS);
}

#[test]
fn cancellation_after_full_dispatch_settles_cost_before_exchange() {
    let cfg = config(8);
    let cancel = AtomicBool::new(false);
    let mut policy = ReplicaController::new(true);
    let mut round = 0;
    let layout = McTaskLayout {
        active_torsions: 1,
        heavy_atom_indices: &[0],
    };
    let counted = run_mc_search_mixed_batch_counted(
        &[cfg],
        &[layout],
        Some(&cancel),
        Some(&mut policy),
        None,
        |_, starts, _| {
            if round == 8 {
                cancel.store(true, std::sync::atomic::Ordering::Relaxed);
            }
            round += 1;
            Ok(starts.iter().map(|p| receipt(p, 0.0)).collect())
        },
    )
    .unwrap();
    assert_eq!(counted[0].result.stop_reason, SearchStopReason::Cancelled);
    assert_eq!(counted[0].work, LocalOptWork::joint(SLOTS * 9));
    assert_eq!(policy.diagnostics.skipped_cancelled, 8);
    assert_eq!(policy.diagnostics.edge_attempts, [[0; 3]; 4]);
}

#[derive(Clone, Copy)]
enum Fault {
    Missing,
    Extra,
    Indeterminate,
    Launch,
    OverBudget,
}

struct FaultyEvaluator {
    fault: Fault,
    fail_round: usize,
    batches: std::cell::Cell<usize>,
}

impl PoseSearchEvaluator for FaultyEvaluator {
    fn active_torsions(&self) -> usize {
        1
    }
    fn heavy_atom_indices(&self) -> &[usize] {
        &[0]
    }
    fn evaluate_pose(
        &self,
        _: &Pose,
    ) -> Result<crate::mc_search::PoseEvaluation, fd_core::EvalError> {
        unreachable!("scripted local batch override")
    }
    fn optimize_batch_counted(
        &self,
        starts: &[Pose],
        _: &crate::mc_search::LocalOptConfig,
        budgets: &[usize],
    ) -> Result<Vec<CountedLocalOptResult>, SearchError> {
        let round = self.batches.get();
        self.batches.set(round + 1);
        assert_eq!(budgets.len(), starts.len());
        let mut outcomes: Vec<_> = starts.iter().map(|p| receipt(p, 0.0)).collect();
        if round == self.fail_round {
            let error = SearchError::EvaluatorMismatch("interrupted dispatch");
            match self.fault {
                Fault::Missing => {
                    outcomes.pop();
                }
                Fault::Extra => outcomes.push(receipt(&starts[0], 0.0)),
                Fault::Indeterminate => {
                    outcomes[0] = CountedLocalOptResult::indeterminate(
                        error,
                        LocalOptWork {
                            other_evaluations: 1,
                            ..Default::default()
                        },
                    )
                }
                Fault::Launch => return Err(error),
                Fault::OverBudget => outcomes[0].work = LocalOptWork::joint(budgets[0] + 1),
            }
        }
        Ok(outcomes)
    }
}

#[test]
fn malformed_epoch_receipts_and_indeterminate_launches_keep_actual_work() {
    let mut cfg = config(10);
    cfg.max_total_evaluations = Some(SLOTS * 12);
    for (fault, known, unknown, indeterminate, other) in [
        (Fault::Missing, 9 * SLOTS - 1, 2, true, 0),
        (Fault::Extra, 9 * SLOTS, 0, true, 0),
        (Fault::Indeterminate, 9 * SLOTS - 1, 1, true, 1),
        (Fault::Launch, 8 * SLOTS, 2 * SLOTS, true, 0),
        (Fault::OverBudget, 9 * SLOTS + 2, 0, false, 0),
    ] {
        let eval = FaultyEvaluator {
            fault,
            fail_round: 8,
            batches: 0.into(),
        };
        let failure = run_replica_bh_v1(&eval, &cfg, true, None).unwrap_err();
        assert_eq!(*failure.diagnostics, ReplicaDiagnostics::default());
        assert_eq!(eval.batches.get(), 9);
        assert_eq!(
            failure.failure.task_work,
            [LocalOptWork {
                joint_evaluations: known,
                other_evaluations: other,
                ..Default::default()
            }]
        );
        assert_eq!(failure.failure.task_unresolved_evaluations, [unknown]);
        assert_eq!(
            failure.failure.task_indeterminate_evaluations,
            [indeterminate]
        );
    }
}

#[test]
fn invalid_layout_and_cohort_fail_without_dispatch() {
    let eval = FaultyEvaluator {
        fault: Fault::Launch,
        fail_round: 8,
        batches: 0.into(),
    };
    let mut cfg = config(8);
    cfg.num_chains = 12;
    let failure = run_replica_bh_v1(&eval, &cfg, false, None).unwrap_err();
    assert_eq!(failure.failure.task_work, [LocalOptWork::default()]);
    assert_eq!(*failure.diagnostics, ReplicaDiagnostics::default());
    cfg.num_chains = SLOTS;
    cfg.initial_poses.as_mut().unwrap()[0].torsions[0] = f64::NAN;
    assert!(run_replica_bh_v1(&eval, &cfg, true, None).is_err());
    assert_eq!(eval.batches.get(), 0);
}

#[test]
fn invalid_returned_pose_cannot_initialize_or_move_a_walker() {
    let cfg = config(8);
    let mut policy = ReplicaController::new(true);
    let (counted, _) = simulate(&cfg, Some(&mut policy), SLOTS, |round, slot, pose| {
        let mut r = receipt(pose, 0.0);
        if (round == 0 && slot == 0) || (round == 8 && slot == 2) {
            let outcome = r.result.as_mut().unwrap();
            outcome.pose.torsions.clear();
            outcome.iterations = 3;
        }
        r
    });
    assert_eq!(counted.result.accounting.chains_initialized, SLOTS - 1);
    assert_eq!(counted.result.accounting.total_local_iterations, 6);
    assert_eq!(policy.diagnostics.skipped_failed, 2);
    assert_eq!(policy.diagnostics.edge_attempts[0], [0; 3]);
}

#[test]
fn fatal_launch_preserves_prior_exchanges_and_completed_walker_trips() {
    let eval = FaultyEvaluator {
        fault: Fault::Launch,
        fail_round: 57,
        batches: 0.into(),
    };
    let failure = run_replica_bh_v1(&eval, &config(64), true, None).unwrap_err();
    assert_eq!(failure.failure.task_work, [LocalOptWork::joint(57 * SLOTS)]);
    assert_eq!(failure.failure.task_unresolved_evaluations, [2 * SLOTS]);
    assert_eq!(failure.failure.task_indeterminate_evaluations, [true]);
    assert_eq!(failure.diagnostics.edge_attempts, [[4, 3, 4]; 4]);
    assert_eq!(
        failure.diagnostics.edge_accepts,
        failure.diagnostics.edge_attempts
    );
    for walker in (0..SLOTS).step_by(WIDTH) {
        assert_eq!(failure.diagnostics.walker_round_trips[walker], 1);
    }
}
