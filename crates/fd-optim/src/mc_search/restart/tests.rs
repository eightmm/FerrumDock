#![cfg(test)]
use super::*;
use crate::mc_search::{
    propose_move, run_mc_search_batch_counted, CountedLocalOptResult, LocalOptConfig,
    LocalOptOutcome, LocalTermination, PoseEnergy, PoseEvaluation, SearchBoxBounds,
};
use fd_core::{EvalError, Vec3};
use std::cell::{Cell, RefCell};

#[derive(Default)]
struct Recorder {
    starts: RefCell<Vec<Vec<Pose>>>,
    fail_batch: Option<usize>,
}

impl PoseSearchEvaluator for Recorder {
    fn active_torsions(&self) -> usize {
        0
    }
    fn heavy_atom_indices(&self) -> &[usize] {
        &[0]
    }
    fn evaluate_pose(&self, _: &Pose) -> Result<PoseEvaluation, EvalError> {
        unreachable!("test uses the counted batch path")
    }
    fn optimize_batch_counted(
        &self,
        starts: &[Pose],
        _: &LocalOptConfig,
        budgets: &[usize],
    ) -> Result<Vec<CountedLocalOptResult>, SearchError> {
        let round = self.starts.borrow().len();
        self.starts.borrow_mut().push(starts.to_vec());
        if self.fail_batch == Some(round) {
            return Err(SearchError::EvaluatorMismatch("missing dispatch receipts"));
        }
        assert_eq!(starts.len(), budgets.len());
        assert!(budgets.iter().all(|&cap| cap > 0));
        Ok(starts
            .iter()
            .map(|p| {
                CountedLocalOptResult::complete(
                    Ok(LocalOptOutcome {
                        pose: p.clone(),
                        energy: PoseEnergy {
                            search_objective: p.translation.x,
                            ..Default::default()
                        },
                        atom_coords: vec![p.translation],
                        gradient_norm: 0.0,
                        iterations: 0,
                        evaluations: 1,
                        termination: LocalTermination::GradientConverged,
                    }),
                    LocalOptWork::joint(1),
                )
            })
            .collect())
    }
}

fn config(rounds: usize) -> SearchConfig {
    let mut cfg = SearchConfig::new(
        SearchBoxBounds::new(Vec3::ZERO, Vec3::new(100.0, 100.0, 100.0)).unwrap(),
    );
    cfg.num_chains = SLOTS;
    cfg.proposals_per_chain = rounds;
    cfg.max_total_evaluations = Some((rounds + 1) * SLOTS);
    cfg.max_init_retries_per_chain = 0;
    cfg.initial_poses = Some(
        (0..SLOTS)
            .map(|slot| {
                let mut pose = Pose::identity(0);
                pose.translation.x = if slot == 1 { 0.25 } else { slot as f64 * 2.0 };
                pose
            })
            .collect(),
    );
    cfg
}

#[test]
fn continuation_replays_uncut_mc_and_one_checkpoint_is_observed() {
    let cfg = config(8);
    let reference = Recorder::default();
    let ordinary = run_mc_search_batch_counted(&reference, std::slice::from_ref(&cfg), None)
        .unwrap()
        .pop()
        .unwrap();
    let candidate = Recorder::default();
    let calls = Cell::new(0);
    let (row, diagnostic) = run_checkpoint_mc(
        &candidate,
        &cfg,
        CheckpointPolicy::Continue,
        &|work| {
            calls.set(calls.get() + 1);
            work.joint_evaluations >= 4 * SLOTS
        },
        &|_| true,
        None,
    );
    assert_eq!(row.unwrap(), ordinary);
    assert_eq!(candidate.starts, reference.starts);
    assert_eq!(calls.get(), 4);
    assert_eq!(diagnostic.checkpoint_before_proposal, Some(4));
    assert_eq!(diagnostic.work_at_checkpoint, Some(LocalOptWork::joint(64)));
    assert_eq!(
        (diagnostic.bank_installed, diagnostic.fresh_attempts),
        (0, 0)
    );
}

#[test]
fn bank_parent_geometry_and_cost_are_isolated_from_the_common_fresh_control() {
    let cfg = config(3);
    let starts = cfg.initial_poses.as_ref().unwrap();
    let exercise = |policy| {
        let eval = Recorder::default();
        let (row, d) = run_checkpoint_mc(&eval, &cfg, policy, &|_| true, &|_| true, None);
        assert_eq!(row.unwrap().work, LocalOptWork::joint(64));
        assert_eq!(d.eligible_candidates, 16);
        assert_eq!(d.fresh_attempts, d.fresh_installed);
        assert_eq!(d.skipped_slots, 0);
        (eval.starts.into_inner(), d)
    };
    let (plain, _) = exercise(CheckpointPolicy::Continue);
    let (random, r) = exercise(CheckpointPolicy::Fresh);
    let (elite, e) = exercise(CheckpointPolicy::Energy);
    let (diverse, d) = exercise(CheckpointPolicy::Csa);
    assert_eq!(&e.parent_ids, &[1, 2]);
    assert_eq!(&d.parent_ids, &[1, 3]);
    assert_eq!(
        (r.fresh_installed, e.fresh_installed, d.fresh_installed),
        (4, 2, 2)
    );
    for round in 0..4 {
        assert_eq!(&plain[round][..12], &random[round][..12]);
        assert_eq!(&random[round][..12], &elite[round][..12]);
        assert_eq!(&elite[round][..12], &diverse[round][..12]);
        assert_eq!(&random[round][14..], &elite[round][14..]);
        assert_eq!(&elite[round][14..], &diverse[round][14..]);
    }
    assert_eq!(
        elite[1][12],
        propose_move(&cfg, &starts[0], 12, 1, 0, None).unwrap()
    );
    assert_eq!(
        elite[1][13],
        propose_move(&cfg, &starts[1], 13, 1, 0, None).unwrap()
    );
    assert_eq!(
        diverse[1][13],
        propose_move(&cfg, &starts[2], 13, 1, 0, None).unwrap()
    );
    // If the copied pose retained the slot's old (higher) energy, an uphill
    // move could be accepted erroneously. Compare follow-on trial to an
    // independent MC run whose two slots genuinely began at these parents.
    let mut equivalent = cfg.clone();
    let cohort = equivalent.initial_poses.as_mut().unwrap();
    cohort[12] = starts[0].clone();
    cohort[13] = starts[2].clone();
    let rerun = Recorder::default();
    run_mc_search_batch_counted(&rerun, &[equivalent], None).unwrap();
    for (a, b) in diverse.iter().zip(rerun.starts.borrow().iter()).skip(1) {
        assert_eq!(&a[12..14], &b[12..14]);
    }
}

#[test]
fn unusable_parents_and_rejected_fresh_draws_leave_original_walkers_intact() {
    let cfg = config(2);
    let eval = Recorder::default();
    let (row, d) = run_checkpoint_mc(
        &eval,
        &cfg,
        CheckpointPolicy::Csa,
        &|_| true,
        &|_| false,
        None,
    );
    assert_eq!(row.unwrap().work, LocalOptWork::joint(48));
    assert_eq!(
        (d.eligible_candidates, d.bank_installed, d.skipped_slots),
        (0, 0, 2)
    );
    assert_eq!((d.fresh_attempts, d.fresh_installed), (2, 0));
    for slot in 14..16 {
        assert_eq!(
            eval.starts.borrow()[2][slot],
            propose_move(
                &cfg,
                &cfg.initial_poses.as_ref().unwrap()[slot],
                slot,
                2,
                0,
                None
            )
            .unwrap()
        );
    }
}

#[test]
fn cancellation_wrong_width_and_failed_batches_preserve_work_and_diagnostics() {
    let cfg = config(2);
    let cancelled = AtomicBool::new(true);
    let eval = Recorder::default();
    let (row, d) = run_checkpoint_mc(
        &eval,
        &cfg,
        CheckpointPolicy::Fresh,
        &|_| true,
        &|_| true,
        Some(&cancelled),
    );
    assert!(row.unwrap().result.accounting.cancelled);
    assert_eq!(d, CheckpointDiagnostics::default());
    assert!(eval.starts.borrow().is_empty());
    let failed = Recorder {
        fail_batch: Some(1),
        ..Default::default()
    };
    let (row, d) = run_checkpoint_mc(
        &failed,
        &cfg,
        CheckpointPolicy::Csa,
        &|_| true,
        &|_| true,
        None,
    );
    let failure = row.unwrap_err();
    assert_eq!(failure.task_work, vec![LocalOptWork::joint(16)]);
    assert_eq!(failure.task_unresolved_evaluations, vec![32]);
    assert_eq!(failure.task_indeterminate_evaluations, vec![true]);
    assert_eq!(d.work_at_checkpoint, Some(LocalOptWork::joint(16)));
    let mut wrong_width = cfg;
    wrong_width.num_chains -= 1;
    let (row, _) = run_checkpoint_mc(
        &eval,
        &wrong_width,
        CheckpointPolicy::Fresh,
        &|_| true,
        &|_| true,
        None,
    );
    assert_eq!(row.unwrap_err().task_work, vec![LocalOptWork::default()]);
    assert!(eval.starts.borrow().is_empty());
}

#[test]
fn rejected_hard_minimum_can_seed_the_bank_without_becoming_the_walker() {
    let mut cfg = config(3);
    cfg.temperature_energy = 0.0;
    let initial = cfg.initial_poses.as_ref().unwrap();
    let uphill = (0..12)
        .find(|&slot| {
            propose_move(&cfg, &initial[slot], slot, 1, 0, None)
                .unwrap()
                .translation
                .x
                > initial[slot].translation.x
        })
        .expect("seed has an uphill translation");
    let eval = Recorder::default();
    let (row, d) = run_checkpoint_mc(
        &eval,
        &cfg,
        CheckpointPolicy::Csa,
        &|w| w.joint_evaluations >= 32,
        &|c| c.chain_id == uphill && c.proposal_index == 1,
        None,
    );
    assert!(row.unwrap().result.accounting.proposals_rejected_mc > 0);
    assert_eq!(d.eligible_candidates, 1);
    assert_eq!(d.parent_ids, vec![17 + uphill as u64]);
    let trace = eval.starts.borrow();
    assert_eq!(
        trace[2][uphill],
        propose_move(&cfg, &initial[uphill], uphill, 2, 0, None).unwrap()
    );
    assert_eq!(
        trace[2][12],
        propose_move(&cfg, &trace[1][uphill], 12, 2, 0, None).unwrap()
    );
}

#[test]
fn initialization_that_spends_the_cap_does_not_open_a_restart_round() {
    let mut cfg = config(3);
    cfg.max_total_evaluations = Some(16);
    let eval = Recorder::default();
    let (row, d) = run_checkpoint_mc(
        &eval,
        &cfg,
        CheckpointPolicy::Csa,
        &|_| true,
        &|_| true,
        None,
    );
    assert_eq!(row.unwrap().work, LocalOptWork::joint(16));
    assert_eq!(eval.starts.borrow().len(), 1);
    assert_eq!(d.checkpoint_before_proposal, None);
    assert_eq!(d.work_at_checkpoint, None);
    assert_eq!(d.fresh_attempts, 0);
    assert_eq!(d.eligible_candidates, 16);
}

#[test]
fn multi_epoch_config_validation_rejects_out_of_bounds_parameters() {
    let valid = MultiEpochConfig::default();
    assert!(valid.validate().is_ok());

    for bad in [
        MultiEpochConfig {
            num_epochs: 0,
            ..valid.clone()
        },
        MultiEpochConfig {
            num_epochs: 9,
            ..valid.clone()
        },
        MultiEpochConfig {
            bank_capacity: 0,
            ..valid.clone()
        },
        MultiEpochConfig {
            bank_rmsd_cutoff_angstrom: 0.0,
            ..valid.clone()
        },
        MultiEpochConfig {
            bank_rmsd_cutoff_angstrom: f64::NAN,
            ..valid.clone()
        },
        MultiEpochConfig {
            bank_restart_slots: usize::MAX,
            fresh_restart_slots: 1,
            ..valid.clone()
        },
        MultiEpochConfig {
            bank_restart_slots: 12,
            fresh_restart_slots: 5,
            ..valid
        },
    ] {
        assert!(bad.validate().is_err());
    }

    let mut bad_cfg = config(3);
    bad_cfg.num_chains = 15;
    let eval = Recorder::default();
    let (res, _) = run_multi_epoch_mc(
        &eval,
        &bad_cfg,
        &MultiEpochConfig::default(),
        &|_| true,
        None,
    );
    assert!(res.is_err());
}

#[test]
fn multi_epoch_rejects_missing_or_zero_evaluation_cap_before_dispatch() {
    let multi_cfg = MultiEpochConfig::default();
    for cap in [None, Some(0)] {
        let mut cfg = config(3);
        cfg.max_total_evaluations = cap;
        let eval = Recorder::default();
        let (run, diagnostics) = run_multi_epoch_mc(&eval, &cfg, &multi_cfg, &|_| true, None);
        assert_eq!(
            run.unwrap_err(),
            CountedBatchSearchError::before_dispatch(
                SearchError::InvalidConfig(
                    "multi-epoch MC requires a positive joint-evaluation cap"
                ),
                1,
            ),
        );
        assert!(eval.starts.borrow().is_empty());
        assert_eq!(
            diagnostics,
            MultiEpochDiagnostics {
                config_num_epochs: multi_cfg.num_epochs,
                ..Default::default()
            },
        );
    }
}

#[test]
fn single_epoch_without_evaluation_cap_replays_uncut_mc() {
    let mut cfg = config(3);
    cfg.max_total_evaluations = None;
    let multi_cfg = MultiEpochConfig {
        num_epochs: 1,
        ..Default::default()
    };
    let reference = Recorder::default();
    let ordinary = run_mc_search_batch_counted(&reference, std::slice::from_ref(&cfg), None)
        .unwrap()
        .pop()
        .unwrap();
    let eval = Recorder::default();
    let (run, diagnostics) = run_multi_epoch_mc(&eval, &cfg, &multi_cfg, &|_| true, None);
    assert_eq!(run.unwrap(), ordinary);
    assert_eq!(eval.starts, reference.starts);
    assert_eq!(diagnostics.config_num_epochs, 1);
    assert!(diagnostics.triggered_epochs.is_empty());
}

#[test]
fn multi_epoch_e3_and_e4_trigger_exact_boundaries_rotate_parents_and_account_work() {
    let cfg = config(11); // cap = 12 * 16 = 192
    let e3_cfg = MultiEpochConfig {
        num_epochs: 3, // boundaries: 64 (after init+3 rounds), 128 (after init+7 rounds)
        ..Default::default()
    };
    let eval_e3 = Recorder::default();
    let (res_e3, diag_e3) = run_multi_epoch_mc(&eval_e3, &cfg, &e3_cfg, &|_| true, None);
    let counted_e3 = res_e3.unwrap();
    assert_eq!(counted_e3.result.accounting.total_joint_evaluations, 192);
    assert_eq!(counted_e3.work.joint_evaluations, 192);
    assert_eq!(diag_e3.config_num_epochs, 3);
    assert_eq!(diag_e3.triggered_epochs.len(), 2);
    assert_eq!(diag_e3.triggered_epochs[0].epoch_index, 1);
    assert_eq!(
        diag_e3.triggered_epochs[0]
            .work_at_checkpoint
            .joint_evaluations,
        64
    );
    assert_eq!(diag_e3.triggered_epochs[0].bank_installed, 2);
    assert_eq!(diag_e3.triggered_epochs[0].fresh_attempts, 2);
    assert_eq!(diag_e3.triggered_epochs[0].fresh_installed, 2);
    assert_eq!(diag_e3.triggered_epochs[1].epoch_index, 2);
    assert_eq!(
        diag_e3.triggered_epochs[1]
            .work_at_checkpoint
            .joint_evaluations,
        128
    );
    assert_eq!(diag_e3.triggered_epochs[1].bank_installed, 2);
    assert_eq!(diag_e3.triggered_epochs[1].fresh_attempts, 2);
    assert_eq!(diag_e3.total_bank_installed, 4);
    assert_eq!(diag_e3.total_fresh_attempts, 4);
    assert_eq!(diag_e3.total_fresh_installed, 4);
    assert!(diag_e3.final_bank_size >= diag_e3.triggered_epochs[1].bank_size);

    // Deterministic replay produces identical epoch events and output energy.
    let eval_replay = Recorder::default();
    let (res_replay, diag_replay) =
        run_multi_epoch_mc(&eval_replay, &cfg, &e3_cfg, &|_| true, None);
    assert_eq!(diag_e3, diag_replay);
    assert_eq!(
        counted_e3.result.best_search_pose.as_ref().unwrap().pose,
        res_replay
            .unwrap()
            .result
            .best_search_pose
            .as_ref()
            .unwrap()
            .pose
    );

    // e4 (3 boundaries: 48, 96, 144) triggers 3 epochs and rotates away from already-used parents when novel ones exist.
    let e4_cfg = MultiEpochConfig {
        num_epochs: 4,
        ..Default::default()
    };
    let eval_e4 = Recorder::default();
    let (res_e4, diag_e4) = run_multi_epoch_mc(&eval_e4, &cfg, &e4_cfg, &|_| true, None);
    assert_eq!(res_e4.unwrap().work.joint_evaluations, 192);
    assert_eq!(diag_e4.triggered_epochs.len(), 3);
    assert_eq!(diag_e4.total_fresh_attempts, 6);
    assert_ne!(
        diag_e4.triggered_epochs[0].parent_ids,
        diag_e4.triggered_epochs[1].parent_ids
    );
}

#[test]
fn annealed_csa_recovers_earlier_offers_at_each_tighter_cutoff() {
    let mut cfg = config(11);
    let poses = cfg.initial_poses.as_mut().unwrap();
    for (pose, x) in poses.iter_mut().zip([0.0, 2.0, 4.5, 7.25]) {
        pose.translation.x = x;
    }
    let multi_cfg = MultiEpochConfig {
        num_epochs: 4,
        ..Default::default()
    };
    let eligible = |c: &CandidatePose| c.candidate_id <= 4;
    let run = || {
        run_multi_epoch_mc_with_diversity_annealing(
            &Recorder::default(),
            &cfg,
            &multi_cfg,
            &eligible,
            None,
        )
    };
    let (result, diag) = run();
    assert_eq!(result.as_ref().unwrap().work, LocalOptWork::joint(192));
    assert_eq!(diag.total_eligible_candidates, 4);
    assert_eq!(diag.total_fresh_attempts, 6);
    assert_eq!(diag.final_bank_size, 4);
    let events = &diag.triggered_epochs;
    assert_eq!(events.len(), 3);
    // At 3.0, 2.5 and 2.0 the strict RMSD comparison admits successively
    // more of the same four initial poses. Prior parents rotate to the back.
    assert_eq!(
        (events[0].bank_size, &events[0].parent_ids[..]),
        (2, &[1, 3][..])
    );
    assert_eq!(
        (events[1].bank_size, &events[1].parent_ids[..]),
        (3, &[4, 1][..])
    );
    assert_eq!(
        (events[2].bank_size, &events[2].parent_ids[..]),
        (4, &[2, 3][..])
    );
    assert_eq!(run(), (result, diag));

    let (_, fixed) = run_multi_epoch_mc(&Recorder::default(), &cfg, &multi_cfg, &eligible, None);
    assert_eq!(fixed.triggered_epochs[0].parent_ids, [1, 2]);
    assert!(fixed
        .triggered_epochs
        .iter()
        .all(|event| event.bank_size == 4));
}

#[test]
fn annealing_uses_latest_crossed_boundary_when_batches_skip_checkpoints() {
    let mut cfg = config(2);
    let poses = cfg.initial_poses.as_mut().unwrap();
    for (pose, x) in poses.iter_mut().zip([0.0, 2.9, 5.4]) {
        pose.translation.x = x;
    }
    let multi_cfg = MultiEpochConfig {
        num_epochs: 8,
        ..Default::default()
    };
    let (result, diag) = run_multi_epoch_mc_with_diversity_annealing(
        &Recorder::default(),
        &cfg,
        &multi_cfg,
        &|c| c.candidate_id <= 3 || c.candidate_id == 24,
        None,
    );
    assert_eq!(result.unwrap().work, LocalOptWork::joint(48));
    let events = &diag.triggered_epochs;
    assert_eq!(events.len(), 2);
    assert_eq!((events[0].epoch_index, events[0].bank_size), (2, 2));
    // The fifth boundary admits both the earlier 2.5 Å neighbor and
    // candidate 24 from the proposal batch after the second boundary.
    assert_eq!((events[1].epoch_index, events[1].bank_size), (5, 4));
    assert_eq!(events[1].parent_ids, [3, 24]);
}

#[test]
fn annealing_replays_fixed_control_for_at_most_one_checkpoint_and_non_csa() {
    let cfg = config(5);
    for (num_epochs, policy) in [
        (1, CheckpointPolicy::Csa),
        (2, CheckpointPolicy::Csa),
        (3, CheckpointPolicy::Continue),
        (3, CheckpointPolicy::Fresh),
        (3, CheckpointPolicy::Energy),
    ] {
        let multi_cfg = MultiEpochConfig {
            num_epochs,
            policy,
            ..Default::default()
        };
        let fixed = Recorder::default();
        let annealed = Recorder::default();
        assert_eq!(
            run_multi_epoch_mc_with_diversity_annealing(
                &annealed,
                &cfg,
                &multi_cfg,
                &|_| true,
                None
            ),
            run_multi_epoch_mc(&fixed, &cfg, &multi_cfg, &|_| true, None)
        );
        assert_eq!(annealed.starts, fixed.starts);
    }
}

#[test]
fn multi_epoch_empty_bank_preserves_walkers_and_counts_underfill() {
    let cfg = config(5); // cap = 96, boundary at 48
    let e2_cfg = MultiEpochConfig {
        num_epochs: 2,
        ..Default::default()
    };
    let eval = Recorder::default();
    let (res, diag) = run_multi_epoch_mc(&eval, &cfg, &e2_cfg, &|_| false, None);
    assert_eq!(res.unwrap().work.joint_evaluations, 96);
    assert_eq!(diag.triggered_epochs.len(), 1);
    assert_eq!(diag.triggered_epochs[0].bank_size, 0);
    assert_eq!(diag.triggered_epochs[0].bank_installed, 0);
    assert_eq!(diag.triggered_epochs[0].skipped_slots, 2);
    assert_eq!(diag.triggered_epochs[0].fresh_attempts, 2);
    assert_eq!(diag.triggered_epochs[0].fresh_installed, 0);
    assert_eq!(diag.total_skipped_slots, 2);
    assert_eq!(diag.final_bank_size, 0);
}
