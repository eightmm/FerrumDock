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
        propose_move(&cfg, &starts[0], 12, 1, 0).unwrap()
    );
    assert_eq!(
        elite[1][13],
        propose_move(&cfg, &starts[1], 13, 1, 0).unwrap()
    );
    assert_eq!(
        diverse[1][13],
        propose_move(&cfg, &starts[2], 13, 1, 0).unwrap()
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
            propose_move(&cfg, &cfg.initial_poses.as_ref().unwrap()[slot], slot, 2, 0).unwrap()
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
            propose_move(&cfg, &initial[slot], slot, 1, 0)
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
        propose_move(&cfg, &initial[uphill], uphill, 2, 0).unwrap()
    );
    assert_eq!(
        trace[2][12],
        propose_move(&cfg, &trace[1][uphill], 12, 2, 0).unwrap()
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
