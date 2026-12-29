use super::*;
use crate::mc_search::{
    LocalOptConfig, LocalOptOutcome, LocalTermination, MutationProbabilities, PoseEvaluation,
    SearchBoxBounds,
};
use fd_core::{EvalError, Vec3};

#[derive(Default)]
struct Well {
    soft: bool,
    batches: std::cell::RefCell<Vec<Vec<usize>>>,
    interrupt_lane: Option<usize>,
    mixed_costs: bool,
}

impl Well {
    fn solve(&self, start: &Pose) -> CountedLocalOptResult {
        // Collapse rotations so device and CPU get the same local minimizer
        // without depending on the proposal RNG implementation.
        let mut pose = Pose::identity(0);
        pose.translation = start.translation;
        let x = pose.translation.x;
        let objective = if self.soft { -10000.0 - x } else { x };
        let value = LocalOptOutcome {
            atom_coords: vec![pose.translation],
            pose,
            energy: PoseEnergy {
                search_objective: objective,
                intermolecular: objective,
                ..PoseEnergy::default()
            },
            termination: LocalTermination::GradientConverged,
            evaluations: 1,
            iterations: 0,
            gradient_norm: x.abs() + 0.5,
        };
        CountedLocalOptResult::complete(Ok(value), LocalOptWork::joint(1))
    }
}

impl PoseSearchEvaluator for Well {
    fn active_torsions(&self) -> usize {
        0
    }
    fn heavy_atom_indices(&self) -> &[usize] {
        &[0]
    }
    fn evaluate_pose(&self, _: &Pose) -> Result<PoseEvaluation, EvalError> {
        unreachable!("only the counted path is allowed")
    }
    fn optimize_batch_counted(
        &self,
        starts: &[Pose],
        _: &LocalOptConfig,
        limits: &[usize],
    ) -> Result<Vec<CountedLocalOptResult>, SearchError> {
        assert_eq!(limits.len(), starts.len());
        assert!(limits.iter().all(|n| *n > 0));
        self.batches.borrow_mut().push(limits.to_vec());
        let mut results: Vec<_> = starts.iter().map(|s| self.solve(s)).collect();
        if self.mixed_costs {
            for ((start, r), &limit) in starts.iter().zip(&mut results).zip(limits) {
                let calls = limit.min(if start.translation.x < 0.0 { 4 } else { 2 });
                r.work = LocalOptWork::joint(calls);
                let solve = r.result.as_mut().unwrap();
                solve.evaluations = calls;
                if start.translation.x == 1.5 {
                    solve.termination = LocalTermination::LineSearchFailed;
                }
            }
        }
        if let Some(i) = self.interrupt_lane {
            results[i] = CountedLocalOptResult::indeterminate(BAD, LocalOptWork::joint(1));
        }
        Ok(results)
    }
}

fn config(cap: usize) -> SearchConfig {
    let mut cfg =
        SearchConfig::new(SearchBoxBounds::new(Vec3::ZERO, Vec3::new(20.0, 20.0, 20.0)).unwrap());
    cfg.num_chains = SLOTS;
    cfg.max_init_retries_per_chain = 0;
    cfg.max_total_evaluations = Some(cap);
    cfg.proposals_per_chain = cap.div_ceil(SLOTS);
    cfg.local_opt.max_evaluations = 1;
    cfg.mutation_probs = MutationProbabilities {
        translation: 0.0,
        rotation: 1.0,
        torsion: 0.0,
    };
    cfg.initial_poses = Some(
        (0..SLOTS)
            .map(|s| {
                let mut p = Pose::identity(0);
                p.translation.x = (s % WIDTH) as f64 * 3.0 - 4.5;
                p
            })
            .collect(),
    );
    cfg
}

#[derive(Default)]
struct Replay {
    serial: bool,
    remain: [usize; SLOTS],
    starts: Vec<Pose>,
    index: [usize; SLOTS],
    init: bool,
    intervals: Vec<usize>,
    restarts: Vec<HardRestart>,
    corrupt: Option<fn(&mut Vec<ResidentSolve>)>,
    fail_at: Option<usize>,
    exchanges: Vec<(usize, [f64; SLOTS])>,
    exchange_skew: usize,
    exchange_fail: bool,
    cancel_on_exchange: Option<std::sync::Arc<AtomicBool>>,
}

impl ResidentExplorer for Replay {
    fn supports_exchange(&self) -> bool {
        true
    }
    fn batch_promotions(&self) -> bool {
        !self.serial
    }

    fn begin_epoch(
        &mut self,
        search: &SearchConfig,
        quotas: [usize; SLOTS],
        restarts: Option<&[HardRestart]>,
    ) -> Result<(), SearchError> {
        assert_eq!(self.remain, [0; SLOTS]);
        self.remain = quotas;
        self.init = restarts.is_none();
        if let Some(restarts) = restarts {
            self.restarts = restarts.to_vec();
            for r in restarts {
                self.index[r.slot] = r.proposal_index;
                if let Some(m) = &r.replacement {
                    assert_eq!(m.pose.translation.x, m.energy.search_objective);
                    assert_eq!(m.pose.translation.x.abs() + 0.5, m.gradient_norm);
                    assert!(m.candidate_id > 0);
                    assert_eq!(m.max_box_violation_angstrom, 0.);
                    self.starts[r.slot] = m.pose.clone();
                }
            }
        } else {
            self.starts = search.initial_poses.clone().unwrap();
        }
        Ok(())
    }
    fn exchange(
        &mut self,
        round: usize,
        draws: [f64; SLOTS],
    ) -> Result<ResidentExchange, SearchError> {
        self.exchanges.push((round, draws));
        if self.exchange_fail {
            return Err(BAD);
        }
        if let Some(c) = &self.cancel_on_exchange {
            c.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        let mut pairs = 0;
        for ladder in 0..SLOTS / WIDTH {
            for edge in (round % 2..WIDTH - 1).step_by(2) {
                let l = ladder * WIDTH + edge;
                if self.remain[l] > 1 && self.remain[l + 1] > 1 {
                    self.remain[l] -= 1;
                    self.remain[l + 1] -= 1;
                    pairs += 1;
                }
            }
        }
        Ok(ResidentExchange {
            attempted_pairs: pairs + self.exchange_skew,
            accepted_pairs: pairs / 2,
            invalid_destinations: 1,
        })
    }
    fn advance(&mut self, steps: usize) -> Result<Vec<ResidentSolve>, SearchError> {
        if self.fail_at == Some(self.intervals.len()) {
            return Err(BAD);
        }
        self.intervals.push(steps);
        let mut rows = Vec::new();
        for i in 0..steps + usize::from(self.init) {
            let init = self.init && i == 0;
            for slot in 0..SLOTS {
                if self.remain[slot] == 0 {
                    continue;
                }
                self.remain[slot] -= 1;
                self.index[slot] += usize::from(!init);
                rows.push(ResidentSolve {
                    slot,
                    lambda_index: slot % WIDTH,
                    initialization: init.then_some(0),
                    proposal_index: self.index[slot],
                    accepted: true,
                    receipt: Well {
                        soft: slot % WIDTH != 0,
                        ..Well::default()
                    }
                    .solve(&self.starts[slot]),
                });
            }
        }
        self.init = false;
        if let Some(f) = self.corrupt {
            f(&mut rows)
        }
        Ok(rows)
    }
}

#[test]
fn resident_matches_both_cpu_epochs_with_hard_promotion_and_unchanged_soft_walkers() {
    let hard = Well::default();
    let soft = Well {
        soft: true,
        ..Well::default()
    };
    let s = config(2271);
    let mut r = Replay::default();
    let reference = std::cell::RefCell::new(Vec::new());
    let observed = std::cell::RefCell::new(Vec::new());
    let cpu = super::super::run_steric_cooperative_with_lineage(
        [&hard, &soft, &soft, &soft],
        &hard,
        &s,
        &|_| true,
        &|candidate, trace| {
            reference
                .borrow_mut()
                .push((candidate.candidate_id, *trace))
        },
        None,
    )
    .unwrap();
    let got = run_steric_cooperative_resident(
        &mut r,
        &hard,
        &s,
        &|_| true,
        Some(&|c, trace| {
            assert_eq!(c.pose.translation.x, c.energy.search_objective);
            observed.borrow_mut().push((c.candidate_id, *trace));
        }),
        None,
    )
    .unwrap();
    assert_eq!(got, cpu);
    assert!(!reference.borrow().is_empty());
    assert_eq!(observed.into_inner(), reference.into_inner());
    assert!(r.intervals.len() >= 3 && r.intervals.iter().all(|&n| n <= 64));
    assert_eq!(
        r.restarts.iter().map(|r| r.slot).collect::<Vec<_>>(),
        RECIPIENT_SLOTS
    );
    let (counted, d) = got;
    assert_eq!(d.fresh_restarts_applied, 2);
    assert_eq!(d.bank_restarts_applied, 2);
    assert!(d.checkpoint_soft_promotions_qualified > 0);
    assert!(d.soft_promotions_qualified > d.checkpoint_soft_promotions_qualified);
    assert_eq!(
        counted.work.joint_evaluations,
        d.search_work.joint_evaluations + d.promotion_work.joint_evaluations
    );
    assert!(counted.work.joint_evaluations <= 2271);
    assert!(counted
        .result
        .candidates
        .iter()
        .all(|c| c.energy.search_objective == c.pose.translation.x));
}

#[test]
fn final_selection_keeps_hard_promotion_work_and_support_radius() {
    let hard = Well::default();
    let run = |cfg: &SearchConfig| {
        run_steric_cooperative_resident(&mut Replay::default(), &hard, cfg, &|_| true, None, None)
            .unwrap()
    };
    let mut cfg = config(2271);
    let (baseline, diagnostics) = run(&cfg);
    assert!(baseline.result.candidates.len() > 1);
    cfg.final_rmsd_cutoff = Some(100.0);
    let (selected, changed) = run(&cfg);
    assert_eq!(changed, diagnostics);
    assert_eq!(selected.work, baseline.work);
    assert_eq!(selected.result.accounting, baseline.result.accounting);
    assert_eq!(selected.result.candidates, baseline.result.candidates[..1]);
    assert_eq!(
        selected.result.candidate_supports,
        baseline.result.candidate_supports[..1]
    );
}

#[test]
fn promotion_batches_reuse_only_returned_credit_in_scalar_order() {
    let mut s = config(180);
    s.local_opt.max_evaluations = 5;
    let scalar = Well::default();
    let batched = Well::default();
    let run = |e: &Well, cancel: Option<&AtomicBool>, serial: bool| {
        let mut explorer = Replay {
            serial,
            ..Default::default()
        };
        let seen = std::cell::RefCell::new(Vec::new());
        let outcome = run_steric_cooperative_resident(
            &mut explorer,
            e,
            &s,
            &|_| true,
            Some(&|c, trace| seen.borrow_mut().push((c.clone(), *trace))),
            cancel,
        )
        .unwrap();
        (outcome, seen.into_inner())
    };
    let reference = run(&scalar, Some(&AtomicBool::new(false)), false);
    let grouped = run(&batched, None, false);
    assert_eq!(grouped, reference);
    let explicit = Well::default();
    assert_eq!(run(&explicit, None, true), reference);
    assert_eq!(*explicit.batches.borrow(), *scalar.batches.borrow());
    let limits = scalar.batches.borrow();
    let groups = batched.batches.borrow();
    assert!(limits.iter().all(|v| v.len() == 1));
    assert!(limits.iter().any(|v| v[0] < 5));
    assert!(groups.iter().any(|v| v.len() > 1));
    assert!(groups.iter().all(|v| !v.is_empty() && v.len() <= SLOTS));
    assert!(limits.iter().flatten().eq(groups.iter().flatten()));
    // A 27-evaluation reserve permits 13 at the checkpoint. The first
    // two starts each use one, so another two full starts still fit.
    assert_eq!(&groups[..2], &[vec![5, 5], vec![5, 5]]);
    let mixed = || Well {
        mixed_costs: true,
        ..Default::default()
    };
    let (scalar, batched) = (mixed(), mixed());
    let reference = run(&scalar, Some(&AtomicBool::new(false)), false);
    let grouped = run(&batched, None, false);
    assert_eq!(grouped, reference);
    let ((counted, d), _) = grouped;
    assert!(d.detail.failed_solves > 0);
    assert!(d.detail.failed.joint_evaluations >= d.detail.failed_solves);
    assert!(counted.work.joint_evaluations <= 180);
    assert!(d.promotion_work.joint_evaluations <= 27);
    let groups = batched.batches.borrow();
    assert!(groups.iter().any(|v| v.len() > 1));
    assert!(scalar
        .batches
        .borrow()
        .iter()
        .flatten()
        .eq(groups.iter().flatten()));
}

#[test]
fn partial_promotion_failure_keeps_other_lanes_and_only_the_missing_credit() {
    let hard = Well {
        interrupt_lane: Some(1),
        ..Well::default()
    };
    let mut work = LocalOptWork::default();
    let mut pending = OutstandingSolve::default();
    let mut options = config(180).local_opt;
    options.max_evaluations = 5;
    assert_eq!(
        optimize_reserved(&hard, &[], &options, 5, &mut work, &mut pending).unwrap(),
        (Vec::new(), 0)
    );
    assert!(optimize_reserved(
        &hard,
        &[Pose::identity(0), Pose::identity(0)],
        &options,
        usize::MAX,
        &mut work,
        &mut pending
    )
    .is_err());
    assert!(optimize_reserved(
        &hard,
        &vec![Pose::identity(0); SLOTS + 1],
        &options,
        5,
        &mut work,
        &mut pending
    )
    .is_err());
    assert!(hard.batches.borrow().is_empty());
    let result = optimize_reserved(
        &hard,
        &[Pose::identity(0), Pose::identity(0), Pose::identity(0)],
        &options,
        5,
        &mut work,
        &mut pending,
    );
    assert_eq!(result.unwrap_err(), BAD);
    assert_eq!(work, LocalOptWork::joint(3));
    assert!(pending.indeterminate);
    assert_eq!(pending.unresolved, 4);
    let s = config(180);
    let mut received = hard.solve(&Pose::identity(0));
    received.result.as_mut().unwrap().gradient_norm = f64::INFINITY;
    assert_eq!(checked_gradient(&received, &s, 0, &[0]).unwrap_err(), BAD);
    received.result.as_mut().unwrap().gradient_norm = 0.0;
    received.result.as_mut().unwrap().evaluations = 2;
    assert_eq!(checked_gradient(&received, &s, 0, &[0]).unwrap_err(), BAD);
}

#[test]
fn failed_start_and_rejected_walk_still_supply_a_checked_hard_donor() {
    let mut r = Replay {
        corrupt: Some(|rows| {
            if rows[0].initialization.is_none() {
                assert!(rows.iter().all(|s| s.slot != 0));
                return;
            }
            rows[0].accepted = false;
            rows[0].receipt.result = Err(BAD);
            // Only this uphill mutation passes the archive geometry filter.
            let rejected = &mut rows[SLOTS + 4];
            rejected.accepted = false;
            let mut uphill = Pose::identity(0);
            uphill.translation.x = 5.0;
            rejected.receipt = Well::default().solve(&uphill);
            rows.retain(|s| s.slot != 0 || s.initialization.is_some());
        }),
        ..Replay::default()
    };
    let (out, d) = run_steric_cooperative_resident(
        &mut r,
        &Well::default(),
        &config(256),
        &|c| c.chain_id == 4 && c.proposal_index == 1,
        Some(&|c, _| assert_eq!(c.energy.search_objective, 5.0)),
        None,
    )
    .unwrap();
    assert_eq!(r.intervals.len(), 2);
    assert_eq!(out.result.accounting.chains_failed_initialization, 1);
    assert_eq!(out.result.accounting.proposals_rejected_mc, 3);
    assert_eq!(
        r.restarts.iter().map(|s| s.slot).collect::<Vec<_>>(),
        [4, 8, 12]
    );
    assert_eq!(d.bank_underfill, 1);
    assert_eq!(d.detail.fresh_restarts_rejected, 2);
    assert!(r.restarts[0].replacement.is_none() && r.restarts[2].replacement.is_none());
    assert_eq!(r.starts[4].translation.x, -4.5);
    assert_eq!(r.starts[8].translation.x, 5.0);
    let [only] = out.result.candidates.as_slice() else {
        panic!("expected one hard donor")
    };
    assert_eq!(
        r.restarts[1].replacement.as_ref().unwrap().candidate_id,
        only.candidate_id
    );
    let (prefix, _) = EpochBudget::new(256).slot_quota(4).unwrap();
    assert_eq!(r.restarts[0].proposal_index, prefix);
}

#[test]
fn invalid_receipts_and_failed_intervals_never_become_successful_candidates() {
    let s = config(2271);
    let run = |r: &mut Replay| {
        run_steric_cooperative_resident(r, &Well::default(), &s, &|_| true, None, None)
    };
    for corrupt in [
        (|v: &mut Vec<ResidentSolve>| v[0].slot = 1) as fn(&mut Vec<ResidentSolve>),
        |v| v[1].lambda_index = 0,
        |v| v[0].accepted = false,
        |v| v[0].receipt.work = LocalOptWork::joint(2),
        |v| {
            v[0].receipt
                .result
                .as_mut()
                .unwrap()
                .energy
                .search_objective = f64::NAN
        },
        |v| v[0].receipt.result.as_mut().unwrap().atom_coords.clear(),
        |v| {
            v[0].receipt
                .result
                .as_mut()
                .unwrap()
                .pose
                .torsions
                .push(0.0)
        },
        |v| v[SLOTS].proposal_index = 2,
        |v| {
            v.pop();
        },
    ] {
        let err = run(&mut Replay {
            corrupt: Some(corrupt),
            ..Replay::default()
        })
        .unwrap_err();
        assert_eq!(err.task_indeterminate_evaluations, [true]);
    }
    let err = run(&mut Replay {
        corrupt: Some(|v| {
            v[1].receipt = CountedLocalOptResult::indeterminate(BAD, LocalOptWork::joint(1));
        }),
        ..Default::default()
    })
    .unwrap_err();
    assert_eq!(err.task_work, [LocalOptWork::joint(65 * SLOTS)]);
    assert_eq!(err.task_indeterminate_evaluations, [true]);
    let err = run(&mut Replay {
        fail_at: Some(1),
        ..Replay::default()
    })
    .unwrap_err();
    assert_eq!(err.task_work, [LocalOptWork::joint(65 * SLOTS)]);
    assert_eq!(err.task_indeterminate_evaluations, [true]);
    assert!(err.task_unresolved_evaluations[0] > 0);
    let mut r = Replay::default();
    let cancelled = AtomicBool::new(true);
    let (out, _) = run_steric_cooperative_resident(
        &mut r,
        &Well::default(),
        &s,
        &|_| true,
        None,
        Some(&cancelled),
    )
    .unwrap();
    assert!(out.result.accounting.cancelled && r.intervals.is_empty());
    assert_eq!(out.work, LocalOptWork::default());
    use std::sync::atomic::Ordering;
    cancelled.store(false, Ordering::Relaxed);
    let (stopped, d) = run_steric_cooperative_resident(
        &mut r,
        &Well::default(),
        &s,
        &|_| true,
        Some(&|_, _| cancelled.store(true, Ordering::Relaxed)),
        Some(&cancelled),
    )
    .unwrap();
    assert_eq!(r.intervals, [64]);
    assert_eq!(stopped.work, LocalOptWork::joint(65 * SLOTS));
    assert!(stopped.result.accounting.cancelled && r.restarts.is_empty());
    assert_eq!(d.promotion_work, LocalOptWork::default());
}

fn run_re(
    r: &mut dyn ResidentExplorer,
    s: &SearchConfig,
    cancel: Option<&AtomicBool>,
) -> Result<(CountedMcSearchResult, StericBankDiagnostics), CountedBatchSearchError> {
    run_steric_cooperative_resident_re(
        r,
        &Well::default(),
        s,
        &|_| true,
        None,
        cancel,
        std::num::NonZeroUsize::new(8).unwrap(),
    )
}

#[test]
fn rigid_resident_crossover_exactly_falls_back_to_re8() {
    let s = config(2271);
    let baseline = run_re(&mut Replay::default(), &s, None).unwrap();
    let mut r = Replay::default();
    let (out, mut d) =
        run_resident_crossover_re8(&mut r, &Well::default(), &s, &|_| true, None).unwrap();
    assert_eq!(d.crossover.take(), Some(CrossoverWork::default()));
    assert_eq!((out, d), baseline);
    assert_eq!(r.remain, [0; SLOTS]);
}

#[test]
fn resident_exchange_charges_cross_work_and_continues_parity_across_epochs() {
    let s = config(2271);
    let mut r = Replay::default();
    let (out, d) = run_re(&mut r, &s, None).unwrap();
    assert!(r.intervals.iter().all(|&n| n <= 8));
    assert!(r.exchanges.len() > 4);
    // Rounds with no eligible pair are not sent to the device but still advance parity.
    assert!(r.exchanges.windows(2).all(|w| w[0].0 < w[1].0));
    assert!(r.exchanges.iter().any(|e| e.0 % 2 == 1));
    for (round, draws) in &r.exchanges {
        assert!(draws.iter().all(|&u| 0. < u && u < 1.));
        for ladder in 0..SLOTS / WIDTH {
            for edge in exchange::edges(*round) {
                let mut rng = derive_domain_rng(
                    s.seed,
                    s.ligand_identity_hash,
                    ladder,
                    u64::from_be_bytes(*b"SCREEx01"),
                    *round,
                    edge,
                );
                assert_eq!(draws[ladder * WIDTH + edge], rng.next_f64_open01());
            }
        }
    }
    assert_eq!(d.exchange_interval, 8);
    assert!(d.exchange_attempts > 0);
    assert_eq!(d.exchange_accepts, d.exchange_attempts / 2);
    assert_eq!(d.cross_joint_evaluations, 2 * d.exchange_attempts);
    assert_eq!(d.cross_invalid_outcomes, r.exchanges.len());
    assert!(d.search_work.joint_evaluations >= d.cross_joint_evaluations);
    assert_eq!(
        out.work.joint_evaluations,
        d.search_work.joint_evaluations + d.promotion_work.joint_evaluations
    );
    assert!(out.work.joint_evaluations <= 2271);
    // Replay asserts empty quotas at the next epoch, so the host mirror matched.
    assert_eq!(r.remain, [0; SLOTS]);
}

#[test]
fn resident_exchange_rejects_observer_unsupported_explorers_and_bad_receipts() {
    let s = config(2271);
    let err = run_steric_cooperative_resident_re(
        &mut Replay::default(),
        &Well::default(),
        &s,
        &|_| true,
        Some(&|_, _| {}),
        None,
        std::num::NonZeroUsize::new(8).unwrap(),
    )
    .unwrap_err();
    assert_eq!(err.task_work, [LocalOptWork::default()]);

    struct NoExchange(Replay);
    impl ResidentExplorer for NoExchange {
        fn begin_epoch(
            &mut self,
            s: &SearchConfig,
            q: [usize; SLOTS],
            r: Option<&[HardRestart]>,
        ) -> Result<(), SearchError> {
            self.0.begin_epoch(s, q, r)
        }
        fn advance(&mut self, n: usize) -> Result<Vec<ResidentSolve>, SearchError> {
            self.0.advance(n)
        }
    }
    let err = run_re(&mut NoExchange(Replay::default()), &s, None).unwrap_err();
    assert!(matches!(err.error, SearchError::InvalidConfig(_)));
    assert_eq!(err.task_work, [LocalOptWork::default()]);
    assert_eq!(err.task_unresolved_evaluations, [0]);
    assert_eq!(err.task_indeterminate_evaluations, [false]);

    for r in [
        Replay {
            exchange_skew: 1,
            ..Replay::default()
        },
        Replay {
            exchange_fail: true,
            ..Replay::default()
        },
    ] {
        let err = run_re(&mut { r }, &s, None).unwrap_err();
        assert_eq!(err.task_work, [LocalOptWork::joint(9 * SLOTS)]);
        assert_eq!(err.task_unresolved_evaluations, [16]);
        assert_eq!(err.task_indeterminate_evaluations, [true]);
    }
}

#[test]
fn cancel_during_exchange_keeps_the_completed_cross_charge() {
    let flag = std::sync::Arc::new(AtomicBool::new(false));
    let mut r = Replay {
        cancel_on_exchange: Some(flag.clone()),
        ..Replay::default()
    };
    let (out, d) = run_re(&mut r, &config(2271), Some(&flag)).unwrap();
    assert_eq!(r.exchanges.len(), 1);
    assert!(out.result.accounting.cancelled);
    assert_eq!(d.exchange_attempts, 8);
    assert_eq!(d.cross_joint_evaluations, 16);
    assert_eq!(d.search_work, LocalOptWork::joint(9 * SLOTS + 16));
}
