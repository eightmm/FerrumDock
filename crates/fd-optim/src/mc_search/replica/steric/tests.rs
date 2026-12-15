#![cfg(test)]
use super::*;
use crate::mc_search::{
    optimize_pose_batch_local_counted, CountedLocalOptResult, LocalOptConfig, PoseEvaluation,
    SearchBoxBounds, WalkerState,
};
use fd_core::{EvalError, Vec3};
use std::cell::Cell;

struct ConstantEvaluator<'a> {
    energy: f64,
    calls: Cell<usize>,
    deny: bool,
    fail: bool,
    cancel_after: Option<&'a AtomicBool>,
}

impl ConstantEvaluator<'_> {
    fn new(energy: f64) -> Self {
        Self {
            energy,
            calls: Cell::default(),
            deny: false,
            fail: false,
            cancel_after: None,
        }
    }
}

impl PoseSearchEvaluator for ConstantEvaluator<'_> {
    fn active_torsions(&self) -> usize {
        0
    }
    fn heavy_atom_indices(&self) -> &[usize] {
        &[0]
    }

    fn evaluate_pose(&self, pose: &Pose) -> Result<PoseEvaluation, EvalError> {
        self.evaluate_pose_counted(pose).0
    }

    fn evaluate_pose_counted(&self, pose: &Pose) -> (Result<PoseEvaluation, EvalError>, bool) {
        if self.deny {
            return (Err(EvalError::InvalidInput("denied")), false);
        }
        self.calls.set(self.calls.get() + 1);
        if let Some(cancel) = self.cancel_after {
            cancel.store(true, Ordering::Relaxed);
        }
        if self.fail {
            return (Err(EvalError::InvalidInput("failed")), true);
        }
        (
            Ok(PoseEvaluation {
                energy: PoseEnergy {
                    intermolecular: self.energy,
                    search_objective: self.energy,
                    ..Default::default()
                },
                param_gradient: vec![0.0; pose.dof()],
                atom_coords: vec![pose.translation],
            }),
            true,
        )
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

fn config() -> SearchConfig {
    let mut config = SearchConfig::new(
        SearchBoxBounds::new(Vec3::ZERO, Vec3::new(500.0, 500.0, 500.0)).unwrap(),
    );
    config.max_total_evaluations = Some(2400);
    config.num_chains = SLOTS;
    config.proposals_per_chain = 58;
    config.local_opt.max_evaluations = 4;
    config.initial_poses = Some(
        (0..SLOTS)
            .map(|i| Pose {
                translation: Vec3::new(i as f64 * 3.0, 0.0, 0.0),
                ..Pose::identity(0)
            })
            .collect(),
    );
    config.max_init_retries_per_chain = 0;
    config
}

#[test]
fn steric_four_energy_formula_reverses_and_reduces_to_temperature_exchange() {
    assert_eq!(
        steric_log_alpha(2.0, 1.0, -4.0, -2.0, -1.0, -3.0),
        Some(-0.5)
    );
    assert_eq!(
        steric_log_alpha(2.0, 1.0, -1.0, -3.0, -4.0, -2.0),
        Some(0.0)
    );
    assert_eq!(
        steric_log_alpha(0.6, 2.4, -10.0, -6.0, -6.0, -10.0),
        Some(-5.0)
    );
    assert_eq!(steric_log_alpha(0.0, 1.0, 0.0, 0.0, 0.0, 0.0), None);
    assert_eq!(
        steric_log_alpha(1.0, 1.0, f64::MIN, 0.0, f64::MAX, 1.0),
        None
    );
    assert_eq!(steric_log_alpha(1.0, 1.0, 0.0, 0.0, f64::NAN, 0.0), None);
}

#[test]
fn steric_swap_cache_quota_and_failure_are_atomic() {
    let cancel = AtomicBool::new(false);
    for (deny, fail, interrupt, expected_calls) in [
        (false, false, false, 2),
        (true, false, false, 1),
        (false, true, false, 2),
        (false, false, true, 2),
    ] {
        cancel.store(false, Ordering::Relaxed);
        let hard = ConstantEvaluator::new(8.0);
        let soft = ConstantEvaluator {
            deny,
            fail,
            cancel_after: interrupt.then_some(&cancel),
            ..ConstantEvaluator::new(-4.0)
        };
        let mut steric = StericController {
            evaluators: [&hard, &soft, &soft, &soft],
            promotion: &hard,
            geometry_valid: &|_| true,
            pending: std::array::from_fn(|_| Vec::new()),
            diagnostics: StericReplicaDiagnostics::default(),
        };
        let config = config();
        let initial = config.initial_poses.as_ref().unwrap();
        let chain = |id: usize, energy| ChainState {
            initialized: true,
            walker: WalkerState {
                pose: initial[id].clone(),
                energy: PoseEnergy {
                    search_objective: energy,
                    ..Default::default()
                },
                feasible: true,
                id,
            },
            remaining_quota: 4,
            unresolved_evaluations: 0,
        };
        let mut a = chain(0, 8.0);
        let mut b = chain(1, -4.0);
        let mut work = LocalOptWork::default();
        let outcome = steric.try_exchange(
            &config,
            &mut a,
            &mut b,
            0,
            0,
            0,
            Some(&cancel),
            &mut work,
            &mut 20,
        );
        assert_eq!(work, LocalOptWork::joint(expected_calls));
        assert_eq!(steric.diagnostics.cross_joint_evaluations, expected_calls);
        assert_eq!(
            (a.remaining_quota, b.remaining_quota),
            (3, if deny { 4 } else { 3 })
        );
        if deny || fail || interrupt {
            assert!(matches!(
                outcome,
                ExchangeOutcome::Cancelled | ExchangeOutcome::Invalid
            ));
            assert_eq!((a.walker.id, b.walker.id), (0, 1));
            assert_eq!(
                (a.walker.pose, b.walker.pose),
                (initial[0].clone(), initial[1].clone())
            );
            assert!(steric.pending[1].is_empty());
        } else {
            assert!(matches!(outcome, ExchangeOutcome::Accepted));
            assert_eq!((a.walker.id, b.walker.id), (1, 0));
            assert_eq!(
                (a.walker.pose, b.walker.pose),
                (initial[1].clone(), initial[0].clone())
            );
            assert_eq!(steric.pending[1].len(), 1);
        }
        assert_eq!(
            (
                a.walker.energy.search_objective,
                b.walker.energy.search_objective
            ),
            (8.0, -4.0)
        );
    }
}

#[test]
fn steric_search_counts_all_calls_and_returns_only_hard_candidates() {
    let run = |exchange_enabled, allow_geometry| {
        let hard = ConstantEvaluator::new(10.0);
        let soft_a = ConstantEvaluator::new(-0.8);
        let soft_b = ConstantEvaluator::new(-0.6);
        let soft_c = ConstantEvaluator::new(-0.4);
        let promotion = ConstantEvaluator::new(10.0);
        let (counted, diagnostics) = run_replica_bh_v2(
            [&hard, &soft_a, &soft_b, &soft_c],
            &promotion,
            &config(),
            exchange_enabled,
            &|_| allow_geometry,
            None,
        )
        .unwrap();
        let s = diagnostics.steric.as_ref().unwrap();
        assert_eq!(s.promotion_budget, 360);
        assert!(s.soft_queued > 0);
        assert!(s.promotion_work.joint_evaluations > 0);
        assert_eq!(s.promotion_work.joint_evaluations, promotion.calls.get());
        assert_eq!(
            s.promotion_accepts.iter().sum::<usize>(),
            if allow_geometry {
                promotion.calls.get()
            } else {
                0
            }
        );
        assert_eq!(
            s.cross_joint_evaluations,
            2 * diagnostics.edge_attempts.iter().flatten().sum::<usize>()
        );
        assert_eq!(s.cross_joint_evaluations > 0, exchange_enabled);
        let joint = [&hard, &soft_a, &soft_b, &soft_c, &promotion]
            .iter()
            .map(|e| e.calls.get())
            .sum();
        assert_eq!(counted.work, LocalOptWork::joint(joint));
        assert!(joint <= config().max_total_evaluations.unwrap());
        let outputs = &counted.result.candidates;
        assert_eq!(!outputs.is_empty(), allow_geometry);
        assert_eq!(counted.result.best_search_pose.is_some(), allow_geometry);
        assert!(outputs
            .iter()
            .all(|candidate| candidate.energy.search_objective == 10.0));
        (counted, diagnostics)
    };
    assert_eq!(run(true, true), run(true, true));
    run(false, true);
    run(true, false);
}
