//! LGA strategy (`lga` v1) mechanics on synthetic evaluators; validates
//! determinism, accounting, validation and cancellation, not docking quality.

use fd_core::{EvalError, Pose, Vec3};
use fd_optim::lga::{run_lga_search, LgaConfig};
use fd_optim::mc_search::{
    PoseEnergy, PoseEvaluation, PoseSearchEvaluator, SearchBoxBounds, SearchConfig, SearchError,
    SearchStopReason,
};
use fd_optim::search_strategy::{run_strategy, StrategyConfig, StrategyError, LGA_V1};
use std::cell::Cell;
use std::sync::atomic::AtomicBool;

/// Quadratic wells in xy plus one torsion with minimum at 0.
struct Eval {
    torsions: usize,
    calls: Cell<usize>,
}
impl PoseSearchEvaluator for Eval {
    fn active_torsions(&self) -> usize {
        self.torsions
    }
    fn heavy_atom_indices(&self) -> &[usize] {
        &[0]
    }
    fn evaluate_pose(&self, pose: &Pose) -> Result<PoseEvaluation, EvalError> {
        self.calls.set(self.calls.get() + 1);
        let x = pose.translation;
        let (mut best, mut grad) = (f64::INFINITY, (0.0, 0.0, 0.0));
        for (cx, cy, depth) in [(-4.0, -4.0, -10.0), (4.0, 4.0, -7.0)] {
            let (dx, dy, dz) = (x.x - cx, x.y - cy, x.z);
            let e = depth + 0.5 * (dx * dx + dy * dy + dz * dz);
            if e < best {
                best = e;
                grad = (dx, dy, dz);
            }
        }
        let mut g = vec![grad.0, grad.1, grad.2, 0.0, 0.0, 0.0];
        for t in &pose.torsions {
            best += 1.0 - t.cos();
            g.push(t.sin());
        }
        Ok(PoseEvaluation {
            energy: PoseEnergy {
                intermolecular: best,
                intramolecular: 0.0,
                box_penalty: 0.0,
                constraint_penalty: 0.0,
                search_objective: best,
            },
            atom_coords: vec![x],
            param_gradient: g,
        })
    }
}

fn eval(torsions: usize) -> Eval {
    Eval {
        torsions,
        calls: Cell::new(0),
    }
}

fn search() -> SearchConfig {
    let b = SearchBoxBounds::new(Vec3::new(0.0, 0.0, 0.0), Vec3::new(20.0, 20.0, 4.0)).unwrap();
    let mut c = SearchConfig::new(b);
    c.seed = 11;
    c.ligand_identity_hash = 5;
    c.local_opt.max_iterations = 30;
    c.local_opt.max_evaluations = 60;
    c.archive_rmsd_cutoff = 2.0;
    c.energy_window = None;
    c
}

fn small() -> LgaConfig {
    LgaConfig {
        population_size: 8,
        generations: 5,
        tournament_size: 2,
        elite_count: 2,
        ..LgaConfig::default()
    }
}

#[test]
fn deterministic_and_seed_sensitive() {
    let cfg = small();
    let a = run_lga_search(&eval(2), &search(), &cfg, None).unwrap();
    let b = run_lga_search(&eval(2), &search(), &cfg, None).unwrap();
    assert_eq!(a, b);
    let mut s2 = search();
    s2.seed = 12;
    let c = run_lga_search(&eval(2), &s2, &cfg, None).unwrap();
    assert_ne!(a.candidates, c.candidates);
}

#[test]
fn archive_finite_feasible_and_accounting_matches_evaluator() {
    let e = eval(2);
    let r = run_lga_search(&e, &search(), &small(), None).unwrap();
    assert_eq!(r.stop_reason, SearchStopReason::Completed);
    assert!(!r.candidates.is_empty());
    for c in &r.candidates {
        assert!(c.feasible && c.energy.is_finite());
        assert!(c.pose.torsions.iter().all(|t| t.is_finite()));
    }
    assert!(r
        .candidates
        .windows(2)
        .all(|w| w[0].energy.search_objective <= w[1].energy.search_objective));
    let a = &r.accounting;
    assert!(a.total_energy_only_evaluations > 0 && a.total_joint_evaluations > 0);
    assert_eq!(
        a.total_joint_evaluations + a.total_energy_only_evaluations,
        e.calls.get()
    );
    assert_eq!(a.chains_initialized, 8);
}

#[test]
fn shared_budget_is_respected() {
    let e = eval(1);
    let mut s = search();
    s.max_total_evaluations = Some(10);
    let r = run_lga_search(&e, &s, &small(), None).unwrap();
    assert_eq!(r.stop_reason, SearchStopReason::EvaluationBudgetExhausted);
    assert!(e.calls.get() <= 10);
    let a = &r.accounting;
    assert_eq!(
        a.total_joint_evaluations + a.total_energy_only_evaluations,
        e.calls.get()
    );
}

#[test]
fn invalid_config_is_rejected() {
    let bad = |f: fn(&mut LgaConfig)| {
        let mut c = small();
        f(&mut c);
        assert!(matches!(
            run_lga_search(&eval(0), &search(), &c, None),
            Err(SearchError::InvalidConfig(_))
        ));
        assert!(c.validate().is_err());
    };
    bad(|c| c.population_size = 0);
    bad(|c| c.generations = 0);
    bad(|c| c.elite_count = c.population_size);
    bad(|c| c.tournament_size = 0);
    bad(|c| c.tournament_size = c.population_size + 1);
    bad(|c| c.crossover_rate = 1.5);
    bad(|c| c.mutation_rate = -0.1);
    bad(|c| c.local_search_rate = f64::NAN);
    bad(|c| c.translation_sigma_angstrom = -1.0);
    bad(|c| c.rotation_sigma_rad = f64::INFINITY);
    assert!(LgaConfig::default().validate().is_ok());
}

#[test]
fn strategy_dispatch_and_from_parts() {
    assert_eq!(StrategyConfig::Lga(small()).id(), LGA_V1);
    assert_eq!(
        StrategyConfig::from_parts_lga("lga", 1, None, Some(small())),
        Ok(StrategyConfig::Lga(small()))
    );
    assert!(matches!(
        StrategyConfig::from_parts_lga("lga", 2, None, Some(small())),
        Err(StrategyError::UnsupportedVersion { .. })
    ));
    assert!(matches!(
        StrategyConfig::from_parts("lga", 1, None),
        Err(StrategyError::ConfigMismatch(_))
    ));
    assert!(matches!(
        StrategyConfig::from_parts_lga("mc-chains", 1, None, Some(small())),
        Err(StrategyError::ConfigMismatch(_))
    ));
    assert!(matches!(
        StrategyConfig::from_parts_lga("csa", 1, None, Some(small())),
        Err(StrategyError::ConfigMismatch(_))
    ));
    let direct = run_lga_search(&eval(1), &search(), &small(), None).unwrap();
    let via = run_strategy(&eval(1), &search(), &StrategyConfig::Lga(small()), None).unwrap();
    assert_eq!(direct, via);
    let mut bad = small();
    bad.generations = 0;
    assert!(run_strategy(&eval(1), &search(), &StrategyConfig::Lga(bad), None).is_err());
}

#[test]
fn preset_cancel_stops_without_evaluations() {
    let e = eval(1);
    let flag = AtomicBool::new(true);
    let r = run_lga_search(&e, &search(), &small(), Some(&flag)).unwrap();
    assert_eq!(r.stop_reason, SearchStopReason::Cancelled);
    assert!(r.accounting.cancelled && r.candidates.is_empty());
    assert_eq!(e.calls.get(), 0);
}

#[test]
fn failed_local_solve_respects_strict_global_quota() {
    struct FailOnSecondEval(Cell<usize>);
    impl PoseSearchEvaluator for FailOnSecondEval {
        fn active_torsions(&self) -> usize {
            0
        }
        fn heavy_atom_indices(&self) -> &[usize] {
            &[0]
        }
        fn evaluate_pose(&self, pose: &Pose) -> Result<PoseEvaluation, EvalError> {
            let call = self.0.get() + 1;
            self.0.set(call);
            if call == 2 {
                return Err(EvalError::InvalidInput("simulated second-step failure"));
            }
            let x = pose.translation;
            Ok(PoseEvaluation {
                energy: PoseEnergy {
                    intermolecular: 0.5 * (x.x * x.x + x.y * x.y + x.z * x.z),
                    intramolecular: 0.0,
                    box_penalty: 0.0,
                    constraint_penalty: 0.0,
                    search_objective: 0.5 * (x.x * x.x + x.y * x.y + x.z * x.z),
                },
                atom_coords: vec![x],
                param_gradient: vec![x.x, x.y, x.z, 0.0, 0.0, 0.0],
            })
        }
    }

    let ev = FailOnSecondEval(Cell::new(0));
    let mut s = search();
    s.local_opt.max_evaluations = 2;
    s.max_total_evaluations = Some(3);
    s.max_init_retries_per_chain = 2;
    let cfg = LgaConfig {
        population_size: 2,
        generations: 1,
        elite_count: 1,
        tournament_size: 1,
        local_search_rate: 1.0,
        ..LgaConfig::default()
    };
    let r = run_lga_search(&ev, &s, &cfg, None).unwrap();
    assert!(
        ev.0.get() <= 3,
        "global evaluation cap exceeded: {} > 3",
        ev.0.get()
    );
    assert!(
        r.accounting.total_joint_evaluations + r.accounting.total_energy_only_evaluations
            >= ev.0.get()
    );
    assert!(r.accounting.proposals_rejected_local_failure >= 1);
}

#[test]
fn archive_pruning_preserves_distinct_modes_before_final_clustering() {
    struct TwoModeBatchEval(Cell<usize>);
    impl PoseSearchEvaluator for TwoModeBatchEval {
        fn active_torsions(&self) -> usize {
            0
        }
        fn heavy_atom_indices(&self) -> &[usize] {
            &[0]
        }
        fn evaluate_pose(&self, pose: &Pose) -> Result<PoseEvaluation, EvalError> {
            let x = pose.translation.x;
            Ok(PoseEvaluation {
                energy: PoseEnergy {
                    intermolecular: x,
                    intramolecular: 0.0,
                    box_penalty: 0.0,
                    constraint_penalty: 0.0,
                    search_objective: x,
                },
                atom_coords: vec![pose.translation],
                param_gradient: vec![0.0; 6],
            })
        }
        fn evaluate_batch(&self, poses: &[Pose]) -> Vec<Result<PoseEvaluation, EvalError>> {
            let round = self.0.get();
            self.0.set(round + 1);
            poses
                .iter()
                .enumerate()
                .map(|(i, p)| {
                    let (x, e) = match (round, i) {
                        (0, 0) => (0.0, -10.0),
                        (0, _) => (5.0, -9.0),
                        (_, _) => (0.1, -11.0),
                    };
                    let mut pos = p.translation;
                    pos.x = x;
                    Ok(PoseEvaluation {
                        energy: PoseEnergy {
                            intermolecular: e,
                            intramolecular: 0.0,
                            box_penalty: 0.0,
                            constraint_penalty: 0.0,
                            search_objective: e,
                        },
                        atom_coords: vec![pos],
                        param_gradient: vec![0.0; 6],
                    })
                })
                .collect()
        }
    }

    let mut s = search();
    s.archive_capacity = 2;
    s.num_modes = 2;
    s.archive_rmsd_cutoff = 2.0;
    let cfg = LgaConfig {
        population_size: 2,
        generations: 1,
        elite_count: 1,
        tournament_size: 1,
        local_search_rate: 0.0,
        ..LgaConfig::default()
    };
    let r = run_lga_search(&TwoModeBatchEval(Cell::new(0)), &s, &cfg, None).unwrap();
    assert_eq!(r.candidates.len(), 2);
    assert!((r.candidates[0].heavy_coords[0].x - 0.1).abs() < 1e-6);
    assert!((r.candidates[1].heavy_coords[0].x - 5.0).abs() < 1e-6);
}

#[test]
fn failed_offspring_retain_eligible_parent_slots_across_generations() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    struct FailGen1Offspring {
        round: AtomicUsize,
    }
    impl PoseSearchEvaluator for FailGen1Offspring {
        fn active_torsions(&self) -> usize {
            0
        }
        fn heavy_atom_indices(&self) -> &[usize] {
            &[0]
        }
        fn evaluate_pose(&self, pose: &Pose) -> Result<PoseEvaluation, EvalError> {
            let x = pose.translation;
            let e = -1.0 + 0.01 * (x.x * x.x + x.y * x.y + x.z * x.z);
            Ok(PoseEvaluation {
                energy: PoseEnergy {
                    intermolecular: e,
                    intramolecular: 0.0,
                    box_penalty: 0.0,
                    constraint_penalty: 0.0,
                    search_objective: e,
                },
                atom_coords: vec![x],
                param_gradient: vec![0.0; 6],
            })
        }
        fn evaluate_batch(&self, poses: &[Pose]) -> Vec<Result<PoseEvaluation, EvalError>> {
            let r = self.round.fetch_add(1, Ordering::Relaxed);
            if r == 1 {
                return poses
                    .iter()
                    .map(|_| Err(EvalError::NonFinite("simulated gen-1 failure")))
                    .collect();
            }
            poses.iter().map(|p| self.evaluate_pose(p)).collect()
        }
    }

    let ev = FailGen1Offspring {
        round: AtomicUsize::new(0),
    };
    let cfg = LgaConfig {
        population_size: 4,
        generations: 2,
        elite_count: 1,
        tournament_size: 2,
        local_search_rate: 0.0,
        ..LgaConfig::default()
    };
    let r = run_lga_search(&ev, &search(), &cfg, None).unwrap();
    assert_eq!(r.stop_reason, SearchStopReason::Completed);
    // Gen 1 failed 3 offspring -> 3 rejections, all 4 parent slots preserved for Gen 2 -> 3 attempts.
    assert_eq!(r.accounting.proposals_rejected_local_failure, 3);
    assert_eq!(r.accounting.proposals_attempted, 6);
    assert_eq!(r.accounting.proposals_accepted_mc, 3);
}

#[test]
fn best_search_pose_tracks_lowest_objective_even_when_infeasible() {
    struct OutOfBoxLowerEval(Cell<usize>);
    impl PoseSearchEvaluator for OutOfBoxLowerEval {
        fn active_torsions(&self) -> usize {
            0
        }
        fn heavy_atom_indices(&self) -> &[usize] {
            &[0]
        }
        fn evaluate_pose(&self, _pose: &Pose) -> Result<PoseEvaluation, EvalError> {
            let call = self.0.get();
            self.0.set(call + 1);
            let (coord, energy) = if call == 0 {
                // Out of box [-20, 20], lowest objective.
                (Vec3::new(30.0, 0.0, 0.0), -10.0)
            } else {
                // Feasible inside box [0, 0, 0], higher objective.
                (Vec3::new(0.0, 0.0, 0.0), -5.0)
            };
            Ok(PoseEvaluation {
                energy: PoseEnergy {
                    intermolecular: energy,
                    intramolecular: 0.0,
                    box_penalty: 0.0,
                    constraint_penalty: 0.0,
                    search_objective: energy,
                },
                atom_coords: vec![coord],
                param_gradient: vec![0.0; 6],
            })
        }
    }

    let mut cfg = LgaConfig {
        population_size: 2,
        generations: 1,
        elite_count: 1,
        tournament_size: 1,
        local_search_rate: 0.0,
        ..LgaConfig::default()
    };
    cfg.crossover_rate = 0.0;
    cfg.mutation_rate = 0.0;
    let r = run_lga_search(&OutOfBoxLowerEval(Cell::new(0)), &search(), &cfg, None).unwrap();
    let best = r.best_search_pose.expect("best_search_pose recorded");
    assert!(!best.feasible);
    assert!((best.energy.search_objective - (-10.0)).abs() < 1e-12);
    assert!(!r.candidates.is_empty());
    assert!(r.candidates.iter().all(|c| c.feasible));
    assert!((r.candidates[0].energy.search_objective - (-5.0)).abs() < 1e-12);
}
