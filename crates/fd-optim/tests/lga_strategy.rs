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
