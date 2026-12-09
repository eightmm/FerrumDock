//! Strategy selection (P1 #20) and CSA bank/search (P1 #21).
//! Synthetic evaluators validate mechanics only, not docking quality.

use fd_core::{EvalError, MolecularKinematics, Pose, TorsionJoint, Vec3};
use fd_optim::csa::{
    run_csa_search, BankDecision, CsaBank, CsaConfig, OperatorWeights, ParentSelection,
};
use fd_optim::mc_search::{
    derive_stream_rng, run_mc_search_with_cancel, CandidatePose, LocalTermination, PoseEnergy,
    PoseEvaluation, PoseSearchEvaluator, RngPhase, SearchBoxBounds, SearchConfig, SearchError,
    SearchStopReason,
};
use fd_optim::rmsd::RmsdMetric;
use fd_optim::search_strategy::{
    run_strategy, StrategyConfig, StrategyError, CSA_V1, MC_CHAINS_V1,
};
use fd_scoring::{MolecularSystem, SearchBox, VinaPairScorer, XsSiteTemplate};
use std::cell::Cell;
use std::sync::atomic::AtomicBool;

// ------------------------------------------------------------- evaluators

/// Four quadratic wells in the xy-plane, 8 A apart. No torsions.
struct WellsEval {
    calls: Cell<usize>,
    first: Cell<Option<Vec3>>,
}
const WELLS: [(f64, f64, f64); 4] = [
    (-4.0, -4.0, -10.0),
    (4.0, -4.0, -9.0),
    (-4.0, 4.0, -8.0),
    (4.0, 4.0, -7.0),
];
impl WellsEval {
    fn new() -> Self {
        Self {
            calls: Cell::new(0),
            first: Cell::new(None),
        }
    }
}
impl PoseSearchEvaluator for WellsEval {
    fn active_torsions(&self) -> usize {
        0
    }
    fn heavy_atom_indices(&self) -> &[usize] {
        &[0]
    }
    fn evaluate_pose(&self, pose: &Pose) -> Result<PoseEvaluation, EvalError> {
        self.calls.set(self.calls.get() + 1);
        if self.first.get().is_none() {
            self.first.set(Some(pose.translation));
        }
        let x = pose.translation;
        let (mut best, mut grad) = (f64::INFINITY, (0.0, 0.0, 0.0));
        for (cx, cy, depth) in WELLS {
            let (dx, dy, dz) = (x.x - cx, x.y - cy, x.z);
            let e = depth + 0.5 * (dx * dx + dy * dy + dz * dz);
            if e < best {
                best = e;
                grad = (dx, dy, dz);
            }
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
            param_gradient: vec![grad.0, grad.1, grad.2, 0.0, 0.0, 0.0],
        })
    }
}

/// Reports every atom far outside the search box.
struct OutOfBoxEval;
impl PoseSearchEvaluator for OutOfBoxEval {
    fn active_torsions(&self) -> usize {
        0
    }
    fn heavy_atom_indices(&self) -> &[usize] {
        &[0]
    }
    fn evaluate_pose(&self, pose: &Pose) -> Result<PoseEvaluation, EvalError> {
        let x = pose.translation;
        let far = Vec3::new(1000.0 + x.x, 0.0, 0.0);
        Ok(PoseEvaluation {
            energy: PoseEnergy {
                search_objective: -1.0,
                ..PoseEnergy::default()
            },
            atom_coords: vec![far],
            param_gradient: vec![0.0; 6],
        })
    }
}

struct MolEval {
    system: MolecularSystem,
    heavy: Vec<usize>,
    calls: Cell<usize>,
}
impl MolEval {
    fn new() -> Self {
        let system = mol_system();
        let heavy = (0..system.ligand_sites.len()).collect();
        Self {
            system,
            heavy,
            calls: Cell::new(0),
        }
    }
}
impl PoseSearchEvaluator for MolEval {
    fn active_torsions(&self) -> usize {
        self.system.kinematics.joints().len()
    }
    fn heavy_atom_indices(&self) -> &[usize] {
        &self.heavy
    }
    fn evaluate_pose(&self, pose: &Pose) -> Result<PoseEvaluation, EvalError> {
        self.calls.set(self.calls.get() + 1);
        let e = self.system.evaluate_direct(pose)?;
        Ok(PoseEvaluation {
            energy: PoseEnergy {
                intermolecular: e.breakdown.intermolecular,
                intramolecular: e.breakdown.intramolecular,
                box_penalty: e.breakdown.box_penalty,
                constraint_penalty: e.breakdown.constraint_penalty,
                search_objective: e.breakdown.search_objective,
            },
            atom_coords: e.atom_coords,
            param_gradient: e.param_gradient,
        })
    }
}

fn mol_system() -> MolecularSystem {
    let carbon = |i| XsSiteTemplate::from_type_id(i, 0).unwrap();
    let donor = |i| XsSiteTemplate::from_type_id(i, 3).unwrap();
    let acceptor = |i| XsSiteTemplate::from_type_id(i, 8).unwrap();
    MolecularSystem {
        receptor_sites: vec![
            (Vec3::new(0.0, 0.0, 3.5), acceptor(0)),
            (Vec3::new(4.0, 0.0, 3.5), carbon(1)),
            (Vec3::new(-4.0, 0.0, 3.5), carbon(2)),
        ],
        ligand_sites: vec![donor(0), carbon(1), carbon(2), carbon(3)],
        intra_pairs: vec![(0, 3)],
        kinematics: MolecularKinematics::new(
            vec![
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(1.5, 0.0, 0.0),
                Vec3::new(2.2, 1.2, 0.0),
                Vec3::new(3.6, 1.2, 0.0),
            ],
            Vec3::new(0.75, 0.0, 0.0),
            vec![TorsionJoint {
                parent_atom: 1,
                child_atom: 2,
                moving_atoms: vec![2, 3],
            }],
        )
        .unwrap(),
        scorer: VinaPairScorer::default(),
        search_box: SearchBox::new(Vec3::new(0.0, 0.0, 0.0), Vec3::new(12.0, 12.0, 12.0)).unwrap(),
    }
}

fn wells_config() -> SearchConfig {
    let b = SearchBoxBounds::new(Vec3::new(0.0, 0.0, 0.0), Vec3::new(20.0, 20.0, 4.0)).unwrap();
    let mut c = SearchConfig::new(b);
    c.seed = 7;
    c.num_chains = 6;
    c.proposals_per_chain = 6;
    c.local_opt.max_iterations = 30;
    c.local_opt.max_evaluations = 60;
    c.archive_rmsd_cutoff = 2.0;
    c.energy_window = None;
    c
}

fn mol_config() -> SearchConfig {
    let s = mol_system();
    let b = SearchBoxBounds::new(s.search_box.center, s.search_box.size).unwrap();
    let mut c = SearchConfig::new(b);
    c.seed = 20261202;
    c.ligand_identity_hash = 0xfeed_face;
    c.local_opt.max_iterations = 25;
    c.local_opt.max_evaluations = 60;
    c
}

fn small_csa() -> CsaConfig {
    CsaConfig {
        bank_size: 8,
        rounds: 8,
        seeds_per_round: 3,
        children_per_seed: 3,
        cutoff_decay_rounds: 6,
        initial_cutoff_angstrom: 6.0,
        final_cutoff_angstrom: 1.5,
        ..CsaConfig::default()
    }
}

// ------------------------------------------------------------ strategy ids

fn strategy_ids_and_default() {
    assert_eq!(StrategyConfig::default(), StrategyConfig::McChains);
    assert_eq!(StrategyConfig::McChains.id(), MC_CHAINS_V1);
    assert_eq!(StrategyConfig::Csa(CsaConfig::default()).id(), CSA_V1);
    assert_eq!(MC_CHAINS_V1.to_string(), "mc-chains@1");
    assert_eq!(CSA_V1.to_string(), "csa@1");
}

fn from_parts_rejects_unknown_name_version_and_config_mismatch() {
    assert_eq!(
        StrategyConfig::from_parts("mc-chains", 1, None),
        Ok(StrategyConfig::McChains)
    );
    assert_eq!(
        StrategyConfig::from_parts("csa", 1, Some(small_csa())),
        Ok(StrategyConfig::Csa(small_csa()))
    );
    assert!(matches!(
        StrategyConfig::from_parts("anneal", 1, None),
        Err(StrategyError::UnknownStrategy(n)) if n == "anneal"
    ));
    for v in [0, 2, u32::MAX] {
        assert!(matches!(
            StrategyConfig::from_parts("mc-chains", v, None),
            Err(StrategyError::UnsupportedVersion { name: "mc-chains", requested, supported: 1 }) if requested == v
        ));
        assert!(matches!(
            StrategyConfig::from_parts("csa", v, Some(small_csa())),
            Err(StrategyError::UnsupportedVersion { name: "csa", .. })
        ));
    }
    assert!(matches!(
        StrategyConfig::from_parts("mc-chains", 1, Some(small_csa())),
        Err(StrategyError::ConfigMismatch(_))
    ));
    assert!(matches!(
        StrategyConfig::from_parts("csa", 1, None),
        Err(StrategyError::ConfigMismatch(_))
    ));
}

fn parse_id_forms() {
    assert_eq!(
        StrategyConfig::parse_id("csa@1"),
        Ok(("csa".to_string(), 1))
    );
    for bad in ["csa", "csa@", "@1", "csa@x", "csa@-1", "csa@1@2", ""] {
        assert!(
            matches!(
                StrategyConfig::parse_id(bad),
                Err(StrategyError::MalformedId(_))
            ),
            "{bad:?}"
        );
    }
}

// ------------------------------------------------- mc-chains v1 identity

#[test]
fn mc_chains_v1_is_bit_identical_to_direct_call() {
    for cancel_set in [false, true] {
        let flag = AtomicBool::new(cancel_set);
        let cancel = Some(&flag);
        let (ea, eb) = (MolEval::new(), MolEval::new());
        let cfg = mol_config();
        let via = run_strategy(&ea, &cfg, &StrategyConfig::McChains, cancel).unwrap();
        let direct = run_mc_search_with_cancel(&eb, &cfg, cancel).unwrap();
        assert_eq!(via, direct);
        assert_eq!(ea.calls.get(), eb.calls.get());
        if !cancel_set {
            assert!(!via.candidates.is_empty());
        }
    }
    let (ea, eb) = (WellsEval::new(), WellsEval::new());
    let cfg = wells_config();
    assert_eq!(
        run_strategy(&ea, &cfg, &StrategyConfig::McChains, None).unwrap(),
        run_mc_search_with_cancel(&eb, &cfg, None).unwrap()
    );
}

fn invalid_search_config_is_an_error_for_both_strategies() {
    let mut cfg = wells_config();
    cfg.num_chains = 0;
    let e = WellsEval::new();
    assert!(run_strategy(&e, &cfg, &StrategyConfig::McChains, None).is_err());
    assert!(run_strategy(&e, &cfg, &StrategyConfig::Csa(small_csa()), None).is_err());
    assert_eq!(e.calls.get(), 0);
}

// -------------------------------------------------------- config validation

fn operator_weights_validation() {
    let w = |mutation, crossover| OperatorWeights {
        mutation,
        crossover,
    };
    assert!(w(0.7, 0.3).validate().is_ok());
    assert!(w(1.0, 0.0).validate().is_ok());
    assert!(w(0.0, 1.0).validate().is_ok());
    for bad in [
        w(0.0, 0.0),
        w(-0.1, 1.0),
        w(1.0, -1.0),
        w(f64::NAN, 1.0),
        w(1.0, f64::INFINITY),
    ] {
        assert!(bad.validate().is_err(), "{bad:?}");
        let cfg = CsaConfig {
            operator_weights: bad,
            ..small_csa()
        };
        let e = WellsEval::new();
        assert!(matches!(
            run_strategy(&e, &wells_config(), &StrategyConfig::Csa(cfg), None),
            Err(SearchError::InvalidConfig(_))
        ));
        assert_eq!(e.calls.get(), 0, "no work before validation");
    }
}

fn csa_config_validation_table() {
    type Edit = Box<dyn Fn(&mut CsaConfig)>;
    let edits: Vec<Edit> = vec![
        Box::new(|c| c.bank_size = 0),
        Box::new(|c| c.rounds = 0),
        Box::new(|c| c.seeds_per_round = 0),
        Box::new(|c| c.children_per_seed = 0),
        Box::new(|c| c.cutoff_decay_rounds = 0),
        Box::new(|c| c.initial_cutoff_angstrom = f64::NAN),
        Box::new(|c| c.final_cutoff_angstrom = 0.0),
        Box::new(|c| c.final_cutoff_angstrom = -1.0),
        Box::new(|c| {
            c.initial_cutoff_angstrom = 1.0;
            c.final_cutoff_angstrom = 2.0;
        }),
        Box::new(|c| c.final_cutoff_angstrom = f64::INFINITY),
    ];
    assert!(CsaConfig::default().validate().is_ok());
    for (i, edit) in edits.iter().enumerate() {
        let mut c = CsaConfig::default();
        edit(&mut c);
        assert!(c.validate().is_err(), "edit {i} accepted");
    }
}

#[test]
fn cutoff_schedule_is_monotone_and_clamped() {
    let c = CsaConfig {
        initial_cutoff_angstrom: 5.0,
        final_cutoff_angstrom: 1.25,
        cutoff_decay_rounds: 7,
        ..CsaConfig::default()
    };
    assert_eq!(c.cutoff_for_round(1), 5.0);
    assert!((c.cutoff_for_round(7) - 1.25).abs() < 1e-12);
    let mut prev = f64::INFINITY;
    for r in 1..=40 {
        let d = c.cutoff_for_round(r);
        assert!(d <= prev, "round {r}");
        assert!(d >= 1.25 && d.is_finite());
        prev = d;
    }
    assert_eq!(c.cutoff_for_round(40), 1.25);
    // A single-round decay does not divide by zero.
    let one = CsaConfig {
        cutoff_decay_rounds: 1,
        ..c.clone()
    };
    assert!(one.cutoff_for_round(1).is_finite());
}

// --------------------------------------------------------------- the bank

fn cand(id: u64, x: f64, energy: f64) -> CandidatePose {
    CandidatePose {
        candidate_id: id,
        chain_id: 0,
        proposal_index: id as usize,
        pose: Pose::identity(0),
        energy: PoseEnergy {
            search_objective: energy,
            ..PoseEnergy::default()
        },
        heavy_coords: vec![Vec3::new(x, 0.0, 0.0)],
        atom_coords: vec![Vec3::new(x, 0.0, 0.0)],
        local_termination: LocalTermination::GradientConverged,
        local_truncated: false,
        local_evaluations: 1,
        local_iterations: 1,
        max_box_violation_angstrom: 0.0,
        feasible: true,
    }
}

fn bank(capacity: usize) -> CsaBank {
    CsaBank::new(capacity, RmsdMetric::DirectAtomOrder).unwrap()
}

fn bank_fills_then_applies_nearest_and_worst_rules() {
    let mut b = bank(3);
    assert_eq!(
        b.offer(cand(1, 0.0, -5.0), 1.0).unwrap(),
        BankDecision::Inserted
    );
    assert_eq!(
        b.offer(cand(2, 10.0, -4.0), 1.0).unwrap(),
        BankDecision::Inserted
    );
    assert_eq!(
        b.offer(cand(3, 20.0, -3.0), 1.0).unwrap(),
        BankDecision::Inserted
    );
    assert_eq!(b.len(), 3);
    // Near member 2 (0.5 A) and lower energy: replaces it.
    assert!(matches!(
        b.offer(cand(4, 10.5, -4.5), 1.0).unwrap(),
        BankDecision::ReplacedNearest { rmsd_angstrom } if (rmsd_angstrom - 0.5).abs() < 1e-12
    ));
    // Near member 1 but higher energy: rejected, even though it beats the worst.
    assert_eq!(
        b.offer(cand(5, 0.2, -4.0), 1.0).unwrap(),
        BankDecision::Rejected
    );
    // Far from all, lower than the worst (-3): replaces the worst.
    assert_eq!(
        b.offer(cand(6, 50.0, -3.5), 1.0).unwrap(),
        BankDecision::ReplacedWorst
    );
    // Far from all, not lower than the worst (now -3.5 vs -3.4): rejected.
    assert_eq!(
        b.offer(cand(7, 80.0, -3.4), 1.0).unwrap(),
        BankDecision::Rejected
    );
    assert_eq!(b.len(), 3);
    let ids: Vec<u64> = b.members().iter().map(|m| m.candidate_id).collect();
    assert!(
        ids.contains(&1) && ids.contains(&4) && ids.contains(&6),
        "{ids:?}"
    );
}

fn bank_cutoff_boundary_is_strict() {
    let mut b = bank(2);
    b.offer(cand(1, 0.0, -1.0), 1.0).unwrap();
    // Exactly d_cut away is "far": goes through the insert path, not nearest.
    assert_eq!(
        b.offer(cand(2, 1.0, -2.0), 1.0).unwrap(),
        BankDecision::Inserted
    );
}

fn bank_near_duplicate_while_filling_does_not_grow_bank() {
    let mut b = bank(4);
    b.offer(cand(1, 0.0, -1.0), 2.0).unwrap();
    assert_eq!(
        b.offer(cand(2, 0.5, -0.5), 2.0).unwrap(),
        BankDecision::Rejected
    );
    assert!(matches!(
        b.offer(cand(3, 0.5, -2.0), 2.0).unwrap(),
        BankDecision::ReplacedNearest { .. }
    ));
    assert_eq!(b.len(), 1);
}

fn bank_equal_energy_is_not_a_replacement_unless_tie_break_wins() {
    let mut b = bank(1);
    b.offer(cand(5, 0.0, -1.0), 1.0).unwrap();
    // Same energy, same chain/proposal: lower candidate_id (and proposal) wins the tie.
    let lower = cand(1, 0.1, -1.0);
    assert!(b.offer(lower, 1.0).unwrap().accepted());
    assert_eq!(b.members()[0].candidate_id, 1);
    let higher = cand(9, 0.1, -1.0);
    assert_eq!(b.offer(higher, 1.0).unwrap(), BankDecision::Rejected);
}

fn bank_rejects_invalid_inputs_explicitly() {
    let mut b = bank(2);
    assert!(b.offer(cand(1, 0.0, f64::NAN), 1.0).is_err());
    assert!(b.offer(cand(1, 0.0, f64::INFINITY), 1.0).is_err());
    for d in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(b.offer(cand(1, 0.0, -1.0), d).is_err(), "d_cut {d}");
    }
    assert!(b.is_empty());
    assert!(CsaBank::new(0, RmsdMetric::DirectAtomOrder).is_err());
    // Mismatched coordinate counts surface as an RMSD error, not a panic.
    b.offer(cand(1, 0.0, -1.0), 1.0).unwrap();
    let mut bad = cand(2, 5.0, -2.0);
    bad.heavy_coords.push(Vec3::ZERO);
    assert!(b.offer(bad, 1.0).is_err());
}

fn bank_never_exceeds_capacity_and_is_deterministic() {
    let run = || {
        let mut b = bank(5);
        let mut rng = derive_stream_rng(1, 2, 3, RngPhase::MoveValue, 4, 5);
        for i in 0..200u64 {
            let x = rng.uniform_range(0.0, 40.0);
            let e = rng.uniform_range(-10.0, 0.0);
            b.offer(cand(i + 1, x, e), 2.0).unwrap();
            assert!(b.len() <= 5);
        }
        b.members()
            .iter()
            .map(|m| m.candidate_id)
            .collect::<Vec<_>>()
    };
    assert_eq!(run(), run());
}

fn parent_selection_lowest_energy_marks_used_and_starts_new_sweeps() {
    let mut b = bank(4);
    for (i, e) in [-1.0, -4.0, -2.0, -3.0].into_iter().enumerate() {
        b.offer(cand(i as u64 + 1, i as f64 * 10.0, e), 1.0)
            .unwrap();
    }
    let mut rng = derive_stream_rng(1, 1, 0, RngPhase::MoveSelection, 1, 0);
    let first = b.select_parents(2, &mut rng, ParentSelection::LowestEnergyUnused);
    assert_eq!(first, vec![1, 3], "energies -4 then -3");
    let second = b.select_parents(2, &mut rng, ParentSelection::LowestEnergyUnused);
    assert_eq!(second, vec![2, 0], "remaining unused, lowest first");
    // All used: a new sweep starts, still without repeating within one call.
    let third = b.select_parents(3, &mut rng, ParentSelection::LowestEnergyUnused);
    assert_eq!(third, vec![1, 3, 2]);
    // Asking for more than the bank holds returns each member at most once.
    let all = b.select_parents(10, &mut rng, ParentSelection::LowestEnergyUnused);
    let mut sorted = all.clone();
    sorted.sort();
    sorted.dedup();
    assert_eq!(sorted.len(), all.len());
    assert!(all.len() <= 4);
}

fn parent_selection_random_is_deterministic_and_in_range() {
    let make = || {
        let mut b = bank(6);
        for i in 0..6u64 {
            b.offer(cand(i + 1, i as f64 * 10.0, -(i as f64)), 1.0)
                .unwrap();
        }
        let mut rng = derive_stream_rng(9, 9, 0, RngPhase::MoveSelection, 1, 0);
        b.select_parents(6, &mut rng, ParentSelection::RandomUnused)
    };
    let (a, b) = (make(), make());
    assert_eq!(a, b);
    let mut sorted = a.clone();
    sorted.sort();
    assert_eq!(
        sorted,
        vec![0, 1, 2, 3, 4, 5],
        "unused members are each chosen once"
    );
}

fn replaced_member_becomes_a_fresh_seed_again() {
    let mut b = bank(2);
    b.offer(cand(1, 0.0, -1.0), 1.0).unwrap();
    b.offer(cand(2, 10.0, -2.0), 1.0).unwrap();
    let mut rng = derive_stream_rng(1, 1, 0, RngPhase::MoveSelection, 1, 0);
    let _ = b.select_parents(2, &mut rng, ParentSelection::LowestEnergyUnused);
    b.offer(cand(3, 0.1, -5.0), 1.0).unwrap(); // replaces slot 0
    let next = b.select_parents(1, &mut rng, ParentSelection::LowestEnergyUnused);
    assert_eq!(next, vec![0]);
}

fn select_parents_across_sweep_boundary_never_duplicates_within_call() {
    let mut b = bank(3);
    b.offer(cand(1, 0.0, -1.0), 1.0).unwrap();
    b.offer(cand(2, 10.0, -2.0), 1.0).unwrap();
    b.offer(cand(3, 20.0, -3.0), 1.0).unwrap();
    let mut rng = derive_stream_rng(1, 1, 0, RngPhase::MoveSelection, 1, 0);
    let _ = b.select_parents(3, &mut rng, ParentSelection::LowestEnergyUnused);
    // Replace slot 0 with a strictly better member: slot 0 is unused while 1 & 2 are used.
    b.offer(cand(4, 0.1, -10.0), 1.0).unwrap();
    let picked = b.select_parents(3, &mut rng, ParentSelection::LowestEnergyUnused);
    assert_eq!(picked.len(), 3);
    let mut sorted = picked.clone();
    sorted.sort();
    sorted.dedup();
    assert_eq!(sorted, vec![0, 1, 2]);
}

// ------------------------------------------------------------ CSA search

fn csa_is_deterministic_and_seed_sensitive() {
    let cfg = wells_config();
    let csa = small_csa();
    let a = run_csa_search(&WellsEval::new(), &cfg, &csa, None).unwrap();
    let b = run_csa_search(&WellsEval::new(), &cfg, &csa, None).unwrap();
    assert_eq!(a, b);
    let mut other = cfg.clone();
    other.seed = 8;
    let c = run_csa_search(&WellsEval::new(), &other, &csa, None).unwrap();
    assert_ne!(
        a.accounting,
        c.accounting.clone(),
        "different seed should differ somewhere"
    );
}

fn csa_uses_streams_disjoint_from_mc_chains() {
    // The first evaluated pose is the first random start of each strategy.
    let cfg = wells_config();
    let (ec, em) = (WellsEval::new(), WellsEval::new());
    run_csa_search(&ec, &cfg, &small_csa(), None).unwrap();
    run_strategy(&em, &cfg, &StrategyConfig::McChains, None).unwrap();
    assert!(ec.first.get().is_some() && em.first.get().is_some());
    assert_ne!(ec.first.get(), em.first.get());
}

fn csa_accounting_matches_evaluator_calls() {
    let cfg = wells_config();
    let e = WellsEval::new();
    let r = run_csa_search(&e, &cfg, &small_csa(), None).unwrap();
    assert_eq!(r.accounting.total_joint_evaluations, e.calls.get());
    assert_eq!(r.accounting.chains_requested, 8);
    assert_eq!(
        r.accounting.chains_initialized + r.accounting.chains_failed_initialization,
        8
    );
    assert!(r.accounting.proposals_attempted > 0);
    assert_eq!(
        r.accounting.proposals_accepted_mc
            + r.accounting.proposals_rejected_mc
            + r.accounting.proposals_rejected_local_failure
            + r.accounting.proposals_infeasible,
        r.accounting.proposals_attempted
    );
    assert_eq!(r.stop_reason, SearchStopReason::Completed);
}

fn csa_respects_the_shared_evaluation_budget() {
    for budget in [1usize, 25, 90, 300] {
        let mut cfg = wells_config();
        cfg.max_total_evaluations = Some(budget);
        cfg.local_opt.max_evaluations = 20;
        let e = WellsEval::new();
        let r = run_csa_search(&e, &cfg, &small_csa(), None).unwrap();
        assert!(
            e.calls.get() <= budget,
            "budget {budget}: used {}",
            e.calls.get()
        );
        assert_eq!(r.accounting.total_joint_evaluations, e.calls.get());
        // Exhaustion is reported exactly when the pool is spent.
        if e.calls.get() == budget {
            assert_eq!(r.stop_reason, SearchStopReason::EvaluationBudgetExhausted);
        } else {
            assert_ne!(r.stop_reason, SearchStopReason::EvaluationBudgetExhausted);
        }
    }
    // A one-evaluation pool is spent by the first local run.
    let mut cfg = wells_config();
    cfg.max_total_evaluations = Some(1);
    let e = WellsEval::new();
    let r = run_csa_search(&e, &cfg, &small_csa(), None).unwrap();
    assert_eq!(e.calls.get(), 1);
    assert_eq!(r.stop_reason, SearchStopReason::EvaluationBudgetExhausted);
}

fn csa_cancel_before_start_does_no_work() {
    let flag = AtomicBool::new(true);
    let e = WellsEval::new();
    let r = run_csa_search(&e, &wells_config(), &small_csa(), Some(&flag)).unwrap();
    assert_eq!(r.stop_reason, SearchStopReason::Cancelled);
    assert!(r.accounting.cancelled);
    assert_eq!(e.calls.get(), 0);
    assert!(r.candidates.is_empty());
}

fn csa_all_infeasible_reports_initialization_failure_and_keeps_best_pose() {
    let r = run_csa_search(&OutOfBoxEval, &wells_config(), &small_csa(), None).unwrap();
    assert_eq!(
        r.stop_reason,
        SearchStopReason::AllChainsFailedInitialization
    );
    assert!(r.candidates.is_empty());
    assert!(r.best_search_pose.is_some());
    assert!(r.accounting.proposals_infeasible > 0);
}

fn csa_recovers_multiple_distinct_wells_on_synthetic_surface() {
    // Synthetic multi-well surface: mechanics check, not docking evidence.
    let cfg = wells_config();
    let csa = CsaConfig {
        bank_size: 12,
        rounds: 10,
        ..small_csa()
    };
    let r = run_csa_search(&WellsEval::new(), &cfg, &csa, None).unwrap();
    let hit = |cx: f64, cy: f64| {
        r.candidates.iter().any(|c| {
            let t = c.pose.translation;
            ((t.x - cx).powi(2) + (t.y - cy).powi(2)).sqrt() < 0.5
        })
    };
    let found = WELLS.iter().filter(|w| hit(w.0, w.1)).count();
    assert!(found >= 3, "only {found} of 4 wells recovered");
    // Reported modes are energy sorted and pairwise separated by the archive cutoff.
    for pair in r.candidates.windows(2) {
        assert!(pair[0].energy.search_objective <= pair[1].energy.search_objective);
    }
    for (i, a) in r.candidates.iter().enumerate() {
        for b in &r.candidates[i + 1..] {
            let d = (a.heavy_coords[0] - b.heavy_coords[0]).norm();
            assert!(d >= cfg.archive_rmsd_cutoff - 1e-9);
        }
    }
    assert!(r.candidates.iter().all(|c| c.feasible));
}

fn csa_with_torsions_exercises_crossover_deterministically() {
    let cfg = mol_config();
    let csa = CsaConfig {
        bank_size: 6,
        rounds: 4,
        seeds_per_round: 3,
        children_per_seed: 3,
        operator_weights: OperatorWeights {
            mutation: 0.0,
            crossover: 1.0,
        },
        ..CsaConfig::default()
    };
    let (ea, eb) = (MolEval::new(), MolEval::new());
    let a = run_csa_search(&ea, &cfg, &csa, None).unwrap();
    let b = run_csa_search(&eb, &cfg, &csa, None).unwrap();
    assert_eq!(a, b);
    assert!(!a.candidates.is_empty());
    assert_eq!(a.accounting.total_joint_evaluations, ea.calls.get());
    // Crossover-only differs from mutation-only given the same seed.
    let mut_only = CsaConfig {
        operator_weights: OperatorWeights {
            mutation: 1.0,
            crossover: 0.0,
        },
        ..csa.clone()
    };
    let m = run_csa_search(&MolEval::new(), &cfg, &mut_only, None).unwrap();
    assert_ne!(a.candidates, m.candidates);
}

fn crossover_only_weights_without_torsions_fall_back_to_mutation() {
    let csa = CsaConfig {
        operator_weights: OperatorWeights {
            mutation: 0.0,
            crossover: 1.0,
        },
        ..small_csa()
    };
    let r = run_csa_search(&WellsEval::new(), &wells_config(), &csa, None).unwrap();
    assert!(r.accounting.proposals_attempted > 0);
    assert!(!r.candidates.is_empty());
}

fn csa_parent_selection_modes_are_both_valid_and_differ() {
    let cfg = wells_config();
    let low = run_csa_search(&WellsEval::new(), &cfg, &small_csa(), None).unwrap();
    let rnd = CsaConfig {
        parent_selection: ParentSelection::RandomUnused,
        ..small_csa()
    };
    let a = run_csa_search(&WellsEval::new(), &cfg, &rnd, None).unwrap();
    let b = run_csa_search(&WellsEval::new(), &cfg, &rnd, None).unwrap();
    assert_eq!(a, b);
    assert!(!a.candidates.is_empty());
    assert_ne!(low.accounting, a.accounting);
}

#[test]
fn run_strategy_dispatches_csa() {
    let cfg = wells_config();
    let csa = small_csa();
    let via = run_strategy(
        &WellsEval::new(),
        &cfg,
        &StrategyConfig::Csa(csa.clone()),
        None,
    )
    .unwrap();
    let direct = run_csa_search(&WellsEval::new(), &cfg, &csa, None).unwrap();
    assert_eq!(via, direct);
}

#[test]
fn strategy_id_contract() {
    strategy_ids_and_default();
    from_parts_rejects_unknown_name_version_and_config_mismatch();
    parse_id_forms();
}

#[test]
fn config_validation_tables() {
    invalid_search_config_is_an_error_for_both_strategies();
    operator_weights_validation();
    csa_config_validation_table();
}

#[test]
fn bank_replacement_rules_and_invariants() {
    bank_fills_then_applies_nearest_and_worst_rules();
    bank_cutoff_boundary_is_strict();
    bank_near_duplicate_while_filling_does_not_grow_bank();
    bank_equal_energy_is_not_a_replacement_unless_tie_break_wins();
    bank_rejects_invalid_inputs_explicitly();
    bank_never_exceeds_capacity_and_is_deterministic();
}

#[test]
fn parent_selection_and_seed_freshness() {
    parent_selection_lowest_energy_marks_used_and_starts_new_sweeps();
    parent_selection_random_is_deterministic_and_in_range();
    replaced_member_becomes_a_fresh_seed_again();
    select_parents_across_sweep_boundary_never_duplicates_within_call();
}

#[test]
fn determinism_and_stream_independence() {
    csa_is_deterministic_and_seed_sensitive();
    csa_uses_streams_disjoint_from_mc_chains();
}

#[test]
fn budget_accounting_cancellation_and_infeasible() {
    csa_accounting_matches_evaluator_calls();
    csa_respects_the_shared_evaluation_budget();
    csa_cancel_before_start_does_no_work();
    csa_all_infeasible_reports_initialization_failure_and_keeps_best_pose();
}

#[test]
fn csa_search_behaviour_and_operators() {
    csa_recovers_multiple_distinct_wells_on_synthetic_surface();
    csa_with_torsions_exercises_crossover_deterministically();
    crossover_only_weights_without_torsions_fall_back_to_mutation();
    csa_parent_selection_modes_are_both_valid_and_differ();
}

#[test]
fn bank_matches_exhaustive_nearest_search_with_identity_and_symmetries() {
    use fd_optim::rmsd::{compute_rmsd, AutomorphismGroup};

    let metric = RmsdMetric::SymmetryAware(AutomorphismGroup {
        atom_count: 2,
        permutations: vec![vec![0, 1], vec![1, 0]],
        exact: true,
    });
    for metric in [RmsdMetric::DirectAtomOrder, metric] {
        let mut bank = CsaBank::new(4, metric.clone()).unwrap();
        let mut reference: Vec<CandidatePose> = Vec::new();
        let mut rng = derive_stream_rng(10, 2, 3, RngPhase::MoveValue, 4, 5);
        for id in 0..500 {
            let x = (rng.uniform_range(0.0, 16.0)).floor() * 0.5;
            let mut c = cand(id, x, rng.uniform_range(-5.0, 5.0).floor());
            c.heavy_coords.push(Vec3::new(x, 3.0, 0.0));
            if id % 2 == 0 {
                c.heavy_coords.reverse();
            }
            let cutoff = if id % 3 == 0 { 1.0 } else { 2.0 };
            let nearest = reference
                .iter()
                .enumerate()
                .map(|(i, m)| {
                    (
                        i,
                        compute_rmsd(&m.heavy_coords, &c.heavy_coords, &metric)
                            .unwrap()
                            .rmsd_angstrom,
                    )
                })
                .min_by(|(_, a), (_, b)| a.total_cmp(b));
            // IDs are strictly increasing and encode the energy tie-break.
            let replace = if let Some((i, d)) = nearest.filter(|(_, d)| *d < cutoff) {
                Some((i, BankDecision::ReplacedNearest { rmsd_angstrom: d }))
            } else if reference.len() == 4 {
                let i = (0..4)
                    .max_by(|&i, &j| {
                        reference[i]
                            .energy
                            .search_objective
                            .total_cmp(&reference[j].energy.search_objective)
                            .then_with(|| reference[i].candidate_id.cmp(&reference[j].candidate_id))
                    })
                    .unwrap();
                Some((i, BankDecision::ReplacedWorst))
            } else {
                None
            };
            let expected = match replace {
                Some((i, decision))
                    if c.energy.search_objective < reference[i].energy.search_objective =>
                {
                    reference[i] = c.clone();
                    decision
                }
                Some(_) => BankDecision::Rejected,
                None => {
                    reference.push(c.clone());
                    BankDecision::Inserted
                }
            };
            assert_eq!(bank.offer(c, cutoff).unwrap(), expected);
            assert_eq!(bank.members(), reference.as_slice());
        }
    }
}

#[test]
fn uncompetitive_offers_preserve_rmsd_errors_even_with_a_full_bank() {
    use fd_optim::rmsd::{AutomorphismGroup, RmsdError};
    for metric in [
        RmsdMetric::DirectAtomOrder,
        RmsdMetric::SymmetryAware(AutomorphismGroup::identity(1).unwrap()),
    ] {
        let mut bank = CsaBank::new(1, metric).unwrap();
        bank.offer(cand(1, 0.0, -1.0), 2.0).unwrap();
        for x in [f64::NAN, f64::INFINITY, f64::MAX] {
            assert_eq!(
                bank.offer(cand(2, x, 9.0), 2.0),
                Err(SearchError::Rmsd(RmsdError::NonFiniteCoordinates))
            );
        }
        let mut mismatch = cand(3, 1.0, 9.0);
        mismatch.heavy_coords.clear();
        assert!(bank.offer(mismatch, 2.0).is_err());
    }
    let malformed = RmsdMetric::SymmetryAware(AutomorphismGroup {
        atom_count: 1,
        permutations: vec![vec![1]],
        exact: true,
    });
    let mut bank = CsaBank::new(1, malformed).unwrap();
    assert_eq!(
        bank.offer(cand(1, 0.0, -1.0), 2.0),
        Ok(BankDecision::Inserted)
    );
    assert!(matches!(
        bank.offer(cand(2, 1.0, 9.0), 2.0),
        Err(SearchError::Rmsd(RmsdError::InvalidAutomorphism(_)))
    ));
}
