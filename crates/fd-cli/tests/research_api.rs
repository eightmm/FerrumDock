//! Research API invariants: determinism, argv independence, no GPU fallback,
//! explicit errors, and provenance that tracks the request.

use fd_chem::{load_prepared_molecule, PreparedMolecule};
use fd_cli::research_api::{
    dock, Backend, BoxSpec, DockError, DockRequest, DockResult, MoleculeSource,
};
use fd_core::Vec3;
use fd_optim::mc_search::{OptimizerVariant, SearchStopReason};
use fd_scoring::ScoringProfileId;
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures")
        .join(name)
}

fn prepared(name: &str) -> PreparedMolecule {
    load_prepared_molecule(&fixture(name)).expect(name)
}

fn request() -> DockRequest {
    let mut r = DockRequest::new(
        MoleculeSource::Manifest(fixture("mini_receptor.fdmol")),
        MoleculeSource::Manifest(fixture("one_torsion_ligand.fdmol")),
        BoxSpec {
            center: Vec3::ZERO,
            size: Vec3::new(24.0, 24.0, 24.0),
        },
    );
    r.exhaustiveness = 3;
    r.mc_steps = 4;
    r.local_evals = 24;
    r.num_modes = 4;
    r.grid_spacing_angstrom = 0.5;
    r.seed = 11;
    r
}

/// Everything except wall times.
fn same(a: &DockResult, b: &DockResult) -> bool {
    a.poses == b.poses
        && a.stop_reason == b.stop_reason
        && a.accounting == b.accounting
        && a.provenance == b.provenance
}

#[test]
fn cpu_run_is_deterministic_and_independent_of_how_inputs_are_supplied() {
    assert_eq!(request().optimizer, OptimizerVariant::Opt00Bfgs);
    let a = dock(&request(), None).expect("dock");
    let b = dock(&request(), None).expect("dock");
    assert!(same(&a, &b));

    // Same molecules passed by value (no path, no argv): identical result.
    let mut by_value = request();
    by_value.receptor = MoleculeSource::Prepared(Box::new(prepared("mini_receptor.fdmol")));
    by_value.ligand = MoleculeSource::Prepared(Box::new(prepared("one_torsion_ligand.fdmol")));
    let c = dock(&by_value, None).expect("dock");
    assert!(same(&a, &c));

    let mut other_seed = request();
    other_seed.seed = 12;
    let d = dock(&other_seed, None).expect("dock");
    assert_ne!(a.provenance.request_digest, d.provenance.request_digest);
    assert_eq!(d.provenance.seed, 12);
}

#[test]
fn result_invariants_hold_for_a_real_cpu_search() {
    let r = dock(&request(), None).unwrap();
    assert!(matches!(
        r.stop_reason,
        SearchStopReason::Completed | SearchStopReason::EvaluationBudgetExhausted
    ));
    assert!(!r.poses.is_empty() && r.poses.len() <= 4);
    let n_atoms = prepared("one_torsion_ligand.fdmol").atoms.len();
    assert_eq!(r.poses[0].rmsd_from_best, 0.0);
    for (i, p) in r.poses.iter().enumerate() {
        assert_eq!(p.rank, i + 1);
        assert_eq!(
            p.coords.len(),
            n_atoms,
            "atom count and order are the input's"
        );
        assert!(p.coords.iter().all(|c| c.is_finite()));
        assert!(p.feasible && p.max_box_violation_angstrom <= 1e-3);
        assert!(p.score.reported_score.is_finite() && p.rmsd_from_best >= 0.0);
    }
    // Poses are ordered by search objective, best first.
    for w in r.poses.windows(2) {
        assert!(w[0].score.search_objective <= w[1].score.search_objective);
    }
    assert!(r.accounting.total_joint_evaluations > 0);
    assert!(r.timings.search_ms >= 0.0 && r.timings.grid_ms >= 0.0);
}

#[test]
fn gpu_request_never_falls_back_to_the_cpu() {
    // An ordinal no machine has: unavailable, whatever the host.
    let mut req = request();
    req.backend = Backend::Cuda { ordinal: 9999 };
    match dock(&req, None) {
        Err(DockError::BackendUnavailable { backend, reason }) => {
            assert_eq!(backend, "cuda:9999");
            assert!(!reason.is_empty());
        }
        other => panic!("expected BackendUnavailable, got {other:?}"),
    }
    // Device 0 may or may not exist; either way the answer is an explicit
    // error, never a CPU result.
    req.backend = Backend::Cuda { ordinal: 0 };
    assert!(matches!(
        dock(&req, None),
        Err(DockError::BackendUnavailable { .. } | DockError::BackendNotImplemented { .. })
    ));
    // The error text says what happened and what did not.
    let text = dock(&req, None).unwrap_err().to_string();
    assert!(text.contains("cuda:0"));
}

type RequestEdit = (&'static str, fn(&mut DockRequest));

#[test]
fn invalid_requests_fail_before_any_work_with_a_named_reason() {
    let edits: Vec<RequestEdit> = vec![
        ("exhaustiveness", |r| r.exhaustiveness = 0),
        ("mc_steps", |r| r.mc_steps = 0),
        ("local_evals", |r| r.local_evals = 1 << 21),
        ("num_modes", |r| r.num_modes = 0),
        ("evaluation_budget", |r| r.evaluation_budget = Some(0)),
        ("grid_spacing_angstrom", |r| r.grid_spacing_angstrom = 0.0),
        ("grid_spacing_angstrom", |r| {
            r.grid_spacing_angstrom = f64::NAN
        }),
        ("grid_spacing_angstrom", |r| r.grid_spacing_angstrom = -0.5),
        ("grid_spacing_angstrom", |r| r.grid_spacing_angstrom = 100.0),
        ("search box", |r| {
            r.search_box.size = Vec3::new(0.0, 5.0, 5.0)
        }),
        ("search box", |r| {
            r.search_box.size = Vec3::new(f64::NAN, 5.0, 5.0)
        }),
        ("search box", |r| {
            r.search_box.center = Vec3::new(f64::INFINITY, 0.0, 0.0)
        }),
    ];
    for (i, (field, edit)) in edits.iter().enumerate() {
        let mut r = request();
        // Missing inputs prove validation runs before they are read.
        r.receptor = MoleculeSource::Manifest(PathBuf::from("/nonexistent/receptor.fdmol"));
        edit(&mut r);
        match dock(&r, None) {
            Err(DockError::InvalidRequest(m)) => assert!(m.contains(field), "edit {i}: {m}"),
            other => panic!("edit {i} ({field}): {other:?}"),
        }
    }
}

#[test]
fn bad_inputs_are_input_errors_not_panics_or_silent_defaults() {
    let mut r = request();
    r.receptor = MoleculeSource::Manifest(PathBuf::from("/nonexistent/receptor.fdmol"));
    assert!(matches!(
        dock(&r, None),
        Err(DockError::Input {
            what: "receptor",
            ..
        })
    ));

    // A ligand supplied as the receptor is a role mismatch.
    let mut r = request();
    r.receptor = MoleculeSource::Manifest(fixture("one_torsion_ligand.fdmol"));
    assert!(matches!(
        dock(&r, None),
        Err(DockError::Input {
            what: "molecular system",
            ..
        })
    ));

    let mut r = request();
    r.ligand = MoleculeSource::Manifest(fixture("mini_receptor.fdmol"));
    assert!(matches!(
        dock(&r, None),
        Err(DockError::Input {
            what: "molecular system",
            ..
        })
    ));

    // Malformed provenance digests return Input errors rather than panicking.
    for bad_sha in ["", "abcd", "0123456789abcdef\u{00e9}"] {
        let mut bad_lig = prepared("one_torsion_ligand.fdmol");
        bad_lig.provenance.input_sha256 = bad_sha.to_string();
        let mut r = request();
        r.ligand = MoleculeSource::Prepared(Box::new(bad_lig));
        assert!(matches!(
            dock(&r, None),
            Err(DockError::Input {
                what: "ligand provenance",
                ..
            })
        ));

        let mut bad_rec = prepared("mini_receptor.fdmol");
        bad_rec.provenance.input_sha256 = bad_sha.to_string();
        let mut r = request();
        r.receptor = MoleculeSource::Prepared(Box::new(bad_rec));
        assert!(matches!(
            dock(&r, None),
            Err(DockError::Input {
                what: "receptor provenance",
                ..
            })
        ));
    }
}

#[test]
fn evaluation_budget_is_a_hard_cap_and_is_reported() {
    let mut base = request();
    base.exhaustiveness = 4;
    base.mc_steps = 20;
    base.local_evals = 40;
    let mut r = base.clone();
    r.evaluation_budget = Some(30);
    let res = dock(&r, None).expect("dock");
    assert!(res.accounting.total_joint_evaluations <= 30);
    assert_eq!(res.stop_reason, SearchStopReason::EvaluationBudgetExhausted);
    assert_ne!(
        res.provenance.request_digest,
        dock(&base, None).unwrap().provenance.request_digest
    );
}

#[test]
fn cancellation_returns_the_partial_result_with_accounting() {
    let flag = AtomicBool::new(true);
    match dock(&request(), Some(&flag)) {
        Err(DockError::Cancelled { partial }) => {
            assert!(partial.accounting.cancelled);
            assert_eq!(partial.accounting.total_joint_evaluations, 0);
            assert!(partial.poses.is_empty());
            assert_eq!(partial.stop_reason, SearchStopReason::Cancelled);
        }
        other => panic!("expected Cancelled, got {other:?}"),
    }
}

#[test]
fn a_box_the_ligand_cannot_fit_is_no_feasible_pose_not_an_empty_success() {
    let mut r = request();
    r.search_box.size = Vec3::new(0.5, 0.5, 0.5);
    match dock(&r, None) {
        Err(DockError::NoFeasiblePose { accounting }) => {
            assert!(
                accounting.total_joint_evaluations > 0,
                "work done is still reported"
            );
        }
        other => panic!("expected NoFeasiblePose, got {other:?}"),
    }
}

#[test]
fn provenance_tracks_every_result_affecting_request_field() {
    let base = dock(&request(), None).unwrap().provenance;
    assert_eq!(base.backend, "cpu");
    assert_eq!(base.scorer_profile, "vina-vina-bb64e5e2");
    assert_eq!(base.kernel_digest, None, "CPU runs have no kernel");
    assert_eq!(
        base.receptor_sha256,
        prepared("mini_receptor.fdmol").provenance.input_sha256
    );
    assert_eq!(
        base.ligand_sha256,
        prepared("one_torsion_ligand.fdmol").provenance.input_sha256
    );
    assert_eq!(base.request_digest.len(), 64);
    assert!(base
        .request_digest
        .bytes()
        .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()));

    let edits: Vec<RequestEdit> = vec![
        ("seed", |r| r.seed += 1),
        ("profile", |r| r.profile = ScoringProfileId::Vinardo),
        ("optimizer", |r| {
            r.optimizer = OptimizerVariant::Opt02CautiousLbfgs
        }),
        ("exhaustiveness", |r| r.exhaustiveness += 1),
        ("mc_steps", |r| r.mc_steps += 1),
        ("local_evals", |r| r.local_evals += 1),
        ("num_modes", |r| r.num_modes += 1),
        ("spacing", |r| r.grid_spacing_angstrom = 0.75),
        ("budget", |r| r.evaluation_budget = Some(100_000)),
        ("box center", |r| {
            r.search_box.center = Vec3::new(0.5, 0.0, 0.0)
        }),
        ("box size", |r| {
            r.search_box.size = Vec3::new(26.0, 24.0, 24.0)
        }),
    ];
    let mut seen = vec![base.request_digest.clone()];
    for (name, edit) in &edits {
        let mut r = request();
        edit(&mut r);
        let p = dock(&r, None).unwrap().provenance;
        assert!(
            !seen.contains(&p.request_digest),
            "{name} did not change the digest"
        );
        seen.push(p.request_digest);
    }
    let vinardo = {
        let mut r = request();
        r.profile = ScoringProfileId::Vinardo;
        dock(&r, None).unwrap().provenance
    };
    assert_eq!(vinardo.scorer_profile, "vinardo-vina-bb64e5e2");

    // Mutating authoritative prepared chemistry without changing input_sha256 changes request_digest.
    let mut alt_lig = prepared("one_torsion_ligand.fdmol");
    alt_lig.atoms[0].raw.partial_charge += 0.25;
    let mut r = request();
    r.ligand = MoleculeSource::Prepared(Box::new(alt_lig));
    let alt_digest = dock(&r, None).unwrap().provenance.request_digest;
    assert_ne!(alt_digest, base.request_digest);

    let mut iso_lig = prepared("one_torsion_ligand.fdmol");
    iso_lig.atoms[0].isotope = Some(13);
    let mut r = request();
    r.ligand = MoleculeSource::Prepared(Box::new(iso_lig));
    let iso_digest = dock(&r, None).unwrap().provenance.request_digest;
    assert_ne!(iso_digest, base.request_digest);
}

#[test]
fn cpu_direct_ad4_and_ferrum_minimize_same_nonidentity_start_with_strict_budgets() {
    use fd_chem::ad4::PreparedAd4;
    use fd_chem::ferrum::{FerrumFeaturePlan, PreparedFerrum, SideFeatures};
    use fd_cli::research_api::{minimize_direct, DirectMinimizeProfile as Profile, DirectScore};
    use fd_core::{Pose, UnitQuaternion};
    use fd_scoring::ad4::Ad4Profile;
    use fd_scoring::ad4_pose::Ad4Scratch;
    use fd_scoring::ferrum_interactions::InteractionFeatures;
    use fd_scoring::ferrum_pose::FerrumScratch;
    use fd_scoring::SearchBox;

    // Select the metal-free synthetic receptor fragment for the S0/S1 stratum.
    let manifest = std::fs::read_to_string(fixture("mini_receptor.fdmol")).unwrap();
    let pdbqt = std::fs::read_to_string(fixture("mini_receptor.pdbqt")).unwrap();
    let rec = fd_chem::prepare_molecule(
        &manifest
            .lines()
            .filter(|line| !line.starts_with("input_sha256 "))
            .collect::<Vec<_>>()
            .join("\n"),
        &pdbqt
            .lines()
            .filter(|line| !line.starts_with("HETATM"))
            .collect::<Vec<_>>()
            .join("\n"),
    )
    .unwrap();
    let lig = fd_chem::load_prepared_molecule(&fixture("two_torsion_ligand.fdmol")).unwrap();
    let search_box = SearchBox::new(Vec3::new(2., 1., 2.), Vec3::new(16., 16., 16.)).unwrap();
    let start = Pose {
        translation: Vec3::new(0.2, 0.4, 2.1),
        orientation: UnitQuaternion::from_rotation_vector(Vec3::new(0.3, -0.2, 0.15)).unwrap(),
        torsions: vec![0.37, -0.28],
    };
    let ad4 = PreparedAd4::new(&rec, &lig)
        .unwrap()
        .direct_evaluator(&lig, Ad4Profile::default(), search_box)
        .unwrap();
    let prepared = PreparedFerrum::new(&rec, &lig).unwrap();
    let s0 = prepared
        .pose_evaluator_s0(&lig)
        .unwrap()
        .with_search_box(search_box)
        .unwrap();
    let side = SideFeatures::confirmed(&InteractionFeatures {
        hydrophobes: vec![0],
        ..Default::default()
    });
    let features = FerrumFeaturePlan::new(&prepared, &rec, &lig, side.clone(), side).unwrap();
    let s1 = prepared
        .pose_evaluator_s1(&lig, &features)
        .unwrap()
        .with_search_box(search_box)
        .unwrap();
    let reference_eval = |profile: Profile<'_>, pose: &Pose| match profile {
        Profile::Ad4 => DirectScore::Ad4(ad4.evaluate(pose, &mut Ad4Scratch::new()).unwrap()),
        Profile::FerrumS0 => {
            DirectScore::Ferrum(s0.evaluate(pose, &mut FerrumScratch::new()).unwrap())
        }
        Profile::FerrumS1(_) => {
            DirectScore::Ferrum(s1.evaluate(pose, &mut FerrumScratch::new()).unwrap())
        }
    };
    for profile in [
        Profile::Ad4,
        Profile::FerrumS0,
        Profile::FerrumS1(&features),
    ] {
        for budget in [1, 2, 12, 64] {
            let result = minimize_direct(&rec, &lig, profile, search_box, &start, budget).unwrap();
            assert!((1..=budget).contains(&result.evaluations));
            assert_eq!(result.initial_score, reference_eval(profile, &start));
            assert_eq!(result.final_score, reference_eval(profile, &result.pose));
            assert!(
                result.final_score.search_objective() <= result.initial_score.search_objective()
            );
            let mut coords = vec![Vec3::ZERO; lig.atoms.len()];
            lig.to_kinematics()
                .unwrap()
                .apply_pose(&result.pose, &mut coords)
                .unwrap();
            assert_eq!(coords, result.coordinates);
            if budget == 1 {
                assert_eq!(result.evaluations, 1);
                assert_eq!(result.iterations, 0);
                assert_eq!(result.initial_score, result.final_score);
                assert_eq!(
                    result.termination,
                    fd_optim::Termination::MaximumEvaluations
                );
            }
            if budget == 64 {
                assert!(
                    result.final_score.search_objective() < result.initial_score.search_objective()
                );
                assert_eq!(
                    result,
                    minimize_direct(&rec, &lig, profile, search_box, &start, budget).unwrap()
                );
            }
        }
    }
    assert!(minimize_direct(&rec, &lig, Profile::Ad4, search_box, &start, 0).is_err());
    assert!(minimize_direct(
        &rec,
        &lig,
        Profile::FerrumS0,
        search_box,
        &Pose::identity(0),
        16
    )
    .is_err());
    let unknown = FerrumFeaturePlan::new(
        &prepared,
        &rec,
        &lig,
        SideFeatures::unknown(),
        SideFeatures::unknown(),
    )
    .unwrap();
    assert!(minimize_direct(
        &rec,
        &lig,
        Profile::FerrumS1(&unknown),
        search_box,
        &start,
        16
    )
    .is_err());
}
