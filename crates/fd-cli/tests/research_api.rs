//! Research API invariants: determinism, argv independence, no GPU fallback,
//! explicit errors, and provenance that tracks the request.

use fd_chem::{load_prepared_molecule, PreparedMolecule};
use fd_cli::research_api::{
    dock, dock_grid, dock_grid_with_pose_selection, Backend, BoxSpec, DockError, DockRequest,
    DockResult, MoleculeSource, PoseSelectionOptions,
};
use fd_cli::scientific_policy::{FieldOrigin, ResolvedScientificConfig};
use fd_core::Vec3;
use fd_optim::mc_search::{OptimizerVariant, SearchStopReason};
use fd_optim::rmsd::DEFAULT_RMSD_CUTOFF_ANGSTROM;
use fd_scoring::ScoringProfileId;
use std::collections::BTreeMap;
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
fn final_pose_selection_preserves_search_effort_and_records_the_request() {
    let req = request();
    let legacy = dock(&req, None).unwrap();
    let default =
        dock_grid_with_pose_selection(&req, PoseSelectionOptions::default(), None).unwrap();
    assert!(same(&legacy, &default));
    assert!(same(&dock_grid(&req, None).unwrap(), &default));
    assert_eq!(
        default.provenance.rmsd_cutoff_angstrom,
        DEFAULT_RMSD_CUTOFF_ANGSTROM
    );
    assert_eq!(default.provenance.energy_window_kcal_mol, None);
    assert!(default.poses.len() > 1);
    let options = PoseSelectionOptions {
        rmsd_cutoff_angstrom: Some(100.0),
        energy_window_kcal_mol: Some(0.0),
    };
    let selected = dock_grid_with_pose_selection(&req, options, None).unwrap();
    assert_eq!(selected.poses, default.poses[..1]);
    assert_eq!(selected.accounting, default.accounting);
    assert_eq!(selected.provenance.rmsd_cutoff_angstrom, 100.0);
    assert_eq!(selected.provenance.energy_window_kcal_mol, Some(0.0));
    assert_ne!(
        selected.provenance.request_digest,
        default.provenance.request_digest
    );

    let mut mutated = options;
    mutated.energy_window_kcal_mol = Some(-0.0);
    let negative = dock_grid_with_pose_selection(&req, mutated, None).unwrap();
    assert!(same(&selected, &negative));
    assert_eq!(
        negative
            .provenance
            .energy_window_kcal_mol
            .unwrap()
            .to_bits(),
        0
    );
}

#[test]
fn pose_selection_preserves_default_identity_and_tracks_explicit_overrides() {
    let base = request().scientific_config().unwrap();
    let builder = || ResolvedScientificConfig::builder(base.search_box);
    let omitted = builder().build().unwrap();
    let default = builder()
        .pose_selection(PoseSelectionOptions::default())
        .build()
        .unwrap();
    assert_eq!(omitted.provenance(None), default.provenance(None));
    assert_eq!(omitted.origin_summary(), default.origin_summary());
    assert_eq!(omitted.origin("rmsd_cutoff_angstrom"), None);
    assert_eq!(omitted.origin("energy_window_kcal_mol"), None);

    let mut explicit = default;
    explicit.pose_selection.rmsd_cutoff_angstrom = Some(DEFAULT_RMSD_CUTOFF_ANGSTROM);
    assert_eq!(explicit.digest(), omitted.digest());
    assert_eq!(
        explicit.origin("rmsd_cutoff_angstrom"),
        Some(FieldOrigin::Explicit)
    );
    explicit.pose_selection.rmsd_cutoff_angstrom = Some(1.25);
    assert_ne!(explicit.digest(), omitted.digest());
    explicit.pose_selection.energy_window_kcal_mol = Some(0.0);
    assert_eq!(
        explicit.origin("energy_window_kcal_mol"),
        Some(FieldOrigin::Explicit)
    );
    assert!(explicit
        .origin_summary()
        .ends_with("rmsd_cutoff_angstrom=explicit,energy_window_kcal_mol=explicit"));
    explicit.pose_selection = PoseSelectionOptions::default();
    assert_eq!(explicit.provenance(None), omitted.provenance(None));
}

#[test]
fn signed_zero_window_has_canonical_provenance_after_parsing_and_mutation() {
    let parse = |value: &str| {
        PoseSelectionOptions::parse(&BTreeMap::from([("--energy-window".into(), value.into())]))
            .unwrap()
    };
    let positive = parse("+0.0");
    let negative = parse("-0.0");
    assert_eq!(negative.energy_window_kcal_mol.unwrap().to_bits(), 0);
    let base = request().scientific_config().unwrap();
    let build = |selection| {
        ResolvedScientificConfig::builder(base.search_box)
            .pose_selection(selection)
            .build()
            .unwrap()
    };
    let expected = build(positive);
    assert_ne!(
        expected.digest(),
        build(PoseSelectionOptions::default()).digest()
    );
    assert!(expected
        .provenance(None)
        .to_json()
        .contains(r#""energy_window_kcal_mol":{"value":"0","origin":"explicit"}"#));
    let mut mutated = expected.clone();
    mutated.pose_selection.energy_window_kcal_mol = Some(-0.0);
    for cfg in [build(negative), mutated] {
        assert_eq!(cfg.pose_selection.metadata_json(), positive.metadata_json());
        assert_eq!(
            cfg.provenance(None).fields,
            expected.provenance(None).fields
        );
        assert_eq!(
            cfg.provenance(None).to_json(),
            expected.provenance(None).to_json()
        );
        assert_eq!(cfg.origin_summary(), expected.origin_summary());
        assert_eq!(cfg.digest(), expected.digest());
    }
}

#[test]
fn invalid_pose_selection_fails_before_input_and_after_mutation() {
    let mut missing = request();
    missing.ligand = MoleculeSource::Manifest(fixture("missing.fdmol"));
    let mut cfg = missing.scientific_config().unwrap();
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -1.0, -0.0, 0.0] {
        for flag in ["--rmsd-cutoff", "--energy-window"] {
            if flag == "--energy-window" && value == 0.0 {
                continue;
            }
            let values = BTreeMap::from([(flag.into(), value.to_string())]);
            assert!(PoseSelectionOptions::parse(&values).is_err());
            let mut invalid = PoseSelectionOptions::default();
            if flag == "--rmsd-cutoff" {
                invalid.rmsd_cutoff_angstrom = Some(value);
            } else {
                invalid.energy_window_kcal_mol = Some(value);
            }
            cfg.pose_selection = invalid;
            assert!(cfg.validate().is_err());
            assert!(ResolvedScientificConfig::builder(cfg.search_box)
                .pose_selection(invalid)
                .build()
                .is_err());
            assert!(matches!(
                dock_grid_with_pose_selection(&missing, invalid, None),
                Err(DockError::InvalidRequest(message)) if message.contains(flag)
            ));
        }
    }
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
fn cpu_direct_ad4_minimize_nonidentity_start_with_strict_budgets() {
    use fd_chem::ad4::PreparedAd4;
    use fd_cli::research_api::{minimize_direct, DirectMinimizeProfile as Profile, DirectScore};
    use fd_core::{Pose, UnitQuaternion};
    use fd_scoring::ad4::Ad4Profile;
    use fd_scoring::ad4_pose::Ad4Scratch;
    use fd_scoring::SearchBox;

    // Select the metal-free synthetic receptor fragment.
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
    let reference_eval = |profile: Profile, pose: &Pose| match profile {
        Profile::Ad4 => DirectScore::Ad4(ad4.evaluate(pose, &mut Ad4Scratch::new()).unwrap()),
    };
    for profile in [Profile::Ad4] {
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
    assert!(minimize_direct(&rec, &lig, Profile::Ad4, search_box, &Pose::identity(0), 16).is_err());
}
