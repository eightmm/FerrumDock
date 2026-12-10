//! #188 R2: shared finalization stage, dispositions, work accounting and
//! post-minimization reclustering.

use fd_cli::finalization::*;
use fd_cli::research_api::{dock, BoxSpec, DockRequest, MoleculeSource};
use fd_core::Vec3;
use fd_optim::rmsd::{AutomorphismGroup, GeometryCheckConfig};
use std::path::PathBuf;

const REF: &str = "vina:direct";

fn coords(x: f64) -> Vec<Vec3> {
    vec![Vec3::new(x, 0.0, 0.0), Vec3::new(x + 1.5, 0.0, 0.0)]
}

fn geom(c: &[Vec3]) -> GeometryValidation {
    validate_geometry(c, None, &[(0, 1)], None, &GeometryCheckConfig::default()).unwrap()
}

fn input(id: u64, score: f64, x: f64, disposition: RefinementDisposition) -> CandidateInput {
    let c = coords(x);
    CandidateInput {
        identity: CandidateIdentity::new(id),
        rank_reference: REF.into(),
        pre_score: score,
        pre_geometry: geom(&c),
        pre_coords: c,
        disposition,
        work: WorkSpent::default(),
        post: None,
    }
}

fn post(score: f64, x: Option<f64>) -> Option<PostRefinement> {
    let c = x.map(coords);
    Some(PostRefinement {
        score,
        geometry: c.as_deref().map(geom),
        coords: c,
    })
}

fn direct(cutoff: f64) -> ArchiveReclusterSpec {
    ArchiveReclusterSpec {
        metric: ReclusterMetric::DirectRmsd,
        rmsd_cutoff_angstrom: cutoff,
        max_modes: 9,
        energy_window: None,
    }
}

#[test]
fn every_disposition_is_recorded_with_work_including_failed_trials() {
    use RefinementDisposition as D;
    let keep = FallbackPolicy::KeepPreRefinement;
    let mut v = vec![
        input(1, -1.0, 0.0, D::NotRequested),
        input(2, -2.0, 10.0, D::Rescored),
        input(3, -3.0, 20.0, D::Minimized),
        input(4, -4.0, 30.0, D::Unchanged),
        input(
            5,
            -5.0,
            40.0,
            D::Rejected {
                reason: "box".into(),
                fallback: keep,
            },
        ),
        input(
            6,
            -6.0,
            50.0,
            D::Failed {
                reason: "nan".into(),
                fallback: FallbackPolicy::None,
            },
        ),
        input(
            7,
            -7.0,
            60.0,
            D::Truncated {
                reason: "budget".into(),
                fallback: keep,
            },
        ),
    ];
    v[1].post = post(-2.5, None);
    v[2].post = post(-3.5, Some(21.0));
    v[2].work = WorkSpent {
        accepted_evaluations: 40,
        failed_trial_evaluations: 12,
    };
    v[5].work = WorkSpent {
        accepted_evaluations: 0,
        failed_trial_evaluations: 9,
    };
    v[6].post = post(-7.5, Some(61.0));
    v[6].work = WorkSpent {
        accepted_evaluations: 5,
        failed_trial_evaluations: 3,
    };

    let (modes, archive, receipt) = finalize_candidates(&v, 10, Some(&direct(1.0))).unwrap();
    assert_eq!(archive.archived, 7);
    // Failed with no fallback has no final state and is archive-only.
    assert_eq!(modes.len(), 6);
    let rec = |id| {
        archive
            .records
            .iter()
            .find(|r| r.identity.candidate_id == id)
            .unwrap()
    };
    assert_eq!(rec(6).post_score, None);
    assert_eq!(rec(6).final_rank, None);
    assert_eq!(rec(6).work.total(), 9);
    assert_eq!(rec(5).post_score, Some(-5.0), "explicit keep-pre fallback");
    assert_eq!(
        rec(7).post_score,
        Some(-7.5),
        "truncated uses its partial state"
    );
    assert_eq!(rec(3).post_rank, Some(4));
    assert_eq!(rec(3).pre_rank, 5);
    assert_eq!(
        receipt.total_work,
        WorkSpent {
            accepted_evaluations: 45,
            failed_trial_evaluations: 24
        }
    );
    assert_eq!(receipt.extra_evaluations, 0);
    assert_eq!(receipt.dispositions.len(), 7);
    assert_eq!(receipt.rank_reference, REF);
    assert_eq!(archive.not_returned, Vec::<u64>::new());
}

#[test]
fn inconsistent_disposition_state_fails_closed() {
    use RefinementDisposition as D;
    let mut a = input(1, -1.0, 0.0, D::Minimized);
    a.post = post(-2.0, None); // minimized without coordinates
    assert!(matches!(
        finalize_candidates(&[a], 1, None),
        Err(FinalizationError::InconsistentDisposition {
            candidate_id: 1,
            ..
        })
    ));
    let mut b = input(2, -1.0, 0.0, D::NotRequested);
    b.post = post(-2.0, None);
    assert!(finalize_candidates(&[b], 1, None).is_err());
}

#[test]
fn mixed_rank_references_and_non_finite_inputs_are_rejected() {
    use RefinementDisposition as D;
    let a = input(1, -1.0, 0.0, D::NotRequested);
    let mut b = input(2, -2.0, 9.0, D::NotRequested);
    b.rank_reference = "vinardo:direct".into();
    assert!(matches!(
        finalize_candidates(&[a.clone(), b], 2, None),
        Err(FinalizationError::MixedRankReference {
            candidate_id: 2,
            ..
        })
    ));
    let nan = input(3, f64::NAN, 5.0, D::NotRequested);
    assert!(matches!(
        finalize_candidates(&[a.clone(), nan], 2, None),
        Err(FinalizationError::NonFiniteScore {
            candidate_id: 3,
            ..
        })
    ));
    let mut bad_post = input(4, -1.0, 5.0, D::Minimized);
    bad_post.post = post(f64::INFINITY, Some(6.0));
    assert!(matches!(
        finalize_candidates(&[bad_post], 1, None),
        Err(FinalizationError::NonFiniteScore {
            candidate_id: 4,
            ..
        })
    ));
    let mut bad_coords = input(5, -1.0, 5.0, D::Minimized);
    bad_coords.post = Some(PostRefinement {
        score: -1.0,
        coords: Some(vec![Vec3::new(f64::NAN, 0.0, 0.0), Vec3::ZERO]),
        geometry: None,
    });
    assert!(matches!(
        finalize_candidates(&[bad_coords], 1, None),
        Err(FinalizationError::NonFiniteCoordinates { candidate_id: 5 })
    ));
    assert!(matches!(
        finalize_candidates(&[a.clone(), a], 2, None),
        Err(FinalizationError::DuplicateCandidate(1))
    ));
    assert_eq!(
        finalize_candidates(&[], 1, None).unwrap_err(),
        FinalizationError::Empty
    );
}

#[test]
fn reclustering_uses_post_minimization_coordinates() {
    use RefinementDisposition as D;
    // Pre-refinement poses are 10 A apart; minimization moves #2 onto #1.
    let a = input(1, -5.0, 0.0, D::Minimized);
    let b = input(2, -4.0, 10.0, D::Minimized);
    let mut a = a;
    let mut b = b;
    a.post = post(-5.5, Some(0.0));
    b.post = post(-4.5, Some(0.2));
    let (modes, archive, _) =
        finalize_candidates(&[a.clone(), b.clone()], 5, Some(&direct(2.0))).unwrap();
    assert_eq!(
        modes.iter().map(|m| m.candidate_id).collect::<Vec<_>>(),
        [1]
    );
    assert_eq!(archive.archived, 2, "archive keeps the merged candidate");
    assert_eq!(archive.returned, 1);
    assert_eq!(archive.not_returned, vec![2]);

    // Without reclustering both are returned.
    let (modes, _, receipt) = finalize_candidates(&[a, b], 5, None).unwrap();
    assert_eq!(modes.len(), 2);
    assert_eq!(receipt.recluster_metric, None);
}

#[test]
fn direct_and_symmetry_metrics_pick_different_representatives() {
    use RefinementDisposition as D;
    // The second pose is the first with its two equivalent atoms swapped.
    let mut a = input(1, -5.0, 0.0, D::Minimized);
    a.post = post(-5.0, Some(0.0));
    let mut b = input(2, -4.0, 0.0, D::Minimized);
    let swapped = vec![Vec3::new(1.5, 0.0, 0.0), Vec3::new(0.0, 0.0, 0.0)];
    b.post = Some(PostRefinement {
        score: -4.0,
        geometry: Some(geom(&swapped)),
        coords: Some(swapped),
    });

    let (d, _, dr) = finalize_candidates(&[a.clone(), b.clone()], 5, Some(&direct(0.5))).unwrap();
    assert_eq!(d.len(), 2);
    assert_eq!(dr.recluster_metric, Some("direct-atom-order-rmsd"));

    let group = AutomorphismGroup {
        atom_count: 2,
        permutations: vec![vec![0, 1], vec![1, 0]],
        exact: true,
    };
    let spec = ArchiveReclusterSpec {
        metric: ReclusterMetric::SymmetryRmsd(group),
        ..direct(0.5)
    };
    let (s, arch, sr) = finalize_candidates(&[a, b], 5, Some(&spec)).unwrap();
    assert_eq!(s.len(), 1);
    assert_eq!(arch.not_returned, vec![2]);
    assert_eq!(sr.recluster_metric, Some("automorphism-exact-rmsd"));
    assert_eq!(sr.recluster_exact, Some(true));
}

#[test]
fn invalid_symmetry_group_is_rejected_not_ignored() {
    use RefinementDisposition as D;
    let a = input(1, -1.0, 0.0, D::NotRequested);
    let group = AutomorphismGroup {
        atom_count: 2,
        permutations: vec![vec![0, 0]],
        exact: true,
    };
    let spec = ArchiveReclusterSpec {
        metric: ReclusterMetric::SymmetryRmsd(group),
        ..direct(1.0)
    };
    assert!(matches!(
        finalize_candidates(&[a], 1, Some(&spec)),
        Err(FinalizationError::Recluster(_))
    ));
}

#[test]
fn infeasible_geometry_is_ranked_last_and_fallback_is_disclosed() {
    use RefinementDisposition as D;
    let clash = vec![Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.1, 0.0, 0.0)];
    let mut bad = input(1, -9.0, 0.0, D::NotRequested);
    bad.pre_geometry =
        validate_geometry(&clash, None, &[], None, &GeometryCheckConfig::default()).unwrap();
    assert!(bad.pre_geometry.steric_clash && !bad.pre_geometry.feasible());
    let good = input(2, -1.0, 9.0, D::NotRequested);
    let (modes, _, receipt) = finalize_candidates(&[bad.clone(), good], 2, None).unwrap();
    assert_eq!(
        modes.iter().map(|m| m.candidate_id).collect::<Vec<_>>(),
        [2]
    );
    assert!(!receipt.infeasible_fallback);
    let (modes, _, receipt) = finalize_candidates(&[bad], 2, None).unwrap();
    assert_eq!(modes.len(), 1);
    assert!(receipt.infeasible_fallback);
}

#[test]
fn research_api_archive_matches_returned_poses() {
    let fixture = |n: &str| {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures")
            .join(n)
    };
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
    let result = dock(&r, None).unwrap();
    let archive = result.archive.expect("archive");
    let receipt = result.finalization.expect("receipt");
    assert_eq!(archive.archived, result.poses.len());
    assert_eq!(
        receipt.dispositions,
        vec![("not-requested", result.poses.len())]
    );
    assert_eq!(receipt.total_work, WorkSpent::default());
    assert_eq!(receipt.extra_evaluations, 0);
    for pose in &result.poses {
        let rec = archive
            .records
            .iter()
            .find(|rec| rec.identity.candidate_id == pose.candidate_id)
            .expect("pose is archived");
        assert_eq!(rec.disposition, RefinementDisposition::NotRequested);
        assert_eq!(rec.pre_score, rec.post_score.unwrap());
        assert_eq!(rec.pre_rank, rec.post_rank.unwrap());
    }
    // Second run replays the same archive.
    let again = dock(&r, None).unwrap();
    assert_eq!(again.archive.unwrap(), archive);
    assert_eq!(again.finalization.unwrap(), receipt);
}
