//! WS29-B foundation: torsion-space conformers, proper aligned RMSD and the
//! isolated internal-geometry objective.
#![allow(clippy::needless_range_loop)]
use fd_core::{
    EvalError, MolecularKinematics, Objective, Pose, TorsionJoint, UnitQuaternion, Vec3,
};
use fd_optim::conformer::*;
use fd_optim::{LbfgsOptions, Termination};

fn v(x: f64, y: f64, z: f64) -> Vec3 {
    Vec3::new(x, y, z)
}

fn flat(points: &[Vec3]) -> Vec<f64> {
    points.iter().flat_map(|p| [p.x, p.y, p.z]).collect()
}

fn unflat(values: &[f64]) -> Vec<Vec3> {
    values
        .as_chunks::<3>()
        .0
        .iter()
        .map(|c| v(c[0], c[1], c[2]))
        .collect()
}

// ------------------------------------------------------------------ fixture
//
// Atoms: C0..C5 zigzag chain (0..=5), S = methyl-like substituent on the C2
// stereocenter (6), a regular five-membered ring R0..R4 attached to C5 (7..=11).
// Torsion joints (nested): C2-C3, C3-C4 and C5-R0.

fn reference() -> Vec<Vec3> {
    let (dx, dy) = (
        1.53 * 34f64.to_radians().cos(),
        1.53 * 34f64.to_radians().sin(),
    );
    let mut atoms: Vec<Vec3> = (0..6)
        .map(|i| v(i as f64 * dx, if i % 2 == 1 { dy } else { 0.0 }, 0.0))
        .collect();
    atoms.push(v(2.0 * dx, -0.55, 1.35)); // S on C2
    let b = v(34f64.to_radians().cos(), -34f64.to_radians().sin(), 0.0);
    let r0 = atoms[5] + b * 1.5;
    let radius = 1.5 / (2.0 * 36f64.to_radians().sin());
    let center = r0 + b * radius;
    let (e1, e2) = (-b, v(0.0, 0.0, 1.0));
    for k in 0..5 {
        let t = 2.0 * std::f64::consts::PI * k as f64 / 5.0;
        atoms.push(center + (e1 * t.cos() + e2 * t.sin()) * radius);
    }
    atoms
}

const BONDS: [(usize, usize); 12] = [
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (4, 5),
    (2, 6),
    (5, 7),
    (7, 8),
    (8, 9),
    (9, 10),
    (10, 11),
    (11, 7),
];

fn topology() -> MolecularTopology {
    MolecularTopology::new(12, &BONDS).unwrap()
}

fn kinematics() -> MolecularKinematics {
    let joints = vec![
        TorsionJoint {
            parent_atom: 2,
            child_atom: 3,
            moving_atoms: vec![4, 5, 7, 8, 9, 10, 11],
        },
        TorsionJoint {
            parent_atom: 3,
            child_atom: 4,
            moving_atoms: vec![5, 7, 8, 9, 10, 11],
        },
        TorsionJoint {
            parent_atom: 5,
            child_atom: 7,
            moving_atoms: vec![8, 9, 10, 11],
        },
    ];
    let reference = reference();
    let pivot = reference[2];
    MolecularKinematics::new(reference, pivot, joints).unwrap()
}

fn atoms() -> Vec<NonbondedAtom> {
    let charges = [
        0.05, -0.12, 0.2, -0.08, 0.1, -0.15, 0.18, 0.07, -0.1, 0.12, -0.06, 0.09,
    ];
    charges
        .iter()
        .enumerate()
        .map(|(i, &q)| NonbondedAtom {
            rmin_half: 1.9 + 0.02 * (i % 3) as f64,
            epsilon: 0.06 + 0.01 * (i % 4) as f64,
            charge: q,
        })
        .collect()
}

fn policy() -> NonbondedPolicy {
    NonbondedPolicy {
        vdw_14_scale: 0.5,
        electrostatic_14_scale: 0.8333,
        dielectric: 1.5,
    }
}

fn constants() -> RestraintConstants {
    RestraintConstants {
        bond_k: 300.0,
        angle_k: 60.0,
        torsion_v: 1.4,
    }
}

fn planar() -> Vec<PlanarityTerm> {
    vec![
        PlanarityTerm {
            center: 7,
            a: 5,
            b: 8,
            c: 11,
            k: 5.0,
        },
        PlanarityTerm {
            center: 2,
            a: 1,
            b: 3,
            c: 6,
            k: 2.0,
        },
    ]
}

fn chains() -> Vec<(usize, usize, usize, usize)> {
    vec![
        (1, 2, 3, 4),
        (2, 3, 4, 5),
        (3, 4, 5, 7),
        (4, 5, 7, 8),
        (7, 8, 9, 10),
    ]
}

fn model() -> GeometryModel {
    GeometryModel::restraints_from_reference(
        topology(),
        &reference(),
        atoms(),
        policy(),
        constants(),
        &chains(),
        &planar(),
    )
    .unwrap()
}

/// Deterministic displacement of every coordinate by up to `amplitude`.
fn displaced(points: &[Vec3], seed: u64, amplitude: f64) -> Vec<f64> {
    let mut state = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    flat(points)
        .into_iter()
        .map(|x| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            x + ((state >> 33) as f64 / (1u64 << 31) as f64 - 0.5) * 2.0 * amplitude
        })
        .collect()
}

fn signed_volume(c: &[Vec3]) -> f64 {
    (c[1] - c[2]).cross(c[3] - c[2]).dot(c[6] - c[2])
}

// ----------------------------------------------------------- proper alignment

fn rotate(points: &[Vec3], axis: Vec3, angle: f64) -> Vec<Vec3> {
    let q = UnitQuaternion::from_rotation_vector(axis * angle).unwrap();
    points.iter().map(|p| q.rotate_vec(*p)).collect()
}

fn det(r: &[[f64; 3]; 3]) -> f64 {
    r[0][0] * (r[1][1] * r[2][2] - r[1][2] * r[2][1])
        - r[0][1] * (r[1][0] * r[2][2] - r[1][2] * r[2][0])
        + r[0][2] * (r[1][0] * r[2][1] - r[1][1] * r[2][0])
}

#[test]
fn kabsch_removes_proper_rotation_and_translation_only() {
    let a = reference();
    let moved: Vec<Vec3> = rotate(&a, v(0.3, -0.5, 0.8), 2.1)
        .iter()
        .map(|p| *p + v(4.0, -7.0, 1.0))
        .collect();
    let alignment = kabsch_align(&a, &moved).unwrap();
    assert!(alignment.rmsd < 1e-10, "{}", alignment.rmsd);
    assert!(
        (det(&alignment.rotation) - 1.0).abs() < 1e-12,
        "proper rotation"
    );
    for i in 0..3 {
        for j in 0..3 {
            let dot: f64 = (0..3)
                .map(|k| alignment.rotation[k][i] * alignment.rotation[k][j])
                .sum();
            assert!(
                (dot - if i == j { 1.0 } else { 0.0 }).abs() < 1e-12,
                "orthonormal"
            );
        }
    }
    // A mirror image of a chiral molecule is NOT superposed onto it.
    let mirrored: Vec<Vec3> = a.iter().map(|p| v(p.x, p.y, -p.z)).collect();
    let chiral = kabsch_align(&a, &mirrored).unwrap();
    assert!(
        chiral.rmsd > 0.2,
        "reflection must not be removed: {}",
        chiral.rmsd
    );
    assert!(
        (det(&chiral.rotation) - 1.0).abs() < 1e-12,
        "still a proper rotation"
    );
    // Flat sets: their mirror image is a rotation, so the RMSD is zero.
    let flat_set: Vec<Vec3> = a[..6].to_vec();
    let flat_mirror: Vec<Vec3> = flat_set.iter().map(|p| v(p.x, -p.y, p.z)).collect();
    assert!(aligned_rmsd(&flat_set, &flat_mirror).unwrap() < 1e-10);
    // Identical input and a known displacement.
    assert!(aligned_rmsd(&a, &a).unwrap() < 1e-12);
    let line = [v(0.0, 0.0, 0.0), v(2.0, 0.0, 0.0)];
    let shifted = [v(0.0, 1.0, 0.0), v(2.0, 1.0, 0.0)];
    assert!(
        aligned_rmsd(&line, &shifted).unwrap() < 1e-12,
        "translation is removed"
    );
    let stretched = [v(0.0, 0.0, 0.0), v(3.0, 0.0, 0.0)];
    assert!((aligned_rmsd(&line, &stretched).unwrap() - 0.5).abs() < 1e-12);
}

#[test]
fn symmetry_takes_the_best_automorphism_and_validates_permutations() {
    // A symmetric three-atom set: swapping atoms 1 and 2 is an automorphism.
    let a = [v(0.0, 0.0, 0.0), v(1.0, 0.0, 0.0), v(-1.0, 0.0, 0.0)];
    let b = [v(0.0, 0.0, 0.0), v(-1.0, 0.0, 0.0), v(1.0, 0.0, 0.0)];
    let c = [v(0.0, 0.0, 0.0), v(1.0, 0.0, 0.0), v(-1.0, 0.1, 0.0)];
    let identity = vec![vec![0, 1, 2]];
    let swap = vec![vec![0, 1, 2], vec![0, 2, 1]];
    assert!(symmetry_aligned_rmsd(&a, &a, &identity).unwrap() < 1e-12);
    assert!(symmetry_aligned_rmsd(&a, &b, &swap).unwrap() < 1e-12);
    // Without the swap the end atoms exchange, and a rotation by pi does it too:
    // use a bent set so only the permutation can map it.
    let bent_a = [v(0.0, 0.0, 0.0), v(1.0, 0.5, 0.0), v(-1.0, 0.5, 0.0)];
    let bent_b = [v(0.0, 0.0, 0.0), v(-1.0, 0.5, 0.0), v(1.0, 0.5, 0.0)];
    assert!(
        aligned_rmsd(&bent_a, &bent_b).unwrap() < 1e-10,
        "a mirror in the plane is a rotation"
    );
    assert!(symmetry_aligned_rmsd(&a, &c, &swap).unwrap() > 0.0);
    assert!(symmetry_aligned_rmsd(&a, &b, &[]).is_err());
    assert!(
        symmetry_aligned_rmsd(&a, &b, &[vec![0, 1, 1]]).is_err(),
        "not a bijection"
    );
    assert!(
        symmetry_aligned_rmsd(&a, &b, &[vec![0, 1]]).is_err(),
        "wrong length"
    );
    assert!(aligned_rmsd(&a, &b[..2]).is_err());
    assert!(aligned_rmsd(&[], &[]).is_err());
    let mut nan = a;
    nan[1].x = f64::NAN;
    assert!(aligned_rmsd(&a, &nan).is_err());
}

// ---------------------------------------------------------------- sampler B01

#[test]
fn candidate_torsions_are_pure_functions_of_seed_and_index() {
    let first = candidate_torsions(7, 5, 3).unwrap();
    assert_eq!(first, candidate_torsions(7, 5, 3).unwrap());
    assert_ne!(first, candidate_torsions(7, 6, 3).unwrap());
    assert_ne!(first, candidate_torsions(8, 5, 3).unwrap());
    // A prefix of a longer torsion list is unchanged: adding torsions does not
    // reshuffle the existing ones.
    assert_eq!(&candidate_torsions(7, 5, 5).unwrap()[..3], &first[..]);
    for index in 1..200 {
        for angle in candidate_torsions(3, index, 8).unwrap() {
            assert!(angle > -std::f64::consts::PI - 1e-12 && angle <= std::f64::consts::PI + 1e-12);
        }
    }
    // Low discrepancy: every torsion visits all four quadrants in 64 samples.
    for j in 0..3 {
        let mut quadrants = [false; 4];
        for index in 1..=64 {
            let a = candidate_torsions(11, index, 3).unwrap()[j];
            quadrants
                [((a + std::f64::consts::PI) / (std::f64::consts::PI / 2.0)).min(3.999) as usize] =
                true;
        }
        assert!(quadrants.iter().all(|q| *q), "torsion {j}");
    }
    assert!(
        candidate_torsions(0, 0, 3).is_err(),
        "candidate 0 is the input"
    );
    assert!(candidate_torsions(0, 1, MAX_SAMPLED_TORSIONS + 1).is_err());
    assert!(candidate_torsions(0, 1, 0).unwrap().is_empty());
}

fn internal_signature(c: &[Vec3]) -> Vec<f64> {
    // Every bond length, every angle cosine and all ring pair distances.
    let mut sig: Vec<f64> = BONDS.iter().map(|&(a, b)| (c[a] - c[b]).norm()).collect();
    for (a, b, d) in topology().angles() {
        let (u, w) = (c[a] - c[b], c[d] - c[b]);
        sig.push(u.dot(w) / (u.norm() * w.norm()));
    }
    for i in 7..12 {
        for j in i + 1..12 {
            sig.push((c[i] - c[j]).norm());
        }
    }
    sig
}

#[test]
fn torsion_candidates_preserve_graph_ring_stereo_and_atom_order() {
    let kin = kinematics();
    let base = internal_signature(kin.reference_coords());
    let base_volume = signed_volume(kin.reference_coords());
    assert!(base_volume.abs() > 0.1, "a genuine stereocenter geometry");
    let mut moved = 0;
    for index in 1..100 {
        let pose = Pose {
            translation: Vec3::ZERO,
            orientation: UnitQuaternion::IDENTITY,
            torsions: candidate_torsions(5, index, 3).unwrap(),
        };
        let mut c = vec![Vec3::ZERO; 12];
        kin.apply_pose(&pose, &mut c).unwrap();
        assert_eq!(
            c.len(),
            kin.reference_coords().len(),
            "atom order and count"
        );
        for (a, b) in internal_signature(&c).iter().zip(&base) {
            assert!((a - b).abs() < 1e-9, "bond/angle/ring geometry changed");
        }
        assert!(
            (signed_volume(&c) - base_volume).abs() < 1e-9,
            "stereocenter inverted"
        );
        // Atoms on and before the first axis never move.
        for i in [0, 1, 2, 3, 6] {
            assert!((c[i] - kin.reference_coords()[i]).norm() < 1e-12);
        }
        if (c[5] - kin.reference_coords()[5]).norm() > 0.1 {
            moved += 1;
        }
    }
    assert!(moved > 50, "the torsions really move atoms");
}

fn config() -> ConformerConfig {
    ConformerConfig {
        seed: 21,
        max_attempts: 300,
        target_count: 12,
        rmsd_cutoff: 0.4,
        ..Default::default()
    }
}

#[test]
fn sampling_keeps_the_input_and_is_deterministic() {
    let (kin, topo, m) = (kinematics(), topology(), model());
    let a = sample_conformers(&kin, &topo, Some(&m), &config()).unwrap();
    let b = sample_conformers(&kin, &topo, Some(&m), &config()).unwrap();
    assert_eq!(a, b);
    assert!(a.report.input_retained);
    assert_eq!(
        a.conformers[0].index, 0,
        "the input conformer is kept first"
    );
    assert_eq!(a.conformers[0].coordinates, kin.reference_coords());
    assert_eq!(a.report.attempted, 300);
    assert_eq!(a.report.retained, a.conformers.len());
    assert!(a.report.retained > 1, "{:?}", a.report);
    // Pairwise diverse by the proper aligned metric, and energies recorded.
    for (i, x) in a.conformers.iter().enumerate() {
        assert!(x.energy.unwrap().is_finite());
        for y in &a.conformers[i + 1..] {
            assert!(aligned_rmsd(&x.coordinates, &y.coordinates).unwrap() >= 0.4);
        }
    }
    let other = sample_conformers(
        &kin,
        &topo,
        Some(&m),
        &ConformerConfig {
            seed: 22,
            ..config()
        },
    )
    .unwrap();
    assert_ne!(
        a.conformers, other.conformers,
        "a different seed samples differently"
    );
    // Without a model nothing has an energy and the geometry is the same set of
    // candidates, so the first retained conformer is still the input.
    let plain = sample_conformers(&kin, &topo, None, &config()).unwrap();
    assert!(plain.conformers.iter().all(|c| c.energy.is_none()));
    assert!(plain.report.input_retained);
}

#[test]
fn retention_is_independent_of_arrival_order() {
    let (kin, topo, m) = (kinematics(), topology(), model());
    let cfg = config();
    let mut candidates = Vec::new();
    for index in 0..cfg.max_attempts {
        let torsions = if index == 0 {
            vec![0.0; 3]
        } else {
            candidate_torsions(cfg.seed, index, 3).unwrap()
        };
        let pose = Pose {
            translation: Vec3::ZERO,
            orientation: UnitQuaternion::IDENTITY,
            torsions: torsions.clone(),
        };
        let mut coordinates = vec![Vec3::ZERO; 12];
        kin.apply_pose(&pose, &mut coordinates).unwrap();
        candidates.push(Candidate {
            index,
            torsions,
            coordinates,
            energy: None,
        });
    }
    let reference = retain_diverse(candidates.clone(), &topo, Some(&m), &cfg).unwrap();
    assert_eq!(
        reference,
        sample_conformers(&kin, &topo, Some(&m), &cfg).unwrap()
    );
    // Reversed and a deterministic shuffle.
    let mut reversed = candidates.clone();
    reversed.reverse();
    assert_eq!(
        retain_diverse(reversed, &topo, Some(&m), &cfg).unwrap(),
        reference
    );
    let mut shuffled = candidates.clone();
    let mut state = 99u64;
    for i in (1..shuffled.len()).rev() {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        shuffled.swap(i, (state >> 33) as usize % (i + 1));
    }
    assert_eq!(
        retain_diverse(shuffled, &topo, Some(&m), &cfg).unwrap(),
        reference
    );
    // A duplicated index is an error, not a silent double count.
    let mut twice = candidates;
    twice.push(twice[3].clone());
    assert!(retain_diverse(twice, &topo, Some(&m), &cfg).is_err());
}

#[test]
fn shortfall_duplicates_clashes_and_failures_are_accounted() {
    let (kin, topo, m) = (kinematics(), topology(), model());
    // Too few attempts for the target: an explicit shortfall, no fabricated fill.
    let small = ConformerConfig {
        max_attempts: 4,
        target_count: 50,
        ..config()
    };
    let s = sample_conformers(&kin, &topo, Some(&m), &small).unwrap();
    assert_eq!(s.report.attempted, 4);
    assert_eq!(s.report.retained + s.report.shortfall, 50);
    assert!(s.report.shortfall > 0);
    assert_eq!(s.report.termination, SamplingTermination::AttemptsExhausted);
    assert_eq!(
        s.report.accounted(),
        s.report.attempted,
        "every candidate has exactly one fate"
    );
    // A target that is reached.
    let reached = sample_conformers(
        &kin,
        &topo,
        None,
        &ConformerConfig {
            target_count: 3,
            ..config()
        },
    )
    .unwrap();
    assert_eq!(
        reached.report.termination,
        SamplingTermination::TargetReached
    );
    assert_eq!((reached.report.retained, reached.report.shortfall), (3, 0));
    assert!(
        reached.report.skipped_after_target > 0,
        "unprocessed candidates are counted"
    );
    assert_eq!(reached.report.accounted(), reached.report.attempted);
    // A huge RMSD cutoff keeps only the input; everything else is a duplicate.
    let one = sample_conformers(
        &kin,
        &topo,
        None,
        &ConformerConfig {
            rmsd_cutoff: 1e3,
            ..config()
        },
    )
    .unwrap();
    assert_eq!(one.report.retained, 1);
    // Everything else is either a duplicate or an invalid (clashing) candidate.
    assert_eq!(one.report.duplicates + one.report.invalid_clash, 299);
    assert!(one.report.duplicates > 200);
    // Nothing is valid when the clash distance is absurd; the input is not
    // kept either (no "preserve input if invalid").
    let clash = sample_conformers(
        &kin,
        &topo,
        None,
        &ConformerConfig {
            min_nonbonded_distance: 50.0,
            ..config()
        },
    )
    .unwrap();
    assert_eq!(clash.report.retained, 0);
    assert_eq!(clash.report.invalid_clash, 300);
    assert!(!clash.report.input_retained);
    assert_eq!(clash.report.shortfall, 12);
    // Candidates without geometry count as non-finite.
    let broken = vec![
        Candidate {
            index: 0,
            torsions: vec![],
            coordinates: Vec::new(),
            energy: None,
        },
        Candidate {
            index: 1,
            torsions: vec![],
            coordinates: vec![v(f64::NAN, 0.0, 0.0); 12],
            energy: None,
        },
    ];
    let r = retain_diverse(broken, &topo, None, &config()).unwrap();
    assert_eq!((r.report.invalid_non_finite, r.report.retained), (2, 0));
    // An energy window of zero keeps only the best valid candidate(s).
    let windowed = sample_conformers(
        &kin,
        &topo,
        Some(&m),
        &ConformerConfig {
            energy_window: Some(0.0),
            ..config()
        },
    )
    .unwrap();
    let best = windowed
        .conformers
        .iter()
        .map(|c| c.energy.unwrap())
        .fold(f64::INFINITY, f64::min);
    assert!(windowed
        .conformers
        .iter()
        .all(|c| c.energy.unwrap() <= best + 1e-12));
    assert!(windowed.report.rejected_energy > 0);
}

#[test]
fn configuration_and_shape_errors_are_rejected() {
    let (kin, topo, m) = (kinematics(), topology(), model());
    let bad = |c: ConformerConfig| assert!(sample_conformers(&kin, &topo, Some(&m), &c).is_err());
    bad(ConformerConfig {
        max_attempts: 0,
        ..config()
    });
    bad(ConformerConfig {
        target_count: 0,
        ..config()
    });
    bad(ConformerConfig {
        rmsd_cutoff: 0.0,
        ..config()
    });
    bad(ConformerConfig {
        rmsd_cutoff: f64::NAN,
        ..config()
    });
    bad(ConformerConfig {
        min_nonbonded_distance: -1.0,
        ..config()
    });
    bad(ConformerConfig {
        energy_window: Some(-1.0),
        ..config()
    });
    bad(ConformerConfig {
        rmsd_atoms: Some(vec![99]),
        ..config()
    });
    bad(ConformerConfig {
        rmsd_atoms: Some(vec![]),
        ..config()
    });
    assert!(sample_conformers(
        &kin,
        &topo,
        None,
        &ConformerConfig {
            energy_window: Some(1.0),
            ..config()
        }
    )
    .is_err());
    let small = MolecularTopology::new(5, &[(0, 1)]).unwrap();
    assert!(sample_conformers(&kin, &small, None, &config()).is_err());
    // A heavy-atom subset with its own symmetry indices.
    let heavy = ConformerConfig {
        rmsd_atoms: Some((0..6).collect()),
        symmetry: vec![(0..6).collect()],
        ..config()
    };
    assert!(
        sample_conformers(&kin, &topo, None, &heavy)
            .unwrap()
            .report
            .retained
            >= 1
    );
}

// ----------------------------------------------------- topology and model B02

#[test]
fn topology_rejects_bad_graphs_and_derives_angles_and_distances() {
    let t = topology();
    assert_eq!(t.atom_count(), 12);
    assert_eq!(t.bonds().len(), 12);
    assert_eq!(t.neighbors(2), &[1, 3, 6]);
    // 11 chain/ring-attachment angles on the tree part plus the ring and branch.
    let angles = t.angles();
    assert!(
        angles.contains(&(1, 2, 3)) && angles.contains(&(1, 2, 6)) && angles.contains(&(8, 7, 11))
    );
    let d = t.distances();
    assert_eq!(
        (d[0][1], d[0][2], d[0][3], d[0][4]),
        (Some(1), Some(2), Some(3), Some(4))
    );
    assert_eq!(d[8][11], Some(2), "ring closure shortens the path");
    assert!(MolecularTopology::new(0, &[]).is_err());
    assert!(MolecularTopology::new(MAX_MODEL_ATOMS + 1, &[]).is_err());
    assert!(MolecularTopology::new(3, &[(0, 3)]).is_err());
    assert!(MolecularTopology::new(3, &[(1, 1)]).is_err());
    assert!(MolecularTopology::new(3, &[(0, 1), (1, 0)]).is_err());
    let split = MolecularTopology::new(3, &[(0, 1)]).unwrap();
    assert_eq!(
        split.distances()[0][2],
        None,
        "disconnected atoms have no path"
    );
}

#[test]
fn exclusions_and_scaling_follow_the_bond_graph() {
    let m = model();
    let t = topology();
    let d = t.distances();
    let mut expected = 0;
    for a in 0..12 {
        for b in a + 1..12 {
            let scales = m.pair_scales(a, b);
            match d[a][b] {
                Some(1 | 2) => assert!(scales.is_none(), "1-2/1-3 pair {a}-{b} must be excluded"),
                Some(3) => {
                    assert_eq!(scales, Some((0.5, 0.8333)), "1-4 pair {a}-{b}");
                    expected += 1;
                }
                _ => {
                    assert_eq!(scales, Some((1.0, 1.0)), "pair {a}-{b} is full strength");
                    expected += 1;
                }
            }
        }
    }
    assert_eq!(m.pair_count(), expected);
    assert_eq!(
        m.pair_scales(3, 1),
        m.pair_scales(1, 3),
        "order does not matter"
    );
}

#[test]
fn dihedral_has_the_documented_sign() {
    // Looking down b->c (the +z axis from b), a on +x and d on +y: d is
    // counterclockwise from a seen from +z, which is the positive IUPAC sense
    // when viewed from c towards b ... the test fixes the convention used here.
    let (a, b, c) = (v(1.0, 0.0, 0.0), v(0.0, 0.0, 0.0), v(0.0, 0.0, 1.0));
    let cis = dihedral(a, b, c, v(1.0, 0.0, 1.0)).unwrap();
    let trans = dihedral(a, b, c, v(-1.0, 0.0, 1.0)).unwrap();
    let quarter = dihedral(a, b, c, v(0.0, 1.0, 1.0)).unwrap();
    let other = dihedral(a, b, c, v(0.0, -1.0, 1.0)).unwrap();
    assert!(cis.abs() < 1e-12);
    assert!((trans.abs() - std::f64::consts::PI).abs() < 1e-12);
    assert!((quarter.abs() - std::f64::consts::FRAC_PI_2).abs() < 1e-12);
    assert!(
        (quarter + other).abs() < 1e-12,
        "mirror images have opposite signs"
    );
    assert!(
        quarter > 0.0,
        "IUPAC: a clockwise turn a->d seen from b towards c is positive"
    );
    assert!(dihedral(a, b, b, c).is_err() && dihedral(a, b, c, c).is_err());
}

fn fd_check(analytic: &[f64], energy: &dyn Fn(&[f64]) -> f64, point: &[f64], what: &str) -> f64 {
    let h = 1e-6;
    let mut worst: f64 = 0.0;
    for i in 0..point.len() {
        let mut plus = point.to_vec();
        plus[i] += h;
        let mut minus = point.to_vec();
        minus[i] -= h;
        let numeric = (energy(&plus) - energy(&minus)) / (2.0 * h);
        let error = (analytic[i] - numeric).abs();
        worst = worst.max(error);
        assert!(
            error <= 1e-6 * (1.0 + analytic[i].abs().max(numeric.abs())),
            "{what}: coordinate {i}: {} vs {numeric}",
            analytic[i]
        );
    }
    worst
}

#[test]
fn every_term_gradient_matches_finite_differences() {
    let m = model();
    let r = reference();
    let mut worst: f64 = 0.0;
    for seed in 1..=4 {
        let point = displaced(&r, seed, 0.12);
        let mut g = ComponentGradients::default();
        let terms = m.evaluate_terms(&point, Some(&mut g)).unwrap();
        // Every term is active, otherwise its check would be vacuous.
        for (name, value) in [
            ("bond", terms.bond),
            ("angle", terms.angle),
            ("torsion", terms.torsion),
            ("planarity", terms.planarity),
            ("vdw", terms.vdw),
            ("electrostatic", terms.electrostatic),
        ] {
            assert!(value.abs() > 1e-4, "{name} term is inactive: {value}");
        }
        type Picked<'a> = (&'a str, fn(&ModelTerms) -> f64, &'a Vec<f64>);
        let pick: [Picked; 6] = [
            ("bond", |t| t.bond, &g.bond),
            ("angle", |t| t.angle, &g.angle),
            ("torsion", |t| t.torsion, &g.torsion),
            ("planarity", |t| t.planarity, &g.planarity),
            ("vdw", |t| t.vdw, &g.vdw),
            ("electrostatic", |t| t.electrostatic, &g.electrostatic),
        ];
        for (name, term, gradient) in pick {
            assert!(
                gradient.iter().any(|x| x.abs() > 1e-6),
                "{name} gradient is zero"
            );
            let energy = |p: &[f64]| term(&m.evaluate_terms(p, None).unwrap());
            worst = worst.max(fd_check(gradient, &energy, &point, name));
        }
        // The aggregate through the optimizer-facing trait.
        let mut total = vec![0.0; 36];
        let e = m.evaluate(&point, &mut total).unwrap();
        assert!((e - terms.total()).abs() < 1e-12);
        let energy = |p: &[f64]| m.evaluate_terms(p, None).unwrap().total();
        worst = worst.max(fd_check(&total, &energy, &point, "total"));
    }
    println!("worst term/aggregate FD error {worst:e}");
    assert!(worst < 1e-5);
}

#[test]
fn single_terms_match_finite_differences_with_nontrivial_parameters() {
    // Periodicity 3 with a phase, and a single planarity restraint, on a
    // four-atom chain whose terms are isolated from all others.
    let topo = MolecularTopology::new(5, &[(0, 1), (1, 2), (2, 3), (1, 4)]).unwrap();
    let pts = [
        v(1.2, 0.3, -0.1),
        v(0.0, 0.0, 0.0),
        v(0.3, 1.4, 0.2),
        v(1.5, 2.0, 0.9),
        v(-1.1, -0.4, 0.5),
    ];
    let carbon = NonbondedAtom {
        rmin_half: 1.9,
        epsilon: 0.0,
        charge: 0.0,
    };
    let bonds = topo
        .bonds()
        .iter()
        .map(|&(a, b)| BondTerm {
            a,
            b,
            r0: 1.4,
            k: 100.0,
        })
        .collect();
    let angles = topo
        .angles()
        .into_iter()
        .map(|(a, b, c)| AngleTerm {
            a,
            b,
            c,
            theta0: 2.0,
            k: 30.0,
        })
        .collect();
    let torsions = vec![TorsionTerm {
        a: 0,
        b: 1,
        c: 2,
        d: 3,
        periodicity: 3,
        phase: 0.7,
        v: 2.2,
    }];
    let planarity = vec![PlanarityTerm {
        center: 1,
        a: 0,
        b: 2,
        c: 4,
        k: 4.0,
    }];
    let m = GeometryModel::new(
        topo,
        vec![carbon; 5],
        NonbondedPolicy {
            vdw_14_scale: 1.0,
            electrostatic_14_scale: 1.0,
            dielectric: 1.0,
        },
        bonds,
        angles,
        torsions,
        planarity,
    )
    .unwrap();
    let point = flat(&pts);
    let mut g = ComponentGradients::default();
    let terms = m.evaluate_terms(&point, Some(&mut g)).unwrap();
    assert!(terms.torsion != 0.0 && terms.planarity > 0.0);
    for (name, gradient, term) in [
        (
            "torsion",
            &g.torsion,
            (|t: &ModelTerms| t.torsion) as fn(&ModelTerms) -> f64,
        ),
        ("planarity", &g.planarity, |t| t.planarity),
        ("angle", &g.angle, |t| t.angle),
        ("bond", &g.bond, |t| t.bond),
    ] {
        let energy = |p: &[f64]| term(&m.evaluate_terms(p, None).unwrap());
        fd_check(gradient, &energy, &point, name);
    }
    // Known value: a restraint at its minimum has zero torsion energy.
    let t = TorsionTerm {
        a: 0,
        b: 1,
        c: 2,
        d: 3,
        periodicity: 1,
        phase: 0.0,
        v: 2.0,
    };
    let phi = dihedral(pts[0], pts[1], pts[2], pts[3]).unwrap();
    let expected = 0.5 * t.v * (1.0 + (phi - 0.0).cos());
    let single = GeometryModel::new(
        MolecularTopology::new(4, &[(0, 1), (1, 2), (2, 3)]).unwrap(),
        vec![carbon; 4],
        NonbondedPolicy {
            vdw_14_scale: 1.0,
            electrostatic_14_scale: 1.0,
            dielectric: 1.0,
        },
        [(0, 1), (1, 2), (2, 3)]
            .iter()
            .map(|&(a, b)| BondTerm {
                a,
                b,
                r0: 1.0,
                k: 1.0,
            })
            .collect(),
        [(0, 1, 2), (1, 2, 3)]
            .iter()
            .map(|&(a, b, c)| AngleTerm {
                a,
                b,
                c,
                theta0: 2.0,
                k: 1.0,
            })
            .collect(),
        vec![t],
        vec![],
    )
    .unwrap();
    let terms = single.evaluate_terms(&flat(&pts[..4]), None).unwrap();
    assert!((terms.torsion - expected).abs() < 1e-12);
}

#[test]
fn nonbonded_terms_have_closed_forms() {
    // Two atoms three bonds apart are 1-4 (scaled); the same atoms in a graph
    // with a longer path are full strength.
    let carbon = NonbondedAtom {
        rmin_half: 1.5,
        epsilon: 0.2,
        charge: 0.5,
    };
    let policy = NonbondedPolicy {
        vdw_14_scale: 0.5,
        electrostatic_14_scale: 0.25,
        dielectric: 2.0,
    };
    let build = |n: usize, bonds: &[(usize, usize)]| {
        let topo = MolecularTopology::new(n, bonds).unwrap();
        let b = topo
            .bonds()
            .iter()
            .map(|&(a, b)| BondTerm {
                a,
                b,
                r0: 1.5,
                k: 1.0,
            })
            .collect();
        let a = topo
            .angles()
            .into_iter()
            .map(|(a, b, c)| AngleTerm {
                a,
                b,
                c,
                theta0: 2.0,
                k: 1.0,
            })
            .collect();
        GeometryModel::new(topo, vec![carbon; n], policy, b, a, vec![], vec![]).unwrap()
    };
    let r = 3.1;
    let pts = [
        v(0.0, 0.0, 0.0),
        v(1.5, 0.0, 0.0),
        v(2.0, 1.4, 0.0),
        v(r, 2.0, 0.0),
    ];
    let d03 = (pts[3] - pts[0]).norm();
    let near = build(4, &[(0, 1), (1, 2), (2, 3)]);
    let t = near.evaluate_terms(&flat(&pts), None).unwrap();
    let s6 = (3.0 / d03).powi(6);
    assert!((t.vdw - 0.2 * 0.5 * (s6 * s6 - 2.0 * s6)).abs() < 1e-12);
    let coulomb = COULOMB_KCAL_ANGSTROM * 0.25 * 0.25 / 2.0 / d03 * 1.0;
    assert!(
        (t.electrostatic - coulomb * 1.0).abs() < 1e-9,
        "{} vs {}",
        t.electrostatic,
        coulomb
    );
    // 1-2 and 1-3 pairs contribute nothing: only the 0-3 pair appears.
    assert_eq!(near.pair_count(), 1);
    // Disconnected atoms are full strength.
    let apart = build(4, &[(0, 1), (2, 3)]);
    let t = apart.evaluate_terms(&flat(&pts), None).unwrap();
    assert!(t.vdw.abs() > 0.0 && apart.pair_count() == 4);
}

#[test]
fn gauge_and_rigid_invariance() {
    let m = model();
    let r = reference();
    let point = displaced(&r, 9, 0.1);
    let mut g = vec![0.0; 36];
    let e = m.evaluate(&point, &mut g).unwrap();
    let (force, torque) = gauge_residual(&point, &g);
    assert!(
        force < 1e-9 && torque < 1e-9,
        "null modes: {force:e} {torque:e}"
    );
    // Rigid motion leaves the energy unchanged.
    let moved: Vec<f64> = flat(
        &rotate(&unflat(&point), v(0.2, 0.9, -0.4), 1.3)
            .iter()
            .map(|p| *p + v(5.0, -2.0, 3.0))
            .collect::<Vec<_>>(),
    );
    let mut g2 = vec![0.0; 36];
    let e2 = m.evaluate(&moved, &mut g2).unwrap();
    assert!((e - e2).abs() < 1e-9 * (1.0 + e.abs()));
    // The reference has zero bonded restraint energy.
    let t = m.evaluate_terms(&flat(&r), None).unwrap();
    assert!(t.bond.abs() < 1e-20 && t.angle.abs() < 1e-18 && t.torsion.abs() < 1e-18);
    assert!(t.planarity >= 0.0);
}

#[test]
fn minimization_relaxes_without_drifting_and_reports_truncation() {
    // With the non-bonded terms off, the reference is the exact minimum.
    let silent: Vec<NonbondedAtom> = atoms()
        .iter()
        .map(|a| NonbondedAtom {
            epsilon: 0.0,
            charge: 0.0,
            ..*a
        })
        .collect();
    let m = GeometryModel::restraints_from_reference(
        topology(),
        &reference(),
        silent,
        policy(),
        constants(),
        &chains(),
        &[PlanarityTerm {
            center: 7,
            a: 5,
            b: 8,
            c: 11,
            k: 5.0,
        }],
    )
    .unwrap();
    let start = unflat(&displaced(&reference(), 3, 0.08));
    let options = LbfgsOptions {
        max_iterations: 2000,
        max_evaluations: 40000,
        gradient_tolerance: 1e-7,
        ..Default::default()
    };
    let min = minimize_geometry(&m, &start, &options).unwrap();
    assert_eq!(min.termination, Termination::GradientConverged);
    assert!(min.energy < 1e-9, "{}", min.energy);
    assert!(
        min.centroid_drift < 1e-8,
        "no translation null-mode drift: {}",
        min.centroid_drift
    );
    // Restored bonded geometry. The model restrains no torsion about C0-C1,
    // about the substituent S or inside the ring beyond one dihedral, so those
    // degrees of freedom are free (a restraint model is not a rigid template):
    // compare the atoms whose placement the restraints do fix.
    let relaxed = unflat(&min.coordinates);
    for (a, b) in BONDS {
        let expected = (reference()[a] - reference()[b]).norm();
        assert!(
            ((relaxed[a] - relaxed[b]).norm() - expected).abs() < 1e-4,
            "bond {a}-{b}"
        );
    }
    let fixed = [1, 2, 3, 4, 5, 7];
    let pick = |c: &[Vec3]| fixed.iter().map(|&i| c[i]).collect::<Vec<_>>();
    assert!(aligned_rmsd(&pick(&reference()), &pick(&relaxed)).unwrap() < 1e-3);
    // A tiny budget is a reported truncation, not a hidden success.
    let tight = LbfgsOptions {
        max_iterations: 2,
        ..options.clone()
    };
    let truncated = minimize_geometry(&m, &start, &tight).unwrap();
    assert_eq!(truncated.termination, Termination::MaximumIterations);
    // The full model (non-bonded included) lowers the energy from a displaced start.
    let full = model();
    let before = full.evaluate_terms(&flat(&start), None).unwrap().total();
    let after = minimize_geometry(&full, &start, &options).unwrap();
    assert!(after.energy < before);
    assert!(minimize_geometry(&full, &start[..3], &options).is_err());
}

#[test]
fn missing_parameters_and_invalid_terms_fail_closed() {
    let topo = || MolecularTopology::new(3, &[(0, 1), (1, 2)]).unwrap();
    let atom = NonbondedAtom {
        rmin_half: 1.9,
        epsilon: 0.1,
        charge: 0.0,
    };
    let pol = NonbondedPolicy {
        vdw_14_scale: 0.5,
        electrostatic_14_scale: 0.5,
        dielectric: 1.0,
    };
    let bond = |a, b| BondTerm {
        a,
        b,
        r0: 1.5,
        k: 100.0,
    };
    let angle = AngleTerm {
        a: 0,
        b: 1,
        c: 2,
        theta0: 2.0,
        k: 50.0,
    };
    let ok = |bonds: Vec<BondTerm>, angles: Vec<AngleTerm>| {
        GeometryModel::new(topo(), vec![atom; 3], pol, bonds, angles, vec![], vec![])
    };
    ok(vec![bond(0, 1), bond(1, 2)], vec![angle]).unwrap();
    assert!(matches!(
        ok(vec![bond(0, 1)], vec![angle]),
        Err(ConformerError::MissingParameter(_))
    ));
    assert!(matches!(
        ok(vec![bond(0, 1), bond(1, 2)], vec![]),
        Err(ConformerError::MissingParameter(_))
    ));
    assert!(
        ok(vec![bond(0, 1), bond(1, 2), bond(0, 2)], vec![angle]).is_err(),
        "unbonded atoms"
    );
    assert!(
        ok(vec![bond(0, 1), bond(1, 0), bond(1, 2)], vec![angle]).is_err(),
        "duplicate"
    );
    assert!(ok(
        vec![
            BondTerm {
                k: f64::NAN,
                ..bond(0, 1)
            },
            bond(1, 2)
        ],
        vec![angle]
    )
    .is_err());
    assert!(ok(
        vec![
            BondTerm {
                r0: 0.0,
                ..bond(0, 1)
            },
            bond(1, 2)
        ],
        vec![angle]
    )
    .is_err());
    assert!(ok(
        vec![bond(0, 1), bond(1, 2)],
        vec![AngleTerm {
            theta0: 3.2,
            ..angle
        }]
    )
    .is_err());
    assert!(ok(
        vec![bond(0, 1), bond(1, 2)],
        vec![AngleTerm { k: -1.0, ..angle }]
    )
    .is_err());
    let build = |atoms: Vec<NonbondedAtom>, pol: NonbondedPolicy| {
        GeometryModel::new(
            topo(),
            atoms,
            pol,
            vec![bond(0, 1), bond(1, 2)],
            vec![angle],
            vec![],
            vec![],
        )
    };
    assert!(
        build(vec![atom; 2], pol).is_err(),
        "one parameter set per atom"
    );
    assert!(build(
        vec![
            NonbondedAtom {
                charge: f64::INFINITY,
                ..atom
            };
            3
        ],
        pol
    )
    .is_err());
    assert!(build(
        vec![
            NonbondedAtom {
                epsilon: -0.1,
                ..atom
            };
            3
        ],
        pol
    )
    .is_err());
    assert!(build(
        vec![
            NonbondedAtom {
                rmin_half: 0.0,
                ..atom
            };
            3
        ],
        pol
    )
    .is_err());
    assert!(build(
        vec![atom; 3],
        NonbondedPolicy {
            vdw_14_scale: 1.5,
            ..pol
        }
    )
    .is_err());
    assert!(build(
        vec![atom; 3],
        NonbondedPolicy {
            dielectric: 0.0,
            ..pol
        }
    )
    .is_err());
    let with = |t: Vec<TorsionTerm>, p: Vec<PlanarityTerm>| {
        GeometryModel::new(
            topo(),
            vec![atom; 3],
            pol,
            vec![bond(0, 1), bond(1, 2)],
            vec![angle],
            t,
            p,
        )
    };
    assert!(with(
        vec![TorsionTerm {
            a: 0,
            b: 1,
            c: 2,
            d: 0,
            periodicity: 1,
            phase: 0.0,
            v: 1.0
        }],
        vec![]
    )
    .is_err());
    assert!(with(
        vec![TorsionTerm {
            a: 0,
            b: 1,
            c: 2,
            d: 9,
            periodicity: 1,
            phase: 0.0,
            v: 1.0
        }],
        vec![]
    )
    .is_err());
    assert!(with(
        vec![],
        vec![PlanarityTerm {
            center: 0,
            a: 1,
            b: 1,
            c: 2,
            k: 1.0
        }]
    )
    .is_err());
    // A reference geometry of the wrong size or with a non-finite entry.
    let t = topology();
    let r = reference();
    let build_ref = |reference: &[Vec3]| {
        GeometryModel::restraints_from_reference(
            t.clone(),
            reference,
            atoms(),
            policy(),
            constants(),
            &[],
            &[],
        )
    };
    assert!(build_ref(&r[..11]).is_err());
    let mut nan = r.clone();
    nan[3].y = f64::NAN;
    assert!(build_ref(&nan).is_err());
    assert!(GeometryModel::restraints_from_reference(
        t,
        &r,
        atoms(),
        policy(),
        RestraintConstants {
            bond_k: 0.0,
            ..constants()
        },
        &[],
        &[]
    )
    .is_err());
}

#[test]
fn singular_and_nonfinite_geometries_are_errors_not_clamps() {
    let m = model();
    let good = flat(&reference());
    let mut grad = vec![0.0; 36];
    m.evaluate(&good, &mut grad).unwrap();
    assert!(matches!(
        m.evaluate(&good[..35], &mut grad),
        Err(EvalError::Dimension { .. })
    ));
    let mut nan = good.clone();
    nan[4] = f64::NAN;
    assert!(m.evaluate(&nan, &mut grad).is_err());
    // Coincident bonded atoms.
    let mut c = unflat(&good);
    c[1] = c[0];
    assert!(matches!(
        m.evaluate_terms(&flat(&c), None),
        Err(EvalError::SingularGeometry(_))
    ));
    // Coincident non-bonded atoms (1-5 pair), with the bonded neighbors intact.
    let mut c = unflat(&good);
    c[5] = c[0] + v(1e-12, 0.0, 0.0);
    assert!(matches!(
        m.evaluate_terms(&flat(&c), None),
        Err(EvalError::SingularGeometry(_))
    ));
    // A collinear angle (C0, C1, C2 on one line).
    let mut c = unflat(&good);
    c[2] = c[1] + (c[1] - c[0]);
    assert!(matches!(
        m.evaluate_terms(&flat(&c), None),
        Err(EvalError::SingularGeometry(_))
    ));
    // A degenerate dihedral axis and a degenerate plane, in isolation.
    let topo = MolecularTopology::new(4, &[(0, 1), (1, 2), (2, 3)]).unwrap();
    let atom = NonbondedAtom {
        rmin_half: 1.9,
        epsilon: 0.0,
        charge: 0.0,
    };
    let pol = NonbondedPolicy {
        vdw_14_scale: 1.0,
        electrostatic_14_scale: 1.0,
        dielectric: 1.0,
    };
    let mk = |torsions: Vec<TorsionTerm>, planarity: Vec<PlanarityTerm>| {
        GeometryModel::new(
            topo.clone(),
            vec![atom; 4],
            pol,
            [(0, 1), (1, 2), (2, 3)]
                .iter()
                .map(|&(a, b)| BondTerm {
                    a,
                    b,
                    r0: 1.0,
                    k: 1.0,
                })
                .collect(),
            [(0, 1, 2), (1, 2, 3)]
                .iter()
                .map(|&(a, b, c)| AngleTerm {
                    a,
                    b,
                    c,
                    theta0: 2.0,
                    k: 1.0,
                })
                .collect(),
            torsions,
            planarity,
        )
        .unwrap()
    };
    let torsion = mk(
        vec![TorsionTerm {
            a: 0,
            b: 1,
            c: 2,
            d: 3,
            periodicity: 2,
            phase: 0.0,
            v: 1.0,
        }],
        vec![],
    );
    // Atoms 0, 1, 2 on one line: the dihedral axis is degenerate.
    let on_line = [
        v(0.0, 0.0, 0.0),
        v(1.0, 0.0, 0.0),
        v(2.0, 0.0, 0.0),
        v(2.5, 1.0, 0.0),
    ];
    assert!(torsion.evaluate_terms(&flat(&on_line), None).is_err());
    let plane = mk(
        vec![],
        vec![PlanarityTerm {
            center: 3,
            a: 0,
            b: 1,
            c: 2,
            k: 1.0,
        }],
    );
    assert!(
        plane.evaluate_terms(&flat(&on_line), None).is_err(),
        "three collinear plane atoms"
    );
}

// ------------------------------------------------- review regressions (WS29-B)

fn candidates_for(cfg: &ConformerConfig) -> Vec<Candidate> {
    let kin = kinematics();
    (0..cfg.max_attempts)
        .map(|index| {
            let torsions = if index == 0 {
                vec![0.0; 3]
            } else {
                candidate_torsions(cfg.seed, index, 3).unwrap()
            };
            let pose = Pose {
                translation: Vec3::ZERO,
                orientation: UnitQuaternion::IDENTITY,
                torsions: torsions.clone(),
            };
            let mut coordinates = vec![Vec3::ZERO; 12];
            kin.apply_pose(&pose, &mut coordinates).unwrap();
            Candidate {
                index,
                torsions,
                coordinates,
                energy: None,
            }
        })
        .collect()
}

#[test]
fn joints_must_be_acyclic_bridges_of_the_topology() {
    let topo = topology();
    validate_joints(&kinematics(), &topo).unwrap();
    let with_joint = |j: TorsionJoint| {
        let reference = reference();
        let pivot = reference[2];
        MolecularKinematics::new(reference, pivot, vec![j]).unwrap()
    };
    let rejected = |j: TorsionJoint| {
        let kin = with_joint(j);
        assert!(validate_joints(&kin, &topo).is_err());
        assert!(sample_conformers(&kin, &topo, None, &config()).is_err());
    };
    // A ring bond: rotating the rest of the ring stretches the closing bond.
    rejected(TorsionJoint {
        parent_atom: 7,
        child_atom: 8,
        moving_atoms: vec![9, 10, 11],
    });
    // A pair that is not a bond of the graph.
    rejected(TorsionJoint {
        parent_atom: 2,
        child_atom: 4,
        moving_atoms: vec![5, 7, 8, 9, 10, 11],
    });
    // An incomplete moving set cuts the C4-C5 bond.
    rejected(TorsionJoint {
        parent_atom: 2,
        child_atom: 3,
        moving_atoms: vec![4],
    });
    // A moving set that also drags an atom bonded to the fixed side.
    rejected(TorsionJoint {
        parent_atom: 2,
        child_atom: 3,
        moving_atoms: vec![4, 5, 6, 7, 8, 9, 10, 11],
    });
    // A bridge that moves nothing but its (on-axis) child is still a bridge only
    // when the child has no other neighbor.
    rejected(TorsionJoint {
        parent_atom: 1,
        child_atom: 2,
        moving_atoms: vec![],
    });
    // Out-of-range atoms are errors, not panics.
    let kin = with_joint(TorsionJoint {
        parent_atom: 2,
        child_atom: 3,
        moving_atoms: vec![4, 5, 7, 8, 9, 10, 11],
    });
    let small = MolecularTopology::new(5, &[(2, 3)]).unwrap();
    assert!(validate_joints(&kin, &small).is_err());
}

fn other_graph_model() -> GeometryModel {
    // Same atoms, but without the ring-closing bond.
    let bonds: Vec<(usize, usize)> = BONDS.iter().copied().filter(|&b| b != (11, 7)).collect();
    GeometryModel::restraints_from_reference(
        MolecularTopology::new(12, &bonds).unwrap(),
        &reference(),
        atoms(),
        policy(),
        constants(),
        &[],
        &[],
    )
    .unwrap()
}

#[test]
fn the_model_must_describe_the_same_bond_graph() {
    let (kin, topo) = (kinematics(), topology());
    let other = other_graph_model();
    assert_eq!(
        other.atom_count(),
        topo.atom_count(),
        "same atoms, different graph"
    );
    assert!(sample_conformers(&kin, &topo, Some(&other), &config()).is_err());
    assert!(retain_diverse(candidates_for(&config()), &topo, Some(&other), &config()).is_err());
    // The graph the model was built on is accepted.
    sample_conformers(&kin, &topo, Some(&model()), &config()).unwrap();
}

#[test]
fn incoming_energies_are_never_trusted() {
    let (topo, m) = (topology(), model());
    let cfg = ConformerConfig {
        max_attempts: 60,
        target_count: 6,
        ..config()
    };
    let clean = candidates_for(&cfg);
    // An energy window without a model is rejected by the public function too.
    let windowed = ConformerConfig {
        energy_window: Some(1.0),
        ..cfg.clone()
    };
    assert!(retain_diverse(clean.clone(), &topo, None, &windowed).is_err());
    // Forged scores are discarded without a model, and recomputed with one.
    let forged: Vec<Candidate> = clean
        .iter()
        .enumerate()
        .map(|(i, c)| Candidate {
            energy: Some(match i % 3 {
                0 => f64::NAN,
                1 => -1e9,
                _ => f64::INFINITY,
            }),
            ..c.clone()
        })
        .collect();
    let plain = retain_diverse(clean.clone(), &topo, None, &cfg).unwrap();
    let from_forged = retain_diverse(forged.clone(), &topo, None, &cfg).unwrap();
    assert_eq!(from_forged, plain);
    assert!(from_forged.conformers.iter().all(|c| c.energy.is_none()));
    let modeled = retain_diverse(clean, &topo, Some(&m), &cfg).unwrap();
    let recomputed = retain_diverse(forged, &topo, Some(&m), &cfg).unwrap();
    assert_eq!(recomputed, modeled);
    for c in &recomputed.conformers {
        let flat: Vec<f64> = c.coordinates.iter().flat_map(|p| [p.x, p.y, p.z]).collect();
        assert_eq!(
            c.energy,
            Some(m.evaluate_terms(&flat, None).unwrap().total())
        );
    }
}

#[test]
fn symmetry_and_rmsd_atoms_are_validated_before_any_early_exit() {
    let (topo, kin) = (topology(), kinematics());
    let cfg = ConformerConfig {
        target_count: 1,
        ..config()
    };
    // A broken permutation used to be reached only at the first comparison,
    // which target_count = 1 never performs.
    for symmetry in [
        vec![vec![0, 0, 1]],
        vec![(0..12).collect::<Vec<usize>>(), (0..11).collect()],
        vec![vec![99; 12]],
        vec![(0..12).map(|i| if i == 5 { 4 } else { i }).collect()],
    ] {
        let bad = ConformerConfig {
            symmetry,
            ..cfg.clone()
        };
        assert!(
            sample_conformers(&kin, &topo, None, &bad).is_err(),
            "{:?}",
            bad.symmetry
        );
        assert!(retain_diverse(candidates_for(&bad), &topo, None, &bad).is_err());
    }
    // And when no candidate is valid at all.
    let none_valid = ConformerConfig {
        symmetry: vec![vec![0, 0]],
        min_nonbonded_distance: 99.0,
        ..cfg.clone()
    };
    assert!(retain_diverse(candidates_for(&none_valid), &topo, None, &none_valid).is_err());
    assert!(
        retain_diverse(Vec::new(), &topo, None, &none_valid).is_err(),
        "even with no candidates"
    );
    // rmsd_atoms: duplicates, out of range, empty; permutation length follows it.
    for atoms in [vec![0, 1, 1], vec![0, 12], vec![]] {
        let bad = ConformerConfig {
            rmsd_atoms: Some(atoms),
            ..cfg.clone()
        };
        assert!(sample_conformers(&kin, &topo, None, &bad).is_err());
    }
    let wrong_length = ConformerConfig {
        rmsd_atoms: Some(vec![0, 1, 2]),
        symmetry: vec![vec![0, 1]],
        ..cfg.clone()
    };
    assert!(sample_conformers(&kin, &topo, None, &wrong_length).is_err());
    // A valid subset with a valid automorphism passes.
    let ok = ConformerConfig {
        rmsd_atoms: Some(vec![0, 1, 2]),
        symmetry: vec![vec![0, 1, 2]],
        ..cfg
    };
    assert_eq!(
        sample_conformers(&kin, &topo, None, &ok)
            .unwrap()
            .report
            .retained,
        1
    );
}

#[test]
fn every_attempted_candidate_is_accounted_for_exactly_once() {
    let (kin, topo, m) = (kinematics(), topology(), model());
    let scenarios = [
        config(),
        ConformerConfig {
            target_count: 1,
            ..config()
        },
        ConformerConfig {
            target_count: 2,
            rmsd_cutoff: 1e3,
            ..config()
        },
        ConformerConfig {
            min_nonbonded_distance: 50.0,
            ..config()
        },
        ConformerConfig {
            energy_window: Some(0.0),
            ..config()
        },
        ConformerConfig {
            max_attempts: 1,
            target_count: 5,
            ..config()
        },
        ConformerConfig {
            target_count: 1000,
            max_attempts: 40,
            ..config()
        },
    ];
    for cfg in scenarios {
        for model in [None, Some(&m)] {
            if model.is_none() && cfg.energy_window.is_some() {
                continue;
            }
            let r = sample_conformers(&kin, &topo, model, &cfg).unwrap().report;
            assert_eq!(r.attempted, cfg.max_attempts);
            assert_eq!(r.accounted(), r.attempted, "{cfg:?} -> {r:?}");
            assert_eq!(r.shortfall, cfg.target_count.saturating_sub(r.retained));
            if r.termination == SamplingTermination::TargetReached {
                assert_eq!(r.retained, cfg.target_count);
            } else {
                assert_eq!(
                    r.skipped_after_target, 0,
                    "nothing is skipped without a reached target"
                );
            }
        }
    }
    // Stopping early at target_count = 1 skips, and says so.
    let one = sample_conformers(
        &kin,
        &topo,
        None,
        &ConformerConfig {
            target_count: 1,
            ..config()
        },
    )
    .unwrap();
    assert_eq!(one.report.retained, 1);
    assert!(one.report.skipped_after_target > 0);
    assert_eq!(one.report.termination, SamplingTermination::TargetReached);
}

#[test]
fn torsion_and_planarity_delegate_to_shared_bonded_analytics() {
    use fd_scoring::bonded;

    let topo = MolecularTopology::new(5, &[(0, 1), (1, 2), (2, 3), (1, 4)]).unwrap();
    // Skewed near-trans chain with an out-of-plane branch atom 4.
    let pts = [
        v(1.15, 0.35, -1e-7),
        v(0.0, 0.0, 0.0),
        v(0.05, 1.48, 0.0),
        v(-1.12, 1.9, 2e-7),
        v(-1.05, -0.45, 0.55),
    ];
    assert_eq!(
        dihedral(pts[0], pts[1], pts[2], pts[3]),
        bonded::dihedral(pts[0], pts[1], pts[2], pts[3])
    );
    assert_eq!(
        dihedral(pts[0], pts[1], pts[1], pts[3]),
        bonded::dihedral(pts[0], pts[1], pts[1], pts[3])
    );
    assert_eq!(
        dihedral(v(1e200, 0.0, 0.0), pts[1], pts[2], v(0.0, 1e200, 1e200)),
        bonded::dihedral(v(1e200, 0.0, 0.0), pts[1], pts[2], v(0.0, 1e200, 1e200))
    );

    let carbon = NonbondedAtom {
        rmin_half: 1.9,
        epsilon: 0.0,
        charge: 0.0,
    };
    let bonds = topo
        .bonds()
        .iter()
        .map(|&(a, b)| BondTerm {
            a,
            b,
            r0: 1.4,
            k: 90.0,
        })
        .collect();
    let angles = topo
        .angles()
        .into_iter()
        .map(|(a, b, c)| AngleTerm {
            a,
            b,
            c,
            theta0: 2.0,
            k: 25.0,
        })
        .collect();
    // Includes signed Fourier amplitude (v < 0), zero barrier (v == 0),
    // multi-periodicity, and a large finite phase across the +/-pi seam.
    let torsions = vec![
        TorsionTerm {
            a: 0,
            b: 1,
            c: 2,
            d: 3,
            periodicity: 1,
            phase: 0.6,
            v: -1.4,
        },
        TorsionTerm {
            a: 0,
            b: 1,
            c: 2,
            d: 3,
            periodicity: 2,
            phase: 0.0,
            v: 0.0,
        },
        TorsionTerm {
            a: 0,
            b: 1,
            c: 2,
            d: 3,
            periodicity: 6,
            phase: 1e16,
            v: 1.7,
        },
        TorsionTerm {
            a: 4,
            b: 1,
            c: 2,
            d: 3,
            periodicity: 3,
            phase: -0.45,
            v: 2.3,
        },
    ];
    let planarity = vec![PlanarityTerm {
        center: 1,
        a: 0,
        b: 2,
        c: 4,
        k: 4.5,
    }];
    let m = GeometryModel::new(
        topo,
        vec![carbon; 5],
        NonbondedPolicy {
            vdw_14_scale: 1.0,
            electrostatic_14_scale: 1.0,
            dielectric: 1.0,
        },
        bonds,
        angles,
        torsions.clone(),
        planarity.clone(),
    )
    .unwrap();

    let point = flat(&pts);
    let mut g = ComponentGradients::default();
    let terms = m.evaluate_terms(&point, Some(&mut g)).unwrap();

    let mut expected_torsion = 0.0;
    let mut expected_g_torsion = vec![0.0; 15];
    for t in &torsions {
        let e = bonded::periodic_torsion(
            pts[t.a],
            pts[t.b],
            pts[t.c],
            pts[t.d],
            t.periodicity,
            t.phase,
            t.v,
        )
        .unwrap();
        expected_torsion += e.energy;
        for (atom, gp) in [t.a, t.b, t.c, t.d].into_iter().zip(e.grads) {
            expected_g_torsion[3 * atom] += gp.x;
            expected_g_torsion[3 * atom + 1] += gp.y;
            expected_g_torsion[3 * atom + 2] += gp.z;
        }
    }
    assert_eq!(terms.torsion, expected_torsion);
    assert_eq!(g.torsion, expected_g_torsion);

    let p = &planarity[0];
    let ep = bonded::plane_height(pts[p.center], pts[p.a], pts[p.b], pts[p.c], p.k).unwrap();
    let mut expected_g_planarity = vec![0.0; 15];
    for (atom, gp) in [
        (p.center, ep.grad_center),
        (p.b, ep.grad_b),
        (p.c, ep.grad_c),
        (p.a, ep.grad_a),
    ] {
        expected_g_planarity[3 * atom] += gp.x;
        expected_g_planarity[3 * atom + 1] += gp.y;
        expected_g_planarity[3 * atom + 2] += gp.z;
    }
    assert_eq!(terms.planarity, ep.energy);
    assert_eq!(g.planarity, expected_g_planarity);

    // Central finite differences straddling the +/-pi seam on the composite model.
    let torsion_energy = |pt: &[f64]| m.evaluate_terms(pt, None).unwrap().torsion;
    fd_check(&g.torsion, &torsion_energy, &point, "seam torsion");
}

// ------------------------------------------------- fixed-atom Cartesian BFGS

fn fixed_bfgs() -> fd_optim::BfgsOptions {
    fd_optim::BfgsOptions {
        max_iterations: 2000,
        max_evaluations: 40000,
        gradient_tolerance: 1e-6,
        ..Default::default()
    }
}

#[test]
fn fixed_atom_bfgs_preserves_fixed_coordinates_and_projects_the_gradient() {
    let m = model();
    let start = unflat(&displaced(&reference(), 5, 0.05));
    let fixed = [0usize, 3, 7, 11];
    let min = minimize_geometry_fixed(&m, &start, &fixed, &fixed_bfgs()).unwrap();
    assert_eq!(min.termination, Termination::GradientConverged);
    for &a in &fixed {
        for k in 0..3 {
            assert_eq!(
                min.coordinates[3 * a + k].to_bits(),
                flat(&start)[3 * a + k].to_bits(),
                "fixed atom {a} moved"
            );
        }
    }
    assert!(min.coordinates != flat(&start));
    // Converged on the free subspace only: free gradient is small, the fixed
    // atoms keep a (generally nonzero) force because they still couple in.
    let mut g = vec![0.0; flat(&start).len()];
    let energy = m.evaluate(&min.coordinates, &mut g).unwrap();
    assert!((energy - min.energy).abs() < 1e-12);
    assert!((min.terms.total() - min.energy).abs() < 1e-12);
    let free_norm = (0..12)
        .filter(|a| !fixed.contains(a))
        .flat_map(|a| g[3 * a..3 * a + 3].to_vec())
        .map(|x| x * x)
        .sum::<f64>()
        .sqrt();
    assert!((free_norm - min.projected_gradient_norm).abs() < 1e-12);
    assert!(free_norm <= 1e-6);
    let fixed_norm = fixed
        .iter()
        .flat_map(|&a| g[3 * a..3 * a + 3].to_vec())
        .map(|x| x * x)
        .sum::<f64>()
        .sqrt();
    assert!(
        fixed_norm > 1e-4,
        "fixed atoms must stay coupled: {fixed_norm}"
    );
    assert_eq!(min.replay_evaluations, 1);
    assert_eq!(min.failed_calls, 0);
    assert!(min.objective_calls > min.iterations);
    // Fixed solution is no lower than the unconstrained one.
    let free_all = minimize_geometry_fixed(&m, &start, &[], &fixed_bfgs()).unwrap();
    assert!(free_all.energy <= min.energy + 1e-9);
}

#[test]
fn fixed_atom_projection_matches_finite_differences_of_the_full_energy() {
    let m = model();
    let start = unflat(&displaced(&reference(), 9, 0.06));
    // One-iteration budget exposes the first accepted state and exercises the
    // projected callbacks without relying on convergence.
    let options = fd_optim::BfgsOptions {
        max_iterations: 1,
        ..fixed_bfgs()
    };
    let fixed = [2usize, 6];
    let min = minimize_geometry_fixed(&m, &start, &fixed, &options).unwrap();
    assert_eq!(min.termination, Termination::MaximumIterations);
    let mut g = vec![0.0; 36];
    m.evaluate(&min.coordinates, &mut g).unwrap();
    let energy = |c: &[f64]| m.evaluate_terms(c, None).unwrap().total();
    let free: Vec<usize> = (0..12).filter(|a| !fixed.contains(a)).collect();
    for &a in &free {
        for k in 0..3 {
            let i = 3 * a + k;
            let h = 1e-6;
            let (mut p, mut q) = (min.coordinates.clone(), min.coordinates.clone());
            p[i] += h;
            q[i] -= h;
            let numeric = (energy(&p) - energy(&q)) / (2.0 * h);
            assert!(
                (g[i] - numeric).abs() <= 1e-6 * (1.0 + numeric.abs()),
                "coordinate {i}: {} vs {numeric}",
                g[i]
            );
        }
    }
}

#[test]
fn fixed_atom_bfgs_accepted_energy_never_increases_and_exhaustion_is_reported() {
    let m = model();
    let start = unflat(&displaced(&reference(), 2, 0.08));
    let fixed = [1usize, 8];
    let e0 = m.evaluate_terms(&flat(&start), None).unwrap().total();
    let mut previous = e0;
    for iterations in 1..=12 {
        let options = fd_optim::BfgsOptions {
            max_iterations: iterations,
            ..fixed_bfgs()
        };
        let min = minimize_geometry_fixed(&m, &start, &fixed, &options).unwrap();
        assert!(min.energy <= previous + 1e-12, "{iterations}: increased");
        previous = min.energy;
    }
    assert!(previous < e0);
    let capped = fd_optim::BfgsOptions {
        max_evaluations: 3,
        ..fixed_bfgs()
    };
    let min = minimize_geometry_fixed(&m, &start, &fixed, &capped).unwrap();
    assert_eq!(min.termination, Termination::MaximumEvaluations);
    assert_eq!(min.objective_calls, 3);
    assert!(min.energy <= e0);
    let none = fd_optim::BfgsOptions {
        max_iterations: 0,
        ..fixed_bfgs()
    };
    let min = minimize_geometry_fixed(&m, &start, &fixed, &none).unwrap();
    assert_eq!(min.termination, Termination::MaximumIterations);
    assert_eq!(min.objective_calls, 1);
    assert_eq!(min.coordinates, flat(&start));
}

#[test]
fn fixed_atom_bfgs_rejects_invalid_input_and_reports_failed_callbacks() {
    let m = model();
    let start = unflat(&displaced(&reference(), 4, 0.02));
    let opts = fixed_bfgs();
    let invalid = |r: Result<FixedAtomMinimum, FixedMinimizeFailure>| {
        let f = r.unwrap_err();
        assert!(matches!(f.error, ConformerError::Invalid(_)), "{f}");
        assert_eq!(
            (f.objective_calls, f.failed_calls, f.replay_evaluations),
            (0, 0, 0)
        );
    };
    invalid(minimize_geometry_fixed(&m, &start, &[12], &opts));
    invalid(minimize_geometry_fixed(&m, &start, &[3, 3], &opts));
    invalid(minimize_geometry_fixed(&m, &start[..11], &[], &opts));
    let all: Vec<usize> = (0..12).collect();
    invalid(minimize_geometry_fixed(&m, &start, &all, &opts));
    let mut nan = start.clone();
    nan[0] = v(f64::NAN, 0.0, 0.0);
    let f = minimize_geometry_fixed(&m, &nan, &[], &opts).unwrap_err();
    assert!(matches!(f.error, ConformerError::NonFinite(_)));
    let bad = fd_optim::BfgsOptions {
        gradient_tolerance: 0.0,
        ..opts.clone()
    };
    let f = minimize_geometry_fixed(&m, &start, &[], &bad).unwrap_err();
    assert!(matches!(f.error, ConformerError::Optimize(_)));
    // A singular start makes the very first callback fail; the work is carried.
    let mut coincident = start.clone();
    coincident[11] = coincident[5];
    let f = minimize_geometry_fixed(&m, &coincident, &[0], &opts).unwrap_err();
    assert!(matches!(f.error, ConformerError::Optimize(_)));
    assert_eq!(
        (f.objective_calls, f.failed_calls, f.replay_evaluations),
        (1, 1, 0),
        "{f}"
    );
}

#[test]
fn fixed_atom_bfgs_recovers_from_a_singular_armijo_trial() {
    // Bond r0 = 1, k = 2; atom 0 fixed at x = 0, atom 1 free at x = 2. The
    // first unit step lands on atom 0 (singular); the half step is the minimum.
    let carbon = NonbondedAtom {
        rmin_half: 1.9,
        epsilon: 0.0,
        charge: 0.0,
    };
    let m = GeometryModel::new(
        MolecularTopology::new(2, &[(0, 1)]).unwrap(),
        vec![carbon; 2],
        NonbondedPolicy {
            vdw_14_scale: 1.0,
            electrostatic_14_scale: 1.0,
            dielectric: 1.0,
        },
        vec![BondTerm {
            a: 0,
            b: 1,
            r0: 1.0,
            k: 2.0,
        }],
        vec![],
        vec![],
        vec![],
    )
    .unwrap();
    let start = [v(0.0, 0.0, 0.0), v(2.0, 0.0, 0.0)];
    let min = minimize_geometry_fixed(&m, &start, &[0], &fixed_bfgs()).unwrap();
    assert_eq!(min.termination, Termination::GradientConverged);
    assert!(
        (min.coordinates[3] - 1.0).abs() < 1e-6,
        "{:?}",
        min.coordinates
    );
    assert_eq!(&min.coordinates[..3], &[0.0, 0.0, 0.0]);
    assert!(
        min.failed_calls >= 1,
        "the singular trial is a failed callback"
    );
    assert!(min.failed_calls < min.objective_calls);
    assert_eq!(min.replay_evaluations, 1);
    assert!(min.terms.total() < 1e-10);

    // A singular initial geometry is still an explicit error.
    let coincident = [v(0.0, 0.0, 0.0), v(0.0, 0.0, 0.0)];
    let f = minimize_geometry_fixed(&m, &coincident, &[0], &fixed_bfgs()).unwrap_err();
    assert!(format!("{f}").contains("coincident bonded atoms"), "{f}");
    assert_eq!((f.objective_calls, f.failed_calls), (1, 1));
}

#[test]
fn fixed_atom_bfgs_enforces_the_active_dimension_limit() {
    let n = 90usize;
    let bonds: Vec<(usize, usize)> = (0..n - 1).map(|i| (i, i + 1)).collect();
    let reference: Vec<Vec3> = (0..n)
        .map(|i| v(i as f64 * 1.25, if i % 2 == 1 { 0.8 } else { 0.0 }, 0.0))
        .collect();
    let atom = NonbondedAtom {
        rmin_half: 1.7,
        epsilon: 0.0,
        charge: 0.0,
    };
    let m = GeometryModel::restraints_from_reference(
        MolecularTopology::new(n, &bonds).unwrap(),
        &reference,
        vec![atom; n],
        policy(),
        constants(),
        &[],
        &[],
    )
    .unwrap();
    let opts = fixed_bfgs();
    // 90 free atoms = 270 coordinates > 256; 5 fixed leaves 85 (255) which fits.
    let f = minimize_geometry_fixed(&m, &reference, &[], &opts).unwrap_err();
    assert!(matches!(f.error, ConformerError::Invalid(_)));
    assert_eq!(f.objective_calls, 0);
    let fixed: Vec<usize> = (0..5).collect();
    let min = minimize_geometry_fixed(&m, &reference, &fixed, &opts).unwrap();
    assert_eq!(min.termination, Termination::GradientConverged);
    assert_eq!(min.objective_calls, 1);
}

// ------------------------------------------- isolated same-model reference

fn flat_energy(m: &GeometryModel, c: &Candidate) -> f64 {
    m.evaluate_terms(&flat(&c.coordinates), None)
        .unwrap()
        .total()
}

#[test]
fn reference_is_the_minimum_model_energy_with_a_stable_tie_break() {
    let (topo, m) = (topology(), model());
    let cfg = ConformerConfig {
        max_attempts: 80,
        target_count: 80,
        rmsd_cutoff: 1e-9,
        ..config()
    };
    let mut cands = candidates_for(&cfg);
    let base = retain_diverse(cands.clone(), &topo, Some(&m), &cfg).unwrap();
    let min = cands
        .iter()
        .map(|c| flat_energy(&m, c))
        .fold(f64::INFINITY, f64::min);
    let r = base.reference.expect("a model and valid candidates");
    assert_eq!(r.energy, min);
    let at = cands.iter().find(|c| c.index == r.index).unwrap();
    assert_eq!(flat_energy(&m, at), r.energy);
    // The energy is recomputed: forged inputs and arrival order do not matter.
    for c in &mut cands {
        c.energy = Some(-1e9);
    }
    cands.reverse();
    assert_eq!(
        retain_diverse(cands.clone(), &topo, Some(&m), &cfg)
            .unwrap()
            .reference,
        base.reference
    );
    // An exact tie goes to the lowest index, whatever the arrival order.
    let winner = cands.iter().position(|c| c.index == r.index).unwrap();
    let mut tied = cands.remove(winner);
    for index in [5000, 4000] {
        tied.index = index;
        cands.push(tied.clone());
    }
    let r2 = retain_diverse(cands, &topo, Some(&m), &cfg)
        .unwrap()
        .reference
        .unwrap();
    assert_eq!((r2.index, r2.energy), (4000, r.energy));
}

#[test]
fn reference_may_lie_outside_the_retained_set_and_relative_energy_is_checked() {
    let (kin, topo, m) = (kinematics(), topology(), model());
    // Only the input conformer is kept, so the minimum is usually elsewhere.
    let cfg = ConformerConfig {
        target_count: 1,
        ..config()
    };
    let set = sample_conformers(&kin, &topo, Some(&m), &cfg).unwrap();
    let all = sample_conformers(
        &kin,
        &topo,
        Some(&m),
        &ConformerConfig {
            target_count: 300,
            rmsd_cutoff: 1e-9,
            ..cfg.clone()
        },
    )
    .unwrap();
    // Same calls, same counters: the reference does not depend on retention.
    assert_eq!(set.reference, all.reference);
    assert_eq!(set.report.accounted(), set.report.attempted);
    assert_eq!(set.conformers.len(), 1);
    let r = set.reference.unwrap();
    assert_ne!(r.index, set.conformers[0].index, "minimum is not retained");
    assert_eq!(set.relative_energy(r.index), None);
    assert_eq!(set.relative_energy(u64::MAX), None);
    // Distortion of the retained input is a positive relative energy.
    let kept = &set.conformers[0];
    let rel = set.relative_energy(kept.index).unwrap();
    assert!(rel > 0.0);
    assert_eq!(rel, kept.energy.unwrap() - r.energy);
    // The reference itself is exactly zero when retained.
    assert_eq!(all.relative_energy(r.index), Some(0.0));
    assert!(all
        .conformers
        .iter()
        .all(|c| all.relative_energy(c.index).unwrap() >= 0.0));
}

#[test]
fn reference_is_absent_without_a_model_or_a_valid_evaluated_candidate() {
    let (kin, topo, m) = (kinematics(), topology(), model());
    let none = sample_conformers(&kin, &topo, None, &config()).unwrap();
    assert_eq!(none.reference, None);
    assert!(none
        .conformers
        .iter()
        .all(|c| none.relative_energy(c.index).is_none()));
    let all_invalid = ConformerConfig {
        min_nonbonded_distance: 50.0,
        ..config()
    };
    let s = sample_conformers(&kin, &topo, Some(&m), &all_invalid).unwrap();
    assert_eq!((s.reference, s.report.retained), (None, 0));
    // A singular geometry is a counted model failure and gives no reference.
    let mut c = candidates_for(&config()).remove(0);
    c.coordinates[1] = (c.coordinates[0] + c.coordinates[2]) * 0.5;
    let s = retain_diverse(vec![c], &topo, Some(&m), &config()).unwrap();
    assert_eq!((s.report.model_failures, s.reference), (1, None));
    assert_eq!(s.report.accounted(), s.report.attempted);
}
