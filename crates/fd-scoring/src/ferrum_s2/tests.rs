use super::*;
use crate::ferrum_interactions::ChargeGroup;
use crate::ferrum_pose::{FerrumPoseEvaluator, FerrumScratch};
use fd_core::{LocalChart, MolecularKinematics, Pose, TorsionJoint};

// Synthetic geometry and parameters solely for numerical verification.
fn params() -> S2Parameters {
    let well = Well {
        preferred_angstrom: 3.,
        half_width_angstrom: 1.,
    };
    let face = Face {
        well,
        offset_limit_angstrom: 1.5,
    };
    let hal = Halogen {
        well,
        depth_kcal_mol: 2.,
        donor_half_width_deg: 50.,
        acceptor_half_width_deg: 65.,
    };
    S2Parameters {
        parallel: face,
        edge: face,
        cation: face,
        pi_depth_kcal_mol: 2.,
        cation_depth_kcal_mol: 3.,
        ring_full_double_area_angstrom2: 5.,
        ring_plane_rms_limit_angstrom: 0.4,
        donor_full_length_angstrom: 1.5,
        halogens: [hal; 3],
    }
}
fn atoms(coords: &[[f64; 3]]) -> Vec<FerrumAtom> {
    coords
        .iter()
        .map(|p| FerrumAtom {
            atomic_number: 6,
            position: Vec3::new(p[0], p[1], p[2]),
        })
        .collect()
}
fn ring() -> (Vec<FerrumAtom>, S2Side) {
    let r = atoms(&[[-1., -1., 0.], [1., -1., 0.], [1., 1., 0.], [-1., 1., 0.]]);
    (
        r,
        S2Side {
            ring_systems: vec![vec![vec![0, 1, 2, 3]]],
            ..Default::default()
        },
    )
}
fn coords(atoms: &[FerrumAtom]) -> Vec<Vec3> {
    atoms.iter().map(|a| a.position).collect()
}
fn plan(r: &[FerrumAtom], l: &[FerrumAtom], rs: &S2Side, ls: &S2Side) -> PreparedS2 {
    PreparedS2::new(r, l, rs, ls, params()).unwrap()
}
fn cartesian_fd(plan: &PreparedS2, l: &[FerrumAtom]) -> S2Terms {
    let xyz = coords(l);
    let mut gradient = vec![Vec3::ZERO; xyz.len()];
    let t = plan.accumulate(&xyz, &mut gradient).unwrap();
    let energy = |x: &[Vec3]| {
        plan.accumulate(x, &mut vec![Vec3::ZERO; x.len()])
            .unwrap()
            .total()
    };
    for (i, g) in gradient.iter().enumerate() {
        for axis in [
            Vec3::new(1., 0., 0.),
            Vec3::new(0., 1., 0.),
            Vec3::new(0., 0., 1.),
        ] {
            let h = 1e-5;
            let mut high = xyz.clone();
            let mut low = xyz.clone();
            high[i] = high[i] + axis * h;
            low[i] = low[i] - axis * h;
            let fd = (energy(&high) - energy(&low)) / (2. * h);
            assert!(
                (g.dot(axis) - fd).abs() < 3e-7,
                "atom {i} analytic {}, central {fd}",
                g.dot(axis)
            );
        }
    }
    t
}
#[test]
fn stacking_orientation_offset_poles_cutoff_and_degenerate_area() {
    let (r, rs) = ring();
    let mut l = r.clone();
    for a in &mut l {
        a.position.z = 3.;
    }
    let pp = plan(&r, &l, &rs, &rs);
    assert_eq!(cartesian_fd(&pp, &l).pi_stacking, -2.);
    let mut warped = l.clone();
    for (i, a) in warped.iter_mut().enumerate() {
        a.position.z += if i % 2 == 0 { 0.6 } else { -0.6 };
    }
    assert_eq!(cartesian_fd(&pp, &warped).pi_stacking, 0.);
    warped = l.clone();
    warped[0].position.z += 0.23;
    assert!(cartesian_fd(&pp, &warped).pi_stacking < 0.);
    let mut opposite = rs.clone();
    opposite.ring_systems[0][0].reverse();
    assert_eq!(
        cartesian_fd(&plan(&r, &l, &rs, &opposite), &l).pi_stacking,
        -2.
    );
    for a in &mut l {
        a.position = Vec3::new(0., a.position.y, 3. + a.position.x);
    }
    assert_eq!(cartesian_fd(&pp, &l).pi_stacking, -2.);
    for a in &mut l {
        a.position.x += 0.23;
        a.position.z += 0.17 + a.position.y * 0.21;
    }
    let generic = cartesian_fd(&pp, &l).pi_stacking;
    assert!((-2.0..-0.1).contains(&generic));
    for a in &mut l {
        a.position = Vec3::new(a.position.z, a.position.y, 0.);
    }
    for (a, b) in l.iter_mut().zip(&r) {
        a.position = b.position + Vec3::new(0., 0., 4.);
    }
    assert_eq!(cartesian_fd(&pp, &l).pi_stacking, 0.);
    for a in &mut l {
        a.position.y = 0.;
        a.position.z = 3.;
    }
    assert_eq!(cartesian_fd(&pp, &l).pi_stacking, 0.);
}
#[test]
fn fused_saturation_and_cycle_partition_validation() {
    let (r, rs) = ring();
    let mut l = r.clone();
    l.extend(atoms(&[[2., -1., 0.], [2., 1., 0.]]));
    for a in &mut l {
        a.position.z += 3.;
        a.position.x -= 0.5;
    }
    let mut ls = rs.clone();
    ls.ring_systems[0].push(vec![1, 4, 5, 2]);
    let combined = cartesian_fd(&plan(&r, &l, &rs, &ls), &l).pi_stacking;
    let first = cartesian_fd(&plan(&r, &l, &rs, &rs), &l).pi_stacking;
    assert!(combined < first && combined >= -2.);
    let second = ls.ring_systems[0].pop().unwrap();
    ls.ring_systems.push(vec![second]);
    assert!(PreparedS2::new(&r, &l, &rs, &ls, params()).is_err());
    let mut duplicate = rs.clone();
    duplicate.ring_systems[0].push(vec![3, 2, 1, 0]);
    assert!(PreparedS2::new(&r, &l, &rs, &duplicate, params()).is_err());
}
#[test]
fn cation_both_directions_and_s1_overlap_precedence() {
    let (r, rs) = ring();
    let l = atoms(&[[0.15, 0.21, 2.8], [0.37, 0.49, 3.2]]);
    let mut ls = S2Side::default();
    ls.s1.charge_groups.push(ChargeGroup {
        charge: 1,
        members: vec![(0, 0.7), (1, 0.3)],
    });
    let a = cartesian_fd(&plan(&r, &l, &rs, &ls), &l).cation_pi;
    let b = cartesian_fd(&plan(&l, &r, &ls, &rs), &r).cation_pi;
    assert!(a < -1.0 && (a - b).abs() < 1e-14);
    let mut conflicting = rs.clone();
    conflicting.s1.charge_groups.push(ChargeGroup {
        charge: -1,
        members: vec![(0, 1.)],
    });
    assert_eq!(
        cartesian_fd(&plan(&r, &l, &conflicting, &ls), &l).cation_pi,
        0.
    );
    conflicting = rs.clone();
    conflicting.s1.hydrophobes.push(0);
    ls.s1.hydrophobes.push(1);
    assert_eq!(
        cartesian_fd(&plan(&l, &r, &ls, &conflicting), &r).cation_pi,
        0.
    );
}
#[test]
fn halogen_linear_reverse_cutoff_and_directional_gradients() {
    let mut r = atoms(&[[0., 0., -1.], [0., 0., 0.]]);
    let rs = S2Side {
        halogen_donors: vec![(0, 1)],
        ..Default::default()
    };
    let mut l = atoms(&[[0.17, 0.19, 2.8], [0.41, 0.73, 3.7]]);
    l[0].atomic_number = 8;
    let mut ls = S2Side::default();
    ls.s1.hbond.acceptors.push(HbondSite {
        atom: 0,
        neighbors: vec![1],
        target_cosine: 1.,
    });
    for z in [17, 35, 53] {
        r[1].atomic_number = z;
        let a = cartesian_fd(&plan(&r, &l, &rs, &ls), &l).halogen_bond;
        let b = cartesian_fd(&plan(&l, &r, &ls, &rs), &r).halogen_bond;
        assert!(a < -0.1 && (a - b).abs() < 1e-14);
    }
    r[1].atomic_number = 9;
    assert!(PreparedS2::new(&r, &l, &rs, &ls, params()).is_err());
    r[1].atomic_number = 17;
    r[0].position.z = 1.;
    assert_eq!(cartesian_fd(&plan(&r, &l, &rs, &ls), &l).halogen_bond, 0.);
    r[0].position = Vec3::ZERO;
    assert_eq!(cartesian_fd(&plan(&r, &l, &rs, &ls), &l).halogen_bond, 0.);
}
#[test]
fn nonzero_fixed_chart_torsion_gradient_and_exact_s1_additivity() {
    let (r, mut rs) = ring();
    let (mut l, mut ls) = ring();
    for a in &mut l {
        a.position.z += 3.11;
        a.position.x += 0.3;
    }
    l.extend(atoms(&[[0., 0., 4.7], [0., 0.5, 3.9]]));
    rs.s1.hydrophobes.push(0);
    ls.s1.hydrophobes.push(0);
    let rows: Vec<_> = (0..l.len()).collect();
    let kin = MolecularKinematics::new(
        coords(&l),
        Vec3::new(0., 0., 4.7),
        vec![TorsionJoint {
            parent_atom: 4,
            child_atom: 5,
            moving_atoms: vec![0, 1, 2, 3, 5],
        }],
    )
    .unwrap();
    let s1 = FerrumPoseEvaluator::new_s1(&r, &l, &rows, &[], kin.clone(), &rs.s1, &ls.s1).unwrap();
    let s2 = FerrumPoseEvaluator::new_s2(&r, &l, &rows, &[], kin, (&rs, &ls), params()).unwrap();
    let chart = LocalChart::new(Pose::identity(1)).unwrap();
    let z = [0.03, -0.06, 0.11, 0.25, -0.17, 0.13, 0.19];
    let eval = |e: &FerrumPoseEvaluator, z: &[f64]| {
        let mut g = [0.; 7];
        let mut o = [0.; 7];
        let score = e
            .evaluate_chart(&chart, z, &mut FerrumScratch::new(), &mut g, &mut o)
            .unwrap();
        assert_eq!(g, o);
        (score, g)
    };
    let (base, _) = eval(&s1, &z);
    let (score, g) = eval(&s2, &z);
    assert_eq!(score.terms, base.terms);
    assert_eq!(
        score.energy(),
        base.energy() + score.s2_terms.unwrap().total()
    );
    assert_eq!(eval(&s2, &z), (score, g));
    for i in 0..z.len() {
        let mut high = z;
        let mut low = z;
        let h = 1e-6;
        high[i] += h;
        low[i] -= h;
        let fd = (eval(&s2, &high).0.energy() - eval(&s2, &low).0.energy()) / (2. * h);
        assert!((fd - g[i]).abs() < 5e-6, "coordinate {i}: {fd} vs {}", g[i]);
    }
}

#[test]
fn unresolved_angle_width_and_excessive_pair_budget_reject_preflight() {
    let mut p = params();
    p.halogens[0].donor_half_width_deg = f64::EPSILON;
    assert!(p.validate().is_err());
    let (_, mut r) = ring();
    let cycle = r.ring_systems[0].clone();
    r.ring_systems = vec![cycle; 5000];
    assert!(validate_work(&r, &r)
        .unwrap_err()
        .to_string()
        .contains("work limit"));
}
