//! WS22 A01: pose-dependent AD4 direct and grid evaluators.
use fd_core::{
    EvalError, LocalChart, MolecularKinematics, Pose, TorsionJoint, UnitQuaternion, Vec3,
};
use fd_scoring::ad4::{Ad4AtomType as T, Ad4Profile, Ad4Site, Ad4Terms};
use fd_scoring::ad4_pose::{
    Ad4DirectPoseEvaluator, Ad4EvaluationMode, Ad4GridPoseEvaluator, Ad4LigandModel,
    Ad4PoseEvaluation, Ad4Scratch,
};
use fd_scoring::{Ad4ReceptorGrid, SearchBox};

fn site(p: [f64; 3], atom_type: T, charge: f64) -> Ad4Site {
    Ad4Site {
        position: Vec3::new(p[0], p[1], p[2]),
        atom_type,
        charge,
    }
}

fn close(a: f64, b: f64, tol: f64) {
    assert!(
        (a - b).abs() <= tol * (1.0 + a.abs().max(b.abs())),
        "{a} vs {b}"
    );
}

struct Jitter(u64);
impl Jitter {
    fn next(&mut self, scale: f64) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 33) as f64 / (1u64 << 31) as f64 - 0.5) * scale
    }
    fn pose(&mut self, torsions: usize) -> Pose {
        let omega = Vec3::new(self.next(0.1), self.next(0.1), self.next(0.1));
        Pose {
            translation: Vec3::new(self.next(0.1), self.next(0.1), self.next(0.1)),
            orientation: UnitQuaternion::from_rotation_vector(omega).unwrap(),
            torsions: (0..torsions).map(|_| self.next(0.2)).collect(),
        }
    }
}

/// Nine atoms, three torsions (two nested), two hydrogens.
fn ligand_sites() -> Vec<Ad4Site> {
    vec![
        site([1.55, 2.43, 0.12], T::NA, -0.31),
        site([2.90, 2.61, -0.10], T::C, 0.12),
        site([0.65, 3.77, 0.08], T::C, 0.05),
        site([-0.60, 1.60, 1.90], T::OA, -0.38),
        site([0.10, 2.40, 1.00], T::C, 0.21),
        site([1.00, 3.30, 2.20], T::OA, -0.27),
        site([1.55, 1.45, 0.12], T::HD, 0.29),
        site([4.20, 2.90, 0.20], T::A, -0.04),
        site([4.60, 3.70, 0.50], T::HD, 0.17),
    ]
}

fn joints() -> Vec<TorsionJoint> {
    vec![
        TorsionJoint {
            parent_atom: 2,
            child_atom: 0,
            moving_atoms: vec![1, 6, 7, 8],
        },
        TorsionJoint {
            parent_atom: 0,
            child_atom: 1,
            moving_atoms: vec![7, 8],
        },
        TorsionJoint {
            parent_atom: 2,
            child_atom: 4,
            moving_atoms: vec![3, 5],
        },
    ]
}

/// Variable-distance pairs across the three torsions.
fn intra_pairs() -> Vec<(usize, usize)> {
    vec![
        (0, 3),
        (0, 5),
        (1, 3),
        (1, 5),
        (2, 7),
        (0, 8),
        (2, 8),
        (2, 6),
    ]
}

/// Receptor sites on a shell around the ligand, at least 3.4 A from every
/// ligand site and off every grid node.
fn receptor_sites() -> Vec<Ad4Site> {
    let ligand = ligand_sites();
    let kinds = [T::C, T::OA, T::NA, T::HD, T::SA, T::A, T::N, T::Zn];
    let mut rng = Jitter(0x5851_f42d_4c95_7f2d);
    let mut sites = Vec::new();
    while sites.len() < 16 {
        let p = [
            1.8 + rng.next(11.0),
            3.0 + rng.next(11.0),
            1.5 + rng.next(11.0),
        ];
        let candidate = site(p, kinds[sites.len() % kinds.len()], rng.next(0.8));
        if ligand
            .iter()
            .all(|l| (l.position - candidate.position).norm() > 3.4)
        {
            sites.push(candidate);
        }
    }
    sites
}

fn kinematics() -> MolecularKinematics {
    let sites = ligand_sites();
    MolecularKinematics::new(
        sites.iter().map(|s| s.position).collect(),
        sites[2].position,
        joints(),
    )
    .unwrap()
}

fn search_box() -> SearchBox {
    SearchBox::new(Vec3::new(1.8, 3.0, 1.5), Vec3::new(12.0, 12.0, 12.0)).unwrap()
}

fn model(profile: Ad4Profile, search_box: SearchBox) -> Ad4LigandModel {
    Ad4LigandModel::new(
        kinematics(),
        ligand_sites(),
        intra_pairs(),
        3,
        profile,
        search_box,
    )
    .unwrap()
}

fn direct() -> Ad4DirectPoseEvaluator {
    Ad4DirectPoseEvaluator::new(model(Ad4Profile::default(), search_box()), receptor_sites())
        .unwrap()
}

fn grid_types() -> Vec<T> {
    let mut types = Vec::new();
    for s in ligand_sites() {
        if !types.contains(&s.atom_type) {
            types.push(s.atom_type);
        }
    }
    types
}

fn grid_evaluator(spacing: f64, profile: Ad4Profile) -> Ad4GridPoseEvaluator {
    let grid = Ad4ReceptorGrid::new(
        &receptor_sites(),
        &search_box(),
        spacing,
        &profile,
        &grid_types(),
    )
    .unwrap();
    Ad4GridPoseEvaluator::new(model(profile, search_box()), grid).unwrap()
}

#[test]
fn direct_energy_is_the_weighted_pair_sum_with_separate_penalties() {
    let evaluator = direct();
    let pose = Jitter(5).pose(3);
    let mut scratch = Ad4Scratch::new();
    let e = evaluator.evaluate(&pose, &mut scratch).unwrap();
    // Recompute independently from the posed coordinates.
    let profile = Ad4Profile::default();
    let posed: Vec<Ad4Site> = ligand_sites()
        .iter()
        .zip(scratch.coordinates())
        .map(|(s, &position)| Ad4Site { position, ..*s })
        .collect();
    let inter: f64 = posed
        .iter()
        .flat_map(|l| receptor_sites().into_iter().map(move |r| (*l, r)))
        .map(|(l, r)| profile.evaluate(&l, &r).unwrap().energy)
        .sum();
    let intra: f64 = intra_pairs()
        .iter()
        .map(|&(a, b)| profile.evaluate(&posed[a], &posed[b]).unwrap().energy)
        .sum();
    close(e.inter, inter, 1e-12);
    close(e.intra, intra, 1e-12);
    let t = e.inter_terms.unwrap();
    close(t.vdw + t.hbond + t.elec + t.desolv, e.inter, 1e-12);
    let t = e.intra_terms;
    close(t.vdw + t.hbond + t.elec + t.desolv, e.intra, 1e-12);
    assert_eq!(e.mode, Ad4EvaluationMode::Direct);
    assert!(e.inter_terms.unwrap().vdw != 0.0 && e.inter_terms.unwrap().elec != 0.0);
    assert!(e.intra != 0.0);
    // The torsional penalty and the box stay out of the raw energy.
    assert_eq!(e.torsion_count, 3);
    close(e.torsional_penalty, 3.0 * profile.weights().tors, 1e-15);
    assert_eq!(e.box_penalty, 0.0);
    close(e.energy(), e.inter + e.intra, 1e-15);
    close(e.inter_plus_torsion(), e.inter + e.torsional_penalty, 1e-15);
}

/// Energy as a function of explicit ligand coordinates, from the public pair
/// model alone, for Cartesian finite differences.
fn direct_cartesian_energy(coords: &[Vec3]) -> f64 {
    let profile = Ad4Profile::default();
    let posed: Vec<Ad4Site> = ligand_sites()
        .iter()
        .zip(coords)
        .map(|(s, &position)| Ad4Site { position, ..*s })
        .collect();
    let mut energy = 0.0;
    for l in &posed {
        for r in receptor_sites() {
            energy += profile.evaluate(l, &r).unwrap().energy;
        }
    }
    for &(a, b) in &intra_pairs() {
        energy += profile.evaluate(&posed[a], &posed[b]).unwrap().energy;
    }
    energy
}

fn grid_cartesian_energy(grid: &Ad4ReceptorGrid, coords: &[Vec3]) -> f64 {
    let profile = *grid.profile();
    let posed: Vec<Ad4Site> = ligand_sites()
        .iter()
        .zip(coords)
        .map(|(s, &position)| Ad4Site { position, ..*s })
        .collect();
    let mut energy = grid.evaluate_sites(&posed).unwrap().0;
    for &(a, b) in &intra_pairs() {
        energy += profile.evaluate(&posed[a], &posed[b]).unwrap().energy;
    }
    energy
}

fn cartesian_check(analytic: &[Vec3], coords: &[Vec3], energy: &dyn Fn(&[Vec3]) -> f64) -> f64 {
    let h = 1e-6;
    let mut worst: f64 = 0.0;
    for atom in 0..coords.len() {
        for axis in 0..3 {
            let shifted = |delta: f64| {
                let mut c = coords.to_vec();
                match axis {
                    0 => c[atom].x += delta,
                    1 => c[atom].y += delta,
                    _ => c[atom].z += delta,
                }
                energy(&c)
            };
            let numeric = (shifted(h) - shifted(-h)) / (2.0 * h);
            let g = analytic[atom];
            let a = [g.x, g.y, g.z][axis];
            worst = worst.max((a - numeric).abs());
            close(a, numeric, 1e-6);
        }
    }
    worst
}

fn tangent_check(analytic: &[f64], pose: &Pose, energy: &mut dyn FnMut(&Pose) -> f64) -> f64 {
    let h = 1e-6;
    let mut worst: f64 = 0.0;
    for (k, a) in analytic.iter().enumerate() {
        let mut step = vec![0.0; pose.dof()];
        step[k] = h;
        let plus = energy(&pose.retract(&step).unwrap());
        step[k] = -h;
        let minus = energy(&pose.retract(&step).unwrap());
        let numeric = (plus - minus) / (2.0 * h);
        worst = worst.max((a - numeric).abs());
        close(*a, numeric, 1e-6);
    }
    worst
}

#[test]
fn direct_gradients_match_finite_differences_in_cartesian_and_pose_coordinates() {
    let evaluator = direct();
    let mut jitter = Jitter(0x2545_f491_4f6c_dd1d);
    let mut worst: f64 = 0.0;
    for _ in 0..6 {
        let pose = jitter.pose(3);
        let mut scratch = Ad4Scratch::new();
        evaluator.evaluate(&pose, &mut scratch).unwrap();
        let coords = scratch.coordinates().to_vec();
        worst = worst.max(cartesian_check(
            scratch.atom_gradients(),
            &coords,
            &direct_cartesian_energy,
        ));
        let analytic = scratch.energy_gradient().to_vec();
        let mut probe = Ad4Scratch::new();
        worst = worst.max(tangent_check(&analytic, &pose, &mut |p| {
            evaluator.evaluate(p, &mut probe).unwrap().energy()
        }));
    }
    println!("direct worst absolute FD error {worst:e}");
    assert!(worst < 1e-6, "{worst:e}");
}

#[test]
fn grid_gradients_match_finite_differences_in_cartesian_and_pose_coordinates() {
    let evaluator = grid_evaluator(0.5, Ad4Profile::default());
    let mut jitter = Jitter(0x9e37_79b9_7f4a_7c15);
    let mut worst: f64 = 0.0;
    for _ in 0..6 {
        let pose = jitter.pose(3);
        let mut scratch = Ad4Scratch::new();
        let e = evaluator.evaluate(&pose, &mut scratch).unwrap();
        assert_eq!(e.mode, Ad4EvaluationMode::Grid);
        assert!(e.inter_terms.is_none(), "grid maps are pre-weighted sums");
        let coords = scratch.coordinates().to_vec();
        let grid = evaluator.grid();
        worst = worst.max(cartesian_check(scratch.atom_gradients(), &coords, &|c| {
            grid_cartesian_energy(grid, c)
        }));
        let analytic = scratch.energy_gradient().to_vec();
        let mut probe = Ad4Scratch::new();
        worst = worst.max(tangent_check(&analytic, &pose, &mut |p| {
            evaluator.evaluate(p, &mut probe).unwrap().energy()
        }));
    }
    println!("grid worst absolute FD error {worst:e}");
    assert!(worst < 1e-6, "{worst:e}");
}

#[test]
fn chart_gradients_are_exact_away_from_the_chart_origin() {
    let mut jitter = Jitter(0xdead_beef);
    let base = jitter.pose(3);
    let chart = LocalChart::new(base).unwrap();
    // Rotation coordinate of norm about 1: far from the origin.
    let z = vec![0.05, -0.04, 0.06, 0.7, -0.6, 0.5, 0.1, -0.15, 0.12];
    let h = 1e-6;
    let direct = direct();
    let grid = grid_evaluator(0.5, Ad4Profile::default());
    for name in ["direct", "grid"] {
        let mut scratch = Ad4Scratch::new();
        let (mut score, mut objective) = (vec![0.0; 9], vec![0.0; 9]);
        let value = |zz: &[f64], s: &mut Ad4Scratch| {
            let pose = chart.pose_at(zz).unwrap();
            match name {
                "direct" => direct.evaluate(&pose, s).unwrap().energy(),
                _ => grid.evaluate(&pose, s).unwrap().energy(),
            }
        };
        match name {
            "direct" => direct
                .evaluate_chart(&chart, &z, &mut scratch, &mut score, &mut objective)
                .unwrap(),
            _ => grid
                .evaluate_chart(&chart, &z, &mut scratch, &mut score, &mut objective)
                .unwrap(),
        };
        let mut probe = Ad4Scratch::new();
        for k in 0..9 {
            let mut plus = z.clone();
            plus[k] += h;
            let mut minus = z.clone();
            minus[k] -= h;
            let numeric = (value(&plus, &mut probe) - value(&minus, &mut probe)) / (2.0 * h);
            assert!(
                (score[k] - numeric).abs() < 1e-6,
                "{name} dof {k}: {} vs {numeric}",
                score[k]
            );
        }
        // The rotation block is not the tangent gradient.
        assert!((scratch.energy_gradient()[3] - score[3]).abs() > 1e-6);
        assert_eq!(score, objective, "{name}: box inactive");
    }
}

#[test]
fn box_penalty_is_separate_and_differentiated_apart_from_the_energy() {
    let profile = Ad4Profile::default();
    let tight = SearchBox::new(Vec3::new(1.8, 3.0, 1.0), Vec3::new(3.0, 3.0, 3.0)).unwrap();
    let boxed = Ad4DirectPoseEvaluator::new(model(profile, tight), receptor_sites()).unwrap();
    let free = direct();
    let pose = Jitter(21).pose(3);
    let (mut a, mut b) = (Ad4Scratch::new(), Ad4Scratch::new());
    let with_box = boxed.evaluate(&pose, &mut a).unwrap();
    let without = free.evaluate(&pose, &mut b).unwrap();
    assert!(with_box.box_penalty > 0.0 && without.box_penalty == 0.0);
    assert_eq!(with_box.energy(), without.energy());
    assert_eq!(a.energy_gradient(), b.energy_gradient());
    close(
        with_box.search_objective(),
        with_box.energy() + with_box.box_penalty,
        1e-14,
    );
    assert_ne!(a.objective_gradient(), a.energy_gradient());
    let mut probe = Ad4Scratch::new();
    tangent_check(a.objective_gradient(), &pose, &mut |p| {
        boxed.evaluate(p, &mut probe).unwrap().search_objective()
    });
    // Hydrogens carry no box penalty: the penalty is the sum over the seven
    // non-hydrogen atoms only.
    let h_only = SearchBox::new(Vec3::new(100.0, 100.0, 100.0), Vec3::new(1.0, 1.0, 1.0)).unwrap();
    let far = Ad4DirectPoseEvaluator::new(model(profile, h_only), receptor_sites()).unwrap();
    let mut c = Ad4Scratch::new();
    let e = far.evaluate(&pose, &mut c).unwrap();
    let expected: f64 = c
        .coordinates()
        .iter()
        .enumerate()
        .filter(|(i, _)| ![6, 8].contains(i))
        .map(|(_, &p)| h_only.penalty(p).0)
        .sum();
    close(e.box_penalty, expected, 1e-12);
    assert!(expected > 0.0);
}

#[test]
fn grid_converges_to_the_direct_energy_and_gradient() {
    // A wide cutoff keeps the hard cutoff discontinuity out of the comparison.
    let wide = Ad4Profile::new(Default::default(), 100.0).unwrap();
    let reference =
        Ad4DirectPoseEvaluator::new(model(wide, search_box()), receptor_sites()).unwrap();
    let poses: Vec<Pose> = {
        let mut j = Jitter(77);
        (0..10).map(|_| j.pose(3)).collect()
    };
    let mut errors = Vec::new();
    for spacing in [0.375, 0.25, 0.1875] {
        let grid = grid_evaluator(spacing, wide);
        let (mut e_err, mut g_sq, mut g_count): (f64, f64, usize) = (0.0, 0.0, 0);
        for pose in &poses {
            let (mut a, mut b) = (Ad4Scratch::new(), Ad4Scratch::new());
            let d = reference.evaluate(pose, &mut a).unwrap();
            let g = grid.evaluate(pose, &mut b).unwrap();
            assert_eq!(
                d.intra, g.intra,
                "intramolecular terms are analytic in both"
            );
            e_err = e_err.max((d.inter - g.inter).abs());
            for (x, y) in a.energy_gradient().iter().zip(b.energy_gradient()) {
                g_sq += (x - y) * (x - y);
                g_count += 1;
            }
        }
        // Trilinear gradients are first order and piecewise constant, so a
        // single worst component is noisy; the RMS over all poses is not.
        errors.push((spacing, e_err, (g_sq / g_count as f64).sqrt()));
    }
    println!("grid convergence (spacing, max |dE|, rms dgrad): {errors:?}");
    // The energy error falls monotonically (second order). The trilinear
    // gradient is first order and piecewise constant, so its RMS may plateau
    // between two neighboring spacings (0.25 -> 0.1875 here; it keeps falling to
    // 6e-3 at 0.09375); require the overall trend, not every step.
    assert!(
        errors[0].1 > errors[1].1 && errors[1].1 > errors[2].1,
        "{errors:?}"
    );
    assert!(errors[2].1 < 0.5 * errors[0].1, "{errors:?}");
    assert!(
        errors[0].2 > errors[1].2 && errors[2].2 <= 1.05 * errors[1].2,
        "{errors:?}"
    );
    assert!(errors[2].2 < 0.5 * errors[0].2, "{errors:?}");
}

#[test]
fn rigid_motion_of_the_whole_system_leaves_the_energy_invariant() {
    let rotation = UnitQuaternion::from_rotation_vector(Vec3::new(0.4, -1.1, 0.7)).unwrap();
    let shift = Vec3::new(5.0, -3.0, 12.0);
    let m = |v: Vec3| rotation.rotate_vec(v) + shift;
    let moved_sites: Vec<Ad4Site> = ligand_sites()
        .iter()
        .map(|s| Ad4Site {
            position: m(s.position),
            ..*s
        })
        .collect();
    let moved_kinematics = MolecularKinematics::new(
        moved_sites.iter().map(|s| s.position).collect(),
        moved_sites[2].position,
        joints(),
    )
    .unwrap();
    let huge = SearchBox::new(Vec3::ZERO, Vec3::new(1e4, 1e4, 1e4)).unwrap();
    let moved = Ad4DirectPoseEvaluator::new(
        Ad4LigandModel::new(
            moved_kinematics,
            moved_sites,
            intra_pairs(),
            3,
            Ad4Profile::default(),
            huge,
        )
        .unwrap(),
        receptor_sites()
            .iter()
            .map(|s| Ad4Site {
                position: m(s.position),
                ..*s
            })
            .collect(),
    )
    .unwrap();
    let mut pose = Jitter(3).pose(3);
    pose.translation = Vec3::ZERO;
    pose.orientation = UnitQuaternion::IDENTITY;
    let (mut a, mut b) = (Ad4Scratch::new(), Ad4Scratch::new());
    let e = direct().evaluate(&pose, &mut a).unwrap();
    let f = moved.evaluate(&pose, &mut b).unwrap();
    close(e.inter, f.inter, 1e-10);
    close(e.intra, f.intra, 1e-10);
    for (ga, gb) in a.atom_gradients().iter().zip(b.atom_gradients()) {
        let r = rotation.rotate_vec(*ga);
        close(r.x, gb.x, 1e-9);
        close(r.y, gb.y, 1e-9);
        close(r.z, gb.z, 1e-9);
    }
}

#[test]
fn excluded_pairs_do_not_enter_and_a_listed_coincident_pair_is_singular() {
    // Hydrogen 6 sits exactly on N0 (a 1-2 pair that the chemistry layer
    // excludes); the model without that pair is unaffected by the overlap.
    let mut sites = ligand_sites();
    sites[6].position = sites[0].position;
    let kin = MolecularKinematics::new(
        sites.iter().map(|s| s.position).collect(),
        sites[2].position,
        joints(),
    )
    .unwrap();
    let pairs: Vec<(usize, usize)> = intra_pairs()
        .into_iter()
        .filter(|p| p.1 != 6 && p.0 != 6)
        .collect();
    let make = |pairs: Vec<(usize, usize)>| {
        Ad4DirectPoseEvaluator::new(
            Ad4LigandModel::new(
                kin.clone(),
                sites.clone(),
                pairs,
                3,
                Ad4Profile::default(),
                search_box(),
            )
            .unwrap(),
            receptor_sites(),
        )
        .unwrap()
    };
    let mut scratch = Ad4Scratch::new();
    let pose = Pose::identity(3);
    make(pairs.clone()).evaluate(&pose, &mut scratch).unwrap();
    let mut with_pair = pairs;
    with_pair.push((0, 6));
    assert!(matches!(
        make(with_pair).evaluate(&pose, &mut scratch),
        Err(EvalError::SingularGeometry(_))
    ));
}

#[test]
fn invalid_models_maps_and_poses_fail_closed() {
    let profile = Ad4Profile::default();
    let build = |sites: Vec<Ad4Site>, pairs: Vec<(usize, usize)>| {
        Ad4LigandModel::new(kinematics(), sites, pairs, 3, profile, search_box())
    };
    let mut nan_charge = ligand_sites();
    nan_charge[3].charge = f64::NAN;
    assert!(build(nan_charge, intra_pairs()).is_err());
    let mut inf_charge = ligand_sites();
    inf_charge[3].charge = f64::INFINITY;
    assert!(build(inf_charge, intra_pairs()).is_err());
    let mut nan_position = ligand_sites();
    nan_position[1].position.x = f64::NAN;
    assert!(build(nan_position, intra_pairs()).is_err());
    assert!(
        build(ligand_sites()[..8].to_vec(), intra_pairs()).is_err(),
        "shape"
    );
    let mut moved = ligand_sites();
    moved[4].position.x += 1e-3;
    assert!(
        build(moved, intra_pairs()).is_err(),
        "reference disagreement"
    );
    assert!(build(ligand_sites(), vec![(0, 99)]).is_err());
    assert!(
        build(ligand_sites(), vec![(3, 0)]).is_err(),
        "unordered pair"
    );
    assert!(
        build(ligand_sites(), vec![(0, 3), (0, 3)]).is_err(),
        "duplicate"
    );
    assert!(Ad4DirectPoseEvaluator::new(model(profile, search_box()), vec![]).is_err());
    let mut bad_receptor = receptor_sites();
    bad_receptor[0].charge = f64::NAN;
    assert!(Ad4DirectPoseEvaluator::new(model(profile, search_box()), bad_receptor).is_err());

    // Unknown type: the grid has no map for it.
    let few = Ad4ReceptorGrid::new(
        &receptor_sites(),
        &search_box(),
        0.5,
        &profile,
        &[T::C, T::HD],
    )
    .unwrap();
    assert!(Ad4GridPoseEvaluator::new(model(profile, search_box()), few).is_err());
    // A grid built with another profile, and one that misses the box.
    let other = Ad4Profile::new(Default::default(), 6.0).unwrap();
    let grid_other =
        Ad4ReceptorGrid::new(&receptor_sites(), &search_box(), 0.5, &other, &grid_types()).unwrap();
    assert!(Ad4GridPoseEvaluator::new(model(profile, search_box()), grid_other).is_err());
    let small = SearchBox::new(Vec3::new(1.8, 3.0, 1.5), Vec3::new(8.0, 8.0, 8.0)).unwrap();
    let small_grid =
        Ad4ReceptorGrid::new(&receptor_sites(), &small, 0.5, &profile, &grid_types()).unwrap();
    assert!(Ad4GridPoseEvaluator::new(model(profile, search_box()), small_grid).is_err());

    // Pose-time failures.
    let (evaluator, mut scratch) = (direct(), Ad4Scratch::new());
    assert!(evaluator
        .evaluate(&Pose::identity(2), &mut scratch)
        .is_err());
    let mut nan = Pose::identity(3);
    nan.torsions[0] = f64::NAN;
    assert!(evaluator.evaluate(&nan, &mut scratch).is_err());
    // A receptor site exactly on a posed ligand atom is singular.
    let mut overlapping = receptor_sites();
    overlapping[0].position = ligand_sites()[1].position;
    let singular = Ad4DirectPoseEvaluator::new(model(profile, search_box()), overlapping).unwrap();
    assert!(matches!(
        singular.evaluate(&Pose::identity(3), &mut scratch),
        Err(EvalError::SingularGeometry(_))
    ));
    // Leaving the grid is out of domain, not extrapolated.
    let grid = grid_evaluator(0.5, profile);
    let mut far = Pose::identity(3);
    far.translation = Vec3::new(50.0, 0.0, 0.0);
    assert!(matches!(
        grid.evaluate(&far, &mut scratch),
        Err(EvalError::OutOfDomain(_))
    ));
}

#[test]
fn scratch_reuse_leaves_no_stale_state() {
    let evaluator = direct();
    let mut j = Jitter(9);
    let (first, second) = (j.pose(3), j.pose(3));
    let mut reused = Ad4Scratch::new();
    evaluator.evaluate(&first, &mut reused).unwrap();
    let again = evaluator.evaluate(&second, &mut reused).unwrap();
    let mut fresh = Ad4Scratch::new();
    let expected = evaluator.evaluate(&second, &mut fresh).unwrap();
    assert_eq!(again, expected);
    assert_eq!(reused.energy_gradient(), fresh.energy_gradient());
    assert_eq!(reused.objective_gradient(), fresh.objective_gradient());
    assert_eq!(reused.atom_gradients(), fresh.atom_gradients());
}

fn single_atom_model(profile: Ad4Profile) -> Ad4LigandModel {
    Ad4LigandModel::new(
        MolecularKinematics::new(vec![Vec3::ZERO], Vec3::ZERO, vec![]).unwrap(),
        vec![site([0.0; 3], T::HD, 0.19)],
        vec![],
        0,
        profile,
        search_box(),
    )
    .unwrap()
}

fn evaluation_bits(eval: Ad4PoseEvaluation) -> [u64; 12] {
    let Ad4Terms {
        vdw,
        hbond,
        elec,
        desolv,
    } = eval.inter_terms.unwrap();
    [
        eval.inter,
        vdw,
        hbond,
        elec,
        desolv,
        eval.intra,
        eval.intra_terms.vdw,
        eval.intra_terms.hbond,
        eval.intra_terms.elec,
        eval.intra_terms.desolv,
        eval.box_penalty,
        eval.torsional_penalty,
    ]
    .map(f64::to_bits)
}

fn assert_gradient_bits(left: &[f64], right: &[f64]) {
    assert_eq!(left.len(), right.len());
    for (&a, &b) in left.iter().zip(right) {
        assert_eq!(a.to_bits(), b.to_bits(), "{a} vs {b}");
    }
}

#[test]
fn direct_pruning_matches_dense_inter_sum_and_gradients_bit_for_bit() {
    let profile = Ad4Profile::default();
    let mut receptor = receptor_sites();
    // Interleave distinct cells in input order. These contacts include mixed
    // charges and types, with both retained and rejected pairs on chart moves.
    receptor.splice(
        2..2,
        [
            site([-17.0, -2.0, 4.0], T::HD, 0.19),
            site([2.3, 4.7, 5.7], T::OA, -0.38),
            site([9.4, 0.5, 0.1], T::C, 0.0),
            site([-1.1, 1.3, -3.4], T::A, -0.25),
        ],
    );
    let model = model(profile, search_box());
    let pruned = Ad4DirectPoseEvaluator::new(model.clone(), receptor.clone()).unwrap();
    // The distant site's geometry is valid, and its positive-zero pair is
    // inert. Its unindexable cell forces the original dense traversal.
    receptor.push(site([1e140, 0.0, 0.0], T::C, 0.0));
    let dense = Ad4DirectPoseEvaluator::new(model, receptor).unwrap();
    let chart = LocalChart::new(Jitter(6524).pose(3)).unwrap();
    let mut pruned_scratch = Ad4Scratch::new();
    let mut dense_scratch = Ad4Scratch::new();
    let z = [0.05, -0.04, 0.06, 0.7, -0.6, 0.5, 0.1, -0.15, 0.12];
    let translated = |distance| {
        let mut p = z;
        p[..3].fill(distance);
        p
    };
    // A finite no-contact query clears the buffer. The large negative
    // translation exercises the dense per-probe fallback.
    for coords in [z, translated(40.0), [0.0; 9], translated(-1e15), z] {
        let (mut actual_score, mut actual_objective) = ([0.0; 9], [0.0; 9]);
        let (mut expected_score, mut expected_objective) = ([0.0; 9], [0.0; 9]);
        let actual = pruned
            .evaluate_chart(
                &chart,
                &coords,
                &mut pruned_scratch,
                &mut actual_score,
                &mut actual_objective,
            )
            .unwrap();
        let expected = dense
            .evaluate_chart(
                &chart,
                &coords,
                &mut dense_scratch,
                &mut expected_score,
                &mut expected_objective,
            )
            .unwrap();
        assert_eq!(actual, expected);
        assert_eq!(evaluation_bits(actual), evaluation_bits(expected));
        for (a, b) in pruned_scratch
            .atom_gradients()
            .iter()
            .zip(dense_scratch.atom_gradients())
        {
            assert_gradient_bits(&[a.x, a.y, a.z], &[b.x, b.y, b.z]);
        }
        assert_gradient_bits(&actual_score, &expected_score);
        assert_gradient_bits(&actual_objective, &expected_objective);
    }

    let mut domain_edge = z;
    domain_edge[3..6].copy_from_slice(&[std::f64::consts::PI, 0.0, 0.0]);
    assert!(matches!(
        pruned.evaluate_chart(
            &chart,
            &domain_edge,
            &mut pruned_scratch,
            &mut [0.0; 9],
            &mut [0.0; 9],
        ),
        Err(EvalError::OutOfDomain(_))
    ));
}

#[test]
fn direct_pruning_preserves_cutoff_and_pre_cutoff_geometry_errors() {
    let profile = Ad4Profile::default();
    let cutoff = profile.cutoff_angstrom();
    let ligand = site([0.0; 3], T::HD, 0.19);
    let mut scratch = Ad4Scratch::new();
    for distance in [
        f64::from_bits(cutoff.to_bits() - 1),
        cutoff,
        f64::from_bits(cutoff.to_bits() + 1),
        1e-50,
        f64::from_bits(1),
        -0.0,
    ] {
        let receptor = site([distance, 0.0, 0.0], T::OA, -0.27);
        // Place the list origin beyond the ligand so this can also exercise
        // different cells on the two sides of the radial cutoff.
        let outlier = site([-16.0, 0.0, 0.0], T::C, 0.0);
        let direct =
            Ad4DirectPoseEvaluator::new(single_atom_model(profile), vec![outlier, receptor])
                .unwrap();
        let result = direct.evaluate(&Pose::identity(0), &mut scratch);
        match profile.evaluate(&ligand, &receptor) {
            Ok(pair) => {
                assert_eq!(result.unwrap().inter.to_bits(), pair.energy.to_bits());
                let g = scratch.atom_gradients()[0];
                assert_gradient_bits(
                    &[g.x, g.y, g.z],
                    &[
                        0.0 + pair.gradient_left.x,
                        0.0 + pair.gradient_left.y,
                        0.0 + pair.gradient_left.z,
                    ],
                );
            }
            Err(error) => assert_eq!(result.unwrap_err(), error),
        }
    }

    // Both individual positions can be finite while their pair norm or
    // the displacement itself overflows before the cutoff check.
    for (position, translation) in [
        ([f64::MAX; 3], Vec3::ZERO),
        ([0.0; 3], Vec3::new(f64::MAX, f64::MAX, 0.0)),
        ([-f64::MAX, 0.0, 0.0], Vec3::new(f64::MAX, 0.0, 0.0)),
        ([-f64::MAX, 0.0, 0.0], Vec3::new(1.0, 0.0, 0.0)),
    ] {
        let receptor = site(position, T::OA, -0.27);
        let direct =
            Ad4DirectPoseEvaluator::new(single_atom_model(profile), vec![receptor]).unwrap();
        let mut pose = Pose::identity(0);
        pose.translation = translation;
        let expected = profile
            .evaluate(
                &Ad4Site {
                    position: translation,
                    ..ligand
                },
                &receptor,
            )
            .map(|pair| pair.energy.to_bits());
        let result = direct
            .evaluate(&pose, &mut scratch)
            .map(|eval| eval.inter.to_bits());
        assert_eq!(result, expected);
    }

    for cutoff in [f64::from_bits(1), f64::MAX] {
        let extreme = Ad4Profile::new(Default::default(), cutoff).unwrap();
        for receptor in [site([3.0, 0.0, 0.0], T::OA, -0.27), ligand] {
            let direct =
                Ad4DirectPoseEvaluator::new(single_atom_model(extreme), vec![receptor]).unwrap();
            let expected = extreme
                .evaluate(&ligand, &receptor)
                .map(|pair| pair.energy.to_bits());
            let result = direct
                .evaluate(&Pose::identity(0), &mut scratch)
                .map(|eval| eval.inter.to_bits());
            assert_eq!(result, expected);
        }
    }
}

fn imported_map(scale: f64) -> fd_scoring::ad4_map::Ad4GridMap {
    use std::fmt::Write as _;
    let mut ascii = String::from("GRID_PARAMETER_FILE test.gpf\nGRID_DATA_FILE test.fld\nMACROMOLECULE test.pdbqt\nSPACING 2\nNELEMENTS 8 8 8\nCENTER 0 0 0\n");
    for iz in 0..9 {
        for iy in 0..9 {
            for ix in 0..9 {
                let (x, y, z) = (
                    (ix as f64 - 4.) * 2.,
                    (iy as f64 - 4.) * 2.,
                    (iz as f64 - 4.) * 2.,
                );
                writeln!(
                    ascii,
                    "{}",
                    scale * (1. + x + 2. * y - 3. * z + 0.01 * x * y * z)
                )
                .unwrap();
            }
        }
    }
    fd_scoring::ad4_map::Ad4GridMap::parse_ascii(&ascii).unwrap()
}

#[test]
fn imported_maps_chart_derivatives_and_separate_weighted_terms() {
    use fd_scoring::ad4_map::Ad4MapSet;
    use fd_scoring::ad4_pose::Ad4ImportedMapPoseEvaluator;
    let make_model = || {
        model(
            Ad4Profile::default(),
            SearchBox::new(Vec3::ZERO, Vec3::new(16., 16., 16.)).unwrap(),
        )
    };
    let affinity = grid_types()
        .into_iter()
        .map(|t| (t, imported_map(1.0)))
        .collect();
    let maps = Ad4MapSet::new(affinity, imported_map(-0.8), imported_map(1.2)).unwrap();
    let eval = Ad4ImportedMapPoseEvaluator::new(make_model(), maps).unwrap();
    let mut scratch = Ad4Scratch::new();
    let reference = eval.evaluate(&Pose::identity(3), &mut scratch).unwrap();
    let direct_formula: f64 = ligand_sites()
        .iter()
        .map(|s| {
            let p = s.position;
            (1.0 + p.x + 2.0 * p.y - 3.0 * p.z + 0.01 * p.x * p.y * p.z)
                * (1.0 - 0.8 * s.charge + 1.2 * s.charge.abs())
        })
        .sum();
    close(reference.inter, direct_formula, 1e-11);
    close(
        reference.intra,
        direct()
            .evaluate(&Pose::identity(3), &mut scratch)
            .unwrap()
            .intra,
        1e-12,
    );
    assert!(reference.inter_terms.is_none());
    assert_eq!(reference.mode, Ad4EvaluationMode::ImportedAutoGrid);
    let chart = LocalChart::new(Jitter(54321).pose(3)).unwrap();
    let z = [0.1, -0.2, 0.15, 0.17, -0.23, 0.31, 0.07, -0.3, 0.15];
    let mut grad = [0.; 9];
    let mut obj = [0.; 9];
    eval.evaluate_chart(&chart, &z, &mut scratch, &mut grad, &mut obj)
        .unwrap();
    for k in 0..9 {
        let energy = |delta: f64| {
            let mut point = z;
            point[k] += delta;
            eval.evaluate(&chart.pose_at(&point).unwrap(), &mut Ad4Scratch::new())
                .unwrap()
                .energy()
        };
        close(grad[k], (energy(1e-6) - energy(-1e-6)) / 2e-6, 3e-7);
        close(grad[k], obj[k], 1e-12);
    }
    let incomplete = Ad4MapSet::new(
        vec![(T::C, imported_map(1.))],
        imported_map(0.),
        imported_map(0.),
    )
    .unwrap();
    assert!(Ad4ImportedMapPoseEvaluator::new(make_model(), incomplete).is_err());
    let outside = Pose {
        translation: Vec3::new(20., 0., 0.),
        ..Pose::identity(3)
    };
    assert!(matches!(
        eval.evaluate(&outside, &mut scratch),
        Err(EvalError::OutOfDomain(_))
    ));
}
