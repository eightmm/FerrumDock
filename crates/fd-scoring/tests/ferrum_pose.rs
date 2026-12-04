//! WS23 F02/F03: pose-dependent S0/S1 evaluation, chart-projected gradients.
use fd_core::{
    EvalError, LocalChart, MolecularKinematics, Pose, TorsionJoint, UnitQuaternion, Vec3,
};
use fd_scoring::ferrum::{evaluate_s0, evaluate_s1, FerrumAtom, IntraPair, IntraScale};
use fd_scoring::ferrum_interactions::{ChargeGroup, HbondFeatures, HbondSite, InteractionFeatures};
use fd_scoring::ferrum_pose::{FerrumPoseEvaluator, FerrumScratch};
use fd_scoring::SearchBox;

fn atom(z: u8, x: f64, y: f64, z_coord: f64) -> FerrumAtom {
    FerrumAtom {
        atomic_number: z,
        position: Vec3::new(x, y, z_coord),
    }
}

fn site(atom: usize, neighbors: &[usize], target_cosine: f64) -> HbondSite {
    HbondSite {
        atom,
        neighbors: neighbors.to_vec(),
        target_cosine,
    }
}

fn close(a: f64, b: f64, tol: f64) {
    assert!(
        (a - b).abs() <= tol * (1.0 + a.abs().max(b.abs())),
        "{a} vs {b}"
    );
}

struct Fixture {
    receptor: Vec<FerrumAtom>,
    /// Heavy-atom rows at the reference conformer.
    ligand: Vec<FerrumAtom>,
    /// Row -> prepared atom index (hydrogens 6 and 8 are skipped).
    heavy_atoms: Vec<usize>,
    intra: Vec<IntraPair>,
    reference: Vec<Vec3>,
    pivot: Vec3,
    joints: Vec<TorsionJoint>,
    rec_features: InteractionFeatures,
    lig_features: InteractionFeatures,
}

impl Fixture {
    fn kinematics(&self) -> MolecularKinematics {
        MolecularKinematics::new(self.reference.clone(), self.pivot, self.joints.clone()).unwrap()
    }
    fn s0(&self) -> FerrumPoseEvaluator {
        FerrumPoseEvaluator::new(
            &self.receptor,
            &self.ligand,
            &self.heavy_atoms,
            &self.intra,
            self.kinematics(),
        )
        .unwrap()
    }
    fn s1(&self) -> FerrumPoseEvaluator {
        FerrumPoseEvaluator::new_s1(
            &self.receptor,
            &self.ligand,
            &self.heavy_atoms,
            &self.intra,
            self.kinematics(),
            &self.rec_features,
            &self.lig_features,
        )
        .unwrap()
    }
    /// Same chemistry rigidly moved by `rotation` and `shift`.
    fn moved(&self, rotation: &UnitQuaternion, shift: Vec3) -> Fixture {
        let m = |v: Vec3| rotation.rotate_vec(v) + shift;
        let atoms = |a: &[FerrumAtom]| -> Vec<FerrumAtom> {
            a.iter()
                .map(|x| FerrumAtom {
                    position: m(x.position),
                    ..*x
                })
                .collect()
        };
        Fixture {
            receptor: atoms(&self.receptor),
            ligand: atoms(&self.ligand),
            heavy_atoms: self.heavy_atoms.clone(),
            intra: self.intra.clone(),
            reference: self.reference.iter().map(|&v| m(v)).collect(),
            pivot: m(self.pivot),
            joints: self.joints.clone(),
            rec_features: self.rec_features.clone(),
            lig_features: self.lig_features.clone(),
        }
    }
}

/// Two idealized H-bonds (ligand donor N0 -> receptor acceptor O1; receptor
/// donor N3 -> ligand acceptor O3), a charge pair and a hydrophobic contact,
/// on a ligand with three torsions, two of them nested, and two hydrogens.
fn fixture() -> Fixture {
    let receptor = vec![
        atom(6, -1.21, -0.03, 0.05),
        atom(8, 0.05, 0.0, -0.04),
        atom(6, -1.182, 0.72, 8.0),
        atom(7, 0.0, 0.0, 8.0),
        atom(6, 1.172, 0.7, 8.03),
        atom(6, 3.0, 6.4, 0.0),
        atom(8, 0.27, 0.35, -2.08),
        atom(6, -0.23, -0.45, -2.88),
        atom(16, 6.9, 2.6, 2.6),
    ];
    // Prepared order; indices 6 and 8 are hydrogens.
    let prepared = vec![
        atom(7, 1.55, 2.431, 0.12),
        atom(6, 2.9, 2.611, -0.1),
        atom(6, 0.65, 3.774, 0.08),
        atom(8, -0.1, -2.78, 8.1),
        atom(6, 1.125, -3.565, 8.04),
        atom(8, 2.06, -2.45, 8.0),
        atom(1, 1.55, 1.45, 0.12),
        atom(6, 4.2, 2.9, 0.2),
        atom(1, 4.6, 3.7, 0.5),
    ];
    let heavy_atoms = vec![0, 1, 2, 3, 4, 5, 7];
    let ligand: Vec<FerrumAtom> = heavy_atoms.iter().map(|&i| prepared[i]).collect();
    let pair = |a, b, scale| IntraPair { a, b, scale };
    let intra = vec![
        pair(6, 2, IntraScale::Nonbonded),
        pair(6, 0, IntraScale::OneFour),
        pair(1, 2, IntraScale::OneFour),
        pair(0, 5, IntraScale::Nonbonded),
        pair(3, 5, IntraScale::Nonbonded),
    ];
    let joints = vec![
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
    ];
    let rec_features = InteractionFeatures {
        hydrophobes: vec![5, 8],
        charge_groups: vec![ChargeGroup {
            members: vec![(1, 1.0)],
            charge: -1,
        }],
        hbond: HbondFeatures {
            donors: vec![site(3, &[2, 4], 1.0)],
            acceptors: vec![site(1, &[0], 0.5), site(6, &[7], 0.5)],
        },
    };
    let lig_features = InteractionFeatures {
        hydrophobes: vec![1, 6],
        charge_groups: vec![ChargeGroup {
            members: vec![(0, 1.0)],
            charge: 1,
        }],
        hbond: HbondFeatures {
            donors: vec![site(0, &[1, 2], 1.0)],
            acceptors: vec![site(3, &[4], 0.5), site(5, &[4], 0.5)],
        },
    };
    Fixture {
        receptor,
        ligand,
        heavy_atoms,
        intra,
        reference: prepared.iter().map(|a| a.position).collect(),
        pivot: prepared[2].position,
        joints,
        rec_features,
        lig_features,
    }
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
        // Small enough to stay out of the hard steric wall, where gradients
        // of thousands of kcal/mol/A would swamp an absolute FD comparison.
        let omega = Vec3::new(self.next(0.1), self.next(0.1), self.next(0.1));
        Pose {
            translation: Vec3::new(self.next(0.1), self.next(0.1), self.next(0.1)),
            orientation: UnitQuaternion::from_rotation_vector(omega).unwrap(),
            torsions: (0..torsions).map(|_| self.next(0.2)).collect(),
        }
    }
}

#[test]
fn identity_pose_reproduces_the_one_shot_references_and_zeroes_hydrogen_gradients() {
    let f = fixture();
    let mut scratch = FerrumScratch::new();
    let pose = Pose::identity(3);
    let s0 = f.s0().evaluate(&pose, &mut scratch).unwrap();
    let reference = evaluate_s0(&f.receptor, &f.ligand, &f.intra).unwrap();
    assert_eq!(s0.terms.physical, reference.terms);
    assert_eq!(s0.terms.interaction_total(), 0.0);
    assert_eq!(s0.profile, fd_scoring::ferrum::PROFILE_ID);
    for (row, &atom) in f.heavy_atoms.iter().enumerate() {
        assert_eq!(
            scratch.heavy_gradients()[row],
            reference.ligand_gradients[row]
        );
        assert_eq!(
            scratch.atom_gradients()[atom],
            reference.ligand_gradients[row]
        );
    }
    for hydrogen in [6, 8] {
        assert_eq!(scratch.atom_gradients()[hydrogen], Vec3::ZERO);
    }

    let s1 = f.s1().evaluate(&pose, &mut scratch).unwrap();
    let reference = evaluate_s1(
        &f.receptor,
        &f.ligand,
        &f.intra,
        &f.rec_features,
        &f.lig_features,
    )
    .unwrap();
    assert_eq!(s1.terms, reference.terms);
    assert_eq!(s1.profile, fd_scoring::ferrum::S1_PROFILE_ID);
    assert!(s1.terms.hydrogen_bond < -0.05, "{:?}", s1.terms);
    assert!(s1.terms.hydrophobic < 0.0 && s1.terms.screened_formal_charge < 0.0);
    assert!(s1.terms.physical.intra_lj_repulsive != 0.0);
    for (row, g) in reference.ligand_gradients.iter().enumerate() {
        assert_eq!(scratch.heavy_gradients()[row], *g);
    }
}

#[test]
fn cartesian_and_tangent_gradients_match_finite_differences() {
    let f = fixture();
    let h = 1e-6;
    let mut jitter = Jitter(0x2545_f491_4f6c_dd1d);
    for (name, evaluator) in [("S0", f.s0()), ("S1", f.s1())] {
        let mut scratch = FerrumScratch::new();
        let mut worst: f64 = 0.0;
        for sample in 0..8 {
            let pose = jitter.pose(3);
            let e = evaluator.evaluate(&pose, &mut scratch).unwrap();
            if name == "S1" {
                assert!(e.terms.interaction_total() != 0.0, "inactive S1 pose");
            }
            let energy =
                |p: &Pose, s: &mut FerrumScratch| evaluator.evaluate(p, s).unwrap().energy();
            let analytic = scratch.energy_gradient().to_vec();
            let heavy = scratch
                .coordinates()
                .iter()
                .enumerate()
                .filter(|(i, _)| f.heavy_atoms.contains(i))
                .map(|(_, c)| *c)
                .collect::<Vec<_>>();
            let heavy_gradients = scratch.heavy_gradients().to_vec();
            // Pose tangent: every translation, rotation and torsion component.
            let mut probe = FerrumScratch::new();
            for k in 0..pose.dof() {
                let mut step = vec![0.0; pose.dof()];
                step[k] = h;
                let plus = energy(&pose.retract(&step).unwrap(), &mut probe);
                step[k] = -h;
                let minus = energy(&pose.retract(&step).unwrap(), &mut probe);
                let numeric = (plus - minus) / (2.0 * h);
                worst = worst.max((analytic[k] - numeric).abs());
                close(analytic[k], numeric, 1e-6);
            }
            // Cartesian heavy-atom coordinates, S1 neighbor atoms included.
            for row in 0..heavy.len() {
                for axis in 0..3 {
                    let mut value = |delta: f64| {
                        let mut moved = heavy.clone();
                        match axis {
                            0 => moved[row].x += delta,
                            1 => moved[row].y += delta,
                            _ => moved[row].z += delta,
                        }
                        evaluator
                            .evaluate_heavy(&moved, &mut probe)
                            .unwrap()
                            .energy()
                    };
                    let numeric = (value(h) - value(-h)) / (2.0 * h);
                    let g = heavy_gradients[row];
                    let analytic = [g.x, g.y, g.z][axis];
                    worst = worst.max((analytic - numeric).abs());
                    close(analytic, numeric, 1e-6);
                }
            }
            let _ = sample;
        }
        println!("{name} pose-tangent + Cartesian worst FD error over 8 poses {worst:e}");
        assert!(worst < 1e-6, "{name} worst FD error {worst:e}");
    }
}

#[test]
fn chart_gradients_use_the_exact_left_jacobian_away_from_the_origin() {
    let f = fixture();
    let mut jitter = Jitter(0x9e37_79b9_7f4a_7c15);
    let base = jitter.pose(3);
    let chart = LocalChart::new(base).unwrap();
    let h = 1e-6;
    let evaluator = f.s1();
    let mut scratch = FerrumScratch::new();
    // Large rotation coordinate, far from the chart origin.
    let mut z = vec![0.1, -0.05, 0.08, 0.7, -0.6, 0.5, 0.1, -0.2, 0.15];
    z[3] += jitter.next(0.1);
    let mut score = vec![0.0; 9];
    let mut objective = vec![0.0; 9];
    evaluator
        .evaluate_chart(&chart, &z, &mut scratch, &mut score, &mut objective)
        .unwrap();
    assert_eq!(
        score, objective,
        "no box: objective gradient is the score's"
    );
    let mut probe = FerrumScratch::new();
    let mut worst: f64 = 0.0;
    for k in 0..9 {
        let mut value = |delta: f64| {
            let mut zz = z.clone();
            zz[k] += delta;
            let pose = chart.pose_at(&zz).unwrap();
            evaluator.evaluate(&pose, &mut probe).unwrap().energy()
        };
        let numeric = (value(h) - value(-h)) / (2.0 * h);
        worst = worst.max((score[k] - numeric).abs());
        close(score[k], numeric, 1e-6);
    }
    println!("chart worst FD error {worst:e}");
    // Not the tangent gradient: the rotation block differs by the Jacobian.
    assert!((scratch.energy_gradient()[3] - score[3]).abs() > 1e-6);
    // Outside the chart radius the evaluation is refused, not extrapolated.
    z[3] = 4.0;
    assert!(matches!(
        evaluator.evaluate_chart(&chart, &z, &mut scratch, &mut score, &mut objective),
        Err(EvalError::OutOfDomain(_))
    ));
}

#[test]
fn box_penalty_is_reported_and_differentiated_apart_from_the_score() {
    let f = fixture();
    let plain = f.s1();
    // A box that excludes part of the ligand at the reference pose.
    let search_box = SearchBox::new(Vec3::new(1.0, 1.0, 1.0), Vec3::new(3.0, 3.0, 3.0)).unwrap();
    let boxed = f.s1().with_search_box(search_box).unwrap();
    let mut jitter = Jitter(7);
    let pose = jitter.pose(3);
    let (mut a, mut b) = (FerrumScratch::new(), FerrumScratch::new());
    let free = plain.evaluate(&pose, &mut a).unwrap();
    let restrained = boxed.evaluate(&pose, &mut b).unwrap();
    assert_eq!(free.box_penalty, 0.0);
    assert!(restrained.box_penalty > 0.0);
    assert_eq!(free.terms, restrained.terms, "the score ignores the box");
    close(
        restrained.search_objective(),
        restrained.energy() + restrained.box_penalty,
        1e-14,
    );
    assert_eq!(a.energy_gradient(), b.energy_gradient());
    assert!(a.objective_gradient() == a.energy_gradient());
    let h = 1e-6;
    let mut probe = FerrumScratch::new();
    for k in 0..pose.dof() {
        let mut value = |delta: f64| {
            let mut step = vec![0.0; pose.dof()];
            step[k] = delta;
            boxed
                .evaluate(&pose.retract(&step).unwrap(), &mut probe)
                .unwrap()
                .search_objective()
        };
        close(
            b.objective_gradient()[k],
            (value(h) - value(-h)) / (2.0 * h),
            1e-6,
        );
    }
    assert_ne!(b.objective_gradient(), b.energy_gradient());
}

#[test]
fn rigid_motion_of_receptor_and_reference_leaves_energy_and_rotates_gradients() {
    let f = fixture();
    let rotation = UnitQuaternion::from_rotation_vector(Vec3::new(0.4, -1.1, 0.7)).unwrap();
    let moved = f.moved(&rotation, Vec3::new(5.0, -3.0, 12.0));
    let mut pose = Jitter(11).pose(3);
    pose.translation = Vec3::ZERO;
    pose.orientation = UnitQuaternion::IDENTITY;
    for (a, b) in [(f.s0(), moved.s0()), (f.s1(), moved.s1())] {
        let (mut sa, mut sb) = (FerrumScratch::new(), FerrumScratch::new());
        let ea = a.evaluate(&pose, &mut sa).unwrap();
        let eb = b.evaluate(&pose, &mut sb).unwrap();
        close(ea.energy(), eb.energy(), 1e-10);
        close(ea.terms.hydrogen_bond, eb.terms.hydrogen_bond, 1e-10);
        for (ga, gb) in sa.heavy_gradients().iter().zip(sb.heavy_gradients()) {
            let rotated = rotation.rotate_vec(*ga);
            close(rotated.x, gb.x, 1e-9);
            close(rotated.y, gb.y, 1e-9);
            close(rotated.z, gb.z, 1e-9);
        }
    }
}

#[test]
fn scratch_reuse_leaves_no_stale_state() {
    let f = fixture();
    let evaluator = f
        .s1()
        .with_search_box(
            SearchBox::new(Vec3::new(1.0, 1.0, 1.0), Vec3::new(3.0, 3.0, 3.0)).unwrap(),
        )
        .unwrap();
    let mut jitter = Jitter(99);
    let (first, second) = (jitter.pose(3), jitter.pose(3));
    let mut reused = FerrumScratch::new();
    evaluator.evaluate(&first, &mut reused).unwrap();
    let again = evaluator.evaluate(&second, &mut reused).unwrap();
    let mut fresh = FerrumScratch::new();
    let expected = evaluator.evaluate(&second, &mut fresh).unwrap();
    assert_eq!(again, expected);
    assert_eq!(reused.energy_gradient(), fresh.energy_gradient());
    assert_eq!(reused.objective_gradient(), fresh.objective_gradient());
    assert_eq!(reused.atom_gradients(), fresh.atom_gradients());
}

#[test]
fn degenerate_site_geometry_stays_finite_and_contributes_nothing() {
    let f = fixture();
    let evaluator = f.s1();
    let mut scratch = FerrumScratch::new();
    let baseline = evaluator
        .evaluate(&Pose::identity(3), &mut scratch)
        .unwrap();
    // Collapse the donor's neighbors onto it: bond quality 0 removes the row
    // instead of producing NaN.
    let mut heavy: Vec<Vec3> = f.ligand.iter().map(|a| a.position).collect();
    heavy[1] = heavy[0] + Vec3::new(0.02, 0.0, 0.0);
    heavy[2] = heavy[0] + Vec3::new(0.0, 0.02, 0.0);
    let e = evaluator.evaluate_heavy(&heavy, &mut scratch).unwrap();
    assert!(e.terms.hydrogen_bond.is_finite());
    assert!(e.terms.hydrogen_bond > baseline.terms.hydrogen_bond);
    assert!(scratch.heavy_gradients().iter().all(|g| g.is_finite()));
}

#[test]
fn invalid_maps_features_and_singular_overlaps_fail_closed() {
    let f = fixture();
    let build = |heavy: &[usize], ligand: &[FerrumAtom]| {
        FerrumPoseEvaluator::new(&f.receptor, ligand, heavy, &f.intra, f.kinematics())
    };
    assert!(build(&f.heavy_atoms[..6], &f.ligand).is_err(), "short map");
    let mut repeated = f.heavy_atoms.clone();
    repeated[6] = repeated[5];
    assert!(build(&repeated, &f.ligand).is_err(), "repeated atom");
    let mut out_of_range = f.heavy_atoms.clone();
    out_of_range[6] = 9;
    assert!(build(&out_of_range, &f.ligand).is_err(), "out of range");
    let mut swapped = f.heavy_atoms.clone();
    swapped.swap(0, 1);
    assert!(
        build(&swapped, &f.ligand).is_err(),
        "map that disagrees with the kinematics reference"
    );
    let mut shifted = f.ligand.clone();
    shifted[3].position.x += 1e-3;
    assert!(build(&f.heavy_atoms, &shifted).is_err(), "moved reference");

    let s1 = |rec: &InteractionFeatures, lig: &InteractionFeatures| {
        FerrumPoseEvaluator::new_s1(
            &f.receptor,
            &f.ligand,
            &f.heavy_atoms,
            &f.intra,
            f.kinematics(),
            rec,
            lig,
        )
    };
    let mut missing_neighbor = f.lig_features.clone();
    missing_neighbor.hbond.donors[0].neighbors.clear();
    assert!(s1(&f.rec_features, &missing_neighbor).is_err());
    let mut bad_index = f.lig_features.clone();
    bad_index.hydrophobes.push(7);
    assert!(s1(&f.rec_features, &bad_index).is_err(), "row out of range");
    let mut self_neighbor = f.rec_features.clone();
    self_neighbor.hbond.acceptors[0].neighbors = vec![1];
    assert!(s1(&self_neighbor, &f.lig_features).is_err());

    let evaluator = f.s1();
    let mut scratch = FerrumScratch::new();
    assert!(
        evaluator
            .evaluate(&Pose::identity(2), &mut scratch)
            .is_err(),
        "wrong torsion count"
    );
    let mut nan = Pose::identity(3);
    nan.torsions[1] = f64::NAN;
    assert!(evaluator.evaluate(&nan, &mut scratch).is_err());
    // A ligand heavy atom exactly on a receptor atom is a singular overlap.
    let mut heavy: Vec<Vec3> = f.ligand.iter().map(|a| a.position).collect();
    heavy[0] = f.receptor[1].position;
    assert!(matches!(
        evaluator.evaluate_heavy(&heavy, &mut scratch),
        Err(EvalError::SingularGeometry(_))
    ));
    assert!(evaluator.evaluate_heavy(&heavy[..6], &mut scratch).is_err());
    heavy[0] = Vec3::new(f64::NAN, 0.0, 0.0);
    assert!(evaluator.evaluate_heavy(&heavy, &mut scratch).is_err());
}
