use fd_core::Vec3;
use fd_cuda::{ad4, CudaSession};
use fd_scoring::ad4::{Ad4AtomType, Ad4Profile, Ad4Site, Ad4Terms};

#[test]
#[ignore = "requires live NVIDIA GPU and bundled Rust PTX"]
fn live_ad4_components_and_gradients_match_fp64_for_charged_and_hbond_pairs() {
    use Ad4AtomType::*;
    let session = CudaSession::new(0).unwrap();
    let shift = Vec3::new(1e9, -1e9, 5e8);
    let site = |x, y, z, atom_type, charge| Ad4Site {
        position: Vec3::new(x, y, z) + shift,
        atom_type,
        charge,
    };
    let mut receptor = vec![site(0.0, 0.0, 0.0, OA, -0.45), site(-1.0, 0.5, 1.0, C, 0.2)];
    // Dense contacts exercise all four warps and the next 128-site stride.
    receptor.extend((0..130).map(|i| {
        site(
            f64::from(i % 5) * 0.25,
            -2.5 - f64::from(i / 5 % 5) * 0.25,
            f64::from(i / 25) * 0.25,
            C,
            0.125,
        )
    }));
    let ligand = [
        site(1.95, 0.0, 0.0, HD, 0.4),
        site(3.125, 1.5, 0.5, N, -0.3),
        site(8.0, 0.0, 0.0, Cl, 0.0),
    ];
    let profile = Ad4Profile::default();
    let result =
        ad4::evaluate_direct(&session, &receptor, &ligand, &[(0, 2), (1, 2)], &profile).unwrap();
    let mut inter = Ad4Terms::default();
    let mut intra = Ad4Terms::default();
    let mut gradient = [Vec3::ZERO; 3];
    let add = |sum: &mut Ad4Terms, t: Ad4Terms| {
        sum.vdw += t.vdw;
        sum.hbond += t.hbond;
        sum.elec += t.elec;
        sum.desolv += t.desolv;
    };
    for (i, a) in ligand.iter().enumerate() {
        for b in &receptor {
            let pair = profile.evaluate(a, b).unwrap();
            add(&mut inter, pair.terms);
            gradient[i] = gradient[i] + pair.gradient_left;
        }
    }
    for (i, j) in [(0, 2), (1, 2)] {
        let pair = profile.evaluate(&ligand[i], &ligand[j]).unwrap();
        add(&mut intra, pair.terms);
        gradient[i] = gradient[i] + pair.gradient_left;
        gradient[j] = gradient[j] + pair.gradient_right;
    }
    let close = |a: f64, b: f64| assert!((a - b).abs() < 3e-5 + 4e-5 * b.abs(), "{a} vs {b}");
    for (gpu, cpu) in [(result.inter, inter), (result.intra, intra)] {
        close(gpu.vdw, cpu.vdw);
        close(gpu.hbond, cpu.hbond);
        close(gpu.elec, cpu.elec);
        close(gpu.desolv, cpu.desolv);
    }
    for (g, r) in result.gradients.iter().zip(gradient) {
        close(g.x, r.x);
        close(g.y, r.y);
        close(g.z, r.z);
    }
    assert!(ad4::evaluate_direct(&session, &receptor, &[receptor[0]], &[], &profile).is_err());
}

#[test]
#[ignore = "requires live NVIDIA GPU and bundled Rust PTX"]
fn live_ad4_native_grid_nodes_match_cpu_signed_and_absolute_charge_channels() {
    use fd_scoring::{Ad4ReceptorGrid, SearchBox};
    use Ad4AtomType::{C, HD, OA};
    let session = CudaSession::new(0).unwrap();
    let receptor = [Ad4Site {
        position: Vec3::new(3.2, 1.75, 2.25),
        atom_type: OA,
        charge: -0.45,
    }];
    let bbox = SearchBox::new(Vec3::ZERO, Vec3::new(1., 2., 3.)).unwrap();
    let types = [C, HD];
    let profile = Ad4Profile::default();
    let cpu = Ad4ReceptorGrid::new(&receptor, &bbox, 0.5, &profile, &types).unwrap();
    let gpu = ad4::build_analytic_grid(&session, &receptor, &types, &bbox, 0.5, &profile).unwrap();
    let [nx, ny, nz] = cpu.nodes();
    let nodes = nx * ny * nz;
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                let idx = (k * ny + j) * nx + i;
                for (t, atom_type) in types.into_iter().enumerate() {
                    for charge in [-0.75_f64, 0., 0.5] {
                        let position =
                            bbox.min_corner() + Vec3::new(i as f64, j as f64, k as f64) * 0.5;
                        let expected = cpu
                            .evaluate_site(&Ad4Site {
                                position,
                                atom_type,
                                charge,
                            })
                            .unwrap()
                            .energy;
                        let actual = f64::from(gpu.values()[t * nodes + idx])
                            + charge * f64::from(gpu.values()[2 * nodes + idx])
                            + charge.abs() * f64::from(gpu.values()[3 * nodes + idx]);
                        assert!((expected - actual).abs() <= 3e-5 + expected.abs() * 4e-5);
                    }
                }
            }
        }
    }
}

#[test]
#[ignore = "requires live NVIDIA GPU"]
fn live_native_grid_radial_anchor_and_grid_opt00() {
    use fd_core::{MolecularKinematics, Pose, TorsionJoint};
    use fd_scoring::SearchBox;
    let session = CudaSession::new(0).unwrap();
    let c = |p, charge| Ad4Site {
        position: p,
        atom_type: Ad4AtomType::C,
        charge,
    };
    let receptor = [c(Vec3::new(0., 4., 4.), 0.25)];
    let bbox = SearchBox::new(Vec3::new(6., 4., 4.), Vec3::new(4., 4., 4.)).unwrap();
    let profile = Ad4Profile::default();
    let grid =
        ad4::build_analytic_grid(&session, &receptor, &[Ad4AtomType::C], &bbox, 0.5, &profile)
            .unwrap();
    let stride = 9 * 9 * 9;
    let idx = 9 * (4 + 9 * 4);
    for (channel, expected) in [
        -0.02520091106993145,
        0.15704206715305696,
        0.025292718614025617,
    ]
    .into_iter()
    .enumerate()
    {
        assert!((f64::from(grid.values()[channel * stride + idx]) - expected).abs() < 1e-6);
    }
    let ligand = [
        c(Vec3::new(4.2, 3.7, 3.6), 0.3),
        c(Vec3::new(5.3, 3.9, 3.8), 0.1),
        c(Vec3::new(6.3, 4.7, 4.3), -0.3),
        c(Vec3::new(7.65, 4.1, 3.8), -0.2),
    ];
    let kin = MolecularKinematics::new(
        ligand.iter().map(|a| a.position).collect(),
        ligand[0].position,
        vec![TorsionJoint {
            parent_atom: 1,
            child_atom: 2,
            moving_atoms: vec![3],
        }],
    )
    .unwrap();
    let mut pose = Pose::identity(1);
    pose.torsions[0] = 0.2;
    let req = ad4::GridOptRequest {
        grid: &grid,
        ligand: &ligand,
        pairs: &[(0, 3)],
        kinematics: &kin,
        pose: &pose,
        search_box: &bbox,
        torsion_count: 3,
        options: fd_cuda::LocalOptOptions {
            max_evaluations: 20,
            ..Default::default()
        },
    };
    let initial = ad4::evaluate_grid_pose(&session, &req, true).unwrap();
    let reference_grid =
        fd_scoring::Ad4ReceptorGrid::new(&receptor, &bbox, 0.5, &profile, &[Ad4AtomType::C])
            .unwrap();
    let model = fd_scoring::ad4_pose::Ad4LigandModel::new(
        kin.clone(),
        ligand.to_vec(),
        vec![(0, 3)],
        3,
        profile,
        bbox,
    )
    .unwrap();
    let evaluator = fd_scoring::ad4_pose::Ad4GridPoseEvaluator::new(model, reference_grid).unwrap();
    let mut scratch = fd_scoring::ad4_pose::Ad4Scratch::new();
    let expected = evaluator.evaluate(&pose, &mut scratch).unwrap();
    assert!((initial.inter - expected.inter).abs() < 2e-5);
    assert!((initial.intra - expected.intra).abs() < 2e-5);
    for (g, r) in initial
        .atom_gradients
        .unwrap()
        .iter()
        .zip(scratch.atom_gradients())
    {
        assert!((*g - *r).norm() < 1e-4);
    }
    let base_eval = ad4::minimize_grid_opt00(
        &session,
        &ad4::GridOptRequest {
            options: fd_cuda::LocalOptOptions {
                max_evaluations: 1,
                ..req.options
            },
            ..req
        },
    )
    .unwrap();
    let cpu_norm = scratch
        .objective_gradient()
        .iter()
        .map(|g| g * g)
        .sum::<f64>()
        .sqrt();
    assert!((f64::from(base_eval.summary.gradient_norm) - cpu_norm).abs() < 1e-4);
    let result = ad4::minimize_grid_opt00(&session, &req).unwrap();
    assert!(result.summary.iterations > 0 && result.summary.evaluations <= 20);
    let final_ref = evaluator.evaluate(&result.pose, &mut scratch).unwrap();
    assert!((final_ref.search_objective() - f64::from(result.summary.total_energy)).abs() < 1e-4);
    assert!(final_ref.search_objective() < expected.search_objective());
    assert_eq!(result.torsional_penalty, expected.torsional_penalty);
    let outside = Pose {
        translation: Vec3::new(100., 0., 0.),
        ..pose.clone()
    };
    let outside = ad4::GridOptRequest {
        pose: &outside,
        ..req
    };
    assert!(ad4::evaluate_grid_pose(&session, &outside, false).is_err());
    assert!(ad4::minimize_grid_opt00(&session, &outside).is_err());
}

#[test]
#[ignore = "requires live NVIDIA GPU"]
fn live_ad4_nonidentity_decimal_frame_matches_fp64_interpolation() {
    use fd_core::{MolecularKinematics, Pose, TorsionJoint, UnitQuaternion};
    use fd_scoring::ad4_pose::{Ad4GridPoseEvaluator, Ad4LigandModel, Ad4Scratch};
    use fd_scoring::{Ad4ReceptorGrid, SearchBox};
    let session = CudaSession::new(0).unwrap();
    let atom = |position, charge| Ad4Site {
        position,
        atom_type: Ad4AtomType::C,
        charge,
    };
    let receptor = [atom(Vec3::new(-0.2, 3.9, 4.35), 0.25)];
    let ligand = [
        atom(Vec3::new(4.21, 3.78, 3.64), 0.3),
        atom(Vec3::new(5.32, 3.89, 3.86), 0.1),
        atom(Vec3::new(6.38, 4.75, 4.31), -0.3),
        atom(Vec3::new(7.63, 4.14, 3.82), -0.2),
    ];
    let kin = MolecularKinematics::new(
        ligand.iter().map(|a| a.position).collect(),
        Vec3::new(5.21, 4.13, 4.02),
        vec![TorsionJoint {
            parent_atom: 1,
            child_atom: 2,
            moving_atoms: vec![3],
        }],
    )
    .unwrap();
    let bounds = SearchBox::new(Vec3::new(6.01, 4.17, 4.03), Vec3::new(5.4, 5.4, 5.4)).unwrap();
    let profile = Ad4Profile::default();
    let types = [Ad4AtomType::C];
    let gpu =
        ad4::build_analytic_grid(&session, &receptor, &types, &bounds, 0.45, &profile).unwrap();
    let cpu = Ad4ReceptorGrid::new(&receptor, &bounds, 0.45, &profile, &types).unwrap();
    let model = Ad4LigandModel::new(
        kin.clone(),
        ligand.to_vec(),
        vec![(0, 3)],
        1,
        profile,
        bounds,
    )
    .unwrap();
    let reference = Ad4GridPoseEvaluator::new(model, cpu).unwrap();
    let mut scratch = Ad4Scratch::new();
    for sign in [-1.0, 1.0] {
        let pose = Pose {
            translation: Vec3::new(0.29, -0.31, 0.19) * sign,
            orientation: UnitQuaternion::from_rotation_vector(Vec3::new(0.22, -0.13, 0.31) * sign)
                .unwrap(),
            torsions: vec![0.4 * sign],
        };
        let req = ad4::GridOptRequest {
            grid: &gpu,
            ligand: &ligand,
            pairs: &[(0, 3)],
            kinematics: &kin,
            pose: &pose,
            search_box: &bounds,
            torsion_count: 1,
            options: fd_cuda::LocalOptOptions {
                max_evaluations: 1,
                ..Default::default()
            },
        };
        let expected = reference.evaluate(&pose, &mut scratch).unwrap();
        let joint = ad4::evaluate_grid_pose(&session, &req, true).unwrap();
        let energy = ad4::evaluate_grid_pose(&session, &req, false).unwrap();
        let bounded = ad4::minimize_grid_opt00(&session, &req).unwrap();
        for actual in [
            joint.inter,
            energy.inter,
            f64::from(bounded.summary.inter_energy),
        ] {
            assert!(
                (expected.inter - actual).abs() < 2e-5,
                "{sign}: {actual} vs {}",
                expected.inter
            );
        }
        assert!((expected.intra - joint.intra).abs() < 2e-5);
        assert!(
            (expected.search_objective() - f64::from(bounded.summary.total_energy)).abs() < 1e-4
        );
        let gradients = joint.atom_gradients.unwrap();
        assert_eq!(gradients.len(), ligand.len());
        for (actual, expected) in gradients.iter().zip(scratch.atom_gradients()) {
            assert!((*actual - *expected).norm() < 1e-4);
        }
    }
}

#[test]
#[ignore = "requires live NVIDIA GPU"]
fn live_ad4_closed_decimal_face_uses_boundary_cell_derivative() {
    use fd_core::{MolecularKinematics, Pose};
    use fd_scoring::{Ad4ReceptorGrid, SearchBox};
    let session = CudaSession::new(0).unwrap();
    let bbox = SearchBox::new(Vec3::ZERO, Vec3::new(1.35, 1.35, 1.35)).unwrap();
    let profile = Ad4Profile::default();
    let atom = |position| Ad4Site {
        position,
        atom_type: Ad4AtomType::C,
        charge: 0.25,
    };
    let receptor = [atom(Vec3::new(4.23, 2.7, -1.2))];
    let types = [Ad4AtomType::C];
    let gpu = ad4::build_analytic_grid(&session, &receptor, &types, &bbox, 0.45, &profile).unwrap();
    let cpu = Ad4ReceptorGrid::new(&receptor, &bbox, 0.45, &profile, &types).unwrap();
    let ligand = [atom(Vec3::ZERO)];
    let kin = MolecularKinematics::new(vec![Vec3::ZERO], Vec3::ZERO, vec![]).unwrap();
    for x in [-0.675, 0.675] {
        let pose = Pose {
            translation: Vec3::new(x, 0.03, 0.1),
            ..Pose::identity(0)
        };
        let req = ad4::GridOptRequest {
            grid: &gpu,
            ligand: &ligand,
            pairs: &[],
            kinematics: &kin,
            pose: &pose,
            search_box: &bbox,
            torsion_count: 0,
            options: fd_cuda::LocalOptOptions {
                max_evaluations: 1,
                ..Default::default()
            },
        };
        let joint = ad4::evaluate_grid_pose(&session, &req, true).unwrap();
        let bounded = ad4::minimize_grid_opt00(&session, &req).unwrap();
        let expected = cpu.evaluate_site(&atom(pose.translation)).unwrap();
        assert!((joint.inter - expected.energy).abs() < 1e-5);
        assert!((f64::from(bounded.summary.inter_energy) - expected.energy).abs() < 1e-5);
        assert!((joint.atom_gradients.unwrap()[0] - expected.gradient).norm() < 2e-5);
        let beyond = Pose {
            translation: pose.translation + Vec3::new(x.signum() * 1e-6, 0., 0.),
            ..pose.clone()
        };
        let outside = ad4::GridOptRequest {
            pose: &beyond,
            ..req
        };
        assert!(ad4::evaluate_grid_pose(&session, &outside, true).is_err());
        assert!(ad4::minimize_grid_opt00(&session, &outside).is_err());
    }
}
