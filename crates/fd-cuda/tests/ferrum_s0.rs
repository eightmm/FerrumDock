use fd_core::{LocalChart, MolecularKinematics, Pose, TorsionJoint, Vec3};
use fd_cuda::{
    ferrum::{self, S0PoseBatch},
    CudaSession,
};
use fd_scoring::ferrum::{evaluate_s0, FerrumAtom, IntraPair, IntraScale, PhysicalTerms};

use fd_scoring::ferrum_pose::{FerrumPoseEvaluator, FerrumScratch};
use fd_scoring::SearchBox;

fn terms(t: PhysicalTerms) -> [f64; 5] {
    [
        t.inter_lj_repulsive,
        t.inter_lj_attractive,
        t.inter_steric_barrier,
        t.intra_lj_repulsive,
        t.intra_lj_attractive,
    ]
}

#[test]
#[ignore = "requires live NVIDIA GPU and bundled Rust PTX"]
fn live_ferrum_s0_terms_gradients_scales_cutoffs_and_failures() {
    let gpu = CudaSession::new(0).unwrap();
    let shift = Vec3::new(1e9, -1e9, 5e8);
    let atom = |atomic_number, x, y, z| FerrumAtom {
        atomic_number,
        position: Vec3::new(x, y, z) + shift,
    };
    let mut receptor = vec![atom(8, 0.0, 0.0, 0.0), atom(6, 1.25, 0.0, 2.0)];
    // Dense contacts exercise all four warps and the next 128-site stride.
    receptor.extend((0..130).map(|i| {
        atom(
            6,
            f64::from(i % 5) * 0.25,
            -2.5 - f64::from(i / 5 % 5) * 0.25,
            f64::from(i / 25) * 0.25,
        )
    }));
    let pairs = [
        IntraPair {
            a: 1,
            b: 0,
            scale: IntraScale::OneFour,
        },
        IntraPair {
            a: 0,
            b: 2,
            scale: IntraScale::Nonbonded,
        },
    ];
    let xs = [2.0, 2.65, 3.1, 5.0, 6.5, 7.875, 8.0, 8.25];
    let ligand_template = [
        atom(7, xs[0], 0.0, 0.0),
        atom(6, 4.0, 2.0, 0.0),
        atom(17, 6.0, 2.5, 1.0),
    ];
    let coordinates: Vec<_> = xs
        .iter()
        .flat_map(|&x| {
            [
                atom(7, x, 0.0, 0.0).position,
                ligand_template[1].position,
                ligand_template[2].position,
            ]
        })
        .collect();
    let input = S0PoseBatch {
        receptor: &receptor,
        ligand: &ligand_template,
        pairs: &pairs,
        coordinates: &coordinates,
        pose_count: xs.len(),
        search_box: None,
    };
    let values = ferrum::evaluate_s0_pose_values(&gpu, &input).unwrap();
    let gradients = ferrum::evaluate_s0_pose_gradients(&gpu, &input).unwrap();
    assert_eq!(values.len(), xs.len());
    assert_eq!(gradients.len(), xs.len());
    for (index, (x, coords)) in xs.into_iter().zip(coordinates.chunks_exact(3)).enumerate() {
        let mut ligand = ligand_template;
        for (atom, &position) in ligand.iter_mut().zip(coords) {
            atom.position = position;
        }
        let device = ferrum::evaluate_s0(&gpu, &receptor, &ligand, &pairs).unwrap();
        let reference = evaluate_s0(&receptor, &ligand, &pairs).unwrap();
        let close = |actual: f64, target: f64| {
            assert!(
                (actual - target).abs() <= 5e-5 + 3e-5 * target.abs(),
                "{x} {actual} {target}"
            )
        };
        for (actual, target) in terms(device.terms).into_iter().zip(terms(reference.terms)) {
            close(actual, target);
        }
        let value = &values[index];
        let joint = &gradients[index];
        let single = S0PoseBatch {
            coordinates: coords,
            pose_count: 1,
            ..input
        };
        let single_value = ferrum::evaluate_s0_pose_values(&gpu, &single).unwrap();
        let single_joint = ferrum::evaluate_s0_pose_gradients(&gpu, &single).unwrap();
        assert_eq!(single_value.len(), 1);
        assert_eq!(single_joint.len(), 1);
        for (actual, target) in [
            (value.terms, reference.terms),
            (joint.value.terms, value.terms),
            (single_value[0].terms, value.terms),
            (single_joint[0].value.terms, joint.value.terms),
            (single_joint[0].value.terms, device.terms),
        ] {
            for (actual, target) in terms(actual).into_iter().zip(terms(target)) {
                close(actual, target);
            }
        }
        for penalty in [
            value.box_penalty,
            joint.value.box_penalty,
            single_value[0].box_penalty,
            single_joint[0].value.box_penalty,
        ] {
            assert_eq!(penalty, 0.0);
        }
        for (actual, target) in [
            (&joint.ligand_gradients, &reference.ligand_gradients),
            (&single_joint[0].ligand_gradients, &joint.ligand_gradients),
            (&single_joint[0].ligand_gradients, &device.ligand_gradients),
        ] {
            assert_eq!(actual.len(), ligand.len());
            assert_eq!(target.len(), ligand.len());
            for (a, b) in actual.iter().zip(target) {
                close(a.x, b.x);
                close(a.y, b.y);
                close(a.z, b.z);
            }
        }
        assert_eq!(joint.box_gradients, [Vec3::ZERO; 3]);
        for (g, r) in device
            .ligand_gradients
            .iter()
            .zip(&reference.ligand_gradients)
        {
            close(g.x, r.x);
            close(g.y, r.y);
            close(g.z, r.z);
        }
    }
    assert!(ferrum::evaluate_s0(&gpu, &receptor, &[receptor[0]], &[]).is_err());
    let singular = S0PoseBatch {
        receptor: &receptor,
        ligand: &ligand_template[..1],
        pairs: &[],
        coordinates: &[receptor[0].position],
        pose_count: 1,
        search_box: None,
    };
    assert!(ferrum::evaluate_s0_pose_values(&gpu, &singular).is_err());
    assert!(ferrum::evaluate_s0_pose_gradients(&gpu, &singular).is_err());
}

#[test]
#[ignore = "requires live NVIDIA GPU and bundled Rust PTX"]
fn live_ferrum_s0_pose_batch_box_and_chart_gradients() {
    let gpu = CudaSession::new(0).unwrap();
    let atom = |atomic_number, x, y, z| FerrumAtom {
        atomic_number,
        position: Vec3::new(x, y, z),
    };
    let receptor = [atom(8, 0.0, 0.0, 0.0), atom(6, 1.4, -0.6, 1.3)];
    let prepared = [
        atom(7, 1.3, 3.2, 0.1),
        atom(1, 0.7, 2.6, 0.35),
        atom(6, 2.65, 3.4, -0.12),
        atom(1, 3.1, 2.7, -0.7),
        atom(8, 3.8, 4.1, 0.5),
        atom(6, 4.75, 3.2, 0.78),
    ];
    let heavy = [0, 2, 4, 5];
    let ligand = heavy.map(|i| prepared[i]);
    let pairs = [IntraPair {
        a: 0,
        b: 3,
        scale: IntraScale::OneFour,
    }];
    let kinematics = MolecularKinematics::new(
        prepared.map(|a| a.position).to_vec(),
        prepared[0].position,
        vec![TorsionJoint {
            parent_atom: 0,
            child_atom: 2,
            moving_atoms: vec![3, 4, 5],
        }],
    )
    .unwrap();
    let search_box = SearchBox::new(Vec3::new(2.5, 3.0, 0.0), Vec3::new(4.2, 5.0, 5.0)).unwrap();
    let evaluator = FerrumPoseEvaluator::new(&receptor, &ligand, &heavy, &pairs, kinematics)
        .unwrap()
        .with_search_box(search_box)
        .unwrap();
    let chart = LocalChart::new(Pose::identity(1)).unwrap();
    let chart_points = [
        [0.15, 0.08, -0.19, 0.11, -0.19, 0.23, 0.29],
        [0.58, -0.23, 0.28, -0.18, 0.12, -0.31, -0.33],
    ];
    let poses = chart_points.map(|z| chart.pose_at(&z).unwrap());
    let prepared_coords = poses.each_ref().map(|pose| {
        let mut coordinates = [Vec3::ZERO; 6];
        evaluator
            .kinematics()
            .apply_pose(pose, &mut coordinates)
            .unwrap();
        coordinates
    });
    let coordinates: Vec<_> = prepared_coords
        .iter()
        .flat_map(|coords| heavy.map(|atom| coords[atom]))
        .collect();
    let input = S0PoseBatch {
        receptor: &receptor,
        ligand: &ligand,
        pairs: &pairs,
        coordinates: &coordinates,
        pose_count: poses.len(),
        search_box: Some(search_box),
    };
    let values = ferrum::evaluate_s0_pose_values(&gpu, &input).unwrap();
    let joints = ferrum::evaluate_s0_pose_gradients(&gpu, &input).unwrap();
    assert_eq!(values.len(), poses.len());
    assert_eq!(joints.len(), poses.len());

    // Use the dense fixed-pose FP32 bounds for direct quantities. Allow their
    // accumulation over four rows in projection, including rotation lever arms.
    let close = |actual: f64, expected: f64, absolute: f64, relative: f64| {
        assert!(
            (actual - expected).abs() <= absolute + relative * expected.abs(),
            "{actual} vs {expected} (absolute {absolute}, relative {relative})"
        );
    };
    let direct = |actual, expected| close(actual, expected, 5e-5, 3e-5);
    let projected = |actual, expected| close(actual, expected, 5e-4, 6e-5);
    let mut scratch = FerrumScratch::new();
    for (index, z) in chart_points.iter().enumerate() {
        let pose = &poses[index];
        let coords = &prepared_coords[index];
        let value = &values[index];
        let joint = &joints[index];
        let mut score_gradient = [0.0; 7];
        let mut objective_gradient = [0.0; 7];
        let cpu = evaluator
            .evaluate_chart(
                &chart,
                z,
                &mut scratch,
                &mut score_gradient,
                &mut objective_gradient,
            )
            .unwrap();
        assert!(cpu.box_penalty > 0.0);
        assert_ne!(score_gradient[6], 0.0);
        assert_ne!(score_gradient, objective_gradient);
        for device in [value, &joint.value] {
            for (actual, expected) in terms(device.terms)
                .into_iter()
                .zip(terms(cpu.terms.physical))
            {
                direct(actual, expected);
            }
            direct(device.box_penalty, cpu.box_penalty);
            direct(device.terms.total(), cpu.energy());
            direct(
                device.terms.total() + device.box_penalty,
                cpu.search_objective(),
            );
        }
        assert_eq!(joint.ligand_gradients.len(), heavy.len());
        assert_eq!(joint.box_gradients.len(), heavy.len());
        let mut physical = [Vec3::ZERO; 6];
        let mut objective = [Vec3::ZERO; 6];
        for (row, atom) in heavy.into_iter().enumerate() {
            let g = joint.ligand_gradients[row];
            let b = joint.box_gradients[row];
            let cpu_g = scratch.heavy_gradients()[row];
            let (_, cpu_b) = search_box.penalty(coords[atom]);
            for (actual, expected) in [
                (g.x, cpu_g.x),
                (g.y, cpu_g.y),
                (g.z, cpu_g.z),
                (b.x, cpu_b.x),
                (b.y, cpu_b.y),
                (b.z, cpu_b.z),
            ] {
                direct(actual, expected);
            }
            physical[atom] = g;
            objective[atom] = g + b;
        }

        let project = |atom_gradients: &[Vec3]| {
            let mut tangent = [0.0; 7];
            let mut chart_gradient = [0.0; 7];
            evaluator
                .kinematics()
                .project_gradient(pose, coords, atom_gradients, &mut tangent)
                .unwrap();
            chart
                .pullback_gradient(z, &tangent, &mut chart_gradient)
                .unwrap();
            chart_gradient
        };
        let gpu_score = project(&physical);
        let gpu_objective = project(&objective);
        let mut evaluate = |z: &[f64]| {
            evaluator
                .evaluate(&chart.pose_at(z).unwrap(), &mut scratch)
                .unwrap()
        };
        let step = 1e-5;
        for dof in 0..z.len() {
            let mut plus = *z;
            let mut minus = *z;
            plus[dof] += step;
            minus[dof] -= step;
            let plus = evaluate(&plus);
            let minus = evaluate(&minus);
            let score_fd = (plus.energy() - minus.energy()) / (2.0 * step);
            let objective_fd = (plus.search_objective() - minus.search_objective()) / (2.0 * step);
            projected(gpu_score[dof], score_gradient[dof]);
            projected(gpu_score[dof], score_fd);
            projected(gpu_objective[dof], objective_gradient[dof]);
            projected(gpu_objective[dof], objective_fd);
        }
    }
}
