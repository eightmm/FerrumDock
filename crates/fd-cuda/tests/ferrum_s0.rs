use fd_core::{EvalError, LocalChart, MolecularKinematics, Objective, Pose, TorsionJoint, Vec3};
use fd_cuda::{
    ferrum::{self, S0Opt00Request, S0PoseBatch},
    CudaError, CudaSession, LocalOptOptions, LocalOptTermination,
};
use fd_optim::{minimize, BfgsOptions, OptimizationResult, Termination};
use fd_scoring::ferrum::{evaluate_s0, FerrumAtom, IntraPair, IntraScale, PhysicalTerms};
use std::cell::RefCell;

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

struct TorsionFixture {
    receptor: [FerrumAtom; 2],
    ligand: [FerrumAtom; 4],
    heavy: [usize; 4],
    pairs: [IntraPair; 1],
    kinematics: MolecularKinematics,
    search_box: SearchBox,
}

fn torsion_fixture() -> TorsionFixture {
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
    TorsionFixture {
        receptor,
        ligand,
        heavy,
        pairs,
        kinematics,
        search_box,
    }
}

#[test]
#[ignore = "requires live NVIDIA GPU and bundled Rust PTX"]
fn live_ferrum_s0_pose_batch_box_and_chart_gradients() {
    let gpu = CudaSession::new(0).unwrap();
    let TorsionFixture {
        receptor,
        ligand,
        heavy,
        pairs,
        kinematics,
        search_box,
    } = torsion_fixture();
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

struct ChartObjective<'a> {
    evaluator: &'a FerrumPoseEvaluator,
    chart: &'a LocalChart,
    dimension: usize,
    scratch: RefCell<(FerrumScratch, Vec<f64>)>,
}

impl Objective for ChartObjective<'_> {
    fn dimension(&self) -> usize {
        self.dimension
    }

    fn evaluate(&self, point: &[f64], gradient: &mut [f64]) -> Result<f64, EvalError> {
        let (scratch, physical_gradient) = &mut *self.scratch.borrow_mut();
        self.evaluator
            .evaluate_chart(self.chart, point, scratch, physical_gradient, gradient)
            .map(|value| value.search_objective())
    }
}

fn cpu_opt00(
    request: &S0Opt00Request<'_>,
) -> (FerrumPoseEvaluator, LocalChart, OptimizationResult) {
    let evaluator = FerrumPoseEvaluator::new(
        request.receptor,
        request.ligand,
        request.heavy_atoms,
        request.pairs,
        request.kinematics.clone(),
    )
    .unwrap();
    let evaluator = match request.search_box {
        Some(search_box) => evaluator.with_search_box(search_box).unwrap(),
        None => evaluator,
    };
    let chart = LocalChart::new(request.pose.clone()).unwrap();
    let dimension = 6 + request.pose.torsions.len();
    let objective = ChartObjective {
        evaluator: &evaluator,
        chart: &chart,
        dimension,
        scratch: RefCell::new((FerrumScratch::new(), vec![0.0; dimension])),
    };
    let opt = request.options;
    let result = minimize(
        &objective,
        &vec![0.0; dimension],
        &BfgsOptions {
            max_iterations: opt.max_iterations as usize,
            max_evaluations: opt.max_evaluations as usize,
            max_line_search_steps: opt.max_line_search_steps as usize,
            gradient_tolerance: f64::from(opt.gradient_tolerance),
            initial_step: f64::from(opt.initial_step),
            min_step: f64::from(opt.min_step),
            armijo_c1: f64::from(opt.armijo_c1),
            backtrack_factor: f64::from(opt.backtrack_factor),
        },
    )
    .unwrap();
    (evaluator, chart, result)
}

fn torsion_opt00_request<'a>(fixture: &'a TorsionFixture, pose: &'a Pose) -> S0Opt00Request<'a> {
    S0Opt00Request {
        receptor: &fixture.receptor,
        ligand: &fixture.ligand,
        heavy_atoms: &fixture.heavy,
        pairs: &fixture.pairs,
        kinematics: &fixture.kinematics,
        pose,
        search_box: Some(SearchBox {
            penalty_stiffness: 4.0,
            ..fixture.search_box
        }),
        options: LocalOptOptions {
            initial_step: 0.02,
            ..LocalOptOptions::default()
        },
    }
}

#[test]
fn ferrum_s0_opt00_cpu_fixture_accepts_two_fixed_chart_steps() {
    let fixture = torsion_fixture();
    let pose = LocalChart::new(Pose::identity(1))
        .unwrap()
        .pose_at(&[0.15, 0.08, -0.19, 0.11, -0.19, 0.23, 0.29])
        .unwrap();
    let input = torsion_opt00_request(&fixture, &pose);
    for iterations in [1, 2] {
        let request = S0Opt00Request {
            options: LocalOptOptions {
                max_iterations: iterations,
                ..input.options
            },
            ..input
        };
        let (evaluator, chart, cpu) = cpu_opt00(&request);
        assert_eq!(cpu.termination, Termination::MaximumIterations);
        assert_eq!(cpu.iterations, iterations as usize);
        assert_eq!(cpu.evaluations, iterations as usize + 1);
        assert!(cpu.point[3..6].iter().any(|v| v.abs() > 1e-3));
        assert!(cpu.point[6].abs() > 1e-3);
        assert!(cpu.gradient_norm > 0.01);
        let value = evaluator
            .evaluate(
                &chart.pose_at(&cpu.point).unwrap(),
                &mut FerrumScratch::new(),
            )
            .unwrap();
        assert!(value.box_penalty > 0.01);
    }
}

#[test]
#[ignore = "requires live NVIDIA GPU and bundled Rust PTX"]
fn live_ferrum_s0_opt00_fixed_chart_and_replay_match_cpu() {
    let gpu = CudaSession::new(0).unwrap();
    let fixture = torsion_fixture();
    let pose = LocalChart::new(Pose::identity(1))
        .unwrap()
        .pose_at(&[0.15, 0.08, -0.19, 0.11, -0.19, 0.23, 0.29])
        .unwrap();
    let input = torsion_opt00_request(&fixture, &pose);
    for iterations in [1, 2] {
        let request = S0Opt00Request {
            options: LocalOptOptions {
                max_iterations: iterations,
                ..input.options
            },
            ..input
        };
        let (evaluator, chart, cpu) = cpu_opt00(&request);
        let device = ferrum::minimize_s0_opt00(&gpu, &request).unwrap();
        assert_eq!(device.termination, LocalOptTermination::MaximumIterations);
        assert_eq!(device.iterations, iterations);
        assert_eq!(device.evaluations, iterations + 1);
        assert_eq!(device.line_search_steps, iterations);
        assert_eq!(device.replay_evaluations, 1);
        let cpu_pose = chart.pose_at(&cpu.point).unwrap();
        let mut scratch = FerrumScratch::new();
        let mut cpu_coords = [Vec3::ZERO; 6];
        let mut device_coords = [Vec3::ZERO; 6];
        for (pose, coords) in [
            (&cpu_pose, &mut cpu_coords),
            (&device.pose, &mut device_coords),
        ] {
            fixture.kinematics.apply_pose(pose, coords).unwrap();
        }
        // Two updates combine FP32 projections, dense BFGS, and reconstruction.
        // Compare all prepared coordinates, including the unscored hydrogens.
        for (actual, expected) in device_coords.iter().zip(cpu_coords) {
            assert!(
                (*actual - expected).norm() <= 2e-4,
                "{actual:?} {expected:?}"
            );
        }
        let value = device.value.unwrap();
        let emitted = evaluator.evaluate(&device.pose, &mut scratch).unwrap();
        // Replay scores the actual emitted geometry, so direct S0 bounds apply.
        for (actual, expected) in terms(value.terms)
            .into_iter()
            .zip(terms(emitted.terms.physical))
            .chain([(value.box_penalty, emitted.box_penalty)])
        {
            assert!((actual - expected).abs() <= 5e-5 + 3e-5 * expected.abs());
        }
        assert!((value.terms.total() + value.box_penalty - cpu.energy).abs() <= 5e-4);
        assert!((f64::from(device.gradient_norm) - cpu.gradient_norm).abs() <= 5e-4);
        let heavy_coords = fixture.heavy.map(|i| device_coords[i]);
        let independent = ferrum::evaluate_s0_pose_values(
            &gpu,
            &S0PoseBatch {
                receptor: request.receptor,
                ligand: request.ligand,
                pairs: request.pairs,
                coordinates: &heavy_coords,
                pose_count: 1,
                search_box: request.search_box,
            },
        )
        .unwrap();
        assert_eq!(terms(value.terms), terms(independent[0].terms));
        assert_eq!(value.box_penalty, independent[0].box_penalty);
    }
}

#[test]
#[ignore = "requires live NVIDIA GPU and bundled Rust PTX"]
fn live_ferrum_s0_opt00_budgets_and_rejected_trials_preserve_accepted_state() {
    let gpu = CudaSession::new(0).unwrap();
    let ligand = [FerrumAtom {
        atomic_number: 6,
        position: Vec3::ZERO,
    }];
    let far = [FerrumAtom {
        position: Vec3::new(100.0, 0.0, 0.0),
        ..ligand[0]
    }];
    let at_cutoff = [FerrumAtom {
        position: Vec3::new(8.0, 0.0, 0.0),
        ..ligand[0]
    }];
    let kinematics = MolecularKinematics::new(vec![Vec3::ZERO], Vec3::ZERO, vec![]).unwrap();
    let pose = Pose::identity(0);
    // Along x the box spans [4, 14.5]. Starting outside gives x=16 on the
    // first step of length 4. The next dense BFGS trial overshoots to x<0.
    let search_box = SearchBox {
        center: Vec3::new(9.25, 0.0, 0.0),
        size: Vec3::new(10.5, 4.0, 4.0),
        penalty_stiffness: 1.0,
    };
    let base = S0Opt00Request {
        receptor: &far,
        ligand: &ligand,
        heavy_atoms: &[0],
        pairs: &[],
        kinematics: &kinematics,
        pose: &pose,
        search_box: Some(search_box),
        options: LocalOptOptions {
            initial_step: 8.0,
            max_line_search_steps: 1,
            ..LocalOptOptions::default()
        },
    };
    for (step, cap, expected_stop, receipts, accepted_x, expected_box, expected_norm) in [
        (
            8.0,
            1,
            LocalOptTermination::MaximumEvaluations,
            (0, 1, 0),
            0.0,
            8.0,
            4.0,
        ),
        (
            8.0,
            2,
            LocalOptTermination::MaximumEvaluations,
            (0, 2, 1),
            0.0,
            8.0,
            4.0,
        ),
        (
            8.0,
            9,
            LocalOptTermination::LineSearchFailed,
            (0, 2, 1),
            0.0,
            8.0,
            4.0,
        ),
        (
            4.0,
            9,
            LocalOptTermination::LineSearchFailed,
            (1, 3, 2),
            16.0,
            1.125,
            1.5,
        ),
    ] {
        let request = S0Opt00Request {
            options: LocalOptOptions {
                initial_step: step,
                max_evaluations: cap,
                ..base.options
            },
            ..base
        };
        let (_, _, cpu) = cpu_opt00(&request);
        assert_eq!(cpu.iterations, receipts.0 as usize);
        assert_eq!(cpu.evaluations, receipts.1 as usize);
        assert_eq!(cpu.point[0], accepted_x);
        let result = ferrum::minimize_s0_opt00(&gpu, &request).unwrap();
        assert_eq!(result.termination, expected_stop);
        assert_eq!(
            (
                result.iterations,
                result.evaluations,
                result.line_search_steps
            ),
            receipts
        );
        assert_eq!(result.replay_evaluations, 1);
        assert_eq!(result.pose.translation, Vec3::new(accepted_x, 0.0, 0.0));
        let value = result.value.unwrap();
        assert_eq!(value.terms.total(), 0.0);
        assert_eq!(value.box_penalty, expected_box);
        assert_eq!(result.gradient_norm, expected_norm);
    }

    // The pair starts at the exact cutoff, so the box alone sends the first
    // trial to x=8 where the pair is singular. This still spends a score call.
    let singular_trial = S0Opt00Request {
        receptor: &at_cutoff,
        options: LocalOptOptions {
            initial_step: 2.0,
            ..base.options
        },
        ..base
    };
    let result = ferrum::minimize_s0_opt00(&gpu, &singular_trial).unwrap();
    assert_eq!(result.termination, LocalOptTermination::LineSearchFailed);
    assert_eq!(
        (
            result.iterations,
            result.evaluations,
            result.line_search_steps
        ),
        (0, 2, 1)
    );
    assert_eq!(result.pose.translation, Vec3::ZERO);
    assert_eq!(result.value.unwrap().box_penalty, 8.0);
    assert_eq!(result.replay_evaluations, 1);

    let singular = S0Opt00Request {
        receptor: &ligand,
        ..base
    };
    let result = ferrum::minimize_s0_opt00(&gpu, &singular).unwrap();
    assert_eq!(result.termination, LocalOptTermination::NumericalFailure);
    assert_eq!(
        (
            result.iterations,
            result.evaluations,
            result.line_search_steps
        ),
        (0, 1, 0)
    );
    assert!(result.value.is_none());
    assert_eq!(result.replay_evaluations, 0);
}

#[test]
#[ignore = "requires live NVIDIA GPU and bundled Rust PTX"]
fn live_ferrum_s0_opt00_chart_rejection_and_invalid_bounds() {
    let gpu = CudaSession::new(0).unwrap();
    let fixture = torsion_fixture();
    let pose = Pose::identity(1);
    let base = torsion_opt00_request(&fixture, &pose);
    let restricted = S0Opt00Request {
        options: LocalOptOptions {
            max_chart_rotation_rad: 1e-6,
            max_line_search_steps: 2,
            ..base.options
        },
        ..base
    };
    let result = ferrum::minimize_s0_opt00(&gpu, &restricted).unwrap();
    assert_eq!(result.termination, LocalOptTermination::LineSearchFailed);
    // Both chart attempts are rejected before scoring, unlike finite CPU trials.
    assert_eq!(
        (
            result.iterations,
            result.evaluations,
            result.line_search_steps
        ),
        (0, 1, 2)
    );
    assert_eq!(result.pose.translation, pose.translation);
    assert_eq!(result.replay_evaluations, 1);
    for malformed in [
        S0Opt00Request {
            heavy_atoms: &[0, 0, 4, 5],
            ..base
        },
        S0Opt00Request {
            heavy_atoms: &[0, 2, 4, usize::MAX],
            ..base
        },
        S0Opt00Request {
            options: LocalOptOptions {
                max_chart_rotation_rad: std::f32::consts::PI,
                ..base.options
            },
            ..base
        },
    ] {
        assert!(matches!(
            ferrum::minimize_s0_opt00(&gpu, &malformed),
            Err(CudaError::InvalidInput(_))
        ));
    }
}

#[test]
#[ignore = "requires live NVIDIA GPU and bundled Rust PTX"]
fn live_ferrum_s0_opt00_wraps_large_base_torsion_before_fp32() {
    let gpu = CudaSession::new(0).unwrap();
    let fixture = torsion_fixture();
    let mut pose = Pose::identity(1);
    pose.torsions[0] = 100_000_000.5;
    let mut request = torsion_opt00_request(&fixture, &pose);
    request.options.max_evaluations = 1;
    let (_, chart, cpu) = cpu_opt00(&request);
    let expected = chart.pose_at(&cpu.point).unwrap();
    let device = ferrum::minimize_s0_opt00(&gpu, &request).unwrap();
    assert_eq!(device.termination, LocalOptTermination::MaximumEvaluations);
    assert_eq!(
        (
            device.iterations,
            device.evaluations,
            device.replay_evaluations
        ),
        (0, 1, 1)
    );
    let delta = fd_core::wrap_angle_pi(device.pose.torsions[0] - expected.torsions[0]).unwrap();
    assert!(delta.abs() <= 2e-7, "torsion error {delta}");
    let value = device.value.unwrap();
    assert!((value.terms.total() + value.box_penalty - cpu.energy).abs() <= 5e-4);
}

#[test]
#[ignore = "requires live NVIDIA GPU and bundled Rust PTX"]
fn live_ferrum_s0_opt00_keeps_large_base_translation_in_fp64() {
    let gpu = CudaSession::new(0).unwrap();
    let ligand = [FerrumAtom {
        atomic_number: 6,
        position: Vec3::ZERO,
    }];
    let kin = MolecularKinematics::new(vec![Vec3::ZERO], Vec3::ZERO, vec![]).unwrap();
    let solve = |x| {
        let shift = Vec3::new(x, 0.0, 0.0);
        let pose = Pose {
            translation: shift,
            ..Pose::identity(0)
        };
        let receptor = [FerrumAtom {
            position: shift + Vec3::new(1.0, 0.0, 0.0),
            ..ligand[0]
        }];
        let request = S0Opt00Request {
            receptor: &receptor,
            ligand: &ligand,
            heavy_atoms: &[0],
            pairs: &[],
            kinematics: &kin,
            pose: &pose,
            search_box: Some(
                SearchBox::new(shift + Vec3::new(3.0, 0.0, 0.0), Vec3::new(4.0, 4.0, 4.0)).unwrap(),
            ),
            options: LocalOptOptions {
                max_evaluations: 1,
                ..Default::default()
            },
        };
        let result = ferrum::minimize_s0_opt00(&gpu, &request).unwrap();
        assert_eq!(result.termination, LocalOptTermination::MaximumEvaluations);
        assert_eq!(
            (
                result.iterations,
                result.evaluations,
                result.replay_evaluations
            ),
            (0, 1, 1)
        );
        assert_eq!(result.pose.translation, shift);
        (result.value.unwrap(), result.gradient_norm)
    };
    assert_eq!(solve(0.0), solve(100_000_000.0));
}

#[test]
#[ignore = "requires live NVIDIA GPU and bundled Rust PTX"]
fn live_ferrum_s0_opt00_batch_matches_single_lanes() {
    let gpu = CudaSession::new(0).unwrap();
    let fixture = torsion_fixture();
    let poses = [
        Pose::identity(1),
        LocalChart::new(Pose::identity(1))
            .unwrap()
            .pose_at(&[0.15, 0.08, -0.19, 0.11, -0.19, 0.23, 0.29])
            .unwrap(),
    ];
    let mut r = torsion_opt00_request(&fixture, &poses[0]);
    r.options.max_iterations = 2;
    let results = ferrum::minimize_s0_opt00_batch(
        &gpu,
        &ferrum::S0Opt00BatchRequest {
            receptor: r.receptor,
            ligand: r.ligand,
            heavy_atoms: r.heavy_atoms,
            pairs: r.pairs,
            kinematics: r.kinematics,
            poses: &poses,
            options: r.options,
            search_box: r.search_box,
        },
    )
    .unwrap();
    assert_eq!(results.len(), poses.len());
    for (actual, pose) in results.iter().zip(&poses) {
        let request = S0Opt00Request { pose, ..r };
        let expected = ferrum::minimize_s0_opt00(&gpu, &request).unwrap();
        let (evaluator, _, cpu) = cpu_opt00(&request);
        let reference = evaluator
            .evaluate(&actual.pose, &mut FerrumScratch::new())
            .unwrap();
        let value = actual.value.unwrap();
        for (device, reference) in terms(value.terms)
            .into_iter()
            .zip(terms(reference.terms.physical))
            .chain([(value.box_penalty, reference.box_penalty)])
        {
            assert!((device - reference).abs() <= 5e-5 + 3e-5 * reference.abs());
        }
        assert!((f64::from(actual.gradient_norm) - cpu.gradient_norm).abs() <= 5e-4);
        assert_eq!(actual.pose.translation, expected.pose.translation);
        assert_eq!(actual.pose.orientation, expected.pose.orientation);
        assert_eq!(actual.pose.torsions, expected.pose.torsions);
        assert_eq!(actual.value, expected.value);
        assert_eq!(actual.termination, expected.termination);
        assert_eq!(actual.iterations, expected.iterations);
        assert_eq!(actual.evaluations, expected.evaluations);
        assert_eq!(actual.line_search_steps, expected.line_search_steps);
        assert_eq!(actual.replay_evaluations, expected.replay_evaluations);
        assert_eq!(actual.gradient_norm, expected.gradient_norm);
    }
}

#[test]
#[ignore = "requires live NVIDIA GPU and bundled Rust PTX"]
fn live_ferrum_s0_opt00_batch_anchors_and_isolates_singular_lanes_across_blocks() {
    let gpu = CudaSession::new(0).unwrap();
    let ligand = [FerrumAtom {
        atomic_number: 6,
        position: Vec3::ZERO,
    }];
    let kin = MolecularKinematics::new(vec![Vec3::ZERO], Vec3::ZERO, vec![]).unwrap();
    let receptor = [1.0, 100_000_001.0].map(|x| FerrumAtom {
        position: Vec3::new(x, 0.0, 0.0),
        ..ligand[0]
    });
    let poses: Vec<_> = (0..35)
        .map(|i| Pose {
            translation: Vec3::new([0.0, 100_000_000.0, 100_000_001.0][i % 3], 0.0, 0.0),
            ..Pose::identity(0)
        })
        .collect();
    let request = ferrum::S0Opt00BatchRequest {
        receptor: &receptor,
        ligand: &ligand,
        heavy_atoms: &[0],
        pairs: &[],
        kinematics: &kin,
        poses: &poses,
        search_box: None,
        options: LocalOptOptions {
            max_evaluations: 1,
            ..Default::default()
        },
    };
    let results = ferrum::minimize_s0_opt00_batch(&gpu, &request).unwrap();
    assert_eq!(results.len(), poses.len());
    for (i, row) in results.iter().enumerate() {
        assert_eq!(row.pose.translation, poses[i].translation);
        assert_eq!(row.evaluations, 1);
        assert_eq!(row.iterations, 0);
        assert_eq!(row.line_search_steps, 0);
        if i % 3 == 2 {
            assert!(row.value.is_none());
            assert_eq!(row.termination, LocalOptTermination::NumericalFailure);
            assert_eq!(row.replay_evaluations, 0);
        } else {
            assert!(row.value.is_some());
            assert_eq!(row.value, results[0].value);
            assert_eq!(row.gradient_norm, results[0].gradient_norm);
            assert_eq!(row.termination, LocalOptTermination::MaximumEvaluations);
            assert_eq!(row.replay_evaluations, 1);
        }
    }
}

#[test]
#[ignore = "requires live NVIDIA GPU and bundled Rust PTX"]
fn direct_s0_scores_drive_grid_free_csa_bank_and_lga_archive() {
    use fd_cuda::population::{DiversityMode, DiversityPlan};
    let gpu = CudaSession::new(0).unwrap();
    let atom = |x| FerrumAtom {
        atomic_number: 6,
        position: Vec3::new(x, 0.0, 0.0),
    };
    let receptor = [atom(0.0)];
    let ligand = [atom(2.0)];
    let coordinates = [atom(2.0).position, atom(2.25).position, atom(6.0).position];
    let values = ferrum::evaluate_s0_pose_values(
        &gpu,
        &S0PoseBatch {
            receptor: &receptor,
            ligand: &ligand,
            pairs: &[],
            coordinates: &coordinates,
            pose_count: 3,
            search_box: None,
        },
    )
    .unwrap();
    let mut order = [0, 1, 2];
    let energies = values
        .iter()
        .map(|value| value.terms.total())
        .collect::<Vec<_>>();
    for (&position, &energy) in coordinates.iter().zip(&energies) {
        let reference = evaluate_s0(
            &receptor,
            &[FerrumAtom {
                position,
                ..ligand[0]
            }],
            &[],
        )
        .unwrap();
        let expected = reference.terms.total();
        assert!((energy - expected).abs() <= 5e-5 + 3e-5 * expected.abs());
    }
    order.sort_by(|&a, &b| energies[a].total_cmp(&energies[b]));
    assert_eq!(order, [2, 1, 0]);
    let mut ranks = [0; 3];
    for (rank, &row) in order.iter().enumerate() {
        ranks[row] = rank as u32;
    }
    let mut workspace = None;
    for (mode, rows, ranks, expected) in [
        (
            DiversityMode::CsaBank,
            [0, 1, 2],
            ranks,
            [Some(0), Some(0), Some(1)],
        ),
        (
            DiversityMode::OrderedArchive,
            order,
            [0, 1, 2],
            [Some(0), Some(1), None],
        ),
    ] {
        let xyz = rows
            .into_iter()
            .flat_map(|i| [coordinates[i].x, 0.0, 0.0])
            .collect::<Vec<_>>();
        let plan = DiversityPlan {
            mode,
            atoms: 1,
            initial: 0,
            capacity: 2,
            cutoff: 0.5,
        };
        let (actual, _) = gpu
            .select_population_cached(&mut workspace, plan, &xyz, &ranks)
            .unwrap();
        assert_eq!(actual, expected);
    }
}
