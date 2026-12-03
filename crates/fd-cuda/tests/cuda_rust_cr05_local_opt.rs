mod cr_support;

use cr_support::{assert_pose_energy, cpu_grid_for, load_complex, to_core_pose};
use fd_core::{EvalError, Objective, UnitQuaternion, Vec3};
use fd_cuda::{
    CudaError, CudaLocalOptimizerVariant, CudaScoringProfile, CudaSession, GpuLocalOptWorkspace,
    LocalOptOptions, LocalOptPoseF32, LocalOptTermination, LocalOptVariantParams,
};
use fd_optim::{
    minimize, minimize_adadelta, minimize_cautious_lbfgs, minimize_lbfgs, rmsd::direct_rmsd,
    AdadeltaOptions, BfgsOptions, CautiousLbfgsOptions, LbfgsOptions, OptimizationResult,
};
use fd_scoring::{FixedChartObjective, GridEvalScratch, PreparedGridEvaluator};

struct BoundedChart<'a> {
    objective: &'a FixedChartObjective<'a>,
    max_rotation: f64,
}

impl Objective for BoundedChart<'_> {
    fn dimension(&self) -> usize {
        self.objective.dimension()
    }

    fn evaluate(&self, point: &[f64], gradient: &mut [f64]) -> Result<f64, EvalError> {
        let rotation = Vec3::new(point[3], point[4], point[5]);
        if rotation.norm() >= self.max_rotation {
            return Err(EvalError::OutOfDomain("local chart rotation limit"));
        }
        self.objective.evaluate(point, gradient)
    }
}

fn minimize_cpu(
    objective: &FixedChartObjective<'_>,
    variant: CudaLocalOptimizerVariant,
    options: LocalOptOptions,
    params: LocalOptVariantParams,
) -> OptimizationResult {
    let scoped = BoundedChart {
        objective,
        max_rotation: f64::from(options.max_chart_rotation_rad),
    };
    let start = vec![0.0; scoped.dimension()];
    let common = BfgsOptions {
        max_iterations: options.max_iterations as usize,
        max_evaluations: options.max_evaluations as usize,
        gradient_tolerance: f64::from(options.gradient_tolerance),
        initial_step: f64::from(options.initial_step),
        min_step: f64::from(options.min_step),
        armijo_c1: f64::from(options.armijo_c1),
        backtrack_factor: f64::from(options.backtrack_factor),
        max_line_search_steps: options.max_line_search_steps as usize,
    };
    match variant {
        CudaLocalOptimizerVariant::Opt00Bfgs => minimize(&scoped, &start, &common),
        CudaLocalOptimizerVariant::Opt01Lbfgs => minimize_lbfgs(
            &scoped,
            &start,
            &LbfgsOptions {
                history_size: params.lbfgs_history as usize,
                max_iterations: common.max_iterations,
                max_evaluations: common.max_evaluations,
                max_line_search_steps: common.max_line_search_steps,
                gradient_tolerance: common.gradient_tolerance,
                initial_step: common.initial_step,
                min_step: common.min_step,
                armijo_c1: common.armijo_c1,
                backtrack_factor: common.backtrack_factor,
            },
        ),
        CudaLocalOptimizerVariant::Opt02CautiousLbfgs => minimize_cautious_lbfgs(
            &scoped,
            &start,
            &CautiousLbfgsOptions {
                history_size: params.lbfgs_history as usize,
                max_iterations: common.max_iterations,
                max_evaluations: common.max_evaluations,
                max_line_search_steps: common.max_line_search_steps,
                gradient_tolerance: common.gradient_tolerance,
                initial_step: common.initial_step,
                min_step: common.min_step,
                armijo_c1: common.armijo_c1,
                cautious_eps: f64::from(params.cautious_eps),
                curvature_c2: f64::from(params.curvature_c2),
                max_step: f64::from(params.max_step),
            },
        ),
        CudaLocalOptimizerVariant::Opt03Adadelta => minimize_adadelta(
            &scoped,
            &start,
            &AdadeltaOptions {
                max_iterations: common.max_iterations,
                max_evaluations: common.max_evaluations,
                gradient_tolerance: common.gradient_tolerance,
                rho: f64::from(params.adadelta_rho),
                epsilon: f64::from(params.adadelta_eps),
                max_step_norm: f64::from(params.adadelta_max_step_norm),
            },
        ),
    }
    .expect("CPU FP64 local minimization")
}

fn start_poses() -> Vec<LocalOptPoseF32> {
    let mut poses = Vec::with_capacity(32);
    for i in 0..32usize {
        let s = i as f32;
        let phi = Vec3::new(
            0.22 * f64::from((s * 0.7).sin()),
            0.22 * f64::from((s * 1.1).cos()),
            0.22 * f64::from((s * 0.5).sin()),
        );
        let q = UnitQuaternion::from_rotation_vector(phi)
            .expect("rot")
            .as_array()
            .map(|v| v as f32);
        poses.push(LocalOptPoseF32 {
            translation: [
                0.5 * (s * 0.9).sin(),
                0.5 * (s * 1.2).cos(),
                0.5 * (s * 0.6).sin(),
            ],
            orientation: q,
            torsions: vec![0.4 * (s * 0.8).cos()],
        });
    }
    poses
}

#[test]
#[ignore = "requires live NVIDIA GPU and libcuda.so.1"]
fn live_cuda_3ptb_local_opt_matches_cpu_fp64() {
    use CudaLocalOptimizerVariant::{Opt00Bfgs, Opt03Adadelta};

    let session = CudaSession::new(0).expect("create CUDA session");
    let poses = start_poses();
    let full = LocalOptOptions {
        max_iterations: 150,
        max_evaluations: 2000,
        gradient_tolerance: 1e-4,
        ..LocalOptOptions::default()
    };
    let short = LocalOptOptions {
        max_iterations: 3,
        ..full
    };
    let params = LocalOptVariantParams::default();

    for profile in [CudaScoringProfile::Vina, CudaScoringProfile::Vinardo] {
        let fixture = load_complex(&session, "3ptb", profile);
        assert_eq!(fixture.lig_desc.joints.len(), 1);
        let (system, cpu_grid) = cpu_grid_for(&fixture);
        let cpu = PreparedGridEvaluator::new(&system, &cpu_grid).unwrap();
        let grid = &fixture.gpu_grid;
        let weights = profile.default_weights();

        let wrong_weights = match profile {
            CudaScoringProfile::Vina => CudaScoringProfile::Vinardo.default_weights(),
            CudaScoringProfile::Vinardo => CudaScoringProfile::Vina.default_weights(),
        };
        assert!(matches!(
            GpuLocalOptWorkspace::new(grid, &fixture.lig_desc, wrong_weights, poses.len()),
            Err(CudaError::InvalidInput(
                "local opt weights differ from the weights the grid was built with"
            ))
        ));
        let mut workspace =
            GpuLocalOptWorkspace::new(grid, &fixture.lig_desc, weights, poses.len())
                .expect("construct CUDA optimizer workspace");
        let short_gpu = workspace
            .minimize_batch(grid, &poses, short)
            .expect("short CUDA BFGS");
        assert_eq!(short_gpu.timing.ptx_source, "rust-bundled");
        assert_eq!(short_gpu.results.len(), poses.len());

        let mut scratch = GridEvalScratch::default();
        let heavy_coords = |coords: &[Vec3]| -> Vec<Vec3> {
            system
                .ligand_sites
                .iter()
                .map(|site| coords[site.atom_index])
                .collect()
        };
        let mut max_short_eval_diff = 0usize;
        for (idx, (start, got)) in poses.iter().zip(&short_gpu.results).enumerate() {
            let objective = FixedChartObjective::prepared_grid(cpu, to_core_pose(start)).unwrap();
            let want = minimize_cpu(&objective, Opt00Bfgs, short, params);
            assert!(
                (f64::from(got.total_energy) - want.energy).abs() < 1e-3,
                "3ptb/{profile:?} 3-step pose {idx}: CUDA {}, CPU {}",
                got.total_energy,
                want.energy,
            );
            let want_pose = objective.chart().pose_at(&want.point).unwrap();
            let mut coords = vec![Vec3::ZERO; fixture.lig_desc.atoms.len()];
            system
                .kinematics
                .apply_pose(&want_pose, &mut coords)
                .unwrap();
            let want_coords = heavy_coords(&coords);
            system
                .kinematics
                .apply_pose(&to_core_pose(&got.pose), &mut coords)
                .unwrap();
            let rmsd = direct_rmsd(&want_coords, &heavy_coords(&coords)).unwrap();
            assert!(
                rmsd < 1e-4,
                "3ptb/{profile:?} 3-step pose {idx}: RMSD {rmsd} Å"
            );
            max_short_eval_diff =
                max_short_eval_diff.max((got.evaluations as usize).abs_diff(want.evaluations));
        }
        println!(
            "3ptb/{profile:?} 3-step BFGS max evaluation count difference {max_short_eval_diff}"
        );

        for variant in CudaLocalOptimizerVariant::ALL {
            let batch = workspace
                .minimize_batch_with_variant(grid, variant, &poses, full, params)
                .expect("full CUDA local optimization");
            assert_eq!(batch.timing.ptx_source, "rust-bundled");
            assert_eq!(batch.results.len(), poses.len());
            let mut total_delta = 0.0;
            for (idx, (start, got)) in poses.iter().zip(&batch.results).enumerate() {
                let label = format!("3ptb/{profile:?}/{variant:?} pose {idx}");
                let start_pose = to_core_pose(start);
                let initial = cpu
                    .evaluate_pose_with_scratch(&start_pose, &mut scratch)
                    .unwrap()
                    .breakdown
                    .search_objective;
                let expected = cpu
                    .evaluate_pose_with_scratch(&to_core_pose(&got.pose), &mut scratch)
                    .unwrap()
                    .breakdown;
                assert_pose_energy(
                    [
                        got.inter_energy,
                        got.intra_energy,
                        got.box_penalty,
                        got.total_energy,
                    ],
                    expected,
                    &label,
                );
                assert!(
                    f64::from(got.total_energy) <= initial + 1e-3,
                    "{label}: failed to descend"
                );
                assert_ne!(
                    got.termination,
                    LocalOptTermination::NumericalFailure,
                    "{label}"
                );
                assert!(got.gradient_norm.is_finite(), "{label}");
                assert!(got.iterations <= full.max_iterations, "{label}");
                assert!(
                    (1..=full.max_evaluations).contains(&got.evaluations),
                    "{label}"
                );
                if got.converged() {
                    assert!(got.gradient_norm <= full.gradient_tolerance, "{label}");
                }
                if variant == Opt03Adadelta {
                    assert_eq!(got.line_search_steps, 0, "{label}");
                } else {
                    assert_ne!(
                        got.termination,
                        LocalOptTermination::BestStateNotConverged,
                        "{label}"
                    );
                }
                let objective = FixedChartObjective::prepared_grid(cpu, start_pose).unwrap();
                let want = minimize_cpu(&objective, variant, full, params);
                let delta = f64::from(got.total_energy) - want.energy;
                let tolerance = if variant == Opt03Adadelta { 1e-2 } else { 0.25 };
                assert!(
                    delta.abs() < tolerance,
                    "{label}: CUDA {} ({:?}), CPU {} ({:?})",
                    got.total_energy,
                    got.termination,
                    want.energy,
                    want.termination,
                );
                total_delta += delta;
            }
            // FP32/FP64 line searches can settle on different sides of a grid-cell kink.
            let mean_delta = total_delta / poses.len() as f64;
            assert!(
                mean_delta.abs() < 0.05,
                "3ptb/{profile:?}/{variant:?}: mean ΔE {mean_delta}"
            );
        }
    }
}
