mod cr_support;

use cr_support::{assert_pose_energy, cpu_grid_for, load_complex, to_core_pose};
use fd_core::{UnitQuaternion, Vec3};
use fd_cuda::{
    probe_cuda_devices, CudaLocalOptimizerVariant, CudaScoringProfile, CudaSession,
    GpuLocalOptWorkspace, GridKernelMapping, LocalOptOptions, LocalOptPoseF32, LocalOptTermination,
    LocalOptVariantParams,
};
use fd_optim::rmsd::direct_rmsd;
use fd_scoring::{GridEvalScratch, MolecularSystem, PreparedGridEvaluator};

fn heavy_atom_rmsd(system: &MolecularSystem, a: &LocalOptPoseF32, b: &LocalOptPoseF32) -> f64 {
    let heavy_coords = |pose| {
        let mut coords = vec![Vec3::ZERO; system.kinematics.reference_coords().len()];
        system
            .kinematics
            .apply_pose(&to_core_pose(pose), &mut coords)
            .unwrap();
        system
            .ligand_sites
            .iter()
            .map(|site| coords[site.atom_index])
            .collect::<Vec<_>>()
    };
    direct_rmsd(&heavy_coords(a), &heavy_coords(b)).expect("receptor-frame RMSD")
}

fn generate_poses(num_poses: usize, num_torsions: usize) -> Vec<LocalOptPoseF32> {
    let mut poses = Vec::with_capacity(num_poses);
    for i in 0..num_poses {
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
        let torsions = (0..num_torsions)
            .map(|t| 0.35 * ((s * 0.8 + (t as f32) * 0.6).cos()))
            .collect();
        poses.push(LocalOptPoseF32 {
            translation: [
                0.5 * (s * 0.9).sin(),
                0.5 * (s * 1.2).cos(),
                0.5 * (s * 0.6).sin(),
            ],
            orientation: q,
            torsions,
        });
    }
    poses
}

fn median(mut xs: Vec<f64>) -> f64 {
    xs.sort_by(f64::total_cmp);
    xs[xs.len() / 2]
}

#[test]
#[ignore = "requires live NVIDIA GPU and libcuda.so.1"]
fn live_cuda_cooperative_local_opt_matches_cpu_and_thread() {
    let devices = probe_cuda_devices().expect("probe CUDA devices");
    let dev = &devices[0];
    println!(
        "GPU[0]: {} (CC {}.{}, driver={}, SMs={})",
        dev.name,
        dev.compute_major,
        dev.compute_minor,
        dev.driver_version,
        dev.multiprocessor_count
    );
    let weights = CudaScoringProfile::Vina.default_weights();
    let session = CudaSession::new(0).expect("create session");

    let fixtures = [
        load_complex(&session, "3ptb", CudaScoringProfile::Vina),
        load_complex(&session, "1hsg", CudaScoringProfile::Vina),
    ];

    for fx in &fixtures {
        let nt = fx.lig_desc.joints.len();
        let na = fx.lig_desc.atoms.len();
        let np = fx.lig_desc.intra_pairs.len();
        println!(
            "Complex {}: atoms={}, torsions={}, intra_pairs={}, dim={}",
            fx.name,
            na,
            nt,
            np,
            6 + nt
        );

        let all_poses = generate_poses(256, nt);
        let mut workspace = GpuLocalOptWorkspace::new(&fx.gpu_grid, &fx.lig_desc, weights, 256)
            .expect("local optimizer workspace");

        let params = LocalOptVariantParams::default();
        let (system, cpu_grid) = cpu_grid_for(fx);
        let cpu = PreparedGridEvaluator::new(&system, &cpu_grid).unwrap();
        let mut scratch = GridEvalScratch::default();
        let mut check_endpoints =
            |batch: &fd_cuda::LocalOptBatchResult, len, options: LocalOptOptions, label: &str| {
                assert_eq!(batch.timing.ptx_source, "rust-bundled");
                assert_eq!(batch.results.len(), len);
                for (idx, result) in batch.results.iter().enumerate() {
                    assert_ne!(
                        result.termination,
                        LocalOptTermination::NumericalFailure,
                        "{label} pose {idx}"
                    );
                    assert!((1..=options.max_evaluations).contains(&result.evaluations));
                    assert!(result.iterations <= options.max_iterations);
                    let expected = cpu
                        .evaluate_pose_with_scratch(&to_core_pose(&result.pose), &mut scratch)
                        .unwrap()
                        .breakdown;
                    assert_pose_energy(
                        [
                            result.inter_energy,
                            result.intra_energy,
                            result.box_penalty,
                            result.total_energy,
                        ],
                        expected,
                        &format!("{label} pose {idx}"),
                    );
                }
            };

        // 1. Short 3-iteration strict parity between Rust ThreadPerPose and Rust WarpPerPose
        let short_opts = LocalOptOptions {
            max_iterations: 3,
            max_evaluations: 2000,
            gradient_tolerance: 1e-4,
            ..LocalOptOptions::default()
        };
        for variant in [
            CudaLocalOptimizerVariant::Opt00Bfgs,
            CudaLocalOptimizerVariant::Opt01Lbfgs,
        ] {
            let r_thread = workspace
                .minimize_batch_with_variant_and_mapping(
                    &fx.gpu_grid,
                    variant,
                    GridKernelMapping::ThreadPerPose,
                    &all_poses[..16],
                    short_opts,
                    params,
                )
                .expect("rust thread 3-step");
            let r_warp = workspace
                .minimize_batch_with_variant_and_mapping(
                    &fx.gpu_grid,
                    variant,
                    GridKernelMapping::WarpPerPose,
                    &all_poses[..16],
                    short_opts,
                    params,
                )
                .expect("rust warp 3-step");
            check_endpoints(
                &r_thread,
                16,
                short_opts,
                &format!("{}/{variant:?} short thread", fx.name),
            );
            check_endpoints(
                &r_warp,
                16,
                short_opts,
                &format!("{}/{variant:?} short warp", fx.name),
            );
            let mut max_e_diff = 0.0_f64;
            let mut max_rmsd = 0.0_f64;
            let mut max_eval_diff = 0u32;
            for (t, w) in r_thread.results.iter().zip(&r_warp.results) {
                max_e_diff = max_e_diff.max(f64::from((t.total_energy - w.total_energy).abs()));
                max_rmsd = max_rmsd.max(heavy_atom_rmsd(&system, &t.pose, &w.pose));
                max_eval_diff = max_eval_diff.max(t.evaluations.abs_diff(w.evaluations));
            }
            assert!(
                max_e_diff < 1e-3 && max_rmsd < 1e-3,
                "{}/{variant:?} 3-step Thread vs Warp mismatch: max_e_diff={max_e_diff}, max_rmsd={max_rmsd}",
                fx.name
            );
            println!(
                "PASS {}/{variant:?} 3-step Thread vs Warp (n=16): max|dE|={max_e_diff:.3e}, max_rmsd={max_rmsd:.3e} A, max_eval_diff={max_eval_diff}",
                fx.name
            );
        }

        // 2. Full 150-iteration fixed-workload benchmark: batch=16 vs batch=256
        let full_opts = LocalOptOptions {
            max_iterations: 150,
            max_evaluations: 2000,
            gradient_tolerance: 1e-4,
            ..LocalOptOptions::default()
        };
        for batch in [16usize, 256usize] {
            let poses = &all_poses[..batch];
            for variant in [
                CudaLocalOptimizerVariant::Opt00Bfgs,
                CudaLocalOptimizerVariant::Opt01Lbfgs,
            ] {
                // Warm up both device mappings before measuring the kernels.
                let _ = workspace
                    .minimize_batch_with_variant_and_mapping(
                        &fx.gpu_grid,
                        variant,
                        GridKernelMapping::ThreadPerPose,
                        poses,
                        full_opts,
                        params,
                    )
                    .expect("rust thread warmup");
                let _ = workspace
                    .minimize_batch_with_variant_and_mapping(
                        &fx.gpu_grid,
                        variant,
                        GridKernelMapping::WarpPerPose,
                        poses,
                        full_opts,
                        params,
                    )
                    .expect("rust warp warmup");

                let mut rt_ms = Vec::with_capacity(5);
                let mut rw_ms = Vec::with_capacity(5);
                let mut last_rt = None;
                let mut last_rw = None;
                for _ in 0..5 {
                    let rt = workspace
                        .minimize_batch_with_variant_and_mapping(
                            &fx.gpu_grid,
                            variant,
                            GridKernelMapping::ThreadPerPose,
                            poses,
                            full_opts,
                            params,
                        )
                        .expect("rust thread run");
                    let rw = workspace
                        .minimize_batch_with_variant_and_mapping(
                            &fx.gpu_grid,
                            variant,
                            GridKernelMapping::WarpPerPose,
                            poses,
                            full_opts,
                            params,
                        )
                        .expect("rust warp run");
                    rt_ms.push(rt.timing.kernel_ms);
                    rw_ms.push(rw.timing.kernel_ms);
                    last_rt = Some(rt);
                    last_rw = Some(rw);
                }

                let rt = last_rt.unwrap();
                let rw = last_rw.unwrap();
                check_endpoints(
                    &rt,
                    batch,
                    full_opts,
                    &format!("{}/{variant:?} batch {batch} thread", fx.name),
                );
                check_endpoints(
                    &rw,
                    batch,
                    full_opts,
                    &format!("{}/{variant:?} batch {batch} warp", fx.name),
                );
                let mut mean_rt = 0.0_f64;
                let mut mean_rw = 0.0_f64;
                let mut max_e_diff = 0.0_f64;
                let mut max_rmsd = 0.0_f64;
                for (a, b) in rt.results.iter().zip(&rw.results) {
                    mean_rt += f64::from(a.total_energy);
                    mean_rw += f64::from(b.total_energy);
                    max_e_diff = max_e_diff.max(f64::from((a.total_energy - b.total_energy).abs()));
                    max_rmsd = max_rmsd.max(heavy_atom_rmsd(&system, &a.pose, &b.pose));
                }
                mean_rt /= batch as f64;
                mean_rw /= batch as f64;
                assert!(
                    mean_rw <= mean_rt + 0.1 && (mean_rt - mean_rw).abs() < 0.2,
                    "{}/{variant:?} batch={batch} mean energy mismatch: thread={mean_rt} vs warp={mean_rw}",
                    fx.name
                );

                let med_rt = median(rt_ms);
                let med_rw = median(rw_ms);
                println!(
                    "BENCH {} batch={:<3} {:<10}: thread={:.3}ms, warp={:.3}ms, \
                     warp_speedup_vs_thread={:.2}x | \
                     mean_thread={:.4}, mean_warp={:.4}, max|dE|={:.3e}, max_rmsd={:.3e} A",
                    fx.name,
                    batch,
                    format!("{variant:?}"),
                    med_rt,
                    med_rw,
                    med_rt / med_rw,
                    mean_rt,
                    mean_rw,
                    max_e_diff,
                    max_rmsd
                );
            }
        }
    }
}
