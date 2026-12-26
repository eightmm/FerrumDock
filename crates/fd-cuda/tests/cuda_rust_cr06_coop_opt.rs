mod cr_support;

use cr_support::{assert_pose_energy, cpu_grid_for, load_complex, to_core_pose};
use fd_core::{UnitQuaternion, Vec3};
use fd_cuda::{
    probe_cuda_devices, CudaLocalOptimizerVariant, CudaScoringProfile, CudaSession,
    GpuLocalOptWorkspace, GridKernelMapping, LocalOptOptions, LocalOptPoseF32, LocalOptPoseResult,
    LocalOptTermination, LocalOptVariantParams,
};
use fd_optim::rmsd::direct_rmsd;
use fd_scoring::{GridEvalScratch, MolecularSystem, PreparedGridEvaluator};
use std::fmt::Write;

const MAX_MISMATCH_DIAGNOSTIC_POSES: usize = 16;

struct MismatchDiagnosticInput<'a> {
    complex_name: &'a str,
    variant: CudaLocalOptimizerVariant,
    mean_thread: f64,
    mean_warp: f64,
    thread_results: &'a [LocalOptPoseResult],
    warp_results: &'a [LocalOptPoseResult],
    pose_rmsds: &'a [f64],
    cpu_oracle_passed: bool,
}

struct PoseMismatchRow {
    pose_idx: usize,
    thread_energy: f64,
    warp_energy: f64,
    energy_delta: f64,
    abs_energy_delta: f64,
    rmsd_angstrom: f64,
    thread_evaluations: u32,
    warp_evaluations: u32,
    thread_iterations: u32,
    warp_iterations: u32,
    thread_termination: LocalOptTermination,
    warp_termination: LocalOptTermination,
}

fn format_mean_energy_mismatch_diagnostic(input: MismatchDiagnosticInput<'_>) -> String {
    let batch = input.thread_results.len();
    assert_eq!(input.warp_results.len(), batch);
    assert_eq!(input.pose_rmsds.len(), batch);

    let mut rows: Vec<PoseMismatchRow> = (0..batch)
        .map(|pose_idx| {
            let t = &input.thread_results[pose_idx];
            let w = &input.warp_results[pose_idx];
            let thread_energy = f64::from(t.total_energy);
            let warp_energy = f64::from(w.total_energy);
            let energy_delta = warp_energy - thread_energy;
            PoseMismatchRow {
                pose_idx,
                thread_energy,
                warp_energy,
                energy_delta,
                abs_energy_delta: energy_delta.abs(),
                rmsd_angstrom: input.pose_rmsds[pose_idx],
                thread_evaluations: t.evaluations,
                warp_evaluations: w.evaluations,
                thread_iterations: t.iterations,
                warp_iterations: w.iterations,
                thread_termination: t.termination,
                warp_termination: w.termination,
            }
        })
        .collect();

    rows.sort_by(|a, b| {
        b.abs_energy_delta
            .total_cmp(&a.abs_energy_delta)
            .then_with(|| b.rmsd_angstrom.total_cmp(&a.rmsd_angstrom))
            .then_with(|| a.pose_idx.cmp(&b.pose_idx))
    });

    let max_abs_de = rows.first().map_or(0.0, |r| r.abs_energy_delta);
    let max_rmsd = rows
        .iter()
        .map(|r| r.rmsd_angstrom)
        .max_by(f64::total_cmp)
        .unwrap_or(0.0);
    let shown = rows.len().min(MAX_MISMATCH_DIAGNOSTIC_POSES);
    let mean_delta = input.mean_warp - input.mean_thread;
    let abs_mean_gap = (input.mean_thread - input.mean_warp).abs();
    let oracle_status = if input.cpu_oracle_passed {
        "passed (all thread and warp returned poses matched CPU FP64 <=1e-2 kcal/mol)"
    } else {
        "not-verified"
    };

    let mut out = String::new();
    let _ = writeln!(
        out,
        "{}/{:?} batch={batch} mean energy mismatch: thread={} vs warp={}",
        input.complex_name, input.variant, input.mean_thread, input.mean_warp
    );
    let _ = writeln!(
        out,
        "  aggregate: delta_mean(warp-thread)={mean_delta:+.7} abs_mean_gap={abs_mean_gap:.7} max|delta_e|={max_abs_de:.7} max_rmsd={max_rmsd:.6}A cpu_fp64_endpoint_oracle={oracle_status}"
    );
    let _ = writeln!(
        out,
        "  per_pose (showing {shown}/{batch}, ordered by |delta_e| desc, rmsd desc, pose asc):"
    );
    for row in &rows[..shown] {
        let _ = writeln!(
            out,
            "    pose={} thread_e={:.7} warp_e={:.7} delta_e={:+.7} rmsd={:.6}A thread_evals={} warp_evals={} thread_iters={} warp_iters={} thread_term={} warp_term={}",
            row.pose_idx,
            row.thread_energy,
            row.warp_energy,
            row.energy_delta,
            row.rmsd_angstrom,
            row.thread_evaluations,
            row.warp_evaluations,
            row.thread_iterations,
            row.warp_iterations,
            row.thread_termination,
            row.warp_termination,
        );
    }
    if batch > shown {
        let omitted = batch - shown;
        let omitted_max_abs_de = rows[shown].abs_energy_delta;
        let omitted_max_rmsd = rows[shown..]
            .iter()
            .map(|r| r.rmsd_angstrom)
            .max_by(f64::total_cmp)
            .unwrap_or(0.0);
        let _ = writeln!(
            out,
            "    ... omitted {omitted} lower-|delta_e| poses (omitted_max|delta_e|={omitted_max_abs_de:.7} omitted_max_rmsd={omitted_max_rmsd:.6}A)"
        );
    }
    out.trim_end().to_owned()
}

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
fn live_block_pair_order_repeats_across_tiles_and_workspace_reuse() {
    let session = CudaSession::new(0).unwrap();
    let fx = load_complex(&session, "1hsg", CudaScoringProfile::Vina);
    assert_eq!(fx.lig_desc.intra_pairs.len(), 786);
    let poses = generate_poses(16, fx.lig_desc.joints.len());
    let mut ws = GpuLocalOptWorkspace::new(
        &fx.gpu_grid,
        &fx.lig_desc,
        CudaScoringProfile::Vina.default_weights(),
        poses.len(),
    )
    .unwrap();
    for solver in [
        CudaLocalOptimizerVariant::Opt00Bfgs,
        CudaLocalOptimizerVariant::Opt01Lbfgs,
    ] {
        let mut solve = || {
            ws.minimize_batch_with_variant_and_mapping(
                &fx.gpu_grid,
                solver,
                GridKernelMapping::BlockPerPose,
                &poses,
                LocalOptOptions {
                    max_iterations: 128,
                    ..Default::default()
                },
                LocalOptVariantParams::default(),
            )
            .unwrap()
            .results
        };
        let first = solve();
        assert_eq!(first.len(), poses.len());
        let bits = |r: &LocalOptPoseResult| {
            r.pose
                .translation
                .into_iter()
                .chain(r.pose.orientation)
                .chain(r.pose.torsions.iter().copied())
                .chain([
                    r.inter_energy,
                    r.intra_energy,
                    r.box_penalty,
                    r.total_energy,
                    r.gradient_norm,
                    r.max_box_violation,
                ])
                .map(f32::to_bits)
                .collect::<Vec<_>>()
        };
        for _ in 0..3 {
            let repeated = solve();
            assert_eq!(repeated.len(), first.len());
            for (i, (a, b)) in first.iter().zip(&repeated).enumerate() {
                assert_ne!(a.termination, LocalOptTermination::NumericalFailure);
                assert_eq!(a, b, "{solver:?} pose {i}");
                assert_eq!(bits(a), bits(b), "{solver:?} pose {i}");
            }
        }
    }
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

        // A rejected but evaluated trial exhausts a two-call budget. It must
        // not publish its coordinates or a stale, unprojected chart gradient.
        let mut prefix = |max_evaluations| {
            workspace
                .minimize_batch_with_variant_and_mapping(
                    &fx.gpu_grid,
                    CudaLocalOptimizerVariant::Opt00Bfgs,
                    GridKernelMapping::WarpPerPose,
                    &all_poses[..33],
                    LocalOptOptions {
                        max_evaluations,
                        ..Default::default()
                    },
                    params,
                )
                .unwrap()
                .results
        };
        let initial = prefix(1);
        let first = prefix(2);
        let mut rejected = 0;
        for (before, after) in initial.iter().zip(&first) {
            if after.evaluations == 2 && after.iterations == 0 {
                assert_eq!(after.termination, LocalOptTermination::MaximumEvaluations);
                assert!(after.line_search_steps >= 1);
                assert_eq!(before.pose, after.pose);
                assert_eq!(before.total_energy, after.total_energy);
                assert!(
                    (after.gradient_norm - before.gradient_norm).abs()
                        <= 1e-4 * before.gradient_norm.max(1.)
                );
                rejected += 1;
            }
        }
        assert!(rejected > 0);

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
                    "{}",
                    {
                        let pose_rmsds: Vec<f64> = rt
                            .results
                            .iter()
                            .zip(&rw.results)
                            .map(|(a, b)| heavy_atom_rmsd(&system, &a.pose, &b.pose))
                            .collect();
                        format_mean_energy_mismatch_diagnostic(MismatchDiagnosticInput {
                            complex_name: fx.name,
                            variant,
                            mean_thread: mean_rt,
                            mean_warp: mean_rw,
                            thread_results: &rt.results,
                            warp_results: &rw.results,
                            pose_rmsds: &pose_rmsds,
                            cpu_oracle_passed: true,
                        })
                    }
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

#[test]
fn aggregate_mismatch_diagnostic_preserves_header_bounds_and_deterministic_order() {
    let synthetic_result =
        |total_energy: f32, evaluations: u32, iterations: u32, termination: LocalOptTermination| {
            LocalOptPoseResult {
                pose: LocalOptPoseF32 {
                    translation: [0.0, 0.0, 0.0],
                    orientation: [1.0, 0.0, 0.0, 0.0],
                    torsions: vec![0.0; 2],
                },
                inter_energy: total_energy,
                intra_energy: 0.0,
                box_penalty: 0.0,
                total_energy,
                gradient_norm: 1e-5,
                max_box_violation: 0.0,
                iterations,
                evaluations,
                line_search_steps: iterations,
                termination,
            }
        };

    let batch = 20usize;
    let mut thread_results =
        vec![synthetic_result(-16.0, 90, 30, LocalOptTermination::GradientConverged); batch];
    let mut warp_results = thread_results.clone();
    let mut pose_rmsds = vec![0.0_f64; batch];

    // Primary sort: largest |delta_e|.
    thread_results[11] =
        synthetic_result(-16.014_292, 142, 41, LocalOptTermination::LineSearchFailed);
    warp_results[11] =
        synthetic_result(-19.751_31, 168, 49, LocalOptTermination::GradientConverged);
    pose_rmsds[11] = 2.415;

    // Secondary sort on equal |delta_e| = 0.5: higher receptor-frame RMSD first (pose 17 before 4).
    thread_results[4] = synthetic_result(-15.5, 100, 34, LocalOptTermination::GradientConverged);
    warp_results[4] = synthetic_result(-16.0, 104, 35, LocalOptTermination::GradientConverged);
    pose_rmsds[4] = 0.25;

    thread_results[17] = synthetic_result(-15.5, 110, 36, LocalOptTermination::GradientConverged);
    warp_results[17] = synthetic_result(-15.0, 95, 31, LocalOptTermination::LineSearchFailed);
    pose_rmsds[17] = 0.85;

    // Tertiary sort on equal (|delta_e| = 0.125, rmsd = 0.1): ascending stable pose index (2 before 9).
    thread_results[9] = synthetic_result(-16.0, 150, 150, LocalOptTermination::MaximumIterations);
    warp_results[9] = synthetic_result(-16.125, 2000, 140, LocalOptTermination::MaximumEvaluations);
    pose_rmsds[9] = 0.1;

    thread_results[2] = synthetic_result(-16.0, 150, 150, LocalOptTermination::MaximumIterations);
    warp_results[2] = synthetic_result(-15.875, 2000, 140, LocalOptTermination::MaximumEvaluations);
    pose_rmsds[2] = 0.1;

    let mean_thread = thread_results
        .iter()
        .map(|r| f64::from(r.total_energy))
        .sum::<f64>()
        / batch as f64;
    let mean_warp = warp_results
        .iter()
        .map(|r| f64::from(r.total_energy))
        .sum::<f64>()
        / batch as f64;

    let rendered = format_mean_energy_mismatch_diagnostic(MismatchDiagnosticInput {
        complex_name: "1hsg",
        variant: CudaLocalOptimizerVariant::Opt00Bfgs,
        mean_thread,
        mean_warp,
        thread_results: &thread_results,
        warp_results: &warp_results,
        pose_rmsds: &pose_rmsds,
        cpu_oracle_passed: true,
    });
    let rendered_repeat = format_mean_energy_mismatch_diagnostic(MismatchDiagnosticInput {
        complex_name: "1hsg",
        variant: CudaLocalOptimizerVariant::Opt00Bfgs,
        mean_thread,
        mean_warp,
        thread_results: &thread_results,
        warp_results: &warp_results,
        pose_rmsds: &pose_rmsds,
        cpu_oracle_passed: true,
    });
    assert_eq!(rendered, rendered_repeat);

    let lines: Vec<&str> = rendered.lines().collect();
    assert_eq!(
        lines[0],
        format!("1hsg/Opt00Bfgs batch=20 mean energy mismatch: thread={mean_thread} vs warp={mean_warp}")
    );
    assert!(lines[1].contains(
        "cpu_fp64_endpoint_oracle=passed (all thread and warp returned poses matched CPU FP64 <=1e-2 kcal/mol)"
    ));
    assert_eq!(
        lines[2],
        "  per_pose (showing 16/20, ordered by |delta_e| desc, rmsd desc, pose asc):"
    );

    let pose_lines: Vec<&str> = lines
        .iter()
        .copied()
        .filter(|line| line.starts_with("    pose="))
        .collect();
    assert_eq!(pose_lines.len(), MAX_MISMATCH_DIAGNOSTIC_POSES);

    let ordered_indices: Vec<usize> = pose_lines
        .iter()
        .map(|line| {
            line.split_whitespace()
                .next()
                .and_then(|tok| tok.strip_prefix("pose="))
                .expect("pose token")
                .parse()
                .expect("pose index")
        })
        .collect();
    assert_eq!(
        ordered_indices,
        vec![11, 17, 4, 2, 9, 0, 1, 3, 5, 6, 7, 8, 10, 12, 13, 14]
    );
    assert_eq!(
        pose_lines[0],
        "    pose=11 thread_e=-16.0142918 warp_e=-19.7513103 delta_e=-3.7370186 rmsd=2.415000A thread_evals=142 warp_evals=168 thread_iters=41 warp_iters=49 thread_term=line-search-failed warp_term=gradient-converged"
    );
    assert_eq!(
        *lines.last().expect("footer"),
        "    ... omitted 4 lower-|delta_e| poses (omitted_max|delta_e|=0.0000000 omitted_max_rmsd=0.000000A)"
    );

    // A 16-pose batch emits every pose with no omitted-tail footer.
    let batch16 = format_mean_energy_mismatch_diagnostic(MismatchDiagnosticInput {
        complex_name: "1hsg",
        variant: CudaLocalOptimizerVariant::Opt00Bfgs,
        mean_thread: -16.0,
        mean_warp: -16.25,
        thread_results: &thread_results[..16],
        warp_results: &warp_results[..16],
        pose_rmsds: &pose_rmsds[..16],
        cpu_oracle_passed: true,
    });
    assert!(batch16.contains("showing 16/16"));
    assert!(!batch16.contains("omitted"));
}
