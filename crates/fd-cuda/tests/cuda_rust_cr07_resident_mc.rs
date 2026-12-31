mod cr_support;

use cr_support::{assert_pose_energy, cpu_grid_for, load_complex, to_core_pose};
use fd_core::UnitQuaternion;
use fd_cuda::{
    probe_cuda_devices, ChainInitSpec, CudaError, CudaLocalOptimizerVariant, CudaScoringProfile,
    CudaSession, GpuLocalOptWorkspace, GpuMcWorkspace, GpuReceptorGrid, GridKernelMapping,
    LocalOptOptions, LocalOptPoseF32, LocalOptTermination, McChainSnapshot, McChunkBufferTraffic,
    McChunkOptions, McChunkResult,
};
use fd_optim::mc_search::Pcg64;
use fd_scoring::{GridEvalScratch, MolecularSystem, PreparedGridEvaluator};
use std::f64::consts::PI;
use std::time::Instant;

fn sample_initial_chain_poses(
    system: &MolecularSystem,
    num_chains: usize,
    num_torsions: usize,
    seed: u64,
) -> Vec<LocalOptPoseF32> {
    let center_delta = system.search_box.center - system.kinematics.pivot_ref();
    let half = system.search_box.size * 0.25;
    (0..num_chains)
        .map(|chain_id| {
            let mut rng = Pcg64::from_splitmix(seed, chain_id as u64);
            let t = [
                (center_delta.x + rng.uniform_range(-half.x, half.x)) as f32,
                (center_delta.y + rng.uniform_range(-half.y, half.y)) as f32,
                (center_delta.z + rng.uniform_range(-half.z, half.z)) as f32,
            ];
            let q = rng
                .uniform_rotation()
                .expect("rot")
                .as_array()
                .map(|v| v as f32);
            let torsions = (0..num_torsions)
                .map(|_| rng.uniform_range(-PI, PI) as f32)
                .collect();
            LocalOptPoseF32 {
                translation: t,
                orientation: q,
                torsions,
            }
        })
        .collect()
}

fn host_mutate_pose(
    pose: &LocalOptPoseF32,
    rng: &mut Pcg64,
    opts: &McChunkOptions,
) -> LocalOptPoseF32 {
    let nt = pose.torsions.len();
    let mut next = pose.clone();
    let p_t = f64::from(opts.prob_translation);
    let p_r = f64::from(opts.prob_rotation);
    let p_tor = if nt > 0 {
        f64::from(opts.prob_torsion)
    } else {
        0.0
    };
    let u = rng.next_f64_unit() * (p_t + p_r + p_tor);
    if u < p_t {
        let d = rng.uniform_ball(f64::from(opts.translation_step_angstrom));
        next.translation[0] += d.x as f32;
        next.translation[1] += d.y as f32;
        next.translation[2] += d.z as f32;
    } else if u < p_t + p_r {
        let axis = rng.uniform_unit_sphere();
        let angle = rng.uniform_range(
            -f64::from(opts.rotation_step_rad),
            f64::from(opts.rotation_step_rad),
        );
        let q_rot = UnitQuaternion::from_rotation_vector(axis * angle).expect("rot vec");
        let q_cur = UnitQuaternion::new_normalized(
            f64::from(next.orientation[0]),
            f64::from(next.orientation[1]),
            f64::from(next.orientation[2]),
            f64::from(next.orientation[3]),
        )
        .expect("quat");
        next.orientation = q_rot.mul(q_cur).canonicalize().as_array().map(|v| v as f32);
    } else if nt > 0 {
        let idx = (rng.next_u64() as usize) % nt;
        let delta = rng.uniform_range(
            -f64::from(opts.torsion_step_rad),
            f64::from(opts.torsion_step_rad),
        );
        let wrapped = (f64::from(next.torsions[idx]) + delta + PI).rem_euclid(2.0 * PI) - PI;
        next.torsions[idx] = wrapped as f32;
    }
    next
}

fn run_per_step_host_mc_loop(
    ws: &mut GpuLocalOptWorkspace,
    grid: &GpuReceptorGrid,
    initial_poses: &[LocalOptPoseF32],
    seed: u64,
    opts: &McChunkOptions,
) -> (f64, Option<f32>, u64) {
    let t0 = Instant::now();
    let n = initial_poses.len();
    let mut cur_poses = initial_poses.to_vec();
    let mut cur_energies = vec![f32::INFINITY; n];
    let mut best_feasible: Option<f32> = None;
    let mut total_evals = 0u64;

    let init_res = ws
        .minimize_batch_with_variant_and_mapping(
            grid,
            opts.optimizer,
            GridKernelMapping::WarpPerPose,
            &cur_poses,
            opts.local_opt,
            opts.local_opt_params,
        )
        .expect("host loop init minimize");
    for (i, out) in init_res.results.iter().enumerate() {
        total_evals += u64::from(out.evaluations);
        if !matches!(
            out.termination,
            LocalOptTermination::LineSearchFailed | LocalOptTermination::NumericalFailure
        ) && out.total_energy.is_finite()
        {
            cur_poses[i] = out.pose.clone();
            cur_energies[i] = out.total_energy;
            if out.max_box_violation <= opts.feasibility_tolerance {
                best_feasible = Some(match best_feasible {
                    Some(prev) => prev.min(out.total_energy),
                    None => out.total_energy,
                });
            }
        }
    }

    let mut rngs: Vec<Pcg64> = (0..n)
        .map(|c| Pcg64::from_splitmix(seed ^ 0x5555, c as u64))
        .collect();
    for _step in 0..opts.chunk_steps {
        let trials: Vec<_> = (0..n)
            .map(|i| host_mutate_pose(&cur_poses[i], &mut rngs[i], opts))
            .collect();
        let step_res = ws
            .minimize_batch_with_variant_and_mapping(
                grid,
                opts.optimizer,
                GridKernelMapping::WarpPerPose,
                &trials,
                opts.local_opt,
                opts.local_opt_params,
            )
            .expect("host loop step minimize");
        for (i, out) in step_res.results.iter().enumerate() {
            total_evals += u64::from(out.evaluations);
            if matches!(
                out.termination,
                LocalOptTermination::LineSearchFailed | LocalOptTermination::NumericalFailure
            ) || !out.total_energy.is_finite()
            {
                continue;
            }
            if out.max_box_violation <= opts.feasibility_tolerance {
                best_feasible = Some(match best_feasible {
                    Some(prev) => prev.min(out.total_energy),
                    None => out.total_energy,
                });
            }
            let delta = out.total_energy - cur_energies[i];
            let accept = if delta <= 0.0 {
                true
            } else if opts.temperature_energy <= 0.0 {
                false
            } else {
                rngs[i].next_f64_open01().ln()
                    < (-f64::from(delta) / f64::from(opts.temperature_energy))
            };
            if accept {
                cur_poses[i] = out.pose.clone();
                cur_energies[i] = out.total_energy;
            }
        }
    }

    (
        t0.elapsed().as_secs_f64() * 1000.0,
        best_feasible,
        total_evals,
    )
}

fn assert_resident_scores(
    cpu: PreparedGridEvaluator<'_>,
    result: &McChunkResult,
    opts: McChunkOptions,
    label: &str,
) {
    let mut scratch = GridEvalScratch::default();
    let mut total_evaluations = 0;
    let mut total_iterations = 0;
    let mut feasible = Vec::new();
    for (chain, snapshot) in result.chains.iter().enumerate() {
        let st = snapshot.state;
        total_evaluations += u64::from(st.total_evaluations);
        total_iterations += u64::from(st.total_iterations);
        if st.initialized == 1 {
            let expected = cpu
                .evaluate_pose_with_scratch(&to_core_pose(&snapshot.cur_pose), &mut scratch)
                .unwrap()
                .breakdown;
            assert_pose_energy(
                [
                    st.cur_inter_energy,
                    st.cur_intra_energy,
                    st.cur_box_penalty,
                    st.cur_total_energy,
                ],
                expected,
                &format!("{label} chain {chain} current"),
            );
        }
        if st.has_best != 0 {
            let view = cpu
                .evaluate_pose_with_scratch(&to_core_pose(&snapshot.best_pose), &mut scratch)
                .expect("rescore resident best pose");
            assert_pose_energy(
                [
                    st.best_inter_energy,
                    st.best_intra_energy,
                    st.best_box_penalty,
                    st.best_total_energy,
                ],
                view.breakdown,
                &format!("{label} chain {chain} best"),
            );
            let search_box = cpu.system().search_box;
            let max_excess = cpu
                .system()
                .ligand_sites
                .iter()
                .map(|site| {
                    let p = view.atom_coords[site.atom_index];
                    let delta = p - search_box.clamp(p);
                    delta.x.abs().max(delta.y.abs()).max(delta.z.abs())
                })
                .fold(0.0, f64::max);
            assert!(
                (f64::from(st.best_max_box_violation) - max_excess).abs() < 1e-4,
                "{label} chain {chain}: CPU box excess {max_excess}, CUDA {}",
                st.best_max_box_violation,
            );
            assert_eq!(
                st.best_feasible != 0,
                st.best_max_box_violation <= opts.feasibility_tolerance
            );
            if st.best_feasible != 0 {
                feasible.push((chain, st.best_total_energy));
            }
        }
    }
    assert_eq!(result.total_evaluations, total_evaluations, "{label}");
    assert_eq!(result.total_iterations, total_iterations, "{label}");
    let best = feasible
        .into_iter()
        .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap())
        .map(|(index, _)| index);
    assert_eq!(result.best_feasible_chain, best, "{label}");
}

#[test]
#[ignore = "requires live NVIDIA GPU and libcuda.so.1"]
fn live_first_order_warp_budget_tail_and_cpu_endpoints() {
    use fd_cuda::{FirstOrder, LocalOptTermination};
    let session = CudaSession::new(0).unwrap();
    let profile = CudaScoringProfile::Vina;
    for id in ["3ptb", "1hsg"] {
        let fx = load_complex(&session, id, profile);
        let (system, grid) = cpu_grid_for(&fx);
        let cpu = PreparedGridEvaluator::new(&system, &grid).unwrap();
        let poses = sample_initial_chain_poses(&fx.system, 9, fx.lig_desc.joints.len(), 42);
        let mut ws = GpuLocalOptWorkspace::new_rust(
            &fx.gpu_grid,
            &fx.lig_desc,
            profile.default_weights(),
            poses.len(),
        )
        .unwrap();
        let mut scratch = GridEvalScratch::default();
        // Infer D from finite differences of atom positions, independently of
        // the device's lever formula. With a small explicit BB step and the
        // first FIRE kick both increments are -0.02² D² g at the chart origin.
        let origin = LocalOptPoseF32 {
            translation: [0.; 3],
            orientation: [1., 0., 0., 0.],
            torsions: vec![0.; fx.lig_desc.joints.len()],
        };
        let p = to_core_pose(&origin);
        let view = cpu.evaluate_pose_with_scratch(&p, &mut scratch).unwrap();
        let grad = view.param_gradient;
        let mut metric = vec![1.; grad.len()];
        for k in 3..grad.len() {
            let mut dz = vec![0.; grad.len()];
            dz[k] = 1e-5;
            let mut shifted = view.atom_coords.to_vec();
            system
                .kinematics
                .apply_pose(&p.retract(&dz).unwrap(), &mut shifted)
                .unwrap();
            let rms2 = shifted
                .iter()
                .zip(view.atom_coords)
                .map(|(a, b)| (*a - *b).norm().powi(2))
                .sum::<f64>()
                / (shifted.len() as f64 * dz[k].powi(2));
            metric[k] = 1. / rms2.max(1.);
        }
        let grad = grad.to_vec();
        for method in [FirstOrder::Fire, FirstOrder::BarzilaiBorwein] {
            for scaled in [false, true] {
                let one = ws
                    .minimize_first_order(
                        &fx.gpu_grid,
                        std::slice::from_ref(&origin),
                        LocalOptOptions {
                            max_evaluations: 2,
                            initial_step: 0.0004,
                            ..Default::default()
                        },
                        method,
                        scaled,
                    )
                    .unwrap();
                let r = &one.results[0];
                assert_eq!((r.iterations, r.evaluations), (1, 2));
                let dz = fd_core::Pose::tangent_displacement(&p, &to_core_pose(&r.pose)).unwrap();
                for (k, &delta) in dz.iter().enumerate() {
                    let expected = -0.0004 * grad[k] * if scaled { metric[k] } else { 1. };
                    assert!(
                        (delta - expected).abs() < 1e-5,
                        "{id} {method:?} scaled={scaled} k={k} delta={delta} expected={expected}"
                    );
                }
                let mut run = |cap| {
                    ws.minimize_first_order(
                        &fx.gpu_grid,
                        &poses,
                        LocalOptOptions {
                            max_evaluations: cap,
                            ..Default::default()
                        },
                        method,
                        scaled,
                    )
                    .unwrap()
                    .results
                };
                let initial = run(1);
                let end = run(64);
                assert_eq!(end.len(), poses.len());
                assert!(end
                    .iter()
                    .zip(&initial)
                    .any(|(r, b)| r.total_energy < b.total_energy));
                for (r, b) in end.iter().zip(&initial) {
                    assert_eq!((b.iterations, b.evaluations), (0, 1));
                    assert!(r.evaluations <= 64 && r.total_energy <= b.total_energy);
                    assert_ne!(r.termination, LocalOptTermination::NumericalFailure);
                    let score = cpu
                        .evaluate_pose_with_scratch(&to_core_pose(&r.pose), &mut scratch)
                        .unwrap()
                        .breakdown;
                    assert_pose_energy(
                        [
                            r.inter_energy,
                            r.intra_energy,
                            r.box_penalty,
                            r.total_energy,
                        ],
                        score,
                        id,
                    );
                }
            }
        }
    }
}

#[test]
#[ignore = "requires live NVIDIA GPU and libcuda.so.1"]
fn live_opt01_resident_first_trial_matches_explicit_step() {
    let session = CudaSession::new(0).unwrap();
    let profile = CudaScoringProfile::Vina;
    let fx = load_complex(&session, "3ptb", profile);
    let initial = sample_initial_chain_poses(&fx.system, 1, fx.lig_desc.joints.len(), 42);
    let mut ws =
        GpuMcWorkspace::new_rust(&fx.gpu_grid, &fx.lig_desc, profile.default_weights(), 1).unwrap();
    let mut run = |local_opt, normalize| {
        ws.init_chains(&initial, 42, 17, None).unwrap();
        let opts = McChunkOptions {
            optimizer: CudaLocalOptimizerVariant::Opt01Lbfgs,
            chunk_steps: 0,
            local_opt,
            ..Default::default()
        };
        let pending = ws
            .launch_opt01_trial(
                &fx.gpu_grid,
                opts,
                fd_cuda::Opt01Trial {
                    normalize_first: normalize,
                    rechart: false,
                },
            )
            .unwrap();
        ws.finish_chunk(pending).unwrap()
    };
    let start = run(
        LocalOptOptions {
            max_iterations: 0,
            ..Default::default()
        },
        false,
    );
    let g = start.chains[0].state.cur_grad_norm;
    assert!(g > 1.0 && g.is_finite());
    let opts = LocalOptOptions {
        max_iterations: 1,
        max_evaluations: 2,
        ..Default::default()
    };
    let normalized = run(opts, true);
    let explicit = run(
        LocalOptOptions {
            initial_step: (opts.initial_step / g).max(opts.min_step),
            ..opts
        },
        false,
    );
    assert_eq!(normalized.total_evaluations, 2);
    assert_eq!(normalized.chains, explicit.chains);
}

#[test]
#[ignore = "requires live NVIDIA GPU and libcuda.so.1"]
fn live_opt01_rechart_charges_once_and_preserves_unaffected_starts() {
    let session = CudaSession::new(0).unwrap();
    let profile = CudaScoringProfile::Vina;
    let fx = load_complex(&session, "3ptb", profile);
    let initial = sample_initial_chain_poses(&fx.system, 32, fx.lig_desc.joints.len(), 42);
    let mut ws = GpuLocalOptWorkspace::new_rust(
        &fx.gpu_grid,
        &fx.lig_desc,
        profile.default_weights(),
        initial.len(),
    )
    .unwrap();
    let mut run = |poses: &[LocalOptPoseF32], opts: LocalOptOptions, rechart| {
        ws.minimize_opt01_trial(
            &fx.gpu_grid,
            poses,
            opts,
            Default::default(),
            fd_cuda::Opt01Trial {
                normalize_first: false,
                rechart,
            },
        )
        .unwrap()
        .results
    };
    let base = LocalOptOptions {
        max_iterations: 1,
        max_evaluations: 128,
        ..Default::default()
    };
    let first = run(&initial, base, false);
    assert_eq!(first, run(&initial, base, true));
    let unit = |q: [f32; 4]| {
        let [w, x, y, z] = q.map(f64::from);
        fd_core::UnitQuaternion::new_normalized(w, x, y, z).unwrap()
    };
    let mut tested = 0;
    for (start, r) in initial.iter().zip(&first) {
        let angle = unit(r.pose.orientation)
            .mul(unit(start.orientation).conjugate())
            .canonicalize()
            .to_rotation_vector()
            .norm() as f32;
        if r.iterations != 1 || !(0.01..3.09).contains(&angle) {
            continue;
        }
        let poses = std::slice::from_ref(start);
        let opts = LocalOptOptions {
            max_iterations: 2,
            max_evaluations: r.evaluations + 2,
            max_chart_rotation_rad: angle + 0.0005,
            ..base
        };
        let before = run(
            poses,
            LocalOptOptions {
                max_iterations: 1,
                ..opts
            },
            false,
        )
        .remove(0);
        if before.pose != r.pose || before.evaluations != r.evaluations {
            continue;
        }
        let tight = LocalOptOptions {
            max_evaluations: r.evaluations + 1,
            ..opts
        };
        assert_eq!(run(poses, tight, true), run(poses, tight, false));
        let reset = run(poses, opts, true).remove(0);
        assert_eq!(reset.evaluations, opts.max_evaluations);
        assert!(reset.iterations <= 2);
        // A fresh steepest descent direction must use the gradient in the
        // new chart. Check the equivalent one-step restart independently.
        let expected = run(
            std::slice::from_ref(&r.pose),
            LocalOptOptions {
                max_evaluations: 2,
                max_iterations: 1,
                ..opts
            },
            false,
        )
        .remove(0);
        assert_eq!(reset.iterations, 1 + expected.iterations);
        assert_eq!(
            reset.line_search_steps,
            r.line_search_steps + expected.line_search_steps
        );
        assert!(
            (reset.total_energy - expected.total_energy).abs()
                <= 1e-4 * expected.total_energy.abs().max(1.0)
        );
        tested += 1;
        if tested == 3 {
            break;
        }
    }
    assert_eq!(tested, 3);
}

#[test]
#[ignore = "requires live NVIDIA GPU and libcuda.so.1"]
fn live_ordered_pair_gradient_tail_replay_and_cpu_endpoints() {
    eprintln!(
        "ordered pair PTX {}: starting session",
        fd_cuda::grid_ptx_sha256()
    );
    let session = CudaSession::new(0).unwrap();
    let profile = CudaScoringProfile::Vina;
    let weights = profile.default_weights();
    for id in ["3ptb", "1hsg"] {
        eprintln!("{id}: loading grids");
        let fx = load_complex(&session, id, profile);
        let (system, cpu_grid) = cpu_grid_for(&fx);
        let initial = sample_initial_chain_poses(&fx.system, 9, fx.lig_desc.joints.len(), 42);
        let mut ws = GpuMcWorkspace::new_rust(&fx.gpu_grid, &fx.lig_desc, weights, 9).unwrap();
        let init = |w: &mut GpuMcWorkspace| w.init_chains(&initial, 42, 17, None).unwrap();
        init(&mut ws);
        let mut opts = McChunkOptions {
            chunk_steps: 0,
            local_opt: LocalOptOptions {
                max_iterations: 0,
                ..Default::default()
            },
            ..Default::default()
        };
        let unsupported = McChunkOptions {
            optimizer: CudaLocalOptimizerVariant::Opt01Lbfgs,
            ..opts
        };
        assert!(ws.launch_ordered_chunk(&fx.gpu_grid, unsupported).is_err());
        assert!(!ws.has_ordered_pair_stage());
        assert!(ws.launch_staged_ordered_chunk(&fx.gpu_grid, opts).is_err());
        let mut staged =
            GpuMcWorkspace::new_rust_ordered(&fx.gpu_grid, &fx.lig_desc, weights, 9).unwrap();
        let staged_run = |w: &mut GpuMcWorkspace, o| {
            assert!(w.has_ordered_pair_stage());
            let h = w.launch_staged_ordered_chunk(&fx.gpu_grid, o).unwrap();
            w.finish_chunk(h).unwrap()
        };
        let run = |w: &mut GpuMcWorkspace, o: McChunkOptions| {
            eprintln!("{id}: launching {} steps", o.chunk_steps);
            let pending = w.launch_ordered_chunk(&fx.gpu_grid, o).unwrap();
            let result = w.finish_chunk(pending).unwrap();
            eprintln!(
                "{id}: snapshot received, {} evaluations",
                result.total_evaluations
            );
            result
        };
        // Probe both sides of tile boundaries against the independent serial
        // accumulation. Pair prefixes are synthetic numerical tests, not docks.
        let check_initial = |w: &mut GpuMcWorkspace, desc: &fd_cuda::LocalOptLigandDesc| {
            let first = run(w, opts);
            let mut oracle = GpuLocalOptWorkspace::new(&fx.gpu_grid, desc, weights, 9).unwrap();
            let reference = oracle
                .minimize_batch(&fx.gpu_grid, &initial, opts.local_opt)
                .unwrap();
            assert_eq!(first.chains.len(), initial.len());
            for (chain, r) in first.chains.iter().zip(reference.results) {
                assert_eq!(chain.state.initialized, 1);
                let g = chain.state.cur_grad_norm;
                assert!(
                    (g - r.gradient_norm).abs() <= 1e-4 * r.gradient_norm.max(1.),
                    "{id} pairs={}: {g} vs {}",
                    desc.intra_pairs.len(),
                    r.gradient_norm
                );
            }
        };
        check_initial(&mut ws, &fx.lig_desc);
        if id == "1hsg" {
            for count in [0, 1, 31, 32, 33, 63, 64, 65] {
                let mut desc = fx.lig_desc.clone();
                desc.intra_pairs.truncate(count);
                assert_eq!(desc.intra_pairs.len(), count);
                let mut prefix = GpuMcWorkspace::new_rust(&fx.gpu_grid, &desc, weights, 9).unwrap();
                init(&mut prefix);
                check_initial(&mut prefix, &desc);
                staged = staged
                    .rebind_ligand(&fx.gpu_grid, &desc, weights, 9)
                    .unwrap();
                let mut fresh =
                    GpuMcWorkspace::new_rust_ordered(&fx.gpu_grid, &desc, weights, 9).unwrap();
                for w in [&mut staged, &mut fresh, &mut prefix] {
                    w.init_chains(&initial[..7], 42, 17, None).unwrap();
                }
                let expected = run(&mut prefix, opts).chains;
                assert_eq!(staged_run(&mut staged, opts).chains, expected);
                assert_eq!(staged_run(&mut fresh, opts).chains, expected);
            }
        }
        opts.local_opt = LocalOptOptions::default();
        opts.chunk_steps = 4;
        init(&mut ws);
        let full = run(&mut ws, opts);
        staged = staged
            .rebind_ligand(&fx.gpu_grid, &fx.lig_desc, weights, 9)
            .unwrap();
        init(&mut staged);
        assert_eq!(full.chains, staged_run(&mut staged, opts).chains);
        let mut compact =
            GpuMcWorkspace::new_staged_opt00(&fx.gpu_grid, &fx.lig_desc, weights, 9, None).unwrap();
        init(&mut compact);
        assert!(compact.launch_chunk(&fx.gpu_grid, opts).is_err());
        assert_eq!(full.chains, staged_run(&mut compact, opts).chains);
        let mut rebound = compact
            .rebind_ligand(&fx.gpu_grid, &fx.lig_desc, weights, 9)
            .unwrap();
        init(&mut rebound);
        assert_eq!(full.chains, staged_run(&mut rebound, opts).chains);
        assert!(full.chains.iter().any(|s| s.state.has_best != 0));
        assert_resident_scores(
            PreparedGridEvaluator::new(&system, &cpu_grid).unwrap(),
            &full,
            opts,
            id,
        );
        init(&mut ws);
        opts.chunk_steps = 2;
        run(&mut ws, opts);
        assert_eq!(full.chains, run(&mut ws, opts).chains);
    }
}

#[test]
#[ignore = "requires live NVIDIA GPU and libcuda.so.1"]
fn live_ordered_cr07_split_preserves_every_chain() {
    // Keep the original atomic control below. Compare its exact 32-chain
    // workload and split boundary under both ordered storage policies.
    let session = CudaSession::new(0).unwrap();
    let profile = CudaScoringProfile::Vina;
    for name in ["3ptb", "1stp"] {
        let fx = load_complex(&session, name, profile);
        let starts = sample_initial_chain_poses(&fx.system, 32, fx.lig_desc.joints.len(), 42);
        let mut reference = None;
        for staged in [false, true] {
            let create = if staged {
                GpuMcWorkspace::new_rust_ordered
            } else {
                GpuMcWorkspace::new_rust
            };
            let mut ws = create(&fx.gpu_grid, &fx.lig_desc, profile.default_weights(), 32).unwrap();
            assert_eq!(ws.has_ordered_pair_stage(), staged);
            for steps in [&[8][..], &[4, 4][..], &[8][..]] {
                ws.init_chains(&starts, 42, 0x9e37, Some(32 * 900)).unwrap();
                let mut last = None;
                for &chunk_steps in steps {
                    let opts = McChunkOptions {
                        optimizer: CudaLocalOptimizerVariant::Opt00Bfgs,
                        chunk_steps,
                        local_opt: LocalOptOptions {
                            max_iterations: 60,
                            max_evaluations: 180,
                            ..Default::default()
                        },
                        ..Default::default()
                    };
                    let handle = ws.launch_ordered_chunk(&fx.gpu_grid, opts).unwrap();
                    last = Some(ws.finish_chunk(handle).unwrap().chains);
                }
                let chains = last.unwrap();
                assert_eq!(chains.len(), 32);
                assert!(chains.iter().any(|s| s.state.has_best != 0));
                assert_eq!(
                    reference.get_or_insert_with(|| chains.clone()),
                    &chains,
                    "{name}: staged={staged} steps={steps:?}"
                );
            }
        }
    }
}

#[test]
#[ignore = "requires live NVIDIA GPU and libcuda.so.1"]
fn live_blackwell_cr07_resident_mc_and_bench() {
    let devices = probe_cuda_devices().expect("probe GPU");
    let d0 = &devices[0];
    println!(
        "GPU[0]: {} (CC {}.{}, driver={}, SMs={})",
        d0.name, d0.compute_major, d0.compute_minor, d0.driver_version, d0.multiprocessor_count
    );

    let session = CudaSession::new(0).expect("session");
    let weights = CudaScoringProfile::Vina.default_weights();
    let num_chains = 32usize;

    for complex_name in ["3ptb", "1stp"] {
        let fx = load_complex(&session, complex_name, CudaScoringProfile::Vina);
        let (system, cpu_grid) = cpu_grid_for(&fx);
        let cpu = PreparedGridEvaluator::new(&system, &cpu_grid).unwrap();
        let nt = fx.lig_desc.joints.len();
        let initial_poses = sample_initial_chain_poses(&fx.system, num_chains, nt, 42);
        println!(
            "Complex {}: atoms={}, torsions={}, intra_pairs={}, dim={}",
            fx.name,
            fx.lig_desc.atoms.len(),
            nt,
            fx.lig_desc.intra_pairs.len(),
            6 + nt
        );

        // 1. Seed reproducibility & chunk continuity check (`4 + 4 == 8` steps).
        let opts_8 = McChunkOptions {
            optimizer: CudaLocalOptimizerVariant::Opt00Bfgs,
            chunk_steps: 8,
            local_opt: LocalOptOptions {
                max_iterations: 60,
                max_evaluations: 180,
                ..LocalOptOptions::default()
            },
            ..McChunkOptions::default()
        };
        let mut ws_a = GpuMcWorkspace::new_rust(&fx.gpu_grid, &fx.lig_desc, weights, num_chains)
            .expect("mc ws a");
        let mut ws_b = GpuMcWorkspace::new_rust(&fx.gpu_grid, &fx.lig_desc, weights, num_chains)
            .expect("mc ws b");
        ws_a.init_chains(&initial_poses, 42, 0x9e37, Some(32 * 900))
            .expect("init a");
        ws_b.init_chains(&initial_poses, 42, 0x9e37, Some(32 * 900))
            .expect("init b");
        let res_a = ws_a.run_chunk(&fx.gpu_grid, opts_8).expect("chunk 8 a");
        let res_b = ws_b.run_chunk(&fx.gpu_grid, opts_8).expect("chunk 8 b");
        for i in 0..num_chains {
            assert_eq!(
                res_a.chains[i], res_b.chains[i],
                "same seed determinism failed on chain {i}"
            );
        }

        // Chunk split continuity: 2 x 4-step chunks == 1 x 8-step chunk.
        let opts_4 = McChunkOptions {
            chunk_steps: 4,
            ..opts_8
        };
        ws_b.init_chains(&initial_poses, 42, 0x9e37, Some(32 * 900))
            .expect("init split");
        let _ = ws_b.run_chunk(&fx.gpu_grid, opts_4).expect("chunk 4 #1");
        let res_split = ws_b.run_chunk(&fx.gpu_grid, opts_4).expect("chunk 4 #2");
        for i in 0..num_chains {
            assert_eq!(
                res_a.chains[i], res_split.chains[i],
                "chunk split 4+4 != 8 on chain {i}"
            );
        }

        // Grid binding check: running initialized chains against another grid object must fail.
        if complex_name == "3ptb" {
            let other_fx = load_complex(&session, "3ptb", CudaScoringProfile::Vina);
            assert!(matches!(
                ws_a.run_chunk(&other_fx.gpu_grid, opts_8),
                Err(fd_cuda::CudaError::InvalidInput(_))
            ));
        }

        // Different seed produces distinct trajectory.
        let poses_diff_seed = sample_initial_chain_poses(&fx.system, num_chains, nt, 1337);
        ws_b.init_chains(&poses_diff_seed, 1337, 0x9e37, Some(32 * 900))
            .expect("init diff seed");
        let res_diff = ws_b
            .run_chunk(&fx.gpu_grid, opts_8)
            .expect("chunk diff seed");
        assert!(
            res_a
                .chains
                .iter()
                .zip(&res_diff.chains)
                .any(|(a, b)| a.best_pose != b.best_pose),
            "distinct seeds should explore distinct trajectories"
        );

        // 2. Strict evaluation budget conservation under tight quota.
        let tight_total_budget = (num_chains as u32) * 300;
        let opts_budget = McChunkOptions {
            optimizer: CudaLocalOptimizerVariant::Opt01Lbfgs,
            chunk_steps: 16,
            local_opt: LocalOptOptions {
                max_iterations: 80,
                max_evaluations: 120,
                ..LocalOptOptions::default()
            },
            ..McChunkOptions::default()
        };
        ws_a.init_chains(&initial_poses, 777, 0xabc, Some(tight_total_budget))
            .expect("init tight budget");
        let res_budget = ws_a
            .run_chunk(&fx.gpu_grid, opts_budget)
            .expect("budget chunk");
        assert!(
            res_budget.total_evaluations <= u64::from(tight_total_budget),
            "{}: global eval budget exceeded: {} > {}",
            fx.name,
            res_budget.total_evaluations,
            tight_total_budget
        );
        for (cid, ch) in res_budget.chains.iter().enumerate() {
            let st = ch.state;
            assert_eq!(
                st.total_evaluations + st.remaining_evals,
                300,
                "{} chain {cid} eval conservation broken",
                fx.name
            );
            if st.remaining_evals == 0 {
                assert_eq!(st.budget_exhausted, 1);
            }
            assert!(st.cur_total_energy.is_finite());
            if st.has_best != 0 {
                assert!(st.best_total_energy.is_finite());
            }
        }
        assert_resident_scores(cpu, &res_a, opts_8, fx.name);
        assert_resident_scores(cpu, &res_budget, opts_budget, fx.name);
        let best_idx = res_budget
            .best_feasible_chain
            .expect("expected at least one feasible chain under tight budget");
        println!(
            "PASS {}/provenance+budget: deterministic 8==(4+4), best_feasible_E={:.4}, total_evals={}/{}",
            fx.name,
            res_budget.chains[best_idx].state.best_total_energy,
            res_budget.total_evaluations,
            tight_total_budget
        );

        // 3. Benchmark: Resident GPU MC chunk vs per-step host loop (`chains = 64, chunk_steps = 64`).
        let bench_chains = 64usize;
        let bench_poses = sample_initial_chain_poses(&fx.system, bench_chains, nt, 99);
        let mut ws_bench =
            GpuMcWorkspace::new_rust(&fx.gpu_grid, &fx.lig_desc, weights, bench_chains)
                .expect("mc ws bench");
        let mut host_ws =
            GpuLocalOptWorkspace::new(&fx.gpu_grid, &fx.lig_desc, weights, bench_chains)
                .expect("host ws");

        for variant in [
            CudaLocalOptimizerVariant::Opt00Bfgs,
            CudaLocalOptimizerVariant::Opt01Lbfgs,
        ] {
            let bench_opts = McChunkOptions {
                optimizer: variant,
                chunk_steps: 64,
                local_opt: LocalOptOptions {
                    max_iterations: 25,
                    max_evaluations: 64,
                    ..LocalOptOptions::default()
                },
                ..McChunkOptions::default()
            };
            // Warmup resident path once.
            ws_bench
                .init_chains(&bench_poses, 99, 0x111, None)
                .expect("warmup init");
            let _ = ws_bench
                .run_chunk(&fx.gpu_grid, bench_opts)
                .expect("warmup run");

            let (host_ms, host_best, host_evals) = run_per_step_host_mc_loop(
                &mut host_ws,
                &fx.gpu_grid,
                &bench_poses,
                99,
                &bench_opts,
            );

            let res_init_ms = ws_bench
                .init_chains(&bench_poses, 99, 0x111, None)
                .expect("bench init");
            let res_out = ws_bench
                .run_chunk(&fx.gpu_grid, bench_opts)
                .expect("bench chunk");
            let resident_total_ms = res_init_ms + res_out.total_ms;
            assert_resident_scores(cpu, &res_out, bench_opts, fx.name);
            let best_chain = res_out
                .best_feasible_chain
                .expect("expected feasible best chain in resident MC");
            let res_best = res_out.chains[best_chain].state.best_total_energy;
            let host_best_e = host_best.expect("expected feasible best in host loop");

            let mut acc_mc = 0u64;
            let mut rej_mc = 0u64;
            let mut rej_loc = 0u64;
            for ch in &res_out.chains {
                acc_mc += u64::from(ch.state.proposals_accepted_mc);
                rej_mc += u64::from(ch.state.proposals_rejected_mc);
                rej_loc += u64::from(ch.state.proposals_rejected_local);
                assert!(ch.state.cur_total_energy.is_finite());
                assert!(ch.state.best_total_energy.is_finite());
                assert!(ch.best_pose.translation.iter().all(|v| v.is_finite()));
                assert!(ch.best_pose.orientation.iter().all(|v| v.is_finite()));
                assert!(ch.best_pose.torsions.iter().all(|v| v.is_finite()));
            }
            println!(
                "BENCH {}/{variant:?} chains={bench_chains} steps=64: host_loop={host_ms:.3}ms, resident_total={resident_total_ms:.3}ms (init_htod={res_init_ms:.3}, cfg_htod={:.3}, kernel={:.3}, dtoh={:.3}), speedup={:.2}x | best_host={host_best_e:.4}, best_resident={res_best:.4}, evals_host={host_evals}, evals_resident={} (mc_acc={acc_mc}, mc_rej={rej_mc}, loc_rej={rej_loc})",
                fx.name,
                res_out.htod_ms,
                res_out.kernel_ms,
                res_out.dtoh_ms,
                host_ms / resident_total_ms,
                res_out.total_evaluations
            );
            // Independent oracle from literal element sizes (config 124 B, state 120 B, vec3/vec4 16 B, f32 4 B).
            let traffic: McChunkBufferTraffic = res_out
                .successful_buffer_traffic()
                .expect("successful chunk traffic");
            let n = bench_chains as u64;
            let tor_bytes = 2 * n * nt as u64 * 4;
            assert_eq!(traffic.htod_copies, 1);
            assert_eq!(traffic.htod_bytes, 124);
            assert_eq!(traffic.dtoh_copies, if nt == 0 { 5 } else { 7 });
            assert_eq!(traffic.dtoh_bytes, n * 184 + tor_bytes);
            println!(
                "TRAFFIC {}/{variant:?} per successful chunk: htod_bytes={} htod_copies={} dtoh_bytes={} dtoh_copies={} (payload only; htod_ms=CPU enqueue, kernel_ms=device event, dtoh_ms=device event through pinned snapshot)",
                fx.name,
                traffic.htod_bytes,
                traffic.htod_copies,
                traffic.dtoh_bytes,
                traffic.dtoh_copies
            );
            assert!(
                resident_total_ms < host_ms,
                "{}/{variant:?}: resident ({resident_total_ms:.3}ms) vs host loop ({host_ms:.3}ms)",
                fx.name
            );
        }
    }
}

#[test]
#[ignore = "requires NVIDIA GPU / libcuda.so.1; run serialized with flock"]
fn live_resident_mc_packed_multiseed_matches_solo_bit_for_bit() {
    let devs = probe_cuda_devices().expect("probe CUDA devices");
    assert!(!devs.is_empty(), "expected at least one CUDA device");
    let session = CudaSession::new(0).expect("open CUDA session");
    let fx = load_complex(&session, "3ptb", CudaScoringProfile::Vina);
    let weights = CudaScoringProfile::Vina.default_weights();
    let nt = fx.lig_desc.joints.len();
    let chains_per_seed = 8usize;
    let num_seeds = 16usize;
    let total_chains = chains_per_seed * num_seeds;
    let lig_hash = 0xDEAD_BEEF_CAFE_0001u64;
    let per_seed_budget = 8u32 * 512u32;
    let opts = McChunkOptions {
        optimizer: CudaLocalOptimizerVariant::Opt00Bfgs,
        chunk_steps: 8,
        local_opt: LocalOptOptions {
            max_iterations: 20,
            max_evaluations: 64,
            ..LocalOptOptions::default()
        },
        ..McChunkOptions::default()
    };

    let mut solo_ws =
        GpuMcWorkspace::new_rust(&fx.gpu_grid, &fx.lig_desc, weights, chains_per_seed)
            .expect("solo ws");
    let mut packed_ws = GpuMcWorkspace::new_rust(&fx.gpu_grid, &fx.lig_desc, weights, total_chains)
        .expect("packed ws");

    let mut packed_poses = Vec::with_capacity(total_chains);
    let mut packed_specs = Vec::with_capacity(total_chains);
    let mut solo_results = Vec::with_capacity(num_seeds);

    for s_idx in 0..num_seeds {
        let seed = 100u64 + s_idx as u64;
        let poses = sample_initial_chain_poses(&fx.system, chains_per_seed, nt, seed);
        solo_ws
            .init_chains(&poses, seed, lig_hash, Some(per_seed_budget))
            .expect("solo init");
        solo_results.push(solo_ws.run_chunk(&fx.gpu_grid, opts).expect("solo chunk"));

        for chain_id in 0..chains_per_seed {
            let base = per_seed_budget / (chains_per_seed as u32);
            let rem = per_seed_budget % (chains_per_seed as u32);
            packed_specs.push(ChainInitSpec {
                seed,
                ligand_identity_hash: lig_hash,
                logical_chain_id: chain_id,
                eval_budget: Some(base + u32::from((chain_id as u32) < rem)),
            });
        }
        packed_poses.extend(poses);
    }

    packed_ws
        .init_chains_with_specs(&packed_poses, &packed_specs)
        .expect("packed init");
    let packed_res = packed_ws
        .run_chunk(&fx.gpu_grid, opts)
        .expect("packed chunk");
    assert_eq!(packed_res.chains.len(), total_chains);

    for (s_idx, solo) in solo_results.iter().enumerate() {
        let slice = &packed_res.chains[s_idx * chains_per_seed..(s_idx + 1) * chains_per_seed];
        assert_eq!(
            slice,
            &solo.chains[..],
            "seed index {s_idx} packed chains must match solo execution bit-for-bit"
        );
    }
}

#[test]
#[ignore = "requires NVIDIA GPU / libcuda.so.1; run serialized with flock"]
fn live_resident_mc_concurrent_multistream_distinct_ligands_matches_solo_bit_for_bit() {
    let devs = probe_cuda_devices().expect("probe CUDA devices");
    assert!(!devs.is_empty(), "expected at least one CUDA device");
    let session = CudaSession::new(0).expect("open CUDA session");
    let weights = CudaScoringProfile::Vina.default_weights();
    let names = ["3ptb", "1stp", "10gs", "1hsg"];
    let num_chains = 8usize;
    let opts = McChunkOptions {
        optimizer: CudaLocalOptimizerVariant::Opt00Bfgs,
        chunk_steps: 6,
        local_opt: LocalOptOptions {
            max_iterations: 20,
            max_evaluations: 64,
            ..LocalOptOptions::default()
        },
        ..McChunkOptions::default()
    };

    let fixtures: Vec<_> = names
        .iter()
        .map(|n| load_complex(&session, n, CudaScoringProfile::Vina))
        .collect();
    let mut solo_results = Vec::with_capacity(fixtures.len());
    let mut conc_workspaces = Vec::with_capacity(fixtures.len());
    let mut pending = Vec::with_capacity(fixtures.len());

    for (idx, fx) in fixtures.iter().enumerate() {
        let seed = 42u64 + idx as u64;
        let lig_hash = 0xCAFE_0000u64 + idx as u64;
        let nt = fx.lig_desc.joints.len();
        let poses = sample_initial_chain_poses(&fx.system, num_chains, nt, seed);

        let mut solo_ws = GpuMcWorkspace::new_rust(&fx.gpu_grid, &fx.lig_desc, weights, num_chains)
            .expect("solo ws");
        solo_ws
            .init_chains(&poses, seed, lig_hash, None)
            .expect("solo init");
        solo_results.push(solo_ws.run_chunk(&fx.gpu_grid, opts).expect("solo run"));

        let mut conc_ws = GpuMcWorkspace::new_rust(&fx.gpu_grid, &fx.lig_desc, weights, num_chains)
            .expect("conc ws");
        conc_ws
            .init_chains(&poses, seed, lig_hash, None)
            .expect("conc init");
        conc_workspaces.push(conc_ws);
    }

    for (ws, fx) in conc_workspaces.iter_mut().zip(&fixtures) {
        pending.push(ws.launch_chunk(&fx.gpu_grid, opts).expect("launch chunk"));
    }

    for (idx, ((ws, handle), solo)) in conc_workspaces
        .iter_mut()
        .zip(pending)
        .zip(&solo_results)
        .enumerate()
    {
        let conc_res = ws.finish_chunk(handle).expect("finish chunk");
        assert_eq!(
            conc_res.total_evaluations, solo.total_evaluations,
            "{}: total evaluations differ between concurrent streams and sequential",
            fixtures[idx].name
        );
        assert_eq!(
            conc_res.chains.len(),
            solo.chains.len(),
            "{}: chain count mismatch",
            fixtures[idx].name
        );
        for (c_idx, (c, s)) in conc_res.chains.iter().zip(&solo.chains).enumerate() {
            assert_eq!(
                c.state.best_total_energy.to_bits(),
                s.state.best_total_energy.to_bits(),
                "{} chain {c_idx}: best energy bits differ",
                fixtures[idx].name
            );
            assert_eq!(
                c, s,
                "{} chain {c_idx}: snapshot differs between multi-stream and sequential",
                fixtures[idx].name
            );
        }
    }
}

// Compare exported values exactly, including signed zero and NaN payloads.
fn first_snapshot_difference(a: &McChainSnapshot, b: &McChainSnapshot) -> Option<String> {
    macro_rules! compare {
        ($($field:ident),+ $(,)?) => {
            $(if a.state.$field.to_le_bytes() != b.state.$field.to_le_bytes() {
                return Some(format!(
                    "{}: {:?} vs {:?} (little-endian bytes {:02x?} vs {:02x?})",
                    stringify!($field), a.state.$field, b.state.$field,
                    a.state.$field.to_le_bytes(), b.state.$field.to_le_bytes()
                ));
            })+
        };
    }
    compare!(
        initialized,
        proposal_index,
        proposals_attempted,
        rng_state,
        rng_inc,
        proposals_accepted_mc,
        proposals_rejected_mc,
        proposals_rejected_local,
        proposals_truncated_local,
        proposals_infeasible,
        remaining_evals,
        total_evaluations,
        total_iterations,
        budget_exhausted,
        has_best,
        best_feasible,
        best_step,
        cur_total_energy,
        cur_inter_energy,
        cur_intra_energy,
        cur_box_penalty,
        cur_max_box_violation,
        cur_grad_norm,
        best_total_energy,
        best_inter_energy,
        best_intra_energy,
        best_box_penalty,
        best_max_box_violation,
    );
    for (name, left, right) in [
        ("cur_pose", &a.cur_pose, &b.cur_pose),
        ("best_pose", &a.best_pose, &b.best_pose),
    ] {
        for (component, x, y) in [
            ("translation", &left.translation[..], &right.translation[..]),
            ("orientation", &left.orientation[..], &right.orientation[..]),
            ("torsions", &left.torsions[..], &right.torsions[..]),
        ] {
            assert_eq!(x.len(), y.len(), "{name}.{component} length");
            for (i, (u, v)) in x.iter().zip(y).enumerate() {
                if u.to_bits() != v.to_bits() {
                    return Some(format!(
                        "{name}.{component}[{i}]: {u:?} ({:#010x}) vs {v:?} ({:#010x})",
                        u.to_bits(),
                        v.to_bits()
                    ));
                }
            }
        }
    }
    None
}

// A fresh single launch per prefix avoids adding proposal boundaries. A
// mismatch only bounds the first *visible* difference: rejected solves can be
// invisible, and independent launches can diverge intermittently.
fn solve_prefixes(options: McChunkOptions) -> impl Iterator<Item = McChunkOptions> {
    (1..=options.max_init_attempts)
        .map(move |max_init_attempts| McChunkOptions {
            max_init_attempts,
            chunk_steps: 0,
            ..options
        })
        .chain(
            (1..=options.chunk_steps).map(move |chunk_steps| McChunkOptions {
                chunk_steps,
                ..options
            }),
        )
}

#[test]
fn solve_prefixes_finish_initialization_before_proposals() {
    let options = McChunkOptions {
        chunk_steps: 2,
        ..Default::default()
    };
    let prefixes: Vec<_> = solve_prefixes(options)
        .map(|o| (o.max_init_attempts, o.chunk_steps))
        .collect();
    assert_eq!(prefixes, [(1, 0), (2, 0), (3, 0), (4, 0), (4, 1), (4, 2)]);
}

#[test]
#[ignore = "live NVIDIA GPU diagnostic; run serialized with flock"]
fn live_cr07_first_resident_mc_divergence() {
    let prefix_replays = std::env::var_os("FD_CR07_PREFIX_REPLAYS").map(|v| {
        let n = v
            .to_str()
            .unwrap()
            .parse::<usize>()
            .expect("integer replay count");
        assert!((1..=32).contains(&n), "expected 1..=32 prefix replays");
        n
    });
    let session = CudaSession::new(0).unwrap();
    let profile = CudaScoringProfile::Vina;
    eprintln!("CR07 PTX {}", fd_cuda::grid_ptx_sha256());
    let mut failures = 0;
    // Mirror the two CR07 workloads. Compare only within a kernel and schedule.
    for names in [
        &["3ptb"][..],
        &["1stp"][..],
        &["3ptb", "1stp", "10gs", "1hsg"][..],
    ] {
        let concurrent = names.len() > 1;
        let (chains, steps, iterations, evaluations) = if concurrent {
            (8, 6, 20, 64)
        } else {
            (32, 8, 60, 180)
        };
        let fixtures: Vec<_> = names
            .iter()
            .map(|name| load_complex(&session, name, profile))
            .collect();
        let options = McChunkOptions {
            chunk_steps: steps,
            local_opt: LocalOptOptions {
                max_iterations: iterations,
                max_evaluations: evaluations,
                ..Default::default()
            },
            ..Default::default()
        };
        // With FD_CUDA_MC_WARPS_PER_BLOCK=4, Atomic and InLoop use the
        // same kernel, launch shape and unstaged workspace. Only the ordered
        // gradient flag changes. Each arm must reproduce its own snapshots.
        for mode in [PairFold::Atomic, PairFold::InLoop, PairFold::Staged] {
            for replay in [false, true] {
                failures += compare_resident_checkpoints(&fixtures, chains, options, mode, replay);
            }
            if let Some(n) = prefix_replays {
                for prefix in solve_prefixes(options) {
                    for trial in 1..=n {
                        eprintln!(
                            "fresh prefix init_cap={} proposals={} replay={trial}/{n}",
                            prefix.max_init_attempts, prefix.chunk_steps
                        );
                        failures +=
                            compare_resident_checkpoints(&fixtures, chains, prefix, mode, false);
                    }
                }
            }
        }
    }
    assert_eq!(
        failures, 0,
        "divergent CR07 fixture comparisons; see checkpoints above"
    );
}

#[derive(Clone, Copy)]
enum PairFold {
    Atomic,
    InLoop,
    Staged,
}

fn compare_resident_checkpoints(
    fixtures: &[cr_support::ComplexFixture],
    chains: usize,
    mut options: McChunkOptions,
    fold: PairFold,
    replay: bool,
) -> usize {
    let concurrent = fixtures.len() > 1;
    let mode = match fold {
        PairFold::Atomic => "ordinary",
        PairFold::InLoop => "in-loop ordered",
        PairFold::Staged => "staged ordered",
    };
    let comparison = if concurrent {
        "sequential vs concurrent"
    } else {
        "same seed"
    };
    let schedule = if replay {
        "one proposal"
    } else {
        "original chunk"
    };
    let label = format!("{mode} {comparison} {schedule}");
    let new_workspace = if matches!(fold, PairFold::Staged) {
        GpuMcWorkspace::new_rust_ordered
    } else {
        GpuMcWorkspace::new_rust
    };
    let make_workspaces = || {
        fixtures
            .iter()
            .enumerate()
            .map(|(i, fx)| {
                let seed = 42 + i as u64;
                let hash = if concurrent {
                    0xCAFE_0000 + i as u64
                } else {
                    0x9e37
                };
                let initial =
                    sample_initial_chain_poses(&fx.system, chains, fx.lig_desc.joints.len(), seed);
                let weights = CudaScoringProfile::Vina.default_weights();
                let mut ws = new_workspace(&fx.gpu_grid, &fx.lig_desc, weights, chains).unwrap();
                ws.init_chains(&initial, seed, hash, (!concurrent).then_some(32 * 900))
                    .unwrap();
                ws
            })
            .collect::<Vec<_>>()
    };
    let mut left = make_workspaces();
    let mut right = make_workspaces();
    let mut diverged = vec![false; fixtures.len()];
    let steps = options.chunk_steps;
    // A fresh replay changes launch boundaries. Its first differing
    // snapshot cannot establish the first difference inside the original launch.
    let checkpoints = if replay { 0..=steps } else { steps..=steps };
    for checkpoint in checkpoints {
        if replay {
            options.chunk_steps = checkpoint.min(1);
        }
        let launch = |ws: &mut GpuMcWorkspace, i: usize| {
            let grid = &fixtures[i].gpu_grid;
            match fold {
                PairFold::Atomic => ws.launch_chunk(grid, options),
                PairFold::InLoop => ws.launch_ordered_chunk(grid, options),
                PairFold::Staged => ws.launch_staged_ordered_chunk(grid, options),
            }
            .unwrap()
        };
        let baseline: Vec<_> = left
            .iter_mut()
            .enumerate()
            .map(|(i, ws)| {
                let pending = launch(ws, i);
                ws.finish_chunk(pending).unwrap()
            })
            .collect();
        // Launch every stream before collecting any concurrent snapshot.
        let pending: Vec<_> = right
            .iter_mut()
            .enumerate()
            .map(|(i, ws)| launch(ws, i))
            .collect();
        for (i, (ws, handle)) in right.iter_mut().zip(pending).enumerate() {
            let b = ws.finish_chunk(handle).unwrap();
            if diverged[i] {
                continue;
            }
            let a = &baseline[i];
            let name = fixtures[i].name;
            assert_eq!(a.chains.len(), chains);
            assert_eq!(b.chains.len(), chains);
            let mismatch =
                a.chains
                    .iter()
                    .zip(&b.chains)
                    .enumerate()
                    .find_map(|(chain, (x, y))| {
                        first_snapshot_difference(x, y).map(|field| (chain, field, x, y))
                    });
            let totals = |r: &McChunkResult| {
                (
                    r.total_evaluations,
                    r.total_iterations,
                    r.best_feasible_chain,
                )
            };
            if mismatch.is_some() || totals(a) != totals(&b) {
                diverged[i] = true;
                eprintln!(
                    "{label} {name} seed={} first differing checkpoint after {checkpoint} requested proposals: (evaluations, iterations, best chain) {:?} vs {:?}",
                    42 + i, totals(a), totals(&b)
                );
                if let Some((chain, field, x, y)) = mismatch {
                    eprintln!(
                        "chain {chain} first unequal field {field}\nleft: {x:?}\nright: {y:?}"
                    );
                }
            } else if checkpoint == steps {
                eprintln!("{label} {name}: matched through {steps} requested proposals");
            }
        }
    }
    diverged.into_iter().filter(|&different| different).count()
}

#[test]
#[ignore = "requires NVIDIA GPU / libcuda.so.1; run serialized with flock"]
fn live_resident_mc_retains_grid_allocations_when_pending_handle_is_forgotten() {
    let session = CudaSession::new(0).expect("open CUDA session");
    let fx = load_complex(&session, "3ptb", CudaScoringProfile::Vina);
    let weights = CudaScoringProfile::Vina.default_weights();
    let poses = sample_initial_chain_poses(&fx.system, 2, fx.lig_desc.joints.len(), 42);
    let mut ws = GpuMcWorkspace::new_rust(&fx.gpu_grid, &fx.lig_desc, weights, poses.len())
        .expect("workspace");
    ws.init_chains(&poses, 42, 123, None).expect("initialize");
    let options = McChunkOptions {
        chunk_steps: 2,
        ..McChunkOptions::default()
    };
    let pending = ws.launch_chunk(&fx.gpu_grid, options).expect("launch");
    std::mem::forget(pending);
    assert_eq!(
        ws.launch_chunk(&fx.gpu_grid, options).unwrap_err(),
        CudaError::InvalidInput("MC workspace already has a chunk in flight"),
    );
    drop(fx);
    ws.abort_in_flight()
        .expect("drain without the grid owner or pending handle");
    ws.init_chains(&poses, 42, 123, None)
        .expect("reuse workspace after draining");
}
