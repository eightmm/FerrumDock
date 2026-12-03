use fd_chem::{build_molecular_system_with_profile, load_prepared_molecule, PreparedMolecule};
use fd_core::{UnitQuaternion, Vec3};
use fd_cuda::{
    probe_cuda_devices, ChainInitSpec, CudaError, CudaLocalOptimizerVariant, CudaScoringProfile,
    CudaSession, FdGridHeaderF32, FdIntraPairU32, FdLocalOptAtomF32, GpuLocalOptWorkspace,
    GpuMcWorkspace, GpuReceptorGrid, GridKernelMapping, LocalOptLigandDesc, LocalOptOptions,
    LocalOptPoseF32, LocalOptTermination, McChunkOptions, TorsionJointDesc, FD_NO_XS_TYPE,
};
use fd_optim::mc_search::Pcg64;
use fd_scoring::{MolecularSystem, ScoringProfileId, SearchBox, VinaPairScorer, XsSiteTemplate};
use std::f64::consts::PI;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .to_path_buf()
}

fn parse_box_json(json: &str) -> ([f64; 3], [f64; 3]) {
    let parse_triple = |key: &str| {
        let after = json
            .split_once(&format!("\"{key}\":"))
            .unwrap_or_else(|| panic!("missing {key}"))
            .1;
        let inner = after
            .split_once('[')
            .expect(key)
            .1
            .split_once(']')
            .expect(key)
            .0;
        let v: Vec<f64> = inner
            .split(',')
            .map(|s| s.trim().parse().expect("box float"))
            .collect();
        [v[0], v[1], v[2]]
    };
    (parse_triple("center"), parse_triple("size"))
}

fn build_ligand_desc(ligand: &PreparedMolecule, system: &MolecularSystem) -> LocalOptLigandDesc {
    let mut atoms = Vec::with_capacity(ligand.atoms.len());
    for (idx, atom) in ligand.atoms.iter().enumerate() {
        let pos = atom.raw.position_angstrom;
        let entry = match atom.xs_type {
            Some(xs) => {
                let type_id = xs as u8;
                let tmpl =
                    XsSiteTemplate::from_type_id_with_profile(idx, type_id, ScoringProfileId::Vina)
                        .expect("valid XS type");
                let flags = u32::from(tmpl.hydrophobic)
                    | (u32::from(tmpl.donor) << 1)
                    | (u32::from(tmpl.acceptor) << 2);
                FdLocalOptAtomF32 {
                    ref_x: pos.x as f32,
                    ref_y: pos.y as f32,
                    ref_z: pos.z as f32,
                    radius: tmpl.radius_angstrom as f32,
                    type_id: u32::from(type_id),
                    flags,
                    _pad0: 0,
                    _pad1: 0,
                }
            }
            None => FdLocalOptAtomF32 {
                ref_x: pos.x as f32,
                ref_y: pos.y as f32,
                ref_z: pos.z as f32,
                radius: 0.0,
                type_id: FD_NO_XS_TYPE,
                flags: 0,
                _pad0: 0,
                _pad1: 0,
            },
        };
        atoms.push(entry);
    }
    let p = system.kinematics.pivot_ref();
    let joints = system
        .kinematics
        .joints()
        .iter()
        .map(|j| TorsionJointDesc {
            parent_atom: j.parent_atom as u32,
            child_atom: j.child_atom as u32,
            moving_atoms: j.moving_atoms.iter().map(|&m| m as u32).collect(),
        })
        .collect();
    let intra_pairs = system
        .intra_pairs
        .iter()
        .map(|&(a, b)| FdIntraPairU32 {
            atom_a: system.ligand_sites[a].atom_index as u32,
            atom_b: system.ligand_sites[b].atom_index as u32,
        })
        .collect();
    let desc = LocalOptLigandDesc {
        atoms,
        pivot_ref: [p.x as f32, p.y as f32, p.z as f32],
        joints,
        intra_pairs,
    };
    desc.validate().expect("valid ligand desc");
    desc
}

struct ComplexFixture {
    name: &'static str,
    system: MolecularSystem,
    lig_desc: LocalOptLigandDesc,
    gpu_grid: GpuReceptorGrid,
}

fn load_complex(session: &CudaSession, name: &'static str) -> ComplexFixture {
    let dir = repo_root().join("fixtures/pdb_complexes").join(name);
    let receptor = load_prepared_molecule(&dir.join("receptor.fdmol")).expect("receptor");
    let ligand = load_prepared_molecule(&dir.join("ligand.fdmol")).expect("ligand");
    let (center, size) = parse_box_json(&fs::read_to_string(dir.join("box.json")).expect("box"));
    let search_box = SearchBox {
        center: Vec3::new(center[0], center[1], center[2]),
        size: Vec3::new(size[0], size[1], size[2]),
        penalty_stiffness: 1000.0,
    };
    let system = build_molecular_system_with_profile(
        &receptor,
        &ligand,
        search_box,
        VinaPairScorer::for_profile(ScoringProfileId::Vina),
        ScoringProfileId::Vina,
    )
    .expect("system");

    let spacing = 0.5_f64;
    let min_corner = search_box.min_corner();
    let max_corner = search_box.max_corner();
    let header = FdGridHeaderF32 {
        origin_x: min_corner.x as f32,
        origin_y: min_corner.y as f32,
        origin_z: min_corner.z as f32,
        spacing: spacing as f32,
        nx: ((size[0] / spacing).round() as u32) + 1,
        ny: ((size[1] / spacing).round() as u32) + 1,
        nz: ((size[2] / spacing).round() as u32) + 1,
        num_types: 19,
        box_min_x: min_corner.x as f32,
        box_min_y: min_corner.y as f32,
        box_min_z: min_corner.z as f32,
        box_max_x: max_corner.x as f32,
        box_max_y: max_corner.y as f32,
        box_max_z: max_corner.z as f32,
        penalty_stiffness: search_box.penalty_stiffness as f32,
    };
    let weights = CudaScoringProfile::Vina.default_weights();
    let gpu_sites: Vec<_> = system
        .receptor_sites
        .iter()
        .map(|(pos, site)| {
            CudaScoringProfile::Vina
                .xs_site(
                    u32::from(site.xs_type_id),
                    [pos.x as f32, pos.y as f32, pos.z as f32],
                )
                .unwrap()
        })
        .collect();
    let (gpu_grid, _) = session
        .build_grid_on_device(header, &gpu_sites, weights, CudaScoringProfile::Vina)
        .expect("build grid");
    let lig_desc = build_ligand_desc(&ligand, &system);
    ComplexFixture {
        name,
        system,
        lig_desc,
        gpu_grid,
    }
}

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
        let fx = load_complex(&session, complex_name);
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
            let other_fx = load_complex(&session, "3ptb");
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
            GpuLocalOptWorkspace::new_rust(&fx.gpu_grid, &fx.lig_desc, weights, bench_chains)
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
    let fx = load_complex(&session, "3ptb");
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

    let fixtures: Vec<_> = names.iter().map(|n| load_complex(&session, n)).collect();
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

#[test]
#[ignore = "requires NVIDIA GPU / libcuda.so.1; run serialized with flock"]
fn live_resident_mc_retains_grid_allocations_when_pending_handle_is_forgotten() {
    let session = CudaSession::new(0).expect("open CUDA session");
    let fx = load_complex(&session, "3ptb");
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
