//! WS05 fixed-start local optimization on the pinned prepared ligands.
//!
//! All paths use the same Vina grid, inputs and optimizer. The 1stp and 1hsg
//! ligands are deliberately placed in the 3ptb receptor frame to exercise
//! heterogeneity. The timing interval covers fixed-start local solves.

#![cfg(all(target_os = "linux", target_pointer_width = "64"))]

use std::f64::consts::PI;
use std::path::Path;
use std::sync::{mpsc, Mutex};
use std::time::Instant;

use fd_chem::{build_molecular_system_with_profile, load_prepared_molecule, PreparedMolecule};
use fd_core::Vec3;
use fd_cuda::cross_ligand::{
    solve_ragged_on_device, BatchReport, BucketSpec, LigandRequest, RaggedLocalOptWorkspace,
};
use fd_cuda::resource_mgr::read_process_rss_bytes;
use fd_cuda::{
    CudaLocalOptimizerVariant, CudaScoringProfile, CudaSession, FdAtomSiteF32, FdGridHeaderF32,
    FdIntraPairU32, FdLocalOptAtomF32, FdVinaWeightsF32, GpuLocalOptWorkspace, GpuReceptorGrid,
    LocalOptBatchResult, LocalOptLigandDesc, LocalOptOptions, LocalOptPoseF32, LocalOptPoseResult,
    LocalOptTermination, LocalOptVariantParams, TorsionJointDesc, FD_NO_XS_TYPE,
};
use fd_optim::mc_search::Pcg64;
use fd_scoring::{MolecularSystem, ScoringProfileId, SearchBox, VinaPairScorer, XS_TYPE_COUNT};

const ORDINAL: i32 = 0;
const PROFILE: CudaScoringProfile = CudaScoringProfile::Vina;
const WEIGHTS: FdVinaWeightsF32 = PROFILE.default_weights();
const RAGGED_SPEC: BucketSpec = BucketSpec {
    max_atoms: 64,
    max_torsions: 32,
    max_intra_pairs: 4096,
    max_total_poses: 1024,
    max_workspace_bytes: 64 << 20,
};
const WARM_SAMPLES: usize = 3;

// Keep nonmonotonic task IDs so report order cannot accidentally pass by sorting.
const TASKS: [(&str, u64, usize, u32); 3] = [
    ("3ptb", 903, 129, 16),
    ("1stp", 117, 193, 24),
    ("1hsg", 508, 257, 40),
];

struct FixtureBatch {
    header: FdGridHeaderF32,
    sites: Vec<FdAtomSiteF32>,
    requests: Vec<LigandRequest>,
}

fn xyz(p: Vec3) -> [f32; 3] {
    [p.x as f32, p.y as f32, p.z as f32]
}

// Adapt the CR-08 fixture packing to the one profile used here. Chemical
// typing, torsion topology and pair exclusions come from the shared loader.
fn ligand_desc(ligand: &PreparedMolecule, system: &MolecularSystem) -> LocalOptLigandDesc {
    let atoms = ligand
        .atoms
        .iter()
        .map(|atom| {
            let [ref_x, ref_y, ref_z] = xyz(atom.raw.position_angstrom);
            let (type_id, radius, flags) = match atom.xs_type {
                Some(xs) => {
                    let type_id = xs as u32;
                    (
                        type_id,
                        PROFILE.xs_radius(type_id).unwrap(),
                        CudaScoringProfile::xs_flags(type_id).unwrap(),
                    )
                }
                None => (FD_NO_XS_TYPE, 0.0, 0),
            };
            FdLocalOptAtomF32 {
                ref_x,
                ref_y,
                ref_z,
                radius,
                type_id,
                flags,
                ..Default::default()
            }
        })
        .collect();
    LocalOptLigandDesc {
        atoms,
        pivot_ref: xyz(system.kinematics.pivot_ref()),
        joints: system
            .kinematics
            .joints()
            .iter()
            .map(|joint| TorsionJointDesc {
                parent_atom: joint.parent_atom as u32,
                child_atom: joint.child_atom as u32,
                moving_atoms: joint.moving_atoms.iter().map(|&atom| atom as u32).collect(),
            })
            .collect(),
        intra_pairs: system
            .intra_pairs
            .iter()
            .map(|&(a, b)| FdIntraPairU32 {
                atom_a: system.ligand_sites[a].atom_index as u32,
                atom_b: system.ligand_sites[b].atom_index as u32,
            })
            .collect(),
    }
}

fn fixture_batch() -> FixtureBatch {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/pdb_complexes");
    let receptor = load_prepared_molecule(&root.join("3ptb/receptor.fdmol")).unwrap();
    // Center and extent from fixtures/pdb_complexes/3ptb/box.json.
    let search_box = SearchBox::new(
        Vec3::new(-1.8555, 14.366, 16.748),
        Vec3::new(20.0, 20.0, 20.0),
    )
    .unwrap();
    let [x, y, z] = xyz(search_box.min_corner());
    let header = FdGridHeaderF32 {
        origin_x: x,
        origin_y: y,
        origin_z: z,
        spacing: 0.5,
        nx: 41,
        ny: 41,
        nz: 41,
        num_types: XS_TYPE_COUNT as u32,
        box_min_x: x,
        box_min_y: y,
        box_min_z: z,
        box_max_x: x + 20.0,
        box_max_y: y + 20.0,
        box_max_z: z + 20.0,
        penalty_stiffness: search_box.penalty_stiffness as f32,
    };
    let sites = receptor
        .to_scoring_sites()
        .into_iter()
        .map(|(i, xs)| {
            PROFILE
                .xs_site(xs as u32, xyz(receptor.atoms[i].raw.position_angstrom))
                .unwrap()
        })
        .collect();

    let requests = TASKS
        .iter()
        .map(|&(id, task_id, pose_count, max_evaluations)| {
            let ligand = load_prepared_molecule(&root.join(id).join("ligand.fdmol")).unwrap();
            let system = build_molecular_system_with_profile(
                &receptor,
                &ligand,
                search_box,
                VinaPairScorer::for_profile(ScoringProfileId::Vina),
                ScoringProfileId::Vina,
            )
            .unwrap();
            let ligand = ligand_desc(&ligand, &system);
            ligand.validate().unwrap();

            let center_delta = xyz(search_box.center - system.kinematics.pivot_ref());
            let poses = (0..pose_count)
                .map(|pose_index| {
                    let mut rng = Pcg64::from_splitmix(task_id, pose_index as u64);
                    let translation =
                        center_delta.map(|delta| delta + rng.uniform_range(-1.5, 1.5) as f32);
                    let q = rng.uniform_rotation().unwrap();
                    LocalOptPoseF32 {
                        translation,
                        orientation: [q.w() as f32, q.x() as f32, q.y() as f32, q.z() as f32],
                        torsions: (0..ligand.joints.len())
                            .map(|_| rng.uniform_range(-PI, PI) as f32)
                            .collect(),
                    }
                })
                .collect();
            LigandRequest {
                task_id,
                profile: PROFILE,
                ligand,
                poses,
                options: LocalOptOptions {
                    max_evaluations,
                    ..Default::default()
                },
                variant: CudaLocalOptimizerVariant::Opt00Bfgs,
                params: LocalOptVariantParams::default(),
            }
        })
        .collect();
    FixtureBatch {
        header,
        sites,
        requests,
    }
}

fn workspace(grid: &GpuReceptorGrid, request: &LigandRequest) -> GpuLocalOptWorkspace {
    GpuLocalOptWorkspace::new(grid, &request.ligand, WEIGHTS, request.poses.len()).unwrap()
}

fn solve(
    ws: &mut GpuLocalOptWorkspace,
    grid: &GpuReceptorGrid,
    request: &LigandRequest,
) -> LocalOptBatchResult {
    ws.minimize_batch_with_variant(
        grid,
        request.variant,
        &request.poses,
        request.options,
        request.params,
    )
    .unwrap_or_else(|err| panic!("task {} homogeneous solve failed: {err}", request.task_id))
}

fn record_memory(session: &CudaSession, point: &str) {
    let memory = session.context().memory_info().unwrap();
    let rss = read_process_rss_bytes().expect("process RSS available on Linux");
    println!(
        "{point}: free_vram_bytes={} total_vram_bytes={} host_rss_bytes={rss}",
        memory.free_bytes, memory.total_bytes
    );
}

fn pose_floats(p: &LocalOptPoseResult) -> impl Iterator<Item = f32> + '_ {
    [
        p.inter_energy,
        p.intra_energy,
        p.box_penalty,
        p.total_energy,
        p.gradient_norm,
        p.max_box_violation,
    ]
    .into_iter()
    .chain(p.pose.translation)
    .chain(p.pose.orientation)
    .chain(p.pose.torsions.iter().copied())
}

fn assert_same_poses(
    lane: &str,
    request: &LigandRequest,
    actual: &[LocalOptPoseResult],
    expected: &[LocalOptPoseResult],
) {
    assert_eq!(
        actual.len(),
        request.poses.len(),
        "{lane} task {}",
        request.task_id
    );
    assert_eq!(actual.len(), expected.len());
    for (i, (got, want)) in actual.iter().zip(expected).enumerate() {
        let task = request.task_id;
        // Derived equality covers all fields. Also compare float bits so
        // differences in signed zeros cannot be hidden by f32 equality.
        assert_eq!(got, want, "{lane} task {task} pose {i}");
        assert!(
            pose_floats(got)
                .map(f32::to_bits)
                .eq(pose_floats(want).map(f32::to_bits)),
            "{lane} task {task} pose {i} float bits differ"
        );
    }
}

#[derive(Clone, Copy)]
struct Sample {
    wall_ms: f64,
    kernel_sum_ms: f64,
}

fn elapsed_ms(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1000.0
}

fn summarize(label: &str, samples: &[Sample]) {
    let summary = |metric: &str, mut values: Vec<f64>, allow_zero: bool| {
        assert!(values
            .iter()
            .all(|v| v.is_finite() && (*v > 0.0 || allow_zero && *v == 0.0)));
        values.sort_by(f64::total_cmp);
        println!(
            "{label} {metric}: median={:.3} min={:.3} max={:.3} spread={:.3} ms (n={})",
            values[values.len() / 2],
            values[0],
            values[values.len() - 1],
            values[values.len() - 1] - values[0],
            values.len(),
        );
    };
    summary("wall", samples.iter().map(|s| s.wall_ms).collect(), false);
    summary(
        "kernel event duration sum (one event span per launch)",
        samples.iter().map(|s| s.kernel_sum_ms).collect(),
        false,
    );
}

fn verify_sample(
    requests: &[LigandRequest],
    sequential: &[LocalOptBatchResult],
    concurrent: &[LocalOptBatchResult],
    ragged: &BatchReport,
) {
    assert_eq!(ragged.timing.launches, 1);
    assert_eq!(ragged.outcomes.len(), requests.len());
    assert_eq!(sequential.len(), requests.len());
    assert_eq!(concurrent.len(), requests.len());
    for (((request, seq), conc), outcome) in requests
        .iter()
        .zip(sequential)
        .zip(concurrent)
        .zip(&ragged.outcomes)
    {
        let task = request.task_id;
        assert_eq!(outcome.task_id, task, "report task order");
        assert_eq!(outcome.num_atoms, request.ligand.atoms.len(), "task {task}");
        let result = outcome
            .result
            .as_ref()
            .unwrap_or_else(|err| panic!("task {task} ragged solve failed: {err}"));
        assert_same_poses("concurrent", request, &conc.results, &seq.results);
        assert_same_poses("ragged", request, &result.poses, &seq.results);

        let cap = request.options.max_evaluations;
        let mut evals = 0;
        let mut hits = 0;
        let mut line_search_failures = 0;
        let mut best = 0;
        for (i, pose) in seq.results.iter().enumerate() {
            assert!(
                pose.evaluations > 0 && pose.evaluations <= cap,
                "task {task} pose {i} used {} evaluations (cap {cap})",
                pose.evaluations
            );
            assert_ne!(
                pose.termination,
                LocalOptTermination::NumericalFailure,
                "task {task} pose {i}"
            );
            assert_eq!(pose.pose.torsions.len(), request.ligand.joints.len());
            if pose.termination == LocalOptTermination::MaximumEvaluations {
                assert_eq!(pose.evaluations, cap, "task {task} pose {i}");
            }
            assert!(
                pose_floats(pose).all(f32::is_finite),
                "task {task} pose {i}"
            );
            evals += u64::from(pose.evaluations);
            hits += usize::from(pose.evaluations == cap);
            line_search_failures +=
                usize::from(pose.termination == LocalOptTermination::LineSearchFailed);
            if pose.total_energy < seq.results[best].total_energy {
                best = i;
            }
        }
        assert!(
            hits > 0,
            "task {task} never exercised its evaluation cap {cap}"
        );
        assert_eq!(result.total_evaluations, evals, "task {task}");
        assert_eq!(result.best_index, best, "task {task}");
        println!(
            "task {task}: poses={} evaluations={evals} cap={cap} cap_hits={hits} line_search_failures={line_search_failures}",
            seq.results.len()
        );
    }
}

fn homogeneous_sample(wall_ms: f64, results: &[LocalOptBatchResult]) -> Sample {
    Sample {
        wall_ms,
        kernel_sum_ms: results.iter().map(|r| r.timing.kernel_ms).sum(),
    }
}

#[test]
fn prepared_ws05_batch_has_distinct_task_shapes_and_starts() {
    let fixture = fixture_batch();
    let repeated = fixture_batch();
    assert!(!fixture.sites.is_empty());
    for (i, request) in fixture.requests.iter().enumerate() {
        assert_eq!(request.poses, repeated.requests[i].poses);
        assert_eq!(request.poses.len(), TASKS[i].2);
        assert_eq!(request.options.max_evaluations, TASKS[i].3);
        assert!(request.poses.windows(2).all(|pair| pair[0] != pair[1]));
        for a in &fixture.requests[..i] {
            assert_ne!(request.ligand.atoms.len(), a.ligand.atoms.len());
            assert_ne!(request.ligand.joints.len(), a.ligand.joints.len());
            assert_ne!(request.ligand.intra_pairs.len(), a.ligand.intra_pairs.len());
            assert_ne!(request.poses[0].orientation, a.poses[0].orientation);
        }
    }
}

#[test]
#[ignore = "requires a real CUDA driver and an assigned GPU at visible ordinal 0"]
fn live_ws05_ragged_blackwell() {
    let fixture = fixture_batch();
    let requests = &fixture.requests;
    let setup = Instant::now();
    let session = CudaSession::new(ORDINAL).expect("assigned CUDA device is required for WS05");
    record_memory(&session, "session initialized");
    let info = session.device_info();
    println!(
        "device ordinal={} name={} cc={}.{} driver_api={} multiprocessors={}",
        info.ordinal,
        info.name,
        info.compute_major,
        info.compute_minor,
        info.driver_version,
        info.multiprocessor_count,
    );
    for ((id, ..), r) in TASKS.iter().zip(requests) {
        println!(
            "{id}: task={} atoms={} torsions={} intra_pairs={} poses={} max_evaluations={}",
            r.task_id,
            r.ligand.atoms.len(),
            r.ligand.joints.len(),
            r.ligand.intra_pairs.len(),
            r.poses.len(),
            r.options.max_evaluations,
        );
    }
    let (grid, build) = session
        .build_grid_on_device(fixture.header, &fixture.sites, WEIGHTS, PROFILE)
        .unwrap();
    assert_eq!(build.ptx_source, "rust-bundled");
    assert_eq!(grid.ptx_source(), "rust-bundled");
    let values = grid.read_values().unwrap();
    let mut workspaces: Vec<_> = requests.iter().map(|r| workspace(&grid, r)).collect();
    let one_shot =
        solve_ragged_on_device(&session, &grid, WEIGHTS, requests, &RAGGED_SPEC).unwrap();
    println!(
        "one-shot ragged sample: wall_ms={:.3} pack_ms={:.3} setup_ms={:.3} kernel_ms={:.3}",
        one_shot.timing.wall_ms,
        one_shot.timing.pack_ms,
        one_shot.timing.setup_ms,
        one_shot.timing.kernel_ms,
    );
    let mut ragged_workspace =
        RaggedLocalOptWorkspace::new(&session, &grid, WEIGHTS, requests, &RAGGED_SPEC).unwrap();
    let start_gate = Mutex::new(());

    std::thread::scope(|scope| {
        // The public homogeneous solve synchronizes. Each concurrent worker
        // owns its session and workspace stream and uploads the same FP32 grid.
        let (ready_tx, ready_rx) = mpsc::channel();
        let workers: Vec<_> = requests
            .iter()
            .map(|request| {
                let (start_tx, start_rx) = mpsc::channel();
                let (done_tx, done_rx) = mpsc::channel();
                let ready_tx = ready_tx.clone();
                let values = &values;
                let start_gate = &start_gate;
                let header = fixture.header;
                scope.spawn(move || {
                    let session = CudaSession::new(ORDINAL).unwrap();
                    let replica = session
                        .upload_grid_with_profile(header, values, PROFILE)
                        .unwrap();
                    assert!(replica
                        .read_values()
                        .unwrap()
                        .iter()
                        .map(|v| v.to_bits())
                        .eq(values.iter().map(|v| v.to_bits())));
                    let mut ws = workspace(&replica, request);
                    ready_tx.send(()).unwrap();
                    drop(ready_tx);
                    while start_rx.recv().is_ok() {
                        // The coordinator opens the gate after all start
                        // signals have been sent. RAII releases it on unwind.
                        drop(start_gate.lock().unwrap());
                        if done_tx.send(solve(&mut ws, &replica, request)).is_err() {
                            break;
                        }
                    }
                });
                (start_tx, done_rx)
            })
            .collect();
        drop(ready_tx);
        assert_eq!(
            ready_rx.iter().count(),
            workers.len(),
            "concurrent CUDA setup failed"
        );
        println!(
            "common grid and homogeneous workspace setup: {:.3} ms (excluded from solve wall)",
            elapsed_ms(setup)
        );
        println!("concurrent homogeneous uses three thread-owned sessions retaining the same device primary context, with one workspace stream and byte-identical grid replica per ligand. Overlap is unverified.");
        record_memory(&session, "all workspaces warm");
        println!("warm solve wall includes launch through host results. Homogeneous uploads explicit starts each call. Ragged retains its uploaded starts.");

        let mut sequential = || {
            let start = Instant::now();
            let results: Vec<_> = workspaces
                .iter_mut()
                .zip(requests)
                .map(|(ws, r)| solve(ws, &grid, r))
                .collect();
            let sample = homogeneous_sample(elapsed_ms(start), &results);
            (sample, results)
        };
        let concurrent = || {
            let gate = start_gate.lock().unwrap();
            let start = Instant::now();
            for (start_tx, _) in &workers {
                start_tx
                    .send(())
                    .expect("concurrent CUDA worker disconnected");
            }
            drop(gate);
            let results: Vec<_> = workers
                .iter()
                .map(|(_, done_rx)| {
                    done_rx
                        .recv()
                        .expect("concurrent CUDA worker failed before reporting completion")
                })
                .collect();
            let sample = homogeneous_sample(elapsed_ms(start), &results);
            (sample, results)
        };
        let mut ragged = || {
            let start = Instant::now();
            let report = ragged_workspace.solve();
            let sample = Sample {
                wall_ms: elapsed_ms(start),
                kernel_sum_ms: report.timing.kernel_ms,
            };
            (sample, report)
        };

        // Rotate lane order after warming each reusable workspace.
        let mut sequential_samples = Vec::new();
        let mut concurrent_samples = Vec::new();
        let mut ragged_samples = Vec::new();
        for round in 0..=WARM_SAMPLES {
            let ((s, seq), (c, conc), (r, report)) = match round % 3 {
                0 => {
                    let seq = sequential();
                    let conc = concurrent();
                    (seq, conc, ragged())
                }
                1 => {
                    let conc = concurrent();
                    let rag = ragged();
                    (sequential(), conc, rag)
                }
                _ => {
                    let rag = ragged();
                    let seq = sequential();
                    (seq, concurrent(), rag)
                }
            };
            println!(
                "round {round} (0 is warm-up): homogeneous launches={}/{} ragged launches={} wall_ms={:.3}/{:.3}/{:.3}",
                seq.len(),
                conc.len(),
                report.timing.launches,
                s.wall_ms,
                c.wall_ms,
                r.wall_ms,
            );
            verify_sample(requests, &seq, &conc, &report);
            if round == 0 {
                verify_sample(requests, &seq, &conc, &one_shot);
            } else {
                sequential_samples.push(s);
                concurrent_samples.push(c);
                ragged_samples.push(r);
            }
        }
        summarize(
            "sequential homogeneous (cached workspaces)",
            &sequential_samples,
        );
        summarize(
            "concurrent homogeneous (cached workspaces)",
            &concurrent_samples,
        );
        summarize("ragged (cached workspace)", &ragged_samples);
    });
}

/// Compare complete per-chain state, including RNG, before and after pausing
/// one task at a chunk boundary while the other advances on the same grid.
#[test]
#[ignore = "requires live NVIDIA GPU ordinal 0"]
fn live_ragged_resident_mixed_optimizers_and_paused_tasks_match_solo() {
    use fd_cuda::cross_ligand::resident::{RaggedMcWorkspace, ResidentRequest};
    use fd_cuda::{ChainInitSpec, GpuMcWorkspace, McChunkOptions};

    let fixture = fixture_batch();
    let session = CudaSession::new(ORDINAL).unwrap();
    let (grid, _) = session
        .build_grid_on_device(fixture.header, &fixture.sites, WEIGHTS, PROFILE)
        .unwrap();
    let mut solo = Vec::new();
    let mut requests = Vec::new();
    for (t, mut r) in fixture.requests.into_iter().take(2).enumerate() {
        r.poses.truncate(3 + t);
        let options = McChunkOptions {
            optimizer: if t == 0 {
                CudaLocalOptimizerVariant::Opt00Bfgs
            } else {
                CudaLocalOptimizerVariant::Opt01Lbfgs
            },
            local_opt: r.options,
            max_init_attempts: 1,
            ..Default::default()
        };
        let chains: Vec<_> = (0..r.poses.len())
            .map(|i| ChainInitSpec {
                seed: 93,
                ligand_identity_hash: r.task_id,
                logical_chain_id: i,
                eval_budget: Some((r.options.max_evaluations + 2) * (i as u32 + 1)),
            })
            .collect();
        let mut ws = GpuMcWorkspace::new_rust(&grid, &r.ligand, WEIGHTS, r.poses.len()).unwrap();
        ws.init_chains_with_specs(&r.poses, &chains).unwrap();
        solo.push((ws, options));
        requests.push(ResidentRequest {
            task_id: r.task_id,
            profile: PROFILE,
            ligand: r.ligand,
            starts: r.poses,
            chains,
            options,
        });
    }
    let mut mixed = RaggedMcWorkspace::new(&session, &grid, requests, &RAGGED_SPEC).unwrap();
    let mut expected = vec![Vec::new(); 2];
    for steps in [
        [Some(0), Some(0)],
        [Some(1), Some(2)],
        [None, Some(1)],
        [Some(2), None],
    ] {
        for (i, ((ws, opts), step)) in solo.iter_mut().zip(steps).enumerate() {
            if let Some(chunk_steps) = step {
                expected[i] = ws
                    .run_chunk(
                        &grid,
                        McChunkOptions {
                            chunk_steps,
                            ..*opts
                        },
                    )
                    .unwrap()
                    .chains;
            }
        }
        assert_eq!(mixed.run_round(&steps).unwrap().tasks, expected);
    }
}
