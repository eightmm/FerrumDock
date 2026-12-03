//! O5A runtime microbenchmark. Use the same file and release profile on both revisions.
//!
//! `cargo run --release --locked --offline -p fd-cuda --example fd_o5a_runtime_bench`
//!
//! Uses visible CUDA device 0. Run under the site's GPU lock on both revisions.
//! Session setup, Rust grid build, warmup, workspace destruction and result
//! checking are outside the timed intervals.

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
fn main() -> Result<(), fd_cuda::CudaError> {
    use fd_cuda::{
        CudaLocalOptimizerVariant, CudaScoringProfile, CudaSession, FdGridHeaderF32,
        GpuLocalOptWorkspace, GridKernelMapping, LocalOptOptions, LocalOptPoseF32,
        LocalOptTermination, LocalOptVariantParams,
    };
    use std::time::Instant;

    const WARMUPS: usize = 3;
    const SAMPLES: usize = 21;
    const BATCH: u16 = 32;
    const ORDINAL: i32 = 0;

    // Match the single-site Vina build in the local_opt profile-mixing test.
    let profile = CudaScoringProfile::Vina;
    let weights = profile.default_weights();
    let receptor = [profile.xs_site(0, [0.0; 3]).unwrap()];
    let header = FdGridHeaderF32 {
        origin_x: -4.0,
        origin_y: -4.0,
        origin_z: -4.0,
        spacing: 0.5,
        nx: 17,
        ny: 17,
        nz: 17,
        num_types: 19,
        box_min_x: -4.0,
        box_min_y: -4.0,
        box_min_z: -4.0,
        box_max_x: 4.0,
        box_max_y: 4.0,
        box_max_z: 4.0,
        penalty_stiffness: 100.0,
    };
    let ligand = sample_ligand(profile);
    let starts: Vec<_> = (0..BATCH)
        .map(|i| LocalOptPoseF32 {
            translation: [
                (f32::from(i % 8) - 3.5) / 8.0,
                (f32::from(i / 8) - 1.5) / 4.0,
                0.25,
            ],
            orientation: [1.0, 0.0, 0.0, 0.0],
            torsions: vec![0.125, -0.25],
        })
        .collect();
    let options = LocalOptOptions {
        max_iterations: 3,
        max_evaluations: 64,
        max_line_search_steps: 40,
        gradient_tolerance: 1e-4,
        initial_step: 1.0,
        min_step: 1e-10,
        armijo_c1: 1e-4,
        backtrack_factor: 0.5,
        max_chart_rotation_rad: 3.1,
    };
    let variant = CudaLocalOptimizerVariant::Opt00Bfgs;
    let mapping = GridKernelMapping::ThreadPerPose;
    let params = LocalOptVariantParams::default();

    let session = CudaSession::new(ORDINAL)?;
    let (grid, grid_timing) =
        session.build_grid_on_device_rust(header, &receptor, weights, profile)?;
    let init = || GpuLocalOptWorkspace::new_rust(&grid, &ligand, weights, starts.len());
    for _ in 0..WARMUPS {
        drop(init()?);
    }
    let mut init_ms = [0.0; SAMPLES];
    for ms in &mut init_ms {
        let start = Instant::now();
        let workspace = init()?;
        *ms = start.elapsed().as_secs_f64() * 1000.0;
        drop(workspace);
    }

    let mut workspace = init()?;
    let mut solve = || {
        workspace.minimize_batch_with_variant_and_mapping(
            &grid, variant, mapping, &starts, options, params,
        )
    };
    for _ in 1..WARMUPS {
        solve()?;
    }
    let reference = solve()?;
    assert_eq!(reference.timing.ptx_source, "rust-bundled");
    assert_eq!(reference.results.len(), starts.len());
    for (i, result) in reference.results.iter().enumerate() {
        assert_ne!(
            result.termination,
            LocalOptTermination::NumericalFailure,
            "pose {i} failed numerically"
        );
        assert!(
            (1..=options.max_evaluations).contains(&result.evaluations)
                && result.iterations <= options.max_iterations,
            "pose {i} made invalid optimizer progress: {result:?}"
        );
    }
    assert!(reference.results.iter().any(|r| r.evaluations > 1));

    let mut batch_ms = [0.0; SAMPLES];
    let mut kernel_ms = [0.0; SAMPLES];
    for (i, (wall, event)) in batch_ms.iter_mut().zip(&mut kernel_ms).enumerate() {
        let start = Instant::now();
        let sample = solve()?;
        *wall = start.elapsed().as_secs_f64() * 1000.0;
        *event = sample.timing.kernel_ms;
        assert_eq!(
            sample.results, reference.results,
            "batch sample {i} changed"
        );
    }

    let (major, minor) = grid_timing.compute_capability;
    println!(
        "device_ordinal={ORDINAL} device={:?} driver_api_version={} cc={major}.{minor}",
        grid_timing.device_name, grid_timing.driver_version
    );
    println!(
        "workload=single-site-vina sample_ligand=5_atoms/2_torsions/1_intra_pair \
         grid=17x17x17x19 spacing_angstrom=0.5 precision=fp32 \
         batch={BATCH} starts=fixed warmups_per_phase={WARMUPS} samples_per_phase={SAMPLES} \
         ptx={} variant={variant:?} mapping={mapping:?}",
        reference.timing.ptx_source
    );
    println!("options={options:?} weights={weights:?}");
    println!("init_wall covers constructor through return, excluding workspace drop");
    println!("batch_wall covers the reused-workspace call through synchronized result return");
    println!("batch_kernel_event is CUDA elapsed time around the kernel launch");
    print_samples("init_wall", init_ms);
    print_samples("batch_wall", batch_ms);
    print_samples("batch_kernel_event", kernel_ms);

    let evals: Vec<_> = reference.results.iter().map(|r| r.evaluations).collect();
    let total_evals: u32 = evals.iter().sum();
    let energy_sum: f64 = reference
        .results
        .iter()
        .map(|r| f64::from(r.total_energy))
        .sum();
    let terminations: Vec<_> = reference.results.iter().map(|r| r.termination).collect();
    let result_sha256 = fd_chem::sha256_hex(format!("{:?}", reference.results).as_bytes());
    println!(
        "result_check=matched_all_samples result_sha256={result_sha256} energy_checksum={energy_sum:.12e} \
         evaluations_total={total_evals} evaluations_per_pose={evals:?} \
         terminations_per_pose={terminations:?}"
    );
    Ok(())
}

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
fn sample_ligand(profile: fd_cuda::CudaScoringProfile) -> fd_cuda::LocalOptLigandDesc {
    use fd_cuda::{FdIntraPairU32, FdLocalOptAtomF32, LocalOptLigandDesc, TorsionJointDesc};

    // Same five-atom, two-joint fixture as local_opt::tests::sample_ligand.
    let atoms = [
        ([0.0, 0.0, 0.0], 0),
        ([1.5, 0.0, 0.0], 3),
        ([2.0, 1.4, 0.0], fd_cuda::FD_NO_XS_TYPE),
        ([2.5, 2.2, 0.5], 8),
        ([3.9, 2.4, 1.1], 0),
    ]
    .into_iter()
    .map(|([ref_x, ref_y, ref_z], type_id)| FdLocalOptAtomF32 {
        ref_x,
        ref_y,
        ref_z,
        radius: profile.xs_radius(type_id).unwrap_or(0.0),
        type_id,
        flags: fd_cuda::CudaScoringProfile::xs_flags(type_id).unwrap_or(0),
        _pad0: 0,
        _pad1: 0,
    })
    .collect();
    LocalOptLigandDesc {
        atoms,
        pivot_ref: [0.75, 0.0, 0.0],
        joints: vec![
            TorsionJointDesc {
                parent_atom: 0,
                child_atom: 1,
                moving_atoms: vec![1, 2, 3, 4],
            },
            TorsionJointDesc {
                parent_atom: 1,
                child_atom: 3,
                moving_atoms: vec![3, 4],
            },
        ],
        intra_pairs: vec![FdIntraPairU32 {
            atom_a: 0,
            atom_b: 4,
        }],
    }
}

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
fn print_samples<const N: usize>(phase: &str, samples: [f64; N]) {
    let mut sorted = samples;
    sorted.sort_by(f64::total_cmp);
    let median = (sorted[(N - 1) / 2] + sorted[N / 2]) / 2.0;
    println!("{phase}_ms samples={samples:.6?} median={median:.6}");
}

#[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
fn main() {
    eprintln!("fd_o5a_runtime_bench requires 64-bit Linux with a CUDA driver");
    std::process::exit(1);
}
