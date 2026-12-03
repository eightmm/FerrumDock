use fd_chem::{build_molecular_system_with_profile, load_prepared_molecule};
use fd_core::Vec3;
use fd_cuda::{
    evaluate_poses_grid_gpu, probe_cuda_devices, CudaError, CudaScoringProfile, CudaSession,
    FdAtomSiteF32, FdGridHeaderF32, FdLigandAtomTemplateF32, FdVec3F32, FdVinaWeightsF32,
    GridKernelMapping,
};
use fd_scoring::{
    MolecularSystem, ReceptorGrid, ScoringProfileId, SearchBox, VinaPairScorer, XsSiteTemplate,
    XS_TYPE_COUNT,
};
use std::path::{Path, PathBuf};

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .to_path_buf()
}

#[test]
#[ignore = "requires live NVIDIA GPU and libcuda.so.1"]
fn live_cuda_3ptb_grid_build_matches_cpu_vina_and_vinardo() {
    let devices = probe_cuda_devices().expect("probe CUDA devices");
    let dev = &devices[0];
    println!(
        "GPU[0]: {} (CC {}.{}, driver={})",
        dev.name, dev.compute_major, dev.compute_minor, dev.driver_version
    );

    let root = repo_root();
    let receptor = load_prepared_molecule(&root.join("fixtures/pdb_complexes/3ptb/receptor.fdmol"))
        .expect("load 3ptb receptor");
    let ligand = load_prepared_molecule(&root.join("fixtures/pdb_complexes/3ptb/ligand.fdmol"))
        .expect("load 3ptb ligand");

    // 3PTB box from fixtures/pdb_complexes/3ptb/box.json with spacing 0.5 A -> 41x41x41 nodes.
    let center = Vec3::new(-1.8555, 14.366, 16.748);
    let size = Vec3::new(20.0, 20.0, 20.0);
    let spacing = 0.5_f64;
    let search_box = SearchBox {
        center,
        size,
        penalty_stiffness: 1000.0,
    };

    let session = CudaSession::new(0).expect("create CudaSession");

    for (cuda_profile, cpu_profile) in [
        (CudaScoringProfile::Vina, ScoringProfileId::Vina),
        (CudaScoringProfile::Vinardo, ScoringProfileId::Vinardo),
    ] {
        let weights = cuda_profile.default_weights();
        let system = build_molecular_system_with_profile(
            &receptor,
            &ligand,
            search_box,
            VinaPairScorer::for_profile(cpu_profile),
            cpu_profile,
        )
        .expect("build 3ptb molecular system");

        // Unrounded CPU ReceptorGrid (native FP64 coordinates & box origin).
        let cpu_raw_grid = ReceptorGrid::build_with_profile(
            &system,
            "3ptb-receptor",
            "fdmol-v1",
            spacing,
            cpu_profile,
        )
        .expect("build CPU ReceptorGrid (raw)");
        let [nx, ny, nz] = cpu_raw_grid.node_counts();
        assert_eq!((nx, ny, nz), (41, 41, 41));

        let min_corner = search_box.min_corner();
        let max_corner = search_box.max_corner();
        let header = FdGridHeaderF32 {
            origin_x: min_corner.x as f32,
            origin_y: min_corner.y as f32,
            origin_z: min_corner.z as f32,
            spacing: spacing as f32,
            nx: nx as u32,
            ny: ny as u32,
            nz: nz as u32,
            num_types: XS_TYPE_COUNT as u32,
            box_min_x: min_corner.x as f32,
            box_min_y: min_corner.y as f32,
            box_min_z: min_corner.z as f32,
            box_max_x: max_corner.x as f32,
            box_max_y: max_corner.y as f32,
            box_max_z: max_corner.z as f32,
            penalty_stiffness: search_box.penalty_stiffness as f32,
        };

        let gpu_sites: Vec<FdAtomSiteF32> = system
            .receptor_sites
            .iter()
            .map(|(pos, site)| {
                cuda_profile
                    .xs_site(
                        u32::from(site.xs_type_id),
                        [pos.x as f32, pos.y as f32, pos.z as f32],
                    )
                    .expect("valid XS type")
            })
            .collect();

        // FP32-input CPU ReceptorGrid matching exact FP32 device inputs (eliminates 8 A
        // cutoff quantization jumps when checking device FP64 arithmetic accuracy).
        let origin_f32 = Vec3::new(
            f64::from(header.origin_x),
            f64::from(header.origin_y),
            f64::from(header.origin_z),
        );
        let quantized_box = SearchBox {
            center: origin_f32 + size * 0.5,
            size,
            penalty_stiffness: f64::from(header.penalty_stiffness),
        };
        let quantized_sites: Vec<(Vec3, XsSiteTemplate)> = system
            .receptor_sites
            .iter()
            .zip(&gpu_sites)
            .map(|((_, tmpl), s)| {
                (
                    Vec3::new(f64::from(s.x), f64::from(s.y), f64::from(s.z)),
                    *tmpl,
                )
            })
            .collect();
        let quantized_system = MolecularSystem {
            receptor_sites: quantized_sites,
            search_box: quantized_box,
            ..system.clone()
        };
        let cpu_q_grid = ReceptorGrid::build_with_profile(
            &quantized_system,
            "3ptb-receptor-f32",
            "fdmol-v1",
            f64::from(header.spacing),
            cpu_profile,
        )
        .expect("build CPU ReceptorGrid (quantized)");

        let (gpu_grid, timing) = session
            .build_grid_on_device(header, &gpu_sites, weights, cuda_profile)
            .expect("build CUDA grid");
        assert_eq!(timing.ptx_source, "rust-bundled");
        assert_eq!(gpu_grid.ptx_source(), "rust-bundled");
        assert_eq!(gpu_grid.profile(), cuda_profile);
        let dummy_atom = FdLigandAtomTemplateF32 {
            type_id: 0,
            radius: cuda_profile.xs_radius(0).unwrap(),
            flags: CudaScoringProfile::xs_flags(0).unwrap(),
            _pad: 0,
        };
        let dummy_coord = FdVec3F32 {
            x: header.box_min_x + 1.0,
            y: header.box_min_y + 1.0,
            z: header.box_min_z + 1.0,
            _pad: 0.0,
        };
        let eval = evaluate_poses_grid_gpu(
            &gpu_grid,
            &[dummy_atom],
            &[],
            weights,
            &[dummy_coord],
            1,
            GridKernelMapping::ThreadPerPose,
        );
        match cuda_profile {
            CudaScoringProfile::Vina => {
                let output = eval.expect("canonical evaluator accepts the bundled Vina grid");
                assert_eq!(output.timing.ptx_source, "rust-bundled");
                assert_eq!(output.outputs[0].status, 0);
                let point = Vec3::new(
                    f64::from(dummy_coord.x),
                    f64::from(dummy_coord.y),
                    f64::from(dummy_coord.z),
                );
                let (expected, _) = cpu_q_grid.evaluate_point(0, point).unwrap();
                assert!(
                    (f64::from(output.outputs[0].total_energy) - expected).abs()
                        < 1e-4 * expected.abs().max(1.0)
                );
            }
            CudaScoringProfile::Vinardo => {
                assert!(matches!(
                    eval,
                    Err(CudaError::InvalidInput(
                        "pose grid evaluation supports only Vina intramolecular terms"
                    ))
                ));
            }
        }
        let gpu_vals = gpu_grid.read_values().expect("read CUDA grid");
        assert_eq!(gpu_vals.len(), XS_TYPE_COUNT * nx * ny * nz);
        assert!(gpu_vals.iter().all(|v| v.is_finite()));
        let node_count = nx * ny * nz;

        let mut max_err_vs_cpu_q = 0.0_f64;
        let mut max_excess_half_ulp = 0.0_f64;
        let mut max_err_vs_cpu_raw = 0.0_f64;

        for t in 0..XS_TYPE_COUNT {
            for k in 0..nz {
                for j in 0..ny {
                    for i in 0..nx {
                        let idx = (t * node_count) + (k * ny + j) * nx + i;
                        let value = f64::from(gpu_vals[idx]);
                        let q_pt = origin_f32
                            + Vec3::new(i as f64, j as f64, k as f64) * f64::from(header.spacing);
                        let cpu_q_val = cpu_q_grid.evaluate_point(t as u8, q_pt).expect("q eval").0;
                        let err_q = (value - cpu_q_val).abs();
                        let half_ulp = 0.5 * f64::from(f32::EPSILON) * cpu_q_val.abs();
                        max_err_vs_cpu_q = max_err_vs_cpu_q.max(err_q);
                        max_excess_half_ulp = max_excess_half_ulp.max(err_q - half_ulp);

                        let raw_pt = min_corner + Vec3::new(i as f64, j as f64, k as f64) * spacing;
                        let cpu_raw_val = cpu_raw_grid
                            .evaluate_point(t as u8, raw_pt)
                            .expect("raw eval")
                            .0;
                        max_err_vs_cpu_raw = max_err_vs_cpu_raw.max((value - cpu_raw_val).abs());
                    }
                }
            }
        }

        assert!(
            max_excess_half_ulp <= 1e-4,
            "3ptb/{cuda_profile:?}: CPU(quantized) vs CUDA excess above half-ulp: {max_excess_half_ulp}"
        );
        println!(
            "3ptb/{cuda_profile:?}: {} values, max error vs CPU quantized inputs \
             {max_err_vs_cpu_q:.3e} (excess over rounding {max_excess_half_ulp:.3e}), \
             max error vs CPU unrounded inputs {max_err_vs_cpu_raw:.3e}, CUDA {:.3} ms",
            gpu_vals.len(),
            timing.kernel_ms,
        );
    }
}

#[test]
#[ignore = "requires live NVIDIA GPU and libcuda.so.1"]
fn live_cuda_checked_grid_rejects_overflow_and_recovers() {
    let session = CudaSession::new(0).expect("create CudaSession");
    let header = FdGridHeaderF32 {
        spacing: 1.0,
        nx: 2,
        ny: 2,
        nz: 2,
        num_types: XS_TYPE_COUNT as u32,
        box_max_x: 1.0,
        box_max_y: 1.0,
        box_max_z: 1.0,
        ..FdGridHeaderF32::default()
    };
    for (cuda, cpu) in [
        (CudaScoringProfile::Vina, ScoringProfileId::Vina),
        (CudaScoringProfile::Vinardo, ScoringProfileId::Vinardo),
    ] {
        let weights = cuda.default_weights();
        let site = cuda.xs_site(0, [0.0; 3]).unwrap();
        let overflow = FdVinaWeightsF32 {
            repulsion: f32::MAX,
            ..weights
        };
        assert!(matches!(
            session.build_grid_on_device(header, &[site], overflow, cuda),
            Err(CudaError::InvalidInput("nonfinite device grid value"))
        ));

        let positions = [
            [0.0; 3],
            [-7.75, 0.0, 0.0],
            [9.0, 0.0, 0.0],
            [9.01, 0.0, 0.0],
        ];
        // The last atom is outside the lattice cutoff and can be culled. The second
        // contributes to only one side of the lattice, and the third is at the cutoff.
        let sites = positions.map(|pos| cuda.xs_site(0, pos).unwrap());
        let (grid, timing) = session
            .build_grid_on_device(header, &sites, weights, cuda)
            .expect("checked grid build after overflow");
        assert_eq!(timing.ptx_source, "rust-bundled");
        let values = grid.read_values().unwrap();
        assert_eq!(values.len(), XS_TYPE_COUNT * 8);
        let scorer = VinaPairScorer::for_profile(cpu);
        let receptor = XsSiteTemplate::from_type_id_with_profile(0, 0, cpu).unwrap();
        let receptors = positions
            .map(|[x, y, z]| receptor.site_at(Vec3::new(f64::from(x), f64::from(y), f64::from(z))));
        for (type_id, values) in values.chunks_exact(8).enumerate() {
            let probe = XsSiteTemplate::from_type_id_with_profile(0, type_id as u8, cpu).unwrap();
            for (node, &actual) in values.iter().enumerate() {
                let xyz = Vec3::new(
                    (node % 2) as f64,
                    ((node / 2) % 2) as f64,
                    (node / 4) as f64,
                );
                let probe = probe.site_at(xyz);
                let expected: f64 = receptors
                    .iter()
                    .map(|site| {
                        scorer
                            .evaluate_energy_at_distance((xyz - site.position).norm(), &probe, site)
                            .unwrap()
                    })
                    .sum();
                assert!(
                    (f64::from(actual) - expected).abs() < 1e-4,
                    "{cuda:?} type {type_id}, node {node}: CUDA {actual}, CPU {expected}",
                );
            }
        }
    }
}
