use fd_chem::{build_molecular_system_with_profile, load_prepared_molecule, PreparedMolecule};
use fd_core::{Pose, UnitQuaternion, Vec3};
use fd_cuda::{
    probe_cuda_devices, CudaLocalOptimizerVariant, CudaScoringProfile, CudaSession,
    FdGridHeaderF32, FdIntraPairU32, FdLocalOptAtomF32, GpuLocalOptWorkspace, LocalOptLigandDesc,
    LocalOptOptions, LocalOptPoseF32, LocalOptVariantParams, TorsionJointDesc, FD_NO_XS_TYPE,
};
use fd_optim::{minimize, BfgsOptions};
use fd_scoring::{
    FixedChartObjective, MolecularSystem, ReceptorGrid, ScoringProfileId, SearchBox,
    VinaPairScorer, XsSiteTemplate, XS_TYPE_COUNT,
};
use std::fs;
use std::path::{Path, PathBuf};

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .to_path_buf()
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

fn to_core_pose(p: &LocalOptPoseF32) -> Pose {
    Pose {
        translation: Vec3::new(
            f64::from(p.translation[0]),
            f64::from(p.translation[1]),
            f64::from(p.translation[2]),
        ),
        orientation: UnitQuaternion::new_normalized(
            f64::from(p.orientation[0]),
            f64::from(p.orientation[1]),
            f64::from(p.orientation[2]),
            f64::from(p.orientation[3]),
        )
        .expect("unit quaternion"),
        torsions: p.torsions.iter().map(|&v| f64::from(v)).collect(),
    }
}

fn heavy_atom_rmsd(
    ligand: &PreparedMolecule,
    system: &MolecularSystem,
    a: &LocalOptPoseF32,
    b: &LocalOptPoseF32,
) -> f64 {
    let n = ligand.atoms.len();
    let mut ca = vec![Vec3::ZERO; n];
    let mut cb = vec![Vec3::ZERO; n];
    system
        .kinematics
        .apply_pose(&to_core_pose(a), &mut ca)
        .expect("apply pose a");
    system
        .kinematics
        .apply_pose(&to_core_pose(b), &mut cb)
        .expect("apply pose b");
    let mut sq = 0.0_f64;
    let mut count = 0usize;
    for (idx, atom) in ligand.atoms.iter().enumerate() {
        if atom.xs_type.is_some() {
            let d = ca[idx] - cb[idx];
            sq += d.dot(d);
            count += 1;
        }
    }
    (sq / count as f64).sqrt()
}

#[test]
#[ignore = "requires live NVIDIA GPU and libcuda.so.1"]
fn live_blackwell_3way_3ptb_local_opt_parity() {
    let devices = probe_cuda_devices().expect("probe CUDA devices");
    let dev = &devices[0];
    println!(
        "GPU[0]: {} (CC {}.{}, driver={})",
        dev.name, dev.compute_major, dev.compute_minor, dev.driver_version
    );

    let root = repo_root();
    let rust_ptx = fs::read_to_string(root.join("kernels/rust-ptx/fd_cuda_kernels.ptx"))
        .expect("read Rust local_opt PTX");
    let receptor = load_prepared_molecule(&root.join("fixtures/pdb_complexes/3ptb/receptor.fdmol"))
        .expect("load 3ptb receptor");
    let ligand = load_prepared_molecule(&root.join("fixtures/pdb_complexes/3ptb/ligand.fdmol"))
        .expect("load 3ptb ligand");

    let center = Vec3::new(-1.8555, 14.366, 16.748);
    let size = Vec3::new(20.0, 20.0, 20.0);
    let spacing = 0.5_f64;
    let search_box = SearchBox {
        center,
        size,
        penalty_stiffness: 1000.0,
    };
    let system = build_molecular_system_with_profile(
        &receptor,
        &ligand,
        search_box,
        VinaPairScorer::for_profile(ScoringProfileId::Vina),
        ScoringProfileId::Vina,
    )
    .expect("build 3ptb system");

    let weights = CudaScoringProfile::Vina.default_weights();
    let min_corner = search_box.min_corner();
    let max_corner = search_box.max_corner();
    let header = FdGridHeaderF32 {
        origin_x: min_corner.x as f32,
        origin_y: min_corner.y as f32,
        origin_z: min_corner.z as f32,
        spacing: spacing as f32,
        nx: 41,
        ny: 41,
        nz: 41,
        num_types: XS_TYPE_COUNT as u32,
        box_min_x: min_corner.x as f32,
        box_min_y: min_corner.y as f32,
        box_min_z: min_corner.z as f32,
        box_max_x: max_corner.x as f32,
        box_max_y: max_corner.y as f32,
        box_max_z: max_corner.z as f32,
        penalty_stiffness: search_box.penalty_stiffness as f32,
    };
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

    // CPU ReceptorGrid matching exact FP32 device inputs.
    let origin_f32 = Vec3::new(
        f64::from(header.origin_x),
        f64::from(header.origin_y),
        f64::from(header.origin_z),
    );
    let q_box = SearchBox {
        center: origin_f32 + size * 0.5,
        size,
        penalty_stiffness: f64::from(header.penalty_stiffness),
    };
    let q_sites: Vec<(Vec3, XsSiteTemplate)> = system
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
    let q_system = MolecularSystem {
        receptor_sites: q_sites,
        search_box: q_box,
        ..system.clone()
    };
    let cpu_grid = ReceptorGrid::build_with_profile(
        &q_system,
        "3ptb-f32",
        "fdmol-v1",
        f64::from(header.spacing),
        ScoringProfileId::Vina,
    )
    .expect("build CPU ReceptorGrid");

    let session = CudaSession::new(0).expect("create CudaSession");
    let (gpu_grid, _) = session
        .build_grid_on_device(header, &gpu_sites, weights, CudaScoringProfile::Vina)
        .expect("build GPU grid");
    let lig_desc = build_ligand_desc(&ligand, &system);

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

    let mut ws_cpp =
        GpuLocalOptWorkspace::new(&gpu_grid, &lig_desc, weights, poses.len()).expect("ws cpp");
    let mut ws_rust =
        GpuLocalOptWorkspace::with_ptx(&gpu_grid, &rust_ptx, &lig_desc, weights, poses.len())
            .expect("ws rust");

    // 1. Short 3-iteration OPT-00 BFGS check: 3-way CPU fd-optim vs CUDA C++ vs CUDA Rust
    let short_opts = LocalOptOptions {
        max_iterations: 3,
        max_evaluations: 2000,
        gradient_tolerance: 1e-4,
        ..LocalOptOptions::default()
    };
    let _ = ws_cpp
        .minimize_batch(&gpu_grid, &poses, short_opts)
        .expect("cpp warmup");
    let _ = ws_rust
        .minimize_batch(&gpu_grid, &poses, short_opts)
        .expect("rust warmup");
    let cpp_3 = ws_cpp
        .minimize_batch(&gpu_grid, &poses, short_opts)
        .expect("cpp 3-step");
    let rust_3 = ws_rust
        .minimize_batch(&gpu_grid, &poses, short_opts)
        .expect("rust 3-step");

    let cpu_short_opts = BfgsOptions {
        max_iterations: short_opts.max_iterations as usize,
        max_evaluations: short_opts.max_evaluations as usize,
        gradient_tolerance: f64::from(short_opts.gradient_tolerance),
        initial_step: f64::from(short_opts.initial_step),
        min_step: f64::from(short_opts.min_step),
        armijo_c1: f64::from(short_opts.armijo_c1),
        backtrack_factor: f64::from(short_opts.backtrack_factor),
        max_line_search_steps: short_opts.max_line_search_steps as usize,
    };

    let mut max_e_cpu_3 = 0.0_f64;
    let mut max_e_cpp_3 = 0.0_f64;
    let mut max_rmsd_cpp_3 = 0.0_f64;
    let mut max_eval_diff_3 = 0u32;
    for (idx, ((p0, c), r)) in poses
        .iter()
        .zip(&cpp_3.results)
        .zip(&rust_3.results)
        .enumerate()
    {
        let obj = FixedChartObjective::grid(&q_system, &cpu_grid, to_core_pose(p0)).expect("obj");
        let cpu_res = minimize(&obj, &[0.0; 7], &cpu_short_opts).expect("cpu bfgs 3");
        let e_cpu = (f64::from(r.total_energy) - cpu_res.energy).abs();
        let e_cpp = f64::from((r.total_energy - c.total_energy).abs());
        let rmsd_cpp = heavy_atom_rmsd(&ligand, &system, &c.pose, &r.pose);
        let ediff = r.evaluations.abs_diff(c.evaluations);
        max_e_cpu_3 = max_e_cpu_3.max(e_cpu);
        max_e_cpp_3 = max_e_cpp_3.max(e_cpp);
        max_rmsd_cpp_3 = max_rmsd_cpp_3.max(rmsd_cpp);
        max_eval_diff_3 = max_eval_diff_3.max(ediff);
        assert!(
            e_cpu < 1e-3,
            "3ptb 3-step pose {idx}: rust E={} vs cpu E={}",
            r.total_energy,
            cpu_res.energy
        );
        assert!(
            e_cpp < 1e-4 && rmsd_cpp < 1e-4,
            "3ptb 3-step pose {idx}: rust E={} vs cpp E={}, rmsd={rmsd_cpp}",
            r.total_energy,
            c.total_energy
        );
    }
    println!(
        "PASS 3ptb OPT-00 3-step (32 poses): max|E_rust-E_cpu|={max_e_cpu_3:.3e}, \
         max|E_rust-E_cpp|={max_e_cpp_3:.3e}, max_rmsd_cpp={max_rmsd_cpp_3:.3e} A, \
         max_eval_diff={max_eval_diff_3}, cpp_ms={:.3}, rust_ms={:.3}",
        cpp_3.timing.kernel_ms, rust_3.timing.kernel_ms
    );

    // 2. Full 150-iteration parity across OPT-00..OPT-03 (including 3-way CPU check for OPT-00)
    let full_opts = LocalOptOptions {
        max_iterations: 150,
        max_evaluations: 2000,
        gradient_tolerance: 1e-4,
        ..LocalOptOptions::default()
    };
    let cpu_full_opts = BfgsOptions {
        max_iterations: full_opts.max_iterations as usize,
        max_evaluations: full_opts.max_evaluations as usize,
        gradient_tolerance: f64::from(full_opts.gradient_tolerance),
        ..cpu_short_opts
    };

    for variant in CudaLocalOptimizerVariant::ALL {
        let params = LocalOptVariantParams::default();
        let _ = ws_cpp
            .minimize_batch_with_variant(&gpu_grid, variant, &poses, full_opts, params)
            .expect("cpp warmup");
        let _ = ws_rust
            .minimize_batch_with_variant(&gpu_grid, variant, &poses, full_opts, params)
            .expect("rust warmup");

        let cpp = ws_cpp
            .minimize_batch_with_variant(&gpu_grid, variant, &poses, full_opts, params)
            .expect("cpp full");
        let rust = ws_rust
            .minimize_batch_with_variant(&gpu_grid, variant, &poses, full_opts, params)
            .expect("rust full");

        let mut max_e_cpp = 0.0_f64;
        let mut max_rmsd_cpp = 0.0_f64;
        let mut max_eval_diff = 0u32;
        let mut max_e_cpu = 0.0_f64;
        let mut mean_e_cpp = 0.0_f64;
        let mut mean_e_rust = 0.0_f64;

        for (idx, ((p0, c), r)) in poses
            .iter()
            .zip(&cpp.results)
            .zip(&rust.results)
            .enumerate()
        {
            mean_e_cpp += f64::from(c.total_energy);
            mean_e_rust += f64::from(r.total_energy);
            max_e_cpp = max_e_cpp.max(f64::from((r.total_energy - c.total_energy).abs()));
            max_rmsd_cpp = max_rmsd_cpp.max(heavy_atom_rmsd(&ligand, &system, &c.pose, &r.pose));
            max_eval_diff = max_eval_diff.max(r.evaluations.abs_diff(c.evaluations));

            if variant == CudaLocalOptimizerVariant::Opt00Bfgs {
                let obj =
                    FixedChartObjective::grid(&q_system, &cpu_grid, to_core_pose(p0)).expect("obj");
                let cpu_res = minimize(&obj, &[0.0; 7], &cpu_full_opts).expect("cpu bfgs");
                let e_cpu = (f64::from(r.total_energy) - cpu_res.energy).abs();
                max_e_cpu = max_e_cpu.max(e_cpu);
                assert!(
                    e_cpu < 0.25,
                    "3ptb OPT-00 pose {idx}: rust E={} vs cpu E={}",
                    r.total_energy,
                    cpu_res.energy
                );
            }
        }
        mean_e_cpp /= poses.len() as f64;
        mean_e_rust /= poses.len() as f64;

        assert!(
            (mean_e_rust - mean_e_cpp).abs() < 0.05 && max_e_cpp < 0.25,
            "{variant:?}: mean_rust={mean_e_rust}, mean_cpp={mean_e_cpp}, max_e_cpp={max_e_cpp}"
        );
        if variant == CudaLocalOptimizerVariant::Opt00Bfgs {
            println!(
                "PASS 3ptb {variant:?} 150-iter (32 poses): mean_cpp={mean_e_cpp:.4}, mean_rust={mean_e_rust:.4}, \
                 max|E_rust-E_cpp|={max_e_cpp:.3e}, max_rmsd_cpp={max_rmsd_cpp:.3e} A, \
                 max_eval_diff={max_eval_diff}, max|E_rust-E_cpu|={max_e_cpu:.3e}, \
                 cpp_ms={:.3}, rust_ms={:.3}",
                cpp.timing.kernel_ms, rust.timing.kernel_ms
            );
        } else {
            println!(
                "PASS 3ptb {variant:?} 150-iter (32 poses): mean_cpp={mean_e_cpp:.4}, mean_rust={mean_e_rust:.4}, \
                 max|E_rust-E_cpp|={max_e_cpp:.3e}, max_rmsd_cpp={max_rmsd_cpp:.3e} A, \
                 max_eval_diff={max_eval_diff}, cpp_ms={:.3}, rust_ms={:.3}",
                cpp.timing.kernel_ms, rust.timing.kernel_ms
            );
        }
    }
}
