use fd_chem::{build_molecular_system_with_profile, load_prepared_molecule, PreparedMolecule};
use fd_core::{Pose, UnitQuaternion, Vec3};
use fd_cuda::{
    probe_cuda_devices, CudaLocalOptimizerVariant, CudaScoringProfile, CudaSession,
    FdGridHeaderF32, FdIntraPairU32, FdLocalOptAtomF32, GpuLocalOptWorkspace, GpuReceptorGrid,
    GridKernelMapping, LocalOptLigandDesc, LocalOptOptions, LocalOptPoseF32, LocalOptVariantParams,
    TorsionJointDesc, FD_NO_XS_TYPE,
};
use fd_scoring::{MolecularSystem, ScoringProfileId, SearchBox, VinaPairScorer, XsSiteTemplate};
use std::fs;
use std::path::{Path, PathBuf};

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

struct ComplexFixture {
    name: &'static str,
    ligand: PreparedMolecule,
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
        ligand,
        system,
        lig_desc,
        gpu_grid,
    }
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
fn live_blackwell_coop_warp_vs_thread_parity_and_bench() {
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

    let rust_ptx = fs::read_to_string(repo_root().join("kernels/rust-ptx/fd_cuda_kernels.ptx"))
        .expect("read Rust local_opt PTX");
    let weights = CudaScoringProfile::Vina.default_weights();
    let session = CudaSession::new(0).expect("create session");

    let fixtures = [
        load_complex(&session, "3ptb"),
        load_complex(&session, "1hsg"),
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
        let mut ws_cpp =
            GpuLocalOptWorkspace::new(&fx.gpu_grid, &fx.lig_desc, weights, 256).expect("ws cpp");
        let mut ws_rust =
            GpuLocalOptWorkspace::with_ptx(&fx.gpu_grid, &rust_ptx, &fx.lig_desc, weights, 256)
                .expect("ws rust");

        let params = LocalOptVariantParams::default();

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
            let r_thread = ws_rust
                .minimize_batch_with_variant_and_mapping(
                    &fx.gpu_grid,
                    variant,
                    GridKernelMapping::ThreadPerPose,
                    &all_poses[..16],
                    short_opts,
                    params,
                )
                .expect("rust thread 3-step");
            let r_warp = ws_rust
                .minimize_batch_with_variant_and_mapping(
                    &fx.gpu_grid,
                    variant,
                    GridKernelMapping::WarpPerPose,
                    &all_poses[..16],
                    short_opts,
                    params,
                )
                .expect("rust warp 3-step");
            let mut max_e_diff = 0.0_f64;
            let mut max_rmsd = 0.0_f64;
            let mut max_eval_diff = 0u32;
            for (t, w) in r_thread.results.iter().zip(&r_warp.results) {
                max_e_diff = max_e_diff.max(f64::from((t.total_energy - w.total_energy).abs()));
                max_rmsd = max_rmsd.max(heavy_atom_rmsd(&fx.ligand, &fx.system, &t.pose, &w.pose));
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
                // Warmup all 3 paths
                let _ = ws_cpp
                    .minimize_batch_with_variant(&fx.gpu_grid, variant, poses, full_opts, params)
                    .expect("cpp warmup");
                let _ = ws_rust
                    .minimize_batch_with_variant_and_mapping(
                        &fx.gpu_grid,
                        variant,
                        GridKernelMapping::ThreadPerPose,
                        poses,
                        full_opts,
                        params,
                    )
                    .expect("rust thread warmup");
                let _ = ws_rust
                    .minimize_batch_with_variant_and_mapping(
                        &fx.gpu_grid,
                        variant,
                        GridKernelMapping::WarpPerPose,
                        poses,
                        full_opts,
                        params,
                    )
                    .expect("rust warp warmup");

                let mut cpp_ms = Vec::with_capacity(5);
                let mut rt_ms = Vec::with_capacity(5);
                let mut rw_ms = Vec::with_capacity(5);
                let mut last_rt = None;
                let mut last_rw = None;
                for _ in 0..5 {
                    let c = ws_cpp
                        .minimize_batch_with_variant(
                            &fx.gpu_grid,
                            variant,
                            poses,
                            full_opts,
                            params,
                        )
                        .expect("cpp run");
                    let rt = ws_rust
                        .minimize_batch_with_variant_and_mapping(
                            &fx.gpu_grid,
                            variant,
                            GridKernelMapping::ThreadPerPose,
                            poses,
                            full_opts,
                            params,
                        )
                        .expect("rust thread run");
                    let rw = ws_rust
                        .minimize_batch_with_variant_and_mapping(
                            &fx.gpu_grid,
                            variant,
                            GridKernelMapping::WarpPerPose,
                            poses,
                            full_opts,
                            params,
                        )
                        .expect("rust warp run");
                    cpp_ms.push(c.timing.kernel_ms);
                    rt_ms.push(rt.timing.kernel_ms);
                    rw_ms.push(rw.timing.kernel_ms);
                    last_rt = Some(rt);
                    last_rw = Some(rw);
                }

                let rt = last_rt.unwrap();
                let rw = last_rw.unwrap();
                let mut mean_rt = 0.0_f64;
                let mut mean_rw = 0.0_f64;
                let mut max_e_diff = 0.0_f64;
                let mut max_rmsd = 0.0_f64;
                for (a, b) in rt.results.iter().zip(&rw.results) {
                    mean_rt += f64::from(a.total_energy);
                    mean_rw += f64::from(b.total_energy);
                    max_e_diff = max_e_diff.max(f64::from((a.total_energy - b.total_energy).abs()));
                    max_rmsd =
                        max_rmsd.max(heavy_atom_rmsd(&fx.ligand, &fx.system, &a.pose, &b.pose));
                }
                mean_rt /= batch as f64;
                mean_rw /= batch as f64;
                assert!(
                    mean_rw <= mean_rt + 0.1 && (mean_rt - mean_rw).abs() < 0.2,
                    "{}/{variant:?} batch={batch} mean energy mismatch: thread={mean_rt} vs warp={mean_rw}",
                    fx.name
                );

                let med_cpp = median(cpp_ms);
                let med_rt = median(rt_ms);
                let med_rw = median(rw_ms);
                println!(
                    "BENCH {} batch={:<3} {:<10}: cpp_thread={:.3}ms, rust_thread={:.3}ms, rust_warp={:.3}ms, \
                     warp_speedup_vs_rust_thread={:.2}x, warp_speedup_vs_cpp={:.2}x | \
                     mean_thread={:.4}, mean_warp={:.4}, max|dE|={:.3e}, max_rmsd={:.3e} A",
                    fx.name,
                    batch,
                    format!("{variant:?}"),
                    med_cpp,
                    med_rt,
                    med_rw,
                    med_rt / med_rw,
                    med_cpp / med_rw,
                    mean_rt,
                    mean_rw,
                    max_e_diff,
                    max_rmsd
                );
            }
        }
    }
}
