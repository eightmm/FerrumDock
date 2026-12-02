use fd_core::Vec3;
use fd_cuda::{
    evaluate_poses_grid_gpu, evaluate_poses_grid_with_ptx, probe_cuda_devices, CudaScoringProfile,
    CudaSession, FdGridHeaderF32, FdIntraPairU32, FdLigandAtomTemplateF32, FdVec3F32,
    FdVinaWeightsF32, GpuReceptorGrid, GridKernelMapping,
};
use fd_scoring::{AtomSite, VinaPairScorer, VinaWeights};
use std::fs;
use std::path::{Path, PathBuf};

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .to_path_buf()
}

struct CpuPoseEval {
    inter: f64,
    intra: f64,
    penalty: f64,
    total: f64,
    status: u32,
    grads: Vec<[f64; 3]>,
}

fn cpu_eval_pose_fp64(
    header: FdGridHeaderF32,
    grid_values: &[f32],
    atoms: &[FdLigandAtomTemplateF32],
    pairs: &[FdIntraPairU32],
    weights: FdVinaWeightsF32,
    pose_coords: &[FdVec3F32],
) -> CpuPoseEval {
    let mut scorer = VinaPairScorer::vina();
    scorer.weights = VinaWeights {
        gauss1: f64::from(weights.gauss1),
        gauss2: f64::from(weights.gauss2),
        repulsion: f64::from(weights.repulsion),
        hydrophobic: f64::from(weights.hydrophobic),
        hydrogen_bond: f64::from(weights.hydrogen_bond),
    };

    let mut inter = 0.0_f64;
    let mut intra = 0.0_f64;
    let mut penalty = 0.0_f64;
    let mut status = 0u32;
    let mut grads = vec![[0.0_f64; 3]; atoms.len()];

    let origins = [
        f64::from(header.origin_x),
        f64::from(header.origin_y),
        f64::from(header.origin_z),
    ];
    let dims = [header.nx as usize, header.ny as usize, header.nz as usize];
    let box_min = [
        f64::from(header.box_min_x),
        f64::from(header.box_min_y),
        f64::from(header.box_min_z),
    ];
    let box_max = [
        f64::from(header.box_max_x),
        f64::from(header.box_max_y),
        f64::from(header.box_max_z),
    ];
    let spacing = f64::from(header.spacing);
    let stiffness = f64::from(header.penalty_stiffness);

    for (atom_idx, (atom, coord)) in atoms.iter().zip(pose_coords).enumerate() {
        let xyz = [f64::from(coord.x), f64::from(coord.y), f64::from(coord.z)];
        // Match the kernel's FP32 upper endpoint `fmaf(spacing, n - 1, origin)` for boundary tests.
        let upper_f32 = [
            f64::from(
                header
                    .spacing
                    .mul_add((header.nx - 1) as f32, header.origin_x),
            ),
            f64::from(
                header
                    .spacing
                    .mul_add((header.ny - 1) as f32, header.origin_y),
            ),
            f64::from(
                header
                    .spacing
                    .mul_add((header.nz - 1) as f32, header.origin_z),
            ),
        ];

        let mut cell = [0usize; 3];
        let mut t = [0.0_f64; 3];
        let mut scale = [0.0_f64; 3];
        for axis in 0..3 {
            scale[axis] = if xyz[axis] < origins[axis] || xyz[axis] > upper_f32[axis] {
                0.0
            } else {
                1.0 / spacing
            };
            let u = ((xyz[axis] - origins[axis]) / spacing).max(0.0);
            let top = (dims[axis] - 1) as f64;
            if xyz[axis] >= upper_f32[axis] || u >= top {
                cell[axis] = dims[axis] - 2;
                t[axis] = 1.0;
            } else {
                cell[axis] = u.floor() as usize;
                t[axis] = u - cell[axis] as f64;
            }
        }

        let mut e = 0.0_f64;
        let mut dg = [0.0_f64; 3];
        let type_id = atom.type_id as usize;
        for dz in 0..2 {
            for dy in 0..2 {
                for dx in 0..2 {
                    let offset = ((type_id * dims[2] + cell[2] + dz) * dims[1] + cell[1] + dy)
                        * dims[0]
                        + cell[0]
                        + dx;
                    let corner = f64::from(grid_values[offset]);
                    let bx = if dx == 0 { 1.0 - t[0] } else { t[0] };
                    let by = if dy == 0 { 1.0 - t[1] } else { t[1] };
                    let bz = if dz == 0 { 1.0 - t[2] } else { t[2] };
                    e += corner * bx * by * bz;
                    dg[0] += corner * (if dx == 0 { -1.0 } else { 1.0 }) * by * bz * scale[0];
                    dg[1] += corner * bx * (if dy == 0 { -1.0 } else { 1.0 }) * bz * scale[1];
                    dg[2] += corner * bx * by * (if dz == 0 { -1.0 } else { 1.0 }) * scale[2];
                }
            }
        }
        inter += e;

        for axis in 0..3 {
            let clamped = xyz[axis].clamp(box_min[axis], box_max[axis]);
            let excess = xyz[axis] - clamped;
            if stiffness > 0.0 {
                let pen_g = stiffness * excess;
                penalty += 0.5 * pen_g * excess;
                grads[atom_idx][axis] += dg[axis] + pen_g;
            } else {
                grads[atom_idx][axis] += dg[axis];
            }
        }
    }

    for pair in pairs {
        let a_idx = pair.atom_a as usize;
        let b_idx = pair.atom_b as usize;
        let site = |idx: usize| AtomSite {
            position: Vec3::new(
                f64::from(pose_coords[idx].x),
                f64::from(pose_coords[idx].y),
                f64::from(pose_coords[idx].z),
            ),
            radius_angstrom: f64::from(atoms[idx].radius),
            hydrophobic: (atoms[idx].flags & 1) != 0,
            donor: (atoms[idx].flags & 2) != 0,
            acceptor: (atoms[idx].flags & 4) != 0,
        };
        match scorer.evaluate(&site(a_idx), &site(b_idx)) {
            Ok(ev) => {
                intra += ev.energy;
                let g = [ev.gradient_left.x, ev.gradient_left.y, ev.gradient_left.z];
                for (axis, &val) in g.iter().enumerate() {
                    grads[a_idx][axis] += val;
                    grads[b_idx][axis] -= val;
                }
            }
            Err(_) => {
                status |= 1;
            }
        }
    }

    CpuPoseEval {
        inter,
        intra,
        penalty,
        total: inter + intra + penalty,
        status,
        grads,
    }
}

#[allow(clippy::too_many_arguments)]
fn verify_three_way_grid(
    label: &str,
    grid: &GpuReceptorGrid,
    grid_values: &[f32],
    rust_ptx: &str,
    atoms: &[FdLigandAtomTemplateF32],
    pairs: &[FdIntraPairU32],
    weights: FdVinaWeightsF32,
    coords: &[FdVec3F32],
    num_poses: usize,
) {
    let header = grid.grid_header();
    let num_atoms = atoms.len();

    for mapping in [
        GridKernelMapping::ThreadPerPose,
        GridKernelMapping::WarpPerPose,
    ] {
        // Warm up both C++ and Rust kernels before timed comparison.
        let _ = evaluate_poses_grid_gpu(grid, atoms, pairs, weights, coords, num_poses, mapping)
            .expect("cpp warmup");
        let _ = evaluate_poses_grid_with_ptx(
            grid, rust_ptx, atoms, pairs, weights, coords, num_poses, mapping,
        )
        .expect("rust warmup");

        let cpp = evaluate_poses_grid_gpu(grid, atoms, pairs, weights, coords, num_poses, mapping)
            .expect("cpp grid eval");
        let rust = evaluate_poses_grid_with_ptx(
            grid, rust_ptx, atoms, pairs, weights, coords, num_poses, mapping,
        )
        .expect("rust grid eval");

        let mut max_e_err_cpu = 0.0_f64;
        let mut max_e_rel_cpu = 0.0_f64;
        let mut max_g_err_cpu = 0.0_f64;
        let mut max_g_rel_cpu = 0.0_f64;
        let mut max_e_diff_cpp = 0.0_f64;
        let mut max_e_rel_cpp = 0.0_f64;
        let mut max_g_diff_cpp = 0.0_f64;
        let mut max_g_rel_cpp = 0.0_f64;

        for pose in 0..num_poses {
            let cpu = cpu_eval_pose_fp64(
                header,
                grid_values,
                atoms,
                pairs,
                weights,
                &coords[pose * num_atoms..(pose + 1) * num_atoms],
            );
            let r_out = rust.outputs[pose];
            let c_out = cpp.outputs[pose];
            assert_eq!(
                r_out.status, c_out.status,
                "{label}/{mapping:?} pose {pose} Rust vs C++ status"
            );
            assert_eq!(
                r_out.status, cpu.status,
                "{label}/{mapping:?} pose {pose} Rust vs CPU status"
            );

            for (r_val, c_val, cpu_val) in [
                (r_out.inter_energy, c_out.inter_energy, cpu.inter),
                (r_out.intra_energy, c_out.intra_energy, cpu.intra),
                (r_out.box_penalty, c_out.box_penalty, cpu.penalty),
                (r_out.total_energy, c_out.total_energy, cpu.total),
            ] {
                let err_cpu = (f64::from(r_val) - cpu_val).abs();
                let diff_cpp = f64::from((r_val - c_val).abs());
                let scale = cpu_val.abs().max(1.0);
                max_e_err_cpu = max_e_err_cpu.max(err_cpu);
                max_e_rel_cpu = max_e_rel_cpu.max(err_cpu / scale);
                max_e_diff_cpp = max_e_diff_cpp.max(diff_cpp);
                max_e_rel_cpp = max_e_rel_cpp.max(diff_cpp / scale);
            }

            for atom in 0..num_atoms {
                let idx = pose * num_atoms + atom;
                let rg = rust.atom_grads[idx];
                let cg = cpp.atom_grads[idx];
                assert_eq!(rg._pad, 0.0);
                for ((&rv, &cv), &cpuv) in [rg.x, rg.y, rg.z]
                    .iter()
                    .zip(&[cg.x, cg.y, cg.z])
                    .zip(&cpu.grads[atom])
                {
                    let err_cpu = (f64::from(rv) - cpuv).abs();
                    let diff_cpp = f64::from((rv - cv).abs());
                    let scale = cpuv.abs().max(1.0);
                    max_g_err_cpu = max_g_err_cpu.max(err_cpu);
                    max_g_rel_cpu = max_g_rel_cpu.max(err_cpu / scale);
                    max_g_diff_cpp = max_g_diff_cpp.max(diff_cpp);
                    max_g_rel_cpp = max_g_rel_cpp.max(diff_cpp / scale);
                }
            }
        }

        assert!(
            max_e_rel_cpu < 1e-4 && max_g_rel_cpu < 1e-4,
            "{label}/{mapping:?} CPU vs Rust rel exceeded 1e-4: e_rel={max_e_rel_cpu:.3e} (abs={max_e_err_cpu:.3e}), g_rel={max_g_rel_cpu:.3e} (abs={max_g_err_cpu:.3e})"
        );
        assert!(
            max_e_rel_cpp < 1e-4 && max_g_rel_cpp < 1e-4,
            "{label}/{mapping:?} Rust vs C++ rel exceeded 1e-4: e_rel={max_e_rel_cpp:.3e} (abs={max_e_diff_cpp:.3e}), g_rel={max_g_rel_cpp:.3e} (abs={max_g_diff_cpp:.3e})"
        );
        println!(
            "PASS {label}/{mapping:?} (poses={num_poses}, atoms={num_atoms}): \
             max_e_cpu={max_e_err_cpu:.3e} (rel={max_e_rel_cpu:.3e}), \
             max_g_cpu={max_g_err_cpu:.3e} (rel={max_g_rel_cpu:.3e}), \
             max_e_diff_cpp={max_e_diff_cpp:.3e} (rel={max_e_rel_cpp:.3e}), \
             max_g_diff_cpp={max_g_diff_cpp:.3e} (rel={max_g_rel_cpp:.3e}), \
             cpp_kernel_ms={:.3}, rust_kernel_ms={:.3}",
            cpp.timing.kernel_ms, rust.timing.kernel_ms
        );
    }
}

#[test]
#[ignore = "requires live NVIDIA GPU and libcuda.so.1"]
fn live_blackwell_3way_grid_parity() {
    let devices = probe_cuda_devices().expect("probe CUDA devices");
    let dev = &devices[0];
    println!(
        "GPU[0]: {} (CC {}.{}, driver={})",
        dev.name, dev.compute_major, dev.compute_minor, dev.driver_version
    );

    let rust_ptx = fs::read_to_string(repo_root().join("kernels/rust-ptx/fd_cuda_kernels.ptx"))
        .expect("read Rust grid PTX");
    let weights = CudaScoringProfile::Vina.default_weights();
    let session = CudaSession::new(0).expect("create CudaSession");

    // 1. Synthetic grid with strict interior, lower/upper endpoints, out-of-grid clamping,
    //    in-grid/outside-box penalty, singular intra pair, and all 19 XS types.
    let header = FdGridHeaderF32 {
        origin_x: -0.5,
        origin_y: 0.0,
        origin_z: -0.25,
        spacing: 0.5,
        nx: 4,
        ny: 3,
        nz: 5,
        num_types: 19,
        box_min_x: -0.25,
        box_min_y: 0.1,
        box_min_z: 0.0,
        box_max_x: 0.75,
        box_max_y: 0.9,
        box_max_z: 1.5,
        penalty_stiffness: 12.5,
    };
    let mut values = Vec::with_capacity(19 * 4 * 3 * 5);
    for t in 0..header.num_types {
        for z in 0..header.nz {
            for y in 0..header.ny {
                for x in 0..header.nx {
                    values.push(
                        (t as f32) * 0.05 + ((x + 1) * (y + 1)) as f32 * 0.17 - (z as f32) * 0.11
                            + ((x * y * z) as f32) * 0.09,
                    );
                }
            }
        }
    }
    let syn_grid = session
        .upload_grid_with_profile(header, &values, CudaScoringProfile::Vina)
        .expect("upload synthetic grid");

    let syn_atoms: Vec<_> = (0..19u32)
        .map(|t| {
            let site = CudaScoringProfile::Vina
                .xs_site(t, [0.0; 3])
                .expect("valid XS");
            FdLigandAtomTemplateF32 {
                type_id: t,
                radius: site.radius,
                flags: site.flags,
                _pad: 0,
            }
        })
        .collect();
    let syn_pairs = [
        FdIntraPairU32 {
            atom_a: 0,
            atom_b: 1,
        },
        FdIntraPairU32 {
            atom_a: 3,
            atom_b: 4,
        },
        FdIntraPairU32 {
            atom_a: 0,
            atom_b: 12,
        },
        FdIntraPairU32 {
            atom_a: 5,
            atom_b: 9,
        },
    ];

    let num_poses = 66usize;
    let mut syn_coords = Vec::with_capacity(num_poses * syn_atoms.len());
    for pose in 0..num_poses {
        for atom in 0..syn_atoms.len() {
            let coord = match (pose, atom) {
                // Exact coincident intra pair (0, 1) -> status=1
                (0, 0 | 1) => FdVec3F32 {
                    x: 0.2,
                    y: 0.35,
                    z: 0.6,
                    _pad: 0.0,
                },
                // Below origin -> clamped (scale=0) + box penalty
                (1, _) => FdVec3F32 {
                    x: -0.9 - (atom as f32) * 0.02,
                    y: -0.3,
                    z: -0.7,
                    _pad: 0.0,
                },
                // Exact lower & upper grid endpoints
                (2, _) => FdVec3F32 {
                    x: if atom % 2 == 0 { -0.5 } else { 1.0 },
                    y: if atom % 2 == 0 { 0.0 } else { 1.0 },
                    z: if atom % 2 == 0 { -0.25 } else { 1.75 },
                    _pad: 0.0,
                },
                // Above upper endpoint -> clamped (i=n-2, t=1, scale=0) + box penalty
                (3, _) => FdVec3F32 {
                    x: 1.45 + (atom as f32) * 0.01,
                    y: 1.35,
                    z: 2.2,
                    _pad: 0.0,
                },
                // Inside grid domain, outside search box -> active grid gradient + box penalty
                (4, _) => FdVec3F32 {
                    x: 0.88,
                    y: 0.95,
                    z: 1.62,
                    _pad: 0.0,
                },
                _ => {
                    let s = (pose * 19 + atom) as f32;
                    FdVec3F32 {
                        x: -0.4 + ((s * 0.13).sin() + 1.0) * 0.65,
                        y: 0.05 + ((s * 0.29).cos() + 1.0) * 0.45,
                        z: -0.15 + ((s * 0.19).sin() + 1.0) * 0.9,
                        _pad: 0.0,
                    }
                }
            };
            syn_coords.push(coord);
        }
    }
    verify_three_way_grid(
        "synthetic_clamping_box_xs19",
        &syn_grid,
        &values,
        &rust_ptx,
        &syn_atoms,
        &syn_pairs,
        weights,
        &syn_coords,
        num_poses,
    );

    // 2. Real device-built 3PTB receptor grid (0.375 A) with 128 multi-atom poses & 40 intra pairs
    //    (exceeds 32 atoms/pairs so WarpPerPose loops >= 2 iterations per lane).
    let rec_pdbqt = include_str!("../../../fixtures/pdb_complexes/3ptb/receptor.pdbqt");
    let rec_sites: Vec<_> = rec_pdbqt
        .lines()
        .filter(|l| l.starts_with("ATOM  ") || l.starts_with("HETATM"))
        .take(300)
        .enumerate()
        .map(|(i, l)| {
            let x: f32 = l[30..38].trim().parse().expect("x");
            let y: f32 = l[38..46].trim().parse().expect("y");
            let z: f32 = l[46..54].trim().parse().expect("z");
            CudaScoringProfile::Vina
                .xs_site((i % 19) as u32, [x, y, z])
                .expect("xs_site")
        })
        .collect();
    let rec_header = FdGridHeaderF32 {
        origin_x: -11.8555,
        origin_y: 4.366,
        origin_z: 6.748,
        spacing: 0.375,
        nx: 54,
        ny: 54,
        nz: 54,
        num_types: 19,
        box_min_x: -10.8555,
        box_min_y: 5.366,
        box_min_z: 7.748,
        box_max_x: 7.1445,
        box_max_y: 23.366,
        box_max_z: 25.748,
        penalty_stiffness: 1000.0,
    };
    let (ptb_grid, _) = session
        .build_grid_on_device(rec_header, &rec_sites, weights, CudaScoringProfile::Vina)
        .expect("build 3ptb grid");
    let ptb_values = ptb_grid.read_values().expect("read 3ptb grid");

    let n_atoms = 36usize;
    let ptb_atoms: Vec<_> = (0..n_atoms)
        .map(|i| {
            let t = (i % 19) as u32;
            let s = CudaScoringProfile::Vina.xs_site(t, [0.0; 3]).unwrap();
            FdLigandAtomTemplateF32 {
                type_id: t,
                radius: s.radius,
                flags: s.flags,
                _pad: 0,
            }
        })
        .collect();
    let mut ptb_pairs = Vec::with_capacity(40);
    for a in 0..n_atoms {
        for b in (a + 1)..n_atoms {
            if (a * 7 + b * 11) % 13 == 0 {
                ptb_pairs.push(FdIntraPairU32 {
                    atom_a: a as u32,
                    atom_b: b as u32,
                });
                if ptb_pairs.len() == 40 {
                    break;
                }
            }
        }
        if ptb_pairs.len() == 40 {
            break;
        }
    }
    let ptb_poses = 128usize;
    let mut ptb_coords = Vec::with_capacity(ptb_poses * n_atoms);
    for pose in 0..ptb_poses {
        for atom in 0..n_atoms {
            let s = (pose * n_atoms + atom) as f32;
            ptb_coords.push(FdVec3F32 {
                x: -1.8555 + (s * 0.17).sin() * 9.5,
                y: 14.366 + (s * 0.23).cos() * 9.5,
                z: 16.748 + (s * 0.11).sin() * 9.5,
                _pad: 0.0,
            });
        }
    }
    verify_three_way_grid(
        "3ptb_subset_0.375A_36atoms",
        &ptb_grid,
        &ptb_values,
        &rust_ptx,
        &ptb_atoms,
        &ptb_pairs,
        weights,
        &ptb_coords,
        ptb_poses,
    );
}
