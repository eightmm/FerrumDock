use fd_core::Vec3;
use fd_cuda::{
    evaluate_pair_batch_gpu, evaluate_pair_batch_rust_gpu, probe_cuda_devices, CudaError,
    CudaScoringProfile, FdAtomSiteF32, FdVinaWeightsF32,
};
use fd_scoring::{AtomSite, VinaPairScorer, VinaWeights};
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

const FD_PAIR_OK: u32 = 0;
const FD_PAIR_SINGULAR: u32 = 1;

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .to_path_buf()
}

fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let bit_len = (data.len() as u64) * 8;
    let mut padded = data.to_vec();
    padded.push(0x80);
    while padded.len() % 64 != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in padded.chunks_exact(64) {
        let mut w = [0u32; 64];
        for (i, word) in chunk.chunks_exact(4).enumerate() {
            w[i] = u32::from_be_bytes([word[0], word[1], word[2], word[3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        for (slot, delta) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *slot = slot.wrapping_add(delta);
        }
    }

    let mut out = String::with_capacity(64);
    for word in h {
        let _ = write!(out, "{word:08x}");
    }
    out
}

#[test]
fn rust_ptx_and_manifest_provenance() {
    let root = repo_root();
    let ptx_path = root.join("kernels/rust-ptx/fd_cuda_kernels.ptx");
    let manifest_path = root.join("kernels/rust-ptx/manifest.json");
    let kernel_dir = root.join("device/fd-cuda-kernels");

    let ptx_bytes = fs::read(&ptx_path).expect("read Rust PTX");
    let ptx_text = String::from_utf8(ptx_bytes.clone()).expect("PTX must be valid UTF-8");
    assert!(!ptx_text.contains('\0'), "PTX must not contain NUL bytes");
    assert!(ptx_text.lines().any(|l| l.trim() == ".version 7.0"));
    assert!(ptx_text.lines().any(|l| l.trim() == ".target sm_75"));
    let manifest = fs::read_to_string(&manifest_path).expect("read manifest.json");
    for entry in [
        "fd_vina_pair_batch_f32",
        "fd_vina_grid_pose_thread_f32",
        "fd_vina_grid_pose_warp_f32",
        "fd_vina_build_grid_f32",
        "fd_vina_build_grid_checked_f32",
        "fd_vina_local_opt_bfgs_thread_f32",
        "fd_vina_local_opt_ragged_f32",
        "fd_vina_local_opt_lbfgs_thread_f32",
        "fd_vina_local_opt_cautious_lbfgs_thread_f32",
        "fd_vina_local_opt_adadelta_thread_f32",
        "fd_vina_local_opt_bfgs_warp_f32",
        "fd_vina_local_opt_lbfgs_warp_f32",
        "fd_vina_mc_chunk_f32",
        "fd_vina_mc_chunk_warp_f32",
    ] {
        assert!(
            ptx_text.contains(&format!(".visible .entry {entry}(")),
            "PTX missing .entry {entry}"
        );
        assert!(
            manifest.contains(&format!("\"{entry}\"")),
            "manifest missing entry {entry}"
        );
    }
    let ragged_params = ptx_text
        .split_once(".visible .entry fd_vina_local_opt_ragged_f32(")
        .and_then(|(_, body)| body.split_once(')'))
        .expect("ragged PTX parameter list")
        .0;
    let mut parameters = ragged_params
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty());
    for _ in 0..20 {
        assert!(parameters
            .next()
            .unwrap_or_default()
            .starts_with(".param .u64 .ptr "));
    }
    assert!(parameters
        .next()
        .unwrap_or_default()
        .starts_with(".param .u32 "));
    assert!(parameters.next().is_none());
    assert!(ptx_text.contains("sqrt.rn.f32"));
    assert!(ptx_text.contains("ex2.approx.f32"));

    let ptx_sha = sha256_hex(&ptx_bytes);
    let source_files = [
        ".cargo/config.toml",
        "Cargo.lock",
        "Cargo.toml",
        "rust-toolchain.toml",
        "src/abi.rs",
        "src/lib.rs",
    ];
    let mut sha256sum_lines = String::new();
    let mut file_hashes = Vec::new();
    for rel in source_files {
        let bytes = fs::read(kernel_dir.join(rel)).expect("read kernel source file");
        let digest = sha256_hex(&bytes);
        let _ = writeln!(sha256sum_lines, "{digest}  {rel}");
        file_hashes.push((rel, digest));
    }
    let source_sha = sha256_hex(sha256sum_lines.as_bytes());

    assert!(manifest.contains("\"target\": \"sm_75\""));
    assert!(manifest.contains("\"ptx_version\": \"7.0\""));
    assert!(manifest.contains("\"cuda_rust_commit\": \"32b93c104dc6e6445a9884f8e16f4862f2da951f\""));
    assert!(manifest.contains("\"rustc_version\": \"rustc 1.99.1"));
    assert!(manifest.contains(&format!("\"ptx_sha256\": \"{ptx_sha}\"")));
    assert!(manifest.contains(&format!("\"source_sha256\": \"{source_sha}\"")));
    for (rel, digest) in file_hashes {
        assert!(
            manifest.contains(&format!("\"{rel}\": \"{digest}\"")),
            "manifest missing hash for {rel}"
        );
    }

    let abi_rs = fs::read_to_string(kernel_dir.join("src/abi.rs")).expect("read abi.rs");
    let abi_h = fs::read_to_string(root.join("kernels/fd_cuda_abi.h")).expect("read fd_cuda_abi.h");
    assert!(abi_rs.contains("pub const FD_PAIR_NONFINITE: u32 = 2;"));
    assert!(abi_h.contains("#define FD_PAIR_NONFINITE 2u"));
}

#[test]
fn rust_ptx_hot_bodies_use_fp64_only_for_grid_build() {
    let ptx = fs::read_to_string(repo_root().join("kernels/rust-ptx/fd_cuda_kernels.ptx"))
        .expect("read Rust PTX");
    let mut allow_fp64 = false;
    for (line_index, line) in ptx.lines().enumerate() {
        let line = line.trim_start();
        if let Some(entry) = line.strip_prefix(".visible .entry ") {
            allow_fp64 = entry.starts_with("fd_vina_build_grid_f32(")
                || entry.starts_with("fd_vina_build_grid_checked_f32(");
        } else if line.starts_with(".func ") {
            // Preserve the two existing out-of-range, cold angle fallbacks.
            allow_fp64 = line.contains(" fd_cuda_kernels__local_opt__wrap_angle_pi_f32_cold(")
                || line.contains(" fd_cuda_kernels__local_opt__sincos_f32_cold(");
        } else if line == "}" {
            allow_fp64 = false;
        }

        let mut tokens = line.split_ascii_whitespace();
        let Some(mut opcode) = tokens.next() else {
            continue;
        };
        if opcode.starts_with('@') {
            opcode = tokens.next().expect("opcode after PTX predicate");
        }
        assert!(
            allow_fp64 || !opcode.split('.').skip(1).any(|suffix| suffix == "f64"),
            "unexpected FP64 opcode at PTX line {}: {line}",
            line_index + 1
        );
    }
}

fn atom(x: f32, y: f32, z: f32, radius: f32, flags: u32) -> FdAtomSiteF32 {
    FdAtomSiteF32 {
        x,
        y,
        z,
        radius,
        flags,
        _pad: 0,
    }
}

fn to_scoring_site(a: FdAtomSiteF32) -> AtomSite {
    AtomSite {
        position: Vec3::new(f64::from(a.x), f64::from(a.y), f64::from(a.z)),
        radius_angstrom: f64::from(a.radius),
        hydrophobic: (a.flags & 1) != 0,
        donor: (a.flags & 2) != 0,
        acceptor: (a.flags & 4) != 0,
    }
}

fn verify_three_way_batch(
    label: &str,
    left: &[FdAtomSiteF32],
    right: &[FdAtomSiteF32],
    weights: FdVinaWeightsF32,
) {
    let rust_res = evaluate_pair_batch_rust_gpu(0, left, right, weights).expect("rust ptx");
    assert_eq!(rust_res.timing.ptx_source, "rust-bundled");
    let rust_out = &rust_res.outputs;
    let cpp_res = evaluate_pair_batch_gpu(0, left, right, weights).expect("cpp ptx");
    let cpp_out = &cpp_res.outputs;

    let mut scorer = VinaPairScorer::vina();
    scorer.weights = VinaWeights {
        gauss1: f64::from(weights.gauss1),
        gauss2: f64::from(weights.gauss2),
        repulsion: f64::from(weights.repulsion),
        hydrophobic: f64::from(weights.hydrophobic),
        hydrogen_bond: f64::from(weights.hydrogen_bond),
    };

    let mut max_err_vs_cpu = 0.0_f64;
    let mut max_diff_vs_cpp = 0.0_f64;

    for (idx, ((&a, &b), (&r_o, &c_o))) in left
        .iter()
        .zip(right)
        .zip(rust_out.iter().zip(cpp_out))
        .enumerate()
    {
        assert_eq!(r_o.status, c_o.status, "{label} status mismatch at {idx}");
        assert_eq!(r_o._pad, 0, "{label} non-zero _pad at {idx}");
        max_diff_vs_cpp = max_diff_vs_cpp
            .max(f64::from((r_o.energy - c_o.energy).abs()))
            .max(f64::from((r_o.grad_x - c_o.grad_x).abs()))
            .max(f64::from((r_o.grad_y - c_o.grad_y).abs()))
            .max(f64::from((r_o.grad_z - c_o.grad_z).abs()));

        match scorer.evaluate(&to_scoring_site(a), &to_scoring_site(b)) {
            Ok(ev) => {
                assert_eq!(r_o.status, FD_PAIR_OK, "{label} expected OK at {idx}");
                let err = (f64::from(r_o.energy) - ev.energy)
                    .abs()
                    .max((f64::from(r_o.grad_x) - ev.gradient_left.x).abs())
                    .max((f64::from(r_o.grad_y) - ev.gradient_left.y).abs())
                    .max((f64::from(r_o.grad_z) - ev.gradient_left.z).abs());
                max_err_vs_cpu = max_err_vs_cpu.max(err);
                assert!(err < 1e-4, "{label} pair {idx} CPU vs Rust err {err}");
            }
            Err(_) => {
                assert_eq!(
                    r_o.status, FD_PAIR_SINGULAR,
                    "{label} expected SINGULAR at {idx}"
                );
                assert_eq!(r_o.energy, 0.0);
                assert_eq!([r_o.grad_x, r_o.grad_y, r_o.grad_z], [0.0; 3]);
            }
        }
    }

    assert!(
        max_diff_vs_cpp < 1e-4,
        "{label} Rust vs C++ PTX diff {max_diff_vs_cpp}"
    );
    println!(
        "PASS {label} (n={}): max_err_vs_fd_scoring={max_err_vs_cpu:.3e}, max_diff_vs_cpp_ptx={max_diff_vs_cpp:.3e}, cpp_ptx_source={}",
        left.len(),
        cpp_res.timing.ptx_source
    );
}

#[test]
#[ignore = "requires live NVIDIA GPU and libcuda.so.1"]
fn live_blackwell_3way_pair_parity() {
    let devices = probe_cuda_devices().expect("probe CUDA devices");
    let dev = &devices[0];
    println!(
        "GPU[0]: {} (CC {}.{}, driver={})",
        dev.name, dev.compute_major, dev.compute_minor, dev.driver_version
    );

    let vina_w = CudaScoringProfile::Vina.default_weights();

    // 1. Both wrappers reject nonfinite-overflow input before device launch
    let overflow_left = [atom(f32::MAX, 0.0, 0.0, 1.5, 0)];
    let overflow_right = [atom(-f32::MAX, 0.0, 0.0, 1.5, 0)];
    assert!(matches!(
        evaluate_pair_batch_gpu(0, &overflow_left, &overflow_right, vina_w),
        Err(CudaError::InvalidInput(_))
    ));
    assert!(matches!(
        evaluate_pair_batch_rust_gpu(0, &overflow_left, &overflow_right, vina_w),
        Err(CudaError::InvalidInput(_))
    ));
    println!("PASS overflow rejected before launch in both C++ and Rust wrappers");

    // 2. 259-pair Vina batch (singular r=0, cutoff r=8.0, ramps, overlaps, tails)
    let mut left = Vec::with_capacity(259);
    let mut right = Vec::with_capacity(259);
    for i in 0..259 {
        let distance = if i == 0 {
            0.0
        } else if i == 1 {
            8.0
        } else {
            0.2 + (i % 380) as f32 * 0.02 + 0.003
        };
        let flags = match i % 5 {
            0 => (1, 1),
            1 => (2, 4),
            2 => (4, 2),
            3 => (3, 5),
            _ => (2, 2),
        };
        let (x, y, z) = if i % 3 == 0 {
            (distance * 0.6, distance * 0.8, 0.0)
        } else if i % 3 == 1 {
            (distance, 0.0, 0.0)
        } else {
            (0.0, distance * 0.6, -distance * 0.8)
        };
        left.push(atom(x, y, z, 1.5, flags.0));
        right.push(atom(0.0, 0.0, 0.0, 1.5, flags.1));
    }
    // Warm up Rust PTX once before parity checks.
    let _ = evaluate_pair_batch_rust_gpu(0, &left, &right, vina_w).expect("warmup");
    verify_three_way_batch("vina_259_batch", &left, &right, vina_w);

    // 3. Full 19x19 XS-type multi-radii matrix under Vina, Vinardo-weights, and custom weights
    let mut xs_left = Vec::with_capacity(19 * 19);
    let mut xs_right = Vec::with_capacity(19 * 19);
    for t_a in 0..19u32 {
        for t_b in 0..19u32 {
            let r = 1.1 + ((t_a * 7 + t_b * 3) % 14) as f32 * 0.55;
            xs_left.push(
                CudaScoringProfile::Vina
                    .xs_site(t_a, [r * 0.6, r * 0.8, 0.0])
                    .expect("valid XS type"),
            );
            xs_right.push(
                CudaScoringProfile::Vina
                    .xs_site(t_b, [0.0, 0.0, 0.0])
                    .expect("valid XS type"),
            );
        }
    }

    let custom_w = FdVinaWeightsF32 {
        gauss1: -0.05,
        gauss2: -0.01,
        repulsion: 1.1,
        hydrophobic: -0.04,
        hydrogen_bond: -0.75,
        cutoff: 8.0,
    };
    for (label, w) in [
        ("xs_361_vina_weights", vina_w),
        (
            "xs_361_vinardo_weights_via_vina_kernel",
            CudaScoringProfile::Vinardo.default_weights(),
        ),
        ("xs_361_custom_scaled_weights", custom_w),
    ] {
        verify_three_way_batch(label, &xs_left, &xs_right, w);
    }
}
