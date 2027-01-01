use fd_chem::sha256_hex;
use fd_core::{EvalError, Vec3};
use fd_cuda::{
    evaluate_pair_batch_gpu, evaluate_pair_batch_rust_gpu, probe_cuda_devices, CudaError,
    CudaScoringProfile, FdAtomSiteF32, FdVinaWeightsF32,
};
use fd_scoring::{AtomSite, ScoringProfileId, VinaPairScorer, VinaWeights};
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

const FD_PAIR_OK: u32 = 0;
const FD_PAIR_SINGULAR: u32 = 1;
const WARP_MC_CHUNK_POINTERS: usize = 26;
const WARP_MC_CHUNK_TAIL: [&str; 6] = [".u32", ".u32", ".u32", ".u32", ".u64 .ptr", ".u64 .ptr"];

fn verify_ptx_entry_signature(
    ptx_text: &str,
    entry: &str,
    pointers: usize,
    tail: &[&str],
) -> Result<Vec<String>, String> {
    let parameters = ptx_text
        .split_once(&format!(".visible .entry {entry}("))
        .and_then(|(_, body)| body.split_once(')'))
        .ok_or_else(|| format!("{entry}: missing PTX parameter list"))?
        .0;
    let args: Vec<_> = parameters
        .lines()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    let expected_len = pointers + tail.len();
    if args.len() != expected_len {
        return Err(format!(
            "{entry}: expected {expected_len} params, found {}",
            args.len()
        ));
    }
    let mut normalized = Vec::with_capacity(args.len());
    for (index, arg) in args.iter().enumerate() {
        let expected_kind = if index < pointers {
            ".u64 .ptr"
        } else {
            tail[index - pointers]
        };
        let expected_prefix = format!(".param {expected_kind} ");
        if !arg.starts_with(&expected_prefix) {
            return Err(format!(
                "{entry}: param {index} `{arg}` does not start with `{expected_prefix}`"
            ));
        }
        let decl = arg
            .trim_end_matches(',')
            .rsplit_once(char::is_whitespace)
            .map(|(ty, _)| ty.trim().to_string())
            .ok_or_else(|| format!("{entry}: malformed param {index} `{arg}`"))?;
        normalized.push(decl);
    }
    Ok(normalized)
}

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .to_path_buf()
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
    assert!(manifest.contains(concat!(
        "\"libdevice_sha256\": \"",
        "9e84b504f25d26ec775ef91f7122e68dac77fa1f776f1044128f5028356265d8\""
    )));
    for entry in [
        "fd_vina_pair_batch_f32",
        "fd_direct_pose_energy_f32",
        "fd_ad4_analytic_grid_f32",
        "fd_ad4_grid_opt00_f32",
        "fd_ad4_grid_pose_f32",
        "fd_ad4_direct_atoms_f32",
        "fd_vina_grid_pose_thread_f32",
        "fd_vina_steric_grid_pose_thread_f32",
        "fd_vina_grid_pose_warp_f32",
        "fd_vina_grid_pose_block_f32",
        "fd_vina_build_grid_f32",
        "fd_vina_build_grid_checked_f32",
        "fd_vina_local_opt_bfgs_thread_f32",
        "fd_vina_local_opt_ragged_f32",
        "fd_population_diversity_f64",
        "fd_vina127_chain_f64",
        "fd_vina127_coop_f64",
        "fd_vina_local_opt_lbfgs_thread_f32",
        "fd_vina_local_opt_cautious_lbfgs_thread_f32",
        "fd_vina_local_opt_adadelta_thread_f32",
        "fd_vina_local_opt_bfgs_warp_f32",
        "fd_vina_local_opt_bfgs_block_f32",
        "fd_vina_local_opt_lbfgs_warp_f32",
        "fd_vina_first_order_warp_f32",
        "fd_shortlist_f32",
        "fd_vina_local_opt_lbfgs_block_f32",
        "fd_vina_mc_chunk_f32",
        "fd_vina_steric_mc_chunk_f32",
        "fd_vina_steric_exchange_f32",
        "fd_vina_mc_chunk_warp_f32",
        "fd_vina_mc_chunk_warp_opt00_f32",
        "fd_vina_mc_chunk_ragged_f32",
        "fd_vina_population_solve_bfgs_thread_f32",
        "fd_population_csa_bank_update_f64",
        "fd_population_csa_prepare_accepted_f64",
        "fd_population_csa_prepare_round_f32",
        "fd_population_csa_settle_opt00",
        "fd_population_lga_materialize_value_f32",
        "fd_population_lga_prepare_generation_f32",
        "fd_population_lga_replay_accepted_f32",
        "fd_population_lga_settle_opt00",
        "fd_population_lga_update_opt00",
        "fd_vina_population_lga_value_thread_f32",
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
    for (entry, pointers) in [
        ("fd_direct_pose_energy_f32", 7),
        ("fd_vina127_chain_f64", 6),
        ("fd_vina127_coop_f64", 6),
        ("fd_ad4_analytic_grid_f32", 4),
        ("fd_ad4_grid_opt00_f32", 21),
        ("fd_ad4_grid_pose_f32", 9),
        ("fd_ad4_direct_atoms_f32", 6),
        ("fd_vina_local_opt_ragged_f32", 20),
        ("fd_vina_mc_chunk_ragged_f32", 27),
    ] {
        let ragged_params = ptx_text
            .split_once(&format!(".visible .entry {entry}("))
            .and_then(|(_, body)| body.split_once(')'))
            .expect("ragged PTX parameter list")
            .0;
        let mut parameters = ragged_params
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty());
        for _ in 0..pointers {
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
    }
    for mapping in ["thread", "warp", "block"] {
        let name = format!(".visible .entry fd_vina_grid_pose_{mapping}_f32(");
        let parameters = ptx_text
            .split_once(&name)
            .unwrap()
            .1
            .split_once(')')
            .unwrap()
            .0;
        let args: Vec<_> = parameters
            .lines()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();
        assert_eq!(args.len(), 12, "{name}");
        assert!(args[..8].iter().all(|s| s.starts_with(".param .u64 .ptr ")));
        assert!(args[8..].iter().all(|s| s.starts_with(".param .u32 ")));
    }
    // The standalone block solvers require a per-ligand incident-pair CSR.
    // Checking names or a self-consistent manifest alone misses stale 23-arg PTX.
    for solver in ["bfgs", "lbfgs"] {
        for mapping in ["thread", "warp", "block"] {
            let entry = format!(".visible .entry fd_vina_local_opt_{solver}_{mapping}_f32(");
            let args: Vec<_> = ptx_text
                .split_once(&entry)
                .and_then(|(_, body)| body.split_once(')'))
                .unwrap_or_else(|| panic!("missing {entry}"))
                .0
                .split(',')
                .map(str::trim)
                .collect();
            assert_eq!(args.len(), 23 + usize::from(mapping == "block"), "{entry}");
            for (index, arg) in args.iter().enumerate() {
                let kind = if (19..23).contains(&index) {
                    ".param .u32 "
                } else {
                    ".param .u64 .ptr "
                };
                assert!(arg.starts_with(kind), "{entry} argument {index}: {arg}");
            }
        }
    }
    for (entry, pointers, scalars) in [
        (
            "fd_vina_mc_chunk_f32",
            26,
            &[".u32", ".u32", ".u32", ".u32"][..],
        ),
        // Warp alone adds the ordered pair stage and torsion plan pointers.
        (
            "fd_vina_mc_chunk_warp_f32",
            WARP_MC_CHUNK_POINTERS,
            &WARP_MC_CHUNK_TAIL[..],
        ),
        (
            "fd_vina_steric_grid_pose_thread_f32",
            8,
            &[".u32", ".u32", ".u32", ".u32", ".u64 .ptr", ".u64 .ptr"][..],
        ),
        (
            "fd_vina_steric_exchange_f32",
            26,
            &[
                ".u32",
                ".u32",
                ".u32",
                ".u32",
                ".u64 .ptr",
                ".u64 .ptr",
                ".u64 .ptr",
            ][..],
        ),
        (
            "fd_vina_steric_mc_chunk_f32",
            26,
            &[
                ".u32",
                ".u32",
                ".u32",
                ".u32",
                ".u64 .ptr",
                ".u64 .ptr",
                ".u64 .ptr",
            ][..],
        ),
        (
            "fd_vina_population_solve_bfgs_thread_f32",
            19,
            &[".u32", ".u32", ".u32", ".u32", ".u64 .ptr"][..],
        ),
        (
            "fd_population_csa_bank_update_f64",
            19,
            &[".u32", ".u32", ".u32", ".u32", ".f64"][..],
        ),
        (
            "fd_population_csa_prepare_accepted_f64",
            20,
            &[".u32", ".u32", ".u32", ".u32", ".u32", ".u64"][..],
        ),
        (
            "fd_population_csa_prepare_round_f32",
            21,
            &[".u32", ".u32", ".u32", ".u64"][..],
        ),
        (
            "fd_population_csa_settle_opt00",
            6,
            &[".u32", ".u64", ".u64"][..],
        ),
        (
            "fd_population_lga_materialize_value_f32",
            11,
            &[".u32", ".u32", ".u32"][..],
        ),
        (
            "fd_population_lga_prepare_generation_f32",
            23,
            &[".u32", ".u32", ".u32", ".u64"][..],
        ),
        (
            "fd_population_lga_replay_accepted_f32",
            23,
            &[".u32", ".u32", ".u32", ".u32", ".u64"][..],
        ),
        (
            "fd_population_lga_settle_opt00",
            8,
            &[".u32", ".u64", ".u64"][..],
        ),
        ("fd_population_lga_update_opt00", 22, &[".u64", ".u64"][..]),
        (
            "fd_vina_population_lga_value_thread_f32",
            10,
            &[".u32", ".u32", ".u32", ".u32"][..],
        ),
    ] {
        verify_ptx_entry_signature(&ptx_text, entry, pointers, scalars)
            .unwrap_or_else(|err| panic!("{err}"));
    }
    let ordinary_warp_sig = verify_ptx_entry_signature(
        &ptx_text,
        "fd_vina_mc_chunk_warp_f32",
        WARP_MC_CHUNK_POINTERS,
        &WARP_MC_CHUNK_TAIL,
    )
    .expect("ordinary Warp4 PTX signature");
    let opt00_warp_sig = verify_ptx_entry_signature(
        &ptx_text,
        "fd_vina_mc_chunk_warp_opt00_f32",
        WARP_MC_CHUNK_POINTERS,
        &WARP_MC_CHUNK_TAIL,
    )
    .expect("OPT00 normal Warp4 PTX signature");
    assert_eq!(ordinary_warp_sig.len(), 32);
    assert_eq!(opt00_warp_sig.len(), 32);
    assert_eq!(opt00_warp_sig, ordinary_warp_sig);
    assert!(ptx_text.contains("sqrt.rn.f32"));
    assert!(ptx_text.contains("ex2.approx.f32"));

    let ptx_sha = sha256_hex(&ptx_bytes);
    let source_files = [
        ".cargo/config.toml",
        "Cargo.lock",
        "Cargo.toml",
        "rust-toolchain.toml",
        "src/abi.rs",
        "src/ad4.rs",
        "src/ad4_abi.rs",
        "src/first_order.rs",
        "src/neighbor_abi.rs",
        "src/lib.rs",
        "src/population.rs",
        "src/population_accepted.rs",
        "src/population_bank_device.rs",
        "src/population_csa.rs",
        "src/population_csa_moves.rs",
        "src/population_lga.rs",
        "src/population_lga_geometry.rs",
        "src/population_lga_moves.rs",
        "src/population_lga_prepare.rs",
        "src/population_lga_settle.rs",
        "src/population_lga_update.rs",
        "src/population_lga_update_device.rs",
        "src/population_lga_value.rs",
        "src/population_prepare.rs",
        "src/population_rng.rs",
        "src/population_settle.rs",
        "src/population_solve.rs",
        "src/population_work.rs",
        "src/shortlist.rs",
        "src/steric_exchange.rs",
        "src/vina127.rs",
        "src/vina127_abi.rs",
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
    for (name, value) in [
        ("FD_PAIR_OK", FD_PAIR_OK),
        ("FD_PAIR_SINGULAR", FD_PAIR_SINGULAR),
        ("FD_PAIR_NONFINITE", 2),
    ] {
        assert!(abi_rs.contains(&format!("pub const {name}: u32 = {value};")));
    }
}

#[test]
fn warp_opt00_signature_check_rejects_mutated_tail_type_and_count() {
    let ptx_text = fs::read_to_string(repo_root().join("kernels/rust-ptx/fd_cuda_kernels.ptx"))
        .expect("read Rust PTX");
    let entry = "fd_vina_mc_chunk_warp_opt00_f32";
    let header_start = ptx_text
        .find(&format!(".visible .entry {entry}("))
        .expect("OPT00 Warp4 entry");
    let header_end = header_start
        + ptx_text[header_start..]
            .find(')')
            .expect("OPT00 Warp4 parameter close")
        + 1;
    let header = &ptx_text[header_start..header_end];

    assert!(
        verify_ptx_entry_signature(header, entry, WARP_MC_CHUNK_POINTERS, &WARP_MC_CHUNK_TAIL)
            .is_ok()
    );

    let mutated_ptr_tail = header.replacen(
        ".param .u64 .ptr .align 1 fd_vina_mc_chunk_warp_opt00_f32_param_31",
        ".param .u32 fd_vina_mc_chunk_warp_opt00_f32_param_31",
        1,
    );
    assert_ne!(mutated_ptr_tail, header);
    assert!(verify_ptx_entry_signature(
        &mutated_ptr_tail,
        entry,
        WARP_MC_CHUNK_POINTERS,
        &WARP_MC_CHUNK_TAIL,
    )
    .is_err());

    let mutated_scalar_tail = header.replacen(
        ".param .u32 fd_vina_mc_chunk_warp_opt00_f32_param_26,",
        ".param .u64 fd_vina_mc_chunk_warp_opt00_f32_param_26,",
        1,
    );
    assert_ne!(mutated_scalar_tail, header);
    assert!(verify_ptx_entry_signature(
        &mutated_scalar_tail,
        entry,
        WARP_MC_CHUNK_POINTERS,
        &WARP_MC_CHUNK_TAIL,
    )
    .is_err());

    let mutated_short = header.replacen(
        ",\n\t.param .u64 .ptr .align 1 fd_vina_mc_chunk_warp_opt00_f32_param_31",
        "",
        1,
    );
    assert_ne!(mutated_short, header);
    assert!(verify_ptx_entry_signature(
        &mutated_short,
        entry,
        WARP_MC_CHUNK_POINTERS,
        &WARP_MC_CHUNK_TAIL,
    )
    .is_err());

    let mutated_extra = header.replacen(
        "fd_vina_mc_chunk_warp_opt00_f32_param_31\n)",
        "fd_vina_mc_chunk_warp_opt00_f32_param_31,\n\t.param .u32 fd_vina_mc_chunk_warp_opt00_f32_param_32\n)",
        1,
    );
    assert_ne!(mutated_extra, header);
    assert!(verify_ptx_entry_signature(
        &mutated_extra,
        entry,
        WARP_MC_CHUNK_POINTERS,
        &WARP_MC_CHUNK_TAIL,
    )
    .is_err());
}

#[test]
fn rust_ptx_fp64_is_limited_to_grid_build_population_reference_and_cold_angles() {
    let ptx = fs::read_to_string(repo_root().join("kernels/rust-ptx/fd_cuda_kernels.ptx"))
        .expect("read Rust PTX");
    let mut allow_fp64 = false;
    for (line_index, line) in ptx.lines().enumerate() {
        let line = line.trim_start();
        if let Some(entry) = line.strip_prefix(".visible .entry ") {
            allow_fp64 = entry.starts_with("fd_population_diversity_f64(")
                || entry.starts_with("fd_vina_steric_exchange_f32(")
                || entry.starts_with("fd_vina127_chain_f64(")
                || entry.starts_with("fd_vina127_coop_f64(")
                || entry.starts_with("fd_population_csa_bank_update_f64(")
                || entry.starts_with("fd_population_csa_prepare_accepted_f64(")
                || entry.starts_with("fd_population_csa_prepare_round_f32(")
                || entry.starts_with("fd_population_lga_prepare_generation_f32(")
                || entry.starts_with("fd_population_lga_replay_accepted_f32(")
                || entry.starts_with("fd_population_lga_update_opt00(")
                || entry.starts_with("fd_vina_build_grid_f32(")
                || entry.starts_with("fd_vina_build_grid_checked_f32(");
        } else if line.starts_with(".func ") {
            // Out-of-range angle fallbacks and CPU-reference search and ranking math.
            allow_fp64 = line.contains(" fd_cuda_kernels__vina127__")
                || line.contains(" fd_cuda_kernels__local_opt__wrap_angle_pi_f32_cold(")
                || line.contains(" fd_cuda_kernels__local_opt__sincos_f32_cold(")
                || line.contains(" fd_cuda_kernels__population_csa__bank_offer(")
                || line
                    .contains(" fd_cuda_kernels__population_csa_moves__CsaStreams__plan_parents(")
                || line.contains(" fd_cuda_kernels__population_prepare__apply_move(")
                || line.contains(" fd_cuda_kernels__population_lga_prepare__Inputs__")
                || line.contains("fd_cuda_kernels21population_lga_update")
                || line.contains("fd_cuda_kernels28population_lga_update_device");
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

fn verify_batch_against_cpu(
    label: &str,
    left: &[FdAtomSiteF32],
    right: &[FdAtomSiteF32],
    weights: FdVinaWeightsF32,
) {
    let gpu = evaluate_pair_batch_gpu(0, left, right, weights).expect("evaluate CUDA pairs");
    assert_eq!(gpu.timing.ptx_source, "rust-bundled");
    assert_eq!(gpu.outputs.len(), left.len());

    // The standalone pair kernel uses Vina shapes with caller-supplied weights.
    let mut scorer = VinaPairScorer::vina();
    scorer.weights = VinaWeights {
        gauss1: f64::from(weights.gauss1),
        gauss2: f64::from(weights.gauss2),
        repulsion: f64::from(weights.repulsion),
        hydrophobic: f64::from(weights.hydrophobic),
        hydrogen_bond: f64::from(weights.hydrogen_bond),
    };
    assert_eq!(f64::from(weights.cutoff), VinaPairScorer::CUTOFF_ANGSTROM);

    for (idx, ((&a, &b), out)) in left.iter().zip(right).zip(&gpu.outputs).enumerate() {
        assert_eq!(out._pad, 0, "{label} non-zero padding at {idx}");
        let actual = [out.energy, out.grad_x, out.grad_y, out.grad_z];
        match scorer.evaluate(&to_scoring_site(a), &to_scoring_site(b)) {
            Ok(ev) => {
                assert_eq!(out.status, FD_PAIR_OK, "{label} pair {idx}");
                let g = ev.gradient_left;
                for (actual, expected) in actual.into_iter().zip([ev.energy, g.x, g.y, g.z]) {
                    assert!(
                        (f64::from(actual) - expected).abs() < 1e-4,
                        "{label} pair {idx}: CUDA {actual} vs CPU {expected}"
                    );
                }
                if ev.terms == Default::default() {
                    assert_eq!(actual, [0.0; 4], "{label} cutoff pair {idx}");
                }
            }
            Err(EvalError::SingularGeometry(_)) => {
                assert_eq!(out.status, FD_PAIR_SINGULAR, "{label} pair {idx}");
                assert_eq!(actual, [0.0; 4], "{label} singular pair {idx}");
            }
            Err(error) => panic!("{label} pair {idx}: unexpected CPU error {error}"),
        }
    }
}

#[test]
fn pair_api_aliases_reject_nonfinite_inputs_before_device_access() {
    let weights = CudaScoringProfile::Vina.default_weights();
    let invalid = [atom(f32::INFINITY, 0.0, 0.0, 1.5, 0)];
    let valid = [atom(0.0, 0.0, 0.0, 1.5, 0)];
    for evaluate in [evaluate_pair_batch_gpu, evaluate_pair_batch_rust_gpu] {
        assert!(matches!(
            evaluate(0, &invalid, &valid, weights),
            Err(CudaError::InvalidInput(
                "coordinates must be finite and radii finite and positive"
            ))
        ));
    }
}

#[test]
#[ignore = "requires live NVIDIA GPU and libcuda.so.1"]
fn live_cuda_pair_matches_cpu_fp64() {
    let devices = probe_cuda_devices().expect("probe CUDA devices");
    let dev = &devices[0];
    println!(
        "GPU[0]: {} (CC {}.{}, driver={})",
        dev.name, dev.compute_major, dev.compute_minor, dev.driver_version
    );

    let vina_w = CudaScoringProfile::Vina.default_weights();
    // Both inputs are finite, but their difference overflows in device arithmetic.
    let overflow_left = [atom(f32::MAX, 0.0, 0.0, 1.5, 0)];
    let overflow_right = [atom(-f32::MAX, 0.0, 0.0, 1.5, 0)];
    for evaluate in [evaluate_pair_batch_gpu, evaluate_pair_batch_rust_gpu] {
        assert!(matches!(
            evaluate(0, &overflow_left, &overflow_right, vina_w),
            Err(CudaError::InvalidInput("nonfinite pair output"))
        ));
    }

    let vinardo_w = CudaScoringProfile::Vinardo.default_weights();
    for (gpu, profile) in [
        (vina_w, ScoringProfileId::Vina),
        (vinardo_w, ScoringProfileId::Vinardo),
    ] {
        let cpu = VinaPairScorer::for_profile(profile).weights;
        assert_eq!(
            [
                gpu.gauss1,
                gpu.gauss2,
                gpu.repulsion,
                gpu.hydrophobic,
                gpu.hydrogen_bond
            ],
            [
                cpu.gauss1,
                cpu.gauss2,
                cpu.repulsion,
                cpu.hydrophobic,
                cpu.hydrogen_bond
            ]
            .map(|value| value as f32),
        );
    }

    // 259 pairs include coincidence, exact cutoff, ramps, overlaps and a partial block.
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
    verify_batch_against_cpu("vina_259_batch", &left, &right, vina_w);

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
        ("xs_361_vinardo_weights_via_vina_kernel", vinardo_w),
        ("xs_361_custom_scaled_weights", custom_w),
    ] {
        verify_batch_against_cpu(label, &xs_left, &xs_right, w);
    }
}
