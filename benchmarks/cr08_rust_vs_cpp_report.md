# CR-08 Blackwell CUDA C++ vs Rust (`cuda-oxide`) Benchmark Report

Status: measured on clean commit `95da7a6` (branched from `main` @ `386b117`) on one live NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition GPU (CC 12.0, driver `580.178.04`, CUDA Driver API `13000`) across 48 paired runs (`4 complexes x 3 seeds x 2 scoring profiles x 2 optimizers`), plus supplementary `GpuMcWorkspace::new_rust` device-resident MC timings and a `--local-evals 1,2,4,8,16` agreement probe. Raw data and provenance: [`cr08_manifest.json`](cr08_manifest.json). Harness: [`crates/fd-cuda/examples/cr08_rust_vs_cpp_bench.rs`](../crates/fd-cuda/examples/cr08_rust_vs_cpp_bench.rs).

## Provenance & Build

| Artifact / Tool | Value |
|---|---|
| Measured git revision | `95da7a6` (`dirty_worktree: false`, base `main` @ `386b117`) |
| Host Rust toolchain | `rustc 1.85.1 (4eb161250 2025-03-15)` |
| Device PTX builder | `cargo-oxide 0.5.0` (`cuda-rust` commit `32b93c104dc6e6445a9884f8e16f4862f2da951f`, device `rustc 1.99.1 (58cf8f9c3 2026-10-13)`) |
| PTX target | `.version 7.0`, `.target sm_75` (12 exported `.entry` points in [`kernels/rust-ptx/manifest.json`](../kernels/rust-ptx/manifest.json)) |
| `kernels/rust-ptx/fd_cuda_kernels.ptx` SHA-256 | `9d0ab81d5fdda2aa43992e095315b10545c52a813e215d2ffb03015257b29120` (reproducible across consecutive builds) |
| `device/fd-cuda-kernels` `source_sha256` | `8487d5d1bea2b2c94624bf29c1327e8a2093caab78a81283c86ba00693472a8a` |

## Matched Host-MC Comparison (8 chains x 16 MC steps x 128 local evaluations, 0.375 A grid)

### Baseline (`main` @ `386b117`) vs Wave O6 (`95da7a6`, PTX `9d0ab81d`)

| Scoring | Optimizer | Baseline Geomean (`cpp/rust`) | Wave O6 Geomean (`cpp/rust`) | Wave O6 Median (`cpp/rust`) | Max abs `top1` dE | Max paired `local_opt dE` | `success@2A` (`cpp` / `rust`) |
|---|---|---:|---:|---:|---:|---:|---|
| `vina` | `opt00` | 1.265x | **1.327x** | **1.325x** | 2.4894 | 68.88 | 5/12 vs 7/12 |
| `vina` | `opt01` | 0.962x | **1.037x** | **1.032x** | 5.1823 | 45.79 | 6/12 vs 3/12 |
| `vinardo` | `opt00` | 1.229x | **1.299x** | **1.338x** | 1.8324 | 76.69 | 4/12 vs 3/12 |
| `vinardo` | `opt01` | 0.987x | **1.073x** | **1.088x** | 2.8324 | 148.29 | 4/12 vs 6/12 |

> Note: `cpp/rust > 1.0x` means the Rust host-MC path finished in less wall time than C++ bundled PTX. `success@2A` counts direct receptor-frame heavy-atom RMSD `<= 2.0 A` against `crystal_ligand_heavy.json`. Across all 48 runs recorded in [`cr08_manifest.json`](cr08_manifest.json), total `success@2A` is `19/48` (Rust) vs `19/48` (C++).

### Grid Build & Atomic Readback (P3: Lattice-Extent Receptor Culling + 4-byte `nonfinite_flag`)

Measured in the same 48-run sweep recorded in [`cr08_manifest.json`](cr08_manifest.json) (showing `opt00` grid-build stage times; `opt01` grid-build measurements are recorded alongside in `sweeps` and match within ~0.3 ms):

| Profile | Complex | C++ Kernel (ms) | Rust Kernel (ms) | Speedup | C++ DtoH (ms) | Rust 4B Atomic DtoH (ms) |
|---|---|---:|---:|---:|---:|---:|
| `vina` | `3ptb` | 136.30 | 98.94 | **1.38x** | 4.015 | **0.018** |
| `vina` | `1stp` | 142.91 | 81.91 | **1.74x** | 1.876 | **0.025** |
| `vina` | `1hsg` | 138.52 | 99.68 | **1.39x** | 2.592 | **0.030** |
| `vina` | `10gs` | 234.95 | 95.23 | **2.47x** | 1.832 | **0.026** |
| `vinardo` | `3ptb` | 127.59 | 80.33 | **1.59x** | 3.783 | **0.028** |
| `vinardo` | `1stp` | 135.26 | 65.34 | **2.07x** | 2.260 | **0.034** |
| `vinardo` | `1hsg` | 130.29 | 82.23 | **1.58x** | 2.530 | **0.030** |
| `vinardo` | `10gs` | 227.45 | 79.54 | **2.86x** | 2.250 | **0.011** |

### Exploratory `expf` vs `ex2.approx.f32` Accuracy & Wall-Time Ablation

All variants below keep pure-FP32 Cody-Waite/minimax `sincos_f32` and FP32 `wrap_angle_pi_f32` (0 `.f64` ops in hot local-opt/MC PTX paths; `f64` retained only in `#[inline(never)]` cold fallbacks for `|x| > 105_615` / `|angle| > 12_800`). Earlier ablations were measured prior to final doc cleanup on the same `lib.rs` kernel math; the final `95da7a6` configuration is backed by [`cr08_manifest.json`](cr08_manifest.json):

| `exp_f32_ptx` variant | `vina opt00` Geomean | `vina opt01` Geomean | `vinardo opt00` Geomean | `vinardo opt01` Geomean | `cuda_rust_cr05_local_opt` (`Opt00` max vs C++) | `cuda_rust_cr06_coop_opt` (`1hsg/Opt00 b=16` mean diff) |
|---|---:|---:|---:|---:|---|---|
| Unreduced `ex2.approx.f32(x * LOG2_E)` | 1.357x | 1.068x | 1.319x | 1.101x | **FAIL** (`0.267 > 0.25`) | not run |
| Chebyshev degree-7 `expf` + 2 branches | 1.245x | 0.970x | not run | not run | **FAIL** (`0.260–0.261 > 0.25`) | PASS (`0.0967 < 0.1`) |
| 4-branch `LOG2_E_HI+LO + ex2.approx.f32` | 1.214x | 0.934x | 1.263x | 1.019x | PASS (`0.1126 < 0.25`) | **FAIL** (`0.1268 > 0.1`, before `vec_dot_warp` fix) |
| **Branchless `LOG2_E_HI+LO + ex2.approx.f32` + `run_lbfgs_thread::<false>` + sequential `vec_dot_warp`** (`95da7a6`, PTX `9d0ab81d`) | **1.327x** | **1.037x** | **1.299x** | **1.073x** | **PASS (`0.1126 < 0.25`)** | **PASS (`0.0762 < 0.1`)** |

## Supplementary Unmatched Resident-MC Timings (`GpuMcWorkspace::new_rust`)

These runs use the same receptor grid and `17k`-scale evaluation budget but are **not** a like-for-like isolation of host round-trip overhead: host MC runs `ThreadPerPose` local optimization, maintains a host `CandidateArchive`, and evaluates direct RMSD, whereas `rust_mc_chunk` runs cooperative `WarpPerPose` inside `fd_vina_mc_chunk_f32` (`mc.rs`), seeds chain RNG via `derive_chain_rng_seed`, omits host archive/RMSD tracking, and uses distinct initial poses.

| Scoring | Optimizer | Runs | Median `rust.wall_ms / mc_chunk.wall_ms` | `3ptb` `mc_chunk` range (ms) | `1hsg` `mc_chunk` range (ms) |
|---|---|---:|---:|---:|---:|
| `vina` | `opt00` | 12 | **2.466x** | 41.83–43.10 | 814.96–835.63 |
| `vina` | `opt01` | 12 | **2.667x** | 49.67–50.04 | 862.76–910.76 |
| `vinardo` | `opt00` | 12 | **2.380x** | 41.31–43.77 | 782.32–849.69 |
| `vinardo` | `opt01` | 12 | **2.479x** | 49.32–51.34 | 803.25–849.86 |

## Agreement, Diagnostics, and CR-08 Verdict

- **Grid evaluation parity (Vina, 24 runs):** Direct 8-pose grid energy evaluation between C++ and Rust PTX agreed to `0.000` on `3ptb` and `1stp`, and `<= 1.221e-4` on `1hsg` and `10gs`. (`cr08_rust_vs_cpp_bench` skips `grid_eval` on Vinardo.)
- **Near-crystal parity (`cuda_rust_cr05_local_opt`) & Cooperative Warp (`cuda_rust_cr06_coop_opt`):**
  - `cr05` (`3ptb`, 32 poses): 3-step `Opt00Bfgs` agrees to `max|E_rust-E_cpp|=2.384e-6`, `max_rmsd_cpp=1.458e-6 A`, `cpp_ms=0.897`, `rust_ms=0.474`; 150-iter passes all four variants (`Opt00` `0.1126`, `Opt01` `0.0819`, `Opt02` `0.0679`, `Opt03` `3.071e-4`).
  - `cr06` (`3ptb` & `1hsg`, `batch=16, 256`): all 3-step and full convergence checks pass (`1hsg batch=256 Opt00Bfgs` `6.81x` faster than C++ thread at `mean_thread=-19.3447` vs `mean_warp=-19.3436`; `Opt01Lbfgs` `3.29x` faster at `-20.4456` vs `-20.4604`; `3ptb batch=16/256 Opt01Lbfgs` `2.95x` / `2.75x`).
- **Colliding random-start trajectory divergence (observed evaluation-cap behavior & hypothesis):** Recorded in `local_evals_probe` of [`cr08_manifest.json`](cr08_manifest.json) (`3ptb,1stp s42`, `vina opt00`, `--local-evals 1,2,4,8,16`), `local_evals=1,2,4,8` showed `local_opt dE = 0.000` on both complexes (`grid_eval dE = 0.000`), while `mc` top-1 scores matched at `le=1,2,4` and diverged at `le=8` on `1stp` (`-3.6106` vs `-3.2056`) and at `le=16` on `3ptb` (`local_opt dE = 7.629e-6`, `top1` `-3.8125` vs `-4.1051`, growing up to `148.29 kcal/mol` on unconstrained 128-eval runs). Because `agreement_check` logs only final energy/pose deltas without intermediate gradients, Armijo decisions, or curvature resets, it remains a **hypothesis** that small FP32 rounding differences on colliding starts cross an Armijo or curvature-reset boundary between `8` and `16` evaluations.
- **Honest CR-08 verdict:** Wave O6 closes both the FP64 stall and grid-readback regressions: Rust PTX (`--cuda-kernels rust`) now finishes in less wall time than CUDA C++ bundled PTX across all four host-MC sweeps (`1.037x–1.327x` geomean, `1.032x–1.338x` median), ties `19/48` `success@2A`, speeds grid build up `1.38x–2.86x` (`0.011–0.034 ms` atomic readback), and passes `cr01`, `cr02`, `cr05`, `cr06`, `cr07`, and `dock_real_pdb`. Retain CUDA C++ (`cpp`) as the validated default until broader target diversity, Compute Sanitizer checks, and `D-015` licensing are resolved before full CR-08 cutover.

## Reproduce

```bash
export CARGO_TARGET_DIR=/tmp/fd-target-o6
export PYTHONDONTWRITEBYTECODE=1
for pair in "vina opt00" "vina opt01" "vinardo opt00" "vinardo opt01"; do
  set -- $pair
  flock /tmp/fd-gpu-bench.lock cargo run --release --locked --offline -p fd-cuda --example cr08_rust_vs_cpp_bench -- \
    --cases 3ptb,1stp,1hsg,10gs --seeds 42,43,44 --scoring "$1" --optimizer "$2" --include-mc-chunk \
    --json "/tmp/cr08_${1}_${2}.json"
done
```
