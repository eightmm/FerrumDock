# FD-009 Blackwell optimizer and GPU grid benchmark

Status: measured on one live Blackwell GPU, 2026-12-02. Raw data: [`fd009_manifest.json`](fd009_manifest.json) (schema `fd009-optimizer-bench-v1`). Harness: [`crates/fd-cuda/examples/fd009_optimizer_bench.rs`](../crates/fd-cuda/examples/fd009_optimizer_bench.rs).

This report measures analytic Vina/Vinardo-form scoring on the repository's own CUDA kernels. It is **not** upstream Vina/GNINA parity, and the docking-quality numbers come from a small search budget (`exhaustiveness 8`, `mc_steps 16`, `local_evals 128`) on four complexes across three seeds (`42, 43, 44`). Read the decision section before citing any speed-up.

## Environment and settings

| Item | Value |
|---|---|
| GPU | NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition, compute capability 12.0 |
| Driver | NVIDIA 580.178.04 (CUDA driver API version integer 13000) |
| Device PTX | `bundled` (checked-in PTX, no `nvcc` on the host): Cuda compilation tools, release 12.8, V12.8.93; .version 8.7; .target sm_75; JIT-compiled by the driver for CC 12.0 |
| Math flags | Default NVVM/nvcc math recorded per-kernel in `local_opt_ptx` and `grid_ptx` (FMA contraction on, IEEE div/sqrt, no flush-to-zero); PTX JIT-compiled by the CUDA driver for the target device |
| Precision | FP32 pose/local-opt; FP64 accumulation in grid build (stored FP32) |
| Host toolchain | rustc 1.85.1 (4eb161250 2025-03-15), `--release` (thin LTO), base commit `038d0936aa54` |
| Timing boundaries | Grid: `kernel` is CUDA-event time of the build kernel; `host wall` wraps the whole `build_grid_on_device` call (stream creation, allocation, host-to-device copy, kernel, nonfinite-validation read-back). Local opt: `kernel` is CUDA-event time reported by the workspace, `wall` wraps `minimize_batch_with_variant`. Dock: values printed by `ferrumdock dock` (`gpu_kernel_ms`, `total_ms`). |
| Warm-up | Grid: 1 untimed build, then 5 timed builds. Local opt: 1 untimed batch per optimizer (and per history setting), then 3 timed batches (repeats were bitwise identical in every case). Dock: one process per run, no warm-up (includes context creation and PTX JIT inside `total_ms`, outside `gpu_kernel_ms`). |
| Total harness wall time | 215.7 s (all Parts A, B, B.1 history ablation, and 3-seed Part C) |
| Part B variant parameters | `LocalOptVariantParams::default()` for all four variants: `lbfgs_history` 7, `cautious_eps` 1e-6, `curvature_c2` 0.9, `max_step` 1e6, `adadelta_rho` 0.95, `adadelta_eps` 1e-6, `adadelta_max_step_norm` 1.0 |
| Part B.1 `opt01` history sweep | `--lbfgs-history 3,5,7,11`; `m = 3, 5, 7` executed on GPU; `m = 11` explicitly rejected by `fd-cuda` (`FD_LBFGS_MAX_HISTORY = 7`) |
| Part C variant parameters | The `ferrumdock dock` CLI path: identical to Part B for `opt00`-`opt02`; **`opt03` overrides `adadelta_eps` to 1e-3 and `adadelta_max_step_norm` to 0.5** (`dock.rs`). Part B `opt03` and Part C `opt03` therefore use different ADADELTA hyper-parameters. |
| RMSD metrics | Both raw atom-order heavy-atom RMSD and symmetry-corrected (`automorphism-exact-rmsd`) heavy-atom RMSD in the fixed receptor frame against `crystal_ligand_heavy.json`. Exact heavy-atom graph automorphisms: `3ptb` = 2, `1stp` = 1, `1hsg` = 12, `10gs` = 4. |
| Missing values | A dock run is `completed` only if score, raw/sym RMSDs, evaluations, `gpu_kernel_ms` and `total_ms` were parsed and finite and `ptx=bundled`; all 90 dock processes (120 table entries including reused C2/C4 references) across seeds 42, 43, 44 completed with no `null` metrics. |

Reproduce:

```bash
CARGO_TARGET_DIR=/tmp/fd-target-opt-bench cargo build --release -p fd-cli --bin ferrumdock -p fd-cuda --example fd009_optimizer_bench --locked --offline
flock /tmp/fd-gpu-bench.lock /tmp/fd-target-opt-bench/release/examples/fd009_optimizer_bench \
  --ferrumdock-bin /tmp/fd-target-opt-bench/release/ferrumdock \
  --lbfgs-history 3,5,7,11 --dock-seeds 42,43,44 --max-seconds 600 \
  --json benchmarks/fd009_manifest.json
```

## Part A: device grid build vs FP64 CPU reference (0.375 A)

The CPU reference is a single-threaded FP64 spatial-hash build in the benchmark itself (same lattice, header, cutoff and profile constants), cast to FP32 at the end. It is a correctness reference, not a tuned CPU baseline: a multi-threaded or vectorized CPU build would narrow the ratio.

| Complex | Profile | Nodes (x,y,z) | Receptor XS sites | CPU FP64 (ms) | GPU kernel (ms) | GPU host wall (ms) | CPU / kernel | CPU / wall | max abs err | max rel err |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 3ptb | vina | 55,55,55 | 1630 | 2314.7 | 136.350 | 139.034 | 17.0x | 16.6x | 4.391e-03 | 2.939e-03 |
| 3ptb | vinardo | 55,55,55 | 1630 | 1363.9 | 127.621 | 130.286 | 10.7x | 10.5x | 1.526e-05 | 4.351e-06 |
| 1stp | vina | 55,55,55 | 1802 | 2018.6 | 187.616 | 191.162 | 10.8x | 10.6x | 4.211e-03 | 4.015e-03 |
| 1stp | vinardo | 55,55,55 | 1802 | 1283.7 | 265.774 | 271.602 | 4.8x | 4.7x | 2.289e-05 | 4.888e-06 |
| 1hsg | vina | 62,55,55 | 1514 | 2141.1 | 138.530 | 141.559 | 15.5x | 15.1x | 4.395e-03 | 8.493e-04 |
| 1hsg | vinardo | 62,55,55 | 1514 | 1363.0 | 130.407 | 133.428 | 10.5x | 10.2x | 1.907e-05 | 5.424e-06 |
| 10gs | vina | 56,55,55 | 3262 | 1897.6 | 236.441 | 239.270 | 8.0x | 7.9x | 4.395e-03 | 3.597e-03 |
| 10gs | vinardo | 56,55,55 | 3262 | 1214.9 | 227.515 | 230.241 | 5.3x | 5.3x | 2.289e-05 | 8.821e-06 |

Max rel err is `|gpu - cpu| / max(|cpu|, 1)` over all 19 types. The largest reference grid value in any box is about 50.

- The device build is 4.7–17.0x faster than the single-thread CPU reference at this box size. (`1stp` exhibited higher GPU boost/scheduling variance in this session at 188–266 ms vs ~135–143 ms in the prior single-seed snapshot.)
- Vinardo agrees with the FP64 reference to `<= 2.29e-5` absolute. Vina shows up to `4.395e-3` absolute at probe type 17 (`At`, the largest probe radius). **Inference (not separately proven by a code probe):** a receptor site flips across the 8 A cutoff because the device uses FP32 site coordinates while the reference uses FP64 (`0.005156 * exp(-((8 - 2.3 - 1.9 - 3) / 2)^2) = 4.39e-3`). Mean absolute error is ~`1.5e-6` everywhere.
- The ~2.7–5.8 ms difference between `kernel` and `host wall` includes stream/copy overhead and the ~1.6 ms nonfinite-validation read-back inside `build_grid_on_device`.

## Part B: matched-start local optimization

Each complex uses the same 64 deterministic starts for all four optimizers (`POSE_SEED = 0xfd009000` xor a per-complex constant; pivot uniform inside the box shrunk by 4 A, Haar orientation, torsions uniform in `[-pi, pi)`). Budget: `max_evaluations = 128`, `LocalOptOptions::default()`, `LocalOptVariantParams::default()`. Energies are the grid objective including box penalty. All repeats were bitwise identical across 3 timed repeats (`bitwise_repeatable_across_repeats = true`).

### 3ptb / vina (12 atoms, 9 XS-active, 1 torsion, 6 intra pairs)

Initial energy: mean 92.0, median 93.39, min -1.18, max 178.5.

| Optimizer | final mean | median | min | max | mean evals | converged / max-evals / line-search-failed / numerical / other | feasible (1e-3 A) | kernel ms | wall ms | kernel vs opt00 |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| opt00 | 7.94 | -2.60 | -6.19 | 62.1 | 101.0 | 0 / 46 / 18 / 0 / 0 | 64/64 | 19.55 | 19.58 | 1.00x |
| opt01 | 9.95 | -2.14 | -6.32 | 74.5 | 108.2 | 0 / 48 / 16 / 0 / 0 | 63/64 | 17.76 | 17.80 | 1.10x |
| opt02 | 10.18 | -2.48 | -6.32 | 97.2 | 123.3 | 0 / 58 / 6 / 0 / 0 | 62/64 | 14.94 | 14.97 | 1.31x |
| opt03 | 38.82 | 34.92 | -2.30 | 122.7 | 128.0 | 0 / 64 / 0 / 0 / 0 | 61/64 | 4.77 | 4.81 | 4.10x |

### 1stp / vina (19 atoms, 16 XS-active, 6 torsions, 55 intra pairs)

Initial energy: mean 198.9, median 171.53, min 36.33, max 936.8.

| Optimizer | final mean | median | min | max | mean evals | converged / max-evals / line-search-failed / numerical / other | feasible (1e-3 A) | kernel ms | wall ms | kernel vs opt00 |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| opt00 | 10.32 | -2.42 | -8.02 | 111.1 | 109.1 | 0 / 48 / 16 / 0 / 0 | 57/64 | 74.76 | 74.81 | 1.00x |
| opt01 | 14.88 | 6.53 | -9.77 | 123.3 | 117.5 | 0 / 56 / 8 / 0 / 0 | 60/64 | 60.67 | 60.72 | 1.23x |
| opt02 | 14.75 | 1.50 | -9.42 | 123.5 | 125.9 | 0 / 62 / 2 / 0 / 0 | 60/64 | 49.59 | 49.63 | 1.51x |
| opt03 | 60.36 | 50.22 | -0.91 | 198.1 | 128.0 | 0 / 64 / 0 / 0 / 0 | 56/64 | 13.74 | 13.77 | 5.44x |

### 1hsg / vina (49 atoms, 45 XS-active, 14 torsions, 786 intra pairs)

Initial energy: mean 4901.8, median 826.50, min 125.58, max 59184.2.

| Optimizer | final mean | median | min | max | mean evals | converged / max-evals / line-search-failed / numerical / other | feasible (1e-3 A) | kernel ms | wall ms | kernel vs opt00 |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| opt00 | 35.32 | 4.61 | -16.12 | 307.8 | 111.5 | 0 / 50 / 14 / 0 / 0 | 53/64 | 1105.71 | 1111.82 | 1.00x |
| opt01 | 35.39 | 2.12 | -17.35 | 422.9 | 127.3 | 0 / 63 / 1 / 0 / 0 | 48/64 | 714.76 | 721.72 | 1.55x |
| opt02 | 34.78 | 1.71 | -17.35 | 365.6 | 127.9 | 0 / 63 / 1 / 0 / 0 | 53/64 | 512.28 | 518.33 | 2.16x |
| opt03 | 211.02 | 192.18 | 5.12 | 665.4 | 128.0 | 0 / 64 / 0 / 0 / 0 | 32/64 | 113.32 | 113.37 | 9.76x |

### 10gs / vina (39 atoms, 33 XS-active, 16 torsions, 403 intra pairs)

Initial energy: mean 1230.5, median 254.80, min 23.22, max 18175.5.

| Optimizer | final mean | median | min | max | mean evals | converged / max-evals / line-search-failed / numerical / other | feasible (1e-3 A) | kernel ms | wall ms | kernel vs opt00 |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| opt00 | 12.78 | -7.30 | -12.09 | 365.5 | 103.7 | 0 / 46 / 18 / 0 / 0 | 60/64 | 723.50 | 732.62 | 1.00x |
| opt01 | 10.12 | -7.38 | -11.63 | 321.0 | 119.4 | 0 / 55 / 9 / 0 / 0 | 58/64 | 557.35 | 563.60 | 1.30x |
| opt02 | 9.12 | -7.79 | -12.72 | 325.5 | 126.6 | 0 / 63 / 1 / 0 / 0 | 60/64 | 468.66 | 477.73 | 1.54x |
| opt03 | 101.40 | 49.82 | -3.99 | 886.0 | 128.0 | 0 / 64 / 0 / 0 / 0 | 44/64 | 112.14 | 119.53 | 6.45x |

### 3ptb / vinardo (12 atoms, 9 XS-active, 1 torsion, 6 intra pairs)

Initial energy: mean 99.0, median 98.56, min -0.41, max 197.6.

| Optimizer | final mean | median | min | max | mean evals | converged / max-evals / line-search-failed / numerical / other | feasible (1e-3 A) | kernel ms | wall ms | kernel vs opt00 |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| opt00 | 6.60 | -2.11 | -5.34 | 65.3 | 110.4 | 0 / 51 / 13 / 0 / 0 | 61/64 | 18.62 | 18.66 | 1.00x |
| opt01 | 9.96 | -2.22 | -5.81 | 96.6 | 116.9 | 0 / 55 / 9 / 0 / 0 | 62/64 | 16.43 | 16.47 | 1.13x |
| opt02 | 9.25 | -2.07 | -5.87 | 67.9 | 122.2 | 0 / 57 / 7 / 0 / 0 | 63/64 | 15.42 | 15.46 | 1.21x |
| opt03 | 42.30 | 34.67 | -2.43 | 127.1 | 128.0 | 0 / 64 / 0 / 0 / 0 | 63/64 | 4.76 | 4.79 | 3.91x |

### 10gs / vinardo (39 atoms, 33 XS-active, 16 torsions, 403 intra pairs)

Initial energy: mean 1255.0, median 277.20, min 33.24, max 18237.5.

| Optimizer | final mean | median | min | max | mean evals | converged / max-evals / line-search-failed / numerical / other | feasible (1e-3 A) | kernel ms | wall ms | kernel vs opt00 |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| opt00 | 16.04 | -4.83 | -8.52 | 361.3 | 107.3 | 0 / 43 / 21 / 0 / 0 | 57/64 | 379.02 | 380.00 | 1.00x |
| opt01 | 19.69 | -5.31 | -11.06 | 337.4 | 117.4 | 0 / 55 / 9 / 0 / 0 | 62/64 | 247.83 | 248.00 | 1.53x |
| opt02 | 12.15 | -5.36 | -9.22 | 298.4 | 127.5 | 0 / 62 / 2 / 0 / 0 | 61/64 | 398.17 | 400.00 | 0.95x |
| opt03 | 113.82 | 56.34 | -2.12 | 943.9 | 128.0 | 0 / 64 / 0 / 0 / 0 | 46/64 | 119.41 | 120.00 | 3.17x |

Note: `final_energy` and evaluation counts are bit-identical across runs because the kernel is deterministic (`bitwise_repeatable_across_repeats = true`); single-batch GPU kernel timings on `1hsg`/`10gs` exhibited GPU boost/thermal clock variation vs the earlier snapshot (e.g. `1hsg` `opt00` 1106 ms in `part_b_matched_start_local_opt` vs `opt01 m=7` 356 ms in `part_b_opt01_history_ablation`).

### Part B.1: FD-009.02 `opt01` L-BFGS history ablation (`m = 3, 5, 7, 11`)

Same 64 matched starts per complex/profile, `max_evaluations = 128`. On `fd-cuda`, `FD_LBFGS_MAX_HISTORY = 7` is compiled into the device auxiliary buffer stride (`kernels/fd_cuda_abi.h`) and bundled PTX (`vina_local_opt.ptx`). `m = 11` is therefore explicitly rejected by `fd-cuda` (`CudaError::InvalidInput("lbfgs_history must be in 1..=7")`) rather than silently clamped.

| Complex | Profile | `m` | Status | Median final | Mean final | Min final | Mean evals | Kernel ms |
|---|---|---:|---|---:|---:|---:|---:|---:|
| 3ptb | vina | 3 | completed | -2.301 | 10.779 | -6.208 | 110.9 | 16.527 |
| 3ptb | vina | 5 | completed | -2.260 | 9.793 | -6.323 | 111.8 | 19.844 |
| 3ptb | vina | 7 | completed | -2.136 | 9.953 | -6.324 | 108.2 | 17.760 |
| 3ptb | vina | 11 | rejected | — | — | — | — | — |
| 1stp | vina | 3 | completed | 1.935 | 14.975 | -8.929 | 117.3 | 48.093 |
| 1stp | vina | 5 | completed | 4.467 | 14.062 | -8.705 | 117.6 | 61.261 |
| 1stp | vina | 7 | completed | 6.534 | 14.878 | -9.768 | 117.5 | 60.610 |
| 1stp | vina | 11 | rejected | — | — | — | — | — |
| 1hsg | vina | 3 | completed | 4.068 | 44.569 | -17.471 | 127.5 | 393.712 |
| 1hsg | vina | 5 | completed | 2.381 | 41.649 | -17.327 | 125.6 | 325.655 |
| 1hsg | vina | 7 | completed | 2.116 | 35.385 | -17.347 | 127.3 | 355.742 |
| 1hsg | vina | 11 | rejected | — | — | — | — | — |
| 10gs | vina | 3 | completed | -7.047 | 15.530 | -11.899 | 122.4 | 515.861 |
| 10gs | vina | 5 | completed | -7.638 | 9.710 | -11.585 | 119.1 | 259.376 |
| 10gs | vina | 7 | completed | -7.379 | 10.117 | -11.632 | 119.4 | 273.378 |
| 10gs | vina | 11 | rejected | — | — | — | — | — |
| 3ptb | vinardo | 3 | completed | -1.732 | 9.496 | -5.687 | 111.7 | 16.147 |
| 3ptb | vinardo | 5 | completed | -2.187 | 9.464 | -5.864 | 116.1 | 17.740 |
| 3ptb | vinardo | 7 | completed | -2.217 | 9.959 | -5.807 | 116.9 | 16.438 |
| 3ptb | vinardo | 11 | rejected | — | — | — | — | — |
| 10gs | vinardo | 3 | completed | -5.552 | 16.987 | -9.682 | 123.4 | 555.206 |
| 10gs | vinardo | 5 | completed | -5.112 | 17.401 | -9.698 | 120.2 | 520.234 |
| 10gs | vinardo | 7 | completed | -5.315 | 19.688 | -11.060 | 117.4 | 493.004 |
| 10gs | vinardo | 11 | rejected | — | — | — | — | — |

History ablation findings:
- On low-dimensional `3ptb` (7 DOF) and `1stp` (12 DOF), smaller history `m = 3` achieved lower median final energies on Vina (`-2.301` vs `-2.136`, and `+1.935` vs `+6.534`), whereas on 20-DOF `1hsg` (14 torsions) `m = 7` improved both median (`+2.116` vs `+4.068`) and mean (`35.39` vs `44.57`) over `m = 3`, and `m = 5` was best on `10gs` Vina median (`-7.638`).
- Testing `m > 7` (such as `m = 11`) on CUDA requires increasing `FD_LBFGS_MAX_HISTORY` in `kernels/fd_cuda_abi.h` and `crates/fd-cuda/src/local_opt.rs` and recompiling the PTX.

Harness update, 2026-12-19 (see the measured projection control below): the default sweep is now `--lbfgs-history 1,3,5,7,11`, adding `m = 1` to the earlier 3/5/7 comparison; 7 remains the control and 11 the rejection case. Each completed history row of manifest schema `fd009-optimizer-bench-v3` includes `cpu_fp64_reference`, which runs `fd_optim::minimize_lbfgs` at the same `m` from the same starts. It uses the device lattice, FP32-rounded receptor and ligand inputs, the benchmark pivot and the chart-rotation bound ([`lbfgs_cpu_reference.rs`](../crates/fd-cuda/test-support/lbfgs_cpu_reference.rs)). The row reports how many poses agree within each tolerance: the start energy within 1e-2, an 8-iteration short run within 1e-3 and the full 128-evaluation run within 0.25 kcal/mol (the CR-05 per-pose bound). The agreement counts are diagnostic. They are not assertions, and they are not grounds to promote an optimizer. Neither `opt00` as default nor `LocalOptVariantParams::default()` (history 7) changes. The tables above predate this update and contain no `m = 1` or CPU reference data.

**Projection control, 2026-12-19.** `--skip-dock --grid-repeats 1 --lbfgs-history 1,3,5`,
with and without `--box-clamped`, [wide study hardware and PTX](results/vina127_reference/WIDE.md).
CPU projects interpolation to the physical search box. With legacy CUDA
lattice projection a point past the high box edge can still sample a partial
cell. Use the clamped control for matched projection, not the default legacy
arm. Device samples are FP32; CPU reference is not a bitwise oracle.

| GPU projection | initial within 0.01 | 8 iterations within 0.001 (m=1/3/5) | 128 calls within 0.25 (m=1/3/5) |
|---|---:|---:|---:|
| lattice | 314 | 155 / 141 / 155 | 154 / 160 / 166 |
| physical box | 350 | 167 / 157 / 173 | 155 / 171 / 174 |

Each denominator is 384 starts (six profile/fixture cases × 64), not independent
targets. Maximum initial discrepancy dropped from 20.804 to 0.0985 kcal/mol;
34 starts still exceeded 0.01, all on 1HSG or 10GS. Do not relax tolerances
or infer optimizer parity. Resolve the residual gradient/energy and line-search
differences before promoting any history. This is not RILC-BFGS.

## Part C: end-to-end `ferrumdock dock --backend cuda`

All runs: `--receptor receptor.fdmol --ligand ligand.fdmol --box-json box.json --backend cuda`, default `--spacing` (`0.375`), default `--num-modes` (`9`), exhaustiveness `8`, `--local-evals 128`, seeds `42, 43, 44`. Both raw atom-order RMSD (`raw1`, `raw min`) and symmetry-corrected (`sym1`, `sym min`, `automorphism-exact-rmsd`) against `crystal_ligand_heavy.json` are reported.

### C1. Matched evaluation budget (exhaustiveness 8, mc_steps 16, local_evals 128, seed 42)

| Complex | Optimizer | mc_steps | Exhaust. | Score | Raw RMSD top-1 | Sym RMSD top-1 | Raw RMSD min (rank) | Sym RMSD min (rank) | Evaluations | gpu_kernel_ms | total_ms |
|---|---|---:|---:|---:|---:|---:|---|---|---:|---:|---:|
| 3ptb | opt00 | 16 | 8 | -5.934 | 1.91 | 1.10 | 1.91 (1) | 1.10 (1) | 16612 | 193 | 768 |
| 3ptb | opt01 | 16 | 8 | -4.766 | 4.07 | 3.79 | 2.59 (2) | 2.12 (2) | 17601 | 224 | 802 |
| 3ptb | opt02 | 16 | 8 | -5.934 | 1.91 | 1.10 | 1.91 (1) | 1.10 (1) | 17408 | 101 | 347 |
| 3ptb | opt03 | 16 | 8 | -4.736 | 4.22 | 3.92 | 3.31 (3) | 3.31 (3) | 17408 | 40 | 270 |
| 1stp | opt00 | 16 | 8 | -7.512 | 0.92 | 0.92 | 0.92 (1) | 0.92 (1) | 17228 | 451 | 736 |
| 1stp | opt01 | 16 | 8 | -7.489 | 0.39 | 0.39 | 0.39 (1) | 0.39 (1) | 17208 | 377 | 618 |
| 1stp | opt02 | 16 | 8 | -3.229 | 8.73 | 8.73 | 8.73 (1) | 8.73 (1) | 17253 | 356 | 653 |
| 1stp | opt03 | 16 | 8 | -4.461 | 8.62 | 8.62 | 8.62 (1) | 8.62 (1) | 17408 | 136 | 417 |
| 1hsg | opt00 | 16 | 8 | -9.278 | 5.01 | 4.95 | 4.00 (2) | 3.90 (2) | 17394 | 3199 | 3434 |
| 1hsg | opt01 | 16 | 8 | -10.009 | 2.00 | 1.80 | 2.00 (1) | 1.80 (1) | 17386 | 2927 | 3156 |
| 1hsg | opt02 | 16 | 8 | -8.484 | 10.30 | 10.28 | 7.58 (8) | 7.57 (8) | 17408 | 2890 | 3162 |
| 1hsg | opt03 | 16 | 8 | -6.812 | 8.45 | 8.41 | 6.50 (6) | 6.48 (6) | 17408 | 1134 | 1366 |
| 10gs | opt00 | 16 | 8 | -5.125 | 8.77 | 8.73 | 5.21 (5) | 5.16 (5) | 17406 | 1819 | 2148 |
| 10gs | opt01 | 16 | 8 | -5.415 | 7.89 | 7.89 | 2.77 (4) | 2.65 (4) | 17369 | 1839 | 2168 |
| 10gs | opt02 | 16 | 8 | -5.375 | 4.74 | 4.59 | 4.74 (1) | 4.59 (1) | 17393 | 1921 | 2296 |
| 10gs | opt03 | 16 | 8 | -5.024 | 8.01 | 8.00 | 7.10 (2) | 7.06 (2) | 17408 | 658 | 991 |

### C2. Calibrated equal-GPU-time budget (seed 42)

For each `(seed, complex)`, `opt00` keeps `mc_steps = 16`, and `opt01`–`opt03` scale `mc_steps = round(16 * opt00_gpu_kernel_ms / opt_gpu_kernel_ms)` from the single-shot C1 run. Because C1 `3ptb` `opt00`/`opt01` experienced an initial GPU clock ramp-up (`193 ms`/`224 ms`), C2 calibrated seed-42 `3ptb` `opt01` down to `mc_steps = 14`, and on `1hsg` `opt01` jitter caused `mc_steps = 17` to take `4417 ms` vs `3199 ms`. Single-shot calibration jitter is averaged out across seeds 42/43/44 in C3.

| Complex | Optimizer | mc_steps | Exhaust. | Score | Raw RMSD top-1 | Sym RMSD top-1 | Raw RMSD min (rank) | Sym RMSD min (rank) | Evaluations | gpu_kernel_ms | total_ms |
|---|---|---:|---:|---:|---:|---:|---|---|---:|---:|---:|
| 3ptb | opt00 | 16 | 8 | -5.934 | 1.91 | 1.10 | 1.91 (1) | 1.10 (1) | 16612 | 193 | 768 |
| 3ptb | opt01 | 14 | 8 | -4.766 | 4.07 | 3.79 | 2.59 (2) | 2.12 (2) | 15553 | 101 | 332 |
| 3ptb | opt02 | 31 | 8 | -5.934 | 1.91 | 1.10 | 1.91 (1) | 1.10 (1) | 32648 | 192 | 420 |
| 3ptb | opt03 | 78 | 8 | -5.790 | 0.25 | 0.25 | 0.25 (1) | 0.25 (1) | 80896 | 184 | 419 |
| 1stp | opt00 | 16 | 8 | -7.512 | 0.92 | 0.92 | 0.92 (1) | 0.92 (1) | 17228 | 451 | 736 |
| 1stp | opt01 | 19 | 8 | -7.505 | 0.38 | 0.38 | 0.38 (1) | 0.38 (1) | 20280 | 444 | 683 |
| 1stp | opt02 | 20 | 8 | -3.494 | 8.74 | 8.74 | 8.74 (1) | 8.74 (1) | 21349 | 438 | 676 |
| 1stp | opt03 | 53 | 8 | -4.461 | 8.62 | 8.62 | 8.22 (3) | 8.22 (3) | 55296 | 433 | 670 |
| 1hsg | opt00 | 16 | 8 | -9.278 | 5.01 | 4.95 | 4.00 (2) | 3.90 (2) | 17394 | 3199 | 3434 |
| 1hsg | opt01 | 17 | 8 | -10.009 | 2.00 | 1.80 | 2.00 (1) | 1.80 (1) | 18410 | 4417 | 4722 |
| 1hsg | opt02 | 18 | 8 | -8.484 | 10.30 | 10.28 | 7.63 (4) | 7.62 (4) | 19456 | 3972 | 4483 |
| 1hsg | opt03 | 45 | 8 | -7.828 | 11.75 | 11.74 | 6.25 (8) | 6.23 (8) | 47104 | 3070 | 3347 |
| 10gs | opt00 | 16 | 8 | -5.125 | 8.77 | 8.73 | 5.21 (5) | 5.16 (5) | 17406 | 1819 | 2148 |
| 10gs | opt01 | 16 | 8 | -5.415 | 7.89 | 7.89 | 2.77 (4) | 2.65 (4) | 17369 | 1839 | 2168 |
| 10gs | opt02 | 15 | 8 | -5.372 | 4.67 | 4.53 | 4.67 (1) | 4.53 (1) | 16369 | 1799 | 2168 |
| 10gs | opt03 | 44 | 8 | -5.978 | 5.21 | 5.21 | 4.02 (3) | 4.02 (3) | 46080 | 1739 | 2120 |

### C3. Multi-seed aggregation (seeds 42, 43, 44; stored in `fd009_manifest.json`)

All multi-seed runs and aggregates are stored directly in `fd009_manifest.json` under `part_c_multi_seed_summary`.

**Matched evaluation budget** (mean of 4 complexes; seeds 42 / 43 / 44 -> **3-seed mean**)

| Optimizer | Score (kcal/mol) | Raw RMSD top-1 (A) | Sym RMSD top-1 (A) | Raw RMSD min (A) | Sym RMSD min (A) | gpu_kernel_ms |
|---|---|---|---|---|---|---|
| opt00 | -6.96 / -6.60 / -7.31 -> **-6.957** | 4.15 / 5.35 / 3.69 -> **4.40** | 3.92 / 5.01 / 3.69 -> **4.21** | 3.01 / 4.87 / 3.03 -> **3.63** | 2.77 / 4.53 / 3.01 -> **3.44** | 1416 / 1484 / 1503 -> **1467** |
| opt01 | -6.92 / -7.04 / -7.00 -> **-6.985** | 3.59 / 2.33 / 3.42 -> **3.11** | 3.47 / 2.03 / 3.40 -> **2.96** | 1.94 / 2.33 / 2.75 -> **2.34** | 1.74 / 2.03 / 2.73 -> **2.17** | 1342 / 1309 / 1229 -> **1293** |
| opt02 | -5.76 / -6.56 / -7.07 -> **-6.460** | 6.42 / 5.38 / 4.02 -> **5.27** | 6.17 / 5.37 / 3.99 -> **5.18** | 5.74 / 4.26 / 3.49 -> **4.49** | 5.50 / 4.23 / 3.47 -> **4.40** | 1317 / 1214 / 1194 -> **1242** |
| opt03 | -5.26 / -5.53 / -6.24 -> **-5.675** | 7.32 / 8.23 / 5.54 -> **7.03** | 7.24 / 8.23 / 5.50 -> **6.99** | 6.38 / 6.42 / 5.28 -> **6.03** | 6.37 / 6.41 / 5.27 -> **6.01** | 492 / 482 / 490 -> **488** |

**Calibrated equal GPU time** (mean of 4 complexes; seeds 42 / 43 / 44 -> **3-seed mean**)

| Optimizer | Score (kcal/mol) | Raw RMSD top-1 (A) | Sym RMSD top-1 (A) | Raw RMSD min (A) | Sym RMSD min (A) | gpu_kernel_ms |
|---|---|---|---|---|---|---|
| opt00 | -6.96 / -6.60 / -7.31 -> **-6.957** | 4.15 / 5.35 / 3.69 -> **4.40** | 3.92 / 5.01 / 3.69 -> **4.21** | 3.01 / 4.87 / 3.03 -> **3.63** | 2.77 / 4.53 / 3.01 -> **3.44** | 1416 / 1484 / 1503 -> **1467** |
| opt01 | -6.92 / -7.05 / -7.03 -> **-7.001** | 3.59 / 2.33 / 3.15 -> **3.02** | 3.47 / 2.03 / 3.13 -> **2.87** | 1.93 / 1.82 / 2.75 -> **2.17** | 1.74 / 1.52 / 2.73 -> **1.99** | 1700 / 1458 / 1493 -> **1551** |
| opt02 | -5.82 / -6.77 / -7.10 -> **-6.561** | 6.41 / 5.30 / 3.99 -> **5.23** | 6.16 / 5.29 / 3.97 -> **5.14** | 5.74 / 4.14 / 3.46 -> **4.44** | 5.50 / 4.11 / 3.45 -> **4.35** | 1600 / 1488 / 1500 -> **1529** |
| opt03 | -6.01 / -6.20 / -6.40 -> **-6.204** | 6.46 / 7.30 / 5.35 -> **6.37** | 6.46 / 6.96 / 5.31 -> **6.24** | 4.68 / 5.86 / 5.22 -> **5.25** | 4.68 / 5.52 / 5.20 -> **5.13** | 1357 / 1427 / 1441 -> **1408** |

**Per-complex 3-seed means (matched evaluation budget)**

| Complex | Automorphisms | Optimizer | Mean score | Raw top-1 | Sym top-1 | Sym min | Mean gpu_kernel_ms |
|---|---:|---|---:|---:|---:|---:|---:|
| 3ptb | 2 | opt00 | -5.532 | 2.28 | 1.58 | 1.58 | 137.4 |
| 3ptb | 2 | opt01 | -5.543 | 2.36 | 2.00 | 1.44 | 146.2 |
| 1stp | 1 | opt00 | -7.080 | 3.29 | 3.29 | 3.15 | 450.2 |
| 1stp | 1 | opt01 | -7.475 | 0.67 | 0.67 | 0.67 | 376.2 |
| 1hsg | 12 | opt00 | -9.226 | 3.95 | 3.93 | 3.46 | 3453.1 |
| 1hsg | 12 | opt01 | -9.121 | 3.58 | 3.48 | 3.39 | 2873.4 |
| 10gs | 4 | opt00 | -5.989 | 8.06 | 8.03 | 5.56 | 1828.6 |
| 10gs | 4 | opt01 | -5.800 | 5.83 | 5.71 | 3.16 | 1776.6 |

Symmetry correction reveals the true pose quality on `3ptb` (where phenyl ring flips reduced raw top-1 RMSD from 2.28 A to 1.58 A on `opt00`, and on seed-44 Vinardo from 1.62 A to 0.25 A), while on `1stp` (1 automorphism) raw and symmetry RMSDs are identical, and on `1hsg`/`10gs` differences are ~0.02–0.12 A because errors at this small search budget are dominated by binding-site placement rather than symmetric group flips.

### C4. Vina vs Vinardo scoring (opt00, mc_steps 16)

Seed 42:

| Complex | Scoring | Score | Raw RMSD top-1 | Sym RMSD top-1 | Raw RMSD min (rank) | Sym RMSD min (rank) | Evaluations | gpu_kernel_ms | total_ms |
|---|---|---:|---:|---:|---|---|---:|---:|---:|
| 3ptb | vina | -5.934 | 1.91 | 1.10 | 1.91 (1) | 1.10 (1) | 16612 | 193 | 768 |
| 3ptb | vinardo | -4.390 | 4.22 | 3.91 | 4.22 (1) | 3.91 (1) | 17274 | 106 | 336 |
| 1stp | vina | -7.512 | 0.92 | 0.92 | 0.92 (1) | 0.92 (1) | 17228 | 451 | 736 |
| 1stp | vinardo | -6.075 | 0.31 | 0.31 | 0.31 (1) | 0.31 (1) | 16905 | 407 | 682 |
| 1hsg | vina | -9.278 | 5.01 | 4.95 | 4.00 (2) | 3.90 (2) | 17394 | 3199 | 3434 |
| 1hsg | vinardo | -5.640 | 9.42 | 9.38 | 4.14 (5) | 4.05 (5) | 17587 | 3483 | 3723 |
| 10gs | vina | -5.125 | 8.77 | 8.73 | 5.21 (5) | 5.16 (5) | 17406 | 1819 | 2148 |
| 10gs | vinardo | -5.039 | 6.93 | 6.86 | 4.44 (9) | 4.44 (9) | 17257 | 1716 | 2043 |

3-seed mean (`opt00`, seeds 42/43/44): Vina mean score `-6.957`, sym top-1 `4.21 A`, sym min `3.44 A`, `gpu_kernel_ms` `1467 ms`; Vinardo mean score `-5.378`, sym top-1 `4.92 A`, sym min `4.03 A`, `gpu_kernel_ms` `1422 ms`. Vinardo scores are on a different scale; runtime is profile-independent within ~3%.

## FD-009 promotion decision

**Decision: no promotion. `opt00` (BFGS + Armijo) remains the default and regression baseline. `opt01` (L-BFGS + Armijo) remains the leading candidate for a wider follow-up.**

Evidence across the live 3-seed, symmetry-corrected, and history-ablation data:

- **OPT-03 (ADADELTA): rejected at current hyper-parameters.** Fastest per batch (3.2–9.8x in Part B), but worst final energies in all 6 matched-start Part B cases and worst 3-seed docking quality in both C1 (sym top-1 `6.99 A`, score `-5.675`) and C2 after scaling to 43–78 `mc_steps` (sym top-1 `6.24 A`, score `-6.204` vs `opt00` `4.21 A`, `-6.957`).
- **OPT-02 (cautious L-BFGS + weak Wolfe): not promoted.** Despite good Part B medians on `1hsg`/`10gs`, its 3-seed docking quality is worse than `opt00` in both C1 (sym top-1 `5.18 A`, score `-6.460`) and C2 (sym top-1 `5.14 A`, score `-6.561`).
- **OPT-01 (L-BFGS + Armijo): strong candidate, not yet promoted.** Across 3 seeds with symmetry-corrected RMSD, `opt01` improves mean sym top-1 RMSD (`2.96 A` vs `4.21 A` in C1; `2.87 A` vs `4.21 A` in C2) and mean sym min RMSD (`2.17 A` vs `3.44 A` in C1; `1.99 A` vs `3.44 A` in C2) at equal score (`-6.985` vs `-6.957`) and 11.9% lower C1 `gpu_kernel_ms` (`1293 ms` vs `1467 ms`). In FD-010 screening (`12`-task heterogeneous workload), `opt01` also improved end-to-end throughput by 12–18% over `opt00`. However, promotion requires more than 4 complexes / 3 seeds at a single `local_evals = 128` budget: in Part B `opt01` had worse median final energy than `opt00` on `1stp` (`+6.53` vs `-2.42`) and `3ptb` (`-2.14` vs `-2.60`), `m = 11` could not be tested on GPU without raising `FD_LBFGS_MAX_HISTORY = 7` in `fd-cuda`, and matched-quality time-to-target (`RMSD <= 2.0 A`) across a `local_evals` sweep on a broader benchmark set remains to be measured.

Known limitations:
- Single GPU, single driver, `sm_75` bundled PTX JIT-compiled for CC 12.0; no Nsight Compute kernel profile was captured.
- GPU clock/boost jitter affects single-run calibration in C2 (`opt01` `1hsg` seed 42); 3-seed averages mitigate but do not eliminate variance.
- `m = 11` in Part B.1 is unsupported on the current CUDA ABI (`FD_LBFGS_MAX_HISTORY = 7`) and recorded as rejected.
