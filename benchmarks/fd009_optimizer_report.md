# FD-009 Blackwell optimizer and GPU grid benchmark

Status: measured on one live Blackwell GPU, 2026-12-02. Raw data: [`fd009_manifest.json`](fd009_manifest.json) (schema `fd009-optimizer-bench-v1`). Harness: [`crates/fd-cuda/examples/fd009_optimizer_bench.rs`](../crates/fd-cuda/examples/fd009_optimizer_bench.rs).

This report measures analytic Vina/Vinardo-form scoring on the repository's own CUDA kernels. It is **not** upstream Vina/GNINA parity, and the docking-quality numbers come from a very small search budget on four complexes. Read the decision section before citing any speed-up.

## Environment and settings

| Item | Value |
|---|---|
| GPU | NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition, compute capability 12.0 |
| Driver | NVIDIA 580.178.04 (CUDA driver API version integer 13000) |
| Device PTX | `bundled` (checked-in PTX, no `nvcc` on the host): Cuda compilation tools, release 12.8, V12.8.93; .version 8.7; .target sm_75; JIT-compiled by the driver for CC 12.0 |
| Math flags | NVRTC 12.8.93 default math (FMA contraction on, IEEE div/sqrt, no flush-to-zero); PTX JIT-compiled by the driver for the device |
| Precision | FP32 pose/local-opt; FP64 accumulation in grid build (stored FP32) |
| Host toolchain | rustc 1.85.1 (4eb161250 2025-03-15), `--release` (thin LTO), base commit `3be3bad49720` |
| Timing boundaries | Grid: `kernel` is CUDA-event time of the build kernel; `host wall` wraps the whole `build_grid_on_device` call (stream creation, allocation, host-to-device copy, kernel, nonfinite-validation read-back). Local opt: `kernel` is CUDA-event time reported by the workspace, `wall` wraps `minimize_batch_with_variant`. Dock: values printed by `ferrumdock dock` (`gpu_kernel_ms`, `total_ms`). |
| Warm-up | Grid: 1 untimed build, then 5 timed builds. Local opt: 1 untimed batch per optimizer, then 3 timed batches (repeats were bitwise identical in every case). Dock: one process per run, no warm-up (includes context creation and PTX JIT inside `total_ms`, outside `gpu_kernel_ms`). |
| Total harness wall time | 83.8 s |
| Part B variant parameters | `LocalOptVariantParams::default()` for all four variants: `lbfgs_history` 7, `cautious_eps` 1e-6, `curvature_c2` 0.9, `max_step` 1e6, `adadelta_rho` 0.95, `adadelta_eps` 1e-6, `adadelta_max_step_norm` 1.0 |
| Part C variant parameters | The `ferrumdock dock` CLI path: identical to Part B for opt00-opt02; **opt03 overrides `adadelta_eps` to 1e-3 and `adadelta_max_step_norm` to 0.5** (`dock.rs`). Part B opt03 and Part C opt03 therefore use different ADADELTA hyper-parameters; Part B does not test the dock override. Both sets are recorded under `settings.part_b_variant_params` / `settings.part_c_dock_variant_params` in the manifest. |
| Missing values | A dock run is `completed` only if score, RMSD, evaluations, `gpu_kernel_ms` and `total_ms` were parsed and finite; otherwise unavailable metrics are JSON `null` (never `0`) and `error` names the missing fields. All 40 dock rows of this run completed with no `null` metrics. |

Reproduce:

```bash
CARGO_TARGET_DIR=/tmp/fd-target-w4b cargo build --release -p fd-cli --bin ferrumdock -p fd-cuda --example fd009_optimizer_bench --locked --offline
/tmp/fd-target-w4b/release/examples/fd009_optimizer_bench --ferrumdock-bin /tmp/fd-target-w4b/release/ferrumdock --json benchmarks/fd009_manifest.json
```

> **Refresh note.** The manifest was regenerated on the same GPU after the harness changes above (3-seed averages quoted in Part C come from separate seed runs and were not regenerated). Dock scores, RMSD, evaluation counts and calibrated `mc_steps` are bit-identical to the previous run (seed 42 is deterministic). Wall-clock values (Parts A-C timings) moved by about 1% run to run; the tables below keep the earlier run's timings and the checked-in manifest holds the latest ones, so differences at the third significant figure between a table cell and the manifest are timing jitter, not a changed conclusion.

## Part A: device grid build vs FP64 CPU reference (0.375 A)

The CPU reference is a single-threaded FP64 spatial-hash build in the benchmark itself (same lattice, header, cutoff and profile constants), cast to FP32 at the end. It is a correctness reference, not a tuned CPU baseline: a multi-threaded or vectorized CPU build would narrow the ratio.

| Complex | Profile | Nodes (x,y,z) | Receptor XS sites | CPU FP64 (ms) | GPU kernel (ms) | GPU host wall (ms) | CPU / kernel | CPU / wall | max abs err | max rel err |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 3ptb | vina | 55,55,55 | 1630 | 2134 | 136.3 | 139.0 | 15.7x | 15.4x | 4.39e-03 | 2.94e-03 |
| 3ptb | vinardo | 55,55,55 | 1630 | 1360 | 127.5 | 130.2 | 10.7x | 10.4x | 1.53e-05 | 4.35e-06 |
| 1stp | vina | 55,55,55 | 1802 | 2004 | 143.0 | 145.6 | 14.0x | 13.8x | 4.21e-03 | 4.02e-03 |
| 1stp | vinardo | 55,55,55 | 1802 | 1277 | 135.2 | 137.8 | 9.4x | 9.3x | 2.29e-05 | 4.89e-06 |
| 1hsg | vina | 62,55,55 | 1514 | 2127 | 138.5 | 141.4 | 15.4x | 15.0x | 4.39e-03 | 8.49e-04 |
| 1hsg | vinardo | 62,55,55 | 1514 | 1359 | 130.4 | 133.3 | 10.4x | 10.2x | 1.91e-05 | 5.42e-06 |
| 10gs | vina | 56,55,55 | 3262 | 1886 | 234.8 | 237.6 | 8.0x | 7.9x | 4.39e-03 | 3.60e-03 |
| 10gs | vinardo | 56,55,55 | 3262 | 1208 | 227.3 | 230.1 | 5.3x | 5.3x | 2.29e-05 | 8.82e-06 |

Max rel err is `|gpu - cpu| / max(|cpu|, 1)` over all 19 types. The largest reference grid value in any box is about 50.

Reading the table:

- The device build is 5-16x faster than the single-thread CPU reference at this box size, not two orders of magnitude. Vina is the larger ratio because its CPU cost is higher (two Gaussians) while the GPU kernel cost is nearly profile independent. 10GS has about twice as many receptor sites and its kernel time rises accordingly.
- Vinardo agrees with the reference to about 2e-5 absolute. Vina shows up to 4.4e-3 absolute, always at probe type 17 (`At`, the largest probe radius); the Vinardo maxima sit at types 0, 15 or 17. **Inference (not separately proven by a code probe):** the discrepancy is a receptor site flipping across the 8 A cutoff because the device uses FP32 site coordinates while the reference uses FP64. The discontinuity there equals the Vina second-Gaussian tail, `0.005156 * exp(-((8 - 2.3 - 1.9 - 3) / 2)^2) = 4.39e-3` for a 1.9 A site and probe radius 2.3, which matches the observed maximum `4.395e-3`. Vinardo has no second Gaussian, so its cutoff step is about 1e-5. Mean absolute error is about 2e-6 everywhere.
- The 1.6-1.8 ms of read-back inside `host wall` is the nonfinite validation copy the API performs, not an extra download for the caller.

## Part B: matched-start local optimization

Each complex uses the same 64 deterministic starts for all four optimizers (seed base `0xfd009000` xor a per-complex constant; pivot uniform inside the box shrunk by 4 A, Haar orientation, torsions uniform in [-pi, pi)). Budget: `max_evaluations = 128`, other options and variant parameters at their defaults (`LocalOptOptions::default()`, `LocalOptVariantParams::default()`). Energies are the grid objective including the box penalty, in the unit of the profile (before the reported-score torsion normalisation). Initial energy comes from a one-evaluation solve (all 64 results reported `evaluations == 1`).

### 3ptb / vina (12 atoms, 9 XS-active, 1 torsions, 6 intra pairs)

Initial energy: mean 92.0, median 93.4, min -1.2, max 178.5.

| Optimizer | final mean | median | min | max | mean evals | converged / max-evals / line-search-failed / numerical / other | feasible (1e-3 A) | kernel ms | wall ms | kernel vs opt00 |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| opt00 | 7.94 | -2.60 | -6.19 | 62.1 | 101.0 | 0 / 46 / 18 / 0 / 0 | 64/64 | 19.53 | 19.56 | 1.00x |
| opt01 | 9.95 | -2.14 | -6.32 | 74.5 | 108.2 | 0 / 48 / 16 / 0 / 0 | 63/64 | 17.82 | 17.86 | 1.10x |
| opt02 | 10.18 | -2.48 | -6.32 | 97.2 | 123.3 | 0 / 58 / 6 / 0 / 0 | 62/64 | 14.96 | 14.99 | 1.31x |
| opt03 | 38.82 | 34.92 | -2.30 | 122.7 | 128.0 | 0 / 64 / 0 / 0 / 0 | 61/64 | 4.83 | 4.87 | 4.04x |

### 1stp / vina (19 atoms, 16 XS-active, 6 torsions, 55 intra pairs)

Initial energy: mean 198.9, median 171.5, min 36.3, max 936.8.

| Optimizer | final mean | median | min | max | mean evals | converged / max-evals / line-search-failed / numerical / other | feasible (1e-3 A) | kernel ms | wall ms | kernel vs opt00 |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| opt00 | 10.32 | -2.42 | -8.02 | 111.1 | 109.1 | 0 / 48 / 16 / 0 / 0 | 57/64 | 74.68 | 74.72 | 1.00x |
| opt01 | 14.88 | 6.53 | -9.77 | 123.3 | 117.5 | 0 / 56 / 8 / 0 / 0 | 60/64 | 60.53 | 60.60 | 1.23x |
| opt02 | 14.75 | 1.50 | -9.42 | 123.5 | 125.9 | 0 / 62 / 2 / 0 / 0 | 60/64 | 49.42 | 49.46 | 1.51x |
| opt03 | 60.36 | 50.22 | -0.91 | 198.1 | 128.0 | 0 / 64 / 0 / 0 / 0 | 56/64 | 13.72 | 13.76 | 5.44x |

### 1hsg / vina (49 atoms, 45 XS-active, 14 torsions, 786 intra pairs)

Initial energy: mean 4901.8, median 826.5, min 125.6, max 59184.2.

| Optimizer | final mean | median | min | max | mean evals | converged / max-evals / line-search-failed / numerical / other | feasible (1e-3 A) | kernel ms | wall ms | kernel vs opt00 |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| opt00 | 35.32 | 4.61 | -16.12 | 307.8 | 111.5 | 0 / 50 / 14 / 0 / 0 | 53/64 | 597.60 | 597.63 | 1.00x |
| opt01 | 35.39 | 2.12 | -17.35 | 422.9 | 127.3 | 0 / 63 / 1 / 0 / 0 | 48/64 | 355.67 | 355.71 | 1.68x |
| opt02 | 34.78 | 1.71 | -17.35 | 365.6 | 127.9 | 0 / 63 / 1 / 0 / 0 | 53/64 | 353.59 | 353.64 | 1.69x |
| opt03 | 211.02 | 192.18 | 5.12 | 665.4 | 128.0 | 0 / 64 / 0 / 0 / 0 | 32/64 | 112.97 | 113.02 | 5.29x |

### 10gs / vina (39 atoms, 33 XS-active, 16 torsions, 403 intra pairs)

Initial energy: mean 1230.5, median 254.8, min 23.2, max 18175.5.

| Optimizer | final mean | median | min | max | mean evals | converged / max-evals / line-search-failed / numerical / other | feasible (1e-3 A) | kernel ms | wall ms | kernel vs opt00 |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| opt00 | 12.78 | -7.30 | -12.09 | 365.5 | 103.7 | 0 / 46 / 18 / 0 / 0 | 60/64 | 393.94 | 393.99 | 1.00x |
| opt01 | 10.12 | -7.38 | -11.63 | 321.0 | 119.4 | 0 / 55 / 9 / 0 / 0 | 58/64 | 273.11 | 273.15 | 1.44x |
| opt02 | 9.12 | -7.79 | -12.72 | 325.5 | 126.6 | 0 / 63 / 1 / 0 / 0 | 60/64 | 233.95 | 234.00 | 1.68x |
| opt03 | 101.40 | 49.82 | -3.99 | 886.0 | 128.0 | 0 / 64 / 0 / 0 / 0 | 44/64 | 58.92 | 58.96 | 6.69x |

### 3ptb / vinardo (12 atoms, 9 XS-active, 1 torsions, 6 intra pairs)

Initial energy: mean 99.0, median 98.6, min -0.4, max 197.6.

| Optimizer | final mean | median | min | max | mean evals | converged / max-evals / line-search-failed / numerical / other | feasible (1e-3 A) | kernel ms | wall ms | kernel vs opt00 |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| opt00 | 6.60 | -2.11 | -5.34 | 65.3 | 110.4 | 0 / 51 / 13 / 0 / 0 | 61/64 | 18.64 | 18.68 | 1.00x |
| opt01 | 9.96 | -2.22 | -5.81 | 96.6 | 116.9 | 0 / 55 / 9 / 0 / 0 | 62/64 | 16.41 | 16.45 | 1.14x |
| opt02 | 9.25 | -2.07 | -5.87 | 67.9 | 122.2 | 0 / 57 / 7 / 0 / 0 | 63/64 | 15.40 | 15.44 | 1.21x |
| opt03 | 42.30 | 34.67 | -2.43 | 127.1 | 128.0 | 0 / 64 / 0 / 0 / 0 | 63/64 | 4.82 | 4.85 | 3.87x |

### 10gs / vinardo (39 atoms, 33 XS-active, 16 torsions, 403 intra pairs)

Initial energy: mean 1255.0, median 277.2, min 33.2, max 18237.5.

| Optimizer | final mean | median | min | max | mean evals | converged / max-evals / line-search-failed / numerical / other | feasible (1e-3 A) | kernel ms | wall ms | kernel vs opt00 |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| opt00 | 16.04 | -4.83 | -8.52 | 361.3 | 107.3 | 0 / 43 / 21 / 0 / 0 | 57/64 | 378.27 | 378.32 | 1.00x |
| opt01 | 19.69 | -5.31 | -11.06 | 337.4 | 117.4 | 0 / 55 / 9 / 0 / 0 | 62/64 | 247.93 | 247.98 | 1.53x |
| opt02 | 12.15 | -5.36 | -9.22 | 298.4 | 127.5 | 0 / 62 / 2 / 0 / 0 | 61/64 | 215.33 | 215.38 | 1.76x |
| opt03 | 113.82 | 56.34 | -2.12 | 943.9 | 128.0 | 0 / 64 / 0 / 0 / 0 | 46/64 | 57.93 | 57.97 | 6.53x |

"other" is `maximum-iterations` plus `best-state-not-converged`; both were zero in every row. No row had `numerical-failure`. Every optimizer returned a final energy no worse than its start for all 64 poses (see `final_not_worse_than_initial` in the manifest).

Findings:

- With only 128 evaluations most solves end on the evaluation cap or a line-search failure; none reached the gradient tolerance. These are truncated minimizations from random starts, so means are dominated by poses stuck in repulsive clashes. Medians and minima are the more informative columns.
- OPT-01 and OPT-02 are 1.1-1.7x faster per batch than OPT-00 in every case (largest gains on 1HSG and 10GS). The cause was not profiled. They use more of the evaluation budget (mean evaluations 108-128 vs 101-112). Final-energy medians are mixed: better or similar on 1HSG and 10GS, worse on 1STP (OPT-01 +6.5, OPT-02 +1.5 vs OPT-00 -2.4) and similar on 3PTB.
- OPT-03 (ADADELTA) is 4-7x faster per batch, but at the 128-evaluation budget it uses every evaluation, never reaches a converged state, and its median final energy is 35-192 against -7 to +5 for the line-search methods. At these hyper-parameters it is not a competitive local minimizer; any use would require re-tuning (rho, eps, step cap) as a separate experiment.
- The single-batch kernel time of 64 poses is 5-600 ms; absolute scaling with ligand size is steep (1HSG: 14 torsions, 786 intra pairs).

## Part C: end-to-end `ferrumdock dock --backend cuda`

All runs: `--receptor receptor.fdmol --ligand ligand.fdmol --box-json box.json --backend cuda`, default `--spacing`, default `--num-modes`, exhaustiveness 8, `--local-evals 128`. RMSD is receptor-frame heavy-atom RMSD against `crystal_ligand_heavy.json` in atom order with **no symmetry or permutation correction** (so symmetric groups can inflate it), for the top-ranked mode and the minimum over all written modes. Scores are `best_reported_score_kcal_mol` of the analytic Vina/Vinardo-form scorer; they are not comparable between Vina and Vinardo. Primary seed 42.

### C1. Matched evaluation budget (exhaustiveness 8, mc_steps 16, local_evals 128, seed 42)

| Complex | Optimizer | mc_steps | Exhaust. | Score | RMSD top-1 | RMSD min (rank) | Evaluations | gpu_kernel_ms | total_ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 3ptb | opt00 | 16 | 8 | -5.934 | 1.91 | 1.91 (1) | 16612 | 116 | 345 |
| 3ptb | opt01 | 16 | 8 | -4.766 | 4.07 | 2.59 (2) | 17601 | 116 | 343 |
| 3ptb | opt02 | 16 | 8 | -5.934 | 1.91 | 1.91 (1) | 17408 | 101 | 331 |
| 3ptb | opt03 | 16 | 8 | -4.736 | 4.22 | 3.31 (3) | 17408 | 40 | 268 |
| 1stp | opt00 | 16 | 8 | -7.512 | 0.92 | 0.92 (1) | 17228 | 451 | 689 |
| 1stp | opt01 | 16 | 8 | -7.489 | 0.39 | 0.39 (1) | 17208 | 377 | 615 |
| 1stp | opt02 | 16 | 8 | -3.229 | 8.73 | 8.73 (1) | 17253 | 355 | 591 |
| 1stp | opt03 | 16 | 8 | -4.461 | 8.62 | 8.62 (1) | 17408 | 136 | 372 |
| 1hsg | opt00 | 16 | 8 | -9.278 | 5.01 | 4.00 (2) | 17394 | 3198 | 3431 |
| 1hsg | opt01 | 16 | 8 | -10.009 | 2.00 | 2.00 (1) | 17386 | 2927 | 3163 |
| 1hsg | opt02 | 16 | 8 | -8.484 | 10.30 | 7.58 (8) | 17408 | 2891 | 3137 |
| 1hsg | opt03 | 16 | 8 | -6.812 | 8.45 | 6.50 (6) | 17408 | 1135 | 1368 |
| 10gs | opt00 | 16 | 8 | -5.125 | 8.77 | 5.21 (5) | 17406 | 1819 | 2152 |
| 10gs | opt01 | 16 | 8 | -5.415 | 7.89 | 2.77 (4) | 17369 | 1838 | 2176 |
| 10gs | opt02 | 16 | 8 | -5.375 | 4.74 | 4.74 (1) | 17393 | 1919 | 2250 |
| 10gs | opt03 | 16 | 8 | -5.024 | 8.01 | 7.10 (2) | 17408 | 658 | 999 |

The same settings give each optimizer the same *request* but not the same work: OPT-01..03 use more of the 128-evaluation cap per local solve, and the total evaluation counts differ accordingly (column above).

### C2. Calibrated equal-GPU-time budget (seed 42)

Disclosure of the manipulation: OPT-00 keeps `mc_steps 16`. For every other optimizer `mc_steps` is scaled to `round(16 * opt00_gpu_kernel_ms / opt_gpu_kernel_ms)` using the C1 timings (exhaustiveness and `local_evals` unchanged), so the faster optimizers receive more Monte Carlo steps. A run whose scale rounds to 16 reuses its C1 result (`reused_equal_eval_run` in the manifest). After rescaling, `gpu_kernel_ms` agrees with OPT-00 within about 5% (table below); `total_ms` additionally contains a fixed 230-330 ms of start-up, input parsing and grid build. Calibration is single-shot and not repeated, so run-to-run GPU timing jitter is not averaged out.

| Complex | Optimizer | mc_steps | Exhaust. | Score | RMSD top-1 | RMSD min (rank) | Evaluations | gpu_kernel_ms | total_ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 3ptb | opt00 | 16 | 8 | -5.934 | 1.91 | 1.91 (1) | 16612 | 116 | 345 |
| 3ptb | opt01 | 16 | 8 | -4.766 | 4.07 | 2.59 (2) | 17601 | 116 | 343 |
| 3ptb | opt02 | 18 | 8 | -5.934 | 1.91 | 1.91 (1) | 19456 | 114 | 343 |
| 3ptb | opt03 | 47 | 8 | -5.779 | 0.26 | 0.26 (1) | 49152 | 112 | 345 |
| 1stp | opt00 | 16 | 8 | -7.512 | 0.92 | 0.92 (1) | 17228 | 451 | 689 |
| 1stp | opt01 | 19 | 8 | -7.505 | 0.38 | 0.38 (1) | 20280 | 444 | 678 |
| 1stp | opt02 | 20 | 8 | -3.494 | 8.74 | 8.74 (1) | 21349 | 438 | 672 |
| 1stp | opt03 | 53 | 8 | -4.461 | 8.62 | 8.22 (3) | 55296 | 433 | 683 |
| 1hsg | opt00 | 16 | 8 | -9.278 | 5.01 | 4.00 (2) | 17394 | 3198 | 3431 |
| 1hsg | opt01 | 17 | 8 | -10.009 | 2.00 | 2.00 (1) | 18410 | 3101 | 3334 |
| 1hsg | opt02 | 18 | 8 | -8.484 | 10.30 | 7.63 (4) | 19456 | 3220 | 3454 |
| 1hsg | opt03 | 45 | 8 | -7.828 | 11.75 | 6.25 (8) | 47104 | 3070 | 3305 |
| 10gs | opt00 | 16 | 8 | -5.125 | 8.77 | 5.21 (5) | 17406 | 1819 | 2152 |
| 10gs | opt01 | 16 | 8 | -5.415 | 7.89 | 2.77 (4) | 17369 | 1838 | 2176 |
| 10gs | opt02 | 15 | 8 | -5.372 | 4.67 | 4.67 (1) | 16369 | 1798 | 2130 |
| 10gs | opt03 | 44 | 8 | -5.978 | 5.21 | 4.02 (3) | 46080 | 1742 | 2076 |

### C3. Robustness across seeds (not stored in the manifest)

The seed-42 tables are one stochastic sample (8 chains, 4 complexes). The identical harness was re-run with `--dock-seed 43` and `--dock-seed 44` (Part A/B repeated; their raw JSON was written to a scratch path and is not committed). The table averages the four complexes per seed and then the three seeds. Averages are dominated by the hard 1HSG/10GS cases, so treat differences below ~0.5 kcal/mol or ~1 A as noise.

**Matched evaluation budget** (mean of 4 complexes; seeds 42 / 43 / 44, then 3-seed mean)

| Optimizer | Score | RMSD top-1 (A) | RMSD min (A) | gpu_kernel_ms |
|---|---|---|---|---|
| opt00 | -6.96 / -6.60 / -7.31 → **-6.96** | 4.15 / 5.35 / 3.69 → **4.40** | 3.01 / 4.87 / 3.03 → **3.63** | 1396 / 1483 / 1502 → **1460** |
| opt01 | -6.92 / -7.04 / -7.00 → **-6.98** | 3.59 / 2.33 / 3.42 → **3.11** | 1.94 / 2.33 / 2.75 → **2.34** | 1314 / 1309 / 1228 → **1284** |
| opt02 | -5.76 / -6.56 / -7.07 → **-6.46** | 6.42 / 5.38 / 4.02 → **5.27** | 5.74 / 4.26 / 3.49 → **4.49** | 1317 / 1214 / 1193 → **1241** |
| opt03 | -5.26 / -5.53 / -6.24 → **-5.68** | 7.32 / 8.23 / 5.54 → **7.03** | 6.38 / 6.42 / 5.28 → **6.03** | 492 / 482 / 490 → **488** |

**Calibrated equal GPU time** (mean of 4 complexes; seeds 42 / 43 / 44, then 3-seed mean)

| Optimizer | Score | RMSD top-1 (A) | RMSD min (A) | gpu_kernel_ms |
|---|---|---|---|---|
| opt00 | -6.96 / -6.60 / -7.31 → **-6.96** | 4.15 / 5.35 / 3.69 → **4.40** | 3.01 / 4.87 / 3.03 → **3.63** | 1396 / 1483 / 1502 → **1460** |
| opt01 | -6.92 / -7.05 / -7.03 → **-7.00** | 3.59 / 2.33 / 3.15 → **3.02** | 1.93 / 1.82 / 2.75 → **2.17** | 1375 / 1458 / 1493 → **1442** |
| opt02 | -5.82 / -6.77 / -7.10 → **-6.56** | 6.41 / 5.30 / 3.99 → **5.23** | 5.74 / 4.14 / 3.46 → **4.44** | 1392 / 1488 / 1500 → **1460** |
| opt03 | -6.01 / -6.20 / -6.40 → **-6.20** | 6.46 / 7.30 / 5.35 → **6.37** | 4.69 / 5.86 / 5.22 → **5.25** | 1339 / 1428 / 1443 → **1403** |

### C4. Vina vs Vinardo scoring (opt00, seed 42, mc_steps 16)

| Complex | Scoring | Score | RMSD top-1 | RMSD min (rank) | Evaluations | gpu_kernel_ms | total_ms |
|---|---|---:|---:|---:|---:|---:|---:|
| 3ptb | vina | -5.934 | 1.91 | 1.91 (1) | 16612 | 116 | 345 |
| 3ptb | vinardo | -4.390 | 4.22 | 4.22 (1) | 17274 | 106 | 324 |
| 1stp | vina | -7.512 | 0.92 | 0.92 (1) | 17228 | 451 | 689 |
| 1stp | vinardo | -6.075 | 0.31 | 0.31 (1) | 16905 | 407 | 635 |
| 1hsg | vina | -9.278 | 5.01 | 4.00 (2) | 17394 | 3198 | 3431 |
| 1hsg | vinardo | -5.640 | 9.42 | 4.14 (5) | 17587 | 3481 | 3708 |
| 10gs | vina | -5.125 | 8.77 | 5.21 (5) | 17406 | 1819 | 2152 |
| 10gs | vinardo | -5.039 | 6.93 | 4.44 (9) | 17257 | 1716 | 2041 |

Vinardo scores are systematically different in magnitude (different weights and terms); only the pose quality columns and timing are comparable. Run time is essentially profile independent. In this single seed Vinardo had the lower top-1 RMSD for 1STP (0.31 vs 0.92 A) and 10GS (6.93 vs 8.77 A) and the higher for 3PTB (4.22 vs 1.91 A) and 1HSG (9.42 vs 5.01 A); with 8 chains per run this is not evidence about either scoring function.

## FD-009 promotion decision

**Decision: no promotion. `opt00` (BFGS + Armijo) stays the default and the baseline for every comparison. FD-009 is complete as a measurement task, with OPT-01 retained as the one candidate worth a larger follow-up.**

Evidence against promoting each alternative, using the "strictly improves the equal-time quality/latency frontier" criterion:

- **OPT-03 (ADADELTA): rejected at current hyper-parameters.** Fastest per kernel batch (4-7x) but worst local-minimization quality in all six matched-start cases, and worse mean score and RMSD than OPT-00 in C1 and, after receiving 44-53 mc_steps to match GPU time, in C2 on the 3-seed average (score -6.20 vs -6.96; RMSD top-1 6.4 vs 4.4 A). More cheap, poor steps did not compensate.
- **OPT-02 (cautious L-BFGS + weak Wolfe): not promoted.** Faster per batch than OPT-00 (1.1-1.7x) and the best median final energy on 1HSG and 10GS, but the 3-seed docking average is worse in both score and RMSD in C1 and C2. Seed-42 1STP and 1HSG results are clearly poor.
- **OPT-01 (L-BFGS + Armijo): candidate, not promoted.** In the 3-seed average it matches OPT-00 on score within noise (about -6.99/-7.00 vs -6.96) and has lower mean RMSD (top-1 about 3.0-3.1 vs 4.4 A) at 12% lower kernel time under C1. That is the only configuration that looks like a frontier improvement. It is not enough to promote: three seeds, four complexes, eight chains, a single 128-evaluation budget, no symmetry-corrected RMSD, and in Part B its medians are worse than OPT-00 on 1STP. A promotion needs more seeds and complexes, symmetry-corrected RMSD, matched-quality time measurements, and a repeat of the `local_evals` sweep.

No run failed or was skipped: all 30 seed-42 dock processes completed (40 table rows: C2 repeats the four `opt00` rows and two matched-budget results, C4 repeats the four Vina `opt00` rows), every solve in Part B returned a finite energy, and `numerical-failure` was never reported. Failures were not filtered from any table.

Known limitations of this report:

- One GPU, one driver, bundled PTX (not nvcc-built), `compute_75` PTX JIT-compiled for CC 12.0; no profile (Nsight) was captured, so kernel-level bottlenecks (for example the 130 ms grid build) are unexplained.
- Fixed-seed, fixed-start comparisons only; no confidence intervals. GPU timings are means of 3-5 repeats in one process after warm-up and were highly repeatable (< 1%), but dock timings are single runs.
- CPU/GPU trajectories are not bitwise comparable (see `docs/optimizers.md`); only tolerance-based agreement is claimed.
- RMSD has no symmetry correction; 1HSG (14 torsions) is hard at this budget for every optimizer.
