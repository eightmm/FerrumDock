# FD-005 Blackwell Feasibility Report: `fd-cuda` Batched Grid Evaluation

Date: 2026-12-02
Decision: **PROCEED** to FD-006 (device-resident local optimizer), with `WarpPerPose` as the primary high-SM mapping and persistent device buffers required to eliminate per-call host allocation/transfer overhead.

Artifact manifest: [`benchmarks/fd005_manifest.json`](fd005_manifest.json)
Reproducible benchmark source: [`crates/fd-cuda/examples/fd005_profile.rs`](../crates/fd-cuda/examples/fd005_profile.rs)

---

## 1. Question & Scope

Per [the benchmark protocol](../docs/benchmarks.md) and [FD-005](../docs/implementation-backlog.md#fd-005--feasibility-decision), this study evaluates whether the FD-004 CUDA grid-evaluation prototype (`kernels/vina_grid_eval.cu` via `fd_cuda::CudaSession` and `evaluate_poses_grid_gpu`):

1. Reproduces the FP64 CPU grid + analytic intramolecular reference across real prepared PDB complexes and perturbed poses; and
2. Demonstrates sufficient device throughput and clear bottleneck attribution across batch sizes (`1..=16384`) and ligand complexities (`1..=16` torsions, `9..=45` XS heavy sites, `6..=786` intramolecular pairs) to justify implementing a device-resident local optimizer (FD-006).

This is an energy/gradient evaluation benchmark only; no end-to-end docking accuracy or upstream Vina/GNINA wall-time parity is claimed here.

---

## 2. Environment, Toolchain, and Numerical Policy

| Parameter | Value |
| --- | --- |
| Base commit | `a51b8d4` (`feat/ferrumdock-milestones`) |
| Rust toolchain | `rustc 1.85.1` (`4eb161250`), `cargo 1.85.1` (`--release`: `lto = "thin"`, `codegen-units = 1`) |
| Host CPU | `Intel(R) Core(TM) i5-14600KF` (14 cores / 20 logical CPUs) |
| GPU device | `NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition` (ordinal `0`) |
| GPU architecture / resources | Compute Capability `12.0`, `188` SMs, `94.97 GiB` (`101,971,460,096` bytes) VRAM |
| Driver / CUDA API | NVIDIA Driver `580.178.04` (`driver_version = 13000`, CUDA `13.0`), `libcuda.so.1` via `fd_cuda::CudaSession` |
| PTX target & compiler | Bundled PTX (`PTX 8.7`, `.target sm_75`), compiled with `nvcc 12.8.93` (`NVVM 7.0.1`) |
| Math flags & precision | `nvcc` default FP32 (FMA contraction enabled, `sqrtf`/`expf`/`fmaf`, no `--use_fast_math` on `vina_grid_eval.cu`); FP32 grid, coords, accumulators, and gradients |
| Kernel resource declarations (PTX) | Static shared memory: `0` B; PTX virtual regs: `ThreadPerPose` `%f<336> %r<59> %rd<113>`, `WarpPerPose` `%f<363> %r<113> %rd<123>` |
| Grid & penalty settings | `spacing = 0.375` Å, `penalty_stiffness = 1000.0` kcal/(mol·Å²), `cutoff = 8.0` Å |
| Warm-up & timed iterations | `10` warm-up runs + `100` timed iterations per `(complex, batch_size, mapping)` (`56` configs; `12.68 s` total run) |

Command executed:

```bash
CARGO_TARGET_DIR=/tmp/fd-target-swarm-profiler \
  cargo run --release -p fd-cuda --example fd005_profile --locked --offline \
  -- --json benchmarks/fd005_manifest.json
```

---

## 3. Workloads & Timing Boundaries

All four prepared complexes in [`fixtures/pdb_complexes/`](../fixtures/pdb_complexes/manifest.json) were loaded with their authoritative `fdmol-v1` bond graphs, torsion trees, `box.json` search boxes, and `0.375` Å trilinear receptor grids:

| Complex | Lig PDBQT Atoms | Lig XS Heavy Sites | Active Torsions | Movable Intra Pairs | Receptor XS Sites | Grid Dims (`nx×ny×nz`) | Grid Size (MiB) | CPU Grid Build (ms) | HtoD Grid Upload (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| `3ptb` | 12 | 9 | 1 | 6 | 1630 | `55×55×55` | 12.06 | 2160.1 | 2.28 |
| `1stp` | 19 | 16 | 6 | 55 | 1802 | `55×55×55` | 12.06 | 2037.9 | 1.97 |
| `10gs` | 39 | 33 | 16 | 403 | 3262 | `56×55×55` | 12.28 | 1916.9 | 2.08 |
| `1hsg` | 49 | 45 | 14 | 786 | 1514 | `62×55×55` | 13.59 | 2163.9 | 2.29 |

*Note on atom counts:* `fd-scoring` and `fd-cuda` evaluate only the `19` heavy Vina XS probe types (`H`/`HD` polar hydrogens are omitted from XS grids and intramolecular XS pair lists, yielding `9, 16, 33, 45` XS sites for the `12, 19, 39, 49`-atom PDBQT ligands).

- **Session init (`CudaSession::new(0)`):** `74.93 ms` (driver init, primary context retain, and JIT compilation of `PAIR_PTX` + `GRID_PTX` on CC 12.0).
- **Pose generation:** Pose `0` is the crystal identity pose; poses `1..batch_size` are deterministic `SplitMix64` SE(3) + torsion-subtree perturbations spanning the `box.json` search volume (with ~10% extending up to `1.0` Å outside box faces to exercise harmonic box penalties).
- **Measured boundaries per timed call (`evaluate_poses_grid_gpu`):**
  - `wall_ms`: host wall time around the full `evaluate_poses_grid_gpu` call (includes stream/event creation, 6× `cuMemAlloc_v2`, HtoD, kernel, DtoH, host finiteness scan, and 6× `cuMemFree_v2` teardown).
  - `htod_ms`: host-to-device copy of templates, pairs, weights, and `pose_coords` + stream sync.
  - `kernel_ms`: GPU kernel execution measured by `cuEventElapsedTime`.
  - `dtoh_ms`: device-to-host copy of `outputs` and `atom_grads`.
  - `overhead_ms`: `wall_ms - (htod_ms + kernel_ms + dtoh_ms)` (CUDA alloc/free, stream/event lifecycle, module function lookup, and host vec allocation/validation).

---

## 4. Correctness Gate vs. FP64 CPU Reference

### 4.1 Crystal Identity Pose Sanity Check

GPU (`ThreadPerPose` & `WarpPerPose`) energies match `ferrumdock score-complex --mode grid` (CPU FP64 reference) to ~`1e-6` kcal/mol:

| Complex | GPU `inter` (kcal/mol) | GPU `intra` (kcal/mol) | GPU `box` (kcal/mol) | GPU `total` (kcal/mol) | `score-complex` CPU `search_objective` | Max Energy Abs Err | Max Interior Grad Abs Err | Boundary Jumps |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `3ptb` | -5.801462 | -0.043509 | 0.000000 | -5.844971 | -5.844970 | `1.173e-6` | `1.086e-6` | 0 |
| `1stp` | -9.016627 | -0.186419 | 0.000000 | -9.203046 | -9.203044 | `9.939e-7` | `1.745e-6` | 0 |
| `10gs` | -11.312193 | -1.563179 | 0.000000 | -12.875372 | -12.875374 | `1.581e-6` | `1.208e-6` | 1 |
| `1hsg` | -18.374460 | -1.674751 | 0.000000 | -20.049212 | -20.049209 | `2.971e-6` | `1.326e-6` | 0 |

### 4.2 Perturbed 1,024-Pose Accuracy Summary (8,192 Pose Evaluations Checked)

| Complex | Mapping | Poses Checked | Max Energy Abs Err | Max Energy Rel Err | Max Interior Grad Err | Max All-Atom Grad Err | Boundary Grad Jumps | Status Mismatches |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `3ptb` | `ThreadPerPose` | 1024 | `4.143e-3` | `6.748e-6` | `1.651e-5` | `4.397e-4` | 0 | 0 |
| `3ptb` | `WarpPerPose` | 1024 | `4.760e-3` | `6.629e-6` | `1.651e-5` | `4.397e-4` | 0 | 0 |
| `1stp` | `ThreadPerPose` | 1024 | `6.344e-3` | `1.816e-6` | `2.956e-5` | `8.722e-4` | 0 | 0 |
| `1stp` | `WarpPerPose` | 1024 | `2.069e-2` | `2.163e-6` | `2.956e-5` | `8.722e-4` | 0 | 0 |
| `10gs` | `ThreadPerPose` | 1024 | `3.022e-2` | `3.632e-6` | `1.126e-4` | `1.028e0` | 25 | 0 |
| `10gs` | `WarpPerPose` | 1024 | `2.131e-2` | `3.751e-6` | `1.126e-4` | `1.028e0` | 25 | 0 |
| `1hsg` | `ThreadPerPose` | 1024 | `6.868e-2` | `1.363e-6` | `6.768e-5` | `2.039e-3` | 82 | 0 |
| `1hsg` | `WarpPerPose` | 1024 | `2.620e-2` | `1.125e-6` | `6.768e-5` | `2.039e-3` | 82 | 0 |

**Interpretation of errors:**
- **Energy precision:** Relative energy error never exceeds `6.75e-6` across all `8,192` checked pose evaluations (absolute errors of `4e-3`–`6.9e-2` kcal/mol arise solely on random perturbed poses with large steric clashes where `|E| ~ 10^3–10^4` kcal/mol, consistent with FP32 mantissa precision).
- **Interior gradient precision:** Away from `C^0` piecewise derivative discontinuities (`1e-4` guard), max gradient error is `1.65e-5`–`1.13e-4` kcal/(mol·Å).
- **Boundary gradient jumps (`10gs` = `25`, `1hsg` = `82`):** Every jump > `1e-3` occurs at a lattice cell face, box face, or pair-ramp kink. Specifically, in `10gs` pose 0 (the crystal ligand), atom 7 has `y = 8.924` Å with `origin_y = -3.826` Å, giving `(y - origin_y) / 0.375 = 12.750 / 0.375 = 34.0` exactly: FP64 computes `u = 33.99999936` (cell `33`, `t ≈ 1.0`) while FP32 computes `34.0f` (cell `34`, `t = 0.0`). Both evaluate the identical trilinear energy (`1.58e-6` err), while the one-sided left vs. right cell slopes differ by `1.0278` kcal/(mol·Å) across the `C^0` lattice plane.

---

## 5. Blackwell Throughput & Latency Profile (`ThreadPerPose` vs `WarpPerPose`)

All 56 configurations completed `10` warm-up runs and `100` timed iterations (`med` = median, `p95` = 95th percentile, times in ms).

### 5.1 `3ptb` (9 XS atoms, 1 torsion, 6 intra pairs)

| Batch | Mapping | Wall Med (ms) | Wall P95 (ms) | HtoD Med (ms) | Kernel Med (ms) | DtoH Med (ms) | Overhead Med (ms) | Wall Poses/s | Kernel Poses/s | Kernel Speedup (Warp/Thread) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `ThreadPerPose` | 0.049 | 0.061 | 0.011 | 0.013 | 0.009 | 0.015 | 20,595 | 74,405 | — |
| 1 | `WarpPerPose` | 0.040 | 0.051 | 0.011 | 0.005 | 0.009 | 0.015 | 24,705 | 186,012 | **2.50×** |
| 16 | `ThreadPerPose` | 0.049 | 0.060 | 0.011 | 0.014 | 0.009 | 0.015 | 323,513 | 1,166,861 | — |
| 16 | `WarpPerPose` | 0.041 | 0.052 | 0.011 | 0.006 | 0.009 | 0.015 | 385,886 | 2,857,143 | **2.45×** |
| 64 | `ThreadPerPose` | 0.057 | 0.066 | 0.011 | 0.018 | 0.011 | 0.018 | 1,113,867 | 3,613,370 | — |
| 64 | `WarpPerPose` | 0.046 | 0.054 | 0.012 | 0.006 | 0.011 | 0.018 | 1,384,367 | 10,416,666 | **2.88×** |
| 256 | `ThreadPerPose` | 0.077 | 0.090 | 0.013 | 0.022 | 0.016 | 0.025 | 3,319,567 | 11,527,378 | — |
| 256 | `WarpPerPose` | 0.060 | 0.072 | 0.012 | 0.006 | 0.016 | 0.026 | 4,280,614 | 43,956,043 | **3.81×** |
| 1024 | `ThreadPerPose` | 0.110 | 0.120 | 0.015 | 0.024 | 0.023 | 0.048 | 9,346,989 | 43,184,886 | — |
| 1024 | `WarpPerPose` | 0.091 | 0.102 | 0.015 | 0.005 | 0.023 | 0.048 | 11,256,273 | 193,939,388 | **4.49×** |
| 4096 | `ThreadPerPose` | 0.236 | 0.257 | 0.024 | 0.024 | 0.067 | 0.121 | 17,372,016 | 172,739,542 | — |
| 4096 | `WarpPerPose` | 0.219 | 0.233 | 0.024 | 0.007 | 0.067 | 0.120 | 18,740,806 | 558,951,971 | **3.24×** |
| 16384 | `ThreadPerPose` | 0.875 | 0.922 | 0.092 | 0.026 | 0.218 | 0.539 | 18,723,309 | 636,024,831 | — |
| 16384 | `WarpPerPose` | 0.866 | 0.918 | 0.091 | 0.016 | 0.218 | 0.541 | **18,929,256** | **1,055,670,110** | **1.66×** |

### 5.2 `1stp` (16 XS atoms, 6 torsions, 55 intra pairs)

| Batch | Mapping | Wall Med (ms) | Wall P95 (ms) | HtoD Med (ms) | Kernel Med (ms) | DtoH Med (ms) | Overhead Med (ms) | Wall Poses/s | Kernel Poses/s | Kernel Speedup (Warp/Thread) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `ThreadPerPose` | 0.069 | 0.072 | 0.011 | 0.034 | 0.009 | 0.015 | 14,466 | 29,495 | — |
| 1 | `WarpPerPose` | 0.041 | 0.050 | 0.011 | 0.006 | 0.009 | 0.015 | 24,537 | 180,115 | **6.11×** |
| 16 | `ThreadPerPose` | 0.088 | 0.092 | 0.011 | 0.051 | 0.010 | 0.016 | 182,412 | 314,465 | — |
| 16 | `WarpPerPose` | 0.043 | 0.045 | 0.011 | 0.006 | 0.010 | 0.016 | 370,765 | 2,604,167 | **8.28×** |
| 64 | `ThreadPerPose` | 0.127 | 0.131 | 0.011 | 0.084 | 0.012 | 0.020 | 502,542 | 762,195 | — |
| 64 | `WarpPerPose` | 0.049 | 0.057 | 0.011 | 0.006 | 0.012 | 0.020 | 1,297,490 | 10,416,666 | **13.67×** |
| 256 | `ThreadPerPose` | 0.177 | 0.180 | 0.013 | 0.113 | 0.019 | 0.032 | 1,448,406 | 2,272,727 | — |
| 256 | `WarpPerPose` | 0.071 | 0.079 | 0.013 | 0.006 | 0.019 | 0.033 | 3,609,090 | 41,666,665 | **18.33×** |
| 1024 | `ThreadPerPose` | 0.231 | 0.243 | 0.017 | 0.116 | 0.034 | 0.065 | 4,424,310 | 8,837,338 | — |
| 1024 | `WarpPerPose` | 0.123 | 0.133 | 0.017 | 0.007 | 0.033 | 0.065 | 8,306,261 | 139,737,993 | **15.81×** |
| 4096 | `ThreadPerPose` | 0.543 | 0.586 | 0.036 | 0.126 | 0.111 | 0.270 | 7,540,188 | 32,479,066 | — |
| 4096 | `WarpPerPose` | 0.428 | 0.443 | 0.036 | 0.016 | 0.110 | 0.266 | 9,576,168 | 263,917,527 | **8.13×** |
| 16384 | `ThreadPerPose` | 1.523 | 1.673 | 0.166 | 0.126 | 0.356 | 0.875 | 10,757,835 | 129,916,266 | — |
| 16384 | `WarpPerPose` | 1.342 | 1.437 | 0.154 | 0.048 | 0.344 | 0.796 | **12,206,347** | **339,297,556** | **2.61×** |

### 5.3 `10gs` (33 XS atoms, 16 torsions, 403 intra pairs)

| Batch | Mapping | Wall Med (ms) | Wall P95 (ms) | HtoD Med (ms) | Kernel Med (ms) | DtoH Med (ms) | Overhead Med (ms) | Wall Poses/s | Kernel Poses/s | Kernel Speedup (Warp/Thread) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `ThreadPerPose` | 0.202 | 0.205 | 0.011 | 0.163 | 0.009 | 0.019 | 4,949 | 6,143 | — |
| 1 | `WarpPerPose` | 0.053 | 0.058 | 0.011 | 0.013 | 0.009 | 0.019 | 18,949 | 74,228 | **12.08×** |
| 16 | `ThreadPerPose` | 0.255 | 0.263 | 0.011 | 0.211 | 0.010 | 0.022 | 62,723 | 75,850 | — |
| 16 | `WarpPerPose` | 0.058 | 0.059 | 0.011 | 0.014 | 0.010 | 0.022 | 275,290 | 1,116,071 | **14.71×** |
| 64 | `ThreadPerPose` | 0.345 | 0.351 | 0.012 | 0.291 | 0.014 | 0.028 | 185,725 | 220,070 | — |
| 64 | `WarpPerPose` | 0.068 | 0.074 | 0.012 | 0.014 | 0.014 | 0.028 | 939,836 | 4,464,286 | **20.29×** |
| 256 | `ThreadPerPose` | 0.582 | 0.591 | 0.015 | 0.501 | 0.021 | 0.045 | 440,179 | 511,084 | — |
| 256 | `WarpPerPose` | 0.099 | 0.102 | 0.014 | 0.016 | 0.021 | 0.048 | 2,598,365 | 16,494,845 | **32.27×** |
| 1024 | `ThreadPerPose` | 0.713 | 0.837 | 0.023 | 0.513 | 0.058 | 0.119 | 1,435,853 | 1,995,386 | — |
| 1024 | `WarpPerPose` | 0.213 | 0.229 | 0.023 | 0.026 | 0.056 | 0.109 | 4,800,874 | 39,751,552 | **19.92×** |
| 4096 | `ThreadPerPose` | 1.246 | 1.295 | 0.084 | 0.511 | 0.183 | 0.467 | 3,287,523 | 8,013,523 | — |
| 4096 | `WarpPerPose` | 0.844 | 0.915 | 0.082 | 0.077 | 0.185 | 0.500 | 4,851,468 | 53,222,455 | **6.64×** |
| 16384 | `ThreadPerPose` | 3.341 | 3.862 | 0.365 | 0.558 | 0.669 | 1.748 | 4,904,311 | 29,349,384 | — |
| 16384 | `WarpPerPose` | 2.929 | 3.206 | 0.349 | 0.284 | 0.663 | 1.634 | **5,593,545** | **57,729,170** | **1.97×** |

### 5.4 `1hsg` (45 XS atoms, 14 torsions, 786 intra pairs)

| Batch | Mapping | Wall Med (ms) | Wall P95 (ms) | HtoD Med (ms) | Kernel Med (ms) | DtoH Med (ms) | Overhead Med (ms) | Wall Poses/s | Kernel Poses/s | Kernel Speedup (Warp/Thread) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `ThreadPerPose` | 0.322 | 0.327 | 0.011 | 0.280 | 0.009 | 0.022 | 3,101 | 3,575 | — |
| 1 | `WarpPerPose` | 0.062 | 0.066 | 0.011 | 0.020 | 0.009 | 0.022 | 16,016 | 50,607 | **14.16×** |
| 16 | `ThreadPerPose` | 0.460 | 0.478 | 0.012 | 0.411 | 0.011 | 0.026 | 34,774 | 38,903 | — |
| 16 | `WarpPerPose` | 0.073 | 0.082 | 0.012 | 0.025 | 0.011 | 0.026 | 218,703 | 651,042 | **16.74×** |
| 64 | `ThreadPerPose` | 0.669 | 0.686 | 0.012 | 0.610 | 0.015 | 0.032 | 95,677 | 104,921 | — |
| 64 | `WarpPerPose` | 0.086 | 0.094 | 0.012 | 0.025 | 0.015 | 0.034 | 741,586 | 2,604,167 | **24.82×** |
| 256 | `ThreadPerPose` | 1.097 | 1.114 | 0.016 | 0.997 | 0.025 | 0.060 | 233,286 | 256,896 | — |
| 256 | `WarpPerPose` | 0.125 | 0.146 | 0.016 | 0.024 | 0.025 | 0.061 | 2,046,150 | 10,796,221 | **42.03×** |
| 1024 | `ThreadPerPose` | 1.286 | 1.356 | 0.027 | 1.031 | 0.072 | 0.155 | 796,301 | 992,895 | — |
| 1024 | `WarpPerPose` | 0.302 | 0.337 | 0.027 | 0.050 | 0.072 | 0.152 | 3,393,543 | 20,343,293 | **20.49×** |
| 4096 | `ThreadPerPose` | 2.124 | 2.384 | 0.122 | 1.035 | 0.260 | 0.707 | 1,928,231 | 3,955,867 | — |
| 4096 | `WarpPerPose` | 1.125 | 1.268 | 0.111 | 0.153 | 0.242 | 0.619 | 3,640,816 | 26,747,466 | **6.76×** |
| 16384 | `ThreadPerPose` | 5.308 | 5.610 | 0.677 | 1.085 | 0.920 | 2.626 | 3,086,551 | 15,106,364 | — |
| 16384 | `WarpPerPose` | 4.846 | 5.223 | 0.707 | 0.575 | 0.924 | 2.641 | **3,380,672** | **28,512,558** | **1.89×** |

---

## 6. Bottleneck Analysis

### 6.1 Host Per-Call Allocation & PCIe Transfer Overhead Dominates `evaluate_poses_grid_gpu`

In `crates/fd-cuda/src/grid.rs`, every call to `evaluate_poses_grid_gpu` performs:
1. `cuStreamCreate`, `cuModuleGetFunction`, and 2× `cuEventCreate`;
2. **6× `cuMemAlloc_v2`** (for atom templates, intra pairs, weights, coords, outputs, and atom gradients);
3. **HtoD copies** of `pose_coords` (`16 B × num_atoms × num_poses`, up to `11.25 MiB` for `1hsg` @ `16384`) + static templates/pairs/weights + stream sync;
4. Kernel launch + event sync;
5. **DtoH copies** of `outputs` + `atom_grads` (up to `11.56 MiB` for `1hsg` @ `16384`) + host `Vec` zero-initialization & finiteness scan;
6. **6× `cuMemFree_v2`** + stream/event destruction on drop.

At `batch = 16384` with `WarpPerPose`:
- `3ptb`: kernel is **1.8%** of wall time (`0.016 ms` / `0.866 ms`); transfers are **35.7%** (`0.309 ms`); host alloc/free/sync overhead is **62.5%** (`0.541 ms`).
- `10gs`: kernel is **9.7%** of wall time (`0.284 ms` / `2.929 ms`); transfers are **34.6%** (`1.012 ms`); host alloc/free/sync overhead is **55.8%** (`1.634 ms`).
- `1hsg`: kernel is **11.9%** of wall time (`0.575 ms` / `4.846 ms`); transfers are **33.7%** (`1.631 ms`); host alloc/free/sync overhead is **54.5%** (`2.641 ms`).

At small batches (`batch = 1..64`, relevant to single-ligand CPU-driven line search), `WarpPerPose` wall latency floors at `~0.040–0.086 ms` regardless of how small the kernel (`0.005–0.025 ms`) is. A CPU-driven BFGS/Armijo loop paying `~0.05–0.30 ms` per step/trial over PCIe would spend **>80–95%** of wall time outside kernel compute.

### 6.2 Why `WarpPerPose` Dominates `ThreadPerPose` on Blackwell (188 SMs)

`WarpPerPose` achieves **1.66×–42.03× faster kernel execution** than `ThreadPerPose` across every single `(complex, batch_size)` cell tested:
1. **SM utilization on 188 SMs:** Both kernels launch `128` threads/block. `ThreadPerPose` processes `128` poses/block, so at `batch = 256`, `1024`, `4096`, and `16384` it launches only `2`, `8`, `32`, and `128` blocks—leaving **at least 60 of 188 SMs (32%) idle even at 16,384 poses**! By contrast, `WarpPerPose` processes `4` poses/block (`4` warps/block), launching `64`, `256`, `1024`, and `4096` blocks and saturating all `188` SMs from `batch = 1024` upward.
2. **Intramolecular pair scaling (`786` pairs in `1hsg`):** In `ThreadPerPose`, a single thread iterates sequentially over `45` atoms and `786` intra pairs (each calling two `expf` evaluations), so `kernel_ms` grows **39×** from `3ptb` (`0.026 ms`) to `1hsg` (`1.085 ms`) at `batch = 16384`. `WarpPerPose` strides both atom and intra-pair loops across 32 warp lanes (`~25` pair iterations/lane for `1hsg`), keeping `1hsg` @ `batch = 256` at `0.024 ms` vs `0.997 ms` (**42.03× speedup**) and `1hsg` @ `batch = 16384` at `0.575 ms` vs `1.085 ms` (**1.89× speedup**).
3. **Register pressure & `atomicAdd` trade-off:** `WarpPerPose` trades 32-lane parallelism for `__shfl_xor_sync` reductions and FP32 `atomicAdd` updates on `out_atom_grads`. On `3ptb` (only 9 heavy atoms, 6 intra pairs), 23 warp lanes sit idle during the atom loop, yet `WarpPerPose` still wins by `1.66×` at `16384` poses because `128` blocks of `ThreadPerPose` cannot fill `188` SMs. On `10gs`/`1hsg` (`403`/`786` intra pairs), `WarpPerPose` wins by `6.6×–42×` at typical MC trajectory batch sizes (`64..4096`).

### 6.3 Receptor Grid Construction Time

CPU grid generation in FP64 (`build_receptor_grid_f32` at `0.375` Å spacing, even with an 8 Å spatial hash) takes **`1.92–2.16 s`** per complex (`~8.3 s` for all 4), whereas HtoD upload takes only **`1.97–2.29 ms`**. For single-receptor docking or multi-ligand screening (FD-010), receptor grid build is amortized across ligands/poses; for heterogeneous paired-receptor screening (FD-011), moving receptor grid construction to CUDA will become worthwhile once docking search is GPU-resident.

---

## 7. FD-005 Feasibility Decision: **PROCEED**

### Rationale
1. **Correctness is established:** Across 8,192 real complex pose evaluations (`3ptb`, `1stp`, `10gs`, `1hsg`), FP32 GPU energies match the FP64 CPU reference within `6.75e-6` relative error (`<= 2.97e-6` kcal/mol on crystal poses), interior gradients match within `1.13e-4` kcal/(mol·Å), and all singular/status flags match (`0` mismatches). All larger gradient diffs (`10gs` `1.028`) are explained and isolated to `C^0` trilinear cell faces.
2. **Compute throughput strongly justifies device local optimization:** At `batch = 1024..16384`, `WarpPerPose` evaluates **20.3M–1.056B poses/sec** in kernel time (`0.050–0.575 ms` for 45-atom `1hsg`, `0.005–0.016 ms` for 9-atom `3ptb`).
3. **Host-driven optimization would be bottlenecked by PCIe and `cuMemAlloc`:** Because `88%–97%` of `evaluate_poses_grid_gpu` wall time is per-call allocation/teardown and HtoD/DtoH coordinate/gradient traffic, **FD-006 must implement local BFGS + Armijo backtracking directly inside CUDA kernels** (evaluating torsion kinematics, grid lookups, intra pairs, `J^T g_X` projection, and BFGS step updates on device without per-iteration host round-trips).

### Bounded Follow-Up Recommendations
- **FD-006 (Immediate next milestone):**
  - Use a **warp-per-pose** (or configurable warp/block-cooperative) device local-optimizer layout so `188`-SM GPUs reach high occupancy from `~256–1024` concurrent trajectories and parallelize `J^T g_X`, `403..786` intra pairs, and `6+N_tor` (`7..22` DOF) BFGS dense/packed updates across warp lanes.
  - Keep all pose coordinates, `out_atom_grads`, and BFGS Hessian/history buffers device-resident across local-solve iterations; only upload initial poses once and download final converged poses/energies/statuses.
  - Keep `WarpPerPose` / `ThreadPerPose` accumulation differences and `C^0` cell-face FP32 boundary crossing behavior documented when comparing matched-start CPU vs. GPU local trajectories.
- **FD-004 host-eval follow-up (non-blocking):** If host-batched `evaluate_poses_grid_gpu` is retained for testing/rescoring, add a reusable device workspace on `CudaSession` to eliminate the `54%–63%` per-call `cuMemAlloc_v2`/`cuMemFree_v2` overhead.
- **FD-011 (Deferred):** Evaluate GPU receptor-grid construction once paired-receptor turnover replaces local search as the dominant runtime cost.
