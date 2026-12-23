# P9 Real GPU/CPU Throughput, Memory & G0/G1 Overhead Benchmark — 2026-12-23

Status: **GPU VERIFIED / BENCHMARKED (single-GPU RTX PRO 6000 Blackwell)**

## 1. Environment & Provenance

- GPU 0: `NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition` (CC `12.0`, 188 SMs, 97,887 MiB VRAM, driver `580.178.04`, UUID `GPU-0fd33b38-8199-8283-5177-c497fac6a191`)
- CPU / Host: `Intel(R) Core(TM) i5-14600KF` (20 threads), 125 GiB RAM, Linux `7.0.0-44-generic` x86_64
- Baseline binary (pinned): `data/local/adv_scoring_baseline/ferrumdock-baseline` (SHA-256 `c3cb0bf45bf5335565c93c27135a0075cfbf8200c1c0ad2897294d58294c242c`)
- New release binary: `target/release/ferrumdock` (SHA-256 `dfe322006aed732f2c39f54cea08181f97419f043cfc90dbc9f4f35af5840474`)
- Bundled PTX: `kernels/rust-ptx/fd_cuda_kernels.ptx` (SHA-256 `4d26f6155d362eef8596b2852e1d666e58888b4dc565ae2eec45d196618d3af9`, `sm_75`, ISA 7.0)
- Script: `benchmarks/empirical_scoring/run_throughput_bench.py` (5 interleaved repeats with reversed order on odd reps after warmup for `dock`; warmup + 5/5/3 repeats for `screen`)
- Raw JSON: `benchmarks/results/p9_throughput_gpu_2026-12-23/summary.json`

## 2. Live Single-GPU Regression Suites (Completed Prior to Benchmark)

| Suite | Command | Result | Wall Time |
| --- | --- | --- | ---: |
| `fd-cuda --lib` | `cargo test -p fd-cuda --lib --locked --offline -- --include-ignored --test-threads=1` | **151 passed, 0 failed, 0 ignored** (all **26** `live_*` GPU kernel tests passed) | 448.03 s |
| `fd-cli --test dock_real_pdb` | `cargo test -p fd-cli --test dock_real_pdb --test screen_cli --locked --offline -- --ignored --test-threads=1 --skip live_two_device_screen_preserves_task_identity` | **11 passed, 0 failed** | 689.74 s |
| `fd-cli --test screen_cli` | (same command) | **12 passed, 0 failed** (`live_two_device_screen_preserves_task_identity` skipped: single visible GPU) | 503.41 s |

## 3. G0 (OFF) & G1 (ON) End-to-End Overhead (`dock`, `exhaustiveness=8, mc-steps=8, local-evals=64, cpu-threads=1`)

| Complex | Backend | Base Med (ms) | New Default Med (ms) | **G0 OFF Δ %** (Target `<= +1%`) | New `empirical-core-v1` Med (ms) | **G1 ON Δ %** (Target `<= +10%`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `10gs` | `cpu` | 982.7 | 968.1 | **-1.49%** | 933.5 | **-3.57%** |
| `10gs` | `cuda` | 12,045.7 | 12,111.3 | **+0.54%** | 12,055.1 | **-0.46%** |
| `1stp` | `cpu` | 902.7 | 904.3 | **+0.18%** | 901.1 | **-0.35%** |
| `1stp` | `cuda` | 11,912.0 | 11,447.0 | **-3.90%** | 11,916.9 | **+4.10%** |

Notes:
- All 4 G0 OFF comparisons are within `<= +0.54%` (meeting the `<= +1%` goal; `1stp cuda` samples overlapped tightly: base `11,319–12,278 ms`, new `11,295–11,940 ms`).
- All 4 G1 ON (`--pose-ranking empirical-core-v1`) comparisons are within `<= +4.10%` (meeting the `<= +10%` goal).
- Note on CUDA `dock` absolute time (~11.5–12.1 s): dominated by per-process CUDA driver initialization + JIT compilation of `sm_75` PTX onto `sm_120` Blackwell (not search compute).

## 4. CUDA `screen` Throughput (`1stp`, `--policy-preset resident-wide@1 --result-db`, `exhaustiveness=16, mc-steps=8, local-evals=64, num-modes=3`)

| Ligands | Repeats | Med Wall (s) | p95 Wall (s) | Throughput (lig/s) | Peak Host RSS (MiB) | Total Device `memory.used` (MiB)* |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 5 | 12.049 | 12.075 | 0.08 | 391.3 | 49,559 |
| 32 | 5 | 12.783 | 13.048 | 2.50 | 392.0 | 49,559 |
| 256 | 3 | 20.327 | 20.327 | **12.59** | **392.5** | 49,559 |

`*` `nvidia-smi --query-gpu=memory.used` reports total device memory across the workstation GPU (baseline ~49.5 GiB already occupied externally before/after process exit; sampled post-run value did not exceed baseline). Dedicated intra-process VRAM profiling requires `cudaMemGetInfo` inside the process or Nsight Systems/Compute.

Key observations:
- **Flat Host RSS scaling**: Peak RSS grew by only **`+1.2 MiB`** from `1` → `256` ligands (`391.3 → 392.5 MiB`).
- **Amortized steady-state throughput**: Marginal throughput between `n=32` (`12.783 s`) and `n=256` (`20.327 s`) is `(256 - 32) / (20.327 - 12.783) ≈ 29.7 lig/s`, confirming the ~12 s baseline is per-process CUDA init/PTX-JIT cost.
- **Not run in this session**: `1,024 / 10,000 / 100,000` ligand sustained screens, 1h/6h stability runs, external comparators (Protenix-Dock, Uni-Dock), and 2/4-GPU scaling (only 1 visible GPU on this host).
