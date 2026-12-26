# Native CUDA screen throughput — working tree based on ea330151

This is the native MC path, **not** Vina reference parity. Same 139 distinct prepared pocket-v1 ligands and 3PTB receptor/box as [the earlier timing test](NATIVE_FOLLOWUP.md). Seed 42, batches 64/64/11, 9 modes, one shared RTX PRO 6000 Blackwell Max-Q, driver 580.178.04. GPU jobs serialized by local advisory lock; external utilization not controlled. No related crystal poses, so no accuracy comparison. [Commands and manifest](../../../docs/external-benchmark-runner.md#same-receptor-stream-comparison). Every batch wall is counted once including process startup, GPU work and application output; staging and benchmark parsing are outside the timer. The built-in `packed_launches` counter here counts resident stream waves, **not** individual CUDA kernel launches.

## Window ablation, original scheduler

| Arm | Completed | Process seconds | Ligands/s | Resident waves |
|---|---:|---:|---:|---:|
| native 1024×15 auto, window 4 | 139 | 45.157 | 3.08 | 64 |
| native 1024×15 auto, window 16 + output worker | 139 | 33.004 | 4.21 | 11 |
| Uni-Dock 1.2.0 balance `--gpu_batch` | 139 | 31.269 | 4.45 | — |
| native 128×30 auto, window 16 + output worker | 139 | 18.445 | 7.54 | 11 |

The 16-task window cut wall by 26.9% at the same nominal 15,360 proposals and 128 local evaluation cap. Best printed affinities agreed on all tasks. Against the four-task window two PDBQT hashes differed (7XQZ_FPF, 8AQL_PLG), and three evaluation counts differed (also 7ZL5_IWE). No bitwise reproducibility claim. The high-throughput 128×30 arm requests **one quarter** of the proposals and is not a fixed-work improvement. In a separate 64-ligand pilot explicitly packing ragged with a 32-task window (15.36 s) did not materially outperform window 16 on independent streams (15.38 s).

## Stream refill

The previous host loop launched a round, waited for every stream and processed every snapshot before launching the next round. The new FIFO submits the next chunk of one workspace after successful settlement and candidate observation, before waiting for the next workspace. The same thread owns every context. At most one launch is outstanding per workspace; a failed, exhausted or finished stream is not resubmitted. The mixed-length live screen test compares sequential versus concurrent pose bytes, modes and work. The alternate four-warp kernel uses the existing `FD_CUDA_MC_WARPS_PER_BLOCK=4` override, not a PTX change. Default settings were not switched to the override.

## Full screen with refill, window 16 and alternate four-warp kernel

| Arm | 64 | 64 | 11 | Total seconds | Ligands/s |
|---|---:|---:|---:|---:|---:|
| Uni-Dock balance | 12.791 | 12.958 | 5.736 | 31.485 | 4.415 |
| native 1024×15 | 8.706 | 8.771 | 1.783 | 19.261 | 7.217 |

Both completed 139/139. Native throughput was 1.63× balance and 2.34× the original four-task window. This is a combined operational change, not a speedup attributable to FIFO alone. Native processed 2,100,645 proposals and 282,197,798 evaluations. All 139 pose hashes and every non-time task field matched the original 16-task run. Against window 4 there were the same two pose differences and 119 fewer actual evaluations out of 282,197,917. The old executable SHA-256 was `67ce85952e42d38692632ca6238ebf5b22d8d2fcdb51e68f9193b8c5720711f7`; refill `2b85f19c53a3adfcfa66e679115971df5785961dfd3dc338d0aa6db6320b5e17`.

```bash
FD_CUDA_MC_WARPS_PER_BLOCK=4 ferrumdock screen --manifest screen.json \
  --out-dir results --backend cuda --scoring vina --resident-mc \
  --optimizer opt00 --search-strategy mc --exhaustiveness 1024 --mc-steps 15 \
  --local-evals 128 --num-modes 9 --seed 42 --max-inflight 16 --output-worker
```

This command takes a native `fd-screen-manifest-v1`, not the two-engine timing manifest. Run one 64-task process per group for the measurement above. The tool additionally enabled stage profiling and `--overwrite` on fresh temporary output paths (which disables the second writer). The `screen` output writer may already be automatically enabled when cores permit.

## Interleaved repeat on first 24 ligands

One warm-up per arm, then three rotations of the five-arm order, 24/24 successes in each process. Median seconds: original auto 6.893, original window 16 auto 5.042, original window 16 alternate four-warps 2.941, refill window 16 alternate four-warps 2.914, Uni-Dock balance 6.157. Most of the gain was selection of the alternate kernel and wider window, **not** the FIFO change (~0.9% here). Against the first original warm-up, one task in one measured original repeat and one task in one measured refill repeat differed on at least one of pose hash or effort counters; causal attribution to refill is not supported.

## Single-complex latency (separate processes)

Seed 42, one run per fixture/arm, rotated order. Seconds include process startup (including Python import for Vina). Native 1024×15, local cap 128, 9 modes. Vina 1.2.7 CPU 8, exhaustiveness 8, 9 modes. All 16 completed.

| Fixture | Native auto | Native warp4 | Uni-Dock balance | Vina CPU |
|---|---:|---:|---:|---:|
| 3PTB | 0.405 | 0.395 | 0.787 | 0.690 |
| 1STP | 0.547 | 0.438 | 0.917 | 1.934 |
| 10GS | 1.043 | 0.694 | 1.958 | 10.519 |
| 1HSG | 1.358 | 0.810 | 2.735 | 23.458 |
| Sum | 3.353 | 2.337 | 6.397 | 36.602 |

Both native mappings matched on every recorded non-time metric, including 8,163,202 evaluations. Symmetry-aware RMSD ≤2 Å top 1 / top 9 counts: native 3/4 and 4/4, Uni-Dock 2/4 and 3/4, Vina 3/4 and 3/4. This small single-seed pilot does not establish quality parity. Single docking does not use multi-stream refill.

## CPU comparator

The first 24 ligands were also screened with the unmodified PyPI Vina 1.2.7 wheel, CPU 8, seed 42, exhaustiveness 8, one receptor and all-type maps built once, default spacing, direct refinement enabled. `dock(n_poses=20)` and `write_poses(n_poses=9)` returned 216 parseable poses. Total 113.486 s, including 0.556 s shared setup but excluding Python import. This is a different search budget and finalization path, not a matched-quality CPU/GPU ratio.
