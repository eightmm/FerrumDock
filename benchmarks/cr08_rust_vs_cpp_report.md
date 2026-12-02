# CR-08 Blackwell CUDA C++ vs Rust (`cuda-oxide`) Benchmark Report

Status: measured on one live NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition GPU (CC 12.0, driver 580.178.04) across 48 paired runs (`4 complexes × 3 seeds × 2 scoring profiles × 2 optimizers`) plus `GpuMcWorkspace::new_rust` device-resident MC chunks. Raw data: [`cr08_manifest.json`](cr08_manifest.json). Harness: [`crates/fd-cuda/examples/cr08_rust_vs_cpp_bench.rs`](../crates/fd-cuda/examples/cr08_rust_vs_cpp_bench.rs).

## Summary by sweep (fixed 8 chains × 16 MC steps × 128 local evaluations, 0.375 A grid)

| Scoring | Optimizer | Paired runs | Geomean wall ratio (`cpp/rust`) | Median wall ratio (`cpp/rust`) | Max `|top1 dE|` | Max paired `local_opt dE` | `success@2A` (`cpp` / `rust`) | Median `rust / mc-chunk` speedup |
|---|---|---:|---:|---:|---:|---:|---|---:|
| `vina` | `opt00` | 12 | 1.265x | 1.291x | 4.1896 | 183.70 | 5/12 vs 3/12 | 2.43x |
| `vina` | `opt01` | 12 | 0.962x | 0.976x | 4.6973 | 135.66 | 6/12 vs 4/12 | 2.78x |
| `vinardo` | `opt00` | 12 | 1.229x | 1.273x | 3.1140 | 197.13 | 4/12 vs 1/12 | 2.45x |
| `vinardo` | `opt01` | 12 | 0.987x | 1.006x | 1.3936 | 39.47 | 4/12 vs 7/12 | 2.69x |

> Note: `cpp/rust > 1.0x` indicates Rust host-MC wall time is faster than CUDA C++ bundled PTX. Quality metrics use direct heavy-atom receptor-frame RMSD against `crystal_ligand_heavy.json` (`<= 2.0 A`).

## Agreement and Divergence Diagnosis

- **Grid build and pose evaluation parity:** On Vina, direct 8-pose grid energy evaluation between C++ and Rust PTX agreed to `0.000` on `3ptb` and `1stp`, and `<= 1.221e-4` on `1hsg` and `10gs`.
- **Host-driven MC / random-start `local_opt` trajectory divergence:** While near-crystal `cuda_rust_cr05_local_opt` passes within `< 1e-4` (3 steps) and `< 0.25` (150 steps), unconstrained box-random starts (`start_poses`) frequently hit steric overlaps with large gradients and ramp/cutoff kinks. Tiny FP32 ULP differences between `exp_f32_ptx` (`ex2.approx.f32`), software `sincos_f32`, and FMA contraction vs CUDA libdevice `expf`/`sincosf` flip Armijo line-search acceptance and curvature-reset branches over 128 iterations, diverging to distinct local minima (up to `197.13 kcal/mol` on a clashing random start).
- **Optimizer comparison:** Host-driven `opt00` BFGS runs 1.23x–1.26x faster in Rust (`geomean`), whereas `opt00` `success@2A` trails C++ (`3/12` vs `5/12` Vina; `1/12` vs `4/12` Vinardo). Host-driven `opt01` L-BFGS is within `1.0%–3.8%` geomean wall time (`0.962x` Vina, `0.987x` Vinardo) and reaches `7/12` vs `4/12` `success@2A` on Vinardo (`4/12` vs `6/12` on Vina).
- **Device-resident MC (`mc-chunk`):** Executing all 16 MC steps inside `GpuMcWorkspace::new_rust` removes host loop round-trip overhead and runs **2.43x–2.78x faster** (median) than host-driven MC (e.g. `45–47 ms` on `3ptb`, `836–864 ms` on `1hsg`).
- **Gate decision:** Retain CUDA C++ bundled PTX as the default (`cpp`) while keeping `--cuda-kernels rust` opt-in. Full CR-08 cutover remains open pending multi-complex quality parity under matched libdevice-grade `expf`/math lowering, wider target diversity, Compute Sanitizer checks, and `D-015` licensing.

## Reproduce

```bash
flock /tmp/fd-gpu-bench.lock cargo run --release --locked --offline -p fd-cuda --example cr08_rust_vs_cpp_bench -- --cases 3ptb,1stp,1hsg,10gs --seeds 42,43,44 --scoring vina --optimizer opt00 --include-mc-chunk
```
