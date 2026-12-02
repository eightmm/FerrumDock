# CR-08 Blackwell CUDA C++ vs Rust (`cuda-oxide`) Benchmark Report

Status: measured on one live NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition GPU (CC 12.0, driver 580.178.04, CUDA Driver API 13000) across 48 paired runs (`4 complexes x 3 seeds x 2 scoring profiles x 2 optimizers`) plus supplementary `GpuMcWorkspace::new_rust` device-resident MC timings. Raw data and provenance: [`cr08_manifest.json`](cr08_manifest.json). Harness: [`crates/fd-cuda/examples/cr08_rust_vs_cpp_bench.rs`](../crates/fd-cuda/examples/cr08_rust_vs_cpp_bench.rs).

## Matched Host-MC Comparison (8 chains x 16 MC steps x 128 local evaluations, 0.375 A grid)

| Scoring | Optimizer | Paired runs | Geomean wall ratio (`cpp/rust`) | Median wall ratio (`cpp/rust`) | Max abs top1 dE | Max paired `local_opt dE` | `success@2A` (`cpp` / `rust`) |
|---|---|---:|---:|---:|---:|---:|---|
| `vina` | `opt00` | 12 | 1.265x | 1.291x | 4.1896 | 183.70 | 5/12 vs 3/12 |
| `vina` | `opt01` | 12 | 0.962x | 0.976x | 4.6973 | 135.66 | 6/12 vs 4/12 |
| `vinardo` | `opt00` | 12 | 1.229x | 1.273x | 3.1140 | 197.13 | 4/12 vs 1/12 |
| `vinardo` | `opt01` | 12 | 0.987x | 1.006x | 1.3936 | 39.47 | 4/12 vs 7/12 |

> Note: `cpp/rust > 1.0x` means the Rust host-MC path finished in less wall time than C++ bundled PTX. `success@2A` counts direct receptor-frame heavy-atom RMSD `<= 2.0 A` against `crystal_ligand_heavy.json`.

## Supplementary Unmatched Resident-MC Timings (`GpuMcWorkspace::new_rust`)

These runs use the same receptor grid and `17k`-scale evaluation budget but are **not** a like-for-like isolation of host round-trip overhead: host MC runs `ThreadPerPose` local optimization, maintains a host `CandidateArchive`, and evaluates direct RMSD, whereas `rust_mc_chunk` runs cooperative `WarpPerPose` inside `fd_vina_mc_chunk_f32` (`mc.rs`), seeds chain RNG via `derive_chain_rng_seed`, omits host archive/RMSD tracking, and uses distinct initial poses.

| Scoring | Optimizer | Runs | Median `rust.wall_ms / mc_chunk.wall_ms` | `3ptb` `mc_chunk` range (ms) | `1hsg` `mc_chunk` range (ms) |
|---|---|---:|---:|---:|---:|
| `vina` | `opt00` | 12 | 2.410x | 44.99–47.12 | 864.34–886.12 |
| `vina` | `opt01` | 12 | 2.733x | 51.22–55.02 | 853.08–899.57 |
| `vinardo` | `opt00` | 12 | 2.441x | 46.62–48.04 | 812.90–872.21 |
| `vinardo` | `opt01` | 12 | 2.627x | 51.30–53.24 | 836.16–861.16 |

Across all 48 runs, `rust_mc_chunk` wall time spanned `44.99–55.02 ms` on `3ptb` and `812.90–899.57 ms` on `1hsg` (median ratio range across sweeps: `2.410x–2.733x`).

## Agreement and Divergence Observations

- **Grid evaluation parity (Vina, 24 runs):** Direct 8-pose grid energy evaluation between C++ and Rust PTX agreed to `0.000` on `3ptb` and `1stp`, and `<= 1.221e-4` on `1hsg` and `10gs`. (`cr08_rust_vs_cpp_bench` skips `grid_eval` on Vinardo, so all 24 Vinardo entries record `null`.)
- **Random-start `local_opt` trajectory divergence (observed fact vs working hypothesis):** While near-crystal `cuda_rust_cr05_local_opt` passes within `< 1e-4` (3 steps) and `< 0.25` (150 steps), unconstrained box-random starts (`start_poses`) diverged by up to `197.13 kcal/mol` on matched 128-iteration local optimizations (`agreement_check` logs only final pose and energy deltas). As a **working hypothesis** (unmeasured directly because intermediate gradients/Armijo steps are not logged), small FP32 differences between `ex2.approx.f32`, software `sincos_f32`, and FMA lowering vs CUDA libdevice `expf`/`sincosf` may flip line-search acceptance or curvature resets on colliding random starts.
- **Optimizer comparison:** Host-driven `opt00` BFGS ran `1.229x–1.265x` faster (geomean wall time) in Rust, while `opt00` `success@2A` trailed C++ (`3/12` vs `5/12` Vina; `1/12` vs `4/12` Vinardo). Host-driven `opt01` L-BFGS was `~1.3%–3.9%` slower in geomean wall time (`0.962x` Vina, `0.987x` Vinardo) and achieved `7/12` vs `4/12` `success@2A` on Vinardo (`4/12` vs `6/12` on Vina).
- **Gate decision:** Retain CUDA C++ bundled PTX as the validated default (`cpp`) while keeping `--cuda-kernels rust` opt-in. Full CR-08 cutover remains open pending controlled math parity investigation, larger target diversity, Compute Sanitizer checks, and `D-015` licensing.

## Reproduce

```bash
export CARGO_TARGET_DIR=/tmp/fd-target-cr08
for pair in "vina opt00" "vina opt01" "vinardo opt00" "vinardo opt01"; do
  set -- $pair
  flock /tmp/fd-gpu-bench.lock cargo run --release --locked --offline -p fd-cuda --example cr08_rust_vs_cpp_bench -- \
    --cases 3ptb,1stp,1hsg,10gs --seeds 42,43,44 --scoring "$1" --optimizer "$2" --include-mc-chunk \
    --json "/tmp/cr08_${1}_${2}.json"
done
```
