# Vina 1.2.7 serial resident search pilot — 2026-12-19

Historical one-thread-per-block probe. The current research example uses
[warp-cooperative search and packed batches](WARP.md); its launch ABI, work
counts and outputs are not interchangeable with the binary below.

Research example only. The [CPU stream](STREAM.md) initializes each pose and
an aligned 624-word MT checkpoint. One Rust CUDA kernel runs independent
chains, consuming draws on device. It performs torsion and rigid transforms,
FP64 interpolation, intra lookup, curl and box forces, projection, incremental
BFGS, Hunt/Save decisions, Metropolis and a nine-minimum 1 Å archive per
chain. No host callback or per-iteration copy. CPU constructs maps/tables,
merges archives at 2 Å and performs direct refinement and final scoring.
This is not fully device-resident docking and does not change `dock`/`screen`.

## Reproduce

```sh
cargo build -p fd-cli --example vina127_reference --release --locked --offline
bin=target/release/examples/vina127_reference
$bin fixtures/pdb_complexes/3ptb --chains 8 --seed 42 --resident-cuda 0
$bin fixtures/pdb_complexes/3ptb --chains 8 --seed 42
cargo test -p fd-cli --example vina127_reference --locked --offline -- \
    live_resident_reference_chain --ignored --test-threads=1
```

For the shorter probes add `--steps 32` and repeat with 3ptb, 1stp, 1hsg,
10gs. `--check-cuda` is the older FP32 interpolation-only experiment; the
resident path excludes it and `--trace-prefix`. The example prints the
ordinary CPU fixed-pose diagnostics before launching the resident search.
One rigid receptor, one ligand, ≤64 retained atoms, ≤16 torsions and 1–128
chains. Unsupported work or any chain failure fails the whole request; no
fallback. Only use on hardware allowing long-running kernels. This prototype
does not yet chunk the launch, support mid-launch cancellation or implement
heterogeneous batching.

## Measured results

3PTB, seed 42, eight chains, 13,860 proposals per chain. Direct heavy-atom
RMSD, fixed receptor frame, no symmetry or PoseBusters validation. One
whole-process timing per row, including map construction and reporting.

| Path | Search evals | Top-1 kcal/mol | Top-1 Å | Best-nine Å | Wall s |
|---|---:|---:|---:|---:|---:|
| Rust CPU | 3275060 | -6.178 | 1.917 | 1.917 | 2.83 |
| Earlier hybrid (different binary, trace enabled) | 3254049 | -6.182 | 1.917 | 0.225 | 227.82 |
| FP64 resident | 3291589 | -6.202 | 1.130 | 1.130 | 42.86 |

The resident run accepted 89,620 proposals, performed 324 extra solves,
returned 72 saved poses and ran 297 direct refinement evaluations and nine
final scores. Zero final penalties. Eight first-Hunt and 72 saved-pose CPU
validation calls are separate from search. CUDA events around the launch
measured 42,343 ms; the process reached 132,992 KiB host RSS and the five
explicit device buffers totalled 37,194,784 bytes, not peak VRAM. The GPU was
**15.1× slower than CPU** in this run. Different floating-point paths produced
different trajectories; do not infer equivalent work, quality gain or a
matched-quality speedup from the hybrid comparison.

| 8 × 32 probe | CPU / GPU calls | GPU event ms | CPU / GPU wall s | GPU archive rows |
|---|---:|---:|---:|---:|
| 3PTB | 14200 / 13640 | 222 | 0.351 / 0.775 | 64 |
| 1STP | 17725 / 20992 | 996 | 0.403 / 1.544 | 47 |
| 1HSG | 47208 / 45113 | 13741 | 0.872 / 14.416 | 45 |
| 10GS | 30788 / 28775 | 6742 | 0.693 / 7.392 | 62 |

All eight short runs exited zero. The four CPU stdout files were byte-identical
to the pre-port `fef753ea` binary. Invalid ordinal 999, missing chain count,
zero chains/seed, hybrid plus resident and trace plus resident all returned
nonzero without producing ranks or switching to CPU. All 218 GPU archive rows were replayed
on CPU before merging. Across 32 GPU first trials maximum absolute energy
and tangent-gradient component errors vs CPU at the same poses were
3.25e-7 and 3.23e-7. The live test independently compares first mutations
on 3PTB, repeats 8 × 128 on the same device and rejects a changed bank score.
No assertion of parity with the C++ trajectory. No full-length flexible
panel, multi-seed efficacy claim or production qualification.

## Kernel and resource limits

RTX PRO 6000 Blackwell Max-Q Workstation Edition, CC 12.0, driver
580.178.04. Release binary SHA256
`fa22941b5535cdd33bbeee689e9dc37dc52ed51311278cabb26a854f1e31e1e6`.
Host Rust 1.100.1; pinned device Rust 1.99.1, cuda-oxide `32b93c1`, CUDA
12.9.1 libdevice, unmodified build-script math settings (FP64 including
`__nv_sin`, `__nv_cos`, `__nv_fmod`, round-to-nearest sqrt), PTX 7.0 sm_75.
Source hash `2e5899b98be526112f29c2180666cc5d3c3a83b99a633c9ec8247478c954e095`;
PTX `5b555b7e7b6fda49496006d3b324c3a9414945b06ffc8bb47eb91156019873ef`.
See [manifest](../../../kernels/rust-ptx/manifest.json). A second offline build
on the same host in a fresh source and target directory produced byte-identical
PTX and manifest (`cmp` both files, manifest SHA256
`f88b540ba4db92a3dbad407d9a9b66484eb5e214dca432f2032d5b230ab5d2d6`).
This is not a second-host or CI qualification. The live example
test ran before the full timed process to warm JIT caches, not its context.

`cuFuncGetAttribute` reported 255 registers/thread, 14,064 local bytes/thread,
zero static shared memory. `cuOccupancyMaxActiveBlocksPerMultiprocessor`
reported eight blocks/SM with the current **one thread per block** launch.
Only one lane in each warp does work. At eight chains on 188 SMs the entire
grid has at most 8/(188 × 48) = 0.089% of device warp capacity. This is an
upper bound, not measured achieved occupancy. Prioritize parallel work inside
a chain (atom/pair loops, dense updates) and bounded persistent state across
launches, then benchmark many independent ligands. Do not substitute a larger
scientific budget just to fill the GPU.
