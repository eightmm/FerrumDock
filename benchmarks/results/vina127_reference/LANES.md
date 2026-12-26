# Vina 1.2.7 FP64: warp scratch and independent seed batches

Research example only, `ea330151` working tree. No change to the product
preset, precision, proposal schedule, six-pointer ABI or CUDA fallback policy.
See [prior warp](WARP.md) and [CPU arithmetic controls](CPU.md).

```sh
cargo build --locked --offline --release -p fd-cli --example vina127_reference
b=target/release/examples/vina127_reference
args=(fixtures/pdb_complexes/3ptb --seed 42 --seed-count 128 --chains 16 --steps 256 --grid-threads 8)
"$b" "${args[@]}" --resident-cuda 0
"$b" "${args[@]}" --cpu-workers 8
"$b" "${args[@]}" --cpu-workers 8 --cpp-order
```

`--seed-count N` uses consecutive positive signed-32-bit seeds on one fixture,
1–128 jobs of 1–128 chains, at most 4096 chains total. No trace, hybrid or
`--also` combination. All backends share a single immutable grid across seeds.
The CPU runs independent sets of parallel chains in seed order. CUDA uses one
launch, then validates the first Hunt and all saved states on CPU, merging and
refining per seed in bounded host workers. Every seed gets its own ranked output
or explicit error; a failed seed makes the process fail. This measures repeated
search on one prepared input, **not** distinct-ligand throughput. Only the
search is GPU resident. `--steps` is a shortened probe, not full exhaustiveness.

## Kernel and hardware

- RTX PRO 6000 Blackwell Max-Q Workstation Edition, 188 SM, driver 580.178.04.
  Host Rust 1.100.1, device Rust 1.99.1, cuda-oxide `32b93c1`, CUDA 12.9.1
  libdevice, unchanged builder math flags, PTX 7.0 sm_75.
- Source digest `ed8b43ff9c42cf1cc18e10d6db145f43c78ea58084cc3b196da300bf00d1f9c4`;
  PTX `c824c2e037a396ad71724e8a4a002479a2af0188daf6f2575c7a43f37ae19812`;
  manifest `805e26086dbb7658cd73cf0b78f48d9de11123a5a511f5a3c376a95380fda009`.
- Put the per-chain MT state in block shared memory, skip nonmoving joints
  using reverse masks, index shared force components directly, avoid the first
  identity multiply, unnecessary norm reductions and final Hessian update.
  Driver attributes before → after: registers/thread 255 → 214; local bytes
  per thread 4656 → 448; static shared bytes per block 21280 → 24032. Four
  active blocks/SM maximum (32 threads each), 8.33% theoretical warp occupancy,
  not achieved occupancy. No GPU saturation claim.
- Rejected an earlier axis precomputation variant: 1HSG 8 × 32 changed from
  45537 to 45968 calls; it also reduced the occupancy limit to three blocks.
  Its 3PTB 128 × 8 × 256 pilot had seven outside-grid tail failures. These
  are not part of the selected kernel timings. No wall tolerance was relaxed.

## Measurements

Example SHA-256 `3de58c93206918c4ccf6f32403517c09c79603901293e6b8a4afed0b46dc06aa`;
prior kernel executable `3d96bdc7ae88ee2acb9b1583500d806a937baf305949bec28905fa2bcfd3569f`.
Seed 42, alternating order, one warm-up then median of three processes per
arm, eight grid threads. CUDA events bracket one launch; wall includes process
startup, grid preparation, transfers, synchronization, validation, refinement
and printing. Across all five rows and all repeats, printed work and ranked
outputs were identical between the two CUDA builds.

| fixture | chains × steps | calls | event ms before → after | wall s before → after |
|---|---:|---:|---:|---:|
| 3PTB | 8 × 32 | 13692 | 61.81 → 55.83 | 0.302 → 0.298 |
| 1STP | 8 × 32 | 20084 | 163.17 → 140.82 | 0.416 → 0.386 |
| 1HSG | 8 × 32 | 45537 | 1536.63 → 1380.83 | 1.830 → 1.670 |
| 10GS | 8 × 32 | 29004 | 807.97 → 710.57 | 1.086 → 0.991 |
| 3PTB | 128 × 256 | 1152575 | 351.54 → 321.34 | 0.604 → 0.567 |

3PTB seeds 42–169, 16 chains × 256 proposals per seed. All 524,288 proposals
per arm counted. Same timing procedure, including failures. One process per
batch; all three configurations returned nonzero because at least one seed
had a positive final wall penalty. No pose from such a seed was reported.

| backend | calls | wall s | successful seeds | successful seeds/s |
|---|---:|---:|---:|---:|
| CPU 8 | 18647352 | 4.092 | 125/128 | 30.5 |
| CPU 8 `--cpp-order` | 18686577 | 2.865 | 123/128 | 42.9 |
| GPU | 18664475 | 1.254 | 118/128 | 94.1 |

GPU event median 848.96 ms, 17,640,740 explicit buffer bytes. Every reported
Top-1 had direct heavy-atom RMSD ≤2 Å. Failed seeds: CPU 92,129,169; CPU
arithmetic audit 48,54,64,121,168; GPU 63,69,71,84,85,104,113,121,140,144.
Do not infer equal success probability from the throughput advantage.
No symmetry or PoseBusters checks; CPU and GPU trajectories differ.

### Flexible ligand and full-length control

1HSG seeds 42–73 (`--seed-count 32 --chains 64 --steps 32`), 2,048 chains
and 65,536 proposals per arm. Same timing protocol. All 12 processes returned
zero and 288 ranks each, with repeatable work and ranks within each arm.
Direct heavy-atom RMSD ≤2 Å, no symmetry correction. The regression suite
ran concurrently, so CPU contention is possible; these are not isolated
benchmark results.

| backend | search calls | median wall s (range) | completed | Top-1 / Top-9 hits |
|---|---:|---:|---:|---:|
| CPU 8 | 10239460 | 17.420 (16.474–18.270) | 32/32 | 7 / 13 |
| CPU 8 `--cpp-order` | 10259252 | 12.947 (12.847–14.035) | 32/32 | 7 / 17 |
| GPU | 10239387 | 3.906 (3.821–3.929) | 32/32 | 7 / 14 |

GPU event 3.305 s, explicit buffers 20,139,076 bytes. The 3.31× wall ratio
against CPU audit is not a matched-Top-9-quality result. Single full-length
3PTB seed 42, 8 chains, 110,880 proposals: 10.59 s wall, 10.316 s event,
132,220 KiB RSS vs prior 11.57 s wall, 11.295 s event. All ranks and work
matched the prior warp output, including 3,319,079 search evaluations. This
single-job GPU latency remains much worse than CPU.

## Verification

Fresh isolated offline regeneration on the same host matched both the PTX and
manifest bytewise. Formatting, workspace Clippy with warnings denied, release
build, status and help passed. Workspace and selected examples: 1,134 passed,
0 failed, 87 ignored. This includes the two live Vina reference CUDA tests
(chain replay and solo vs batched banks with shared and distinct grids, FP64
and mixed maps). It does not include all ignored device or multi-GPU tests.
