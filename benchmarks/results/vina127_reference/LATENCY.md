# Vina reference: single searches and packed throughput

Research example on `ea330151` plus working-tree changes. Production `dock`
and `screen` are not this code path. The previous [block study](BLOCK.md)
uses an older PTX. No change here to the proposal budget, precision, number
of chains or the default `warp32` selection. `trials64` still issues extra
physical calls; `pairs256` and `combo192` still change pair reduction order.
`--cpp-search` is CPU-only and is not the GPU comparator.

## Changes

- During FP64 map construction, reuse a sorted receptor candidate superset
  along an x row within the same cell. Each worker starts with an empty
  cache even when its first row is partial. Recheck the exact squared cutoff
  for every node. Gather fast samples contiguously by receptor type, distance
  bin and active ligand type; accumulate receptors in the original order.
  Extra temporary storage ≤19 × 2048 × 19 × 8 bytes per map build.
- In resident runs with `--grid-threads N` > 1, use up to N−1 threads for
  map construction while the owner initializes CUDA and resolves the module.
  No context or sampler crosses a thread boundary. **Timing change:** resident
  `setup_s` now includes session startup. Compare total wall and event time,
  not separate before/after setup or dock stages. One thread is still valid.
- Specialize block widths inside the existing two entries. Fetch two
  consecutive neighbor indices per stripe before accumulating them in order;
  retain odd tails. Compute the next direction from each just-updated BFGS
  matrix entry rather than rereading the matrix. A skipped curvature update
  still multiplies the previous matrix by the new gradient.
- Archive coordinates are cold. Each lane owns the same atoms (lane and
  lane+32) on store and lookup, so private coordinates replace a block-wide
  shared array. This trades 13,824 B shared per block for more local memory.
  No change to the six-pointer ABI or output layout.

## Reproduction and resource limits

NVIDIA RTX PRO 6000 Blackwell Max-Q, driver 580.178.04, 188 SMs. Host Rust
1.100.1, device Rust 1.99.1, same cuda-oxide/libdevice and standard build
flags as [BLOCK](BLOCK.md), PTX 7.0 sm_75. Independent isolated device build
and repository regeneration matched PTX and manifest byte for byte.

- Baseline binary `acb3e982fd768272de5f4b431bf2218b13c7a7e397ca3486a6e61578d293a5a8`
- Revised binary `6f7fd11d486f1d8528e5519062b5346d5aa2301cd269f9329ae8f68a4542813a`
- Source `ca64d10548412483b12d722a0c57da198bb22d2e09fc2ff7ff34fe95fd107e65`
- PTX `0798d00200b777e58162e6fd9e49e92826c4e807afad2bc294339a34fc87c80b`
- Manifest `af42beb197d45f8bc7d9759f5d126ebdbdc814ed9a8000105bf11b42b2bd011d`

| mapping | registers/thread | local B/thread | shared B/block | blocks/SM ceiling |
|---|---:|---:|---:|---:|
| warp32 | 194 → 212 | 520 → 808 | 24032 → 10208 | 4 → 8 |
| trials64 | 254 → 239 | 376 → 952 | 42736 → 28912 | 2 → 3 |
| combo192 | 254 → 239 | 376 → 952 | 42736 → 28912 | 1 → 1 |

Driver occupancy limits are not measured utilization. Only eight independent
blocks are available in an eight-chain docking. Reduced shared memory is
intended primarily for large batches, not to keep every SM busy with one ligand.

```sh
cargo build -p fd-cli --example vina127_reference --release --locked --offline
b=target/release/examples/vina127_reference
p=fixtures/pdb_complexes
"$b" "$p/3ptb" --dock-only --vina-finalize --grid-threads 8 --seed 42 \
  --resident-cuda 0 --mapping trials64 --chains 8
"$b" "$p/3ptb" --dock-only --vina-finalize --grid-threads 8 --seed 42 \
  --resident-cuda 0 --mapping warp32 --chains 16 --seed-count 128 --steps 256
"$b" "$p/3ptb" --dock-only --vina-finalize --grid-threads 8 --seed 42 \
  --resident-cuda 0 --mapping combo192 --chains 8 --steps 32 \
  --also "$p/1stp" --also "$p/1hsg" --also "$p/10gs"
```

## Map preparation control

CPU `--cpp-search --vina-finalize --dock-only`, eight grid and chain workers,
8 × 32, setup only (input and map), one warm-up + five alternating measures,
median ms. No change in stdout. This is **not** GPU search time.

| fixture | before | row reuse | row + transposed fast samples |
|---|---:|---:|---:|
| 3PTB | 75.73 | 51.75 | 29.19 |
| 1STP | 84.86 | 56.92 | 33.36 |
| 1HSG | 89.61 | 54.68 | 32.04 |
| 10GS | 89.73 | 66.99 | 36.96 |

## GPU measurement conditions

The GPU was shared (99% utilization observed even between benchmarks); some
CPU checks ran concurrently. Absolute times are not comparable to earlier
idle-host studies. Use only interleaved comparisons of the same mapping and
inputs. Process wall includes startup, preparation, synchronized search,
validation, CPU merge/refinement, serialization and exit. CUDA events cover
the search launch, not setup. Compare rank lines including all coordinates,
penalties, finalization counts, Work and speculative counters across builds.

CPU checks after the map change matched all 36 score/map/optimize terms in
each of the default, `--cpp-order` and `--cpp-search` paths. With seven grid
workers, the four seed-42 `--cpp-search` prefixes matched the baseline stdout
and all 1,429 instrumented upstream events under `--require-prefix`.

## Interleaved measurements

Seed 42 or consecutive independent seeds starting at 42. Warmup plus three
measurements, alternating order, medians in seconds. Same printed scientific
output and work for each before/after pair. No comparison across mappings.

| workload | mapping | process wall before → after | search event before → after |
|---|---|---:|---:|
| 3PTB 8 × 32 | warp32 | 0.743 → 0.673 | 0.120 → 0.120 |
| 3PTB 8 × 32 | trials64 | 0.708 → 0.606 | 0.090 → 0.089 |
| 1HSG 8 × 32 | combo192 | 1.981 → 1.730 | 1.090 → 1.042 |
| 10GS 8 × 32 | pairs256 | 0.684 → 0.512 | 0.291 → 0.283 |
| 4 different fixtures 8 × 32 each | combo192 | 1.119 → 0.758 | 0.500 → 0.477 |
| 3PTB 128 seeds × 16 × 256 | warp32 | 1.217 → 1.198 | 0.857 → 0.891 |
| 1HSG 32 seeds × 64 × 32 | warp32 | 3.968 → 3.471 | 3.312 → 2.949 |

The final 3PTB seed-batch event **regressed** despite a small process gain.
The earlier shared-device pilot was not a stable estimate of this workload.
One initial full 3PTB pair per policy gave `trials64` 8.859 → 8.564 s and
`combo192` 8.851 → 16.980 s. Keep the latter regression visible; a single
pair cannot establish its cause or the typical speed.

A separate full 3PTB rerun (8 chains, 110,880 proposals, one warmup and
three alternating timed pairs per policy) gave these medians. The 16.980 s
outlier did not repeat; its cause is unconfirmed.

| mapping | process wall s | event s | physical / discarded calls |
|---|---:|---:|---:|
| trials64 | 8.887 → 8.568 | 8.610 → 8.379 | 4,320,277 / 1,001,198 |
| combo192 | 8.005 → 7.862 | 7.756 → 7.676 | 4,250,259 / 1,010,909 |

The median wall reductions are 3.6% and 1.8%. Neither is competitive with
the earlier 0.675 s stock CPU reference on this fixture.

**Different PB2 inputs**: reuse the frozen [DIRECT](DIRECT.md) shape-sorted
plan, 8 batches of 16 and one of 3, 8 chains × 32, `warp32 --vina-finalize`.
Each batch measured once per build with alternating order. Both completed
131/131 eligible tasks; 8 other prepared targets still exceed device limits.
The full non-timing output matched per batch, with 3,367,302 search calls.
Total process wall 23.360 → 13.584 s (5.61 → 9.64 completed/s, 1.72×);
event sum 6.078 → 5.887 s. Most of the gain was outside the kernel.
This is a shortened, selected workload, not a full PB2 docking speedup.
