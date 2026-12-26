# Warp-cooperative Vina reference probe

Historical first warp implementation. See the [kernel and independent seed
batch follow-up](LANES.md) for current hashes, `--seed-count` and timings.

This replaces the [one-thread pilot](RESIDENT.md) in the research example,
not production `dock` or `screen`. The CPU still builds the maps, initializes
the RNG checkpoints, validates saved candidates, merges chains, refines
against the direct receptor and reports final scores. No automatic fallback.

## Run

```sh
cargo build --release --locked --offline -p fd-cli --example vina127_reference
b=target/release/examples/vina127_reference
p=fixtures/pdb_complexes
$b $p/3ptb --seed 42 --chains 8 --grid-threads 8 --cpu-workers 8
$b $p/3ptb --seed 42 --chains 8 --grid-threads 8 --resident-cuda 0
$b $p/3ptb --seed 42 --chains 8 --grid-threads 8 --resident-cuda 0 --steps 32 \
  --also $p/1stp --also $p/1hsg --also $p/10gs
# Repeat with --mixed-maps to test FP32 storage, not FP32 optimization.
cargo test --locked --offline -p fd-cli --example vina127_reference -- \
  --include-ignored --test-threads=1
```

`--grid-threads` partitions lattice nodes without changing the sum at any
node. `--cpu-workers` shares immutable tables and maps, allocates starts and
merges chain archives in serial order. Both default to one. CPU workers cannot
use a callback or a CUDA handle; trace mode is serial. `--also` appends a
fixture; each starts its own chain series at the supplied seed. These are not
extra seeds. One invocation admits up to 16 fixtures (library: 128 tasks),
128 chains per task, 4096 chains total, 64 retained atoms and 16 torsions per
ligand, 64 Mi lattice values total before channel compression. Maps, table
storage and device staging are distinct from host RSS. This is a bounded
batch experiment, not the complete prepared-library streaming path.

## Device boundary

One 32-thread block per chain. The private `fd_vina127_chain_f64` ABI now
receives model, FP64 maps, FP32 maps, pair tables, start and output pointers
and a u32 chain count. The host validates model selectors, spans, alignment
via typed buffers, map offsets, neighbors and dimension limits. Only active
channels and pair tables are uploaded. Identical immutable channel values
can share storage across models. No context sharing. All inputs and disjoint
banks live through stream completion. Shared memory holds coordinates,
forces, inverse Hessian, torsion transforms and cached archive coordinates.
Each atom gathers its own pair forces; only the lower endpoint counts energy.
One lane owns each Hessian row and tangent component. Lane zero consumes MT
words; warp collectives synchronize decisions. Descendant-first rotations in
reference frames and warp reductions change FP64 operation order. **Not
trajectory equivalent to the serial GPU kernel.** Optional FP32 storage rounds
map nodes only; all interpolation, pair lookup, solver and MC arithmetic is
FP64. Independent replay uses the same rounded nodes in that arm.

## Measurements

RTX PRO 6000 Blackwell Max-Q, 188 SM, CC 12.0, driver 580.178.04. Development
fixtures, seed 42. CPU and device perform the same number of proposals per
chain, not necessarily equal evaluations. RMSD is direct, retained heavy atoms
in the receptor frame, no symmetry or PoseBusters check. Single full-length
process times, warmed JIT. The historical serial pilot had one grid thread.

| 3PTB 8 × 13860 | search evals | wall s | kernel s | explicit buffers B | affinity | Top-1 / best 9 Å |
|---|---:|---:|---:|---:|---:|---:|
| serial GPU pilot | 3291589 | 42.86 | 42.343 | 37194784 | -6.202 | 1.130 / 1.130 |
| warp, uncompressed, 1 grid thread | 3319079 | 11.84 | 11.296 | 37187052 | -6.185 | 1.914 / 1.129 |
| warp, packed, 8 grid threads | 3319079 | 11.57 | 11.295 | 5446852 | -6.185 | 1.914 / 1.129 |
| warp, packed FP32 maps | 3343408 | 11.78 | 11.525 | 2784856 | -6.183 | 1.128 / 1.128 |

Packing preserved all nine FP64 coordinates, scores and counters in this
comparison; the mixed arm changed work and results, saved memory but did not
improve time. Do not promote it based on the more favorable RMSD. The new
FP64 run used 85.4% less explicit device memory, **not** 85.4% less VRAM.

Eight chains × 32 proposals, 8 grid threads, one warm-up then median of three
whole subprocesses, alternating arm order. The single-process batch includes
all four host map builds, device work, validation, refinement and output.
CUDA events bracket one kernel, excluding transfers. Times are seconds.

| fixture | serial GPU pilot event (single) | warp event | warp process | CPU process (serial chains) |
|---|---:|---:|---:|---:|
| 3PTB | 0.222 | 0.062 | 0.311 | 0.089 |
| 1STP | 0.996 | 0.163 | 0.420 | 0.123 |
| 1HSG | 13.741 | 1.538 | 1.832 | 0.556 |
| 10GS | 6.742 | 0.811 | 1.090 | 0.303 |
| all four, one warp batch | — | 1.551 | 2.105 | — |
| all four, FP32 maps | — | 1.598 | 2.194 | — |

Median summed time for four separate processes: 3.641 s warp vs 1.072 s CPU.
The single warp batch is 1.73× faster than separate GPU processes, including
avoided startup. It is still slower than CPU here. 33,077,396 FP64 vs
17,178,000 mixed device bytes. 52/52 benchmark processes succeeded. Per-task
work and all ranks matched solo vs batched within each precision. Additional
live regression covers two different chain counts, step counts, seeds and
receptors in one launch, comparing **all banks** and first mutations.

A separate 3PTB occupancy probe, 128 × 256, measured 0.598 s GPU (0.353 s
event, 1,152,575 evaluations) vs 0.953 s CPU with serial chains (1,160,342).
This is not an eight-chain comparison, a multi-ligand throughput result or a
speedup over parallel CPU. Only 3PTB ran at full length on the GPU.

## Parallel CPU control

Before hot-loop reuse, release example SHA-256
`148ab1058b3a2d02fac0b65c2c2201df7a397ba914d389497d84d3eac4ed4fa4`,
8 grid threads, one warm-up then three process timings (median). 3PTB at full
length went from 2.556 s (one chain worker) to 0.518 s (eight); 128 × 256
went from 0.948 to 0.234 s. Both beat the corresponding GPU time with
eight CPU workers. Full eight-worker medians for 1STP, 1HSG and 10GS were
2.544, 42.535 and 14.001 s. Removing the worker-count line reproduced the
serial reference stdout. Separate single-device regression: 64 passed,
excluding two-device tests. See [CPU follow-up](CPU.md) for later builds.

## Provenance and open work

Host Rust 1.100.1, device Rust 1.99.1, cuda-oxide `32b93c1`, pinned CUDA
12.9.1 libdevice, standard build script math flags, PTX 7.0 sm_75. A fresh
offline rebuild on the same machine matched PTX and manifest byte for byte.
Source `022361a24541642cfb21750548f728028bb02a8c8d1be252d0c60c619bf7a319`,
PTX `77d1092cd65830311482acaeafae2341d0d7fd91698b12fd46f0a7b179fad39b`,
warp benchmark executable before CPU worker addition
`4731bbc32c1f0077e21184993ac07f3593838ec840643bddecac74323448c0e5`.

Driver attributes: 255 registers/thread, 4656 local bytes/thread (previously
14064), 21280 shared bytes/block. Occupancy API: up to 4 blocks/SM, 4/48
warps per SM. Eight chains still occupy at most 0.089% of device warp slots,
now up to 32 useful lanes each. Not a measured achieved occupancy. Next:
reduce register and shared footprint, amortize setup over many compatible
ligands, bound launch duration with device checkpoints, measure sustained
throughput and qualify larger targets before production use.
