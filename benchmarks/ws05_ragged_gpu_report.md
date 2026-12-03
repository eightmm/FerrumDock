# WS05 ragged GPU local optimization report

Wave O14 adds an experimental Rust PTX path for fixed-start `opt00` BFGS
across mixed ligand layouts. Each ragged solve completed in one launch.
On one Blackwell GPU, median wall time was 139.559 ms for ragged execution,
150.504 ms for three concurrent homogeneous streams, and 165.797 ms for
three sequential homogeneous launches. All 579 poses and their evaluation
counts matched bit for bit.

## Scope and method

The Linux 64-bit live test `live_ws05_ragged_blackwell` uses the prepared
`3ptb`, `1stp` and `1hsg` ligands against one immutable Vina grid built from the
`3ptb` receptor (`41×41×41`, 0.5 Å spacing). The latter two ligands are placed
in the `3ptb` receptor frame to exercise differing layouts. The task IDs are
903, 117 and 508, with respectively 129, 193 and 257 deterministic
per-task starts and per-pose evaluation caps of 16, 24 and 40. Both paths use
the same explicit starts, grid values, Vina profile, Rust PTX and thread-per-pose
`opt00` BFGS implementation.

The homogeneous baseline is deliberately scoped to exactly three repeats of
these same three requests on one GPU. Each request uses a cached homogeneous
workspace and reuploads its explicit starts on every solve. The ragged path
constructs one reusable workspace, uploads the packed starts once, then reuses
them for all three measured solves. Both paths warm up before the three timed
repeats. The one-shot measurement includes ragged workspace construction and
upload; grid construction is excluded. A test run also created three
thread-owned sessions on the same primary device context, each with its own
stream/workspace and byte-identical copy of the immutable grid. Their overlap
was unmeasured. The table reports wall and summed event durations for all
three execution paths.

Host packing preserves task IDs and pose order. For each pose the device
descriptor indexes the owning ligand's checked topology spans, per-ligand
pivot and config, and disjoint pose and scratch spans. Every pose uses its
request's evaluation cap. The launch checks profile, optimizer, dimensions, total pose count and
workspace byte cap before upload. The cap applies to allocations for this
launch and excludes the shared receptor grid, loaded module and CUDA allocator
overhead. `CudaContext::memory_info` samples free and total VRAM via
`cuMemGetInfo_v2`. `ResourceBudget::from_live_context` subtracts the reserve
from the sampled free bytes with saturation and takes the pinned capacity
from its caller. `read_process_rss_bytes` samples process RSS on Linux.
Free VRAM and RSS are point-in-time measurements.

The live device was an NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition
(CC 12.0, 188 SMs), driver 580.178.04 and driver API 13000. The context snapshot reported
101,334,974,464 free of 101,971,460,096 bytes before the workload. After all
workspaces were warm it reported 101,295,128,576 free bytes. Optional sampled
process RSS changed from 112,709,632 to 141,787,136 bytes.

## Results

Times are milliseconds. Minima and maxima span the three measured repeats.
The CUDA event column sums one duration per launch. Concurrent event sums
can exceed wall time when launches overlap.

| Cached solve path | Launches per solve | Wall median (min–max) | Event-duration sum median (min–max) |
| --- | ---: | ---: | ---: |
| Sequential homogeneous | 3 | 165.797 (165.712–165.854) | 165.534 (165.396–165.544) |
| Concurrent homogeneous, exploratory | 3 | 150.504 (150.308–154.799) | 165.406 (165.234–165.941) |
| Ragged heterogeneous | 1 | 139.559 (139.396–139.608) | 139.411 (139.206–139.457) |

The one-shot ragged path measured 139.909 ms wall time, including 0.195 ms
packing, 0.354 ms workspace setup and 139.192 ms kernel event time. Its setup
and pack intervals are included in the wall result. Common grid and homogeneous
workspace setup (467.180 ms) was outside the solve interval.

Across the sequential homogeneous, concurrent homogeneous and ragged paths,
all three tasks returned the same pose outputs and exact evaluation totals:
2,064 for task 903, 4,577 for task 117 and 9,799 for task 508. The corresponding
line-search failure counts were 0, 8 and 26. All runs honored their per-pose
caps; cap-hit counts were 129, 185 and 231. This establishes repeatable output
parity for these fixed starts and this workload only.

The bundled Rust PTX SHA-256 is
`76b339b2512fae006b551e8a02ea109c1b9fcee777f3c45ec34fc3890b41271f`.
The source bundle SHA-256 is
`a1109c3d83a2744a0e6129eea016f7aab4363c1d04ab08239af168b9c5a18daa`.
The generator used `cargo-oxide` 0.5.0, cuda-rust revision
`32b93c104dc6e6445a9884f8e16f4862f2da951f`, and Rust 1.99.1 to emit
PTX ISA 7.0 for `sm_75`. Both generated builds had byte-identical PTX and
manifests. The ragged entry calls the existing FP32 thread BFGS routine
with the same build flags and device math. The Blackwell driver JIT reported 238 registers
per thread for ragged BFGS and 231 for homogeneous thread BFGS. The
homogeneous entry in the original `3a69acb` bundle used 206. For both O14
entries, JIT reported zero local bytes per thread and zero static shared
bytes per block. The 128-thread launches use zero dynamic shared memory.
The theoretical limit is two resident blocks per SM (16.7%). Offline
`ptxas` 13.5.37 for `sm_120` reported zero spill-store and spill-load bytes
for both. Hot search entry bodies have zero FP64 instructions. The grid
builders retain FP64 accumulation, and the existing cold angle helpers
retain FP64 range reduction. Achieved occupancy, bandwidth, and divergence
were unmeasured.

## API and limitations

`RaggedLocalOptWorkspace::new` validates and uploads a fixed request batch.
`solve` reuses the packed starts and device workspace.
`solve_ragged_on_device` runs the one-shot library path. Both use
thread-per-pose `opt00` BFGS. The measurements cover Vina, one GPU, and the
three tested layouts. CLI dispatch and mixed-ligand resident Monte Carlo
remain separate work.

Completion leases protect both allocations during pinned DMA and retain
kernel buffers and modules through their final consumer. A failed wait
attempts a context drain. If completion remains unproved, the session
blocks new submissions and retains the allocations. The owned async
execution lease also retains reservation credits until completion is
proved.

## Verification

Workspace formatting and strict Clippy passed. The release workspace suite
passed 580 tests with 50 ignored. The single-GPU release lanes passed 113
`fd-cuda` tests and 13 CLI docking and screening tests. The separate
FD-009 example passed three tests. All lanes had zero failures. The
`fd-cuda` lane included the live memory probe, pinned DMA lease test, and
ragged parity test. A CPU fault-injection test checked retention and
terminal session behavior after failed stream and context waits.

## Reproduction and source

On the assigned Blackwell host, serialize GPU use with the shared lock.

```sh
export CARGO_TARGET_DIR=/tmp/fd-target-o14 PYTHONDONTWRITEBYTECODE=1
flock /tmp/fd-gpu-bench.lock cargo test --release -p fd-cuda \
  --test ws05_ragged_blackwell --locked --offline \
  live_ws05_ragged_blackwell -- --ignored --exact --nocapture --test-threads=1
```

The test's fixture, workload and reporting logic are in
[`ws05_ragged_blackwell.rs`](../crates/fd-cuda/tests/ws05_ragged_blackwell.rs).
The checked host packing, per-task budget preservation and reusable/one-shot
APIs are in [`cross_ligand.rs`](../crates/fd-cuda/src/cross_ligand.rs) and
[`heterogeneous.rs`](../crates/fd-cuda/src/heterogeneous.rs). The PTX generator
is [`build_rust_ptx.sh`](../tools/build-kernels/build_rust_ptx.sh), and its
artifact metadata is in [`manifest.json`](../kernels/rust-ptx/manifest.json).
