# CUDA Rust migration: historical evidence and current backend

**Current decision (Wave O17):** the owner authorized Rust-authored bundled
PTX as the sole CUDA kernel backend and removal of the seven-file CUDA C++
implementation (three `.cu`, three bundled `.ptx`, and `fd_cuda_abi.h`). The
CUDA records `rust-bundled` provenance. The cutover removes `--cuda-kernels`
and retains `--cuda-mapping` and opt-in `--resident-mc`. Broader CR-08 quality,
throughput and CUDA validation remain open. The historical reports preserve
the former comparison evidence. Compute Sanitizer was unavailable on the
O17 host.

Wave H at revision `79c24ac2ab4127416d8e06813523c9cbc1928ec4` implemented
CR-00..CR-07 kernels and library-side contracts. The CR identifiers track
migration work within
FD-004/006/007/009/010/011/013.

## Historical decision proposal

Make Rust the preferred source language for new device computation as well as
the host runtime, with NVIDIA cuda-oxide (SIMT Rust-to-PTX) as the first
feasibility candidate. The eventual objective is no maintained CUDA C++ kernel
implementation in the production path, **conditional on numerical, execution,
performance, toolchain and maintenance gates**. Preserve the C++ implementation
and its validated bundled PTX until the equivalent Rust path passes those gates.
If the compiler or driver blocks the experiment, retain C++ and record the
blocker; do not hold up scientific or runtime work indefinitely.

This is a language/backend migration, not an algorithm replacement. Maintain
Vina/Vinardo semantics, pose charts, gradients, MC budgets, RNG streams, error
accounting, and CPU references. AI rescoring remains deferred.

## 1. Historical baseline and sources

- The six workspace crates use the standard library and workspace dependencies
  only, with Rust pinned to 1.85.1. The host embeds checked-in PTX.
  `FD_CUDA_COMPILE_NVCC=1` lets developers generate build-local PTX with
  `nvcc`. The ordinary CPU build and tests require neither a GPU nor a CUDA
  toolkit. The 1.85.1 pin above is the historical baseline. The current pinned
  host is Rust 1.100.1, the only host compiler. [Build script](../crates/fd-cuda/build.rs)
- Recorded CUDA validation covers pair and grid scoring, four local optimizers
  and single-complex docking on one RTX PRO 6000 Blackwell Max-Q (CC 12.0).
  The default CLI still uses host-controlled MC. The candidate library also
  has bounded device-resident MC chunks. The shared-grid
  `fd_cuda::cross_ligand` library packs compatible requests for an identical
  ligand into a single launch. Wave O14 adds a separate fixed-start,
  thread-per-pose `opt00` BFGS launch for mixed ligand layouts. A Blackwell
  test verified exact parity across three prepared ligands on one Vina
  grid. [WS05 report](../benchmarks/ws05_ragged_gpu_report.md),
  [Cross-ligand solver](../crates/fd-cuda/src/cross_ligand.rs),
  [FD-005](../benchmarks/fd005_blackwell_report.md),
  [Release checklist](release-checklist.md)
- The integrated screening runtime includes `fd_cuda::multi_gpu` and
  kernel-language-neutral host packing in `fd_cuda::heterogeneous`. The
  baseline also includes `dock --refine-direct`, the FD-008.04 comparison,
  FD-009 optimizer evidence, FD-010.02 screening telemetry, and the root
  project charter and agent contract. [Integrated workstreams](#6-interaction-with-current-workstreams)

### CUDA kernel and ABI inventory

CR-00 pre-work verified the three CUDA C++ sources, three bundled
`sm_75` PTX modules and all eight `extern "C" __global__` entry points
against the checked-in source, PTX exports and Rust launch path.

| CUDA C++ source | Bundled PTX | Exported entry points |
| --- | --- | --- |
| [`vina_pair_batch.cu` at base revision](https://github.com/eightmm/FerrumDock/blob/3881d7061179db6170c19ec9060e03627cf5fc97/kernels/vina_pair_batch.cu) | [`vina_pair_batch.ptx` at base revision](https://github.com/eightmm/FerrumDock/blob/3881d7061179db6170c19ec9060e03627cf5fc97/kernels/vina_pair_batch.ptx) (ISA 7.8) | `fd_vina_pair_batch_f32` |
| [`vina_grid_eval.cu` at base revision](https://github.com/eightmm/FerrumDock/blob/3881d7061179db6170c19ec9060e03627cf5fc97/kernels/vina_grid_eval.cu) | [`vina_grid_eval.ptx` at base revision](https://github.com/eightmm/FerrumDock/blob/3881d7061179db6170c19ec9060e03627cf5fc97/kernels/vina_grid_eval.ptx) (ISA 8.7) | `fd_vina_grid_pose_thread_f32`, `fd_vina_grid_pose_warp_f32`, `fd_vina_build_grid_f32` |
| [`vina_local_opt.cu` at base revision](https://github.com/eightmm/FerrumDock/blob/3881d7061179db6170c19ec9060e03627cf5fc97/kernels/vina_local_opt.cu) | [`vina_local_opt.ptx` at base revision](https://github.com/eightmm/FerrumDock/blob/3881d7061179db6170c19ec9060e03627cf5fc97/kernels/vina_local_opt.ptx) (ISA 8.7) | `fd_vina_local_opt_bfgs_thread_f32`, `fd_vina_local_opt_lbfgs_thread_f32`, `fd_vina_local_opt_cautious_lbfgs_thread_f32`, `fd_vina_local_opt_adadelta_thread_f32` |

The historical C-layout records were defined in [`fd_cuda_abi.h` at base revision](https://github.com/eightmm/FerrumDock/blob/3881d7061179db6170c19ec9060e03627cf5fc97/kernels/fd_cuda_abi.h). The Rust
driver assembles the matching kernel argument lists, including by-value
header and weights records for grid construction. The former three modules
used `crates/fd-cuda/src/driver.rs` for loading (`cuModuleLoadDataEx`), symbol
lookup (`cuModuleGetFunction`) and launch (`cuLaunchKernel`). It is the
workspace's only source file with unsafe code, allowed locally under
`fd-cuda`'s `#![deny(unsafe_code)]`. All five CPU crates retain
`#![forbid(unsafe_code)]`. [Rust PTX manifest](../kernels/rust-ptx/manifest.json),
[Driver](../crates/fd-cuda/src/driver.rs), [Kernel contracts](../kernels/README.md),
[CUDA backend specification](cuda-backend-spec.md)

The isolated device package uses the following pinned upstream dependency:

- [NVIDIA CUDA Rust](https://developer.nvidia.com/cuda/rust).
- [cuda-oxide at inspected upstream revision](https://github.com/NVIDIA/cuda-rust/tree/32b93c104dc6e6445a9884f8e16f4862f2da951f/cuda-oxide)
  (2026-12-01). Its [pinned Rust toolchain](https://github.com/NVIDIA/cuda-rust/blob/32b93c104dc6e6445a9884f8e16f4862f2da951f/cuda-oxide/rust-toolchain.toml)
  declares 1.99.1 plus rust-src/rustc-dev/llvm-tools and other components.
  The standalone package pins this revision in its manifest and lockfile.
- [cuda-oxide installation/doctor](https://nvidia.github.io/cuda-rust/cuda-oxide/getting-started/installation.html).

cuda-oxide compiles Rust SIMT kernels to PTX and exposes explicit GPU indexing,
shared memory, synchronization and warp operations. It is alpha: API churn,
unsupported constructs and compiler correctness risks are real. Its own
single-source host runtime does NOT establish that an exported kernel accepts
FerrumDock's existing driver ABI. Demonstrate raw entrypoint integration before
committing to the toolchain. cutile-rs is less natural for irregular
variable-length atom/torsion/pair loops and MC branches; it is not the primary
candidate. Evaluate Rust-GPU/rust-cuda or a native NVPTX toolchain only if the
first candidate fails, not as parallel production backends. Do not claim a
fallback compiler is supported before passing the same gates.

## 2. Boundaries and target structure

```text
crates/
  fd-core/             CPU pose/reference types
  fd-chem/             prepared molecular graph and typing
  fd-scoring/          FP64 reference scoring
  fd-optim/            FP64 references, host MC, runtime/scheduling
  fd-cuda/             existing Rust driver/launch/workspace ownership
  fd-cli/              CLI and result accounting
  fd-device-common/    optional no_std shared primitives, once justified
device/
  fd-cuda-kernels/     isolated, pinned CUDA Rust build workspace
    src/
      abi.rs
      geometry.rs
      scoring.rs
      grid.rs
      gradient.rs
      optimizer/
      search/
      batch.rs
tools/
  build-kernels/       explicit reproducible Rust-device artifact builder
kernels/
  rust-ptx/            current Rust-authored PTX + manifest
```

Rust-device compilation must remain opt-in and isolated from the root
Cargo workspace/toolchain/lockfile. The regular CPU build and bundled-PTX
CUDA execution must not acquire a dependency on cuda-oxide, rustc-dev, clang,
LLVM or a toolkit at runtime. A CUDA-Rust artifact build may require these
tools and a network-enabled dependency setup; record that as a separate
developer workflow. Do not upgrade the root MSRV or switch driver libraries
as part of the language experiment. This bars incidental host toolchain
changes during kernel work. A host pin change needs its own reviewed host
change. Adopt cuda-core/cuda-async only through
an independent host-runtime change if evidence warrants it.

The root `Cargo.toml` already excludes the standalone edition 2024 device
package:

```toml
[workspace]
exclude = ["device/fd-cuda-kernels"]
```

Keep the device package's toolchain and lockfile separate. Verify
that `cargo test --workspace --locked --offline` on the pinned Rust 1.100.1
host runs without `cuda-oxide`, `rustc-dev` or the device toolchain. The host
version named in the device `Cargo.toml` comment is part
of the pinned PTX source provenance and stays unchanged.
[Root manifest](../Cargo.toml), [Root toolchain](../rust-toolchain.toml)

Use `core` and explicit bounded slices/checked spans in shared code. Share
pure scalar equations, constants, type/flag meanings, vector/quaternion
and torsion primitives, chart derivatives, RNG/acceptance and numerical
policies where compiler support and tests justify it. Preserve an independent
FP64 oracle even when sharing math: otherwise a common bug can satisfy a
CPU/GPU comparison. Do not force identical CPU/GPU reduction orders or
use FP64 throughout the device merely to maximize reuse. Existing grid
build uses FP64 accumulation and FP32 storage; retain that policy in the
first equivalent port. Keep hardware-specific thread/warp/block scheduling,
memory layouts and precision choices explicit. Move shared source only
after the first two ports identify real duplication; no speculative generic
GPU framework or duplicate molecular IR.

## 3. ABI, artifact selection and ownership

Historical transition used `fd_cuda_abi.h` and host Rust layouts as its
oracle; current Rust device layouts are defined in `device/fd-cuda-kernels/src/abi.rs`. Inventory every existing exported kernel symbol and its parameter
sequence, including pointer widths, counts, alignment/padding, signedness,
profile IDs, flags, status values and workspace sizes. Candidate Rust
layouts use fixed-width types and repr(C) where appropriate. Rust references,
slices, trait objects, Vec, Option, and Rust enum layout must not be passed
directly across the raw CUDA driver ABI. A typed cuda-oxide launch wrapper
may lower arguments differently; inspect emitted PTX .entry/.param metadata
and prove the integration or introduce a separately versioned, checked
adapter. Do not transmute incompatible types or assume stable Rust ABI.

For each boundary test size, alignment and offsets on the host and device;
validate zero-length/dummy buffers, multiplication/addition overflow,
alignment, nonoverlap, spans, range checks, pointer lifetimes, synchronization,
and status semantics. Device code cannot unwind; unsupported operations or
nonfinite results must become explicit failures, not successful zero energies.
Keep unsafe at audited launch/memory boundaries and explain invariants.

Each thread-affine CUDA context lazily loads the sole Rust PTX module.
Workspaces retain the context owner. Completion tracking holds kernel and
buffer resources through their final consumer. Unsupported symbols,
scoring profiles and ABI failures return CUDA errors.

The `screen` grid cache and `fd_cuda::multi_gpu::GridKey` use the kernel
implementation identity and the bundled PTX SHA-256 along with receptor,
box, profile and device ownership. Cache reuse requires the entire key to
match. [Screen runtime](../crates/fd-cli/src/screen.rs),
[`GridKey`](../crates/fd-cuda/src/multi_gpu.rs)

### Launch interface identity in run manifests

`fd-dock-run-v1` manifests written from `RunManifestInput` carry an additive
`cuda_execution.launch_interface` object. Older manifests lack it, so readers
must treat it as optional. `cuda_execution: null`, `ptx_sha256`, `ptx_source`,
`config_sha256` and `run_id` are unchanged.

| Field | Meaning |
| --- | --- |
| `schema` | `fd-ptx-entry-signature-v1`, the digest formula below. It is not a kernel ABI version |
| `bundled_target` | `.target` of the bundled PTX, not the device's `compute_capability` |
| `ptx_isa_version` | `.version` of the bundled PTX |
| `exported_entry_count` | Number of `.visible .entry` declarations |
| `entry_signature_sha256` | Digest of the ordered declarations |

The digest is SHA-256 over the line `fd-ptx-entry-signature-v1` followed by every
entry declaration in PTX file order. A declaration runs from `.visible .entry
NAME(` through its parameters, `)` and the optional `.maxntid` line, excluding
`{`. In each line, drop the `//` comment, trim, collapse whitespace runs to one
space and end with `\n`. Entry and parameter names, types, attributes, commas
and order are therefore included. Function bodies are not.

Accepted parameter shapes are `.u64 .ptr .align 1`, `.u32`, `.u64`, `.f64` and
`.align 4 .b8 NAME[N]`, with sequential `NAME_param_I` names. The header must
declare the bundled target, ISA version and `.address_size 64`. Any other shape
makes manifest formatting fail instead of recording a partial identity, so a
regenerated bundle that introduces one must extend the parser. The offline tests
compare the parsed names with the bundle manifest's `entry_points`.

Limits: the object describes exported launch parameters only. It does not cover
pointee layouts, the fields inside by-value aggregates, `.func` declarations,
numeric precision, or which entries a run executed. It is a property of the
binary's bundled PTX, not a device observation. CUDA JSON that `dock` with AD4
scoring and `minimize` write separately does not carry it.
[Parser](../crates/fd-cuda/src/lib.rs),
[manifest writer](../crates/fd-cli/src/manifest.rs)

The current PTX artifact and manifest are under `kernels/rust-ptx/`.
Record source commit, upstream/compiler commit, toolchain/LLVM, dependency
lock/hash, math flags (including FMA, approximate math, FTZ), target SM,
PTX ISA, ABI version, exported symbols and SHA256 of every module. Include
kernel implementation and artifact hash in run manifests and benchmark
reports. Preserve existing ptx_source provenance semantics or version them
explicitly, including FD-009's `rust-bundled` provenance assertion. The provenance tests
compare the bundled digest with the manifest. Missing PTX fails compilation,
and the CUDA driver rejects unsupported or malformed PTX. Run the generator
explicitly to refresh the bundle.

## 4. Incremental implementation / CLI-agent work items

Cooperative OPT-00 passes its Armijo upper bound into the shared chart
evaluator. All lanes reject together after the full energy reduction but
before projecting atom gradients into the pose chart. This is still one
charged evaluation. The accepted branch validates the entire gradient;
initialization and other optimizers have no bound beyond finite FP32.
[Dense BFGS experiment](../benchmarks/results/vina127_reference/DENSE_BFGS.md)

The optional ordered OPT-00 pair path excludes only finite, exactly zero
Cartesian contribution vectors from endpoint ownership. Validation and energy
accumulation still run, and every lane still participates in both full-warp
collectives. Tile order remains first endpoints then second endpoints, not
serial CPU order. Signed-zero preservation is not guaranteed. Atomic and
steric paths do not use this elision. [Pair measurements](../benchmarks/results/vina127_reference/PAIR_SCREEN.md)

The experimental standalone `fd_vina_first_order_warp_f32` uses the cooperative
local optimizer ABI, four warps per block, one pose per warp. Only this entry
interprets `lbfgs_history` as bit 0 BB1 (clear: FIRE), bit 1 fixed initial RMS
lever scaling. It uses eight dimension-sized vectors and still reserves the
common auxiliary buffer. It does not replace MC minimization.
`fd_shortlist_f32` runs one block of 128 threads with 512 B static shared
memory. Three pointers (finite f32 energies, u32 cells, u32 output indices)
precede u32 input count (1–4096) and keep (1–min(count,256)). Ties use input
index, later entries of a selected cell are excluded, and unused slots are
u32::MAX. Host input staging and synchronized readback are included; this is
not an entirely device-resident cascade.

The current bundle has 42 entry points built from 32 source files, targets
`sm_75` with PTX ISA 7.0 and records its hashes in the
[manifest](../kernels/rust-ptx/manifest.json). It contains no FerrumScore
kernels. The host is pinned to Rust 1.100.1 and the device toolchain to 1.99.1. The
Linux maintainer [builder](../tools/build-kernels/build_rust_ptx.sh) holds an
`flock` lock on the kernel crate, so a concurrent build in the same checkout
exits with an error. For regeneration set `CUDA_OXIDE_LIBDEVICE` to the
CUDA 12.9.1 `nvvm/libdevice/libdevice.10.bc` file, or point
`CUDA_TOOLKIT_PATH` or `CUDA_HOME` at that toolkit. The builder checks its
SHA-256 against the pinned value before compilation. This maintainer input
affects the generated PTX even with the same Rust toolchain. It is never
loaded by the host application.

**Vina 1.2.7 research ABI.** `fd_vina127_chain_f64` now takes six device
pointers and a u32 chain count, with exactly one full 32-thread warp per
block. The opt-in `fd_vina127_coop_f64` accepts only 64, 192 or 256
threads per block, each selecting a different [cooperative policy](../benchmarks/results/vina127_reference/BLOCK.md).
Both use the extended output `Bank` with speculative and unused evaluation
counts. Never mix the new PTX with earlier bank layouts or the five-pointer
serial host. The original production CUDA MC ABI is separate.
FP32 storage is opt-in for maps only; solver and accumulation remain FP64.
[Warp probe results and validation boundary](../benchmarks/results/vina127_reference/WARP.md).
The [shared-grid seed batch](../benchmarks/results/vina127_reference/LANES.md)
keeps that ABI. Its warp cooperatively loads the block-local MT state once;
only lane zero consumes and mutates it. Per-atom path masks preserve the
reverse joint order. Archive replay and direct refinement run on CPU after
synchronization, in at most `--grid-threads` workers. The [latency and
batch update](../benchmarks/results/vina127_reference/LATENCY.md) specializes
block widths and makes archive coordinate storage private to its owning
lane. The resident probe can overlap CUDA module resolution on its owner
with CPU grid preparation. Its `setup_s` now includes session startup.
The subsequent [wide-search experiment](../benchmarks/results/vina127_reference/WIDE.md)
keeps layout sizes but replaces the model map selector with flags: bit 0
selects FP32 map storage and bit 1 selects the non-reference best-only
archive. Unknown bits fail host launch validation. Never use the old PTX
with bit 1 set: it would interpret any nonzero selector as a small map.

**SC02 fixed-coordinate integration (2026-12-15).** The experimental
`GpuStericGrid` API pairs a default Vina lattice with a lattice of its
weighted intermolecular repulsion. One thread per pose adds
`(lambda - 1) * repulsion` to the reference energy and its Cartesian
derivative. The correction excludes intramolecular terms and box penalties.
The four supported scales are 1, 0.8, 0.6 and 0.4. All-hard batches use the
original thread kernel. The mixed kernel adds two pointers to that ABI.
Device storage for the pair is two headers plus two sets of 19 FP32
channels, with one extra FP32 scale per pose for mixed or softened batches.
`resident_bytes` excludes temporary build and per-call buffers. The initial API
rejected poses crossing a box face inside a partial lattice cell where CPU
and CUDA would clamp to different coordinates.

The live grid regression compared 129 mixed poses against the CPU FP64
reference on one RTX PRO 6000, driver 580.178.04. The largest absolute
error across energy components, totals and Cartesian derivatives was
5.908e-6. Single-atom finite differences passed at all four scales. This
test covers fixed coordinates only. Resident optimization and cooperative
search still require separate integration and qualification.

**SC02 physical box projection (2026-12-16).** A grid with 20 Å sides and
0.375 Å spacing has 54 cells per axis. Its upper nodes extend 0.25 Å past
the box. For the experimental steric pair and its explicit hard control
(`build_box_clamped_vina_grid`), both energy and gradient now sample
the search box face in that strip. Outside the box, each projected axis
has zero grid derivative. On the face itself the in-box derivative applies.
The original coordinates determine the penalty and intramolecular energy.
A projected query uses the same eight corners, with no extra grid storage.

Only the on-device sampling copy of the grid header can carry bit 31 of
`num_types` for physical projection. The low bits retain 19 channels.
Public API and build headers reject flagged counts. Ordinary uploads,
`build_cuda_grid` and the default CLI continue to sample the full lattice.
This does not qualify cooperative resident search or resolve different
line-search outcomes between FP64 and FP32.

**Ordered pair gradients (screen research control).**
The ordered mode shares `fd_vina_mc_chunk_warp_f32` and uses
four complete warps per 128-thread block; provide 160 dynamic shared bytes
per atom through 64 atoms, zero above. Only ordinary OPT-00 may select it.
Host validation rejects externally supplied history bit 30; the ordered launch
sets it internally in `FdMcConfigF32.opt.lbfgs_history` after validation.
For every 32-pair tile, match equal first endpoints, then equal second
endpoints. The lowest lane of each group writes the three gradient components
in ascending contributing lane order. A sentinel keeps tail lanes participating
without indexing a nonexistent atom. Full warp synchronization separates the
two passes and tiles. This changes FP32 accumulation order versus the atomic
path and can change trajectories. It does not change the objective, chain or
proposal limits, scoring weights, or default accumulation policy. The preexisting PTX
baseline is sm_75; the match operation needs sm_70 or higher.

**OPT-01 first-trial research control.** The resident `launch_opt01_trial`
validates the unflagged history, enforces ordinary four-warp OPT-01, and
optionally sets bit 31 (first-step normalization) and/or bit 29 (one
boundary-triggered rotation chart reset) in the uploaded history field.
These controls apply to initialization and subsequent local solves. They
require a matching device module: an older module could treat bit 29 as
part of the ring capacity. Only the warp OPT-01 path admits these controls;
the host validates history 1–7 before adding private flags. The reset uses
trial buffers and commits only after a charged gradient refresh. It clears
ring head and count without resetting iteration or evaluation counters. For standalone solves the host method
`minimize_opt01_normalized_first_trial` sets bit 31 of the validated
`lbfgs_history` in the warp launch copy. The cooperative solver masks the
flag before ring indexing. Other host paths retain unflagged 1–7 histories;
never reuse a flagged config in thread-per-pose, ordinary MC or heterogeneous calls.
This requires the matching bundled module even though layout is unchanged.
See [matched warp and 10k screen evidence](../benchmarks/results/vina127_reference/RESIDENT_10K.md).

**Steric RE8 research control.** The resident controller splits intervals at
eight proposal rounds and launches a separate exchange only for eligible
pairs. The 16 thresholds and 16 outcome words add 192 device bytes. The
host validates eligibility and debits quotas after each successful receipt;
a lost receipt leaves the reserved work indeterminate. Hard lineage is not
supported on this path. No change to cooperative v1's exchange-free schedule.

The Wave H description below and the CUDA test counts in section 8 are historical.

Wave H supplied a single candidate module,
[`fd_cuda_kernels.ptx`](../kernels/rust-ptx/fd_cuda_kernels.ptx), with PTX
ISA 7.0 and target `sm_75`. Its Wave H manifest
recorded 11 exports, hashes, cuda-rust revision and Rust 1.99.1. The explicit
[builder](../tools/build-kernels/build_rust_ptx.sh) checks the target, ISA and
exports. The [device package](../device/fd-cuda-kernels/Cargo.toml) is excluded
from the root workspace and pins `cuda-device` in its separate lockfile.

| Wave H increment | Implemented candidate and evidence scope |
| --- | --- |
| CR-00/01 | Isolated toolchain and artifact provenance; pair evaluation through the existing driver, with CPU/C++/Rust parity test. [Pair test](../crates/fd-cuda/tests/cuda_rust_cr01_pair_poc.rs) |
| CR-02 | Pose-grid thread and warp mappings and receptor-grid build. Pose evaluation supports Vina; grid building supports Vina and Vinardo. [Grid tests](../crates/fd-cuda/tests/cuda_rust_cr02_grid_poc.rs), [builder test](../crates/fd-cuda/tests/cuda_rust_cr02_grid_build.rs) |
| CR-03..05 | Fixed-chart and torsion local optimization, thread variants `opt00` through `opt03`, exposed through explicit PTX library APIs. [Local optimizer test](../crates/fd-cuda/tests/cuda_rust_cr05_local_opt.rs) |
| CR-06 | Cooperative warp BFGS and L-BFGS, plus checked host mapping and heterogeneous dispatch planning. Planning is not a mixed-ligand device kernel. [Warp test](../crates/fd-cuda/tests/cuda_rust_cr06_coop_opt.rs), [mapping](../crates/fd-cuda/src/coop_dispatch.rs), [retired host planner](implementation-backlog.md#prototype-retirement-2026-12-18), [current shared-grid solver](../crates/fd-cuda/src/cross_ligand.rs) |
| CR-07 | Bounded GPU-resident MC chunk kernel and workspace, supporting BFGS and L-BFGS, plus separate host checkpoint, budget and cancellation contracts. [MC test](../crates/fd-cuda/tests/cuda_rust_cr07_resident_mc.rs), [GPU workspace](../crates/fd-cuda/src/mc.rs), [host contracts](../crates/fd-cuda/src/resident_mc.rs) |
| CR-08 | Historical gate not completed before owner-authorized O17 backend cutover. Multi-complex quality/throughput parity and broader CUDA safety/resource validation remain open; Compute Sanitizer was unavailable on the O17 host. O17 removes `--cuda-kernels` and leaves sole `rust-bundled` provenance. Licensing remains governed by D-015. |

For `GpuMcWorkspace::new_rust`, `FD_CUDA_MC_WARPS_PER_BLOCK` is read once
when each workspace is created. With the variable unset, compute capability
major 12 and a positive SM count select the alternate four-warp shared-memory
kernel for exactly 1024 active chains and 1–64 atoms. Otherwise, major 12,
a positive chain count and either 1–31 atoms or 32–64 atoms with at least
8 torsions select two warps per block when `ceil(active_chains / 4)` is
below the device SM count. The small-ligand branch follows the 64-chain
3PTB and 1STP OPT-00/01 measurements; it does not change trial mappings. Other
workloads use the legacy four-warp kernel. Set `legacy` to
force that kernel or set `1`, `2`, `4`, or `8` to force that many warps on
the alternate kernel. Any other value, including `auto`, returns an input
error. The override applies only to Rust resident-MC workspace kernel
selection. The live test `live_mc_warp_modes_preserve_bitwise_chain_snapshots`
observed bitwise-equal snapshots for its tested fixtures, chain counts,
optimizers, modes and chunk sequence.

Each `GpuMcWorkspace` now queues its pinned snapshot copies directly after
the kernel event on its owner stream. The pending handle tracks a separate
snapshot-ready event. Finish still synchronizes and settles leases before
reading pinned data. `McChunkResult.dtoh_ms` is the device event interval
from kernel end through snapshot readiness, not the previous host enqueue
and wait duration. Overlapping intervals cannot be summed as wall time.

The live tests above are ignored by ordinary CPU runs and exercise the
candidate on a live NVIDIA GPU; the Wave H work reports Blackwell testing.
The cooperative test uses 3PTB and 1HSG, and the MC test uses 3PTB and 1STP
and checks deterministic chunk continuity. Their limited fixtures do not
establish the larger CR-08 quality or performance gate. This document does
not claim a new measurement from the documentation update itself.

### Driver, PTX ISA and math parity checklist

- **Load and launch on Blackwell.** Use the recorded workstation baseline
  (RTX PRO 6000 Blackwell Max-Q, CC 12.0, driver `580.178.04`, CUDA Driver
  API `13000` / 13.0). Record the emitted PTX `.version` and `.target`
  and verify module load, symbol lookup and launch through the existing
  driver. The C++ baseline is `sm_75` PTX 8.7 for grid and local
  optimization (NVRTC 12.8.93), with `sm_75` PTX 7.8 for pair scoring.
  Use the compiler's unmodified PTX ISA directive. If the driver rejects the
  emitted ISA, evaluate a reproducible AOT cubin or a pinned toolchain
  alternative. Any support-matrix change requires live validation.
  [Recorded workstation](release-checklist.md#2-environment--toolchain-matrix)
- **Verify device math linkage and lowering.** Check `libdevice` linkage
  and any intrinsic lowering for `expf`, `sqrtf`/`rsqrtf` and
  `sincosf` where each port uses them. Inspect emitted PTX for unresolved
  device symbols, then exercise the linked functions on hardware. Record
  FP32 FMA contraction, flush-to-zero (FTZ) and approximate-math settings.
  Match the NVRTC grid/local baseline of FMA contraction enabled,
  IEEE division and square root, and FTZ disabled. Include the bundled
  pair module's `ex2.approx.f32` lowering in the pair comparison.
  [Compiler and math flags](../kernels/README.md)
- **Preserve precision and boundary behavior.** Keep FP64 grid accumulation
  and the single FP32 store per node. Test the explicit `r == 0` singular
  pair guard and preserve finite zero-distance energy in grid construction.
  Test just below, at and above the explicit cutoff guard
  (`r >= 8.0` Å for the standard Vina/Vinardo weights, using the supplied
  cutoff for configurable weights). Compare scores, derivatives and status
  codes against the CPU and C++ references. In FP32, changing thread or warp
  mappings can change reduction and atomic update order. When multiple
  interaction pairs contribute nearly equal scores or forces, the changed
  order can shift rounding and potentially change line-search or MC
  acceptance outcomes or tie-break results. [Historical pair implementation](https://github.com/eightmm/FerrumDock/blob/3881d7061179db6170c19ec9060e03627cf5fc97/kernels/vina_pair_batch.cu),
  [grid](https://github.com/eightmm/FerrumDock/blob/3881d7061179db6170c19ec9060e03627cf5fc97/kernels/vina_grid_eval.cu), [local optimization](https://github.com/eightmm/FerrumDock/blob/3881d7061179db6170c19ec9060e03627cf5fc97/kernels/vina_local_opt.cu)

## 5. Scientific regression and performance promotion gates

The historical gate called for three-way CPU FP64 / CUDA C++ FP32 / CUDA Rust
FP32 comparisons. Further parity measurements remain deferred after O17.
Where the original implementation has a narrower support contract (such
as a specific grid evaluation profile), keep that restriction; new coverage
is an independent change. Reuse existing tests and the exact baseline
artifact. Predeclare existing component-specific tolerances and derivative
boundary conventions from the relevant source tests; do not relax them
because the new compiler fails. Include:

- All legal XS/AD mapping flags and supported profiles; unknown/malformed
  inputs remain rejected. Compare pair terms, analytic derivatives, singular
  centers, cutoff and piecewise-boundary behavior, finite differences away
  from nondifferentiable points, direct/grid agreement under existing policy.
- Grid indexing, out-of-domain penalties, pair exclusions, zero pair/torsion
  ligands, rigid and nested-torsion structures, chart boundaries, returned
  score versus re-evaluation, infeasible/nonfinite trials, exact counts and
  termination statuses. Distinguish search objective from reported score.
- Same logical seed/chain IDs and effort accounting; bitwise equality across
  compilers or thread/warp mappings is not required. Any bitwise test is a
  bounded observation for its tested fixtures and configuration, not a
  general equivalence guarantee. Check deterministic repeats within each
  backend where promised, and compare pose/quality distributions over paired
  seeds. Preserve independent FP64 reference and external oracle tests.
- CUDA safety: repeated runs, heterogeneous size and tail batches, bounds
  and race checks, context ownership, cleanup after failure/cancellation,
  memory peak and resource budgets. Use Compute Sanitizer where available
  (memcheck, racecheck as appropriate); report actual tool availability.
- Reuse the four real complexes 3PTB, 1STP, 1HSG, 10GS for smoke tests; a
  substantially larger, representative set of sizes, torsions and receptor
  profiles is required for promotion. Include symmetry-aware receptor-frame
  RMSD (validated atom mapping), top-1/top-k success, score/pose validity
  and every attempted case, including failures. No filtering of hard ligands.

Compare like-for-like kernel mapping and algorithm before changing either:
same start, scorer/optimizer, math policy, workload, actual objective
evaluations and device. Measure median/p95 wall and kernel time, JIT/cold
start, transfer/alloc overhead, peak VRAM, registers, local-memory spills,
occupancy/divergence, bandwidth and launch counts; inspect generated PTX/SASS
and profile with Nsight if available. Run the FD-005 batch size sweep and
FD-009 local/docking workload, then true same-receptor screening and paired
workloads. Benchmark equal time/quality frontiers separately from a fixed
algorithm language comparison. Changing Monte Carlo steps or local
optimizer does not establish a faster equivalent port.

Proposed provisional promotion rule (requires owner agreement before
experiments): existing component accuracy and validity gates pass; no
scientifically material loss in paired multi-seed quality; no new failure
class; no more than 5% regression in representative steady-state median
wall throughput/latency at matched work and quality. Report p95 and every
representative workload; do not hide regressions behind an average. Account
for uncertainty with repeated paired measurements; separately document
cold-start and memory constraints. If a workload fails, record it for owner review; backend selection remains the
owner decision. The 5% threshold is
a proposed guardrail, not evidence or a universal acceptance decision.

## 6. Interaction with current workstreams

PRs #7–#14 are integrated in this baseline. The checked host packing in
`fd_cuda::heterogeneous` stays kernel-language-neutral. Wave H adds a Rust
MC chunk kernel and host dispatch contracts. Wave O14 adds checked ragged
local optimization. Mixed-layout resident MC and ragged screening dispatch
remain separate work. [Device search plan](device-resident-search-next.md),
[WS05 report](../benchmarks/ws05_ragged_gpu_report.md)

- PRs #7, #9 and #11 add prepared-input prefetch, static per-device
  screening shards and bounded output workers. The `fd_cuda::multi_gpu`
  library supplies device-local caching and simulated 2/4-device
  coverage. Physical 2+ GPU execution and scaling remain unverified.
  Preserve thread/device ownership, backpressure and nominal budget
  accounting. [Prefetch](prepared-prefetch.md),
  [Multi-device runtime](multi-device-runtime.md), [Output worker](output-worker.md)
- PR #8 adds the optional RDKit/Meeko preparation bridge. PR #10 adds the
  external comparison runner. Reuse the runner for matched workloads,
  capture kernel provenance in the integration step and retain the separate
  live preparation and external engine validation gates.
  [Preparation bridge](raw-preparation-bridge.md), [Comparison runner](external-benchmark-runner.md)
- PR #12 adds checked heterogeneous host ranges. Wave O14 activates
  mixed-ligand local optimization through `RaggedLocalOptWorkspace` and
  `solve_ragged_on_device`. PR #13 adds a fixed-chart geometry-scaling CPU
  reference with its own optimizer experiment.
  [Cross-ligand solver](../crates/fd-cuda/src/cross_ligand.rs),
  [Geometry experiment](geometry-aware-optimizer.md)
- `dock --refine-direct` optionally rescores or minimizes retained poses
  on the CPU using direct pair scoring. FD-008.04 records 86 total CUDA
  FerrumDock and PyPI Vina 1.2.7 runs. FD-009 records the three-seed Blackwell
  study with symmetry-corrected RMSD and retains `opt00` as the default.
  FD-010.02 records single-device screening telemetry for grid cache
  behavior, ligand buckets, stage timing and task outcomes.
  [Docking CLI](cli-and-artifacts.md#1-current-command-surface),
  [FD-008.04](../benchmarks/fd008_upstream_comparison.md),
  [FD-009](../benchmarks/fd009_optimizer_report.md),
  [FD-010.02](../benchmarks/fd010_screening_report.md)
- PR #14 adds the root `PROJECT.md` and `AGENTS.md`. Use them for
  milestone gates and implementation rules and record accepted migration
  follow-ups in the canonical backlog. [Project charter](../PROJECT.md),
  [Agent instructions](../AGENTS.md), [Implementation backlog](implementation-backlog.md)

## 7. Next gate

The following records historical CR-08 evidence; O17 supersedes its proposed
cutover timing. Wave K added `dock --cuda-kernels cpp|rust` and a
paired CUDA harness. O17 keeps the [example path](../crates/fd-cuda/examples/cr08_rust_vs_cpp_bench.rs)
for a Rust CUDA and CPU FP64 benchmark.
Wave L measured all 48 paired host-MC runs (`3ptb`, `1stp`, `1hsg`, `10gs` × seeds `42..44` × `{vina, vinardo}` × `{opt00, opt01}`) on one live RTX PRO 6000 Blackwell GPU ([CR-08 report](../benchmarks/cr08_rust_vs_cpp_report.md), [manifest](../benchmarks/cr08_manifest.json)): Vina 24-run pose-grid evaluation agreed (`<= 1.221e-4`; Vinardo `grid_eval` not enabled in the harness), host-MC geomean wall ratio (`cpp/rust`) was `1.229x–1.265x` (`opt00`) and `0.962x–0.987x` (`opt01`), and supplementary unmatched `GpuMcWorkspace::new_rust` (`WarpPerPose`, no host archive/RMSD) recorded `2.410x–2.733x` median wall ratios over Rust host-MC (`ThreadPerPose`). Matched box-random `local_opt` endpoints differed by up to `197.13` kcal/mol (working hypothesis: FP32 lowering differences such as `ex2.approx.f32`, software `sincos_f32`, and FMA vs CUDA libdevice; intermediate steps/gradients are unlogged; `opt00` `success@2A` `3/12` vs `5/12` Vina, `1/12` vs `4/12` Vinardo; `opt01` `4/12` vs `6/12` Vina, `7/12` vs `4/12` Vinardo). These historical measurements do not establish multi-complex parity. O17 selects
Rust PTX despite that gap and removes the former C++ sources and PTX. FerrumDock
adopted Apache-2.0 for its own code on 2026-12-07. Finalize notices for bundled
PTX and cuda-oxide before distributing new artifacts.
[D-015](open-decisions.md#d-015--q-019-resolution) · [Release checklist](release-checklist.md#5-license-provenance-and-dependency-notices)

## 8. Blackwell CR-06 & live `fd-cuda` validation (`#189 G1`, 2026-12-10)

Executed against `NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition` (`CC 12.0`, `driver=13000`, `188` SMs) at `ec4c87e`:

- **`cargo test -p fd-cuda --locked --offline -- --include-ignored --test-threads=1`:** passed `234 / 234` across all library (`122`) and integration suites (`ad4_direct` `4`, `coop_and_resident_mc` `5`, `cuda_rust_cr01_pair_poc` `4`, `cuda_rust_cr02_grid_build` `2`, `cuda_rust_cr02_grid_poc` `1`, `cuda_rust_cr05_local_opt` `1`, `cuda_rust_cr06_coop_opt` `1`, `cuda_rust_cr07_resident_mc` `4`, `ferrum_s0` `11`, `hetero_dispatch` `3`, `multi_gpu_and_batch` `11`, `native_*` `44`, `resource_and_async` `6`, `ws05_ragged_blackwell` `3`, `ws21_pose_grid` `1`, `ws30a_dispatch_feasibility` `7`; `0` failed, `0` ignored).
- **CR-06 cooperative local-opt (`live_cuda_cooperative_local_opt_matches_cpu_and_thread`):** passed (`53.93 s`).
  - **3-step strict parity (`n=16`):** `3ptb` `Opt00Bfgs` `max|dE|=1.097e-5`, `max_rmsd=4.859e-6 A`, `max_eval_diff=0`; `Opt01Lbfgs` `max|dE|=1.907e-6`, `max_rmsd=5.817e-7 A`, `max_eval_diff=0`; `1hsg` `Opt00Bfgs` `max|dE|=2.594e-4`, `max_rmsd=1.160e-5 A`, `max_eval_diff=0`; `Opt01Lbfgs` `max|dE|=8.392e-5`, `max_rmsd=2.014e-6 A`, `max_eval_diff=0`.
  - **150-iteration workload:** `1hsg batch=16 Opt00Bfgs` `thread=1167.039ms` (`mean=-16.0143`) vs `warp=737.613ms` (`mean=-16.1139`, `1.58x` speedup); `batch=256 Opt00Bfgs` `thread=1722.519ms` (`mean=-19.3201`) vs `warp=773.047ms` (`mean=-19.3436`, `2.23x` speedup). Endpoint energies match the CPU FP64 oracle for every pose.
  - **Recorded RTX 4070 Ti SUPER `batch=16` `0.23356` mean gap (`#177` / `#189` / `#214`) and working hypothesis:** On `NVIDIA GeForce RTX 4070 Ti SUPER` (`CC 8.9`, `driver=13020`, `66` SMs, `3ff0aa7`; [two-device validation](../benchmarks/results/multigpu_validation_2026-12-10/RESULTS.md#test-gates), [same-device recheck](../benchmarks/results/multigpu_validation_2026-12-10/rtx4070-recheck-tests.log)), the 16-pose, 150-iteration `1hsg` `Opt00Bfgs` comparison failed the `< 0.2` aggregate mean-energy gate with `thread=-16.014291003346443` vs `warp=-16.2478546500206` (`warp` lower; absolute gap `0.23356` kcal/mol) and reproduced deterministically on the same physical GPU. In that run, all `3ptb` checks, both `1hsg` 3-step strict parity checks (`Opt00Bfgs` `max|dE|=1.678e-4`, `max_rmsd=9.068e-6 A`, `max_eval_diff=0`; `Opt01Lbfgs` `max|dE|=8.392e-5`, `max_rmsd=2.054e-6 A`, `max_eval_diff=0`), and every returned pose's CPU FP64 endpoint-oracle assertion (`<= 1e-2` kcal/mol across all 16 thread and 16 warp endpoints) passed before the aggregate mean check panicked. FP32 reduction-order differences between `WarpPerPose` tree butterfly reduction (`device/fd-cuda-kernels/src/lib.rs:4118-4149` `local_opt::group_reduce` -> `warp_sum_f32`) and `ThreadPerPose` sequential accumulation shifting rounding near Armijo backtracking line-search boundaries are a plausible mechanism (note Blackwell passed the aggregate mean gate on `1hsg` while single-pose `max|dE|` reached `3.750` at `batch=16` and `16.50` at `batch=256` with CPU FP64 endpoint-oracle parity), not an established root cause, pending per-pose and first-difference trajectory evidence. [`cuda_rust_cr06_coop_opt.rs`](../crates/fd-cuda/tests/cuda_rust_cr06_coop_opt.rs) now attaches bounded per-pose endpoint diagnostics (stable pose index, precise thread/warp endpoint energies and delta, receptor-frame RMSD, evaluation/iteration counts, termination status, and CPU FP64 oracle pass confirmation) only when the aggregate gate fails; actual affected `RTX 4070 Ti SUPER` hardware is unavailable here, so the affected CUDA diagnostic run is **UNRUN/BLOCKED**.
