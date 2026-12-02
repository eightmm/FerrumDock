# CUDA Rust migration: feasibility, architecture and rollout

Status: **proposed / not implemented**. Snapshot 2026-12-02, FerrumDock main
[`038d0936`](https://github.com/eightmm/FerrumDock/commit/038d0936aa544723ea5cedd49abc1479c87b8475).
This proposal adds a gated workstream to FD-004/006/007/009/010/011/013;
the CR-* identifiers below are local migration tasks, not new canonical FD IDs.
It does not promote an optimizer, change the default backend, or claim measured
CUDA Rust performance.

## Decision requested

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

## 1. Current baseline and sources

- Host: six standard-library-only workspace crates, pinned Rust 1.85.1;
  `fd-cuda` owns the existing driver/context/stream/module/buffer interfaces.
- Device source: `kernels/vina_pair_batch.cu`, `vina_grid_eval.cu`,
  `vina_local_opt.cu`, and `fd_cuda_abi.h`; corresponding bundled PTX is
  embedded in the host build. `crates/fd-cuda/build.rs` supports explicit
  `FD_CUDA_COMPILE_NVCC=1` regeneration; ordinary CPU-only build/test does
  not require a GPU or CUDA toolkit.
- GPU evidence: one RTX PRO 6000 Blackwell Max-Q, CC 12.0, driver 580.178.04.
  Bundled PTX targets sm_75, PTX 8.7; local and grid PTX were built with
  NVRTC 12.8.93. Pair/grid, four optimizers, and single-complex CUDA docking
  have recorded validation. MC mutation/acceptance is on the host; actual
  multi-ligand kernel execution is still open.
- See [kernel contracts](../kernels/README.md), [CUDA spec](cuda-backend-spec.md),
  [FD-005](../benchmarks/fd005_blackwell_report.md),
  [FD-009](../benchmarks/fd009_optimizer_report.md) and
  [release checklist](release-checklist.md).

Upstream checked for feasibility (not a proven build dependency):

- [NVIDIA CUDA Rust](https://developer.nvidia.com/cuda/rust).
- [cuda-oxide at inspected upstream revision](https://github.com/NVIDIA/cuda-rust/tree/32b93c104dc6e6445a9884f8e16f4862f2da951f/cuda-oxide)
  (2026-12-01). Its [pinned Rust toolchain](https://github.com/NVIDIA/cuda-rust/blob/32b93c104dc6e6445a9884f8e16f4862f2da951f/cuda-oxide/rust-toolchain.toml)
  declares 1.99.1 plus rust-src/rustc-dev/llvm-tools and other components.
  Start with this revision as a candidate, then lock the exact tested revision,
  toolchain and dependency graph; do not track a moving main.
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

## 2. Target boundaries (proposed, not empty crates to create today)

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
  *.cu, *.h, *.ptx     existing C++ baseline, unchanged during migration
  rust-ptx/            separately identified candidate PTX + manifest
```

Rust-device compilation must remain opt-in and isolated from the root
Cargo workspace/toolchain/lockfile. The regular CPU build and bundled-PTX
CUDA execution must not acquire a dependency on cuda-oxide, rustc-dev, clang,
LLVM or a toolkit at runtime. A CUDA-Rust artifact build may require these
tools and a network-enabled dependency setup; record that as a separate
developer workflow. Do not upgrade the root MSRV or switch driver libraries
as part of the language experiment. Adopt cuda-core/cuda-async only through
an independent host-runtime change if evidence warrants it.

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

Keep the current `fd_cuda_abi.h` and host Rust layout as the transition
oracle. Inventory every existing exported kernel symbol and its parameter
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

Propose explicit whole-module selection, initially C++ default and Rust
candidate opt-in (exact spelling to finalize at CR-01, e.g. a
`--cuda-kernels cpp|rust` CLI or development-only selector). It is orthogonal
to `--backend cpu|cuda` and scoring/optimizer selection. A Rust-requested
unsupported symbol/profile/ABI must fail before work starts; no silent
CPU/C++ fallback, no mixed module provenance. A grid or workspace created
under one module identity cannot be reused with another without validated
compatibility and a cache-key contract. Context/stream/event lifetimes stay
owned by the current runtime and GPU worker; no unsafe cross-thread handles.

Candidate PTX gets separate names/paths; never overwrite validated C++ PTX.
Record source commit, upstream/compiler commit, toolchain/LLVM, dependency
lock/hash, math flags (including FMA, approximate math, FTZ), target SM,
PTX ISA, ABI version, exported symbols and SHA256 of every module. Include
kernel implementation and artifact hash in run manifests and benchmark
reports. Preserve existing ptx_source provenance semantics or version them
explicitly, including FD-009's bundled-provenance assertion; do not relabel a
Rust artifact as C++ bundled. A missing/stale artifact or digest mismatch
is an error on an explicit Rust request. Generation is explicit, not an
implicit download or compiler invocation in build.rs.

## 4. Incremental implementation / CLI-agent work items

| ID | Deliverable | Gate before dependent work |
| --- | --- | --- |
| CR-00 | Pin candidate compiler; separate toolchain/build setup; inventory ABI/export and PTX compatibility | Exact revision, command log, CUDA/LLVM versions and artifact metadata; no root build regression |
| CR-01 | Small vector/ABI kernel and Vina pair-eval Rust PoC loaded by existing fd-cuda driver | Existing driver loads and launches actual emitted PTX on CC 12.0; argument layout, FP32 math, gradients, invalid/coincident status and CPU/C++ comparisons |
| CR-02 | Rust direct/grid scoring, both grid mappings and receptor-grid builder, Vina/Vinardo | Identical supported-profile contract; boundary/cutoff tests, term/gradient tolerances, readback and device safety; measure throughput |
| CR-03 | Rust fixed-chart pose/torsion transformations and OPT-00 BFGS | Same chart/gradient, workspace accounting, termination/effort semantics and local trajectories within declared tolerances |
| CR-04 | Rust OPT-01 L-BFGS, OPT-02 cautious L-BFGS, OPT-03 ADADELTA | Same variant-specific parameters and failure/termination contract; matched starts/budgets, pose and quality tests; no default promotion |
| CR-05 | Integrate candidate backend in dock/screen, manifest/CLI provenance and full existing regression suite | Actual end-to-end CUDA run, selected implementation cannot silently fall back; CPU-only/offline checks remain |
| CR-06 | Heterogeneous packing integration and same-grid multi-ligand local solve, then bounded GPU-resident MC chunks | #12 host packing contract, per-ligand/chain identities and checked spans; single-ligand versus batched parity; RNG, budget, archive and cancellation tests |
| CR-07 | Larger quality/time and throughput study, device resources profiling, documented support matrix | Pass promotion gates below; publish raw per-case results with all failures |
| CR-08 | Make Rust preferred/default, then retire C++ sources only in separate reviewed change | Repeatability, supported devices/driver compatibility, clear rollback tag/artifacts, docs/licensing and full regression; no removal before owner approval |

CR-01 must start by running the pinned upstream doctor/example workflow and
reporting actual commands/versions; e.g. `cargo oxide doctor`, then an
upstream vector-add example using that revision's instructions. The first
FerrumDock PoC must export a callable raw PTX entrypoint (or documented
versioned adapter) and use the existing driver loading path, not only an
upstream sample using a different runtime. Confirm all required transcendental
functions link without unresolved device symbols. Use the current pair
kernel test oracle and compare all output fields, not just one total score.

Compatibility gate: generate an artifact acceptable to driver 580.178.04
(or record a tested support-matrix change; no implicit driver upgrade).
Inspect actual .version/.target, module load result and launch; PTX
target architecture alone does not guarantee driver acceptance. If compiler
cannot generate compatible PTX, evaluate a supported AOT cubin or pinned
toolchain alternative with explicit reproducibility/support implications;
do not manually rewrite a PTX version directive to bypass incompatibility.
Confirm Blackwell support on actual hardware, and test other architecture
targets only when claiming support. No compiler-only CI result establishes
CUDA compatibility.

## 5. Scientific regression and performance promotion gates

Run three-way CPU FP64 / existing CUDA C++ FP32 / CUDA Rust FP32 comparisons.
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
  compilers is not required. Check deterministic repeats within each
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
cold-start and memory constraints. If a workload fails, retain the C++ default
and profile/fix it or explicitly narrow supported scope. The 5% threshold is
a proposed guardrail, not evidence or a universal acceptance decision.

## 6. Interaction with current workstreams

At the inspected snapshot, #12 (heterogeneous host packing) is independent
of kernel language. Continue the validated host packing contract, and avoid
a speculative second IR. Use CR-01/02 to decide whether to author new
cross-ligand and resident MC kernels in Rust. Timebox the feasibility spike
by deliverable (one isolated compiler/ABI integration and pair test), not
a guessed duration. If blocked, continue the GPU throughput work in the
existing C++ baseline without discarding reusable packing/scheduler work.

- [#7](https://github.com/eightmm/FerrumDock/pull/7) →
  [#9](https://github.com/eightmm/FerrumDock/pull/9) →
  [#11](https://github.com/eightmm/FerrumDock/pull/11): runtime stack remains
  language-neutral. Preserve thread/device ownership and budget/backpressure.
- [#8](https://github.com/eightmm/FerrumDock/pull/8): preparation independent.
  Optional RDKit/Meeko stays separate from Rust-only prepared docking.
- [#10](https://github.com/eightmm/FerrumDock/pull/10): reuse comparison runner;
  add kernel provenance in a coordinated follow-up, retain external engine
  validation as a separate scientific gate.
- [#12](https://github.com/eightmm/FerrumDock/pull/12): retain checked host spans;
  after feasibility, implement device kernels in the selected language.
- [#13](https://github.com/eightmm/FerrumDock/pull/13): geometry-aware
  preconditioner is a distinct algorithm experiment; do not confound it with
  the language port.
- [#14](https://github.com/eightmm/FerrumDock/pull/14): coordinate root
  AGENTS.md/PROJECT.md wording and canonical backlog/index after this
  proposal is accepted. This PR deliberately avoids modifying files owned
  by that pending documentation stack. Do not treat this draft as an
  already adopted policy.

## 7. First coding session handoff

1. Check current main/PR heads and existing AGENTS.md, CUDA contracts and
   actual driver/ABI source. Record the revision used.
2. In a separate worktree/branch, verify the candidate upstream revision
   and toolchain; run doctor and a real example. Record GPU/driver, PTX
   target/version and output. Do not alter shared machine driver or
   install system packages without appropriate authorization.
3. Implement the isolated CR-01 pair-scoring experiment; keep the baseline
   kernel and current ABI/CLI unchanged until the entrypoint is verified.
   Add an explicit candidate test with hard failure on missing CUDA.
4. Run the existing checks:
   `cargo fmt --all -- --check`;
   `cargo clippy --workspace --all-targets --locked --offline -- -D warnings`;
   `cargo test --workspace --locked --offline`.
   Run relevant live tests on the selected device separately and record
   all actual commands/results.
5. Publish source/artifact provenance, numerical results and matched
   timings; recommend proceed, narrow scope or retain C++ based on evidence.

No live CUDA-Rust build or benchmark was executed for this design proposal.
No upstream code is copied here. Review Apache-2.0 dependency notices and
FerrumDock's unresolved distribution-license decision before distributing
new artifacts.
