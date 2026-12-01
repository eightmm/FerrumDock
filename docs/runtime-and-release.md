# Runtime, build, and release work

Status: proposed engineering work, not a support announcement. Updated 2026-12-01.
The current evidence is [bootstrap-validation.md](bootstrap-validation.md): Rust
1.85.1 CPU reference checks and GitHub Actions. No CUDA build, GPU architecture,
operating-system binary package, stable SDK or scientific release is validated.

## 1. Build and dependency boundaries

Preserve a CPU-only development route for chemistry, reference math and tests.
CUDA compilation must be explicitly enabled and must diagnose a missing toolkit,
unsupported host compiler or unsupported target architecture before pretending
to build a working backend. Do not invoke GPU discovery or download a toolkit
as a side effect of every ordinary CPU build.

Select and record Rust, CUDA toolkit, CUDA runtime/driver expectations, host C++
compiler, target architectures, ABI revision and build flags during FD-004.
The initial repository's pinned Rust version is a reproducible baseline, not a
decision that all later CUDA dependencies must support that version forever.
Update toolchains deliberately with the relevant checks and migration notes.

Keep source compilation separate from runtime discovery. `nvcc` being present
does not establish that a usable GPU exists; device discovery does not establish
that the requested kernel was compiled for that device. Neither condition
establishes numerical validation. Report each failure at the correct layer.

Do not enable relaxed/fast math or mixed precision by default before comparison
with the declared reference and docking outcomes. A performance build must record
flags that affect floating-point results. Debug and release behavior should both
preserve explicit finite/error checks required by the public contract.

## 2. Supported-environment matrix to establish

The first GPU release should keep the matrix narrow and measured. This table is
a checklist of observations to collect, not a declaration of support.

| Axis | Required evidence before advertising support |
| --- | --- |
| Linux CPU reference | Pinned toolchain build, parser/numerical/CLI checks |
| NVIDIA GPU architecture | Successful kernels, numerical parity suite, memory/error checks and workload measurements on that architecture |
| Toolkit/driver pair | Recorded versions and successful compilation/runtime tests; no inferred compatibility based only on version numbers |
| Host compiler/linker | Reproducible build and tested C ABI layout |
| Multi-GPU | Per-device identity/isolation, deterministic task ownership, failures and measured scaling |
| Windows/macOS or non-NVIDIA devices | Separate future work; not implied by Rust portability |
| Packaged binary/container | Clean-environment install/run, declared dependencies, preserved notices and matching source/manifest |

Do not choose numerical GPU limits by copying the current CPU BFGS dimension
cap. Determine supported atom/torsion/grid/batch limits from checked allocation
sizes and validated kernel behavior, and report rejection before device access.

## 3. CI and fixture organization

Keep fast CPU checks on ordinary changes. Maintain distinct explicitly invoked
GPU checks once an actual runner and backend exist. Do not label a CPU workflow
as CUDA validation. GPU jobs need a recorded device and runtime environment;
avoid assuming a generic hosted CI runner has a GPU.

Proposed fixture groups are parser/typing, geometry, objective/grid, optimizer,
search/output and GPU agreement. Small authored fixtures belong in the repository
with their provenance. Larger scientific datasets belong in a separate cache or
artifact location with a manifest, checksums and redistribution policy. Unit
tests must not automatically download an entire benchmark dataset.

For downloaded baselines or fixtures, use exact versions/hashes and record how
the expected results were generated. Cached results need an identity that covers
source, input preparation, parameters and compiler/math settings. A stale cache
must not count as verification of changed code.

## 4. Operational behavior to implement

| Concern | Required behavior |
| --- | --- |
| Capacity | Estimate/check grids, poses, optimizer state and scratch before launch; reject integer overflow and unsupported sizes |
| OOM | Fail cleanly or reduce concurrent batch width under an explicit retry policy while preserving requested per-task search effort; record attempts and compute already spent |
| Cancellation | Stop at a safe execution boundary; account for completed work and preserve buffer lifetimes |
| Partial batches | Stable task IDs, explicit per-task state, no lost failures or fabricated completion counts |
| CPU resources | Configurable parsing/output worker limits; do not oversubscribe allocated cores by assumption |
| Disk output | Predictable output location, overwrite policy and completion marker; diagnose insufficient storage |
| Logging | Stage/task/device identifiers, meaningful errors and measured timing; avoid dumping every atom/iteration by default |
| Determinism | State the supported scope; record seeds, RNG versions and scheduling-sensitive settings |
| Long runs | Bound queue growth, input buffering and candidate retention; record throughput including unsuccessful tasks |

A scheduler such as Slurm can invoke a CLI process without a FerrumDock-specific
cluster service. Initial documentation should explain process/resource boundaries
once they exist; a scheduler integration, remote service or web UI is not a
dependency of docking correctness or GPU acceleration.

Allocation retry before launch and restart after partial execution have different
state/accounting requirements. Use [the CUDA contract](cuda-backend-spec.md) for
that distinction and [CLI/artifacts](cli-and-artifacts.md) for attempt identity,
completed effort and total compute spent. Restarting from coordinates alone is
not full-state checkpoint/resume.

## 5. Release stages and gates

| Stage | Allowed description | Required gate |
| --- | --- | --- |
| Current bootstrap | Numerical references and atom-record inspection | Existing CPU tests and explicit unsupported behavior |
| Evaluation prototype | Experimental CUDA energy/gradient evaluation | FD-004 agreement checks and FD-005 decision report |
| Docking development preview | Experimental end-to-end docking for a stated subset | FD-008 valid inputs/poses/output plus baseline/quality report |
| Initial supported release | Supported combinations listed explicitly | Reproducible setup, selected license, artifact provenance, runtime failure tests and documentation matching the supported subset |

Do not publish a scientific performance statement from a microbenchmark alone.
Do not make "GNINA-compatible" the general product label when only one scorer
profile or subset has passed comparison. Describe unsupported chemistry and
behavioral differences in release notes with the exact comparison revision.

Before distributing imported code, datasets, weights or binary dependencies,
record their source, license and preserved notices. The project's distribution
license remains open (D-015); public repository visibility is not a license
selection. No license is selected by this document.

## 6. Versioning and maintenance

Version prepared schemas, scorer/type parameter profiles, result manifests and
device ABI separately from the product version. A changed hash identifies an
artifact; it does not replace a human-readable compatibility version.

Unknown schema versions fail with a specific diagnostic. For a compatible
schema extension, state unknown-field handling and required capabilities. For
an incompatible change, supply a migration tool or explicitly require re-preparation;
never reinterpret old atom/type IDs under a new table silently.

Release notes must include implemented features, supported inputs/platforms,
scientific evidence, known limitations, schema/CLI changes and migration steps.
Do not expose a stable binary plugin ABI or publish crates while those contracts
are still experimental. External native/Python adapters are later FD-012 work.

## 7. Work mapping

FD-004 owns the first optional CUDA build and runtime boundary. FD-008 owns
complete command/output behavior. FD-010/011 own bounded batching, retries and
multi-device behavior. FD-013 owns the first supported release's packaging,
toolchain matrix and documentation gates. See [implementation-backlog.md](implementation-backlog.md)
for exact tasks and dependencies.

## Streaming execution companion

[Streaming CPU–GPU pipeline](streaming-pipeline-spec.md) defines bounded preparation/dispatch/output, CPU allocation and process-pool limits, resource credits and cancellation/drain semantics for FD-010/011. Raw preparation is an optional producer (PR #3), not a dependency of prepared-only execution. Operational tuning must not change per-task scientific effort.
