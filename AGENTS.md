# FerrumDock — agent implementation instructions

Read [PROJECT.md](PROJECT.md) first for the project charter, verified baseline,
current workstreams and next gates. This file is the repository-wide working
contract for CLI coding agents and human contributors. More specific scoped
instructions may refine implementation details; current user instructions and
actual evidence determine the work. Do not treat a historical plan as proof
that code is missing or complete.

## Mission and priorities

Build a scientifically correct, measurable, high-throughput empirical docking
engine with a Rust host/runtime, CUDA compute kernels and optional chemistry
preparation. CUDA uses bundled PTX built from Rust-authored kernels with
`cuda-oxide`. [CUDA Rust migration](docs/cuda-rust-migration.md) records the
cutover and remaining validation. Preserve independent scoring, local optimization, global search,
and final rescoring boundaries. First finish GPU-resident search, heterogeneous
ligand batching, bounded end-to-end streaming and real multi-GPU validation,
alongside chemistry and comparator validation. External AI rescoring is out of
scope: do not restore the removed subprocess/CLI/ML path. Native AI inference
and data fitting remain deferred. Complete
AD4 and native CUDA score/minimize/dock/refinement capabilities; retain CPU
FP64 references and optional chemistry preparation. Do not introduce a UI, service framework, cluster
manager, broad plugin ABI, or a new chemistry toolkit without an assigned need.

FerrumDock runs experimental CPU/CUDA docking and screening on prepared inputs.
Verify the checked-out revision and commands before making capability claims.
[PROJECT.md](PROJECT.md) records the integration baseline, and the
[release checklist](docs/release-checklist.md) records platform-specific results.

## Start every coding session

1. Inspect `git status --short --branch`, `git log -1 --oneline`, branch
   ancestry, and existing local changes. Fetch remote refs only when appropriate.
   If GitHub access is available, inspect open PRs, their actual bases, checks and
   discussion (for example `gh pr list --state open`). Do not assume a numbered
   PR is still open or that a feature branch is part of main.
2. Read [PROJECT.md](PROJECT.md), [README.md](README.md), the
   [documentation index](docs/README.md), and the relevant work item in
   [implementation plan](docs/implementation-plan.md) and
   [implementation backlog](docs/implementation-backlog.md). Read only the
   detailed contracts needed by the assigned task. For chemistry or scoring,
   read [chemistry and scoring](docs/chemistry-and-scoring.md). Inspect the
   source, tests and current CLI `status` and `--help`.
3. Choose the highest-priority eligible increment in the assigned workstream.
   Dependencies and PR bases matter. Extend a relevant existing branch/PR
   rather than creating parallel implementations of the same runtime or
   algorithm. If its code already landed, verify and proceed to the next gap.
4. Add focused acceptance tests for changed behavior when coverage is missing.
   Resolve ordinary implementation choices autonomously and record the rationale.
   Escalate conflicts with scientific semantics, unsupported scope, licensing,
   destructive changes or insufficient validation.
5. Run the relevant checks below. Update the detailed task evidence and affected
   CLI/docs. Report revision, implementation vs proposal, measured vs unmeasured
   behavior, outstanding work and next eligible increment.

Preserve other agents' and the user's changes. Never reset, overwrite, force
push, merge a draft, rewrite another branch, or alter the default branch without
appropriate authorization. For stacked changes, keep the parent/child diff
reviewable and coordinate rebases/retargeting rather than duplicating parent
commits. A document-only change is not a reason to restart an implemented
milestone. Prefer a small reviewable PR with tests to a monolithic speculative
rewrite.

## Source ownership and module boundaries

| Location | Responsibility |
| --- | --- |
| `fd-core` | Pose, fixed chart, geometry, numerical contracts and errors |
| `fd-chem` | Source identity, prepared graph, parsing, contextual typing, provenance |
| `fd-scoring` | Profile parameters, direct/grid objective, analytic derivatives, reporting |
| `fd-optim` | Optimizers, Monte Carlo reference/controller, candidate diversity, scheduler |
| `fd-cuda`, `kernels/` | CUDA driver/context, checked ABI, packed arrays and the native CUDA kernels that own device inner loops (Rust-authored, bundled PTX). Use the checked Rust ABI and preserve CUDA validation gates in [CUDA Rust migration](docs/cuda-rust-migration.md). Keep the CUDA Rust toolchain isolated outside the root offline workspace (pinned host Rust 1.100.1) |
| `fd-cli` | Command validation, runtime integration, manifests, output, user diagnostics |
| `fixtures/`, `benchmarks/` | Pinned scientific fixtures, reproducible comparisons and evidence |
| Optional preparation tools | Local chemistry preparation and comparator runs. Prepared-only core builds independently |

Prefer existing Rust modules and workspace dependencies. Add a crate or external
dependency only for a concrete boundary or measured need, with a version and
maintenance rationale. Do not build a second scheduler, independent chemistry
representation, or duplicate scoring formulas. Keep unsafe code narrowly
within `crates/fd-cuda/src/driver.rs`. A C ABI must specify lengths, layouts,
atom order, precision, lifetime and ownership, device and stream, completion,
and errors. The five CPU crates forbid unsafe code, and their interfaces
remain experimental. The CLI builds without a GPU or CUDA toolkit. A requested
CUDA backend must fail explicitly when unavailable.

## Deployment and hardware-portability invariants

Follow the product requirements in [PROJECT.md](PROJECT.md) and the
[WS30 portable deployment contract](docs/workstreams/30-portable-deployment.md).
Preserve a compiler-free user installation target: one native executable per
qualified OS/CPU target, with embedded Rust PTX and distributable validated
parameter data. Keep kernel regeneration maintainer-only. No mandatory
CUDA Toolkit, nvcc, external docking programs, Python/Conda, RDKit/Meeko or
network for qualified native workflows. CPU execution must not discover or
load CUDA when explicitly selected. An explicit CUDA request must fail closed
if unavailable; do not silently substitute CPU or reduce scientific work.

Maintain a generic qualified PTX baseline and use capability-based device
selection (actual compute capability, features, launch and memory limits).
No GPU-name-specific scientific path or mandatory per-device rebuild.
Optional specialized artifacts must share the reviewed source/ABI, be
versioned and bundled, and pass independent numerical and real-hardware
qualification. Operational choices stay internal; record actual backend,
kernel/hash, precision and resolved policy. Do not promise universal GPU or
OS support from successful compilation or a single device test. Current
owner scope is Linux x86_64 CPU and NVIDIA CUDA only. Do not implement or
plan AMD/HIP, Apple Metal, Intel/OpenCL/Vulkan, other GPU backends or
other OS release targets in this workstream.

Minimize external build/runtime dependencies; justify and pin new crates,
audit transitive licenses and parameter-data rights, and preserve
locked/offline provisioning. Do not trade correctness or safe standard
libraries for an artificial zero-dependency count. Distinguish current support
from release targets. Public packaging requires the remaining FD-013 release
gates below. Extend the existing #31/#50–52 workstreams instead of creating
duplicate release or scheduler infrastructure.

## Scientific and chemistry invariants

- Measure coordinates in angstroms and angles in radians. Define gradients
  as derivatives of the evaluated energy. Use the existing pose/chart
  conventions and exact chain rule, including the SO(3) left Jacobian away
  from the chart origin. Do not treat quaternion components as four free DOFs.
- Preserve input element, raw AD type, covalent graph, formal/partial charge,
  H state, source/retained/output identity and scorer-specific type separately.
  Reject unknown types and unsupported chemistry explicitly. Preserve atom
  order and record any preparation changes to H, protonation, charges or
  types. Validate the existing `fdmol-v1` graph and provenance. A replacement
  preparation representation requires an explicit schema migration.
- Use pinned, validated chemistry adapters for perception, protonation/state
  selection, explicit/merged H, and torsion preparation. Never silently remove
  metal/cofactor/water, select stereoisomers, invent missing bonds or repair
  protein heavy atoms. Explicitly distinguish rejected/unsupported from
  accepted ordinary protein–ligand chemistry. Keep raw preparation optional.
- Each scorer owns its type/parameter namespace, radius, flags, charge
  requirements, energy/gradient, exclusions, cutoff and reporting conventions.
  Distinguish active torsions, TORSDOF and effective reporting torsions.
  Keep intermolecular/intramolecular energy, search penalties and final reported
  score separate. Verify grid energy/gradient consistency. Do not combine scores
  of incompatible units or directions as though they were energies.
- Compare pinned upstream preparations and scorers atom-by-atom and term-by-term
  before calling an implementation compatible. Analytic Vina-form agreement on
  four crystal poses is not full spline-table, typing or docking parity.
  Preserve the CPU reference and finite-difference tests; handle nonsmooth
  boundaries explicitly. Do not loosen tolerances merely to pass a failing case.

## GPU hot path and execution invariants

- Prefer resident typed data, immutable receptor grids and per-chain optimizer/
  MC state; move computation into CUDA only behind a validated boundary. No
  per-iteration Python callback or host trait dispatch in native kernels.
  Share tested numerical primitives between variants, not copied formulas.
- A packed batch must carry checked counts/offsets, per-ligand atom/DOF/pair
  spans, explicit chain and task ownership, and exact grid, profile,
  optimizer and precision compatibility. Preserve chemical state and the
  scientific budget when reordering. Validate host arithmetic and device bounds before launch.
- CUDA handles remain on their creating owner thread unless a future validated
  ownership model says otherwise. Explicit stream/event dependencies and
  buffer/cache leases last through the final device consumer. A returned
  launch or host timeout is not completion. No unsafe Send/Sync workaround,
  reuse of in-flight buffers, implicit cross-context grid sharing or fabricated
  success. Update CUDA source, ABI and reproducibly generated bundled PTX
  together when introducing a kernel; never edit PTX by hand to fake support.
- Implement bounded producers, ready queues, GPU microbatches and output
  consumers. Dispatch at compatible work threshold, max wait or EOF; never
  require every ligand to finish preparation first. Ensure fairness, final
  tail flush and no head-of-line blocking. Bound bytes as well as counts,
  including prep/adapter workspace, caches, pinned staging, temporary buffers
  and output. Nominal scheduler estimates are not measured RSS/free VRAM.
- Reserve result capacity before launch; release credits after the matching
  safe completion and actual artifact publication. Keep stable task IDs,
  attempts and RNG identities through batching, splitting and routing.
  Retry/cancel/OOM must preserve per-task scientific effort, account for work
  already spent, and never lose or duplicate terminal task rows. Reducing
  operational batch width is not permission to reduce chains, iterations,
  candidate count or precision. Do not promise bitwise CPU/GPU equivalence.

## Experiments, checks and definition of done

Keep `opt00` BFGS+Armijo as the current default until a separately reviewed
experiment establishes an improvement. L-BFGS remains the leading FD-009
candidate. Treat geometry-aware scaling, CLS, parallel line search,
first-order optimizers, hybrid coarse/fine and alternative global search as
independent experiments. Maintain fixed-chart correctness and consistent
quasi-Newton history. Count all trial evaluations. Hold inputs and scientific
effort fixed, then compare quality at fixed wall time and time at matched quality.

Run the CPU baseline.
On a clean checkout, run `cargo fetch --locked` once before these offline checks.

```sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --locked --offline -- -D warnings
cargo test --workspace --locked --offline
cargo test -p fd-cuda --example fd009_optimizer_bench --locked --offline
cargo test -p fd-cli --example search_policy_bench --locked --offline
cargo build --release --locked --offline -p fd-cli
cargo run -p fd-cli --locked --offline -- status
cargo run -p fd-cli --locked --offline -- --help
```

Use the pinned Rust 1.100.1 host toolchain, the only host compiler for these
checks. Run the Python policy checks when changing
the optional preparation bridge or comparator.

```sh
python3 -m py_compile tools/prepare_input.py benchmarks/compare_engines.py
python3 -m unittest discover -s tools/tests -v
python3 -m unittest discover -s benchmarks/tests -v
```

Use the exact pinned chemistry environment for live bridge validation.
Do not install packages or download datasets during ordinary docking or tests.
Keep test inputs small and provenance explicit. Do not commit private
structures, large generated data or credentials.

Run the single-GPU lane on authorized NVIDIA hardware.

```sh
cargo test -p fd-cuda --locked --offline -- --include-ignored --test-threads=1
cargo test -p fd-cli --test dock_real_pdb --test screen_cli --locked --offline -- \
  --ignored --test-threads=1 --skip live_two_device_screen_preserves_task_identity
```

With at least two assigned visible GPUs, run the additional integration test.

```sh
cargo test -p fd-cli --test screen_cli --locked --offline -- \
  live_two_device_screen_preserves_task_identity --ignored --test-threads=1
```

For kernel changes record source/PTX hashes, device, driver, CUDA/compiler,
precision, math flags, workload, warm-up, CPU/device numerical and error
validation, synchronization/timing boundaries and a profile with occupancy
and memory measurements. Respect assigned device visibility, CPU affinity and
Slurm allocations. Do not claim GPU validation from CPU CI.

Completion evidence includes changed files, focused tests where applicable,
observed results, supported scope, revision and remaining gaps. Benchmark
performance claims end to end against relevant pinned baselines. Use GNINA
with CNN disabled and the applicable Uni-Dock batch mode for external
comparisons. Include all seeds and failures in denominators. Report direct
receptor-frame RMSD and validated symmetry-aware RMSD where available,
first-result latency, wall time, throughput, memory and stage timing. Do not
equate a kernel-only speedup, small fixture result, or matching option names
with matched-quality docking speedup.

Use [PROJECT.md](PROJECT.md) for milestone gates and current priorities. Update
`PROJECT.md` only for meaningful changes in direction, priorities or verified
state, with dated evidence. Record work-item details in the existing backlog.
FerrumDock adopted Apache-2.0 for its own code on 2026-12-07.
[D-015](docs/open-decisions.md#d-015--q-019-resolution)
FD-013 still requires a clean-machine rehearsal on a second host,
reproducibility CI evidence, final bundled PTX/cuda-oxide notices,
and confirmation of the banner rights in `docs/assets`. The embedded
Richardson Top8000 rotamer data retain CC BY 4.0 and are excluded from the
Apache-2.0 grant. Preserve the attribution and accompanying license, upstream
README and checksums in release archives. [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES)
[Release checklist](docs/release-checklist.md)
Publication and upstream source or parameter imports require license and
provenance review and applicable notices.
