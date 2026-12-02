# FerrumDock — agent implementation instructions

Read [PROJECT.md](PROJECT.md) first for the project charter, verified baseline,
current workstreams and next gates. This file is the repository-wide working
contract for CLI coding agents and human contributors. More specific scoped
instructions may refine implementation details; current user instructions and
actual evidence determine the work. Do not treat a historical plan as proof
that code is missing or complete.

## Mission and priorities

Build a scientifically correct, measurable, high-throughput empirical docking
engine: Rust host/runtime, validated CUDA C++ computational kernels today,
optional chemistry preparation. Follow the Rust-first cuda-oxide migration in
[#15](https://github.com/eightmm/FerrumDock/pull/15) only behind its compiler,
ABI, scientific and performance gates; do not remove the validated baseline early. Preserve independent scoring, local optimization, global search,
and final rescoring boundaries. First finish GPU-resident search, heterogeneous
ligand batching, bounded end-to-end streaming and real multi-GPU validation,
alongside chemistry and comparator validation. AI inference, rescoring and
learned refinement/search are deliberately deferred until the classical release
readiness and explicit prioritization gate in [PROJECT.md](PROJECT.md#staged-product-development--classical-first-ai-later).
Do not add inference crates, ML dependencies, weights, conversion tools or
neural kernels now. Preserve only the existing graph/mapping, pose identity,
score semantics and buffer ownership boundaries as ordinary empirical work.
Do not introduce a UI, service framework, cluster manager, broad plugin ABI,
or a new chemistry toolkit without an assigned need.

Current main is already an experimental docking application, not the old
bootstrap. Verify the actual checked-out revision and commands before making
any capability claim. Read the [release checklist](docs/release-checklist.md)
for verified platform limits and [PROJECT.md](PROJECT.md) for the dated PR
snapshot. A draft PR, passing mock test, or generated PTX file alone is not a
completed feature.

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
   detailed contracts needed by the assigned task. Check the source and tests.
3. Choose the highest-priority eligible increment in the assigned workstream.
   Dependencies and PR bases matter. Extend a relevant existing branch/PR
   rather than creating parallel implementations of the same runtime or
   algorithm. If its code already landed, verify and proceed to the next gap.
4. Write the concrete acceptance tests with the code. Resolve ordinary
   implementation choices autonomously and record the rationale; escalate
   conflicts with scientific semantics, unsupported scope, licensing, destructive
   changes or insufficient validation instead of silently weakening gates.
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
| `fd-cuda`, `kernels/` | CUDA driver/context, checked ABI, packed arrays, numerical and search kernels |
| `fd-cli` | Command validation, runtime integration, manifests, output, user diagnostics |
| `fixtures/`, `benchmarks/` | Pinned scientific fixtures, reproducible comparisons and evidence |
| Optional preparation tools | Local external chemistry; no mandatory Python in prepared-only core |

Prefer existing Rust modules and workspace dependencies. Add a crate or external
dependency only for a concrete boundary or measured need, with a version and
maintenance rationale. Do not build a second scheduler, independent chemistry
representation, or duplicate scoring formulas. Keep unsafe code narrowly
within the CUDA FFI/driver boundary and document lifetime, index and context
invariants. CPU numerical crates remain safe Rust. Core CLI builds without a
GPU or CUDA toolkit. Never silently fall back to CPU if CUDA is requested.

## Scientific and chemistry invariants

- Coordinates are angstroms; angles are radians. Gradients are derivatives of
  the evaluated energy, not negative forces. Use the existing pose/chart
  conventions and exact chain rule, including the SO(3) left Jacobian away
  from the chart origin. Do not treat quaternion components as four free DOFs.
- Preserve input element, raw AD type, covalent graph, formal/partial charge,
  H state, source/retained/output identity and scorer-specific type separately.
  Unknown is not false, carbon, neutral or zero charge. PDBQT alone is not an
  authoritative chemical graph. Validate existing `fdmol-v1` contracts; a
  new preparation view must converge on that boundary rather than replacing
  it without an explicit schema migration.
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
  spans, explicit chain and task ownership, exact grid/profile/optimizer and
  precision compatibility. Reordering must not change chemical state or
  scientific budget. Validate host arithmetic and device bounds before launch.
  Preserve a stable pose ID and coordinate/frame association through ranking
  and serialization. Scorer-specific features are not canonical chemistry;
  future model adapters must derive their own features without mutating the graph.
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
experiment establishes an improvement. L-BFGS is the leading FD-009 candidate,
not yet promoted. Treat geometry-aware scaling, CLS, parallel line search,
first-order optimizers, hybrid coarse/fine and alternative global search as
independent experiments. Maintain fixed-chart correctness and consistent
quasi-Newton history; count all trial evaluations. Use same input/scientific
effort, then compare quality at fixed wall time and time at matched quality.

CPU baseline:

```sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --locked --offline -- -D warnings
cargo test --workspace --locked --offline
cargo build --release --locked --offline -p fd-cli
cargo run -p fd-cli -- status
cargo run -p fd-cli -- --help
```

Use Rust 1.85.1 as pinned unless an explicit migration is approved. For
optional Python code, run its actual syntax/policy tests and the exact pinned
chemistry environment where applicable. Do not install packages or download
datasets during ordinary docking/tests. Keep test inputs small and provenance
explicit. Do not commit private structures, large generated data or credentials.

GPU lane, only on an authorized available GPU:

```sh
cargo test -p fd-cuda --locked --offline -- --include-ignored --test-threads=1
cargo test -p fd-cli --test dock_real_pdb --test screen_cli --locked --offline -- --ignored --test-threads=1
```

Run ignored tests only when their specific hardware requirements are satisfied;
filter multi-device tests on a single GPU. For kernel changes record code/PTX
hashes, device/driver/toolchain/math flags, precision, CPU/device numerical
and error validation, synchronization and timings, occupancy and memory
measurements. Respect assigned device visibility, CPU affinity and Slurm
allocations. Do not claim GPU validation from CPU CI.

Every completed work item must have source, focused regression tests, observed
results, documented support/limits, PR/commit and remaining gaps. Add actual
end-to-end benchmarking against pinned GNINA (CNN disabled) and Uni-Dock,
including its appropriate batch modes. Keep failed/unsupported cases and all
seeds in denominators; report direct vs validated symmetry-aware RMSD,
first-result latency, wall time, throughput, memory and stage timing. Do not
equate a kernel-only speedup, small fixture result, or matching option names
with matched-quality docking speedup.

Use [PROJECT.md](PROJECT.md) for milestone gates and branch order. Update
`PROJECT.md` only for meaningful changes in direction, priorities or verified
state, with dated evidence; update task-level detail in existing docs instead
of maintaining duplicate backlogs. Project licensing (D-015) is unresolved;
do not publish packages or import upstream source/parameter assets without
license/provenance review and required notices.
