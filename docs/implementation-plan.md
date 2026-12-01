# Implementation plan and CLI handoff

Status: M0 bootstrap complete; FD-001 has raw-record/registry foundations, with complete prepared input still unfinished. Updated 2026-12-01.

Executed checks and current limitations are recorded in [bootstrap-validation.md](bootstrap-validation.md).

## Goal and current boundary

Build a correct, measurable CUDA empirical docking engine with a Rust host. Preserve clean scoring and optimizer boundaries so later extensions do not require rewriting search. AI integration is not part of the first milestones.

M0 provides a buildable workspace, a raw PDBQT atom-record parser and type registries, CPU pair scoring, a generic numerical optimizer, developer-facing CLI commands, and this plan. These are reference components. A runnable `dock` name must not be mistaken for an implemented docking pipeline.

**Do not require a full independent Rust CPU docking engine before testing CUDA.** Implement enough CPU reference behavior to validate the next device component; reuse pinned upstream executables as end-to-end comparators.

## Start a coding session

Read the root `AGENTS.md`, then [architecture.md](architecture.md), [chemistry-and-scoring.md](chemistry-and-scoring.md), this plan, and [benchmarks.md](benchmarks.md). Inspect the current source and repository status before assuming a task is complete. `cargo run -p fd-cli -- status` and `cargo run -p fd-cli -- plan` are the bootstrap entry points; use `--help` for the exact current command surface.

The synthetic optimizer demo and pair-scoring command check development plumbing. They are not docking benchmarks. Build and tests should work on a machine without CUDA. Device-dependent checks belong in an explicitly invoked GPU suite once such a backend exists.

### Suggested next instruction for a CLI coding agent

> Read AGENTS.md, docs/chemistry-and-scoring.md, and docs/implementation-plan.md. Complete FD-001, building on fd-chem's raw PDBQT atom-record parser and separate AD4/XS registries. Define a small, explicit prepared-molecule fixture contract and provenance manifest; implement whole-molecule structural validation and topology-dependent typing, preserving atom maps and hydrogen/preparation policies. Add rigid and one-torsion fixtures without introducing a chemistry-preparation toolkit. Do not infer molecular chemistry from a parsed atom label alone. Record unsupported input states. Run the relevant checks and update the task's evidence and status. Stop at the task boundary; do not claim docking or CUDA support and do not start AI integration. If FD-001 is already demonstrably complete, proceed to the next eligible task in the dependency table.

Task completion requires source, tests, and evidence recorded together. A task is not complete because its future interface is declared. A later session should update this document with a commit or report link, rather than silently changing a checkbox.

## Task graph

All paths marked *planned* are proposed destinations, not existing implementations.

| ID | Task | Dependencies | Primary implementation area | Status |
| --- | --- | --- | --- | --- |
| FD-000 | Workspace, CPU reference components, truthful CLI, design docs | None | Existing six crates and docs | Complete: [validation](bootstrap-validation.md) |
| FD-001 | Prepared input fixtures, chemistry typing, and provenance contract | FD-000 | `fd-chem`, `fd-core`; molecule fixtures (planned) | Partial: raw records and registries only |
| FD-002 | Pose transforms and molecular gradient projection | FD-001 | `fd-core`; reference tests | Planned |
| FD-003 | CPU molecular objective and grid reference | FD-001, FD-002 | `fd-scoring` | Planned |
| FD-004 | Small CUDA energy/gradient prototype | FD-002, FD-003 | `fd-cuda`; `kernels/` (planned) | Planned |
| FD-005 | CUDA prototype decision report | FD-004 | `benchmarks/` (planned), docs | Planned |
| FD-006 | Device local optimizer baseline | Proceed decision from FD-005 | `fd-cuda`, `fd-optim` | Planned |
| FD-007 | Device Monte Carlo search and candidate output | FD-006 | `fd-cuda`; search module (planned) | Planned |
| FD-008 | Real docking CLI and baseline validation | FD-007 | `fd-cli`, output writer, benchmark runner | Planned |
| FD-009 | Controlled optimizer comparisons | FD-008 | `fd-optim`, kernels, benchmarks | Planned |
| FD-010 | Batched screening and scheduling | FD-008 | `fd-cuda`, host scheduling | Planned |
| FD-011 | Receptor heterogeneity and multi-GPU | FD-010 | Scheduling and buffer management | Planned |
| FD-012 | External rescoring adapter design/implementation | FD-008; separately prioritized | Future adapter modules | Deferred |

FD-009 and FD-010 can proceed independently once the shared baseline is stable. FD-012 is a preserved extension point, not a dependency of docking acceleration.

## Milestone acceptance criteria

### FD-001 — Prepared inputs and provenance

Define a minimal prepared input contract containing atoms, coordinates, types, bonds/torsion ownership, exclusions, and identifiers. Keep preparation external initially. Include valid and rejected synthetic fixtures with documented provenance. Fixture licenses and redistribution rights must be explicit before incorporating external structures.

Existing work: strict per-atom PDBQT parsing and explicit AD4/XS registries. Remaining work: full file/tree handling, prepared graph and hydrogen policy, topology-dependent XS assignment, complete atom maps, and molecule-level fixtures. Parsing one record must not satisfy the entire milestone. Use the precise contracts and golden-fixture list in [chemistry-and-scoring.md](chemistry-and-scoring.md).

Acceptance:

- Receptor and ligand atom identity/order round-trip without silent reordering.
- Units and charge/typing requirements are machine-readable or explicitly documented.
- Invalid indices, nonfinite coordinates, invalid torsion trees, and unsupported chemistry are rejected.
- `TORSDOF`, active pose torsions, and effective Vina reporting torsions remain separate quantities.
- Unsupported/unknown atom labels and missing preparation data cannot silently become default carbon types or zero charges.
- The format does not imply that atom typing, protonation, or torsions were inferred by FerrumDock.

### FD-002 — Pose geometry

Implement translation, rigid rotation, torsion subtree transforms, and Cartesian-to-parameter gradient projection. Define quaternion normalization, tangent-update, periodic-angle, and optimizer-history policies.

Acceptance:

- Rigid transforms preserve internal distances; torsion moves only the declared subtree.
- Analytic parameter gradients match finite differences at ordinary configurations.
- Tests cover angular wrapping, a near-zero rotation, and coupled rotation/torsion motion.
- Unsupported cyclic constraints fail explicitly.

### FD-003 — CPU molecular objective and grids

Extend pair references to a declared receptor–ligand objective with correct atom typing and exclusions. Add the chosen grid layout/interpolation and its derivative. Pin the upstream scorer version used for comparison. State which corrections and refinement differences remain unsupported.

Acceptance:

- Energy and gradients agree with finite differences away from documented nondifferentiable boundaries.
- Grid versus direct scoring errors are quantified as resolution changes.
- Input preparation and scorer settings reproduce the comparison fixtures.
- A complete Vina compatibility claim is withheld until all required terms and conventions are covered.

### FD-004 and FD-005 — CUDA prototype and decision

Add opt-in CUDA compilation/runtime setup without making CPU development depend on CUDA. Transfer prepared immutable data once; evaluate a batch of poses and return values/gradients. Start with one receptor and one GPU. Measure host transfers, kernel execution, and complete evaluation separately.

The decision report must contain reproducible hardware/toolchain/configuration records, numerical errors, poses per second versus batch size, and a profile identifying the limiting component. Include ligand size and torsion variation. Compare at least two plausible parallel mappings where profiling justifies it.

**Proceed** if the implementation is numerically trustworthy and the profile supports a plausible device-resident optimizer/search path on the intended workloads. **Revise** if occupancy, transfers, or irregular work dominate. **Pause** if the required correctness or useful workload performance cannot be established. No fixed speedup is promised in advance.

### FD-006 — Device local optimization

Implement the baseline molecular BFGS/Armijo behavior with bounded work, nonfinite detection, curvature safeguards, and explicit termination. Start from matched prepared poses and compare with the CPU reference. Full matrices, packed storage, and kernel fusion are profiling choices.

Acceptance includes final energy/gradient distributions, failure counts, objective-evaluation counts, runtime distributions, and memory/register use. Bitwise trajectory identity is not expected across CPU/GPU; permitted numerical and behavioral differences must be documented.

### FD-007 — Device search

Move mutation, local minimization, acceptance, random state, and candidate retention into the device execution design. Seed trajectories reproducibly within a declared implementation/version. Preserve an explicit diversity criterion. Export candidates with their identities, parameters, and raw score components.

Acceptance includes fixed-seed repeatability on the same configuration, seeded multi-run comparisons, finite valid poses, correct box/bond constraints, and no per-step CPU callbacks. Long chains and many short chains are different search budgets and must be reported as such.

### FD-008 — First real docking command

Add supported prepared input loading, validated search-box/configuration handling, a real pose-output writer, and a run manifest. Begin with a narrow documented input format. Use pinned GNINA with CNN disabled and a suitable GPU docking comparator under disclosed settings.

Acceptance is the first end-to-end benchmark report: throughput and latency alongside pose quality, failure rates, and compatibility limitations. CPU numerical unit tests alone cannot satisfy it. Replace the explicit unavailable error only when this path produces and validates real molecular results.

### FD-009 — Optimizer experiments

Run the four initial experiments defined in [optimizers.md](optimizers.md), changing one factor at a time. Maintain the baseline until a candidate improves the relevant time/quality frontier. Do not introduce a composite geometric/CLS/hybrid optimizer as the default without separate ablations.

### FD-010 and FD-011 — Scaling

First optimize multiple ligands against one receptor, with grid reuse, memory budgeting, and atom/torsion bucketing where justified. Then measure heterogeneous receptors and multiple GPUs separately. Include preparation and output throughput to expose new host bottlenecks. Device count alone is not a scaling result.

### FD-012 — Deferred rescoring

Design an adapter around stable batches, atom mappings, score metadata, ownership, and synchronization. A no-gradient final rescoring adapter should precede model-driven local optimization. No specific AI framework or model is a prerequisite for the first docking release.

## Required completion note

For each completed task, record:

1. Commit and changed files.
2. Supported input/algorithm subset and remaining limitations.
3. Commands actually run and their outcome.
4. Reference versions, fixture provenance, and numerical tolerances.
5. For GPU work, device/driver/CUDA versions, precision, and profiling evidence.
6. The next eligible task and any design decision changed by the results.

Keep benchmark artifacts separate from generated molecular datasets. Do not commit large datasets, private receptor structures, temporary binaries, or cached model weights.
