# FerrumDock documentation map

Updated 2026-12-02. **Main contains an experimental CPU/CUDA empirical docking engine for prepared inputs.** See [PROJECT.md](../PROJECT.md) for a dated verified baseline, active PR dependencies and the next execution gates. A proposed schema, algorithm, command or release gate is not evidence of implementation.

## Start here

1. Read [PROJECT.md](../PROJECT.md), [AGENTS.md](../AGENTS.md), and the [project README](../README.md) for what runs today, the roadmap and agent rules. Use [release checks](release-checklist.md) and historical [bootstrap validation](bootstrap-validation.md) as revision-scoped evidence.
2. Read [the architecture](architecture.md) and [accepted decisions](decisions.md)
   for the empirical-docking-first scope and Rust/CUDA boundaries.
3. Use [the milestone plan](implementation-plan.md) to locate the next eligible
   stage, then [the implementation backlog](implementation-backlog.md) for its
   exact work items, dependencies and completion evidence.
4. Read the detailed contract for the component being changed. Resolve or
   update the relevant [open decision](open-decisions.md) using implementation
   evidence; do not silently turn a draft assumption into a compatibility claim.
5. Use [the Korean CLI handoff](cli-handoff.md) to start the next coding session.

FD-001–008 are implemented in a narrow prepared, single-complex scope; full upstream parity and GPU-resident global search are still open. FD-009 has preliminary measured optimizer results, and FD-010/011 have scheduler foundations and single-device screen. Follow the current workstreams in [PROJECT.md](../PROJECT.md), not the old bootstrap order.

## Detailed contracts

| Document | What it defines | Main work IDs |
| --- | --- | --- |
| [Chemistry and scoring](chemistry-and-scoring.md) | Raw AD labels versus XS types, contextual typing, parameters, pair formulas, exclusions, gradients and reporting corrections | FD-001, FD-003 |
| [Prepared input](prepared-input-spec.md) | Proposed complete-molecule schema, authoritative topology, source maps, PDBQT tree state machine, unsupported inputs and fixtures | FD-001 |
| [Pose and search](search-and-pose-spec.md) | Coordinate frame, rotations/torsions and derivatives, MC state, budgets, RNG identity and candidate diversity | FD-002, FD-006, FD-007 |
| [CUDA backend](cuda-backend-spec.md) | Host/device layout, checked sizes, C ABI, ownership, streams, kernel stages, failures and measurements | FD-004, FD-006, FD-010, FD-011 |
| [Scoring extensions](scoring-extension-spec.md) | Empirical profile boundaries, native dispatch, score/gradient metadata and deferred external adapter requirements | FD-003, FD-012, FD-014 |
| [CLI and artifacts](cli-and-artifacts.md) | Current commands, proposed molecular commands, configuration, task accounting, output mapping and manifests | FD-008, FD-010 |
| [Optimizer experiments](optimizers.md) | Full-BFGS baseline and separate L-BFGS, line-search and ADADELTA comparisons | FD-006, FD-009 |
| [Compatibility and validation](compatibility-and-validation.md) | Support matrix, fixture provenance, verification layers and numerical tolerance policy | FD-001 through FD-008 |
| [Benchmark protocol](benchmarks.md) | Comparable workloads, timing boundaries, quality metrics, seed variation and result evidence | FD-005, FD-008 through FD-011 |
| [Runtime and release](runtime-and-release.md) | Optional builds, environment matrix, bounded execution, packaging, versions and release gates | FD-004, FD-008, FD-010, FD-013 |

## Planning and evidence

| Document | Source of truth |
| --- | --- |
| [Project charter and roadmap](../PROJECT.md) | Mission, dated main/PR snapshot, priorities and promotion gates |
| [Implementation plan](implementation-plan.md) | Milestone order and coarse implementation status |
| [Implementation backlog](implementation-backlog.md) | Canonical detailed task IDs, dependencies, status and acceptance evidence |
| [Decisions](decisions.md) | Founding scope and accepted direction |
| [Open decisions](open-decisions.md) | Draft defaults, choices still to settle and when evidence is needed |
| [References](references.md) | Primary sources and pinned upstream revisions |
| [Bootstrap validation](bootstrap-validation.md) | Historical checks for the implemented bootstrap, not future milestone completion |
| [CLI handoff](cli-handoff.md) | Next-session instructions in Korean |
| [AGENTS.md](../AGENTS.md) and [contributor guide](../CONTRIBUTING.md) | Repository work conventions and change evidence |

Code, tests and observed results establish runtime capabilities. When they
contradict a document, investigate and fix the discrepancy; do not claim support
from the document alone. Update the applicable contract and task evidence with
the code change. Keep historical validation reports labeled with their revision
rather than editing them to imply that later checks were already run.

## Scope boundaries

Main supports experimental prepared-input CPU/CUDA single-complex docking and
single-device screen with Vina/Vinardo-form profiles. Raw format inspection is
not chemical preparation. CUDA local solves are on device; Monte Carlo control
remains on CPU and cross-ligand kernels are not implemented on the main snapshot.
Separate draft PRs are not main capabilities. Current priorities are resident
GPU search, true ligand batching, bounded streaming, raw chemistry and
independent comparator validation, with multi-GPU hardware gates. AI rescoring,
flexible receptor geometry and other research extensions remain deferred.
See the [classical-first staged roadmap](../PROJECT.md#staged-product-development--classical-first-ai-later)
and [FD-012 extension boundary](scoring-extension-spec.md#4-deferred-external-adapter-boundary).
The [CUDA Rust proposal #15](https://github.com/eightmm/FerrumDock/pull/15) is a
separate gated feasibility/migration workstream, not an already available backend.
See [PROJECT.md](../PROJECT.md) and [release checklist](release-checklist.md).
