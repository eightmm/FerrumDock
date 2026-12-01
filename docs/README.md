# FerrumDock documentation map

Updated 2026-12-01. **The executable is a CPU reference bootstrap, not a docking
engine.** This documentation describes both that implemented subset and the
work required to build a measured CUDA docking engine. A proposed schema,
algorithm, command or release gate is not evidence of implementation.

## Start here

1. Read the [project README](../README.md) for what runs today and
   [bootstrap validation](bootstrap-validation.md) for checks actually executed.
2. Read [the architecture](architecture.md) and [accepted decisions](decisions.md)
   for the empirical-docking-first scope and Rust/CUDA boundaries.
3. Use [the milestone plan](implementation-plan.md) to locate the next eligible
   stage, then [the implementation backlog](implementation-backlog.md) for its
   exact work items, dependencies and completion evidence.
4. Read the detailed contract for the component being changed. Resolve or
   update the relevant [open decision](open-decisions.md) using implementation
   evidence; do not silently turn a draft assumption into a compatibility claim.
5. Use [the Korean CLI handoff](cli-handoff.md) to start the next coding session.

The next concrete increment is **FD-001.01: prepared-molecule schema and atom
maps**, followed by the parser, chemistry validation and contextual typing
items in FD-001. The existing record parser does not satisfy those tasks.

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

| [Universal input and preparation](universal-input-spec.md) | Raw format gateway, optional chemistry adapters, normalized state and provenance, policies and capability gates | FD-015–017 |

## Planning and evidence

| Document | Source of truth |
| --- | --- |
| [Implementation plan](implementation-plan.md) | Milestone order and coarse implementation status |
| [Implementation backlog](implementation-backlog.md) | Canonical detailed task IDs, dependencies and acceptance evidence; 82 remaining work items (including raw-input and typing extensions) |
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

FD-000 is complete. FD-001 has raw atom-record and registry foundations only.
Full molecular input, automatic contextual typing, molecular optimization,
CUDA evaluation, Monte Carlo search and real pose output remain unfinished.
This documentation expansion promotes none of those milestones.

The critical path is prepared chemistry → pose/reference math → small CUDA
evaluation → a measured feasibility decision → optimizer/search → real docking
and quality validation. It does not require building an entire independent CPU
docking engine before measuring CUDA.

Batch screening, optimizer improvements and a supported release follow that
baseline. Additional empirical profiles are selectable later work. AI rescoring,
model-driven search, flexible receptor geometry and other research features
remain deferred unless explicitly prioritized. Their contracts are preserved
without making them first-prototype dependencies.
