# FerrumDock documentation map

Updated 2026-12-03 for integration baseline `53b663e`. FerrumDock runs
experimental CPU/CUDA docking and prepared-input screening. The release
checklist records the measured hardware and software boundaries.
[Project charter](../PROJECT.md), [Release checklist](release-checklist.md)

## Start here

1. Read the charter and repository rules for scope, baseline and next gates.
   [PROJECT.md](../PROJECT.md), [AGENTS.md](../AGENTS.md)
2. Check the CLI and the current implementation on the checked-out revision.
   [Project README](../README.md), [CLI handoff](cli-handoff.md),
   [13-command inventory](cli-and-artifacts.md#1-current-command-surface)
3. Use the milestone plan and current detailed status to locate an eligible
   increment. Read the component contract and its relevant open decisions.
   [Milestone plan](implementation-plan.md#task-graph),
   [Recorded status](implementation-backlog.md#recorded-status-2026-12-02),
   [Open decisions](open-decisions.md)

## Detailed contracts

| Document | What it defines | Main work IDs |
| --- | --- | --- |
| [Chemistry and scoring](chemistry-and-scoring.md) | Raw AD labels versus XS types, contextual typing, parameters, pair formulas, exclusions, gradients and reporting corrections | FD-001, FD-003 |
| [Prepared input](prepared-input-spec.md) | Proposed complete-molecule schema, authoritative topology, source maps, PDBQT tree state machine, unsupported inputs and fixtures | FD-001 |
| [Pose and search](search-and-pose-spec.md) | Coordinate frame, rotations/torsions and derivatives, MC state, budgets, RNG identity and candidate diversity | FD-002, FD-006, FD-007 |
| [CUDA backend](cuda-backend-spec.md) | Host/device layout, checked sizes, C ABI, ownership, streams, kernel stages, failures and measurements | FD-004, FD-006, FD-010, FD-011 |
| [CUDA Rust migration](cuda-rust-migration.md) | Owner-authorized O17 cutover to sole Rust bundled PTX backend; historical CR-08 parity evidence and deferred validation gates | FD-004, FD-006, FD-007, FD-009, FD-010, FD-011, FD-013 |
| [Scoring extensions](scoring-extension-spec.md) | Empirical profile boundaries, native dispatch, score/gradient metadata and external adapter design | FD-003, FD-012, FD-014 |
| [Element/feature custom score](element-feature-custom-score.md) | Proposed element-plus-feature custom empirical scorer lane within `fd-scoring` | FD-014 |
| [AD4 scoring parity](ad4-scoring-parity.md) | AutoDock4 grid/map/scoring parity plan for `fd-scoring` and preparation | FD-014 |
| [Scoring hot-path optimization](scoring-hotpath-optimization.md) | Spatial binning, hot-path layout and allocation elimination plan across `fd-scoring`/`fd-cuda` | FD-003, FD-004, FD-005, FD-009 |
| [CLI and artifacts](cli-and-artifacts.md) | CLI and artifact design, configuration, task accounting, output mapping and manifests | FD-008, FD-010 |
| [Optimizer experiments](optimizers.md) | Full-BFGS baseline and separate L-BFGS, line-search and ADADELTA comparisons | FD-006, FD-009 |
| [Focused search/optimizer experiments](focused-search-optimizer-experiments.md) | Proposed bounded sequential selection of L-BFGS, geometric scaling, LGA and CSA; no Cartesian-product sweep | FD-007, FD-009 |
| [Compatibility and validation](compatibility-and-validation.md) | Support matrix, fixture provenance, verification layers and numerical tolerance policy | FD-001 through FD-008 |
| [Benchmark protocol](benchmarks.md) | Comparable workloads, timing boundaries, quality metrics, seed variation and result evidence | FD-005, FD-008 through FD-011 |
| [Runtime and release](runtime-and-release.md) | Optional builds, environment matrix, bounded execution, packaging, versions and release gates | FD-004, FD-008, FD-010, FD-013 |

## Integrated runtime and experiments

| Document | Current scope |
| --- | --- |
| [Prepared prefetch](prepared-prefetch.md) | PR #7 prepared-input worker, `--prep-prefetch`, `--host-budget-mib` and `--device-budget-mib` nominal credits |
| [Multi-device runtime](multi-device-runtime.md) | `--devices` with thread-owned CUDA sessions, static and dynamic scheduling, manifest-order ledger, and live two-device validation |
| [Output worker](output-worker.md) | PR #11 `--output-worker`, bounded handoff and write acknowledgements |
| [Raw preparation bridge](raw-preparation-bridge.md) | PR #8 standalone `tools/prepare_input.py` for selected PDB and SDF/SMILES with pinned RDKit/Meeko |
| [External benchmark runner](external-benchmark-runner.md) | PR #10 `benchmarks/compare_engines.py` for prepared single-complex latency against local engines |
| [Device-resident search](device-resident-search-next.md) | Historical device-search proposal; Wave H adds host-side heterogeneous dispatch planning and a library-side resident MC candidate |
| [Geometry-aware optimizer](geometry-aware-optimizer.md) | PR #13 `fd-core::geometry_metric` CPU reference and controlled integration plan |
| [FerrumScore](ferrumscore-effdock.md) | Experimental EFF-Dock-inspired S0 physical reference and S1 interaction blocks; CPU direct `score-complex --scoring ferrum-s0` only, not in `dock`/`screen` |
| [Uni-Dock comparison](../benchmarks/unidock_comparison_report.md) | `890fb4d` head-to-head with Uni-Dock v1.2.0 plus the labeled Post-O5B..O12 addendum (CPU `dock` prepared-evaluator speedup, quoted O7/O3 results) |

## Planning and evidence

[Workstream design contracts](workstreams/README.md) index the draft specifications.

| Document | Source of truth |
| --- | --- |
| [Implementation plan](implementation-plan.md) | Milestone order and coarse implementation status |
| [Implementation backlog](implementation-backlog.md) | Canonical detailed task IDs, dependencies, status and acceptance evidence |
| [WS29-G live conformance audit, 2026-12-10](ws29g-conformance-audit-2026-12-10.md) | Live 11-molecule `prepare-ligand-native` vs pinned RDKit `2026.9.3` / Meeko `0.8.0` parity and gap audit |
| [Draft PR status, 2026-12-09](draft-pr-status-2026-12-09.md) | Merged coverage, branch applicability and owner decisions for the open drafts |
| [Project charter](../PROJECT.md) | Current integration baseline and execution roadmap |
| [Decisions](decisions.md) | Founding scope and accepted direction |
| [Open decisions](open-decisions.md) | Draft defaults, choices still to settle and when evidence is needed |
| [References](references.md) | Primary sources and pinned upstream revisions |
| [Bootstrap validation](bootstrap-validation.md) | Historical checks for the implemented bootstrap, not future milestone completion |
| [CLI handoff](cli-handoff.md) | Next-session instructions in Korean |
| [AGENTS.md](../AGENTS.md) and [contributor guide](../CONTRIBUTING.md) | Repository work conventions and change evidence |
| [Handoff index](handoffs/README.md) | Historical specifications |

Code, tests and observed results establish runtime capabilities. When they
contradict a document, investigate and fix the discrepancy; do not claim support
from the document alone. Update the applicable contract and task evidence with
the code change. Keep historical validation reports labeled with their revision
rather than editing them to imply that later checks were already run.

## Current evidence

| Area | Evidence |
| --- | --- |
| FD-003.04 scoring | Four crystal-pose Vina/Vinardo 1.2.7 comparisons, versioned Vinardo reference fixtures, and release Vinardo grid convergence from 0.375 to 0.1875 A. CUDA grid tests traced the hard 8 A cutoff residual to FP32 input rounding. [Crystal poses and convergence](compatibility-and-validation.md#92-vinardo-127-crystal-pose-comparison), [cutoff proof](compatibility-and-validation.md#93-gpu-grid-8-a-cutoff-residual-root-cause) |
| FD-008.04 and Q-007 docking | 86 total runs across FerrumDock CUDA and PyPI `vina 1.2.7` on four complexes. The current `dock` also supports `--refine-direct none\|rescore\|minimize` for optional final CPU direct scoring and optimization. [Comparison](../benchmarks/fd008_upstream_comparison.md), [Q-007](open-decisions.md#q-007-resolution) |
| FD-009 optimizer comparison | Automorphism-corrected RMSD, `opt01` histories 3/5/7 and rejection of 11 at `FD_LBFGS_MAX_HISTORY=7`. Three seeds are recorded and `opt00` remains the default. [Report](../benchmarks/fd009_optimizer_report.md), [manifest](../benchmarks/fd009_manifest.json) |
| MC / LGA / CSA CPU pilot | Shared 16 raw starts, four prepared complexes, three seeds, evaluation-count and search-time budgets; 432 completed/audited runs. BFGS remains fixed; no default or GPU promotion. [Report](../benchmarks/search_policy_cpu_report.md), [protocol](../benchmarks/search_policy_protocol.md), [artifacts](../benchmarks/results/search_policy_cpu_2026-12-03/) |
| [Benchmark Panel v1](benchmark-panel.md) | Protocol addendum for the 35-target (`24 dev` / `11 held_out`) blind stratified RCSB self-redocking panel (`benchmarks/panel_v1/`) |
| FD-010 and FD-011 CUDA screening | `screen` reports bucketing, stage timings and cache metrics. FD-010 timing covers the single-device per-ligand path. The CUDA library adds a shared-grid `cross_ligand` solver and a `multi_gpu` pool verified on one live GPU plus simulated 2/4-device tests. [Screening report](../benchmarks/fd010_screening_report.md), [CUDA tests](../crates/fd-cuda/tests/multi_gpu_and_batch.rs). The two-device CLI test passed on one 2× RTX 5070 Ti node and one 2× RTX 4070 Ti SUPER node. The static Vina resident-MC benchmark matched 32 tasks per arm in each of two repeats per node, with median one-device to two-device wall-time ratios of 1.74× and 1.72×, respectively. [2026-12-10 hardware report](../benchmarks/results/multigpu_validation_2026-12-10/RESULTS.md) |
| FD-012.01/.02, FD-014.03/.04 and raw inputs | `rescore` external AI subprocess command was retired in PR `#45` (native `--refine-direct rescore|minimize` remains). `score-pair --ad4` reports typed CPU AD4 pair energies and gradients. `prepare-input` runs an external preparation adapter and validates its output. `inspect-input` covers `pdb`, `pdbqt`, `sdf` (V2000/V3000), `mmcif` and `xyz`. XYZ remains `inspected-only` without preparation policy enforcement. [Status and component links](implementation-backlog.md#recorded-status-2026-12-02) |

Wave H–N and baseline `53b663e` library, protocol, benchmark and CLI additions
are listed in the [project module inventory](../PROJECT.md#workspace-and-implementation-evidence);
the CLI exposes multi-seed `dock` (`--seeds`/`--num-seeds`), exact-parity
homogeneous GPU batch packing in `dock` and `screen`, parallel active-type FP64
CPU grids and parallel CPU local search (`--cpu-threads`), default
`dof-scaled-v1` `--mc-steps auto`/`--local-evals auto` budgets, `dock --refine-direct`
/ `--refine-top-k`, `screen --refine-direct`/`--refine-top-k`, prepared CPU evaluators (outputs byte-identical, 3.5–15.7× CPU `dock` wall time; [addendum](../benchmarks/unidock_comparison_report.md)), manifest `pose_geometry` and multi-seed `ensemble_poses`, `score-complex --scoring ferrum-s0` ([FerrumScore](ferrumscore-effdock.md)), opt-in `--resident-mc` on `dock` and `screen`, raw
inspection, `prepare-input` and AD4 pair scoring. Wave O21 adds internal solver
and CUDA kernel selection, compatible mixed-ligand CUDA screening and bounded
workers for equal and adaptive ensemble search. Four-device scaling,
dynamic-schedule throughput, and the paired workload on other GPU types remain
open. The single-device CR-06 cooperative optimizer failure reproduced on the
same RTX 4070 Ti SUPER. Multi-complex Rust PTX quality and parity, upstream
Vina spline tables, and AD4 GPU grids/docking also remain open. D-015 adopts Apache-2.0 for
FerrumDock-owned code. FD-013 release gates remain open.
[D-015 decision](open-decisions.md#d-015--q-019-resolution) · [Third-party notices](third-party-notices.md)
[CLI and artifact integrity](cli-and-artifacts.md#5-failure-cancellation-and-output-integrity),
[Release verification](release-checklist.md#3-recorded-verification-2026-12-02)
