# WS03 [P0] — Unify typed docking runtime across CLI, screening and research API

Status: Draft implementation plan; no implementation or new test execution. Baseline: [209ee5d6](https://github.com/eightmm/FerrumDock/commit/209ee5d68b2d9070f3c08c3178e1e1556114f59d), inspected 2026-12-02. Scope: C01–C06. Dependencies: 01 baseline; interface shared with 04/05/07/09/10/11; no requirement to finish those lanes first.

## Current code and problem

dock.rs already builds PreparedDockTask, grid and CPU/CUDA evaluators, executes host or resident MC and writes results; screen.rs reuses its prepared task path. research_api.rs exports typed DockRequest/DockResult for CPU grid search, duplicates a small private evaluator, and explicitly refuses CUDA even on an available device. SearchStrategy, scorer registry and resource components already exist. Do not replace these with an invented parallel engine or promise new capabilities merely by defining traits.

## Increments

| Task | Work | Ownership |
| --- | --- | --- |
| C01 | Reconcile existing DockConfig/DockRequest into validated engine request and effective configuration; preserve defaults, caller-specific output controls, seed and resolved profile/backend identity. Use small extraction under existing modules initially, not a new crate unless dependencies justify. | fd-cli/src/{dock,research_api,lib}.rs |
| C02 | Extract prepared task and evaluator assembly: validated molecule graph/map, torsion chart, scorer-specific data, grid identity and lifetime, device-local workspace. Reuse prepared graph and fd-scoring objective. | dock.rs / small shared module |
| C03 | Define a host launch boundary that accepts existing StrategyConfig (MC/CSA/LGA) and returns common candidate/accounting/stop data. MC remains bitwise same where deterministic; WS04 owns new policies and work ledger. | fd-optim/search_strategy.rs contract with 04 |
| C04 | Wire CPU and CUDA C++/Rust execution using existing owner-thread CudaSession, host/local solver and resident workspace. CPU path first; then extract CUDA, no implicit device sharing or fallback. Backend support is a capability, not a new GPU module. | fd-cli shared runtime, fd-cuda APIs |
| C05 | Capability matrix checked before allocation/launch: profile/strategy/optimizer/metric/backend/kernel/math/precision/derivative support and inputs. Known but unimplemented returns structured Unsupported, unavailable device separate. No silent downgrade. | shared config validation, plan/status/help |
| C06 | Common typed result carries stable task/attempt/pose ID, coordinate frame/map, component/score metadata, actual work, termination, optional diagnostics, artifact/PTX provenance. CLI writer and screen manifest are consumers; in-memory API does not write or exit. | shared runtime/result, writer.rs, manifest.rs |

Suggested internal concepts (names illustrative, reuse existing types): ValidatedDockRequest, PreparedTask, EngineCapabilities, ExecutionContext/worker owner, SearchResult and FinalPoseResult. Distinguish external request paths from verified in-memory graph. Preparation consumes explicit policy and returns immutable data. The common path should accept one validated task and a worker-owned execution context, not require argv, global environment, or file outputs. Retain separate pure score/minimize contracts for WS11; do not make a public stable ABI now.

## Migration order and file coordination

1. Characterize existing CPU CLI, screen and research_api outputs with same prepared input, seed and config. Extract shared CPU evaluator and final scoring; keep public API source-compatible as practical and preserve the CLI output/exit contract.
2. Extract common request/validation and resolved config; test invalid flag/profile/device combinations. Inject grid/cache/session from existing caller; never allocate extra grid/workspace just to satisfy an abstraction.
3. Move CUDA assembly and run dispatch to shared worker context; API CUDA becomes available only when equivalent actual path and live tests pass. No Send/Sync bypass or shared mutable context across threads.
4. Provide strategy selection and capability hooks to 04; accept AD4/custom molecular scorer integrations from 07/09 only after their numerical gates. 05/06 use same task and result, 10 local optimizer contract, 11 adds raw intake and research consumers.
5. Version any incompatible result/manifest changes, preserve old read path where safe. Add effective backend/strategy/score identity; existing public rescore digest and output publication semantics must not regress.

This is the first owner of shared dock.rs/screen.rs/research_api.rs refactor. Other workstreams may implement independent library functions/tests now but integrate at this boundary after rebase. No duplicate scheduler, chemistry, plugin loader, service or network endpoint.

## Acceptance

- Current default Vina/Vinardo CPU and CUDA host MC output equivalent to baseline within declared existing tolerances, fixed inputs/seed, complete work counts and same statuses; Rust/resident modes retain explicit provenance. Test same single-task screen vs dock and API vs CLI on matching resolved config; no accidental change in refinement or reporting convention.
- No unsupported combination launches GPU work or silently falls back; malformed inputs retain existing usage vs execution errors. No device discovery on rejected CPU-only requests.
- In-memory execution returns errors/results without filesystem side effects (prepared input paths may read), arbitrary process exits or output; CLI artifacts still use existing digest/no-clobber checks.
- Cancellation and owner-thread isolation validated at safe boundaries; independent concurrency tests; no duplicate grid/solver algorithms. Actual CUDA research API device test before support claim.
- Test research_api, dock_real_pdb, screen_cli, cli and existing rescore/preparation security regressions. Document actual capabilities and open gates, not aspirational CLI flags.

## Review rule

Use existing FD/CR identifiers, recheck current main and active PRs before coding; no merge or default change is authorized by this design. Tests above are planned, not executed. This document-only PR changes only its own file. See WS01 coordination plan for shared file ownership (independently proposed in this series).

## Wave O follow-up: concrete common boundary requirements

At main 25590a9f, PreparedDock has homogeneous search CPU/CUDA functions and a HomogeneousBatchKey; multi-seed and screen use these paths. Extract/reuse them rather than create a second batch executor. #32 handles shared immutable input identity, per-seed requests and comparable ensemble selection. The GPU evaluator implements optimize_batch but evaluate_pose explicitly returns InvalidInput; LGA's unrelaxed offspring use evaluate_batch, whose default calls evaluate_pose. Add a validated batched evaluation capability before advertising GPU LGA (#23). Distinguish evaluation-only from minimization and never run an implicit optimizer as a substitute. Dock accepts explicit CUDA kernel selection; screen currently has resident-mc switch and does not expose the same --cuda-kernels choice. Centralize resolved capability/CLI handling rather than duplicate flags. Preserve current defaults and distinguish an unsupported request from an unavailable device. Audit requested vs effective optimizer options (history cap, FP32 step/tolerance/rotation clamps in GpuGridEvaluator); explicitly validate or record a documented numeric conversion and effective configuration, not silent semantic changes. Add plan/status and integration tests for incompatible profile/backend/strategy/metric/kernel/feature combinations, including grouped calls. #36 owns common finalization, #35 CPU fast path; all consume shared request/result identity and evaluator.
