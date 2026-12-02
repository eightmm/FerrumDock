# WS01 [P0] — Integration stabilization, CI recovery and workstream coordination

Status: Draft implementation plan; no implementation or new test execution. Baseline: [209ee5d6](https://github.com/eightmm/FerrumDock/commit/209ee5d68b2d9070f3c08c3178e1e1556114f59d), inspected 2026-12-02. Scope: A01–A04. Dependencies: None; mandatory baseline gate for every implementation PR.

## Baseline and problem

Latest Rust reference job [46970603756](https://github.com/eightmm/FerrumDock/actions/runs/46970603756) at this SHA: formatting/lint succeeded, CPU numerical and CLI tests were cancelled, subsequent benchmark unit, release build and smoke checks skipped. Earlier [46930422190](https://github.com/eightmm/FerrumDock/actions/runs/46930422190) failed the CPU test step at cccda79d. Job metadata does not identify the failing test or prove why cancellation happened. Historical 330-pass/19-ignored results at e684a00 do not certify HEAD. Current ci.yml has 10-minute job timeout and ref-scoped cancel-in-progress.

## Implementation increments and ownership

| Task | Increment | Primary files |
| --- | --- | --- |
| A01 | Freeze baseline, capture clean CPU fmt/clippy/test/release and actual test list, including ignored reasons. Reproduce in a clean pinned 1.85.1 environment. | .github/workflows/ci.yml, test harness |
| A02 | Read prior logs if available and reproduce exact failure; bisect only as necessary. Fix root cause in the owning module, not thresholds/test deletion. Add minimal regression before repair. | affected test/module, coordinate with owner |
| A03 | Separate deterministic fast CPU lane, full CPU integration, release smoke, optional authorized real-GPU lane, and preparation/benchmark policy. Measure runtime before setting timeout. Ensure selected Rust PTX build provenance and ignored GPU tests are distinct from successful CPU tests. | .github/workflows/*, tools/build-kernels |
| A04 | Reconcile PROJECT, AGENTS, README, CLI help, release checklist and backlog after verified changes. Mark reference/library/CLI/real GPU separately; historical reports stay immutable. | root docs, docs/README.md, docs/implementation-backlog.md, docs/release-checklist.md |

Run cargo fmt --all -- --check; cargo clippy --workspace --all-targets --locked --offline -- -D warnings; cargo test --workspace --locked --offline; cargo test -p fd-cuda --example fd009_optimizer_bench --locked --offline; cargo build --release --locked --offline -p fd-cli. Run Python policy tests using existing workflows. Record exact SHA, versions, stdout/stderr and exit status; record unavailable hardware honestly. Keep dependencies pinned; no network requirement for prepared-only CPU core. Use test-specific timeouts and report why a failure is a failure, not cancelled/success. Preserve existing explicit unsupported backend behavior and subprocess containment tests.

## Coordination and implementation ordering

All twelve *design* PRs branch independently from this pinned main and add one distinct document under docs/workstreams; none stacks a code change or assumes a sibling is merged. Workstream identifiers are local planning aliases for existing FD/CR milestones, not canonical FD task numbers. Implement small reviewed increments, not one mega-merge. Recheck main, open PRs and changed files before starting each increment. The following file ownership refers to future code, not files modified by these Drafts.

| WS | Implementation owner / dependency |
| --- | --- |
| 01 stability | CI, cross-project evidence/docs; first baseline gate; shared docs updated by this lane after others supply evidence |
| 02 CUDA Rust parity | CR-08 tracing/math and existing device ABI; fixes first before device modifications; no default removal |
| 03 common runtime | Extract request/result/evaluator and capability boundary; sole initial owner of dock.rs, screen.rs, research_api.rs shared integration |
| 04 search | fd-optim policies/ledger/RMSD; consumes 03, coordinate stereo metadata with 11; CLI changes after 03 |
| 05 resident/heterogeneous | resident state + packed device execution; depends on 02 verified math, 03/04 contracts; staged before 06 |
| 06 high-throughput runtime | driver events/copies/leases, scheduler, measured concurrency; establish driver boundary with 05, integrate after 05 stable |
| 07 traditional scoring | upstream FD-003.04/FD-014.03 scorer semantics and AD4 CPU/device contract; 03 integration; coordinate device kernel changes with 02/05/08/09 |
| 08 scoring acceleration | exact compute optimizations using existing scorer contracts; 02 baseline and 07 per-profile oracle; no altered physics |
| 09 FerrumScore | independent custom CPU chemistry/features and terms; coordinate 11 feature export and 03 evaluator; GPU port after 02/05 and CPU validation |
| 10 optimizer | FD-009 molecular scaling and conditional line search; 03/04 accounting, 02 math; energy-only implementation owner 08 |
| 11 chemistry/research | chemistry and adapter, intake/cache/task journal, decoy/HPC API consumers; common runtime 03 and ledger 04; integrate after 06 where needed |
| 12 validation/release | benchmark protocol, artifact collection, packaging; can design tests now; final gate depends on advertised capabilities only |

Parallel-safe increments: CPU chemistry/feature fixtures (11), custom CPU terms (09), traditional CPU oracle (07), parity diagnostics (02), and benchmark harness (12) can proceed independently after baseline triage. Shared device/lib.rs, driver.rs, local_opt.rs, grid.rs, scoring dispatch, manifest schema and CLI entry points require serial ownership or agreed API changes, rebasing each consumer on the accepted upstream increment. Do not copy entire implementation branches or repeat closed #16–19. Those designs are already in main via 379a8005, with subsequent partial code in e18ac8ea/05580198 and fixes. 03 owns the common runtime interface, 04 owns work accounting, 11 owns chemistry metadata and task journal, 06 owns resource/event admission, 02 owns parity diagnostics, 07/09 own score semantics, 08 owns computation-only tuning, 12 owns release evidence. No claim that all these features are required for an initial narrower release.

## Draft PR directory (all independent)

- [#20 — [P0] WS01 — Integration stabilization, CI recovery and workstream coordination](https://github.com/eightmm/FerrumDock/pull/20)
- [#21 — [P0] WS02 — Close CR-08 CUDA Rust numerical and trajectory parity gates](https://github.com/eightmm/FerrumDock/pull/21)
- [#22 — [P0] WS03 — Unify typed docking runtime across CLI, screening and research API](https://github.com/eightmm/FerrumDock/pull/22)
- [#23 — [P0] WS04 — Integrate MC, CSA and LGA with correct search accounting and symmetry](https://github.com/eightmm/FerrumDock/pull/23)
- [#24 — [P0] WS05 — Complete resident MC archive and true mixed-ligand GPU execution](https://github.com/eightmm/FerrumDock/pull/24)
- [#25 — [P1] WS06 — Connect measured GPU resources, asynchronous transfers and multi-device scheduling](https://github.com/eightmm/FerrumDock/pull/25)
- [#26 — [P1] WS07 — Complete traditional Vina/Vinardo and AD4 molecular scoring parity](https://github.com/eightmm/FerrumDock/pull/26)
- [#27 — [P1] WS08 — Accelerate scoring hot paths without changing the classical objective](https://github.com/eightmm/FerrumDock/pull/27)
- [#28 — [P1] WS09 — Develop FerrumScore using EFF-Dock physical and PLIP-inspired interactions](https://github.com/eightmm/FerrumDock/pull/28)
- [#29 — [P1] WS10 — Refine L-BFGS, molecular geometry scaling and line search with bounded experiments](https://github.com/eightmm/FerrumDock/pull/29)
- [#30 — [P2] WS11 — Connect chemistry preparation, streaming, recovery and research workflows](https://github.com/eightmm/FerrumDock/pull/30)
- [#31 — [P2] WS12 — Build representative scientific benchmark and reproducible supported release](https://github.com/eightmm/FerrumDock/pull/31)

The linked PRs are implementation-plan documents, not evidence that the features are implemented. Their eventual code PRs must follow the ownership and dependency order above.

## Acceptance

- Full CPU CI is green on the actual reviewed commit, not a prior SHA. Record a cancelled run as cancelled and reproduce any prior failure that still applies. No false pass via ignore, skipped suite or loosened tolerance.
- Release executable smoke checks and policy tests complete; ignored and live-device tests enumerated explicitly. GPU lane records device/driver, Rust/C++ artifact hashes and commands, or a blocker.
- Reconcile capability declarations with code and exact evidence: current C++/host MC/opt00 default; resident MC opt-in; CSA/LGA, AD4 maps and F0/F1 library only; native AI deferred.
- Each follow-up has file ownership, baseline and regression plan; no simultaneous edits to shared schema/kernels without coordinated ordering. Review before merging. No license selection or default change is implied by this plan.

## Review rule

Use existing FD/CR identifiers, recheck current main and active PRs before coding; no merge or default change is authorized by this design. Tests above are planned, not executed. This document-only PR changes only its own file. See WS01 coordination plan for shared file ownership (independently proposed in this series).

## Follow-up audit — Wave O and seven additional workstreams

Inspected main [25590a9f](https://github.com/eightmm/FerrumDock/commit/25590a9faa5858d3f561ef82378cc9f2d2670e45) after the initial twelve designs. It already contains multi-seed CLI and exact-parity homogeneous GPU batch packing (25704d3b) and subsequent hardening of finite launch quotas, per-task failure evaluation counts, unified solo/group budgets, and failure timings. Do not reimplement these as proposed features. Latest [CI run](https://github.com/eightmm/FerrumDock/actions/runs/46985456919) was in progress at inspection; no test result claimed.

Additional Draft PRs, independently based on 25590a9f:

- [#32 WS13](https://github.com/eightmm/FerrumDock/pull/32): immutable shared multi-seed preparation, bounded ensemble work and comparable pooled ranking.
- [#33 WS14](https://github.com/eightmm/FerrumDock/pull/33): rigid-fragment tree kinematics and postorder torque projection.
- [#34 WS15](https://github.com/eightmm/FerrumDock/pull/34): exact vs bounded archive policy and accelerated symmetry RMSD.
- [#35 WS16](https://github.com/eightmm/FerrumDock/pull/35): validated CPU evaluator, reusable workspace and bounded parallelism.
- [#36 WS17](https://github.com/eightmm/FerrumDock/pull/36): structured finalization, post-refinement clustering, eligibility and score provenance.
- [#37 WS18](https://github.com/eightmm/FerrumDock/pull/37): explicit optional pocket/anchor/restraint input.
- [#38 WS19](https://github.com/eightmm/FerrumDock/pull/38): conditional initialization and staged scientific search effort.

Implementation order: #22/#23 common evaluator and ledger first; #32 shared prepared identity and #36 finalization follow the common boundary; #34 archive implements the selection policy consumed by them. #33 owns geometry-specific optimization, #35 owns CPU workspace/parallel execution and #27 owns equivalent scoring arithmetic. Device kernels are integrated after #21 parity and in coordination with #24/#25 resource and launch layouts. #37/#38 are opt-in research, not initial release gates. #31 owns comparative measurement; do not combine optional algorithms into a Cartesian-product sweep. Recheck all branches at execution time and serialize overlapping code edits. These designs require neither automatic merge nor default cutover.
