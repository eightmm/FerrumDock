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


## Owner priority update — 2026-12-03: execution and search first

Current main inspected at [890fb4d6](https://github.com/eightmm/FerrumDock/commit/890fb4d6b53b26a6cf947a0d4053de5cd7c6d601),
not the original WS01 base. This is the controlling priority for the next
implementation increments; the other workstream documents describe details,
not separate competing execution roadmaps.

**Do not start dataset acquisition, large-scale decoy generation, feature
matrix export, parameter fitting, hard-negative mining or affinity training
(CAL-01..08 in #40) now.** Keep #40 for later explicit owner activation.
Use already available prepared fixtures and synthetic inputs for correctness,
profiling, small controlled search/quality comparisons and EFF component
oracle tests. This is not a restriction on ordinary chemistry preparation
needed for a supported classical workload. No new neural inference or ML
dependencies. Keep fixed, versioned EFF-Dock-derived Physical parameters for
the FerrumScore lane (#28/#39); changes to runtime computation should not
silently change its functional form or the reference scoring profiles.

### New baseline: reuse, do not rebuild

- Main 53b663e0 added CPU grid slabs, ligand-type-masked grids, CPU search
  parallelism and resolved DOF-scaled budgets. Regress exact work and score
  semantics before additional CPU tuning.
- Main 890fb4d6 adds opt-in resident-MC concurrency for distinct-ligand
  homogeneous groups via multiple CUDA streams, pinned host buffers and
  asynchronous H2D/D2H calls. This is NOT yet a single ragged kernel launch
  over distinct ligand topologies. Do not create another stream executor.
  The latest [CI](https://github.com/eightmm/FerrumDock/actions/runs/47064468793)
  was in progress when inspected; live multi-stream throughput, correctness
  and memory safety are not established by that commit message.
- Previous full CPU CI at 30aed15b failed; the known 3ptb prefilter assertion
  at dock_real_pdb.rs:1314 also fails in #39. Diagnose the fixed-seed
  trajectory/fixture assumption before changing tests. #39 contains a
  proposed CPU direct S0 and partial S1 reference, not a supported
  CUDA/docking profile. Preserve its experimental isolation.
- CR-08 still gates Rust as the default GPU implementation. No new C++
  optimization fork and no cuTile project: cuda-oxide remains the Rust-first
  direction, with validated C++/PTX retained for differential comparison
  and explicit fallback selection until promotion.

### Execution sequence and concrete exit gates

| Priority | Existing owners | Next implementation increment and evidence |
| --- | --- | --- |
| P0-0 correctness/safety | #20, #21, #25, #36 | Recover full CPU CI. Review new async DMA ownership and all failure paths, run real-GPU solo vs concurrent equivalence and memory/race checks; do not optimize over unresolved correctness. Instrument CR-08 first-divergence tracing with exact starts, chart, grid, value/gradient, trial acceptance and curvature reset. |
| P0-1 common hot path | #22, #23, #32 | Extract incremental prepared task, evaluator and result/ledger boundaries, share immutable preparation/grid across seeds, use reusable typed workspace and stable logical IDs. No second runtime or broad framework; preserve current CLI and exact seed/effort semantics. |
| P0-2 GPU kernel compute | #21, #27, #33, #29 | Profile existing Rust thread/warp kernels on small, medium and high-DOF fixtures; measure grid build, pair and coordinate/projected gradient, line-search trials, optimizer updates. Reuse cell bins and precomputed pair coefficients; exact sparse cutoffs, coalesced layouts, fragment-tree forward kinematics and postorder torque accumulation, energy-only trial fast path only when it evaluates the identical scalar. Select warp/thread/block mapping from measurements; block is conditional, not an assumed existing variant. |
| P0-3 GPU resident/throughput | #24, #25, #34 | Validate the new multi-stream path as a baseline; add actual same-grid heterogeneous device ABI/launch using existing checked spans, per-chain scratch and caps. Extend to resident MC with independent RNG, bounded chunks, candidate archives and safe leases. Compare sequential, homogeneous, multi-stream and mixed-layout paths; retain whichever wins for each workload. Multi-grid mixing only after same-grid correctness and demonstrated need. |
| P0-4 search and local solver | #23, #29, #32, #34, #36, #38 | First make MC + BFGS/L-BFGS work/termination comparable. Test L-BFGS histories, geometry-aware scaling, safeguarded Armijo/energy-only trials, exact gradient projection; preserve distinct current/best and candidates rejected by MC when required by archive policy. Test deterministic initial sampling, DOF-aware and staged budgets under fixed total work/time. Finalize with validity, direct refine and symmetry-aware rerank/cluster. Use host MC/CSA/LGA library comparisons only after baseline; port a winning strategy to GPU conditionally. |
| P1 fixed-parameter custom SF | #28, #39, #22, #27 | Complete chosen EFF-inspired terms and validated chemistry features/gradient projection in CPU FP64; integrate direct scorer and local solve using common executor, then device implementation. No fitted parameters. Add radial/channel grids only for exactly factorizable terms; direct sparse directional/group/saturated terms and their actual derivatives. Keep Vina/Vinardo/AD4 independent. |
| P1 scaling/runtime | #25, #30, #35 | Reuse pinned pools, event-owned buffers and workspace, measure free VRAM and hard credit limits, actual overlap, dynamic GPU affinity scheduling and task recovery. Bound CPU threads across workers and use existing exact CPU oracle; no duplicate scheduler. Verify physical 1/2/4 GPU scaling only on assigned hardware. |
| Continuous evidence | #31 | Tiny reproducible workload and profile captures alongside every hot-path change; independent quality/time checks on fixed existing fixtures. No bulk dataset preparation or weight fitting. |

P0-0/P0-1 unblock the shared integration surfaces. CPU-only reference,
instrumentation, and isolated math work may proceed concurrently without
touching the same device/kernel files. P0-2/3/4 are iterative: choose measured
bottlenecks and scientific quality limits, not a blanket order that stalls
all useful work. #28/#39 reference work can proceed independently with fixed
parameters; prioritize only features necessary to evaluate the chosen score
correctly, not the later CAL pipeline.

### Specific safety gate for the new driver path

In 890fb4d6 driver.rs, copy_from_pinned_async/copy_to_pinned_async return
Result<(), CudaError> while pinned memory exposes as_slice/as_mut_slice and
Drop. Context and length checks do not by themselves enforce the lifetime or
exclusivity of the underlying host/device allocation until DMA completion.
mc.rs has in-flight/poisoned state and PendingMcChunk/GpuMcWorkspace Drop
synchronization; audit all enqueue, partial-failure, collect, abort, event
error and drop paths and the safe API exposure before widening concurrency.
The source observation is an API invariant concern, not a reproduced race.

Use a narrow owner-controlled async boundary or an owning in-flight transfer
with inaccessible buffers until confirmed completion, including the device
buffer and grid leases. Do not rely on a safe borrowed guard whose destructor
alone is required for soundness (it can be forgotten). No host read/write or
buffer reuse/free while DMA is outstanding; synchronization failure must
quarantine/retain resources or safely terminate the context rather than
treat them as completed. Ensure attempted work and failed timings are
settled once. Add regressions for early errors and cancellation after enqueue,
context mismatch, duplicate/stale completion, premature reuse and grid
eviction. Profile only after these invariants hold.

### Measurement protocol: performance is quality-constrained

Use one fixed revision and exact input/parameter/artifact identity per arm.
Existing 3ptb/1stp/1hsg/10gs and synthetic mixed-topology cases are initial
smoke/profile fixtures, not a population-wide quality claim. Include same-grid
distinct ligands, paired receptors, high torsion counts and multi-seed
homogeneous workloads as supported; record unsupported cases. Compare
explicit fixed effort first, then fixed wall-time or matched quality with
separate run budgets. Maintain exact evaluation/proposal/attempt accounting,
RNG scope, pose validity, top-1/top-k and candidate diversity; do not call a
smaller scientific workload a kernel acceleration.

Record release build and PTX hashes, GPU/driver/compiler, precision/math
mode, seeds, stage wall time, launches, transfer bytes, registers/spills,
achieved occupancy, memory peak/bandwidth and divergence where measurable,
p50/p95 task latency, throughput, and all failures. Distinguish overlapping
stage sums from actual wall time. Warm/cold cache and initialization separately;
use small paired repeats with warm-up. Require no scientific regression
within predeclared tolerances and measured benefit before promoting any
fast path/default. No numerical speedup target is an achieved result.

#40 activation remains blocked until a stable fixed-parameter reference,
validated native execution/search and representative quality/time evidence
exist and the owner explicitly reprioritizes data. No CAL implementation,
data download or fitting is part of this update. Main source is unchanged
by this documentation increment.

## Ordered implementation queue (2026-12-03)

The following is the owner-directed execution order for fixed-parameter classical docking. Numbers are precedence groups, not a demand to finish every optional experiment before the next group. Independent read-only reference/measurement work can run in parallel; serialize edits to the same device kernel, driver or runtime module. Refresh main before each code PR and rebase accepted predecessors. This section supersedes earlier priority labels when they conflict.

| Order | PR(s) | Acceptance / dependency |
| --- | --- | --- |
| 00 | [#41](https://github.com/eightmm/FerrumDock/pull/41), #20 | Recover actual pinned CPU CI and verify old/new sampled trajectories separately. #41 is an actual regression-test change; not a numerical equivalence claim. |
| 01 | [#42](https://github.com/eightmm/FerrumDock/pull/42), #25 safety | #42 retains grid allocations and drains on enqueue error. Complete pinned-transfer/DMA lifetime proof, failed-sync quarantine and scheduler credit audit before wider async dispatch. |
| 02 | #21 | CR-08 matched-start CPU/C++/Rust score, gradients, local step/acceptance, trajectory parity; no default migration before evidence. |
| 03 | #22 | One typed prepared task, evaluator/workspace/result, capability and accounting boundary. Reuse actual screen/dock implementations. |
| 04 | #27, #33, #35 | Exact scoring hot path, geometry/torque projection and CPU workspace/threading. Use validated profile oracle from #26; coordinate shared kernels. |
| 05 | #29 | Matched-work BFGS/L-BFGS, geometry scaling and line search; use ledger contract from #23. |
| 06 | #23, #32, #34, #36, #38 | Shared MC first, bounded CSA/LGA experiments, ensemble preparation, archive/cluster, finalization, initialization and staged effort. Distinct seeds, exact work and quality. |
| 07 | #24 | Existing homogeneous and multi-stream distinct-ligand resident MC first; true ragged mixed-layout single launch only after #21/#22/#23/#25 safety and archive contract. |
| 08 | #25 scaling | Measured memory admission, reusable workspace/pinned staging, bounded transfer overlap, cache affinity and authorized multi-device scaling. |
| 09 | #26, #28, #39 | Independent traditional profile correctness and fixed EFF-derived FerrumScore integration/port, not parameter fitting. CPU reference and feature contract may proceed earlier. |
| 10 | #30 | Ordinary native preparation, bounded streaming and cache/recovery/research API integration; reuse existing modules, no bulk training data work. |
| 11 / continuous | #31 | Collect exact-version evidence throughout; paired fixed effort then quality/time, validity, all failures, supported release gates. Existing small prepared/synthetic fixtures only. |
| Conditional | #37 | Explicit pocket/restraint extension after common runtime and score/pose contracts; not a critical-path optimization requirement. |
| Deferred | #40, FD-012 neural inference | No dataset download/acquisition, bulk decoys, training feature export, fitting, mining, affinity training, neural inference or model dependencies until explicitly reactivated by owner. |

All existing workstream PRs are implementation plans unless their actual diff contains code (notably #39, #41 and #42). Do not count a plan merge, a green CPU compile or an ignored GPU test as measured capability. Do not auto-merge or promote defaults. At audit time main 890fb4d6 still had a failing 3PTB refinement shortlist assertion. New #41/#42 checks were queued/in progress; live GPU validation was not performed by this audit. #42 is intentionally partial: it does not close all pinned-memory and failed-synchronization soundness questions. Preserve C++ reference and fixed scoring parameters; no scientific approximation without a separate documented experiment.

<!-- ferrumdock-na-solvation-contract-v1 -->
## Owner-requested readiness: RNA/DNA receptors and solvation — 2026-12-03

Prepare the existing PR contracts now for a rigid protein/RNA/DNA/mixed
receptor and a flexible small molecule, including explicit solvation.
**This is design readiness; the execution/search/kernel priority above is
unchanged.** No new competing workstream, second atom representation,
implementation/default change or activation of #40 is implied.

Main was rechecked at
[e0e35952](https://github.com/eightmm/FerrumDock/commit/e0e359527fc83a95e00cde09428135e596ae837d),
which already includes PreparedDirectEvaluator hardening. The 890fb4d6
failure/CI statements above are historical observations, not a claim about
this newer SHA's CI status. Refresh current main and PR heads before each
code increment rather than reproducing work already merged.

| Existing PR | Contract added and implementation boundary |
| --- | --- |
| [#28 WS09](https://github.com/eightmm/FerrumDock/pull/28) | Canonical solvent-aware profile: consistent direct electrostatics, bound-minus-unbound polar/nonpolar solvation, fixed-reference aqueous ligand strain, correction/double-counting rules, fixed water/ion states, full derivatives and CPU-before-device gates. |
| [#30 WS11](https://github.com/eightmm/FerrumDock/pull/30) | Same graph with explicit polymer links/termini, base/phosphate/H/charge features, compatible solvent parameter coverage, source maps and versioned schema/cache identity. Current raw protein helper is not NA preparation. |
| [#22 WS03](https://github.com/eightmm/FerrumDock/pull/22) | Composition/profile/environment/reference capability and component ledger, isolated receptor constants versus pose-dependent solvent scratch, preflight and per-operation/backend support. |
| [#31 WS12](https://github.com/eightmm/FerrumDock/pull/31) | Small chemistry/Born/thermodynamic/gradient/reference fixtures; independent numerical parity separate from biological/model evidence. |
| [#39 reference implementation](https://github.com/eightmm/FerrumDock/pull/39) | Preserve the current S0/partial S1 increment. Its screened formal-charge term is not solvation; a later solvent implementation needs its own version and the #28/#30 gates. |

Use existing/synthetic fixtures and fixed documented parameters when these
increments become eligible. First agree preparation/parameter and reference
contracts; then a narrow CPU solvent oracle, explicit score-only integration,
validated minimization/search and finally exact or separately declared
accelerated/device paths. This sequence fits the existing #28/#39 reference
lane and shared #22/#30/#31 ownership; it does not require completing the
extension before current kernel/search improvements or a narrower release.

Retained waters/site ions have fixed membership in the first prospective
profile. Variable water occupancy, Mg dehydration/inner-sphere coordination
without a validated model, ion exchange, protonation populations and flexible
nucleic-acid motion remain explicitly unsupported/deferred. No full binding
free-energy or universal RNA/DNA docking claim arises from atomic notation.

This update changes only workstream plan documents and PR descriptions.
No source code, tests, benchmark runs, data acquisition, parameter fitting,
main-branch update, merge or release promotion is performed.


## Owner scope update — 2026-12-04: native empirical CUDA completion

Baseline [6d4ee052](https://github.com/eightmm/FerrumDock/commit/6d4ee0527a40e3cee54745dfa48d3e7897ee0dfd).
Current main CPU CI passed; O18 reports 660 release tests and single-Blackwell
live lanes. These are revision-scoped results, not full scientific or multi-GPU
validation. CUDA C++ has been removed by owner decision; the only supported
device source is Rust/cuda-oxide. Do not revive the old dual-backend migration
path. Independent CPU FP64 remains a scientific reference and usable backend.

The owner excludes external AI rescoring. #45 is an actual removal PR
(CLI command, subprocess scoring module, adapter-only tests, active support
docs). Keep classical direct rescore/minimize, optional chemistry preparation,
native empirical outputs, and provenance. Do not restore FD-012 or add
neural inference. #40 and bulk data/fitting remain explicitly deferred.

| Order | Execution owner / PR | Exit condition |
| --- | --- | --- |
| 0 | #45 + #20 | Retire external score subprocess, CI green; reconcile old already-landed diffs and stale docs with current main. |
| 1 | #46 WS21 + #22, #23, #25, #36 | Shared typed capability and actual work ledger; native CUDA fixed-pose direct/grid evaluation, independent minimize, GPU finalization and typed API, no hidden CPU scoring. |
| 2A | #48 WS23 + #28/#39/#30 | Fixed-parameter FerrumScore S0 pose/gradient reference then CUDA; complete directional S1/S2, compatible feature/chemistry preparation, torsion and supported water/ion states. |
| 2B | #47 WS22 + #26 | AD4 CPU map/objective contract, typed AD4 GPU direct/map value+gradient, score/minimize/dock/screen; native grid generation after map-reference parity. |
| 3 | #49 WS24 + #23/#24/#25/#29/#34/#38 | Exact interrupted-work ledger, explicit starts, native resident CSA first then LGA and MC coverage, actual ragged screening and bounded resource/lease validation. |
| 4 | #46/#48/#49 + #30/#44 | Native direct final refinement, reusable API, ensemble search/batching and common-reference ranking; solvent-aware fixed-parameter CPU/GPU profile and rigid protein/RNA/DNA/mixed receptor capability. |
| Continuous | #21/#27/#31/#33/#35/#36 | Independent FP64 and Rust PTX term/gradient/trajectory tests; profile-specific capability gates, real single/multi-GPU evidence, representative quality/time and validity, default selection. |

Reference/chemistry and isolated device math may proceed concurrently;
serialize shared ABI, evaluator, runtime and CLI edits. Use the already
implemented MC/LGA/CSA CLI, ragged BFGS library, O18 ensemble, prepared CPU
evaluators, S0/S1 reference and #43 evidence. Do not count open draft PRs
as unimplemented if equivalent code landed by other commits. GPU computing
means score/gradient/local minimization and the admitted search path use
CUDA with explicit backend identity; it does not require file I/O,
chemistry perception or all host scheduling on GPU. Do not declare every
scorer × optimizer × strategy Cartesian combination supported. Establish
a small opt00-first validated matrix, then conditional challengers. Keep
MC default until paired evidence supports a change; CSA is the leading
native-residency experiment, not an already selected default.


<!-- ferrumdock-ws25-27-completion-v1 -->
## Completion gates and remaining work — 2026-12-04

This supplements the native completion queue immediately above. Baseline
6d4ee052, reviewed existing open #20–49 and created three independent
implementation-contract Draft PRs. Use existing owners for already planned
compute work rather than create duplicates.

| Gate | Owner | Exit condition |
| --- | --- | --- |
| Continuous P0 | [#51 WS26](https://github.com/eightmm/FerrumDock/pull/51) | Compose independent oracle and actual backend evidence into executable cross-operation conformance rows; fixed score/minimize/dock/finalize/screen/ensemble/API semantics and explicit required GPU tests. Begin with Vina CPU/CUDA; add each scorer/search capability as it lands. |
| After #22/#46 resolver and #29/#49/#31 evidence | [#50 WS25](https://github.com/eightmm/FerrumDock/pull/50) | Versioned, inspectable execution presets, resolved request provenance, explicit overrides and evidence-gated small Pareto set; no combinatorial expansion, no hidden scientific changes or default promotion. Legacy recipe first. |
| After #25/#30/#49 implementation | [#52 WS27](https://github.com/eightmm/FerrumDock/pull/52) | Reproducible operator runbook, assigned single-node 1/2/4-GPU strong/weak scaling and sustained bounded screening, safe interruption/recovery and complete artifact validation. Actual hardware required for advertised capabilities; no automatic job submission. |

Reconcile older open PRs before any merge: main includes S0/partial S1
(#39-related), deterministic shortlist regression work (#41-related),
the 432-run controlled CPU evidence (#43-related), and E20-01–03 double
ensemble (#44-related). Recheck their exact diffs, ancestry, and acceptance
tests; retain outstanding increments, especially #42 grid/DMA ownership.
At this audit #39/#42/#44 were reported nonmergeable; never blindly resolve
conflicts or close a PR solely because a related commit landed. #45 remains
an unmerged code change. #46–49 and #50–52 are implementation specifications,
not completed CUDA features.

The CPU comparison favors LGA top-1 in the small pilot, while CSA is the
initial native-residency feasibility lane in #49; this does not establish
a default or contradict evaluating LGA as a scientific challenger. Fix
actual work accounting first, then benchmark comparable resident policies.
Keep #37 conditional and #40 deferred. Do not change license (D-015) or
publish a release without owner decision. No hidden CPU fallback, external
AI scoring, C++ device backend, data fitting or unauthorized resource use.
