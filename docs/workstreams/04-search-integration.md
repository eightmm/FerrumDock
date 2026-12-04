# WS04 [P0] — Integrate MC, CSA and LGA with correct search accounting and symmetry

Status: Draft implementation plan; no implementation or new test execution. Baseline: [209ee5d6](https://github.com/eightmm/FerrumDock/commit/209ee5d68b2d9070f3c08c3178e1e1556114f59d), inspected 2026-12-02. Scope: D01–D08. Dependencies: 01 baseline; 03 common runtime interface; 11 supplies verified stereo/atom maps; 10 local optimizer; 12 benchmark protocol.

## Current state

fd-optim/src/{mc_search,csa,lga,search_strategy,rmsd}.rs already implement MC, conformational bank search, LGA-inspired population search and strategy selection. Latest LGA fixes 734229b8/209ee5d6 enforce quota reservation, parent-slot retention, archive pruning and lowest-objective best pose. The CLI dock.rs still directly calls run_mc_search on CPU and CUDA host control; neither CSA nor LGA is exposed. SearchConfig defaults to DirectAtomOrder and dock.rs does not install stereo-aware automorphisms. Existing SearchAccounting fields named proposals_accepted_mc/rejected_mc are overloaded by CSA/LGA; CSA charges one evaluation on failed local solve when the actual spent work may not be known. LGA pessimistically charges the reserved cap on local error; this protects quota, but is not measured actual work. Do not lose these distinctions. Existing library tests csa_and_strategy.rs, lga_strategy.rs and stereo_rmsd.rs are starting points, not E2E proof.

## Implementation increments

| Task | Increment |
| --- | --- |
| D01–D03 | Resolve strategy from existing StrategyConfig and versioned options at WS03 launch boundary, with MC default unchanged. Proposed opt-in search values mc/csa/lga; explicitly map to mc-chains@1/csa@1/lga@1 and validate configuration. Expose compatible settings for dock, screen task config, research request; host-controlled CPU or existing CUDA batched solver first. Reject CSA/LGA with resident-mc until 05 implements device policies. |
| D04 | Common work ledger separates reserved cap, actual energy-only/joint/gradient-only evaluation, failed/unknown actual work, unused reservation, initialization, accepted/truncated solve, refinement, and total per-task cap. Allocate before launch; never count a fused call twice; return structured backend result carrying spent work even on failure when possible. Unknown work consumes reserved budget conservatively, is labeled unknown, and is excluded from claims of exact matched-work comparison. |
| D05 | Version strategy-specific counters (MC Metropolis accepted/rejected; CSA nearest/worst/fill/duplicate bank decisions; LGA offspring evaluated/eligible/inherited/retained, elite/generation). Keep legacy MC manifest counters meaningful for MC only; migration clearly labels legacy overloaded fields. |
| D06 | Reuse stereo-aware graph automorphism code with verified source graph and mapping; preserve receptor frame, explicit exact/approx/capped/fallback status. Same metric in candidate bank/archive/final clustering; identity fallback only when requested/declared, never silently imply exact symmetry. Stable candidate identity from task/attempt/logical chain or population slot/proposal, independent of physical launch order. Separate best objective (possibly infeasible diagnostic) from best eligible reported mode and preserve provenance. |
| D07 | Execute bounded five-arm FD-007/009 protocol; identical prepared chemistry, scorer, local method, initial-pose policy, actual quota and final selection, then separate time/quality comparison. Use existing focused-search-optimizer-experiments.md, not another Cartesian product. For the first S2 global comparison, explicitly set LGA local_search_rate=1.0 (all offspring), as specified in the focused plan; retain the existing library default 0.25. Rates 0/partial/1 remain capability/ledger tests, not extra first-wave benchmark arms. Charge any unrelaxed energy evaluations in other supported configurations; do not claim AutoDock-GPU reproduction. |
| D08 | Adaptive MC only if a concrete limitation remains. Reuse existing mutation/temperature/chain logic; one bounded scalar adaptation, opt-in and disabled parity test. No new default or new first-wave arm. |

CSA and LGA share prepared pose and batched evaluator, mutation/crossover utilities only where semantics match. Existing CSA D-cut/nearest/worst replacement remains a diversity policy distinct from LGA tournament/elitism and MC acceptance. Specify generation snapshot, RNG domain, trial IDs and deterministic commit ordering; do not silently change actual current crossover or cutoff schedule to match older RFC prose. Preserve feasible parent slots and exact failure/partial population handling. Do not fabricate success, pose coordinates, work or rank.

### Ownership and dependencies

Primary changes: fd-optim/src/{mc_search,search_strategy,csa,lga,rmsd}.rs and corresponding tests. Agree ledger and result contract with WS03; it owns first common config/CLI extraction. Integrate CLI flags/manifests afterward, coordinate schema with 11 checkpoint/journal, 05 resident snapshots, 08 energy-only trials, 10 local solvers. WS11 owns prepared stereo metadata export; do not make a new chemistry taxonomy. Keep algorithm research independent from CUDA Rust parity and scoring changes.

## Acceptance

- MC default unchanged at matching resolved settings and reference seed, including old manifest interpretation. CPU and CUDA host CTA paths use same strategy dispatch and each supported combination is documented; explicit unsupported combinations fail before launch.
- Hand-constructed CSA nearest/worst/equal objective/D-cut cases; LGA tournament/elite/relaxed genotype/failed parent retention and nonlocal offspring; exact bounded quotas, partial initialization/generation, zero proposals where supported, cancellation, batch split invariance of logical RNG/IDs, no duplicate/dropped task rows.
- Test evaluator returns correct/partial/error/unknown work; no unreported or over-cap execution; compare actual counters to backend instrumentation and label conservative charge separately. Preserve search result vs reported ranking distinction.
- Real prepared complexes and stereo-symmetric/chiral fixtures: no ligand alignment, reversible atom mapping, exact/capped policy, identical results independent of atom permutation with valid map. Compare CPU reference and authorized GPU local evaluator; no unverified GPU claims.
- Development and holdout comparison defined with 10/12; same score and optimizer, report top-1/top-k symmetry RMSD, validity, diversity, failure, actual work and wall time. No promotion by energy alone.

## Review rule

Use existing FD/CR identifiers, recheck current main and active PRs before coding; no merge or default change is authorized by this design. Tests above are planned, not executed. This document-only PR changes only its own file. See [WS01 coordination #20](https://github.com/eightmm/FerrumDock/pull/20) and [WS03 common runtime #22](https://github.com/eightmm/FerrumDock/pull/22) for shared file ownership.

## Wave O follow-up: concrete evaluation capability and ledger gap

At main 25590a9f, run_mc_search_batch_with_evals carries per-task accumulated joint counters and Wave O propagates failure timings. Reuse this batch implementation; do not reintroduce a serial per-task search or discard completed group outcomes. Audit the remaining distinction between actual completed evaluations and estimated/conservative charges: mc_search.rs still charges one on per-pose local failure (around 1302 and 1470), while lga.rs charges the reserved cap for a failing local solve. A batch error can occur after earlier budget buckets have executed; carry exact known outcomes, actual measured work and unknown current-bucket work separately rather than lose earlier completed work. Reserve caps before launch, debit actual known/unknown conservative values explicitly, keep total quota. A fatal device error must not fabricate individual success.

A specific GPU LGA blocker: GpuGridEvaluator::evaluate_pose in fd-cli/src/dock.rs (around 416) rejects evaluation-only requests. The default PoseSearchEvaluator::evaluate_batch (mc_search.rs 742–744) iterates evaluate_pose; lga.rs Runner::score (around 315–343) uses evaluate_batch for offspring not selected for local minimization (existing default local_search_rate=0.25). Therefore do not advertise GPU LGA by dispatch wiring alone. With #22, define explicit energy-only / joint score result and capability (coordinates, named objective/status, exact work, optional gradient), add CPU and actual CUDA batched pose evaluation for supported profiles, preserve slot order/IDs and budget. CPU currently may calculate gradient even in the path counted as energy-only; label the physical computation as actually done. No fake successful evaluation or implicit local solve; unsupported configurations fail before execution. Test 0/partial/1 local-search rate, mixed valid/invalid offspring, injected failures between budget groups, Vina/Vinardo CPU-vs-device scoring and same-pose/atom maps. Reuse existing grid and geometry kernels, verify profile support; #27 owns compute-only evaluation optimization. #34 owns archive semantics; #38 conditional initialization policy follows this integration.

<!-- ferrumdock-three-policy-comparison-v1 -->
## MC/LGA/CSA comparison handoff — 2026-12-03

Audit anchor: [main 386b117d](https://github.com/eightmm/FerrumDock/commit/386b117db859795c5b6fb03ec90fcf36c813a5fc).
All three library strategies exist, but CLI/research execution still selects
MC directly. `SearchConfig` / `run_strategy` do not accept a shared start
list, and CSA/LGA use distinct initialization RNG domains. The same integer
seed therefore does not establish the identical initial poses required by
[the focused S0–S3 plan](../focused-search-optimizer-experiments.md).
This section makes D01/D04/D07 executable acceptance explicit; it does not
claim implementation or add another algorithm arm.

### Shared initialization input (WS03/04)

- Extend the existing search boundary with an optional immutable, ordered
  initial-pose cohort, tied to the prepared graph, atom/DOF mapping, box and
  receptor frame. Record stable input-pose IDs, generation policy/seed and a
  canonical content digest. Validate identity, dimensions, finite coordinates,
  rotations/angles and declared feasibility before execution.
- Materialize the same 16 raw starts for the first global experiment and
  pass them to MC chains, the LGA population and the CSA bank. Instrument
  the first local-solve inputs and assert identical ordered IDs and pose
  coordinates; comparing seeds alone is insufficient. Preserve legacy
  initialization when the optional input is absent and retain separate
  strategy RNG domains for subsequent search.
- Use one explicit ordered retry/start supply and the same initialization
  budget. Record every consumed, failed, duplicate or unconsumed entry and
  partial population/bank; no strategy may silently generate extra starts.
  Identical raw inputs do not promise identical filled banks after each
  policy's validity/diversity handling; preserve the consumed input IDs.
  Charge each arm's initialization local solves and failures to its ledger.
  A cached, already-relaxed bank must not provide uncharged work. Disclose
  cohort generation/loading in setup and end-to-end timing.

### One resolved global-comparison preset

Use MC + L*, LGA + the same L*, and CSA + the same L* after WS10 selection.
Freeze Vina, history/scaling, local cap 128, prepared inputs, grid, backend/
precision, domain rules, total budget and common archive/ranking; use no
direct refinement in this first search-only comparison. Freeze the complete
per-policy configuration, including LGA rate 1.0, selection/elitism and
crossover/mutation, and CSA donor/replacement/D-cut schedule. Current library
operators/schedules are not automatically identical to the older S2 prose:
the implementation PR must enumerate that mapping and version any intended
operator/schedule change before collecting results. Keep legacy defaults;
do not silently relabel a changed algorithm as the existing version.
When operators differ, report a comparison of the frozen full policy
variants; attribute an effect to selection/replacement alone only when the
other operators actually match. The all-offspring preset does not establish
selective-LGA GPU support.

### Runnable completion gate (WS04 with WS12)

Extend existing FD-009/comparator infrastructure with one versioned comparison
configuration that runs all three policies and emits the same per-run schema.
WS04 owns common dispatch, cohort consumption and measured work; WS12/#31 owns
the executable adapter, artifact validation and report. Publish the exact
tested invocation in the implementation PR; there is no new advertised CLI
command in this document.

- CPU integration smoke uses existing prepared molecular fixtures and paired
  seeds; synthetic policy tests alone do not satisfy this gate. Verify all
  three actual strategy IDs, shared inputs, cohort digest, chosen local
  method and output mapping, with no silent fallback to MC.
- Test absent-cohort MC regression, mismatched cohort rejection, deterministic
  batch splitting, partial initialization, failed local solve and cancellation.
  Preserve completed outcomes and distinguish measured work from reserved or
  conservatively charged unknown work.
- Produce terminal records for every planned arm/task/seed/repeat, including
  unsupported/failed/no-pose outcomes. Equal step/generation counts or equal
  configured caps do not prove equal achieved work.
- Validate host-controlled CUDA separately on authorized hardware for each
  advertised combination; retain energy-only capability gates for selective
  LGA. Dispatch, a stub result or an ignored test is not device evidence.

All three policies enter the development comparison. Reuse its selected
MC control and test only the best new global challenger on untouched
confirmation data, as S3 specifies. Broad data acquisition remains separately
scoped under #20/#31; this handoff uses existing fixtures and adds no training,
fitting, Muon experiment, resident-policy port or default promotion.
