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
| D07 | Execute bounded five-arm FD-007/009 protocol; identical prepared chemistry, scorer, local method, initial-pose policy, actual quota and final selection, then separate time/quality comparison. Use existing focused-search-optimizer-experiments.md, not another Cartesian product. Current LGA default local-search rate 0.25 differs from proposed all-offspring ablation: explicitly choose and record one rate, charge unrelaxed energy evaluations, do not claim AutoDock-GPU reproduction. |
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
