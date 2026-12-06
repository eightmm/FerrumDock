# WS10 [P1] — Refine L-BFGS, molecular geometry scaling and line search with bounded experiments

Status: Draft implementation plan; no implementation or new test execution. Baseline: [209ee5d6](https://github.com/eightmm/FerrumDock/commit/209ee5d68b2d9070f3c08c3178e1e1556114f59d), inspected 2026-12-02. Scope: K01–K07. Dependencies: 01 baseline; 03 common evaluator, 04 accounting/search; 02 validated device math; 08 energy-only compute; 07 AD4 before AD4-specific tests; 12 benchmark protocol.

## Current state

opt00 BFGS+Armijo, opt01 L-BFGS+Armijo, opt02 cautious L-BFGS and opt03 ADADELTA are implemented on CPU/CUDA. Existing CUDA Rust candidate kernels support these local variants; resident MC only opt00/01. fd-core/src/geometry_metric.rs and fd-optim/src/geom_precond.rs already provide fixed-chart diagonal metric and scaled L-BFGS numerical reference. Molecular local optimizer and device integration are not complete. FD-009 four-complex, three-seed Vina benchmark reports mean symmetry-aware top-1 RMSD 4.21 A for opt00 vs 2.96 A for opt01, with 11.9% lower GPU kernel time; opt00 remains default. Existing histories 3/5/7 tested; GPU limit 7, 11 rejected. opt02/03 did not demonstrate general improvement. CR-08 is a different backend comparison, not evidence that L-BFGS should be globally promoted.

Reuse docs/focused-search-optimizer-experiments.md, docs/geometry-aware-optimizer.md, docs/optimizers.md, benchmarks/fd009_optimizer_report.md. Do not start a new optimizer family or broad hyperparameter grid.

## Implementation increments

| Task | Increment |
| --- | --- |
| K01 | Expand opt00 vs opt01 matched-start and docking tests across a frozen representative ligand complexity distribution, paired seeds and a small explicit local-eval budget range (reuse 128 as initial control; 64/256 only development sensitivity). Keep one history for primary comparisons; use existing history sweep for diagnostics. Measure actual work, failure and time, not only convergence energy. Select at most one L* for search comparisons; uncertain results retain baseline. |
| K02 | Integrate existing geometry diagonal metric into actual CPU molecular local solve via fixed chart and ScaledObjective/minimize_preconditioned_lbfgs. Construct at the starting pose from J^T W J with defined coordinate scales, nonnegative weights and damping/floors. Freeze S for the solve; evaluate E(Sy) and S^T g. Verify physical chart limits, accepted steps, curvature and termination, especially that tolerance on scaled gradient does not falsely imply physical convergence. Return both gradient norms or explicitly convert and use declared physical criterion; do not transport quasi-Newton history across a silently changed basis. Identity scaling must reproduce existing method. |
| K03 | If CPU molecular evidence justifies, add explicit cuda-oxide geometry-scaled local path using same fixed-chart convention, checked scale vector/workspace ABI and independent FP64 oracle. Include metric construction and packing in time/memory. Validate translation/rotation/nested torsion derivatives and actual device parity before CLI selection. Coordinate with 02/05; do not modify CUDA math and geometry in same experiment. |
| K04 | Unify local stop/budget semantics (finite valid start, actual accepted work, line-search trial cap, convergence vs truncation vs failure, final valid state). Report initial/final objective and norm, accepted/rejected step counts, resets and termination. WS04 owns shared ledger incl conservative unknown failure charges; optimizer must return actual counts when known. |
| K05 | Curved Line Search is conditional on measured Armijo/step-selection limitation. Pin exact published CLS method and distinguish from ordinary curved trajectory or parallel backtracking; specify search path, curvature/derivative requirements, descent/fallback and numerical domain. Implement CPU reference and compare selected local method with/without this single change at same starts/effort; port only beneficial variant. |
| K06 | Parallel trial evaluation conditional on measured sequential line-search latency and spare GPU parallelism. Select valid candidate by declared deterministic policy; reserve budget and count every speculative/rejected evaluation. Compare sequential vs parallel at saturated throughput as well as one-pose latency. WS08 owns equivalent energy-only evaluation optimization for Armijo; do not misuse objective-only path where CLS/Wolfe needs derivative. |
| K07 | AD4-specific ADADELTA re-evaluation only after WS07 validated AD4 molecular/device objective and WS04 LGA. Freeze one AD4 configuration, compare LGA+AD4+selected L* vs LGA+AD4+ADADELTA with declared charge/map/scientific budget; pin AutoDock-GPU external comparison. Do not promote ADADELTA based on Vina timing or change Vina defaults. |

## Experiment ordering and ownership

Keep the existing five-arm experiment plan: MC+opt00, MC+opt01, selected solver with geometry scaling as a single ablation, LGA and CSA using final selected L* under same Vina scorer. No combination expansion with CLS, all histories, all profiles, parallel trials or adaptive MC without evidence. If K02 cannot meet correctness or matched quality, do not port. Optional K05/K06 after initial evidence, one factor at a time; they are not initial release prerequisites. Geometry metric is a coordinate metric, not physical energy Hessian.

Primary files: fd-core/src/{geometry_metric,pose}.rs, fd-optim/src/{geom_precond,mc_search,references,lib}.rs and tests/geom_precond.rs; fd-cuda/src/local_opt.rs and device/fd-cuda-kernels/src/{abi,lib}.rs after WS02/05; examples/fd009_optimizer_bench.rs with WS12. WS03 owns first shared evaluator/config extraction, WS04 accounting, WS08 compute-only hot path, WS07 AD4 scientific contract. Rebase integration changes on those accepted contracts; no competing local solver or CLI refactor.

## Acceptance

- Analytic and finite-difference reference on same objective, nontrivial rotation/nested torsions, near-degenerate geometry, identity scaling, scale floors/finite bounds, correct gradient transform and declared physical/scaled stopping policy. Invalid trial leaves accepted state intact, budget includes every evaluation, no artificial convergence.
- Existing opt00–03 and defaults preserved when optional features unselected. CPU and authorized GPU same-start parity tests with source/PTX/ABI and exact accounting; unsupported optimizer/backend/score combinations rejected before launch. No speed claim from CPU-only tests.
- Paired development and held-out comparisons at matched actual work, matched wall time and comparable pose quality; report top-1/top-k symmetry RMSD, validity, per-target hard-case outcomes, objective improvement, termination distribution, memory and timing variability. Predeclare thresholds/uncertainty; no promotion solely by lowest energy/kernel time.
- Document why an optional experiment was admitted or deferred. A result that does not beat the baseline is valid evidence to retain it.

## Review rule

Use existing FD/CR identifiers, recheck current main and active PRs before coding; no merge or default change is authorized by this design. Tests above are planned, not executed. This document-only PR changes only its own file. See [WS01 coordination #20](https://github.com/eightmm/FerrumDock/pull/20) and [WS03 common runtime #22](https://github.com/eightmm/FerrumDock/pull/22) for shared file ownership.
