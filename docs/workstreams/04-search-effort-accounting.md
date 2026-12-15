# WS04 — counted search-evaluation budget (Independent MC)

The cap is opt-in. The independent MC controls use the existing CPU and CUDA
engines. The CUDA check in `crates/fd-cli/tests/dock_real_pdb.rs` requires
one assigned device and the ignored test
`live_gpu_dock_3ptb_resident_mc_produces_feasible_poses`.

## Option

`ferrumdock dock … --search-evaluation-budget N` sets
`SearchConfig.max_total_evaluations = N` for one prepared pair and one seed.
CPU independent MC supports Vina and Vinardo with `opt00`–`opt03`. CUDA
requires explicit `--backend cuda --resident-mc` with Vina and `opt00`.
Omitting the cap preserves legacy independent runs and their identities.
The separate CPU `steric-cooperative-v1` preset reserves part of its cap for
hard promotion. The CUDA control keeps the existing grid interpolation
and does not enable that preset.

Semantics (inherited from `fd-optim` MC):

- `N` is one pool, partitioned across `--exhaustiveness` chains before launch
  (`N / chains`, remainder to the first chains). Per-chain local solves are
  capped by their remaining quota, so a run with `N` equal to a legacy run's
  total work is *not* work-identical to the legacy run.
- All counted work categories reported by local solves are charged to `N`.
  `effort.total_evaluations` is the search work actually spent (`<= N`).
- CUDA passes each quota as `eval_budget`. The device reserves `u32::MAX`
  for unbounded search. A resident group that mixes budgets fails before
  launch. A chain that failed initialization cannot spend its unused quota.
  Once no initialized chain has work left, the host keeps the last snapshot
  and stops submitting chunks. `batches_executed` counts completed chunks.
  If every chain fails initialization, counted resident MC reports
  `AllChainsFailedInitialization`. Uncapped resident MC keeps the existing
  `NoFeasiblePoses` reason for the same outcome.
- It is a **search** cap. Direct refinement (`--refine-direct`) is accounted
  separately in `effort.direct_refine_evaluations` and is never charged to `N`.
  This is not the total official arm cap; a combined search+refinement cap is
  a later stage, as is the PB2 runner wire.

## Provenance and identity

When present, the request appears as `configuration.search_evaluation_budget` and in
the `config_sha256`/`run_id` canonical string (`|search_eval_budget=N`), so two
budgets never share an identity. A successful run records
`"diagnostics": "search evaluation budget exhausted"` only if every
initialized chain exhausted its quota. A run with no feasible pose still
publishes `no_valid_pose` with the exact spent work, header-only `scores.tsv`
and no pose artifacts.

## Fail-closed combinations (exit 2, no output written)

CUDA also requires direct RMSD, `--refine-direct none` and `N < 4294967295`.
It rejects implicit resident selection, automatic optimizer changes, device
diversity and candidate tracing.

The independent cap rejects non-MC strategies, multiple seeds and
`--scoring ad4`. Zero and non-integer budgets are invalid. It requires
`N >= --exhaustiveness`, random starts and no policy preset. It rejects
restraints, preconditioning, pocket sets, ensembles and `--parquet-dir`.
The result dataset schema does not identify the requested cap.

## Known gap

A hard `SearchFailure` (for example an evaluator error) on the single-seed
path still exits without a manifest; exact work accounting is guaranteed only
for completed searches and the `no_valid_pose` branch.
