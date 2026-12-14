# WS04 — counted search-evaluation budget (CPU Independent MC)

Status: first slice, opt-in. Measured only on the CPU 3ptb fixture tests in
`crates/fd-cli/tests/dock_real_pdb.rs`; no CUDA or benchmark claim.

## Option

`ferrumdock dock … --search-evaluation-budget N` sets
`SearchConfig.max_total_evaluations = N` for the single-seed CPU Vina/Vinardo
`mc` search (`opt00`–`opt03`). Omitting it leaves every legacy run, manifest,
`config_sha256` and `run_id` unchanged.

Semantics (inherited from `fd-optim` MC):

- `N` is one pool, partitioned across `--exhaustiveness` chains before launch
  (`N / chains`, remainder to the first chains). Per-chain local solves are
  capped by their remaining quota, so a run with `N` equal to a legacy run's
  total work is *not* work-identical to the legacy run.
- All counted work categories reported by local solves are charged to `N`.
  `effort.total_evaluations` is the search work actually spent (`<= N`).
- It is a **search** cap. Direct refinement (`--refine-direct`) is accounted
  separately in `effort.direct_refine_evaluations` and is never charged to `N`.
  This is not the total official arm cap; a combined search+refinement cap is
  a later stage, as is the PB2 runner wire.

## Provenance and identity

When present, the request appears as `configuration.search_evaluation_budget` and in
the `config_sha256`/`run_id` canonical string (`|search_eval_budget=N`), so two
budgets never share an identity. A run that spent the whole pool on initialized
chains and stopped for that reason records `diagnostics:
"search evaluation budget exhausted"`. A run with no feasible pose still
publishes `no_valid_pose` with the exact spent work, header-only `scores.tsv`
and no pose artifacts.

## Fail-closed combinations (exit 2, no output written)

Rejected: `--backend cuda`, non-`mc` strategies, more than one seed,
resident/`--device-diversity`/candidate-trace options, `--scoring ferrum-s0|ad4`,
`--pocket-set`, ensemble docking, `--refine-scoring`, `--policy-preset`,
`--parquet-dir` (result-schema identity does not yet carry the budget),
`--restraints-json`, `--init-sampler` other than `random`, `--precondition`, a
zero/non-integer value, and `N < --exhaustiveness`.

## Known gap

A hard `SearchFailure` (for example an evaluator error) on the single-seed
path still exits without a manifest; exact work accounting is guaranteed only
for completed searches and the `no_valid_pose` branch.
