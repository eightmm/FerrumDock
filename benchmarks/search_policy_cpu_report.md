# MC, LGA and CSA: controlled CPU search pilot

Measured on 2026-12-03. **LGA has the highest Top-1 success rate in this
four-complex pilot at both evaluation budgets and both search-time allowances.**
CSA is competitive for Top-9 recovery and performs particularly well on 1HSG,
while its 10GS result is weaker. These results nominate LGA for the next
controlled comparison; they do not justify a general winner or a default change.

The experiment contains **432 completed runs**: 216 at fixed evaluation caps
and 216 at fixed search-time allowances. All planned rows were retained and
validated. The runtime source is pinned to
`105f29b60f2b1e2b4d2db763772d15a426924f83` (local measured commit),
based on `cf1dd773b2bc99697b5d0f639ee5154bcc87bc40`.
The published source snapshot is [`b1ee7c6`](https://github.com/eightmm/FerrumDock/tree/b1ee7c6267730e6578c7566140cb0208c8df30b3); its Git tree is exactly `3ca39b57cfe46820ff2f5a382417dadc78335af5`, identical to the measured local source. Only commit metadata differs. The [source bundle](results/search_policy_cpu_2026-12-03/measured_source.bundle) preserves the original measured commit, and the environment manifest records this mapping.
This is a CPU implementation/evidence increment for
[WS04, PR #23](https://github.com/eightmm/FerrumDock/pull/23) and
[WS12, PR #31](https://github.com/eightmm/FerrumDock/pull/31).

Sources: [frozen protocol](search_policy_protocol.md),
[environment and hashes](results/search_policy_cpu_2026-12-03/environment.json),
[evaluation summary](results/search_policy_cpu_2026-12-03/evaluations_summary.json),
[time summary](results/search_policy_cpu_2026-12-03/time_summary.json).

![Top-1 success under equal evaluation counts and search-time allowances](results/search_policy_cpu_2026-12-03/top1_success.png)

## 1. What was held constant

| Item | Setting |
| --- | --- |
| Fixtures | Checked-in prepared redocking complexes 3PTB, 1STP, 1HSG and 10GS |
| Seeds | 42, 43 and 44 |
| Initial conditions | Exactly the same 16 ordered raw poses for all three policies; no initialization retries |
| Objective | CPU FP64 Vina-form prepared-grid objective, spacing 0.375 A |
| Local optimizer | Existing `opt00` BFGS + Armijo; 128 evaluations / 128 iterations per solve |
| Policy variants | MC with 16 chains; LGA population 16 and local-search rate 1.0; CSA bank 16; other native policy settings unchanged |
| Evaluation caps | 8,192 and 32,768 actual attempted energy-plus-gradient calls, including initialization and failed calls |
| Time allowances | 500 and 2,000 ms of search, including initialization; independent safety cap 4,194,304 calls |
| Output | Common objective ranking and retained-graph 2 A clustering, nine modes, no energy window; native outputs also saved |
| Repetitions | Three; arm order rotated across seed, budget and repetition |
| Execution | Sequential, one CPU thread, affinity to logical CPU 0; one grid-build thread |
| Host | AMD EPYC 9V74, Linux x86_64, Rust 1.85.1 release build; no GPU exposed |

The harness uses the existing `run_strategy`, prepared scorer and local solver.
The new explicit-cohort field defaults to `None`, preserving normal callers'
initialization behavior. It rejects invalid complete cohorts before evaluator
work. The observer records the actual initial inputs and independently counts
backend calls. Its common output pool contains every eligible completed local
outcome, including native-rejected proposals; that pool never affects native
search decisions. Full resolved configurations are in the raw run records.
[Harness](../crates/fd-cli/examples/search_policy_bench.rs),
[shared-cohort tests](../crates/fd-optim/tests/shared_initial_poses.rs).

This compares complete current policy variants. It does not isolate a
selection operator from different crossover, mutation, bank, quota and retention
rules. In particular, LGA uses local-search rate **1.0**, not its normal library
default of 0.25. It is an exploratory comparison with the current BFGS baseline,
not a completed selection of the final local optimizer from WS10.

## 2. Equal evaluations: quality and actual time

Each quality denominator is **12 complex/seed pairs**. All three timing
repetitions have exactly identical coordinates, quality and accounting; they
are collapsed for quality. Time is the mean across those 12 pairs after taking
each pair's median of three measured `search_plus_selection_ms` values. It
includes native search and common output selection, and excludes grid setup,
reference-quality calculation and file writing.

Success means heavy-atom RMSD <=2 A in the receptor frame without alignment.
Top-1 is the lowest-objective returned pose; Top-9 asks whether any of the nine
common output poses succeeds. RMSD columns below use retained-graph symmetry.
Direct-RMSD and limited-geometry-qualified success counts are identical in this
experiment. [Complete tables](results/search_policy_cpu_2026-12-03/evaluations_summary.md).

| Evaluation count | Policy | Top-1 success | Top-9 success | Mean Top-1 RMSD (A) | Mean best-of-Top-9 RMSD (A) | Mean search + selection (ms) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 8,192 | MC | 3/12 (25.0%) | 3/12 (25.0%) | 5.500 | 3.572 | 230.94 |
| 8,192 | LGA | 7/12 (58.3%) | 7/12 (58.3%) | 3.720 | 3.002 | 249.78 |
| 8,192 | CSA | 4/12 (33.3%) | 5/12 (41.7%) | 4.733 | 3.288 | 219.03 |
| 32,768 | MC | 6/12 (50.0%) | 7/12 (58.3%) | 4.090 | 2.892 | 884.99 |
| 32,768 | LGA | 8/12 (66.7%) | 8/12 (66.7%) | 3.032 | 2.210 | 1,048.80 |
| 32,768 | CSA | 6/12 (50.0%) | 8/12 (66.7%) | 2.949 | 2.130 | 859.47 |

All 216 runs consumed their exact cap, with zero backend errors and zero local
`Err` outcomes. Controller and independently measured evaluation counts agree
in every row. One LGA local solve at the larger cap returned the distinct
`LineSearchFailed` termination in a unique quality case; its three repeated
executions are counted and its outcome is excluded from output retention.

At 32,768 calls, LGA's mean runtime is 18.5% above MC and CSA's is 2.9% below
MC. A different, explicitly paired statistic gives geometric-mean per-case
time ratios of **1.086 for LGA/MC** and **0.980 for CSA/MC**. The discrepancy
between these summaries reflects the different costs of the four molecules;
the aggregate mean is weighted more by expensive cases.

An informative observed operating point is LGA at 8,192 calls: 7/12 Top-1
successes in 250 ms mean search time, versus MC at 32,768 calls: 6/12 in
885 ms. This is a descriptive pilot comparison. Different targets succeed in
the two arms, so it is not a generally established matched-quality speedup.

## 3. Equal search time: does LGA retain its quality advantage?

Yes, in these fixtures. Each denominator below is **36 repeated observations**:
the same 12 complex/seed pairs with three deadline repetitions. They are not
36 independent targets. Deadlines can stop at different search states, so these
repetitions are retained rather than collapsed for quality.

The allowance covers search only. Common selection is performed afterward;
in-flight evaluation and native finalization can also exceed the allowance.
Actual measured durations are therefore shown alongside the requested limit.
Time aggregation uses the same mean-of-unit-medians rule as above.
[Complete tables](results/search_policy_cpu_2026-12-03/time_summary.md).

| Search allowance | Policy | Top-1 success | Top-9 success | Mean Top-1 RMSD (A) | Mean actual calls | Mean search + selection (ms) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 500 ms | MC | 18/36 (50.0%) | 18/36 (50.0%) | 4.166 | 85,048 | 500.31 |
| 500 ms | LGA | 23/36 (63.9%) | 23/36 (63.9%) | 3.206 | 75,131 | 504.13 |
| 500 ms | CSA | 21/36 (58.3%) | 21/36 (58.3%) | 3.753 | 88,598 | 500.41 |
| 2,000 ms | MC | 18/36 (50.0%) | 21/36 (58.3%) | 3.826 | 340,674 | 2,001.02 |
| 2,000 ms | LGA | 24/36 (66.7%) | 24/36 (66.7%) | 3.099 | 245,191 | 2,004.50 |
| 2,000 ms | CSA | 21/36 (58.3%) | 24/36 (66.7%) | 2.958 | 343,130 | 2,001.52 |

These mean call counts span very different molecule costs; they are not a
per-molecule throughput specification. Every timed run completed all 16 initial
local solves. Every run reached the deadline guard, and none exhausted the
global evaluation safety cap. The maximum measured search-only overshoot was
**18.779 ms**, in LGA at the 2,000 ms allowance. At 500 ms, maximum overshoot
was 0.427 / 16.436 / 15.468 ms for MC / LGA / CSA respectively. This is a
bounded search-time comparison, not exact end-to-end wall-time matching.

## 4. The aggregate ranking hides different molecular behavior

At 32,768 evaluations, the per-complex results below average three seeds.
Each success count is out of three. Heavy-atom and torsion counts come from the
prepared fixtures, not a new perception pass.

| Complex | Heavy atoms / active torsions | MC: mean Top-1 RMSD; Top-1 / Top-9 successes | LGA: mean Top-1 RMSD; Top-1 / Top-9 successes | CSA: mean Top-1 RMSD; Top-1 / Top-9 successes |
| --- | ---: | --- | --- | --- |
| 3PTB | 9 / 1 | 1.102 A; 3 / 3 | 1.102 A; 3 / 3 | 1.677 A; 2 / 3 |
| 1STP | 16 / 6 | 0.623 A; 3 / 3 | 0.684 A; 3 / 3 | 0.610 A; 3 / 3 |
| 1HSG | 45 / 14 | 8.918 A; 0 / 0 | 5.653 A; 1 / 1 | 2.337 A; 1 / 2 |
| 10GS | 33 / 16 | 5.719 A; 0 / 1 | 4.690 A; 1 / 1 | 7.174 A; 0 / 0 |

The same distinction is visible at the 2-second allowance. Each cell below is
Top-1 / Top-9 successes, each out of nine dependent seed/repetition observations.

| Complex | MC | LGA | CSA |
| --- | ---: | ---: | ---: |
| 3PTB | 9 / 9 | 9 / 9 | 9 / 9 |
| 1STP | 9 / 9 | 9 / 9 | 9 / 9 |
| 1HSG | 0 / 0 | 3 / 3 | 3 / 6 |
| 10GS | 0 / 3 | 3 / 3 | 0 / 0 |

CSA's low mean RMSD on 1HSG is useful evidence to keep it as a bounded research
candidate. It does not imply a general flexible-ligand advantage: 10GS has a
similarly flexible prepared ligand and gives a different ranking. Four targets
cannot establish a reliable rule for choosing policies by torsion count or
molecular class.

## 5. Search objective, output retention and correctness

Both alternatives improve the mean paired Top-1 search objective relative to
MC. Negative values below mean a lower objective, with the difference taken
within each complex/seed before averaging. Timed entries first average each
seed's three observations. These are objective differences, not affinity
prediction errors or average reported Vina scores.

| Budget | LGA minus MC (kcal/mol) | CSA minus MC (kcal/mol) |
| --- | ---: | ---: |
| 8,192 evaluations | -0.811 | -0.527 |
| 32,768 evaluations | -0.484 | -0.593 |
| 500 ms search | -0.409 | -0.717 |
| 2,000 ms search | -0.249 | -0.626 |

CSA can have a lower average objective or RMSD while LGA has more <=2 A Top-1
successes. These metrics answer different questions; energy alone would not
select the same policy as the Top-1 recovery criterion.

Common output contains nine modes in all 432 runs. Native output contains
fewer than nine in 30 evaluation-cap runs and 52 timed runs, with a minimum of
three. Native Top-1 RMSD matches common Top-1 in every run; best-of-Top-K RMSD
differs in 21 evaluation-cap and eight timed runs. The <=2 A success counts
happen to agree between native and common outputs here. Both sets remain in
the artifacts; matching success counts do not make their pose lists equivalent.

Independent coordinate auditing verified **7,418 candidate records**, including
both common and native representations. Independently recomputed direct and
retained-graph RMSDs match their respective recorded values within
**3.55e-15 A**; the two RMSD metrics themselves can differ. All fixture input hashes, atom serial mappings, reference
coordinates and independently enumerated graph automorphisms agree. The graph
groups contain 2 / 1 / 12 / 4 permutations for 3PTB / 1STP / 1HSG / 10GS.
[Evaluation audit](results/search_policy_cpu_2026-12-03/evaluations_rmsd_audit.json),
[time audit](results/search_policy_cpu_2026-12-03/time_rmsd_audit.json),
[independent audit script](audit_search_policy_rmsd.py).

The limited geometry audit flags 132 evaluation-cap and 83 timed candidate
rows, all due to retained hydrogens extending outside the all-atom box. No
heavy atom violates the heavy-feasibility box tolerance. No Top-1 candidate and
no <=2 A successful candidate is invalid under these checks, so geometry gating
does not change success counts. These checks do not constitute PoseBusters or
complete stereochemistry validation. The retained graph lacks complete stereo
metadata; direct RMSD is therefore retained alongside graph RMSD.

## 6. Accounting and latency findings that remain implementation work

All 432 terminal statuses are `ok`, with zero actual backend evaluation errors.
This does not mean every local solve converged: budget-limited outcomes and
`LineSearchFailed` are distinct recorded terminations. In the timed experiment,
LGA has 2,694 `LineSearchFailed` outcomes, MC has 10, and CSA has zero. They are
excluded from candidate retention and their actual work is charged. The local
solver reaches its gradient-convergence criterion in none of these runs' local
outcomes; a usable budget-limited pose is not a convergence claim.

Timed cancellation produces **1,765 local `Err` outcomes**, all attributable
to the deadline guard. These are separate from backend numerical errors and
the line-search termination above. The native controller call count differs
from actual work in **214/216 timed rows**. On a local `Err`, MC/CSA charge one
call while LGA charges the planned local budget, normally 128, rather than the
actual spent work. The observer records actual work independently, including
partial work before cancellation and zero-work denied requests.

The resulting MC/CSA discrepancies can be positive or negative; LGA generally
overcounts. These deadline-origin bookkeeping charges occur after the guard
has stopped further backend evaluations, so they cannot change the evaluated
trajectory before expiry. They are still an unresolved native accounting
contract for WS04. No comparable discrepancy occurs in the error-free
equal-evaluation experiment. Per-chain quota semantics remain part of the MC
variant; a nonbinding global cap alone is not proof about every chain's quota.

LGA also spends more time outside the measured local-solver interval: at the
2-second allowance, the mean per-run local-solver fraction is approximately
79.3%, versus 99.3% for MC and CSA. This is a profiling lead for controller,
population, retention and observer overhead, not a measured attribution to a
particular function. Across both time allowances, LGA takes a mean 3.139 ms
(maximum 18.736 ms) from the first deadline denial to search return, versus
0.185 ms for MC and 0.088 ms for CSA. This measured completion interval
contributes to its larger overshoot; it does not identify a single responsible
function. No runtime accounting or operator optimization was folded into this
comparison after observing outcomes.

## 7. Setup, process resources and limits

Setup measurements from the evaluation-cap experiment:

| Complex | Grid build (ms) | Total fixture setup (ms) |
| --- | ---: | ---: |
| 3PTB | 1,666.22 | 1,677.13 |
| 1STP | 2,043.75 | 2,050.93 |
| 1HSG | 2,093.36 | 2,102.84 |
| 10GS | 2,171.71 | 2,187.22 |

The same grid is reused across policies, seeds and repetitions for a fixture.
For a one-off prepared task, this setup can exceed the search time. Adding the
recorded stages produces a prepared-task estimate; it does not measure raw
chemistry preparation, process startup or output I/O. Study-wide setup
amortization is not a production throughput assumption.

The evaluation-cap process took 134.864 seconds with peak RSS 29,184 KiB; the
timed process took 278.715 seconds with peak RSS 33,764 KiB. These are whole
experiment measurements, including all fixtures and output I/O. They do not
compare per-policy peak memory. The host exposes nine logical CPUs, but this
process used one allowed logical CPU. Physical dedication and CPU quota were
not established. No benchmark-specific build or heavy audit ran concurrently
with measured search. Shared-host scheduling and instrumentation overhead
remain part of these CPU measurements.

This pilot covers four prepared protein/small-molecule redocking fixtures with
three seeds. It establishes neither representative docking quality nor
GPU/batched performance, raw preparation, flexible receptors, RNA/DNA or
solvation performance. It also does not benchmark another local optimizer,
including L-BFGS or Muon, or establish a precise time-to-matched-quality curve.

## 8. Decision and next bounded experiment

Keep MC as the existing baseline and retain **LGA as the first alternative to
test after freezing the local optimizer**. Its Top-1 advantage survives both
budget definitions here. Keep CSA as the named diversity/search comparator,
especially for the 1HSG behavior and Top-9 recovery, rather than dismissing it
from an average score alone.

The next experiment should use the existing bounded sequence: select/freeze
the local solver, compare these fixed search policies with complete work
accounting, then evaluate the baseline and strongest candidate on a broader
untuned set. Fix the native failed-local accounting and profile the LGA control
path before treating these runtimes as a production selection result. Avoid a
Cartesian sweep of solvers, scoring functions and search operators. No runtime
default, scoring profile or production preset is promoted by this PR.

## 9. Reproduce and inspect the evidence

Build/run commands are in the [frozen protocol](search_policy_protocol.md),
and the exact executed argv, source/binary/input digests and process resource
measurements are in the [environment manifest](results/search_policy_cpu_2026-12-03/environment.json).
The complete raw records are compressed with xz to keep committed evidence
bounded (approximately 1.76 MB combined):

- [Equal evaluations JSONL.xz](results/search_policy_cpu_2026-12-03/equal_evaluations.jsonl.xz)
- [Equal search time JSONL.xz](results/search_policy_cpu_2026-12-03/equal_search_time.jsonl.xz)
- [Evaluation summary JSON](results/search_policy_cpu_2026-12-03/evaluations_summary.json)
- [Time summary JSON](results/search_policy_cpu_2026-12-03/time_summary.json)

Validate and regenerate summaries into new paths:

```bash
python3 benchmarks/search_policy_comparison.py --self-test
python3 benchmarks/search_policy_comparison.py \
  benchmarks/results/search_policy_cpu_2026-12-03/equal_evaluations.jsonl.xz \
  --summary-json /tmp/evaluations_summary.json --markdown /tmp/evaluations_summary.md
python3 benchmarks/search_policy_comparison.py \
  benchmarks/results/search_policy_cpu_2026-12-03/equal_search_time.jsonl.xz \
  --summary-json /tmp/time_summary.json --markdown /tmp/time_summary.md
```

The validator uses Python's standard library. The separate independent graph/
geometry audit uses NumPy; its certificates record Python 3.12.16 and NumPy
2.3.5. Decompress the raw artifact to a new file, then run:

```bash
python3 benchmarks/audit_search_policy_rmsd.py /tmp/equal_evaluations.jsonl \
  --repo . --output /tmp/evaluations_rmsd_audit.json
```

The plotting script consumes the two validated JSON summaries and requires
Matplotlib. It produces PNG and SVG with a new output prefix.

Validation on the updated CPU source passed **519 workspace tests, zero
failures, 43 ignored**, plus five benchmark-example tests, three FD-009 example
tests and eight analysis acceptance tests. Formatting, strict workspace/all-
target Clippy, release build, and CLI `status`/`--help` checks passed. Both full
artifacts pass the fail-closed run-set/cohort/counter/candidate validator and
the independent graph/geometry audit. Logs are retained in the evidence
directory. GPU validation was not run on this host.
The existing CPU CI now includes the five search-harness tests; the benchmark
policy job includes the eight analysis acceptance tests and validates both
committed raw artifacts. These gates do not rerun timed docking in CI.
