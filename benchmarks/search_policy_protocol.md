# CPU MC / LGA / CSA comparison protocol

Frozen on 2026-12-03 before the complete comparison. This is a bounded,
prepared-input CPU experiment for WS04 / WS12, using the existing search
implementations. It does not select a production default or complete the
broader local-optimizer, chemistry, GPU, or representative-data gates.

## Questions and experimental units

1. At the same **maximum number of actual energy-and-gradient evaluations**,
   which current policy finds better poses, and how long does it take?
2. With the same **elapsed search-time allowance**, which policy finds better
   poses? How closely does the implementation honor its deadline?
3. How much does each policy's native output retention change the answer
   compared with a common output-only selection rule?

Use the four checked-in prepared redocking fixtures `3ptb`, `1stp`, `1hsg`,
and `10gs`, with seeds `42,43,44`. Each complex/seed is a paired unit; the
three algorithms receive the same ordered 16 raw initial poses. There are
only four targets. Seeds and timing repeats do not turn these into a larger
independent target sample.

| Setting | Frozen value |
| --- | --- |
| Scoring | Existing CPU FP64 Vina-form prepared-grid objective |
| Grid | Active ligand types, spacing 0.375 A, one build thread |
| Local optimizer | Current `opt00` BFGS + Armijo, unchanged default parameters |
| Local effort | At most 128 evaluations and 128 iterations per solve |
| Starts | 16 identical ordered raw poses per complex/seed; no retries |
| Equal-evaluation caps | 8,192 and 32,768 joint evaluations per run |
| Equal-time allowances | 500 and 2,000 ms of search per run |
| Time-mode safety cap | 4,194,304 joint evaluations per run |
| Repeats | Three per complex/seed/budget/algorithm |
| Algorithms | `mc-chains-v1`, `lga-v1`, `csa-v1` |
| Output | At most nine modes, 2 A retained-graph RMSD clustering, no energy window |
| CPU scheduling | Sequential arms, process affinity to one allowed logical CPU |
| Arm ordering | Rotate by seed index, budget index and repeat |

Each experiment contains 216 runs. Equal-evaluation quality is aggregated
over 12 complex/seed units per algorithm/cap after confirming deterministic
outcomes across its three timing repeats. Equal-time repeats may stop at
different evaluation counts, so all 36 repeated outcomes per algorithm/time
allowance remain visible, with per-complex/seed repeat variation. Neither
analysis treats repeated measurements as independent target observations.

The 500 / 2,000 ms allowances were chosen from a separate calibration of
8,192 evaluations: approximately 17-20 ms for 3ptb, 59-61 ms for 1stp,
519-581 ms for 1hsg, and 287-311 ms for 10gs. The purpose was to allow the
16 initial local solves and cover two useful effort ranges. No search
hyperparameters were tuned from this calibration. Calibration and smoke
results are excluded from the final comparison.

## Shared starts and fixed policy variants

`SearchConfig.initial_poses` supplies the exact raw cohort. The complete
cohort is validated before any evaluator work. Explicit cohorts require
zero initialization retries and exactly the strategy's initial slot count;
there is no random replacement of a failed initial pose. `None` preserves
the existing initialization behavior for normal callers.

The cohort uses the existing versioned RNG derivation, a root anchor drawn
uniformly inside the declared box, Haar-distributed rotation, and uniform
active torsions. A SHA-256 digest binds the typed poses, atom order, input
contents, and coordinate frame. The evaluator records the actual initial
local-solve inputs and checks them against that digest.

MC uses 16 chains and its native per-chain quota distribution. LGA uses a
population of 16 with local-search rate 1.0, so every initial/offspring solve
uses the common local optimizer. CSA uses a bank of 16. Other policy
parameters stay at the current library defaults. The complete resolved
native configurations are recorded in each run, including LGA operators
and CSA's cutoff schedule. This compares these complete implementations;
it does not isolate selection/replacement from their different mutation,
crossover, scheduling, and retention choices.

## Effort, cancellation, and failure accounting

An independent counter counts every attempted backend joint evaluation,
including failed backend calls. The counter is separate from the search
controller's native accounting. A guard prevents calls beyond the cap.
Controller discrepancies and unused quota remain explicit in the results.
MC's partitioned quotas can leave unused work; equal caps are therefore
not automatically equal achieved work.

In time mode, a monotonic deadline begins immediately before
`run_strategy`. It is checked before backend calls and sets the existing
cancellation flag. An in-flight evaluation and native finalization may
finish after the deadline; measured overshoot is reported. Requests denied
by the guard are distinct from backend errors. Interrupted initialization,
local failures, a safety-cap stop, and native termination reasons remain
visible. A deadline cutting initialization does not cause the run to be
removed from the denominator.

CSA may accept fewer than 16 initial bank members because its diversity
rule merges nearby successful outcomes. Native initialized/failed slot
counts are therefore not sufficient to diagnose numerical failures.
Observed starts, actual local work, backend errors and local failures are
reported separately.

## Output quality and scientific scope

The common output-only observer collects every eligible finite, box-feasible
local outcome, including proposals later rejected by the native policy.
It applies one objective sort and greedy 2 A graph-based clustering rule
with K=9. This pool never feeds back into the native search. Each strategy's
original output is also evaluated separately. Common observer capture IDs
are not native chain or proposal lineage.

Primary quality measures are Top-1 and best-of-Top-9 heavy-atom RMSD and
success at RMSD <=2 A, both in the fixed receptor frame with no alignment.
Report direct atom-order RMSD alongside the symmetry result. The latter
uses exhaustive automorphisms of the retained graph with element, formal
charge, isotope, aromatic bond context, XS type and retained attached-H
count labels. `fdmol-v1` does not provide complete stereochemical metadata;
this is **retained-graph symmetry**, not proof of full stereochemical
equivalence. Crystal atom serials are explicitly matched to retained atom
order. Crystal coordinates are used for post-search evaluation, not ranking.
The prepared ligand's internal geometry comes from these redocking fixtures.

The recorded geometry checks cover finite coordinates, unit quaternion,
reference bond-length drift <=1e-4 A, retained-atom nonbonded separation
>=0.5 A and all-atom box tolerance 1e-3 A. They are limited geometry checks,
not PoseBusters or a complete chemistry/stereochemistry validation. Results
are reported with and without this limited validity gate.

Energy comparisons use the same search objective within a complex/seed.
The standard reported Vina score uses a top-pose intramolecular reference
that can differ between outputs; averages of those reported scores are not
treated as an identical-offset cross-policy objective.

## Timing and resource boundaries

For equal-evaluation comparisons, the primary measurement is
`search_plus_selection_ms`: native search, including initialization and
native retention, plus common output selection. Search and common selection
are also available separately. Instrumentation and pool capture overhead
are included consistently. These are measurements of the instrumented
runner, not an uninstrumented production throughput claim.

For equal-time comparisons the deadline covers **search only**. Common
selection, quality calculation and serialization occur afterward and are
reported separately. This avoids charging reference-coordinate evaluation
against the scientific search allowance. Deadline overshoot is reported;
the result is not described as an exact end-to-end 500/2,000 ms latency.

Fixture loading, graph/reference construction and grid building are timed
separately. A prepared-task estimate can add setup and postprocessing to
search, but it excludes raw preparation, process startup, cohort/config
construction and output I/O. Setup amortized over this study's repeated
runs is not a production amortization assumption. Process-level wall time
and peak RSS, when recorded, apply to the entire experiment and are not
attributed to individual search policies.

No timed warm-up is silently discarded. Reuse of each prepared receptor
grid is explicit. No benchmark-specific CPU compilation or heavy analysis
is run concurrently with the measured process. Host model, software,
affinity, source revision, binary/source/input SHA-256 digests and complete
commands are recorded with the results. Shared-host scheduling and unknown
physical-core quota remain limitations.

## Validation and decisions

Before aggregation, require a completion record, the exact expected run
set, unique run IDs, correct candidate linkage, valid caps and matching
paired cohorts. Independently recompute candidate RMSDs and output summaries
from the saved coordinates. A partial artifact fails validation rather than
becoming a success-only sample. Keep search errors and missing output in
the denominator; missing RMSD is not a zero.

Summaries include actual work and failures, direct and retained-graph RMSD,
Top-1/Top-9 success, limited-validity success, per-complex results, native
versus common output and paired timing ratios. Equal-evaluation timing uses
the median of three repeats within a paired unit before aggregation. Avoid
pooling unmatched molecules or declaring confidence from timing replicates.

This pilot may nominate a next experiment. It cannot establish a broadly
best algorithm, validate GPU throughput, demonstrate RNA/DNA/solvation
support, select the final local optimizer, or authorize a default change.
Those questions retain their separate workstream gates. A matched-quality
time-to-target claim requires enough observed budget points and successful
targets; it must not be inferred from equal-cap speed alone.

## Reproduction

Build with the pinned Rust 1.85.1 toolchain:

```bash
cargo build --release --locked --offline -p fd-cli --example search_policy_bench
```

Use a new output path and an allowed CPU ID. Substitute the exact source
revision from the results manifest:

```bash
taskset -c 0 target/release/examples/search_policy_bench \
  --complexes 3ptb,1stp,1hsg,10gs --seeds 42,43,44 \
  --budgets 8192,32768 --local-evals 128 --repeats 3 --grid-threads 1 \
  --source-revision SOURCE_COMMIT --output equal_evaluations.jsonl

taskset -c 0 target/release/examples/search_policy_bench \
  --complexes 3ptb,1stp,1hsg,10gs --seeds 42,43,44 \
  --time-budgets-ms 500,2000 --time-eval-cap 4194304 \
  --local-evals 128 --repeats 3 --grid-threads 1 \
  --source-revision SOURCE_COMMIT --output equal_search_time.jsonl
```

The runner refuses to overwrite an existing output file. The comparison
script accepts plain or gzip-compressed JSONL. The measured report records
the exact validation/aggregation invocation and artifacts.


## Matched steric replica-exchange comparison

Selecting `rebh_r2_noswap` or `rebh_r2_swap` opts into the v3 protocol.
Both use four ladders with conditions λ = [1.0, 0.8, 0.6, 0.4] at a shared
temperature of 1.2 kcal/mol. The search objective adds
`(lambda - 1) * weighted_intermolecular_repulsion` to the reference result.
The repulsion grid uses the reference lattice and clamped interpolation.
The box penalty and every intramolecular term stay at their reference
values. Direct and grid scoring support Vina and Vinardo. This harness uses
the prepared Vina grid. On the smooth synthetic fixture at 0.125 Å spacing,
the test bounds direct/grid differences by 0.03 kcal/mol in energy and
0.3 per pose-gradient component. Each analytic gradient also agrees with
centered differences of its own objective within 1e-6 in the fixed chart.
The direct path rejects coincident centers. The grid's interpolant has
finite energy there and uses the existing cell-face and box-face rules.

The swap arm evaluates both destinations at the original poses and pays
for those joint calls out of the two slot quotas. Pair acceptance uses
the four energies, with its own deterministic RNG stream. Failed and denied
cross calls leave the original walkers and energies in place. Successful
swaps move search states. A hard local solve with a counted reference call
and the common geometry check qualifies soft output candidates.

All selected arms reserve floor(15% of the total cap) for the reference
stage. Soft candidates are deduplicated in the receptor frame and capped
at two per slot per eight-round epoch. They enter promotion in deterministic
slot round-robin order, ranked within each slot by soft energy and candidate
ID. Other arms select up to two geometrically eligible and distinct
reference candidates from each local-solve cohort, then refine in
round-robin cohort order. The same local solver and local cap apply.
The optional wall-clock deadline includes both stages. Report achieved
work, search and reference timings, and unused reserve.

```sh
cargo run --release --locked --offline -p fd-cli --example search_policy_bench -- \
  --arms mc,lga,csa,rebh_noswap,rebh_swap,rebh_r2_noswap,rebh_r2_swap \
  --complexes 3ptb --seeds 42 --budgets 4096 --local-evals 16 --repeats 2 \
  --output r2-smoke.jsonl
python3 benchmarks/search_policy_comparison.py r2-smoke.jsonl --markdown r2-smoke.md
```

For the temperature ladder, a cold-start walker needs at least 56 proposal
rounds for a cold→hot→cold passage with the alternating pair schedule.
A one-seed replay of the four fixtures at cap 32,768 and local cap 128
recorded accepted swaps with zero round trips. Extending 3ptb to cap
262,144 at the same seed and local cap yielded one round trip. Use edge
attempts, skips and accepts alongside round trips when comparing short
runs.

The [one-checkpoint MC restart protocol](mc_checkpoint_protocol.md) specifies
the separate hard-MC continuation, fresh, energy-bank and CSA-bank experiment.

## CPU steric search × hard-bank restart factorial

The experimental CPU benchmark crosses the exploration objective with the
checkpoint restart policy. Run factorial arms as a standalone panel with
fixed evaluation budgets. For the paired comparison, use all four selectors
in the same `--arms` argument.

| Cell | `--arms` selector | Exploration objective across ladder positions 0–3 | Restarts at the checkpoint |
| --- | --- | --- | --- |
| H0 | `factorial_h0` | Hard at every position (λ = 1.0) | Four fresh |
| H1 | `factorial_h1` | Hard at every position (λ = 1.0) | Two fresh, two from the hard bank when available |
| S0 | `factorial_s0` | λ = 1.0, 0.8, 0.6, 0.4 | Four fresh |
| S1 | `factorial_s1` | λ = 1.0, 0.8, 0.6, 0.4 | Two fresh, two from the hard bank when available |

All cells start from the same 16 ordered poses in four ladders of four slots
and run without replica exchange. The checkpoint follows the two-thirds
prefix of the per-slot exploration quotas. Only position zero in each
ladder (slots 0, 4, 8 and 12) can donate geometry-qualified minima to
the hard bank or contribute directly to output during exploration. At the
checkpoint H0 and S0 restart those four slots from the shared fresh-start
streams. H1 and S1 use those same streams for slots 0 and 4, and try the
hard bank for slots 8 and 12, falling back to the corresponding fresh
stream when a donor is unavailable. Fresh local solves consume the
recipient's remaining exploration quota.

Every cell reserves floor(15% of the total evaluation cap) for terminal
hard-reference solves. For the other 12 slots, eligible exploration
candidates can reach either output only after a hard-reference solve
qualifies them, even in H0 and H1. Promotion uses deterministic round-robin
slot order and selects by objective within each slot. Qualified results
join the position-zero minima for native and common output. Common output
uses objective-sorted retained-graph 2 Å clustering with K=9 and no energy
window.

Successful runs record `factorial_bank` with the cell, realized
`checkpoint_evals`, checkpoint bank size, bank and fresh restarts, bank
underfill, soft promotion and exchange counts, `promotion_budget`, and
search and promotion joint evaluations. The two stage counts sum to the
independently measured joint calls, with promotion bounded by its reserve.
Counted controller failures record `factorial_failure_work` with known
joint, energy-only and other evaluations and any unresolved or indeterminate
work, and set `counter_accounting_status` to
`factorial_failure_work_recorded`. Unresolved or indeterminate work prevents
equal-work validation. Both output selections use
`identity_scope=native_strategy_candidate_lineage` for factorial candidates
because the common observer retains the controller's candidate IDs.

The runner and analyzer retain the existing schema tags. The analyzer
validates the 16-start cohort and the exact `reference_stage` work
decomposition for factorial rows.
Before reporting the four paired contrasts, the analyzer requires matching
realized checkpoint evaluations within H0/H1 and within S0/S1 for each
complex, seed, cap and repeat. Report achieved work alongside the
comparisons since a fixed cap can leave unused quota. A gate smoke checks
execution and accounting on its fixture. Broader paired comparison and
held-out evidence remain
required for policy selection. [Implementation PR #174](https://github.com/eightmm/FerrumDock/pull/174)
