# Cooperative Hamiltonian exchange — CPU development pilot

Working tree based on `ea330151`, Linux x86_64, Rust 1.100.1. The frozen
`search_policy_bench` executable SHA-256 was
`d7c306c0c939f88b519211403b620f4ff1b0241411ca43bec81d1d2bca91ed8e`.
After a Clippy-only iteration change (`as_chunks_mut`), v1 manifest guard
and test updates, a rebuild reproduced common/native metrics, accounting and
bank diagnostics on 10gs, 1lpz and 3ptb seed 42 (15/15 runs). The `dock`
CLI defaults and CUDA policies were not changed.

## Design

All 82 `dev` targets in `benchmarks/panel_v2/manifest.json`, seeds 42–46,
one run per cell and seed, no dropped rows. Use identical 16-pose cohorts,
Vina grids, opt00, 128 evaluations per solve, 32,768 joint calls maximum,
15% hard promotion reserve. Pairs of adjacent slots exchange under the
[CPU research policy](../../../docs/search-and-pose-spec.md#cooperative-replica-exchange-cpu-research-only).
Each started cross call consumes one unit of the destination exploration quota.
No acceptance-rate, temperature or lambda adaptation. The benchmark includes
the S1 terminal-promotion control, but estimates exchange effects versus v1.

Count the harness's `common_output.top1_valid_success_2a` and analogous
Top-9 flag: receptor-frame retained-graph RMSD ≤2 Å with the same pose passing
limited geometry checks. These are not PoseBusters joint hits. Direct RMSD
is also reported. No crystal pose is used as an oracle for selection. Intervals
are exploratory percentile bootstraps of target-paired differences, keeping
all five seeds together (10,000 resamples, Python `random.Random(42).choices`,
zero-based order statistics 250 and 9749). No correction for interval selection.

| Arm | Top-1 | Top-9 | Direct Top-1 | Accepted / attempted | Runs with an acceptance | Median search ms |
|---|---:|---:|---:|---:|---:|---:|
| S1 | 159 | 218 | 140 | 0/0 | 0 | 362.33 |
| v1 | 157 | 214 | 137 | 0/0 | 0 | 362.16 |
| RE/8 | 163 | 224 | 143 | 2937/4294 | 410 | 358.52 |
| RE/16 | 157 | 214 | 137 | 101/182 | 68 | 373.13 |
| RE/32 | 157 | 214 | 137 | 0/0 | 0 | 358.36 |

Each row covers 410 runs and 13,433,151 joint calls. `1lpz` seed 42 initialized
15 slots and spent 31,039 calls in every arm; all other runs spent the cap.
All 2,050 rows had status `ok`, matched initial cohorts and measured/controller
counts. RE/8 incurred 8,588 cross calls (490 invalid destinations); RE/16
incurred 364 (50 invalid). Invalid destinations do not swap. No RE/32 swap
was even attempted at this budget. Search times exclude grid construction
and final selection; v1 includes passive lineage tracking, RE arms do not.
Shared-host parallel runs do not establish a speedup.

RE/8 gained 23 and lost 17 Top-1 hits vs v1: +1.46 pp [−1.95, +4.88].
Top-9 gained 30 and lost 20: +2.44 pp [−1.22, +6.10]. Neither interval
excludes zero. The ≥13-torsion subgroup had only 3/80 vs 5/80 Top-1 hits.
Freeze RE/8 as the sole exchange arm for the PB2 pocket sensitivity experiment;
do not promote a default on this evidence.

## PB2 pocket sensitivity (RE/8 fixed after development)

Same frozen executable, seeds, budget, common output, limited geometry and
bootstrap. Use the 139 prepared `meeko_pocket_v1` targets, not only the 111
strict successes. All 2,085 receipts validated, 695 pairs with identical
actual calls across arms. `7PK0_BYC` seed 44 had partial initialization
and used 31,031 calls per arm; the rest used the cap. No dropped results.

| Arm | Top-1 / 695 | Top-9 / 695 | Direct Top-1 | Median search ms |
|---|---:|---:|---:|---:|
| S1 | 293 | 395 | 270 | 350.39 |
| v1 | 290 | 396 | 268 | 354.09 |
| RE/8 | 297 | 405 | 278 | 352.52 |

RE/8 accepted 4,366/7,124 attempts (1,162 invalid destination calls).
Top-1 vs v1: 26 gains, 19 losses, +1.01 pp [−1.01, +3.02]; Top-9:
34 gains, 25 losses, +1.29 pp [−0.72, +3.31]. Counting 169 preparation
failures across five seeds as misses gives 290 vs 297 and 396 vs 405 out of
1,540. The 111 strict-compatible targets contributed 246 vs 257 Top-1 hits;
the added 28 contributed 44 vs 40. For ≥13 torsions, 27 vs 29 of 125.
Subgroups are descriptive. This does not establish a general improvement,
a PB-valid joint endpoint, or a speed advantage. Keep RE research-only.

To replay, use the command below with the pocket arm's `targets_pocket_v1`
fixture directory, each prepared manifest ID, and only the first three arms.

## Stagnation gate follow-up

Repeat both panels with `--arms factorial_s1,steric-cooperative-v1,coop_re8,coop_stalled_re8`
and executable SHA-256 `3bb3d35a4424717735d4e40e02e79e32dd37e35b7065b42d8f3c48e002db4112`.
The [gate](../../../docs/search-and-pose-spec.md#stagnation-gated-re8) requires four stale
proposals on the harder side. All 4,420 receipts validated, with matched calls
and starts per target/seed. All 3,315 control rows reproduced previous outcomes,
bank diagnostics and accounting. The two partial initializations above persisted.

| Panel | Fixed → gated attempts | Top-1 | Top-9 | Direct Top-1 | Median search ms |
|---|---:|---:|---:|---:|---:|
| Dev, 410 | 4294 → 1365 | 163 → 162 | 224 → 218 | 143 → 145 | 340.45 → 344.08 |
| PB2 pocket, 695 | 7124 → 2306 | 297 → 292 | 405 → 401 | 278 → 270 | 301.10 → 297.84 |

Gated minus fixed Top-1 differences were −0.24 pp [−3.17, +2.68] and
−0.72 pp [−2.30, +0.86], respectively. PB2 counting every preparation failure
as a miss was 297 vs 292 of 1,540. The PB2 gate reclaimed 9,636 cross calls
out of 22,772,023 total calls; normal proposals increased by only 131. The
67.6% reduction in attempts is not a comparable reduction in search cost.
No demonstrated accuracy or consistent timing advantage; retain fixed RE/8
as the experimental comparator, not a production default.

## Replay

With the existing prepared inputs, build `cargo build -p fd-cli --example
search_policy_bench --release --locked --offline`. For each development ID
`$id` separately (eight concurrent processes here), run:

```sh
target/release/examples/search_policy_bench --fixtures data/local/panel_v2/targets \
  --complexes "$id" --seeds 42,43,44,45,46 --budgets 32768 --local-evals 128 \
  --repeats 1 --grid-threads 1 --output "$id.jsonl" \
  --arms factorial_s1,steric-cooperative-v1,coop_re8,coop_re16,coop_re32
python3 benchmarks/search_policy_comparison.py "$id.jsonl" --summary-json "$id.summary.json"
```

Use `validate_records(load_records(path)[0])` in `benchmarks/search_policy_comparison.py`
for every receipt before aggregation. Sum hits, not rounded rates.
