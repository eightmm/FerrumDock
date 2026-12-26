# Ordered resident search budget experiments

These are research settings, not new defaults. Frozen speed8 release `f3de50c6b470bfb7444e69cd609b41f8a6536b4ef8de04377e81c5592a14c55a`, sparse ordered PTX `86641d8c2bd9a145f02c0d225cb710fee58d3b9a6c4c6915c92824d874447cf7`. Linux x86_64, RTX PRO 6000 Blackwell Max-Q, FP32 Vina-form grid, ordered warp resident OPT-00, max inflight 16, output worker, nine requested modes. No GPU compiler or register limit changes.

Reproduction with prepared local data (run under the GPU serialization lock, use a fresh output directory per invocation). The panel requires the pinned RDKit environment for symmetry evaluation after the timed process. Library timings use the same 128 unique ligands as the earlier paired run; the common 3PTB receptor makes these timing-only comparisons.

```sh
py=data/local/chem-venv/bin/python
fd=data/local/speed8/final
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
$py benchmarks/resident_budget_sweep.py --binary $fd --panel data/local/panel_v2/targets --sweeps caps width depth matched --seeds 42 --out panel
$py benchmarks/resident_budget_sweep.py --binary $fd --library data/local/speed3/sample.json --sweeps caps width depth matched --seeds 42 --repeats 3 --out library
$py benchmarks/resident_budget_sweep.py --binary $fd --panel data/local/panel_v2/targets --policy-trial --seeds 42 43 --out policy
$py benchmarks/resident_budget_report.py panel/results.csv --quality
$py benchmarks/resident_budget_report.py library/results.csv
$py benchmarks/resident_budget_report.py policy/results.csv --quality
```

## Measured results

Seed 42: 1,936/1,936 panel and 6,144/6,144 library tasks completed. Each of the 2,048 library task/schedule pairs repeated three times with identical pose hashes and evaluation counts. Rates below are completed tasks / summed process wall, not inverse single-task latencies. The initial sweep ran the original harness without the later policy settings; the emitted symmetry method was RDKit chiral throughout.

| chains × steps × cap | panel Top-1 / Top-9 of 121 | panel wall s | 128-library ligands/s |
|---|---:|---:|---:|
|1024×15×128|76 / 104|22.75|31.06|
|1024×15×96|76 / 105|20.65|37.99|
|1024×15×64|77 / 104|18.50|49.84|
|1024×15×48|74 / 95|17.39|59.05|
|1024×15×32|62 / 86|16.34|70.43|
|1024×15×16|45 / 67|15.30|87.30|
|512×15×128|76 / 103|21.55|47.95|
|256×15×128|74 / 100|21.30|63.44|
|128×15×128|67 / 90|21.06|67.34|
|2048×15×128|77 / 105|30.28|17.71|
|1024×5×128|72 / 99|18.00|58.15|
|1024×10×128|75 / 101|20.34|40.39|
|1024×20×128|76 / 105|25.05|24.98|
|1024×30×128|76 / 104|29.61|18.26|
|512×30×128|76 / 104|27.67|30.08|
|768×20×128|76 / 105|24.46|31.06|

**Follow-up, `--sweeps confirm --seeds 43 44 45 46`:** 1,936/1,936 completed. The favorable seed-42 cap-64 result did not persist. Top-1/9 out of 484: control 311/422, cap 64 300/409, cap 96 301/422, half width at cap 128 306/412. Cap 64 reduced evaluations 986,204,778 → 502,344,609 and process wall 91.21 → 74.09 s. Its paired Top-1 difference was −2.27 pp [−5.17,+0.62], Top-9 −2.69 [−5.79,+0.62]. Half width lost Top-9 by 2.07 pp [−3.93,−0.41]. No equivalence claim or default change.

**Allocation and refinement, seeds 42–43:** 1,210/1,210 completed. Control 152/210 of 242; fixed 48 145/193; structure-based caps 148/208 with 233,234,076 vs 493,156,492 search evaluations and 37.75 vs 45.53 s. Adding top-nine direct minimization to fixed 48 cost 64,697 extra calls and returned 140/173; adding it to structure-based caps cost 81,538 extra calls and returned 148/184. This selection/refinement combination did not recover missing hits. These seeds overlap other experiments; do not add them as independent confirmation.

## Larger timing cohort

`--sweeps confirm --library data/local/speed8/slice.json --seeds 42 --repeats 2`: all 8,192 tasks completed on 1,024 distinct ligands. All 4,096 schedule/input pairs matched on pose hashes and evaluation counts between runs. Rates over combined wall: 1024×15×128 33.77/s, 1024×15×64 57.44/s (1.70×), 1024×15×96 42.25/s, 512×15×128 55.72/s. This is a common-receptor throughput measurement, not an accuracy panel or a 10k sustained result. No ten-step schedule was included in this comparison.

## Joint width/depth and cap screen

`--sweeps cross --seeds 42` completed 847/847 panel tasks and 2,688/2,688 library tasks (`--repeats 3`). All 896 library schedule/input combinations repeated with identical pose hashes and evaluation counts. The following rates apply only to the common-receptor 128-ligand library; hit counts are on separate target-specific panel runs.

| chains × steps × cap | library ligands/s | panel Top-1 / Top-9 of 121 | panel wall s |
|---|---:|---:|---:|
|1024×15×128|31.06|76 / 104|22.72|
|1024×15×64|49.82|77 / 104|18.50|
|512×15×64|70.44|73 / 100|17.74|
|768×15×64|58.15|78 / 102|18.15|
|1024×10×64|61.91|74 / 102|17.31|
|1024×20×64|41.70|77 / 101|19.65|
|768×20×64|49.84|76 / 102|19.30|

1024×10×64 reduced panel time most, while 512×15×64 maximized library throughput. The former had paired Top-1 and Top-9 differences of −1.65 pp each, with respective 95% intervals [−5.79,+2.48] and [−7.44,+4.13]. Neither interval rules out a meaningful loss. The earlier four-seed follow-up did **not** test either combination.

### Joint schedules, seeds 43–46

`--sweeps cross --seeds 43 44 45 46` completed 3,388/3,388. Each row pools 121 targets × four seeds. Control and 1024×15×64 repeat earlier conditions; do not double-count them. Intervals are target-paired percentage-point differences from control.

| chains × steps × cap | Top-1 / Top-9 | Top-1 Δ [95% CI] | Top-9 Δ [95% CI] | panel wall s |
|---|---:|---:|---:|---:|
|1024×15×128|311 / 422|reference|reference|90.98|
|1024×15×64|300 / 409|−2.27 [−5.17, +0.62]|−2.69 [−5.79, +0.62]|74.04|
|512×15×64|288 / 386|−4.75 [−8.26, −1.45]|−7.44 [−11.78, −3.31]|71.04|
|768×15×64|298 / 401|−2.69 [−5.58, +0.21]|−4.34 [−7.85, −0.83]|72.75|
|1024×10×64|297 / 397|−2.89 [−6.40, +0.62]|−5.17 [−8.88, −1.86]|69.35|
|1024×20×64|305 / 415|−1.24 [−3.93, +1.45]|−1.45 [−4.55, +1.65]|78.59|
|768×20×64|302 / 408|−1.86 [−4.75, +1.03]|−2.89 [−6.20, +0.41]|77.19|

The two combinations above 60/s on the 128-ligand library both lost Top-9 hits on follow-up. The 1024×20×64 arm had the smallest observed losses among reduced budgets here, not established noninferiority. Retain the control.

### Joint schedules, larger library

`--sweeps cross --library data/local/speed8/slice.json --seeds 42 --repeats 2`: 14,336/14,336 completed. All 7,168 schedule/input pairs reproduced pose hashes and evaluation counts. Completed tasks per summed process second on 1,024 unique ligands, alongside separate four-seed panel differences above:

| chains × steps × cap | ligands/s | panel Top-1 / Top-9 Δ pp |
|---|---:|---:|
|1024×15×128|33.75|reference|
|1024×15×64|57.36|−2.27 / −2.69|
|512×15×64|87.18|−4.75 / −7.44|
|768×15×64|69.19|−2.69 / −4.34|
|1024×10×64|73.43|−2.89 / −5.17|
|1024×20×64|47.18|−1.24 / −1.45|
|768×20×64|57.36|−1.86 / −2.89|

All three arms above 60/s lost Top-9 hits with paired intervals excluding zero. No matched-quality 60/s result or sustained 10k rate follows from this experiment.

## Interpretation

* The cap sweep changes both the iteration and evaluation limits. The width and depth sweeps vary one parameter at a time around 1024×15×128. The matched arms fix 15,360 requested proposals, **not** actual evaluations. This is not a Cartesian parameter grid. Each run uses a fresh process and retains setup, output and failures in elapsed time, with no warm-up removal. Repeats use deterministic schedule permutations.
* The policy trial compares fixed 48 with preassigned local caps 32/48/64/96 at 0–3/4–7/8–12/13+ prepared BRANCH records, separately with and without CPU FP64 direct minimization of up to nine promoted candidates. The direct cap follows the selected local cap; count direct calls separately. This is input-dependent allocation, not dynamic reallocation during MC or a new GPU kernel. No crystal-coordinate or output-score selection of budgets.
* Each panel task uses its own receptor and box; the 121 cases are a reused development panel, not a blind validation set. A hit requires receptor-frame heavy-atom RMSD ≤2 Å; report direct and RDKit chiral symmetry-aware hits separately, not PoseBusters validity. Failed trials are misses. Paired 95% percentile intervals resample targets 10,000 times retaining seeds together; multiple-arm exploration is not confirmatory testing.
* `frontier` denotes no other measured arm better on at least one of total process wall, Top-1 count and Top-9 count and no worse on the others. It does not establish equivalence, a fixed-time result or a deployment recommendation. Never pool the two timing populations.
