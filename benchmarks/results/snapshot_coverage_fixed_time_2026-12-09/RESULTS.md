# Resident CUDA Monte Carlo snapshot coverage and fixed-work deadline control

The snapshot diagnostic used 73 previously observed-ingress misses and 73 frozen controls from the same development panel. Valid traces record eligible current and best chain states at each synchronized proposal boundary, alongside the unchanged coarse stream and selector. The timing control used all 24 development targets and seeds 42–51, 240 planned attempts per arm. Held-out cases were untouched.

## Snapshot coverage

| Cohort | Parity-verified traces / planned | Fine near-native / planned | Fine near-native / verified | Missing | Other unusable |
| --- | ---: | ---: | ---: | ---: | ---: |
| Previously absent from exposed ingress | 73/73 | 21/73 | 21/73 | 0 | 0 |
| All controls | 73/73 | 73/73 | 73/73 | 0 | 0 |
| Same-target controls | 23/23 | 23/23 | 23/23 | 0 | 0 |
| Same-seed controls | 50/50 | 50/50 | 50/50 | 0 | 0 |
| Unmatched fallback controls | 0/0 | 0/0 | n/a | 0 | 0 |

Receipt statuses: success 146.
Case statuses: success 73.
Control statuses: success 73.
Most common near-native boundaries among verified prior misses, counted once per attempt and boundary: step 30: 9, step 12: 7, step 18: 6, step 22: 6, step 23: 6. A single attempt may contribute at multiple boundaries.
Of 21 recovered cases, 20 had a hit outside the original boundaries at steps 1, 2 and 30, and 9 had a hit at an original boundary. These groups overlap in 8 cases. 1 cases were observed only at original boundaries, including 1 seen only at step 30.
Step 30 had 9 recovered cases. The fine observer also exposes eligible current states at existing boundaries. The observed recoveries cannot all be attributed to narrower chunks.
Raw final-boundary role audit verified 9/9 cases with a step-30 hit. The raw events contained 11 current-state and 0 best-state near-native observations. In 9 verified cases, every step-30 near-native observation was a current state.
73/73 case–control pairs had both traces verified. Fine hits in both: 21, case only: 0, control only: 52, neither: 0.
The control selection is target-matched where possible, then seed-matched where possible. The controls mix prior ingress and selection outcomes and serve as a coverage check. The counts do not estimate prevalence.
Archived control outcomes: final_depth 10, retained 58, rolling_merge 5.
Exposure claims require exact archived ranked-coordinate SHA and effort, native RMSD parity and unchanged coarse ingress. Distances use receptor-frame direct heavy-atom RMSD ≤ 2 Å. A rejected proposal can still appear as an updated chain best. Rejected non-best trials and intermediate local minimizer poses remain unobserved. Timing parity was outside the snapshot comparison, and the deadline runs had tracing off.

## Fixed-work outcomes at the Vina e8 command deadline

The deadline is 22.774 s, the exact archived Vina 1.2.7 exhaustiveness-8 median over all 240 observed command durations including timeouts. The monotonic command boundary is child launch through observed exit or kill, including grid preparation and native output, and excludes offline RMSD verification. CUDA runs use 3,840 requested proposals, nine modes and a 128-evaluation local cap. The work counts are native completed proposal receipts, separate from initialization and local evaluation totals.

| Arm | Valid by deadline / 240 | Timeout | Late | Failed or invalid | Missing | Top-1 / 240 [95% CI %] | Top-9 / 240 [95% CI %] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| c256-s15 | 240/240 | 0 | 0 | 0 | 0 | 116/240 [30.0, 67.5] | 149/240 [44.6, 78.8] |
| c64-s60 | 240/240 | 0 | 0 | 0 | 0 | 125/240 [33.8, 70.8] | 151/240 [45.8, 79.2] |
| c128-s30 | 240/240 | 0 | 0 | 0 | 0 | 120/240 [32.1, 68.8] | 147/240 [43.8, 78.3] |
| vina-e8 | 120/240 | 21 | 99 | 0 | 0 | 84/240 [17.5, 53.8] | 86/240 [18.8, 54.2] |

All failures, late commands and missing records contribute zero hits to the planned denominator. Intervals resample whole development targets with all ten seed keys using 10,000 percentile bootstrap draws and seed 20261209. The same draws are used for paired differences in percentage points.

| CUDA arm | Actual count known / 240 | Actual median [min, max] | Within ±5% of nominal / known | Within ±5% of paired c128-s30 / comparable |
| --- | ---: | ---: | ---: | ---: |
| c256-s15 | 240/240 | 3780 [3405, 3840] | 219/240 | 240/240 |
| c64-s60 | 240/240 | 3780 [3360, 3840] | 224/240 | 240/240 |
| c128-s30 | 240/240 | 3780 [3420, 3840] | 219/240 | 240/240 |

| CUDA arm | Total objective evaluations median [min, max] | Command median for timely results (s) | Native search median for timely results (s) |
| --- | ---: | ---: | ---: |
| c256-s15 | 510600 [462517, 519952] (n=240) | 0.673 (n=240) | 0.247 (n=240) |
| c64-s60 | 484758 [425262, 495484] (n=240) | 1.275 (n=240) | 0.840 (n=240) |
| c128-s30 | 494190 [442245, 503412] (n=240) | 0.864 (n=240) | 0.441 (n=240) |

Objective evaluation totals include initialization and local search when a manifest attests them. Search time is the native manifest's search stage. Command timing includes the rest of the process.
The strict three-way check matched 239/240 planned keys (239/240 keys with all three timely results). It requires the highest and lowest actual proposal counts to differ by at most 5% of the lowest count.

| Contrast | Top-1 Δ pp [95% CI] | Top-9 Δ pp [95% CI] |
| --- | ---: | ---: |
| c256-s15 − c64-s60 (all 240 pairs) | -3.8 [-8.8, 0.0] | -0.8 [-3.3, 2.1] |
| c256-s15 − c64-s60 (strict three-way timely subset, 239 pairs) | -3.8 [-8.8, 0.0] | -0.8 [-3.4, 2.1] |
| c256-s15 − c128-s30 (all 240 pairs) | -1.7 [-4.6, 0.4] | +0.8 [-1.7, 4.2] |
| c256-s15 − c128-s30 (reference-matched timely subset, 240 pairs) | -1.7 [-4.6, 0.4] | +0.8 [-1.7, 4.2] |
| c64-s60 − c128-s30 (all 240 pairs) | +2.1 [-0.8, 5.0] | +1.7 [-2.9, 6.7] |
| c64-s60 − c128-s30 (reference-matched timely subset, 240 pairs) | +2.1 [-0.8, 5.0] | +1.7 [-2.9, 6.7] |
| c256-s15 − vina-e8 (all 240 pairs) | +13.3 [4.2, 24.6] | +26.2 [12.5, 40.8] |
| c64-s60 − vina-e8 (all 240 pairs) | +17.1 [6.7, 29.6] | +27.1 [14.2, 40.8] |
| c128-s30 − vina-e8 (all 240 pairs) | +15.0 [5.0, 27.1] | +25.4 [11.7, 40.4] |

Against original #152 c128-s30, 240/240 available ranked heavy-coordinate hashes and 240/240 available full effort ledgers matched. Both matched for 240/240 planned pairs. Missing or invalid receipts cannot establish parity.
The matched subset is conditioned on timely valid outputs in both arms and actual effort within ±5% of the paired c128-s30 count. It is a sensitivity analysis. The Vina comparison uses a historical time landmark with distinct compute and search work. It does not establish matched-quality speedup. The natural commands have fixed proposal settings and an external deadline. They do not adapt their search to consume the deadline.

## Conclusion

1. Fine snapshots found an eligible near-native in 21 of 73 prior misses. Another 52 had verified fine observations without a hit, and 0 were unusable.
2. A verified recovered state establishes an observation limitation for that attempt. An absent fine state leaves rejected non-best trials and unsampled minimizer trajectories unresolved.
3. The separate #154 replay attributed five observed misses to rolling merges and 15 to rank beyond nine. This diagnostic kept that selector unchanged.
4. Top-nine hits by the deadline were c256-s15 149/240, c64-s60 151/240, c128-s30 147/240, vina-e8 86/240. See the paired intervals and actual proposal counts for the scope of these comparisons.
5. First test feasible current-state candidates from the already-returned final snapshot in an opt-in second bank, with default selection unchanged and no additional kernel launch. An extra step-12 checkpoint is a secondary coverage experiment.

## Reproduction

Both launchers use one pinned host CPU and one assigned RTX 5070 Ti per shard, with up to two concurrent shards per launch. Actual CPU allocation and GPU model, driver and binding are retained per available shard in [environment.json](environment.json). The cohort is deterministic and its checksummed input and generated selection are recorded there. The generated cohort SHA-256 is `94c9f756eb41a0fca55cce5b2db9580a8b3b3626b64a6134b027a3a0192df868`.
[Snapshot launcher](snapshot.sbatch) · [Fixed-deadline launcher](fixed-time.sbatch) · [Analyzer](analyze.py) · [Scalar attempts](attempts.jsonl.xz) · [Checksums](SHA256SUMS)

```sh
SUITE=benchmarks/results/snapshot_coverage_fixed_time_2026-12-09
python3 -B "$SUITE/prepare.py" --out "$COHORT"
sbatch "$SUITE/snapshot.sbatch" "$PANEL" "$BUILD" "$SNAPSHOT_RAW" "$SOURCE_SEAL" "$COHORT" "$BUILD_SEAL"
sbatch "$SUITE/fixed-time.sbatch" "$PANEL" "$BINARY" "$FIXED_RAW" "$SOURCE_SEAL" "$BINARY_SEAL"
# After both arrays finish:
python3 -B "$SUITE/analyze.py" --snapshot-private "$SNAPSHOT_RAW" --fixed-private "$FIXED_RAW" --panel-root "$PANEL" --out-dir "$OUT"
```
