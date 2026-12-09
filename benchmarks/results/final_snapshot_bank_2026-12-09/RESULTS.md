# Final-snapshot current-state bank admission

Paired CUDA resident Monte Carlo runs used 24 frozen development targets and seeds 42–51. Both arms requested 128 chains × 30 proposals, Vina, OPT00, 128 local evaluations and nine output modes. The baseline used default admission. The experimental arm admitted feasible current states from the already-returned final snapshot. Held-out targets were untouched.

## Quality and failures

| Arm | Success / 240 | Timeout | Failure | Invalid | Missing |
| --- | ---: | ---: | ---: | ---: | ---: |
| baseline | 240/240 | 0 | 0 | 0 | 0 |
| admit | 240/240 | 0 | 0 | 0 | 0 |

| Endpoint | Baseline hits | Admission hits | Gains / losses | Paired Δ pp [95% CI] |
| --- | ---: | ---: | ---: | ---: |
| Top-1 | 120/240 | 120/240 | 0 / 0 | +0.00 [+0.00, +0.00] |
| Top-3 | 132/240 | 133/240 | 2 / 1 | +0.42 [-1.25, +2.50] |
| Top-9 | 147/240 | 153/240 | 6 / 0 | +2.50 [+0.00, +5.83] |

A hit means direct receptor-frame heavy-atom RMSD ≤ 2 Å among the first k returned poses. All planned keys stay in the quality denominator, including command and receipt failures. Intervals resample the 24 targets with all ten paired seeds, with 10,000 draws and seed 20261209.

## Rank and effort parity

Per-rank heavy-coordinate hashes differed in 99/240 valid same-binary pairs. The baseline rank-one hash changed rank or disappeared in 0 pairs.
Final-snapshot admissions ranked first in 0/240 pairs, including 0 with a changed rank-one coordinate hash. For those admitted rank-one pairs, 0 were near-native, and Top-1 gained 0 hits and lost 0 hits. The baseline winner remained at a lower rank in 0 and was absent in 0.
First differences by rank and by selected source are recorded in the scalar archive. First-difference sources: admitted 99.
Unmodified manifest effort objects matched in 240/240 comparable pairs. Counted search fields matched in 240/240. The second comparison excludes only the count of written modes. Full-object mismatches are reported separately.
CUDA manifest batch counts matched in 240/240 valid pairs. Both arms reported the original three batches in 240/240 pairs.
Current baseline agreed with #156 ranked coordinate hashes in 240/240 comparable attempts (240/240 compared).
Current baseline agreed with #156 requested/completed proposals and total evaluations in 240/240 comparable attempts (240/240 compared).
Current baseline agreed with #152 full historical baseline effort in 240/240 comparable attempts (240/240 compared).

Among #156’s nine prior misses with a verified near-native final-current observation, 9/9 had a valid pair here. A near-native from the newly admitted candidates was retained in 4/9 and ranked first in 0/9. This subset links attempt keys. It does not establish exact pose identity with the individual observations in #156.

## Command wall time

Timing covers each plain docking command through observed process exit. It includes native output and excludes offline RMSD calculation. The timed admission command includes one scalar lineage receipt on stderr. The first pair in each shard includes exposure to cold OS or CUDA JIT caches. No extra calibration commands ran. Deltas pair commands within the same target and seed. Positive values mean admission took longer.

| Paired subset | Pairs | Baseline median (s) | Admission median (s) | Median paired Δ (s) |
| --- | ---: | ---: | ---: | ---: |
| All valid timed pairs | 240 | 0.9190 | 0.8954 | +0.00005 |
| Baseline ran first | 120 | 0.9188 | 0.8700 | +0.00017 |
| Admission ran first | 120 | 0.9191 | 0.9199 | +0.00003 |
| Excluding first pair per shard | 216 | 0.8709 | 0.8718 | +0.00005 |

The median paired command delta has a target-clustered 95% interval of [-0.0001, +0.0003] s over valid pairs. Each bootstrap draw carries the available paired deltas in each resampled target block.

## Conclusion

1. Admission changed Top-1 by +0.00 percentage points [+0.00, +0.00], with 0 gains and 0 losses.
2. Rank-one coordinates matched on every paired attempt. Effects outside this development cohort remain unmeasured.
3. Admitted current states ranked first in 0 valid pairs. The rank and timing tables describe this development configuration.
4. Keep the option diagnostic and preserve default admission pending sufficient independent validation.
5. If deeper candidate recovery warrants follow-up, use a frozen held-out comparison with separate Top-1, Top-9 and timing gates.

## Reproduction

Use the sealed development inputs, paired runner receipts and environment records for the same binary. [Paired launcher](final-bank.sbatch) · [Worker](final_bank_worker.py) · [Analyzer](analyze.py) · [Scalar attempts](attempts.jsonl.xz) · [Environment](environment.json) · [Checksums](SHA256SUMS)

```sh
SUITE=benchmarks/results/final_snapshot_bank_2026-12-09
sbatch "$SUITE/final-bank.sbatch" "$PANEL" "$BINARY" "$RAW" "$SOURCE_SEAL" "$BINARY_SEAL"
build_args=()
if [ -n "${BUILD_ENV:-}" ]; then build_args=(--build-environment "$BUILD_ENV"); fi
python3 -B "$SUITE/analyze.py" --private "$RAW" --out-dir "$OUT" "${build_args[@]}"
```
