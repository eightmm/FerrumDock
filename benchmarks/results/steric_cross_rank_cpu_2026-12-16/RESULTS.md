# Direct Vina and Vinardo ranking on fixed cooperative poses

Measured on 2026-12-16. Keep the published ordering. With up to 20
candidates per attempt, direct Vinardo intermolecular ranking recovered
25 Top-1 hits and lost 32 relative to that ordering. Direct Vina
intermolecular ranking recovered 10 and lost 20. **Neither improved Top-1 on this development set.**

## Paired results

The primary comparison fixed before scoring was Vinardo minus Vina
intermolecular Top-1 within the first 20 published poses. Vinardo gained
24 hits and lost 21. The difference was **+0.37 percentage points**
with a target-clustered 95% interval of **−3.17 to +3.78**. Seven targets
improved, 67 tied and eight declined by number of successful seeds. The
interval is consistent with both benefit and harm. For instance, Vinardo
lost ten hits on `1x7j` and gained seven on `5auz`. These are net changes
over ten seeds per target.

Relative to the published ordering, the Top-1 change was −1.22 percentage
points for Vina inter (95% interval −3.54 to +0.61) and −0.85 for Vinardo
inter (−4.88 to +2.68). These exploratory intervals have no multiplicity
adjustment. The original search optimized poses on a Vina grid. Replacing
the published order with a direct intermolecular score changes both
the evaluation method and ranking criterion. This comparison cannot
isolate the effect of switching profiles or predict a new Vinardo search.

Counts below use all 820 attempts. A hit has ordered heavy-atom RMSD
at most 2 Å in the receptor frame without superposition. A zero in
[ranks.tsv](ranks.tsv) means no hit in the specified pool. The sum
uses the direct intermolecular and intramolecular terms of the same
profile. The ranking excludes penalties, torsion reporting transforms
and any additional minimization.

| Up to 20 poses | Top-1 | Top-3 | Top-9 | Top-20 |
| --- | ---: | ---: | ---: | ---: |
| Published cooperative Vina | 284 | 356 | 394 | 408 |
| Vina inter | 274 | 358 | 398 | 408 |
| Vinardo inter | 277 | 357 | 398 | 408 |
| Vina sum | 280 | 358 | 394 | 408 |
| Vinardo sum | 274 | 358 | 394 | 408 |

All attempts supplied nine candidates, 790 supplied 20 and 451 supplied
50. Retain all available ranks on short returns. With limits of 9 and
50 the four alternatives produced the same Top-1 counts as at 20.
All rankings recovered 394 at depth 9 in the 9-pose pool and 415 at
depth 50 in the 50-pose pool. Within each pool the last-rank recall
is an identity check. The 20-pose comparison covers 16,242 poses.
The full comparison covers 35,961 distinct attempt and candidate pairs.

## Scope and provenance

Use the [existing cooperative CPU archive](../steric_selection_cpu_2026-12-16/RESULTS.md).
The 82 development targets include all seeds 42 through 51. The original
search used opt00, 16 walkers, a 32,768 joint evaluation cap and a 0.375 Å
Vina grid. There were no missing or failed attempts. Exclude held-out
targets. Sample whole targets with replacement, keeping all ten seeds
together, in 10,000 draws with seed 20261216. Only the primary contrast
has a prespecified inferential role.

The [archive loader](../steric_colony_cpu_2026-12-16/analyze.py) reads
the [original attempts](../steric_selection_cpu_2026-12-16/attempts.tsv)
through `cases()`. It verifies the table digest and requires every target
and seed in panel order with successful status. Live replay matches the
search executable digest, each hard candidate bank digest and its size.
It checks prepared serials in order. The [Rust example](../../../crates/fd-chem/examples/steric_fixed_pool.rs)
reuses the FP64 direct evaluator with XS types and covalent exclusions
from the prepared inputs. It maps heavy sites to the frozen coordinates,
keeps the original site pairs and verifies that evaluation preserves the
coordinates. Hydrogen sites are inactive in these profiles. Sort within
each original prefix by increasing score and keep published order at ties.
The scorer receives the prepared target directory and opens the two
prepared molecules. Only the later label pass reads crystal coordinates,
after sealing energies and orders for every attempt. No docking defaults change.

The scoring run used Linux x86-64, Rust 1.100.1, LLVM 23.1.5 and the
release profile on base `bc59265b7360ee7da0e8a3cfae5d8b6756f64744`.

| Item | SHA-256 |
| --- | --- |
| Search executable | `1d9af5a30718bd5e535fc63728f50f5e7a8e8d36a150578473545e8636f1f4a5` |
| Search attempts table | `72d72a7d23d7763343cf36682bdddc24d5bcfa1c2d419b75fca1a71c2cf2814c` |
| Scorer source | `ebb9e627e4cb522b0dd2bff57b3ff401ce3cd2130910e542841822d89cf26c3e` |
| Scorer executable | `1ba8432f703bfc2c7f076fef76c5876e6b954395e1b22da2ecfdcbc09a897d62` |
| Energies and orders before labeling | `02e85dc7f92ee7f529767c2245ea56dccd722b2e90760edcccf2c63e8e2828a6` |

The complete collector took 39.91 seconds locally. It evaluated each
pose once per profile, then reused those scores at smaller depths.
Median accumulated scoring time for all available poses per attempt
was 11.37 ms for Vina and 10.50 ms for Vinardo. These timers include
copying coordinates, rebuilding kinematics and the direct evaluator,
and verifying coordinates. They exclude preparation, process startup,
transport, sorting and labeling. Vinardo recorded a shorter time on all
820 attempts. Vina ran first on every pose, so execution order could
explain the difference. This
experiment measures ranking on the captured CPU output only. GPU behavior,
new searches and independent held-out performance remain unmeasured.

## Reproduce

Check the published table from the repository root without private input.

```sh
result=benchmarks/results/steric_cross_rank_cpu_2026-12-16
sha256sum crates/fd-chem/examples/steric_fixed_pool.rs "$result/../steric_selection_cpu_2026-12-16/attempts.tsv"
python3 -B "$result/cross_rank.py" check
cargo +1.100.1 test -p fd-chem --example steric_fixed_pool --locked --offline
python3 -B -m unittest discover -s benchmarks/tests -p test_steric_cross_rank.py -v
```

For live replay, use the original private coordinate traces in
`$ATTEMPTS` and the corresponding prepared panel in `$TARGETS`.
Use a fresh output file and leave the published receipt unchanged.
The runner stops on missing data, altered identity, a failed process
or a 120-second per-target scoring timeout. Compare the printed order
digest and first-hit columns. Timings vary between runs.

```sh
cargo +1.100.1 build -p fd-chem --example steric_fixed_pool --release --locked --offline
python3 -B "$result/cross_rank.py" run target/release/examples/steric_fixed_pool \
  "$ATTEMPTS" "$TARGETS" "$PRIVATE/new-ranks.tsv"
```
