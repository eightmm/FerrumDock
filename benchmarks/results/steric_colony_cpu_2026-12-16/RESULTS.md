# Does colony ranking recover more first-place hits?

The primary ranking **lost 15 first-place hits** on the 82-target
development panel. Of 820 attempts, 14 changed from a miss to a hit
and 29 changed from a hit to a miss. The paired change was −1.83
percentage points (95% target bootstrap interval −4.27 to +0.24).
Eight targets gained hits across their ten seeds, 60 tied and 14 lost
hits. The first candidate changed in 232 attempts. Keep the current
ranking. The interval includes zero and the experiment gives no
evidence of a benefit.

## Fixed candidates

Use the [16 December CPU archive](../steric_selection_cpu_2026-12-16/RESULTS.md).
It contains 820 successful cooperative Vina opt00 searches at a cap of
32,768 joint evaluations and up to 50 published poses. All attempts
count. The analysis requires the complete pinned set and stops on a
missing or changed attempt. It cannot silently drop one or replace it.
The input table SHA-256 is
`72d72a7d23d7763343cf36682bdddc24d5bcfa1c2d419b75fca1a71c2cf2814c`.

The primary comparison was fixed before scoring. Take the first 20
published poses, or all available if fewer, from each search. Use only
the hard search objective and receptor-frame heavy-atom coordinates.
Each independent root contributes equal total mass, divided among its
distinct snapshots. Split the mass of an exact repeat within a root
again across its copies. For a pose i the statistic is

```text
−τ log Σⱼ wⱼ exp(−Eⱼ / τ − RMSD(i,j)² / (2σ²))
```

Lower ranks first. Include the pose itself. Use log-sum-exp, τ of 1.0
in empirical energy units and σ of 2 Å. Ties retain input order. This
is a ranking statistic for correlated search samples. It has no
equilibrium or binding free energy interpretation.

Verify all 820 bank hashes, check that every order is a permutation of
the input IDs at the requested depth, then join the reference coordinates.
A hit requires direct receptor-frame heavy-atom RMSD at most 2 Å. No
alignment or symmetry correction is applied. The first-hit rank of the
original order must match the published baseline. Resample the 82
ordered targets 10,000 times with seed 20261216, keeping all ten seeds
together per target. No held-out target enters this analysis.

## Results

Hits out of 820 use only the indicated pool. A dash indicates a depth
beyond the pool. The last column is median process CPU time in
microseconds per call to the Python scorer, including input checks
inside `rank`. It excludes disk I/O, trace validation, search and
labeling. These measurements used Python 3.12.3.

| Order | Top-1 | Top-3 | Top-9 | Top-20 | Top-50 | Gains | Losses | CPU µs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original | 284 | 356 | 394 | 408 | 415 | — | — | — |
| Roots, 20 | 269 | 331 | 390 | 408 | — | 14 | 29 | 765 |
| Uniform, 20 | 277 | 344 | 391 | 408 | — | 7 | 14 | 694 |
| Roots, 20, σ = 1 Å | 272 | 343 | 389 | 408 | — | 12 | 24 | 722 |
| Roots, 20, σ = 4 Å | 255 | 321 | 380 | 408 | — | 13 | 42 | 717 |
| Roots, 9 | 263 | 343 | 394 | — | — | 10 | 31 | 228 |
| Roots, 50 | 246 | 325 | 378 | 409 | 415 | 13 | 51 | 3,175 |

The five secondary arms are descriptive, with no multiple-testing
adjustment. None improved the Top-1 count. The last rank of each pool
must retain its original hit count since the candidates are identical.
The result is specific to already clustered output and this objective.
It cannot establish the effect of a denser pre-clustering bank,
different scores, physical validity checks or different search policies.

## Reproduction

From this directory check [the table](ranks.tsv), its checksum and
the original input table, then recompute all paired counts and intervals.

```sh
python3 -B analyze.py check
```

`first_hit` is the new first-hit rank, with zero for a miss.
`winner_rank` is the original rank of the new winner. `elapsed_ns`
is process CPU time for that call. The public check cannot regenerate
coordinates or timings. To replay scoring with the pinned private
traces and prepared panel, set `PRIVATE` to the directory containing
the target-seed folders, `TARGETS` to the prepared targets and
`OUT` to a new private file. Compare only non-timing fields.

```bash
python3 -B analyze.py run "$PRIVATE" "$TARGETS" "$OUT"
diff <(cut -f1-5 ranks.tsv) <(cut -f1-5 "$OUT")
```
