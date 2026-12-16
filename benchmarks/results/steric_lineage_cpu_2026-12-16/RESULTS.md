# Where the top CPU cooperative poses came from

On 16 December 2026, **687 of 820 first-ranked poses (83.78%)** descended
from a walker that started with softened intermolecular repulsion. The
pointwise 95% interval was 80.12% to 87.07%. Every eligible pose was scored
on the hard objective. Of those 687 winners, 419 were direct promotions
(111 checkpoint, 308 terminal) and 268 came from further hard search
after a bank restart. Counting only promotion events misses these 268.

The fixed recipe gives 12 of 16 initial slots to soft exploration.
Selection, restarts and shared ancestors also affect representation.
This fraction describes ancestry. It cannot establish the benefit of
softening or predict the result of dropping a group.

## Ancestry and success

Each row groups hard candidates by their original walker's repulsion
scale. The last column counts first-ranked poses with direct heavy-atom
RMSD at most 2 Å in the receptor frame, without alignment or symmetry
correction.

| Initial scale | Eligible hard candidates | Published poses | First place | First via bank | First within 2 Å |
|---:|---:|---:|---:|---:|---:|
| 1.0 | 59556 | 1788 | 133 | 79 | 64 |
| 0.8 | 15523 | 1885 | 191 | 78 | 65 |
| 0.6 | 15206 | 1864 | 257 | 98 | 90 |
| 0.4 | 15009 | 1843 | 239 | 92 | 65 |
| All | 105294 | 7380 | 820 | 347 | 284 |

The nine published poses shared at least one root in 773 of 820 runs.
Within a run there were 3 to 9 distinct published roots (median 7)
and 12 to 18 eligible roots (median 17). Roots identify independent
initializations. Multiple descendants can differ structurally. These
counts alone do not measure pose diversity or statistical independence.

All 820 attempts completed with nine modes. Direct hits were 284 at
Top-1, 356 at Top-3 and 394 at Top-9. In the [previous CPU comparison](../steric_cooperative_cpu_2026-12-15/RESULTS.md)
independent MC had 268 at Top-1 and the paired interval for the
cooperative difference included zero. This replay adds no new targets
or independent accuracy evidence.

## Measurement

The primary endpoint was the fraction of all 820 attempts with a soft
root at rank one. A failure or timeout contributes no win or hit. We
resampled the 82 development targets with replacement 10,000 times
(seed 20261216), keeping seeds 42 through 51 together. The bounds use
the 250th and 9,750th sorted proportions. Other counts are descriptive.
No held-out targets entered this analysis.

One CPU thread ran each Vina FP64 `steric-cooperative-v1` command with
opt00, a 0.375 Å grid, 16 walkers, a total cap of 32,768 joint evaluations,
128 per solve, nine modes and a 150 second timeout. The runs used
26,869,760 joint evaluations. The optional [audit](../../../docs/cli-and-artifacts.md#experimental-cpu-cooperative-docking)
observed eligible hard candidates before clustering, including candidates
that could be rejected by Metropolis. No coordinates of unpromoted soft
proposals were recorded. We used the reference pose only after docking.

The table lists each target and seed, its status, joint evaluations,
the first direct hit (zero for none), rank-one lineage and the eligible
and published counts. Root counts are distinct within each run. Bank
and fresh columns describe sources. Checkpoint and terminal columns
describe direct promotion events. These fields overlap the scale counts.

For a separate local cross-check we verified the 492 input file digests
and joined every successful trace to its manifest and scores. Both
prepared file locations changed in all 820 attempts relative to the
previous CPU study. Comparing by content, the recorded input hashes and
other input metadata matched. We also matched all 2,460 output files
by digest, direct RMSDs, pose order, energies and effort. This check
used retained private outputs beyond the public table. Timing with
diagnostics enabled is excluded from speed comparisons.

## Reproduction

The Linux x86-64 release binary came from the merged tree of #348
(`e802034d4f7430010f5a7b70b916689680a5dd57`, Rust 1.100.1).
Its SHA-256 was
`7f06fc7d4091b15e8d65aa7a80ca2fb8f74c6d321fd1fda12b23b54f208dd08a`.
Python 3.12.3 ran the analysis. The public [attempt table](by_target.tsv)
has SHA-256
`c69e72c122dc3430a4145e50d452187c22b96f73421997adfdf5f6a27f45229b`.

From this checkout, recompute the published summary without a GPU or
external structures. The optional path in `check FILE` verifies a copy
against the published checksum. Use `run` for a new measurement. It
reports the new summary before any comparison to the published table.

```sh
study=benchmarks/results/steric_lineage_cpu_2026-12-16
python3 -B "$study/replay.py" check
```

To repeat collection, use a release executable from the measured revision
and the prepared target directories matching the [panel manifest](../../panel_v2/manifest.json).
Supply an existing parent and a new output directory. Keep raw diagnostic
logs and local path metadata private.

```sh
python3 -B "$study/replay.py" run "$BINARY" "$TARGETS" "$OUTPUT"
cmp "$study/by_target.tsv" "$OUTPUT/by_target.tsv"
```

The public [earlier panel](../steric_cooperative_cpu_2026-12-15/by_target.tsv)
and [additional targets](../steric_cooperative_cpu_2026-12-15/extra_panel.tsv)
allow a separate check of all 820 first-hit ranks and 82 evaluation totals.
Some trace fields repeat producer state. Comparing them detects inconsistent
records but cannot independently validate how the controller derived them.

The run command preserves failed attempts and exits unsuccessfully on
an incomplete panel. A different executable may produce different search
trajectories. The findings apply to this CPU configuration. GPU lineage,
deeper outputs and any change to ranking require separate measurements.
