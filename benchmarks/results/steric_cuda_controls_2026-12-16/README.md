# Resident CUDA control comparison

Use the executable that supports both `--benchmark-steric-control` modes.
An older #333 research binary lacks the current receipt. The comparison
rejects a lattice-only independent run and any device, PTX or input drift
it detects. Do this on one assigned visible CUDA device, in a private
output directory that does not exist yet.

```sh
python3 -B sweep.py --ferrumdock "$FD" --targets "$TARGETS" --device 0 --out "$PRIVATE"
```

The prepared panel v2 target directory must contain the files pinned in
[the panel manifest](../../panel_v2/manifest.json). The comparator
and all search processes use the current environment. A device ordinal
refers to the devices visible inside that allocation. Use the same host,
driver and visibility for all conditions. The Linux runner pins itself
and its children to the lowest logical CPU in its allowed set, records the
mask and verifies it before each launch. It restores its original affinity
on exit. This controls host CPU capacity. CUDA manifests omit host thread
counts, so internal thread counts can still vary. Keep artifacts private.

## Protocol fixed on 16 December 2026

Take the first two development targets per torsion stratum in the
panel's seeded order. Use seeds 42 and 43. Rotate the ten conditions by
three positions between successive targets and reverse the launch order
between seeds. Every condition occurs first and last at least once over
the 16 sequences. The eight offsets do not cover all ten rotations. At caps 16,384, 32,768 and
65,536, compare independent projected MC, cooperative MC with serial
hard promotion and cooperative MC with grouped hard promotion. Include
one independent 131,072 control. The 160 launches use Vina, opt00,
16 walkers, 128 local evaluations, 0.375 Å grid spacing, direct
receptor-frame RMSD, up to 50 modes and a 150 second timeout per launch.

The primary endpoint is paired Top-1 hit rate for grouped cooperative
minus independent search at 32,768. A hit requires direct RMSD at most
2 Å. The 95% interval uses 10,000 paired target resamples with both
seeds together, seed 20261216. All other comparisons are descriptive.
The sample is small and deliberately balances flexibility strata.
No held-out results inform this pilot.

## Reading the output

- `plan.json` records the panel, binary, requested work, host platform,
  CPU affinity, CUDA visibility and device identity. Keep device UUIDs
  and PCI addresses private. The runner checks the selected ordinal
  before and after the panel. Each receipt must match the initial name,
  driver API version and compute capability. The first receipt pins PTX
  for subsequent processes. A temporary substitution of an identical
  board between the two inventory checks can go undetected.
- `attempts.jsonl` is flushed after every completed or failed process.
  Keep failures and timeouts in all hit-rate denominators. Missing work
  counts distinguish unknown effort from a measured zero. A truncated
  panel cannot qualify. Exit 3 means the complete panel was recorded
  but the comparison was blocked. A collection error exits 1. Keep the
  evidence and rerun an authorized panel in a fresh directory, without
  selectively replacing failures. The same 150 s timeout applies even at
  131,072 evaluations. Its headroom at that cap is unmeasured.
- `summary.json` reports counts at each depth, including missing ranks,
  nearest-neighbor and pairwise diversity in the returned set, and
  a direct pose geometry check. Pairwise means omit outputs with fewer
  than two poses and report their sample size. The geometry check does
  not establish full chemical or clash validity.
- Check that serialized and grouped promotion agree on all three output
  hashes and scientific counters at every cap. On any mismatch or
  failure the script preserves the counts and stops before time matching.
  For each grouped arm, `attempts_with_grouped_promotion` counts runs
  with fewer promotion batches than solves after subtracting fresh
  restarts. Singleton batches are valid. If no run demonstrates actual
  grouping at any one cap, treat the primary counts as descriptive only.
  The runner blocks Pareto and time comparisons in that case.
- Among complete arms, retain the nondominated choices for higher Top-1
  count and lower median cold-process time. For each grouped arm select
  the nearest measured independent median, preferring lower caps on a
  tie. Report a paired result only within 10% of the grouped median.
  A median match does not impose a common per-target timeout or equal
  solve count.

The first process remains in every applicable statistic and is also
identified under `first_launch`. The summary checks launch order and
reports the median grid wall time, upload, kernel and validation readback
for each complete arm. `grid_unattributed_ms` is the median of the
per-run wall time minus these three intervals. The intervals use host
clocks and GPU events. The signed remainder can include setup, module
loading, allocation, synchronization and rounding. It does not isolate
compilation time. A new CLI process can reuse the driver cache.

Timing covers cold CLI processes through output publication, excluding
the comparator's validation. `hits_per_hour` is a rate from the sum of
these process times on one assigned GPU. Search and grid times come
from the native manifests. Warm resident latency, screening throughput,
device utilization, peak VRAM, and physical validity beyond the native
checks require separate measurements. Do not select a default from
this pilot.
