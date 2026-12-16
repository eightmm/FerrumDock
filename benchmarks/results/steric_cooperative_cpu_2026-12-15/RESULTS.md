# Steric cooperative MC on 82 development targets

On 2026-12-15 we compared two FerrumDock CPU search policies using Vina
scoring. At equal evaluation caps, cooperative v1 found **16 more Top-1 hits
in 820 paired trials**. The paired 95% interval covers a loss of 1.34 to
a gain of 5.24 percentage points. The cooperative search returned more
widely spaced poses and had **36% higher median process latency**.
Keep independent MC as the default. A benefit in accuracy remains uncertain.

## Pairs and outcomes

The primary endpoint was direct heavy-atom RMSD at rank 1 of at most
2.0 Å in receptor coordinates. A Top-K hit requires a qualifying pose in
the first K. No alignment or symmetry correction was applied. We included
every seed and would score failures and timeouts as misses. Both policies
completed all 820 attempts and wrote nine modes per attempt.

| Panel | Pairs | MC Top-1 | Cooperative Top-1 | MC Top-3 | Cooperative Top-3 | MC Top-9 | Cooperative Top-9 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original targets | 240 | 81 | 81 | 86 | 88 | 91 | 93 |
| Additional targets | 580 | 187 | 203 | 256 | 268 | 289 | 301 |
| All development targets | 820 | 268 | 284 | 342 | 356 | 380 | 394 |

| Endpoint | Cooperative gains | Losses | Change (pp) | Paired 95% CI (pp) |
|---|---:|---:|---:|---:|
| Top-1 | 93 | 77 | +1.95 | −1.34 to +5.24 |
| Top-3 | 105 | 91 | +1.71 | −1.46 to +5.00 |
| Top-9 | 109 | 95 | +1.71 | −1.71 to +5.12 |

The original 24 targets had 15 gains and 15 losses at rank 1. The
additional 58 had 78 gains and 62 losses. The [panel manifest](../../panel_v2/manifest.json)
defines the split. All targets here have `split=dev`. The 39 held-out
targets were excluded. The expanded analysis and secondary endpoints are
exploratory. Intervals are pointwise without multiplicity correction.

## Diversity of the nine returned poses

We matched heavy atoms by serial and checked identity in both outputs.
For each pose, nearest neighbor means the closest *other* pose in its
own output. We averaged across poses and then across seeds within target.
Pairwise distance uses all 36 unordered pairs. Scanning in rank order,
we kept a representative if its RMSD to every previous representative
was at least 2.0 Å. An arm-specific representative must also lie at least
2.0 Å from every pose in the other output for that target and seed.

| Mean per output | MC | Cooperative | Paired difference (95% CI) |
|---|---:|---:|---:|
| Nearest neighbor (Å) | 3.3415 | 3.4674 | +0.1259 (+0.0759 to +0.1780) |
| Pairwise RMSD (Å) | 6.3372 | 6.4733 | +0.1361 (+0.0704 to +0.2038) |
| Representatives | 9.0000 | 8.9988 | −0.0012 (−0.0037 to 0) |
| Arm-specific representatives | 5.1024 | 5.1720 | +0.0695 (+0.0317 to +0.1098) |

All 820 pairs qualified for this comparison. Both outputs already have
almost nine representatives at this threshold. Greater spacing does not
establish more near-native basins, physical validity or better ranking.
Top-10/20/50 recall and lineage-specific contributions are unmeasured.

## Latency and actual work

We pinned each process to one logical CPU outside the runner. The runner
requested one thread per prepared pair, alternated launch order and
used a 150 s timeout. Each policy used the same release binary, inputs
and boxes, seeds 42–51, Vina FP64, grid spacing 0.375 Å, opt00, 16 walkers,
128 local evaluations per solve and a joint cap of 32,768 per attempt.
The proposal ceiling was 2,048 steps per walker. The cap covered search
evaluations only. Cooperative v1 also built a separate repulsion grid.
Those build costs appear in wall time. It used four walkers at each of
λ = 1, 0.8, 0.6
and 0.4. Only hard-reference candidates could reach the final output.

| Observation | Independent MC | Cooperative v1 |
|---|---:|---:|
| Median process wall (s) | 2.2202 | 3.0208 |
| P95 process wall (s) | 3.8265 | 4.7286 |
| Median grid construction (ms) | 1,548.24 | 2,234.06 |
| Median search (ms) | 507.09 | 569.57 |
| Joint evaluations | 26,869,760 | 26,869,760 |
| Proposals completed | 310,825 | 323,579 |
| Local solves | 323,948 | 373,815 |
| Converged / truncated / failed | 9 / 323,906 / 33 | 0 / 373,779 / 36 |

Wall time covers the child process, excluding the runner's validation.
Stage medians need not sum to the wall median. P95 is the nearest rank.
Grid construction had the largest measured difference in stage medians.
These runs measure single-complex latency. They do not establish a
matched-time winner, cached screening throughput or CUDA performance.
The baseline used FerrumDock independent MC with Vina scoring. External
AutoDock Vina was outside this experiment.

Cooperative charges were 748,581 for initialization, 22,002,592 for
mutations, 88,287 for fresh restarts, 2,014,740 for checkpoint promotion
and 2,015,560 for terminal promotion. This sum uses the entire cap.
Evaluations in failed solves (2,590) are already included. The controller
attempted 321,939 mutations and 1,640 fresh restarts, installed 1,082
fresh restarts and 1,640 bank donors, and recorded no bank underfill.
At the checkpoint 16,526 of 18,548 promotions qualified. At termination
16,915 of 18,567 qualified. These totals do not identify which source
produced the final winner.

## Recompute from the tables

Read [by_target.tsv](by_target.tsv) followed by [extra_panel.tsv](extra_panel.tsv)
in file order. Keep the ten-character rank fields as text. In seed order
42–51, each digit gives the first qualifying rank, with 0 for a miss and
X reserved for a failed attempt. Evaluation counts sum the ten seeds.
Each comma-separated timing series follows the same seed order in
microseconds. [diversity.tsv](diversity.tsv) holds paired target means.

Run this from the repository root. For each draw, resample targets with
all ten seeds together. Use the same 10,000 draws and RNG seed for
each endpoint. The diversity analysis uses Python's `choices` sampler.
The accuracy helper uses repeated `randrange` calls.

```python
import csv
import random
from pathlib import Path
from statistics import mean, median
from benchmarks.run_external_panel import bootstrap_target_cluster_ci

root = Path("benchmarks/results/steric_cooperative_cpu_2026-12-15")
def read(name):
    with (root / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))

rows = read("by_target.tsv") + read("extra_panel.tsv")
assert len(rows) == len({r["target"] for r in rows}) == 82
for k in (1, 3, 9):
    hits = set("123456789"[:k])
    pairs = [[int(b in hits) - int(a in hits)
              for a, b in zip(r["mc_first_hit_ranks"], r["sc_first_hit_ranks"])]
             for r in rows]
    changes = [x for row in pairs for x in row]
    assert len(changes) == 820
    ci = bootstrap_target_cluster_ci([(sum(row), 10) for row in pairs], 10000, 20261209)
    print(k, changes.count(1), changes.count(-1), mean(changes) * 100, ci)
for arm in ("mc", "sc"):
    us = sorted(int(v) for r in rows for v in r[arm + "_wall_us"].split(","))
    print(arm, median(us) / 1e6, us[778] / 1e6)
div = read("diversity.tsv")
assert [r["target"] for r in div] == [r["target"] for r in rows]
for m in ("mean_nearest_neighbor_rmsd", "mean_pairwise_rmsd",
          "representatives", "representatives_distinct_from_other"):
    delta = [float(r["sc_" + m]) - float(r["mc_" + m]) for r in div]
    rng = random.Random(20261209)
    draws = sorted(sum(rng.choices(delta, k=82)) / 82 for _ in range(10000))
    print(m, mean(delta), draws[249], draws[9749])
```

## Run identity and replication

This measurement used a development build based on
`90fc37b1bb026af8093cb61fb01aa1fd41007b19`. Tree IDs below identify
local source snapshots. They may be unavailable in a fresh clone.
The code above recomputes summary statistics from `diversity.tsv`.
Regenerating that table requires the raw poses, which are outside the
repository.

[pose_diversity.py](../../pose_diversity.py) computes the per-file measure
from two ordered `poses.pdbqt` outputs. From the repository root, pass the
MC file first and the SC file second.

```python
from pathlib import Path
from benchmarks.pose_diversity import pose_diversity

result = pose_diversity(Path("/path/to/mc/poses.pdbqt"), Path("/path/to/sc/poses.pdbqt"))
```

Key `a` is the first file (MC) and key `b` is the second (SC). The metric is
the direct receptor-frame heavy-atom RMSD with no alignment, symmetry or
fitting. Two poses count as distinct at 2.0 Å inclusive (distance ≥ 2.0 Å).
Both files must supply at least nine modes and only the first nine enter.
To aggregate, run each seed pair that meets that requirement, average the
eligible seeds within a target, then weight each target equally. Report the
target and seed denominators. Do not substitute poses from other seeds or
pad shorter runs.

The runner shipped with this report also records terminal runs without a
valid pose. The measured runner predates that change, so the file digest
below identifies the measured version. All runs here produced poses.
Do not attribute these timings to a later merge or a different build.

| Artifact | Identity |
|---|---|
| Rust 1.100.1 release source tree | `a4ba66e60a073ca66ac34d4e3bff3929dbabe66e` |
| Binary patch against base, SHA-256 | `ab57f4b0715f55df45d7438bbc982431370af0dc220e2a3e10020f8cf982f9b0` |
| Executable SHA-256 | `ade16aae41491277543f7cb015a66cde86a117dde838c3d4d8e6f8841db24cf8` |
| compare_engines.py tree | `4edf8aea06a06bc9c17708ac4fcf63b68a237222` |
| compare_engines.py SHA-256 | `54eb7f92d58013fb585dfc27f052dc84bd563e204c32b4977275cf3032c655b1` |
| pose_diversity.py SHA-256 | `c1d437224ae8aac0f6240e1381964ab15c62cddf5b3f15c5304b139a3a1f6bfd` |
| Panel v2 manifest SHA-256 | `1e3efe273d3f11529335f95a720cebcac003a24024434ccb36332d29017624cb` |
| Original 24 report SHA-256 | `442df689ba6e8441890d5d40756cb77305802e5a050e076dfe6f00ec6fe2e51a` |
| Additional 58 report SHA-256 | `7f0a1cac557dc6182b9b7fbdbf75632ab18d639d200991b32aa52e9ce4303564` |

All 492 input file hashes matched the panel manifest. For all 1,640
processes the retained manifest and pose digests matched the runner
report. An earlier run on the original targets produced the same pose
digests, metrics, effort and completion statuses. We counted it only once.
Raw outputs stay local.

For a new run with the paired runner, use a fresh output root, a release
binary and the verified local panel v2 files. Pin the process to one
available logical CPU, set `CUDA_VISIBLE_DEVICES` empty and run the
following after the table-reading block. Keep new timings separate.

```python
import sys
from benchmarks import compare_engines as bench

bench.FIXTURES = Path("data/local/panel_v2/targets").resolve()
for name in ("by_target", "extra_panel"):
    ids = [row["target"] for row in read(name + ".tsv")]
    sys.argv = ["compare_engines.py", "--ferrumdock", "target/release/ferrumdock",
                "--out", "data/local/new-sc08/" + name, "--cases", *ids,
                "--seeds", *map(str, range(42, 52)), "--fd-backend", "cpu",
                "--fd-steric-comparison-cap", "32768", "--fd-local-evals", "128",
                "--modes", "9", "--timeout", "150"]
    if bench.main() != 0:
        raise SystemExit("Inspect the failed attempts retained in report.json")
```
