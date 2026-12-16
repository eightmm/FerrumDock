# How often did deeper CPU output recover a close pose?

On 2026-12-16 we requested 50 poses from each FerrumDock CPU policy on
82 development targets. Within the first 20 poses actually returned,
independent MC had 403 hits and steric cooperative v1 (SC) had 408 in
820 paired attempts. The paired difference was **+0.61 percentage points**
with a 95% interval from −3.29 to +4.63. This leaves the accuracy advantage
uncertain. Keep independent MC as the default.

## Success across all attempts

A hit requires direct heavy-atom RMSD at most 2.0 Å to the reference
in the receptor frame, without alignment or symmetry correction.
The runner's graph permutations omit stereochemistry checks and provide
only a diagnostic. No validated symmetry metric was available in this run.

The primary endpoint was the change in success through rank 20. We used
the first `min(K, returned)` poses and counted failures and timeouts
as misses. No attempt failed. We never filled missing ranks.

| K | MC hits | SC hits | SC gains / losses | SC − MC in percentage points [95% interval] |
|---:|---:|---:|---:|---:|
| 1 | 268 | 284 | 93 / 77 | +1.95 [−1.22, +5.37] |
| 3 | 342 | 356 | 105 / 91 | +1.71 [−1.46, +5.12] |
| 9 | 380 | 394 | 109 / 95 | +1.71 [−1.59, +5.24] |
| 10 | 384 | 397 | 111 / 98 | +1.59 [−1.71, +5.00] |
| **20** | **403** | **408** | **109 / 104** | **+0.61 [−3.29, +4.63]** |
| 50 | 406 | 415 | 110 / 101 | +1.10 [−2.68, +5.00] |

Ranks 10–20 contributed the first hit in 23 MC and 14 SC attempts.
Ranks 21–50 added another 3 MC and 7 SC hits. A gain means only SC hit
for the same target and seed. A loss means only MC hit.

The [target bootstrap](../../run_external_panel.py) resampled 82 targets
in each of 10,000 draws with all ten paired seeds together. We used
lexicographic target order and RNG seed 20261216. The intervals are pointwise.
Other cutoffs are exploratory. The [nine-mode study](../steric_cooperative_cpu_2026-12-15/RESULTS.md)
used a different target order and bootstrap seed. It shares these inputs
and contributes no independent observations.

## Which pairs supplied all K poses?

MC returned 40,269 poses (20–50 per attempt) and SC returned 35,961
(10–50). The median was 50 in each arm. The table below conditions
on **both** outputs reaching K. The subset changes at 20 and 50,
so comparing rates across those rows would also compare different targets.

| K | MC at depth | SC at depth | Pairs at depth | Targets | MC hits in pairs | SC hits in pairs |
|---:|---:|---:|---:|---:|---:|---:|
| 10 | 820 | 820 | 820 | 82 | 384 | 397 |
| 20 | 820 | 790 | 790 | 81 | 373 | 378 |
| 50 | 769 | 451 | 451 | 62 | 130 | 148 |

All 30 pairs excluded from the depth-20 row had already succeeded in
both arms by rank 20. At 50 the missing ranks matter more. MC supplied
fewer than 50 poses in 51 attempts and had a hit in all 51. SC supplied
fewer than 50 poses in 369 attempts and had no hit in 102 of them.
We cannot infer what extra poses would have contributed. The search
archive itself was outside this measurement.

## Diversity of the first 20 poses

The [diversity helper](../../pose_diversity.py) reads heavy atoms from
the saved PDBQT coordinates. It checks atom identity across the files.
We averaged each statistic over the 790 complete pairs, weighting each
pair equally. Distances use the same receptor frame and fixed atom order.

| Mean per output | MC | SC |
|---|---:|---:|
| Nearest other pose (Å) | 2.972 | 3.189 |
| Distance across the 190 unordered pairs (Å) | 6.818 | 7.155 |
| Representatives | 20.000 | 19.997 |
| Representatives distinct from the other policy | 12.422 | 12.572 |

In rank order, a pose represents a new group if its distance to every
previous representative is at least 2 Å. A representative counts as
distinct from the other policy if all 20 poses from that policy are
at least 2 Å away. SC outputs were more spread out on average in this
subset. These descriptive means cannot tell us how many basins the
search explored or which extra poses would help a downstream scorer.

## Run identity and checks

We ran the CPU release from `e802034d4f7430010f5a7b70b916689680a5dd57`
with Rust 1.100.1 and Python 3.12.3. The executable SHA-256 was
`7f06fc7d4091b15e8d65aa7a80ca2fb8f74c6d321fd1fda12b23b54f208dd08a`.
The [panel manifest](../../panel_v2/manifest.json) and [runner](../../compare_engines.py)
are pinned by the hashes below.

- Panel SHA-256 `1e3efe273d3f11529335f95a720cebcac003a24024434ccb36332d29017624cb`
- Runner SHA-256 `1e017fd60e115f727d4ee604421171a82767d069bd7f8b8a587bd4d920eea5c7`

Both policies used Vina, opt00, 16 walkers, 0.375 Å grid spacing, one CPU
thread, a local cap of 128 and a joint cap of 32,768 evaluations per attempt.
Each consumed 26,869,760 evaluations. We alternated which arm ran first
by seed and allowed 150 seconds per process. The study compares output at
equal evaluation caps. It supplies no GPU, matched-time or held-out evidence.

The earlier nine-mode study used a different release executable, SHA-256
`ade16aae41491277543f7cb015a66cde86a117dde838c3d4d8e6f8841db24cf8`,
from a local source snapshot based on `90fc37b1bb026af8093cb61fb01aa1fd41007b19`.
The earlier report records its patch and runner identity.

We checked 492 input files and compared all 1,640 commands with those
nine-mode receipts. Prepared input paths moved. Their content hashes and
identities matched. The requested mode count changed the configuration hash
as expected. We recomputed all 3,280 configuration hashes. For every
attempt the first nine pose records, parsed PDBQT coordinates and scores,
per-pose metrics and evaluation counts matched the earlier run. These are
local receipt checks. The public table alone cannot verify raw coordinates.

## Recompute

From the repository root, run
`python3 -B benchmarks/results/steric_depth_cpu_2026-12-16/verify.py`.
It checks the bytes of [attempts.tsv](attempts.tsv) against
[SHA256SUMS](SHA256SUMS), which covers just this table.
Each row pairs one target and seed. A hit rank of 0 indicates no hit.
Missing diversity values mean that one or both outputs fell short of 20.

To repeat the experiment with a provisioned panel, set `FD` to the absolute
path of the release binary, `TARGETS` to the prepared target directory and
`REPORTS` to a fresh output directory. Run the following from the repository
root. This runs 1,640 CPU commands. Keep the original report paths for
receipt validation.

```sh
set -euo pipefail
set -o noclobber
mkdir -- "$REPORTS"
python3 -B - "$FD" "$TARGETS" "$REPORTS" <<'PY'
from pathlib import Path
import json, sys
from benchmarks import compare_engines as runner

exe, inputs, output = (Path(s).resolve() for s in sys.argv[1:])
runner.FIXTURES = inputs
cases = json.loads(Path("benchmarks/panel_v2/manifest.json").read_bytes())["targets"]
for t in sorted(k for k, c in cases.items() if c["split"] == "dev"):
    sys.argv = ["compare_engines.py", "--ferrumdock", str(exe),
                "--out", str(output / t), "--cases", t, "--seeds", *map(str, range(42, 52)),
                "--fd-backend", "cpu", "--fd-steric-comparison-cap", "32768",
                "--fd-local-evals", "128", "--modes", "50", "--timeout", "150"]
    if runner.main():
        print("Inspect failed commands for", t, file=sys.stderr)
PY
study=benchmarks/results/steric_depth_cpu_2026-12-16
python3 -B "$study/verify.py" --recover "$REPORTS" "$TARGETS" "$(sha256sum "$FD" | cut -c1-64)" > "$REPORTS/attempts.tsv"
cmp "$study/attempts.tsv" "$REPORTS/attempts.tsv"
```

Recovery independently recomputes the pose metrics and paired diversity
from the retained outputs. A different build can change trajectories.
Keep a differing table for investigation. Raw structures and paths stay local.
