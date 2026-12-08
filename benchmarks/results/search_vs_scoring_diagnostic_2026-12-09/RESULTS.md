# Search versus scoring diagnostic

The original 24-target development comparison contributes all 1,440 attempts. The selected CPU probe matched the archived heavy-atom coordinate hashes for 15 original top-1 misses. Of those, 6 were search-consistent, 9 scoring/ranking-consistent, 0 local rescues, 0 ranking rescues and 0 ambiguous. The FerrumDock CPU subset had 6/10 search-consistent and 4/10 scoring/ranking-consistent misses. Vina high had 5/5 scoring/ranking-consistent misses. Missing poses leave the dominant failure mode and required effort to match Vina unresolved across the full development cohort.

The frozen sample takes the five lowest combined FerrumDock CPU low/high hit counts, breaking ties by higher Vina high hit count and then target identifier. It chooses the first shared seed where all three settings completed and missed at top-1. Each target contributes FerrumDock CPU 4 and 16 chains and Vina exhaustiveness 8. 1EPR was fifth before checking eligibility and had ten Vina-high timeouts, so 1H1P took its place. The selected targets were 10GS, 1ELB, 1H1P, 1K1I, 1TLP, each at seed 42. Original command failures and original top-1 hits retain their original labels. The original scalar archives omit coordinates, leaving 921 completed misses, including all CUDA misses, without comparable energies. [Original comparator](../external_comparator_2026-12-08/RESULTS.md)

The probe rebuilt FerrumDock from the original source revision and used the original pinned Vina executable. It checked each ordered heavy-atom pose hash and reused the prepared ligand topology with coordinates for all retained atoms supplied by the replay. The original archives did not hash hydrogen coordinates, so their historical identity remains unverified. No held-out structures were evaluated.

The common endpoint is the FerrumDock analytic direct Vina-form search objective, including intermolecular, variable intramolecular and box terms. Every retained pose and prepared crystal used CPU FP64 direct opt00 with a 128-evaluation local budget. This common minimization can move poses away from either engine’s original endpoint. The archive covers only the poses each engine returned. Prior direct crystal-pose evidence on four fixtures found maximum component differences of 0.0105 kcal/mol intermolecular, 0.0008 kcal/mol intramolecular and 0.0055 kcal/mol in the reported total against Vina 1.2.7. It does not establish equivalent search grids, gradients, optimizers or ranking on these targets. [Crystal-pose comparison](../../../docs/compatibility-and-validation.md#9-fd-00304-stored-vina-reference-comparison)

The repeated four-anchor probe observed maximum absolute differences of 0.0105, 0.0008 and 0.0055 kcal/mol for inter, intra and reported scores, respectively. The minimized prepared crystal pose was feasible and within 2 Å for 24/24 development targets. [Crystal and anchor scalar receipts](crystal_and_anchor.jsonl.xz)

Search-consistent misses require the minimized crystal pose to remain within 2 Å and have an objective more than 0.05 kcal/mol below that of the best minimized returned pose. If a wrong pose scores better by more than that band, the result is consistent with scoring or ranking under the common objective. This label takes precedence even when another returned pose is near-native. A top-1 local rescue means the original winner converges to within 2 Å. A ranking rescue is a remaining case with a lower-ranked hit before or after minimization. Crystal escape, numerical ties and infeasibility of the crystal or lowest-objective returned endpoint make the energy diagnosis ambiguous. Infeasible higher-objective ranks are recorded separately. Local minima under a finite common optimizer budget do not establish global minima. RMSD is direct receptor-frame heavy-atom RMSD.

The scoring/ranking cases with an original lower-ranked hit were 1H1P fd-cpu/low (1.349 Å), 1K1I vina/high (1.743 Å), 1TLP vina/high (1.755 Å).

| Engine / preset | Attempts | Original failures | Top-1 hits | Missing coords | Hash mismatch | Probe failure | Local rescue | Ranking rescue | Search | Scoring/ranking | Ambiguous |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fd-cpu / high | 240 | 0 | 79 | 156 | 0 | 0 | 0 | 0 | 3 | 2 | 0 |
| fd-cpu / low | 240 | 0 | 46 | 189 | 0 | 0 | 0 | 0 | 3 | 2 | 0 |
| fd-cuda / high | 240 | 0 | 78 | 162 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| fd-cuda / low | 240 | 0 | 43 | 197 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| vina / high | 240 | 21 | 124 | 90 | 0 | 0 | 0 | 0 | 0 | 5 | 0 |
| vina / low | 240 | 0 | 113 | 127 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

## Five lowest top-1 hit counts per setting

Targets are ordered by the original hit count over all ten seeds, then by target identifier.

| Engine / preset / target | Attempts | Original failures | Top-1 hits | Missing coords | Hash mismatch | Probe failure | Local rescue | Ranking rescue | Search | Scoring/ranking | Ambiguous |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fd-cpu / high / 10gs | 10 | 0 | 0 | 9 | 0 | 0 | 0 | 0 | 1 | 0 | 0 |
| fd-cpu / high / 1elb | 10 | 0 | 0 | 9 | 0 | 0 | 0 | 0 | 0 | 1 | 0 |
| fd-cpu / high / 1epr | 10 | 0 | 0 | 10 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| fd-cpu / high / 1h1p | 10 | 0 | 0 | 9 | 0 | 0 | 0 | 0 | 0 | 1 | 0 |
| fd-cpu / high / 1h1q | 10 | 0 | 0 | 10 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| fd-cpu / low / 10gs | 10 | 0 | 0 | 9 | 0 | 0 | 0 | 0 | 1 | 0 | 0 |
| fd-cpu / low / 1c86 | 10 | 0 | 0 | 10 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| fd-cpu / low / 1elb | 10 | 0 | 0 | 9 | 0 | 0 | 0 | 0 | 0 | 1 | 0 |
| fd-cpu / low / 1epr | 10 | 0 | 0 | 10 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| fd-cpu / low / 1etr | 10 | 0 | 0 | 10 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| fd-cuda / high / 1elb | 10 | 0 | 0 | 10 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| fd-cuda / high / 1epr | 10 | 0 | 0 | 10 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| fd-cuda / high / 1etr | 10 | 0 | 0 | 10 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| fd-cuda / high / 1h1p | 10 | 0 | 0 | 10 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| fd-cuda / high / 1h1q | 10 | 0 | 0 | 10 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| fd-cuda / low / 1c83 | 10 | 0 | 0 | 10 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| fd-cuda / low / 1c86 | 10 | 0 | 0 | 10 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| fd-cuda / low / 1elb | 10 | 0 | 0 | 10 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| fd-cuda / low / 1epr | 10 | 0 | 0 | 10 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| fd-cuda / low / 1etr | 10 | 0 | 0 | 10 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| vina / high / 10gs | 10 | 0 | 0 | 9 | 0 | 0 | 0 | 0 | 0 | 1 | 0 |
| vina / high / 1elb | 10 | 0 | 0 | 9 | 0 | 0 | 0 | 0 | 0 | 1 | 0 |
| vina / high / 1epr | 10 | 10 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| vina / high / 1h1p | 10 | 0 | 0 | 9 | 0 | 0 | 0 | 0 | 0 | 1 | 0 |
| vina / high / 1h1q | 10 | 0 | 0 | 10 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| vina / low / 10gs | 10 | 0 | 0 | 10 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| vina / low / 1elb | 10 | 0 | 0 | 10 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| vina / low / 1h1p | 10 | 0 | 0 | 10 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| vina / low / 1h1q | 10 | 0 | 0 | 10 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| vina / low / 1if7 | 10 | 0 | 0 | 10 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

## Objective gaps in the exact subset

Positive gaps above the 0.05 kcal/mol band use coordinate-verified feasible pairs whose minimized crystal remains within 2 Å. A positive gap can coexist with a returned near-native candidate, indicating a crystal energy gap even when search reached near-native geometry. The paired contrast uses shared target/seed, identical objective fingerprints, feasible endpoints and a minimized crystal within 2 Å at both FerrumDock CPU chain budgets.

| Engine / preset | Positive gaps | Min | Median | P90 | Max |
| --- | ---: | ---: | ---: | ---: | ---: |
| fd-cpu / high | 3 | 0.1596 | 1.4261 | 2.0672 | 2.0672 |
| fd-cpu / low | 3 | 0.4793 | 2.0672 | 2.2106 | 2.2106 |
| fd-cuda / high | 0 | Unavailable | Unavailable | Unavailable | Unavailable |
| fd-cuda / low | 0 | Unavailable | Unavailable | Unavailable | Unavailable |
| vina / high | 0 | Unavailable | Unavailable | Unavailable | Unavailable |
| vina / low | 0 | Unavailable | Unavailable | Unavailable | Unavailable |

Raw gap signs are retained independently of rescue categories and the ±0.05 kcal/mol band.

| Engine / preset | Negative | Zero | Positive |
| --- | ---: | ---: | ---: |
| fd-cpu / high | 2 | 0 | 3 |
| fd-cpu / low | 2 | 0 | 3 |
| vina / high | 5 | 0 | 0 |

| Target / seed | 4 chains gap | 16 chains gap | 16 minus 4 |
| --- | ---: | ---: | ---: |
| 10gs / 42 | 2.2106 | 1.4261 | -0.7845 |
| 1elb / 42 | -0.8341 | -2.5661 | -1.7320 |
| 1h1p / 42 | -1.0793 | -1.0793 | 0.0000 |
| 1k1i / 42 | 0.4793 | 0.1596 | -0.3197 |
| 1tlp / 42 | 2.0672 | 2.0672 | 0.0000 |

| Paired distribution (kcal/mol) | Min | Median | P90 | Max |
| --- | ---: | ---: | ---: | ---: |
| 4 chains | -1.0793 | 0.4793 | 2.2106 | 2.2106 |
| 16 chains | -2.5661 | 0.1596 | 2.0672 | 2.0672 |
| 16 minus 4 | -1.7320 | -0.3197 | 0.0000 | 0.0000 |

These 5 pairs are a selected sentinel comparison.

## Reproduction and evidence

From the repository root, set `PANEL_DIR` to the verified frozen panel directory. Use the included Slurm scripts on a compatible allocation. Lint both before submission and wait for successful build and measurement accounting before analysis.

```sh
DIAG=benchmarks/results/search_vs_scoring_diagnostic_2026-12-09
WORK=target/search-vs-scoring-diagnostic
mkdir -p "$WORK/slurm"
PYTHONDONTWRITEBYTECODE=1 python3 "$DIAG/analyze.py" --cohort > "$WORK/cohort.tsv"
oms slurm-lint "$DIAG/build.sbatch"
oms slurm-lint "$DIAG/measure.sbatch"
BUILD_JOB=$(sbatch --parsable "$DIAG/build.sbatch")
MEASURE_JOB=$(sbatch --parsable --dependency=afterok:"$BUILD_JOB" "$DIAG/measure.sbatch" "$BUILD_JOB" "$PANEL_DIR" "$WORK/cohort.tsv")
RAW="$WORK/measure-$MEASURE_JOB"
REPRO=$(mktemp -d "$WORK/repro-XXXXXX")
PYTHONDONTWRITEBYTECODE=1 python3 "$DIAG/analyze.py" --attempts-out "$REPRO/attempts.jsonl.xz" --results-out "$REPRO/RESULTS.md" "$RAW"/*.jsonl
```

Slurm array 2843 completed indices 0–2. Indices 3–4 stopped before docking when the launch evaluated a mutable analyzer during editing. Array 2848 ran those two indices using a precomputed cohort file. No measured attempts were repeated. The accounting and both source-stage receipts are recorded in the environment.

The compressed attempt table preserves every original key. The environment and checksums identify the reconstruction inputs and artifacts. [Attempt table](attempts.jsonl.xz) · [Environment](environment.json) · [SHA-256 manifest](SHA256SUMS)

- Original `measure-cpu/runs.jsonl.xz` SHA-256 `80788a0d54b360b19327e7273037eb94a2e28db2766d1ce140174ccd2ef947a7`.
- Original `measure-cuda/runs.jsonl.xz` SHA-256 `91d691d072dfe6bcca61dda89538571187175d24c8844758952b04a074cf269a`.
