# FerrumDock Benchmark Panel v1 protocol addendum

Status: protocol addendum only (`fd-benchmark-panel-v1`); **no Panel v1 docking runs have been performed yet**.

This document extends [the CPU MC / LGA / CSA pilot protocol](../benchmarks/search_policy_protocol.md) from the 4-target pilot (`10gs`, `3ptb`, `1stp`, `1hsg`) to the 35-target stratified Benchmark Panel v1. See [the Panel v1 benchmark notes](../benchmarks/panel_v1/README.md) for local workspace layout and runner instructions.

## 1. Purpose and statistical unit

The 4-target pilot established paired accounting and output-clustering rules across `mc-chains-v1`, `lga-v1`, and `csa-v1`, but four complexes cannot support generalization across ligand flexibility, pocket burial, receptor stoichiometry, or metal-containing binding sites. Panel v1 scales that protocol to 35 prepared redocking targets so search policies and replica-exchange arms can be compared across a stratified, frozen benchmark without post-hoc target curation.

**The independent statistical unit is the target** ($N = 35$ total; $n = 24$ in `dev`, $n = 11$ in `held_out`). Individual runs, random seeds, and timing repeats are repeated measurements within a target and must never be pooled as independent samples in confidence intervals or hypothesis tests.

## 2. Pre-registered panel and split discipline

Panel v1 was constructed blindly from 270 pre-registered public RCSB PDB candidates in [benchmarks/panel_v1/manifest.json](../benchmarks/panel_v1/manifest.json) without running docking. Applying the written structural and chemical admissibility rules (resolution $\le 2.50\text{ \AA}$ except the anchor `1stp` at $2.60\text{ \AA}$, single model, no altlocs on kept chains/ligand/pocket HETATMs, no covalent ligand linkages or $< 2\text{ \AA}$ contacts, no missing pocket residues within $8\text{ \AA}$ or $\pm 2$ sequence residues, and no silent stripping of unsupported cofactors or metals) yielded 75 admissible complexes, from which 35 targets were selected by seeded SHA-256 rank (`ferrumdock-panel-v1-2026-12-07`, 235 exclusions).

| Stratification axis | Group | Total ($N=35$) | `dev` ($n=24$) | `held_out` ($n=11$) | Notes |
| --- | --- | ---: | ---: | ---: | --- |
| Anchors | Check-in pilot anchors | 4 | 4 | 0 | `10gs`, `3ptb`, `1stp`, `1hsg`; all assigned to `dev` |
| Active torsions | `0-2` | 5 | 3 | 2 | All 5 are 1-torsion rigid (`1e3g`, `1t5z`, `1xow`, `1xoz`, `3ptb`) |
| Active torsions | `3-6` | 10 | 7 | 3 | Stratum cap = 10 |
| Active torsions | `7-12` | 10 | 7 | 3 | Stratum cap = 10 |
| Active torsions | `13+` | 10 | 7 | 3 | Stratum cap = 10 |
| Pocket geometry | `buried` | 21 | 12 | 9 | $6\text{ \AA}$ burial fraction $\ge 0.80$ |
| Pocket geometry | `open` | 9 | 8 | 1 | Solvent-exposed pockets |
| Pocket geometry | `interface` | 5 | 4 | 1 | Multi-chain pocket contacts within $5\text{ \AA}$ |
| Chemical / site flags | Charged ligands | 5 | 4 | 1 | `formal_charge != 0` (`1elb`, `1elc`, `1epr`, `1etr`, `4er1`) |
| Chemical / site flags | Multi-chain receptors | 6 | 5 | 1 | `chain_count > 1` (`10gs`, `1hpx`, `1hsg`, `1jla`, `1odx`, `1stp`) |
| Chemical / site flags | Metal-adjacent sites | 4 | 2 | 2 | Catalytic `ZN` within $5\text{ \AA}$ (`1if7`, `1tlp`, `1uml`, `2ada`); `3ptb` also retains structural `CA` (5 retained-ion targets total) |

**Frozen split rule:** Hyperparameter selection, temperature-ladder tuning, and search-policy adjustments may use **only `dev`**. The `held_out` split contains zero anchors and must stay untouched until final evaluation; `held_out` outcomes may not inform tuning or arm design.

## 3. Experimental arms and run matrix

Panel v1 evaluates five experimental arms under a shared run-matrix contract:

- `mc`: native Monte Carlo chains (`mc-chains-v1` baseline)
- `lga`: Lamarckian Genetic Algorithm (`lga-v1`)
- `csa`: Conformational Space Annealing (`csa-v1`)
- `rebh_swap`: replica-exchange basin hopping with replica swaps enabled
- `rebh_noswap`: matched replica-exchange basin hopping control with swaps disabled

The `rebh_swap` and `rebh_noswap` arms are implemented and evaluated alongside the search-policy comparison using the same run-matrix, start-cohort, and accounting contract.

Run matrices are generated deterministically via [benchmarks/panel_v1/run_matrix.py](../benchmarks/panel_v1/run_matrix.py) (emitting schema `fd-benchmark-panel-v1-matrix-1` with exclusive file creation so existing matrices are never overwritten):

- `--arms`: subset or full set of `mc,lga,csa,rebh_swap,rebh_noswap`
- `--split`: `dev`, `held_out`, or `all`
- `--seeds`: comma-separated integer seeds; **at least 5 seeds per target are required** (default `42,43,44,45,46`)
- `--eval-caps`: equal-evaluation budgets (default `8192,32768`)
- `--time-caps-ms`: equal-wall-time budgets in milliseconds (default `500,2000`)
- `--repeats`: timing repeats per `(target, seed, budget, arm)` unit (default `1`)
- `--cpu-threads`: CPU thread cap per run (**hard cap `<= 12` CPU threads**, valid range `1..12`, default `8`)

Within each `(target, seed, budget, repeat)` cell, `run_matrix.py` rotates arm execution order deterministically by `shift = (t_idx + s_idx + b_idx + rep) % len(arms)` to prevent systematic host-state bias across arms.

```sh
python3 benchmarks/panel_v1/run_matrix.py \
  --manifest benchmarks/panel_v1/manifest.json \
  --data-dir data/local/panel_v1 \
  --split dev \
  --arms mc,lga,csa,rebh_swap,rebh_noswap \
  --seeds 42,43,44,45,46 \
  --eval-caps 8192,32768 \
  --time-caps-ms 500,2000 \
  --cpu-threads 8 \
  --out /tmp/panel_v1_dev_matrix.json
```

## 4. Metrics, aggregation, and effort accounting

### Pose quality

Report heavy-atom RMSD in the fixed receptor frame (no structural alignment) at threshold **$\le 2.0\text{ \AA}$** for both **Top-1** and **best-of-Top-9**, using BOTH:

1. **Retained-graph symmetry-aware RMSD** (matching the pilot's exhaustive retained-graph automorphism matching), and
2. **Direct atom-order RMSD**.

Consistent with [the output-quality rules in the pilot protocol](../benchmarks/search_policy_protocol.md#output-quality-and-scientific-scope), evaluate both the common output-only selection (`2\text{ \AA}` retained-graph clustering with `K=9`) and each arm's native output.

### Per-target aggregation, bootstrap uncertainty, and paired comparisons

1. **Per-target success rate:** For each `(arm, budget, target)`, compute the target-level success rate as the **mean across the $\ge 5$ seeds**. Failed, errored, timed-out, or missing-output seeds remain in the denominator as `0` (failure); never drop failed seeds from target denominators. When multiple timing repeats are present (`repeats > 1`), reduce repeats within each `(target, seed, budget, arm)` unit before computing the per-target mean so timing repeats never inflate effective sample size.
2. **Target-level uncertainty:** Compute nonparametric bootstrap confidence intervals **resampled over targets** (within the evaluated split or stratum), never over individual runs, seeds, or timing repeats.
3. **Paired comparisons vs `mc`:** Compute paired per-target differences (`arm - mc` on each target's seed-averaged success rate and summary metrics), aggregated across targets in the split and within each stratum.

### Stratum reporting

Every benchmark report must include per-stratum breakdown tables in addition to split-wide aggregates:

- Torsion flexibility: `0-2`, `3-6`, `7-12`, `13+`
- Pocket geometry: `buried`, `open`, `interface`
- Ligand charge: charged (`formal_charge != 0`) vs neutral (`formal_charge == 0`)
- Receptor chains: single-chain (`chain_count == 1`) vs multi-chain (`chain_count > 1`)
- Metal proximity: metal-adjacent (`ZN` within $5\text{ \AA}$) vs non-metal-adjacent (with structural `CA` in `3ptb` noted in retained-ion metadata)

### Latency, wall time, and effort accounting

Record **first-result latency**, **total wall time**, and **actual energy/gradient evaluation counts** separately under both **equal-evaluation caps** (`--eval-caps`) and **equal-wall-time caps** (`--time-caps-ms`). Preserve exact counts versus lower-bound and guard-denial work receipts in accordance with [WS24 G01](workstreams/24-native-population-search-and-ensemble.md#g01--exact-ledger-and-common-state-first-blocker), [G01-b CPU evidence](workstreams/24-native-population-search-and-ensemble.md#g01-b-cpu-evidence), and [the pilot accounting rules](../benchmarks/search_policy_protocol.md#effort-cancellation-and-failure-accounting). All failed, cancelled, and guard-denied runs remain in all reported denominators.

## 5. Artifact integrity and preparation provenance

Prepared target inputs live in untracked `data/local/panel_v1/` (`targets/` occupies ~14 MiB across the 35 targets; `raw/` caches downloaded RCSB PDB and CCD CIF inputs). Before running any matrix, verify every prepared file against `data/local/panel_v1/SHA256SUMS` and [benchmarks/panel_v1/manifest.json](../benchmarks/panel_v1/manifest.json) using [benchmarks/panel_v1/prepare_panel.py](../benchmarks/panel_v1/prepare_panel.py):

```sh
python3 benchmarks/panel_v1/prepare_panel.py --verify-only \
  --data-dir data/local/panel_v1 \
  --manifest benchmarks/panel_v1/manifest.json
```

Preparation provenance recorded in `manifest.json`:

- **Pinned isolated Python environment:** Python `3.12.16` with `rdkit==2026.9.3`, `meeko==0.8.0`, `scipy==1.18.1`, `gemmi==0.7.5`, `vina==1.2.7`, and `numpy==2.5.5`.
- **CLI verification:** Every target was validated at preparation time with `ferrumdock inspect-prepared` and `score-complex` (`ferrumdock_cli_sha256` recorded in `manifest.json`).
- **Related protocol documents:** [benchmarks/panel_v1/README.md](../benchmarks/panel_v1/README.md) and [benchmarks/search_policy_protocol.md](../benchmarks/search_policy_protocol.md).
