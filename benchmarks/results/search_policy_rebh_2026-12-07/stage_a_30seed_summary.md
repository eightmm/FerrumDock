# Stage A Rerun at Scale (4 Anchor Fixtures x 5 Arms x 30 Seeds, Equal-Evaluations 32,768)

- **Analysis Role:** `DESCRIPTIVE_STAGE_A_30SEED (n=4 fixtures; descriptive/variance only)`
- **Inference Unit:** Target (`n = 4` independent targets; `30` seeds per cell = `600` total runs across 5 arms)
- **Primary Endpoint:** Direct receptor-frame Top-1 RMSD `<= 2.0 Å` success rate (with failures retained in denominator)
- **Revision / Protocol:** `fd7fed5e0071cce2c9dba4f98e644cae312e28f7`, equal-evaluation cap `32768`, `--local-evals 128`, `16` starts
- **Ties handling:** Exact sign test excludes exact zero ties from `n_nz` (`wins/ties/losses` shown). Primary Wilcoxon uses `zero_method="wilcox"` (drops exact zero differences, assigns midranks to nonzero ties); `zero_method="pratt"` reported alongside as sensitivity.

## 1. Per-Arm Summary Across Targets

| Arm | Direct Top-1 `<=2 Å` (95% Boot CI) | Graph Top-1 `<=2 Å` | Direct Top-9 `<=2 Å` | Graph Top-9 `<=2 Å` | Mean Med Best E (kcal/mol) | Mean Seed Top-1 Var | Mean Search+Sel ms | Fails / Runs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `mc` | 51.67% ([8.33%, 95.00%]) | 52.50% | 55.00% | 57.50% | -12.150 | 0.0626 | 439.4 | 0 / 120 |
| `lga` | 50.83% ([5.00%, 96.67%]) | 50.83% | 61.67% | 62.50% | -12.420 | 0.0399 | 534.7 | 0 / 120 |
| `csa` | 55.00% ([11.67%, 98.33%]) | 56.67% | 60.83% | 63.33% | -12.440 | 0.0603 | 427.3 | 0 / 120 |
| `rebh_noswap` | 50.83% ([6.67%, 95.00%]) | 50.83% | 55.00% | 55.00% | -12.153 | 0.0543 | 437.0 | 0 / 120 |
| `rebh_swap` | 50.00% ([5.00%, 95.00%]) | 50.00% | 55.83% | 55.83% | -12.165 | 0.0477 | 434.9 | 0 / 120 |
- `rebh_swap` exchange counters: `accepted/attempted = 961 / 1330` (72.26%), total `walker_round_trips = 0`.
- `rebh_noswap` exchange counters: `accepted/attempted = 0 / 0` (n/a), total `walker_round_trips = 0`.

## 2. Pre-Declared Primary Comparisons (Target-Level Paired Inference, Holm-Corrected across 4 Primary Pairs)

### 2A. Primary Endpoint: Direct Top-1 `<= 2.0 Å` Success Rate Difference

| Comparison (A - B) | Mean Δ | 95% Boot CI (`B=10k`) | W / T / L | Sign `p` (Holm `p`) | Wilcoxon `p` (Holm `p`) | Pratt `p` | MDE 80% (`α=0.05` / `0.0125`) |
| --- | ---: | ---: | :---: | ---: | ---: | ---: | ---: |
| `rebh_swap - rebh_noswap` | -0.83 pp | [-3.33, +1.67] pp | 1 / 1 / 2 | 1 (1) | 1 (1) | 1 | 6.6 / 10.2 pp |
| `rebh_swap - mc` | -1.67 pp | [-3.33, +1.67] pp | 1 / 0 / 3 | 0.625 (1) | 0.5 (1) | 0.5 | 6.9 / 10.6 pp |
| `csa - mc` | +3.33 pp | [+3.33, +3.33] pp | 4 / 0 / 0 | 0.125 (0.5) | 0.125 (0.5) | 0.125 | 0.0 / 0.0 pp |
| `csa - lga` | +4.17 pp | [+1.67, +6.67] pp | 3 / 1 / 0 | 0.25 (0.75) | 0.25 (0.75) | 0.25 | 6.6 / 10.2 pp |

### 2B. Secondary Target-Level Endpoints on the 4 Primary Pairs (Median Best Energy & Retained-Graph Top-1)

| Comparison (A - B) | Δ Med Best E (kcal/mol, 95% CI) | Energy W/T/L | Energy Sign / Wilc `p` (Holm) | Δ Graph Top-1 (95% CI) | Graph Wilc `p` (Holm) |
| --- | ---: | :---: | ---: | ---: | ---: |
| `rebh_swap - rebh_noswap` | -0.011 ([-0.047, +0.020]) | 3 / 0 / 1 | 0.625 / 0.625 (1) | -0.83 pp ([-3.33, +1.67]) | 1 (1) |
| `rebh_swap - mc` | -0.015 ([-0.101, +0.073]) | 3 / 0 / 1 | 0.625 / 0.625 (1) | -2.50 pp ([-5.83, +1.67]) | 0.5 (1) |
| `csa - mc` | -0.290 ([-0.556, -0.025]) | 4 / 0 / 0 | 0.125 / 0.125 (0.5) | +4.17 pp ([+0.83, +8.33]) | 0.25 (1) |
| `csa - lga` | -0.021 ([-0.251, +0.159]) | 1 / 0 / 3 | 0.625 / 0.875 (1) | +5.83 pp ([+1.67, +10.83]) | 0.25 (1) |

## 3. Exploratory Pairwise Comparisons (Uncorrected, Not Primary)

| Comparison (A - B) | Direct Top-1 Δ (95% CI) | W/T/L | Sign `p` / Wilc `p` | Δ Med Best E (kcal/mol) | Energy Wilc `p` |
| --- | ---: | :---: | ---: | ---: | ---: |
| `lga - mc` | -0.83 pp ([-3.33, +1.67]) | 1 / 1 / 2 | 1 / 0.75 | -0.270 | 0.125 |
| `rebh_noswap - mc` | -0.83 pp ([-2.50, +0.00]) | 0 / 3 / 1 | 1 / 1 | -0.003 | 1 |
| `rebh_noswap - lga` | +0.00 pp ([-2.50, +2.50]) | 1 / 2 / 1 | 1 / 1 | +0.267 | 0.125 |
| `rebh_noswap - csa` | -4.17 pp ([-5.83, -3.33]) | 0 / 0 / 4 | 0.125 / 0.125 | +0.287 | 0.125 |
| `rebh_swap - lga` | -0.83 pp ([-2.50, +0.00]) | 0 / 3 / 1 | 1 / 1 | +0.255 | 0.125 |
| `rebh_swap - csa` | -5.00 pp ([-6.67, -1.67]) | 0 / 1 / 3 | 0.25 / 0.25 | +0.276 | 0.125 |

## 5. Per-Target Breakdown & Seed-to-Seed Variance

| Target | Torsions / Pocket | Direct Top-1 (`mc` / `lga` / `csa` / `noswap` / `swap`) | Seed SD (`mc`/`csa`/`swap`) | Med Best E (`mc`/`csa`/`swap`) |
| --- | --- | --- | --- | --- |
| `10gs` | 16 | 3% / 0% / 7% / 0% / 0% | 0.18 / 0.25 / 0.00 | -14.01 / -14.59 / -13.90 |
| `1hsg` | 14 | 13% / 10% / 17% / 13% / 10% | 0.35 / 0.38 / 0.31 | -17.96 / -18.50 / -18.10 |
| `1stp` | 6 | 97% / 97% / 100% / 97% / 93% | 0.18 / 0.00 / 0.25 | -10.30 / -10.35 / -10.33 |
| `3ptb` | 1 | 93% / 97% / 97% / 93% / 97% | 0.25 / 0.18 / 0.18 | -6.32 / -6.32 / -6.32 |
