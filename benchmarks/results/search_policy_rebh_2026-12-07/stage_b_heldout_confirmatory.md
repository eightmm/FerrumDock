# Stage B Panel v1 Held-Out Confirmatory Split (11 Targets x 5 Arms x 20 Seeds, Equal-Evaluations 32,768)

- **Analysis Role:** `CONFIRMATORY_ONE_SHOT_HELD_OUT (frozen dev protocol applied once with zero retuning)`
- **Inference Unit:** Target (`n = 11` independent targets; `20` seeds per cell = `1100` total runs across 5 arms)
- **Primary Endpoint:** Direct receptor-frame Top-1 RMSD `<= 2.0 Å` success rate (with failures retained in denominator)
- **Revision / Protocol:** `fd7fed5e0071cce2c9dba4f98e644cae312e28f7`, equal-evaluation cap `32768`, `--local-evals 128`, `16` starts
- **Ties handling:** Exact sign test excludes exact zero ties from `n_nz` (`wins/ties/losses` shown). Primary Wilcoxon uses `zero_method="wilcox"` (drops exact zero differences, assigns midranks to nonzero ties); `zero_method="pratt"` reported alongside as sensitivity.

## 1. Per-Arm Summary Across Targets

| Arm | Direct Top-1 `<=2 Å` (95% Boot CI) | Graph Top-1 `<=2 Å` | Direct Top-9 `<=2 Å` | Graph Top-9 `<=2 Å` | Mean Med Best E (kcal/mol) | Mean Seed Top-1 Var | Mean Search+Sel ms | Fails / Runs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `mc` | 40.00% ([20.00%, 61.36%]) | 41.36% | 42.27% | 45.45% | -13.127 | 0.1225 | 759.2 | 0 / 220 |
| `lga` | 43.18% ([24.55%, 63.64%]) | 44.09% | 47.73% | 49.55% | -13.348 | 0.1395 | 1033.8 | 0 / 220 |
| `csa` | 42.73% ([24.09%, 62.27%]) | 43.18% | 45.91% | 49.09% | -13.519 | 0.1469 | 749.1 | 0 / 220 |
| `rebh_noswap` | 40.00% ([20.00%, 61.36%]) | 41.36% | 41.82% | 45.00% | -13.139 | 0.1234 | 760.9 | 0 / 220 |
| `rebh_swap` | 39.55% ([20.00%, 60.47%]) | 41.82% | 41.36% | 46.36% | -13.149 | 0.1266 | 757.9 | 0 / 220 |
- `rebh_swap` exchange counters: `accepted/attempted = 1879 / 2555` (73.54%), total `walker_round_trips = 0`.
- `rebh_noswap` exchange counters: `accepted/attempted = 0 / 0` (n/a), total `walker_round_trips = 0`.

## 2. Pre-Declared Primary Comparisons (Target-Level Paired Inference, Holm-Corrected across 4 Primary Pairs)

### 2A. Primary Endpoint: Direct Top-1 `<= 2.0 Å` Success Rate Difference

| Comparison (A - B) | Mean Δ | 95% Boot CI (`B=10k`) | W / T / L | Sign `p` (Holm `p`) | Wilcoxon `p` (Holm `p`) | Pratt `p` | MDE 80% (`α=0.05` / `0.0125`) |
| --- | ---: | ---: | :---: | ---: | ---: | ---: | ---: |
| `rebh_swap - rebh_noswap` | -0.45 pp | [-2.73, +1.82] pp | 2 / 7 / 2 | 1 (1) | 1 (1) | 1 | 3.9 / 4.9 pp |
| `rebh_swap - mc` | -0.45 pp | [-2.73, +1.82] pp | 2 / 7 / 2 | 1 (1) | 1 (1) | 1 | 3.9 / 4.9 pp |
| `csa - mc` | +2.73 pp | [-5.91, +11.82] pp | 4 / 3 / 4 | 1 (1) | 0.6172 (1) | 0.7578 | 15.0 / 18.9 pp |
| `csa - lga` | -0.45 pp | [-7.27, +7.73] pp | 2 / 4 / 5 | 0.4531 (1) | 0.7812 (1) | 0.4844 | 12.5 / 15.7 pp |

### 2B. Secondary Target-Level Endpoints on the 4 Primary Pairs (Median Best Energy & Retained-Graph Top-1)

| Comparison (A - B) | Δ Med Best E (kcal/mol, 95% CI) | Energy W/T/L | Energy Sign / Wilc `p` (Holm) | Δ Graph Top-1 (95% CI) | Graph Wilc `p` (Holm) |
| --- | ---: | :---: | ---: | ---: | ---: |
| `rebh_swap - rebh_noswap` | -0.010 ([-0.080, +0.054]) | 5 / 0 / 6 | 1 / 0.9658 (1) | +0.45 pp ([-2.73, +3.18]) | 0.875 (1) |
| `rebh_swap - mc` | -0.023 ([-0.130, +0.065]) | 5 / 0 / 6 | 1 / 0.9658 (1) | +0.45 pp ([-2.73, +3.18]) | 0.875 (1) |
| `csa - mc` | -0.392 ([-0.620, -0.171]) | 9 / 0 / 2 | 0.06543 / 0.01367 (0.05469) | +1.82 pp ([-7.73, +11.82]) | 0.9219 (1) |
| `csa - lga` | -0.171 ([-0.401, +0.003]) | 6 / 0 / 5 | 1 / 0.2783 (0.835) | -0.91 pp ([-8.64, +8.18]) | 0.9062 (1) |

## 3. Exploratory Pairwise Comparisons (Uncorrected, Not Primary)

| Comparison (A - B) | Direct Top-1 Δ (95% CI) | W/T/L | Sign `p` / Wilc `p` | Δ Med Best E (kcal/mol) | Energy Wilc `p` |
| --- | ---: | :---: | ---: | ---: | ---: |
| `lga - mc` | +3.18 pp ([-4.55, +11.82]) | 4 / 4 / 3 | 1 / 0.7969 | -0.222 | 0.006836 |
| `rebh_noswap - mc` | +0.00 pp ([-1.82, +1.82]) | 2 / 7 / 2 | 1 / 1 | -0.012 | 1 |
| `rebh_noswap - lga` | -3.18 pp ([-11.82, +5.00]) | 3 / 4 / 4 | 1 / 0.6406 | +0.209 | 0.03223 |
| `rebh_noswap - csa` | -2.73 pp ([-12.73, +6.36]) | 3 / 5 / 3 | 1 / 0.625 | +0.380 | 0.1016 |
| `rebh_swap - lga` | -3.64 pp ([-11.82, +3.18]) | 3 / 3 / 5 | 0.7266 / 0.5391 | +0.199 | 0.01855 |
| `rebh_swap - csa` | -3.18 pp ([-13.18, +6.36]) | 3 / 5 / 3 | 1 / 0.5625 | +0.370 | 0.05371 |

## 4. Per-Stratum Breakdown (Mean Across Targets in Stratum)

### By Torsion Stratum

| Stratum (`n`) | Arm | Direct Top-1 | Graph Top-1 | Direct Top-9 | Mean Med Best E |
| --- | --- | ---: | ---: | ---: | ---: |
| `0-2` (2) | `mc` | 82.5% | 82.5% | 82.5% | -12.483 |
| `0-2` (2) | `lga` | 80.0% | 80.0% | 80.0% | -12.484 |
| `0-2` (2) | `csa` | 77.5% | 77.5% | 77.5% | -12.483 |
| `0-2` (2) | `rebh_noswap` | 85.0% | 85.0% | 85.0% | -12.484 |
| `0-2` (2) | `rebh_swap` | 85.0% | 85.0% | 85.0% | -12.476 |
| `3-6` (3) | `mc` | 65.0% | 65.0% | 65.0% | -9.777 |
| `3-6` (3) | `lga` | 65.0% | 65.0% | 73.3% | -9.808 |
| `3-6` (3) | `csa` | 66.7% | 66.7% | 68.3% | -10.079 |
| `3-6` (3) | `rebh_noswap` | 63.3% | 63.3% | 63.3% | -9.797 |
| `3-6` (3) | `rebh_swap` | 60.0% | 60.0% | 61.7% | -9.738 |
| `7-12` (3) | `mc` | 26.7% | 28.3% | 26.7% | -14.056 |
| `7-12` (3) | `lga` | 35.0% | 36.7% | 40.0% | -14.403 |
| `7-12` (3) | `csa` | 36.7% | 38.3% | 40.0% | -14.659 |
| `7-12` (3) | `rebh_noswap` | 25.0% | 28.3% | 25.0% | -14.091 |
| `7-12` (3) | `rebh_swap` | 26.7% | 30.0% | 26.7% | -14.132 |
| `13+` (3) | `mc` | 0.0% | 3.3% | 8.3% | -15.977 |
| `13+` (3) | `lga` | 5.0% | 6.7% | 8.3% | -16.410 |
| `13+` (3) | `csa` | 1.7% | 1.7% | 8.3% | -16.510 |
| `13+` (3) | `rebh_noswap` | 1.7% | 3.3% | 8.3% | -15.966 |
| `13+` (3) | `rebh_swap` | 1.7% | 6.7% | 6.7% | -16.027 |

### By Pocket Type

| Stratum (`n`) | Arm | Direct Top-1 | Graph Top-1 | Direct Top-9 | Mean Med Best E |
| --- | --- | ---: | ---: | ---: | ---: |
| `buried` (9) | `mc` | 44.4% | 45.0% | 44.4% | -12.868 |
| `buried` (9) | `lga` | 48.3% | 48.9% | 51.1% | -13.122 |
| `buried` (9) | `csa` | 45.6% | 46.1% | 47.2% | -13.218 |
| `buried` (9) | `rebh_noswap` | 43.9% | 45.0% | 43.9% | -12.877 |
| `buried` (9) | `rebh_swap` | 44.4% | 45.6% | 44.4% | -12.905 |
| `interface` (1) | `mc` | 0.0% | 10.0% | 25.0% | -17.125 |
| `interface` (1) | `lga` | 15.0% | 20.0% | 25.0% | -17.283 |
| `interface` (1) | `csa` | 5.0% | 5.0% | 20.0% | -17.369 |
| `interface` (1) | `rebh_noswap` | 5.0% | 10.0% | 25.0% | -17.125 |
| `interface` (1) | `rebh_swap` | 5.0% | 20.0% | 20.0% | -17.170 |
| `open` (1) | `mc` | 40.0% | 40.0% | 40.0% | -11.457 |
| `open` (1) | `lga` | 25.0% | 25.0% | 40.0% | -11.447 |
| `open` (1) | `csa` | 55.0% | 55.0% | 60.0% | -12.381 |
| `open` (1) | `rebh_noswap` | 40.0% | 40.0% | 40.0% | -11.518 |
| `open` (1) | `rebh_swap` | 30.0% | 30.0% | 35.0% | -11.325 |

## 5. Per-Target Breakdown & Seed-to-Seed Variance

| Target | Torsions / Pocket | Direct Top-1 (`mc` / `lga` / `csa` / `noswap` / `swap`) | Seed SD (`mc`/`csa`/`swap`) | Med Best E (`mc`/`csa`/`swap`) |
| --- | --- | --- | --- | --- |
| `1drj` | 4 (buried) | 95% / 95% / 90% / 95% / 90% | 0.22 / 0.31 / 0.31 | -7.10 / -7.10 / -7.10 |
| `1e3g` | 1 (buried) | 100% / 100% / 100% / 100% / 100% | 0.00 / 0.00 / 0.00 | -11.62 / -11.62 / -11.62 |
| `1elc` | 14 (buried) | 0% / 0% / 0% / 0% / 0% | 0.00 / 0.00 / 0.00 | -13.83 / -14.53 / -13.74 |
| `1ets` | 9 (buried) | 10% / 45% / 45% / 10% / 10% | 0.31 / 0.51 / 0.31 | -15.60 / -16.22 / -15.42 |
| `1f0s` | 5 (open) | 40% / 25% / 55% / 40% / 30% | 0.50 / 0.51 / 0.47 | -11.46 / -12.38 / -11.32 |
| `1odx` | 18 (interface) | 0% / 15% / 5% / 5% / 5% | 0.00 / 0.22 / 0.22 | -17.13 / -17.37 / -17.17 |
| `1ppm` | 18 (buried) | 0% / 0% / 0% / 0% / 0% | 0.00 / 0.00 / 0.00 | -16.97 / -17.63 / -17.17 |
| `1uml` | 11 (buried) | 45% / 30% / 20% / 45% / 45% | 0.51 / 0.41 / 0.51 | -15.51 / -15.67 / -15.96 |
| `1vcj` | 11 (buried) | 25% / 30% / 45% / 20% / 25% | 0.44 / 0.51 / 0.44 | -11.06 / -12.09 / -11.02 |
| `1xoz` | 1 (buried) | 65% / 60% / 55% / 70% / 70% | 0.49 / 0.51 / 0.47 | -13.35 / -13.35 / -13.33 |
| `2ada` | 6 (buried) | 60% / 75% / 55% / 55% / 60% | 0.50 / 0.51 / 0.50 | -10.77 / -10.75 / -10.79 |
