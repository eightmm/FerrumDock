# Stage B Panel v1 Dev Split (24 Targets x 5 Arms x 20 Seeds, Equal-Evaluations 32,768)

- **Analysis Role:** `DEV_EXPLORATORY_PRIMARY_HOLM (24 independent dev targets; 11 held_out targets untouched)`
- **Inference Unit:** Target (`n = 24` independent targets; `20` seeds per cell = `2400` total runs across 5 arms)
- **Primary Endpoint:** Direct receptor-frame Top-1 RMSD `<= 2.0 Å` success rate (with failures retained in denominator)
- **Revision / Protocol:** `fd7fed5e0071cce2c9dba4f98e644cae312e28f7`, equal-evaluation cap `32768`, `--local-evals 128`, `16` starts
- **Ties handling:** Exact sign test excludes exact zero ties from `n_nz` (`wins/ties/losses` shown). Primary Wilcoxon uses `zero_method="wilcox"` (drops exact zero differences, assigns midranks to nonzero ties); `zero_method="pratt"` reported alongside as sensitivity.

## 1. Per-Arm Summary Across Targets

| Arm | Direct Top-1 `<=2 Å` (95% Boot CI) | Graph Top-1 `<=2 Å` | Direct Top-9 `<=2 Å` | Graph Top-9 `<=2 Å` | Mean Med Best E (kcal/mol) | Mean Seed Top-1 Var | Mean Search+Sel ms | Fails / Runs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `mc` | 33.54% ([18.75%, 49.58%]) | 33.96% | 38.12% | 39.17% | -13.152 | 0.0764 | 1687.2 | 0 / 480 |
| `lga` | 32.92% ([17.92%, 49.17%]) | 33.33% | 42.50% | 43.13% | -13.204 | 0.0721 | 2256.7 | 0 / 480 |
| `csa` | 34.58% ([18.96%, 51.46%]) | 35.00% | 41.04% | 42.29% | -13.313 | 0.0658 | 1606.4 | 0 / 480 |
| `rebh_noswap` | 33.54% ([18.75%, 49.79%]) | 33.54% | 39.17% | 40.00% | -13.135 | 0.0742 | 1633.6 | 0 / 480 |
| `rebh_swap` | 32.92% ([17.92%, 48.96%]) | 33.12% | 38.96% | 39.79% | -13.034 | 0.0735 | 1661.0 | 0 / 480 |
- `rebh_swap` exchange counters: `accepted/attempted = 4111 / 5480` (75.02%), total `walker_round_trips = 0`.
- `rebh_noswap` exchange counters: `accepted/attempted = 0 / 0` (n/a), total `walker_round_trips = 0`.

## 2. Pre-Declared Primary Comparisons (Target-Level Paired Inference, Holm-Corrected across 4 Primary Pairs)

### 2A. Primary Endpoint: Direct Top-1 `<= 2.0 Å` Success Rate Difference

| Comparison (A - B) | Mean Δ | 95% Boot CI (`B=10k`) | W / T / L | Sign `p` (Holm `p`) | Wilcoxon `p` (Holm `p`) | Pratt `p` | MDE 80% (`α=0.05` / `0.0125`) |
| --- | ---: | ---: | :---: | ---: | ---: | ---: | ---: |
| `rebh_swap - rebh_noswap` | -0.62 pp | [-2.50, +1.46] pp | 4 / 13 / 7 | 0.5488 (1) | 0.5928 (1) | 0.4155 | 3.1 / 3.8 pp |
| `rebh_swap - mc` | -0.62 pp | [-2.92, +1.67] pp | 3 / 15 / 6 | 0.5078 (1) | 0.5508 (1) | 0.3545 | 3.4 / 4.2 pp |
| `csa - mc` | +1.04 pp | [-3.54, +6.25] pp | 6 / 11 / 7 | 1 (1) | 0.9038 (1) | 0.8209 | 7.4 / 9.0 pp |
| `csa - lga` | +1.67 pp | [-1.67, +5.42] pp | 6 / 15 / 3 | 0.5078 (1) | 0.4922 (1) | 0.3376 | 5.5 / 6.7 pp |

### 2B. Secondary Target-Level Endpoints on the 4 Primary Pairs (Median Best Energy & Retained-Graph Top-1)

| Comparison (A - B) | Δ Med Best E (kcal/mol, 95% CI) | Energy W/T/L | Energy Sign / Wilc `p` (Holm) | Δ Graph Top-1 (95% CI) | Graph Wilc `p` (Holm) |
| --- | ---: | :---: | ---: | ---: | ---: |
| `rebh_swap - rebh_noswap` | +0.101 ([-0.042, +0.345]) | 12 / 0 / 12 | 1 / 1 (1) | -0.42 pp ([-2.50, +1.88]) | 0.6846 (1) |
| `rebh_swap - mc` | +0.118 ([-0.047, +0.382]) | 10 / 0 / 14 | 0.5413 / 0.3449 (1) | -0.83 pp ([-3.33, +1.67]) | 0.543 (1) |
| `csa - mc` | -0.161 ([-0.394, +0.146]) | 20 / 0 / 4 | 0.001544 / 0.002246 (0.008983) | +1.04 pp ([-3.33, +6.04]) | 0.9849 (1) |
| `csa - lga` | -0.108 ([-0.275, +0.036]) | 11 / 0 / 13 | 0.8388 / 0.5271 (1) | +1.67 pp ([-1.67, +5.42]) | 0.4453 (1) |

## 3. Exploratory Pairwise Comparisons (Uncorrected, Not Primary)

| Comparison (A - B) | Direct Top-1 Δ (95% CI) | W/T/L | Sign `p` / Wilc `p` | Δ Med Best E (kcal/mol) | Energy Wilc `p` |
| --- | ---: | :---: | ---: | ---: | ---: |
| `lga - mc` | -0.63 pp ([-3.96, +2.71]) | 5 / 12 / 7 | 0.7744 / 0.5303 | -0.052 | 0.003504 |
| `rebh_noswap - mc` | -0.00 pp ([-1.25, +1.25]) | 3 / 17 / 4 | 1 / 0.7969 | +0.017 | 0.5202 |
| `rebh_noswap - lga` | +0.63 pp ([-2.29, +3.54]) | 7 / 12 / 5 | 0.7744 / 0.6577 | +0.069 | 0.008715 |
| `rebh_noswap - csa` | -1.04 pp ([-5.83, +3.33]) | 6 / 13 / 5 | 1 / 0.9854 | +0.177 | 0.0005676 |
| `rebh_swap - lga` | +0.00 pp ([-2.92, +2.71]) | 5 / 14 / 5 | 1 / 0.7969 | +0.170 | 9.084e-05 |
| `rebh_swap - csa` | -1.67 pp ([-7.08, +3.33]) | 5 / 15 / 4 | 1 / 0.7578 | +0.278 | 8.345e-06 |

## 4. Per-Stratum Breakdown (Mean Across Targets in Stratum)

### By Torsion Stratum

| Stratum (`n`) | Arm | Direct Top-1 | Graph Top-1 | Direct Top-9 | Mean Med Best E |
| --- | --- | ---: | ---: | ---: | ---: |
| `0-2` (3) | `mc` | 96.7% | 96.7% | 96.7% | -9.820 |
| `0-2` (3) | `lga` | 98.3% | 98.3% | 100.0% | -9.841 |
| `0-2` (3) | `csa` | 98.3% | 98.3% | 98.3% | -9.841 |
| `0-2` (3) | `rebh_noswap` | 96.7% | 96.7% | 96.7% | -9.841 |
| `0-2` (3) | `rebh_swap` | 98.3% | 98.3% | 98.3% | -9.841 |
| `3-6` (7) | `mc` | 41.4% | 41.4% | 48.6% | -10.123 |
| `3-6` (7) | `lga` | 40.7% | 40.7% | 46.4% | -9.843 |
| `3-6` (7) | `csa` | 37.9% | 37.9% | 40.7% | -9.843 |
| `3-6` (7) | `rebh_noswap` | 41.4% | 41.4% | 48.6% | -10.137 |
| `3-6` (7) | `rebh_swap` | 42.1% | 42.1% | 50.7% | -9.801 |
| `7-12` (7) | `mc` | 27.9% | 28.6% | 35.0% | -13.607 |
| `7-12` (7) | `lga` | 27.9% | 29.3% | 45.7% | -13.841 |
| `7-12` (7) | `csa` | 36.4% | 36.4% | 51.4% | -14.052 |
| `7-12` (7) | `rebh_noswap` | 28.6% | 28.6% | 36.4% | -13.511 |
| `7-12` (7) | `rebh_swap` | 26.4% | 27.1% | 33.6% | -13.513 |
| `13+` (7) | `mc` | 4.3% | 5.0% | 5.7% | -17.154 |
| `13+` (7) | `lga` | 2.1% | 2.1% | 10.7% | -17.370 |
| `13+` (7) | `csa` | 2.1% | 3.6% | 6.4% | -17.530 |
| `13+` (7) | `rebh_noswap` | 3.6% | 3.6% | 7.9% | -17.170 |
| `13+` (7) | `rebh_swap` | 2.1% | 2.1% | 7.1% | -17.156 |

### By Pocket Type

| Stratum (`n`) | Arm | Direct Top-1 | Graph Top-1 | Direct Top-9 | Mean Med Best E |
| --- | --- | ---: | ---: | ---: | ---: |
| `buried` (12) | `mc` | 53.8% | 53.8% | 60.8% | -11.018 |
| `buried` (12) | `lga` | 52.9% | 52.9% | 60.8% | -10.876 |
| `buried` (12) | `csa` | 51.2% | 51.2% | 55.8% | -10.889 |
| `buried` (12) | `rebh_noswap` | 54.2% | 54.2% | 60.8% | -11.030 |
| `buried` (12) | `rebh_swap` | 55.0% | 55.4% | 61.3% | -10.828 |
| `interface` (4) | `mc` | 31.2% | 32.5% | 32.5% | -14.883 |
| `interface` (4) | `lga` | 27.5% | 27.5% | 41.2% | -15.253 |
| `interface` (4) | `csa` | 28.7% | 31.2% | 36.2% | -15.060 |
| `interface` (4) | `rebh_noswap` | 30.0% | 30.0% | 36.2% | -14.880 |
| `interface` (4) | `rebh_swap` | 26.2% | 26.2% | 36.2% | -14.914 |
| `open` (8) | `mc` | 4.4% | 5.0% | 6.9% | -15.487 |
| `open` (8) | `lga` | 5.6% | 6.9% | 15.6% | -15.673 |
| `open` (8) | `csa` | 12.5% | 12.5% | 21.2% | -16.074 |
| `open` (8) | `rebh_noswap` | 4.4% | 4.4% | 8.1% | -15.421 |
| `open` (8) | `rebh_swap` | 3.1% | 3.1% | 6.9% | -15.404 |

## 5. Per-Target Breakdown & Seed-to-Seed Variance

| Target | Torsions / Pocket | Direct Top-1 (`mc` / `lga` / `csa` / `noswap` / `swap`) | Seed SD (`mc`/`csa`/`swap`) | Med Best E (`mc`/`csa`/`swap`) |
| --- | --- | --- | --- | --- |
| `10gs` | 16 (interface) | 5% / 0% / 0% / 0% / 0% | 0.22 / 0.00 / 0.00 | -13.93 / -14.44 / -13.88 |
| `1az8` | 9 (buried) | 55% / 55% / 50% / 65% / 55% | 0.51 / 0.51 / 0.51 | -12.64 / -12.76 / -12.57 |
| `1c83` | 5 (buried) | 10% / 35% / 15% / 15% / 20% | 0.31 / 0.37 / 0.41 | -7.28 / -7.39 / -7.30 |
| `1c86` | 5 (buried) | 25% / 25% / 15% / 25% / 40% | 0.44 / 0.37 / 0.50 | -6.23 / -6.27 / -6.26 |
| `1elb` | 14 (open) | 0% / 0% / 0% / 0% / 0% | 0.00 / 0.00 / 0.00 | -13.23 / -13.54 / -13.16 |
| `1epr` | 21 (open) | 0% / 0% / 0% / 0% / 0% | 0.00 / 0.00 / 0.00 | -20.29 / -20.24 / -20.06 |
| `1etr` | 11 (open) | 10% / 20% / 50% / 15% / 10% | 0.31 / 0.51 / 0.31 | -14.73 / -15.74 / -14.64 |
| `1h1p` | 4 (buried) | 0% / 0% / 0% / 0% / 0% | 0.00 / 0.00 / 0.00 | -9.93 / -10.49 / -10.36 |
| `1h1q` | 5 (buried) | 0% / 0% / 0% / 0% / 0% | 0.00 / 0.00 / 0.00 | -12.46 / -12.47 / -12.46 |
| `1hpx` | 16 (interface) | 5% / 0% / 0% / 5% / 0% | 0.22 / 0.00 / 0.00 | -16.84 / -17.05 / -16.88 |
| `1hsg` | 14 (interface) | 20% / 15% / 15% / 20% / 15% | 0.41 / 0.37 / 0.37 | -18.45 / -18.41 / -18.57 |
| `1if7` | 7 (open) | 5% / 0% / 5% / 5% / 5% | 0.22 / 0.22 / 0.22 | -10.84 / -11.23 / -10.73 |
| `1jla` | 7 (buried) | 85% / 90% / 100% / 85% / 85% | 0.37 / 0.00 / 0.37 | -16.67 / -16.63 / -16.61 |
| `1k1i` | 10 (open) | 0% / 0% / 0% / 0% / 0% | 0.00 / 0.00 / 0.00 | -13.51 / -13.82 / -13.45 |
| `1ppc` | 9 (open) | 20% / 25% / 45% / 15% / 10% | 0.41 / 0.51 / 0.31 | -13.96 / -15.00 / -13.63 |
| `1stp` | 6 (interface) | 95% / 95% / 100% / 95% / 90% | 0.22 / 0.00 / 0.31 | -10.31 / -10.34 / -10.33 |
| `1t5z` | 1 (buried) | 100% / 100% / 100% / 100% / 100% | 0.00 / 0.00 / 0.00 | -11.38 / -11.38 / -11.38 |
| `1tlp` | 16 (open) | 0% / 0% / 0% / 0% / 0% | 0.00 / 0.00 / 0.00 | -14.43 / -15.29 / -14.22 |
| `1v0p` | 10 (buried) | 20% / 5% / 5% / 15% / 20% | 0.41 / 0.22 / 0.41 | -12.90 / -13.19 / -12.96 |
| `1x7j` | 4 (buried) | 100% / 95% / 100% / 100% / 100% | 0.00 / 0.00 / 0.00 | -10.87 / -10.87 / -10.87 |
| `1xow` | 1 (buried) | 100% / 100% / 100% / 100% / 100% | 0.00 / 0.00 / 0.00 | -11.82 / -11.82 / -11.82 |
| `2p16` | 5 (buried) | 60% / 35% / 35% / 55% / 45% | 0.50 / 0.49 / 0.51 | -13.77 / -11.07 / -11.02 |
| `3ptb` | 1 (buried) | 90% / 95% / 95% / 90% / 95% | 0.31 / 0.22 / 0.22 | -6.26 / -6.32 / -6.32 |
| `4er1` | 22 (open) | 0% / 0% / 0% / 0% / 0% | 0.00 / 0.00 / 0.00 | -22.91 / -23.74 / -23.33 |
