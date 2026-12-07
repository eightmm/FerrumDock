# Stage C: FerrumScore (`ferrum-s0`, `ferrum-s1`, `ferrum-s2`) Diagnostic Rescoring on Panel v1 `dev`

> **Diagnostic Notice:** FerrumScore (`ferrum-s0`, `ferrum-s1`, `ferrum-s2`) scores are **not** comparable energies against Vina (`vina`), and `ferrum-s1`/`ferrum-s2` are **CPU direct only**. `ferrum-s2` uses **synthetic uncalibrated regression parameters** (`crates/fd-cli/tests/data/ferrum_s2_synthetic_parameters.json`). Top-K candidate coordinates were serialized through temporary PDBQT (`%8.3f` format, max `0.0005 Å` per-axis rounding). All 24 `dev` targets remain in the full denominator: **21 / 24 supported**, **3 / 24 unsupported** (`1if7` [`ZN`], `1tlp` [`ZN`], `3ptb` [`CA`] fail closed with `"FerrumScore S0 unsupported prepared element or metal"`).

## 1. Unsupported Chemistry Exclusions (Retained in 24-Target Denominator)

| Target | Reason (`score-complex` stderr, exit code 2) | Vina Direct Top-1 (MC / CSA) | FerrumScore Status |
| --- | --- | --- | --- |
| `1if7` | `error: FerrumScore S0 unsupported prepared element or metal` | 5% / 5% | `unsupported` (counted as `0%` in full-24 denominator) |
| `1tlp` | `error: FerrumScore S0 unsupported prepared element or metal` | 0% / 0% | `unsupported` (counted as `0%` in full-24 denominator) |
| `3ptb` | `error: FerrumScore S0 unsupported prepared element or metal` | 90% / 95% | `unsupported` (counted as `0%` in full-24 denominator) |

## 2. Top-1 `<= 2.0 Å` Success Rate by Ranking Function

### 2A. Supported Metal-Free Subset (`n = 21` targets, Direct Receptor-Frame RMSD)

| Arm | `vina` Top-1 | `ferrum-s0` Top-1 | `ferrum-s1` Top-1 | `ferrum-s2` (Synthetic) Top-1 | Oracle Top-K Ceiling |
| --- | ---: | ---: | ---: | ---: | ---: |
| `mc-chains-v1` | 33.81% | 27.86% | 33.57% | 33.10% | 38.33% |
| `lga-v1` | 33.10% | 30.00% | 35.00% | 35.00% | 40.71% |
| `csa-v1` | 34.76% | 28.57% | 32.14% | 33.81% | 39.05% |
| `rebh_noswap` | 33.81% | 27.38% | 33.10% | 32.62% | 39.05% |
| `rebh_swap` | 32.86% | 26.43% | 32.38% | 31.67% | 38.57% |

### 2B. Full 24-Target `dev` Denominator (`n = 24`, Unsupported Targets Counted as Failed under FerrumScore)

| Arm | `vina` Top-1 (24) | `ferrum-s0` Top-1 (24) | `ferrum-s1` Top-1 (24) | `ferrum-s2` (Synthetic) Top-1 (24) | Oracle Top-K (24) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `mc-chains-v1` | 33.54% | 24.38% | 29.38% | 28.96% | 38.12% |
| `lga-v1` | 32.92% | 26.25% | 30.62% | 30.62% | 42.50% |
| `csa-v1` | 34.58% | 25.00% | 28.12% | 29.58% | 41.04% |
| `rebh_noswap` | 33.54% | 23.96% | 28.96% | 28.54% | 39.17% |
| `rebh_swap` | 32.92% | 23.12% | 28.33% | 27.71% | 38.96% |

## 3. Target-Level Paired Differences (Direct Top-1 `<= 2.0 Å`, Supported Subset `n = 21`)

| Arm | Comparison | Mean Δ | 95% Boot CI (`B=10k`) | W / T / L | Sign `p` | Wilcoxon `p` (Pratt `p`) |
| --- | --- | ---: | ---: | :---: | ---: | ---: |
| `mc-chains-v1` | `ferrum-s0 - vina` | -5.95 pp | [-16.67, +0.95] pp | 1 / 14 / 6 | 0.125 | 0.2031 (0.07266) |
| `mc-chains-v1` | `ferrum-s1 - vina` | -0.24 pp | [-3.10, +3.57] pp | 1 / 16 / 4 | 0.375 | 0.625 (0.2135) |
| `mc-chains-v1` | `ferrum-s2 - vina` | -0.71 pp | [-3.81, +3.10] pp | 1 / 15 / 5 | 0.2188 | 0.4062 (0.1294) |
| `mc-chains-v1` | `ferrum-s2 - ferrum-s1` | -0.48 pp | [-1.67, +0.48] pp | 1 / 18 / 2 | 1 | 0.75 (0.564) |
| `lga-v1` | `ferrum-s0 - vina` | -3.10 pp | [-13.81, +4.05] pp | 3 / 15 / 3 | 1 | 0.875 (0.9474) |
| `lga-v1` | `ferrum-s1 - vina` | +1.90 pp | [-0.48, +5.71] pp | 4 / 15 / 2 | 0.6875 | 0.6875 (0.4416) |
| `lga-v1` | `ferrum-s2 - vina` | +1.90 pp | [-0.48, +5.71] pp | 4 / 15 / 2 | 0.6875 | 0.6875 (0.4416) |
| `lga-v1` | `ferrum-s2 - ferrum-s1` | +0.00 pp | [+0.00, +0.00] pp | 0 / 21 / 0 | 1 | 1 (1) |
| `csa-v1` | `ferrum-s0 - vina` | -6.19 pp | [-17.62, +1.90] pp | 2 / 13 / 6 | 0.2891 | 0.3125 (0.173) |
| `csa-v1` | `ferrum-s1 - vina` | -2.62 pp | [-9.76, +2.86] pp | 1 / 16 / 4 | 0.375 | 0.375 (0.1966) |
| `csa-v1` | `ferrum-s2 - vina` | -0.95 pp | [-5.71, +3.57] pp | 2 / 16 / 3 | 1 | 0.8125 (0.6556) |
| `csa-v1` | `ferrum-s2 - ferrum-s1` | +1.67 pp | [+0.00, +4.29] pp | 3 / 18 / 0 | 0.25 | 0.25 (0.08352) |
| `rebh_noswap` | `ferrum-s0 - vina` | -6.43 pp | [-17.14, +0.24] pp | 1 / 14 / 6 | 0.125 | 0.09375 (0.06029) |
| `rebh_noswap` | `ferrum-s1 - vina` | -0.71 pp | [-4.29, +2.86] pp | 1 / 17 / 3 | 0.625 | 0.75 (0.3435) |
| `rebh_noswap` | `ferrum-s2 - vina` | -1.19 pp | [-4.76, +2.38] pp | 1 / 16 / 4 | 0.375 | 0.625 (0.2135) |
| `rebh_noswap` | `ferrum-s2 - ferrum-s1` | -0.48 pp | [-1.67, +0.48] pp | 1 / 18 / 2 | 1 | 0.75 (0.564) |
| `rebh_swap` | `ferrum-s0 - vina` | -6.43 pp | [-16.90, -0.00] pp | 2 / 13 / 6 | 0.2891 | 0.04688 (0.1046) |
| `rebh_swap` | `ferrum-s1 - vina` | -0.48 pp | [-2.86, +1.19] pp | 3 / 16 / 2 | 1 | 0.875 (0.7424) |
| `rebh_swap` | `ferrum-s2 - vina` | -1.19 pp | [-3.81, +0.95] pp | 3 / 15 / 3 | 1 | 0.4375 (0.8432) |
| `rebh_swap` | `ferrum-s2 - ferrum-s1` | -0.71 pp | [-1.90, +0.00] pp | 0 / 19 / 2 | 0.5 | 0.5 (0.1574) |

## 4. Synthetic `ferrum-s2` Extra-Term Activity Across Rescored Poses

| Term | Active Poses / Total | Active Targets (`n/21`) | Min (kcal/mol) | Mean Nonzero (kcal/mol) |
| --- | ---: | ---: | ---: | ---: |
| `pi_stacking` | 14924 / 18900 | 18 / 21 (10gs, 1az8, 1c83, 1c86, 1elb, 1epr, 1etr, 1h1p, 1h1q, 1hpx, 1hsg, 1jla, 1k1i, 1ppc, 1v0p, 1x7j, 2p16, 4er1) | -8.0785 | -1.4775 |
| `cation_pi` | 3112 / 18900 | 15 / 21 (10gs, 1c83, 1c86, 1elb, 1epr, 1etr, 1h1p, 1h1q, 1hpx, 1hsg, 1jla, 1ppc, 1v0p, 2p16, 4er1) | -4.4615 | -0.5365 |
| `halogen_bond` | 225 / 18900 | 1 / 21 (1v0p) | -0.7474 | -0.0914 |
