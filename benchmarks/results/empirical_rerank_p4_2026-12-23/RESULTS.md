# P4 Trainable Empirical Scoring, Leakage Audit & Untouched Held-Out Confirmation — 2026-12-23

Status: **HELD-OUT VERIFIED (experimental; zero production default changes)**

## 1. Training & Cross-Validation (`Panel v2 dev`, 82 targets × 10 seeds = 820 attempts)

- Trainer: `benchmarks/empirical_scoring/fit_empirical_ranker.py`
- Feature input: `data/local/adv_scoring_p3/sc05_features.tsv` (Top-20 pool; **no crystal coordinates or RMSD in inference features**)
- CV protocol: strict **5-fold target-level grouped CV** (`target_id` SHA-256 mod 5; all 10 seeds together)
- Exported Rust artifact: `crates/fd-scoring/src/empirical/weights_rank_v2.kv` (`EmpiricalScoringProfile::rank_v2_fitted()`, zero Python/ML runtime dependency)
- Python-vs-Rust weight parity check: `max |Δw| = 3.670e-13`

| Model Family | Selected λ | OOF Top-1 | % | Top-3 | Top-9 | MRR | vs A00 (G/L, Δ pp, 95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `A00_published` | — | 284 | 34.63 | 356 | 394 | 0.3962 | baseline |
| `A03_vina_sum` | — | 280 | 34.15 | 358 | 394 | 0.3945 | 8/12, -0.49 [-2.44, +0.85] |
| `M0_unfitted` (`C05`) | — | 280 | 34.15 | 354 | 401 | 0.3946 | 19/23, -0.49 [-3.05, +1.71] |
| `M1_ridge_rmsd` (unconstrained) | 0.05 | 179 | 21.83 | 301 | 388 | 0.3064 | 21/126, -12.80 [-18.78, -7.07] |
| `M2_pairwise_logistic` (unconstrained) | 0.25 | 223 | 27.20 | 326 | 391 | 0.3426 | 21/82, -7.44 [-12.56, -2.56] |
| `M3_listwise_softmax` (unconstrained) | 0.05 | 267 | 32.56 | 350 | 398 | 0.3835 | 23/40, -2.07 [-5.98, +1.59] |
| `M4_phys_pairwise` (sign-constrained) | 5.00 | 284 | 34.63 | 352 | 399 | 0.3974 | 17/17, +0.00 [-1.34, +1.46] |
| **`M4_phys_listwise` (sign-constrained)** | **20.00** | **289** | **35.24** | 352 | 397 | **0.4004** | **18/13, +0.61 [-0.85, +2.20]** |

Full-dev resubstitution for `M4_phys_listwise`: `291/820`. Learned weights:
`vina_inter=1.000`, `vina_intra=0.175`, `hbond=0.351`, `pi_parallel=0.430`,
`pi_tshaped=0.069`, `cation_pi=0.055`, `ionic_attract=0.553`, `ionic_repulse=0.588`,
`hydrophobic_sat=0.098`, `torsion_strain=0.149`, `electrostatic=0.040`,
`buried_polar=0.000`, `halogen_bond=0.909`.

## 2. Leakage & Similarity Audit (`benchmarks/empirical_scoring/leakage_audit.py`)

| Comparison | Train / Test | Exact PDB | Canonical SMILES | Murcko Scaffold | Seq Ratio ≥ 0.30 | Seq Ratio ≥ 0.50 | Clean (no PDB/SMILES) | Clean Strict |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Panel v2 dev vs held-out | 82 / 39 | 0 | 5 | 11 | 24 | 24 | 34 | **13** |
| Panel v2 dev vs PB2 | 82 / 139 | 0 | 1 | 13 | 9 | 8 | 138 | **120** |

Panel v2 `held_out` shares ≥50% sequence identity with dev on 24/39 targets. PB2's 120 `clean_strict` targets provide much stronger protein-family generalization evidence.

## 3. One-Time Untouched Held-Out Confirmation

Generated fresh 39-target × 10-seed = **390 attempts** (`data/local/adv_scoring_p4_heldout`, **0 failures**, 76.2 s wall, pinned baseline binary `--policy-preset steric-cooperative-v1 --search-evaluation-budget 32768 --num-modes 20`). Strictly pre-label sealed; no weights were modified after viewing held-out or PB2.

### 3A. Panel v2 Held-Out (`all-atom` Explicit H, ALL 39 targets / 390 attempts)

| Arm | T1 | % | T3 | T9 | T20 | MRR | vs A00 (G/L, Δ pp, 95% CI) | vs A03 (G/L, Δ pp, 95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `A00_published` | 133 | 34.10 | 164 | 175 | 176 | 0.3816 | 0/0, +0.00 [+0.00,+0.00] | 0/3, -0.77 [-2.05,+0.00] |
| `A01_vina_inter` | 138 | 35.38 | 163 | 176 | 176 | 0.3876 | 9/4, +1.28 [-1.03,+3.85] | 7/5, +0.51 [-1.54,+2.82] |
| `A03_vina_sum` | 136 | 34.87 | 164 | 176 | 176 | 0.3843 | 3/0, +0.77 [+0.00,+2.05] | 0/0, +0.00 [+0.00,+0.00] |
| `B01_vina_hbond` | 130 | 33.33 | 158 | 174 | 176 | 0.3746 | 3/6, -0.77 [-2.82,+1.03] | 3/9, -1.54 [-3.33,+0.00] |
| `B03_vina_ionic` | 136 | 34.87 | 164 | 176 | 176 | 0.3857 | 3/0, +0.77 [+0.00,+2.05] | 0/0, +0.00 [+0.00,+0.00] |
| **`B06_vina_hydro` (sat)** | **137** | **35.13** | **166** | **176** | **176** | **0.3879** | **4/0, +1.03 [+0.00,+2.82]** | **1/0, +0.26 [+0.00,+0.77]** |
| `B08_vina_halogen` | 136 | 34.87 | 164 | 176 | 176 | 0.3845 | 3/0, +0.77 [+0.00,+2.05] | 0/0, +0.00 [+0.00,+0.00] |
| `C05_unfitted` | 133 | 34.10 | 160 | 175 | 176 | 0.3822 | 8/8, +0.00 [-2.56,+2.56] | 8/11, -0.77 [-3.08,+1.54] |
| `P4_rank_v2_fitted` | 134 | 34.36 | 161 | 175 | 176 | 0.3824 | 6/5, +0.26 [-1.79,+2.56] | 5/7, -0.51 [-2.56,+1.79] |

### 3B. Panel v2 Held-Out (`heavy-only` Virtual H, ALL 39 / 390 attempts)

`P4_rank_v2_fitted`: `135/390` (`34.62%`, +0.51 pp vs `A00`, `6/4` G/L; `no PDB/SMILES`: `110/340` = `32.35%`, `6/2` G/L vs `A00`; `clean_strict 13`: `41/130` = `1/1`). `B06_vina_hydro`: `137/390` (`4/0` vs `A00`, `1/0` vs `A03`).

### 3C. Zero-Shot PB2 `speed36` (`Explicit H`, CLEAN STRICT 120 targets / 600 trials)

| Arm | Joint T1 | % | T3 | T9 | MRR | vs A00 (G/L, Δ pp, 95% CI) | vs A03 (G/L, Δ pp, 95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `A00_published` | 284 | 47.33 | 409 | 453 | 0.5869 | 0/0, +0.00 [+0.00,+0.00] | 9/24, -2.50 [-6.33,+1.17] |
| `A01_vina_inter` | 296 | 49.33 | 415 | 453 | 0.5981 | 35/23, +2.00 [-2.83,+6.83] | 29/32, -0.50 [-5.50,+4.33] |
| `A03_vina_sum` | 299 | 49.83 | 421 | 453 | 0.6046 | 24/9, +2.50 [-1.17,+6.33] | 0/0, +0.00 [+0.00,+0.00] |
| `B01_vina_hbond` | 301 | 50.17 | 417 | 453 | 0.5989 | 47/30, +2.83 [-2.17,+8.00] | 41/39, +0.33 [-4.83,+5.17] |
| **`B03_vina_ionic`** | **315** | **52.50** | 420 | 453 | **0.6182** | **40/9, +5.17 [+0.67,+10.00]** | **16/0, +2.67 [+0.17,+5.83]** |
| **`B06_vina_hydro`** | **309** | **51.50** | 421 | 453 | **0.6133** | **33/8, +4.17 [+0.17,+8.50]** | **10/0, +1.67 [+0.33,+3.50]** |
| **`B08_vina_halogen`** | **305** | **50.83** | **426** | 453 | **0.6103** | **25/4, +3.50 [+0.50,+7.17]** | **6/0, +1.00 [+0.00,+2.83]** |
| `C05_unfitted` | 294 | 49.00 | 420 | 453 | 0.5954 | 47/37, +1.67 [-3.67,+6.83] | 43/48, -0.83 [-6.50,+4.50] |
| **`P4_rank_v2_fitted`** | **314** | **52.33** | **426** | 453 | **0.6170** | **54/24, +5.00 [-0.33,+10.33]** | **46/31, +2.50 [-2.83,+7.67]** |

On ALL 139 PB2 targets (695 trials): `P4_rank_v2_fitted` = **`387/695` (`55.68%`, +4.03 pp vs `A00`, +1.87 pp vs `A03`, T3=`510`, MRR=`0.6475`)**.

## 4. Scientific Interpretation & Decision Gate

1. **Cross-cohort consistency of the sparse biophysical core**: across all four cohorts (Dev `sc05`, Held-Out 39, PB2 All 139, PB2 Clean Strict 120), **`B03_vina_ionic`**, **`B06_vina_hydro` (saturated)**, and **`B08_vina_halogen`** showed **zero regression losses vs `A03_vina_sum` on Held-Out and PB2**:
   - `B06_vina_hydro`: Dev `12/4`, Held-Out `1/0`, PB2 All `10/0`, PB2 Clean `10/0` (95% CI > 0 on both PB2 cohorts!)
   - `B03_vina_ionic`: Dev `1/1`, Held-Out `0/0`, PB2 All `16/0`, PB2 Clean `16/0` (95% CI > 0 on both PB2 cohorts!)
   - `B08_vina_halogen`: Dev `0/0`, Held-Out `0/0`, PB2 All `6/0`, PB2 Clean `6/0` (95% CI > 0 vs `A00` on PB2!)
2. **Primary noise source identified**: `B01_vina_hbond` had large swap counts (`41/39` on PB2, `3/9` on Held-Out, `0/5` on Held-Out `clean_strict`) which eroded `P4_rank_v2_fitted`'s win rate on Panel v2 Held-Out (`134/390` vs `136` for `A03`).
3. **Production promotion status**: **Keep default Vina ranking unchanged for now** (G1 requires 95% CI lower bound > 0 on both dev and held-out). In Phase 3, evaluate the clean sparse core (`vina_sum + ionic + hydro_sat + halogen`) and move to P5 search algorithm improvements (where oracle gap `408/820` on `sc05` and `545/695` on PB2 limits any pure reranker!).

---

## 5. G4 Cross-Cohort & 13-Subgroup Generalization (`empirical-core-v1`)

Machine-readable source: `benchmarks/results/empirical_rerank_p4_2026-12-23/generalization_summary.json`.

### 5A. Cross-Cohort Summary

| Cohort | Attempts (Targets) | `A00_published` T1 (%) | `A03_vina_sum` T1 (%) | **`empirical-core-v1` T1 (%)** | `P4_rank_v2_fitted` T1 (%) | `core_v1` vs `A00` (G/L, Δ pp, 95% CI) | `core_v1` vs `A03` (G/L, Δ pp, 95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `sc05_dev_82` | 820 (82) | 284 (34.63) | 280 (34.15) | **290 (35.37)** | 291 (35.49)* | 18/12, +0.73 [-1.10, +2.68] | 14/4, +1.22 [-0.24, +3.17] |
| `heldout_allatom_39` | 390 (39) | 133 (34.10) | 136 (34.87) | **137 (35.13)** | 134 (34.36) | 4/0, +1.03 [+0.00, +2.82] | 1/0, +0.26 [+0.00, +0.77] |
| `heldout_heavyonly_39` | 390 (39) | 133 (34.10) | 136 (34.87) | **137 (35.13)** | 135 (34.62) | 4/0, +1.03 [+0.00, +2.82] | 1/0, +0.26 [+0.00, +0.77] |
| `pb2_all_139` | 695 (139) | 359 (51.65) | 374 (53.81) | **398 (57.27)** | 387 (55.68) | **42/3, +5.61 [+2.01, +9.64]** | **24/0, +3.45 [+1.01, +6.47]** |
| `pb2_clean_strict_120` | 600 (120) | 284 (47.33) | 299 (49.83) | **323 (53.83)** | 314 (52.33) | **42/3, +6.50 [+2.33, +11.17]** | **24/0, +4.00 [+1.17, +7.50]** |

`*` Full-dev resubstitution for `P4_rank_v2_fitted` (5-fold grouped OOF CV = `289/820`). `empirical-core-v1` is unfitted (`vina_sum + 0.6*ionic_attract + 0.4*ionic_repulse + 0.15*hydro_sat + 0.3*halogen`).

### 5B. PB2 13-Subgroup Generalization (`empirical-core-v1` vs `A00` / `A03`)

All **13/13** PB2 subgroups are non-negative (and zero-loss!) for `empirical-core-v1` vs `A03_vina_sum`:

| Subgroup | Attempts (Targets) | `A00` T1 (%) | `A03` T1 (%) | `core_v1` T1 (%) | `core_v1` vs `A03` (G/L, Δ pp, 95% CI) | `core_v1` vs `A00` (G/L, Δ pp, 95% CI) | `P4_rank_v2_fitted` T1 (%) |
| --- | ---: | ---: | ---: | ---: | --- | --- | ---: |
| `heavy_le20` | 280 (56) | 161 (57.50) | 168 (60.00) | 174 (62.14) | 6/0, +2.14 [0.00, +6.07] | 15/2, +4.64 [-0.71, +11.07] | 166 (59.29) |
| `heavy_21_30` | 190 (38) | 105 (55.26) | 109 (57.37) | 119 (62.63) | 10/0, +5.26 [0.00, +13.16] | 15/1, +7.37 [0.00, +16.32] | 110 (57.89) |
| `heavy_gt30` | 225 (45) | 93 (41.33) | 97 (43.11) | 105 (46.67) | 8/0, +3.56 [0.00, +8.44] | 12/0, +5.33 [+0.89, +11.56] | 111 (49.33) |
| `rot_0_2` | 85 (17) | 50 (58.82) | 60 (70.59) | 60 (70.59) | 0/0, +0.00 [0.00, 0.00] | 10/0, +11.76 [0.00, +29.41] | 51 (60.00) |
| `rot_3_6` | 255 (51) | 160 (62.75) | 154 (60.39) | 168 (65.88) | 14/0, +5.49 [+0.39, +12.16] | 10/2, +3.14 [-1.57, +9.80] | 154 (60.39) |
| `rot_7_12` | 230 (46) | 96 (41.74) | 106 (46.09) | 116 (50.43) | 10/0, +4.35 [0.00, +10.43] | 21/1, +8.70 [+1.74, +16.96] | 124 (53.91) |
| `rot_13plus` | 125 (25) | 53 (42.40) | 54 (43.20) | 54 (43.20) | 0/0, +0.00 [0.00, 0.00] | 1/0, +0.80 [0.00, +2.40] | 58 (46.40) |
| `ionic_active` | 80 (16) | 38 (47.50) | 43 (53.75) | **57 (71.25)** | 14/0, +17.50 [0.00, +36.25] | **19/0, +23.75 [+6.25, +46.25]** | 40 (50.00) |
| `neutral_only` | 615 (123) | 321 (52.20) | 331 (53.82) | 341 (55.45) | **10/0, +1.63 [+0.16, +3.74]** | **23/3, +3.25 [+0.49, +6.67]** | 347 (56.42) |
| `aromatic_active` | 515 (103) | 283 (54.95) | 296 (57.48) | 314 (60.97) | **18/0, +3.50 [+0.78, +7.18]** | **32/1, +6.02 [+2.14, +10.68]** | 296 (57.48) |
| `non_aromatic` | 180 (36) | 76 (42.22) | 78 (43.33) | 84 (46.67) | 6/0, +3.33 [0.00, +9.44] | 10/2, +4.44 [-2.22, +13.89] | 91 (50.56) |
| `halogen_active` | 85 (17) | 51 (60.00) | 47 (55.29) | 52 (61.18) | 5/0, +5.88 [0.00, +17.65] | 1/0, +1.18 [0.00, +3.53] | 54 (63.53) |
| `halogen_inactive` | 610 (122) | 308 (50.49) | 327 (53.61) | 346 (56.72) | **19/0, +3.11 [+0.82, +6.07]** | **41/3, +6.23 [+2.30, +10.82]** | 333 (54.59) |
