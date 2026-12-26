# Deep-Chain PB2-308 GPU Paired Docking Benchmark — 2026-12-24

Status: **POST-SEAL VERIFIED (2772/2772 tasks completed, 0 failures; strict pre-label sealing)**

## 1. Protocol, Provenance & Sealing

- **Prepared manifest**: `/home/jaemin/git/FerrumDock/data/local/pb2-308-v1/pb2_308_bench_2026-12-24/prepared_manifest.json` (`SHA-256 = b7f6188e5e29d5e295fa7213cd23f9c6f06c0b056a18f6675c73674110bb0a62`)
- **Cluster & Hardware**: `lcdd-server` Slurm `gpu` partition (`server3` & `server4`, 2× `NVIDIA GeForce RTX 5070 Ti` 16 GB per node, CC 12.0, driver `595.99.02`, CUDA Driver API `13020`, Ubuntu GLIBC 2.43)
- **Exact GPU Command**: `ferrumdock screen --manifest screen_manifest.json --backend cuda --policy-preset resident-wide@1 --scoring vina --exhaustiveness 1024 --mc-steps 30 --local-evals 128 --num-modes 9 --devices 0,1 --progress` plus arm flags (`G0_deep_default`: `--init-sampler random --pose-ranking default` on `server3`; `G1_deep_wide_core`: `--init-sampler random --pose-ranking empirical-core-v1 --pose-ranking-pool 20` on `server4`; `G2_deep_s05_wide_core`: `--init-sampler torsion-bank --pose-ranking empirical-core-v1 --pose-ranking-pool 20` on `server3`)
- **Pulled Results Archive**: `data/local/pb2-308-v1/pb2_308_gpu_2026-12-24/results_gpu.tar.gz` (`SHA-256 = 94f020de3fa32458c9d4ab76e2ce4880de2c42c751ae227c31efb06c2b1432a1`)
- **Cohort**: 308 targets × 3 seeds `[42, 43, 44]` × 3 arms = **2772 total tasks** (`clean_303 = 303`, `speed36_139 = 139`, tiers `{'strict-275': 275, 'experimental-full-31': 31, 'pocket-cropped-2': 2}`)
- **Evaluator**: `benchmarks/empirical_scoring/eval_pb2_308_gpu.py` (`rdkit 2026.09.3`, `posebusters 0.6.5`)
- **Per-Arm Execution Provenance**:
  - `G0_deep_default`: backend=`cuda`, resident_mc=`True`, init_sampler=`random`, pose_ranking=`default` (pool=`None`), devices=`[0, 1]`, gpus=`['NVIDIA GeForce RTX 5070 Ti']` (CC `['12.0']`, driver API `[13020]`), ptx=`['4d26f6155d362eef8596b2852e1d666e58888b4dc565ae2eec45d196618d3af9']` (`['sm_75/ISA 7.0']`), exe_sha=`['673224bb40a215d19b55151b0369a8c109073f7608c8c96c8b96c0559c3a2e3b']`, batch_wall=`464.5 s` (`7.81M evals/s`), completed=`924/924`
  - `G1_deep_wide_core`: backend=`cuda`, resident_mc=`True`, init_sampler=`random`, pose_ranking=`empirical-core-v1` (pool=`20`), devices=`[0, 1]`, gpus=`['NVIDIA GeForce RTX 5070 Ti']` (CC `['12.0']`, driver API `[13020]`), ptx=`['4d26f6155d362eef8596b2852e1d666e58888b4dc565ae2eec45d196618d3af9']` (`['sm_75/ISA 7.0']`), exe_sha=`['673224bb40a215d19b55151b0369a8c109073f7608c8c96c8b96c0559c3a2e3b']`, batch_wall=`468.4 s` (`7.74M evals/s`), completed=`924/924`
  - `G2_deep_s05_wide_core`: backend=`cuda`, resident_mc=`True`, init_sampler=`torsion-bank`, pose_ranking=`empirical-core-v1` (pool=`20`), devices=`[0, 1]`, gpus=`['NVIDIA GeForce RTX 5070 Ti']` (CC `['12.0']`, driver API `[13020]`), ptx=`['4d26f6155d362eef8596b2852e1d666e58888b4dc565ae2eec45d196618d3af9']` (`['sm_75/ISA 7.0']`), exe_sha=`['673224bb40a215d19b55151b0369a8c109073f7608c8c96c8b96c0559c3a2e3b']`, batch_wall=`469.6 s` (`5.73M evals/s`), completed=`924/924`
- **Sealing**: Phase 1 sealed every task's `poses.pdbqt`/`poses.sdf`/`scores.tsv`/`manifest.json` SHA-256 into `sealed_gpu_receipt.json` (`0.67 s`) without reading `ref_sdf` or `rec_pdb`. Phase 2 verified every sealed `poses.sdf` SHA-256 before computing chiral symmetry RMSD (`AssignStereochemistryFrom3D`), direct RMSD, and PoseBusters 0.6.5 (`379.85 s`).
- **Statistics**: All targets, all seeds, and all failures retained in every denominator; 10,000-draw paired target-cluster bootstrap 95% CIs (`seed = 20261224`).

## 2. Stratified Results

### `full_308` (308 targets, 924 trials/arm)

| Arm | Fails | T1 Sym (%) | T3 | T9 | MRR | T1 Direct (%) | T1 PB (%) | **T1 Joint (%)** | Mean Evals | Med ms (Ovhd) | vs `G0` Sym (G/L, Δ pp, 95% CI) | vs `G0` Joint (G/L, Δ pp, 95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `G0_deep_default` | 0 | 483 (52.27) | 655 | 747 | 0.6271 | 464 (50.22) | 869 (94.05) | 467 (50.54) | 3923844 | 750.9 (+0.0%) | baseline | baseline |
| `G1_deep_wide_core` | 0 | 516 (55.84) | 672 | 760 | 0.6527 | 499 (54.00) | 872 (94.37) | 498 (53.90) | 3923844 | 756.9 (+0.8%) | 49/16, +3.57 [+0.87, +6.39] | 47/16, +3.35 [+0.76, +6.17] |
| `G2_deep_s05_wide_core` | 0 | 516 (55.84) | 674 | 751 | 0.6506 | 500 (54.11) | 871 (94.26) | 501 (54.22) | 2912037 | 761.9 (+1.5%) | 60/27, +3.57 [+0.76, +6.60] | 60/26, +3.68 [+0.87, +6.71] |

`G2_deep_s05_wide_core` vs `G1_deep_wide_core`: Sym `18/18, +0.00 [-1.19, +1.30]`; Joint `19/16, +0.32 [-0.76, +1.52]`.

### `clean_303` (303 targets, 909 trials/arm)

| Arm | Fails | T1 Sym (%) | T3 | T9 | MRR | T1 Direct (%) | T1 PB (%) | **T1 Joint (%)** | Mean Evals | Med ms (Ovhd) | vs `G0` Sym (G/L, Δ pp, 95% CI) | vs `G0` Joint (G/L, Δ pp, 95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `G0_deep_default` | 0 | 483 (53.14) | 655 | 747 | 0.6374 | 464 (51.05) | 854 (93.95) | 467 (51.38) | 3923753 | 744.8 (+0.0%) | baseline | baseline |
| `G1_deep_wide_core` | 0 | 516 (56.77) | 672 | 760 | 0.6635 | 499 (54.90) | 857 (94.28) | 498 (54.79) | 3923753 | 752.5 (+1.0%) | 49/16, +3.63 [+0.88, +6.49] | 47/16, +3.41 [+0.66, +6.16] |
| `G2_deep_s05_wide_core` | 0 | 516 (56.77) | 674 | 751 | 0.6613 | 500 (55.01) | 856 (94.17) | 501 (55.12) | 2912629 | 758.4 (+1.8%) | 60/27, +3.63 [+0.66, +6.60] | 60/26, +3.74 [+0.77, +6.71] |

`G2_deep_s05_wide_core` vs `G1_deep_wide_core`: Sym `18/18, +0.00 [-1.21, +1.32]`; Joint `19/16, +0.33 [-0.88, +1.65]`.

### `speed36_139` (139 targets, 417 trials/arm)

| Arm | Fails | T1 Sym (%) | T3 | T9 | MRR | T1 Direct (%) | T1 PB (%) | **T1 Joint (%)** | Mean Evals | Med ms (Ovhd) | vs `G0` Sym (G/L, Δ pp, 95% CI) | vs `G0` Joint (G/L, Δ pp, 95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `G0_deep_default` | 0 | 218 (52.28) | 301 | 343 | 0.6354 | 208 (49.88) | 400 (95.92) | 218 (52.28) | 3923929 | 727.9 (+0.0%) | baseline | baseline |
| `G1_deep_wide_core` | 0 | 240 (57.55) | 309 | 345 | 0.6672 | 231 (55.40) | 400 (95.92) | 240 (57.55) | 3923929 | 749.5 (+3.0%) | 26/4, +5.28 [+1.44, +9.59] | 26/4, +5.28 [+1.44, +9.59] |
| `G2_deep_s05_wide_core` | 0 | 238 (57.07) | 312 | 343 | 0.6661 | 230 (55.16) | 398 (95.44) | 238 (57.07) | 2922520 | 752.4 (+3.4%) | 29/9, +4.80 [+0.48, +9.35] | 29/9, +4.80 [+0.48, +9.35] |

`G2_deep_s05_wide_core` vs `G1_deep_wide_core`: Sym `7/9, -0.48 [-1.92, +0.96]`; Joint `7/9, -0.48 [-1.92, +0.96]`.

### `strict_275` (275 targets, 825 trials/arm)

| Arm | Fails | T1 Sym (%) | T3 | T9 | MRR | T1 Direct (%) | T1 PB (%) | **T1 Joint (%)** | Mean Evals | Med ms (Ovhd) | vs `G0` Sym (G/L, Δ pp, 95% CI) | vs `G0` Joint (G/L, Δ pp, 95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `G0_deep_default` | 0 | 437 (52.97) | 585 | 667 | 0.6331 | 418 (50.67) | 779 (94.42) | 427 (51.76) | 3924928 | 764.5 (+0.0%) | baseline | baseline |
| `G1_deep_wide_core` | 0 | 469 (56.85) | 601 | 676 | 0.6590 | 453 (54.91) | 781 (94.67) | 457 (55.39) | 3924928 | 767.9 (+0.4%) | 45/13, +3.88 [+0.97, +6.79] | 43/13, +3.64 [+0.85, +6.55] |
| `G2_deep_s05_wide_core` | 0 | 470 (56.97) | 602 | 669 | 0.6582 | 454 (55.03) | 781 (94.67) | 461 (55.88) | 2917177 | 770.4 (+0.8%) | 56/23, +4.00 [+0.85, +7.27] | 56/22, +4.12 [+0.97, +7.27] |

`G2_deep_s05_wide_core` vs `G1_deep_wide_core`: Sym `17/16, +0.12 [-1.21, +1.58]`; Joint `18/14, +0.48 [-0.73, +1.82]`.

### `strict_275_clean` (270 targets, 810 trials/arm)

| Arm | Fails | T1 Sym (%) | T3 | T9 | MRR | T1 Direct (%) | T1 PB (%) | **T1 Joint (%)** | Mean Evals | Med ms (Ovhd) | vs `G0` Sym (G/L, Δ pp, 95% CI) | vs `G0` Joint (G/L, Δ pp, 95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `G0_deep_default` | 0 | 437 (53.95) | 585 | 667 | 0.6448 | 418 (51.60) | 764 (94.32) | 427 (52.72) | 3924846 | 755.9 (+0.0%) | baseline | baseline |
| `G1_deep_wide_core` | 0 | 469 (57.90) | 601 | 676 | 0.6712 | 453 (55.93) | 766 (94.57) | 457 (56.42) | 3924846 | 760.5 (+0.6%) | 45/13, +3.95 [+0.99, +7.16] | 43/13, +3.70 [+0.74, +6.79] |
| `G2_deep_s05_wide_core` | 0 | 470 (58.02) | 602 | 669 | 0.6704 | 454 (56.05) | 766 (94.57) | 461 (56.91) | 2917936 | 766.6 (+1.4%) | 56/23, +4.07 [+0.99, +7.41] | 56/22, +4.20 [+1.11, +7.53] |

`G2_deep_s05_wide_core` vs `G1_deep_wide_core`: Sym `17/16, +0.12 [-1.23, +1.48]`; Joint `18/14, +0.49 [-0.74, +1.85]`.

### `experimental_31` (31 targets, 93 trials/arm)

| Arm | Fails | T1 Sym (%) | T3 | T9 | MRR | T1 Direct (%) | T1 PB (%) | **T1 Joint (%)** | Mean Evals | Med ms (Ovhd) | vs `G0` Sym (G/L, Δ pp, 95% CI) | vs `G0` Joint (G/L, Δ pp, 95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `G0_deep_default` | 0 | 41 (44.09) | 64 | 74 | 0.5551 | 41 (44.09) | 84 (90.32) | 35 (37.63) | 3915354 | 662.1 (+0.0%) | baseline | baseline |
| `G1_deep_wide_core` | 0 | 42 (45.16) | 65 | 78 | 0.5802 | 41 (44.09) | 85 (91.40) | 36 (38.71) | 3915354 | 639.2 (-3.5%) | 4/3, +1.08 [-8.60, +10.75] | 4/3, +1.08 [-8.60, +10.75] |
| `G2_deep_s05_wide_core` | 0 | 41 (44.09) | 66 | 76 | 0.5662 | 41 (44.09) | 84 (90.32) | 35 (37.63) | 2867322 | 627.7 (-5.2%) | 3/3, +0.00 [-9.68, +9.68] | 3/3, +0.00 [-9.68, +9.68] |

`G2_deep_s05_wide_core` vs `G1_deep_wide_core`: Sym `0/1, -1.08 [-3.23, +0.00]`; Joint `0/1, -1.08 [-3.23, +0.00]`.

### `pocket_cropped_2` (2 targets, 6 trials/arm)

| Arm | Fails | T1 Sym (%) | T3 | T9 | MRR | T1 Direct (%) | T1 PB (%) | **T1 Joint (%)** | Mean Evals | Med ms (Ovhd) | vs `G0` Sym (G/L, Δ pp, 95% CI) | vs `G0` Joint (G/L, Δ pp, 95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `G0_deep_default` | 0 | 5 (83.33) | 6 | 6 | 0.9167 | 5 (83.33) | 6 (100.00) | 5 (83.33) | 3906412 | 1941.0 (+0.0%) | baseline | baseline |
| `G1_deep_wide_core` | 0 | 5 (83.33) | 6 | 6 | 0.9167 | 5 (83.33) | 6 (100.00) | 5 (83.33) | 3906412 | 1997.1 (+2.9%) | 0/0, +0.00 [+0.00, +0.00] | 0/0, +0.00 [+0.00, +0.00] |
| `G2_deep_s05_wide_core` | 0 | 5 (83.33) | 6 | 6 | 0.9167 | 5 (83.33) | 6 (100.00) | 5 (83.33) | 2898468 | 2010.4 (+3.6%) | 1/1, +0.00 [+0.00, +0.00] | 1/1, +0.00 [+0.00, +0.00] |

`G2_deep_s05_wide_core` vs `G1_deep_wide_core`: Sym `1/1, +0.00 [+0.00, +0.00]`; Joint `1/1, +0.00 [+0.00, +0.00]`.

## 3. Individual Pocket-Cropped Targets (`7M31_TDR`, `8F4J_PHO`)

| Target | Arm | Seed | Top-1 Sym (Å) | Best Sym (Å) | PB-Valid | Joint | Evals | Wall ms |
| --- | --- | ---: | ---: | ---: | --- | --- | ---: | ---: |
| `7M31_TDR` | `G0_deep_default` | 42 | 0.4896 | 0.4896 | True | True | 3843233 | 460.7 |
| `7M31_TDR` | `G0_deep_default` | 43 | 0.4896 | 0.4896 | True | True | 3798267 | 437.3 |
| `7M31_TDR` | `G0_deep_default` | 44 | 0.4896 | 0.4896 | True | True | 3814115 | 146.7 |
| `7M31_TDR` | `G1_deep_wide_core` | 42 | 0.4896 | 0.4896 | True | True | 3843233 | 441.6 |
| `7M31_TDR` | `G1_deep_wide_core` | 43 | 0.4896 | 0.4896 | True | True | 3798267 | 418.8 |
| `7M31_TDR` | `G1_deep_wide_core` | 44 | 0.4896 | 0.4896 | True | True | 3814115 | 120.5 |
| `7M31_TDR` | `G2_deep_s05_wide_core` | 42 | 0.4896 | 0.4896 | True | True | 2805038 | 492.2 |
| `7M31_TDR` | `G2_deep_s05_wide_core` | 43 | 0.4896 | 0.4896 | True | True | 2794998 | 448.3 |
| `7M31_TDR` | `G2_deep_s05_wide_core` | 44 | 0.4896 | 0.4896 | True | True | 2917692 | 137.2 |
| `8F4J_PHO` | `G0_deep_default` | 42 | 3.0679 | 1.1765 | True | False | 3983849 | 4153.0 |
| `8F4J_PHO` | `G0_deep_default` | 43 | 1.2811 | 1.2811 | True | True | 4017814 | 4376.4 |
| `8F4J_PHO` | `G0_deep_default` | 44 | 1.0125 | 1.0125 | True | True | 3981192 | 3421.3 |
| `8F4J_PHO` | `G1_deep_wide_core` | 42 | 3.0679 | 1.1765 | True | False | 3983849 | 4201.0 |
| `8F4J_PHO` | `G1_deep_wide_core` | 43 | 1.2811 | 1.2811 | True | True | 4017814 | 4353.1 |
| `8F4J_PHO` | `G1_deep_wide_core` | 44 | 1.0125 | 1.0125 | True | True | 3981192 | 3552.7 |
| `8F4J_PHO` | `G2_deep_s05_wide_core` | 42 | 1.7291 | 1.7291 | True | True | 2904990 | 4152.7 |
| `8F4J_PHO` | `G2_deep_s05_wide_core` | 43 | 1.4225 | 1.4225 | True | True | 2970054 | 4367.6 |
| `8F4J_PHO` | `G2_deep_s05_wide_core` | 44 | 3.0682 | 1.1148 | True | False | 2998037 | 3528.5 |

## 4. Walker Completion & Top Per-Target Swaps

- `G0_deep_default`: `chains_short_runs = 923/924`, `min_chains_completed = 938`, `mean_chains_completed = 1003.766`, `sum_total_evaluations = 3625631740`
- `G1_deep_wide_core`: `chains_short_runs = 923/924`, `min_chains_completed = 938`, `mean_chains_completed = 1003.766`, `sum_total_evaluations = 3625631740`
- `G2_deep_s05_wide_core`: `chains_short_runs = 924/924`, `min_chains_completed = 620`, `mean_chains_completed = 745.623`, `sum_total_evaluations = 2690722576`

- **`G1_deep_wide_core_vs_G0_deep_default`** (19 win / 7 loss targets): wins `6YQV_8K2` (+3), `7BTT_F8R` (+3), `7ES1_UDP` (+3), `7F5D_EUO` (+3), `7MYU_ZR7` (+3), `7PRI_7TI` (+3), `7QFM_AY3` (+3), `7R9N_F97` (+3), `7T3E_SLB` (+3), `7UY4_SMI` (+3); losses `7P4C_5OV` (-3), `7PUV_84Z` (-3), `7TM6_GPJ` (-3), `7W06_ITN` (-3), `8FLV_ZB9` (-2), `7ROU_66I` (-1), `8B8H_OJQ` (-1)
- **`G2_deep_s05_wide_core_vs_G0_deep_default`** (24 win / 12 loss targets): wins `6YQV_8K2` (+3), `7D5C_GV6` (+3), `7ES1_UDP` (+3), `7F5D_EUO` (+3), `7MYU_ZR7` (+3), `7PRI_7TI` (+3), `7QFM_AY3` (+3), `7R9N_F97` (+3), `7T3E_SLB` (+3), `7UY4_SMI` (+3); losses `7P4C_5OV` (-3), `7PUV_84Z` (-3), `7TM6_GPJ` (-3), `7W06_ITN` (-3), `7ROU_66I` (-2), `8B8H_OJQ` (-2), `7F51_BA7` (-1), `7L5F_XNG` (-1), `7N03_ZRP` (-1), `7VYJ_CA0` (-1)
- **`G2_deep_s05_wide_core_vs_G1_deep_wide_core`** (10 win / 10 loss targets): wins `7D5C_GV6` (+3), `5SD5_HWI` (+2), `6YMS_OZH` (+1), `7BCP_GCO` (+1), `7ED2_A3P` (+1), `7F8T_FAD` (+1), `7MSR_DCA` (+1), `7PL1_SFG` (+1), `7WCF_ACP` (+1), `8FLV_ZB9` (+1); losses `6YYO_Q1K` (-1), `7BTT_F8R` (-1), `7F51_BA7` (-1), `7L5F_XNG` (-1), `7N03_ZRP` (-1), `7Q27_8KC` (-1), `7ROU_66I` (-1), `7VYJ_CA0` (-1), `8B8H_OJQ` (-1), `8DP2_UMA` (-1)
