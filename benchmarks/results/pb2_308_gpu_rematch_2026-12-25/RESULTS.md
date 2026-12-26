# Deep-Chain PB2-308 GPU Paired Docking Benchmark — 2026-12-24

Status: **POST-SEAL VERIFIED (6468/6468 tasks completed, 0 failures; strict pre-label sealing)**

## 1. Protocol, Provenance & Sealing

- **Prepared manifest**: `/home/jaemin/git/FerrumDock/data/local/pb2-308-v1/pb2_308_bench_2026-12-24/prepared_manifest.json` (`SHA-256 = b7f6188e5e29d5e295fa7213cd23f9c6f06c0b056a18f6675c73674110bb0a62`)
- **Cluster & Hardware**: `lcdd-server` Slurm `gpu` partition (`server3` & `server4`, 2× `NVIDIA GeForce RTX 5070 Ti` 16 GB per node, CC 12.0, driver `595.99.02`, CUDA Driver API `13020`, Ubuntu GLIBC 2.43)
- **Exact GPU Command**: `ferrumdock screen --manifest screen_manifest.json --backend cuda --policy-preset resident-wide@1 --scoring vina --exhaustiveness 1024 --mc-steps 30 --local-evals 128 --num-modes 9 --devices 0,1 --progress` plus arm flags (`G0_deep_default`: `--init-sampler random --pose-ranking default` on `server3`; `G1_deep_wide_core`: `--init-sampler random --pose-ranking empirical-core-v1 --pose-ranking-pool 20` on `server4`; `G2_deep_s05_wide_core`: `--init-sampler torsion-bank --pose-ranking empirical-core-v1 --pose-ranking-pool 20` on `server3`)
- **Pulled Results Archive**: `data/local/pb2-308-v1/pb2_308_gpu_2026-12-24/results_gpu.tar.gz` (`SHA-256 = 94f020de3fa32458c9d4ab76e2ce4880de2c42c751ae227c31efb06c2b1432a1`)
- **Cohort**: 308 targets × 3 seeds `[42, 43, 44]` × 7 arms = **6468 total tasks** (`clean_303 = 303`, `speed36_139 = 139`, `unseen_169 = 169`, `unseen_169_clean = 164`, tiers `{'strict-275': 275, 'experimental-full-31': 31, 'pocket-cropped-2': 2}`)
- **Evaluator**: `benchmarks/empirical_scoring/eval_pb2_308_gpu.py` (`rdkit 2026.09.3`, `posebusters 0.6.5`)
- **Per-Arm Execution Provenance**:
  - `G0_deep_default`: backend=`cuda`, resident_mc=`True`, init_sampler=`random`, pose_ranking=`default` (pool=`None`), devices=`[0, 1]`, gpus=`['NVIDIA GeForce RTX 5070 Ti']` (CC `['12.0']`, driver API `[13020]`), ptx=`['4d26f6155d362eef8596b2852e1d666e58888b4dc565ae2eec45d196618d3af9']` (`['sm_75/ISA 7.0']`), exe_sha=`['673224bb40a215d19b55151b0369a8c109073f7608c8c96c8b96c0559c3a2e3b']`, batch_wall=`464.5 s` (`7.81M evals/s`), completed=`924/924`
  - `G1_deep_wide_core`: backend=`cuda`, resident_mc=`True`, init_sampler=`random`, pose_ranking=`empirical-core-v1` (pool=`20`), devices=`[0, 1]`, gpus=`['NVIDIA GeForce RTX 5070 Ti']` (CC `['12.0']`, driver API `[13020]`), ptx=`['4d26f6155d362eef8596b2852e1d666e58888b4dc565ae2eec45d196618d3af9']` (`['sm_75/ISA 7.0']`), exe_sha=`['673224bb40a215d19b55151b0369a8c109073f7608c8c96c8b96c0559c3a2e3b']`, batch_wall=`468.4 s` (`7.74M evals/s`), completed=`924/924`
  - `G2_deep_s05_wide_core`: backend=`cuda`, resident_mc=`True`, init_sampler=`torsion-bank`, pose_ranking=`empirical-core-v1` (pool=`20`), devices=`[0, 1]`, gpus=`['NVIDIA GeForce RTX 5070 Ti']` (CC `['12.0']`, driver API `[13020]`), ptx=`['4d26f6155d362eef8596b2852e1d666e58888b4dc565ae2eec45d196618d3af9']` (`['sm_75/ISA 7.0']`), exe_sha=`['673224bb40a215d19b55151b0369a8c109073f7608c8c96c8b96c0559c3a2e3b']`, batch_wall=`469.6 s` (`5.73M evals/s`), completed=`924/924`
  - `G3_deep_v2_promoted`: backend=`cuda`, resident_mc=`True`, init_sampler=`torsion-bank`, pose_ranking=`empirical-core-v2` (pool=`50`), devices=`[0, 1]`, gpus=`['NVIDIA GeForce RTX 5070 Ti']` (CC `['12.0']`, driver API `[13020]`), ptx=`['4d26f6155d362eef8596b2852e1d666e58888b4dc565ae2eec45d196618d3af9']` (`['sm_75/ISA 7.0']`), exe_sha=`['d38d663099af9e2ed08a3645ab6cd801d607b890bfd1c49658665a6cefaeeb6f']`, batch_wall=`507.5 s` (`7.15M evals/s`), completed=`924/924`
  - `G4_deep_core_v1_r1_r2_s05`: backend=`cuda`, resident_mc=`True`, init_sampler=`torsion-bank`, pose_ranking=`empirical-core-v1` (pool=`50`), devices=`[0, 1]`, gpus=`['NVIDIA GeForce RTX 5070 Ti']` (CC `['12.0']`, driver API `[13020]`), ptx=`['4d26f6155d362eef8596b2852e1d666e58888b4dc565ae2eec45d196618d3af9']` (`['sm_75/ISA 7.0']`), exe_sha=`['d38d663099af9e2ed08a3645ab6cd801d607b890bfd1c49658665a6cefaeeb6f']`, batch_wall=`497.6 s` (`7.29M evals/s`), completed=`924/924`
  - `G5_deep_core_v1_p20_r2_s05`: backend=`cuda`, resident_mc=`True`, init_sampler=`torsion-bank`, pose_ranking=`empirical-core-v1` (pool=`20`), devices=`[0, 1]`, gpus=`['NVIDIA GeForce RTX 5070 Ti']` (CC `['12.0']`, driver API `[13020]`), ptx=`['4d26f6155d362eef8596b2852e1d666e58888b4dc565ae2eec45d196618d3af9']` (`['sm_75/ISA 7.0']`), exe_sha=`['d38d663099af9e2ed08a3645ab6cd801d607b890bfd1c49658665a6cefaeeb6f']`, batch_wall=`490.5 s` (`7.39M evals/s`), completed=`924/924`
  - `G6_deep_core_v1_p20_r2_random`: backend=`cuda`, resident_mc=`True`, init_sampler=`random`, pose_ranking=`empirical-core-v1` (pool=`20`), devices=`[0, 1]`, gpus=`['NVIDIA GeForce RTX 5070 Ti']` (CC `['12.0']`, driver API `[13020]`), ptx=`['4d26f6155d362eef8596b2852e1d666e58888b4dc565ae2eec45d196618d3af9']` (`['sm_75/ISA 7.0']`), exe_sha=`['d38d663099af9e2ed08a3645ab6cd801d607b890bfd1c49658665a6cefaeeb6f']`, batch_wall=`467.2 s` (`7.76M evals/s`), completed=`924/924`
- **Sealing**: Phase 1 sealed every task's `poses.pdbqt`/`poses.sdf`/`scores.tsv`/`manifest.json` SHA-256 into `sealed_gpu_receipt.json` (`1.44 s`) without reading `ref_sdf` or `rec_pdb`. Phase 2 verified every sealed `poses.sdf` SHA-256 before computing chiral symmetry RMSD (`AssignStereochemistryFrom3D`), direct RMSD, and PoseBusters 0.6.5 (`263.96 s`).
- **Statistics**: All targets, all seeds, and all failures retained in every denominator; 10,000-draw paired target-cluster bootstrap 95% CIs (`seed = 20261224`).

## 2. Stratified Results

### `full_308` (308 targets, 924 trials/arm)

| Arm | Fails | T1 Sym (%) | T3 | T9 | MRR | T1 Direct (%) | T1 PB (%) | **T1 Joint (%)** | Mean Evals | Med ms (Ovhd) | vs `G0` Sym (G/L, Δ pp, 95% CI) | vs `G0` Joint (G/L, Δ pp, 95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `G0_deep_default` | 0 | 483 (52.27) | 655 | 747 | 0.6271 | 464 (50.22) | 869 (94.05) | 467 (50.54) | 3923844 | 750.9 (+0.0%) | baseline | baseline |
| `G1_deep_wide_core` | 0 | 516 (55.84) | 672 | 760 | 0.6527 | 499 (54.00) | 872 (94.37) | 498 (53.90) | 3923844 | 756.9 (+0.8%) | 49/16, +3.57 [+0.87, +6.39] | 47/16, +3.35 [+0.76, +6.17] |
| `G2_deep_s05_wide_core` | 0 | 516 (55.84) | 674 | 751 | 0.6506 | 500 (54.11) | 871 (94.26) | 501 (54.22) | 2912037 | 761.9 (+1.5%) | 60/27, +3.57 [+0.76, +6.60] | 60/26, +3.68 [+0.87, +6.71] |
| `G3_deep_v2_promoted` | 0 | 498 (53.90) | 663 | 750 | 0.6376 | 479 (51.84) | 881 (95.35) | 485 (52.49) | 3924205 | 792.9 (+5.6%) | 57/42, +1.62 [-1.62, +4.87] | 59/41, +1.95 [-1.30, +5.41] |
| `G4_deep_core_v1_r1_r2_s05` | 0 | 495 (53.57) | 660 | 756 | 0.6354 | 479 (51.84) | 888 (96.10) | 488 (52.81) | 3924205 | 785.0 (+4.5%) | 44/32, +1.30 [-1.52, +4.22] | 49/28, +2.27 [-0.54, +5.19] |
| `G5_deep_core_v1_p20_r2_s05` | 0 | 496 (53.68) | 665 | 759 | 0.6376 | 482 (52.16) | 882 (95.45) | 486 (52.60) | 3924205 | 794.6 (+5.8%) | 46/33, +1.41 [-1.41, +4.44] | 48/29, +2.06 [-0.76, +4.98] |
| `G6_deep_core_v1_p20_r2_random` | 0 | 510 (55.19) | 669 | 757 | 0.6478 | 491 (53.14) | 879 (95.13) | 496 (53.68) | 3923844 | 741.7 (-1.2%) | 46/19, +2.92 [+0.22, +5.84] | 45/16, +3.14 [+0.54, +5.95] |

`G2_deep_s05_wide_core` vs `G1_deep_wide_core`: Sym `18/18, +0.00 [-1.19, +1.30]`; Joint `19/16, +0.32 [-0.76, +1.52]`.

### `clean_303` (303 targets, 909 trials/arm)

| Arm | Fails | T1 Sym (%) | T3 | T9 | MRR | T1 Direct (%) | T1 PB (%) | **T1 Joint (%)** | Mean Evals | Med ms (Ovhd) | vs `G0` Sym (G/L, Δ pp, 95% CI) | vs `G0` Joint (G/L, Δ pp, 95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `G0_deep_default` | 0 | 483 (53.14) | 655 | 747 | 0.6374 | 464 (51.05) | 854 (93.95) | 467 (51.38) | 3923753 | 744.8 (+0.0%) | baseline | baseline |
| `G1_deep_wide_core` | 0 | 516 (56.77) | 672 | 760 | 0.6635 | 499 (54.90) | 857 (94.28) | 498 (54.79) | 3923753 | 752.5 (+1.0%) | 49/16, +3.63 [+0.88, +6.49] | 47/16, +3.41 [+0.66, +6.16] |
| `G2_deep_s05_wide_core` | 0 | 516 (56.77) | 674 | 751 | 0.6613 | 500 (55.01) | 856 (94.17) | 501 (55.12) | 2912629 | 758.4 (+1.8%) | 60/27, +3.63 [+0.66, +6.60] | 60/26, +3.74 [+0.77, +6.71] |
| `G3_deep_v2_promoted` | 0 | 498 (54.79) | 663 | 750 | 0.6481 | 479 (52.70) | 866 (95.27) | 485 (53.36) | 3924057 | 782.3 (+5.0%) | 57/42, +1.65 [-1.65, +4.95] | 59/41, +1.98 [-1.32, +5.28] |
| `G4_deep_core_v1_r1_r2_s05` | 0 | 495 (54.46) | 660 | 756 | 0.6459 | 479 (52.70) | 873 (96.04) | 488 (53.69) | 3924057 | 783.5 (+5.2%) | 44/32, +1.32 [-1.65, +4.18] | 49/28, +2.31 [-0.66, +5.17] |
| `G5_deep_core_v1_p20_r2_s05` | 0 | 496 (54.57) | 665 | 759 | 0.6481 | 482 (53.03) | 867 (95.38) | 486 (53.47) | 3924057 | 784.2 (+5.3%) | 46/33, +1.43 [-1.54, +4.40] | 48/29, +2.09 [-0.77, +4.95] |
| `G6_deep_core_v1_p20_r2_random` | 0 | 510 (56.11) | 669 | 757 | 0.6584 | 491 (54.02) | 864 (95.05) | 496 (54.57) | 3923753 | 733.2 (-1.6%) | 46/19, +2.97 [+0.11, +5.83] | 45/16, +3.19 [+0.44, +5.94] |

`G2_deep_s05_wide_core` vs `G1_deep_wide_core`: Sym `18/18, +0.00 [-1.21, +1.32]`; Joint `19/16, +0.33 [-0.88, +1.65]`.

### `speed36_139` (139 targets, 417 trials/arm)

| Arm | Fails | T1 Sym (%) | T3 | T9 | MRR | T1 Direct (%) | T1 PB (%) | **T1 Joint (%)** | Mean Evals | Med ms (Ovhd) | vs `G0` Sym (G/L, Δ pp, 95% CI) | vs `G0` Joint (G/L, Δ pp, 95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `G0_deep_default` | 0 | 218 (52.28) | 301 | 343 | 0.6354 | 208 (49.88) | 400 (95.92) | 218 (52.28) | 3923929 | 727.9 (+0.0%) | baseline | baseline |
| `G1_deep_wide_core` | 0 | 240 (57.55) | 309 | 345 | 0.6672 | 231 (55.40) | 400 (95.92) | 240 (57.55) | 3923929 | 749.5 (+3.0%) | 26/4, +5.28 [+1.44, +9.59] | 26/4, +5.28 [+1.44, +9.59] |
| `G2_deep_s05_wide_core` | 0 | 238 (57.07) | 312 | 343 | 0.6661 | 230 (55.16) | 398 (95.44) | 238 (57.07) | 2922520 | 752.4 (+3.4%) | 29/9, +4.80 [+0.48, +9.35] | 29/9, +4.80 [+0.48, +9.35] |
| `G3_deep_v2_promoted` | 0 | 238 (57.07) | 308 | 341 | 0.6639 | 226 (54.20) | 400 (95.92) | 235 (56.35) | 3923950 | 777.9 (+6.9%) | 32/12, +4.80 [+0.24, +9.59] | 32/15, +4.08 [-0.72, +9.11] |
| `G4_deep_core_v1_r1_r2_s05` | 0 | 234 (56.12) | 308 | 341 | 0.6575 | 226 (54.20) | 404 (96.88) | 234 (56.12) | 3923950 | 775.4 (+6.5%) | 26/10, +3.84 [-0.24, +8.15] | 26/10, +3.84 [-0.24, +8.15] |
| `G5_deep_core_v1_p20_r2_s05` | 0 | 233 (55.88) | 309 | 345 | 0.6578 | 226 (54.20) | 402 (96.40) | 233 (55.88) | 3923950 | 778.5 (+7.0%) | 26/11, +3.60 [-0.48, +7.91] | 26/11, +3.60 [-0.48, +7.91] |
| `G6_deep_core_v1_p20_r2_random` | 0 | 240 (57.55) | 309 | 345 | 0.6669 | 231 (55.40) | 403 (96.64) | 240 (57.55) | 3923929 | 732.9 (+0.7%) | 26/4, +5.28 [+1.44, +9.59] | 26/4, +5.28 [+1.44, +9.59] |

`G2_deep_s05_wide_core` vs `G1_deep_wide_core`: Sym `7/9, -0.48 [-1.92, +0.96]`; Joint `7/9, -0.48 [-1.92, +0.96]`.

### `unseen_169` (169 targets, 507 trials/arm)

| Arm | Fails | T1 Sym (%) | T3 | T9 | MRR | T1 Direct (%) | T1 PB (%) | **T1 Joint (%)** | Mean Evals | Med ms (Ovhd) | vs `G0` Sym (G/L, Δ pp, 95% CI) | vs `G0` Joint (G/L, Δ pp, 95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `G0_deep_default` | 0 | 265 (52.27) | 354 | 404 | 0.6202 | 256 (50.49) | 469 (92.50) | 249 (49.11) | 3923774 | 769.1 (+0.0%) | baseline | baseline |
| `G1_deep_wide_core` | 0 | 276 (54.44) | 363 | 415 | 0.6408 | 268 (52.86) | 472 (93.10) | 258 (50.89) | 3923774 | 765.6 (-0.5%) | 23/12, +2.17 [-1.58, +5.92] | 21/12, +1.78 [-1.78, +5.52] |
| `G2_deep_s05_wide_core` | 0 | 278 (54.83) | 362 | 408 | 0.6379 | 270 (53.25) | 473 (93.29) | 263 (51.87) | 2903416 | 777.6 (+1.1%) | 31/18, +2.56 [-1.38, +6.51] | 31/17, +2.76 [-1.18, +6.90] |
| `G3_deep_v2_promoted` | 0 | 260 (51.28) | 355 | 409 | 0.6159 | 253 (49.90) | 481 (94.87) | 250 (49.31) | 3924414 | 808.3 (+5.1%) | 25/30, -0.99 [-5.72, +3.55] | 27/26, +0.20 [-4.54, +4.73] |
| `G4_deep_core_v1_r1_r2_s05` | 0 | 261 (51.48) | 352 | 415 | 0.6172 | 253 (49.90) | 484 (95.46) | 254 (50.10) | 3924414 | 806.0 (+4.8%) | 18/22, -0.79 [-4.73, +3.16] | 23/18, +0.99 [-2.96, +5.13] |
| `G5_deep_core_v1_p20_r2_s05` | 0 | 263 (51.87) | 356 | 414 | 0.6209 | 256 (50.49) | 480 (94.67) | 253 (49.90) | 3924414 | 803.1 (+4.4%) | 20/22, -0.39 [-4.54, +3.55] | 22/18, +0.79 [-3.16, +4.73] |
| `G6_deep_core_v1_p20_r2_random` | 0 | 270 (53.25) | 360 | 412 | 0.6320 | 260 (51.28) | 476 (93.89) | 256 (50.49) | 3923774 | 756.2 (-1.7%) | 20/15, +0.99 [-2.76, +4.73] | 19/12, +1.38 [-1.97, +4.93] |

`G2_deep_s05_wide_core` vs `G1_deep_wide_core`: Sym `11/9, +0.39 [-1.38, +2.37]`; Joint `12/7, +0.99 [-0.59, +2.96]`.

### `unseen_169_clean` (164 targets, 492 trials/arm)

| Arm | Fails | T1 Sym (%) | T3 | T9 | MRR | T1 Direct (%) | T1 PB (%) | **T1 Joint (%)** | Mean Evals | Med ms (Ovhd) | vs `G0` Sym (G/L, Δ pp, 95% CI) | vs `G0` Joint (G/L, Δ pp, 95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `G0_deep_default` | 0 | 265 (53.86) | 354 | 404 | 0.6391 | 256 (52.03) | 454 (92.28) | 249 (50.61) | 3923604 | 756.1 (+0.0%) | baseline | baseline |
| `G1_deep_wide_core` | 0 | 276 (56.10) | 363 | 415 | 0.6604 | 268 (54.47) | 457 (92.89) | 258 (52.44) | 3923604 | 755.0 (-0.1%) | 23/12, +2.24 [-1.63, +6.10] | 21/12, +1.83 [-1.83, +5.69] |
| `G2_deep_s05_wide_core` | 0 | 278 (56.50) | 362 | 408 | 0.6573 | 270 (54.88) | 458 (93.09) | 263 (53.46) | 2904246 | 761.4 (+0.7%) | 31/18, +2.64 [-1.42, +6.91] | 31/17, +2.85 [-1.22, +7.11] |
| `G3_deep_v2_promoted` | 0 | 260 (52.85) | 355 | 409 | 0.6346 | 253 (51.42) | 466 (94.72) | 250 (50.81) | 3924148 | 796.6 (+5.4%) | 25/30, -1.02 [-5.69, +3.66] | 27/26, +0.20 [-4.47, +4.88] |
| `G4_deep_core_v1_r1_r2_s05` | 0 | 261 (53.05) | 352 | 415 | 0.6361 | 253 (51.42) | 469 (95.33) | 254 (51.63) | 3924148 | 787.9 (+4.2%) | 18/22, -0.81 [-4.88, +3.25] | 23/18, +1.02 [-3.05, +5.08] |
| `G5_deep_core_v1_p20_r2_s05` | 0 | 263 (53.46) | 356 | 414 | 0.6399 | 256 (52.03) | 465 (94.51) | 253 (51.42) | 3924148 | 790.1 (+4.5%) | 20/22, -0.41 [-4.67, +3.86] | 22/18, +0.81 [-3.25, +4.88] |
| `G6_deep_core_v1_p20_r2_random` | 0 | 270 (54.88) | 360 | 412 | 0.6513 | 260 (52.85) | 461 (93.70) | 256 (52.03) | 3923604 | 738.0 (-2.4%) | 20/15, +1.02 [-2.85, +4.88] | 19/12, +1.42 [-2.24, +5.08] |

`G2_deep_s05_wide_core` vs `G1_deep_wide_core`: Sym `11/9, +0.41 [-1.42, +2.44]`; Joint `12/7, +1.02 [-0.61, +3.05]`.

### `strict_275` (275 targets, 825 trials/arm)

| Arm | Fails | T1 Sym (%) | T3 | T9 | MRR | T1 Direct (%) | T1 PB (%) | **T1 Joint (%)** | Mean Evals | Med ms (Ovhd) | vs `G0` Sym (G/L, Δ pp, 95% CI) | vs `G0` Joint (G/L, Δ pp, 95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `G0_deep_default` | 0 | 437 (52.97) | 585 | 667 | 0.6331 | 418 (50.67) | 779 (94.42) | 427 (51.76) | 3924928 | 764.5 (+0.0%) | baseline | baseline |
| `G1_deep_wide_core` | 0 | 469 (56.85) | 601 | 676 | 0.6590 | 453 (54.91) | 781 (94.67) | 457 (55.39) | 3924928 | 767.9 (+0.4%) | 45/13, +3.88 [+0.97, +6.79] | 43/13, +3.64 [+0.85, +6.55] |
| `G2_deep_s05_wide_core` | 0 | 470 (56.97) | 602 | 669 | 0.6582 | 454 (55.03) | 781 (94.67) | 461 (55.88) | 2917177 | 770.4 (+0.8%) | 56/23, +4.00 [+0.85, +7.27] | 56/22, +4.12 [+0.97, +7.27] |
| `G3_deep_v2_promoted` | 0 | 455 (55.15) | 594 | 670 | 0.6469 | 436 (52.85) | 789 (95.64) | 445 (53.94) | 3925849 | 808.3 (+5.7%) | 56/38, +2.18 [-1.33, +5.82] | 55/37, +2.18 [-1.33, +5.82] |
| `G4_deep_core_v1_r1_r2_s05` | 0 | 453 (54.91) | 589 | 672 | 0.6437 | 437 (52.97) | 796 (96.48) | 449 (54.42) | 3925849 | 795.6 (+4.1%) | 43/27, +1.94 [-1.21, +5.09] | 45/23, +2.67 [-0.36, +5.82] |
| `G5_deep_core_v1_p20_r2_s05` | 0 | 454 (55.03) | 597 | 678 | 0.6471 | 440 (53.33) | 793 (96.12) | 450 (54.55) | 3925849 | 804.6 (+5.2%) | 45/28, +2.06 [-1.09, +5.21] | 47/24, +2.79 [-0.36, +5.94] |
| `G6_deep_core_v1_p20_r2_random` | 0 | 466 (56.48) | 598 | 673 | 0.6552 | 448 (54.30) | 788 (95.52) | 458 (55.52) | 3924928 | 756.5 (-1.0%) | 45/16, +3.52 [+0.61, +6.55] | 44/13, +3.76 [+0.97, +6.67] |

`G2_deep_s05_wide_core` vs `G1_deep_wide_core`: Sym `17/16, +0.12 [-1.21, +1.58]`; Joint `18/14, +0.48 [-0.73, +1.82]`.

### `strict_275_clean` (270 targets, 810 trials/arm)

| Arm | Fails | T1 Sym (%) | T3 | T9 | MRR | T1 Direct (%) | T1 PB (%) | **T1 Joint (%)** | Mean Evals | Med ms (Ovhd) | vs `G0` Sym (G/L, Δ pp, 95% CI) | vs `G0` Joint (G/L, Δ pp, 95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `G0_deep_default` | 0 | 437 (53.95) | 585 | 667 | 0.6448 | 418 (51.60) | 764 (94.32) | 427 (52.72) | 3924846 | 755.9 (+0.0%) | baseline | baseline |
| `G1_deep_wide_core` | 0 | 469 (57.90) | 601 | 676 | 0.6712 | 453 (55.93) | 766 (94.57) | 457 (56.42) | 3924846 | 760.5 (+0.6%) | 45/13, +3.95 [+0.99, +7.16] | 43/13, +3.70 [+0.74, +6.79] |
| `G2_deep_s05_wide_core` | 0 | 470 (58.02) | 602 | 669 | 0.6704 | 454 (56.05) | 766 (94.57) | 461 (56.91) | 2917936 | 766.6 (+1.4%) | 56/23, +4.07 [+0.99, +7.41] | 56/22, +4.20 [+1.11, +7.53] |
| `G3_deep_v2_promoted` | 0 | 455 (56.17) | 594 | 670 | 0.6589 | 436 (53.83) | 774 (95.56) | 445 (54.94) | 3925714 | 797.7 (+5.5%) | 56/38, +2.22 [-1.36, +5.93] | 55/37, +2.22 [-1.36, +5.93] |
| `G4_deep_core_v1_r1_r2_s05` | 0 | 453 (55.93) | 589 | 672 | 0.6556 | 437 (53.95) | 781 (96.42) | 449 (55.43) | 3925714 | 788.5 (+4.3%) | 43/27, +1.98 [-1.11, +5.31] | 45/23, +2.72 [-0.37, +5.93] |
| `G5_deep_core_v1_p20_r2_s05` | 0 | 454 (56.05) | 597 | 678 | 0.6591 | 440 (54.32) | 778 (96.05) | 450 (55.56) | 3925714 | 801.5 (+6.0%) | 45/28, +2.10 [-1.11, +5.43] | 47/24, +2.84 [-0.25, +6.17] |
| `G6_deep_core_v1_p20_r2_random` | 0 | 466 (57.53) | 598 | 673 | 0.6674 | 448 (55.31) | 773 (95.43) | 458 (56.54) | 3924846 | 745.2 (-1.4%) | 45/16, +3.58 [+0.49, +6.91] | 44/13, +3.83 [+0.86, +7.04] |

`G2_deep_s05_wide_core` vs `G1_deep_wide_core`: Sym `17/16, +0.12 [-1.23, +1.48]`; Joint `18/14, +0.49 [-0.74, +1.85]`.

### `experimental_31` (31 targets, 93 trials/arm)

| Arm | Fails | T1 Sym (%) | T3 | T9 | MRR | T1 Direct (%) | T1 PB (%) | **T1 Joint (%)** | Mean Evals | Med ms (Ovhd) | vs `G0` Sym (G/L, Δ pp, 95% CI) | vs `G0` Joint (G/L, Δ pp, 95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `G0_deep_default` | 0 | 41 (44.09) | 64 | 74 | 0.5551 | 41 (44.09) | 84 (90.32) | 35 (37.63) | 3915354 | 662.1 (+0.0%) | baseline | baseline |
| `G1_deep_wide_core` | 0 | 42 (45.16) | 65 | 78 | 0.5802 | 41 (44.09) | 85 (91.40) | 36 (38.71) | 3915354 | 639.2 (-3.5%) | 4/3, +1.08 [-8.60, +10.75] | 4/3, +1.08 [-8.60, +10.75] |
| `G2_deep_s05_wide_core` | 0 | 41 (44.09) | 66 | 76 | 0.5662 | 41 (44.09) | 84 (90.32) | 35 (37.63) | 2867322 | 627.7 (-5.2%) | 3/3, +0.00 [-9.68, +9.68] | 3/3, +0.00 [-9.68, +9.68] |
| `G3_deep_v2_promoted` | 0 | 39 (41.94) | 63 | 74 | 0.5418 | 39 (41.94) | 86 (92.47) | 36 (38.71) | 3910966 | 659.2 (-0.4%) | 1/3, -2.15 [-9.68, +3.23] | 4/3, +1.08 [-8.60, +10.75] |
| `G4_deep_core_v1_r1_r2_s05` | 0 | 39 (41.94) | 65 | 78 | 0.5579 | 39 (41.94) | 86 (92.47) | 36 (38.71) | 3910966 | 654.3 (-1.2%) | 1/3, -2.15 [-9.68, +3.23] | 4/3, +1.08 [-8.60, +10.75] |
| `G5_deep_core_v1_p20_r2_s05` | 0 | 39 (41.94) | 62 | 75 | 0.5498 | 39 (41.94) | 83 (89.25) | 33 (35.48) | 3910966 | 674.5 (+1.9%) | 1/3, -2.15 [-9.68, +3.23] | 1/3, -2.15 [-9.68, +3.23] |
| `G6_deep_core_v1_p20_r2_random` | 0 | 39 (41.94) | 65 | 78 | 0.5640 | 38 (40.86) | 85 (91.40) | 33 (35.48) | 3915354 | 635.5 (-4.0%) | 1/3, -2.15 [-9.68, +3.23] | 1/3, -2.15 [-9.68, +3.23] |

`G2_deep_s05_wide_core` vs `G1_deep_wide_core`: Sym `0/1, -1.08 [-3.23, +0.00]`; Joint `0/1, -1.08 [-3.23, +0.00]`.

### `pocket_cropped_2` (2 targets, 6 trials/arm)

| Arm | Fails | T1 Sym (%) | T3 | T9 | MRR | T1 Direct (%) | T1 PB (%) | **T1 Joint (%)** | Mean Evals | Med ms (Ovhd) | vs `G0` Sym (G/L, Δ pp, 95% CI) | vs `G0` Joint (G/L, Δ pp, 95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `G0_deep_default` | 0 | 5 (83.33) | 6 | 6 | 0.9167 | 5 (83.33) | 6 (100.00) | 5 (83.33) | 3906412 | 1941.0 (+0.0%) | baseline | baseline |
| `G1_deep_wide_core` | 0 | 5 (83.33) | 6 | 6 | 0.9167 | 5 (83.33) | 6 (100.00) | 5 (83.33) | 3906412 | 1997.1 (+2.9%) | 0/0, +0.00 [+0.00, +0.00] | 0/0, +0.00 [+0.00, +0.00] |
| `G2_deep_s05_wide_core` | 0 | 5 (83.33) | 6 | 6 | 0.9167 | 5 (83.33) | 6 (100.00) | 5 (83.33) | 2898468 | 2010.4 (+3.6%) | 1/1, +0.00 [+0.00, +0.00] | 1/1, +0.00 [+0.00, +0.00] |
| `G3_deep_v2_promoted` | 0 | 4 (66.67) | 6 | 6 | 0.8333 | 4 (66.67) | 6 (100.00) | 4 (66.67) | 3903390 | 2046.3 (+5.4%) | 0/1, -16.67 [-33.33, +0.00] | 0/1, -16.67 [-33.33, +0.00] |
| `G4_deep_core_v1_r1_r2_s05` | 0 | 3 (50.00) | 6 | 6 | 0.6944 | 3 (50.00) | 6 (100.00) | 3 (50.00) | 3903390 | 2072.4 (+6.8%) | 0/2, -33.33 [-66.67, +0.00] | 0/2, -33.33 [-66.67, +0.00] |
| `G5_deep_core_v1_p20_r2_s05` | 0 | 3 (50.00) | 6 | 6 | 0.6944 | 3 (50.00) | 6 (100.00) | 3 (50.00) | 3903390 | 2073.6 (+6.8%) | 0/2, -33.33 [-66.67, +0.00] | 0/2, -33.33 [-66.67, +0.00] |
| `G6_deep_core_v1_p20_r2_random` | 0 | 5 (83.33) | 6 | 6 | 0.9167 | 5 (83.33) | 6 (100.00) | 5 (83.33) | 3906412 | 1990.6 (+2.5%) | 0/0, +0.00 [+0.00, +0.00] | 0/0, +0.00 [+0.00, +0.00] |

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
| `7M31_TDR` | `G3_deep_v2_promoted` | 42 | 0.4896 | 0.4896 | True | True | 3843233 | 433.1 |
| `7M31_TDR` | `G3_deep_v2_promoted` | 43 | 0.4896 | 0.4896 | True | True | 3798267 | 425.1 |
| `7M31_TDR` | `G3_deep_v2_promoted` | 44 | 0.4896 | 0.4896 | True | True | 3814115 | 135.1 |
| `7M31_TDR` | `G4_deep_core_v1_r1_r2_s05` | 42 | 0.4896 | 0.4896 | True | True | 3843233 | 453.6 |
| `7M31_TDR` | `G4_deep_core_v1_r1_r2_s05` | 43 | 0.4896 | 0.4896 | True | True | 3798267 | 442.0 |
| `7M31_TDR` | `G4_deep_core_v1_r1_r2_s05` | 44 | 0.4896 | 0.4896 | True | True | 3814115 | 140.0 |
| `7M31_TDR` | `G5_deep_core_v1_p20_r2_s05` | 42 | 0.4896 | 0.4896 | True | True | 3843233 | 429.9 |
| `7M31_TDR` | `G5_deep_core_v1_p20_r2_s05` | 43 | 0.4896 | 0.4896 | True | True | 3798267 | 447.2 |
| `7M31_TDR` | `G5_deep_core_v1_p20_r2_s05` | 44 | 0.4896 | 0.4896 | True | True | 3814115 | 120.2 |
| `7M31_TDR` | `G6_deep_core_v1_p20_r2_random` | 42 | 0.4896 | 0.4896 | True | True | 3843233 | 437.8 |
| `7M31_TDR` | `G6_deep_core_v1_p20_r2_random` | 43 | 0.4896 | 0.4896 | True | True | 3798267 | 418.2 |
| `7M31_TDR` | `G6_deep_core_v1_p20_r2_random` | 44 | 0.4896 | 0.4896 | True | True | 3814115 | 106.7 |
| `8F4J_PHO` | `G0_deep_default` | 42 | 3.0679 | 1.1765 | True | False | 3983849 | 4153.0 |
| `8F4J_PHO` | `G0_deep_default` | 43 | 1.2811 | 1.2811 | True | True | 4017814 | 4376.4 |
| `8F4J_PHO` | `G0_deep_default` | 44 | 1.0125 | 1.0125 | True | True | 3981192 | 3421.3 |
| `8F4J_PHO` | `G1_deep_wide_core` | 42 | 3.0679 | 1.1765 | True | False | 3983849 | 4201.0 |
| `8F4J_PHO` | `G1_deep_wide_core` | 43 | 1.2811 | 1.2811 | True | True | 4017814 | 4353.1 |
| `8F4J_PHO` | `G1_deep_wide_core` | 44 | 1.0125 | 1.0125 | True | True | 3981192 | 3552.7 |
| `8F4J_PHO` | `G2_deep_s05_wide_core` | 42 | 1.7291 | 1.7291 | True | True | 2904990 | 4152.7 |
| `8F4J_PHO` | `G2_deep_s05_wide_core` | 43 | 1.4225 | 1.4225 | True | True | 2970054 | 4367.6 |
| `8F4J_PHO` | `G2_deep_s05_wide_core` | 44 | 3.0682 | 1.1148 | True | False | 2998037 | 3528.5 |
| `8F4J_PHO` | `G3_deep_v2_promoted` | 42 | 2.6859 | 1.2575 | True | False | 3986909 | 4277.1 |
| `8F4J_PHO` | `G3_deep_v2_promoted` | 43 | 1.2913 | 1.2913 | True | True | 3993997 | 4564.2 |
| `8F4J_PHO` | `G3_deep_v2_promoted` | 44 | 2.6063 | 1.037 | True | False | 3983820 | 3659.6 |
| `8F4J_PHO` | `G4_deep_core_v1_r1_r2_s05` | 42 | 2.6859 | 1.2575 | True | False | 3986909 | 4308.3 |
| `8F4J_PHO` | `G4_deep_core_v1_r1_r2_s05` | 43 | 2.6862 | 1.2913 | True | False | 3993997 | 4505.5 |
| `8F4J_PHO` | `G4_deep_core_v1_r1_r2_s05` | 44 | 2.4653 | 1.037 | True | False | 3983820 | 3691.2 |
| `8F4J_PHO` | `G5_deep_core_v1_p20_r2_s05` | 42 | 2.6859 | 1.2575 | True | False | 3986909 | 4306.4 |
| `8F4J_PHO` | `G5_deep_core_v1_p20_r2_s05` | 43 | 2.6862 | 1.2913 | True | False | 3993997 | 4589.2 |
| `8F4J_PHO` | `G5_deep_core_v1_p20_r2_s05` | 44 | 2.6063 | 1.037 | True | False | 3983820 | 3700.0 |
| `8F4J_PHO` | `G6_deep_core_v1_p20_r2_random` | 42 | 3.0679 | 1.1765 | True | False | 3983849 | 4204.5 |
| `8F4J_PHO` | `G6_deep_core_v1_p20_r2_random` | 43 | 1.2811 | 1.2811 | True | True | 4017814 | 4341.2 |
| `8F4J_PHO` | `G6_deep_core_v1_p20_r2_random` | 44 | 1.0125 | 1.0125 | True | True | 3981192 | 3543.3 |

## 4. Walker Completion & Top Per-Target Swaps

- `G0_deep_default`: `chains_short_runs = 923/924`, `min_chains_completed = 938`, `mean_chains_completed = 1003.766`, `sum_total_evaluations = 3625631740`
- `G1_deep_wide_core`: `chains_short_runs = 923/924`, `min_chains_completed = 938`, `mean_chains_completed = 1003.766`, `sum_total_evaluations = 3625631740`
- `G2_deep_s05_wide_core`: `chains_short_runs = 924/924`, `min_chains_completed = 620`, `mean_chains_completed = 745.623`, `sum_total_evaluations = 2690722576`
- `G3_deep_v2_promoted`: `chains_short_runs = 924/924`, `min_chains_completed = 938`, `mean_chains_completed = 1003.78`, `sum_total_evaluations = 3625965235`
- `G4_deep_core_v1_r1_r2_s05`: `chains_short_runs = 924/924`, `min_chains_completed = 938`, `mean_chains_completed = 1003.78`, `sum_total_evaluations = 3625965235`
- `G5_deep_core_v1_p20_r2_s05`: `chains_short_runs = 924/924`, `min_chains_completed = 938`, `mean_chains_completed = 1003.78`, `sum_total_evaluations = 3625965235`
- `G6_deep_core_v1_p20_r2_random`: `chains_short_runs = 923/924`, `min_chains_completed = 938`, `mean_chains_completed = 1003.766`, `sum_total_evaluations = 3625631740`

- **`G1_deep_wide_core_vs_G0_deep_default`** (19 win / 7 loss targets): wins `6YQV_8K2` (+3), `7BTT_F8R` (+3), `7ES1_UDP` (+3), `7F5D_EUO` (+3), `7MYU_ZR7` (+3), `7PRI_7TI` (+3), `7QFM_AY3` (+3), `7R9N_F97` (+3), `7T3E_SLB` (+3), `7UY4_SMI` (+3); losses `7P4C_5OV` (-3), `7PUV_84Z` (-3), `7TM6_GPJ` (-3), `7W06_ITN` (-3), `8FLV_ZB9` (-2), `7ROU_66I` (-1), `8B8H_OJQ` (-1)
- **`G2_deep_s05_wide_core_vs_G0_deep_default`** (24 win / 12 loss targets): wins `6YQV_8K2` (+3), `7D5C_GV6` (+3), `7ES1_UDP` (+3), `7F5D_EUO` (+3), `7MYU_ZR7` (+3), `7PRI_7TI` (+3), `7QFM_AY3` (+3), `7R9N_F97` (+3), `7T3E_SLB` (+3), `7UY4_SMI` (+3); losses `7P4C_5OV` (-3), `7PUV_84Z` (-3), `7TM6_GPJ` (-3), `7W06_ITN` (-3), `7ROU_66I` (-2), `8B8H_OJQ` (-2), `7F51_BA7` (-1), `7L5F_XNG` (-1), `7N03_ZRP` (-1), `7VYJ_CA0` (-1)
- **`G2_deep_s05_wide_core_vs_G1_deep_wide_core`** (10 win / 10 loss targets): wins `7D5C_GV6` (+3), `5SD5_HWI` (+2), `6YMS_OZH` (+1), `7BCP_GCO` (+1), `7ED2_A3P` (+1), `7F8T_FAD` (+1), `7MSR_DCA` (+1), `7PL1_SFG` (+1), `7WCF_ACP` (+1), `8FLV_ZB9` (+1); losses `6YYO_Q1K` (-1), `7BTT_F8R` (-1), `7F51_BA7` (-1), `7L5F_XNG` (-1), `7N03_ZRP` (-1), `7Q27_8KC` (-1), `7ROU_66I` (-1), `7VYJ_CA0` (-1), `8B8H_OJQ` (-1), `8DP2_UMA` (-1)
