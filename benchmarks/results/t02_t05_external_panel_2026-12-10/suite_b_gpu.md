# T05 Suite B (panel_v2, 121 targets, GPU arms, 5 seeds)

- **Manifest:** `/home/jaemin/.cache/oh-my-setting/worktrees/oh-my-setting-scratch.a9f370fd6bd0d953/wt-a9f370fd6bd0d953/benchmarks/panel_v2/manifest.json` (`121` targets)
- **Seeds:** `[42, 43, 44, 45, 46]` | **Timeout:** `150s`
- **Success criterion:** Heavy-atom receptor-frame RMSD `<= 2.0 Å` (Direct and RDKit chirality-aware Symmetry); failures remain in planned denominators.

## Overall Summary

| Arm | Targets | Completed / Planned | Top-1 Direct (`<=2Å`) [95% CI] | Top-9 Direct | Top-1 Sym (`<=2Å`) [95% CI] | Top-9 Sym | E2E Med / P90 (s) | Completions / summed run-wall hour |
| --- | ---: | ---: | --- | --- | --- | --- | ---: | ---: |
| `fd_cuda_rmc_wide` | 121 | 605/605 | 319/605 (52.7%) [45.0–60.2%] | 443/605 (73.2%) | 348/605 (57.5%) [49.6–65.1%] | 459/605 (75.9%) | 0.664 / 0.842 | 5274 |
| `fd_cuda_rmc_high` | 121 | 605/605 | 336/605 (55.5%) [47.4–63.3%] | 468/605 (77.4%) | 365/605 (60.3%) [52.2–68.3%] | 479/605 (79.2%) | 0.897 / 1.251 | 3902 |
| `unidock_gpu_balance` | 121 | 605/605 | 334/605 (55.2%) [47.1–63.1%] | 464/605 (76.7%) | 358/605 (59.2%) [50.9–66.9%] | 483/605 (79.8%) | 1.494 / 2.476 | 2176 |
| `unidock_gpu_detail` | 121 | 605/605 | 337/605 (55.7%) [47.4–63.5%] | 469/605 (77.5%) | 362/605 (59.8%) [51.7–67.6%] | 485/605 (80.2%) | 1.521 / 2.496 | 2124 |

## Split Breakdown (`dev` vs `held_out`)

| Arm | Split | Completed / Planned | Top-1 Direct | Top-9 Direct | Top-1 Sym | Top-9 Sym | E2E Med (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `fd_cuda_rmc_wide` | `dev` | 410/410 | 204/410 (49.8%) | 290/410 (70.7%) | 226/410 (55.1%) | 305/410 (74.4%) | 0.651 |
| `fd_cuda_rmc_wide` | `held_out` | 195/195 | 115/195 (59.0%) | 153/195 (78.5%) | 122/195 (62.6%) | 154/195 (79.0%) | 0.682 |
| `fd_cuda_rmc_high` | `dev` | 410/410 | 216/410 (52.7%) | 312/410 (76.1%) | 237/410 (57.8%) | 320/410 (78.0%) | 0.877 |
| `fd_cuda_rmc_high` | `held_out` | 195/195 | 120/195 (61.5%) | 156/195 (80.0%) | 128/195 (65.6%) | 159/195 (81.5%) | 0.920 |
| `unidock_gpu_balance` | `dev` | 410/410 | 220/410 (53.7%) | 308/410 (75.1%) | 232/410 (56.6%) | 320/410 (78.0%) | 1.515 |
| `unidock_gpu_balance` | `held_out` | 195/195 | 114/195 (58.5%) | 156/195 (80.0%) | 126/195 (64.6%) | 163/195 (83.6%) | 1.456 |
| `unidock_gpu_detail` | `dev` | 410/410 | 218/410 (53.2%) | 312/410 (76.1%) | 234/410 (57.1%) | 322/410 (78.5%) | 1.543 |
| `unidock_gpu_detail` | `held_out` | 195/195 | 119/195 (61.0%) | 157/195 (80.5%) | 128/195 (65.6%) | 163/195 (83.6%) | 1.468 |

## Torsion Stratum Breakdown (Top-1 Sym / Direct)

| Arm | Stratum | n_planned | Top-1 Direct (%) | Top-1 Sym (%) | Top-9 Sym (%) | E2E Med (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `fd_cuda_rmc_wide` | `0-2` | 45 | 100.0% | 100.0% | 100.0% | 0.485 |
| `fd_cuda_rmc_wide` | `3-6` | 250 | 59.2% | 66.0% | 87.6% | 0.625 |
| `fd_cuda_rmc_wide` | `7-12` | 190 | 56.8% | 62.1% | 82.6% | 0.677 |
| `fd_cuda_rmc_wide` | `13+` | 120 | 15.0% | 16.7% | 31.7% | 0.753 |
| `fd_cuda_rmc_high` | `0-2` | 45 | 100.0% | 100.0% | 100.0% | 0.519 |
| `fd_cuda_rmc_high` | `3-6` | 250 | 60.8% | 68.4% | 88.4% | 0.793 |
| `fd_cuda_rmc_high` | `7-12` | 190 | 59.0% | 63.2% | 86.3% | 0.913 |
| `fd_cuda_rmc_high` | `13+` | 120 | 22.5% | 24.2% | 40.8% | 1.066 |
| `unidock_gpu_balance` | `0-2` | 45 | 88.9% | 88.9% | 100.0% | 1.213 |
| `unidock_gpu_balance` | `3-6` | 250 | 61.2% | 67.2% | 86.0% | 1.239 |
| `unidock_gpu_balance` | `7-12` | 190 | 61.0% | 63.2% | 84.7% | 1.602 |
| `unidock_gpu_balance` | `13+` | 120 | 20.8% | 25.0% | 51.7% | 2.478 |
| `unidock_gpu_detail` | `0-2` | 45 | 88.9% | 88.9% | 100.0% | 1.211 |
| `unidock_gpu_detail` | `3-6` | 250 | 61.6% | 68.4% | 86.0% | 1.271 |
| `unidock_gpu_detail` | `7-12` | 190 | 61.0% | 62.6% | 84.2% | 1.631 |
| `unidock_gpu_detail` | `13+` | 120 | 22.5% | 26.7% | 54.2% | 2.490 |
