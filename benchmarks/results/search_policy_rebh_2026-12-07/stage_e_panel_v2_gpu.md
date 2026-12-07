# Stage E: Panel v2 CUDA GPU Arms

> **Indicative timing ratios under concurrent node allocations.** GPU jobs `2479` on `server3` and `2480` on `server1` each requested one GPU and four CPUs. The four host threads contribute to receptor-grid construction in batch wall time and amortized time. Post-grid search uses resident MC or a host population controller calling CUDA local optimization. CPU baseline `2478` requested one CPU and one grid thread per task. Its peak overlaps were 14/14 and 8/20 schedulable CPUs on `server1` and `server3` before adding the concurrent GPU jobs. Actual affinity masks and the timing effect of contention were unrecorded. `cuda_mc_12x_budget` used 381,024 mean evaluations versus 32,765 for CPU MC. The target-level tests use paired 10,000-resample bootstrap confidence intervals, the exact two-sided sign test, and Wilcoxon signed-rank. [CPU baseline audit](stage_e_cpu_baseline_environment.md)

## Combined Panel v2 `dev` (`n=82` targets × `30` seeds = `2460` runs/arm, split across 2 GPU nodes)

- Node `server3` (Slurm Job `2479`): `0, NVIDIA GeForce RTX 5070 Ti, 595.99.02, 16303 MiB, 12.0`, targets=41, CLI SHA-256 `d790930fc6e55989d99039956ffb3648ae9f1e482d2379878ff27df6820bc6b1`
- Node `server1` (Slurm Job `2480`): `0, NVIDIA GeForce RTX 4070 Ti SUPER, 595.99.02, 16376 MiB, 8.9`, targets=41, CLI SHA-256 `d790930fc6e55989d99039956ffb3648ae9f1e482d2379878ff27df6820bc6b1`

| Arm | Direct Top-1 (95% CI) | Direct Top-9 | Mean Evals | Batch Wall s | Amort ms/seed | GPU Search ms | First-Lat s (med/mean, n) | Ligands/h | Poses/s | Indicative ratio (`batch`/`search`) | Δ Direct Top-1 vs CPU (95% CI, Wilc `p`) | Δ Reported Vina kcal (Wilc `p`) | Fails / Runs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: |
| `cuda_mc_matched_eval` | 29.92% ([23.05%, 36.99%]) | 40.16% | 31865 | 76.62 | 31.1 | 11.3 | 0.717/0.795 (16) | 115583.3 | 288.2 | 10.79x / 29.86x | -2.97 pp ([-4.88, -1.14], p=0.00574) | +0.067 (p=0.000733) | 0 / 2460 |
| `cuda_csa_matched_eval` | 34.72% ([27.20%, 42.52%]) | 48.01% | 33598 | 889.20 | 361.5 | 342.7 | 0.836/0.949 (16) | 9959.5 | 21.2 | 0.94x / 0.99x | +1.14 pp ([-1.14, +3.33], p=0.103) | -0.054 (p=0.412) | 0 / 2460 |
| `cuda_lga_matched_eval` | 29.88% ([23.33%, 36.79%]) | 42.52% | 30356 | 3134.81 | 1274.3 | 1255.2 | 1.807/2.081 (16) | 2825.1 | 7.1 | 0.40x / 0.41x | -1.87 pp ([-4.31, +0.57], p=0.193) | +0.090 (p=0.014) | 0 / 2460 |
| `cuda_mc_12x_budget` *(~11.6x CPU evals)* | 54.39% ([44.55%, 63.94%]) | 73.62% | 381024 | 325.55 | 132.3 | 114.0 | n/a | 27203.4 | 68.0 | 2.54x / 2.95x *(unequal evals)* | +21.50 pp ([+15.53, +27.52], p=4.38e-08) | -0.572 (p=6.36e-15) | 0 / 2460 |

- Paired GPU contrast `mc_12x_vs_mc_matched_top1` (`n=82`): `+24.47 pp` (95% CI `[+17.89, +31.06]`, wins/ties/losses `50/20/12`, sign `p=1.214e-06`, Wilcoxon `p=1.316e-08`)
- Paired GPU contrast `csa_vs_mc_matched_top1` (`n=82`): `+4.80 pp` (95% CI `[+1.71, +8.09]`, wins/ties/losses `38/24/20`, sign `p=0.02475`, Wilcoxon `p=0.002126`)
- Paired GPU contrast `csa_vs_lga_matched_top1` (`n=82`): `+4.84 pp` (95% CI `[+1.95, +7.97]`, wins/ties/losses `35/28/19`, sign `p=0.04022`, Wilcoxon `p=0.004148`)

## Per-Node / GPU Architecture Breakdown (`dev` disjoint 41-target halves)

### `server3` — `0, NVIDIA GeForce RTX 5070 Ti, 595.99.02, 16303 MiB, 12.0` (Slurm Job `2479`, `n=41` targets)

| Arm | Direct Top-1 (95% CI) | Direct Top-9 | Batch Wall s | Ligands/h | Indicative batch ratio | Kernels / Mapping / PTX |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `cuda_mc_matched_eval` | 29.67% ([20.41%, 39.60%]) | 39.92% | 39.35 | 112521.9 | 10.58x | `['rust']` / `['warp-per-chain']` / `b03b3db684e2` |
| `cuda_csa_matched_eval` | 33.41% ([23.66%, 44.15%]) | 46.26% | 443.21 | 9990.8 | 0.95x | `['rust']` / `['warp-per-pose']` / `b03b3db684e2` |
| `cuda_lga_matched_eval` | 29.27% ([20.33%, 39.02%]) | 42.03% | 1579.04 | 2804.2 | 0.43x | `['rust']` / `['warp-per-pose']` / `b03b3db684e2` |
| `cuda_mc_12x_budget` *(~11.6x CPU evals)* | 54.23% ([40.57%, 67.64%]) | 70.81% | 163.00 | 27166.1 | 2.56x *(unequal evals)* | `['rust']` / `['warp-per-chain']` / `b03b3db684e2` |

### `server1` — `0, NVIDIA GeForce RTX 4070 Ti SUPER, 595.99.02, 16376 MiB, 8.9` (Slurm Job `2480`, `n=41` targets)

| Arm | Direct Top-1 (95% CI) | Direct Top-9 | Batch Wall s | Ligands/h | Indicative batch ratio | Kernels / Mapping / PTX |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `cuda_mc_matched_eval` | 30.16% ([20.89%, 40.24%]) | 40.41% | 37.27 | 118815.9 | 11.01x | `['rust']` / `['warp-per-chain']` / `b03b3db684e2` |
| `cuda_csa_matched_eval` | 36.02% ([25.61%, 46.91%]) | 49.76% | 446.00 | 9928.3 | 0.92x | `['rust']` / `['warp-per-pose']` / `b03b3db684e2` |
| `cuda_lga_matched_eval` | 30.49% ([21.30%, 40.33%]) | 43.01% | 1555.78 | 2846.2 | 0.37x | `['rust']` / `['warp-per-pose']` / `b03b3db684e2` |
| `cuda_mc_12x_budget` *(~11.6x CPU evals)* | 54.55% ([41.46%, 67.56%]) | 76.42% | 162.55 | 27240.9 | 2.52x *(unequal evals)* | `['rust']` / `['warp-per-chain']` / `b03b3db684e2` |

