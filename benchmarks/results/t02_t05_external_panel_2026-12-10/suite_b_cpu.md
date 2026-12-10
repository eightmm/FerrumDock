# T05 Suite B (panel_v2, 121 targets, CPU Vina 1.2.7 + GNINA CNN-off, 3 seeds)

- **Manifest:** `/home/jaemin/.cache/oh-my-setting/worktrees/oh-my-setting-scratch.a9f370fd6bd0d953/wt-a9f370fd6bd0d953/benchmarks/panel_v2/manifest.json` (`121` targets)
- **Seeds:** `[42, 43, 44]` | **Timeout:** `150s`
- **Success criterion:** Heavy-atom receptor-frame RMSD `<= 2.0 Å` (Direct and RDKit chirality-aware Symmetry); failures remain in planned denominators.

## Overall Summary

| Arm | Targets | Completed / Planned | Top-1 Direct (`<=2Å`) [95% CI] | Top-9 Direct | Top-1 Sym (`<=2Å`) [95% CI] | Top-9 Sym | E2E Med / P90 (s) | Completions / summed run-wall hour |
| --- | ---: | ---: | --- | --- | --- | --- | ---: | ---: |
| `vina_cpu_exh8` | 121 | 317/363 | 192/363 (52.9%) [44.4–61.4%] | 263/363 (72.5%) | 203/363 (55.9%) [47.4–64.5%] | 266/363 (73.3%) | 35.203 / 150.145 | 59 |
| `gnina_cnnoff` | 121 | 350/363 | 198/363 (54.5%) [46.3–63.1%] | 295/363 (81.3%) | 212/363 (58.4%) [49.9–66.7%] | 305/363 (84.0%) | 24.129 / 92.078 | 94 |

## Split Breakdown (`dev` vs `held_out`)

| Arm | Split | Completed / Planned | Top-1 Direct | Top-9 Direct | Top-1 Sym | Top-9 Sym | E2E Med (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `vina_cpu_exh8` | `dev` | 217/246 | 127/246 (51.6%) | 175/246 (71.1%) | 134/246 (54.5%) | 178/246 (72.4%) | 36.802 |
| `vina_cpu_exh8` | `held_out` | 100/117 | 65/117 (55.6%) | 88/117 (75.2%) | 69/117 (59.0%) | 88/117 (75.2%) | 29.450 |
| `gnina_cnnoff` | `dev` | 237/246 | 130/246 (52.9%) | 191/246 (77.6%) | 138/246 (56.1%) | 200/246 (81.3%) | 24.362 |
| `gnina_cnnoff` | `held_out` | 113/117 | 68/117 (58.1%) | 104/117 (88.9%) | 74/117 (63.2%) | 105/117 (89.7%) | 22.511 |

## Torsion Stratum Breakdown (Top-1 Sym / Direct)

| Arm | Stratum | n_planned | Top-1 Direct (%) | Top-1 Sym (%) | Top-9 Sym (%) | E2E Med (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `vina_cpu_exh8` | `0-2` | 27 | 88.9% | 88.9% | 100.0% | 8.317 |
| `vina_cpu_exh8` | `3-6` | 150 | 56.7% | 62.0% | 86.7% | 15.507 |
| `vina_cpu_exh8` | `7-12` | 114 | 64.9% | 67.5% | 83.3% | 47.637 |
| `vina_cpu_exh8` | `13+` | 72 | 12.5% | 12.5% | 19.4% | 150.145 |
| `gnina_cnnoff` | `0-2` | 27 | 92.6% | 92.6% | 100.0% | 6.497 |
| `gnina_cnnoff` | `3-6` | 150 | 60.7% | 67.3% | 91.3% | 12.971 |
| `gnina_cnnoff` | `7-12` | 114 | 59.6% | 62.3% | 86.8% | 31.223 |
| `gnina_cnnoff` | `13+` | 72 | 19.4% | 20.8% | 58.3% | 92.771 |
