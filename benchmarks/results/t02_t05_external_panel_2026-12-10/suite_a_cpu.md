# T05 Suite A (panel_v1, 35 targets, CPU Vina 1.2.7 + GNINA CNN-off, 5 seeds)

- **Manifest:** `/home/jaemin/.cache/oh-my-setting/worktrees/oh-my-setting-scratch.a9f370fd6bd0d953/wt-a9f370fd6bd0d953/benchmarks/panel_v1/manifest.json` (`35` targets)
- **Seeds:** `[42, 43, 44, 45, 46]` | **Timeout:** `150s`
- **Success criterion:** Heavy-atom receptor-frame RMSD `<= 2.0 Å` (Direct and RDKit chirality-aware Symmetry); failures remain in planned denominators.

## Overall Summary

| Arm | Targets | Completed / Planned | Top-1 Direct (`<=2Å`) [95% CI] | Top-9 Direct | Top-1 Sym (`<=2Å`) [95% CI] | Top-9 Sym | E2E Med / P90 (s) | Completions / summed run-wall hour |
| --- | ---: | ---: | --- | --- | --- | --- | ---: | ---: |
| `vina_cpu_exh8` | 35 | 142/175 | 90/175 (51.4%) [35.4–66.9%] | 113/175 (64.6%) | 90/175 (51.4%) [35.4–66.9%] | 115/175 (65.7%) | 40.955 / 150.149 | 45 |
| `gnina_cnnoff` | 35 | 165/175 | 95/175 (54.3%) [37.1–71.4%] | 122/175 (69.7%) | 95/175 (54.3%) [37.1–71.4%] | 125/175 (71.4%) | 28.039 / 110.586 | 74 |

## Split Breakdown (`dev` vs `held_out`)

| Arm | Split | Completed / Planned | Top-1 Direct | Top-9 Direct | Top-1 Sym | Top-9 Sym | E2E Med (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `vina_cpu_exh8` | `dev` | 98/120 | 56/120 (46.7%) | 71/120 (59.2%) | 56/120 (46.7%) | 73/120 (60.8%) | 36.143 |
| `vina_cpu_exh8` | `held_out` | 44/55 | 34/55 (61.8%) | 42/55 (76.4%) | 34/55 (61.8%) | 42/55 (76.4%) | 52.332 |
| `gnina_cnnoff` | `dev` | 110/120 | 60/120 (50.0%) | 77/120 (64.2%) | 60/120 (50.0%) | 79/120 (65.8%) | 26.815 |
| `gnina_cnnoff` | `held_out` | 55/55 | 35/55 (63.6%) | 45/55 (81.8%) | 35/55 (63.6%) | 46/55 (83.6%) | 31.433 |

## Torsion Stratum Breakdown (Top-1 Sym / Direct)

| Arm | Stratum | n_planned | Top-1 Direct (%) | Top-1 Sym (%) | Top-9 Sym (%) | E2E Med (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `vina_cpu_exh8` | `0-2` | 25 | 100.0% | 100.0% | 100.0% | 5.758 |
| `vina_cpu_exh8` | `3-6` | 50 | 60.0% | 60.0% | 70.0% | 11.984 |
| `vina_cpu_exh8` | `7-12` | 50 | 66.0% | 66.0% | 90.0% | 61.184 |
| `vina_cpu_exh8` | `13+` | 50 | 4.0% | 4.0% | 20.0% | 150.133 |
| `gnina_cnnoff` | `0-2` | 25 | 100.0% | 100.0% | 100.0% | 6.472 |
| `gnina_cnnoff` | `3-6` | 50 | 70.0% | 70.0% | 80.0% | 9.298 |
| `gnina_cnnoff` | `7-12` | 50 | 60.0% | 60.0% | 82.0% | 41.808 |
| `gnina_cnnoff` | `13+` | 50 | 10.0% | 10.0% | 38.0% | 90.233 |
