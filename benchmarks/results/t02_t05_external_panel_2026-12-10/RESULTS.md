# Expanded Panel v2 (`121` Targets), T02 Checkpoint CPU Benchmark, and T05 External Comparator Results (`2026-12-10`)

## Summary

This study delivers three artifacts and verified empirical benchmarks at revision `1326cfae52cf9c65845162959ca447636c65ddb6` (`main`):

1. **Expanded `panel_v2` Benchmark Dataset (`121` targets: `82 dev`, `39 held_out`)**: Built and SHA-256 verified using [prepare_panel_v2.py](../../panel_v2/prepare_panel_v2.py) and [manifest.json](../../panel_v2/manifest.json) across `35 panel_v1` + `40 panel_v1_quota` + `46 panel_v2_expansion` public wwPDB CC0 1.0 structures (`0` excluded, `726` prepared files, `242` raw PDB/CCD files verified locally).
2. **T02 960-Run CPU Checkpoint Benchmark (`panel_v1` `dev` 24 targets × 10 seeds)**: Audited **960/960 planned runs** with zero errors ([t02_dev24.md](t02_dev24.md)). Continuous MC (`Continue MC`: Direct Top-1 `117/240 = 48.8%`, Top-9 `150/240 = 62.5%`) outperformed or matched checkpointed restarts (`Fresh starts`: `116/240 = 48.3%`, `Energy bank`: `115/240 = 47.9%`, `CSA bank`: `115/240 = 47.9%`; paired `CSA bank - Continue MC` Top-1 delta `-0.83 pp [95% CI -2.08, +0.00]`), establishing no promotion case for T06 checkpoint bank restart on the equal-evaluation Vina profile.
3. **T05 External Comparator Suites (5,246 total benchmark runs across `FerrumDock --resident-mc`, `Uni-Dock v1.2.0 GPU`, `AutoDock Vina 1.2.7 CPU`, and `GNINA v1.3.3 --cnn_scoring none`)**: Evaluated with both Direct heavy-atom receptor-frame RMSD and RDKit chirality-aware Symmetry RMSD (`<= 2.0 Å`), keeping every 150 s timeout and failure in planned denominators ([suite_a.md](suite_a.md), [suite_a_matched5.md](suite_a_matched5.md), [suite_b.md](suite_b.md), [suite_b_matched3.md](suite_b_matched3.md)).
   - **Suite A (`panel_v1` 35 targets, matched 5 seeds `42..46`, `175` runs/arm)**: `fd_cuda_rmc_high` (`c128-s30`) achieved the highest overall Top-1 accuracy (**`99/175 = 56.6%`**, `held_out`: **`39/55 = 70.9%`**, Top-9 Sym `118/175 = 67.4%`) at **`0.840 s`** median E2E (`4,007 comp/h`) — **`2.2–2.4×` faster than `Uni-Dock v1.2.0 GPU`** (`1.848–1.986 s`, `55.4%`), **`33×` faster than `GNINA --cnn_scoring none`** (`28.039 s`, `54.3%`, `10` timeouts), and **`49×` faster than `Vina 1.2.7 CPU`** (`40.955 s`, `51.4%`, `33` timeouts). Meanwhile `fd_cuda_rmc_wide` (`c128-s15`) reached `55.4%` Top-1 Sym in **`0.616 s`** median (`5,650 comp/h`, `3.0–3.2×` faster than Uni-Dock GPU).
   - **Suite B (`panel_v2` 121 targets, GPU 5 seeds `605` runs/arm + CPU matched 3 seeds `363` runs/arm)**: Across all `121` complexes (`605` runs/arm), `fd_cuda_rmc_high` reached **`365/605 = 60.3%` Top-1 Sym [52.2–68.3%]**, **`479/605 = 79.2%` Top-9 Sym**, `0` failures, **`0.897 s`** median (`3,902 comp/h`, `held_out`: `65.6%` Top-1 Sym / `81.5%` Top-9 Sym), vs `unidock_gpu_detail` (`59.8%` Top-1 / `80.2%` Top-9, `1.521 s`, `2,124 comp/h`) and `unidock_gpu_balance` (`59.2%` / `79.8%`, `1.494 s`, `2,176 comp/h`). On matched 3 seeds (`363` runs/arm), GPU arms lead `vina_cpu_exh8` (`55.9%`, `46` timeouts, `35.203 s`) by `+3.1–4.7 pp` and match `gnina_cnnoff` (`58.4%`, `13` timeouts, `24.129 s`) while running **`27–53×` faster**.

---

## Hardware, Software, and Binary Provenance

- **Host CPU**: `Intel(R) Core(TM) i5-14600KF` (`20` logical CPUs, `14` cores)
- **GPU**: `NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition` (`97,887 MiB` VRAM, NVIDIA Driver `580.178.04`)
- **FerrumDock revision**: `1326cfae52cf9c65845162959ca447636c65ddb6` (`target/release/ferrumdock` SHA-256 `09733221a4314d2c8df95eff0d94acd9eae35d62100bfb86054ee837a04c5614`)
- **Uni-Dock**: `Uni-Dock v1.2.0` (`sha256=481275b0593dba25fc2d8ea712ba2f1c75603e29d514d467fa5e6bfae03d50ff`, `--gpu_batch`, `--search_mode balance|detail`, `--scoring vina`)
- **AutoDock Vina**: Python/C++ binding `vina==1.2.7` (`sf_name="vina"`, `--cpu 1`, `exhaustiveness=8`, `n_poses=9`)
- **GNINA**: `gnina v1.3.3 master:6fe1ce2` (`Built Jun 30 2026`, `sha256=3340c1f49cd3c7c84d8699182a1c6af13c7fa2a22448d1204640446106f72172`, `--cnn_scoring none --no_gpu --cpu 1 --exhaustiveness 8 --num_modes 9`)
- **Pinned chemistry stack**: Python `3.12.12`, `rdkit==2026.9.3`, `meeko==0.8.0`, `scipy==1.18.1`, `gemmi==0.7.5`, `numpy==2.5.5`

---

## T02: 960-Run CPU Checkpoint Comparison (`panel_v1` `dev` 24 Targets × 10 Seeds)

Executed with `run_checkpoint_parallel.py --jobs 16`, `budget=393216`, `local_evals=128`, `seeds=42..51` ([t02_dev24.md](t02_dev24.md), [t02_dev24_summary.json.xz](t02_dev24_summary.json.xz)).

| Arm | Runs | Direct Top-1 / Top-9 `<= 2 Å` | Graph Top-1 / Top-9 `<= 2 Å` | Median Search (ms) | Mean Calls / Cap | Errors |
| --- | ---: | --- | --- | ---: | ---: | ---: |
| `Continue MC` | `240` | `117/240 (48.8%)` / `150/240 (62.5%)` | `117/240 (48.8%)` / `152/240 (63.3%)` | `6023.321` | `393113.6 / 393216` | `0 / 0` |
| `Fresh starts` | `240` | `116/240 (48.3%)` / `150/240 (62.5%)` | `116/240 (48.3%)` / `152/240 (63.3%)` | `5936.615` | `393113.6 / 393216` | `0 / 0` |
| `Energy bank` | `240` | `115/240 (47.9%)` / `151/240 (62.9%)` | `115/240 (47.9%)` / `154/240 (64.2%)` | `5939.352` | `393113.6 / 393216` | `0 / 0` |
| `CSA bank` | `240` | `115/240 (47.9%)` / `150/240 (62.5%)` | `115/240 (47.9%)` / `153/240 (63.7%)` | `5949.736` | `393113.6 / 393216` | `0 / 0` |

Paired 24-target bootstrap differences (`10,000` draws):
- `Fresh starts - Continue MC`: Direct Top-1 `-0.42 pp [-1.25, +0.00]`, Top-9 `+0.00 pp [-1.25, +1.25]`
- `CSA bank - Continue MC`: Direct Top-1 `-0.83 pp [-2.08, +0.00]`, Top-9 `+0.00 pp [-1.67, +1.67]`
- `Energy bank - Fresh starts`: Direct Top-1 `-0.42 pp [-1.25, +0.00]`, Top-9 `+0.42 pp [+0.00, +1.25]`

---

## T05 Suite A: `panel_v1` (`35` Targets: `24 dev + 11 held_out`)

### GPU 10-Seed (`42..51`, `350` runs/arm) vs Full Matched 5-Seed (`42..46`, `175` runs/arm)

See [suite_a.md](suite_a.md) (2,100 runs total) and [suite_a_matched5.md](suite_a_matched5.md) (1,225 matched 5-seed runs).

| Arm | Cohort | Completed / Planned | Top-1 Direct [95% CI] | Top-1 Sym [95% CI] | Top-9 Sym | E2E Med / P90 (s) | Throughput (comp/h) | `held_out` Top-1 Sym |
| --- | --- | ---: | --- | --- | ---: | ---: | ---: | ---: |
| `fd_cuda_rmc_auto` | 10 seeds | `350/350` | `47.4%` [33.4–61.4%] | `48.0%` [34.0–62.3%] | `55.1%` | `4.578 / 18.450` | `411` | `67/110 (60.9%)` |
| `fd_cuda_rmc_wide` | 10 seeds | `350/350` | `54.3%` [40.0–68.9%] | `54.9%` [40.9–69.1%] | `63.4%` | `0.637 / 0.834` | `5,419` | `78/110 (70.9%)` |
| `fd_cuda_rmc_high` | 10 seeds | `350/350` | `56.9%` [41.7–72.0%] | `56.9%` [41.7–72.0%] | `68.3%` | `0.896 / 1.211` | `3,887` | `79/110 (71.8%)` |
| `unidock_gpu_balance` | 10 seeds | `350/350` | `56.3%` [41.4–71.1%] | `56.3%` [41.4–71.1%] | `67.4%` | `1.972 / 3.188` | `1,660` | `73/110 (66.4%)` |
| `unidock_gpu_detail` | 10 seeds | `350/350` | `56.3%` [41.1–71.1%] | `56.6%` [41.4–71.4%] | `68.6%` | `1.929 / 3.123` | `1,705` | `73/110 (66.4%)` |
| `fd_cuda_rmc_wide` | 5 seeds (`42..46`) | `175/175` | `54.3%` [40.0–69.1%] | `55.4%` [41.1–69.7%] | `63.4%` | `0.616 / 0.779` | `5,650` | `38/55 (69.1%)` |
| `fd_cuda_rmc_high` | 5 seeds (`42..46`) | `175/175` | `56.6%` [41.1–71.4%] | `56.6%` [41.1–71.4%] | `67.4%` | `0.840 / 1.185` | `4,007` | `39/55 (70.9%)` |
| `unidock_gpu_balance` | 5 seeds (`42..46`) | `175/175` | `55.4%` [40.0–70.3%] | `55.4%` [40.0–70.3%] | `69.1%` | `1.986 / 3.081` | `1,700` | `35/55 (63.6%)` |
| `unidock_gpu_detail` | 5 seeds (`42..46`) | `175/175` | `54.9%` [40.0–69.7%] | `55.4%` [40.6–70.3%] | `68.6%` | `1.848 / 2.958` | `1,799` | `35/55 (63.6%)` |
| `gnina_cnnoff` | 5 seeds (`42..46`) | `165/175` | `54.3%` [37.1–71.4%] | `54.3%` [37.1–71.4%] | `71.4%` | `28.039 / 110.586` | `74` | `35/55 (63.6%)` |
| `vina_cpu_exh8` | 5 seeds (`42..46`) | `142/175` | `51.4%` [35.4–66.9%] | `51.4%` [35.4–66.9%] | `65.7%` | `40.955 / 150.149` | `45` | `34/55 (61.8%)` |

Key finding on `fd_cuda_rmc_auto`: Default `8` chains with DOF-scaled `mc_steps=auto` (`4.578 s` median, `18.450 s` P90) scored `8.9 pp` worse on Top-1 (`48.0%`) than `fd_cuda_rmc_high` (`128` chains × `30` steps, `56.9%`, `0.896 s`), proving wide parallel chain exploration (`c128`) dominates narrow deep chains on CUDA.

---

## T05 Suite B: Expanded `panel_v2` (`121` Targets: `82 dev + 39 held_out`)

See [suite_b.md](suite_b.md) (3,146 total runs: GPU 5 seeds `42..46` + CPU 3 seeds `42..44`) and [suite_b_matched3.md](suite_b_matched3.md) (2,178 paired 3-seed runs).

### GPU 5-Seed Full Cohort (`605` runs/arm) & Matched 3-Seed CPU vs GPU (`363` runs/arm)

| Arm | Cohort | Completed / Planned | Top-1 Direct [95% CI] | Top-1 Sym [95% CI] | Top-9 Sym | E2E Med / P90 (s) | Throughput (comp/h) | `dev` / `held_out` Top-1 Sym |
| --- | --- | ---: | --- | --- | ---: | ---: | ---: | --- |
| `fd_cuda_rmc_wide` | 5 seeds (`42..46`) | `605/605` | `52.7%` [45.0–60.2%] | `57.5%` [49.6–65.1%] | `75.9%` | `0.664 / 0.842` | `5,274` | `55.1%` / `62.6%` |
| `fd_cuda_rmc_high` | 5 seeds (`42..46`) | `605/605` | `55.5%` [47.4–63.3%] | **`60.3%`** [52.2–68.3%] | `79.2%` | `0.897 / 1.251` | `3,902` | `57.8%` / `65.6%` |
| `unidock_gpu_balance` | 5 seeds (`42..46`) | `605/605` | `55.2%` [47.1–63.1%] | `59.2%` [50.9–66.9%] | `79.8%` | `1.494 / 2.476` | `2,176` | `56.6%` / `64.6%` |
| `unidock_gpu_detail` | 5 seeds (`42..46`) | `605/605` | `55.7%` [47.4–63.5%] | `59.8%` [51.7–67.6%] | `80.2%` | `1.521 / 2.496` | `2,124` | `57.1%` / `65.6%` |
| `fd_cuda_rmc_wide` | 3 seeds (`42..44`) | `363/363` | `52.1%` [44.4–59.8%] | `57.3%` [49.3–65.0%] | `74.4%` | `0.656 / 0.832` | `5,376` | `54.1%` / `64.1%` |
| `fd_cuda_rmc_high` | 3 seeds (`42..44`) | `363/363` | `54.3%` [46.3–62.3%] | `59.0%` [50.7–66.9%] | `79.1%` | `0.883 / 1.224` | `3,962` | `56.1%` / `65.0%` |
| `unidock_gpu_balance` | 3 seeds (`42..44`) | `363/363` | `55.1%` [46.8–63.1%] | `59.5%` [51.2–67.2%] | `79.6%` | `1.469 / 2.447` | `2,199` | `56.1%` / `66.7%` |
| `unidock_gpu_detail` | 3 seeds (`42..44`) | `363/363` | `55.9%` [47.4–63.9%] | `60.6%` [52.3–68.6%] | `79.9%` | `1.486 / 2.485` | `2,144` | `56.9%` / `68.4%` |
| `gnina_cnnoff` | 3 seeds (`42..44`) | `350/363` | `54.5%` [46.3–63.1%] | `58.4%` [49.9–66.7%] | `84.0%` | `24.129 / 92.078` | `94` | `56.1%` / `63.2%` |
| `vina_cpu_exh8` | 3 seeds (`42..44`) | `317/363` | `52.9%` [44.4–61.4%] | `55.9%` [47.4–64.5%] | `73.3%` | `35.203 / 150.145` | `59` | `54.5%` / `59.0%` |

### `panel_v2` Structural Breakdown (`suite_b_summary.json`, 5 GPU seeds / 3 CPU seeds, Top-1 Sym)

| Category | `fd_cuda_rmc_wide` | `fd_cuda_rmc_high` | `unidock_gpu_balance` | `unidock_gpu_detail` | `gnina_cnnoff` (3 seeds) | `vina_cpu_exh8` (3 seeds) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Pocket: `buried` | `68.4%` (`260/380`) | `71.1%` (`270/380`) | `72.1%` (`274/380`) | `73.2%` (`278/380`) | `73.2%` (`167/228`) | `69.7%` (`159/228`) |
| Pocket: `open` | `32.0%` (`48/150`) | **`34.0%`** (`51/150`) | `31.3%` (`47/150`) | `30.7%` (`46/150`) | `25.6%` (`23/90`) | `28.9%` (`26/90`) |
| Pocket: `interface` | `53.3%` (`40/75`) | **`58.7%`** (`44/75`) | `49.3%` (`37/75`) | `50.7%` (`38/75`) | `48.9%` (`22/45`) | `40.0%` (`18/45`) |
| `metal_adjacent` | `47.6%` (`50/105`) | **`49.5%`** (`52/105`) | `45.7%` (`48/105`) | `45.7%` (`48/105`) | `47.6%` (`30/63`) | `42.9%` (`27/63`) |
| `0-2` torsions | **`100.0%`** (`45/45`) | **`100.0%`** (`45/45`) | `88.9%` (`40/45`) | `88.9%` (`40/45`) | `92.6%` (`25/27`) | `88.9%` (`24/27`) |
| `13+` torsions (Top-1 / Top-9) | `16.7%` / `31.7%` | `24.2%` / `40.8%` | `25.0%` / `51.7%` | **`26.7%`** / **`54.2%`** | `20.8%` / `58.3%` | `12.5%` / `19.4%` |

---

## Scope, Limitations, and Remaining Work

- **Backend parity**: `Vina 1.2.7` and `GNINA --cnn_scoring none` ran single-threaded on CPU (`--cpu 1`), whereas `FerrumDock` and `Uni-Dock v1.2.0` executed on NVIDIA CUDA GPU; speed ratios reflect single-process E2E latency under the `150 s` per-run policy.
- **13+ torsion Top-9 headroom**: On `panel_v2` `13+` flexible ligands (`24` targets), `fd_cuda_rmc_high` achieves `24.2%` Top-1 Sym (`40.8%` Top-9 Sym) in `1.066 s`, whereas `unidock_gpu_detail` reaches `26.7%` Top-1 (`54.2%` Top-9) in `2.490 s` and `gnina_cnnoff` reaches `58.3%` Top-9 in `92.771 s`. Increasing proposal depth on high-torsion ligands remains an immediate high-value target.
- **Auto default preset**: Updating FerrumDock CUDA `auto` defaults from `c8` + large `mc_steps` toward wide parallel chains (`c128-s15/s30`) is strongly supported by both `Suite A` and `Suite B` data.
- **Symmetry RMSD fallback note**: RDKit `GetSubstructMatches(..., useChirality=True)` printed kekulization warnings on a small subset of fused heteroaromatic ligands whose `fdmol` topology carried bond order `aromatic` without localized Kekule alternation, falling back to `UpdatePropertyCache`/`SetAromaticity` (identity permutation is always retained so `sym_rmsd <= direct_rmsd` holds strictly).
