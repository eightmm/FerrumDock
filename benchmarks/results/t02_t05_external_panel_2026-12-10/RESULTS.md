# Expanded Panel v2 (`121` Targets), T02 Checkpoint CPU Benchmark, and T05 External Comparator Results (`2026-12-10`)

## Summary

This study delivers three artifacts and verified empirical benchmarks at revision `1326cfae52cf9c65845162959ca447636c65ddb6` (`main`):

1. **Expanded `panel_v2` Benchmark Dataset (`121` targets: `82 dev`, `39 held_out`)**: Built and SHA-256 verified using [prepare_panel_v2.py](../../panel_v2/prepare_panel_v2.py) and [manifest.json](../../panel_v2/manifest.json) across `35 panel_v1` + `40 panel_v1_quota` + `46 panel_v2_expansion` public wwPDB CC0 1.0 structures (`0` excluded, `726` prepared files, `242` raw PDB/CCD files verified locally).
2. **T02 960-Run CPU Checkpoint Benchmark (`panel_v1` `dev` 24 targets × 10 seeds)**: Audited **960/960 planned runs** with zero errors ([t02_dev24.md](t02_dev24.md)). Continuous MC (`Continue MC`: Direct Top-1 `117/240 = 48.8%`, Top-9 `150/240 = 62.5%`) outperformed or matched checkpointed restarts (`Fresh starts`: `116/240 = 48.3%`, `Energy bank`: `115/240 = 47.9%`, `CSA bank`: `115/240 = 47.9%`; paired `CSA bank - Continue MC` Top-1 delta `-0.83 pp [95% CI -2.08, +0.00]`), establishing no promotion case for T06 checkpoint bank restart on the equal-evaluation Vina profile.
3. **T05 External Comparator Suites (5,246 total benchmark runs across `FerrumDock --resident-mc`, `Uni-Dock v1.2.0 GPU`, `AutoDock Vina 1.2.7 CPU`, and `GNINA v1.3.3 --cnn_scoring none`)**: Evaluated with both Direct heavy-atom receptor-frame RMSD and RDKit chirality-aware Symmetry RMSD (`<= 2.0 Å`), keeping every 150 s timeout and failure in planned denominators ([suite_a.md](suite_a.md), [suite_a_matched5.md](suite_a_matched5.md), [suite_b.md](suite_b.md), [suite_b_matched3.md](suite_b_matched3.md)).
   - **Suite A, matched 5 seeds (175 runs/arm).** FerrumDock high reached 99/175 (56.6%) Top-1 Sym and 118/175 (67.4%) Top-9 Sym, including 39/55 (70.9%) held-out Top-1 hits. Median per-run E2E was 0.840 s for high and 0.616 s for wide (55.4% Top-1 Sym), versus 1.848–1.986 s for the two Uni-Dock GPU arms (both 55.4%). GNINA and Vina reached 54.3% and 51.4% Top-1 Sym with 10 and 33 timeouts, respectively.
   - **Suite B, 121 targets.** Across five GPU seeds, FerrumDock high reached 365/605 (60.3%) Top-1 Sym and 479/605 (79.2%) Top-9 Sym, with zero failures and 0.897 s median E2E. Uni-Dock detail reached 59.8% and 80.2% at 1.521 s, and balance reached 59.2% and 79.8% at 1.494 s. The matched three-seed comparison below uses 363 planned runs per arm.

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

## T05 invocation and timing evidence

The command below reconstructs the runner interface for each suite and lane. Use the suite manifest and its prepared targets directory, and a distinct output prefix for each lane. The archived lane summaries record the target set, arms, seeds and timeout. The original command line and actual CPU worker count were not archived. The command makes the runner default of eight CPU workers explicit.

```sh
python3 benchmarks/run_external_panel.py \
  --manifest "$manifest" --targets-dir "$targets_dir" --split all \
  --arms "$arms" --seeds "$seeds" --timeout 150 --cpu-workers 8 \
  --ferrumdock "$fd" --unidock "$unidock" --vina-python "$vina_python" --gnina "$gnina" \
  --out-jsonl "$prefix.jsonl" --summary-json "$prefix.json" --summary-md "$prefix.md"
```

Pass comma-separated arm and seed lists. Suite A used GPU seeds 42–51 and CPU seeds 42–46. Suite B used GPU seeds 42–46 and CPU seeds 42–44. Both GPU lanes included FerrumDock wide/high and Uni-Dock balance/detail. Suite A also included FerrumDock auto. Both CPU lanes used Vina and GNINA. [Suite A GPU](suite_a_gpu_summary.json) · [Suite A CPU](suite_a_cpu_summary.json) · [Suite B GPU](suite_b_gpu_summary.json) · [Suite B CPU](suite_b_cpu_summary.json)

Each lane reports completions divided by the sum of all run wall times in hours, including failed runs. GPU runs were serialized. CPU runs used concurrent single-threaded processes whose wall times overlap. CPU contention affects the recorded latency and exposure to the 150 s timeout. All timeouts count as misses in planned accuracy denominators. The archive provides neither elapsed CPU-lane throughput nor isolated CPU latency.

FerrumDock search timing was lost because the original reader missed the manifest field `timing_ms.search_ms`. Across eight T05 summary JSON files all 546 `search_median_s` entries are null (98 in the combined Suite A summary and 84 in Suite B). Original T05 per-run JSONL, manifests and logs were unavailable for recovery. The separate T02 CPU checkpoint cohort cannot supply these timings. The archived nulls are retained. Future runs must preserve the complete per-run rows and runner metadata alongside the summaries so stage timings and denominators can be audited.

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

| Arm | Cohort | Completed / Planned | Top-1 Direct [95% CI] | Top-1 Sym [95% CI] | Top-9 Sym | E2E Med / P90 (s) | Completions / summed run-wall hour | `held_out` Top-1 Sym |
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

In the 10-seed GPU cohort, `fd_cuda_rmc_auto` used 8 chains with DOF-scaled
`mc_steps=auto` and reached 48.0% Top-1 Sym at 4.578 s median wall time.
`fd_cuda_rmc_high` used 128 chains × 30 steps and reached 56.9% at 0.896 s.
The arms differed in both chain count and proposal depth.

---

## T05 Suite B: Expanded `panel_v2` (`121` Targets: `82 dev + 39 held_out`)

See [suite_b.md](suite_b.md) (3,146 total runs: GPU 5 seeds `42..46` + CPU 3 seeds `42..44`) and [suite_b_matched3.md](suite_b_matched3.md) (2,178 paired 3-seed runs).

### GPU 5-Seed Full Cohort (`605` runs/arm) & Matched 3-Seed CPU vs GPU (`363` runs/arm)

| Arm | Cohort | Completed / Planned | Top-1 Direct [95% CI] | Top-1 Sym [95% CI] | Top-9 Sym | E2E Med / P90 (s) | Completions / summed run-wall hour | `dev` / `held_out` Top-1 Sym |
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

### Matched three-seed Top-1 Sym differences

All gaps use the observed hit-count difference divided by 363. The 95% target-cluster bootstrap intervals describe each arm individually. The archive contains no paired intervals for these gaps. [Matched three-seed summary](suite_b_matched3_summary.json)

| Arm | Top-1 Sym hits / planned | Top-1 Sym (marginal 95% CI) | Gap vs Vina (pp) |
| --- | ---: | ---: | ---: |
| `vina_cpu_exh8` | 203/363 | 55.92% [47.38–64.46%] | reference |
| `fd_cuda_rmc_wide` | 208/363 | 57.30% [49.31–65.01%] | +1.38 |
| `fd_cuda_rmc_high` | 214/363 | 58.95% [50.69–66.94%] | +3.03 |
| `unidock_gpu_balance` | 216/363 | 59.50% [51.24–67.22%] | +3.58 |
| `unidock_gpu_detail` | 220/363 | 60.61% [52.34–68.60%] | +4.68 |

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

- **13+ torsion Top-9 headroom**: On `panel_v2` `13+` flexible ligands (`24` targets), `fd_cuda_rmc_high` achieves `24.2%` Top-1 Sym (`40.8%` Top-9 Sym) in `1.066 s`, whereas `unidock_gpu_detail` reaches `26.7%` Top-1 (`54.2%` Top-9) in `2.490 s` and `gnina_cnnoff` reaches `58.3%` Top-9 in `92.771 s`. Increasing proposal depth on high-torsion ligands remains an immediate high-value target.
- **Symmetry RMSD fallback note**: RDKit `GetSubstructMatches(..., useChirality=True)` printed kekulization warnings on a small subset of fused heteroaromatic ligands whose `fdmol` topology carried bond order `aromatic` without localized Kekule alternation, falling back to `UpdatePropertyCache`/`SetAromaticity` (identity permutation is always retained so `sym_rmsd <= direct_rmsd` holds strictly).
