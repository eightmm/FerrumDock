# FerrumDock Search Policy, FerrumScore, CUDA GPU, and Panel v2 Benchmark Results Summary

- **Git Revision (bench runtime / host+CUDA kernels):** `fd7fed5e0071cce2c9dba4f98e644cae312e28f7`
- **Binaries (`release --locked --offline`):**
  - `target/release/ferrumdock` (`sha256: d790930fc6e55989d99039956ffb3648ae9f1e482d2379878ff27df6820bc6b1`)
  - `target/release/examples/search_policy_bench` (`sha256: 630685a5c6f93cfb57cb474677dd2ff6fc694ba50210f318a5e57eaffe469a48`)
  - CUDA PTX (`cuda_kernels=rust`): `b03b3db684e27435196aa659b7bf74786d2a47c32f57dd4fb72531dc2192a971`
- **Primary endpoint & inference unit:** Direct receptor-frame Top-1 RMSD `<= 2.0 A` success rate averaged across seeds per target with all errors/rejections retained in denominators. Paired target-level differences report 10,000-resample bootstrap 95% CIs, exact two-sided sign test, Wilcoxon signed-rank (`zero_method="wilcox"` primary, `"pratt"` sensitivity), and Holm correction over the 4 pre-declared contrasts.
- **Off-repo compressed raw archives (`.jsonl.xz`, verbose audit JSONs):** Indexed with exact paths, sizes, and SHA-256 digests in [`panel_v2_provenance_and_jobs.md`](panel_v2_provenance_and_jobs.md); only `.xz` compressed archives / `< 5 MB` summaries exist under this directory, verified via [`SHA256SUMS`](SHA256SUMS).

---

## 1. CPU Equal-Evaluation Benchmark (`32,768` evals, `16` starts, `--local-evals 128`, `--grid-threads 1`)

### 1A. Stage A (`n=4` anchor fixtures × `5` arms × `30` seeds = `600 / 600` ok)
Descriptive variance calibration (`stage_a_30seed_summary.md`):
- Direct Top-1 `<= 2.0 A`: `csa` **55.00%** (`[11.67%, 98.33%]`), `mc` **51.67%**, `lga` **50.83%**, `rebh_noswap` **50.83%**, `rebh_swap` **50.00%** (`0 / 120` fails per arm).
- `rebh_swap - rebh_noswap`: `-0.83 pp` (`[-3.33, +1.67]`, Holm `p=1`, swaps `961/1330 = 72.26%`, `0` round trips); `csa - mc`: `+3.33 pp` (`4/0/0`, Holm `p=0.5`, `-0.290 kcal/mol`).

### 1B. Stage B: Panel v1 (`24` `dev` then one-shot `11` `held_out` × `5` arms × `20` seeds, `0` failures)

| Split (`N` targets, runs) | `mc` Top-1 | `lga` Top-1 | `csa` Top-1 | `rebh_noswap` | `rebh_swap` | `rebh_swap - rebh_noswap` (Holm `p`) | `csa - mc` Top-1 (Holm `p`) | `csa - mc` Med Best E (W/T/L, Wilc `p`, Holm `p`) |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| Panel v1 `dev` (`24`, `2,400`) | 33.54% | 32.92% | **34.58%** | 33.54% | 32.92% | -0.62 pp (`[-2.50, +1.46]`, `1`) | +1.04 pp (`[-3.54, +6.25]`, `1`) | `-0.161 kcal` (`20/0/4`, `0.002246`, **`0.008983`**) |
| Panel v1 `held_out` (`11`, `1,100`) | 40.00% | **43.18%** | 42.73% | 40.00% | 39.55% | -0.45 pp (`[-2.73, +1.82]`, `1`) | +2.73 pp (`[-5.91, +11.82]`, `1`) | `-0.392 kcal` (`9/0/2`, `0.01367`, `0.05469`) |

`dev` freeze: [`stage_b_dev_frozen.sha256`](stage_b_dev_frozen.sha256) verified `OK` prior to `held_out`. Swaps accepted in `rebh_swap`: `4111/5480` (`75.02%`, `0` round trips) on `dev`; `1879/2555` (`73.54%`, `0` round trips) on `held_out`. Details: [`stage_b_dev_target_analysis.md`](stage_b_dev_target_analysis.md), [`stage_b_heldout_confirmatory.md`](stage_b_heldout_confirmatory.md).

### 1C. Stage E: Expanded Panel v2 (`121` wwPDB CC0 1.0 targets: `82` `dev` then one-shot `39` `held_out` × `5` arms × `30` seeds, `0` failures)

| Split (`N`, runs, Slurm Job) | `mc` Top-1 (95% CI) | `lga` Top-1 | `csa` Top-1 (95% CI) | `rebh_noswap` | `rebh_swap` | `rebh_swap - rebh_noswap` (W/T/L, Holm `p`, MDE 80%) | `csa - mc` Med Best E (W/T/L, Wilc `p`, Holm `p`) |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| Panel v2 `dev` (`82`, `12,300`, Job `2478`) | 32.89% ([25.73, 40.20]) | 31.75% | **33.58%** ([26.14, 41.18]) | 31.99% | 31.79% | -0.20 pp (`[-1.59, +1.22]`, `24/29/29`, **`1`**, MDE `2.0/2.4 pp`) | `-0.166 kcal` (`67/0/15`, `8.404e-07`, **`3.362e-06`**) |
| Panel v2 `held_out` (`39`, `5,850`, Job `2575`) | 33.59% ([23.42, 44.70]) | **36.92%** | 36.58% ([26.15, 47.61]) | 33.93% | 34.53% | +0.60 pp (`[-0.68, +1.88]`, `10/21/8`, `0.8814`, MDE `1.9/2.2 pp`) | `-0.176 kcal` (`30/0/9`, `0.001391`, **`0.005562`**) |

- Split freeze: [`panel_v2_split_frozen.sha256`](panel_v2_split_frozen.sha256); `dev` post-run freeze: [`stage_e_panel_v2_dev_frozen.sha256`](stage_e_panel_v2_dev_frozen.sha256) (both verified `OK` before `held_out` submission).
- Swaps accepted in `rebh_swap`: `20,977/28,006` (`74.90%`, `0` round trips) on `dev`; `10,003/13,495` (`74.12%`, `0` round trips) on `held_out`. Details: [`stage_e_panel_v2_dev_analysis.md`](stage_e_panel_v2_dev_analysis.md), [`stage_e_panel_v2_heldout_confirmatory.md`](stage_e_panel_v2_heldout_confirmatory.md).

---

## 2. Stage C: FerrumScore Diagnostic Rescoring on Panel v1 `dev` (`18,900` Top-K poses)

Full 24-target denominator retains the **3 / 24** fail-closed metal targets (`1if7` [`ZN`], `1tlp` [`ZN`], `3ptb` [`CA`]: exit code `2`, `"FerrumScore S0 unsupported prepared element or metal"`) as `0%`. Details: [`stage_c_ferrum_rescore.md`](stage_c_ferrum_rescore.md).

| Arm | Supported `n=21` (`vina` / `s0` / `s1` / `s2_synth` / Oracle Top-9) | Full `n=24` (`vina` / `s0` / `s1` / `s2_synth` / Oracle Top-9) |
| --- | --- | --- |
| `mc-chains-v1` | 33.81% / 27.86% / 33.57% / 33.10% / 38.33% | 33.54% / 24.38% / 29.38% / 28.96% / 38.12% |
| `lga-v1` | 33.10% / 30.00% / 35.00% / 35.00% / 40.71% | 32.92% / 26.25% / 30.62% / 30.62% / 42.50% |
| `csa-v1` | 34.76% / 28.57% / 32.14% / 33.81% / 39.05% | 34.58% / 25.00% / 28.12% / 29.58% / 41.04% |
| `rebh_noswap` | 33.81% / 27.38% / 33.10% / 32.62% / 39.05% | 33.54% / 23.96% / 28.96% / 28.54% / 39.17% |
| `rebh_swap` | 32.86% / 26.43% / 32.38% / 31.67% / 38.57% | 32.92% / 23.12% / 28.33% / 27.71% / 38.96% |

- Active `ferrum-s2` (synthetic parameters) terms across `18,900` poses: `pi_stacking` (`14,924` poses, `18/21` targets), `cation_pi` (`3,112`, `15/21`), `halogen_bond` (`225`, `1/21` `1v0p`).

---

## 3. CUDA GPU Docking & Direct `ferrum-s0`

### 3A. Indicative GPU-vs-CPU timings for Panel v2 `dev` (`n=82`, `9,840 / 9,840` GPU runs)

GPU jobs `2479` and `2480` each used one GPU and four allocated host CPUs. The CPU `dev` array `2478` requested one CPU and used one grid thread per task. Its peak overlap was 14 tasks on `server1` and 8 on `server3`, against 14 and 20 schedulable CPUs. Both nodes also ran the comparison GPU jobs during parts of the baseline. The peak including those GPU allocations was 14 and 12 CPUs, respectively. Actual task affinity and the timing impact of shared-node contention were unrecorded. Treat **10.79x batch and 29.86x search** as indicative timing ratios under concurrent node load. [CPU baseline evidence](stage_e_cpu_baseline_environment.md) · [GPU timings](stage_e_panel_v2_gpu.md)

The four host threads used by each GPU job contribute to receptor-grid construction in batch wall time and amortized time. The search interval starts after grid construction. The `cuda_mc_12x_budget` arm used 381,024 mean evaluations versus 32,765 for CPU MC, so its 2.54x batch and 2.95x search ratios compare different amounts of work.

| Arm (`kernel` / `mapping`) | Direct Top-1 (95% CI) | Direct Top-9 | Mean Evals | Batch Wall s | Amort / Search ms | First-Lat s (`med`/`mean`, `n`) | Ligands/h | Indicative ratio (`batch`/`search`) | Δ Direct Top-1 vs CPU (Wilc `p`) | Fails / Runs |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- | --- | ---: |
| `cuda_mc_matched_eval` (`resident-mc` / `warp-per-chain`) | 29.92% ([23.05, 36.99]) | 40.16% | 31,865 | 76.62 | 31.1 / 11.3 | 0.717 / 0.795 (16) | 115,583.3 | 10.79x / 29.86x | -2.97 pp (`p=0.00574`) | 0 / 2460 |
| `cuda_csa_matched_eval` (host CSA / `warp-per-pose`) | 34.72% ([27.20, 42.52]) | 48.01% | 33,598 | 889.20 | 361.5 / 342.7 | 0.836 / 0.949 (16) | 9,959.5 | **0.94x / 0.99x** | +1.14 pp (`p=0.103`) | 0 / 2460 |
| `cuda_lga_matched_eval` (host LGA / `warp-per-pose`) | 29.88% ([23.33, 36.79]) | 42.52% | 30,356 | 3134.81 | 1274.3 / 1255.2 | 1.807 / 2.081 (16) | 2,825.1 | **0.40x / 0.41x** | -1.87 pp (`p=0.193`) | 0 / 2460 |
| `cuda_mc_12x_budget` (`resident-mc` / `warp-per-chain`; `~11.6x` more evals than CPU `mc`) | **54.39%** ([44.55, 63.94]) | **73.62%** | 381,024 | 325.55 | 132.3 / 114.0 | n/a | 27,203.4 | **2.54x / 2.95x** *(unequal evals: 381k vs 32.8k)* | **+21.50 pp** (`p=4.38e-08`) | 0 / 2460 |

Paired GPU contrasts (`n=82`): `mc_12x vs mc_matched` = **+24.47 pp** (`50/20/12`, Wilcoxon `p=1.316e-08`); `csa vs mc_matched` = **+4.80 pp** (`38/24/20`, `p=0.002126`); `csa vs lga` = **+4.84 pp** (`35/28/19`, `p=0.004148`).

### 3B. Stage D: Panel v1 `dev` (`n=24` × `4` arms × `20` seeds = `1,920 / 1,920` ok per node; CPU speedup ratios retracted)
Details in [`stage_d_cuda_dev.md`](stage_d_cuda_dev.md). **Notice:** All Stage D CPU speedup ratios are **retracted (`baseline contaminated by unpinned concurrent shards; do not cite`)** — see Section 4 below; only GPU-only throughput/quality measurements and direct `ferrum-s0` parity apply:
- **`server4` RTX 5070 Ti (CC 12.0, Slurm Job `2450`):** `cuda_mc_matched_eval` **32.71%** (`21.25 s`, `81,318.2 lig/h`), `cuda_csa_matched_eval` **34.79%** (`213.25 s`, `8,103.0 lig/h`), `cuda_lga_matched_eval` **32.08%** (`777.78 s`, `2,221.7 lig/h`), `cuda_mc_matched_walltime` *(raw label — high-budget ~11.7x evals, `383,866` evals, not matched-time)* **48.33%** (`104.13 s`, `16,595.3 lig/h`, `+14.79 pp`, `p=0.00293`). All Stage D CPU speedup ratios: retracted (`baseline contaminated by unpinned concurrent shards; do not cite`).
- **`server1` RTX 4070 Ti SUPER (CC 8.9, Slurm Job `2451`):** `cuda_mc_matched_eval` **30.83%** (`22.21 s`, `77,806.7 lig/h`), `cuda_csa_matched_eval` **35.21%** (`223.30 s`, `7,738.4 lig/h`), `cuda_lga_matched_eval` **31.46%** (`779.28 s`, `2,217.4 lig/h`), `cuda_mc_matched_walltime` *(raw label — high-budget ~11.7x evals, `385,171` evals, not matched-time)* **50.00%** (`110.37 s`, `15,656.4 lig/h`, `+16.46 pp`, `p=0.00411`). All Stage D CPU speedup ratios: retracted (`baseline contaminated by unpinned concurrent shards; do not cite`).
- **CUDA direct `ferrum-s0`:** **21 / 24** accepted, **3 / 24** rejected (`1if7`, `1tlp`, `3ptb`), `max |GPU - CPU| = 4.705e-06` kcal/mol, mean CPU `34.3 ms` vs GPU `264.1 ms` (`server4`), `38.6 ms` vs `225.8 ms` (`server1`).

---

## 4. Baseline Validity
1. **Why Stage D CPU speedup ratios are retracted (`baseline contaminated by unpinned concurrent shards; do not cite`):**
   - Stage B Panel v1 `dev` ran on `lcdd-server` (`AMD Ryzen 9 5900X 12-Core Processor`) as **8 concurrent unpinned CPU shards** (sharing memory bandwidth and cores across all 8 parallel processes), while Stage D GPU runs executed later on `server4` (RTX 5070 Ti) and `server1` (RTX 4070 Ti SUPER).
   - Comparing the exact same 24 Panel v1 `dev` targets between Stage B (`lcdd-server`, 8 concurrent unpinned shards) and Stage E Panel v2 (Slurm `--cpus-per-task=1 --grid-threads 1` jobs on `server1`/`server3`) shows Stage B CPU timings were **3.28x–3.98x** as long under a different host and execution setup:
     - `mc-chains-v1`: **`1687.23 ms`** (Stage B) vs **`423.78 ms`** (Stage E, `3.98x` timing ratio)
     - `csa-v1`: **`1606.40 ms`** (Stage B) vs **`429.95 ms`** (Stage E, `3.74x` timing ratio)
     - `lga-v1`: **`2256.71 ms`** (Stage B) vs **`687.46 ms`** (Stage E, `3.28x` timing ratio)
   - Stage D CPU speedup ratios are retracted. Section 3A provides the indicative Stage E timings under concurrent allocations. [Stage D raw results](stage_d_cuda_dev.json)
2. **Host-CPU allocations and overlap**
   - Slurm GPU jobs (`2450`, `2451`, `2479`, `2480`) requested `--gres=gpu:1 --cpus-per-task=4` (`doctor_smoke`: `cpu_threads = 4`, `cpu_threads_source = slurm-cpus-per-task`), and `ferrumdock dock` was invoked without `--cpu-threads`. Those 4 host threads execute parallel host receptor grid construction (`grid_build_ms`, amortized over 30 seeds in `Batch Wall s` / `Amort ms`), whereas post-grid `GPU Search ms` uses the GPU (`--resident-mc`) or a host population loop calling batched CUDA local opt (`csa`/`lga`).
   - The Panel v2 CPU scripts requested one CPU per task and did not specify a binding policy. Actual affinity masks were unrecorded. Peak CPU-array overlap for `dev` (2478) was 14 tasks on `server1` and 8 on `server3`. For CPU-only `held_out` (2575), peaks were 9 and 6. Including visible concurrent Slurm allocations, peak occupancy while each baseline was active was 14/14 and 12/20 CPUs on the two nodes for `dev` and 14/14 and 13/20 for `held_out`. Only `dev` contributes to the GPU timing ratios. [Per-task intervals and node evidence](stage_e_cpu_baseline_environment.md)
3. **`cuda_mc_matched_walltime` / `cuda_mc_12x_budget` budget caveats:** The Stage D arm keyed `cuda_mc_matched_walltime` in `stage_d_cuda_dev.json` executed `383,866` (`server4`) and `385,171` (`server1`) mean evaluations (`~11.7x` of the `32,768`-eval budget), so its raw label is **not** a matched-wall-time claim. Similarly, Stage E's `cuda_mc_12x_budget` ran `381,024` mean evals (`~11.6x` of CPU `mc`'s `32,765` evals), so its `2.54x / 2.95x` ratio compares heterogeneous evaluation budgets.

---

## 5. Additional Strata: Multi-Pocket & Apo/Holo

- **Multi-Pocket (`10` targets × `3` modes × `20` seeds = `600 / 600` ok, Job `2569`, [`stage_e_multipocket.md`](stage_e_multipocket.md)):** `--pocket-set` (`3` pockets × `6` starts = `18` total) recovered the `primary` crystal pocket in **97.50%** of runs and achieved **16.00%** Direct Top-1 (vs **18.50%** for `single_pocket_6starts`, `-2.50 pp`, Wilcoxon `p=0.3125`; vs **35.00%** for `single_pocket_18starts`, `-19.00 pp`, Wilcoxon `p=0.003906`).
- **Apo/Holo (`3 / 17` strict-gate pairs × `30` seeds, Jobs `2568` CPU `450/450` + `2616` GPU `90/90`, [`stage_e_apo_holo.md`](stage_e_apo_holo.md)):** `apo_2ptn_3ptb` (CA RMSD `0.0961 A`) matches holo (`86.7%–100.0%` CPU vs `93.3%–96.7%`; `90.0%` vs `86.7%` CUDA MC), `apo_1ca2_1if7` (`0.2208 A`) drops to `0.0%` Top-1 (`6.7%–36.7%` CPU Top-9; `0.0%` vs `6.7%` CUDA MC), `apo_1lvy_1elb` (`0.1983 A`) is `0.0%`/`0.0%`. All `14` excluded candidates are retained with explicit gate-failure reasons.

---

## 6. Explicit Scope Gaps & Caveats
1. **Panel v2 GPU `held_out` omitted:** CUDA GPU Panel v2 runs cover `dev` (`n=82`), Apo/Holo (`n=3` pairs), and Panel v1 `dev` (`n=24`); optional GPU `held_out` (`n=39`) was skipped so cluster GPUs remained open for `G03`/`G04`.
2. **Host-controlled GPU CSA/LGA:** Recorded `cuda_csa_matched_eval` and `cuda_lga_matched_eval` dispatch batched CUDA local optimization from host control (`warp-per-pose`), with indicative `0.94x`/`0.40x` batch timing ratios versus CPU (`342.7`/`1255.2 ms` vs `11.3 ms` native `--resident-mc`); native GPU CSA/LGA kernels (`G03`/`G04`) are separate slices.
3. **FerrumScore caveats:** `ferrum-s0` excludes metal-containing targets (`3/24` in Panel v1 `dev`) fail-closed; `ferrum-s1` and `ferrum-s2` are CPU direct only (`ferrum-s0` GPU check is single-point direct scoring only); `ferrum-s2` parameters are synthetic uncalibrated weights.
4. **Holistic docking scope:** Main Panel v1 (`35`) and Panel v2 (`121`) test holo self-redocking in `box.json` native boxes; Multi-Pocket (`10`) and strict Apo/Holo (`3/17`) cover smaller specialized strata with rigid receptors.
