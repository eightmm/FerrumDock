# Full PB2-308 Paired CPU Docking Benchmark — 2026-12-24

Status: **CPU VERIFIED (2,772/2,772 runs completed, 0 failures; strict pre-label sealing)**

## 1. Protocol, Provenance & Sealing

- **Cohort**: Full PoseBusters v2 roster (**308/308 targets**, exact `data/local/pb2-308-v1/source/roster.txt` order):
  - `strict-275`: 275 full receptors (`270` ligand-identity-matched, `5` start-vs-reference stereo/protonation mismatches: `5SAK_ZRY`, `6XHT_V2V`, `7B94_ANP`, `8D5D_5DK`, `8G0V_YHT`)
  - `experimental-full-31`: 31 Recovery 20/21/22 full receptors (`31/31` ligand-identity-matched)
  - `pocket-cropped-2`: 2 Recovery 22 pocket-cropped receptors (`7M31_TDR`, `8F4J_PHO`, `scope: pocket-cropped-v1`, `2/2` ligand-identity-matched)
- **Prepared manifest**: `data/local/pb2-308-v1/pb2_308_bench_2026-12-24/prepared_manifest.json` (`SHA-256 = b7f6188e5e29d5e295fa7213cd23f9c6f06c0b056a18f6675c73674110bb0a62`)
- **Docking binary**: `target/release/ferrumdock` (`SHA-256 = 606241aaf73375115b0e3a48acbeb8c740356a0aaa748ede987369da13c3a5e9`)
- **Runner**: `benchmarks/empirical_scoring/run_pb2_308_full_bench.py` (`data/local/pb-venv/bin/python`: `rdkit 2026.9.3`, `posebusters 0.6.5`)
- **Host**: Linux x86_64 (`Intel Core i5-14600KF`, 20 threads), 16 parallel single-thread workers (`--cpu-threads 1`). No visible CUDA device in this session (`CUDA error 100`); all measurements are CPU-verified.
- **Matched search policy**: `--backend cpu --scoring vina --policy-preset steric-cooperative-v1 --search-evaluation-budget 32768 --num-modes 9 --cpu-threads 1`, seeds `[42, 43, 44]` (**924 trials/arm × 3 arms = 2,772 total runs**):
  - `A0_default`: `--init-sampler random --pose-ranking default`
  - `A1_wide_core`: `--init-sampler random --pose-ranking empirical-core-v1` (internal diverse pool `20 -> 9`)
  - `A2_s05_wide_core`: `--init-sampler torsion-bank --pose-ranking empirical-core-v1` (low-strain ligand-only torsion bank + wide pool `20 -> 9`)
- **Strict pre-label sealing**:
  - Phase 1 executed all 2,772 docking runs (`469.8 s` wall, **0 failures**) without reading `ref_sdf` or `rec_pdb`, sealing every run's `poses.pdbqt`, `poses.sdf`, and `scores.tsv` SHA-256 digests in `sealed_docking_receipt.json`.
  - Phase 2 verified every sealed `poses.sdf` digest, computed RDKit chiral symmetry-aware (`useChirality=True` after `AssignStereochemistryFrom3D`, verified `chiral_automorphisms >= 1` on `303/303` identity-matched targets and `0` on `5/5` mismatched targets) and direct heavy-atom RMSD `<= 2.0 Å`, and evaluated PoseBusters 0.6.5 (`config='redock'`, `Chem.AddHs(..., addCoords=True)` matching `run_posebusters_v2._evaluate_pb_df`) on all 2,772 Top-1 poses (`390.9 s` initial full PB+RMSD pass; `0.8 s` RMSD re-evaluation with `AssignStereochemistryFrom3D` reusing SHA-256-verified PoseBusters results; note that the top-level `dock_wall_s: 0.56` and `eval_wall_s: 0.8` fields in the JSON files reflect that `--reuse-pb` re-evaluation pass, while per-run `wall_ms` and `sum_cpu_s` preserve the exact Phase 1 timings).
- **Statistics**: All 308 targets, all seeds, and all failures (`0`) included in every denominator; 10,000-draw paired target-cluster bootstrap 95% CIs (`seed = 20261224`).
- **Raw artifacts**: `summary.json`, `rows.json`, `sealed_docking_receipt.json` in `benchmarks/results/pb2_308_cpu_bench_2026-12-24/`.

---

## 2. Main Results Across Stratified Cohorts

### 2A. Full 308/308 PB2 Roster (924 trials/arm, 0 failures)

| Arm | T1 Sym (%) | T3 Sym | T9 Sym | MRR Sym | T1 Direct (%) | T1 PB-Valid (%) | **T1 Joint (`<=2Å & PB`) (%)** | Med ms (Ovhd %) | Sum CPU s | vs `A0` Sym (G/L, Δ pp, 95% CI) | vs `A0` Joint (G/L, Δ pp, 95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `A0_default` | 313 (33.87) | 413 | 458 | 0.3967 | 295 (31.93) | 850 (91.99) | 303 (32.79) | 2504.9 (+0.0%) | 2489.7 | baseline | baseline |
| **`A1_wide_core`** | **326 (35.28)** | **417** | **459** | **0.4052** | **308 (33.33)** | **850 (91.99)** | **316 (34.20)** | **2573.2 (+2.7%)** | **2500.6** | **17/4, +1.41 [+0.32, +2.60]** | **17/4, +1.41 [+0.32, +2.60]** |
| `A2_s05_wide_core` | 308 (33.33) | 394 | 435 | 0.3854 | 294 (31.82) | 845 (91.45) | 299 (32.36) | 2590.3 (+3.4%) | 2509.8 | 107/112, -0.54 [-3.68, +2.60] | 104/108, -0.43 [-3.46, +2.71] |

`A2_s05_wide_core` vs `A1_wide_core` on full 308: Sym `99/117, -1.95 pp [-4.98, +1.19]`; Joint `96/113, -1.84 pp [-4.87, +1.19]`.

### 2B. Clean 303/308 Ligand-Identity-Matched Subset (909 trials/arm, 0 failures)

| Arm | T1 Sym (%) | T3 Sym | T9 Sym | MRR Sym | T1 Direct (%) | T1 PB-Valid (%) | **T1 Joint (%)** | Med ms (Ovhd %) | vs `A0` Sym (G/L, Δ pp, 95% CI) | vs `A0` Joint (G/L, Δ pp, 95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `A0_default` | 313 (34.43) | 413 | 458 | 0.4033 | 295 (32.45) | 836 (91.97) | 303 (33.33) | 2503.8 (+0.0%) | baseline | baseline |
| **`A1_wide_core`** | **326 (35.86)** | **417** | **459** | **0.4119** | **308 (33.88)** | **836 (91.97)** | **316 (34.76)** | **2569.4 (+2.6%)** | **17/4, +1.43 [+0.33, +2.64]** | **17/4, +1.43 [+0.33, +2.64]** |
| `A2_s05_wide_core` | 308 (33.88) | 394 | 435 | 0.3917 | 294 (32.34) | 832 (91.53) | 299 (32.89) | 2575.5 (+2.9%) | 107/112, -0.55 [-3.74, +2.64] | 104/108, -0.44 [-3.52, +2.75] |

`A2_s05_wide_core` vs `A1_wide_core` on clean 303: Sym `99/117, -1.98 pp [-5.06, +1.10]`; Joint `96/113, -1.87 pp [-4.84, +1.21]`.

### 2C. Breakdown by Receptor Tier

| Tier (Targets / Trials) | Arm | T1 Sym (%) | T3 | T9 | MRR | T1 Joint (%) | PB % | Med ms | vs `A0` Sym (G/L, Δ pp, 95% CI) | vs `A0` Joint (G/L, Δ pp, 95% CI) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `strict-275` (275 / 825) | `A0_default` | 283 (34.30) | 364 | 406 | 0.3972 | 275 (33.33) | 92.61 | 2488.4 | baseline | baseline |
| `strict-275` (275 / 825) | **`A1_wide_core`** | **297 (36.00)** | **369** | **407** | **0.4079** | **289 (35.03)** | **92.73** | 2574.1 | **16/2, +1.70 [+0.61, +2.91]** | **16/2, +1.70 [+0.61, +2.91]** |
| `strict-275` (275 / 825) | `A2_s05_wide_core` | 280 (33.94) | 350 | 383 | 0.3870 | 274 (33.21) | 91.76 | 2585.8 | 98/101, -0.36 [-3.76, +3.15] | 97/98, -0.12 [-3.39, +3.27] |
| `strict-275_clean` (270 / 810) | `A0_default` | 283 (34.94) | 364 | 406 | 0.4045 | 275 (33.95) | 92.59 | 2484.0 | baseline | baseline |
| `strict-275_clean` (270 / 810) | **`A1_wide_core`** | **297 (36.67)** | **369** | **407** | **0.4155** | **289 (35.68)** | **92.72** | 2573.6 | **16/2, +1.73 [+0.62, +2.96]** | **16/2, +1.73 [+0.62, +2.96]** |
| `strict-275_clean` (270 / 810) | `A2_s05_wide_core` | 280 (34.57) | 350 | 383 | 0.3941 | 274 (33.83) | 91.85 | 2575.2 | 98/101, -0.37 [-3.83, +3.09] | 97/98, -0.12 [-3.46, +3.33] |
| `experimental-full-31` (31 / 93) | `A0_default` | **27 (29.03)** | **46** | 49 | **0.3862** | **25 (26.88)** | 88.17 | 2700.1 | baseline | baseline |
| `experimental-full-31` (31 / 93) | `A1_wide_core` | 26 (27.96) | 45 | 49 | 0.3746 | 24 (25.81) | 87.10 | 2528.1 | 1/2, -1.08 [-6.45, +3.23] | 1/2, -1.08 [-6.45, +3.23] |
| `experimental-full-31` (31 / 93) | `A2_s05_wide_core` | 25 (26.88) | 41 | 49 | 0.3637 | 22 (23.66) | 88.17 | 2573.8 | 9/11, -2.15 [-8.60, +4.30] | 7/10, -3.23 [-10.75, +3.23] |
| `pocket-cropped-2` (2 / 6) | `A0_default` | 3 (50.00) | 3 | 3 | 0.5000 | 3 (50.00) | 66.67 | 3635.4 | baseline | baseline |
| `pocket-cropped-2` (2 / 6) | `A1_wide_core` | 3 (50.00) | 3 | 3 | 0.5000 | 3 (50.00) | 66.67 | 3304.9 | 0/0, +0.00 [+0.00, +0.00] | 0/0, +0.00 [+0.00, +0.00] |
| `pocket-cropped-2` (2 / 6) | `A2_s05_wide_core` | 3 (50.00) | 3 | 3 | 0.5000 | 3 (50.00) | **100.00** | 3156.0 | 0/0, +0.00 [+0.00, +0.00] | 0/0, +0.00 [+0.00, +0.00] |

---

## 3. Individual Pocket-Cropped Targets (`7M31_TDR`, `8F4J_PHO`)

| Target | Arm | Seed 42 (Top-1 Sym / Best / PB / Joint) | Seed 43 (Top-1 Sym / Best / PB / Joint) | Seed 44 (Top-1 Sym / Best / PB / Joint) |
| --- | --- | --- | --- | --- |
| `7M31_TDR` (`sf4-unassigned-v1`) | `A0_default` | `0.4896 Å / 0.4896 Å / True / True` | `0.4892 Å / 0.4892 Å / True / True` | `0.4901 Å / 0.4901 Å / True / True` |
| `7M31_TDR` (`sf4-unassigned-v1`) | `A1_wide_core` | `0.4896 Å / 0.4896 Å / True / True` | `0.4892 Å / 0.4892 Å / True / True` | `0.4901 Å / 0.4901 Å / True / True` |
| `7M31_TDR` (`sf4-unassigned-v1`) | `A2_s05_wide_core` | `0.4896 Å / 0.4896 Å / True / True` | `0.4892 Å / 0.4892 Å / True / True` | `0.4901 Å / 0.4901 Å / True / True` |
| `8F4J_PHO` (`cofactor-unassigned-v1`) | `A0_default` | `2.5397 Å / 2.5397 Å / True / False` | `5.8998 Å / 2.3067 Å / False / False` | `6.3253 Å / 6.3253 Å / False / False` |
| `8F4J_PHO` (`cofactor-unassigned-v1`) | `A1_wide_core` | `2.5397 Å / 2.5397 Å / True / False` | `5.8998 Å / 2.3067 Å / False / False` | `6.3253 Å / 6.3253 Å / False / False` |
| `8F4J_PHO` (`cofactor-unassigned-v1`) | `A2_s05_wide_core` | `2.8551 Å / 2.8551 Å / True / False` | `2.7337 Å / 2.7337 Å / True / False` | `2.5672 Å / 2.5672 Å / True / False` |

- `7M31_TDR` achieved **3/3 (100%) Joint hits (`0.489–0.490 Å`)** on every arm.
- `8F4J_PHO` (64-heavy-atom macrocyclic pheophytin `PHO` with long phytyl tail) reached `2.31–2.86 Å` without crossing `2.0 Å`, while `A2_s05_wide_core` improved its Top-1 PoseBusters validity from `1/3` to `3/3` (eliminating `internal_energy` and cofactor/protein steric clashes).

---

## 4. Top Per-Target Swaps & Root-Cause Analysis

### 4A. `A1_wide_core` vs `A0_default` (17 gains vs 4 losses on Top-1 Sym & Joint)

- **Top wins (14 targets)**: `7FT9_4MB` (`+2`: 2 vs 0), `7QFM_AY3` (`+2`: 3 vs 1), `8EX2_Q2Q` (`+2`: 2 vs 0), and `+1` each on `5SIS_JSM`, `7ECR_SIN`, `7F5D_EUO`, `7OLI_8HG`, `7OP9_06K`, `7PGX_FMN`, `7R9N_F97`, `7UY4_SMI`, `7WKL_CAQ`, `7Z2O_IAJ`, `8DKO_TFB`.
- **All losses (3 targets)**: `8BTI_RFO` (`-2`: 0 vs 2, in `experimental-full-31`), `7TM6_GPJ` (`-1`: 0 vs 1), `8AQL_PLG` (`-1`: 2 vs 3).
- **Conclusion**: Wide-pool unfitted **`empirical-core-v1`** (`A1_wide_core`) delivers a **statistically significant improvement (`+1.41 pp`, 95% CI `[+0.32, +2.60]`, `17/4` G/L)** across the full 308-target PoseBusters v2 benchmark (and **`+1.73 pp`, CI `[+0.62, +2.96]`, `16/2` G/L** on clean `strict-275`) on **both** chiral symmetry RMSD and joint PoseBusters-valid success, at **`+2.7%`** median wall-time overhead (`+0.4%` sum CPU time).

### 4B. `A2_s05_wide_core` vs `A1_wide_core` — Why `torsion-bank` Trailed Under `steric-cooperative-v1`

- **Top wins vs `A0`**: `7Z2O_IAJ` (`+3`), `8EX2_Q2Q` (`+3`), `6Z14_Q4Z` (`+2`), `6Z2C_Q5E` (`+2`), `7DUA_HJ0` (`+2`), `7FB7_8NF` (`+2`), `7KB1_WBJ` (`+2`), `7LMO_NYO` (`+2`), `7NF3_4LU` (`+2`), `7NXO_UU8` (`+2`).
- **Top losses vs `A0`**: `7NPL_UKZ` (`-3`), `6M2B_EZO` (`-2`), `6XG5_TOP` (`-2`), `7E4L_MDN` (`-2`), `7M6K_YRJ` (`-2`), `7MOI_HPS` (`-2`), `7NP6_UK8` (`-2`), `7ODY_DGI` (`-2`), `7TUO_KL9` (`-2`), `7TYP_KUR` (`-2`).
- **Root cause identified from run manifests**:
  1. **Chain attrition from `max_init_retries_per_chain = 0`**: `apply_init_sampler` inherited Halton's `max_init_retries_per_chain = 0` rule for explicit starts. Across 924 runs, `A0_default` and `A1_wide_core` completed **16.000/16** chains on `924/924` runs (`0` runs `< 16`), whereas `A2_s05_wide_core` dropped 1–3 walkers on **`72/924` runs** (`min = 13`, `mean = 15.909`, `mean_evals = 32,611.3` vs `32,768.0`).
  2. **Interaction with soft-core cooperative search**: Unlike hard-grid independent MC (where `S05` gained `+2.44 pp` dev / `+4.10 pp` held-out by avoiding severe initial torsion clashes), `steric-cooperative-v1` already relaxes overlaps across 3 soft-repulsion replica levels; restricting initial torsions to vacuum low-strain conformers without retry protection reduced `Top-9` oracle recall (`459 -> 435`).
- **Recommendation**: Keep **`--init-sampler random`** as the default; treat **`--init-sampler torsion-bank`** as an experimental opt-in (strongest on hard-grid independent MC; for cooperative search, retry-safe initialization should be evaluated before any promotion). Promote **`--pose-ranking empirical-core-v1`** as the leading verified opt-in empirical ranker (`+2.85 pp` Panel v2 dev, `+1.03 pp` Panel v2 held-out, **`+1.41 pp [+0.32, +2.60]`** full PB2-308 Joint & Sym).
