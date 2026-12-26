# Wide-Pool Empirical Ranking, Post-Search Empirical BFGS Refinement & Powered Sampling Ablation — 2026-12-24

Status: **CPU VERIFIED / BENCHMARKED (opt-in experimental; zero changes to default Vina/Vinardo/AD4 paths)**

## 1. Scope, Methodology & Safety Contracts

- **Base revision**: `ea330151` (`main`, additive opt-in changes in `fd-scoring::empirical`, `fd-optim::adaptive_search`, `fd-cli::dock`, `fd-cli/tests/empirical_pose_ranking.rs`, `fd-cli/examples/p5_search_bench.rs`, and `benchmarks/empirical_scoring/`).
- **Release binaries**:
  - `target/release/ferrumdock` SHA-256: `bb9d3e9f057a974340407b600da9f854efe417e908187e8080739f107405d37d`
  - `target/release/examples/p5_search_bench` SHA-256: `cdb8bb541fda1fda6b11a0b036b64eef5db12a002ac0fe59a407d61abede2b84`
- **Host**: Linux x86_64 (`Intel Core i5-14600KF`, 20 threads), pinned Rust `1.100.1`, `rdkit 2026.9.3`, `meeko 0.8.0`.
- **CUDA note**: `ferrumdock doctor --backend cuda --smoke` reported `CUDA error 100` (no visible CUDA device assigned in this session); all measurements below are **CPU-verified**.
- **Byte-identical default contract**: `target/release/ferrumdock dock` with omitted `--pose-ranking` and with `--pose-ranking default` matched pinned `data/local/adv_scoring_baseline/ferrumdock-baseline` byte-for-byte on `scores.tsv`, `poses.pdbqt`, and `poses.sdf` (`1stp` fixture).
- **Finite-difference gradient verification**: `PreparedEmpiricalPoseEvaluator` (`crates/fd-scoring/src/empirical/evaluator.rs`) computes exact analytic Cartesian gradients for arbitrary `(w_base_inter, w_base_intra)` weights + box penalty + restraints and projects into full pose DOFs via `MolecularKinematics::project_gradient` (exact SO(3) left Jacobian away from identity + all active ligand torsions; rejects `w_buried_polar != 0.0`). Central finite-difference tests ($h = 10^{-6}$, `abs <= 1e-5` or `rel <= 1e-5`) passed across all DOFs on synthetic systems (`core_v1`, `rank_v2_fitted`, `scaled_inter_intra`, `rank_v1_no_buried`) and real complexes (`3ptb` 7 DOFs, `1stp` 12 DOFs, `10gs` 22 DOFs for both `core_v1` and `rank_v2_fitted`).
- **Zero-leakage & statistical protocol**:
  - Zero crystal coordinates or RMSD labels ever enter search, conformer generation, empirical refinement, or ranking.
  - All RMSD labels are computed in a strict post-seal pass against `crystal_ligand_heavy.json` (and `ref_sdf` graph automorphisms for PB2 symmetry-aware RMSD).
  - **All seeds and all failures are included in every denominator** (0 failures across all 6,440 docking runs below).
  - Paired 95% confidence intervals use 10,000 target-cluster bootstrap draws (`seed = 20261224`).

---

## 2. End-to-End `ferrumdock dock` CLI Benchmark: Wide-Pool Empirical Ranking & Empirical BFGS Refinement

Driver: `benchmarks/empirical_scoring/run_cli_empirical_bench.py`
Command policy: `ferrumdock dock --backend cpu --scoring vina --policy-preset steric-cooperative-v1 --search-evaluation-budget 32768 --num-modes 9 --cpu-threads 1`
Wide-pool internal search collects `max(num_modes, 20) = 20` diverse candidates before empirical ranking/refinement and final truncation to `9` modes. Empirical refinement uses `--empirical-refine-evals 32` (`PreparedEmpiricalPoseEvaluator` + BFGS on all retained wide-pool candidates with finiteness, box-feasibility, monotonicity, and geometry-validity safety guards, followed by 2.0 Å diversity re-clustering).

### 2A. Panel v2 Dev (ALL 82 targets × 3 seeds = 246 attempts/arm, 1,230 runs, 0 failures, 194.9 s wall)

Raw JSON: `benchmarks/results/empirical_wide_refine_sampling_2026-12-24/cli_dev_82x3.json`

| CLI Arm (`--pose-ranking ...`) | T1 | % | T3 | T9 | MRR | Med ms | Ovhd % | vs `default` (G/L, Δ pp, 95% CI) | vs `empirical-core-v1` (G/L, Δ pp, 95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `default` | 67 | 27.24 | 89 | 96 | 0.3180 | 2320.5 | +0.0% | baseline | 0/7, -2.85 [-5.28, -0.81] |
| **`empirical-core-v1`** (wide 20→9) | **74** | **30.08** | **91** | **97** | **0.3341** | **2385.8** | **+2.8%** | **7/0, +2.85 [+0.81, +5.28]** | baseline |
| `empirical-core-v1-refine` (32 evals) | 68 | 27.64 | 89 | 97 | 0.3203 | 2461.0 | +6.1% | 4/3, +0.41 [-1.22, +2.03] | 0/6, -2.44 [-4.88, -0.41] |
| **`empirical-rank-v2-fitted`** (wide 20→9) | **78** | **31.71** | **90** | **98** | **0.3455** | **2379.6** | **+2.5%** | **11/0, +4.47 [+1.63, +8.13]** | 6/2, +1.63 [-0.81, +4.47] |
| `empirical-rank-v2-fitted-refine` (32 evals) | 76 | 30.89 | 88 | 97 | 0.3384 | 2559.0 | +10.3% | 11/2, +3.66 [+0.81, +7.32] | 6/4, +0.81 [-1.63, +3.66] |

### 2B. Panel v2 Held-Out (ALL 39 targets × 5 seeds = 195 attempts/arm, 975 runs, 0 failures, 148.7 s wall)

Raw JSON: `benchmarks/results/empirical_wide_refine_sampling_2026-12-24/cli_heldout_39x5.json`

| CLI Arm (`--pose-ranking ...`) | T1 | % | T3 | T9 | MRR | Med ms | Ovhd % | vs `default` (G/L, Δ pp, 95% CI) | vs `empirical-core-v1` (G/L, Δ pp, 95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `default` | 67 | 34.36 | 88 | 92 | 0.3948 | 2275.9 | +0.0% | baseline | 0/2, -1.03 [-2.56, +0.00] |
| **`empirical-core-v1`** (wide 20→9) | **69** | **35.38** | **89** | **93** | **0.3999** | **2311.6** | **+1.6%** | **2/0, +1.03 [+0.00, +2.56]** | baseline |
| `empirical-core-v1-refine` (32 evals) | 68 | 34.87 | 89 | 92 | 0.3981 | 2442.1 | +7.3% | 1/0, +0.51 [+0.00, +1.54] | 0/1, -0.51 [-1.54, +0.00] |
| `empirical-rank-v2-fitted` (wide 20→9) | 67 | 34.36 | 84 | 92 | 0.3919 | 2277.7 | +0.1% | 3/3, +0.00 [-3.08, +3.08] | 2/4, -1.03 [-4.10, +2.05] |
| `empirical-rank-v2-fitted-refine` (32 evals) | 66 | 33.85 | 86 | 92 | 0.3894 | 2501.4 | +9.9% | 4/5, -0.51 [-4.10, +3.08] | 3/6, -1.54 [-5.13, +2.05] |

**Key CLI findings**:
1. Wide-pool unfitted **`empirical-core-v1`** (`20 -> 9`) delivered **zero regression losses across both cohorts**: **7/0 (`+2.85 pp`, 95% CI `[+0.81, +5.28]`, statistically significant > 0)** on Panel v2 dev and **2/0 (`+1.03 pp`, CI `[+0.00, +2.56]`)** on held-out, at only **`+1.6%` to `+2.8%`** end-to-end wall-time overhead.
2. `empirical-rank-v2-fitted` was strongest on dev (`+4.47 pp`, 11/0, where it was fitted via 5-fold CV) but flat on held-out (`3/3`, `+0.00 pp`), confirming P4's conclusion that unfitted sparse `empirical-core-v1` generalizes better across unseen cohorts.
3. Short empirical BFGS local refinement (`-refine`, 32 evals/candidate) is numerically safe (0 failures, monotonic empirical energy, preserved box/geometry feasibility), stays net-positive vs `default` for `core_v1` (`+0.41 pp` dev, `+0.51 pp` held-out), and adds `+6.1%–+7.3%` end-to-end wall overhead, **but trails unrefined wide-pool `empirical-core-v1` on Top-1 (`0/6` dev, `0/1` held-out)** because minimizing uncalibrated empirical residual terms slightly perturbs Vina-calibrated steric minima. Keep empirical refinement strictly opt-in.

---

## 3. Powered P5b Matched-Budget Sampling Ablation (`Panel v2 dev 82×5` & `held-out 39×5`)

Driver: `crates/fd-cli/examples/p5_search_bench.rs` + `benchmarks/empirical_scoring/run_p5b_sampling_ablation.py`
Matched budget: strict `32,768` total search evaluations per attempt (`16` chains, `full_local_evals = 64`, `rmsd_cutoff = 2.0 Å`, final output `9` modes across all arms).
`S05_multiconf_torsion_init` pre-samples 64 random internal torsion conformations (strictly ligand-only Vina intra + `0.25 * torsion_strain`, zero receptor/crystal access, median `1.08 ms`) and greedily selects 16 torsionally diverse (`>= 0.6 rad` angular RMSD) low-strain conformers to seed the 16 MC chains.

### 3A. Panel v2 Dev (ALL 82 targets × 5 seeds = 410 attempts/arm, 2,870 runs, 0 failures, 369.5 s wall)

Raw JSON: `benchmarks/results/empirical_wide_refine_sampling_2026-12-24/p5b_dev_82x5.json`

| Arm | T1 | % | T3 | T9 | MRR | Med Srch (ms) | Med Ref (ms) | Med Tot (ms) | Ovhd % | vs `S00` (G/L, Δ pp, 95% CI) | vs `S01w` (G/L, Δ pp, 95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `S00_vina_mc` (9-mode Vina) | 111 | 27.07 | 148 | 168 | 0.3204 | 428.6 | 0.0 | 1935.0 | +0.0% | baseline | 4/6, -0.49 [-2.44, +1.22] |
| `S01w_vina_mc_wide_emp_rank` (20→9) | 113 | 27.56 | 151 | 171 | 0.3261 | 400.1 | 8.3 | 1917.3 | -0.9% | 6/4, +0.49 [-1.22, +2.44] | baseline |
| `S01r_vina_mc_wide_emp_refine` (20→9, 32ev) | 109 | 26.59 | 149 | 168 | 0.3183 | 413.9 | 111.6 | 1958.9 | +1.2% | 3/5, -0.49 [-2.20, +0.98] | 1/5, -0.98 [-2.93, +0.24] |
| `S02w_emp_accept_wide` (T=1.5, 20→9) | 117 | 28.54 | 148 | 167 | 0.3284 | 438.9 | 8.2 | 1948.0 | +0.7% | 21/15, +1.46 [-1.22, +4.39] | 17/13, +0.98 [-1.22, +3.17] |
| `S03w_mixed_accept_wide` (50/50, T=1.35) | 117 | 28.54 | 149 | 171 | 0.3303 | 425.1 | 8.3 | 1927.5 | -0.4% | 17/11, +1.46 [-1.46, +4.63] | 11/7, +0.98 [-0.98, +2.93] |
| **`S05_multiconf_torsion_init`** (64→16, 20→9) | **121** | **29.51** | **151** | **174** | **0.3386** | **420.6** | **8.2** | **1888.3** | **-2.4%** | **49/39, +2.44 [-1.95, +6.83]** | **47/39, +1.95 [-2.20, +6.10]** |
| `S05r_multiconf_wide_emp_refine` (32ev) | 118 | 28.78 | 151 | 173 | 0.3342 | 437.5 | 113.2 | 2003.7 | +3.5% | 47/40, +1.71 [-2.44, +5.85] | 47/42, +1.22 [-3.17, +5.61] |

### 3B. Panel v2 Held-Out (ALL 39 targets × 5 seeds = 195 attempts/arm, 1,365 runs, 0 failures, 155.4 s wall)

Raw JSON: `benchmarks/results/empirical_wide_refine_sampling_2026-12-24/p5b_heldout_39x5.json`

| Arm | T1 | % | T3 | T9 | MRR | Med Srch (ms) | Med Ref (ms) | Med Tot (ms) | Ovhd % | vs `S00` (G/L, Δ pp, 95% CI) | vs `S01w` (G/L, Δ pp, 95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `S00_vina_mc` (9-mode Vina) | 59 | 30.26 | 68 | 75 | 0.3283 | 420.0 | 0.0 | 1736.8 | +0.0% | baseline | 1/0, +0.51 [+0.00, +1.54] |
| `S01w_vina_mc_wide_emp_rank` (20→9) | 58 | 29.74 | 68 | 74 | 0.3269 | 402.8 | 8.1 | 1753.5 | +1.0% | 0/1, -0.51 [-1.54, +0.00] | baseline |
| `S01r_vina_mc_wide_emp_refine` (20→9, 32ev) | 59 | 30.26 | 69 | 77 | 0.3327 | 402.3 | 106.4 | 1825.8 | +5.1% | 1/1, +0.00 [-1.54, +1.54] | 1/0, +0.51 [+0.00, +1.54] |
| `S02w_emp_accept_wide` (T=1.5, 20→9) | 62 | 31.79 | 73 | 79 | 0.3493 | 412.3 | 7.9 | 1682.0 | -3.1% | 10/7, +1.54 [-2.56, +5.64] | 10/6, +2.05 [-2.05, +6.15] |
| `S03w_mixed_accept_wide` (50/50, T=1.35) | 60 | 30.77 | 71 | 76 | 0.3371 | 421.7 | 7.8 | 1687.7 | -2.8% | 3/2, +0.51 [-1.54, +2.56] | 3/1, +1.03 [-1.03, +3.08] |
| **`S05_multiconf_torsion_init`** (64→16, 20→9) | **67** | **34.36** | **80** | **86** | **0.3798** | **408.4** | **8.0** | **1764.5** | **+1.6%** | **24/16, +4.10 [-1.54, +10.26]** | **25/16, +4.62 [-0.51, +10.26]** |
| **`S05r_multiconf_wide_emp_refine`** (32ev) | 66 | 33.85 | **82** | **88** | **0.3833** | 404.4 | 106.9 | 1814.3 | +4.5% | 23/16, +3.59 [-2.05, +9.23] | 24/16, +4.10 [-1.03, +9.74] |

**Key P5b sampling findings**:
1. **Low-strain diverse torsion conformer initialization (`S05_multiconf_torsion_init`)** was the strongest arm on **both** dev and held-out at negligible cost (`1.08 ms` conformer selection; `-2.4%` dev / `+1.6%` held-out total wall overhead):
   - Dev (410 attempts): `+2.44 pp` Top-1 (`121` vs `111`), `+6` Top-9 (`174` vs `168`), MRR `0.3386` vs `0.3204`.
   - Held-Out (195 attempts): `+4.10 pp` Top-1 (`67` vs `59`, `24/16` G/L), **`+11` Top-9 (`86` vs `75`, `+5.64 pp` oracle recovery!)**, MRR `0.3798` vs `0.3283`.
   - `S05r` achieved the highest held-out Top-3 (`82`), Top-9 (`88`), and MRR (`0.3833`) of any arm.
2. **Empirical MC acceptance (`S02w` and `S03w`)** replicated positively across both cohorts (`S02w`: `+1.46 pp` dev, `+1.54 pp` held-out, MRR `0.3284` / `0.3493`; `S03w`: `+1.46 pp` dev, `+0.51 pp` held-out) at near-zero overhead (`-3.1%` to `+0.7%`).
3. **Wide-pool `S01w`** recovered the P5 9-mode regression on dev (`+0.49 pp`, `+3` Top-9, MRR `0.3261` vs `0.3204`) at `8.3 ms` post-search cost, while held-out independent MC had nearly identical Top-1 (`58` vs `59`, `0/1`) — showing that when search produces a rich cooperative archive (Section 2 above, `steric-cooperative-v1`), wide-pool `empirical-core-v1` delivers larger zero-loss gains (`+2.85 pp` dev, `+1.03 pp` held-out).

---

## 4. PB2 (`speed36`) External 3D Multi-Conformer Initialization & Empirical Refinement

Driver: `benchmarks/empirical_scoring/run_pb2_multiconf_ablation.py` (run with `data/local/chem-venv/bin/python`, `rdkit 2026.9.3`, `meeko 0.8.0`).
Cohort: 40 stratified flexible-ring PB2 targets (`>= 5`-membered non-aromatic ring out of 78 flexible-ring targets in the 139 prepared `speed36` cohort) × 3 seeds (`42..44`) = **120 attempts/arm** (600 arm evaluations = 1,560 `ferrumdock dock` invocations, **0 failures**, 209.0 s wall).
Conformer generation: 4/4 valid `fdmol-v1` conformers generated for all 40/40 targets strictly from `*_ligand_start_conf.sdf` (ETKDGv3 + MMFF94s/UFF + aligned heavy-atom RMSD `>= 0.5 Å`, zero crystal leakage). Total search budget strictly matched at `32,768` evaluations (`1 × 32,768` vs `4 × 8,192`).
Raw JSON: `benchmarks/results/empirical_wide_refine_sampling_2026-12-24/pb2_multiconf_40x3.json`.

### 4A. Symmetry-Aware Heavy-Atom RMSD `<= 2.0 Å` (RDKit Graph Automorphisms)

| Arm | T1 | % | T3 | T9 | MRR | Med ms | Ovhd % | vs `M0` (G/L, Δ pp, 95% CI) | vs `M1` (G/L, Δ pp, 95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `M0_single_default` (`1×32,768`, `default`) | 37 | 30.83 | 48 | 52 | 0.3586 | 2486.1 | +0.0% | baseline | 0/1, -0.83 [-2.50, +0.00] |
| `M1_single_wide_core` (`1×32,768`, `core-v1`) | **38** | **31.67** | 48 | 52 | 0.3656 | 2518.2 | +1.3% | **1/0, +0.83 [+0.00, +2.50]** | baseline |
| **`M2_single_wide_refine`** (`1×32,768`, `core-v1-refine`) | **38** | **31.67** | **49** | **53** | **0.3673** | **2616.2** | **+5.2%** | **1/0, +0.83 [+0.00, +2.50]** | **0/0, +0.00 [+0.00, +0.00]** |
| `M3_multiconf4_wide_core` (`4×8,192`, pooled) | 36 | 30.00 | 42 | 46 | 0.3291 | 8963.9 | +260.6% | 17/18, -0.83 [-11.67, +10.83] | 17/19, -1.67 [-12.50, +10.00] |
| `M4_multiconf4_wide_refine` (`4×8,192`, refined+pooled) | **38** | **31.67** | 42 | 46 | 0.3374 | 9483.4 | +281.4% | 19/18, +0.83 [-10.83, +12.50] | 19/19, +0.00 [-11.67, +11.67] |

### 4B. Direct Receptor-Frame Heavy-Atom RMSD `<= 2.0 Å`

| Arm | T1 | % | T3 | T9 | MRR | vs `M0` (G/L, Δ pp, 95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `M0_single_default` | 37 | 30.83 | 48 | 52 | 0.3586 | baseline |
| `M1_single_wide_core` | **38** | **31.67** | 48 | 52 | 0.3656 | 1/0, +0.83 [+0.00, +2.50] |
| **`M2_single_wide_refine`** | **38** | **31.67** | **49** | **53** | **0.3673** | **1/0, +0.83 [+0.00, +2.50]** |
| `M3_multiconf4_wide_core` | 36 | 30.00 | 41 | 45 | 0.3249 | 17/18, -0.83 [-11.67, +10.83] |
| `M4_multiconf4_wide_refine` | **38** | **31.67** | 42 | 46 | 0.3374 | 19/18, +0.83 [-10.83, +12.50] |

**Key PB2 multi-conformer findings**:
1. Single-conformer `M1_single_wide_core` and `M2_single_wide_refine` both achieved zero-loss improvements (`1/0`, `+0.83 pp`), with `M2_single_wide_refine` reaching the highest Top-3 (`49`), Top-9 (`53`), and MRR (`0.3673`) at `+5.2%` wall overhead.
2. Naively dividing a fixed `32,768` evaluation budget into 4 separate `8,192`-eval `ferrumdock dock` invocations (`M3`/`M4`) caused two distinct penalties: (i) per-conformer search starvation (`T9: 52 -> 46`) and (ii) 4× repeated receptor grid construction (`+260.6%` / `+281.4%` wall time). Within the 4-conformer cohort, empirical BFGS refinement (`M4` vs `M3`) recovered `+2` Top-1 hits (`36 -> 38`) and `M4` gained `19` ring-pucker-limited hits while losing `18` budget-starved hits.
3. **Architecture implication**: External 3D multi-conformer search requires shared receptor-grid execution (`--ligand-ensemble` with `--ensemble-policy adaptive`) or larger total budgets rather than naive fixed-budget splitting, whereas in-engine low-strain torsion conformer seeding (`S05`, `1.1 ms` overhead) avoids both grid rebuilds and budget dilution.

---

## 5. Summary & Promotion Recommendations

- **Keep defaults unchanged**: Default `vina`, `vinardo`, `ad4`, and `opt00` behavior remain byte-identical when opt-in flags are omitted.
- **Ready opt-in CLI capabilities**:
  - `ferrumdock dock --pose-ranking empirical-core-v1 [--pose-ranking-pool N]`: wide-pool (`max(num_modes, 20)`) zero-loss empirical reranking (`+2.85 pp` dev CI `[+0.81, +5.28]`, `+1.03 pp` held-out `2/0`, `+0.83 pp` PB2 `1/0`, `+1.3%–+2.8%` wall overhead).
  - `ferrumdock dock --pose-ranking empirical-core-v1-refine|empirical-rank-v2-fitted-refine [--empirical-refine-top-k K] [--empirical-refine-evals N]`: opt-in post-search empirical BFGS refinement with exact FD-verified gradients and full safety guards; keep opt-in (improves PB2 T3/T9/MRR and held-out `S05r` T9/MRR, but trails pure wide-pool `empirical-core-v1` on dev/held-out Top-1).
- **Next highest-leverage R&D increment**: Wire opt-in low-strain diverse torsion conformer initialization (`S05`, `+2.44 pp` dev / `+4.10 pp` held-out at `1.1 ms`) and/or `S02`/`S03` empirical MC acceptance into a full-scale GPU-resident + multi-seed qualification study (pending CUDA device availability).
