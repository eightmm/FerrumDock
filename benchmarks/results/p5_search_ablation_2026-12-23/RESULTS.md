# P5 Adaptive Search Ablation (CPU Verified) — 2026-12-23

Status: **BENCHMARKED (experimental; zero production default changes)**

## 1. Protocol

- Driver: `crates/fd-cli/examples/p5_search_bench.rs` + `benchmarks/empirical_scoring/run_p5_search_ablation.py`
- Controller: `crates/fd-optim/src/adaptive_search.rs` (reuses `ReceptorGrid`, `PreparedGridEvaluator`, `PreparedDirectEvaluator`, `PreparedEmpiricalEvaluator` with `empirical-core-v1`)
- Cohort: 24 `Panel v2 dev` targets (`10gs`, `1bzc`, `1c86`, `1epr`, `1g48`, `1h1s`, `1if7`, `1k1n`, `1mts`, `1odw`, `1swe`, `1tlp`, `1u72`, `1x7j`, `1xow`, `1yp6`, `2p16`, `3cho`, `3eqr`, `3nhl`, `4b7p`, `4hwo`, `4qjc`, `5av3`)
- Seeds: `[42, 43, 44]` (72 attempts per arm, **432 total runs**, 60.7 s wall, 12 workers)
- Matched hard evaluation cap: `32,768` total evaluations per attempt (`16` chains, `full_local_evals = 64`, `num_modes = 9`, `rmsd_cutoff = 2.0 Å`)
- Primary metric: direct receptor-frame heavy-atom RMSD `<= 2.0 Å`
- Statistics: target-cluster bootstrap (10,000 draws, 95% CI)
- Raw JSON: `benchmarks/results/p5_search_ablation_2026-12-23/summary.json`

## 2. Results (Matched 32,768 Evaluations)

| Arm | T1 | % | T3 | T9 | MRR | Med ms | Med Evals | Clash % | Promo % | Med Emp Ev | vs `S00` (G/L, Δ pp, 95% CI) | Decision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `S00_vina_mc` | 21 | 29.17 | 25 | 29 | 0.3284 | 400.0 | 32,768 | 0.0 | 100.0 | 0 | baseline | KEEP (default) |
| `S01_vina_mc_emp_rank` | 19 | 26.39 | 25 | 29 | 0.3148 | 318.9 | 32,768 | 0.0 | 100.0 | 0 | 1/3, -2.78 [-9.72, +2.78] | INCONCLUSIVE (9-mode pool) |
| `S02_emp_accept` (`core_v1`, T=1.5) | **22** | **30.56** | **26** | **30** | **0.3458** | 349.0 | 32,768 | 0.0 | 100.0 | 818 | 5/4, +1.39 [-6.94, +11.11] | EXPERIMENTAL |
| `S03_mixed_accept` (50/50, T=1.35) | **22** | **30.56** | 25 | **30** | 0.3376 | 330.3 | 32,768 | 0.0 | 100.0 | 693 | 4/3, +1.39 [-6.94, +9.72] | EXPERIMENTAL |
| `S04_clash_fast_full_emp` | 1 | 1.39 | 1 | 1 | 0.0139 | 517.4 | 32,768 | **99.85** | 71.2 | 0 | 0/20, -27.78 [-43.06, -13.89] | **REJECTED** |
| `S04b_fast_full_only` | 13 | 18.06 | 17 | 21 | 0.2196 | 319.0 | 32,768 | 0.0 | **52.14** | 0 | 4/12, -11.11 [-25.00, +1.39] | **REJECTED** |

Note: `Med Emp Ev = 0` for `S01` and `S04` reflects in-loop empirical evaluation counts; post-search direct `empirical-core-v1` reranking of retained clustered candidates is executed once after search completes.

## 3. Failure Analysis & Scientific Conclusions

1. **`S04_clash_fast_full_emp` (REJECTED)**: A raw pre-minimization clash cutoff (`+50.0 kcal/mol`) rejected **99.85%** of random/mutated starts (`214,473 / 217,908` audited rejects would have improved over current best after local BFGS relaxation!). Random torsion/rigid mutations routinely overlap receptor atoms prior to BFGS relaxation; raw energy gating is scientifically invalid here.
2. **`S04b_fast_full_only` (REJECTED)**: Removing the clash filter isolated fast(16) → selective full(64) minimization (`promotion_margin = 4.0 kcal/mol`, `0.0%` clash rejection, `52.14%` promoted). At matched `32,768` evaluations it still dropped sharply vs `S00` (`13/72` vs `21/72`, T9 `21` vs `29`, `-11.11 pp`, 4/12 G/L, CI `[-25.00, +1.39]`). Discarding `47.9%` of partially relaxed basins after only 16 BFGS evaluations terminates near-native trajectories prematurely.
3. **`S02_emp_accept` & `S03_mixed_accept` (PROMISING, EXPERIMENTAL)**: Both improved Top-1 (`22/72` vs `21/72`, `+1.39 pp`), Top-9 oracle (`30/72` vs `29/72`), and MRR (`0.3458` / `0.3376` vs `0.3284`) with ~700–820 empirical evaluations per attempt and comparable wall time (330–349 ms vs 400 ms). However, 95% CIs span 0 on 24×3=72 trials; a full 82×10 dev + 39×10 held-out + GPU-resident trial is required before promotion.
4. **Why `S01` trailed on 9 modes**: Reranking a small `9`-mode clustered output pool loses diversity compared to the `Top-20` pool evaluated in P3/P4 (`empirical-core-v1` achieved `290/820` on `sc05`, `137/390` on held-out, `398/695` on PB2).
5. **Production status**: Default `opt00` BFGS+Armijo and Vina MC acceptance remain unchanged.
