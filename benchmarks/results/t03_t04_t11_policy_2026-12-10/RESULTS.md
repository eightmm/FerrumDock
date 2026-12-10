# FerrumDock Search Policy, Optimizer, and High-Torsion CUDA Study (T03 / T04 / T11 / T15)

- **Date:** `2026-12-10`
- **Base revision:** `3113e0b` (`origin/main` + `#167`)
- **Hardware:** NVIDIA RTX PRO 6000 Blackwell Workstation Edition (CUDA, bundled Rust PTX) + 20-thread CPU
- **Runner:** [run_policy_sweep.py](run_policy_sweep.py) (pinned `panel_v1` 35 targets and `panel_v2` 121-target `13+` stratum)

---

## 1. Single-GPU Qualification Gate

Executed single-GPU qualification on RTX PRO 6000 Blackwell before sweeping (`--test-threads=1`, `--locked --offline`):

- `cargo test -p fd-cuda -- --include-ignored`: `122` unit + integration tests passed (`0` failed)
- `cargo test -p fd-cli --test dock_real_pdb -- --ignored`: `11/11` passed (`0` failed)
- `cargo test -p fd-cli --test screen_cli -- --ignored --skip live_two_device_screen_preserves_task_identity`: `9/9` passed (`0` failed; 2-GPU test skipped on single-GPU host)
- `cargo test -p fd-cuda --example fd009_optimizer_bench`: `3/3` passed (`0` failed)

---

## 2. T03 — Steric Replica-Exchange Basin-Hopping (`RE-BH R2`) CPU Study

Full 360-run audited comparison using `benchmarks/search_policy_comparison.py` (`24 dev` targets × `5` seeds × `3` arms, `393,216` joint-evaluation cap, `15%` hard-reference reserve, `local_evals=128`; full output in [t03_rebh_r2.md](t03_rebh_r2.md)):

| Arm | Runs | Top-1 Direct / Top-K <=2 A | Top-1 Graph / Top-K <=2 A | Search Med (ms) | Mean Actual Calls / Cap | Errors |
| --- | ---: | --- | --- | ---: | ---: | ---: |
| `MC` | 120 | 59/120 (49.2%) / 76/120 (63.3%) | 59/120 (49.2%) / 77/120 (64.2%) | 5357.127 | 385672.3 / 393216 | 0 / 0 |
| `Steric RE-BH no swap` | 120 | **64/120 (53.3%) / 84/120 (70.0%)** | **67/120 (55.8%) / 89/120 (74.2%)** | 5798.801 | 391100.5 / 393216 | 0 / 0 |
| `Steric RE-BH swap` | 120 | 63/120 (52.5%) / 78/120 (65.0%) | 63/120 (52.5%) / 82/120 (68.3%) | 6027.104 | 391189.5 / 393216 | 0 / 0 |

**Takeaway (T03):**
- Under an equal `393,216` joint-evaluation cap, steric soft-core smoothing (`Steric RE-BH no swap`) improves Top-1 Graph by **`+6.6 pp`** (`55.8%` vs `49.2%`) and Top-K Graph by **`+10.0 pp`** (`74.2%` vs `64.2%`) over standard hard MC at `+8.2%` median search time (`5.80 s` vs `5.36 s`), with zero local/backend errors.
- Enabling replica swap (`Steric RE-BH swap`: `12,193 / 15,891` accepted exchanges) outperformed MC (`+4.1 pp` Top-K Graph) but scored below `no swap`, indicating swap frequency/temperature tuning needs follow-up before enabling swaps by default.

---

## 3. T04 & T11 — Resident CSA vs Resident MC & `opt00` vs `opt01` (`panel_v1` Suite 1)

875 planned GPU runs (`35` `panel_v1` targets = `24 dev` + `11 held_out`, `5` seeds `[42..46]`, `0` timeouts/errors; full output in [suite1_panel_v1.md](suite1_panel_v1.md)):

| Arm | Runs | Top-1 Direct [95% CI] | Top-1 Sym [95% CI] | Top-9 Sym | Wall Med / P90 (s) | Kernel Med (s) | Comp/h |
| --- | ---: | --- | --- | --- | ---: | ---: | ---: |
| `rmc_c128_s30_opt00` | 175/175 | 99/175 (56.6%) [41.1–71.4%] | 99/175 (56.6%) [41.1–71.4%] | 118/175 (67.4%) | **0.981 / 1.364** | **0.543** | **3476** |
| `rmc_c128_s30_opt01` | 175/175 | 96/175 (54.9%) [40.6–69.1%] | 96/175 (54.9%) [40.6–69.1%] | 107/175 (61.1%) | 1.010 / 1.560 | 0.557 | 3207 |
| `rmc_c128_s60_opt00` | 175/175 | **103/175 (58.9%)** [43.4–74.3%] | **104/175 (59.4%)** [44.0–74.9%] | **127/175 (72.6%)** | 1.494 / 2.162 | 1.048 | 2284 |
| `rmc_c256_s30_opt00` | 175/175 | 102/175 (58.3%) [42.9–73.7%] | 103/175 (58.9%) [43.4–74.3%] | 120/175 (68.6%) | 1.049 / 1.579 | 0.545 | 3144 |
| `rcsa_halton_opt00` | 175/175 | 89/175 (50.9%) [37.1–65.1%] | 90/175 (51.4%) [37.7–65.7%] | 113/175 (64.6%) | 2.843 / 5.156 | 2.353 | 1166 |

Held-out split (`11` targets, `55` runs/arm):
- `rmc_c128_s60_opt00`: **`74.5%` Top-1 Sym (`41/55`), `80.0%` Top-9 (`44/55`)**, `1.529 s`
- `rmc_c256_s30_opt00`: **`72.7%` Top-1 Sym (`40/55`), `78.2%` Top-9 (`43/55`)**, `1.028 s`
- `rmc_c128_s30_opt00`: **`70.9%` Top-1 Sym (`39/55`), `80.0%` Top-9 (`44/55`)**, `1.007 s`
- `rcsa_halton_opt00`: `67.3%` Top-1 Sym (`37/55`), `76.4%` Top-9 (`42/55`), `2.843 s`

**Takeaways (T04 & T11):**
- **T04 (Resident MC vs Resident CSA):** `rmc_c128_s30_opt00` beats `rcsa_halton_opt00` on both accuracy (`+5.2 pp` Top-1 Sym, `+2.8 pp` Top-9 Sym) and speed (`2.90x` faster wall time, `4.33x` faster kernel time: `0.543 s` vs `2.353 s`). Even doubled depth (`rmc_c128_s60_opt00`) remains `1.90x` faster (`1.494 s` vs `2.843 s`) with `+8.0 pp` higher Top-1 Sym.
- **T11 (`opt00` BFGS vs `opt01` L-BFGS):** `opt00` outperforms `opt01` across both Suite 1 (`56.6%` vs `54.9%` Top-1 Sym; `67.4%` vs `61.1%` Top-9; `0.981 s` vs `1.010 s`) and Suite 2 (`28.3%` vs `24.2%` Top-1 Sym; `52.5%` vs `45.8%` Top-9; `1.748 s` vs `1.818 s`). Retain `opt00` as default.

---

## 4. `13+` High-Torsion CUDA Scaling (`panel_v2` Suite 2) & T15 Policy Recommendation

600 planned GPU runs (`24` `13+`-torsion targets in `panel_v2` × `5` seeds `[42..46]`, `0` timeouts/errors; full output in [suite2_13plus.md](suite2_13plus.md)):

| Arm | Runs | Top-1 Direct [95% CI] | Top-1 Sym [95% CI] | Top-9 Sym | Wall Med / P90 (s) | Kernel Med (s) | Comp/h |
| --- | ---: | --- | --- | --- | ---: | ---: | ---: |
| `rmc_c128_s30_opt00` | 120/120 | 27/120 (22.5%) [11.7–35.0%] | 29/120 (24.2%) [12.5–37.5%] | 49/120 (40.8%) | 1.135 / 1.516 | **0.671** | 2827 |
| `rmc_c128_s60_opt00` | 120/120 | 33/120 (27.5%) [13.3–43.3%] | 34/120 (28.3%) [13.3–44.2%] | 63/120 (52.5%) | 1.748 / 2.360 | 1.293 | 1824 |
| `rmc_c256_s30_opt00` | 120/120 | 32/120 (26.7%) [13.3–40.8%] | 35/120 (29.2%) [15.8–44.2%] | 59/120 (49.2%) | **1.126 / 1.522** | 0.680 | **2862** |
| **`rmc_c256_s60_opt00`** | **120/120** | **38/120 (31.7%) [15.8–48.3%]** | **40/120 (33.3%) [17.5–50.0%]** | **74/120 (61.7%)** | **1.742 / 2.359** | **1.304** | **1838** |
| `rmc_c128_s60_opt01` | 120/120 | 26/120 (21.7%) [10.8–34.2%] | 29/120 (24.2%) [12.5–36.7%] | 55/120 (45.8%) | 1.818 / 2.443 | 1.357 | 1770 |

**Recommendation for T15 (`--backend cuda --resident-mc` auto-budget policy):**
- Adopt **`256` chains** uniformly across all ligands (`DEFAULT_RESIDENT_MC_EXHAUSTIVENESS = 256`), keeping **`opt00` (BFGS+Armijo)** and **`local_evals = 128`**:
  - For **`<= 12` active torsions**: **`256` chains × `30` MC steps** (`rmc_c256_s30_opt00`) improves `panel_v1` accuracy (`58.9%` Top-1 Sym / `68.6%` Top-9 Sym vs `56.6%` / `67.4%` at `c128_s30`) at virtually identical kernel time (`0.545 s` vs `0.543 s`, `1.049 s` wall median).
  - For **`13+` active torsions**: **`256` chains × `60` MC steps** (`rmc_c256_s60_opt00`) dominates Suite 2 (`33.3%` Top-1 Sym, `50.0%` `held_out` Top-1 Sym, **`61.7%` Top-9 Sym** — `+20.9 pp` over `c128_s30` and **`+9.2 pp` Top-9 / `+5.0 pp` Top-1 over `c128_s60`**) in **`1.742 s`** median wall time (zero wall-time penalty vs `c128_s60` `1.748 s`).
