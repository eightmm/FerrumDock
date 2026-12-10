# FerrumDock Search Policy, Optimizer, and High-Torsion CUDA Study (T03 / T04 / T11 / T15)

- **Date:** `2026-12-10`
- **Base revision:** `3113e0b` (`origin/main` + `#167`)
- **Hardware:** NVIDIA RTX PRO 6000 Blackwell Workstation Edition (CUDA, bundled Rust PTX) + 20-thread CPU
- **Runner:** [run_policy_sweep.py](run_policy_sweep.py) (pinned `panel_v1` 35 targets and the 24-target `13+` stratum of the 121-target `panel_v2`)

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

## 3. T04 and T11 on the 24 Suite 1 development targets

Each arm completed 120/120 runs (five seeds per target, 42–46). Both development tables extract the archived `summary.by_split[arm].dev` aggregates. The per-run rows were unavailable. Success cells show hits/planned at RMSD ≤2 Å, the hit percentage and its archived 95% target-bootstrap interval in percent (10,000 draws). These intervals describe individual arms. Paired differences and their uncertainty require target-level results. [Suite 1 summary](suite1_panel_v1_summary.json)

| Arm | Top-1 direct | Top-9 direct | Top-1 symmetry | Top-9 symmetry | Wall median / P90 (s) | Kernel median (s) |
| --- | --- | --- | --- | --- | ---: | ---: |
| `rmc_c128_s30_opt00` | 60/120 (50.00%) [31.67–68.33] | 72/120 (60.00%) [41.67–77.50] | 60/120 (50.00%) [31.67–68.33] | 74/120 (61.67%) [43.33–78.33] | 0.9631 / 1.4002 | 0.5363 |
| `rmc_c128_s30_opt01` | 58/120 (48.33%) [31.67–65.83] | 64/120 (53.33%) [35.83–70.00] | 58/120 (48.33%) [31.67–65.83] | 68/120 (56.67%) [39.17–73.33] | 1.0087 / 1.5824 | 0.5567 |
| `rmc_c128_s60_opt00` | 63/120 (52.50%) [33.33–71.67] | 81/120 (67.50%) [49.17–84.17] | 63/120 (52.50%) [33.33–71.67] | 83/120 (69.17%) [51.67–85.00] | 1.4850 / 2.2745 | 1.0310 |
| `rmc_c256_s30_opt00` | 63/120 (52.50%) [33.33–71.67] | 74/120 (61.67%) [43.33–79.17] | 63/120 (52.50%) [33.33–71.67] | 77/120 (64.17%) [45.83–80.83] | 1.0503 / 1.7248 | 0.5426 |
| `rcsa_halton_opt00` | 53/120 (44.17%) [27.50–61.67] | 67/120 (55.83%) [39.17–71.67] | 53/120 (44.17%) [27.50–61.67] | 71/120 (59.17%) [42.50–75.00] | 2.8438 / 5.4113 | 2.3504 |

**T04 compared different search budgets and initial samplers.** Resident MC used random starts, 128 chains and 30 steps. Its 3,840 scheduled proposals allowed up to 491,520 local evaluations at 128 per proposal, excluding initialization. Resident CSA used Halton starts, exhaustiveness 64 and 16 requested MC steps. The coordinator maps those settings to a bank of 128 and eight rounds of 32 parents × four children. Including the initial bank gives at most 1,152 local solves and 147,456 local evaluations at the same cap. Actual work can be lower. The archive lacks evaluation receipts for matching effort, and the timing and hit counts cannot establish an accuracy advantage at equal effort. [Runner arms](run_policy_sweep.py) · [Budget mapping](../../../crates/fd-cli/src/dock.rs) · [Resident CSA coordinator](../../../crates/fd-cuda/src/population/resident_csa.rs)

## 4. T11 and T15 on the 16 Suite 2 high-torsion development targets

Each arm completed 80/80 runs (16 targets with 13+ active torsions, seeds 42–46). [Suite 2 summary](suite2_13plus_summary.json)

| Arm | Top-1 direct | Top-9 direct | Top-1 symmetry | Top-9 symmetry | Wall median / P90 (s) | Kernel median (s) |
| --- | --- | --- | --- | --- | ---: | ---: |
| `rmc_c128_s30_opt00` | 15/80 (18.75%) [7.50–32.50] | 28/80 (35.00%) [18.75–52.50] | 15/80 (18.75%) [7.50–32.50] | 31/80 (38.75%) [21.25–57.50] | 1.1183 / 1.6077 | 0.6371 |
| `rmc_c128_s60_opt00` | 15/80 (18.75%) [3.75–37.50] | 35/80 (43.75%) [25.00–62.50] | 16/80 (20.00%) [5.00–40.00] | 40/80 (50.00%) [31.25–70.00] | 1.7250 / 2.5724 | 1.2213 |
| `rmc_c256_s30_opt00` | 16/80 (20.00%) [6.25–36.25] | 30/80 (37.50%) [20.00–56.25] | 17/80 (21.25%) [7.50–37.50] | 36/80 (45.00%) [27.50–63.75] | 1.0994 / 1.5629 | 0.6454 |
| `rmc_c256_s60_opt00` | 18/80 (22.50%) [6.25–42.50] | 41/80 (51.25%) [33.75–70.00] | 20/80 (25.00%) [7.50–45.00] | 48/80 (60.00%) [42.50–77.50] | 1.7163 / 2.5886 | 1.2326 |
| `rmc_c128_s60_opt01` | 14/80 (17.50%) [6.25–31.25] | 25/80 (31.25%) [15.00–50.00] | 16/80 (20.00%) [8.75–32.50] | 37/80 (46.25%) [28.75–65.00] | 1.7767 / 2.6677 | 1.2716 |

**T11 optimizer comparison.** At 128 chains and 30 steps in Suite 1, opt00 and opt01 recorded 60 and 58 Top-1 symmetry hits out of 120. At 128 chains and 60 steps in Suite 2, both recorded 16/80, with 40 and 37 Top-9 symmetry hits respectively. These descriptive development results do not justify an optimizer change.

**T15 remains a hypothesis.** At 256 chains and 60 steps, the high-torsion development arm recorded 20/80 Top-1 symmetry hits and 48/80 Top-9, compared with 16/80 and 40/80 at 128 chains and 60 steps. For ≤12 torsions, the Suite 1 development roster contains 17 targets (85 planned runs per arm). The archive gives separate split and torsion-stratum summaries. Their intersection’s hit counts, timings and arm differences cannot be recovered from those marginals. The proposed 256-chain policy with 30 steps for ≤12 torsions and 60 steps for 13+ therefore lacks development evidence for the full rule. [Suite 1 roster](../../panel_v1/manifest.json) · [Suite 2 roster](../search_policy_rebh_2026-12-07/panel_v2_manifest_summary.md)

**Held-out exposure.** The original selection used pooled results from Suite 1 (24 development and 11 held-out targets) and Suite 2 (16 development and eight held-out targets), including the Suite 2 held-out 20/40 Top-1 symmetry result at 256 chains and 60 steps. Three held-out targets appeared in both suites (`1elc`, `1odx`, `1ppm`). The pooled and held-out results are descriptive observations contaminated for tuning. Extracting development summaries retrospectively cannot restore independent confirmation. A policy decision requires a development-only evaluation of both strata, freezing the policy and decision criteria, then evaluating once on an untouched confirmatory cohort. The revised runner defaults to `--split dev`. Both `--split held_out` and `--split all` require `--confirm-held-out`. [Panel split contract](../../../docs/benchmark-panel.md) · [Suite 1 archive](suite1_panel_v1.md) · [Suite 2 archive](suite2_13plus.md)
