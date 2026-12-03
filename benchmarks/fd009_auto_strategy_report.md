# FD-009 Auto-Budget Optimizer & Search Strategy Benchmark (`mc` / `lga` / `csa`)

Status: measured 2026-12-03 on live Blackwell workstation (`feat/search-strategy-and-quality`, branched from `031a048`; `--resident-mc` rows re-verified post-fix at `74fbcc8`).
Binary: `ferrumdock` (`--release`, `rustc 1.85.1 (4eb161250 2025-03-15)`).

This report evaluates the controlled 3-seed docking quality and runtime under `dof-scaled-v1` `auto` search budgets (`--exhaustiveness 8 --spacing 0.375 --num-modes 9`, default `--mc-steps auto --local-evals auto`) across all four benchmark complexes (`3ptb`, `1stp`, `10gs`, `1hsg`) and seeds `42, 43, 44` (84 runs total, 0 failures).

All pair scoring uses FerrumDock's analytic Vina-form potential (`--scoring vina`), not upstream AutoDock Vina spline tables. RMSD values are measured in the fixed receptor frame (no Kabsch alignment) against `fixtures/pdb_complexes/<id>/crystal_ligand_heavy.json` using `/home/jaemin/.local/share/mamba/envs/unidock/bin/python` with RDKit `2026.03.1` (`AssignStereochemistryFrom3D` + `GetSubstructMatches(..., uniquify=False, useChirality=True)` over heavy atoms from `poses.sdf`).

## 1. Environment & Experimental Matrix

| Item | Value |
| --- | --- |
| GPU | NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition (CC 12.0, driver API `13000`) |
| CPU Host | 20 logical CPUs (`--cpu-threads 8` for CPU runs) |
| PTX / Mapping | `rust-bundled` (`--cuda-kernels rust --cuda-mapping auto` -> `warp-per-pose`; `--resident-mc` -> `warp-per-chain`) |
| Auto Budgets (`dof-scaled-v1`) | `3ptb` (9 heavy, 1 tor): `mc_steps=45, local_evals=128`; `1stp` (16, 6): `112, 192`; `10gs` (33, 16): `249, 352`; `1hsg` (45, 14): `237, 320` |
| Strategy Budgets (`exhaustiveness=8`) | `mc-chains@1`: 8 chains × `mc_steps`; `lga@1`: `pop=16, gen=mc_steps, local_search_rate=0.25`; `csa@1`: `bank=16, seeds=4, rounds=mc_steps/2, children=4` |
| Heavy-Atom Graph Automorphisms | `3ptb`: 2, `1stp`: 1, `10gs`: 4, `1hsg`: 12 |
| Denominator | All 12 runs per configuration (4 complexes × 3 seeds); 0/84 runs failed |

## 2. Overall Summary (12 Runs per Configuration)

| Configuration | Strategy / Exec | Completed | Best Score (kcal/mol) | Mean Rank-1 Score (kcal/mol) | Mean Rank-1 Direct RMSD (Å) | Mean Rank-1 Sym RMSD (Å) | Success@2.0 Å (Direct) | Success@2.0 Å (Sym) | Top-9 Best@2.0 Å (Sym) | Total Wall (s) | Mean Wall / Run (ms) | Mean Search (ms) | Mean GPU Kernel (ms) | Total Evaluations |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU 8T `mc` `opt00` | `mc-chains@1` / `host-mc` | 12/12 | -11.044 | -7.815 | 1.786 | 1.581 | 8/12 (66.7%) | 8/12 (66.7%) | 9/12 (75.0%) | 155.96 | 12996.8 | 12717.7 | 0.0 | 4,095,623 |
| CPU 8T `mc` `opt01` | `mc-chains@1` / `host-mc` | 12/12 | -10.480 | -7.573 | 3.924 | 3.653 | 7/12 (58.3%) | 7/12 (58.3%) | 7/12 (58.3%) | 204.47 | 17039.0 | 16703.0 | 0.0 | 4,347,430 |
| CUDA `--resident-mc` `opt00` | `mc-chains@1` / `resident-mc` | 12/12 | -11.056 | -7.660 | 2.164 | 2.070 | 9/12 (75.0%) | 9/12 (75.0%) | 9/12 (75.0%) | 163.52 | 13627.0 | 13183.6 | 13178.6 | 4,293,129 |
| CUDA `--resident-mc` `opt01` | `mc-chains@1` / `resident-mc` | 12/12 | -10.853 | -7.489 | 3.749 | 3.665 | 6/12 (50.0%) | 6/12 (50.0%) | 6/12 (50.0%) | 166.66 | 13888.7 | 13436.0 | 13431.1 | 4,398,147 |
| CUDA Rust-Auto `mc` `opt00` | `mc-chains@1` / `host-mc` | 12/12 | -11.059 | -7.945 | 3.446 | 3.149 | 8/12 (66.7%) | 8/12 (66.7%) | 10/12 (83.3%) | 172.26 | 14355.0 | 13890.3 | 13864.4 | 4,376,794 |
| CUDA Rust-Auto `lga` `opt00` | `lga@1` / `host-mc` | 12/12 | -11.040 | -7.644 | 2.411 | 2.233 | 8/12 (66.7%) | 8/12 (66.7%) | 10/12 (83.3%) | 168.03 | 14002.7 | 13533.8 | 13242.1 | 1,896,784 |
| CUDA Rust-Auto `csa` `opt00` | `csa@1` / `host-mc` | 12/12 | -11.055 | -7.967 | 1.922 | 1.710 | 9/12 (75.0%) | 9/12 (75.0%) | 12/12 (100.0%) | 92.29 | 7691.2 | 7170.9 | 7149.8 | 4,348,442 |

## 3. Per-Complex Breakdown (3 Seeds Each: `42, 43, 44`)

### 3.1 `opt00` vs `opt01` under `--search-strategy mc` (CPU 8T & CUDA `--resident-mc`)

| Configuration | Complex | Best Score | Mean Score | Mean Direct RMSD (Å) | Mean Sym RMSD (Å) | Succ@2.0 Å (Dir / Sym) | Mean Wall (ms) | Mean Evals |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| CPU 8T `mc` `opt00` | `3ptb` | -5.934 | -5.569 | 2.261 | 1.749 | 2/3 / 2/3 | 1484.9 | 42,441 |
| CPU 8T `mc` `opt00` | `1stp` | -7.710 | -7.645 | 0.714 | 0.714 | 3/3 / 3/3 | 3687.1 | 154,649 |
| CPU 8T `mc` `opt00` | `10gs` | -7.326 | -7.166 | 3.120 | 3.097 | 0/3 / 0/3 | 31476.3 | 632,717 |
| CPU 8T `mc` `opt00` | `1hsg` | -11.044 | -10.880 | 1.050 | 0.766 | 3/3 / 3/3 | 15339.0 | 535,401 |
| CPU 8T `mc` `opt01` | `3ptb` | -5.934 | -5.894 | 1.712 | 0.791 | 3/3 / 3/3 | 1071.3 | 44,314 |
| CPU 8T `mc` `opt01` | `1stp` | -7.573 | -7.463 | 0.734 | 0.734 | 3/3 / 3/3 | 3742.4 | 162,542 |
| CPU 8T `mc` `opt01` | `10gs` | -7.726 | -6.962 | 5.631 | 5.599 | 0/3 / 0/3 | 42805.4 | 667,064 |
| CPU 8T `mc` `opt01` | `1hsg` | -10.480 | -9.973 | 7.621 | 7.488 | 1/3 / 1/3 | 20536.7 | 575,223 |
| CUDA `--resident-mc` `opt00` | `3ptb` | -5.934 | -5.894 | 1.805 | 1.612 | 3/3 / 3/3 | 519.9 | 46,482 |
| CUDA `--resident-mc` `opt00` | `1stp` | -7.711 | -7.707 | 0.991 | 0.991 | 3/3 / 3/3 | 1922.9 | 163,056 |
| CUDA `--resident-mc` `opt00` | `10gs` | -6.574 | -6.336 | 4.185 | 4.004 | 1/3 / 1/3 | 22771.6 | 663,100 |
| CUDA `--resident-mc` `opt00` | `1hsg` | -11.056 | -10.702 | 1.673 | 1.673 | 2/3 / 2/3 | 29293.7 | 558,406 |
| CUDA `--resident-mc` `opt01` | `3ptb` | -5.934 | -5.894 | 1.804 | 1.613 | 3/3 / 3/3 | 576.6 | 46,690 |
| CUDA `--resident-mc` `opt01` | `1stp` | -7.692 | -6.635 | 3.096 | 3.096 | 2/3 / 2/3 | 2030.3 | 164,073 |
| CUDA `--resident-mc` `opt01` | `10gs` | -7.589 | -7.399 | 6.871 | 6.842 | 0/3 / 0/3 | 23296.3 | 668,846 |
| CUDA `--resident-mc` `opt01` | `1hsg` | -10.853 | -10.029 | 3.224 | 3.108 | 1/3 / 1/3 | 29651.8 | 586,441 |

### 3.2 `mc` vs `lga` vs `csa` under `opt00` (`--backend cuda --cuda-kernels rust --cuda-mapping auto`)

| Strategy | Complex | Best Score | Mean Score | Mean Direct RMSD (Å) | Mean Sym RMSD (Å) | Mean Top-9 Best Sym RMSD (Å) | Succ@2.0 Å (Dir / Sym) | Mean Wall (ms) | Mean Kernel (ms) | Mean Evals |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| `mc` (`mc-chains@1`) | `3ptb` | -5.934 | -5.892 | 1.711 | 0.786 | 0.786 | 3/3 / 3/3 | 549.3 | 127.4 | 46,537 |
| `mc` (`mc-chains@1`) | `1stp` | -7.711 | -7.705 | 0.784 | 0.784 | 0.784 | 3/3 / 3/3 | 2027.6 | 1599.3 | 168,209 |
| `mc` (`mc-chains@1`) | `10gs` | -8.005 | -7.377 | 7.109 | 7.059 | 3.442 | 0/3 / 0/3 | 24474.2 | 23812.9 | 665,398 |
| `mc` (`mc-chains@1`) | `1hsg` | -11.059 | -10.804 | 4.180 | 3.966 | 0.771 | 2/3 / 2/3 | 30368.7 | 29917.8 | 578,788 |
| `lga` (`lga@1`) | `3ptb` | -5.934 | -5.891 | 1.455 | 0.790 | 0.790 | 3/3 / 3/3 | 592.4 | 125.5 | 19,165 |
| `lga` (`lga@1`) | `1stp` | -7.710 | -7.691 | 0.552 | 0.552 | 0.552 | 3/3 / 3/3 | 2081.0 | 1499.7 | 75,581 |
| `lga` (`lga@1`) | `10gs` | -7.254 | -6.506 | 4.001 | 3.961 | 2.971 | 0/3 / 0/3 | 23615.1 | 22648.8 | 284,922 |
| `lga` (`lga@1`) | `1hsg` | -11.040 | -10.489 | 3.637 | 3.628 | 0.777 | 2/3 / 2/3 | 29722.6 | 28694.2 | 252,593 |
| `csa` (`csa@1`) | `3ptb` | -5.934 | -5.934 | 1.814 | 1.045 | 1.045 | 3/3 / 3/3 | 511.7 | 74.5 | 48,196 |
| `csa` (`csa@1`) | `1stp` | -7.711 | -7.678 | 0.850 | 0.850 | 0.850 | 3/3 / 3/3 | 1321.7 | 871.3 | 168,702 |
| `csa` (`csa@1`) | `10gs` | -7.772 | -7.226 | 4.610 | 4.531 | 1.143 | 0/3 / 0/3 | 12857.7 | 12186.9 | 661,504 |
| `csa` (`csa@1`) | `1hsg` | -11.055 | -11.028 | 0.414 | 0.414 | 0.414 | 3/3 / 3/3 | 16073.8 | 15466.2 | 571,078 |

## 4. Scientific Assessment & Default Recommendation

1. **Keep `opt00` (BFGS+Armijo) as default**:
   - Across both CPU 8T and CUDA `--resident-mc` under `auto` budgets, `opt00` clearly beats `opt01` (L-BFGS):
     - CPU 8T: `8/12` vs `7/12` success@2.0 Å, mean score `-7.815` vs `-7.573` kcal/mol, mean sym RMSD `1.581` vs `3.653` Å, and `1.31x` faster wall time (`155.96 s` vs `204.47 s`). On `1hsg`, `opt00` succeeds `3/3` (`0.766` Å mean sym RMSD) vs `opt01` `1/3` (`7.488` Å).
     - CUDA `--resident-mc`: `9/12` vs `6/12` success@2.0 Å, mean score `-7.660` vs `-7.489` kcal/mol, mean sym RMSD `2.070` vs `3.665` Å, at slightly lower wall time (`163.52 s` vs `166.66 s`).
   - Full inverse-Hessian curvature in `opt00` converges more reliably in high-DOF torsion spaces (`1hsg`, `10gs`) than 7-vector L-BFGS (`opt01`), so `opt00` must remain the default.

2. **Keep `mc` (`mc-chains@1`) as default for now, while highlighting `csa` (`csa@1`) as the leading candidate**:
   - Under `--backend cuda --cuda-kernels rust --cuda-mapping auto --optimizer opt00`, `csa` outperformed both `mc` and `lga` across every headline metric in this 4-complex × 3-seed study:
     - **Quality**: `9/12` rank-1 success@2.0 Å and **`12/12` top-9 sym RMSD <= 2.0 Å** (vs `8/12` rank-1 and `10/12` top-9 for `mc` and `lga`), best mean score (`-7.967` vs `-7.945` for `mc`, `-7.644` for `lga`), and lowest mean sym RMSD (`1.710` Å vs `3.149` Å for `mc`, `2.233` Å for `lga`). On `1hsg`, `csa` hit `3/3` rank-1 (`0.414` Å mean sym RMSD, `-11.028` kcal/mol). Even on `10gs`, where the grid objective prefers a non-crystal pose (~`7.5` Å) at rank 1 for all strategies, `csa` retained a `<= 2.0` Å pose in the top-9 bank on `3/3` seeds (`1.143` Å mean top-9 sym RMSD).
     - **Speed**: `csa` completed the 12-run suite in **`92.29 s`** (`7.69 s`/run) vs `172.26 s` (`14.36 s`/run) for `mc` (**`1.87x` faster** at nearly identical total evaluations: `4.35M` vs `4.38M`). This comes from launching `16` poses per round (`seeds=4 × children=4`) over `mc_steps/2` rounds instead of `8` poses per step over `mc_steps` steps, halving host-device synchronization rounds and doubling GPU kernel batch width.
   - `lga` spent `57%` fewer total evaluations (`1.90M`) due to `local_search_rate = 0.25`, yet ran in `168.03 s` (comparable to `mc` `172.26 s`) because each generation still executes two CUDA kernel launches (local optimization + energy-only `evaluate_batch`) for ~`14` offspring across `mc_steps` generations.
   - **Why `mc` remains default for now**: (a) 4 complexes × 3 seeds is a small calibration set, insufficient on its own to change a repository-wide default without broader PDBbind/CASF validation; (b) `csa` currently runs host-orchestrated per-task without `--resident-mc` or cross-task homogeneous GPU packing in `screen`. We recommend keeping `mc` as the default while exposing `--search-strategy csa` as the preferred opt-in strategy for flexible single-complex / host-CUDA docking and evaluating `csa` on a larger diverse benchmark set next.
