# Empirical Scoring & Search Optimization — Specification, Audits & Evidence

Status: **Experimental (opt-in, zero impact on default Vina/Vinardo/AD4 paths)**
Updated: 2026-12-23

## 1. Clean-Room Licensing & Architectural Contract

- FerrumDock code is licensed under Apache-2.0 (see `LICENSE`, `D-015`).
- All empirical interaction terms in `crates/fd-scoring/src/empirical/` and chemistry descriptor extraction in `crates/fd-chem/src/descriptors.rs` are **independent clean-room implementations** of standard published biophysical functional forms.
- **No GPLv3 source code, mechanical translations, SMARTS tables, or parameter JSON artifacts from Protenix-Dock were copied, translated, or linked.**
- Default `vina`, `vinardo`, and `ad4` scoring, typing, RNG, CLI defaults, Parquet schemas, and PDBQT/SDF exports are untouched. When empirical scoring is not requested, zero extra descriptor building, memory allocation, or scoring passes occur.
- All five CPU crates retain `#![forbid(unsafe_code)]`.

### Separated Scoring Roles (Target Architecture)

| Role | Default | Opt-in Experimental Path |
| --- | --- | --- |
| Search objective | Vina/Vinardo grid | Same (or empirical in Phase 3) |
| Local minimization objective | Vina/Vinardo grid `opt00` | `PreparedEmpiricalEvaluator` analytic gradient ready (C1/C2 verified) |
| MC acceptance objective | Metropolis (`T = 1.2 kcal/mol`) | Phase 3 ablation |
| Candidate promotion | Hard Vina reference | Phase 3 ablation |
| Final pose ranking | Published cooperative / Vina | `empirical-rank-v1` (unfitted), `empirical-rank-v2-fitted` (P4 CV) |
| Affinity ranking | Separate role | Deferred (requires separate affinity dataset) |

---

## 2. P0-01 — Baseline Receipt & Environment Inventory

Pinned baseline receipt saved at `data/local/adv_scoring_baseline/baseline_receipt.json` (gitignored local artifact).

| Field | Recorded Value |
| --- | --- |
| Git HEAD | `ea330151` (`main`) |
| Pre-existing dirty tree | `133 M / 85 D / 122 ??` (Dec 18–23 local work preserved untouched) |
| Host Rust toolchain | `rustc 1.100.1 (20ddd0171 2026-11-25)` / `cargo 1.100.1` |
| CUDA device PTX pin | `rustc 1.99.1` (PTX regeneration **BLOCKED**: `cargo-oxide` binary and CUDA 12.9.1 `libdevice.10.bc` absent on host; `~/.cargo/cuda-oxide/` contains `librustc_codegen_cuda.so` only) |
| `Cargo.lock` SHA-256 | `361de599387632a22858a9a52c397907b1644f3c6dca231f707742af9d112f88` |
| Baseline binary | `data/local/adv_scoring_baseline/ferrumdock-baseline` (`chmod 555`) |
| Baseline binary SHA-256 | `c3cb0bf45bf5335565c93c27135a0075cfbf8200c1c0ad2897294d58294c242c` |
| Bundled PTX SHA-256 | `4d26f6155d362eef8596b2852e1d666e58888b4dc565ae2eec45d196618d3af9` (`sm_75`, ISA 7.0) |
| CPU / RAM | `Intel(R) Core(TM) i5-14600KF` (20 threads), 125 GiB RAM |
| OS | Linux `7.0.0-44-generic` x86_64 |
| GPU 0 | `NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition`, CC `12.0`, 188 SMs, 97,887 MiB VRAM, driver `580.178.04` (API `13000`), UUID `GPU-0fd33b38-8199-8283-5177-c497fac6a191` |
| `doctor --backend cuda --smoke` | **PASSED** (`module_load: "loaded"`, `pair_smoke: "passed"`) |
| Multi-GPU (2/4 GPU) | **BLOCKED** (single visible NVIDIA GPU on this host) |
| `panel_v2/manifest.json` SHA-256 | `1e3efe273d3f11529335f95a720cebcac003a24024434ccb36332d29017624cb` |
| `steric_cross_rank` SHA256SUMS | `a039322a274fca34fc1f5282ec1cd1e6039b2ae78b1f8b25a5218e6cf458f718` |
| `speed36/checked.json` SHA-256 | `58efb0b3814b5a37cd55f969b961d0bb373e2af63428be1bf2a1ff777b0cfc91` |
| Python chem env | `rdkit 2026.9.3`, `meeko 0.8.0`, `vina 1.2.7`, `numpy 2.5.5`, `scipy 1.18.1` |

---

## 3. P0-02 — Codebase Duplication Audit & Protenix-Dock Conceptual Mapping

### Duplication Audit

| Subsystem | Locations Found | Classification |
| --- | --- | --- |
| Spatial neighbor list | `fd-scoring/src/grid_binning.rs` (`ReceptorCellList`) | **Reuse** directly in `ReceptorChemCache` |
| Smooth switching / cutoff | `fd-scoring/src/custom.rs` (`QuinticSwitch`) | **Reuse** in `empirical::terms` |
| Bonded torsion potential | `fd-scoring/src/bonded.rs` (`periodic_torsion`) | **Reuse** in `eval_torsion_strain` |
| SHA-256 digest | `fd-core/src/sha256.rs` | **Reuse** for profile `parameter_hash` |
| Atom typing (Vina XS / AD4) | `fd-chem/src/typing.rs`, `fd-chem/src/ad4.rs` | **Reuse** untouched; project to `StaticChemTopology` |
| Pose kinematics / SO(3) | `fd-core/src/pose.rs` | **Reuse** untouched |
| RMSD & symmetry | `fd-optim/src/rmsd.rs`; test helper `fd-cli/tests/dock_real_pdb.rs:156` | **Keep** `fd-optim::rmsd` canonical; test helper local only |
| RNG (`SplitMix64` / `Pcg64`) | `fd-optim/src/mc_search.rs`; test fixture `fd-cuda/test-support/fixture.rs:51` | **Keep** test fixture isolated; `mc_search` canonical |
| Research feature prototype | `fd-scoring/src/ferrumscore.rs` (no gradients, no cell list, no torsion/ionic/hydro) | **Keep** as historical reference; new clean module in `empirical/` |
| Archive loaders | `benchmarks/results/steric_cross_rank_cpu_2026-12-16/cross_rank.py`, `steric_colony_cpu_2026-12-16/analyze.py`, `benchmarks/posebusters_v2/run_posebusters_v2.py` | **Reuse** verbatim in `run_frozen_ablation.py` |

### Protenix-Dock Conceptual Mapping

| Concept | Classification | Notes |
| --- | --- | --- |
| Independent pose-selection vs affinity-ranking roles | Extend existing | `EmpiricalScoringProfile` supports distinct role profiles |
| Static receptor descriptor cache | Independent implementation needed | Implemented as `ReceptorChemCache` |
| Directional H-bond (explicit + virtual H) | Independent implementation needed | Implemented with C2 smooth window & soft-OR saturation |
| Aromatic pi-stacking (parallel + T-shaped) & cation-pi | Independent implementation needed | Implemented with sign-invariant normals & fused-ring weights |
| Delocalized ionic / salt-bridge | Independent implementation needed | Implemented with carboxylate/guanidinium/phosphate/amine grouping |
| Saturated hydrophobic contact | Independent implementation needed | Soft-OR saturation proved critical (`+52` hits on sc05, `+18` on pb2!) |
| Periodic ligand torsion strain | Extend existing | Reuses `fd_scoring::bonded::periodic_torsion` |
| Soft-core vdW & distance-dependent electrostatics | Independent implementation needed | Gated off when combined with Vina base |
| Fast/full minimization & clash filtering | Experimental gate (Phase 3) | Evaluate after P3/P4 ranking evidence |
| Multi-conformer initialization | Experimental gate (Phase 3) | Prepared-only boundary; external conformer generation |
| GPLv3 source / SMARTS / parameter JSON | Not needed / forbidden | Excluded under Apache-2.0 clean-room contract |

---

## 4. P0-03 — Upstream AutoDock Vina 1.2.7 Fixed-Pose Parity

Evaluated identical prepared PDBQT/fdmol coordinates with `benchmarks/empirical_scoring/vina_parity_check.py` (no optimization, `unbound_energy=0.0` passed to `vina 1.2.7`).

| Complex | Profile | FD Direct Inter | Vina 1.2.7 Inter | Δ Inter (kcal/mol) | FD Direct Intra |
| --- | --- | ---: | ---: | ---: | ---: |
| `10gs` | vina | -12.3307 | -12.3280 | -0.0027 | -1.5632 |
| `10gs` | vinardo | -11.0156 | -11.0130 | -0.0026 | -1.8393 |
| `1hsg` | vina | -19.2815 | -19.2710 | -0.0105 | -1.6747 |
| `1hsg` | vinardo | -14.1380 | -14.1410 | +0.0030 | -1.7065 |
| `1stp` | vina | -9.7493 | -9.7420 | -0.0073 | -0.1864 |
| `1stp` | vinardo | -7.8256 | -7.8210 | -0.0046 | -0.1694 |
| `3ptb` | vina | -6.1459 | -6.1450 | -0.0009 | -0.0435 |
| `3ptb` | vinardo | -5.8295 | -5.8270 | -0.0025 | -0.0878 |

Residuals (`0.0009`–`0.0105` kcal/mol) reflect FerrumDock's analytic pair evaluation versus upstream Vina's squared-distance lookup table. Recorded as known baseline difference; not altered.

---

## 5. P1/P2 Mathematical Specification & Parameter Provenance

All units: distances in angstroms (`Å`), angles in radians. Favorable interaction terms are **negative**; penalty/strain terms are **positive**; total score direction is `lower-is-better`. Unfitted empirical scores carry unit `empirical-units` (never `kcal/mol`).

Let $Q_5(x; a, b)$ be `fd_scoring::custom::QuinticSwitch` ($1$ for $x \le a$, $0$ for $x \ge b$, $C^2$ smooth), $R_5(x; a, b) = 1 - Q_5(x; a, b)$, and $W(r; s, l, h, e) = R_5(r; s, l)\,Q_5(r; h, e)$.

1. **Directional H-bond**: Both receptor-donor→ligand-acceptor and ligand-donor→receptor-acceptor.
   - Pair strength $s = W(r) \cdot f_d(\cos\theta_D) \cdot f_a(\cos\theta_A)$, where `Explicit` uses $r_{HA}$ on `[1.2, 1.7, 2.2, 3.2] Å` and `DeterministicVirtual` uses $r_{DA}$ on `[2.2, 2.6, 3.1, 3.8] Å`.
   - Acceptor orientation modulates smoothly in `[0.35, 1.0]` using `R_5(u_A · u_{A->D}; -0.25, 0.5)`.
   - Per-donor soft-OR saturation via exact division-free prefix/suffix products: $E = -m_{\max}(1 - \prod_k (1 - m_k s_k / m_{\max}))$.
2. **Aromatic $\pi$-stacking & cation-$\pi$**:
   - Canonical simple 5/6-membered cycles strictly on declared `bond.aromatic == true` bonds; fused-ring weight $w_f = 1 / (1 + 0.5 \cdot (\text{comp\_size} - 1))$.
   - Centered oriented area normal $\mathbf{A} = \sum_k \mathbf{q}_k \times \mathbf{q}_{k+1}$ avoids large-coordinate cancellation. Degenerate rings (`|A| <= 1e-6`) skip safely with zero NaN.
   - Parallel/displaced: $-w_1 w_2 (\hat{n}_1\cdot\hat{n}_2)^2 W(h) \exp(-\rho^2 / 2\sigma^2)$ with smoothed symmetrized $h = \frac{1}{2}(s(\Delta\cdot\hat{n}_1) + s(\Delta\cdot\hat{n}_2))$.
   - Edge-to-face (T-shaped): $-w_1 w_2 (1 - (\hat{n}_1\cdot\hat{n}_2)^2) W(r) (p_1 + p_2 - p_1 p_2)$ with $p_i = (\hat{n}_i\cdot\hat{\Delta})^2$.
   - Cation-$\pi$: $-w_f W(r) (\hat{n}\cdot\hat{\Delta})^2$ for every formal `+1` charge group vs aromatic ring.
3. **Delocalized Ionic / Salt Bridge**:
   - Groups: carboxylate, guanidinium/amidinium, phosphate/sulfonate, protonated amine/quaternary ammonium, and explicit non-zero formal charges.
   - Soft-core Debye-Hückel screened interaction $q_i q_j c_{\text{ref}} \exp(-\kappa r_{\text{eff}})/r_{\text{eff}} \cdot Q_5(r; 5, 8)$ with $r_{\text{eff}} = \sqrt{r^2 + 1.5^2}$, $\kappa = 0.127\text{ Å}^{-1}$.
4. **Hydrophobic Contact (Saturated)**:
   - XS hydrophobic sites (`C_H`, `F_H`, `Cl_H`, `Br_H`, `I_H`); pair weight $s = Q_5(d; 0, 2.5)$ where $d = r - R_i - R_j$.
   - Per-ligand-atom soft-OR saturation $1 - \prod_k (1 - 0.5 s_k)$ with optional size-bias divisor $1 + \alpha N_{\text{heavy}}$.
5. **Ligand Torsion Strain**: Reuses `fd_scoring::bonded::periodic_torsion` with generic textbook conformational barriers (amide 2-fold, sp2-sp2/conjugated 2-fold, biaryl 2+4-fold, sp2-sp3 6+3-fold, sp3-sp3 3-fold, heteroatom-linked 2+3-fold).
6. **Optional Soft-Core vdW & Electrostatics**: Screened partial-charge electrostatics $\varepsilon(r) = 4 r_{\text{eff}}$ and soft-core 12-6 vdW ($\delta = 0.75 Å$). Profile validation forbids combining `vdw != 0` with Vina/Vinardo base unless `allow_vdw_with_base = true`.
7. **Buried Polar Penalty & Halogen Bond**: Unsatisfied ligand polar burial density × $(1 - \text{sat}_i)$, and directional `C-X...A` ($X \in \{\text{Cl}, \text{Br}, \text{I}\}$) $\cos^4(\theta_{CXA}) W(r_{XA})$.

---

## 6. P8-01 / P8-02 / P8-03 Numerical Validation Results

Central finite-difference checks ($h = 10^{-6}\text{ Å}$, strictly non-zero geometries, CPU FP64):

| Test | Max Abs Error | Max Rel Error | Gate (`<= 1e-6` abs or `<= 1e-5` rel) |
| --- | ---: | ---: | --- |
| `hbond_sat` (Explicit H) | `2.572e-10` | `9.278e-11` | PASS |
| `hbond_virtual_sat` | `1.863e-10` | `1.863e-10` | PASS |
| `hbond_virtual_unsat` | `2.093e-10` | `2.093e-10` | PASS |
| `pi_parallel` | `3.398e-10` | `3.398e-10` | PASS |
| `pi_tshaped` | `2.338e-10` | `2.338e-10` | PASS |
| `cation_pi` | `1.727e-10` | `1.727e-10` | PASS |
| `ionic_attract` | `2.705e-10` | `2.705e-10` | PASS |
| `ionic_repulse` | `2.025e-10` | `2.025e-10` | PASS |
| `hydrophobic_sat` | `3.643e-10` | `3.643e-10` | PASS |
| `torsion_strain` | `2.528e-11` | `2.528e-11` | PASS |
| `electrostatic` | `7.609e-10` | `7.609e-10` | PASS |
| `vdw` | `2.183e-6` | `1.049e-6` | PASS (rel `< 1e-5`) |
| `halogen_bond` | `5.402e-10` | `5.402e-10` | PASS |
| `combined_pure_v1_no_buried` | `8.227e-7` | `4.780e-7` | PASS |
| `10gs` real complex (22 pose DOFs) | `1.626e-8` | `1.427e-8` | PASS |

Invariance & safety checks:
- Global SE(3) translation + rotation invariance (`< 1e-11`): PASS
- Ring normal sign-flip invariance (`< 1e-12`): PASS
- `ReceptorCellList` binned vs brute-force exact parity (`< 1e-11` on synthetic & 4 real complexes): PASS
- `3ptb` calcium `MetalAtom` explicit flagging: PASS
- Degenerate collinear ring safety (zero NaN, `degenerate_ring_count >= 1`): PASS
- NaN/Inf, incompatible `vdw + vina`, and unknown artifact key rejection: PASS

---

## 7. P3 / P4 / G4 Frozen Candidate Reranking & Generalization

Full reports:
- P3: [RESULTS.md](../benchmarks/results/empirical_rerank_p3_2026-12-23/RESULTS.md)
- P4 & G4: [RESULTS.md](../benchmarks/results/empirical_rerank_p4_2026-12-23/RESULTS.md)

### Profiles Implemented (`crates/fd-scoring/src/empirical/profile.rs`)

- `empirical-rank-v1` (unfitted full empirical profile)
- `empirical-pure-v1` (Vina-free empirical profile; **inferior** to Vina-anchored profiles on P3)
- **`empirical-core-v1`** (unfitted sparse zero-loss core: `vina_sum + 0.6*ionic_attract + 0.4*ionic_repulse + 0.15*hydro_sat + 0.3*halogen`)
- **`empirical-rank-v2-fitted`** (5-fold target-grouped CV sign-constrained listwise fit from `sc05_dev`, embedded via `weights_rank_v2.kv`, Python/Rust max weight delta `3.670e-13`)

### Key P3 Finding: Contact Saturation (`D03`)

Hydrophobic soft-OR saturation decisively beat unsaturated contacts on both cohorts:
- `sc05` (`82×10 = 820`, `DeterministicVirtual` H): `B06_vina_hydro` sat `288/820 (35.12%)` vs unsat `236/820 (28.78%)` (**+52 hits, +6.34 pp**).
- `pb2` (`139×5 = 695`, `Explicit` H): `B06_vina_hydro` sat `384/695 (55.25%)` vs unsat `366/695 (52.66%)` (**+18 hits, +2.59 pp**; **10/0** vs `A03_vina_sum`).

### G4 Cross-Cohort Summary (`empirical-core-v1` vs `A00` / `A03` / `P4_rank_v2_fitted`)

| Cohort | Attempts (Targets) | `A00_published` | `A03_vina_sum` | **`empirical-core-v1`** | `P4_rank_v2_fitted` | `core_v1` vs `A00` (G/L, Δ pp, 95% CI) | `core_v1` vs `A03` (G/L, Δ pp, 95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `sc05_dev_82` | 820 (82) | 284 (34.63%) | 280 (34.15%) | **290 (35.37%)** | 291 (35.49%)* | 18/12, +0.73 [-1.10, +2.68] | 14/4, +1.22 [-0.24, +3.17] |
| `heldout_allatom_39` | 390 (39) | 133 (34.10%) | 136 (34.87%) | **137 (35.13%)** | 134 (34.36%) | 4/0, +1.03 [+0.00, +2.82] | 1/0, +0.26 [+0.00, +0.77] |
| `heldout_heavyonly_39` | 390 (39) | 133 (34.10%) | 136 (34.87%) | **137 (35.13%)** | 135 (34.62%) | 4/0, +1.03 [+0.00, +2.82] | 1/0, +0.26 [+0.00, +0.77] |
| `pb2_all_139` | 695 (139) | 359 (51.65%) | 374 (53.81%) | **398 (57.27%)** | 387 (55.68%) | **42/3, +5.61 [+2.01, +9.64]** | **24/0, +3.45 [+1.01, +6.47]** |
| `pb2_clean_strict_120` | 600 (120) | 284 (47.33%) | 299 (49.83%) | **323 (53.83%)** | 314 (52.33%) | **42/3, +6.50 [+2.33, +11.17]** | **24/0, +4.00 [+1.17, +7.50]** |

`*` Full-dev resubstitution (5-fold grouped OOF CV = `289/820`). All **13/13** PB2 subgroups (`heavy`, `rot`, `ionic`, `neutral`, `aromatic`, `halogen`) were non-negative and zero-loss for `empirical-core-v1` vs `A03_vina_sum` (`ionic_active`: `38 → 57 / 80`, `+23.75 pp` vs `A00`, CI `[+6.25, +46.25]`).

### Opt-In CLI Exposure

`ferrumdock dock --pose-ranking default|empirical-core-v1|empirical-rank-v2-fitted` (implemented in `crates/fd-cli/src/dock.rs` and documented in `crates/fd-cli/src/main.rs`).
- Default (`default`) preserves exact byte-identical behavior with pinned baseline (`score-complex 10gs` + CPU `dock 1stp`: `BYTE_IDENTICAL_OK`).
- Empirical ranking requires `--scoring vina`; invalid profile or incompatible scoring exits with code `2`.

---

## 8. P5 Adaptive Search Ablation (CPU Verified)

Full report: [RESULTS.md](../benchmarks/results/p5_search_ablation_2026-12-23/RESULTS.md).
Driver: `crates/fd-cli/examples/p5_search_bench.rs` + `crates/fd-optim/src/adaptive_search.rs` (24 dev targets × 3 seeds = 72 attempts/arm, **432 total runs**, matched `32,768` evaluations).

| Arm | T1 (%) | T3 | T9 | MRR | Med ms | Clash % | Promo % | vs `S00` (Δ pp, 95% CI) | Status |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `S00_vina_mc` | 21 (29.17) | 25 | 29 | 0.3284 | 400.0 | 0.0 | 100.0 | baseline | KEEP (default) |
| `S01_vina_mc_emp_rank` | 19 (26.39) | 25 | 29 | 0.3148 | 318.9 | 0.0 | 100.0 | -2.78 [-9.72, +2.78] | INCONCLUSIVE (9-mode pool) |
| `S02_emp_accept` (`core_v1`, T=1.5) | **22 (30.56)** | **26** | **30** | **0.3458** | 349.0 | 0.0 | 100.0 | +1.39 [-6.94, +11.11] | EXPERIMENTAL |
| `S03_mixed_accept` (50/50, T=1.35) | **22 (30.56)** | 25 | **30** | 0.3376 | 330.3 | 0.0 | 100.0 | +1.39 [-6.94, +9.72] | EXPERIMENTAL |
| `S04_clash_fast_full_emp` | 1 (1.39) | 1 | 1 | 0.0139 | 517.4 | **99.85** | 71.2 | -27.78 [-43.06, -13.89] | **REJECTED** |
| `S04b_fast_full_only` | 13 (18.06) | 17 | 21 | 0.2196 | 319.0 | 0.0 | **52.14** | -11.11 [-25.00, +1.39] | **REJECTED** |

---

## 9. P6 / P9 Live Single-GPU Verification & Throughput (`RTX PRO 6000 Blackwell`)

Full report: [RESULTS.md](../benchmarks/results/p9_throughput_gpu_2026-12-23/RESULTS.md).
New release binary SHA-256: `dfe322006aed732f2c39f54cea08181f97419f043cfc90dbc9f4f35af5840474`.

- `fd-cuda --lib --include-ignored --test-threads=1`: **151/151 passed** (all **26** `live_*` GPU kernel tests passed, 448.03 s).
- `fd-cli --test dock_real_pdb --ignored --test-threads=1`: **11/11 passed** (689.74 s).
- `fd-cli --test screen_cli --ignored --test-threads=1 --skip live_two_device_screen_preserves_task_identity`: **12/12 passed** (503.41 s).
- G0 OFF overhead (`dock`, 5 interleaved repeats): `10gs cpu -1.49%`, `10gs cuda +0.54%`, `1stp cpu +0.18%`, `1stp cuda -3.90%` (all `<= +1%` target).
- G1 ON overhead (`--pose-ranking empirical-core-v1`): `10gs cpu -3.57%`, `10gs cuda -0.46%`, `1stp cpu -0.35%`, `1stp cuda +4.10%` (all `<= +10%` target).
- CUDA `screen --policy-preset resident-wide@1 --result-db` (`1stp`): `n=1` `12.049 s (0.08 lig/s, RSS 391.3 MiB)`, `n=32` `12.783 s (2.50 lig/s, RSS 392.0 MiB)`, `n=256` `20.327 s (12.59 lig/s, RSS 392.5 MiB)`. Marginal steady-state throughput `n=32 → 256` ≈ `29.7 lig/s`.

---

## 10. CPU / GPU Support Matrix, Known Limitations & Rollback

| Capability | CPU | CUDA (Single GPU) | Multi-GPU | Status |
| --- | --- | --- | --- | --- |
| Existing Vina / Vinardo / AD4 | Supported | Supported (AD4 direct/grid) | Historical 2-GPU `screen` only | `GPU VERIFIED` |
| Empirical descriptors & profiles (`core_v1`, `rank_v1`, `rank_v2_fitted`) | Supported (FP64, analytic grad) | Not yet ported to Rust PTX | Not applicable | `CPU VERIFIED` / `HELD-OUT VERIFIED` |
| CLI `--pose-ranking` | Supported (`--scoring vina`) | Grid search on GPU + CPU empirical final rank | Not enabled | `CPU VERIFIED` (`G1 <= 4.10%`) |
| P5 adaptive search (`S02`/`S03`) | Benchmark harness only | Not ported | Not ported | `BENCHMARKED` (experimental) |
| PTX regeneration (`cuda-oxide`) | — | Missing `cargo-oxide` & CUDA 12.9.1 `libdevice.10.bc` | — | **BLOCKED** |
| 2/4-GPU scaling (`live_two_device_screen`) | — | Only 1 visible GPU on host | Single GPU host | **BLOCKED** |
| External comparators (Protenix-Dock, Uni-Dock) | Not installed on host | — | — | **BLOCKED** |
| Sustained 1h/6h screen & 10k–100k lig | Not run | Not run | — | **NOT STARTED** |

### Reproduction Commands

```sh
# CPU & empirical scoring gates
cargo clippy --workspace --all-targets --locked --offline -- -D warnings
cargo test -p fd-scoring -p fd-chem -p fd-optim --locked --offline
cargo test -p fd-cli --test empirical_pose_ranking --locked --offline

# P3 / P4 / G4 / P5 benchmarks
python3 -u benchmarks/empirical_scoring/run_frozen_ablation.py
python3 -u benchmarks/empirical_scoring/run_p5_search_ablation.py --workers 12

# Live single-GPU verification & P9 throughput
cargo test -p fd-cuda --lib --locked --offline -- --include-ignored --test-threads=1
cargo test -p fd-cli --test dock_real_pdb --test screen_cli --locked --offline -- \
  --ignored --test-threads=1 --skip live_two_device_screen_preserves_task_identity
python3 -u benchmarks/empirical_scoring/run_throughput_bench.py
```

### Rollback Procedure

- **Runtime rollback**: Omit `--pose-ranking` (or pass `--pose-ranking default`) — executes the untouched baseline Vina path byte-identically.
- **Code rollback**: Revert only the additive empirical modules (`crates/fd-scoring/src/empirical/`, `crates/fd-chem/src/descriptors.rs`, `crates/fd-optim/src/adaptive_search.rs`, `crates/fd-cli/tests/empirical_pose_ranking.rs`, `crates/fd-cli/examples/p5_search_bench.rs`, `crates/fd-chem/examples/empirical_rerank_pool.rs`) and the small wiring edits in `lib.rs`, `dock.rs`, and `main.rs`. Do not reset unrelated working-tree changes.
