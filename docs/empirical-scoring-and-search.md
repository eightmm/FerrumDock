# Empirical Scoring & Search Optimization — Specification, Audits & Evidence

Status: **Experimental (opt-in, zero impact on default Vina/Vinardo/AD4 paths)**
Updated: 2026-12-24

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
| Local minimization objective | Vina/Vinardo grid `opt00` | `PreparedEmpiricalPoseEvaluator` combines direct base gradients and supported empirical terms. Nonzero buried polar is rank-only. |
| MC acceptance objective | Metropolis (`T = 1.2 kcal/mol`) | P5 `AcceptanceMode`, independent from `RetentionMode`. Search energies remain the evaluated local objective. |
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
| GPU 0 | `NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition`, CC `12.0`, 188 SMs, 97,887 MiB VRAM, driver `580.178.04` (API `13000`) |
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

The historical table below compares direct intermolecular components only. The current `benchmarks/empirical_scoring/vina_parity_check.py --check-fixtures` checks the eight-element Vina 1.2.7 result (ligand intra at zero-based index 5, not 4). Score-only uses current intra for the unbound state; explicit zero-unbound is a separate diagnostic. Matched grid (`no_refine=True`) and local `optimize()` have separate tests and tolerances. See the [qualification ledger](validation-waves.md) for measured differences, including cases where convergence and trajectory equivalence are not established.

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

### Empirical stage accounting

For empirical runs, the per-task manifest records `timing_ms.empirical_ms`
and `effort.empirical_evaluations`. This is host postprocessing after direct
refinement, including any optional polish, optimization, or pool dump. The
counter measures scorer calls made by the stage (including direct bases),
not GPU proposals or a comparable number of search evaluations. The phase
sum includes this interval exactly once. Screen journal rows lacking these
fields decode to zero for backward compatibility; that is not evidence of
zero cost in historical runs. Concurrent task times are not batch wall time.

[Near-native selection audit](near-native-selection.md) compares these
ranking signals on the frozen Q24 pool. Crystal contacts are diagnostics,
not a production pose-selection input.

### Experimental guarded ranking (G1.1)

For Vina `dock` or `screen`, use `--pose-ranking empirical-core-v1-ms3
--pose-ranking-pool 20 --num-modes 9`. This starts with the feasible-first
Core v1 ordering and stably reranks at most its first three feasible poses
by `core_v1 + 1.125 * metal_coord + 0.0625 * torsion_strain`. It neither
moves atoms nor changes search acceptance. Reranking precedes output
truncation; with fewer than three available feasible candidates it uses
only those available. No PB polish or pre-RMSD overrides. The stored DOF
`empirical_score` remains the Core v1 base, not a globally sortable MS3 key.
Use rank for ordering. Vina reporting and search effort are separate.
The profile was selected after examining PB2; it is not a default or
independently validated. See [selection audit](near-native-selection.md).

### Gradient checks

`fd-scoring` compares Cartesian gradients to brute-force evaluation and central
differences. The same active fixtures also probe fixed-chart translation and
rotation away from the chart origin, with the SO(3) Jacobian pullback and
reference forward kinematics. Rich fixtures add one synthetic off-axis torsion;
the isolated one-site metal and two-site wall fixtures have no torsion.
This is a smooth-point check, not differentiability at every branch boundary.
The satisfaction derivative for `buried_polar` remains incomplete: nonzero
weight permits ranking but rejects gradient evaluation and minimization.

### Opt-In CLI Exposure

[Quality 24 experiments](quality-round-24.md): `--dump-empirical-pool` adds
`heavy_serials` and a `raw_terms` object with 20 named FP64 values for
frozen comparisons. Use named fields, not the legacy 16-feature fit vector
or a positional zip with the profile weight iterator. Terms used for
selection are not necessarily differentiable or enabled during search.
In `empirical_pool.json`, `input_rank` and `input_rmsd_from_best` refer to
the pool before optional PB polish and reranking. `heavy_coords` reflects
any PB polish but precedes empirical local refinement. Do not reconstruct
input RMSDs from polished coordinates. `ranking.poses` follows the final
output order; join `pose_id` to `candidate_id` and check the chain and
proposal. `final_reported_score` is the Vina score, not `empirical_total`.
For MS3 the latter remains the base core score; only the feasible head is
ordered by `ms3_key`. Outside that head the key is null with a reason.
The dump is incompatible with `screen --result-db`.

The standalone CPU P5 example's `L0`, `L50`, `L100` modes are late MC
acceptance research arms, not product `dock` or `screen` options.

`ferrumdock dock` and `screen` accept `--pose-ranking default|empirical-core-v1|empirical-core-v2|empirical-rank-v2-fitted` and `-refine` variants of the empirical profiles. Optional controls include `--pose-ranking-pool N`, `--pose-ranking-pre-rmsd A`, `--pb-clash-polish`, `--dump-empirical-pool`, `--empirical-refine-top-k K` and `--empirical-refine-evals N`. See [round 23](quality-round-23.md) for the reporting fix: empirical energy determines selection, but reported Vina energies now all use the final rank-1 intramolecular reference. Old empirical scores may be stale, even when RMSD and pose coordinates are valid.
- Default (`default`) preserves exact byte-identical behavior with pinned baseline (`score-complex 10gs` + CPU `dock 1stp`: `BYTE_IDENTICAL_OK`).
- When an empirical profile is active, internal search collects a wide diverse candidate pool (`max(num_modes, 20)` by default, configurable via `--pose-ranking-pool N`) before empirical reranking/refinement and final truncation to `--num-modes`, with `rmsd_from_best` recomputed from the final rank-1 pose.
- `-refine` profiles run post-search empirical BFGS local minimization via `PreparedEmpiricalPoseEvaluator` (exact FD-verified gradients across translation, SO(3) rotation, and all active torsions; L-BFGS fallback when DOF > `MAX_BFGS_DIMENSION`; finiteness, box-feasibility, monotonicity, and geometry-validity safety guards; followed by 2.0 Å diversity re-clustering).
- Empirical ranking requires `--scoring vina`; invalid profile, incompatible scoring, or out-of-range/misapplied tuning flags exit with code `2`.
- **`--init-sampler torsion-bank`**: optional CPU or CUDA Vina/Vinardo MC initialization in `dock` and `screen`, including resident MC. It uses ligand-only low-strain torsions and a diversity preference, not a promise of a unique conformer for every chain. The current bank supplies initial torsions, not immutable full poses. Explicit Halton starts have a different retry contract. Inspect actual chain counts and evaluations; the historical G2 arm did not match G0 effort. Not for LGA/CSA or AD4.

---

## 8. P5 / P5b Adaptive Search, Wide-Pool CLI & Multi-Conformer Ablations (CPU Verified)

Historical P5 pilot (24×3 = 72 attempts/arm): [RESULTS.md](../benchmarks/results/p5_search_ablation_2026-12-23/RESULTS.md).
Powered P5b follow-up (2026-12-24): [RESULTS.md](../benchmarks/results/empirical_wide_refine_sampling_2026-12-24/RESULTS.md).

### 8A. Powered End-to-End `ferrumdock dock` CLI Benchmark (`steric-cooperative-v1`, 32,768 evals, wide-pool 20→9)

| Cohort (Attempts) | `default` T1 (%) | `empirical-core-v1` T1 (%) | `core-v1` vs `default` (G/L, Δ pp, 95% CI, Ovhd) | `core-v1-refine` T1 (%) | `rank-v2-fitted` T1 (%) |
| --- | ---: | ---: | --- | ---: | ---: |
| Panel v2 dev `82×3` (246) | 67 (27.24) | **74 (30.08)** | **7/0, +2.85 [+0.81, +5.28], +2.8%** | 68 (27.64, +6.1%) | **78 (31.71, 11/0, +2.5%)** |
| Panel v2 held-out `39×5` (195) | 67 (34.36) | **69 (35.38)** | **2/0, +1.03 [+0.00, +2.56], +1.6%** | 68 (34.87, +7.3%) | 67 (34.36, 3/3, +0.1%) |
| PB2 flex-ring `40×3` (120, sym) | 37 (30.83) | **38 (31.67)** | **1/0, +0.83 [+0.00, +2.50], +1.3%** | **38 (31.67, T9=53, +5.2%)** | — |

### 8B. Powered P5b Matched-Budget Sampling Ablation (`32,768` evals, `16` chains, 9 final modes)

| Arm | Dev `82×5` (410) T1 (%) / T9 / MRR | Dev vs `S00` (Δ pp, 95% CI) | Held-Out `39×5` (195) T1 (%) / T9 / MRR | HO vs `S00` (Δ pp, 95% CI) | Status |
| --- | --- | --- | --- | --- | --- |
| `S00_vina_mc` | 111 (27.07) / 168 / 0.3204 | baseline | 59 (30.26) / 75 / 0.3283 | baseline | KEEP (default) |
| `S01w_vina_mc_wide_emp_rank` | 113 (27.56) / 171 / 0.3261 | +0.49 [-1.22, +2.44] | 58 (29.74) / 74 / 0.3269 | -0.51 [-1.54, +0.00] | OPT-IN CLI |
| `S01r_vina_mc_wide_emp_refine` | 109 (26.59) / 168 / 0.3183 | -0.49 [-2.20, +0.98] | 59 (30.26) / 77 / 0.3327 | +0.00 [-1.54, +1.54] | OPT-IN CLI |
| `S02w_emp_accept_wide` (T=1.5) | 117 (28.54) / 167 / 0.3284 | +1.46 [-1.22, +4.39] | 62 (31.79) / 79 / 0.3493 | +1.54 [-2.56, +5.64] | EXPERIMENTAL |
| `S03w_mixed_accept_wide` (50/50) | 117 (28.54) / 171 / 0.3303 | +1.46 [-1.46, +4.63] | 60 (30.77) / 76 / 0.3371 | +0.51 [-1.54, +2.56] | EXPERIMENTAL |
| **`S05_multiconf_torsion_init`** | **121 (29.51) / 174 / 0.3386** | **+2.44 [-1.95, +6.83]** | **67 (34.36) / 86 / 0.3798** | **+4.10 [-1.54, +10.26]** | PROMISING (EXP) |
| `S05r_multiconf_wide_emp_refine` | 118 (28.78) / 173 / 0.3342 | +1.71 [-2.44, +5.85] | 66 (33.85) / **88** / **0.3833** | +3.59 [-2.05, +9.23] | EXPERIMENTAL |

- External 4-conformer PB2 (`4×8,192 = 32,768`, 40 flex-ring targets × 3 seeds): naive budget splitting across 4 separate `dock` runs starved per-conformer search (`T9: 52 -> 46`) and rebuilt the receptor grid 4× (`+261%–+281%` wall time), whereas empirical refinement recovered `+2` Top-1 (`36 -> 38`, `M4` vs `M3`). Shared-grid `--ligand-ensemble` or in-engine low-strain torsion seeding (`S05`, `1.1 ms`) avoids both penalties.
- Legacy P5 rejected arms (`S04_clash_fast_full_emp`: `1/72`, `-27.78 pp`; `S04b_fast_full_only`: `13/72`, `-11.11 pp`) remain **REJECTED**.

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
| Empirical descriptors & profiles (`core_v1`, `rank_v1`, `rank_v2_fitted`) | FP64 ranking; `rank_v1` with nonzero buried polar is rank-only | Not yet ported to Rust PTX | Not applicable | CPU gradient checks on supported terms; held-out replay is not external qualification |
| CLI `--pose-ranking` | Supported (`--scoring vina`) | Grid search on GPU + CPU empirical final rank | Prior paired 2-device runs; no scaling claim | [PB2 rematch](../benchmarks/results/pb2_308_gpu_rematch_2026-12-25/RESULTS.md), before reporting fix |
| P5 adaptive search (`S02`/`S03`) | Benchmark harness only | Not ported | Not ported | `BENCHMARKED` (experimental) |
| PTX regeneration (`cuda-oxide`) | — | Historical P9 environment lacked tools; not needed for host-only reporting fix | — | No PTX change in round 23 |
| 2/4-GPU scaling (`live_two_device_screen`) | — | Only 1 visible GPU on host | Single GPU host | **BLOCKED** |
| External comparators (Protenix-Dock, Uni-Dock) | Not installed on host | — | — | **BLOCKED** |
| 10k–100k distinct ligand screens and soak | CPU recovery controls | `58cd8dc2`, RTX PRO 6000 Blackwell Max-Q, four alternating receptors, ordered opt00 1024×15×128: 35.98/36.05 tasks/s with overlap; separate 1024×24×128 100k run lasted 4064.97 s | Single device | [Historical measurements](validation-waves.md), not empirical throughput or current-SHA qualification. RSS grew; 6h and per-wave qualification tracked [separately](review-7ff794cc.md). |

### Historical PB2 rematch by flexibility (2027-01-01)

With the original prepared manifest, per-task directories and a local v2
leakage audit, reproduce the aggregate counts with:

```sh
python3 -B benchmarks/empirical_scoring/pb2_effort_strata.py \
  --leakage-audit "$LEAKAGE_JSON" --out "$NEW_CSV"
```

The archived 308 targets × 3 seeds × 7 arms yielded 6,468 matched task
manifests. The 42 aggregate rows agreed with an independent tally on 13
fields each. Full-cohort counts include five unresolved identities as misses.
The strict intersection in this audit contained 182 targets; on G0 the
93 with ≥8 active torsions reached Top-9 in 69.89% of trials vs 87.64% for
the other 89. These are historical labels, not recomputed RMSDs, independent
blind results or matched-effort comparisons. The tool checks roster and
intersection consistency but does not recompute alignments or chemistry.
For these unbudgeted ordinary MC runs each proposal uses one local solve
and each completed chain has one successful initialization. Thus initial
attempts = solves − completed proposals, initial failures = attempts −
completed chains, and proposal failures = failures − initial failures.
These totals do not identify the per-chain retry distribution. Only random
starts are checked against the fixed four-attempt policy.

Among the 93 flexible targets (285,696 chains per arm across three seeds),
G2 recorded exactly 285,696 starts, 80,112 missing chains (28.04%) and
197,055 failed proposal solves. G3 had 412,428 starts, 6,171 missing
chains (2.16%) and 266,309 failed proposal solves. G0 had 411,300 starts,
6,125 missing chains (2.14%) and 268,359 failed proposal solves. G2 and
G3 both declare `torsion-bank` but used different executables. Do not infer
the historical retry policy from that label or compare raw proposal failure
counts as if all arms attempted the same number of proposals.

Within the newer binary, G6 → G5 changes random to torsion-bank with
pool 20, empirical-core-v1 and clash polish fixed. In the same flexible
stratum, Top-1 changed 48.75% → 46.24% (−2.51 pp [−6.09, +1.08]),
Top-9 69.53% → 70.25% (+0.72 pp [−1.79, +3.23]) and Joint-1 48.03% →
45.88% (−2.15 pp [−5.73, +1.43]). Resample the 93 paired targets,
keeping all three seeds together (10,000 draws, PCG64 seed 20261226,
descriptive percentile intervals, no multiplicity adjustment). Similar
mean effort is not identical per-task work. No basis to promote the bank.

A target-level diagnostic (`pb-seeds2`, 2027-01-01) groups those same
historical labels by target, not by trial. For G6, 24/93 targets never had
a symmetry hit in any saved Top-9 across seeds 42–44; another 18 had at
least one saved hit but never at rank one. For G5 these counts were 22
and 22. The same 22 targets missed the saved Top-9 in **both** arms on
all three seeds. The two additional targets reached by the bank each hit
only once. Conversely, 41 targets never hit Top-1 in either arm. These
are different seeds, not a repeatability test or a combined accuracy
score. The saved nine cannot distinguish failure to generate from loss
before output. Inspect the pre-ranking pool before attributing the 22
persistent misses to initialization. No RMSD or PB labels were recomputed.

None of the 558 flexible G5/G6 task directories contained an empirical
pool. A **separate** historical Q24 analysis (`q24-nested2`, `q24-inputs1`)
checked nested widths 20/32/50 on the 22 selected targets. Among 66 trials
(seeds 42–44), Q24 Top-1 and Top-9 hit 1 and 4 times at width 20. A hit
existed in 15/66 pools of 20, 23/66 of 32 and 28/66 of 50. These last
three counts precede ranking, not improvements in ranked outcomes. Across
all 93 flexible targets both PDBQT digests matched. Comparing FDMOL bytes
by line, every ligand differed only in `molecule_id`; 87 receptors differed
only in `preparation_options`, six were identical. Q24 also used a different
binary, ordered mapping and no polish. Do not transfer Q24's failure
breakdown to the original runs or use this selected set for blind claims.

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
