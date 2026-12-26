# P3 Controlled Frozen-Candidate Reranking Ablation — 2026-12-23

Status: **BENCHMARKED (unfitted biophysical trial weights; pre-label sealed)**

Both datasets were scored with `crates/fd-chem/examples/empirical_rerank_pool.rs`
using strict pre-label sealing: all energies, raw unweighted features, and
rankings were sealed (SHA-256) **before** reading reference crystal coordinates.
Exact ties preserve the original published candidate order. Zero minimization,
filtering, or coordinate modification was performed.

## 1. PR #373 Cooperative CPU Bank (`sc05`, Heavy-Only Virtual H)

- Archive: `data/local/sc04-measure.ddZfKlPx/attempts` (search executable SHA-256 `1d9af5a30718bd5e535fc63728f50f5e7a8e8d36a150578473545e8636f1f4a5`)
- Cohort: 82 Panel v2 dev targets × 10 seeds (42..51) = **820 attempts**, Top-20 pool (16,242 poses; 35,961 total poses scored)
- Hydrogen mode: `DeterministicVirtual` (archive contains heavy atoms only)
- Invalid scores: **0** | Elapsed: **46.77 s** (saturated), **41.36 s** (unsaturated)
- Sealed order SHA-256: `e7ff7d5646c90019525d7445192d17e7040d9f0779636a2dd70e5ae0e9a7e4ac`
- **PR #373 exact reproduction verified**: `A00=284/356/379/394/408`, `A01=274`, `A02=277`, `A03=280`, `A04=274`.
- **Top-20 oracle invariance verified**: exactly **408/820** across all 27 arms.

| Arm | T1 | T1 % | T3 | T5 | T9 | T20 | MRR | Med RMSD | vs A00 (G/L, Δ pp, 95% CI) | vs A03 (G/L, Δ pp, 95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `A00_published` | 284 | 34.63 | 356 | 379 | 394 | 408 | 0.3962 | 3.49 | 0/0, +0.00 [+0.00,+0.00] | 12/8, +0.49 [-0.85,+2.44] |
| `A01_vina_inter` | 274 | 33.41 | 358 | 383 | 398 | 408 | 0.3905 | 3.46 | 10/20, -1.22 [-3.54,+0.61] | 7/13, -0.73 [-2.44,+0.49] |
| `A02_vinardo_inter` | 277 | 33.78 | 357 | 377 | 398 | 408 | 0.3917 | 3.53 | 25/32, -0.85 [-4.88,+2.68] | 22/25, -0.37 [-4.02,+2.93] |
| `A03_vina_sum` | 280 | 34.15 | 358 | 381 | 394 | 408 | 0.3945 | 3.57 | 8/12, -0.49 [-2.44,+0.85] | 0/0, +0.00 [+0.00,+0.00] |
| `A04_vinardo_sum` | 274 | 33.41 | 358 | 373 | 394 | 408 | 0.3885 | 3.58 | 21/31, -1.22 [-5.00,+2.07] | 18/24, -0.73 [-4.15,+2.32] |
| `B01_vina_hbond` | 278 | 33.90 | 353 | 381 | 398 | 408 | 0.3929 | 3.55 | 16/22, -0.73 [-3.29,+1.46] | 21/23, -0.24 [-3.17,+2.93] |
| `B01_vina_hbond` (unsat) | 286 | 34.88 | 350 | 382 | 399 | 408 | 0.3977 | 3.43 | 16/14, +0.24 [-1.22,+1.83] | 21/15, +0.73 [-1.22,+3.54] |
| `B02_vina_aromatic` | 277 | 33.78 | 353 | 378 | 395 | 408 | 0.3902 | 3.57 | 10/17, -0.85 [-2.80,+0.73] | 6/9, -0.37 [-1.95,+0.85] |
| `B03_vina_ionic` | 280 | 34.15 | 355 | 380 | 394 | 408 | 0.3942 | 3.56 | 9/13, -0.49 [-2.44,+0.85] | 1/1, +0.00 [-0.37,+0.37] |
| `B04_vina_torsion` | 278 | 33.90 | **363** | 381 | 397 | 408 | 0.3939 | 3.52 | 7/13, -0.73 [-2.07,+0.37] | 6/8, -0.24 [-1.10,+0.61] |
| `B05_vina_elec` | 272 | 33.17 | 357 | 378 | 398 | 408 | 0.3883 | 3.64 | 14/26, -1.46 [-4.76,+1.10] | 17/25, -0.98 [-4.51,+2.44] |
| **`B06_vina_hydro` (sat)** | **288** | **35.12** | 355 | 378 | 394 | 408 | **0.3983** | 3.55 | 16/12, +0.49 [-1.34,+2.44] | 12/4, +0.98 [-0.37,+2.80] |
| `B06_vina_hydro` (unsat) | 236 | 28.78 | 327 | 357 | 388 | 408 | 0.3526 | 4.72 | 14/62, -5.85 [-10.24,-2.07] | 18/62, -5.37 [-10.00,-0.98] |
| `B07_vina_buried` | 279 | 34.02 | 357 | 380 | 394 | 408 | 0.3936 | 3.58 | 8/13, -0.61 [-2.32,+0.61] | 1/2, -0.12 [-0.49,+0.24] |
| `B08_vina_halogen` | 280 | 34.15 | 357 | 381 | 394 | 408 | 0.3944 | 3.57 | 8/12, -0.49 [-2.44,+0.85] | 0/0, +0.00 [+0.00,+0.00] |
| `C05_full_emp_v1` (sat) | 280 | 34.15 | 354 | 383 | 401 | 408 | 0.3946 | 3.53 | 19/23, -0.49 [-3.05,+1.71] | 23/23, +0.00 [-2.93,+3.17] |
| `C05_full_emp_v1` (unsat) | 247 | 30.12 | 337 | 372 | 392 | 408 | 0.3660 | 3.95 | 15/52, -4.51 [-8.54,-1.10] | 19/52, -4.02 [-8.29,+0.12] |
| `D01_pure_emp_v1` (sat) | 259 | 31.59 | 341 | 374 | 398 | 408 | 0.3763 | 3.84 | 31/56, -3.05 [-7.56,+1.34] | 35/56, -2.56 [-7.32,+2.44] |
| `D01_pure_emp_v1` (unsat) | 189 | 23.05 | 307 | 344 | 381 | 408 | 0.3160 | 5.01 | 16/111, -11.59 [-16.95,-6.46] | 18/109, -11.10 [-16.59,-5.73] |
| `D04_loto_no_aromatic` | 283 | 34.51 | 357 | 382 | **402** | 408 | 0.3967 | 3.52 | 19/20, -0.12 [-2.56,+2.07] | 23/20, +0.37 [-2.56,+3.54] |

## 2. PB2 `speed36` Bank (Explicit `HD` Hydrogens)

- Archive: `data/local/speed36/full` with manifest `data/local/posebusters_v2/pocket-v1-recheck/prepared_manifest.json`
- Cohort: 139 prepared targets × 5 seeds (42..46) = **695 trials**, 6,255 poses scored
- Hydrogen mode: `Explicit` (`HD` coordinates preserved verbatim)
- Invalid scores: **0** | Median empirical scoring time: **1.09 ms/bank**, **119.9 µs/pose** | Elapsed: **11.06 s**
- Targets with `unsupported_flags` (metals / missing formal charges): **51**
- **Speed39 baseline exact reproduction verified**: `A00=359/695` joint Top-1 (`51.65%`).

| Arm | Joint T1 | % | Sym T1 | vs A00 (G/L, Δ pp, 95% CI) | vs A03 (G/L, Δ pp, 95% CI) |
| --- | ---: | ---: | ---: | --- | --- |
| `A00_published` | 359 | 51.65 | 359 | 0/0, +0.00 [+0.00,+0.00] | 9/24, -2.16 [-5.61,+1.01] |
| `A01_vina_inter` | 374 | 53.81 | 374 | 40/25, +2.16 [-2.30,+6.62] | 34/34, +0.00 [-4.46,+4.32] |
| `A03_vina_sum` | 374 | 53.81 | 374 | 24/9, +2.16 [-1.01,+5.61] | 0/0, +0.00 [+0.00,+0.00] |
| `B01_vina_hbond` (sat) | 378 | 54.39 | 378 | 49/30, +2.73 [-1.58,+7.05] | 43/39, +0.58 [-3.74,+4.89] |
| `B02_vina_aromatic` | 372 | 53.53 | 372 | 34/21, +1.87 [-2.30,+6.33] | 11/13, -0.29 [-3.02,+2.16] |
| **`B03_vina_ionic`** | **390** | **56.12** | **390** | **40/9, +4.46 [+0.58,+8.78]** | **16/0, +2.30 [+0.14,+5.04]** |
| `B04_vina_torsion` | 370 | 53.24 | 370 | 29/18, +1.58 [-2.16,+5.47] | 12/16, -0.58 [-3.17,+2.01] |
| `B05_vina_elec` | 372 | 53.53 | 372 | 41/28, +1.87 [-2.16,+6.04] | 29/31, -0.29 [-3.88,+3.17] |
| **`B06_vina_hydro` (sat)** | **384** | **55.25** | **384** | **33/8, +3.60 [+0.14,+7.34]** | **10/0, +1.44 [+0.29,+2.88]** |
| `B06_vina_hydro` (unsat) | 366 | 52.66 | 371 | 57/50, +1.01 [-5.18,+7.19] | 42/50, -1.15 [-6.76,+4.32] |
| `B07_vina_buried` | 368 | 52.95 | 368 | 18/9, +1.29 [-1.29,+4.03] | 3/9, -0.86 [-2.88,+0.58] |
| **`B08_vina_halogen`** | **380** | **54.68** | **380** | **25/4, +3.02 [+0.43,+6.19]** | **6/0, +0.86 [+0.00,+2.45]** |
| `C05_full_emp_v1` (sat) | 366 | 52.66 | 366 | 49/42, +1.01 [-3.74,+5.76] | 45/53, -1.15 [-6.19,+3.88] |
| `D01_pure_emp_v1` (sat) | 333 | 47.91 | 333 | 63/89, -3.74 [-10.07,+2.45] | 58/99, -5.90 [-12.23,+0.29] |
| `D01_pure_emp_v1` (unsat) | 318 | 45.76 | 323 | 66/107, -5.90 [-13.09,+1.01] | 61/117, -8.06 [-15.25,-1.15] |

## 3. Key Scientific Findings (Exploratory, Unfitted)

1. **Hydrophobic contact saturation (`D03`) is decisively beneficial on BOTH benchmarks**:
   - `sc05`: `288` (sat) vs `236` (unsat) — **`+52` hits (`+6.34 pp`)**
   - `pb2`: `384` (sat) vs `366` (unsat) — **`+18` hits (`+2.59 pp`)**, and **`10/0` zero-loss** vs `A03_vina_sum`!
   - `D01_pure_emp_v1`: `259` vs `189` on `sc05` (**`+70` hits**) and `333` vs `318` on `pb2` (**`+15` hits**).
2. **Three individual physical terms achieved zero-loss improvements over `A03_vina_sum` on PB2**:
   - `B03_vina_ionic`: **`16/0` (`+2.30 pp`, CI `[+0.14, +5.04]`)**, total `390/695` (`+4.46 pp` vs `A00`).
   - `B06_vina_hydro` (sat): **`10/0` (`+1.44 pp`, CI `[+0.29, +2.88]`)**, total `384/695` (`+3.60 pp` vs `A00`).
   - `B08_vina_halogen`: **`6/0` (`+0.86 pp`)**, total `380/695` (`+3.02 pp` vs `A00`).
   - Caveat: these are unfitted exploratory contrasts with no multiplicity correction; must be confirmed on untouched held-out targets and the leakage-free PB2 clean subset (`120/139` targets).
3. **Why unfitted `C05_full_emp_v1` diluted Top-1**: stacking large-variance terms (`aromatic`, `elec`, saturated `hbond`) at equal unfitted trial weights (`0.35–0.6`) added ranking noise, while leaving `aromatic` out (`D04_loto_no_aromatic`) recovered Top-1 (`283` on `sc05`, `Top-9 = 402`) and Top-1 jumped `366 → 380` on `pb2_nosat`.
4. **H-bond saturation nuance**: on `sc05`, unsaturated H-bond (`B01_unsat = 286`, `C02_unsat = 287`) outperformed saturated H-bond (`278`), suggesting bifurcated polar interactions should not be excessively capped.
5. **G1 gate status**: Not yet promoted to production. Proceed to P4 offline fitting and strictly untouched held-out confirmation.
