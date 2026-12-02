# FD-008.04 Pinned Upstream Docking Comparison: FerrumDock CUDA vs AutoDock Vina 1.2.7

Status: measured 2026-12-02 on identical prepared inputs (`fixtures/pdb_complexes/`), boxes (`box.json`), scoring profiles (`vina`, `vinardo`), and seeds (`42, 43, 44`). Raw per-run data: [`fd008_upstream_manifest.json`](fd008_upstream_manifest.json) (schema `fd008-upstream-comparison-v1`).

## 1. Host tool inventory and environment

| Tool / Component | Status on host | Version / Exact Path / Provenance |
|---|---|---|
| Python `vina` (PyPI) | Installed in `uv` offline cache (not in system `/usr/bin/python3`) | `vina 1.2.7` under Python `3.12.12` (`uv run --offline --python 3.12 --no-project --with vina==1.2.7`) |
| `vina` CLI executable | Not installed | `which vina` not found |
| `gnina` | Not installed | `which gnina` not found |
| `unidock` | Not installed | `which unidock` not found |
| `nvcc` / `nsys` / `ncu` | Not installed | None on `PATH` or `/usr/local/cuda*` |
| `libnvrtc` | Present (Ollama runtime only; no toolkit headers) | `/usr/local/lib/ollama/mlx_cuda_v13/libnvrtc.so.13.0.88` |
| FerrumDock binary | Built `--release` (`rustc 1.85.1`, commit `038d093`) | `ferrumdock 0.1.0`, SHA-256 `2906034212b93fade26a30493d6f8e3baf755fafdebd9c4f3430ee2fe5d8748f` |
| GPU | Live workstation GPU | NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition (CC 12.0), driver `580.178.04` (CUDA int `13000`), `ptx_source=bundled` |
| CPU | Host workstation CPU | Intel Core i5-14600KF (`20` logical CPUs) |

## 2. Experimental protocol and comparability boundaries

- **Inputs:** All four prepared RCSB complexes (`3ptb` 9 heavy / 1 tor, `1stp` 16 heavy / 6 tor, `1hsg` 45 heavy / 14 tor, `10gs` 33 heavy / 16 tor). `vina 1.2.7` reads `receptor.pdbqt`, `ligand.pdbqt`, and `box.json`; `ferrumdock dock --backend cuda` reads `receptor.fdmol`, `ligand.fdmol`, and `box.json` (which reference the exact same PDBQT files).
- **Profiles & seeds:** Both `vina` and `vinardo` scoring profiles; predeclared seeds `42, 43, 44`; `spacing = 0.375` A; up to `9` output modes (`n_poses=9, energy_range=100.0` in Vina; `--num-modes 9` in FerrumDock).
- **RMSD definition:** Receptor-frame heavy-atom RMSD (no Kabsch alignment) against `crystal_ligand_heavy.json`. Both raw atom-order RMSD (`raw1`) and exact heavy-atom graph-automorphism minimum RMSD (`sym1`, `best_sym` over retained modes) are reported. Exact automorphism counts from `ligand.fdmol` + `ligand.pdbqt`: `3ptb = 2`, `1stp = 1`, `1hsg = 12`, `10gs = 4`.
- **Non-identical algorithmic & scoring details (explicitly disclosed):**
  1. `vina 1.2.7` uses its default `no_refine=False` (precalculated `0.375` A lookup maps during search followed by direct receptor-atom refinement/scoring of final poses) and its built-in heuristic MC step count per chain (`max_evals=0`). It was timed at `cpu=8` (all 24 complex × profile × seed combinations) and `cpu=1` (`3ptb` and `1stp` all seeds/profiles, plus seed `42` `vina` on `1hsg` and `10gs` = 14 runs).
  2. `ferrumdock dock --backend cuda` (`--optimizer opt00`) evaluates and reports final scores on the `0.375` A GPU trilinear grid (`evaluation_mode = grid`), which carries a known positive grid-vs-direct offset (`+0.13` to `+0.44` kcal/mol on docked poses; `+0.33` to `+1.13` kcal/mol intermolecular on crystal poses). To separate pose quality from score offset, each FerrumDock Top-1 pose (`MODEL 1` of `poses.pdbqt`) is also rescored in direct mode with `vina 1.2.7` (`Vina.score()`).
  3. Two FerrumDock CUDA search budgets were measured:
     - **`baseline`** (`--exhaustiveness 8 --mc-steps 16 --local-evals 128`): matches FD-009's smoke budget.
     - **`deep`** (`--exhaustiveness 16 --mc-steps 64 --local-evals 256`): 8x more MC proposals and 2x local eval cap (~16x evaluations).
  4. Each `ferrumdock dock` call is a separate OS process (one untimed warm-up run preceded measurement; `subprocess_wall_ms` includes process startup, CUDA context creation, PTX JIT, grid build, search, and output writing, while `gpu_kernel_ms` is CUDA-event time for local-opt batches and `grid_build_ms` is host-measured device grid construction). `vina` timings separate `maps_ms` and `dock_ms` inside Python.

## 3. Summary results (mean over seeds 42, 43, 44; single seed where n=1)

| Complex | Profile | Tool / Regime | n | Top-1 Score (kcal/mol) | Vina Direct Rescore | Raw Top-1 RMSD (A) | Sym Top-1 RMSD (A) | Best-of-9 Sym RMSD (A) | Top-1 <= 2 A | Top-9 <= 2 A | Grid/Maps (ms) | Kernel/Dock (ms) | Total Wall (ms) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `3ptb` | `vina` | `vina-1.2.7-cpu1` | 3 | -6.188 | — | 1.39 | 1.13 | 1.12 | 3/3 | 3/3 | 262.6 | 1537.5 | 1800.1 |
| `3ptb` | `vina` | `vina-1.2.7-cpu8` | 3 | -6.188 | — | 1.39 | 1.13 | 1.12 | 3/3 | 3/3 | 241.1 | 305.0 | 546.2 |
| `3ptb` | `vina` | `ferrumdock-cuda-baseline` | 3 | -5.532 | -5.674 | 2.28 | 1.58 | 1.58 | 2/3 | 2/3 | 142.1 | 112.1 | 477.0 |
| `3ptb` | `vina` | `ferrumdock-cuda-deep` | 3 | -5.934 | -6.066 | 1.91 | 1.10 | 1.06 | 3/3 | 3/3 | 142.2 | 1290.9 | 1655.6 |
| `3ptb` | `vinardo` | `vina-1.2.7-cpu1` | 3 | -5.828 | — | 1.09 | 1.09 | 1.09 | 3/3 | 3/3 | 224.8 | 1608.6 | 1833.3 |
| `3ptb` | `vinardo` | `vina-1.2.7-cpu8` | 3 | -5.828 | — | 1.09 | 1.09 | 1.09 | 3/3 | 3/3 | 226.3 | 310.3 | 536.6 |
| `3ptb` | `vinardo` | `ferrumdock-cuda-baseline` | 3 | -4.443 | -4.666 | 3.50 | 2.94 | 2.90 | 1/3 | 1/3 | 133.4 | 106.0 | 480.4 |
| `3ptb` | `vinardo` | `ferrumdock-cuda-deep` | 3 | -5.465 | -5.711 | 1.93 | 1.08 | 1.08 | 3/3 | 3/3 | 133.4 | 1242.5 | 1610.6 |
| `1stp` | `vina` | `vina-1.2.7-cpu1` | 3 | -8.058 | — | 0.54 | 0.54 | 0.54 | 3/3 | 3/3 | 257.8 | 8370.7 | 8628.6 |
| `1stp` | `vina` | `vina-1.2.7-cpu8` | 3 | -8.058 | — | 0.54 | 0.54 | 0.54 | 3/3 | 3/3 | 260.1 | 1567.0 | 1827.1 |
| `1stp` | `vina` | `ferrumdock-cuda-baseline` | 3 | -7.080 | -7.353 | 3.29 | 3.29 | 3.15 | 2/3 | 2/3 | 148.8 | 450.6 | 823.9 |
| `1stp` | `vina` | `ferrumdock-cuda-deep` | 3 | -7.689 | -8.019 | 0.46 | 0.46 | 0.46 | 3/3 | 3/3 | 148.7 | 5027.3 | 5412.6 |
| `1stp` | `vinardo` | `vina-1.2.7-cpu1` | 3 | -6.561 | — | 0.53 | 0.53 | 0.53 | 3/3 | 3/3 | 248.0 | 9058.8 | 9306.8 |
| `1stp` | `vinardo` | `vina-1.2.7-cpu8` | 3 | -6.561 | — | 0.53 | 0.53 | 0.53 | 3/3 | 3/3 | 249.1 | 1777.4 | 2026.5 |
| `1stp` | `vinardo` | `ferrumdock-cuda-baseline` | 3 | -6.080 | -6.518 | 0.70 | 0.70 | 0.70 | 3/3 | 3/3 | 141.1 | 423.4 | 789.2 |
| `1stp` | `vinardo` | `ferrumdock-cuda-deep` | 3 | -6.095 | -6.540 | 0.30 | 0.30 | 0.30 | 3/3 | 3/3 | 141.1 | 4708.8 | 5085.4 |
| `1hsg` | `vina` | `vina-1.2.7-cpu1` | 1 | -11.583 | — | 0.50 | 0.50 | 0.50 | 1/1 | 1/1 | 332.7 | 113562.7 | 113895.4 |
| `1hsg` | `vina` | `vina-1.2.7-cpu8` | 3 | -11.555 | — | 0.49 | 0.49 | 0.49 | 3/3 | 3/3 | 298.6 | 23598.0 | 23896.5 |
| `1hsg` | `vina` | `ferrumdock-cuda-baseline` | 3 | -9.226 | -9.521 | 3.95 | 3.93 | 3.46 | 1/3 | 1/3 | 144.5 | 3453.8 | 3819.8 |
| `1hsg` | `vina` | `ferrumdock-cuda-deep` | 3 | -10.680 | -10.966 | 2.62 | 2.33 | 1.32 | 2/3 | 2/3 | 144.5 | 40380.1 | 40756.8 |
| `1hsg` | `vinardo` | `vina-1.2.7-cpu8` | 3 | -9.048 | — | 0.41 | 0.41 | 0.41 | 3/3 | 3/3 | 280.7 | 26952.0 | 27232.7 |
| `1hsg` | `vinardo` | `ferrumdock-cuda-baseline` | 3 | -6.062 | -6.362 | 10.34 | 10.32 | 7.95 | 0/3 | 0/3 | 136.5 | 3449.2 | 3808.7 |
| `1hsg` | `vinardo` | `ferrumdock-cuda-deep` | 3 | -7.658 | -7.976 | 5.26 | 5.18 | 3.62 | 1/3 | 1/3 | 136.4 | 34268.3 | 34634.4 |
| `10gs` | `vina` | `vina-1.2.7-cpu1` | 1 | -7.566 | — | 5.72 | 5.65 | 2.53 | 0/1 | 0/1 | 270.3 | 53386.2 | 53656.5 |
| `10gs` | `vina` | `vina-1.2.7-cpu8` | 3 | -7.408 | — | 3.70 | 3.66 | 1.84 | 0/3 | 2/3 | 287.8 | 10292.7 | 10580.5 |
| `10gs` | `vina` | `ferrumdock-cuda-baseline` | 3 | -5.989 | -6.212 | 8.06 | 8.03 | 5.56 | 0/3 | 0/3 | 240.6 | 1827.7 | 2296.7 |
| `10gs` | `vina` | `ferrumdock-cuda-deep` | 3 | -7.347 | -7.598 | 4.23 | 4.20 | 3.74 | 0/3 | 0/3 | 240.6 | 22838.9 | 23317.3 |
| `10gs` | `vinardo` | `vina-1.2.7-cpu8` | 3 | -6.688 | — | 4.41 | 4.36 | 2.57 | 1/3 | 2/3 | 281.3 | 10555.6 | 10836.8 |
| `10gs` | `vinardo` | `ferrumdock-cuda-baseline` | 3 | -4.924 | -5.173 | 5.73 | 5.70 | 4.58 | 0/3 | 0/3 | 232.9 | 1708.8 | 2165.6 |
| `10gs` | `vinardo` | `ferrumdock-cuda-deep` | 3 | -5.502 | -5.756 | 3.11 | 2.99 | 2.87 | 1/3 | 1/3 | 232.8 | 18755.3 | 19223.3 |

## 4. Aggregate totals and findings

Across all 24 `(complex, profile, seed)` cells:
- **`vina-1.2.7-cpu8`:** `19/24` Top-1 <= 2.0 A (`3ptb` 6/6, `1stp` 6/6, `1hsg` 6/6, `10gs` 1/6) and `22/24` Top-9 <= 2.0 A.
- **`ferrumdock-cuda-baseline` (`8x16x128`):** `9/24` Top-1 <= 2.0 A (`3ptb` 3/6, `1stp` 5/6, `1hsg` 1/6, `10gs` 0/6) and `9/24` Top-9 <= 2.0 A.
- **`ferrumdock-cuda-deep` (`16x64x256`):** `16/24` Top-1 <= 2.0 A (`3ptb` 6/6, `1stp` 6/6, `1hsg` 3/6, `10gs` 1/6) and `16/24` Top-9 <= 2.0 A.

Key takeaways:
1. **Search-budget sufficiency & pose accuracy:** `baseline` (`8` chains × `16` MC steps) severely under-samples flexible ligands (`1hsg` 14 torsions, `10gs` 16 torsions) and even misses 3/6 seeds on `3ptb`. Increasing the budget to `deep` (`16` × `64` × `256`) matches `vina 1.2.7` accuracy on `3ptb` (`1.08-1.10` A vs `1.09-1.13` A) and `1stp` (`0.30-0.46` A vs `0.53-0.54` A), and finds sub-1 A poses on `1hsg` in 3/6 runs (`0.43-0.86` A), while `10gs` remains hard for both tools (`1/6` Top-1 <= 2.0 A for both).
2. **Symmetry-aware RMSD prevents false failures:** On `3ptb` (`2` phenyl automorphisms), raw atom-order RMSD (`1.91` A on `ferrumdock-cuda-deep` `vina`) overstates error by ~0.8 A relative to symmetry-corrected RMSD (`1.10` A), which matches `vina 1.2.7` (`1.13` A).
3. **Single-complex GPU utilization bottleneck:** While `ferrumdock-cuda-baseline` runs in `0.48-3.82 s` (3.8x–29.8x faster than `vina-1.2.7-cpu1` across the four complexes, and 1.1x–7.2x faster than `vina-1.2.7-cpu8`), raising single-complex search effort to `deep` pushes `1hsg` wall time to `34.6-40.8 s` (`2.8x` faster than `vina-1.2.7-cpu1` `113.9 s`, but **1.3x–1.7x slower than `vina-1.2.7-cpu8`** `23.9-27.2 s`). Reason: `ferrumdock dock` dispatches one kernel per MC step with batch size equal to `exhaustiveness` (`16` poses on a 188-SM RTX PRO 6000 Blackwell, leaving most SMs idle while each thread runs a serial 49-atom/786-intra-pair BFGS loop). Saturating the GPU requires multi-ligand / multi-chain cross-complex kernel batching (`FD-010` follow-up) rather than single-complex `16`-pose launches.
4. **Score-bias separation:** When rescored in direct mode by `vina 1.2.7`, `ferrumdock-cuda-deep` Top-1 poses recover the direct-mode scale (e.g. `3ptb` `-6.066` vs Vina `-6.188`, `1stp` `-8.019` vs `-8.058`, `1hsg` seed 43 `-11.537` vs `-11.535`), confirming that the `+0.13` to `+0.44` kcal/mol gap in `ferrumdock dock` scores is the `0.375` A trilinear grid offset rather than a force-field mismatch.
