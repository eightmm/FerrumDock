# Head-to-Head Docking Benchmark: FerrumDock vs Uni-Dock v1.2.0 (Blackwell RTX PRO 6000)

**Measured:** 2026-12-03 09:50:46 UTC  
**FerrumDock revision:** `main` @ `890fb4d` (`890fb4d6b53b26a6cf947a0d4053de5cd7c6d601`), release binary SHA-256 `43b1a7ac2301d2fdb2bbbdf5dc08832fe6227618dfec915368788acc38d1257d`  
**Baseline engine:** `Uni-Dock v1.2.0` (`/home/jaemin/.local/share/mamba/envs/unidock/bin/unidock`)  
**Scope:** All 4 pinned real-PDB complexes (`3ptb`, `1stp`, `10gs`, `1hsg`) × 3 predeclared seeds (`42, 43, 44`), Vina scoring at `0.375 Å` spacing, plus GPU multi-seed & 16-task batch throughput comparison. All seeds and any failures are included in every denominator.

## 1. Hardware, Software & Provenance

| Component | Version / Provenance |
|---|---|
| GPU | `NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition, 580.178.04, 97887 MiB, 12.0` (CUDA Version: 13.0) |
| CPU | `Intel(R) Core(TM) i5-14600KF` (20 logical CPUs) |
| OS / Kernel | `Linux-7.0.0-44-generic-x86_64-with-glibc2.39` |
| FerrumDock | `0.1.0` (`main` @ `890fb4d`, `rustc 1.85.1 (4eb161250 2025-03-15)`, `--release --locked --offline`, Rust PTX `rust-bundled`) |
| Uni-Dock | `Uni-Dock v1.2.0` (mamba env `unidock`) |
| RMSD / Evaluation | `RDKit 2026.03.1 (Python 3.14.7)` (`rdkit.Chem.rdMolAlign.CalcRMS`, in-place receptor frame, no Kabsch alignment) |
| GPU serialization | Every GPU execution (`unidock --gpu_batch` and `ferrumdock --backend cuda`) wrapped in `flock /tmp/fd-gpu-bench.lock` with `time.perf_counter()` measured **inside** the lock (excluding lock wait) |

### Pinned Real-PDB Benchmark Complexes

| Complex | Ligand | Heavy Atoms | PDBQT Atoms | Active Torsions | Graph Automorphisms | FerrumDock `auto` (`dof-scaled-v1`) |
|---|---|---:|---:|---:|---:|---|
| `3ptb` (`3PTB`) | BEN (benzamidine) | 9 | 12 | 1 | 2 | `mc_steps=45`, `local_evals=128` |
| `1stp` (`1STP`) | BTN (biotin) | 16 | 19 | 6 | 1 | `mc_steps=112`, `local_evals=192` |
| `10gs` (`10GS`) | VWW (glutathione analog) | 33 | 39 | 16 | 4 | `mc_steps=249`, `local_evals=352` |
| `1hsg` (`1HSG`) | MK1 (indinavir) | 45 | 49 | 14 | 12 | `mc_steps=237`, `local_evals=320` |

## 2. Critical Uni-Dock v1.2.0 CLI Discovery (`--ligand` vs `--gpu_batch`, `exh=8` vs `--search_mode balance`)

Live testing on `Uni-Dock v1.2.0` revealed two CLI semantics that strongly affect fair benchmarking:
1. **`--ligand <file>` executes on CPU (legacy Vina multithreaded path), NOT GPU.** Only `--gpu_batch <file...> --dir <out>` dispatches CUDA kernels (`Set GPU device id to 0`, `Time spend on GPU is ... ms`). We benchmark **both** `--gpu_batch` (true GPU) and `--ligand --cpu 8` (CPU baseline) and label them explicitly.
2. **`--exhaustiveness 8` without `--search_mode` vs `--search_mode balance`:** Under `--gpu_batch --exhaustiveness 8`, Uni-Dock retains AutoDock Vina's legacy `max_step=0` heuristic (thousands of serial MC steps across only 8 chains), leaving a 188-SM Blackwell GPU severely underutilized (`10gs` ~71.5–76.9 s, `1hsg` ~134.1–210.6 s per seed). Under `--search_mode balance`, Uni-Dock switches to its GPU-native wide-shallow schedule (`Exhaustiveness: 384`, heuristic short chains), completing `1hsg` in `4.9–5.3 s` total wall time (`0.82–1.18 s` GPU kernel + CPU grid build). Both modes are reported in full.

## 3. Single-Complex Summary (4 Complexes × 3 Seeds = 12 Runs per Regime)

Success criterion: `success@2.0 Å` = strict `< 2.0 Å` receptor-frame heavy-atom RMSD against `crystal_ligand_heavy.json`. All 12 `(complex, seed)` runs are included in every denominator.

| Regime | Completed | Mean Top-1 Score (kcal/mol) | Mean Top-1 Direct RMSD (Å) | Mean Top-1 RDKit Sym RMSD (Å) | Mean Best-of-9 Sym RMSD (Å) | Top-1 Direct < 2.0 Å | Top-1 Sym < 2.0 Å | Best-of-9 Sym < 2.0 Å | Total Wall (s) | Mean Wall / Task (s) | Throughput (tasks/s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Uni-Dock v1.2.0 GPU (`--gpu_batch`, `exh=8`) | 12/12 | -8.415 | 1.64 | 1.44 | 0.94 | 9/12 | 9/12 | 9/12 | 820.96 | 68.41 | 0.015 |
| Uni-Dock v1.2.0 GPU (`--gpu_batch`, `balance`, `exh=384`) | 12/12 | -7.966 | 3.25 | 2.94 | 1.30 | 7/12 | 7/12 | 9/12 | 54.86 | 4.57 | 0.219 |
| Uni-Dock v1.2.0 CPU (`--ligand`, `exh=8`, `--cpu 8`) | 12/12 | -8.400 | 1.94 | 1.63 | 0.61 | 10/12 | 10/12 | 12/12 | 150.87 | 12.57 | 0.080 |
| FerrumDock CPU-8 (`--cpu-threads 8`, `exh=8`, `auto`) | 12/12 | -7.815 | 1.82 | 1.44 | 1.20 | 8/12 | 8/12 | 9/12 | 208.05 | 17.34 | 0.058 |
| FerrumDock CPU-20 (`--cpu-threads 20`, `exh=8`, `auto`) | 12/12 | -7.815 | 1.82 | 1.44 | 1.20 | 8/12 | 8/12 | 9/12 | 189.10 | 15.76 | 0.063 |
| FerrumDock CUDA `--resident-mc` (`exh=8`, `auto`) | 12/12 | -7.660 | 2.16 | 1.66 | 1.65 | 9/12 | 9/12 | 9/12 | 162.59 | 13.55 | 0.074 |

## 4. Per-Complex Summary (Mean over Seeds 42, 43, 44; n = 3 per Row)

| Complex | Regime | n | Top-1 Score (kcal/mol) | Top-1 Direct RMSD (Å) | Top-1 RDKit Sym RMSD (Å) | Best-of-9 Sym RMSD (Å) | Top-1 Sym < 2.0 Å | Mean Wall (ms) | Mean GPU/Kernel (ms) | Throughput (tasks/s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `3ptb` | Uni-Dock v1.2.0 GPU (`--gpu_batch`, `exh=8`) | 3/3 | -6.195 | 1.13 | 0.36 | 0.36 | 3/3 | 3495.0 | 2626.9 | 0.286 |
| `3ptb` | Uni-Dock v1.2.0 GPU (`--gpu_batch`, `balance`, `exh=384`) | 3/3 | -6.189 | 1.39 | 0.37 | 0.21 | 3/3 | 5561.2 | 57.8 | 0.180 |
| `3ptb` | Uni-Dock v1.2.0 CPU (`--ligand`, `exh=8`, `--cpu 8`) | 3/3 | -6.191 | 1.39 | 0.37 | 0.36 | 3/3 | 698.3 | — | 1.432 |
| `3ptb` | FerrumDock CPU-8 (`--cpu-threads 8`, `exh=8`, `auto`) | 3/3 | -5.569 | 2.38 | 1.29 | 1.28 | 2/3 | 2085.1 | — | 0.480 |
| `3ptb` | FerrumDock CPU-20 (`--cpu-threads 20`, `exh=8`, `auto`) | 3/3 | -5.569 | 2.38 | 1.29 | 1.28 | 2/3 | 2338.6 | — | 0.428 |
| `3ptb` | FerrumDock CUDA `--resident-mc` (`exh=8`, `auto`) | 3/3 | -5.894 | 1.80 | 0.28 | 0.28 | 3/3 | 666.7 | 124.7 | 1.500 |
| `1stp` | Uni-Dock v1.2.0 GPU (`--gpu_batch`, `exh=8`) | 3/3 | -8.075 | 0.33 | 0.33 | 0.33 | 3/3 | 11726.9 | 10836.9 | 0.085 |
| `1stp` | Uni-Dock v1.2.0 GPU (`--gpu_batch`, `balance`, `exh=384`) | 3/3 | -7.937 | 0.60 | 0.49 | 0.49 | 3/3 | 2894.2 | 87.4 | 0.346 |
| `1stp` | Uni-Dock v1.2.0 CPU (`--ligand`, `exh=8`, `--cpu 8`) | 3/3 | -7.953 | 0.55 | 0.46 | 0.46 | 3/3 | 2626.4 | — | 0.381 |
| `1stp` | FerrumDock CPU-8 (`--cpu-threads 8`, `exh=8`, `auto`) | 3/3 | -7.645 | 0.71 | 0.62 | 0.62 | 3/3 | 3660.5 | — | 0.273 |
| `1stp` | FerrumDock CPU-20 (`--cpu-threads 20`, `exh=8`, `auto`) | 3/3 | -7.645 | 0.71 | 0.62 | 0.62 | 3/3 | 7246.0 | — | 0.138 |
| `1stp` | FerrumDock CUDA `--resident-mc` (`exh=8`, `auto`) | 3/3 | -7.707 | 0.99 | 0.70 | 0.70 | 3/3 | 2053.4 | 1488.7 | 0.487 |
| `10gs` | Uni-Dock v1.2.0 GPU (`--gpu_batch`, `exh=8`) | 3/3 | -7.825 | 4.65 | 4.60 | 2.60 | 0/3 | 74323.8 | 72776.8 | 0.013 |
| `10gs` | Uni-Dock v1.2.0 GPU (`--gpu_batch`, `balance`, `exh=384`) | 3/3 | -7.274 | 5.48 | 5.44 | 3.17 | 0/3 | 4789.2 | 532.8 | 0.209 |
| `10gs` | Uni-Dock v1.2.0 CPU (`--ligand`, `exh=8`, `--cpu 8`) | 3/3 | -7.727 | 5.30 | 5.18 | 1.10 | 1/3 | 16622.4 | — | 0.060 |
| `10gs` | FerrumDock CPU-8 (`--cpu-threads 8`, `exh=8`, `auto`) | 3/3 | -7.166 | 3.12 | 3.10 | 2.16 | 0/3 | 40652.0 | — | 0.025 |
| `10gs` | FerrumDock CPU-20 (`--cpu-threads 20`, `exh=8`, `auto`) | 3/3 | -7.166 | 3.12 | 3.10 | 2.16 | 0/3 | 30941.4 | — | 0.032 |
| `10gs` | FerrumDock CUDA `--resident-mc` (`exh=8`, `auto`) | 3/3 | -6.336 | 4.19 | 3.99 | 3.94 | 1/3 | 22343.8 | 21600.9 | 0.045 |
| `1hsg` | Uni-Dock v1.2.0 GPU (`--gpu_batch`, `exh=8`) | 3/3 | -11.566 | 0.47 | 0.47 | 0.47 | 3/3 | 184108.5 | 181370.3 | 0.005 |
| `1hsg` | Uni-Dock v1.2.0 GPU (`--gpu_batch`, `balance`, `exh=384`) | 3/3 | -10.465 | 5.51 | 5.45 | 1.33 | 1/3 | 5043.1 | 952.7 | 0.198 |
| `1hsg` | Uni-Dock v1.2.0 CPU (`--ligand`, `exh=8`, `--cpu 8`) | 3/3 | -11.728 | 0.50 | 0.50 | 0.50 | 3/3 | 30344.4 | — | 0.033 |
| `1hsg` | FerrumDock CPU-8 (`--cpu-threads 8`, `exh=8`, `auto`) | 3/3 | -10.880 | 1.05 | 0.77 | 0.77 | 3/3 | 22951.3 | — | 0.044 |
| `1hsg` | FerrumDock CPU-20 (`--cpu-threads 20`, `exh=8`, `auto`) | 3/3 | -10.880 | 1.05 | 0.77 | 0.77 | 3/3 | 22506.1 | — | 0.044 |
| `1hsg` | FerrumDock CUDA `--resident-mc` (`exh=8`, `auto`) | 3/3 | -10.702 | 1.67 | 1.67 | 1.67 | 2/3 | 29133.6 | 28531.1 | 0.034 |

## 5. Complete Per-Seed Results (All 4 Complexes × 3 Seeds × 6 Regimes = 72 Runs)

`RDKit Sym (term=T)` is default `rdMolAlign.CalcRMS(prb, ref, symmetrizeConjugatedTerminalGroups=True)`; `RDKit Sym (term=F)` sets `symmetrizeConjugatedTerminalGroups=False` (relevant to `3ptb` benzamidine amidine nitrogens `-C(=NH)NH2`).

### `3ptb` (3PTB — BEN (benzamidine), 9 heavy atoms, 1 active torsions)

| Regime | Seed | Status | Top-1 Score (kcal/mol) | Direct RMSD (Å) | RDKit Sym RMSD (term=T, Å) | RDKit Sym RMSD (term=F, Å) | Best-of-9 Sym (Å) | < 2.0 Å (Sym) | Wall (ms) | Internal / GPU (ms) |
|---|---:|---|---:|---:|---:|---:|---:|---|---:|---:|
| Uni-Dock v1.2.0 GPU (`--gpu_batch`, `exh=8`) | 42 | ok | -6.191 | 1.126 | 0.362 | 1.126 | 0.362 | YES | 3482.6 | gpu=2600.0 |
| Uni-Dock v1.2.0 GPU (`--gpu_batch`, `exh=8`) | 43 | ok | -6.197 | 1.125 | 0.355 | 1.125 | 0.355 | YES | 3547.8 | gpu=2626.9 |
| Uni-Dock v1.2.0 GPU (`--gpu_batch`, `exh=8`) | 44 | ok | -6.197 | 1.130 | 0.375 | 1.130 | 0.359 | YES | 3454.6 | gpu=2653.7 |
| Uni-Dock v1.2.0 GPU (`--gpu_batch`, `balance`, `exh=384`) | 42 | ok | -6.186 | 1.126 | 0.356 | 1.126 | 0.227 | YES | 6711.0 | gpu=46.6 |
| Uni-Dock v1.2.0 GPU (`--gpu_batch`, `balance`, `exh=384`) | 43 | ok | -6.187 | 1.130 | 0.377 | 1.130 | 0.229 | YES | 4778.7 | gpu=54.8 |
| Uni-Dock v1.2.0 GPU (`--gpu_batch`, `balance`, `exh=384`) | 44 | ok | -6.193 | 1.914 | 0.366 | 1.127 | 0.177 | YES | 5193.9 | gpu=72.0 |
| Uni-Dock v1.2.0 CPU (`--ligand`, `exh=8`, `--cpu 8`) | 42 | ok | -6.199 | 1.914 | 0.369 | 1.129 | 0.369 | YES | 762.8 | — |
| Uni-Dock v1.2.0 CPU (`--ligand`, `exh=8`, `--cpu 8`) | 43 | ok | -6.195 | 1.140 | 0.405 | 1.140 | 0.380 | YES | 742.4 | — |
| Uni-Dock v1.2.0 CPU (`--ligand`, `exh=8`, `--cpu 8`) | 44 | ok | -6.178 | 1.119 | 0.330 | 1.119 | 0.330 | YES | 589.7 | — |
| FerrumDock CPU-8 (`--cpu-threads 8`, `exh=8`, `auto`) | 42 | ok | -5.934 | 1.912 | 0.269 | 1.102 | 0.269 | YES | 2296.4 | grid=303.3, search=1983.5 |
| FerrumDock CPU-8 (`--cpu-threads 8`, `exh=8`, `auto`) | 43 | ok | -5.934 | 1.912 | 0.270 | 1.102 | 0.270 | YES | 2343.5 | grid=438.2, search=1895.5 |
| FerrumDock CPU-8 (`--cpu-threads 8`, `exh=8`, `auto`) | 44 | ok | -4.838 | 3.327 | 3.327 | 3.327 | 3.296 | no | 1615.5 | grid=311.4, search=1295.9 |
| FerrumDock CPU-20 (`--cpu-threads 20`, `exh=8`, `auto`) | 42 | ok | -5.934 | 1.912 | 0.269 | 1.102 | 0.269 | YES | 2056.2 | grid=290.6, search=1752.1 |
| FerrumDock CPU-20 (`--cpu-threads 20`, `exh=8`, `auto`) | 43 | ok | -5.934 | 1.912 | 0.270 | 1.102 | 0.270 | YES | 2585.4 | grid=356.5, search=2215.3 |
| FerrumDock CPU-20 (`--cpu-threads 20`, `exh=8`, `auto`) | 44 | ok | -4.838 | 3.327 | 3.327 | 3.327 | 3.296 | no | 2374.2 | grid=287.7, search=2076.5 |
| FerrumDock CUDA `--resident-mc` (`exh=8`, `auto`) | 42 | ok | -5.934 | 1.912 | 0.269 | 1.102 | 0.269 | YES | 677.6 | grid=169.3, kern=124.5 |
| FerrumDock CUDA `--resident-mc` (`exh=8`, `auto`) | 43 | ok | -5.934 | 1.912 | 0.269 | 1.102 | 0.269 | YES | 677.5 | grid=169.8, kern=127.2 |
| FerrumDock CUDA `--resident-mc` (`exh=8`, `auto`) | 44 | ok | -5.813 | 1.590 | 0.299 | 0.299 | 0.299 | YES | 645.0 | grid=170.3, kern=122.4 |

### `1stp` (1STP — BTN (biotin), 16 heavy atoms, 6 active torsions)

| Regime | Seed | Status | Top-1 Score (kcal/mol) | Direct RMSD (Å) | RDKit Sym RMSD (term=T, Å) | RDKit Sym RMSD (term=F, Å) | Best-of-9 Sym (Å) | < 2.0 Å (Sym) | Wall (ms) | Internal / GPU (ms) |
|---|---:|---|---:|---:|---:|---:|---:|---|---:|---:|
| Uni-Dock v1.2.0 GPU (`--gpu_batch`, `exh=8`) | 42 | ok | -8.078 | 0.323 | 0.323 | 0.323 | 0.323 | YES | 12657.9 | gpu=11785.4 |
| Uni-Dock v1.2.0 GPU (`--gpu_batch`, `exh=8`) | 43 | ok | -8.091 | 0.349 | 0.349 | 0.349 | 0.349 | YES | 11545.3 | gpu=10642.2 |
| Uni-Dock v1.2.0 GPU (`--gpu_batch`, `exh=8`) | 44 | ok | -8.056 | 0.321 | 0.321 | 0.321 | 0.321 | YES | 10977.6 | gpu=10083.0 |
| Uni-Dock v1.2.0 GPU (`--gpu_batch`, `balance`, `exh=384`) | 42 | ok | -7.834 | 0.458 | 0.458 | 0.458 | 0.458 | YES | 3816.7 | gpu=100.2 |
| Uni-Dock v1.2.0 GPU (`--gpu_batch`, `balance`, `exh=384`) | 43 | ok | -7.986 | 0.959 | 0.630 | 0.959 | 0.630 | YES | 2903.6 | gpu=80.5 |
| Uni-Dock v1.2.0 GPU (`--gpu_batch`, `balance`, `exh=384`) | 44 | ok | -7.991 | 0.376 | 0.376 | 0.376 | 0.376 | YES | 1962.3 | gpu=81.3 |
| Uni-Dock v1.2.0 CPU (`--ligand`, `exh=8`, `--cpu 8`) | 42 | ok | -8.088 | 0.352 | 0.352 | 0.352 | 0.352 | YES | 2453.2 | — |
| Uni-Dock v1.2.0 CPU (`--ligand`, `exh=8`, `--cpu 8`) | 43 | ok | -8.108 | 0.311 | 0.311 | 0.311 | 0.311 | YES | 2720.7 | — |
| Uni-Dock v1.2.0 CPU (`--ligand`, `exh=8`, `--cpu 8`) | 44 | ok | -7.663 | 0.985 | 0.709 | 0.985 | 0.709 | YES | 2705.3 | — |
| FerrumDock CPU-8 (`--cpu-threads 8`, `exh=8`, `auto`) | 42 | ok | -7.710 | 0.984 | 0.691 | 0.984 | 0.691 | YES | 3726.8 | grid=317.3, search=3401.1 |
| FerrumDock CPU-8 (`--cpu-threads 8`, `exh=8`, `auto`) | 43 | ok | -7.613 | 0.579 | 0.579 | 0.579 | 0.579 | YES | 3706.8 | grid=274.4, search=3424.7 |
| FerrumDock CPU-8 (`--cpu-threads 8`, `exh=8`, `auto`) | 44 | ok | -7.613 | 0.579 | 0.579 | 0.579 | 0.579 | YES | 3547.9 | grid=271.6, search=3269.2 |
| FerrumDock CPU-20 (`--cpu-threads 20`, `exh=8`, `auto`) | 42 | ok | -7.710 | 0.984 | 0.691 | 0.984 | 0.691 | YES | 7482.9 | grid=284.6, search=7189.2 |
| FerrumDock CPU-20 (`--cpu-threads 20`, `exh=8`, `auto`) | 43 | ok | -7.613 | 0.579 | 0.579 | 0.579 | 0.579 | YES | 7813.2 | grid=435.4, search=7365.0 |
| FerrumDock CPU-20 (`--cpu-threads 20`, `exh=8`, `auto`) | 44 | ok | -7.613 | 0.579 | 0.579 | 0.579 | 0.579 | YES | 6442.0 | grid=342.2, search=6086.5 |
| FerrumDock CUDA `--resident-mc` (`exh=8`, `auto`) | 42 | ok | -7.711 | 0.985 | 0.692 | 0.985 | 0.692 | YES | 2033.0 | grid=180.7, kern=1472.6 |
| FerrumDock CUDA `--resident-mc` (`exh=8`, `auto`) | 43 | ok | -7.711 | 0.984 | 0.691 | 0.984 | 0.691 | YES | 2136.8 | grid=171.8, kern=1478.8 |
| FerrumDock CUDA `--resident-mc` (`exh=8`, `auto`) | 44 | ok | -7.700 | 1.006 | 0.726 | 1.006 | 0.726 | YES | 1990.3 | grid=173.4, kern=1514.9 |

### `10gs` (10GS — VWW (glutathione analog), 33 heavy atoms, 16 active torsions)

| Regime | Seed | Status | Top-1 Score (kcal/mol) | Direct RMSD (Å) | RDKit Sym RMSD (term=T, Å) | RDKit Sym RMSD (term=F, Å) | Best-of-9 Sym (Å) | < 2.0 Å (Sym) | Wall (ms) | Internal / GPU (ms) |
|---|---:|---|---:|---:|---:|---:|---:|---|---:|---:|
| Uni-Dock v1.2.0 GPU (`--gpu_batch`, `exh=8`) | 42 | ok | -7.556 | 3.185 | 3.155 | 3.185 | 2.773 | no | 74562.5 | gpu=73086.6 |
| Uni-Dock v1.2.0 GPU (`--gpu_batch`, `exh=8`) | 43 | ok | -7.629 | 3.151 | 3.083 | 3.115 | 2.667 | no | 76905.7 | gpu=75352.6 |
| Uni-Dock v1.2.0 GPU (`--gpu_batch`, `exh=8`) | 44 | ok | -8.290 | 7.614 | 7.564 | 7.568 | 2.361 | no | 71503.2 | gpu=69891.2 |
| Uni-Dock v1.2.0 GPU (`--gpu_batch`, `balance`, `exh=384`) | 42 | ok | -7.509 | 7.837 | 7.776 | 7.795 | 2.437 | no | 4399.0 | gpu=534.1 |
| Uni-Dock v1.2.0 GPU (`--gpu_batch`, `balance`, `exh=384`) | 43 | ok | -6.732 | 4.491 | 4.445 | 4.491 | 4.263 | no | 3479.2 | gpu=534.7 |
| Uni-Dock v1.2.0 GPU (`--gpu_batch`, `balance`, `exh=384`) | 44 | ok | -7.581 | 4.109 | 4.093 | 4.104 | 2.802 | no | 6489.5 | gpu=529.7 |
| Uni-Dock v1.2.0 CPU (`--ligand`, `exh=8`, `--cpu 8`) | 42 | ok | -7.943 | 7.467 | 7.431 | 7.435 | 1.371 | no | 17294.0 | — |
| Uni-Dock v1.2.0 CPU (`--ligand`, `exh=8`, `--cpu 8`) | 43 | ok | -7.545 | 1.062 | 0.725 | 0.725 | 0.725 | YES | 16242.3 | — |
| Uni-Dock v1.2.0 CPU (`--ligand`, `exh=8`, `--cpu 8`) | 44 | ok | -7.692 | 7.382 | 7.373 | 7.382 | 1.215 | no | 16330.8 | — |
| FerrumDock CPU-8 (`--cpu-threads 8`, `exh=8`, `auto`) | 42 | ok | -6.917 | 3.949 | 3.949 | 3.949 | 1.608 | no | 53331.3 | grid=254.9, search=53055.5 |
| FerrumDock CPU-8 (`--cpu-threads 8`, `exh=8`, `auto`) | 43 | ok | -7.256 | 2.550 | 2.550 | 2.550 | 2.077 | no | 43963.0 | grid=551.3, search=43396.7 |
| FerrumDock CPU-8 (`--cpu-threads 8`, `exh=8`, `auto`) | 44 | ok | -7.326 | 2.862 | 2.791 | 2.791 | 2.791 | no | 24661.9 | grid=265.3, search=24384.4 |
| FerrumDock CPU-20 (`--cpu-threads 20`, `exh=8`, `auto`) | 42 | ok | -6.917 | 3.949 | 3.949 | 3.949 | 1.608 | no | 34739.1 | grid=240.3, search=34482.1 |
| FerrumDock CPU-20 (`--cpu-threads 20`, `exh=8`, `auto`) | 43 | ok | -7.256 | 2.550 | 2.550 | 2.550 | 2.077 | no | 32030.4 | grid=233.3, search=31784.5 |
| FerrumDock CPU-20 (`--cpu-threads 20`, `exh=8`, `auto`) | 44 | ok | -7.326 | 2.862 | 2.791 | 2.791 | 2.791 | no | 26054.6 | grid=228.4, search=25816.0 |
| FerrumDock CUDA `--resident-mc` (`exh=8`, `auto`) | 42 | ok | -6.446 | 5.517 | 5.475 | 5.484 | 5.455 | no | 22489.6 | grid=268.6, kern=21643.5 |
| FerrumDock CUDA `--resident-mc` (`exh=8`, `auto`) | 43 | ok | -6.574 | 1.482 | 0.971 | 0.971 | 0.971 | YES | 22326.7 | grid=268.1, kern=21572.3 |
| FerrumDock CUDA `--resident-mc` (`exh=8`, `auto`) | 44 | ok | -5.989 | 5.557 | 5.538 | 5.557 | 5.398 | no | 22215.0 | grid=269.0, kern=21586.9 |

### `1hsg` (1HSG — MK1 (indinavir), 45 heavy atoms, 14 active torsions)

| Regime | Seed | Status | Top-1 Score (kcal/mol) | Direct RMSD (Å) | RDKit Sym RMSD (term=T, Å) | RDKit Sym RMSD (term=F, Å) | Best-of-9 Sym (Å) | < 2.0 Å (Sym) | Wall (ms) | Internal / GPU (ms) |
|---|---:|---|---:|---:|---:|---:|---:|---|---:|---:|
| Uni-Dock v1.2.0 GPU (`--gpu_batch`, `exh=8`) | 42 | ok | -11.585 | 0.500 | 0.500 | 0.500 | 0.500 | YES | 134056.2 | gpu=131766.2 |
| Uni-Dock v1.2.0 GPU (`--gpu_batch`, `exh=8`) | 43 | ok | -11.570 | 0.505 | 0.505 | 0.505 | 0.505 | YES | 207667.5 | gpu=205422.1 |
| Uni-Dock v1.2.0 GPU (`--gpu_batch`, `exh=8`) | 44 | ok | -11.544 | 0.410 | 0.410 | 0.410 | 0.410 | YES | 210601.8 | gpu=206922.6 |
| Uni-Dock v1.2.0 GPU (`--gpu_batch`, `balance`, `exh=384`) | 42 | ok | -10.296 | 10.667 | 10.638 | 10.638 | 1.391 | no | 4921.7 | gpu=1176.1 |
| Uni-Dock v1.2.0 GPU (`--gpu_batch`, `balance`, `exh=384`) | 43 | ok | -10.392 | 4.246 | 4.217 | 4.217 | 1.108 | no | 5284.1 | gpu=857.9 |
| Uni-Dock v1.2.0 GPU (`--gpu_batch`, `balance`, `exh=384`) | 44 | ok | -10.706 | 1.632 | 1.500 | 1.500 | 1.500 | YES | 4923.6 | gpu=824.1 |
| Uni-Dock v1.2.0 CPU (`--ligand`, `exh=8`, `--cpu 8`) | 42 | ok | -11.723 | 0.493 | 0.493 | 0.493 | 0.493 | YES | 43168.6 | — |
| Uni-Dock v1.2.0 CPU (`--ligand`, `exh=8`, `--cpu 8`) | 43 | ok | -11.667 | 0.516 | 0.516 | 0.516 | 0.516 | YES | 31442.5 | — |
| Uni-Dock v1.2.0 CPU (`--ligand`, `exh=8`, `--cpu 8`) | 44 | ok | -11.795 | 0.491 | 0.491 | 0.491 | 0.491 | YES | 16422.0 | — |
| FerrumDock CPU-8 (`--cpu-threads 8`, `exh=8`, `auto`) | 42 | ok | -11.044 | 1.049 | 0.432 | 0.432 | 0.432 | YES | 17794.3 | grid=258.1, search=17527.9 |
| FerrumDock CPU-8 (`--cpu-threads 8`, `exh=8`, `auto`) | 43 | ok | -10.565 | 1.701 | 1.465 | 1.465 | 1.465 | YES | 31493.3 | grid=350.7, search=31131.4 |
| FerrumDock CPU-8 (`--cpu-threads 8`, `exh=8`, `auto`) | 44 | ok | -11.031 | 0.400 | 0.400 | 0.400 | 0.400 | YES | 19566.4 | grid=433.1, search=19118.4 |
| FerrumDock CPU-20 (`--cpu-threads 20`, `exh=8`, `auto`) | 42 | ok | -11.044 | 1.049 | 0.432 | 0.432 | 0.432 | YES | 19810.9 | grid=187.9, search=19605.9 |
| FerrumDock CPU-20 (`--cpu-threads 20`, `exh=8`, `auto`) | 43 | ok | -10.565 | 1.701 | 1.465 | 1.465 | 1.465 | YES | 26091.1 | grid=305.4, search=25775.6 |
| FerrumDock CPU-20 (`--cpu-threads 20`, `exh=8`, `auto`) | 44 | ok | -11.031 | 0.400 | 0.400 | 0.400 | 0.400 | YES | 21616.2 | grid=137.9, search=21466.9 |
| FerrumDock CUDA `--resident-mc` (`exh=8`, `auto`) | 42 | ok | -11.056 | 0.437 | 0.437 | 0.437 | 0.437 | YES | 29263.5 | grid=167.2, kern=28656.4 |
| FerrumDock CUDA `--resident-mc` (`exh=8`, `auto`) | 43 | ok | -11.015 | 0.346 | 0.346 | 0.346 | 0.346 | YES | 29015.2 | grid=177.3, kern=28336.9 |
| FerrumDock CUDA `--resident-mc` (`exh=8`, `auto`) | 44 | ok | -10.035 | 4.237 | 4.237 | 4.237 | 4.237 | no | 29122.2 | grid=172.4, kern=28600.0 |

## 6. Multi-Seed & GPU Batch Throughput Comparison

Compares:
- **FerrumDock multi-seed packed GPU** (`dock --backend cuda --resident-mc --seeds 42,43,44`, `auto` budgets, 1 shared GPU receptor grid per complex)
- **Uni-Dock v1.2.0 `--gpu_batch`** (16 distinct ligand copies of `3ptb`, 4 and 16 distinct ligand copies of `1hsg`, under both `--exhaustiveness 8` and `--search_mode balance`)
- **FerrumDock `screen --backend cuda --resident-mc --max-inflight 16`** (homogeneous 16-seed `3ptb` and `1hsg` under `auto`, plus heterogeneous 16-task mixed workload across all 4 complexes × 4 seeds under both `8×32×128` and `auto`)

| Workload / Run | Engine | Mode / Budget | Completed | Wall Time (ms) | Wall Time (s) | Throughput (tasks/s) | GPU / Search Time (ms) | Mean Top-1 Score | Mean Direct RMSD (Å) | Mean RDKit Sym RMSD (Å) | Sym < 2.0 Å |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `fd_multiseed_3x_3ptb` | FerrumDock | dock --backend cuda --resident-mc --seeds 42,43,44 (auto) | 3/3 | 668.2 | 0.67 | 4.490 | total=514.3 | -5.894 | 1.80 | 0.28 | 3/3 |
| `fd_multiseed_3x_1stp` | FerrumDock | dock --backend cuda --resident-mc --seeds 42,43,44 (auto) | 3/3 | 1959.3 | 1.96 | 1.531 | total=1852.1 | -7.707 | 0.99 | 0.70 | 3/3 |
| `fd_multiseed_3x_10gs` | FerrumDock | dock --backend cuda --resident-mc --seeds 42,43,44 (auto) | 3/3 | 23396.7 | 23.40 | 0.128 | total=23298.5 | -6.336 | 4.19 | 3.99 | 1/3 |
| `fd_multiseed_3x_1hsg` | FerrumDock | dock --backend cuda --resident-mc --seeds 42,43,44 (auto) | 3/3 | 29912.1 | 29.91 | 0.100 | total=29812.6 | -10.702 | 1.67 | 1.67 | 2/3 |
| `unidock_gpu_batch_3ptb_16x_exh8` | Uni-Dock v1.2.0 | --gpu_batch (16 copies, exh8) | 16/16 | 3555.4 | 3.56 | 4.500 | gpu=2711.3 | -6.189 | 1.52 | 0.37 | 16/16 |
| `unidock_gpu_batch_3ptb_16x_balance` | Uni-Dock v1.2.0 | --gpu_batch (16 copies, balance) | 16/16 | 975.8 | 0.98 | 16.397 | gpu=79.6 | -6.192 | 1.52 | 0.37 | 16/16 |
| `unidock_gpu_batch_1hsg_4x_exh8` | Uni-Dock v1.2.0 | --gpu_batch (4 copies, exh8) | 4/4 | 257078.8 | 257.08 | 0.016 | gpu=254781.8 | -11.560 | 0.46 | 0.46 | 4/4 |
| `unidock_gpu_batch_1hsg_4x_balance` | Uni-Dock v1.2.0 | --gpu_batch (4 copies, balance) | 4/4 | 3453.6 | 3.45 | 1.158 | gpu=894.4 | -10.558 | 6.22 | 6.20 | 2/4 |
| `unidock_gpu_batch_1hsg_16x_exh8` | Uni-Dock v1.2.0 | --gpu_batch (16 copies, exh8) | 16/16 | 254151.7 | 254.15 | 0.063 | gpu=251134.4 | -11.567 | 0.49 | 0.49 | 16/16 |
| `unidock_gpu_batch_1hsg_16x_balance` | Uni-Dock v1.2.0 | --gpu_batch (16 copies, balance) | 16/16 | 5987.0 | 5.99 | 2.672 | gpu=2233.5 | -10.665 | 3.66 | 3.57 | 10/16 |
| `fd_screen_3ptb_16x_auto` | FerrumDock | screen --backend cuda --resident-mc --max-inflight 16 (8xautoxauto) | 16/16 | 797.1 | 0.80 | 20.073 | grid=165.5, search=135.1 | -5.663 | 2.71 | 1.46 | 14/16 |
| `fd_screen_1hsg_16x_auto` | FerrumDock | screen --backend cuda --resident-mc --max-inflight 16 (8xautoxauto) | 16/16 | 30203.2 | 30.20 | 0.530 | grid=167.3, search=29679.6 | -10.596 | 2.94 | 2.89 | 9/16 |
| `fd_screen_mixed_16x_8x32x128` | FerrumDock | screen --backend cuda --resident-mc --max-inflight 16 (8x32x128) | 16/16 | 2906.6 | 2.91 | 5.505 | grid=758.7, search=1754.2 | -7.269 | 4.51 | 4.10 | 9/16 |
| `fd_screen_mixed_16x_auto` | FerrumDock | screen --backend cuda --resident-mc --max-inflight 16 (8xautoxauto) | 16/16 | 29933.8 | 29.93 | 0.535 | grid=759.1, search=28671.7 | -7.675 | 2.45 | 1.99 | 11/16 |

### Multi-Seed Packing Speedup (`--seeds 42,43,44` vs 3 Separate Single-Seed GPU Runs)

| Complex | 3× Single-Seed GPU Wall Sum (ms) | Packed `--seeds 42,43,44` Wall (ms) | Speedup | Grid Builds (3× vs Packed) |
|---|---:|---:|---:|---|
| `3ptb` | 2000.1 | 668.2 | **2.99×** | 3 vs 1 |
| `1stp` | 6160.1 | 1959.3 | **3.14×** | 3 vs 1 |
| `10gs` | 67031.3 | 23396.7 | **2.86×** | 3 vs 1 |
| `1hsg` | 87400.8 | 29912.1 | **2.92×** | 3 vs 1 |

## 7. Key Findings

1. **Single-complex GPU accuracy vs speed tradeoff:**
   - **FerrumDock CUDA `--resident-mc` (`exh=8`, `auto`)** achieves **`9/12`** Top-1 RDKit Sym `< 2.0 Å` (`3/3` `3ptb`, `3/3` `1stp`, `1/3` `10gs`, `2/3` `1hsg`) in **`162.59 s`** total wall time (`0.074 tasks/s`), matching **Uni-Dock GPU `exh=8`**'s **`9/12`** accuracy while running **5.05× faster** overall (`162.59 s` vs `820.96 s`) and **6.32× faster** on `1hsg` (`29.1 s` vs `184.1 s`).
   - **Uni-Dock GPU `--search_mode balance` (`exh=384`)** is **2.96× faster** overall (`54.86 s`, `0.219 tasks/s`) because its wide-shallow search saturates more SMs on flexible ligands (`0.53–0.95 s` GPU time on `10gs`/`1hsg`), but drops to **`7/12`** Top-1 Sym `< 2.0 Å` (`1/3` on `1hsg`, `0/3` on `10gs`, mean Top-1 Sym RMSD `2.94 Å` vs FerrumDock's `1.66 Å`).
   - On small/medium single-complex runs (`3ptb`, `1stp`), FerrumDock's GPU receptor grid builder (`~170 ms`) beats Uni-Dock's CPU grid builder end-to-end (`3ptb`: `0.67 s` vs `3.50 s` `exh=8` / `5.56 s` `balance`; `1stp`: `2.05 s` vs `11.73 s` `exh=8` / `2.89 s` `balance`).
2. **Multi-seed & 16-task GPU batch scaling:**
   - **FerrumDock packed `--seeds 42,43,44`** delivers **2.86–3.14× speedup** over 3 separate single-seed GPU runs across all 4 complexes (sharing 1 GPU receptor grid and packing 24 chains in one launch) with identical pose quality (`9/12` Top-1 Sym `< 2.0 Å`).
   - **Homogeneous 16× `3ptb`:** FerrumDock `screen --resident-mc --max-inflight 16` (`auto`) reaches **`20.07 tasks/s`** (`0.80 s` wall, `14/16` `< 2.0 Å`), outpacing both Uni-Dock `--gpu_batch` `exh=8` (`4.50 tasks/s`, `3.56 s`, `16/16`) and `balance` (`16.40 tasks/s`, `0.98 s`, `16/16`) end-to-end thanks to GPU grid construction.
   - **Homogeneous 16× `1hsg`:** FerrumDock `screen --resident-mc` (`auto`) achieves **`0.530 tasks/s`** (`30.20 s`, `9/16` `< 2.0 Å`) — **8.4× faster** than Uni-Dock `16× exh=8` (`254.15 s`, `0.063 tasks/s`, `16/16`), while Uni-Dock `16× balance` leads raw throughput at **`2.672 tasks/s`** (`5.99 s`, `10/16` `< 2.0 Å`).
   - **Heterogeneous 16-task mixed workload** (4 distinct receptors × 4 seeds — a multi-receptor batch Uni-Dock's single-receptor `--gpu_batch` cannot combine in one launch): FerrumDock `screen --resident-mc --max-inflight 16` hits **`5.505 tasks/s`** (`2.91 s`, `9/16` `< 2.0 Å`) at `8×32×128` and **`0.535 tasks/s`** (`29.93 s`, `11/16` `< 2.0 Å`) at `auto`, overlapping `53.67 s` of per-stream CUDA kernel work into `28.67 s` of search wall time (**1.87× multi-stream overlap**).
3. **CPU comparison & determinism:**
   - FerrumDock CPU-8 and CPU-20 produce **bit-identical** scores and RMSDs across all 12 runs (`8/12` Top-1 Sym `< 2.0 Å`, `3/3` on `1hsg`). Moving from 8 to 20 threads speeds up receptor grid build and modestly lowers overall wall time (`208.05 s` -> `189.10 s`), bounded because `exhaustiveness=8` spawns at most 8 concurrent MC chains (and CPU runs shared host load `~9`).
   - Uni-Dock CPU (`--ligand --cpu 8`) achieved `10/12` Top-1 Sym `< 2.0 Å` (`12/12` Best-of-9) in `150.87 s` (`0.080 tasks/s`), highlighting why benchmarking `--ligand` instead of `--gpu_batch` silently measures CPU Vina rather than GPU Uni-Dock.

## 8. Exact Reproduction Commands

```bash
export CARGO_TARGET_DIR=/tmp/fd-target-unidock
export PYTHONDONTWRITEBYTECODE=1
cd /home/jaemin/git/FerrumDock
cargo build --release --locked --offline -p fd-cli

# Uni-Dock v1.2.0 GPU single-ligand (--exhaustiveness 8; repeat for 3ptb, 1stp, 10gs, 1hsg and seeds 42,43,44)
flock /tmp/fd-gpu-bench.lock /home/jaemin/.local/share/mamba/envs/unidock/bin/unidock \
  --receptor fixtures/pdb_complexes/3ptb/receptor.pdbqt \
  --gpu_batch fixtures/pdb_complexes/3ptb/ligand.pdbqt \
  --center_x -1.8555 --center_y 14.366 --center_z 16.748 \
  --size_x 20.0 --size_y 20.0 --size_z 20.0 \
  --scoring vina --exhaustiveness 8 --spacing 0.375 --num_modes 9 --seed 42 \
  --dir /tmp/fd-unidock-runs/out --verbosity 1

# Uni-Dock v1.2.0 GPU single-ligand (--search_mode balance -> exhaustiveness=384)
flock /tmp/fd-gpu-bench.lock /home/jaemin/.local/share/mamba/envs/unidock/bin/unidock \
  --receptor fixtures/pdb_complexes/3ptb/receptor.pdbqt \
  --gpu_batch fixtures/pdb_complexes/3ptb/ligand.pdbqt \
  --center_x -1.8555 --center_y 14.366 --center_z 16.748 \
  --size_x 20.0 --size_y 20.0 --size_z 20.0 \
  --scoring vina --search_mode balance --spacing 0.375 --num_modes 9 --seed 42 \
  --dir /tmp/fd-unidock-runs/out_bal --verbosity 1

# Uni-Dock v1.2.0 CPU single-ligand (--ligand uses legacy Vina CPU path)
/home/jaemin/.local/share/mamba/envs/unidock/bin/unidock \
  --receptor fixtures/pdb_complexes/3ptb/receptor.pdbqt \
  --ligand fixtures/pdb_complexes/3ptb/ligand.pdbqt \
  --center_x -1.8555 --center_y 14.366 --center_z 16.748 \
  --size_x 20.0 --size_y 20.0 --size_z 20.0 \
  --scoring vina --exhaustiveness 8 --spacing 0.375 --num_modes 9 --cpu 8 --seed 42 \
  --out /tmp/fd-unidock-runs/out_cpu.pdbqt --verbosity 1

# Uni-Dock v1.2.0 GPU batch (16 distinct ligand file copies sharing one receptor)
flock /tmp/fd-gpu-bench.lock /home/jaemin/.local/share/mamba/envs/unidock/bin/unidock \
  --receptor fixtures/pdb_complexes/1hsg/receptor.pdbqt \
  --gpu_batch /tmp/fd-unidock-runs/batch_inputs/1hsg_copy_{00..15}.pdbqt \
  --center_x 11.634 --center_y 22.47 --center_z 5.8585 \
  --size_x 22.854 --size_y 20.0 --size_z 20.0 \
  --scoring vina --search_mode balance --spacing 0.375 --num_modes 9 --seed 42 \
  --dir /tmp/fd-unidock-runs/batch_out --verbosity 1

# FerrumDock CPU (8 or 20 threads, auto dof-scaled-v1 budget)
/tmp/fd-target-unidock/release/ferrumdock dock \
  --receptor fixtures/pdb_complexes/3ptb/receptor.fdmol \
  --ligand fixtures/pdb_complexes/3ptb/ligand.fdmol \
  --box-json fixtures/pdb_complexes/3ptb/box.json \
  --out-dir /tmp/fd-unidock-runs/fd_cpu --backend cpu --cpu-threads 20 \
  --scoring vina --spacing 0.375 --exhaustiveness 8 --mc-steps auto --local-evals auto \
  --num-modes 9 --seed 42 --overwrite

# FerrumDock CUDA --resident-mc single-seed and packed multi-seed
flock /tmp/fd-gpu-bench.lock /tmp/fd-target-unidock/release/ferrumdock dock \
  --receptor fixtures/pdb_complexes/3ptb/receptor.fdmol \
  --ligand fixtures/pdb_complexes/3ptb/ligand.fdmol \
  --box-json fixtures/pdb_complexes/3ptb/box.json \
  --out-dir /tmp/fd-unidock-runs/fd_gpu --backend cuda --resident-mc \
  --scoring vina --spacing 0.375 --exhaustiveness 8 --mc-steps auto --local-evals auto \
  --num-modes 9 --seed 42 --overwrite

flock /tmp/fd-gpu-bench.lock /tmp/fd-target-unidock/release/ferrumdock dock \
  --receptor fixtures/pdb_complexes/3ptb/receptor.fdmol \
  --ligand fixtures/pdb_complexes/3ptb/ligand.fdmol \
  --box-json fixtures/pdb_complexes/3ptb/box.json \
  --out-dir /tmp/fd-unidock-runs/fd_gpu_ms --backend cuda --resident-mc \
  --scoring vina --spacing 0.375 --exhaustiveness 8 --mc-steps auto --local-evals auto \
  --num-modes 9 --seeds 42,43,44 --overwrite

# FerrumDock screen 16-task batch (--resident-mc --max-inflight 16)
flock /tmp/fd-gpu-bench.lock /tmp/fd-target-unidock/release/ferrumdock screen \
  --manifest /tmp/fd-unidock-runs/manifest_16.json --out-dir /tmp/fd-unidock-runs/screen_out \
  --backend cuda --resident-mc --scoring vina --spacing 0.375 \
  --exhaustiveness 8 --mc-steps auto --local-evals auto --num-modes 9 \
  --max-inflight 16 --grid-cache-entries 4 --overwrite
```

## 9. Methodology Caveats & Comparability Boundaries

1. **Scoring function formulation & grid-vs-direct refinement offset:**
   - FerrumDock evaluates **analytic Vina-form pair terms** (`gauss1`, `gauss2`, `repulsion`, `hydrophobic`, `hydrogen`) rather than AutoDock Vina / Uni-Dock's precomputed spline lookup tables.
   - By default (`--refine-direct none`), FerrumDock reports final energies directly on the `0.375 Å` trilinear receptor grid (`evaluation_mode = grid`), which carries a documented positive `+0.13` to `+0.44` kcal/mol offset relative to direct receptor-atom scoring. Uni-Dock v1.2.0 runs with its default `no_refine=False`, performing final direct receptor-atom refinement/scoring after grid search. Raw reported energies are therefore **not** directly comparable without accounting for this grid-vs-direct offset.
2. **Non-identical search budgets despite matching CLI flag names:**
   - Passing `--exhaustiveness 8` to both engines does **not** equate scientific effort. In Uni-Dock v1.2.0, `--exhaustiveness 8` (without `--search_mode`) triggers AutoDock Vina's legacy `max_step=0` heuristic (thousands of serial MC proposals per chain, poorly suited to GPU parallelism), whereas `--search_mode balance` runs `exhaustiveness=384` wide-shallow GPU-native chains.
   - FerrumDock `auto` (`dof-scaled-v1`) deterministically scales per-chain proposals and local BFGS evaluation caps by ligand DOF (`mc_steps = clamp(24 + heavy + 12*tors, 32, 512)`, `local_evals = clamp(96 + 16*tors, 128, 384)`) with `exhaustiveness=8` (`45×128` on `3ptb` up to `249×352` on `10gs`).
3. **GPU execution, receptor grid construction & batch memory semantics:**
   - Uni-Dock v1.2.0 computes receptor affinity grids on **CPU** (`Computing Vina grid ...`) before transferring to GPU and dynamically sizing GPU batches to available VRAM (`--max_gpu_memory 0`, reporting `~96.6 GiB` available on this workstation). Its `--gpu_batch` batches ligands sharing a **single** receptor.
   - FerrumDock builds receptor grids **on the GPU** (`~140–240 ms`), caches grids by `(receptor, box, spacing, scoring, backend)` across heterogeneous complexes in `screen`, packs identical-ligand tasks into a single `--resident-mc` launch, and executes distinct-ligand groups concurrently across multiple CUDA streams. FerrumDock's `--host-budget-mib`/`--device-budget-mib` are nominal scheduler accounting credits, not hard OS RSS/VRAM caps.
   - Each single-complex CLI invocation is a separate OS process (including process startup, CUDA context initialization, receptor grid construction, search, and output writing), so per-process fixed overhead (~150–800 ms) is amortized only in `--seeds`, `--gpu_batch`, and `screen`.
4. **RMSD calculation & benzamidine (`3ptb`) terminal-group symmetry:**
   - All RMSDs are **receptor-frame heavy-atom RMSDs** (zero Kabsch superposition) against `crystal_ligand_heavy.json`.
   - RDKit symmetry-aware RMSD uses `rdkit.Chem.rdMolAlign.CalcRMS(prb_mol, ref_mol, symmetrizeConjugatedTerminalGroups=True)` on heavy-atom molecules built from each fixture's authoritative `ligand.fdmol` bond graph + formal charges (`Chem.AssignStereochemistryFrom3D`, then `Chem.RemoveAllHs` so heavy atom sets match `crystal_ligand_heavy.json` 1:1). `symmetrizeConjugatedTerminalGroups=True` treats conjugated terminal groups such as `3ptb` benzamidine amidine nitrogens (`-C(=NH)NH2`) and `1stp`/`10gs` carboxylate oxygens (`-COO-`) as resonance-equivalent (e.g., reducing ~1.13 Å direct/non-symmetrized RMSD on 180°-flipped `3ptb` amidine poses to ~0.35 Å and ~0.98 Å on `1stp` carboxylate flips to ~0.69 Å); both `term=T` and `term=F` columns are reported in Section 5 for full transparency.
5. **Workstation & benchmark scope limitations:**
   - Measured on a single workstation (`1× NVIDIA RTX PRO 6000 Blackwell Max-Q`, 96 GiB VRAM, `Intel Core i5-14600KF` 20 logical CPUs); results do not measure multi-GPU scaling or datacenter virtual-screening throughput.
   - Four-complex cognate redocking is a smoke/regression benchmark, not a statistically powered pose-accuracy or virtual-screening enrichment study (e.g., CASF-2016 / DUD-E / LIT-PCBA).
   - GPU runs were strictly serialized via `flock /tmp/fd-gpu-bench.lock` with timing measured inside the lock, while host CPU activity (load average `~9` during the CPU phase and concurrent swarm builds during Uni-Dock's CPU grid-build phase) is reflected honestly in observed CPU and total wall times.


---

## Post-O5B..O12 Addendum (appended; sections 1–end above are the unmodified `890fb4d` measurement)

Everything above is the original `890fb4d` head-to-head and is preserved
verbatim. This addendum records later FerrumDock work measured on the same
workstation. It is **not** a re-run of Uni-Dock and changes none of the
numbers above; the Uni-Dock figures stay those of `890fb4d`. Revisions: Wave O5B
prepared evaluators and Wave O12 CLI wiring were measured on `e7e27bd` plus the
Wave O12 working tree; Wave O7 and Wave O3 numbers are quoted from the linked
reports and were not re-measured here.

### A. WS16 — CPU `dock` end-to-end after wiring the prepared evaluators (Wave O12)

`CpuGridEvaluator` and `CpuDirectEvaluator` in `crates/fd-cli/src/dock.rs` now
validate the system, receptor grid and receptor fingerprint once
(`PreparedGridEvaluator` / `PreparedDirectEvaluator`) instead of on every
evaluation, and reuse per-thread work buffers. Before this change every
`evaluate_pose` repeated `validate()` and an FNV pass over all receptor sites.

Method: release `ferrumdock dock --backend cpu --seed 7 --exhaustiveness 8
--num-modes 5 --mc-steps 200`, default `opt00`/Vina, `0.375 Å` grid, input
`fixtures/pdb_complexes/<id>/{receptor,ligand}.fdmol` + `box.json`. Whole
process wall time (startup, grid build, search, output), minimum of 3
repetitions, same machine, nothing else built during either series. "Before" is
the `e7e27bd` binary, "after" is the same tree with the evaluator wiring.

| Complex | Threads | Before (ms) | After (ms) | Speedup |
|---|---:|---:|---:|---:|
| `3ptb` | 1 | 18143 | 1316 | 13.8× |
| `3ptb` | 4 | 6525 | 415 | 15.7× |
| `1stp` | 1 | 29915 | 2359 | 12.7× |
| `1stp` | 4 | 10746 | 923 | 11.6× |
| `10gs` | 1 | 113882 | 11013 | 10.3× |
| `10gs` | 4 | 33798 | 4788 | 7.1× |
| `1hsg` | 1 | 67286 | 15654 | 4.3× |
| `1hsg` | 4 | 21262 | 5992 | 3.5× |

Parity: for all 8 configurations `scores.tsv`, `poses.pdbqt` and `poses.sdf`
are byte-identical before and after (`cmp`). The speedup is largest for small
receptors/ligands where the per-evaluation validation dominated and smallest for
`1hsg` where pair evaluation dominates. This is a CPU-path result only; it says
nothing about the GPU numbers above, and the CPU path was not part of the
Uni-Dock comparison. Whole-process wall times include grid build and process
startup. They come from the evaluator-wiring-only build, one seed and an explicit
`--mc-steps 200`; byte parity was additionally re-checked on the final tree with
`--rmsd-metric symmetry --refine-direct minimize --refine-top-k 3`.

### B. Wave O7 — Rust resident-MC warp kernels (quoted)

From [`cr08_rust_vs_cpp_report.md`](cr08_rust_vs_cpp_report.md) (RTX PRO 6000
Blackwell Max-Q, production source `f19c3cd`; matched baseline `95da7a64`):
high-DOF Rust resident-MC chunks ran **1.93–2.13×** faster across the four CR-08
sweeps (for example `1hsg` `opt00` Vina median wall 830.678 → 398.500 ms), with
matching per-seed evaluation counts and best energies. In the `1hsg` auto-budget
CLI test, CUDA resident MC took **13.269 s** (seed 42) and **13.745 s** (16
packed seeds), a **2.067×** and **2.141×** speedup over `95da7a64`. Host-MC
direct top-1 successes stayed 19/48 for each backend. CR-08 promotion remains
open (see `docs/cuda-rust-migration.md`). These GPU numbers were not compared
against Uni-Dock in this document.

### C. Wave O3 — `csa` search strategy (quoted)

From [`fd009_auto_strategy_report.md`](fd009_auto_strategy_report.md) (4
complexes × 3 seeds, `--backend cuda --cuda-kernels rust --optimizer opt00`):
`csa` finished the 12-run suite in **92.29 s** versus **172.26 s** for `mc`
(1.87× faster at nearly equal total evaluations, 4.35 M vs 4.38 M), with 9/12
rank-1 and 12/12 top-9 symmetry-RMSD successes under 2.0 Å versus 8/12 and 10/12
for `mc`. `mc` remains the default; `csa` is the leading opt-in candidate. The
set is small (12 runs) and is not a statistically powered accuracy study.

### D. What this addendum does not change

- The Uni-Dock v1.2.0 and FerrumDock GPU figures in sections 1–end remain the
  `890fb4d` measurements; later GPU revisions are **not** re-compared against
  Uni-Dock here.
- No Vina/GNINA parity, multi-GPU scaling or enrichment claim is made.
