# Vina 1.2.7 native research reference

Base ea330151 plus working-tree changes. Not a `dock` preset or a new default.
The source used for inspection was PyPI `vina-1.2.7.tar.gz` (Apache-2.0,
SHA256 `79e5288d10207b85f20adac3dd6f4708eac761c2d8070fbad76ff997cf48e4f9`;
see THIRD_PARTY_NOTICES). The external Python package is an oracle only.

```sh
cargo build --release --locked --offline -p fd-cli --example vina127_reference
cargo test --locked --offline -p fd-cli --example vina127_reference
data/local/chem-venv/bin/python benchmarks/vina127_reference.py
data/local/chem-venv/bin/python benchmarks/vina127_reference.py --cuda-device 0
target/release/examples/vina127_reference fixtures/pdb_complexes/3ptb --chains 8 --seed 42
target/release/examples/vina127_reference fixtures/pdb_complexes/3ptb --check-cuda 0 --chains 2 --steps 16
```

The example expects a trusted, prepared fixture directory, including `box.json`.
It prints coordinates; keep private input results local. Omitting `--chains`
runs score and local probes only. `--steps` explicitly shortens global search.
For independent docking, `--dock-only --chains 8` skips both fixed-pose
probes even when input coordinates are not in the box. See [direct comparisons
and timing boundaries](DIRECT.md) for stock Vina vs the step-controlled build.
The CLI fails if a required CUDA call fails. No CPU fallback.

## Scope of the first probe (historical PCG results below)

The initial run below used the earlier PCG stream. Current builds identify
`mt19937-boost182-gcc-v1` and reuse device sampling buffers. See the
[stream and device follow-up](STREAM.md) for the new reproducibility boundary.
Do not combine the two sets of stochastic results.

One ligand, rigid receptor, previously supported Vina XS types, ordinary
prepared topology. Existing FerrumDock typing and exclusions, **not** the
upstream perception implementation. Map spacing 0.375 Å; center realigned
on `ceil(size / spacing)` intervals. Type-major maps bounded to 256 MiB.
Use the first ROOT atom as the pivot. Pair energy sampled at 32 bins per Å²,
fast adjacent average for scoring and grid nodes, smooth interpolation with
separate divided radial difference for search. The upstream search force is
not the exact derivative of its fast, piecewise constant score. This is not
exposed as an ordinary analytic `Objective`. No change to opt00 or to the
existing analytic Vina or Cooperative profiles.

CPU uses incremental BFGS, ten-trial line search, initial Hessian scaling,
positive energy caps 10/1000, uniform selection among translation, rotation
and each torsion, gyration-scaled rotations, extra solves for qualifying
accepted states, and a nine-entry archive. `coords.cpp` uses nearest heavy
RMSD; `parallel_mc.cpp` overrides the merge cutoff to 2 Å even though each
individual chain here uses 1 Å. Direct refinement attempts up to five slopes
before fast rescoring. The standalone `optimize` probe instead uses maps
then direct score, matching the separate upstream API. Reference search
limits are 1024 atoms, 64 torsions and 128 serial chains. PCG streams are not
Boost streams. No exact RNG, per-step trajectory or full program parity claim.

## Real device checks

NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition, driver 580.178.04,
Linux x86_64, Rust 1.100.1 host. Unmodified bundled Rust PTX 7.0 sm_75 SHA256
`80f4ecbaa919c07f8d6ff017956c0f1aa7a6e860f4b43055ae438eb3e5c9b3f4`.
Build maps on CPU, upload FP32, evaluate trilinear interpolation and Cartesian
map derivatives on CUDA. Group one-site poses by type so per-site curl precedes
reduction. The host performs radial intra lookup, penalties, projection, BFGS,
MC, direct evaluation and final refinement. This is deliberately a slow
validation route, not GPU-resident docking or a timing/profiling claim.

Across 16 translated probes for each of four complexes, observed maxima:
raw energy 0.00000506 kcal/mol, per-atom gradient norm 0.00000281 kcal/mol/Å,
hunt energy 0.00000333 kcal/mol, hunt parameter derivative component 0.00001860
(in corresponding translation or angular units). Two chains × 16 proposals
also executed per fixture on the hybrid route. Acceptance and evaluation counts
can diverge from CPU after FP32 perturbations. Neither GPU throughput nor
full-length GPU search is qualified.

The oracle checks affinity, inter and intra at the three decimals exposed by
Vina for direct, map and local optimization. An early device implementation
using world coordinates failed the 10GS optimize affinity check (-7.2076993
vs -7.207); centering alone still gave -7.20756903. The final path computes
fractional lattice indices in FP64, avoiding rounding into the adjacent cell,
and rescales gradients from grid units. No score tolerance change. This
fixture was used in development, not a blind validation set.

Final example `32d4381765cdcb35dfb2a3afc69fed3fd8d8f3f19c92214586167e62d234ca9a`:
36/36 CPU and 36/36 hybrid comparisons matched at three decimals. On both
routes the final direct calls are CPU calls. The four short hybrid MC result
files were byte-identical on a repeat across the final reporting refactor.
Ordinal 999 was rejected. Separate production regressions passed three live
GPU grid tests and the 3PTB Vina/Vinardo direct refinement test.

| Fixture | Direct affinity | Map affinity | Optimize affinity | CPU search proposals | CPU search evaluations |
|---|---:|---:|---:|---:|---:|
| 3PTB | -5.806 | -5.504 | -5.839 | 110880 | 3337768 |
| 1STP | -7.372 | -6.863 | -7.767 | 158760 | 7389490 |
| 1HSG | -10.950 | -10.351 | -11.385 | 251160 | 17338122 |
| 10GS | -6.672 | -6.246 | -7.207 | 259560 | 12525678 |

Search counts exclude post-search work. CPU full 8-chain seed-42 runs used
binary `3081185fd7e8866aa838ce8722c5e71a92939d7f8803e46401b3641181483b28`
before final example reporting refactor and CUDA coordinate normalization.
These are **Rust** counts, not instrumented upstream counts. Do not compare
these efforts to a fixed 32768-evaluation panel as if matched.

## Independent docking, not fixed-pose scoring

Live PyPI Vina 1.2.7, CPU=1, seed 42, exhaustiveness 8, nine modes,
energy_range=100 for export. Same prepared fixtures as the CPU runs above.
Direct heavy-atom RMSD in Å, receptor frame, serial and identity checked,
no symmetry correction or PB validity. Values are upstream / Rust CPU.

| Fixture | Top-1 affinity | Top-1 RMSD | Best RMSD in nine | Top-1 pair RMSD |
|---|---|---|---|---:|
| 3PTB | -6.190 / -6.162 | 1.917 / 1.921 | 1.124 / 1.921 | 0.077 |
| 1STP | -8.063 / -8.097 | 0.990 / 0.289 | 0.990 / 0.289 | 0.894 |
| 1HSG | -11.583 / -11.558 | 0.500 / 0.514 | 0.500 / 0.514 | 0.065 |
| 10GS | -7.566 / -8.010 | 5.723 / 7.470 | 2.542 / 1.538 | 4.972 |

Both have 3/4 Top-1 hits at ≤2 Å. Rust rank 8 on 10GS is a hit, but its
more favorable Top-1 score is farther from the crystal. Neither same-seed
trajectory parity nor superiority follows from this single small run.
