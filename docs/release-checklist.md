# FerrumDock Release Checklist (FD-013)

Status: engineering release gate and support-boundary checklist (FD-013). Updated 2026-12-02.
This checklist follows [runtime-and-release.md](runtime-and-release.md),
[compatibility-and-validation.md](compatibility-and-validation.md), and
[cli-and-artifacts.md](cli-and-artifacts.md). No statement below expands support
beyond commands and targets verified in an actual run.

## 1. Narrow Honest Support Claims

| Capability | Current Scope | Explicitly NOT Claimed |
| --- | --- | --- |
| Prepared molecular input | Strict `.fdmol` (`fdmol-v1`) + PDBQT (`ATOM`/`HETATM`, `ROOT`/`BRANCH`, `TORSDOF`) with authoritative bond graph and explicit hydrogen policy | Bare-PDBQT bond inference, missing-charge defaults, flexible receptor residues, macrocycle closure, covalent docking |
| Empirical scoring | CPU FP64 analytic Vina-form and Vinardo-form pair terms (`vina-pair-reference`, `score-complex --scoring vina|vinardo`), trilinear rigid-receptor `ReceptorGrid`, `ReportingMode::{ScoreOnly, Docking}`; `grid` totals sit 0.31-0.67 kcal/mol above `direct` at 0.375 A ([validation](compatibility-and-validation.md#92-vinardo-127-crystal-pose-comparison)) | Full AutoDock Vina / GNINA spline-table parity, binding free-energy accuracy, CNN/AI rescoring |
| Molecular docking (`ferrumdock dock`) | Experimental single-complex CPU and CUDA grid MC + local minimization (`--backend cpu|cuda`, `--optimizer opt00`–`opt03`, `--scoring vina|vinardo`); the CUDA backend builds the receptor grid on the device; heavy-atom receptor-frame RMSD clustering; PDBQT/SDF/TSV/JSON artifacts | Silent CPU fallback on `--backend cuda` (never happens), full Vina/GNINA parity, docking-accuracy claims, upstream comparator results |
| Batch screening (`ferrumdock screen`) | Single-device streaming over a JSON task manifest with a receptor-grid cache and complete terminal accounting (`batch_summary.tsv`, `batch_manifest.json`) | Multi-GPU scaling, cross-ligand kernel batching, throughput claims |
| Raw-input inspection (`ferrumdock inspect-input`) | Format detection and policy-checked inspection of PDB, PDBQT and SDF V2000; reports unresolved choices (exit non-zero) | Preparation, protonation, hydrogens, bond-order or charge perception, external adapters |
| Optimization variants | CPU and CUDA: `opt00` (BFGS), `opt01` (L-BFGS), `opt02` (Cautious L-BFGS), `opt03` (ADADELTA). FD-009 measured them on CUDA ([report](../benchmarks/fd009_optimizer_report.md)); `opt00` stays the default | Any promoted optimizer, established speedup or accuracy superiority beyond the FD-009 observations (three seeds, four complexes) |
| Output fidelity | Exact `PreparedMolecule` atom order, PDBQT serials/names/tree, SDF V2000 with authoritative bonds and `FERRUMDOCK_ATOM_SERIAL_MAP` | SDF export when `bond_source=unknown` (rejected explicitly) |

## 2. Environment & Toolchain Matrix

| Axis | Baseline / Target | Required Evidence Before Advertising Support | Current Verification Status |
| --- | --- | --- | --- |
| Linux x86_64 CPU | Rust `1.85.1`, zero external Cargo deps (`--locked --offline`) | `cargo fmt`, `cargo clippy -- -D warnings`, `cargo test --workspace`, real PDB smoke tests (`3ptb`, `10gs`) | Required gate on every PR/commit |
| NVIDIA GPU hardware | NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition (CC 12.0, 188 SMs, 94.97 GiB) | Live GPU numerical parity vs FP64 CPU, OOM/capacity/error tests, warm-up & synchronized kernel/HtoD/DtoH timing, E2E docking smoke | Verified on RTX PRO 6000 Blackwell via `fd-cuda` live tests, `fd005_profile`, `dock_real_pdb` GPU E2E (`3ptb` RMSD 1.102 A, `10gs` RMSD 6.335 A) and the four-complex `fd009_optimizer_bench` (2026-12-02, one GPU) |
| CUDA toolkit & driver | CUDA driver 13000 (Driver 580.178.04 / CUDA 13.0), bundled PTX (`sm_75`) | Compilation + runtime ABI layout checks + non-mocked device execution on that exact toolkit/driver pair | Verified on Driver 580.178.04 / CUDA 13.0 (live GPU lane: see section 3). The PTX is NVRTC 12.8.93 `compute_75` output JIT-compiled by the driver; no `nvcc` is installed on the verified host, so the `nvcc` PTX path (`FD_CUDA_COMPILE_NVCC=1`) is unverified |
| Host C++ compiler/linker | System C/C++ toolchain on Linux x86_64 | Reproducible build and `#[repr(C)]` layout/alignment tests in `fd-cuda` | Checked in `fd-cuda` ABI tests |
| Multi-GPU | 1..N visible CUDA device ordinals | Per-device context/stream isolation, deterministic work partitioning, failure isolation without fabricated success | Deferred to FD-011 hardware validation; the verified host exposes one GPU, so `--device-ordinal` is exercised only for ordinal 0 and an invalid ordinal |
| Windows / macOS / non-NVIDIA | Out of initial release scope | Full platform-specific build, runtime, and numerical verification | Not supported; not implied by Rust portability |
| Binary / container / crate publish | Clean-room artifact | Selected distribution license, preserved notices, reproducible build hashes, `publish = false` removed intentionally | Blocked on project license selection (D-015) |

## 3. Current verified results (2026-12-02)

CPU gate on this revision (`cargo test --workspace --locked --offline`, Rust
1.85.1, debug profile): **249 passed, 0 failed, 13 ignored** (live-GPU tests that need a CUDA device) across 15 test binaries: fd-chem 37+27+5+8, fd-cli 19+23+5+5+6, fd-core 11, fd-cuda 21, fd-optim 31+22, fd-scoring 16+13; `cargo test -p fd-cuda --example fd009_optimizer_bench --locked --offline` (**1 passed**), `cargo fmt --all -- --check`, and `cargo clippy --workspace --all-targets --locked --offline -- -D warnings` also passed. Command-surface check (`ferrumdock status`/`--help`)
lists `dock`, `screen`, `inspect-input`, `score-complex --scoring vinardo`, `plan`,
`score-pair`, `inspect-pdbqt`, `inspect-prepared`, `atom-types` and `demo`.
GPU lane (recorded at `b141a18` prior to the `3be3bad`..`038d093` follow-up tests, which added 1 CPU unit test in `fd-cuda` for 21+9=30 total tests): `cargo test -p fd-cuda --locked --offline -- --include-ignored --test-threads=1` passed 29/29 (65 s) and `cargo test -p fd-cli --test dock_real_pdb --test screen_cli --locked --offline -- --ignored --test-threads=1` passed the 4 live-GPU tests (CUDA dock on `3ptb`/`10gs`, all four optimizers with device grids, Vinardo, and four-complex `screen` with cached device grids), on the RTX PRO 6000 Blackwell Max-Q (CC 12.0, driver 580.178.04). FD-009 measurements:
[report](../benchmarks/fd009_optimizer_report.md).

## 4. CPU vs GPU CI Split

CPU CI and GPU validation must remain strictly separated:

1. **Fast CPU CI (runs on every change; no GPU required):**
   ```bash
   cargo fmt --all -- --check
   cargo clippy --workspace --all-targets --locked --offline -- -D warnings
   cargo test --workspace --locked --offline
   cargo test -p fd-cuda --example fd009_optimizer_bench --locked --offline
   cargo run -p fd-cli -- status
   ```
   - Must keep CPU builds independent of CUDA toolkits and driver libraries.
   - Must never label CPU CI results as CUDA or GPU validation.

2. **Explicit GPU Validation Lane (runs only on a recorded NVIDIA GPU runner):**
   ```bash
   cargo test -p fd-cuda --locked --offline -- --include-ignored --test-threads=1 --nocapture
   ```
   - Record GPU model, driver version, CUDA toolkit/`nvcc` version, PTX source (`nvcc` vs bundled), precision (`f32`/`f64`), math flags, warm-up policy, and timing boundaries.
   - Run OOM, invalid-handle, and non-finite device-output rejection checks on live hardware.
   - Compare quality at fixed wall-clock time AND wall-clock time at matched pose quality against pinned baselines.

## 5. License, Provenance, and Dependency Notices

- **Workspace dependencies:** Zero external third-party Cargo crates (`Cargo.toml` uses only Rust stdlib and workspace crates `fd-core`, `fd-chem`, `fd-scoring`, `fd-optim`, `fd-cuda`, `fd-cli`).
- **Project license (D-015):** No distribution license has been selected yet (`publish = false` in [Cargo.toml](../Cargo.toml)). Public repository visibility is not a license grant; select and commit `LICENSE` before any binary, container, or crate release.
- **Upstream source provenance:**
  - AutoDock Vina (`bb64e5e26b520569a86360d69248069b5e665b3f`): PDBQT field offsets, XS radii, pair-potential equations, and rotational reporting weight `0.05846` are independently implemented from documented equations and checked against pinned reference values; no upstream docking engine code was copied.
  - GNINA (`0002d8b59bbc62aa1d1ff165cacc79e76b0d4452`) & Uni-Dock (`ebde3b4a22c8b2c7b26e523cc15109aab815be21`): comparator anchors only.
- **Benchmark fixture provenance:**
  - `fixtures/pdb_complexes/` (`10gs`, `3ptb`, `1stp`, `1hsg`) are derived from RCSB PDB / Chemical Component Dictionary entries (CC0 1.0) prepared with pinned `rdkit 2026.9.3` + `meeko 0.8.0` and verified by SHA-256 checksums in [fixtures/pdb_complexes/manifest.json](../fixtures/pdb_complexes/manifest.json).

## 6. Pre-Release Verification & Artifact Integrity Gates

Before tagging or distributing any milestone build:

1. **Schema & version checks:**
   - Verify prepared input schema (`fdmol-v1`), typing policy (`vina-xs-bb64e5e-v1`), and run manifest schema (`fd-dock-run-v1`) reject unknown versions explicitly.
2. **Backend honesty checks:**
   - `ferrumdock dock --backend cuda --device-ordinal 9999 ...` (or missing CUDA driver) fails explicitly with exit code 1 (`CPU fallback is disabled`) without creating output files.
   - `ferrumdock dock --out ...` fails cleanly with exit code 2 without creating files.
3. **Output integrity checks:**
   - Existing run directories are protected unless `--overwrite` is supplied.
   - `poses.pdbqt`, `poses.sdf`, and `scores.tsv` are staged atomically and checksummed before writing `manifest.json` as the completion marker.
   - All JSON/TSV numbers are verified finite (no `NaN` or `Infinity`).
   - Atom order, PDBQT serials, SDF authoritative bond orders, and score breakdown separation (`intermolecular`, `intramolecular`, `intramolecular_reference`, `box_penalty`, `reported_score`) are verified by `crates/fd-cli/tests/dock_real_pdb.rs`.
4. **Release note requirements:**
   - Disclose exact commit hash, toolchain, tested platform(s), supported chemical subset, known limitations, and unexecuted GPU/benchmark gates.
