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
| Empirical scoring | CPU FP64 analytic Vina-form pair terms (`vina-pair-reference`), trilinear rigid-receptor `ReceptorGrid`, `ReportingMode::{ScoreOnly, Docking}` | Full AutoDock Vina / GNINA spline-table parity, binding free-energy accuracy, CNN/AI rescoring |
| Molecular docking (`ferrumdock dock`) | Experimental CPU grid MC + fixed-chart local minimization (`opt00`–`opt03`), heavy-atom receptor-frame RMSD clustering, PDBQT/SDF/TSV/JSON artifacts | `--backend cuda` docking execution (fails explicitly until wired and GPU-validated), multi-GPU screening |
| Optimization variants | `opt00` (BFGS/Armijo), `opt01` (L-BFGS/Armijo), `opt02` (Cautious L-BFGS/Wolfe), `opt03` (ADADELTA) over `PoseChartObjective` | Established speedup or accuracy superiority without matched-effort/fixed-time benchmarks |
| Output fidelity | Exact `PreparedMolecule` atom order, PDBQT serials/names/tree, SDF V2000 with authoritative bonds and `FERRUMDOCK_ATOM_SERIAL_MAP` | SDF export when `bond_source=unknown` (rejected explicitly) |

## 2. Environment & Toolchain Matrix

| Axis | Baseline / Target | Required Evidence Before Advertising Support | Current Verification Status |
| --- | --- | --- | --- |
| Linux x86_64 CPU | Rust `1.85.1`, zero external Cargo deps (`--locked --offline`) | `cargo fmt`, `cargo clippy -- -D warnings`, `cargo test --workspace`, real PDB smoke tests (`3ptb`, `10gs`) | Required gate on every PR/commit |
| NVIDIA GPU hardware | Specific SM architecture (e.g. Blackwell / Ada / Ampere) | Live GPU numerical parity vs FP64 CPU, OOM/capacity/error tests, warm-up & synchronized kernel/HtoD/DtoH timing | Separate GPU validation gate; unvalidated on CPU-only runners |
| CUDA toolkit & driver | Pinned `nvcc`, CUDA driver `libcuda.so.1`, PTX target | Compilation + runtime ABI layout checks + non-mocked device execution on that exact toolkit/driver pair | Never inferred from version numbers alone |
| Host C++ compiler/linker | System C/C++ toolchain on Linux x86_64 | Reproducible build and `#[repr(C)]` layout/alignment tests in `fd-cuda` | Checked in `fd-cuda` ABI tests |
| Multi-GPU | 1..N visible CUDA device ordinals | Per-device context/stream isolation, deterministic work partitioning, failure isolation without fabricated success | Deferred to FD-011 hardware validation |
| Windows / macOS / non-NVIDIA | Out of initial release scope | Full platform-specific build, runtime, and numerical verification | Not supported; not implied by Rust portability |
| Binary / container / crate publish | Clean-room artifact | Selected distribution license, preserved notices, reproducible build hashes, `publish = false` removed intentionally | Blocked on project license selection (D-015) |

## 3. CPU vs GPU CI Split

CPU CI and GPU validation must remain strictly separated:

1. **Fast CPU CI (runs on every change; no GPU required):**
   ```bash
   cargo fmt --all -- --check
   cargo clippy --workspace --all-targets --locked --offline -- -D warnings
   cargo test --workspace --locked --offline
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

## 4. License, Provenance, and Dependency Notices

- **Workspace dependencies:** Zero external third-party Cargo crates (`Cargo.toml` uses only Rust stdlib and workspace crates `fd-core`, `fd-chem`, `fd-scoring`, `fd-optim`, `fd-cuda`, `fd-cli`).
- **Project license (D-015):** No distribution license has been selected yet (`publish = false` in [Cargo.toml](../Cargo.toml)). Public repository visibility is not a license grant; select and commit `LICENSE` before any binary, container, or crate release.
- **Upstream source provenance:**
  - AutoDock Vina (`bb64e5e26b520569a86360d69248069b5e665b3f`): PDBQT field offsets, XS radii, pair-potential equations, and rotational reporting weight `0.05846` are independently implemented from documented equations and checked against pinned reference values; no upstream docking engine code was copied.
  - GNINA (`0002d8b59bbc62aa1d1ff165cacc79e76b0d4452`) & Uni-Dock (`ebde3b4a22c8b2c7b26e523cc15109aab815be21`): comparator anchors only.
- **Benchmark fixture provenance:**
  - `fixtures/pdb_complexes/` (`10gs`, `3ptb`, `1stp`, `1hsg`) are derived from RCSB PDB / Chemical Component Dictionary entries (CC0 1.0) prepared with pinned `rdkit 2026.9.3` + `meeko 0.8.0` and verified by SHA-256 checksums in [fixtures/pdb_complexes/manifest.json](../fixtures/pdb_complexes/manifest.json).

## 5. Pre-Release Verification & Artifact Integrity Gates

Before tagging or distributing any milestone build:

1. **Schema & version checks:**
   - Verify prepared input schema (`fdmol-v1`), typing policy (`vina-xs-bb64e5e-v1`), and run manifest schema (`fd-dock-run-v1`) reject unknown versions explicitly.
2. **Backend honesty checks:**
   - `ferrumdock dock --backend cuda ...` fails with exit code 2 before input reading or file creation until validated CUDA docking is explicitly wired.
   - `ferrumdock dock --out ...` fails cleanly with exit code 2 without creating files.
3. **Output integrity checks:**
   - Existing run directories are protected unless `--overwrite` is supplied.
   - `poses.pdbqt`, `poses.sdf`, and `scores.tsv` are staged atomically and checksummed before writing `manifest.json` as the completion marker.
   - All JSON/TSV numbers are verified finite (no `NaN` or `Infinity`).
   - Atom order, PDBQT serials, SDF authoritative bond orders, and score breakdown separation (`intermolecular`, `intramolecular`, `intramolecular_reference`, `box_penalty`, `reported_score`) are verified by `crates/fd-cli/tests/dock_real_pdb.rs`.
4. **Release note requirements:**
   - Disclose exact commit hash, toolchain, tested platform(s), supported chemical subset, known limitations, and unexecuted GPU/benchmark gates.
