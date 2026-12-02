# FerrumDock Release Checklist (FD-013)

Status: engineering release gate and support-boundary checklist (FD-013). Updated 2026-12-02.
This checklist follows [runtime-and-release.md](runtime-and-release.md),
[compatibility-and-validation.md](compatibility-and-validation.md), and
[cli-and-artifacts.md](cli-and-artifacts.md). No statement below expands support
beyond commands and targets verified in an actual run.

## 1. Support boundaries

| Capability | Implementation and verification scope |
| --- | --- |
| Prepared molecular input | Strict `fdmol-v1` + PDBQT with an authoritative graph and explicit hydrogen policy. Bare-PDBQT bond inference, missing-charge defaults, flexible receptors, macrocycle closure and covalent docking are outside the profile |
| Vina/Vinardo empirical scoring (FD-003.04, FD-014.02) | CPU FP64 analytic pairs, direct scoring and trilinear grids. Four crystal-pose comparisons against Vina/Vinardo 1.2.7 include versioned `vinardo_reference.json` fixtures and release Vinardo grid convergence at 0.375, 0.25 and 0.1875 A. The CUDA grid proof traced the 8 A cutoff residual to FP32 input quantization. Upstream Vina spline tables are unimplemented, and full Vina/GNINA parity remains unclaimed. [Crystal poses and convergence](compatibility-and-validation.md#92-vinardo-127-crystal-pose-comparison), [cutoff proof](compatibility-and-validation.md#93-gpu-grid-8-a-cutoff-residual-root-cause) |
| Docking and final refinement (FD-008, Q-007) | Experimental single-complex CPU/CUDA grid MC + local search with `opt00`–`opt03`, Vina/Vinardo and PDBQT/SDF/TSV/JSON output. CUDA requires a real device and reports backend failure explicitly. `--refine-direct none\|rescore\|minimize` defaults to `none`. The optional CPU final stage reports grid and direct scores separately. FD-008.04 records 86 total CUDA and PyPI `vina 1.2.7` runs on four complexes with different search budgets. [Q-007](open-decisions.md#q-007-resolution), [report](../benchmarks/fd008_upstream_comparison.md) |
| Optimizers (FD-009) | Blackwell comparison with four complexes, seeds 42–44, automorphism-corrected RMSD and `opt01` histories `m = 3, 5, 7`. CUDA rejects `m = 11` at `FD_LBFGS_MAX_HISTORY=7`. `opt00` remains the default. [Report](../benchmarks/fd009_optimizer_report.md), [manifest](../benchmarks/fd009_manifest.json) |
| Screening (FD-010) | Single-device `screen` reports receptor-grid cache use, ligand size/torsion bucketing, stage timings and terminal outcomes. The separate `fd-cuda::cross_ligand` solver packs compatible requests for identical ligands and uses separate launches for distinct topologies. The screening report measures the CLI's per-ligand path. [Report](../benchmarks/fd010_screening_report.md), [solver](../crates/fd-cuda/src/cross_ligand.rs) |
| Device pool (FD-011) | `fd-cuda::multi_gpu` has per-ordinal workers, memory-bounded grid caches and failure isolation. Verified on one live GPU, with simulated 2/4-device scheduling and fault injection. With `--backend cuda`, `screen --device-ordinals` validates lists via `MultiGpuConfig` before the run. One ordinal selects the single-device path, and a valid list of two or more exits with code 1 before any task runs. Physical 2+ GPU validation, CLI fan-out and scaling remain open. [Pool](../crates/fd-cuda/src/multi_gpu.rs), [CLI tests](../crates/fd-cli/tests/screen_cli.rs) |
| External rescoring (FD-012.01/.02) | `rescore` uses the no-gradient `fd_scoring::rescore` subprocess runner with the `fd-rescore-batch-v1` contract. It joins predictions by pose ID and preserves direction-aware external predictions separately from empirical scores. Trained model weights remain unimplemented. [Contract](../crates/fd-scoring/src/rescore.rs) |
| AD4/custom scoring (FD-014.03/.04) | `score-pair --ad4 --ad4-a TYPE --ad4-b TYPE --distance ANGSTROM` evaluates CPU AD4.2 pair energies and Cartesian gradients. The library provides seven composable CPU terms. AD4 GPU grids/docking remain unimplemented. [AD4](../crates/fd-scoring/src/ad4.rs), [custom terms](../crates/fd-scoring/src/custom.rs) |
| Raw-input inspection and preparation | `inspect-input` accepts `pdb`, `pdbqt`, `sdf` (V2000/V3000), `mmcif` (single-block `_atom_site`) and single-frame `xyz`. XYZ reports `inspected-only` without preparation policy enforcement because it carries no chain, bond or model state. `prepare-input` uses `fd_chem::prep_adapter` to run an external subprocess and validate its `fdmol-v1` and PDBQT output. [Parsers](../crates/fd-chem/src/gateway.rs), [preparation runner](../crates/fd-chem/src/prep_adapter.rs) |
| Output fidelity | Preserves prepared atom order, PDBQT serials/names/tree, and SDF V2000 authoritative bonds with `FERRUMDOCK_ATOM_SERIAL_MAP`. SDF export rejects unknown bond provenance |

Wave G1 expanded inspection and added adapter and AD4 pair entry points and
screening device-list validation in `crates/fd-cli`. CPU checks cover these
paths and use stubs for the external adapters.
[CLI handoff](cli-handoff.md#current-and-wave-g-cli)

## 2. Environment & Toolchain Matrix

| Axis | Baseline / Target | Required Evidence Before Advertising Support | Current Verification Status |
| --- | --- | --- | --- |
| Linux x86_64 CPU | Rust `1.85.1`, zero external Cargo deps (`--locked --offline`) | `cargo fmt`, `cargo clippy -- -D warnings`, `cargo test --workspace`, real PDB smoke tests (`3ptb`, `10gs`) | Required gate on every PR/commit |
| NVIDIA GPU hardware | NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition (CC 12.0, 188 SMs, 94.97 GiB) | Live GPU numerical agreement within declared tolerances vs FP64 CPU, OOM/capacity/error tests, warm-up & synchronized kernel/HtoD/DtoH timing, E2E docking smoke | Verified on RTX PRO 6000 Blackwell via `fd-cuda` live tests, `fd005_profile`, `dock_real_pdb` GPU E2E (`3ptb` RMSD 1.102 A, `10gs` RMSD 6.335 A) and the four-complex `fd009_optimizer_bench` (2026-12-02, one GPU) |
| CUDA toolkit & driver | CUDA driver 13000 (Driver 580.178.04 / CUDA 13.0), bundled PTX (`sm_75`) | Compilation + runtime ABI layout checks + non-mocked device execution on that exact toolkit/driver pair | Verified on Driver 580.178.04 / CUDA 13.0 (live GPU lane: see section 3). The PTX is NVRTC 12.8.93 `compute_75` output JIT-compiled by the driver; no `nvcc` is installed on the verified host, so the `nvcc` PTX path (`FD_CUDA_COMPILE_NVCC=1`) is unverified |
| Host C++ compiler/linker | System C/C++ toolchain on Linux x86_64 | Reproducible build and `#[repr(C)]` layout/alignment tests in `fd-cuda` | Checked in `fd-cuda` ABI tests |
| Multi-GPU | 1..N visible CUDA device ordinals | Per-device context/stream isolation, deterministic work partitioning, failure isolation without fabricated success | FD-011 pool tested on one live ordinal and simulated 2/4-device configurations. Physical 2+ GPU validation and CLI fan-out remain open |
| Windows / macOS / non-NVIDIA | Out of initial release scope | Full platform-specific build, runtime, and numerical verification | Not supported; not implied by Rust portability |
| Binary / container / crate publish | Clean-room artifact | Selected distribution license, preserved notices, reproducible build hashes, `publish = false` removed intentionally | Blocked on project license selection (`D-015`/`Q-019`) |

## 3. Recorded verification (2026-12-02)

On Wave G1 base `285db4f` with Rust 1.85.1,
`cargo test --workspace --locked --offline` reported **309 passed, 0 failed,
18 ignored** across 18 test binaries. The ignored cases include 17 live-GPU
tests and the release-only Vinardo convergence test. The separate
`fd009_optimizer_bench` example reported **3 passed**. Formatting and Clippy
with warnings denied passed. CLI `status` and top-level `--help` ran
successfully. Both list the `dock` option `--refine-direct none|rescore|minimize`,
and the CPU docking tests exercise it for Vina and Vinardo.

The earlier single-device GPU lane at `b141a18` passed 29 `fd-cuda` tests
(including the live cases) and four live `fd-cli` tests covering docking,
Vinardo and cached screening. It ran on one RTX PRO 6000 Blackwell Max-Q with
driver 580.178.04. The FD-003.04 follow-up records live GPU cutoff validation,
and the FD-011 pool has one-live-ordinal coverage plus simulated multi-device
failure tests. [Cutoff validation](compatibility-and-validation.md#93-gpu-grid-8-a-cutoff-residual-root-cause),
[pool tests](../crates/fd-cuda/tests/multi_gpu_and_batch.rs)

The benchmark manifests record the revisions and settings for the 86-run
upstream comparison, three-seed optimizer comparison and single-device
screening measurements. The FD-008.04 runs used the grid-reporting CUDA
baseline and PyPI Vina for separate direct rescoring. FD-010.02 measures the
single-device CLI, with no physical multi-GPU scaling evidence.
[FD-008.04](../benchmarks/fd008_upstream_comparison.md),
[FD-009](../benchmarks/fd009_optimizer_report.md),
[FD-010.02](../benchmarks/fd010_screening_report.md)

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
   cargo test -p fd-cli --test dock_real_pdb --test screen_cli --locked --offline -- --ignored --test-threads=1
   ```
   - Record GPU model, driver version, CUDA toolkit/`nvcc` version, PTX source (`nvcc` vs bundled), precision (`f32`/`f64`), math flags, warm-up policy, and timing boundaries.
   - Run OOM, invalid-handle, and non-finite device-output rejection checks on live hardware.
   - Compare quality at fixed wall-clock time AND wall-clock time at matched pose quality against pinned baselines.

## 5. License, Provenance, and Dependency Notices

- **Workspace dependencies:** Zero external third-party Cargo crates (`Cargo.toml` uses only Rust stdlib and workspace crates `fd-core`, `fd-chem`, `fd-scoring`, `fd-optim`, `fd-cuda`, `fd-cli`).
- **Project license (`D-015`/`Q-019`) remains open.** Distribution depends on the owner selecting a license and recording it. The workspace still sets `publish = false`. [Cargo.toml](../Cargo.toml)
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
   - All JSON/TSV numbers are verified finite (no `NaN` or `Infinity`). Verify that direct-refinement mode retains grid and direct components and that external rescoring preserves a separate score direction, scale and prediction per pose.
   - Atom order, PDBQT serials, SDF authoritative bond orders, and score breakdown separation (`intermolecular`, `intramolecular`, `intramolecular_reference`, `box_penalty`, `reported_score`) are verified by `crates/fd-cli/tests/dock_real_pdb.rs`.
4. **Release note requirements:**
   - Disclose exact commit hash, toolchain, tested platform(s), supported chemical subset, known limitations, and unexecuted GPU/benchmark gates.
