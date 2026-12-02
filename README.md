# FerrumDock

**A Rust-hosted molecular docking engine under development, with CUDA empirical docking as its first target.**

FerrumDock accelerates empirical docking with CUDA while keeping scoring and
optimizers independently selectable. Rust handles input validation, scheduling
and Monte Carlo search. CUDA kernels build receptor grids and run batched local
optimization. External final rescoring is optional.

현재는 **실험적 도킹** 단계입니다. 준비된 `fdmol-v1` 입력으로 CPU/CUDA
단일 복합체 도킹(`dock`)과 단일 장치 배치 스크리닝(`screen`)을 실행할 수
있습니다. Vina/Vinardo pair 항은 해석식이며 전체 Vina/GNINA 호환성은 검증
범위 밖입니다. 다중 GPU 풀은 라이브러리에 구현되어 있고 물리 GPU 2대 이상의
검증과 CLI 작업 분배는 남아 있습니다.
[FD-009 최적화기 비교 보고서](benchmarks/fd009_optimizer_report.md)

## Current status

FerrumDock provides experimental CPU and CUDA empirical docking on externally
prepared `.fdmol` + PDBQT inputs. The recorded end-to-end comparison covers four
complexes. The pair potential is analytic. Upstream Vina spline tables are
unimplemented, and full Vina/GNINA parity remains unclaimed.
[FD-008.04 report](benchmarks/fd008_upstream_comparison.md)

| Capability | Status |
| --- | --- |
| Rust workspace, explicit errors, CLI and CPU CI | Implemented with zero external Cargo dependencies |
| Prepared molecules (`fdmol-v1`) and pose transforms (FD-001/002) | Declared graph, torsion tree, XS typing and provenance, plus pose transforms, gradient projection and a fixed local chart |
| CPU analytic Vina/Vinardo pair terms, direct objective and receptor grids (FD-003, FD-014.02) | Crystal-pose references for both profiles, including four versioned `vinardo_reference.json` fixtures and release Vinardo grid convergence from 0.375 to 0.1875 A. [Validation](docs/compatibility-and-validation.md#92-vinardo-127-crystal-pose-comparison) |
| CUDA receptor-grid build and fixed-chart local optimizers `opt00`–`opt03` | Single-GPU Blackwell evidence. FP32 grid inputs explain the Vina residual at the hard 8 A cutoff, with FP64 accumulation. [Cutoff proof](docs/compatibility-and-validation.md#93-gpu-grid-8-a-cutoff-residual-root-cause) |
| Single-complex `dock` (FD-008, Q-007) | CPU/CUDA grid search, Vina/Vinardo, PDBQT/SDF/TSV/JSON artifacts, and optional CPU final direct rescoring or minimization via `--refine-direct none\|rescore\|minimize` (default `none`). FD-008.04 records 86 total CUDA and PyPI `vina 1.2.7` runs. [Comparison](benchmarks/fd008_upstream_comparison.md) |
| Optimizer comparison (FD-009) | Four complexes, seeds 42–44 and automorphism-corrected RMSD. CUDA `opt01` history `m = 3, 5, 7` measured, `m = 11` rejected at `FD_LBFGS_MAX_HISTORY=7`. `opt00` remains the default. [Report](benchmarks/fd009_optimizer_report.md), [manifest](benchmarks/fd009_manifest.json) |
| `screen` and CUDA batch solver (FD-010) | The single-device CLI records atom/torsion buckets, stage timings and receptor-grid cache metrics. The separate `cross_ligand` library solver can pack compatible requests for the same ligand into a shared-grid launch. [CLI benchmark](benchmarks/fd010_screening_report.md), [solver](crates/fd-cuda/src/cross_ligand.rs) |
| CUDA device pool (FD-011) | Per-device workers and bounded grid caches. Verified on one live GPU and with simulated 2- and 4-device scheduling and failure tests. Physical 2+ GPU validation and CLI fan-out remain open. [Pool](crates/fd-cuda/src/multi_gpu.rs), [live test coverage](crates/fd-cuda/tests/multi_gpu_and_batch.rs) |
| External final rescoring (FD-012.01/.02) | `rescore` runs the no-gradient `fd-rescore-batch-v1` subprocess through `fd_scoring::rescore`. External predictions retain their declared direction and scale separately from empirical scores. Trained model weights are unimplemented. [Rescorer](crates/fd-scoring/src/rescore.rs) |
| AD4 and custom terms (FD-014.03/.04) | `score-pair --ad4 --ad4-a TYPE --ad4-b TYPE --distance ANGSTROM` evaluates CPU AutoDock 4.2 pair energies and Cartesian gradients via `fd_scoring::ad4`. The library also provides seven composable CPU pair terms. AD4 GPU grids and docking are unimplemented. [AD4](crates/fd-scoring/src/ad4.rs), [custom terms](crates/fd-scoring/src/custom.rs) |
| Raw-input gateway and external preparation | `inspect-input` accepts `pdb`, `pdbqt`, `sdf` (V2000/V3000), `mmcif` (`_atom_site`) and single-frame `xyz`. XYZ reports `inspected-only` without preparation policy enforcement because it carries no chain, bond or model state. `prepare-input` uses the `fd_chem::prep_adapter` subprocess runner to validate external `fdmol-v1` and PDBQT output. [Gateway](crates/fd-chem/src/gateway.rs), [runner](crates/fd-chem/src/prep_adapter.rs) |

Wave G1 expanded the CLI in `crates/fd-cli` and added the existing
`dock --refine-direct` option to top-level `--help`. The recorded checks
cover CPU CLI behavior, including stub adapters and CUDA device-list validation.
[CLI handoff](docs/cli-handoff.md), [verification](docs/release-checklist.md#3-recorded-verification-2026-12-02)

`ferrumdock dock --backend cuda` and `screen --backend cuda` probe and execute on a real
CUDA driver/device and fail explicitly if unavailable. The checked-in PTX is JIT-compiled by the
driver; `nvcc` is not required. See [docs/release-checklist.md](docs/release-checklist.md)
for the verified environment matrix and [docs/implementation-plan.md](docs/implementation-plan.md)
for milestone evidence.

## Build and run

Install [Rust with rustup](https://www.rust-lang.org/tools/install) and a native
linker. The repository pins Rust **1.85.1** with rustfmt and Clippy. CUDA is not
required to build the workspace. Its Rust crates use only the standard library
and workspace dependencies.

```bash
git clone https://github.com/eightmm/FerrumDock.git
cd FerrumDock
cargo test --workspace --locked --offline
cargo run -p fd-cli -- status
cargo run -p fd-cli -- atom-types
cargo run -p fd-cli -- inspect-pdbqt examples/atom-records.pdbqt
cargo run -p fd-cli -- plan --backend cuda --scoring vina --optimizer bfgs
cargo run -p fd-cli -- score-pair --distance 4.0 --hydrophobic
cargo run -p fd-cli -- score-pair --distance 3.4 --xs-a N_D --xs-b O_A
cargo run -p fd-cli -- demo
cargo run -p fd-cli -- inspect-input fixtures/pdb_complexes/3ptb/receptor.pdbqt --format pdbqt
cargo run -p fd-cli -- score-complex --receptor fixtures/pdb_complexes/3ptb/receptor.fdmol \
  --ligand fixtures/pdb_complexes/3ptb/ligand.fdmol --scoring vinardo
cargo run --release -p fd-cli -- dock --receptor fixtures/pdb_complexes/3ptb/receptor.fdmol \
  --ligand fixtures/pdb_complexes/3ptb/ligand.fdmol --box-json fixtures/pdb_complexes/3ptb/box.json \
  --out-dir /tmp/fd-dock-3ptb --backend cpu --optimizer opt00   # add --backend cuda on a CUDA host
```

`screen --manifest PATH --out-dir DIR` batch-docks a JSON task manifest on one device.
`screen --backend cuda --device-ordinals N[,N...]` validates the list with
`MultiGpuConfig` before the run. One ordinal selects the single-device CUDA
path. A valid list with two or more ordinals exits with code 1 before any task runs.
`dock --refine-direct rescore` evaluates the retained poses on the CPU after either
search backend. `minimize` also attempts bounded CPU local refinement. Both
modes rerank by the direct objective, with feasibility first, and record grid
and direct score components separately.

The `--offline` commands work after the pinned toolchain is installed. They do
not install Rust itself. To build a standalone development CLI:

```bash
cargo build --release --locked --offline -p fd-cli
./target/release/ferrumdock --help
```

`score-pair` uses explicit XS types, manual radii and feature flags, or explicit
AD4 types in `--ad4` mode. It reports one pair contribution in kcal/mol without
inferring chemical atom types. `inspect-pdbqt` checks atom records only. Its
example fixture contains synthetic atom records. The demo minimizes a synthetic
quadratic on the CPU. [Examples](examples/README.md)

## Design and implementation guide

Start with the [documentation map](docs/README.md). It separates implemented
behavior, detailed design drafts, remaining work and unresolved choices.

| Read this | Purpose |
| --- | --- |
| [CLI handoff](docs/cli-handoff.md) | 다음 CLI 코딩 세션에서 실행할 명령과 작업 지시문 |
| [Chemistry and scoring specification](docs/chemistry-and-scoring.md) | Input parsing, chemical typing, radii, topology, scoring and gradients |
| [Prepared input specification](docs/prepared-input-spec.md) | Proposed molecule schema, authoritative graph, atom maps and structural validation |
| [Pose and search specification](docs/search-and-pose-spec.md) | Rotations/torsions, gradient projection, MC state, RNG, budgets and candidate diversity |
| [Architecture](docs/architecture.md) | Rust/CUDA boundaries and future extension contracts |
| [CUDA backend specification](docs/cuda-backend-spec.md) | Device layout, ABI, stream/buffer ownership, errors and profiling |
| [Scoring extension specification](docs/scoring-extension-spec.md) | Native empirical profiles and external adapter design |
| [Implementation plan](docs/implementation-plan.md) / [detailed backlog](docs/implementation-backlog.md) | Milestone status and detailed work items with dependencies and completion evidence |
| [Optimizer experiments](docs/optimizers.md) | BFGS baseline, L-BFGS, line search and first-order candidates |
| [Compatibility and validation](docs/compatibility-and-validation.md) / [benchmark protocol](docs/benchmarks.md) | Support boundaries, numerical agreement and equal-time/equal-quality comparisons |
| [CLI and artifacts](docs/cli-and-artifacts.md) | Command responsibilities, configuration, outputs and complete task accounting |
| [Runtime and release](docs/runtime-and-release.md) | Optional builds, supported environments, failures, packaging and version policy |
| [Decisions](docs/decisions.md) / [open decisions](docs/open-decisions.md) | Accepted scope, draft defaults and choices that need evidence |
| [References](docs/references.md) | Primary sources and pinned upstream versions |
| [Contributor guide](CONTRIBUTING.md) | Local checks, evidence and change discipline |
| [Bootstrap validation](docs/bootstrap-validation.md) | Commands actually run for the bootstrap, and its limits |

## Code map

| Crate | Current responsibility |
| --- | --- |
| `fd-core` | Vectors, objective contract, errors, poses, torsion kinematics and `LocalChart` |
| `fd-chem` | Prepared-input import, atom typing, provenance, molecular-system construction, raw-input parsers and the external preparation runner |
| `fd-scoring` | Analytic Vina/Vinardo molecular scoring, grid and reporting, AD4 pair reference, custom pair terms and external rescoring |
| `fd-optim` | CPU BFGS/L-BFGS/cautious-L-BFGS/ADADELTA, MC search, RMSD clustering, batch scheduler & streaming |
| `fd-cuda` | CUDA driver wrappers, pair/grid kernels, device grid builder, fixed-chart local optimization, shared-grid batch solver and device pool |
| `fd-cli` | `dock`, `screen` (`--backend cpu\|cuda`, `--scoring vina\|vinardo`), PDBQT/SDF/TSV/JSON writers, `inspect-input`, `inspect-prepared`, `prepare-input`, `rescore`, `score-complex`, `score-pair`, `status` |

The prepared-input validation set contains `3ptb`, `1stp`, `1hsg`, and `10gs`.
Project license selection (`D-015`/`Q-019`) and release packaging remain open. See the
[implementation plan](docs/implementation-plan.md) for milestone evidence and the
[release checklist](docs/release-checklist.md) for the verified environment.

## Relationship to existing tools

The design is informed by Vina-family docking and the GPU approaches of
Uni-Dock, Vina-GPU and AutoDock-GPU. GNINA and the GPU engines will be reference
comparators under pinned versions and disclosed preparation settings. Uni-Dock
already supports paired receptor–ligand batches, so that workload is not claimed
as a unique FerrumDock feature. See [references](docs/references.md).

No upstream docking source has been copied into this bootstrap. Published pair
equations are implemented independently. The project license has not yet been
selected, and packages are not published to a registry. Future upstream source
reuse must record provenance and preserve applicable notices.
