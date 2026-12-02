# FerrumDock

**A Rust-hosted molecular docking engine under development, with CUDA empirical docking as its first target.**

FerrumDock accelerates empirical docking with CUDA while keeping scoring and
optimizers independently selectable. Rust handles input validation, scheduling
and Monte Carlo search. CUDA kernels build receptor grids and run batched local
optimization. External final rescoring is optional. The validated kernels are
CUDA C++ with bundled PTX. A gated Rust-first CUDA kernel migration (`CR-00..CR-08`)
is proposed in [CUDA Rust migration](docs/cuda-rust-migration.md) and not implemented.

현재는 **실험적 도킹** 단계입니다. 준비된 `fdmol-v1` 입력으로 CPU/CUDA
단일 복합체 도킹(`dock`)과 배치 스크리닝(`screen`)을 실행할 수 있습니다.
CUDA 다중 장치 스크리닝은 장치별 스레드에 작업을 정적으로 분배합니다.
기록된 실장치 검증은 GPU 1대이며 물리 GPU 2대 이상의 실행과 scaling은
검증이 남아 있습니다. Vina/Vinardo는 해석식 pair 항을 사용합니다.
[프로젝트 개요](PROJECT.md), [릴리스 검증](docs/release-checklist.md)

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
| CPU analytic Vina/Vinardo pair terms, direct objective and receptor grids (FD-003.04, FD-014.02) | Crystal-pose references for both profiles, including four versioned `vinardo_reference.json` fixtures and release Vinardo grid convergence from 0.375 to 0.1875 A. [Validation](docs/compatibility-and-validation.md#92-vinardo-127-crystal-pose-comparison) |
| CUDA receptor-grid build and fixed-chart local optimizers `opt00`–`opt03` | Single-GPU Blackwell evidence. FP32 grid inputs explain the Vina residual at the hard 8 A cutoff, with FP64 accumulation. [Cutoff proof](docs/compatibility-and-validation.md#93-gpu-grid-8-a-cutoff-residual-root-cause) |
| Single-complex `dock` (FD-008, Q-007) | CPU/CUDA grid search, Vina/Vinardo, PDBQT/SDF/TSV/JSON artifacts, and optional CPU final direct rescoring or minimization via `--refine-direct none\|rescore\|minimize` (default `none`). FD-008.04 records 86 total CUDA and PyPI `vina 1.2.7` runs. [Comparison](benchmarks/fd008_upstream_comparison.md) |
| Optimizer comparison (FD-009) | Four complexes, seeds 42–44 and automorphism-corrected RMSD. CUDA `opt01` history `m = 3, 5, 7` measured, `m = 11` rejected at `FD_LBFGS_MAX_HISTORY=7`. `opt00` remains the default. [Report](benchmarks/fd009_optimizer_report.md), [manifest](benchmarks/fd009_manifest.json) |
| `screen` and CUDA batch solver (FD-010) | The single-device CLI records atom/torsion buckets, stage timings and receptor-grid cache metrics. The separate `cross_ligand` library solver can pack compatible requests for the same ligand into a shared-grid launch. [CLI benchmark](benchmarks/fd010_screening_report.md), [solver](crates/fd-cuda/src/cross_ligand.rs) |
| Screening runtime (FD-010/011, PRs #7/#9/#11) | `--prep-prefetch` and `--output-worker` enable CPU workers. `--host-budget-mib` and `--device-budget-mib` set nominal scheduler budgets. `--devices`/`--device-ordinals` routes tasks to thread-owned CUDA shards and returns rows in manifest order. The library pool has one-live-GPU and simulated 2/4-device tests. Physical 2+ GPU execution and scaling remain unverified. [Prefetch](docs/prepared-prefetch.md), [Device runtime](docs/multi-device-runtime.md), [Output worker](docs/output-worker.md) |
| Heterogeneous packing and geometry scaling (PRs #12/#13) | `fd-cuda::heterogeneous` checks host ranges for different ligands, and `fd-core::geometry_metric` provides CPU fixed-chart scaling. A heterogeneous CUDA solver, device-resident MC and molecular use of the scaling reference remain open. [Device search](docs/device-resident-search-next.md), [Geometry experiment](docs/geometry-aware-optimizer.md) |
| External final rescoring (FD-012.01/.02) | `rescore` runs the no-gradient `fd-rescore-batch-v1` subprocess through `fd_scoring::rescore`. External predictions retain their declared direction and scale separately from empirical scores. Trained model weights are unimplemented. [Rescorer](crates/fd-scoring/src/rescore.rs) |
| AD4 and custom terms (FD-014.03/.04) | `score-pair --ad4 --ad4-a TYPE --ad4-b TYPE --distance ANGSTROM` evaluates CPU AutoDock 4.2 pair energies and Cartesian gradients via `fd_scoring::ad4`. The library also provides seven composable CPU pair terms. AD4 GPU grids and docking are unimplemented. [AD4](crates/fd-scoring/src/ad4.rs), [custom terms](crates/fd-scoring/src/custom.rs) |
| Raw-input gateway and external preparation | `inspect-input` accepts `pdb`, `pdbqt`, `sdf` (V2000/V3000), `mmcif` (`_atom_site`) and single-frame `xyz`. XYZ reports `inspected-only` without preparation policy enforcement because it carries no chain, bond or model state. `prepare-input` uses the `fd_chem::prep_adapter` subprocess runner to validate external `fdmol-v1` and PDBQT output. [Gateway](crates/fd-chem/src/gateway.rs), [runner](crates/fd-chem/src/prep_adapter.rs) |

Optional standalone tools cover selected PDB/SDF/SMILES preparation under
pinned RDKit/Meeko (PR #8) and prepared single-complex latency comparisons
with local FerrumDock, GNINA and Uni-Dock binaries (PR #10). Current policy
tests run without those dependencies. Live bridge and external-engine runs
remain pending. [Preparation bridge](docs/raw-preparation-bridge.md),
[Benchmark runner](docs/external-benchmark-runner.md)

`dock --backend cuda` and `screen --backend cuda` require a real CUDA
driver and device. The driver JIT-compiles bundled PTX, so ordinary CUDA
execution needs no `nvcc`. [Verified environments](docs/release-checklist.md)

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
  --out-dir /tmp/fd-dock-3ptb --backend cpu --optimizer opt00   # use --backend cuda on a CUDA host
```

`screen --manifest PATH --out-dir DIR` batch-docks prepared tasks. With
`--backend cuda`, list one CUDA ordinal to select that device or two or more
visible ordinals to run static shards. `--devices` is an alias for
`--device-ordinals`. Argument, manifest-content and output-conflict checks
exit 2 before discovery. Driver discovery errors or invisible ordinals
exit 1. [CLI and exit codes](docs/cli-and-artifacts.md#inputs-execution-and-exit-codes)

`dock --refine-direct rescore` evaluates retained poses on the CPU after
either search backend. `minimize` also attempts bounded CPU local refinement.
Both modes rerank by the direct objective, with feasibility first, and record
grid and direct score components separately.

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

See the project charter for scope and current gates, and the documentation
map for component contracts and reports.
[PROJECT.md](PROJECT.md), [AGENTS.md](AGENTS.md), [Documentation map](docs/README.md)

| Read this | Purpose |
| --- | --- |
| [CLI handoff](docs/cli-handoff.md) | 다음 CLI 코딩 세션에서 실행할 명령과 작업 지시문 |
| [Chemistry and scoring specification](docs/chemistry-and-scoring.md) | Input parsing, chemical typing, radii, topology, scoring and gradients |
| [Prepared input specification](docs/prepared-input-spec.md) | Proposed molecule schema, authoritative graph, atom maps and structural validation |
| [Pose and search specification](docs/search-and-pose-spec.md) | Rotations/torsions, gradient projection, MC state, RNG, budgets and candidate diversity |
| [Architecture](docs/architecture.md) | Rust/CUDA boundaries and future extension contracts |
| [CUDA backend specification](docs/cuda-backend-spec.md) | Device layout, ABI, stream/buffer ownership, errors and profiling |
| [CUDA Rust migration RFC](docs/cuda-rust-migration.md) | Proposed gated `CR-00..CR-08` move from the CUDA C++ validated baseline to Rust-authored kernels |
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

## CLI commands

- Run docking or screening with `dock` and `screen`.
- Inspect inputs and type registries with `atom-types`, `inspect-pdbqt`,
  `inspect-prepared` and `inspect-input`.
- Run external adapters with `prepare-input` and `rescore`.
- Evaluate reference scores with `score-complex` and `score-pair`.
- Check build capabilities, validate a dry-run configuration or exercise the
  CPU optimizer with `status`, `plan` and `demo`.

[Complete syntax and artifacts](docs/cli-and-artifacts.md#1-current-command-surface)

## Code map

| Crate | Current responsibility |
| --- | --- |
| `fd-core` | Vectors, objective contract, errors, poses, torsion kinematics, `LocalChart` and the CPU geometry metric |
| `fd-chem` | Prepared-input import, atom typing, provenance, molecular-system construction, raw-input parsers and the external preparation runner |
| `fd-scoring` | Analytic Vina/Vinardo molecular scoring, grid and reporting, AD4 pair reference, custom pair terms and external rescoring |
| `fd-optim` | CPU BFGS/L-BFGS/cautious-L-BFGS/ADADELTA, MC search, RMSD clustering, batch scheduler & streaming |
| `fd-cuda` | CUDA driver wrappers, pair/grid kernels, device grid builder, fixed-chart local optimization, shared-grid batch solver, heterogeneous host packing and device pool |
| `fd-cli` | 13 commands, validation, prepared screening workers, PDBQT/SDF/TSV/JSON writers and adapters |
| `kernels/` | CUDA C++ numerical kernels and bundled PTX |
| Optional Python tools | `tools/prepare_input.py` and `benchmarks/compare_engines.py` |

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

The empirical references independently implement published pair equations.
The workspace sets `publish = false` while the project license is undecided.
Future upstream source reuse must record provenance and preserve applicable
notices.
