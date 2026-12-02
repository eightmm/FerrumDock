# FerrumDock

**A Rust-hosted molecular docking engine under development, with CUDA empirical docking as its first target.**

FerrumDock aims to keep molecular search on the GPU while allowing empirical
scoring functions and local optimizers to evolve independently. Rust will own
input validation, data preparation contracts and scheduling; validated CUDA C++
kernels are the present baseline. Rust-first device kernels via cuda-oxide are
a gated migration proposal ([#15](https://github.com/eightmm/FerrumDock/pull/15)),
not a supported backend yet. AI rescoring and native model inference are later
extensions, not dependencies of the classical docking engine. See the
[staged roadmap](PROJECT.md#staged-product-development--classical-first-ai-later).

현재는 **실험적 단일 복합체 도킹** 단계입니다. 준비된 분자 입력(`fdmol-v1`)에 대해
CPU/CUDA Monte Carlo + 국소 최적화 도킹(`dock`), 단일 장치 배치 도킹(`screen`),
Vina/Vinardo 해석적 scoring, 원시 입력 점검(`inspect-input`)이 동작합니다. 점수는
upstream Vina/GNINA와 동일하지 않으며(해석적 pair 항, 격자 보간 오차 포함), 다중 GPU
확장과 AI rescoring은 아직 없습니다. 최적화기 비교 결과는
[FD-009 보고서](benchmarks/fd009_optimizer_report.md)를 참고하세요.

## Current status

This repository provides **experimental CPU and CUDA single-complex empirical docking**
(`ferrumdock dock --backend cpu|cuda`) on externally prepared `.fdmol` + PDBQT inputs.
It is **not** a GNINA-compatible replacement, does not include chemical perception or
AI rescoring, and has not been benchmarked end-to-end against external docking executables
across a large benchmark set.

| Capability | Status |
| --- | --- |
| Rust workspace, explicit errors, CLI, CPU CI | Implemented (zero external Cargo deps) |
| Analytic Vina and Vinardo pair terms and Cartesian derivatives | Implemented in FP64; analytic rather than spline tables |
| Prepared molecules (`fdmol-v1`): declared graph, torsion tree, XS typing, provenance (FD-001) | Implemented for that profile; preparation and chemical perception stay external |
| Raw-input gateway and `inspect-input` (PDB, PDBQT, SDF V2000) | Inspection and policy checks only; nothing is prepared and no external adapter runs |
| Pose transforms, gradient projection, fixed local chart (FD-002) | Implemented (`fd-core`, `fd-scoring`) |
| Direct and grid molecular objective, `score-complex --scoring vina\|vinardo` (FD-003, FD-014) | CPU reference; crystal-pose comparisons for [Vina](docs/compatibility-and-validation.md#9-fd-00304-stored-vina-reference-comparison) and [Vinardo](docs/compatibility-and-validation.md#92-vinardo-127-crystal-pose-comparison); grid totals are 0.31-0.67 kcal/mol above direct at 0.375 A |
| CPU grid MC search, RMSD/automorphism clustering, batch scheduler & streaming (`fd-optim`) | Implemented (`mc_search`, `rmsd`, `scheduler`, `streaming`); `opt00`-`opt03` |
| CUDA: device receptor-grid build, batched fixed-chart local optimizers `opt00`-`opt03` | Validated on NVIDIA RTX PRO 6000 Blackwell Max-Q (`fd-cuda` live GPU tests, `fd005_profile`, FD-009 benchmark); other GPUs untested |
| `ferrumdock dock` single-complex CLI + PDBQT/SDF/TSV/JSON writers | Implemented: `--backend cpu\|cuda`, `--optimizer opt00`-`opt03`, `--scoring vina\|vinardo`; CUDA never falls back to CPU |
| `ferrumdock screen` batch CLI | Single-device streaming with a receptor-grid cache; no multi-GPU routing |
| Optimizer comparison (FD-009) | Measured on four complexes; no promotion, `opt00` stays the default ([report](benchmarks/fd009_optimizer_report.md)) |
| Multi-GPU live scaling, upstream spline-table parity, AI rescoring, project license (`D-015`) | Not implemented / open |

`ferrumdock dock --backend cuda` and `screen --backend cuda` probe and execute on a real
CUDA driver/device and fail explicitly if unavailable. The checked-in PTX is JIT-compiled by the
driver; `nvcc` is not required. See [docs/release-checklist.md](docs/release-checklist.md)
for the verified environment matrix and [docs/implementation-plan.md](docs/implementation-plan.md)
for milestone evidence.

## Build and run

Install [Rust with rustup](https://www.rust-lang.org/tools/install) and a native
linker. The repository pins Rust **1.85.1** with rustfmt and Clippy. CUDA is not
required to build this bootstrap. Its Rust crates use only the standard library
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

`screen --manifest PATH --out-dir DIR` batch-docks a JSON task manifest on one device; see
`ferrumdock --help` for the full option list.

The `--offline` commands work after the pinned toolchain is installed. They do
not install Rust itself. To build a standalone development CLI:

```bash
cargo build --release --locked --offline -p fd-cli
./target/release/ferrumdock --help
```

The pair command uses explicit XS types or manual radii/feature flags. It does
not infer chemical atom types. Its energy is one pair contribution in kcal/mol,
not a binding affinity. PDBQT inspection checks atom records only; the included
fixture is synthetic and is not a prepared molecule. The demo minimizes a
synthetic quadratic on the CPU. See [examples](examples/README.md).

## Design and implementation guide

Start with [PROJECT.md](PROJECT.md) for the current roadmap, verified main scope and active PR dependencies, and [AGENTS.md](AGENTS.md) for implementation rules. The [documentation map](docs/README.md) separates implemented behavior, design drafts, remaining work and unresolved choices.

| Read this | Purpose |
| --- | --- |
| [CLI handoff](docs/cli-handoff.md) | 다음 CLI 코딩 세션에서 실행할 명령과 작업 지시문 |
| [Chemistry and scoring specification](docs/chemistry-and-scoring.md) | Input parsing, chemical typing, radii, topology, scoring and gradients |
| [Prepared input specification](docs/prepared-input-spec.md) | Proposed molecule schema, authoritative graph, atom maps and structural validation |
| [Pose and search specification](docs/search-and-pose-spec.md) | Rotations/torsions, gradient projection, MC state, RNG, budgets and candidate diversity |
| [Architecture](docs/architecture.md) | Rust/CUDA boundaries and future extension contracts |
| [CUDA backend specification](docs/cuda-backend-spec.md) | Device layout, ABI, stream/buffer ownership, errors and profiling |
| [Scoring extension specification](docs/scoring-extension-spec.md) | Native empirical profiles and deferred model adapter capabilities |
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
| `fd-chem` | Prepared-input import, atom typing, provenance, molecular-system construction and the raw-input gateway |
| `fd-scoring` | Vina pair terms, molecular objective, receptor grid, `FixedChartObjective` and reporting forms |
| `fd-optim` | CPU BFGS/L-BFGS/cautious-L-BFGS/ADADELTA, MC search, RMSD clustering, batch scheduler & streaming |
| `fd-cuda` | CUDA driver wrappers, pair/grid evaluation kernels, device grid builder, batched fixed-chart `opt00`-`opt03` (`local_opt`), `fd009_optimizer_bench` example |
| `fd-cli` | `dock`, `screen` (`--backend cpu\|cuda`, `--scoring vina\|vinardo`), PDBQT/SDF/TSV/JSON writers, `inspect-input`, `inspect-prepared`, `score-complex`, `status` |

FD-001 through FD-011, FD-013 and the Vinardo part of FD-014 are implemented for the
single-complex and single-device prepared-input scope (four real-PDB complexes: `3ptb`,
`1stp`, `1hsg`, `10gs`). Latest verification: `cargo test --workspace --locked --offline`
passes 235 tests (13 live-GPU tests ignored by default; they pass on an RTX PRO 6000 Blackwell
Max-Q, CC 12.0, driver 580.178.04). Multi-GPU scaling, upstream spline-table parity, AI
rescoring and the project license (`D-015`) remain open. See
[docs/implementation-plan.md](docs/implementation-plan.md) and
[docs/release-checklist.md](docs/release-checklist.md).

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
