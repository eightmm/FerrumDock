# FerrumDock

**A Rust-hosted molecular docking engine under development, with CUDA empirical docking as its first target.**

FerrumDock aims to keep molecular search on the GPU while allowing empirical
scoring functions and local optimizers to evolve independently. Rust will own
input validation, data preparation contracts and scheduling; CUDA C++ will own
the computational kernels. AI rescoring is a later extension, not a dependency
of the initial docking engine.

현재는 **CPU 기준 구현** 단계입니다. 준비된 분자 입력(`fdmol-v1`), pose
변환과 gradient, receptor grid를 포함한 분자 objective를 CPU에서 계산하고,
CUDA pair/grid 평가 prototype이 있습니다. 도킹 탐색과 pose 출력은 아직 없습니다.

## Current status

This repository is an initial reference implementation, **not a working GPU
docking application or a GNINA-compatible replacement**. It makes no speedup or
docking-accuracy claim.

| Capability | Status |
| --- | --- |
| Rust workspace, explicit errors, CLI, CPU CI | Implemented |
| Analytic Vina pair terms and Cartesian derivatives | Implemented in FP64 |
| Prepared molecules (`fdmol-v1`): declared graph, torsion tree, XS typing, provenance (FD-001) | Implemented for that profile; preparation and chemical perception stay external |
| Pose transforms, gradient projection, fixed local chart (FD-002) | CPU reference |
| Direct and grid molecular objective, reporting forms, `score-complex` (FD-003) | CPU reference |
| Prepared 10GS, 3PTB, 1STP, 1HSG complexes with stored Vina 1.2.7 scores | Crystal-pose [comparison](docs/compatibility-and-validation.md#9-fd-00304-stored-vina-reference-comparison): `direct` totals within 0.006 kcal/mol; the 0.375 A grid is 0.33–0.55 higher |
| Complete Vina/GNINA scoring agreement | Not established |
| BFGS, L-BFGS, cautious L-BFGS, ADADELTA | CPU Euclidean references; no docking comparison. BFGS also runs on the molecular objective through the chart |
| CUDA pair and grid pose evaluation (FD-004a) | [Prototype](kernels/README.md); not validated acceleration |
| Monte Carlo search, pose output, real molecular docking | Not implemented |
| Alternate line-search research (CLS), AI rescoring, model adapters, multi-GPU | Deferred |

`ferrumdock dock` deliberately returns an error. `plan` prints a design-only
configuration. Neither generates poses. `score-complex` scores only the input
pose; its output is not an established Vina affinity.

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
```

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
| [Scoring extension specification](docs/scoring-extension-spec.md) | Native empirical profiles and deferred model adapter capabilities |
| [Implementation plan](docs/implementation-plan.md) / [detailed backlog](docs/implementation-backlog.md) | Milestone status and detailed work items with dependencies and completion evidence |
| [Optimizer experiments](docs/optimizers.md) | BFGS baseline, L-BFGS, line search and first-order candidates |
| [Compatibility and validation](docs/compatibility-and-validation.md) / [benchmark protocol](docs/benchmarks.md) | Support boundaries, numerical agreement and equal-time/equal-quality comparisons |
| [CLI and artifacts](docs/cli-and-artifacts.md) | Command responsibilities, configuration, outputs and complete task accounting |
| [Runtime and release](docs/runtime-and-release.md) | Optional builds, supported environments, failures, packaging and version policy |
| [Decisions](docs/decisions.md) / [open decisions](docs/open-decisions.md) | Accepted scope, draft defaults and choices that need evidence |
| [References](docs/references.md) | Primary sources and pinned upstream versions |
| [Contributor guide](CONTRIBUTING.md) | Local checks, evidence and change discipline |
| [Bootstrap validation](docs/bootstrap-validation.md) | Commands actually run, 26 passing tests and current limits |

## Code map

| Crate | Current responsibility |
| --- | --- |
| `fd-core` | Vectors, objective contract, errors, poses, torsion kinematics and local chart |
| `fd-chem` | Prepared-input import, atom typing, provenance and molecular-system construction |
| `fd-scoring` | Vina pair terms, molecular objective, receptor grid and reporting forms |
| `fd-optim` | Generic CPU optimizer references and termination accounting |
| `fd-cuda` | CUDA driver wrappers and evaluation prototypes; docking unavailable |
| `fd-cli` | Status, proposed configurations, input inspection, scoring and demonstrations |

FD-001 and FD-002 are implemented within their documented CPU profiles. FD-003
is implemented as a CPU reference, with its upstream comparison
(**FD-003.04**) only partly done: no per-term or gradient references yet.
FD-004a prototype code exists, but the FD-004 items still need their completion
evidence, including recorded real-GPU validation. FD-005 then records whether
the measurements justify the device search loop. A full independent CPU docking
engine is not a prerequisite. See the
[implementation plan](docs/implementation-plan.md).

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
