# FerrumDock

**A Rust-hosted molecular docking engine under development, with CUDA empirical docking as its first target.**

FerrumDock aims to keep molecular search on the GPU while allowing empirical
scoring functions and local optimizers to evolve independently. Rust will own
input validation, data preparation contracts and scheduling; CUDA C++ will own
the computational kernels. AI rescoring is a later extension, not a dependency
of the initial docking engine.

현재는 **설계 문서와 실행 가능한 CPU 수치 기준 코드**를 마련한 단계입니다.
원자 타입과 준비된 분자 입력의 규칙을 정의하고, 작은 CUDA energy/gradient
prototype으로 가속 가능성을 확인한 뒤 도킹 탐색을 구현합니다.

## Current status

This repository is an initial reference implementation, **not a working GPU
docking application or a GNINA-compatible replacement**. It makes no speedup or
docking-accuracy claim.

| Capability | Status |
| --- | --- |
| Rust workspace, explicit errors, CLI, CPU CI | Implemented |
| Analytic Vina pair terms and Cartesian derivatives | Implemented in FP64; isolated pair reference |
| Generic Euclidean BFGS with bounded Armijo backtracking | Implemented and tested on synthetic objectives |
| PDBQT atom-record parsing and explicit type registry | Initial inspection/reference layer; see chemistry specification |
| Full molecule preparation, atom typing from chemical topology, torsion construction | Planned |
| Complete Vina/GNINA scoring agreement | Not established |
| CUDA energy/gradient, Monte Carlo search, real molecular docking | Not implemented |
| L-BFGS, alternate line searches, ADADELTA | Defined comparison experiments; not implemented |
| AI rescoring, model adapters, multi-GPU | Deferred |

`ferrumdock dock` deliberately returns an error. `plan` prints a design-only
configuration. Neither generates poses. The pair scorer and optimizer demo are
development references, not docking benchmarks.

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
| [Universal input gateway](docs/universal-input-spec.md) | Planned raw protein/ligand input and independent preparation/typing extension |
| [Prepared input specification](docs/prepared-input-spec.md) | Proposed molecule schema, authoritative graph, atom maps and structural validation |
| [Pose and search specification](docs/search-and-pose-spec.md) | Rotations/torsions, gradient projection, MC state, RNG, budgets and candidate diversity |
| [Architecture](docs/architecture.md) | Rust/CUDA boundaries and future extension contracts |
| [CUDA backend specification](docs/cuda-backend-spec.md) | Device layout, ABI, stream/buffer ownership, errors and profiling |
| [Scoring extension specification](docs/scoring-extension-spec.md) | Native empirical profiles and deferred model adapter capabilities |
| [Implementation plan](docs/implementation-plan.md) / [detailed backlog](docs/implementation-backlog.md) | Milestone status and 82 remaining work items with dependencies and completion evidence |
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
| `fd-core` | Vectors, numerical objective contract, score metadata and errors |
| `fd-chem` | Initial prepared-input inspection and explicit atom-type definitions |
| `fd-scoring` | Five Vina pair terms, analytic gradients and a synthetic objective |
| `fd-optim` | Generic CPU BFGS + Armijo reference and termination accounting |
| `fd-cuda` | Explicit unavailable-backend boundary; no CUDA kernels yet |
| `fd-cli` | Status, proposed configurations and reference demonstrations |

The next full milestone is **FD-001: prepared molecular inputs and provenance**.
Its next increment is **FD-001.01: prepared schema and stable atom maps**, using
the [prepared-input draft](docs/prepared-input-spec.md).
Atom records alone are insufficient: bonds, hydrogen policy, typing rules,
torsion ownership, exclusions and stable atom identity must be defined before
device scoring can be trusted. FD-004 then builds a small CUDA evaluation
prototype; FD-005 records whether the measurements justify implementing the
complete device search loop. A full independent CPU docking engine is not a
prerequisite for that experiment.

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
