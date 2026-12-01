# Architecture draft

Status: accepted direction; device execution, search and docking below are planned. Updated 2026-12-02.

**FerrumDock is starting with empirical docking acceleration.** Rust owns the host runtime; CUDA C++ is the intended implementation language for expensive device operations. Extensible scoring and optimization interfaces support that goal. AI model integration is deferred.

현재 목표는 기존 empirical scoring을 사용하는 도킹을 GPU에서 효율적으로 실행하는 것이다. AI 모델을 지금 구현하지 않고, 나중에 scorer를 추가할 수 있는 데이터 및 실행 경계만 확보한다.

Use the [document index](README.md) for detailed prepared-input, pose/search,
CUDA, scoring-extension and CLI/output contracts. This document owns the overall
boundaries; detailed work and evidence live in [the backlog](implementation-backlog.md).

## 1. What exists now

The workspace supplies prepared input (`fdmol-v1`, FD-001), pose geometry (`LocalChart`, FD-002), direct/grid molecular scoring (FD-003), CUDA pair/grid evaluation and batched fixed-chart BFGS (`local_opt`, FD-004/005/006), CPU MC search/RMSD/scheduler/streaming (`fd-optim`, FD-007/009/010/011), and single-complex docking CLI + PDBQT/SDF/TSV/JSON writers (`ferrumdock dock --backend cpu|cuda`, FD-008/013).

| Component | Current status | Remaining scope |
| --- | --- | --- |
| `fd-core` | Vectors, errors, `Objective`; poses, torsion kinematics, gradient projection and `LocalChart` | Multi-ligand / flexible-receptor geometry (deferred) |
| `fd-chem` | Strict PDBQT record/document parsers; AD4/XS registries; `fdmol-v1` prepared import with declared topology, atom maps, typing, provenance and system construction | Further input formats and chemistry profiles |
| `fd-scoring` | Vina pair terms; direct and trilinear-grid molecular objective, reporting forms, `FixedChartObjective` | Upstream spline-table parity mode; grid persistence |
| `fd-optim` | CPU BFGS/L-BFGS/cautious-L-BFGS/ADADELTA, MC search (`mc_search`), receptor-frame/automorphism RMSD (`rmsd`), batch scheduler & streaming (`scheduler`, `streaming`) | Controlled equal-time/quality benchmark ablations |
| `fd-cuda` | Driver wrappers, pair/grid kernels, and batched fixed-chart BFGS (`local_opt`) validated on RTX PRO 6000 Blackwell | CUDA `opt01`–`opt03` kernels; device-resident MC loop |
| `fd-cli` | Single-complex `dock` (`--backend cpu` `opt00`–`opt03`; `--backend cuda` `opt00`), PDBQT/SDF/TSV/JSON writers, `inspect-prepared`, `score-complex`, `status`, `plan` | Multi-receptor streaming CLI exposure; external rescoring adapter |

There is no chemical perception or preparation, established full Vina/GNINA parity, multi-receptor streaming CLI command, CUDA `opt01`–`opt03` support, or AI model execution. `--backend cuda` fails explicitly if CUDA driver/device initialization fails and never falls back to CPU. Four prepared RCSB complexes (10GS, 3PTB, 1STP, 1HSG) have a [partial crystal-pose comparison](compatibility-and-validation.md#9-fd-00304-stored-vina-reference-comparison) and end-to-end smoke runs on `3ptb` and `10gs`.

The six-crate split separates chemistry preparation contracts from numerical computation. Search, batching, and Python bindings need not become separate crates until real code establishes a useful boundary. [chemistry-and-scoring.md](chemistry-and-scoring.md) defines input fields, typing policies, pair formulas, molecular accounting, and reporting requirements.

The numerical interface currently consists of `fd_core::Objective` with a dimension and a joint value/gradient evaluation. `fd_scoring::VinaPairScorer` evaluates explicitly typed atom pairs, and `fd_scoring::Quadratic` supports the synthetic optimizer demo. Score metadata records direction, unit, and gradient support; it does not imply a full plugin runtime. `fd_scoring::FixedChartObjective` adapts the molecular search objective to `Objective` through a fixed local chart. Crate dependencies stay acyclic: `fd-core` <- `fd-scoring` <- `fd-chem` <- `fd-cli`.

The pair reference has a hard 8 Å center-distance cutoff and rejects coincident atom centers because their Cartesian derivative is undefined. Piecewise term boundaries have an explicit derivative convention in source. It does not infer atom radii, donors/acceptors, hydrophobicity, or any other chemistry from coordinates.

## 2. Intended execution model

```mermaid
flowchart TD
    CLI["CLI or library caller"] --> HOST["Rust validation and scheduling"]
    HOST --> PREP["Prepared molecular data"]
    PREP --> GPU["CUDA molecular state"]
    GPU --> SEARCH["Mutation and acceptance"]
    SEARCH --> LOCAL["Local optimization"]
    LOCAL --> SCORE["Energy and derivatives"]
    SCORE --> LOCAL
    LOCAL --> SEARCH
    SEARCH --> POSES["Candidate poses"]
    POSES --> HOST
    POSES -. "future batched interface" .-> RESCORE["External rescoring"]
```

The device search loop should retain coordinates, torsion state, random-generator state, scoring data, and optimizer workspace on the GPU. A host decision for every atom interaction, optimizer iteration, or MC trial would defeat that design. Occasional host launches, batch scheduling, and result transfers remain normal.

The initial prototype is **not required to implement this entire loop**. First establish that CUDA energy and gradient evaluation is correct and useful at realistic batch sizes. The implementation plan uses that result to justify the larger search engine.

### Native execution

Choose supported scorer, optimizer, precision, and kernel layout before a kernel launch. Compile-time specialization or a small set of explicit kernel variants can preserve modular source code without introducing dynamic host dispatch inside a device loop. Rust traits describe host orchestration and CPU reference behavior; they do not make arbitrary Rust callbacks callable by CUDA kernels.

A fused or persistent kernel is an optimization candidate, not a mandatory architecture rule. Register pressure, optimizer state, long-running blocks, and variable iteration counts can make several kernels faster. Measure before committing to one layout.

### Later external execution

External rescoring consumes candidate batches after a documented synchronization boundary. It may operate without gradients. A future model used for local refinement must additionally supply a consistent differentiable objective. A model used inside search needs a separate batched/chunked execution strategy; a Python callback at each native search step is not an acceptable default.

## 3. Molecular state and geometry contract

The first full docking scope is one flexible ligand against a rigid receptor in a specified search box. Flexible receptor residues, covalent docking, macrocycle closure, and simultaneous ligand docking are separate later decisions.

| Quantity | Contract |
| --- | --- |
| Cartesian coordinates | Angstroms, explicit receptor/ligand coordinate frame |
| Translation | Three Cartesian components in angstroms |
| Orientation | Unit quaternion storage; three-component tangent rotation updates in radians |
| Torsions | Radians, explicit parent/child bond ordering and moving-atom subtree |
| Atom identity | Stable prepared-input index; output preserves an inverse mapping |
| Atom types | Named typing scheme plus version and preparation provenance |
| Partial charges | Named charge model when required by the scorer |
| Search box | Center and positive extents in angstroms; documented boundary penalty |
| Rigid-ligand degrees of freedom | Six; with `T` independent torsions, `D = 6 + T` |

That degrees-of-freedom formula assumes the declared single-ligand scope. A quaternion has four storage components but contributes three optimization degrees of freedom. Do not optimize four unconstrained quaternion entries as if they were independent molecular coordinates.

For `X = f(q)`, convert Cartesian derivatives using `g_q = J(q)^T g_X`. Test this transformation against finite differences for translation, tangent rotations, and each torsion. Rotation updates require normalization and a consistent convention; torsions require periodic wrapping. Quasi-Newton history must not treat an angle wrap or a quaternion sign flip as a large physical displacement. Changes of tangent frame need a defined transport or reset policy.

Hydrogen placement, protonation, aromaticity, atom typing, bond order, rotatable-bond selection, intramolecular exclusions, and receptor preparation materially affect results. The first implementation should accept explicitly prepared fixtures and record their provenance. It should not silently guess these properties from coordinates or attempt to replace a chemistry toolkit during the CUDA prototype. `fdmol-v1` import handles `ROOT/BRANCH/TORSDOF` and AD4-to-XS typing from a declared graph; it does not perform that external preparation.

## 4. Scoring contracts

The following are architectural capabilities, not a promise that all named Rust traits already exist.

| Role | Required output | Restrictions |
| --- | --- | --- |
| Search objective | One objective value per pose | Acceptance semantics, units, and direction must be explicit |
| Local optimization objective | Value and derivatives of the same objective | Coordinates, gradient units, and numerical policy must agree |
| Pose rescoring | One or more named outputs per pose | Gradients optional; ranking direction declared per output |

A scorer descriptor should identify implementation version, parameter set, atom-typing requirements, supported precision, cutoff treatment, gradient support, batching support, and score units/direction. A neural probability, predicted affinity, and empirical energy must remain separate named quantities unless a calibrated combination is deliberately specified and validated. Changing a label or negating a score does not make it a compatible thermodynamic energy.

The native scoring implementation must distinguish:

- Receptor interactions that can be represented on a fixed grid.
- Ligand internal pair interactions and exclusions.
- Coordinate-independent corrections and any reported-score normalization.
- Box or constraint penalties used during search.
- Any final direct-interaction refinement that differs from grid search.

**The bootstrap pair reference is not the full Vina function.** Full compatibility additionally depends on preparation, typing, intramolecular terms, conformational corrections, grid construction/interpolation, boundary handling, and search/refinement behavior. Pairwise energy agreement alone is insufficient. Upstream references are listed in [references.md](references.md).

Grid interpolation and its derivative must be tested as a pair. Do not compare an interpolated energy to a gradient of an unrelated analytic potential. A different cutoff or smoothing policy is a model change and requires an explicit name or compatibility mode.

## 5. Optimizer and search contracts

The local optimizer owns step directions, line search, history/workspace, stopping rules, and objective-evaluation budgets. It returns a termination reason, best valid state, and evaluation counts. In the CPU references, line-search methods return the last accepted point (their energies do not increase) and ADADELTA returns its lowest-energy state. Nonfinite values, exhausted budgets, line-search failure, and successful convergence are different outcomes.

Global search owns initialization, mutation, independent trajectories, MC acceptance, candidate retention, and diversity. An optimizer replacement can alter the distribution of local minima even if the scoring formula is unchanged. Therefore local numerical tests and end-to-end docking-quality tests serve different purposes.

Start with full BFGS plus a documented Armijo rule as the comparison reference. Treat L-BFGS, other line searches, and ADADELTA as experiments. [optimizers.md](optimizers.md) defines the comparison order. Generic Euclidean BFGS tests are useful scaffolding; they do not establish GNINA parity or molecular convergence.

## 6. GPU data and scheduling

Initial device work should use FP32 only after comparison against the FP64 CPU reference. Do not use mixed precision or relaxed math merely because it compiles faster. Record precision and compiler math flags with each result.

Benchmark thread-per-pose, warp-per-pose, and cooperative block layouts on representative atom/torsion counts. Structure-of-arrays, compact pair lists, size/torsion bucketing, and receptor-grid reuse are candidates. They are not performance results.

Memory must have explicit ownership and lifetime. A device buffer cannot outlive its CUDA context or be recycled while outstanding work uses it. APIs must state device ID, stream, shape, strides, dtype, ownership, and completion semantics. A later DLPack adapter can share compatible storage, but it does not eliminate layout conversions or synchronization requirements automatically.

Begin with one receptor and one GPU. Heterogeneous receptor batches and multiple GPUs come after correctness and a measured single-GPU bottleneck. Independent work distribution is preferable to cross-GPU synchronization in the inner search loop.

Heterogeneous receptor batching is a useful workload, not a claimed unique feature: Uni-Dock already documents paired receptor–ligand batch mode. Include that implementation in relevant comparisons [R7](references.md#r7--uni-dock).

## 7. Compatibility and release language

Use capability labels supported by evidence:

- **Reference component:** isolated calculations with tests and declared assumptions.
- **Experimental docking:** end-to-end poses exist, with documented unsupported chemistry.
- **Validated GPU backend:** CPU/GPU numerical tests and real workload benchmarks pass.
- **Compatible with a named upstream version:** an explicit compatibility report identifies the version, preparation, parameters, tolerances, and behavioral differences.

The current label is **reference component**. No release should describe CUDA, docking, a scorer, or an optimizer as supported solely because an enum or configuration field names it.
