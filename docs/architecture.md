# Architecture and implementation boundaries

Snapshot: 2026-12-13, main `b64559ef8835d40b3d7cf5ae7fe0234901d08c04` (#206).
Read [PROJECT.md](../PROJECT.md), [README](../README.md), the [capability registry](../crates/fd-cli/src/capability.rs) and the workstream evidence before making support claims. The registry is an admission contract, not a substitute for exact binary/hardware qualification.

FerrumDock is an experimental empirical docking engine for Linux x86-64 CPU and NVIDIA CUDA. Rust owns the host and numerical runtime; the sole current CUDA backend uses bundled PTX generated from Rust-authored kernels via cuda-oxide (see [migration](cuda-rust-migration.md)). CUDA C++ is historical, not a second backend. External AI rescoring is retired. Native AI inference and data fitting (#40) are deferred.

The [documentation index](README.md) maps the prepared-input, pose and search, CUDA, scoring-extension and CLI artifact contracts. This document owns the overall boundaries. Detailed work and evidence live in the [implementation backlog](implementation-backlog.md).

## 1. Existing component boundaries

| Component | Current main scope | Remaining integration |
| --- | --- | --- |
| fd-core | Pose/chart, geometry, canonical result identity/schema | Shared finalization and result identity across execution modes |
| fd-chem | Prepared graph, native restricted ligand/receptor preparation, embedding and rotamers | Broader verified chemistry, typed raw-to-dock integration |
| fd-scoring | CPU FP64 Vina/Vinardo, AD4 and experimental FerrumScore terms, gradients, grids and side-chain objective | Upstream parity, qualified interaction and bonded terms |
| fd-optim | CPU local optimizers, MC/LGA/CSA and research policies, RMSD, scheduler, telemetry | Controlled policy/optimizer selection and exact work ledger |
| fd-cuda | Rust PTX, device owner sessions, prepared resident MC, opt-in population search, packed mixed-ligand runtime | CR-06 numerical gate, resident profile coverage, sustained/multi-device qualification |
| fd-cli | Prepared docking and screening, opt-in pocket/ensemble workflows, native preparation commands, legacy and partial canonical result sinks | One request/configuration, candidate lifecycle, all canonical sinks and recovery |

No general raw-to-dock support, complete Vina/GNINA parity, all-profile CUDA support, or portable hardware qualification is implied. Explicit CUDA never silently falls back to CPU. See the [current CLI contract](cli-and-artifacts.md) and [workstreams](workstreams/README.md).

Backlog identifiers cover prepared input (FD-001), pose geometry (FD-002), molecular scoring (FD-003), the CUDA prototype, feasibility decision and local optimizer (FD-004 to FD-006), search (FD-007), the docking CLI (FD-008), optimizer experiments (FD-009), screening and multiple GPUs (FD-010, FD-011), the retired external rescoring adapter (FD-012), release (FD-013) and additional empirical profiles (FD-014).

Normal [Cargo](../Cargo.toml) dependencies are acyclic. `fd-scoring` and `fd-optim` depend on `fd-core`. `fd-chem` and `fd-cuda` each depend on `fd-core` and `fd-scoring`. `fd-cli` depends on all five other crates.

## 2. Common execution model

```mermaid
flowchart TD
    IN["Prepared or admitted raw input"] --> GRAPH["Validated typed graph and identity"]
    GRAPH --> PLAN["Resolved scientific configuration and execution plan"]
    PLAN --> CPU["CPU reference runtime"]
    PLAN --> GPU["NVIDIA CUDA owner sessions"]
    CPU --> CAND["Candidates and counted work"]
    GPU --> CAND
    CAND --> FINAL["Common finalization: hard refine, validate, rank, cluster"]
    FINAL --> SINK["Canonical result sink and terminal accounting"]
    SINK --> EXPORT["SDF / TSV / interoperability export"]
```

This is the convergence target, not a claim that every path is already wired. Main has partial canonical support. Existing prepared input and legacy output remain supported until explicitly qualified cutover. The resident loop retains supported coordinates, torsion state, RNG and local workspace on device. Host orchestration handles bounded admission and safe completion; no per-iteration Python callbacks. Preserve exact scorer, precision, scientific budget, task/attempt identities and failure accounting through heterogeneous packing, device routing and retries.

Choose supported scorer, optimizer, precision and kernel layout before launch; specialize explicit kernels where measured and qualified. GPU profiling determines whether persistent or fused layouts are worthwhile; no hidden science change or GPU-name-based dispatch.

## 3. Molecular state and geometry contract

The baseline docking scope is one flexible ligand against a rigid receptor in a specified search box. Opt-in receptor ensembles and a restricted CPU joint side-chain refinement exist; broader flexible receptor, covalent docking, macrocycle closure and simultaneous ligand docking require separate scientific qualification.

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

Hydrogen placement, protonation, aromaticity, atom typing, bond order, rotatable-bond selection, intramolecular exclusions, and receptor preparation materially affect results. Prepared inputs remain the baseline. Optional native chemistry has explicitly limited supported domains and provenance; unsupported or ambiguous states fail closed. `fdmol-v1` import handles `ROOT/BRANCH/TORSDOF` and AD4-to-XS typing from a declared graph. Do not silently guess or repair chemistry.

Docking and screening take prepared inputs. [Chemistry and scoring](chemistry-and-scoring.md) defines input fields, typing policies, pair formulas, molecular accounting and reporting requirements.

## 4. Scoring contracts

The following are architectural capabilities, not a promise that all named Rust traits already exist.

| Role | Required output | Restrictions |
| --- | --- | --- |
| Search objective | One objective value per pose | Acceptance semantics, units, and direction must be explicit |
| Local optimization objective | Value and derivatives of the same objective | Coordinates, gradient units, and numerical policy must agree |
| Pose rescoring | One or more named outputs per pose | Gradients optional; ranking direction declared per output |

A scorer descriptor should identify implementation version, parameter set, atom-typing requirements, supported precision, cutoff treatment, gradient support, batching support, and score units/direction. Scores with different meanings, units or directions remain separate named quantities. Changing a label or negating a score does not make it a compatible thermodynamic energy.

External AI `rescore` subprocess support is retired. Native empirical `--refine-direct rescore` and `--refine-direct minimize` remain and run CPU direct refinement after Vina or Vinardo search. Native inference and data fitting (#40) are deferred. At this snapshot the evidence is Q-021 on line 129 of [open decisions](open-decisions.md), PR #45 commit `e3b71d6213deb851926b11dfbf5359453cd5cd0f` and lines 19–21 of [AGENTS.md](../AGENTS.md).

`fd_core::Objective` supplies a dimension and a joint value and gradient evaluation. `fd_scoring::FixedChartObjective` adapts the molecular search objective to it through a fixed local chart. Score metadata records direction, unit and gradient support and does not imply a plugin runtime.

The `VinaPairScorer` reference reports lower-is-better values in kcal/mol with Cartesian gradients. It applies a hard, generally discontinuous center-distance cutoff, which is 8 Å in the pinned Vina and Vinardo profiles. Value and gradient evaluation rejects coincident atom centers because the radial Cartesian derivative is undefined. Energy-only evaluation accepts `r = 0` for receptor grid nodes that coincide with an atom. Piecewise term boundaries follow the derivative convention in [source](../crates/fd-scoring/src/lib.rs). The scorer does not infer radii, donor or acceptor roles or hydrophobicity from coordinates.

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

Keep CPU FP64 references and independently tested device precision. Use checked packed spans, thread-owned CUDA contexts, explicit event/completion and resource leases. Existing prepared mixed-ligand batching, bounded output workers, static sharding and experimental scheduling are foundations to extend rather than replace. Historical two-device static screening measurements are not sustained four-device or dynamic qualification. Record actual selected hardware, PTX hash, driver, work counters, memory and full timing boundaries. See [WS27](workstreams/27-operational-qualification.md) and [WS30](workstreams/30-portable-deployment.md).

Device memory has explicit ownership and lifetime. A buffer cannot outlive its CUDA context or be recycled while outstanding work uses it. A C ABI must specify lengths, layouts, atom order, precision, lifetime and ownership, device and stream, completion and errors. Validate host size arithmetic and device bounds before launch. A returned launch or a host timeout does not prove completion.

Accept FP32 device results only after comparison against the CPU FP64 reference. Grid construction accumulates in FP64 and stores FP32. Record precision and compiler math flags, including FMA contraction, flush-to-zero and approximate math, with each result. Faster compilation alone does not justify mixed precision or relaxed math. See [kernel notes](../kernels/README.md) and [CUDA migration](cuda-rust-migration.md).

Prefer independent work distribution over cross-GPU synchronization in the inner search loop.

Heterogeneous receptor batching is not a unique feature claim. Uni-Dock documents a paired receptor–ligand batch mode, and relevant comparisons include it ([R7](references.md#r7--uni-dock)).

## 7. Compatibility and release language

Differentiate implemented, experimental, verified reference, live-qualified, blocked and unsupported operations. Analytic scoring is not full upstream compatibility.

| Evidence label | Required evidence |
| --- | --- |
| Reference component | Isolated calculations with tests and declared assumptions |
| Experimental docking | End-to-end poses exist and unsupported chemistry is documented |
| Validated GPU backend | CPU/GPU numerical tests and real workload benchmarks pass |
| Compatible with a named upstream version | A compatibility report identifies the version, preparation, parameters, tolerances and behavioral differences |

An enum or configuration field that names CUDA, docking, a scorer or an optimizer does not establish support. Four prepared RCSB complexes (10GS, 3PTB, 1STP, 1HSG) have a [partial crystal-pose comparison](compatibility-and-validation.md#9-fd-00304-stored-vina-reference-comparison) of Vina score terms dated 2026-12-02. It does not establish Vina compatibility.

A green CPU CI or historical device test does not qualify another binary or hardware. Keep public claims aligned with exact main and release evidence. Do not restore retired external AI rescoring, add new backends or introduce a second runtime.
