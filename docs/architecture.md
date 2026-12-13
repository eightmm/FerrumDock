# Architecture and implementation boundaries

Snapshot: 2026-12-13, main `b64559ef8835d40b3d7cf5ae7fe0234901d08c04` (#206).
Read [PROJECT.md](../PROJECT.md), [README](../README.md), the [capability registry](../crates/fd-cli/src/capability.rs) and the workstream evidence before making support claims. The registry is an admission contract, not a substitute for exact binary/hardware qualification.

FerrumDock is an experimental empirical docking engine for Linux x86-64 CPU and NVIDIA CUDA. Rust owns the host and numerical runtime; the sole current CUDA backend uses bundled PTX generated from Rust-authored kernels via cuda-oxide (see [migration](cuda-rust-migration.md)). CUDA C++ is historical, not a second backend. Native AI and external ML rescoring are out of scope.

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

Keep CPU FP64 references and independently tested device precision. Use checked packed spans, thread-owned CUDA contexts, explicit event/completion and resource leases. Existing prepared mixed-ligand batching, bounded output workers, static sharding and experimental scheduling are foundations to extend rather than replace. Historical two-device static screening measurements are not sustained four-device or dynamic qualification. Record actual selected hardware, PTX hash, driver, work counters, memory and full timing boundaries. See [WS27](workstreams/27-operational-qualification.md) and [WS30](workstreams/30-portable-deployment.md).

## 7. Compatibility and release language

Differentiate implemented, experimental, verified reference, live-qualified, blocked and unsupported operations. Analytic scoring is not full upstream compatibility. A green CPU CI or historical device test does not qualify another binary or hardware. Keep public claims aligned with exact main and release evidence. Do not restore retired external AI rescoring, add new backends or introduce a second runtime.
