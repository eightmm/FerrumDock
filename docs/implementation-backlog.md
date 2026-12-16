# Implementation backlog

Updated 2026-12-03 for integration baseline `53b663e`. The project charter
sets current workstream priorities. The milestone plan records dependencies
and historical evidence. This backlog defines reviewable increments and their
completion evidence. The default status is **planned**. Implementation status
requires code and verification evidence.
[Project charter](../PROJECT.md), [Milestone plan](implementation-plan.md)

The historical starting point is the [bootstrap](bootstrap-validation.md).

### Native runtime and result implementation (2026-12-05)

| Area | Implemented | Remaining acceptance |
| --- | --- | --- |
| Fixed-pose evaluation | Vina/Vinardo CUDA direct and flexible grids, AD4 CUDA direct terms and atom gradients, CPU imported AutoGrid maps | Live CUDA comparisons for the new kernels, AD4 GPU grids and molecular search |
| Local optimization | CPU direct bounded opt00 on AD4 with profile-specific pose and score output | CUDA minimization for this profile |
| Population search and devices | LGA and CSA reuse a persistent direct-RMSD coordinate bank on a selected device. Device-specific launch validation and driver-free diagnostics are available. | Resident candidate generation and selection, population-search multi-device equivalence and throughput |
| Prepared chemistry | Ring membership from declared bonds and reproducible sampling of prepared ligand torsions with symmetry, stereo and RMSD checks | General raw-input chemistry perception and receptor conformer generation |
| Result datasets | Single-seed `dock --parquet-dir`, bounded independent reader, atomic Linux publication, SDF/PDBQT/TSV export. Preview-2 datasets are no longer written or read | Coordinate-changing refinement lineage, screen/ensemble output, multi-task restart/merge, larger workload qualification |

[AD4 molecular evidence](ad4-scoring-parity.md), [CLI contracts](cli-and-artifacts.md), [Release gates](release-checklist.md)

### Resident CUDA LGA (2026-12-07 candidate)

G04 adds opt-in `dock --resident-lga` for Vina/Vinardo prepared-pair docking
on 64-bit Linux with CUDA `opt00`, direct RMSD and seeded Halton starts.
The candidate passed live mixed-work and fixture checks on the RTX 4070 Ti
SUPER and RTX 5070 Ti. It records joint and value-only evaluations separately
and identifies unresolved effort.

In the original 24-target development panel at local-search rate 0.25,
native LGA ran slower than host-controlled CUDA LGA. Median paired prepared
search and selection took 3.24× as long on the RTX 4070 Ti SUPER and 7.48×
as long on the RTX 5070 Ti. The native top-1 delta was −1.88 percentage points (pointwise
95% CI [−4.79, +0.63]). The December 8 four-target pilot measured the
archive update optimization. It reduced native search and selection time
on both GPUs, where host-controlled CUDA LGA remained faster. Native LGA
remains opt-in. G05 retains the heterogeneous and ensemble qualification gates.
[G04 verification](workstreams/24-native-population-search-and-ensemble.md#g04-verification-2026-12-07),
[Archive-update pilot](workstreams/24-native-population-search-and-ensemble.md#g04-archive-update-pilot-2026-12-08),
[CLI options and artifacts](cli-and-artifacts.md#population-diversity-on-cuda)

### Native chemistry score prototype (#115 C1)

An opt-in [CPU direct score path](workstreams/29f-native-preparation-pipeline.md#c1-cpu-direct-prototype)
prepares a narrow explicit-H 3D SDF and a rigid one-residue glycine PDB in
memory. The synthetic fixture covers both analytic XS profiles. The next
chemistry gate is independent toolkit comparison on the admitted state and
qualification of complete standard-protein receptor templates.

### Native ligand embedding (#167)

The WS29-C library reads restricted SMILES and 2D SDF using shared WS29-A
topology and passes validated conformers to native profile preparation.
Fixtures cover aromatic encoding parity, nitrile and alkyne preparation,
and stereo-dependent substituent rejection. External conformer quality
and downstream docking recovery remain unmeasured.
[Scope and verification](workstreams/29c-native-distance-geometry.md#native-library-implementation)

### Recorded status (2026-12-02)

| Items | Status | Evidence and limits |
| --- | --- | --- |
| FD-001.01–.06 | Implemented for `fdmol-v1` | [Completion note](implementation-plan.md#fd-001-completion-note); external preparation, no chemical perception |
| FD-002.01–.04 | Implemented, CPU | [Completion note](implementation-plan.md#fd-002-completion-note), including the alignment follow-up |
| FD-003.01–.03 | Implemented, CPU | [Completion note](implementation-plan.md#fd-003-completion-note); analytic pairs, FP64 grid |
| FD-003.04 | **Partial** | Four Vina/Vinardo 1.2.7 crystal-pose references, including versioned `vinardo_reference.json` fixtures, release Vinardo grid convergence and upstream `no_refine=True` map checks. The 8 A GPU grid residual was traced to FP32 input quantization. Upstream per-term, pair-membership and gradient references, detailed grid agreement and remaining direct residuals are open. [References and convergence](compatibility-and-validation.md#92-vinardo-127-crystal-pose-comparison), [cutoff proof](compatibility-and-validation.md#93-gpu-grid-8-a-cutoff-residual-root-cause) |
| FD-004 / FD-005 | Implemented & GPU-verified (`24f3888`, `a51b8d4`, `caf4741`) | [Kernel notes](../kernels/README.md), [FD-005 report](../benchmarks/fd005_blackwell_report.md): PROCEED on RTX PRO 6000 Blackwell |
| Real-PDB inputs (10GS, 3PTB, 1STP, 1HSG) | Committed (`cceaed6`) | [Fixtures](../fixtures/pdb_complexes/README.md); integrity, scoring and (now) docking inputs |
| FD-006 | Implemented & GPU-verified | CUDA fixed-chart local optimizer: `opt00` BFGS (`921e476`, `70f8574`), `opt01` L-BFGS, `opt02` cautious L-BFGS, `opt03` ADADELTA (`91ba1e4`); FP32 with tolerance-based agreement to the FP64 CPU reference |
| GPU receptor-grid builder | Implemented and GPU-verified (`91ba1e4`, `7eafc82`) | `CudaSession::build_grid_on_device` uses FP32 inputs/storage and FP64 accumulation for Vina/Vinardo. FD-009 measured 5–16x vs the single-thread CPU grid reference at 0.375 A. Using identical FP32 inputs, GPU and CPU grids agree within 1.907e-6 kcal/mol. [Cutoff proof](compatibility-and-validation.md#93-gpu-grid-8-a-cutoff-residual-root-cause) |
| FD-007 | Implemented (`4f2cdda`, `988fa87`) | CPU MC search + RMSD; device used for batched local solves only |
| FD-008 | Implemented for single and multi-seed complexes (`53b663e`); Wave O12 adds prepared CPU evaluators (WS16), `screen --refine-direct`/`--refine-top-k`, `pose_geometry` (WS17) and multi-seed `ensemble_poses` (WS13) | CPU/CUDA, `opt00`–`opt03`, Vina/Vinardo, `--seeds`/`--num-seeds` (`fd-dock-multiseed-v1` + bounded CUDA batch packing), opt-in `--resident-mc`, default `dof-scaled-v1` budgets (`--mc-steps auto`, `--local-evals auto`), parallel active-type CPU grids/search (`--cpu-threads`). Q-007 adds final CPU direct `--refine-direct none\|rescore\|minimize` (default `none`). FD-008.04 records 86 total runs across CUDA and PyPI `vina 1.2.7`. [Q-007](open-decisions.md#q-007-resolution), [report](../benchmarks/fd008_upstream_comparison.md) |
| FD-009 | **Measured, no promotion** | Automorphism-corrected RMSD, seeds 42–44, and matched-start `opt01` history ablation (`m = 3, 5, 7` measured, `m = 11` rejected at `FD_LBFGS_MAX_HISTORY=7`). `opt00` stays the default. [Report](../benchmarks/fd009_optimizer_report.md), [manifest](../benchmarks/fd009_manifest.json) |
| FD-010 | Single-device CLI measured; homogeneous GPU packing, `--resident-mc`, prefetch/output workers implemented | `screen` caches receptor grids (`grid_ptx_sha256` provenance), packs compatible identical-ligand CUDA tasks under `--max-inflight` with exact parity, supports `auto` budgets and `--cpu-threads`, and exposes opt-in `--resident-mc`. Single-launch heterogeneous distinct-ligand GPU dispatch (`fd-cuda::heterogeneous` / `hetero_dispatch`), overlap measurement, and actual memory accounting remain open. [Report](../benchmarks/fd010_screening_report.md), [prefetch](prepared-prefetch.md), [output worker](output-worker.md), [solver](../crates/fd-cuda/src/cross_ligand.rs) |
| FD-011 | Device pool and CLI sharding implemented, hardware validation partial | `fd-cuda::multi_gpu` has one-live-GPU and simulated 2/4-device evidence. PR #9 adds static `screen --devices` sharding, device-thread sessions and manifest-order aggregation. Static Vina resident MC was measured on one node per model, with 32 tasks per arm and two paired repeats. The median one-device to two-device wall-time ratios were 1.74× for 2× RTX 5070 Ti and 1.72× for 2× RTX 4070 Ti SUPER. Four-device scaling, dynamic-schedule throughput and this paired workload on other GPU models remain open. [Two-device results](../benchmarks/results/multigpu_validation_2026-12-10/RESULTS.md) |
| CR-00..CR-08 | Rust PTX selected as sole CUDA backend by owner-authorized O17 cutover; historical CR-08 parity gates remain open | `rust-bundled` is the sole provenance; `--cuda-kernels` selection is removed. `--resident-mc` stays opt-in (`opt00`/`opt01`), and `--cuda-mapping` remains available. The cutover does not claim multi-complex parity, Compute Sanitizer, or wider CUDA validation. [Historical RFC/evidence](cuda-rust-migration.md), [Q-023](open-decisions.md) |
| FD-012 | Out of scope | External AI rescoring removed; native direct scoring/refinement remains. Do not reactivate without an explicit new owner decision. |
| FD-013 | Checklist current | Rust and Python policy CI are implemented. FerrumDock adopted Apache-2.0 for its own code on 2026-12-07. FD-013 still requires a clean-machine rehearsal on a second host, reproducibility CI evidence, final bundled PTX/cuda-oxide notices, and confirmation of the banner rights in `docs/assets`. The embedded Richardson Top8000 rotamer data retain CC BY 4.0 and are excluded from the Apache-2.0 grant. [THIRD_PARTY_NOTICES](../THIRD_PARTY_NOTICES) [D-015](open-decisions.md#d-015--q-019-resolution) [Release checklist](release-checklist.md) |
| FD-014.01/.02 | Vina/Vinardo CPU and CUDA profiles | CPU reference and profile oracle, CPU/CUDA grids, `score-complex`, `dock`, and `screen` with `--scoring vinardo`. [Crystal-pose comparison](compatibility-and-validation.md#92-vinardo-127-crystal-pose-comparison) |
| FD-014.03/.04 | CPU pair, grid, `.map`, F0/F1 implemented | `score-pair --ad4` exposes typed AD4.2 pair energy and Cartesian gradients; `fd_scoring::ad4_grid` provides a binned CPU FP64 trilinear AD4 grid and `ad4_map` parses AutoGrid `.map` files. `fd_scoring::custom` adds seven composable CPU terms plus `ElementRadialProfile` and `ElementFeatureProfile`. Experimental single-seed AD4 grid docking (`dock --scoring ad4`) runs on CPU or CUDA, without AD4 screening or multi-seed docking. [AD4](../crates/fd-scoring/src/ad4.rs), [custom terms](../crates/fd-scoring/src/custom.rs) |
| Raw-input gateway and preparation | Library and CLI implemented | `inspect-input` covers PDB, PDBQT, both SDF versions via `sdf`, mmCIF `_atom_site` and single-frame XYZ. XYZ remains `inspected-only` without policy enforcement because it carries no chain, bond or model state. `prepare-input` runs an external adapter and validates its `fdmol-v1` and PDBQT output. [Gateway](../crates/fd-chem/src/gateway.rs), [preparation runner](../crates/fd-chem/src/prep_adapter.rs) |
| Heterogeneous CUDA layout (PR #12 and Wave H) | Library candidates | `fd-cuda::heterogeneous` packs independent ligands and chains; `hetero_dispatch` adds host-side planning and `resident_mc` adds library-side contracts for bounded GPU MC chunks. A single launch spanning distinct ligand layouts and CLI integration remain open. [Device search](device-resident-search-next.md) |
| Geometry scaling (PR #13) | CPU reference | `fd-core::geometry_metric` and `ScaledObjective` have fixed-chart derivative tests. The CPU molecular local solve uses them behind the opt-in `dock --precondition diagonal` for `opt00`/`opt01` (WS10 K02; CPU only, default `none`). Matched-quality ablations and any CUDA variant remain open. [Geometry experiment](geometry-aware-optimizer.md) |
| Standalone Python tools (PRs #8/#10) | Prototype bridge and prepared latency runner | `tools/prepare_input.py` uses pinned RDKit/Meeko for selected PDB and SDF/SMILES. `benchmarks/compare_engines.py` records prepared single-complex latency. Dependency-free CI covers policy and metrics. Live bridge and comparator tests remain open. [Raw bridge](raw-preparation-bridge.md), [Engine runner](external-benchmark-runner.md) |

### Controlled search comparison (2026-12-03)

Runtime source `105f29b` implements a bounded WS04 / WS12 CPU evidence increment:
validated shared raw initialization for MC/LGA/CSA, an existing-runtime
comparison example, independent actual-work guards/counters, optional elapsed
search-time budgets, and common/native output artifacts. The four prepared
fixtures and seeds 42–44 produced 216 equal-evaluation and 216 equal-search-time
runs. Both complete run sets and all saved candidate metrics passed independent
validation. [Measured report](../benchmarks/search_policy_cpu_report.md),
[protocol](../benchmarks/search_policy_protocol.md).

This does not complete production search integration or the ordered local-solver
selection experiment. BFGS and MC defaults are unchanged. Native failed-local
work accounting differs from actual work when the benchmark deadline interrupts
a solve; the observer records exact actual calls, while the runtime error-result
contract remains an open WS04 task. Next gates are native accounting, the frozen
local-solver comparison, broader untuned quality validation, and GPU execution
evidence. RNA/DNA and solvation capabilities are not inferred from this pilot.

Wave H/I/J integrate additional library modules and a standalone Pareto
protocol; see the [module inventory](../PROJECT.md#workspace-and-implementation-evidence).
The Rust candidate PTX is [bundled separately](../kernels/rust-ptx/fd_cuda_kernels.ptx);
its owner-authorized default cutover has occurred; CR-08 parity/validation gates
remain deferred.

Wave E1 synchronized `status`, `plan` and CPU CI (`8e33d29`). Wave G1
(`285db4f`) integrated the current 13-command CLI. Wave G3–G5 harden
Linux adapter file opens, descriptor containment, private subprocess stdio,
inode-pinned preparation publication and rollback. With the integrated CLI, one CUDA ordinal
selects the single-device path and two or more visible ordinals use static
shards. Argument, manifest-content and output-conflict checks exit 2 before
probe. Unavailable CUDA or invisible ordinals exit 1.
[CLI inventory](cli-and-artifacts.md#1-current-command-surface),
[Integrity contract](cli-and-artifacts.md#5-failure-cancellation-and-output-integrity),
[Release verification](release-checklist.md#3-recorded-verification-2026-12-02)

Open work includes FD-013 release qualification, broader multi-GPU qualification,
FD-003.04 upstream term/gradient comparisons and Vina spline tables,
broader CR-08 parity validation, single-launch heterogeneous
distinct-ligand GPU batches, single-ligand warp-cooperative (`CR-06`) CLI
wiring, AD4 GPU grids/docking and trained external model weights.

### Parallel execution update (2026-12-04)

CUDA execution adds opt-in same-grid variable-topology MC, four-warp
BFGS/L-BFGS per pose, explicit resident starts, and FP64 direct-RMSD
population diversity selection. CSA/LGA reproduction and round control
continue on the host. Ensemble search supports bounded CPU start workers
and per-receptor device ownership in both equal and adaptive policies.
The focused stage preserves receptor-to-device mapping and reserves its own
starts before dispatch. The O21 integration on `1b5f07a` passed 691 release
workspace tests. Serial and parallel CPU adaptive runs produced the same
artifacts and the same ledger records, with worker-dependent event ordering.
The bundled PTX and its six source hashes match the manifest. Live GPU qualification for these population and ensemble paths remains open.
See the [CLI contracts](cli-and-artifacts.md),
[ensemble evidence](workstreams/20-double-ensemble-docking.md) and
[multi-device qualification](multi-device-runtime.md).

## 1. Priority and work rules

| Priority | Purpose | Milestones |
| --- | --- | --- |
| P0 | Establish prepared chemistry, reference math and a useful CUDA prototype | FD-001 through FD-005 |
| P1 | Produce and validate real end-to-end docking | FD-006 through FD-008 |
| P2 | Improve an established baseline and make a supported release | FD-009, FD-010, FD-013; FD-014 as prioritized |
| P3 | Scale or extend after prerequisites and a concrete workload justify it | FD-011 and deferred research |

Work on one small increment at a time. Dependencies below refer either to a
milestone gate or to an earlier item in the same milestone. Existing reference
code is a foundation, not a substitute for a named acceptance criterion.
Path names for future modules are suggestions, not claims that files exist.

Each completion note must link its commit/PR, supported subset, relevant tests
or measurements, source/preparation versions, remaining limitations and next
eligible item. Do not change a status to complete solely because an enum or
configuration field was added. GPU tasks require actual GPU evidence.

## 2. P0 — Inputs, geometry, objectives and feasibility

### FD-001 — Prepared molecular input

Specification: [prepared input](prepared-input-spec.md) and
[chemistry/scoring](chemistry-and-scoring.md). Status is recorded above.

| ID | Depends on | Work and likely location | Completion evidence |
| --- | --- | --- | --- |
| FD-001.01 | FD-000 | Freeze a versioned prepared-molecule schema and stable source/internal/output atom maps; `fd-core`, `fd-chem` | Valid and invalid schema examples; required/unknown fields, profile/version rejection and deterministic serialization defined |
| FD-001.02 | .01 | Whole-file ligand and rigid-receptor parsing, ROOT/BRANCH nesting and raw TORSDOF preservation; `fd-chem` | Noncontiguous serials round-trip; malformed nesting/endpoints, duplicate atoms and unsupported containers fail with locations |
| FD-001.03 | .01, .02 | Validate authoritative connectivity, formal/partial charge distinctions, aromaticity and hydrogen preparation state | Unknown graph/H state cannot become a negative feature; explicit source maps and merged-H parents survive normalization |
| FD-001.04 | .03 | Contextual AD-to-XS assignment under a pinned ordinary-atom profile | Carbon hetero-neighbor cases, all N/O donor/acceptor combinations, sulfur and supported metal/halogen cases match independent expected fixtures |
| FD-001.05 | .02, .03 | Build rigid groups, independent torsion tree, mobility and exclusion inputs | Direct rigid fragments have unique atom ownership; nested descendant moving sets may overlap; axes are valid with no unsupported closure; active torsions, raw TORSDOF and effective reporting torsions remain distinct |
| FD-001.06 | .01–.05 | Prepared fixture suite and provenance/round-trip report | Small rigid, one-torsion, nested-torsion and rejected cases reproduce atom identity, chemistry decisions and expected typed data |

Do not make a complete chemical perception toolkit a prerequisite. Begin with
external preparation plus authoritative graph/mapping data. Bare-PDBQT bond
inference is a separately named future compatibility policy, not an implicit
fallback. Rigid rings may exist; unsupported macrocycle closure is different
from the presence of any ring.

### FD-002 — Pose geometry and derivatives

Specification: [search and pose](search-and-pose-spec.md).

| ID | Depends on | Work and likely location | Completion evidence |
| --- | --- | --- | --- |
| FD-002.01 | FD-001 | Define prepared reference coordinates, fixed anchor, receptor frame and rotation storage; `fd-core` | Serialization and identity/rigid-transform fixtures establish one unambiguous coordinate convention |
| FD-002.02 | .01 | Implement pose retraction, rigid rotation and parent-ordered torsion subtree transforms | Unit rotations, angular wrapping, nested torsions and rigid-ring distances are preserved; closure-required cases fail |
| FD-002.03 | .02 | Cartesian-to-parameter gradient projection and optimizer coordinate/history policy | Translation, tangent rotation and torsion derivatives match the same retraction; wrap/sign changes do not create spurious history |
| FD-002.04 | .01–.03 | Geometry fixture and gradient report | Multiple orientations/axes, near-zero increments and coupled torsions pass finite-difference sweeps with declared tolerances |

### FD-003 — Molecular energy and reporting reference

Specification: [chemistry/scoring](chemistry-and-scoring.md) and
[compatibility/validation](compatibility-and-validation.md).

| ID | Depends on | Work and likely location | Completion evidence |
| --- | --- | --- | --- |
| FD-003.01 | FD-001, FD-002 | Construct receptor–ligand and variable-distance internal pair lists with exact exclusions; `fd-scoring` | No duplicate/self pairs; graph-distance and mobility exclusions checked independently |
| FD-003.02 | .01 | Direct CPU molecular objective, coordinate/parameter gradients and named reporting components | Search penalties and reported affinity/reference correction stay separate; score-only and docking-reference fixtures are explicit |
| FD-003.03 | .02 | Receptor grid layout/build, trilinear evaluation, exact interpolation derivative and boundary policy | Nodes/linear fields/interior gradients, box edges, cache invalidation and grid-resolution error are measured |
| FD-003.04 | .02, .03 | Pin upstream executable/configuration and compare the declared supported subset | Chemistry, each energy term, gradients and reporting differences have a compatibility report; mismatches are explained rather than hidden |

Full GNINA feature parity is not this gate. A scorer profile must identify the
chosen reference and its differences. Fixed cutoffs, singularity treatment,
grid/curl behavior and final refinement rules cannot remain implicit.

### FD-004 — Small CUDA prototype

Specification: [CUDA backend](cuda-backend-spec.md).

| ID | Depends on | Work and likely location | Completion evidence |
| --- | --- | --- | --- |
| FD-004.01 | FD-002, FD-003 | Optional CUDA build, target/toolchain policy and minimal versioned C ABI; `fd-cuda`, `kernels` | CPU-only build remains independent; ABI sizes/alignment and missing-toolkit/device errors are verified |
| FD-004.02 | .01 | Checked host packing, device/context/stream ownership and buffer lifetimes | Invalid offsets/sizes/types fail before launch; queued work cannot access freed/recycled buffers |
| FD-004.03 | .02 | Batched geometry, energy and gradient/projection kernels for the supported profile | Identical prepared inputs and parameters can be evaluated on CPU and device with per-pose status |
| FD-004.04 | .03 | Numerical and device-error validation | Term/gradient errors, boundary behavior, unsupported limits and asynchronous failure propagation are recorded on a real GPU |
| FD-004.05 | .04 | Profile plausible thread/warp/block mappings and data layouts | Batch-size/ligand-size/torsion measurements, transfer time, occupancy/spills and complete evaluation time are recorded |

### FD-005 — Feasibility decision

| ID | Depends on | Work and likely location | Completion evidence |
| --- | --- | --- | --- |
| FD-005.01 | FD-004 | Reproducible prototype experiment manifest and comparison scripts | Build/input/profile hashes, timing boundaries, warm-up and selected workloads can reproduce the measurements |
| FD-005.02 | .01 | Representative evaluation benchmark and bottleneck analysis | Raw per-case errors/times and distributions; small and saturated batches; one-complex and screening-relevant conditions |
| FD-005.03 | .02 | Proceed/revise/pause decision with bounded follow-up | Explain whether correctness and workload benefit justify device local optimization; no arbitrary speedup target substitutes for evidence |

This gate does not require rewriting the entire CPU docking engine. Use the
small reference components and version-pinned upstream executables where useful.

## 3. P1 — Device local optimization and real docking

### FD-006 — Local optimizer baseline

Specification: [search/pose](search-and-pose-spec.md), [optimizers](optimizers.md),
and [CUDA backend](cuda-backend-spec.md).

| ID | Depends on | Work and likely location | Completion evidence |
| --- | --- | --- | --- |
| FD-006.01 | Proceed decision in FD-005 | Molecular CPU local-solve adapter using the declared geometry/objective | Generic BFGS is not applied to four unconstrained quaternion coordinates; molecular starts and gradients are validated |
| FD-006.02 | .01 | Device optimizer state/layout and baseline BFGS/Armijo computation | Checked workspace sizing and batch/local-solve API; measured storage/reduction behavior |
| FD-006.03 | .02 | Curvature safeguards, line-search limits, finite checks, per-solve evaluation budgets and termination | Rejected/nonfinite trials do not overwrite accepted state; exhausted budgets and failed search are not called convergence |
| FD-006.04 | .01–.03 | Matched-start CPU/device local-optimization report | Final energy/gradient distributions, evaluation counts, failures and timing; coordinate/precision differences disclosed |

### FD-007 — Global search and candidates

| ID | Depends on | Work and likely location | Completion evidence |
| --- | --- | --- | --- |
| FD-007.01 | FD-006 | Logical trajectory IDs, seed derivation and versioned RNG policy | Repeatability under the declared scheduling scope; independent streams and compaction preserve identity |
| FD-007.02 | .01 | Pose initialization and translation/rotation/torsion mutations | Sampling distributions and step units are specified; rotations stay normalized; unsupported moves are rejected |
| FD-007.03 | .02 | Local-solve/MC acceptance state machine with current and best states | Downhill/uphill/equal-energy paths, rejected local solves, numeric failures and temperature semantics are verified |
| FD-007.04 | .03 | Candidate retention, diversity and stable ranking | Heavy-atom mapping and symmetry policy are explicit; no independent ligand alignment hides positional errors; valid diverse Top-k output |
| FD-007.05 | .03, .04 | Whole-search budgets, cancellation and terminal task accounting | Completed effort, partial state, no-valid-pose and failures are distinct; no unbounded loop or per-step Python callback |

The CPU reference for steric replica exchange adds an explicit Vina/Vinardo
repulsion component and opt-in F/G arms to the existing search comparison.
The reference local-solve stage uses part of the fixed cap. Qualification
on representative inputs and speed or quality comparisons remain open.
[Benchmark arms and receipts](cli-and-artifacts.md#steric-replica-exchange-benchmark)

The [cooperative CPU path](cli-and-artifacts.md#experimental-cpu-cooperative-docking)
connects the existing 16-slot reference to prepared single-pair Vina docking.
The 3PTB regression covers the fixed cap, hard-grid replay, both promotion
stages and deterministic outputs. The resident CUDA implementation, lineage
analysis and matched-budget quality comparisons remain open. The independent
MC default and T08 search behavior are unchanged. The shared T08 counters
classify unusable truncated solves as failures and count denied mutations
and fresh restarts as local failures. Each solve has one outcome.

### FD-008 — First end-to-end docking command

Specification: [CLI and artifacts](cli-and-artifacts.md) and
[compatibility/validation](compatibility-and-validation.md).

| ID | Depends on | Work and likely location | Completion evidence |
| --- | --- | --- | --- |
| FD-008.01 | FD-007 | Validated input/configuration CLI with capability checks | Effective configuration and units are recorded; unsupported chemistry/backends/combinations fail before execution |
| FD-008.02 | .01 | Pose writers, score breakdown, task results and run manifest | Atom identity/graph fidelity, checksums, completion markers and overwrite/cancellation policy are tested |
| FD-008.03 | .01, .02 | One-complex integration fixture and documented workflow | A clean supported environment produces real valid poses from prepared inputs and records limits honestly |
| FD-008.04 | .03 | First docking-quality/runtime comparison | Pinned baselines, seeds, preparation, receptor frame, symmetry-aware metrics and failures are reported together. **Measured:** four complexes, both profiles, seeds 42–44, 86 runs including CUDA and PyPI `vina 1.2.7`. [Report](../benchmarks/fd008_upstream_comparison.md), [manifest](../benchmarks/fd008_upstream_manifest.json) |
| FD-008.05 | .04 | Supported-subset report and CLI handoff update | Every advertised operation has evidence; unresolved parity/chemistry limitations and next tasks remain visible |

## 4. P2/P3 — Improvements and extensions

### FD-009 — Controlled optimizer experiments

The existing [optimizer protocol](optimizers.md) owns the experiment definitions.
These tasks do not promote a method to default in advance.
The [focused experiment protocol](focused-search-optimizer-experiments.md)
proposes the next bounded selection under existing FD-007/009 work, not new
canonical task IDs or implemented capabilities.

| ID | Depends on | Work | Completion evidence |
| --- | --- | --- | --- |
| FD-009.01 | FD-008 | Reproducible full-BFGS/Armijo baseline and evaluation counters | Baseline includes local quality and end-to-end docking outcomes, not iteration counts alone. **Done** in the [FD-009 report](../benchmarks/fd009_optimizer_report.md) (matched-start and four-complex docking) |
| FD-009.02 | .01 | L-BFGS under the same objective and line search | History-size ablation separates memory/direction changes from other algorithm changes. **Measured:** matched-start `m = 3, 5, 7`, with explicit `m = 11` rejection at `FD_LBFGS_MAX_HISTORY=7`. [Report](../benchmarks/fd009_optimizer_report.md) |
| FD-009.03 | .02 | Separate line-search/cautious-update comparison | Pin the reproduced method; do not label a partial implementation RILC-BFGS without its full contract. **Partial:** `opt02` measured as one combined variant, not separated |
| FD-009.04 | .01 | ADADELTA comparison and promotion decision | Same prepared starts/profile; equal-time/equal-quality outcomes; retain baseline when no measured advantage exists. **Done at default parameters:** baseline retained, no re-tuning performed |

**T09 staged MC allocation (WS19)** is deferred. Qualify a single initialization
policy on development and holdout data, then evaluate one bounded allocation
policy with matched work and static MC parity. The prototype is test-only.
[Experiment protocol](focused-search-optimizer-experiments.md#deferred-t09-staged-budget-allocation)

### FD-010 — One-receptor batch screening

| ID | Depends on | Work | Completion evidence |
| --- | --- | --- | --- |
| FD-010.01 | FD-008 | Bounded batch/queue scheduler and immutable receptor-grid reuse | Cache keys include scientific inputs; shared state cannot be mutated by another task |
| FD-010.02 | .01 | Ligand-size/torsion bucketing and batch-width experiments | **Measured scope:** size/torsion buckets, stage timings, cache reuse and throughput/tail latency at fixed per-task effort in the single-device CLI. Shared-grid solver packing has separate library tests. Wider workload and device memory/occupancy characterization remain open. [Report](../benchmarks/fd010_screening_report.md) |
| FD-010.03 | .01 | Overlap preparation/transfer/compute/output where useful | **Partial:** prepared-input prefetch and bounded CPU writing use scoped workers and completion acknowledgements. Actual memory and transfer/compute overlap still need evidence. [Prefetch](prepared-prefetch.md), [output worker](output-worker.md) |
| FD-010.04 | .01–.03 | Explicit continuation/retry policy and full batch accounting | Duplicate IDs, mixed failures, OOM and cancellation preserve task identity and requested budgets |

### FD-011 — Paired receptors and multiple GPUs

| ID | Depends on | Work | Completion evidence |
| --- | --- | --- | --- |
| FD-011.01 | FD-010 | Receptor-aware memory budget, grid lifetime and eviction | Per-device byte-bounded LRU and receptor/box identity are implemented. Cache accounting and eviction are covered in tests. Workload-level turnover costs remain open |
| FD-011.02 | .01 | Independent paired-complex workload and Uni-Dock paired-batch comparator | PR #10 implements single-complex latency runs. A real paired-batch workload and comparable results remain open. [Runner](external-benchmark-runner.md) |
| FD-011.03 | FD-010 | Multi-device task ownership and error isolation | CLI static shards and library per-ordinal ownership are implemented. Single-GPU live and simulated 2/4-device pool tests cover cache behavior and failures. The CLI two-device test passed on RTX 5070 Ti and RTX 4070 Ti SUPER for static and dynamic task ownership. [Two-device results](../benchmarks/results/multigpu_validation_2026-12-10/RESULTS.md) |
| FD-011.04 | .02, .03 | Fixed-work and scaled-work measurements | Fixed-work static one-to-two-device wall time, paired task results and sampled memory were recorded. Four-device scaling, dynamic-schedule throughput, this paired workload on other GPU models and scaled-work measurements remain open. [Two-device results](../benchmarks/results/multigpu_validation_2026-12-10/RESULTS.md) |

**Open CR-06 gap.** On RTX 4070 Ti SUPER, the 1HSG/opt00 batch-16 comparison
had a 0.23356 absolute gap in mean energy against the <0.2 requirement. The
warp mean energy was lower (better) than the thread mean. The focused recheck
reproduced the exact means deterministically on the same physical device.
[Test results](../benchmarks/results/multigpu_validation_2026-12-10/RESULTS.md#test-gates), [same-device recheck](../benchmarks/results/multigpu_validation_2026-12-10/rtx4070-recheck-tests.log)

### FD-012 — External AI rescoring (retired)

The previously implemented external subprocess runner, CLI and tests are
removed. Historical source and results remain in Git history. Do not restore
this path, create another model adapter, or make neural inference part of
the current release. Native classical direct scoring/refinement is unrelated
to this removal. Data fitting #40 stays deferred.

### FD-013 — Initial supported release

Specification: [runtime and release](runtime-and-release.md).

| ID | Depends on | Work | Completion evidence |
| --- | --- | --- | --- |
| FD-013.01 | FD-004, refined after FD-008 | Record supported toolchain/device/platform matrix | Observed build/runtime/numerical results for each advertised combination |
| FD-013.02 | FD-008 | Separate fast CPU CI, GPU validation and benchmark artifact collection | CPU Rust checks and path-filtered Python policy checks run in CI. The recorded live GPU lane is separate. [Verification matrix](../PROJECT.md#ci-and-verification-matrix) |
| FD-013.03 | FD-008. Project licensing resolved by [D-015](open-decisions.md#d-015--q-019-resolution) on 2026-12-07 | Source/binary/container distribution and dependency provenance | A clean-machine rehearsal on a second host, reproducibility CI evidence, final bundled PTX/cuda-oxide notices, and confirmation of the banner rights in `docs/assets`. Archives carry the [canonical attribution and Apache-2.0 exclusion](../THIRD_PARTY_NOTICES) for the embedded CC BY 4.0 Richardson Top8000 data, along with the upstream license, upstream README, and checksums. Record matching source and checksums and limit portability claims to tested configurations |
| FD-013.04 | FD-008 | Version/schema policy, release notes, examples and troubleshooting | Unknown versions and migrations are explicit; examples match actual CLI capabilities |
| FD-013.05 | .01–.04 | Release readiness review and reproducibility package | Scientific and runtime gates met for the declared subset; unsupported cases remain documented |

### FD-014 — Additional empirical scorer profiles

This records the earlier extensibility goal without making every SF a first
release requirement. Vina remains the initial reference profile.
The profile and adapter contracts are in
[scoring-extension-spec.md](scoring-extension-spec.md).

| ID | Depends on | Work | Completion evidence |
| --- | --- | --- | --- |
| FD-014.01 | FD-008 | Typed scorer/profile capability contract and native variant dispatch | Each profile owns types, radii, weights, cutoffs, corrections and gradient behavior |
| FD-014.02 | .01 | Vinardo profile if prioritized | Independently pinned parameter/typing/objective/reporting fixtures and CPU/device comparison |
| FD-014.03 | .01 | AD4 profile if prioritized | **CPU pair + grid + map reader implemented:** typed AD4.2 radial energies and Cartesian gradients (`ad4`), CPU FP64 trilinear grid (`ad4_grid`) with `ReceptorCellList` binning, and strict AutoGrid `.map` parser/evaluator (`ad4_map`). AD4 GPU grids and `dock`/`screen` integration remain open |
| FD-014.04 | .01 | Documented custom term/weight extension mechanism | **CPU pair scope + F0/F1 profiles implemented:** validated weighted combinations of Gaussian, repulsion, hydrophobic, H-bond, Lennard-Jones 12–6, electrostatic and desolvation terms plus `ElementRadialProfile` and `ElementFeatureProfile` (`custom`), with Cartesian derivatives. Device and molecular-search integration remain open |

The FerrumScore S0/S1/S2 runtime, including its CPU refinement path, is removed.
No further S0/S1/S2 work is planned.
[Historical artifact note](cli-and-artifacts.md#ferrum-refinement-artifacts)

## WS20 — External double-ensemble docking (Wave O18)

The experimental `dock --receptor-ensemble ... --ligand-ensemble ...` path
accepts externally prepared `fdensemble-v1` inputs and writes
`fd-dock-ensemble-v1` output. The initial E20-01–03 scope covers validation of
member identity and chemistry, bounded deterministic pair/start planning,
CPU/CUDA execution with independent receptor grids, common-reference candidate
pooling, symmetry-aware clustering, matched receptor snapshots, and partial
work accounting. It uses Vina host-MC `opt00` with external conformers and
rigid receptor members. E20-04 adds prepared-member bundling and optional
pinned RDKit/Meeko ETKDGv3/MMFF94 ligand conformers from the preparation
sidecar; the prepared path adds no dependency. E20-05 adds opt-in bounded
adaptive staging; equal allocation remains default and `--ensemble-starts`
conflicts with adaptive policy. The ledger records terminal pair outcomes and
does not double-charge stage-1 work.
[CLI contract](cli-and-artifacts.md#external-double-ensemble-dock-experimental-wave-o18),
[Release evidence](release-checklist.md),
[WS20 plan](workstreams/20-double-ensemble-docking.md)

[E20-06](workstreams/20-double-ensemble-docking.md#8-e20-06--selective-flexible-refinement-and-fixed-parameter-physics)
provides an experimental CPU FP64 library objective and optimizer chart for
joint ligand pose and torsion refinement with one receptor side-chain χ.
The objective rejects multi-χ inputs because it lacks mobile–mobile receptor
nonbonded terms. Ensemble CLI integration, E20-07 grid optimization and
E20-08 comparative scientific and performance evidence remain open. E20-04
automatic receptor conformer generation and project decision #40 remain deferred.

## 5. Deferred topics, retained without making them release gates

| Topic | Prerequisite and reason to revisit |
| --- | --- |
| CLS, molecular geometry scaling, parallel trial evaluation | Use the existing CPU metric reference for an independent scaling ablation. CLS and parallel trials have separate baselines and accounting. [Geometry reference](geometry-aware-optimizer.md) |
| FIRE, Adam, nonlinear CG, diagonal/BB methods, trust-region methods | A concrete weakness in the supported optimizer; no broad optimizer collection without evidence |
| Coarse/fine hybrid minimization and adaptive budgets | Default DOF-scaled budgets (`--mc-steps auto`, `--local-evals auto` = `dof-scaled-v1`) are implemented across `dock`/`screen`; coarse/fine hybrid minimization remains deferred pending separate global-search attraction-basin studies |
| Alternative global search: GA, differential evolution, tempering | Measured search-quality limitation after a working baseline; `csa` and Wave N `lga` (`fd-optim::lga`, `StrategyConfig::Lga`) have library implementations following the [bounded staged experiment protocol](focused-search-optimizer-experiments.md) |
| Flexible receptor residues, macrocycle closure, covalent docking, multiple ligands | New chemistry/geometry contract and fixtures; separate feature scope |
| Specialized metal/water/cofactor models | Explicit preparation and scientific validation, beyond recognizing a raw label |
| Checkpoint/resume | A library checkpoint module exists; end-to-end CLI resume and a supported state contract require validation |
| Python/in-memory SDK and native binary plugins | Stable supported operations and an actual integration need |
| Portable GPU backends, web UI, remote services or cluster orchestration | Separate prioritization after the CUDA CLI serves its intended workload |

## 6. Next-session instruction

Confirm the current source, then choose an eligible increment in the
assigned workstream. Opt-in `dock --resident-mc` and `screen --resident-mc` are
wired on Rust bundled PTX; the backend cutover is complete by owner decision,
while broader CR-08 parity/validation remains open. FD-007/010 can validate single-launch heterogeneous
batches across distinct ligands.
FD-003.04 can close upstream per-term and
gradient comparisons. FD-009 can extend the evaluation-budget and
time-to-target study before reconsidering `opt01`. FD-011 can measure
four-device scaling and dynamic-schedule throughput when assigned hardware
is available. Update the status for the work actually demonstrated.
[Project roadmap](../PROJECT.md#execution-roadmap), [Open decisions](open-decisions.md)

The draft schemas and proposed CUDA/search conventions may be refined during
implementation. A necessary routine design choice can be resolved within the
task and documented; this backlog does not create a blanket requirement to stop
and ask for permission at every unresolved field.
