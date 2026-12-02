# Implementation backlog

Updated 2026-12-02. This is the canonical detailed task list. The parent
[implementation plan](implementation-plan.md) owns milestone ordering; these
items define reviewable increments and completion evidence. Items are
**planned** unless the status table below says otherwise. Documentation of an
algorithm, schema or command does not mark its implementation complete.

The historical starting point is the [bootstrap](bootstrap-validation.md).

### Recorded status (2026-12-02)

| Items | Status | Evidence and limits |
| --- | --- | --- |
| FD-001.01–.06 | Implemented for `fdmol-v1` | [Completion note](implementation-plan.md#fd-001-completion-note); external preparation, no chemical perception |
| FD-002.01–.04 | Implemented, CPU | [Completion note](implementation-plan.md#fd-002-completion-note), including the alignment follow-up |
| FD-003.01–.03 | Implemented, CPU | [Completion note](implementation-plan.md#fd-003-completion-note); analytic pairs, FP64 grid |
| FD-003.04 | **Partial** | [Crystal-pose inter/intra/total comparison](compatibility-and-validation.md#9-fd-00304-stored-vina-reference-comparison). Open: upstream per-term, pair-membership and gradient references, upstream grid comparison, explanation of the remaining direct residuals |
| FD-004 / FD-005 | Implemented & GPU-verified (`24f3888`, `a51b8d4`, `caf4741`) | [Kernel notes](../kernels/README.md), [FD-005 report](../benchmarks/fd005_blackwell_report.md): PROCEED on RTX PRO 6000 Blackwell |
| Real-PDB inputs (10GS, 3PTB, 1STP, 1HSG) | Committed (`cceaed6`) | [Fixtures](../fixtures/pdb_complexes/README.md); integrity, scoring and (now) docking inputs |
| FD-006 | Implemented & GPU-verified | CUDA fixed-chart local optimizer: `opt00` BFGS (`921e476`, `70f8574`), `opt01` L-BFGS, `opt02` cautious L-BFGS, `opt03` ADADELTA (`91ba1e4`); FP32 with tolerance-based agreement to the FP64 CPU reference |
| GPU receptor-grid builder | Implemented & GPU-verified (`91ba1e4`) | `CudaSession::build_grid_on_device`, Vina and Vinardo, FP64 accumulation; FD-009 measured 5-16x vs a single-thread CPU reference at 0.375 A, max abs difference 4.4e-3 (Vina, an 8 A cutoff-boundary effect, inferred) and 2.3e-5 (Vinardo) |
| FD-007 | Implemented (`4f2cdda`, `988fa87`) | CPU MC search + RMSD; device used for batched local solves only |
| FD-008 | Implemented for one complex (`cefc5c3`, `b3c7a3a`, `d79c623`) | `dock` CPU/CUDA, `opt00`-`opt03`, Vina/Vinardo; FD-008.04 upstream docking comparison **not done** |
| FD-009 | **Measured, no promotion** | [Report](../benchmarks/fd009_optimizer_report.md), [manifest](../benchmarks/fd009_manifest.json). `opt00` stays baseline; `opt01` is a candidate (3-seed average: equal score, lower RMSD, about 12% less GPU time) pending more seeds/complexes, symmetry-corrected RMSD and a `local_evals`/history sweep. `opt03` rejected at default parameters; `opt02` not promoted |
| FD-010 | Implemented, single device (`531c7e2`, `d79c623`) | Streaming library and `ferrumdock screen`; no cross-ligand kernel batching, no throughput benchmark, FD-010.02 bucketing experiments open |
| FD-011 | Library only | Scheduler/streaming unit-tested; **live multi-GPU scaling open** (one GPU available) |
| FD-013 | Checklist current | [Release checklist](release-checklist.md); license `D-015`, packaging and CI matrix open |
| FD-014 (Vinardo) | Implemented (`17c6001`, `dca3b3d`, `91ba1e4`, `d79c623`) | CPU profile + oracle, CPU/CUDA grids, `score-complex`/`dock`/`screen --scoring vinardo`; [Vinardo 1.2.7 crystal-pose comparison](compatibility-and-validation.md#92-vinardo-127-crystal-pose-comparison). AD4 and custom terms planned |
| Raw-input gateway (PR #3-#5) | Foundation implemented (`dca3b3d` and fixes) | `fd-chem::gateway` and `ferrumdock inspect-input` (PDB, PDBQT, SDF V2000 inspection, preparation policy). It prepares nothing and runs no external adapter |

Open or deferred (not implemented): **`D-015` project license**, **live multi-GPU
scaling (FD-011.03/.04)**, **upstream Vina/GNINA spline-table and per-term
parity (FD-003.04 remainder)**, **external AI rescoring (FD-012)**, AD4 and custom
scorer terms (FD-014.03/.04), device-resident Monte Carlo search, and an upstream
docking-quality comparison (FD-008.04). All other items are planned or deferred.

## 1. Priority and work rules

| Priority | Purpose | Milestones |
| --- | --- | --- |
| P0 | Establish prepared chemistry, reference math and a useful CUDA prototype | FD-001 through FD-005 |
| P1 | Produce and validate real end-to-end docking | FD-006 through FD-008 |
| P2 | Improve an established baseline and make a supported release | FD-009, FD-010, FD-013; FD-014 as prioritized |
| P3 | Scale or extend after prerequisites and a concrete workload justify it | FD-011, FD-012 and deferred research |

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

## 3. P1 — Device local optimization and real docking (status note, 2026-12-02)

- **FD-004 / FD-005 (`caf4741`)**: Pair and grid PTX prototypes validated on NVIDIA RTX PRO 6000 Blackwell (`fd-cuda` live tests + `fd005_profile` PROCEED report).
- **FD-006 (`921e476`, `91ba1e4`)**: Batched CUDA fixed-chart local optimizers `opt00`-`opt03` (`fd_cuda::local_opt`) and the device receptor-grid builder, validated vs FP64 CPU on synthetic, `3ptb` and `10gs` inputs.
- **FD-007 / FD-010 / FD-011 (`4f2cdda`, `531c7e2`)**: Deterministic SplitMix64/PCG64 MC search (`mc_search`), receptor-frame & automorphism RMSD clustering (`rmsd`), multi-device receptor-grouped scheduler (`scheduler`) and streaming pipeline (`streaming`) in `fd-optim`; exposed single-device as `ferrumdock screen` (`d79c623`).
- **FD-008 / FD-013 (`cefc5c3`, `b3c7a3a`, `d79c623`)**: `ferrumdock dock --backend cpu|cuda --optimizer opt00..opt03 --scoring vina|vinardo` wired to `fd_optim::mc_search`, `fd_optim::rmsd` and `fd_cuda::local_opt`, with PDBQT/SDF V2000 writers, `manifest.json`/`scores.tsv` accounting, [release-checklist.md](release-checklist.md) and `dock_real_pdb` E2E tests.
- **FD-009**: [report](../benchmarks/fd009_optimizer_report.md) on all four real-PDB complexes; baseline retained.
- **FD-014 / PR #3-#5**: Vinardo profile (CPU, CUDA, CLI) and the raw-input gateway with `inspect-input`.
- **Remaining gaps**: live multi-GPU hardware benchmark, full Vina/GNINA spline-table parity comparison, an upstream docking comparator run (FD-008.04), external AI rescoring, and project license selection (`D-015`).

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

### FD-008 — First end-to-end docking command

Specification: [CLI and artifacts](cli-and-artifacts.md) and
[compatibility/validation](compatibility-and-validation.md).

| ID | Depends on | Work and likely location | Completion evidence |
| --- | --- | --- | --- |
| FD-008.01 | FD-007 | Validated input/configuration CLI with capability checks | Effective configuration and units are recorded; unsupported chemistry/backends/combinations fail before execution |
| FD-008.02 | .01 | Pose writers, score breakdown, task results and run manifest | Atom identity/graph fidelity, checksums, completion markers and overwrite/cancellation policy are tested |
| FD-008.03 | .01, .02 | One-complex integration fixture and documented workflow | A clean supported environment produces real valid poses from prepared inputs and records limits honestly |
| FD-008.04 | .03 | First docking-quality/runtime comparison | Pinned baselines, seeds, preparation, receptor frame, symmetry-aware metrics and failures are reported together |
| FD-008.05 | .04 | Supported-subset report and CLI handoff update | Every advertised operation has evidence; unresolved parity/chemistry limitations and next tasks remain visible |

## 4. P2/P3 — Improvements and extensions

### FD-009 — Controlled optimizer experiments

The existing [optimizer protocol](optimizers.md) owns the experiment definitions.
These tasks do not promote a method to default in advance.

| ID | Depends on | Work | Completion evidence |
| --- | --- | --- | --- |
| FD-009.01 | FD-008 | Reproducible full-BFGS/Armijo baseline and evaluation counters | Baseline includes local quality and end-to-end docking outcomes, not iteration counts alone. **Done** in the [FD-009 report](../benchmarks/fd009_optimizer_report.md) (matched-start and four-complex docking) |
| FD-009.02 | .01 | L-BFGS under the same objective and line search | History-size ablation separates memory/direction changes from other algorithm changes. **Partial:** `opt01` measured at the default history 7; no history ablation yet |
| FD-009.03 | .02 | Separate line-search/cautious-update comparison | Pin the reproduced method; do not label a partial implementation RILC-BFGS without its full contract. **Partial:** `opt02` measured as one combined variant, not separated |
| FD-009.04 | .01 | ADADELTA comparison and promotion decision | Same prepared starts/profile; equal-time/equal-quality outcomes; retain baseline when no measured advantage exists. **Done at default parameters:** baseline retained, no re-tuning performed |

### FD-010 — One-receptor batch screening

| ID | Depends on | Work | Completion evidence |
| --- | --- | --- | --- |
| FD-010.01 | FD-008 | Bounded batch/queue scheduler and immutable receptor-grid reuse | Cache keys include scientific inputs; shared state cannot be mutated by another task |
| FD-010.02 | .01 | Ligand-size/torsion bucketing and batch-width experiments | Throughput/tail latency and memory measured without changing per-task scientific effort |
| FD-010.03 | .01 | Overlap preparation/transfer/compute/output where useful | Correct stream completion and resource ownership; end-to-end timing includes pipeline stages |
| FD-010.04 | .01–.03 | Explicit continuation/retry policy and full batch accounting | Duplicate IDs, mixed failures, OOM and cancellation preserve task identity and requested budgets |

### FD-011 — Paired receptors and multiple GPUs

| ID | Depends on | Work | Completion evidence |
| --- | --- | --- | --- |
| FD-011.01 | FD-010 | Receptor-aware memory budget, grid lifetime and eviction | No cross-receptor grid reuse; reloading/turnover costs reported |
| FD-011.02 | .01 | Independent paired-complex workload and Uni-Dock paired-batch comparator | Relevant upstream batch mode and scientific settings disclosed |
| FD-011.03 | FD-010 | Multi-device task ownership and error isolation | Correct device/stream identity, no duplicate/lost work, one failing device does not fabricate success |
| FD-011.04 | .02, .03 | Fixed-work and scaled-work measurements | Device utilization, CPU/I/O limits, total cost and quality reported with scaling efficiency |

### FD-012 — External rescoring, deferred

| ID | Depends on | Work | Completion evidence |
| --- | --- | --- | --- |
| FD-012.01 | Classical release readiness plus explicit owner prioritization | Concrete model choice and versioned pose-batch/score/atom-mapping adapter contract | Required features, score directions/units and per-pose IDs cannot be confused or silently reordered; reference model and licenses recorded |
| FD-012.02 | .01 | First optional Python-free no-gradient final-rescoring adapter; ONNX-compatible runtime candidate | Feature/output parity vs pinned model, explicit ownership/device/stream synchronization; unsupported layouts fail or use a declared copy path; end-to-end timing |
| FD-012.03 | .02 plus a demonstrated need and separate prioritization | Gradient-refinement/chunked-search capability design | Energy/gradient consistency and execution budgets validated before any search integration |

Do not make a model, PyTorch, Python SDK or DLPack integration a dependency of
FD-001–FD-008 or the classical release. Preserve graph/atom identity, pose
batch identity/frame, score metadata and buffer leases as part of existing
empirical tasks; do not create extra inference modules or unused public APIs.
After .02, native Rust inference and molecular operator ports may be considered
as separately prioritized follow-ups with model-specific parity and measured
benefit; do not automatically implement them or assign new canonical FD IDs.
"Zero copy" is conditional on compatible layouts and lifetimes, not an
unconditional promise. See the [staged roadmap](../PROJECT.md#staged-product-development--classical-first-ai-later)
and [extension contract](scoring-extension-spec.md#4-deferred-external-adapter-boundary).

### FD-013 — Initial supported release

Specification: [runtime and release](runtime-and-release.md).

| ID | Depends on | Work | Completion evidence |
| --- | --- | --- | --- |
| FD-013.01 | FD-004, refined after FD-008 | Record supported toolchain/device/platform matrix | Observed build/runtime/numerical results for each advertised combination |
| FD-013.02 | FD-008 | Separate fast CPU CI, GPU validation and benchmark artifact collection | Jobs run on appropriate environments and results identify tested code/input/device versions |
| FD-013.03 | FD-008 and project license decision | Source/binary/container distribution and dependency provenance | Clean install/run, matching source, checksums and applicable notices; no untested portability claims |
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
| FD-014.03 | .01 | AD4 profile if prioritized | Separate electrostatic/desolvation/charge/parameter and torsional rules; no reuse of incompatible Vina radii by accident |
| FD-014.04 | .01 | Documented custom term/weight extension mechanism | Supported compositions are validated; new mathematical terms include derivatives and device implementation, not just a config name |

## 5. Deferred topics, retained without making them release gates

| Topic | Prerequisite and reason to revisit |
| --- | --- |
| CLS, geometric preconditioning, parallel trial evaluation | Established baseline and isolated evaluation/latency bottleneck; independent ablations |
| FIRE, Adam, nonlinear CG, diagonal/BB methods, trust-region methods | A concrete weakness in the supported optimizer; no broad optimizer collection without evidence |
| Coarse/fine hybrid minimization and adaptive budgets | Separate global-search behavior study because attraction basins/acceptance can change |
| Alternative global search: GA, differential evolution, tempering, CSA | Measured search-quality limitation after a working baseline |
| Flexible receptor residues, macrocycle closure, covalent docking, multiple ligands | New chemistry/geometry contract and fixtures; separate feature scope |
| Specialized metal/water/cofactor models | Explicit preparation and scientific validation, beyond recognizing a raw label |
| Checkpoint/resume | Long-run restart cost justifies a complete versioned state contract |
| Python/in-memory SDK and native binary plugins | Stable supported operations and an actual integration need |
| Portable GPU backends, web UI, remote services or cluster orchestration | Separate prioritization after the CUDA CLI serves its intended workload |

## 6. Next-session instruction

Read [the document index](README.md), the status table above and
[open-decisions.md](open-decisions.md), and confirm the actual code status
first. Eligible next work: the open part of FD-003.04; an FD-009 follow-up
(more seeds/complexes, symmetry-corrected RMSD, `opt01` history/budget sweep,
separately re-tuned ADADELTA); FD-008.04 against a pinned upstream comparator;
FD-010.02 bucketing/throughput measurements; FD-011 on a multi-GPU host.
Implement the smallest coherent increment, verify its invariants, and update
only the task statuses demonstrated by that work.

The draft schemas and proposed CUDA/search conventions may be refined during
implementation. A necessary routine design choice can be resolved within the
task and documented; this backlog does not create a blanket requirement to stop
and ask for permission at every unresolved field.
