# Implementation plan and CLI handoff

Status: M0 bootstrap complete. FD-001 through FD-011 and FD-013/FD-014 (Vinardo)
are implemented for the single-complex and single-device scope recorded in the
[task graph](#task-graph) and [completion notes](#completion-notes-fd-005--fd-014),
including CPU and CUDA docking (`opt00`-`opt03`), the Vinardo profile, the raw-input
gateway, and the streaming `screen` CLI. The FD-003 upstream comparison is
partial. The FD-009 Blackwell comparison
([report](../benchmarks/fd009_optimizer_report.md)) promoted no optimizer.
Open: `D-015` license, live multi-GPU scaling, upstream spline-table parity and
external rescoring. Updated 2026-12-02.

Executed checks and current limitations are recorded in [bootstrap-validation.md](bootstrap-validation.md).

This file owns milestone order and coarse status. The canonical detailed work
items, dependencies and completion evidence are in
[implementation-backlog.md](implementation-backlog.md). Use the
[document index](README.md) for component specifications and
[open-decisions.md](open-decisions.md) for draft choices.

## Goal and current boundary

Build a correct, measurable CUDA empirical docking engine with a Rust host. Preserve clean scoring and optimizer boundaries so later extensions do not require rewriting search. AI integration is not part of the first milestones.

M0 provided a buildable workspace, a raw PDBQT atom-record parser and type registries, CPU pair scoring, a generic numerical optimizer, developer-facing CLI commands, and this plan. These are reference components. A runnable `dock` name must not be mistaken for an implemented docking pipeline.

**Do not require a full independent Rust CPU docking engine before testing CUDA.** Implement enough CPU reference behavior to validate the next device component; reuse pinned upstream executables as end-to-end comparators.

## Start a coding session

Read the root `AGENTS.md`, the [document index](README.md), this plan and the
next detailed [backlog item](implementation-backlog.md). Read its linked
component specifications, including [chemistry-and-scoring.md](chemistry-and-scoring.md)
for chemistry/scoring work. Inspect the current source and repository status
before assuming a task is complete. `cargo run -p fd-cli -- status` and
`cargo run -p fd-cli -- plan` are the bootstrap entry points; use `--help` for
the exact current command surface.

The synthetic optimizer demo and pair-scoring command check development plumbing. They are not docking benchmarks. Build and tests should work on a machine without CUDA. Device-dependent checks belong in an explicitly invoked GPU suite once such a backend exists.

### Suggested next instruction for a CLI coding agent

> Read AGENTS.md, docs/README.md and the status table in docs/implementation-backlog.md. Confirm the code status, then take the next eligible item: the open part of FD-003.04 (upstream per-term/gradient/grid comparison), an FD-009 follow-up (more seeds/complexes and a symmetry-corrected RMSD before reconsidering OPT-01), or the FD-011 live multi-GPU run when a multi-GPU host exists. Record real device, driver and toolchain evidence for any GPU claim. Do not claim Vina/GNINA parity, and do not start AI integration.

Task completion requires source, tests, and evidence recorded together. A task is not complete because its future interface is declared. A later session should update this document with a commit or report link, rather than silently changing a checkbox.

## Task graph

All paths marked *planned* are proposed destinations, not existing implementations.

| ID | Task | Dependencies | Primary implementation area | Status |
| --- | --- | --- | --- | --- |
| FD-000 | Workspace, CPU reference components, truthful CLI, design docs | None | Existing six crates and docs | Complete: [validation](bootstrap-validation.md) |
| FD-001 | Prepared input fixtures, chemistry typing, and provenance contract | FD-000 | `fd-chem`, `fd-cli`; `fixtures/` | [Implemented](#fd-001-completion-note) for `fdmol-v1`. Code gate passed (`task-232`). |
| FD-002 | Pose transforms and molecular gradient projection | FD-001 | `fd-core`, `fd-chem`; reference tests | [Implemented](#fd-002-completion-note) for the CPU reference, with review fixes and the fixed local chart (`fd-002-003-spec-align`, pending owner admission). |
| FD-003 | CPU molecular objective and grid reference | FD-001, FD-002 | `fd-scoring`, `fd-chem`, `fd-cli` | [Implemented](#fd-003-completion-note) as a CPU reference. `FD-003.04` is [partial](compatibility-and-validation.md#9-fd-00304-stored-vina-reference-comparison): stored Vina crystal-pose scores only. |
| FD-004 | Small CUDA energy/gradient prototype | FD-002, FD-003 | `fd-cuda`; `kernels/` | Implemented & GPU-verified (`24f3888`, `a51b8d4`) |
| FD-005 | CUDA prototype decision report | FD-004 | `benchmarks/`, `fd005_profile` | Complete (`caf4741`): PROCEED to device local opt on RTX PRO 6000 Blackwell |
| FD-006 | Device local optimizer baseline | Proceed decision from FD-005 | `fd-cuda` (`local_opt`), `kernels/vina_local_opt.cu` | Implemented & GPU-verified: `opt00` BFGS (`921e476`, `70f8574`); `opt01`-`opt03` kernels (`91ba1e4`) |
| FD-007 | Monte Carlo search and candidate output | FD-006 | `fd-optim` (`mc_search`, `rmsd`) | Implemented (`4f2cdda`, `988fa87`): CPU MC + generic `PoseSearchEvaluator` batched trait |
| FD-008 | Real docking CLI and baseline validation | FD-007 | `fd-cli` (`dock`, `writer`, `manifest`), `dock_real_pdb` | Implemented for single-complex CPU and CUDA, `opt00`-`opt03`, Vina and Vinardo (`cefc5c3`, `b3c7a3a`, `d79c623`); four real-PDB complexes benchmarked in FD-009. No upstream Vina/GNINA docking comparison |
| FD-009 | Controlled optimizer comparisons | FD-008 | `fd-cuda` (`fd009_optimizer_bench`), `benchmarks/` | Measured on Blackwell: [report](../benchmarks/fd009_optimizer_report.md). No promotion; `opt00` stays baseline, `opt01` is a candidate needing more seeds |
| FD-010 | Batched screening and scheduling | FD-008 | `fd-optim` (`scheduler`, `streaming`), `fd-cli` (`screen`) | Library (`531c7e2`) and single-device `screen` CLI (`d79c623`) implemented; no cross-ligand kernel batching, no throughput benchmark |
| FD-011 | Receptor heterogeneity and multi-GPU | FD-010 | `fd-optim` (`scheduler`, `streaming`) | Library implemented & unit-tested; `screen` is single-device; live multi-GPU hardware run open |
| FD-012 | External rescoring adapter design/implementation | FD-008; separately prioritized | Future adapter modules | Deferred |
| FD-013 | Initial supported release, environment matrix and packaging | FD-008; toolchain work begins with FD-004 | `docs/release-checklist.md`, CI | Checklist current; license selection (`D-015`) & packaging open |
| FD-014 | Additional empirical scorer profiles and native extension mechanism | FD-008; separately prioritized | `fd-scoring`, profile typing and CUDA variants | Vinardo implemented on CPU (`17c6001`, oracle `dca3b3d`), CUDA (`91ba1e4`) and CLI (`d79c623`); AD4/custom terms planned |

PR #3-#5 (raw-input gateway `fd-chem::gateway`, `inspect-input`, Vinardo profile
oracle; commit `dca3b3d` and its review fixes) and PR #6 (streaming pipeline;
`531c7e2`) are recorded in the [completion notes](#completion-notes-fd-005--fd-014).
The commit message of `dca3b3d` labels part of that work FD-015 to FD-017; those
IDs are not defined in the backlog.

FD-009 and FD-010 can proceed independently once the shared baseline is stable. FD-012 is a preserved extension point, not a dependency of docking acceleration.
FD-013 turns a validated subset into a supported distribution. FD-014 records
the empirical-SF extension goal without requiring multiple scorers for the first
prototype or release. Detailed prerequisites are in the backlog.

## Milestone acceptance criteria

The completion notes record the implementation and verification reported at the
time of each milestone's handoff.

### FD-001 — Prepared inputs and provenance

Define a minimal prepared input contract containing atoms, coordinates, types, bonds/torsion ownership, exclusions, and identifiers. Keep preparation external initially. Include valid and rejected synthetic fixtures with documented provenance. Fixture licenses and redistribution rights must be explicit before incorporating external structures.

At the PR #2 baseline, strict per-atom PDBQT parsing and explicit AD4/XS
registries were available. The milestone also requires full file/tree
handling, a prepared graph and hydrogen policy, topology-dependent XS
assignment, complete atom maps, and molecule-level fixtures.

Parsing one record must not satisfy the entire milestone. Use the precise contracts and golden-fixture list in [chemistry-and-scoring.md](chemistry-and-scoring.md).

[prepared-input-spec.md](prepared-input-spec.md) provides the proposed schema,
PDBQT state machine, source maps, role restrictions and rejection cases.

Acceptance:

- Receptor and ligand atom identity/order round-trip without silent reordering.
- Units and charge/typing requirements are machine-readable or explicitly documented.
- Invalid indices, nonfinite coordinates, invalid torsion trees, and unsupported chemistry are rejected.
- `TORSDOF`, active pose torsions, and effective Vina reporting torsions remain separate quantities.
- Unsupported/unknown atom labels and missing preparation data cannot silently become default carbon types or zero charges.
- The format does not imply that atom typing, protonation, or torsions were inferred by FerrumDock.

#### FD-001 completion note

1. **Revision and files:** uncommitted changes on base `06acd8057b31bbee73928db68d70ac0b743bcee4`, pending owner admission. `crates/fd-chem` (`document`, `manifest`, `molecule`, `typing`, `sha256` modules and `prepared_tests`), `crates/fd-cli` (`inspect-prepared`, status/help, integration tests), `fixtures/`, and docs. `fd-core` is unchanged; no external dependency was added.
2. **Supported subset and limits:** see [the profile](chemistry-and-scoring.md#implemented-prepared-input-profile-fdmol-v1). Not supported: multi-model files, flexible receptors, macrocycles/cyclic torsions, SDF/MOL input, chemical perception, valence/stereochemistry/protonation checks, interpretation of SMILES remarks, and pose export. Complete fixed-distance intramolecular pair lists are left to FD-003. A ligand with disconnected components is rejected.
3. **Commands (2026-12-02, Rust 1.85.1):** `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets --locked --offline -- -D warnings` and `cargo test --workspace --locked --offline` passed: 43 tests (fd-chem 20, fd-cli 11, fd-optim 8, fd-scoring 4).
4. **References and fixtures:** typing and effective-torsion rules follow the [chemistry specification](chemistry-and-scoring.md), which pins AutoDock Vina `bb64e5e26b520569a86360d69248069b5e665b3f`. Upstream was not executed or re-inspected for this task, and no parity is claimed. Fixtures are [synthetic](../fixtures/README.md). Effective torsion expectations (0, 1.0, 1.5) are exact hand calculations.
5. **GPU:** not applicable.
6. **Next eligible task:** FD-003, after owner acceptance of FD-002.

Later changes: the line "`fd-core` is unchanged" and the test counts describe
that revision. Prepared RCSB complexes were added in `cceaed6`.

### FD-002 — Pose geometry

Implement translation, rigid rotation, torsion subtree transforms, and Cartesian-to-parameter gradient projection. Define quaternion normalization, tangent-update, periodic-angle, and optimizer-history policies.
The detailed draft is [search-and-pose-spec.md](search-and-pose-spec.md).

Acceptance:

- Rigid transforms preserve internal distances; torsion moves only the declared subtree.
- Analytic parameter gradients match finite differences at ordinary configurations.
- Tests cover angular wrapping, a near-zero rotation, and coupled rotation/torsion motion.
- Unsupported cyclic constraints fail explicitly.

#### FD-002 completion note

Implemented: world-frame SE(3) retraction, periodic torsions, validated subtree transforms and Cartesian gradient projection, with prepared-ligand conversion and root-centroid pivot. Synthetic finite differences cover rigid and nested torsion poses, near-zero and equatorial rotations, wrapping and prepared fixtures; receptor conversion and invalid geometry are rejected. This is CPU reference geometry, not molecular scoring or docking. On 2026-12-02 with Rust 1.85.1, `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets --locked --offline -- -D warnings`, and `cargo test --workspace --locked --offline` passed. The live GPU test was ignored; CUDA execution is not validated.

**Alignment follow-up (`fd-002-003-spec-align`, base `cceaed6`, pending owner admission, 2026-12-02):**

- Fixed: `Vec3::try_normalize` for subnormal/extreme vectors with distinct non-finite and invalid-minimum errors; private `UnitQuaternion` fields and a non-panicking product; canonical `to_rotation_vector` for antipodal half turns; private `MolecularKinematics` fields with getters; history reset on a non-finite step under every policy.
- `c0` is now the root **heavy-atom** centroid. Empty, out-of-range, duplicated or moving root lists and a root without heavy atoms are errors ([Q-005](open-decisions.md#q-005-resolution)).
- Added `LocalChart`, SO(3) left-Jacobian helpers, `FixedChartObjective` and `EvalError::OutOfDomain` ([spec status](search-and-pose-spec.md#32-cpu-implementation-status)).
- ADADELTA returns its best valid state; `Termination::BestStateNotConverged` was added. The OPT-02 Armijo fallback is [documented](optimizers.md#implemented-cpu-reference-behavior).
- CPU BFGS observations from `fixed_chart.rs` (default options; search objective, kcal/mol):

| Start | Energy | Final gradient norm | Iterations / evaluations | Termination |
| --- | --- | ---: | --- | --- |
| mini fixtures, direct, displaced pose | 12.447019 → -0.088157 | 4.175e-3 | 37 / 463 | line-search-failed |
| mini fixtures, 0.375 A grid, displaced pose | 12.378032 → -0.562654 | 6.887e-1 | 102 / 543 | line-search-failed |
| 3PTB, direct, crystal pose | -6.189371 → -6.506152 | 1.080e-1 | 29 / 504 | line-search-failed |

**None of the three solves converged.** A one-off probe along `-gradient` from each final point found: for 3PTB a +3.38e-3 energy jump that stays as the step shrinks to 1e-12, with one pair leaving the 8 A cutoff (the hard-cutoff discontinuity); for the grid case, agreement with the linear prediction only for steps of 1e-8 and below, consistent with a nearby cell face (face crossing not directly identified); for the mini direct case, agreement at all tested steps, so the failure along the quasi-Newton direction is unexplained. These runs show that the chart works with the optimizer, not that molecular minimization is adequate; FD-006.01 must address termination on this objective.
- Checks on 2026-12-02, Rust 1.85.1: `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets --locked --offline -- -D warnings` and `cargo test --workspace --locked --offline` passed with 112 tests; 2 live-GPU tests were ignored. Before the fixes, temporary probes reproduced the subnormal-normalization, antipodal-quaternion, non-finite-reset, ADADELTA higher-energy and root-hydrogen anchor defects. The debug-profile scoring test builds four 0.375 A grids (about 23–33 s each).

### FD-003 — CPU molecular objective and grids

Extend pair references to a declared receptor–ligand objective with correct atom typing and exclusions. Add the chosen grid layout/interpolation and its derivative. Pin the upstream scorer version used for comparison. State which corrections and refinement differences remain unsupported.

Acceptance:

- Energy and gradients agree with finite differences away from documented nondifferentiable boundaries.
- Grid versus direct scoring errors are quantified as resolution changes.
- Input preparation and scorer settings reproduce the comparison fixtures.
- A complete Vina compatibility claim is withheld until all required terms and conventions are covered.

#### FD-003 completion note

**Open item:** when this note was written, no upstream comparison existed. `fd-002-003-spec-align` later added a [comparison with stored Vina 1.2.7 values](compatibility-and-validation.md#9-fd-00304-stored-vina-reference-comparison) for inter, intra and total at four crystal poses. Vina was not re-run, there are no per-term or gradient references, and the grid differs from the stored values by 0.34–1.02 kcal/mol on the intermolecular term. The third acceptance criterion above is therefore only partly addressed, and no Vina compatibility is claimed.

1. **Revision and files:** uncommitted changes on base `74fca72460b9b8a2d748c3d67461bba25e7b64d6`. `crates/fd-scoring` (`lib.rs` scalar pair energy; new `molecular`, `grid`, `reporting` modules), `crates/fd-chem` (`build_molecular_system`, exclusion predicates, new `scoring_tests`), `crates/fd-cli` (`score-complex`, status/help, tests) and this file. No external dependency was added; `fd-scoring` does not depend on `fd-chem`.
2. **Supported subset:**
   - Rigid receptor and one flexible ligand. `search_objective = intermolecular + intramolecular + box_penalty + constraint_penalty`; the constraint term is always zero. Hydrogens have no XS site and no box penalty.
   - An intramolecular pair is excluded if it is 1-2/1-3/1-4, in one rigid fragment, or topologically fixed in distance: no branch moves exactly one of the two atoms while neither lies on that branch's axis. Accidental geometric invariance (for example collinear atoms) is not detected.
   - Direct mode uses analytic pairs at actual positions. A zero center distance in an evaluated pair is an explicit error. **The identity pose of the committed receptor and ligand fixtures has such an overlap**, so `score-complex --mode direct` exits 1 on them; its success path is tested on a translated temporary copy. A different `r = 0` policy would be a named scorer change and was not made.
   - Grid mode is `G(clamp_to_search_box(x)) + E_box(x)` for 19 probe types in FP64, with energy and derivative from the same corners. Clamping uses the search box, not the lattice extent `min + M*h`: the latter overshoots when size is not a multiple of spacing, where dropping the interpolated derivative on an outside axis would disagree with the energy. Stored values are limited to 2^26.
   - The grid cache key covers receptor PDBQT hash, typing policy, scorer name, weights, cutoff, box, spacing and precision, plus the box penalty stiffness and a non-cryptographic fingerprint of typed receptor sites (the PDBQT hash does not cover the manifest bond graph). No on-disk or in-memory grid cache exists yet. Evaluation rejects a grid with a different box, weights or typed receptor sites.
   - Reporting implements `(E_inter + E_intra - E_intra_ref) / (1 + 0.05846 * N_eff)` with score-only and docking references. Penalties never enter it.
   - `score-complex` scores only the identity pose. Its default box is the ligand XS-atom bounding box plus 4 angstroms per side, with stiffness 1000 kcal/(mol angstrom^2); the default grid spacing is 0.375 angstroms.
   - **Not supported:** upstream spline tables (pairs are analytic), refinement and other upstream search behavior, flexible receptors, macrocycles, multiple ligands, FP32, grid persistence and molecular optimization.
3. **Commands (2026-12-02, Rust 1.85.1):** `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets --locked --offline -- -D warnings` and `cargo test --workspace --locked --offline` passed: 78 tests (fd-chem 30, fd-cli 15, fd-core 2, fd-cuda 4, fd-optim 12, fd-scoring 15). The live GPU test was ignored. The `ferrumdock status` test assertion for molecular scoring changed from `not implemented` to `available`, which changes an existing verifier.
4. **References, fixtures and tolerances:** the reported-score form follows the [chemistry specification](chemistry-and-scoring.md), which pins AutoDock Vina `bb64e5e26b520569a86360d69248069b5e665b3f`; upstream was not re-inspected or executed. The committed fixtures have no movable intramolecular pair, so exclusion and intramolecular gradient tests use synthetic one- and two-torsion ligands built in memory; the topological rule is also compared with distances under perturbed torsions. Pose-parameter finite differences (step 1e-6, absolute tolerance 1e-6, guarded 1e-4 from cutoffs, pair kinks, cell and box faces) pass in both modes for the three fixture ligands and both synthetic ones, inside and partly outside the box. Grid nodes match direct sums within 1e-12. Against `mini_receptor`, RMS grid-minus-direct error over the 4 probe sites of `one_torsion_ligand` at 235 fixed off-lattice points more than 2.5 angstroms from every receptor atom, in an 8 x 8 x 6 angstrom box, was 0.149, 0.0440 and 0.0121 kcal/mol at spacings 1.0, 0.5 and 0.25 angstroms. This excludes the steep repulsive core and is not a general accuracy bound.
5. **GPU:** not applicable.
6. **Next eligible task:** the open part of FD-003.04, and FD-004 after owner acceptance of FD-003. The FD-004a prototype was committed separately (`24f3888`) and does not complete FD-004.

The counts, base revision and limits in items 1–4 describe that revision; molecular optimization has since been exercised as recorded in the [FD-002 follow-up](#fd-002-completion-note).

### FD-004 and FD-005 — CUDA prototype and decision

Add opt-in CUDA compilation/runtime setup without making CPU development depend on CUDA. Transfer prepared immutable data once; evaluate a batch of poses and return values/gradients. Start with one receptor and one GPU. Measure host transfers, kernel execution, and complete evaluation separately.
Use [cuda-backend-spec.md](cuda-backend-spec.md) for device ownership/ABI/workspace
contracts and [compatibility-and-validation.md](compatibility-and-validation.md)
for comparison layers and tolerance selection.

The decision report must contain reproducible hardware/toolchain/configuration records, numerical errors, poses per second versus batch size, and a profile identifying the limiting component. Include ligand size and torsion variation. Compare at least two plausible parallel mappings where profiling justifies it.

**Proceed** if the implementation is numerically trustworthy and the profile supports a plausible device-resident optimizer/search path on the intended workloads. **Revise** if occupancy, transfers, or irregular work dominate. **Pause** if the required correctness or useful workload performance cannot be established. No fixed speedup is promised in advance.

### FD-006 — Device local optimization

Implement the baseline molecular BFGS/Armijo behavior with bounded work, nonfinite detection, curvature safeguards, and explicit termination. Start from matched prepared poses and compare with the CPU reference. Full matrices, packed storage, and kernel fusion are profiling choices.

Acceptance includes final energy/gradient distributions, failure counts, objective-evaluation counts, runtime distributions, and memory/register use. Bitwise trajectory identity is not expected across CPU/GPU; permitted numerical and behavioral differences must be documented.

### FD-007 — Device search

Move mutation, local minimization, acceptance, random state, and candidate retention into the device execution design. Seed trajectories reproducibly within a declared implementation/version. Preserve an explicit diversity criterion. Export candidates with their identities, parameters, and raw score components.

Acceptance includes fixed-seed repeatability on the same configuration, seeded multi-run comparisons, finite valid poses, correct box/bond constraints, and no per-step CPU callbacks. Long chains and many short chains are different search budgets and must be reported as such.

### FD-008 — First real docking command

Add supported prepared input loading, validated search-box/configuration handling, a real pose-output writer, and a run manifest. Begin with a narrow documented input format. Use pinned GNINA with CNN disabled and a suitable GPU docking comparator under disclosed settings.
Follow [cli-and-artifacts.md](cli-and-artifacts.md) for configuration, output
mapping, failure/partial states and complete task accounting.

Acceptance is the first end-to-end benchmark report: throughput and latency alongside pose quality, failure rates, and compatibility limitations. CPU numerical unit tests alone cannot satisfy it. Replace the explicit unavailable error only when this path produces and validates real molecular results.

### FD-009 — Optimizer experiments

Run the four initial experiments defined in [optimizers.md](optimizers.md), changing one factor at a time. Maintain the baseline until a candidate improves the relevant time/quality frontier. Do not introduce a composite geometric/CLS/hybrid optimizer as the default without separate ablations.

First live measurement: [FD-009 Blackwell report](../benchmarks/fd009_optimizer_report.md)
(matched-start local optimization, equal-evaluation and calibrated equal-GPU-time
docking, Vina vs Vinardo). Outcome: baseline retained; see the note below.

### FD-010 and FD-011 — Scaling

First optimize multiple ligands against one receptor, with grid reuse, memory budgeting, and atom/torsion bucketing where justified. Then measure heterogeneous receptors and multiple GPUs separately. Include preparation and output throughput to expose new host bottlenecks. Device count alone is not a scaling result.

### FD-012 — Deferred rescoring

Design an adapter around stable batches, atom mappings, score metadata, ownership, and synchronization. A no-gradient final rescoring adapter should precede model-driven local optimization. No specific AI framework or model is a prerequisite for the first docking release.
The deferred boundary is detailed in [scoring-extension-spec.md](scoring-extension-spec.md).

### FD-013 — Initial supported release

Establish a narrow measured environment matrix, separate CPU/GPU checks,
reproducible source/binary or container delivery, explicit license/provenance,
versioned schemas and release notes matching the actual supported subset.
No scientific performance claim follows from packaging alone. Use the gates in
[runtime-and-release.md](runtime-and-release.md).

### FD-014 — Additional empirical profiles

When prioritized, add native scorer capability selection and independently
validated Vinardo, AD4 or custom-term profiles. Each owns its typing, parameters,
derivatives, exclusions and reporting rules. A new name or coefficient table is
not sufficient evidence of a complete scorer. See
[scoring-extension-spec.md](scoring-extension-spec.md).

## Completion notes (FD-005 – FD-014)

Condensed notes for the work after FD-004; earlier notes above are unchanged.
Common environment: Linux x86_64, Rust 1.85.1, NVIDIA RTX PRO 6000 Blackwell
Max-Q (CC 12.0, driver 580.178.04, CUDA driver API 13.0), checked-in PTX (NVRTC
12.8.93, `compute_75`, JIT by the driver, default math). Verification of this
revision: `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets
--locked --offline -- -D warnings` and `cargo test --workspace --locked --offline`
passed with 235 passing tests and 13 ignored live-GPU tests (the ignored `fd-cuda` and `fd-cli` GPU tests were also run and passed: 29/29 and 4/4) (see [release-checklist.md](release-checklist.md)). None of
these claims is Vina/GNINA parity: scoring is analytic Vina/Vinardo-form, and
upstream comparisons are limited to the [stored crystal-pose scores](compatibility-and-validation.md#9-fd-00304-stored-vina-reference-comparison).

- **FD-005 (`caf4741`, `89a1304`)**: `fd005_profile` and
  [report](../benchmarks/fd005_blackwell_report.md); decision PROCEED.
- **FD-006 (`921e476`, `70f8574`, `91ba1e4`)**: batched fixed-chart device local
  optimization, FP32. `opt00` BFGS + Armijo, `opt01` L-BFGS (history <= 7),
  `opt02` cautious L-BFGS with weak-Wolfe + Armijo fallback, `opt03` ADADELTA
  returning the best valid state; one termination vocabulary on host and device.
  Validated against the FP64 CPU reference on synthetic and real-PDB inputs with
  tolerances, not bitwise identity. Limit: 7-entry L-BFGS history cap (CPU
  default is 10); dense BFGS has a dimension limit and `dock` directs larger
  ligands to `opt01`-`opt03`.
- **FD-007 (`4f2cdda`, `988fa87`)**: deterministic CPU MC search, RMSD with
  automorphism handling, candidate retention. Search itself runs on the host and
  calls the device for batched local solves; there is no device-resident MC.
- **FD-008 (`cefc5c3`, `b3c7a3a`, `bebbdb7`, `d79c623`)**: `ferrumdock dock` with
  CPU/CUDA backends, `opt00`-`opt03`, `--scoring vina|vinardo`, PDBQT/SDF/TSV/JSON
  writers and a run manifest; the CUDA backend builds the receptor grid on the
  device (`CudaSession::build_grid_on_device`) and never falls back to the CPU.
  Evidence: `dock_real_pdb` tests, the [Phase C record](compatibility-and-validation.md#10-phase-c-end-to-end-docking-observations-3ptb-and-10gs-2026-12-02)
  and the four-complex FD-009 runs. Docking quality is poor on `1hsg` and `10gs`
  at small budgets; no upstream docking comparator has been run.
- **FD-009 (this revision)**: `fd009_optimizer_bench`, [manifest](../benchmarks/fd009_manifest.json)
  and [report](../benchmarks/fd009_optimizer_report.md): device vs FP64 CPU grid build
  (5-16x on a single-thread reference; agreement 2e-5 Vinardo, 4.4e-3 Vina),
  matched-start local optimization, equal-evaluation and calibrated equal-GPU-time
  docking, Vina vs Vinardo. Decision: no promotion; `opt00` remains the baseline.
  Limits: one GPU, three seeds for the dock comparison, no Nsight profile,
  RMSD without symmetry correction.
- **FD-010 / PR #6 (`531c7e2`, `d79c623`)**: bounded streaming pipeline
  (admission credits, receptor-grid cache keyed by receptor/box/spacing/scoring/
  backend, terminal accounting) and the `ferrumdock screen` single-device CLI over a
  JSON task manifest. Tasks run one at a time; no cross-ligand kernel batching and
  no throughput study yet.
- **FD-011**: scheduler/streaming library with unit tests; the CLI is
  single-device. Live multi-GPU scaling is **not** measured (one visible GPU).
- **FD-013 (`cefc5c3`)**: [release checklist](release-checklist.md) kept in sync
  with the verified CLI surface and environment matrix. License selection
  (`D-015`) and packaging remain open; `publish = false`.
- **FD-014 / PR #3-#5 (`17c6001`, `dca3b3d`, `7f9346d`, `2f0f900`, `99ba10f`,
  `cf80929`, `91ba1e4`, `d79c623`)**: Vinardo (CPU profile with oracle, grids,
  `score-complex --scoring vinardo`, device profile, `dock`/`screen`
  `--scoring vinardo`) and the raw-input gateway (`fd-chem::gateway`,
  `inspect-input`: format detection and policy-checked inspection of PDB, PDBQT
  and SDF V2000; it prepares nothing and runs no external adapter). Vinardo
  matches pinned upstream values only for crystal-pose `score_only` on four
  complexes (see the [comparison](compatibility-and-validation.md#92-vinardo-127-crystal-pose-comparison)).
  AD4 and custom terms are not implemented.

## Required completion note

For each completed task, record:

1. Commit and changed files.
2. Supported input/algorithm subset and remaining limitations.
3. Commands actually run and their outcome.
4. Reference versions, fixture provenance, and numerical tolerances.
5. For GPU work, device/driver/CUDA versions, precision, and profiling evidence.
6. The next eligible task and any design decision changed by the results.

Keep benchmark artifacts separate from generated molecular datasets. Do not commit large datasets, private receptor structures, temporary binaries, or cached model weights.
