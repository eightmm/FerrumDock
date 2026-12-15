# Implementation plan and CLI handoff

Experimental CPU/CUDA single-complex and multi-seed docking and screening run
on prepared inputs. CUDA screening supports static sharding across selected
devices and exact-parity compatible identical-ligand GPU batch packing; CPU
docking builds active-type FP64 grids in parallel and optimizes chains across
`--cpu-threads`, with default `dof-scaled-v1` budgets (`--mc-steps auto`,
`--local-evals auto`). The implementation also includes shared-grid CUDA batch
solving, opt-in `--resident-mc`, a CUDA device pool, CPU AD4/custom pair and
grid/map scoring (`ad4_grid`, `ad4_map`, `custom` F0/F1), `fd-optim::lga`,
expanded raw-input inspection, and external preparation and rescoring commands.
Updated 2026-12-03 for `53b663e`.

Wave H/I/J add candidate device kernels and tested library/tool modules;
see the [integrated module inventory](../PROJECT.md#workspace-and-implementation-evidence).
These additions do not by themselves expose new CLI commands.

See the [release checklist](release-checklist.md) for the support matrix and
[bootstrap validation](bootstrap-validation.md) for historical checks.

This file owns milestone order and coarse status. The canonical detailed work
items, dependencies and completion evidence are in
[implementation-backlog.md](implementation-backlog.md). Use the
[document index](README.md) for component specifications and
[open-decisions.md](open-decisions.md) for draft choices.

## Goal and current boundary

Build a correct, measurable CUDA empirical docking engine with a Rust host. Preserve clean scoring and optimizer boundaries so later extensions do not require rewriting search. AI integration is not part of the first milestones.

M0 provided a buildable workspace, a raw PDBQT atom-record parser and type registries, CPU pair scoring, a generic numerical optimizer, developer-facing CLI commands, and this plan. The current `dock` and `screen` paths build on those reference components.

**Do not require a full independent Rust CPU docking engine before testing CUDA.** Implement enough CPU reference behavior to validate the next device component; reuse pinned upstream executables as end-to-end comparators.

## Start a coding session

Read the root `AGENTS.md`, the [document index](README.md), this plan and the
next detailed [backlog item](implementation-backlog.md). Read its linked
component specifications, including [chemistry-and-scoring.md](chemistry-and-scoring.md)
for chemistry/scoring work. Inspect the current source and repository status
before assuming a task is complete. Check `cargo run -p fd-cli -- status` and
`cargo run -p fd-cli -- --help`. The `dock` parser and top-level help expose
`--refine-direct none|rescore|minimize`, `--refine-top-k N` (also on `screen`), `--seeds`/`--num-seeds`,
`--mc-steps N|auto`, `--local-evals N|auto`, `--cpu-threads N`,
`--cuda-mapping auto|thread|warp`, and `--resident-mc`.

The synthetic optimizer demo and pair-scoring command check development plumbing. They are not docking benchmarks. Build and tests should work on a machine without CUDA. Device-dependent checks belong in the explicit GPU suite.

### Suggested next instruction for a CLI coding agent

> The highest-leverage next engineering increments are:
> 1. Wire single-launch heterogeneous distinct-ligand GPU batching into `screen`
>    (`fd-cuda::heterogeneous` / `hetero_dispatch`).
> 2. Extend multi-complex `CR-08` quality and throughput validation of the
>    Rust CUDA backend.
> 3. Expand `FD-009` optimizer/search comparisons (`opt01` L-BFGS, `lga`/`csa`),
>    close `FD-003.04` upstream per-term/gradient comparisons, and extend `FD-011`
>    with four-device scaling and dynamic-schedule throughput measurements.
> Record the actual device, driver, revision, and toolchain for each GPU measurement.

Task completion requires source, tests, and evidence recorded together. A task is not complete because its future interface is declared. A later session should update this document with a commit or report link, rather than silently changing a checkbox.

## Task graph

All paths marked *planned* are proposed destinations, not existing implementations.

| ID | Task | Dependencies | Primary implementation area | Status |
| --- | --- | --- | --- | --- |
| FD-000 | Workspace, CPU reference components, truthful CLI, design docs | None | Existing six crates and docs | Complete: [validation](bootstrap-validation.md) |
| FD-001 | Prepared input fixtures, chemistry typing, and provenance contract | FD-000 | `fd-chem`, `fd-cli`; `fixtures/` | [Implemented](#fd-001-completion-note) for `fdmol-v1`. Code gate passed (`task-232`). |
| FD-002 | Pose transforms and molecular gradient projection | FD-001 | `fd-core`, `fd-chem`; reference tests | [Implemented](#fd-002-completion-note) for the CPU reference, with the alignment fixes and the fixed local chart. |
| FD-003 | CPU molecular objective and grid reference | FD-001, FD-002 | `fd-scoring`, `fd-chem`, `fd-cli` | CPU reference implemented. [FD-003.04 remains partial](#fd-003-completion-note), with stored Vina/Vinardo references, Vinardo release grid convergence, and the GPU cutoff proof. |
| FD-004 | Small CUDA energy/gradient prototype | FD-002, FD-003 | `fd-cuda`; `kernels/` | Implemented & GPU-verified (`24f3888`, `a51b8d4`) |
| FD-005 | CUDA prototype decision report | FD-004 | `benchmarks/`, `fd005_profile` | Complete (`caf4741`): PROCEED to device local opt on RTX PRO 6000 Blackwell |
| FD-006 | Device local optimizer baseline | Proceed decision from FD-005 | `fd-cuda` (`local_opt`), `device/fd-cuda-kernels` | Implemented & GPU-verified: `opt00` BFGS (`921e476`, `70f8574`); `opt01`-`opt03` kernels (`91ba1e4`) |
| FD-007 | Monte Carlo search and candidate output | FD-006 | `fd-optim` (`mc_search`, `rmsd`) | Implemented (`4f2cdda`, `988fa87`): CPU MC + generic `PoseSearchEvaluator` batched trait |
| FD-008 | Real docking CLI and baseline validation | FD-007 | `fd-cli` (`dock`, `writer`, `manifest`), `dock_real_pdb` | Experimental CPU/CUDA `dock`, Vina/Vinardo, optional CPU final direct refinement (Q-007), and [FD-008.04 86-run PyPI Vina 1.2.7 comparison](../benchmarks/fd008_upstream_comparison.md) |
| FD-009 | Controlled optimizer comparisons | FD-008 | `fd-cuda` (`fd009_optimizer_bench`), `benchmarks/` | Blackwell measurements include symmetry-corrected RMSD, three seeds and history ablation. `opt00` remains the default. [Report](../benchmarks/fd009_optimizer_report.md) |
| FD-010 | Batched screening and scheduling | FD-008 | `fd-optim` (`scheduler`, `streaming`), `fd-cli` (`screen`), `fd-cuda::cross_ligand` | CLI bucketing and stage timings measured on one device. The shared-grid CUDA solver has separate library coverage. [Single-device report](../benchmarks/fd010_screening_report.md) |
| FD-011 | Receptor heterogeneity and multi-GPU | FD-010 | `fd-cuda::multi_gpu`, `fd-cli` (`screen`) | Pool implemented with live single-GPU and simulated 2/4-device tests. `screen --devices` validates selected ordinals before dispatching static CUDA shards. Static Vina resident MC was measured on one node per model, with 32 tasks per arm and two paired repeats. The median one-device to two-device wall-time ratios were 1.74× for 2× RTX 5070 Ti and 1.72× for 2× RTX 4070 Ti SUPER. Four-device scaling, dynamic-schedule throughput and this paired workload on other GPU models remain open. [Two-device results](../benchmarks/results/multigpu_validation_2026-12-10/RESULTS.md) |
| FD-012 | External rescoring adapter (retired) | FD-008 | Removed in PR `#45` | Historical `ferrumdock rescore` subprocess command retired in PR `#45`; classical empirical docking and native `--refine-direct` retained |
| CR-00..CR-08 | Gated CUDA Rust migration workstream cross-cutting FD-004/006/007/009/010/011/013 | FD-004, FD-006 | [`cuda-rust-migration.md`](cuda-rust-migration.md) | **Wave O17 uses bundled Rust PTX as the sole CUDA backend.** Multi-complex FD-009 scale profiling and remaining CR-08 validation are open. [Q-023](open-decisions.md) |
| FD-013 | Initial supported release, environment matrix and packaging | FD-008, toolchain work begins with FD-004 | `docs/release-checklist.md`, CI | FerrumDock adopted Apache-2.0 for its own code on 2026-12-07. FD-013 release gates remain open. [D-015](open-decisions.md#d-015--q-019-resolution) · [Release checklist](release-checklist.md) |
| FD-014 | Additional empirical scorer profiles and native extension mechanism | FD-008, separately prioritized | `fd-scoring`, profile typing and CUDA variants | Vinardo on CPU/CUDA and CLI. FD-014.03/.04 add `score-pair --ad4` for CPU AD4.2 pair scoring and seven composable CPU terms in the library. AD4 supports native analytic-grid fixed-pose scoring and experimental single-seed grid docking on CPU and CUDA. Multi-seed docking, resident search and screening remain open. [AD4 CUDA scope](workstreams/22-native-ad4-cuda.md) |
| Raw-input gateway and preparation | Raw structure inspection and external preparation | FD-001 | `fd_chem::gateway`, `fd_chem::prep_adapter`, `fd-cli` | `inspect-input` covers PDB, PDBQT, SDF V2000/V3000, mmCIF and XYZ. `prepare-input` validates external preparation output. [CLI handoff](cli-handoff.md#현재-cli와-산출물) |

PR #3-#5 (raw-input gateway `fd-chem::gateway`, `inspect-input`, Vinardo profile
oracle; commit `dca3b3d` and its review fixes) and PR #6 (streaming pipeline;
`531c7e2`) are recorded in the [completion notes](#completion-notes-fd-005--fd-014).
The commit message of `dca3b3d` labels part of that work FD-015 to FD-017; those
IDs are not defined in the backlog.

FD-009 and FD-010 follow-ups can proceed independently. The FD-012 subprocess adapter remains optional for empirical docking.
FD-013 turns a validated subset into a supported distribution. FD-014 records
the empirical-SF extension goal without requiring multiple scorers for the first
prototype or release. Detailed prerequisites are in the backlog.

## Milestone acceptance criteria

The numbered historical notes retain their original revision and verification
scope. Current support and subsequent evidence appear in the task graph and
later completion notes.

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

1. **Revision and files:** Implemented in `81e8df3` on base `06acd80`. `crates/fd-chem` (`document`, `manifest`, `molecule`, `typing`, `sha256` modules and `prepared_tests`), `crates/fd-cli` (`inspect-prepared`, status/help, integration tests), `fixtures/`, and docs. `fd-core` is unchanged; no external dependency was added.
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

**Alignment follow-up (`119cc9a`, base `cceaed6`, 2026-12-02):**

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

**FD-003.04 evidence through `7eafc82`:** four prepared complexes have stored
Vina and Vinardo 1.2.7 crystal-pose inter/intra/total references, including
versioned `vinardo_reference.json` files. Release tests measured Vinardo grids
at 0.375, 0.25 and 0.1875 A and recorded upstream `no_refine=True` map offsets.
The intermolecular grid-minus-direct gap fell 3.4–4.1x when spacing halved.
[Crystal-pose comparison and convergence](compatibility-and-validation.md#92-vinardo-127-crystal-pose-comparison)

The CPU mask diagnostic and live GPU test in
`crates/fd-cuda/src/grid.rs` trace the roughly 4.4e-3 kcal/mol Vina grid
residual to FP32 origin/site rounding that changes pair inclusion at the hard
8 A cutoff. Against the FP64 CPU reference at identical FP32 inputs, GPU grids
agree within 1.907e-6 kcal/mol across the four complexes and both profiles.
[Cutoff proof](compatibility-and-validation.md#93-gpu-grid-8-a-cutoff-residual-root-cause)

FD-003.04 remains partial. Upstream per-term, pair-membership and gradient
references, detailed upstream grid agreement and the remaining direct
residuals need validation. Pair terms remain analytic, and full Vina/GNINA
spline-table parity remains unclaimed.

1. **Revision and files:** CPU reference implemented in `36931c4` on base `74fca72`. `crates/fd-scoring` (`lib.rs` scalar pair energy; new `molecular`, `grid`, `reporting` modules), `crates/fd-chem` (`build_molecular_system`, exclusion predicates, new `scoring_tests`), `crates/fd-cli` (`score-complex`, status/help, tests) and this file. No external dependency was added; `fd-scoring` does not depend on `fd-chem`.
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
6. **Follow-up:** FD-004 began with the prototype in `24f3888`. Its GPU validation and the remaining FD-003.04 comparison are tracked in the task graph.

The numbered items describe the original CPU reference delivery. Current scoring, optimization and grid support appear in the task graph.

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

Host Monte Carlo currently drives CPU or CUDA batched local solves. The
following acceptance criteria describe the device-resident extension.

Move mutation, local minimization, acceptance, random state, and candidate retention into the device execution design. Seed trajectories reproducibly within a declared implementation/version. Preserve an explicit diversity criterion. Export candidates with their identities, parameters, and raw score components.

Acceptance includes fixed-seed repeatability on the same configuration, seeded multi-run comparisons, finite valid poses, correct box/bond constraints, and no per-step CPU callbacks. Long chains and many short chains are different search budgets and must be reported as such.

### FD-008 — First real docking command

Add supported prepared input loading, validated search-box/configuration handling, a real pose-output writer, and a run manifest. Begin with a narrow documented input format. Use pinned comparators under disclosed settings. The current comparison used the PyPI AutoDock Vina 1.2.7 API. GNINA and Uni-Dock comparisons remain open.
Follow [cli-and-artifacts.md](cli-and-artifacts.md) for configuration, output
mapping, failure/partial states and complete task accounting.

Acceptance is the first end-to-end benchmark report: throughput and latency alongside pose quality, failure rates, and compatibility limitations. CPU numerical unit tests alone cannot satisfy it. Keep pose quality and timing tied to the measured inputs and search budgets.

### FD-009 — Optimizer experiments

Run the four initial experiments defined in [optimizers.md](optimizers.md), changing one factor at a time. Maintain the baseline until a candidate improves the relevant time/quality frontier. Do not introduce a composite geometric/CLS/hybrid optimizer as the default without separate ablations.

First live measurement: [FD-009 Blackwell report](../benchmarks/fd009_optimizer_report.md)
(matched-start local optimization, equal-evaluation and calibrated equal-GPU-time
docking, Vina vs Vinardo). Outcome: baseline retained; see the note below.

### FD-010 and FD-011 — Scaling

First optimize multiple ligands against one receptor, with grid reuse, memory budgeting, and atom/torsion bucketing where justified. Then measure heterogeneous receptors and multiple GPUs separately. Include preparation and output throughput to expose new host bottlenecks. Device count alone is not a scaling result.

### FD-012 — External rescoring

Design an adapter around stable batches, atom mappings, score metadata, ownership, and synchronization. A no-gradient final rescoring adapter should precede model-driven local optimization. No specific AI framework or model is a prerequisite for the first docking release.
The extension boundary is detailed in [scoring-extension-spec.md](scoring-extension-spec.md).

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

The linked reports record their measured revisions, commands and settings. The
single-GPU baseline uses Linux x86_64, Rust 1.85.1, an NVIDIA RTX PRO 6000
Blackwell Max-Q (CC 12.0, driver 580.178.04), and bundled PTX. The
[release checklist](release-checklist.md) records the validation lanes.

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
  calls the device for batched local solves. Wave H subsequently added a library-side resident MC candidate, not CLI wiring.
- **FD-008 / Q-007**: CPU/CUDA `dock` produces PDBQT/SDF/TSV/JSON and builds
  the CUDA grid on the device when requested. The optional `--refine-direct`
  modes score or minimize retained poses with the CPU analytic objective and
  preserve grid/direct results. FD-008.04 records 86 runs across four complexes,
  two profiles and three seeds, using CUDA and PyPI `vina 1.2.7`. The report
  measured the grid-reporting baseline and used Vina for a separate direct
  rescore of each FerrumDock top pose. At a symmetry-corrected top-1 RMSD
  threshold of 2 A, CUDA reached 9/24 cases at baseline effort and 16/24 at
  deep effort. Vina with eight CPU threads reached 19/24.
  [Q-007](open-decisions.md#q-007-resolution),
  [FD-008.04 report](../benchmarks/fd008_upstream_comparison.md),
  [manifest](../benchmarks/fd008_upstream_manifest.json)
- **FD-009 (`1fe2fad`)**: matched-start local optimization, matched evaluation
  and calibrated equal-GPU-time docking, and Vina/Vinardo scoring on four
  complexes. The report uses graph-automorphism-corrected receptor-frame RMSD.
  Seeds 42, 43 and 44 are in the manifest. `opt01` history `m = 3, 5, 7` ran,
  and `m = 11` was rejected at `FD_LBFGS_MAX_HISTORY=7`. A wider evaluation
  budget and matched-quality time-to-target study is still needed to reconsider
  promotion. `opt00` remains the default.
  [Report](../benchmarks/fd009_optimizer_report.md), [manifest](../benchmarks/fd009_manifest.json)
- **FD-010 (`01b30b4`, `1fe2fad`)**: single-device `screen` records bounded
  streaming, terminal task accounting, receptor-cache statistics, ligand
  size/torsion buckets and stage timings. The report tests cache reuse and
  inflight widths at fixed per-task effort. The separate `cross_ligand` solver
  groups requests against a shared grid and packs compatible requests for the
  same ligand. Different ligand topologies use separate launches. The CLI
  benchmark used per-ligand dispatch.
  [Report](../benchmarks/fd010_screening_report.md), [solver](../crates/fd-cuda/src/cross_ligand.rs)
- **FD-011 (`01b30b4`)**: `multi_gpu` owns a worker and byte-bounded grid cache
  per ordinal, with static partitioning or a work queue and per-device failure
  records. Evidence covers a single live GPU and fault injection with 2/4
  simulated devices. Later evidence at `3ff0aa7` showed that both static and
  dynamic CLI task ownership passed the physical two-device integration test
  on RTX 5070 Ti and RTX 4070 Ti SUPER.
  A paired-batch comparator and broader throughput qualification remain open.
  [Two-device results](../benchmarks/results/multigpu_validation_2026-12-10/RESULTS.md)
  [Device pool](../crates/fd-cuda/src/multi_gpu.rs), [integration tests](../crates/fd-cuda/tests/multi_gpu_and_batch.rs)
- **FD-012.01/.02 (`075dc3a`)**: `fd-rescore-batch-v1` uses a synchronous
  subprocess with an explicit coordinate copy. It validates pose IDs and atom
  mapping, preserves request order and keeps empirical scores and external
  predictions separate. The rank key honors the adapter's higher-is-better or
  lower-is-better direction while retaining the raw prediction.
  Historical external-AI `ferrumdock rescore` subprocess support was retired in
  PR `#45` (`fd_scoring::rescore` / `rescore_cmd` removed; classical empirical
  docking/scoring and native `--refine-direct rescore|minimize` retained).
- **FD-013**: the release checklist records the verified environment and
  open release gates. FerrumDock adopted Apache-2.0 for its own code on
  2026-12-07 and the workspace sets `publish = false`. [D-015](open-decisions.md#d-015--q-019-resolution) · [Release checklist](release-checklist.md)
- **FD-014 / raw inputs**: Vinardo has CPU and CUDA profiles and CLI selection.
  FD-014.03/.04 (`075dc3a`) add AD4.2 analytic CPU pair energies and Cartesian
  gradients and seven composable CPU pair terms. AD4 GPU grids and docking
  remain unimplemented. The raw gateway (`16aaad7`) adds limited SDF V3000,
  mmCIF `_atom_site` and XYZ parsers and an external subprocess preparation
  runner that validates `fdmol-v1` and PDBQT output.
  [AD4](../crates/fd-scoring/src/ad4.rs), [custom terms](../crates/fd-scoring/src/custom.rs),
  [gateway](../crates/fd-chem/src/gateway.rs), [preparation runner](../crates/fd-chem/src/prep_adapter.rs)

**Wave G1 (`285db4f`)** expanded raw-input inspection, added `prepare-input`,
`rescore`, `score-pair --ad4` and screen CUDA ordinal selection in `crates/fd-cli`,
and added the existing `dock --refine-direct` option to top-level help.
The CPU verification includes subprocess stub tests for `prepare-input` and
`rescore`, the typed AD4 CPU pair path, and raw-format inspection. Both SDF
versions use `--format sdf`. XYZ remains `inspected-only` without preparation
policy enforcement because it carries no chain, bond or model state.
At the Wave G1 revision, screen ordinal selection used `MultiGpuConfig` for
pre-run validation. One ordinal selected the single-device CUDA path, and a
valid list of two or more exited with code 1 before any task ran. The current
runtime dispatches static shards for two or more visible ordinals. Vina/Vinardo
still use the analytic pair potential. Upstream Vina spline tables are
unimplemented.
[CLI handoff](cli-handoff.md#현재-cli와-산출물), [verification](release-checklist.md#3-recorded-verification-2026-12-02),
[Current runtime](multi-device-runtime.md)

## Required completion note

For each completed task, record:

1. Commit and changed files.
2. Supported input/algorithm subset and remaining limitations.
3. Commands actually run and their outcome.
4. Reference versions, fixture provenance, and numerical tolerances.
5. For GPU work, device/driver/CUDA versions, precision, and profiling evidence.
6. The next eligible task and any design decision changed by the results.

Keep benchmark artifacts separate from generated molecular datasets. Do not commit large datasets, private receptor structures, temporary binaries, or cached model weights.
