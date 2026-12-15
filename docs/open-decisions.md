# Open decisions and implementation risks

Status: implementation decision register, updated 2026-12-07. Accepted scope is
recorded in [decisions.md](decisions.md). The register records working defaults,
decisions with implementation evidence and open validation questions.

Resolve each decision before the milestone that depends on it, using the
smallest experiment or fixture that addresses the uncertainty. Ordinary design
choices can be made and documented within the task; this register does not
require a new permission request for every field or algorithm parameter.

## 1. Input, chemistry and geometry

| ID | Choice | Working decision or starting point | Status and evidence |
| --- | --- | --- | --- |
| Q-001 | Exact prepared-molecule schema, strictness and source mapping | Adopt or revise the per-molecule draft in [prepared input](prepared-input-spec.md); prepared PDBQT plus authoritative topology sidecar; reject unknown fields outside an explicit extension map | **Resolved for `fdmol-v1`** ([record](#q-001-resolution)) |
| Q-002 | Whether and when to support bare PDBQT connectivity inference | Keep it a separately named, pinned compatibility profile; do not make it the strict profile's silent fallback | Before implementing that profile: upstream bond/type fixtures and documented limitations; not required for the first strict importer |
| Q-003 | Preparation adapter, protonation, hydrogens and charge provenance | `prepare-input` uses `fd_chem::prep_adapter` to run a caller-configured subprocess, report provenance and validate `fdmol-v1` + PDBQT output | CLI implemented. `inspect-input` covers `pdb`, `pdbqt`, `sdf` (V2000/V3000), `mmcif` and `xyz`. XYZ remains `inspected-only` without preparation policy enforcement because it carries no chain, bond or model state. Preparation tool selection and chemical preparation remain external. [Gateway](../crates/fd-chem/src/gateway.rs), [adapter](../crates/fd-chem/src/prep_adapter.rs) |
| Q-004 | First ordinary-atom compatibility profile and supported exceptions | Use the pinned Vina ordinary-atom reference with explicit unsupported pseudoatoms/chemistries; GNINA default settings must not be assumed identical | FD-001.04 and FD-003.04: label/type/parameter and complete-objective comparison reports |
| Q-005 | Pose anchor, rotation chart and quasi-Newton history | Fixed root-heavy-atom centroid, scalar-first Hamilton quaternion storage, world tangent increments and fixed local chart per solve; reset history when a chart changes | **Resolved for the CPU reference** ([record](#q-005-resolution)) |
| Q-006 | Molecular exclusions and reporting reference state | Derive pair mobility/exclusions from authoritative topology; distinguish raw TORSDOF, active torsions and effective Vina reporting torsions | **Resolved for Vina & Vinardo** ([record](#q-006-resolution)) |
| Q-007 | Grid geometry, interpolation, cutoff, box penalty and final direct refinement | `dock --refine-direct none\|rescore\|minimize` defaults to `none`. The optional CPU final stage uses the analytic direct objective after either search backend | **Resolved for the implemented profile and CLI** ([record](#q-007-resolution)). FD-003.04 upstream per-term/gradient and detailed grid validation remain open |

An authoritative graph establishes input connectivity; it does not certify
that the molecule was prepared correctly. A fixed input graph also does not
provide missing stereochemical output annotations automatically. Preserve what
is supplied and reject an output capability whose required information is absent.

### Q-001 resolution

2026-12-02, FD-001 (`81e8df3`; real-PDB fixtures in `cceaed6`).

- **Chosen option:** Strict line-based ASCII `fdmol-v1` manifest (`crates/fd-chem/src/manifest.rs`, `SCHEMA_VERSION = "fdmol-v1"`) paired with prepared PDBQT (`ATOM`/`HETATM`, `ROOT`/`BRANCH`, `TORSDOF`), requiring `schema_version fdmol-v1` as the first significant line, SHA-256 verification (`input_sha256`) when present, `typing_policy vina-xs-bb64e5e-v1`, `hydrogen_policy`, `bond_source`, optional per-atom metadata (`formal_charge`, `isotope`, `retained_parent`), and authoritative `bond` declarations keyed by non-contiguous PDBQT serials.
- **Alternative not taken:** The JSON sidecar draft in [prepared input](prepared-input-spec.md), deferred to keep `fd-chem` zero-dependency and strict line-by-line deterministic; raw-file gateway inspection stays separate in `fd-chem::gateway` / `ferrumdock inspect-input` (`dca3b3d`).
- **Evidence:** `crates/fd-chem/src/molecule.rs`, `crates/fd-chem/tests/real_pdb_fixtures.rs`, and `fixtures/`.

### Q-005 resolution

2026-12-02, FD-002 alignment follow-up (`119cc9a`).

- **Anchor:** `c0` is the unweighted centroid of root-fragment heavy atoms.
  The earlier code averaged all root atoms, so retained root hydrogens moved
  the anchor, and an empty root list silently selected every atom. Both are
  fixed; invalid roots are errors. This changes the pose parameterization of
  ligands with root hydrogens; identity-pose coordinates are unchanged.
- **Chart:** scalar-first Hamilton quaternions, world-frame left increments and
  one fixed `LocalChart` per solve with `||phi|| < pi`. Out-of-chart trials are
  rejected by the line search. History stays within one chart, so no transport
  is needed. A restart at a new base is not implemented.
- **Alternative not taken:** optimizing tangent increments with retraction
  after every step, which needs a defined history transport.
- **Representation:** `Pose::translation` is `t - c0`; torsions wrap to
  `(-pi, pi]`. Revisit before serialized poses or a device layout depend on it.
- **Evidence:** [pose specification section 3.2](search-and-pose-spec.md#32-cpu-implementation-status).
  CUDA layouts follow the same fixed-chart formulation (`crates/fd-cuda/src/local_opt.rs`, `921e476`, `91ba1e4`).

### Q-006 resolution

2026-12-02, FD-001/FD-003/FD-014 (`81e8df3`, `17c6001`, `3be3bad`).

- **Chosen option:** `PreparedMolecule::is_excluded_intra_pair` (`crates/fd-chem/src/molecule.rs`) excludes self-pairs, shortest-bond-path `1-2`/`1-3`/`1-4` pairs (`bonded_exclusions`), same-rigid-fragment pairs, and `is_fixed_distance_pair` pairs across torsion axes; `build_molecular_system_with_profile` builds explicit `intra_pairs` from those exclusions. `crates/fd-scoring/src/reporting.rs` keeps `TorsionAccounting` (`vina_effective_torsions`, `active_torsion_count`, `reported_torsdof`) distinct and computes `reported_score = (intermolecular + intramolecular - intramolecular_reference) / (1 + w_rot * vina_effective_torsions)` under `ReportingMode::{ScoreOnly, Docking}` (`VINA_ROTATIONAL_WEIGHT = 0.05846`), keeping `box_penalty` and `constraint_penalty` out of `reported_score`.
- **Alternative not taken:** Inferring exclusions from PDBQT `ROOT`/`BRANCH` alone without an authoritative covalent graph, or folding search penalties into reported affinity scores.
- **Evidence:** `crates/fd-chem/src/molecule.rs`, `crates/fd-scoring/src/reporting.rs`, `crates/fd-chem/tests/real_pdb_scoring.rs`, `crates/fd-scoring/tests/profile_oracle.rs`.

### Q-007 resolution

The grid uses a hard 8 A center cutoff and trilinear interpolation with the
derivative of that interpolation and a clamped-grid soft box penalty.
`dock --refine-direct none` keeps the grid reporting path. `rescore` evaluates
retained poses with the CPU analytic direct objective after either backend.
`minimize` also attempts bounded CPU local refinement and retains the original
candidate if the update fails objective or feasibility checks. Feasible
candidates rank first, followed by the direct objective and stable identity
ties. `scores.tsv` carries both score breakdowns, and `manifest.json` records
`direct_refine_evaluations` and `refine_direct_ms` separately from grid search.
The former FD-012 external rescoring subprocess is retired under Q-021 below, and native `--refine-direct` remains a distinct path.
[Implementation](../crates/fd-cli/src/dock.rs), [CLI tests](../crates/fd-cli/tests/dock_real_pdb.rs)

The FP32 input quantization test explains the GPU grid residual near the cutoff.
Vinardo grid-convergence measurements characterize spacing bias independently.
Pair evaluations use analytic equations. Upstream Vina spline tables are
unimplemented, and full Vina/GNINA parity remains unclaimed.
[Cutoff proof](compatibility-and-validation.md#93-gpu-grid-8-a-cutoff-residual-root-cause),
[Vinardo convergence](compatibility-and-validation.md#92-vinardo-127-crystal-pose-comparison)

## 2. Device execution and search

| ID | Choice | Working decision or starting point | Status and evidence |
| --- | --- | --- | --- |
| Q-008 | Rust CUDA bindings, build/link arrangement and public device boundary | Keep a minimal versioned C ABI for native computation; select a maintained binding or small wrapper based on required APIs, lifetime guarantees and build complexity | **Resolved for Linux x86_64** ([record](#q-008-resolution)) |
| Q-009 | CUDA toolkit/driver, host compiler and first supported GPU architecture | Start with the actual available development hardware and a narrow recorded matrix; keep CPU-only checks usable | FD-004 and FD-013.01: observed compile/run/numerical evidence; do not infer support for untested combinations |
| Q-010 | FP32/FP64 use, reduction order and device capacities | CPU FP64 reference, FP32 CUDA local solves, and FP32 grid inputs/storage with FP64 grid accumulation | Grid cutoff quantization verified at 8 A. FD-004/006 device capacity and wider hardware coverage remain bounded by the tested configurations. [Cutoff proof](compatibility-and-validation.md#93-gpu-grid-8-a-cutoff-residual-root-cause) |
| Q-011 | Thread/warp/block mapping and kernel fusion | Compare plausible layouts on representative atom/torsion/batch sizes; preserve correctness and explicit lifetimes across both split and fused variants | FD-004.05, then FD-006: complete evaluation and local-solve measurements; no persistent-kernel requirement |
| Q-012 | RNG algorithm, seed derivation and schedule reproducibility | Version logical chain/mutation keys; preserve identity through compaction; prefer explicit per-chain quotas when repeatability matters | **Resolved** ([record](#q-012-resolution)) |
| Q-013 | Initial-pose distribution, move sizes, temperature, quotas and diversity thresholds | Start with explicit versioned parameters for the documented MC state machine; never import an upstream default without checking its semantics | FD-007: distribution/unit tests, state-machine cases and seeded quality experiments; no numerical defaults are frozen here |
| Q-014 | Optimizer acceptance/promotion criteria | Keep `opt00` (BFGS/Armijo) as the default | FD-009 tested graph-automorphism RMSD, three seeds and `opt01` history 3/5/7. History 11 was rejected at `FD_LBFGS_MAX_HISTORY=7`. A broader matched-quality and budget study remains open. [Report](../benchmarks/fd009_optimizer_report.md), [manifest](../benchmarks/fd009_manifest.json) |
| Q-015 | Grid caching, OOM retry, cancellation and partial batches | Cache by scientific identity and preserve terminal records and per-task scientific effort. The CUDA pool has device-local cache budgets and explicit failure isolation | FD-010 recorded single-device cache/bucketing and stage timings. FD-011 has live two-device CLI coverage on RTX 5070 Ti and RTX 4070 Ti SUPER and simulated 2/4-device fault coverage. Static CUDA sharding, prepared prefetch and bounded output workers are integrated. Wider memory, OOM and scaling evidence remains open. [Two-device results](../benchmarks/results/multigpu_validation_2026-12-10/RESULTS.md), [Screening report](../benchmarks/fd010_screening_report.md), [pool](../crates/fd-cuda/src/multi_gpu.rs) |

The feasibility report may recommend proceeding, revising a layout/contract, or
pausing a costly implementation path. It must state which observation supports
the recommendation. A preliminary fast kernel does not settle the quality or
end-to-end search questions.

### Q-008 resolution

2026-12-02, FD-004/FD-006 (`24f3888`, `a51b8d4`, `921e476`, `91ba1e4`).

- **Chosen option:** Zero external Cargo dependencies; `crates/fd-cuda/src/driver.rs` dynamically loads `libcuda.so.1` via `dlopen`/`dlsym` on 64-bit Linux (`#![deny(unsafe_code)]` at crate root with `unsafe` scoped inside `driver.rs`). `#[repr(C)]` ABI structs mirror `kernels/fd_cuda_abi.h` and are checked by `size_of`/`align_of`/`offset_of!` tests. `crates/fd-cuda/build.rs` embeds checked-in `sm_75` PTX by default so CPU-only builds need no CUDA toolkit, with opt-in `FD_CUDA_COMPILE_NVCC=1` regeneration. `fd_cuda::status()` and `require_backend()` report build-time support without probing hardware or falling back to CPU.
- **Alternative not taken:** Build-time linking against `cudart`/`nvcc` or external Rust CUDA FFI crates, which would break zero-dependency offline CPU builds.
- **Evidence:** `crates/fd-cuda/src/lib.rs`, `crates/fd-cuda/src/driver.rs`, `crates/fd-cuda/src/grid.rs`, `crates/fd-cuda/src/local_opt.rs`, `kernels/README.md`, [FD-005 report](../benchmarks/fd005_blackwell_report.md).

### Q-012 resolution

2026-12-02, FD-007/FD-010/FD-011 (`4f2cdda`, `988fa87`, `531c7e2`).

- **Chosen option:** Deterministic `SplitMix64` seed mixing + `Pcg64` (`PCG-XSL-RR-128/64`) in `crates/fd-optim/src/mc_search.rs`. Per-step streams derive deterministically from `(master_seed, ligand_identity_hash, chain_id, phase, proposal_index, retry_index)`, independent of scheduling order, batch width, OOM retry splitting, or device partitioning (`crates/fd-optim/src/streaming.rs`), with explicit per-chain quotas (`mc_steps`, `local_evals`).
- **Alternative not taken:** Shared mutable per-thread/per-batch RNG state or wall-clock deadlines, which would tie scientific trajectories to scheduling or timing jitter.
- **Evidence:** `crates/fd-optim/src/mc_search.rs`, `crates/fd-optim/tests/streaming_pipeline.rs`, `crates/fd-cli/tests/dock_real_pdb.rs`.

## 3. Interfaces, evidence and release

| ID | Choice | Working decision or starting point | Status and evidence |
| --- | --- | --- | --- |
| Q-016 | Molecular command flags, config format and output schema | Use the responsibilities and precedence in [CLI/artifacts](cli-and-artifacts.md); version manifests; one explicit result row for every task | **Resolved for single-complex & streaming CLI** ([record](#q-016-resolution)) |
| Q-017 | Exact error codes and batch process exit policy | `screen` exits 0 on all complete, 1 on task failure with batch artifacts, and 2 on usage errors | Two or more visible ordinals use the sharded runtime. Invalid arguments, malformed manifest content and output conflicts exit 2 before discovery. CUDA discovery failures and invisible ordinals exit 1. [Q-016](#q-016-resolution), [CLI tests](../crates/fd-cli/tests/screen_cli.rs) |
| Q-018 | Initial dataset, comparator builds, seed count and tolerances | Four prepared complexes. Pin PyPI `vina 1.2.7` and record matched inputs, seeds and the different search/reporting settings | FD-008.04 recorded 86 runs, and FD-003.04 measured Vinardo release grid convergence. Wider datasets, detailed upstream per-term/gradient comparisons and generalized tolerances remain open. [Docking comparison](../benchmarks/fd008_upstream_comparison.md), [scoring comparison](compatibility-and-validation.md#92-vinardo-127-crystal-pose-comparison) |
| Q-019 | Project license and distribution contents | Apply Apache-2.0 to FerrumDock-owned code and preserve applicable upstream terms and notices | **Resolved for project licensing** ([D-015 record](#d-015--q-019-resolution)). FD-013 release gates remain open |
| Q-020 | Additional empirical scorer order and extension mechanism | Vina/Vinardo molecular scoring plus CPU AD4.2 typed pair energies/gradients and seven composable custom CPU terms | FD-014.03/.04 pair scope implemented. `score-pair --ad4 --ad4-a TYPE --ad4-b TYPE --distance ANGSTROM` uses `fd_scoring::ad4`. Experimental single-seed AD4 grid docking (`dock --scoring ad4`) runs on CPU or CUDA, without AD4 screening or multi-seed docking. [AD4](../crates/fd-scoring/src/ad4.rs), [custom terms](../crates/fd-scoring/src/custom.rs) |
| Q-021 | External AI rescoring interface (retired) | Classical native CPU/CUDA empirical docking, scoring and minimization only | Superseded in PR `#45`: external AI `ferrumdock rescore` subprocess command and `fd_scoring::rescore` were removed; native `--refine-direct rescore|minimize` remains supported |
| Q-022 | Checkpointing, flexible chemistry and other deferred features | Revisit only with a concrete workload and separate geometry/state contract | [Deferred backlog](implementation-backlog.md#5-deferred-topics-retained-without-making-them-release-gates): no first-release dependency created here |
| Q-023 | CUDA kernel source language and Rust CUDA migration | Bundle PTX generated from Rust with the isolated `cuda-oxide` toolchain. Keep the root workspace (pinned host Rust 1.100.1) independent of the device toolchain. Preserve explicit CUDA errors. | **Owner-authorized cutover in Wave O17.** Multi-complex quality and throughput validation remain open. PTX distribution requires the applicable upstream notices. See the [D-015 decision](#d-015--q-019-resolution). [Migration RFC](cuda-rust-migration.md) |

### D-015 / Q-019 resolution

On 2026-12-07, Main adopted Apache-2.0 for FerrumDock-owned code under
authority delegated by the owner, following council review and the
conditional-go provenance audit of `b2c0965`. The license covers FerrumDock-owned
code in source and binary form. The workspace retains `publish = false`.
[License](../LICENSE) · [Workspace manifest](../Cargo.toml)

Third-party code, including code embedded in the bundled PTX, and third-party
data retain their applicable terms. Before public distribution, complete the
FD-013 clean-machine and reproducibility gates, confirm the banner's authorship
and redistribution rights, and finalize notices against the actual release
contents. FerrumDock executables embed 18 unmodified Richardson Top8000
rotamer tables. The tables retain CC BY 4.0 and are excluded from the
Apache-2.0 grant. Release archives carry the canonical attribution, upstream
license, upstream README and input checksums. [THIRD_PARTY_NOTICES](../THIRD_PARTY_NOTICES)
[Release checklist](release-checklist.md#5-license-provenance-and-dependency-notices) · [Asset provenance](assets/PROVENANCE.md)

### Q-016 resolution

2026-12-02, FD-008/FD-010/FD-014 (`cefc5c3`, `d79c623`, `038d093`).

- **Chosen option:** Explicit subcommands in `crates/fd-cli` (`status`, `atom-types`, `inspect-pdbqt`, `inspect-prepared`, `inspect-input`, `prepare-input`, `rescore`, `score-complex`, `plan`, `score-pair`, `demo`, `dock`, `screen`). `dock` uses explicit CLI flags (`--receptor`, `--ligand`, `--box-json` or `--center`+`--size`, `--out-dir`, `--backend cpu|cuda`, `--optimizer opt00|opt01|opt02|opt03`, `--scoring vina|vinardo`, `--refine-direct none|rescore|minimize`, `--overwrite`) and atomically writes `poses.pdbqt`, `poses.sdf`, `scores.tsv`, and `manifest.json` (`fd-dock-run-v1`). `screen` consumes a JSON task manifest (`fd-screen-manifest-v1`) and emits per-task run directories plus `batch_summary.tsv` and `batch_manifest.json` (`fd-screen-batch-v1`), exiting `0` only if every task completes, `1` if any task fails, and `2` on pre-run usage errors. `plan` remains a design-only dry run accepting `opt00`..`opt03` plus legacy aliases (`bfgs`, `lbfgs`, `adadelta`).
- **Alternative not taken:** Implicit configuration-file discovery or single-file `--out` overwrites without `--overwrite`.
- **Evidence:** `crates/fd-cli/src/main.rs`, `crates/fd-cli/src/dock.rs`, `crates/fd-cli/src/screen.rs`, `crates/fd-cli/src/manifest.rs`, `crates/fd-cli/tests/cli.rs`, `crates/fd-cli/tests/dock_real_pdb.rs`, `crates/fd-cli/tests/screen_cli.rs`.

Wave G1 (`285db4f`) added the raw-format inspection, subprocess and AD4
entry points and exposed the existing direct refinement in top-level help.
Wave G3–G5 added adapter containment, private file-backed stdio,
inode-checked preparation publication/rollback and rescoring input artifact
verification. `rescore` uses `manifest.json` as the trust anchor for SHA-256
and byte checks on `scores.tsv` and `poses.pdbqt`.
[CLI and artifact integrity](cli-and-artifacts.md#5-failure-cancellation-and-output-integrity)

Baseline `e684a00` integrates PRs #7/#9/#11. Use `--devices` to select CUDA
ordinals. One ordinal selects a single device. Multiple
visible ordinals use static shards and thread-owned sessions with
manifest-order aggregation. Host budget is nominal and divided by the
number of selected devices. `--prep-prefetch` and `--output-worker` opt in
to CPU overlap, and `--device-budget-mib` sets nominal device credits per
worker. The two-device CLI test passed for static and dynamic task ownership
on both tested GPU models. The static Vina resident-MC benchmark used one
node per model and 32 tasks per arm in each of two paired repeats. The median
one-device to two-device wall-time ratios were 1.74× for 2× RTX 5070 Ti and
1.72× for 2× RTX 4070 Ti SUPER. Four-device scaling, dynamic-schedule throughput
and this paired workload on other GPU models remain open.
[Two-device results](../benchmarks/results/multigpu_validation_2026-12-10/RESULTS.md)
[Prefetch](prepared-prefetch.md), [Multi-device runtime](multi-device-runtime.md),
[Output worker](output-worker.md)

### Follow-up evidence

**Open CR-06 gap.** On RTX 4070 Ti SUPER, the 1HSG/opt00 batch-16 comparison
had a 0.23356 absolute gap in mean energy against the <0.2 requirement. The
warp mean energy was lower (better) than the thread mean. The focused recheck
reproduced the exact means deterministically on the same physical device.
[Test results](../benchmarks/results/multigpu_validation_2026-12-10/RESULTS.md#test-gates), [same-device recheck](../benchmarks/results/multigpu_validation_2026-12-10/rtx4070-recheck-tests.log)

| Area | Active boundary |
| --- | --- |
| Prepared graph and score compatibility (Q-001, Q-007, Q-018) | Wave F inspection includes SDF V3000, mmCIF and XYZ. `fd_chem::prep_adapter` enforces Rust import, role and heavy-element sequence. The standalone `tools/prepare_input.py` bridge still needs live pinned RDKit/Meeko verification and richer source-mapping evidence. FD-003.04 upstream per-term/gradient tests and spline agreement remain open. [Raw bridge](raw-preparation-bridge.md), [Validation](compatibility-and-validation.md) |
| Benchmark scope (Q-018) | `benchmarks/compare_engines.py` implements prepared single-complex latency comparisons. FD-008.04 and FD-010 are existing measured evidence. Pinned GNINA/Uni-Dock runs and screening or paired-batch throughput comparisons remain open. [Runner](external-benchmark-runner.md), [FD-010](../benchmarks/fd010_screening_report.md) |
| Optimizer and batching | FD-009 retains `opt00`. `fd-core::geometry_metric` is a CPU scaling reference, and `fd-cuda::heterogeneous` supplies checked host packing. Integrated geometry scaling, a heterogeneous CUDA kernel and device-resident MC require separate evidence. [Geometry experiment](geometry-aware-optimizer.md), [Device search](device-resident-search-next.md) |

## 4. Risks that must have an evidence owner

| Risk | Practical consequence | Work that exposes or controls it |
| --- | --- | --- |
| Wrong topology, hydrogen state or contextual type | Fast, numerically consistent evaluation of the wrong chemistry | FD-001 independent typing fixtures and source/atom-map provenance |
| Gradient differs from the evaluated objective | False optimizer convergence or systematic pose errors | FD-002/003 finite-difference sweeps, grid derivatives and explicit nonsmooth cases |
| CPU/device mismatch is hidden by averaging | A small ligand/type class fails despite acceptable global error | FD-004 per-term/per-case maxima, nonfinite/error counts and representative classes |
| CUDA microbenchmark is mistaken for docking acceleration | Claimed speedup disappears with local optimization, grids or transfers | FD-005 evaluation boundaries, FD-008 whole-docking evidence and FD-010 pipeline timing |
| Faster search uses different scientific effort | Improved throughput is purchased by silently reduced search quality | FD-007 budget accounting and FD-008/009 equal-time/matched-quality comparisons |
| Wrong cache or lost atom/task identity | Results attach to a different receptor, ligand or preparation state | FD-003 cache keys, FD-008 output round-trip and FD-010 mixed-batch fixtures |
| Async lifetime or size errors | Invalid memory access, stale results or a run reported complete too early | FD-004 ABI/stream/capacity checks and FD-010 cancellation/retry cases |
| Scheduling changes the intended RNG streams | Unexplained run differences or duplicate trajectories | FD-007 logical RNG identity and explicit reproducibility scope |
| Unsupported chemistry appears accepted | Plausible-looking poses outside the validated model | FD-001 support errors, FD-008 capability matrix and FD-013 release notes |
| Extension work obscures the core feasibility question | Time is spent on APIs/models before useful docking exists | FD-005 decision gate; FD-012/014 remain separately prioritized |

## 5. Closing or revising an entry

Record the chosen option, reason, alternatives considered, implementing commit,
supporting fixture/report, and affected schema/profile/CLI versions. Mark the
entry resolved or superseded with a link; do not erase the earlier assumption.
Update the owning detailed contract and backlog evidence together. Promote a
working default into [decisions.md](decisions.md) only when its scope is clear.
