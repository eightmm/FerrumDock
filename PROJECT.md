# FerrumDock project charter and execution roadmap

FerrumDock is experimental for prepared-input CPU and NVIDIA CUDA docking and
screening. CUDA uses bundled PTX from Rust-authored kernels. For measured
results, use the revision named in each report, not the checkout date.
[Integration snapshots through #298](docs/handoffs/integration-history.md) ·
[CUDA migration](docs/cuda-rust-migration.md) ·
[Runtime details](docs/implementation-backlog.md#parallel-execution-update-2026-12-04)

Read the repository rules and check the current revision before starting work. [AGENTS.md](AGENTS.md), [Implementation plan](docs/implementation-plan.md),
[Detailed backlog](docs/implementation-backlog.md), [Decision register](docs/open-decisions.md)

## Resident screening integration — 2026-12-22

The working tree includes optional ordered CUDA pair staging and pinned
verification overlap for resumable packed-library screens. The integrated
binary matched the 256-task full-nine baseline and recovered after process
termination on one GPU. The Speed50 binary completed 100,000 fresh tasks
at 35.98/s. On 2026-12-23 the working tree added ordered per-atom accumulation
for the separate explicit block local optimizer. The isolated Speed51 candidate
eliminated observed 1HSG repeat differences; automatic host mapping does not
select block and resident MC rejects it. Speed52 (2026-12-23) schedules
independent torsions together for staged ordered resident MC and preserves
the prior bounded evaluator's quaternion x rounding. The integrated binary
matched Speed51 on the 256-task full-nine check and passed process-kill
recovery. Speed52 completed a separate fresh 100,000-task run at 37.11/s
with no failures and matching stored results. This is not a paired speedup
against Speed50. See [scope and evidence](docs/resident-throughput.md).

## Vina reference and FerrumDock development — 2026-12-19

Target a faithful native AutoDock Vina 1.2.7 scoring and independent-search
baseline alongside an independently versioned FerrumScore and FerrumDock
search path. Keep scorer, search, optimization and finalization separable.
The current analytic Vina-form scorer and independent MC are **not** that
reference. Preserve them for regression until the [parity gates](docs/implementation-backlog.md#vina-reference-and-ferrumscore)
pass. The [frozen-pool pilot](benchmarks/results/hard_pool_cpu_2026-12-19/RESULTS.md)
shows why score substitution alone is not a search compatibility test.
The [resident research probe](benchmarks/results/vina127_reference/RESIDENT.md)
completed a full 3PTB eight-chain search in one FP64 CUDA launch. Map
construction, initialization, cross-chain merge and direct refinement remain
on CPU. [Warp-cooperative search and bounded multi-ligand probes](benchmarks/results/vina127_reference/WARP.md)
now replace the serial GPU pilot in the research example. [Stock 1.2.7
comparisons](benchmarks/results/vina127_reference/DIRECT.md) show 79 vs 74
Top-1 symmetry hits for upstream vs the older strict Rust CPU arm on 139
prepared PB2 targets. The historical [CPU search audit](benchmarks/results/vina127_reference/CPP_SEARCH.md)
with Vina finalization reached 81/139 and differed on 50 serialized outputs.
On 2027-01-02 the separate strict CPU FP64 reference completed the
[fixed 139-target outer search replay](docs/review-7ff794cc.md#follow-up-verification-2026-12-27):
1,112 chains, 25,415,880 proposals and 51,233,962 observed events matched
pinned Vina 1.2.7 under the existing pose tolerance, with 1,237,801,853
evaluations per engine and matching serialized outputs. This verifies the
observed search endpoints and work on that exposed serial CPU cohort,
not internal line-search/gradient states, blind accuracy, or default CUDA.
[Wide GPU search](benchmarks/results/vina127_reference/WIDE.md) now supports
1,024 chains per search. On four fixtures, shortening chains at fixed proposal
count reduced wall time but increased evaluation counts and lost a flexible
ligand hit. Do not promote short schedules or best-only archives from these
results. Prioritize matched-quality GPU latency and batch throughput, keeping
the original CPU policy and separate native FP32 path as controls.

## Library scope reduction — 2026-12-18

Retired unconnected prototype APIs and the test-only adaptive MC arm. The
active `screen` pipeline owns admission, in-memory grid reuse, task journals
and telemetry. It does not restore in-progress chains or read JSONL tasks.
See the [breaking library changes](docs/implementation-backlog.md#prototype-retirement-2026-12-18).

## CPU cooperative search evidence — 2026-12-15

The experimental [v1 preset](docs/search-and-pose-spec.md#steric-cooperative-v1)
connects the library controller to single-seed CPU docking of one prepared
Vina pair. In the [paired development run](benchmarks/results/steric_cooperative_cpu_2026-12-15/RESULTS.md),
cooperative search achieved 284 Top-1 hits against 268 for independent MC
over 820 matched attempts. The paired interval includes zero, and median
process time increased. Keep independent MC as the default. The report
identifies its development build. Held-out qualification remains open.

## Mission

FerrumDock is a Rust-hosted, CUDA-native empirical molecular docking engine for
structure-based drug discovery. Deliver reproducible, high-throughput protein–
small-molecule docking for both one receptor/many ligands and many independent
receptor–ligand pairs. Validate externally prepared inputs and make additional
empirical scoring functions and optimizers easy to
integrate without rewriting the search engine.

Correctness and speed are joint requirements. Measure GPU execution and
docking quality against pinned GNINA, Vina, Uni-Dock and relevant Vina-GPU
or AutoDock-GPU modes using their applicable workloads.

## Product requirements: minimal installation and portable execution

Owner direction (2026-12-04; proposed requirements, not a support claim).
The default product should be one downloadable native executable per supported
OS/CPU target, usable without a local source or CUDA kernel build. Prioritize
Linux x86_64 and the same binary for CPU and supported NVIDIA GPUs. No mandatory
CUDA Toolkit, nvcc, Python/Conda, RDKit/Meeko, external docking executable, or
container for qualified native operations. A supported GPU mode still requires
the compatible installed NVIDIA driver; CPU mode must work without any GPU or
driver. No silent fallback from explicitly requested CUDA to CPU.

Minimize external dependencies and maintain one Rust workspace. Keep core
prepared-graph validation, scoring, search, runtime and device kernels
native; reuse audited general-purpose dependencies only for justified needs
(e.g. Arrow/Parquet and compression). Distinguish build-only dependencies
from user-installed runtime dependencies. Pin and audit versions, licenses,
data and toolchain compatibility; embed validated kernels and distributable
parameter data. Preserve locked offline builds after provisioning. The
separate CUDA Rust compiler/toolchain is maintainer-only for PTX regeneration.

Reduce GPU-model dependence by retaining a generic forward-compatible PTX
baseline (currently sm_75, PTX ISA 7.0) and selecting compatible kernel
mapping, solver and batch/workspace layout internally using actual device
capabilities and resources, not GPU marketing names or manual compile flags.
Specialized kernels may be bundled only when measured and qualified against
the same scientific contract; generic fallback within CUDA must be explicit
in provenance. Do not change search budget, numerical semantics or retained
results merely to fit a device. CPU uses the same scientific core; preserve
independent FP64 references and portable CPU baseline. Future auto backend
selection is evidence-gated and resolved before work; existing explicit
backend behavior remains unchanged.

Release gates: clean-machine CPU execution with no driver or compilers;
GPU execution from the same packaged binary with driver only; reproducible
build identity and checksums, measured OS/CPU/driver/compute-capability
support matrix, clear installation guidance and qualified `doctor` diagnostics,
license and dependency notices. Current historical hardware evidence does
not qualify every GPU generation. Current release scope is Linux x86_64 CPU and NVIDIA CUDA only. AMD/HIP,
Apple Metal, Intel/OpenCL/Vulkan and other GPU backends, as well as other
OS release targets, are explicitly out of scope; do not create parallel
implementation workstreams for them. Older-than-target NVIDIA devices
require separate justification and live tests.
No universal GPU/driver compatibility or fully static binary claim.

Implementation contract: [WS30 — portable single-binary deployment](docs/workstreams/30-portable-deployment.md).
Coordinate existing FD-013 / #31 release, #50 policy, #51 conformance, #52
operational qualification and #54–59 canonical Parquet
work through the existing runtime and release infrastructure. The Linux x86_64
package and user-level installer are implemented. The packaging workflow
checks reproducibility and limits internal artifact upload to private
repository runs.
[Release workflow](.github/workflows/release.yml) · [Installer](tools/release/install.sh)

D-015 resolved project licensing on 2026-12-07 in PR #108. FerrumDock-owned
code uses Apache-2.0, third-party terms apply to their respective material,
and the workspace sets `publish = false`. Public distribution still requires
FD-013 clean-machine and reproducibility evidence, final bundled PTX and
cuda-oxide notices, confirmation of banner redistribution rights, and verification
that archives carry the applicable CC BY 4.0 Richardson Top8000 attribution,
license, upstream README and input checksums.
[License](LICENSE) · [D-015 decision](docs/open-decisions.md#d-015--q-019-resolution) ·
[Third-party notices](THIRD_PARTY_NOTICES) ·
[Release checklist](docs/release-checklist.md#5-license-provenance-and-dependency-notices)

## Product scope

| Experimental baseline | Follow-up gates | Deferred |
| --- | --- | --- |
| Rigid protein receptor, ordinary flexible small molecule, explicit box and declared prepared graph | Validate external prepared artifacts, source mapping and chemistry profiles with pinned tools | Flexible receptor, covalent docking, generalized protein or pocket prediction |
| CPU/CUDA Vina/Vinardo-form scoring, host MC and independent local optimizers, AD4 direct and grid references, CUDA AD4 grid opt00 | Upstream per-term and derivative comparisons, AD4 docking and screening, measured optimizer and geometry-scaling experiments | Neural gradients and learned search |
| Prepared single-complex docking, one/many-receptor screening, optional prefetch and output workers, measured-byte admission, mixed-ligand CUDA MC and static CUDA sharding | Broader multi-GPU, heterogeneous resident MC and pipeline qualification, supported packaging | UI, web service and cluster orchestration |
| External preparation, prepared pose scoring and native empirical final refinement | Prepared-input and external comparator qualification | Raw chemistry generation, trained ML weights and model integration |

Formats describe the records the parser accepts. Chemistry profiles determine
which molecules can be prepared, scored and docked. Metals, cofactors, waters,
macrocycles, peptides, modified residues, salts and ambiguous state or stereo
require explicit preparation policies and evidence.

## Target architecture

```mermaid
flowchart TD
    A[External chemistry tools] --> P
    P[Validated prepared inputs] --> C[fd-chem canonical prepared graph]
    C --> D[Scorer-specific validated typed arrays]
    D --> E[Bounded ready queues and compatible microbatches]
    R[Immutable receptor grid cache] --> F[Device-local GPU workers]
    E --> F
    F --> G[GPU-resident MC and local optimizer target]
    G --> H[Candidate ranking and CPU output workers]
    H --> I[Pose files and task/attempt manifest]
    I --> J[Reproducible benchmark evidence]
```

Random-start MC defaults to host control for initialization, mutation and
acceptance. CUDA supports grid construction and batched local solves per ligand.
CUDA Monte Carlo with Halton starts automatically selects the resident
controller. Resident search keeps its state and supported search steps on the
device.
`screen` supports optional prepared-input prefetch and bounded CPU output
writers. With a multi-ordinal list, it uses deterministic static shards and
each nonempty shard owns its CUDA session, grid cache and workspaces on its
worker thread. Preserve the independent scoring, search, optimization and
execution contracts as the device path evolves.
Rust-authored bundled PTX is the sole current CUDA kernel backend and provenance
(`rust-bundled`); the seven-file CUDA C++ implementation and its PTX were removed
by the authorized O17 cutover. Historical CR-08 parity/performance evidence remains
in its report and does not establish wider validation. O17 does not claim
Compute Sanitizer or broader CUDA validation. The CLI also supports explicit
`--resident-mc` selection. [CUDA Rust migration](docs/cuda-rust-migration.md)
[Architecture](docs/architecture.md), [CUDA contract](docs/cuda-backend-spec.md),
[Scoring extensions](docs/scoring-extension-spec.md)

## Workspace and implementation evidence

The six workspace crates include a CLI with locked Arrow, Parquet and compression dependencies for result datasets. Fetch the locked dependencies before building offline. `rust-toolchain.toml`
pins the host to Rust **1.100.1**, the only host compiler. All six crates
inherit the workspace `rust-version = "1.100.1"` and use edition 2021. The CUDA device
generator keeps its separate Rust 1.99.1 pin. All five CPU crates use `#![forbid(unsafe_code)]`.
`fd-cuda` uses `#![deny(unsafe_code)]` with its sole allowance on
`crates/fd-cuda/src/driver.rs`. CPU builds need no CUDA toolkit. CUDA
execution loads the driver and JITs bundled PTX.
[Workspace](Cargo.toml), [Lockfile](Cargo.lock), [Toolchain](rust-toolchain.toml),
[CUDA crate](crates/fd-cuda/src/lib.rs), [Driver](crates/fd-cuda/src/driver.rs)

The table records the earlier December integration evidence and historical performance figures.
The verified state above records later adoption.

| Component | Integration evidence |
| --- | --- |
| `fd-core` | Pose, torsion kinematics and fixed chart; `apply_pose`/`project_gradient` use a stack-only fragment-tree pass (`apply_pose_reference`/`project_gradient_reference` remain the oracle and the fallback for non-finite intermediates or more than 64 torsions). PR #13 adds `geometry_metric` and a scaled-objective CPU reference. Molecular and CUDA optimizer integration remain open. [Geometry experiment](docs/geometry-aware-optimizer.md) |
| `fd-chem` | Strict `fdmol-v1` + PDBQT import, contextual typing, provenance and prepared ensemble checks. [Input contract](docs/prepared-input-spec.md) |
| `fd-scoring` | Analytic Vina/Vinardo energy and derivatives, `grid_binning` `ReceptorCellList` accelerated, parallel/ligand-type-masked FP64 receptor grids (`grid`, `build_for_ligand_types`, `ad4_grid`), CPU AD4.2 pair scoring, CPU FP64 AD4.2 trilinear grid (`ad4_grid`, FD-014.03) and strict AutoGrid `.map` parser/evaluator (`ad4_map`, Wave M), composable CPU terms plus element radial (`ElementRadialProfile`) and feature (`ElementFeatureProfile`) profiles (`custom`), and fixed-parameter empirical scoring extensions. FD-003.04 records four crystal poses, Vinardo grid convergence and GPU 8 Å cutoff evidence. Opt-in distance `restraints` (`evaluate_*_restrained`, prepared-evaluator `with_restraints`) and `PreparedGridEvaluator`/`PreparedDirectEvaluator` with `GridEvalScratch`. Per-term and gradient parity, AD4 docking and upstream Vina splines remain open. [Validation](docs/compatibility-and-validation.md#92-vinardo-127-crystal-pose-comparison), [Cutoff evidence](docs/compatibility-and-validation.md#93-gpu-grid-8-a-cutoff-residual-root-cause) |
| `fd-optim` | CPU optimizer reference, host-controlled MC (`run_mc_search` and exact-parity batched `run_mc_search_batch`), experimental library `csa` and Wave N `lga` (`LgaConfig`, `run_lga_search`, `StrategyConfig::Lga`), candidate diversity, scheduling and streaming. FD-009 covers four complexes, seeds 42–44 and L-BFGS histories 3/5/7. BFGS+Armijo (`opt00`) remains the default. Opt-in library additions not wired into the CLI: `stratified_init` (Halton start poses), `geom_precond` (`minimize_preconditioned_bfgs`/`_lbfgs`, zero-allocation scaled objective) and an early-exit symmetry RMSD in `cluster_top_k` (`automorphism_rmsd_below`, identical greedy result). [Optimizer comparison](benchmarks/fd009_optimizer_report.md) |
| `fd-cuda` and `kernels/` | Rust PTX CUDA driver, device grid build, `opt00`–`opt03` local solvers, shared-grid `cross_ligand` solver with identical-ligand packing, and `multi_gpu` library coverage with one live GPU and simulated 2/4-device tests. PR #12 `heterogeneous` adds checked host ranges for different ligands. Waves H–N+ add `coop_dispatch`, `resident_mc`, `mc` (`GpuMcWorkspace::init_chains_with_specs` + `ChainInitSpec` and `estimate_workspace_device_bytes`), `GridKey` kernel/PTX SHA-256 provenance (`grid_ptx_sha256`), `resource_mgr`, `async_exec`, and the historical 48-run CR-08 comparison ([report](benchmarks/cr08_rust_vs_cpp_report.md)); Wave O21 adds compatible same-grid launches spanning distinct ligand layouts. [Kernel notes](kernels/README.md), [Device search increment](docs/device-resident-search-next.md) |
| `fd-cli` | Includes multi-threaded CPU/CUDA `dock` (default `dof-scaled-v1` `--mc-steps auto` / `--local-evals auto`, `--cpu-threads`, `--seeds`/`--num-seeds` with `fd-dock-multiseed-v1` and homogeneous GPU packing) and `screen` (compatible homogeneous and mixed-ligand GPU packing), `dock`/`screen --refine-direct` / `--refine-top-k`, prepared CPU evaluators in `dock`/`screen` (byte-identical outputs; whole-process CPU `dock` 3.5–15.7× faster on the four pinned complexes, [addendum](benchmarks/unidock_comparison_report.md)), manifest `pose_geometry`, multi-seed `ensemble_poses`, CUDA with sole Rust PTX and `rust-bundled` provenance, internal solver/kernel selection, equal and adaptive ensemble search with bounded CPU and multi-device CUDA workers, and automatic resident MC for CUDA Halton docking, explicit manifest provenance (`cuda_kernels`, `search_execution`, `rng_policy`), `prepared-library` and `score-pair --ad4`. PRs #7/#9/#11 introduced `--prep-prefetch`, scheduler memory budgets, `--devices` and `--output-worker`. FD-008.04 records 86 CUDA and PyPI `vina 1.2.7` runs. FD-010 measurements cover the single-device per-ligand path. [CLI inventory](docs/cli-and-artifacts.md#1-current-command-surface), [Docking comparison](benchmarks/fd008_upstream_comparison.md), [Screening report](benchmarks/fd010_screening_report.md) |
| Offline Python tools | [Comparator](benchmarks/compare_engines.py), ensemble and release utilities. No Python runtime dependency for docking. |

Wave H–N also integrate tested library and tool components at this revision;
their presence does not add CLI subcommands or imply end-to-end validation:

- `fd-cuda`: [Rust PTX and manifest](kernels/rust-ptx/manifest.json),
  `coop_dispatch`, `resident_mc`, `resource_mgr` and `async_exec`. CR-07 supplies bounded device MC chunks
  (exposed in CLI via opt-in `dock --resident-mc` and `screen --resident-mc` in
  Waves M–N); default CLI search remains host-controlled with Rust PTX.
- `fd-scoring`: `oracle`, `grid_binning` (used by `grid` and `ad4_grid`),
  `custom` and `ad4_map`; `fd-chem`: `stereo`.
- `fd-optim`: symmetry-aware `rmsd`, journal digests in `cache`, `csa`, `lga`,
  `search_strategy`, `geom_precond`, `streaming` and `slurm_shard`;
  `fd-cli` library: `research_api`.
- [Pareto protocol](benchmarks/pareto_protocol.py) is a standalone benchmark
  tool. These modules have unit or integration coverage, not evidence of a
  supported CLI workflow or a benchmarked speedup.

A separate controlled CPU search pilot (2026-12-03, runtime source `105f29b`)
adds shared explicit initial poses and an instrumented example comparing MC,
LGA and CSA on four prepared fixtures. All 432 fixed-evaluation/fixed-search-time
runs were completed and audited. LGA led Top-1 recovery in this small pilot;
CSA showed different per-complex and Top-9 behavior. Native interrupted-local
evaluation accounting remains approximate, and no search/local-optimizer
default or GPU capability is promoted. The production integration and broader
validation gates remain open.
[CPU comparison report](benchmarks/search_policy_cpu_report.md),
[frozen protocol](benchmarks/search_policy_protocol.md).

`screen` resolves argument, manifest-content and output-conflict checks
(exit 2) before probing a multi-device list. Missing/unreadable manifest
files and CUDA discovery or invisible ordinals are execution errors (exit 1).
One ordinal selects single-device execution. Two or more visible ordinals
select static sharding by default, with batch rows in manifest order. On
2026-12-10, source `3ff0aa7` passed the live task-identity test for static and
dynamic screen routing on two RTX 5070 Ti GPUs and on two RTX 4070 Ti SUPER GPUs.
For static resident Vina MC on the 32-task prepared workload, the two-device
arm was 1.74× as fast as the one-device arm on RTX 5070 Ti and 1.72× as fast on
RTX 4070 Ti SUPER, by median paired wall-time ratio. Each hardware pair ran on
one node with two paired repeats and matching realized work and artifact
hashes within each pair. Four-device scaling, dynamic-schedule throughput and
this workload on other GPU types remain unverified. The RTX 4070 Ti SUPER
single-device CR-06 cooperative optimizer check failed.
[Multi-device runtime](docs/multi-device-runtime.md), [CLI tests](crates/fd-cli/tests/screen_cli.rs),
[Two-device validation](benchmarks/results/multigpu_validation_2026-12-10/RESULTS.md)

## Prepared-only boundary — 2026-12-18

Raw preparation and conformer generation are external responsibilities. This
supersedes the WS29 implementation roadmap and adapter contracts. The CLI
neither invokes a preparer nor determines missing chemistry. Keep validation,
source mapping, AD4 charge-domain checks and joint refinement of declared
prepared ensembles. Reuse receptor files and compatible grids. The ligand
library packs prepared inputs; it does not replace screen task manifests.
Historical chemistry reports describe older binaries only.

[CLI and artifact checks](docs/cli-and-artifacts.md#5-failure-cancellation-and-output-integrity),
[CLI tests](crates/fd-cli/tests/cli.rs)

## CI and verification matrix

| Lane | Checks and boundary |
| --- | --- |
| [Rust CI](.github/workflows/ci.yml) | One Ubuntu CPU job with a 30-minute limit. Pinned host Rust 1.100.1, the only host compiler, fetches locked dependencies and runs formatting, strict Clippy, locked offline workspace tests, the FD-009 and search-policy example tests, the release installer and notices checks (`py_compile` of `tools/release/notices.py` and `tools/release/package.py`, `bash -n` of `install.sh` and `package.sh`, and `unittest` discovery in `tools/release`), the internal release archive, its driver-free smoke, the PyArrow cross-read and CLI smoke checks. The package comparison stays manual or tag-only. The toolchain is installed into a job-unique `RUSTUP_HOME` under `RUNNER_TEMP` so image-preinstalled toolchains are never modified |
| [Offline tools policy](.github/workflows/preparation-policy.yml) | Python syntax and unittest checks; no live chemistry qualification |
| [Benchmark policy](.github/workflows/benchmark-policy.yml) | Path-filtered Python syntax and metric unit checks. Live pinned GNINA/Uni-Dock execution has a separate gate |
| [Explicit live GPU lane](docs/release-checklist.md#4-cpu-vs-gpu-validation) | Recorded one RTX PRO 6000 Blackwell Max-Q (CC 12.0), driver 580.178.04, CUDA Driver API 13000 (13.0). Runs ignored device tests on assigned hardware outside CPU CI. Current counts and revision-specific results are in the [release checklist](docs/release-checklist.md#3-recorded-verification-2026-12-02) |

CI trigger scope on 2026-12-14 covers the three workflows above. Each keeps its original
`pull_request` events and applicable path filters, so pull requests still test the PR
merge result. Pushes to `main` and all tag pushes still start these workflows. Pushes to
other branches do not start them, including when a pull request is open for that branch.
The release workflow is unchanged. The `reference` job keeps its 30 minute timeout and
each Python policy job keeps its 5 minute timeout. The pre-change GitHub `reference` job
duration is 1113 s in push run 49210305363 on head `b3961be5` and 1106 s in
`pull_request` run 49210310786 on the PR merge result for that head. These hosted
durations are pre-change observations and make no claim about hosted timing after the
change.

The workspace `Cargo.toml` adds test-profile overrides only. Since #298 they are
`debug = 0`, `opt-level` 2 for `fd-core` and `fd-scoring`, and 1 for `fd-optim`
and `fd-cuda`, the small `fd-cuda` host build script included. Debug
assertions, overflow checks, the release and `dev` profiles, CUDA kernels,
scientific defaults and budgets keep their existing behavior. One local cold comparison on
2026-12-14 at `b3961be5` with Rust 1.85.1, 3 build jobs, 3 test threads and a
fresh target directory per run timed `cargo test --workspace --locked --offline`
at 547.811 s with default settings and 223.425 s with the overrides then in place. Both runs
reported 1400 passed and 104 ignored with matching test identities. This single
local CPU test-suite measurement makes no docking, GPU or hosted CI performance
claim.

**Test timing after Wave 4, 2026-12-14.** #288 shrank repeated test setup and
uses a focused build identity probe. Later PRs shared fixtures and host code, and
#298 added the `fd-cuda` test override. The observed GitHub `reference` job on
main took the durations below. Host Rust was 1.85.1 for #287 and #288 and 1.100.1
for the rest. Runner variability and several overlapping changes allow no causal
speedup claim.

| Main merge | Run | Job | CPU step |
| --- | --- | --- | --- |
| #287 | 49308469317 | 687 s | 427 s |
| #288 | 49313604139 | 498 s | 283 s |
| #294 | 49378762249 | 406 s | 215 s |
| #297 | 49394096604 | 480 s | 246 s |
| #298 | 49402344227 | 374 s | 193 s |

For #298 a local CPU-only `fd-cuda --lib` trial gave 89 passed and 21 ignored
with an identical inventory in both settings. Warm runs took 9.68 and 9.69 s with
the previous profile and 3.39 and 3.37 s with the `fd-cuda` override given on the
command line. From an empty target, the cold `cargo test` wall time, compilation and
execution included, was 21.90 s with the previous profile, 16.81 s with the override and
16.49 s for the candidate itself. Compilation alone took 12.22, 13.43 and 13.11 s in the same
order, so compile time rose slightly with the override and the candidate.

A local equal CPU comparison on one host used Rust 1.100.1, locked offline, 3
build jobs and 3 test threads. Each timed run covered `cargo test --workspace`
and the 395 Python `benchmarks/tests` cases with the usual 4 environment skips.
Other local builds were paused, and each tree had its own empty target and two
warm totals. All baseline test names and outcomes were retained. #297 and #298
each have three more passing Rust cases than #293, and leftover temporary directories went from 12 to
zero.

| Main merge | Cold total | Warm totals | Warm mean |
| --- | --- | --- | --- |
| #293 | 178.66 s | 124.99 s, 125.34 s | 125.165 s |
| #297 | 171.45 s | 118.32 s, 118.13 s | 118.225 s |
| #298 | 172.68 s | 111.53 s, 112.16 s | 111.845 s |

An earlier #293 and #297 comparison overlapped other integration builds. Its warm
means were 128.65 and 130.315 s, so #297 was 1.29% slower there, with Rust user
CPU at 255.215 and 241.80 s. Its single empty-target comparison under load took
178.78 and 198.39 s. These local timings support no docking, GPU, hosted CI or
deployment performance claim.

**Release installer and notices checks, 2026-12-15 UTC.** The `reference` job lists a syntax and `tools/release` test discovery step. Locally on `af6e61a5` with Python 3.12.3, `python3 -B -m unittest discover -s tools/release -v` ran 24 tests that passed in 0.471 s, and the syntax checks plus that test invocation took 0.724 s together. This is a local measurement only. It makes no hosted timing claim, no claim about earlier runs of the new step, and no installation or FD-013 qualification claim.

**CI incremental state, 2026-12-15 KST.** The `reference` job now sets
`CARGO_INCREMENTAL=0` to avoid generating incremental intermediate files in its
ephemeral runs. Developer local defaults are unchanged. A controlled local comparison
at `92d87c7d` used Rust 1.100.1 on a Linux x86_64 CPU, 3 build jobs, 3 test threads
and a fresh private target and isolated ext4 tmp for each run of
`cargo +1.100.1 test --workspace --locked --offline`. Runs alternated in the order
default, disabled, disabled, default and took 143.30, 138.03, 133.51 and 156.94 s.
The default mean was 150.12 s and the disabled mean was 135.77 s. With no other tasks
in the target, `du -sb` put the target directory at about 2.53 decimal GB by default
and 1.08 decimal GB when disabled. All runs reported identical named results with
1521 passed and 86 ignored. This measures only the workspace test command and
makes no hosted speedup, warm-build, release or causal claim.

On clean `main` baseline `53b663e` with Rust 1.85.1, the release workspace run
passed **499 passed, 0 failed, 33 ignored**, the separate `fd009_optimizer_bench`
example passed **3/3**, Python policy suites passed **19** (`tools/tests`) and
**18** (`benchmarks/tests`), and the single-GPU RTX PRO 6000 Blackwell suite
passed **83/83** (`fd-cuda`), **7/7** (`dock_real_pdb`), and **3/3**
(`screen_cli`, skipping `live_two_device_screen_preserves_task_identity` on the
one-GPU host). Live pinned chemistry and external-engine runs are tracked
separately.
[Recorded verification](docs/release-checklist.md#3-recorded-verification-2026-12-02)

Separate validation gates remain for trained ML weights, upstream Vina spline
tables, broader multi-GPU scaling, and representative mixed-ligand and
matched-quality resident search. [Open decisions](docs/open-decisions.md) ·
[Release checklist](docs/release-checklist.md)

## Execution roadmap

Choose a reviewable increment within an assigned workstream. Reuse the
existing scheduler, graph and numerical references. Record evidence in the
detailed backlog and preserve revision-specific benchmark reports.

| Lane | Next increment | Completion gate |
| --- | --- | --- |
| FD-007/010 GPU throughput | Qualify mixed-ligand CUDA dispatch, block-parallel solvers and resident MC on live devices | Matching CUDA source and PTX, mixed-size per-ligand parity, stable RNG and effort accounting, live device tests |
| FD-010/011 runtime | Validate the integrated prefetch, sharding and output stack. Measure capacity/latency and evaluate dynamic routing | Slow producer/writer and drain tests, bounded actual memory, per-task ledgers, 1/2/4-GPU workload evidence |
| FD-001/003 and preparation proposals | Validate prepared fixtures against pinned backends and widen the typing oracle | Exact graph, charge/H and atom-map checks, explicit rejection of ambiguous inputs, independent per-term comparison |
| FD-008/009/010 comparison | Extend the development baselines with matched-quality external comparisons, then add real screening and paired-batch workloads | All seeds and failures, validated RMSD, matched quality/time curves and end-to-end stage timing |
| CR-08 CUDA Rust cutover (with FD-004/006/007/009/010/011/013) | Owner-authorized O17 selected Rust PTX as the sole backend despite unresolved historical Rust-vs-C++ trajectory and quality differences in the Wave L 48-run [CR-08 report](benchmarks/cr08_rust_vs_cpp_report.md). This is a backend cutover decision, not evidence that the broader parity gates passed. | Historical gate evidence and current scope in [CUDA Rust migration](docs/cuda-rust-migration.md); `rust-bundled` is the sole provenance. Compute Sanitizer is unavailable on the O17 host; broader CUDA validation remains open. |
| FD-009 optimizer | Expand the L-BFGS budget study and integrate the geometry metric into the CPU molecular reference for an isolated ablation | Fixed-chart derivatives and budgets, matched-start and matched-quality comparisons before default changes |
| FD-014/013 | Validate additional scorer/device combinations, package an approved subset and complete native empirical profiles | Profile-specific typing and derivatives, reproducible installation, license and notices, validated score IDs/units/direction; CUDA support matrix |

Documentation drafts track the following gates against the merged baseline.

| Draft | Next gate |
| --- | --- |
| [#110](https://github.com/eightmm/FerrumDock/pull/110) | Complete the matched R2 exchange ablation with charged cross-objective evaluations and held-out evidence before search-policy promotion. |
| [#111](https://github.com/eightmm/FerrumDock/pull/111) | Retired with FerrumScore on 2026-12-14. |
| [#112](https://github.com/eightmm/FerrumDock/pull/112) | Extend AD4 CUDA from analytic-grid opt00 minimization to docking and broaden pinned classical scorer parity. |
| [#113](https://github.com/eightmm/FerrumDock/pull/113) | Profile registers, occupancy and data movement under matched work, then qualify resident mixed-ligand dispatch and bounded completion. |
| [#114](https://github.com/eightmm/FerrumDock/pull/114) | Retired with FerrumScore on 2026-12-14. |
| [#116](https://github.com/eightmm/FerrumDock/pull/116) | Qualify pocket allocation beyond the single-target replay and benchmark bounded ensemble allocation with common-reference ranking before joint side-chain refinement. |
| [#117](https://github.com/eightmm/FerrumDock/pull/117) | Qualify representative docking, pinned external comparisons, capability evidence and clean-machine portable release gates. |

## Acceptance metrics and promotion

Use the component contracts for the measured workload.
[Benchmark protocol](docs/benchmarks.md), [Optimizer plan](docs/optimizers.md),
[Prepared input](docs/prepared-input-spec.md), [Search and pose](docs/search-and-pose-spec.md),
[Runtime and release](docs/runtime-and-release.md)

| Gate | Minimum evidence |
| --- | --- |
| Numerical correctness | Independent atom typing/parameter/energy components, derivative sweeps, profile-specific CPU/GPU tolerance reports and invalid-input/error checks |
| Scientific docking | Fixed receptor-frame RMSD (validated chemistry-aware symmetry where available), top-1/top-k success, score/pose validity and all attempted cases; multiple seeds |
| Speed | Wall time including required preparation, grids, transfers, search and output; first committed result; steady throughput; matched-effort and matched-quality/time curves |
| Scaling | Single GPU first, then 2/4 GPUs when authorized and available; CPU/I/O limits, per-stage queue/idle time, memory peaks and workload mix |
| Runtime correctness | Stable task/atom/attempt IDs, deterministic seed policy, bounded memory, exact failure/cancel/output accounting, no silent fallback |
| Release | Reproducible source/PTX/toolchain, CLI reflects actual support, CI + relevant GPU validation, license/packaging and documented unsupported cases |

Record actual evaluations when external engines expose them. Compare scientific
budget and quality explicitly when engine flags differ. Promote optimizer
defaults only after representative, separately reviewed experiments.

## Start a CLI coding session

Check the branch, revision, working tree and relevant PR/CI evidence. Read
the task, component contract and CLI handoff, then run the applicable checks.
Record the base, work item, commands and results, limitations and next
eligible increment. [AGENTS.md](AGENTS.md), [CLI handoff](docs/cli-handoff.md)
