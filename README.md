![FerrumDock](docs/assets/ferrumdock-banner.jpg)

# FerrumDock

**Rust-hosted empirical molecular docking for CPUs and NVIDIA GPUs.**

FerrumDock runs experimental docking and screening for rigid protein receptors
and flexible small molecules using prepared `fdmol-v1` manifests and PDBQT
files. Rust validates inputs, schedules tasks, builds multi-threaded active-type
FP64 CPU grids, and runs parallel CPU or host-controlled Monte Carlo search with
DOF-scaled default budgets (`--mc-steps auto`, `--local-evals auto`). On the CUDA
backend, Rust-authored bundled PTX is the sole CUDA kernel implementation and
records `rust-bundled` provenance. `--cuda-mapping` selects host-MC mapping;
`--resident-mc` remains opt-in for device-resident Monte Carlo search.

## Quick start

With Rust **1.85.1** (pinned by the repository) and a native linker installed,
build from the repository root. The workspace has zero external Cargo
dependencies. A CPU build requires no CUDA toolkit.

```bash
cargo build --release --locked --offline -p fd-cli
fd=./target/release/ferrumdock
fixture=fixtures/pdb_complexes/3ptb
out=$(mktemp -d)

"$fd" --help
"$fd" status
"$fd" inspect-pdbqt examples/atom-records.pdbqt
"$fd" inspect-input "$fixture/receptor.pdbqt" --format pdbqt
"$fd" score-complex --receptor "$fixture/receptor.fdmol" \
  --ligand "$fixture/ligand.fdmol" --scoring vinardo
"$fd" dock --receptor "$fixture/receptor.fdmol" \
  --ligand "$fixture/ligand.fdmol" --box-json "$fixture/box.json" \
  --backend cpu --scoring vina --optimizer opt00 --seed 42 \
  --exhaustiveness 2 --mc-steps 4 --local-evals 64 --num-modes 3 \
  --out-dir "$out/3ptb"
```

Default-budget CPU (`--cpu-threads 8` / `--cpu 8`), multi-seed GPU (`--resident-mc`),
and optional direct refinement work directly on prepared `.fdmol` inputs:

```bash
# Default DOF-scaled search budgets (auto) on 8 CPU threads with direct refinement
"$fd" dock --receptor "$fixture/receptor.fdmol" \
  --ligand "$fixture/ligand.fdmol" --box-json "$fixture/box.json" \
  --backend cpu --cpu-threads 8 --refine-direct minimize --out-dir "$out/3ptb-cpu"

# Multi-seed GPU resident-MC batch packing on CUDA (opt00/opt01)
"$fd" dock --receptor "$fixture/receptor.fdmol" \
  --ligand "$fixture/ligand.fdmol" --box-json "$fixture/box.json" \
  --backend cuda --resident-mc --num-seeds 8 --out-dir "$out/3ptb-cuda"
```

`dock` writes `poses.pdbqt`, `poses.sdf`, `scores.tsv`, and `manifest.json`.
To use `--backend cuda`, you need a supported GPU and driver. The driver
JIT-compiles the bundled `sm_75` PTX at runtime. Ordinary execution requires no
`nvcc`, and an unavailable CUDA backend fails explicitly without CPU fallback.
[CLI and artifacts](docs/cli-and-artifacts.md), [CUDA kernels](kernels/README.md)

## CLI commands

| Command | Purpose |
| --- | --- |
| `status` | Report build capabilities without probing CUDA hardware. |
| `atom-types` | List raw AutoDock labels and Vina XS types. |
| `inspect-pdbqt` | Validate PDBQT atom records. |
| `inspect-prepared` | Validate a prepared molecule's declared graph, torsions, and provenance. |
| `inspect-input` | Inspect PDB, PDBQT, SDF V2000/V3000, mmCIF `_atom_site`, or single-frame XYZ. |
| `score-complex` | Score a prepared input pose on the CPU with Vina or Vinardo. |
| `plan` | Validate and print a docking configuration as a dry run. |
| `score-pair` | Evaluate an analytic CPU pair contribution and its derivatives. |
| `prepare-input` | Run an external preparation adapter and validate its `fdmol-v1` and PDBQT output. |
| `rescore` | Send poses from a completed run to an external `fd-rescore-batch-v1` adapter. |
| `demo` | Minimize a synthetic quadratic with CPU BFGS. |
| `dock` | Search a prepared receptor–ligand complex with CPU or CUDA. |
| `screen` | Stream prepared tasks from a JSON manifest with receptor-grid reuse. |

## Execution and support

- **Docking.** Choose analytic Vina or Vinardo pair terms and local optimizers
  `opt00` through `opt03`, DOF-scaled default budgets (`--mc-steps auto`,
  `--local-evals auto`), configurable CPU threads (`--cpu-threads` / `--cpu`),
  plus multi-seed `--seeds S1,S2,...` or `--num-seeds N`
  (writing `<out-dir>/seeds/seed_<S>/` plus `multi_seed_summary.tsv` and
  `multi_seed_manifest.json`). CUDA uses Rust bundled PTX with `rust-bundled`
  provenance. `--cuda-mapping auto|thread|warp|block` selects host-MC mapping;
  `--resident-mc` opts into device-resident Monte Carlo execution (`opt00`/`opt01`),
  and multi-seed CUDA runs pack chains across seeds into bounded GPU launches
  with exact per-seed parity.
  After either search backend, `--refine-direct`
  selects `none` (default), `rescore` (CPU direct scoring), or `minimize`
  (bounded CPU direct refinement). `--refine-top-k N` selects a positive number
  of diverse candidates for refinement and requires `rescore` or `minimize`.
  `screen` accepts the same `--refine-direct` / `--refine-top-k` options for
  every task that reaches the output stage. CPU `dock` and `screen` evaluate through the prepared
  evaluators (system, grid and receptor fingerprint validated once, buffers
  reused): outputs are byte-identical and whole-process wall time on the four
  pinned complexes fell 3.5–15.7× (CPU only; see the
  [Uni-Dock report addendum](benchmarks/unidock_comparison_report.md)).
  Each task `manifest.json` also carries an additive `pose_geometry` summary
  (`validate_pose_geometry` over every written pose), and
  `multi_seed_manifest.json` carries a pooled, RMSD-diverse `ensemble_poses`
  top-K across completed seeds. `score-complex --scoring ferrum-s0` runs the
  experimental FerrumScore S0 CPU direct reference
  ([FerrumScore](docs/ferrumscore-effdock.md)); it is not available in
  `dock` or `screen`.
  Upstream Vina spline tables are unimplemented
  and full Vina/GNINA parity remains unclaimed. AD4.2 has CPU pair scoring
  (`score-pair --ad4`), a CPU FP64 trilinear receptor grid (`fd_scoring::Ad4ReceptorGrid`),
  and strict AutoGrid `.map` parsing (`fd_scoring::ad4_map`),
  while AD4 GPU grids and `dock`/`screen` integration remain unimplemented. [Chemistry and scoring](docs/chemistry-and-scoring.md)
- **Screening.** `screen` caches receptor grids (keyed with grid kernel and
  PTX provenance), reports atom-count and
  torsion buckets, and packs compatible identical-ligand CUDA tasks under
  `--max-inflight` (`packed_launches`, `packed_tasks`) with exact parity against
  sequential execution. `--resident-mc` opts into single-device resident MC on
  Rust bundled PTX (`opt00`/`opt01`). `--ragged-mc` batches distinct ligand
  topologies against a shared receptor grid. Combine it with `--resident-mc`
  for device-resident chains. `--cuda-mapping block` assigns 128 threads to a
  pose in host-controlled BFGS/L-BFGS. These mappings are experimental.
  `--prep-prefetch` overlaps prepared-input loading and
  `--output-worker` overlaps artifact writing with docking. For CUDA,
  `--device-ordinals` (alias `--devices`) selects thread-owned CUDA sessions. Static sharding is the
  default. With `--device-schedule dynamic`, idle devices claim the next bounded
  window of tasks and retain their receptor grids between windows.
  `--host-budget-mib` and `--device-budget-mib` are nominal scheduler budgets.
  Execution and scaling on two or more physical GPUs remain unverified.
  [Prepared prefetch](docs/prepared-prefetch.md), [Output worker](docs/output-worker.md),
  [Multi-device runtime](docs/multi-device-runtime.md)
- **External adapters.** `prepare-input` and `rescore` launch separate
  processes directly, without a shell, with private file-backed staging and
  I/O, timeouts, and output validation. Adapters run with the caller's
  permissions. `rescore` verifies the pose and score artifact digests before
  invoking the adapter and reports external scores separately. FerrumDock
  ships no ML weights. The optional Python tools are standalone.
  [Preparation bridge](tools/prepare_input.py), [Engine comparator](benchmarks/compare_engines.py),
  [Adapter contracts](docs/cli-and-artifacts.md)
- **GPU and optimizer development.** Rust PTX is the owner-authorized CUDA
  backend. Historical CR-08 evidence records unresolved parity; cutover does not
  claim broader validation. The runtime retains library-side cooperative dispatch,
  resident MC and host-side heterogeneous dispatch planning; Waves L–N record
  the 48-run CR-08 Blackwell comparison, wire opt-in `--resident-mc` into
  `dock` and `screen`, and add library `fd-optim::lga`, `grid_binning`
  cell-list neighbor acceleration, and F0/F1 custom profiles (`fd-scoring::custom`).
  Default CLI execution still uses host-controlled MC and `opt00`; all CUDA
  kernels use Rust bundled PTX. `--resident-mc` remains opt-in.
  `fd-core::geometry_metric` provides a fixed-chart CPU scaling reference.
  [Device search](docs/device-resident-search-next.md),
  [Geometry scaling](docs/geometry-aware-optimizer.md),
  [CUDA Rust migration RFC](docs/cuda-rust-migration.md)

Wave I–N also add scoring, chemistry, optimization and research library
modules plus a standalone Pareto benchmark protocol; these are not additional
CLI commands. [Integrated module inventory](PROJECT.md#workspace-and-implementation-evidence)

Project licensing remains open (D-015 / Q-019). The workspace sets
`publish = false`. [Open decisions](docs/open-decisions.md)

## Measured on one GPU

The FD-008 report measured revision `038d093`, while the FD-009 and FD-010 reports measured binaries built on base commit `038d0936aa54` with added benchmark/screening instrumentation, on a single
NVIDIA RTX PRO 6000 Blackwell Max-Q (compute capability 12.0), driver
**580.178.04**, CUDA Driver API **13000**, and bundled PTX.

- **Docking quality.** At the deep CUDA budget (16 chains, 64 Monte Carlo steps,
  256 local evaluations per solve), **16/24** runs reached top-1
  symmetry-corrected heavy-atom RMSD ≤ 2.0 Å, versus **19/24** with AutoDock
  Vina 1.2.7 on eight CPU threads. Both reached **6/6** on each of `3ptb` and
  `1stp`. Across the Vina and Vinardo profiles, FerrumDock's mean top-1
  RMSD was **1.08–1.10 Å** on `3ptb` (upstream **1.09–1.13 Å**) and
  **0.30–0.46 Å** on `1stp` (upstream **0.53–0.54 Å**).
  [FD-008 docking comparison](benchmarks/fd008_upstream_comparison.md)
- **Optimizer choice.** In the four-complex, three-seed Vina experiment with
  the same search limits, `opt01` (L-BFGS + Armijo) lowered mean
  symmetry-corrected top-1 RMSD from **4.21 to 2.96 Å**. `opt00` (BFGS +
  Armijo) remains the default. [FD-009 optimizer report](benchmarks/fd009_optimizer_report.md)
- **Screening throughput.** Across 12 tasks, warm caching cut grid builds
  from 12 to 4 and grid-build time from 1.91–2.02 s to 0.64–0.68 s, about a
  **3×** reduction with identical evaluation counts within each configuration.
  Mean Vina task latency for the small, one-torsion `3ptb` ligand fell
  **36–37%**. With a warm cache, `opt01`
  raised throughput over `opt00` by **13.6%** for Vina and **20.8%** for
  Vinardo. [FD-010 screening report](benchmarks/fd010_screening_report.md)
- **GPU utilization, opt-in resident MC, and homogeneous batch packing.**
  In `FD-010` (pre-packing per-task path), 16 `3ptb` tasks finished near
  **2.17 s**. Adding `--resident-mc` (Rust PTX, `opt00`/`opt01`) and
  exact-parity homogeneous CUDA packing (`dock --seeds`/`--num-seeds` and
  `screen --max-inflight N`) on the same RTX PRO 6000 Blackwell (`8x8x128`,
  spacing `0.5`, `vina`/`opt00`) scaled `1hsg` (14 torsions) to
  **49.742 tasks/s** (`N = 64`, `total_ms = 1286.630`, kernel `574.912 ms`,
  versus `0.515 tasks/s` sequential Host-MC), `1stp` (6 torsions) to
  **107.552 tasks/s** (`N = 256`, `total_ms = 2380.246`, kernel `196.096 ms`),
  and `3ptb` to **160.312 tasks/s** (`N = 256` Host-MC, `total_ms = 1596.881`,
  `1.457M evals/s`) with `0.0e+00` score diff vs sequential runs. Multi-complex
  Historical CR-08 reports record unresolved quality differences. Single-launch
  heterogeneous distinct-ligand batches and broader Rust parity validation remain
  open; the cutover does not close those gates.
  [FD-010 screening report](benchmarks/fd010_screening_report.md),
  [FD-008 docking comparison](benchmarks/fd008_upstream_comparison.md),
  [CR-08 report](benchmarks/cr08_rust_vs_cpp_report.md)
- **CPU optimization and DOF-scaled `auto` budgets (`53b663e`).**
  Parallel active-ligand-type FP64 grid builds (`build_for_ligand_types`) and
  parallel CPU chain optimization (`--cpu-threads` / `--cpu`) preserve
  bit-for-bit FP64 parity while speeding up fixed `8×16×128` CPU release docking
  (`seed=42`, `spacing=0.375`, `vina`/`opt00`) by **8.6–12.7×** (from
  `5,651.5–6,914.4 ms` down to `546.8–901.1 ms` at `--cpu-threads 8` and
  `449.7–805.4 ms` at default 20 threads, with grid build dropping from
  `3,979.7–4,647.3 ms` to `108.5–154.4 ms`). With default `dof-scaled-v1`
  budgets (`--mc-steps auto --local-evals auto`, `seed=42`), single-complex
  timings and top-1 Sym-RMSD versus AutoDock Vina 1.2.7 (`cpu=8`) compare as:

  | Complex (`auto` budget) | Vina 1.2.7 (`cpu=8`) | FerrumDock CPU (`8T`) | FerrumDock GPU (`--resident-mc`) | GPU + Direct-Min |
  | --- | --- | --- | --- | --- |
  | `3ptb` (`8×45×128`) | `546.2 ms` (`-6.188`, `1.13 Å`) | `1,099.3 ms` (`-5.934`, `1.10 Å`) | **`421.4 ms`** (`-5.934`, `1.10 Å`) | `776.8 ms` (`-6.201`, `1.13 Å`) |
  | `1stp` (`8×112×192`) | `1,827.1 ms` (`-8.058`, `0.54 Å`) | `3,666.2 ms` (`-7.710`, `0.98 Å`) | **`1,786.8 ms`** (`-7.711`, `0.98 Å`) | `2,839.2 ms` (`-8.149`, `1.01 Å`) |
  | `10gs` (`8×249×352`) | `10,580.5 ms` (`-7.408`, `3.66 Å`) | `28,749.9 ms` (`-6.917`, `3.95 Å`) | **`21,980.4 ms`** (`-6.446`, `5.48 Å`) | `26,929.3 ms` (`-6.737`, `5.45 Å`) |
  | `1hsg` (`8×237×320`) | `23,896.5 ms` (`-11.555`, `0.49 Å`) | **`17,347.2 ms`** (`-11.044`, **`0.43 Å`**) | `29,002.8 ms` (`-11.056`, `0.44 Å`) | `32,459.6 ms` (`-11.610`, `0.47 Å`) |

  On batched/multi-seed workloads (`dock --num-seeds 64 --resident-mc`: `3ptb`
  `488.1 ms`, `1stp` `643.6 ms`; `screen` homogeneous packing: `49.7–160.3 tasks/s`),
  GPU throughput leads by an order of magnitude. On a single 8-chain high-DOF
  ligand (`1hsg`), thread-per-chain GPU `--resident-mc` (`29.00 s`) remains
  occupancy-bound compared to 8-thread CPU (`17.35 s`) until single-ligand
  warp-cooperative kernels (`CR-06`) and CLI heterogeneous distinct-ligand
  batching are wired. [Release checklist](docs/release-checklist.md)

## Architecture

| Path | Responsibility |
| --- | --- |
| [`crates/fd-core`](crates/fd-core) | Pose and torsion kinematics, fixed local charts, and the CPU geometry metric. |
| [`crates/fd-chem`](crates/fd-chem) | Input parsing, prepared chemistry and provenance, typing, and preparation adapters. |
| [`crates/fd-scoring`](crates/fd-scoring) | Direct and grid scoring, analytic derivatives, and external rescoring. |
| [`crates/fd-optim`](crates/fd-optim) | CPU optimizers, Monte Carlo search, candidate selection, and scheduling. |
| [`crates/fd-cuda`](crates/fd-cuda) | Driver and device ownership, kernel ABI, and checked host packing. |
| [`crates/fd-cli`](crates/fd-cli) | Commands, screening workers, manifests, and result artifacts. |
| [`kernels/`](kernels) | Rust-authored CUDA device kernels and bundled PTX. |
| [`tools/`](tools) | Optional standalone Python preparation with pinned RDKit and Meeko. |
| [`benchmarks/`](benchmarks) | Recorded runs and optional prepared single-complex latency comparisons with local FerrumDock, GNINA, and Uni-Dock binaries. |

## Documentation map

| Topic | References |
| --- | --- |
| Run FerrumDock | [CLI and artifacts](docs/cli-and-artifacts.md) · [Prepared input](docs/prepared-input-spec.md) · [Raw preparation bridge](docs/raw-preparation-bridge.md) |
| Understand the engine | [Architecture](docs/architecture.md) · [Pose and search](docs/search-and-pose-spec.md) · [CUDA backend](docs/cuda-backend-spec.md) |
| Evaluate results | [Compatibility and validation](docs/compatibility-and-validation.md) · [Benchmark protocol](docs/benchmarks.md) · [Release checklist](docs/release-checklist.md) |
| Follow development | [Project charter](PROJECT.md) · [Implementation backlog](docs/implementation-backlog.md) · [Full documentation index](docs/README.md) |
