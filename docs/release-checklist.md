# FerrumDock Release Checklist (FD-013)

Engineering release gate for FD-013. Updated 2026-12-03 for baseline `53b663e`
(Waves L–N, multi-seed `dock`, homogeneous GPU batch packing, parallel
active-type CPU grids/search, and `dof-scaled-v1` `auto` budgets). The charter,
CLI contract and compatibility report define the current support boundaries.
[Project charter](../PROJECT.md), [Runtime and release](runtime-and-release.md),
[Compatibility](compatibility-and-validation.md), [CLI and artifacts](cli-and-artifacts.md)

## 1. Support boundaries

| Capability | Implementation and verification scope |
| --- | --- |
| Prepared molecular input | Strict `fdmol-v1` + PDBQT with an authoritative graph and explicit hydrogen policy. Bare-PDBQT bond inference, missing-charge defaults, flexible receptors, macrocycle closure and covalent docking are outside the profile |
| Vina/Vinardo empirical scoring (FD-003.04, FD-014.02) | CPU FP64 analytic pairs, direct scoring and trilinear grids. Four crystal-pose comparisons against Vina/Vinardo 1.2.7 include versioned `vinardo_reference.json` fixtures and release Vinardo grid convergence at 0.375, 0.25 and 0.1875 A. The CUDA grid proof traced the 8 A cutoff residual to FP32 input quantization. Upstream Vina spline tables are unimplemented, and full Vina/GNINA parity remains unclaimed. [Crystal poses and convergence](compatibility-and-validation.md#92-vinardo-127-crystal-pose-comparison), [cutoff proof](compatibility-and-validation.md#93-gpu-grid-8-a-cutoff-residual-root-cause) |
| Docking and final refinement (FD-008, Q-007) | Since Wave O12, CPU `dock`/`screen` use prepared evaluators (outputs byte-identical to `e7e27bd`, whole-process CPU wall time 3.5–15.7× lower, [addendum](../benchmarks/unidock_comparison_report.md)), `screen --refine-direct`/`--refine-top-k`, manifest `pose_geometry` and multi-seed `ensemble_poses`. The FerrumScore runtime has been removed from the current source. [Historical S0 evidence](workstreams/23-native-ferrumscore-cuda.md#s0-cuda-evidence) Experimental single-complex and multi-seed (`--seeds`/`--num-seeds`) CPU/CUDA grid MC + local search with `opt00`–`opt03`, Vina/Vinardo, default `dof-scaled-v1` budgets (`--mc-steps auto`, `--local-evals auto`), parallel active-type CPU grids/search (`--cpu-threads`), and PDBQT/SDF/TSV/JSON output. CUDA requires a real device and reports backend failure explicitly. `--refine-direct none\|rescore\|minimize` defaults to `none`. The optional CPU final stage reports grid and direct scores separately. `--refine-top-k N` selects a positive number of diverse candidates and requires `rescore` or `minimize`. FD-008.04 records 86 total CUDA and PyPI `vina 1.2.7` runs on four complexes with different search budgets. [Q-007](open-decisions.md#q-007-resolution), [report](../benchmarks/fd008_upstream_comparison.md) |
| External double-ensemble docking (WS20, Wave O18 + E20-04/05) | Experimental external `fdensemble-v1` inputs with bounded Vina host MC and `opt00` on CPU/CUDA, common-reference pooling and `fd-dock-ensemble-v1` output. E20-04 supports prepared-member bundling and optional pinned RDKit/Meeko ETKDGv3/MMFF94 ligand conformers; E20-05 adds opt-in bounded adaptive staging with equal allocation default. Receptor conformer generation, E20-06–08 and #40 remain deferred. Scientific quality, throughput and physical multi-GPU validation for external double ensembles remain open. [CLI contract](cli-and-artifacts.md#external-double-ensemble-dock-experimental-wave-o18), [WS20 plan](workstreams/20-double-ensemble-docking.md) |
| Optimizers (FD-009) | Blackwell comparison with four complexes, seeds 42–44, automorphism-corrected RMSD and `opt01` histories `m = 3, 5, 7`. CUDA rejects `m = 11` at `FD_LBFGS_MAX_HISTORY=7`. `opt00` remains the default. [Report](../benchmarks/fd009_optimizer_report.md), [manifest](../benchmarks/fd009_manifest.json) |
| Screening (FD-010, PRs #7/#11, Wave N, `53b663e`) | `screen` caches receptor grids (keyed with grid kernel/PTX SHA-256 provenance), packs compatible identical-ligand CUDA tasks under `--max-inflight` with exact parity, supports `--mc-steps auto`/`--local-evals auto` (including `"auto"` in JSON manifests) and `--cpu-threads`, and reports size/torsion buckets, stage timings and terminal outcomes. `--resident-mc` opts into device-resident MC on Rust bundled PTX (`opt00`/`opt01`); host-controlled MC remains default; CUDA uses Rust bundled PTX. Opt-in `--prep-prefetch` and `--output-worker` overlap CPU work with search. `--host-budget-mib` and `--device-budget-mib` are nominal credits. [Report](../benchmarks/fd010_screening_report.md), [Prefetch](prepared-prefetch.md), [Output worker](output-worker.md) |
| Device pool and CLI sharding (FD-011, PR #9) | The `multi_gpu` library has bounded device-local caches, one-live-ordinal tests and simulated 2/4-device fault coverage. `screen --devices` selects one device for one ordinal or static thread-owned shards for two or more visible ordinals. Manifest-order task records retain device assignment. The two-device CLI test passed on paired RTX 5070 Ti and RTX 4070 Ti SUPER hardware. On one node per GPU model, the static resident Vina MC workload matched task work and artifacts within each of two paired 32-task repeats. The two-device arm was 1.74× as fast as the one-device arm on RTX 5070 Ti and 1.72× as fast on RTX 4070 Ti SUPER, by median paired wall-time ratio. Four-device scaling, dynamic-schedule throughput and this workload on other GPU types remain unverified. The RTX 4070 Ti SUPER single-device CUDA crate lane failed the CR-06 cooperative optimizer regression. [2026-12-10 hardware report](../benchmarks/results/multigpu_validation_2026-12-10/RESULTS.md), [Runtime](multi-device-runtime.md), [CLI tests](../crates/fd-cli/tests/screen_cli.rs) |
| Heterogeneous layout and geometry scaling (PRs #12/#13) | `fd-cuda::heterogeneous` validates host packing for distinct ligands. `fd-core::geometry_metric` supplies a fixed-chart CPU scaling reference. Wave H adds host-side heterogeneous dispatch planning, and Waves M–N wire opt-in `--resident-mc` into `dock` and `screen`. A single launch spanning distinct ligand layouts and molecular scaling remain open. [Device search](device-resident-search-next.md), [Geometry experiment](geometry-aware-optimizer.md) |
| External AI rescoring (FD-012) | Removed from the supported product and source path. Native classical direct scoring/refinement is retained. |
| AD4/custom scoring (FD-014.03/.04, Wave M) | `score-pair --ad4 --ad4-a TYPE --ad4-b TYPE --distance ANGSTROM` evaluates CPU AD4.2 pair energies and Cartesian gradients, `fd_scoring::Ad4ReceptorGrid` provides a CPU FP64 trilinear AD4.2 receptor grid (with `grid_binning` receptor cell lists), and `fd_scoring::ad4_map` parses AutoGrid `.map` files. `fd_scoring::custom` adds seven composable CPU terms plus `ElementRadialProfile` and `ElementFeatureProfile`. Experimental single-seed AD4 grid docking (`dock --scoring ad4`) runs on CPU or CUDA, without AD4 screening or multi-seed docking. [AD4](../crates/fd-scoring/src/ad4.rs), [AD4 grid](../crates/fd-scoring/src/ad4_grid.rs), [AD4 maps](../crates/fd-scoring/src/ad4_map.rs), [custom terms](../crates/fd-scoring/src/custom.rs) |
| External chemistry | Test prepared pairs and invalid graphs; the CLI does not prepare raw inputs or invoke adapters. |
| Standalone comparisons | `benchmarks/compare_engines.py` covers prepared single-complex latency. Live comparator qualification remains open. |
| Output fidelity | Preserves prepared atom order, PDBQT serials/names/tree, and SDF V2000 authoritative bonds with `FERRUMDOCK_ATOM_SERIAL_MAP`. SDF export rejects unknown bond provenance |

Wave H CR-00..CR-07 candidate kernels are bundled in
[`fd_cuda_kernels.ptx`](../kernels/rust-ptx/fd_cuda_kernels.ptx), and
Waves M–N wire opt-in `--resident-mc` (using `rust-bundled` PTX,
`opt00`/`opt01`) into `dock` and `screen`. Owner-authorized O17 selects Rust PTX as the sole CUDA backend
despite unresolved historical CR-08 multi-complex quality/parity gaps;
host-controlled MC remains the default. O17 does not claim wider CUDA validation;
Compute Sanitizer was unavailable on that host. The
[module inventory](../PROJECT.md#workspace-and-implementation-evidence)
distinguishes Wave H–N library and tool work from CLI capabilities. Recorded
GPU evidence includes RTX PRO 6000 Blackwell Max-Q, RTX 5070 Ti and RTX 4070
Ti SUPER. Static 1→2-device scaling was measured for the prepared resident
Vina MC workload. [2026-12-10 hardware report](../benchmarks/results/multigpu_validation_2026-12-10/RESULTS.md)

Screen argument, manifest-content and output
conflict errors exit 2 before CUDA discovery. Unavailable CUDA and invisible
ordinals exit 1. Wave G3–G5 add Linux descriptor containment, private file-backed
adapter stdio, inode-checked preparation publication/rollback.
[Command inventory](cli-and-artifacts.md#1-current-command-surface),
[Screen device selection](cli-and-artifacts.md#screening-device-selection),
[File and subprocess contracts](cli-and-artifacts.md#5-failure-cancellation-and-output-integrity)

### Release capability evidence

The [WS26 collector](../benchmarks/conformance_gate.py) can generate the
expanded evidence inventory from the candidate's driver-independent
`doctor --backend cpu --json` and top-level help. The prepared resolver rows
include each operation, backend, objective and scorer. The inventory also
covers auxiliary commands, restricted variants and the named Rust library
surfaces. [Historical and exact-executable receipts](../benchmarks/release_evidence.json)
[Recorded d92e7c3 matrix](../benchmarks/results/release-capability-evidence-d92e7c3.md)

```sh
cargo build --release --locked --offline -p fd-cli
python3 benchmarks/conformance_gate.py --run --allow-gpu-not-run \
  --release-matrix --out target/release-capability-evidence.json
```

Use a `.md` output path for the human-readable view. Use
`--cuda-blocker 'No allocated CUDA device'` with the CPU lane when that is
the observed constraint. Each row records build admission and a scoped
execution outcome. `passed` requires a validated WS26 case or a smoke
receipt for the exact binary. `passed-with-defect` records a successful scoped
check and an open defect that excludes part of the output from verification.
`not_run` marks absent current evidence, `skipped` preserves an explicit skip,
`blocked` records the stated environment constraint, `unsupported` marks
listed rejected combinations, and `failed` marks failed or rejected
evidence. Historical receipts carry their own scope and provenance,
including unknown artifact digests. They do not transfer qualification
between binaries. A passing CPU command exits successfully while the report
shows overall qualification as `incomplete`. With `--require-gpu`, an
incomplete release matrix exits nonzero. The unmodified WS26 gate remains
available without `--release-matrix` for its narrower CPU or live GPU suite.

At source `d92e7c385c710e1f1d38f4c9d021dbf23894b025`, the locked offline
Rust 1.85.1 release run passed 12 WS26 Rust tests and collected 20 passing
CPU cases. Four required CUDA cases were unexecuted without an allocation.
The matching release binary independently completed a prepared 3PTB CPU
Vina grid/opt00 smoke under a scrubbed environment with `PATH=/nonexistent`.
It completed two chains, six total MC proposals and 109 evaluations,
retained two poses and wrote three checksum-verified artifacts. The syscall
trace observed one executable launch, zero network calls and no NVIDIA
driver library or device access. `strace` was configured to fail socket
and connect calls. The host denied network namespace creation. The smoke
outcome is `passed-with-defect` and its verified output scope excludes
`configuration.mc_steps_per_chain`.
The exact command, prepared-input hashes, binary, PTX, result digests and
effort appear in the [smoke receipt](../benchmarks/release_evidence.json).

The historical receipt for **FD-117-MC-STEPS** records that the manifest
writer reported six proposals per chain. The command requested three per
chain across two chains, and the effort ledger recorded six total requested
and completed proposals. [Historical manifest writer](https://github.com/eightmm/FerrumDock/blob/d92e7c385c710e1f1d38f4c9d021dbf23894b025/crates/fd-cli/src/manifest.rs#L923-L924)

The fixed executable, built offline with Rust 1.85.1 from `9a29dce` plus the
recorded code patch, passed the same 3PTB CPU smoke. The receipt records
the base revision and the SHA-256 of `git diff --binary -- crates` at build time.
The prepared-input digests matched. The manifest reported three proposals per
chain, and the effort ledger recorded two completed chains, six requested and
completed proposals, and 109 evaluations. The two pose files and score table matched the historical
artifact digests. The scrubbed local run traced one executable launch, zero
network calls and zero NVIDIA library or device accesses. The matrix row
`dock / prepared-offline-smoke / cpu / grid / vina` is `passed` for that exact
executable. The CPU-lane matrix recorded 20 passed, 64 blocked, 58 not run and
five unsupported rows across 147 capabilities. Overall qualification remains
incomplete. [Fixed executable receipt](../benchmarks/release_evidence.json)

Clean-machine package and minimum-OS validation, live qualification of the
same candidate, broader scientific validation and cross-generation NVIDIA checks
remain open.

**Private candidate record (2026-12-14).** The current WS26 collection has 19
rows. Main independently measured the same candidate code and test diff. The CPU lane run with
`--allow-gpu-not-run` passed 15 rows and recorded four CUDA rows as `not_run`.
On one assigned Blackwell device, `--require-gpu` passed all 19 rows, including
the AD4 grid minimize row and the Vina dock, ensemble and screen rows. This record is not a release and
adds no device qualification. Current release-matrix totals were not remeasured,
so the counts above stay historical and overall qualification remains
incomplete. [WS26 record](workstreams/26-native-conformance-gates.md)

### Internal Linux artifact checks

From a clean Linux x86_64 checkout with the pinned host toolchain and offline
Cargo dependencies provisioned, run the following commands. The first builds one
CPU/CUDA executable with a baseline x86-64 CPU target. It checks the binary's
ELF dependencies and GLIBC symbol versions, verifies kernel source and PTX
digests, and stages a local archive with checksums, build identity, resolved
Cargo packages and the support matrix. The second checks the extracted
executable and a prepared CPU fixture in a minimal driver-free Linux root.
Docker imports a temporary local image and disables container networking.
An unprivileged host with Bubblewrap can use `--engine bwrap` for the same
filesystem and command checks.

```sh
python3 tools/stage_linux.py /tmp/ferrumdock-linux-x86_64-internal.tar.gz
python3 tools/smoke_linux_archive.py /tmp/ferrumdock-linux-x86_64-internal.tar.gz
```

Local CH99 check at `02f40b73`: staging correctly refused the non-clean
checkout. No files were hidden or removed. A separately identified non-clean
release-profile executable (`4e6ccad3…`, PTX `d0a2dd3a…`) passed the empty-PATH
3PTB direct CPU check and the Bubblewrap `exercise` checks with only system
ELF dependencies and fixtures mounted: CPU did not probe CUDA, and explicit
CUDA failed without a driver. This tested the executable only, **not** archive
creation, extraction, a second host or public release readiness.

Local versioned-package rehearsal, `ed24afd6` (2026-12-31): the same
host built from two fresh target directories. Both archives were byte-identical
(`5c48261be5feb823261c787ec6965792617b8a7e7b7f117ba9d88374ce86b539`),
including identical checksums and provenance. Both passed driver-free
Bubblewrap smoke. Installer install, reinstall, binary digest comparison,
CPU doctor and uninstall passed in a private bin directory. Archive smoke
now cross-checks embedded `status` revision and dirty flag as well as CPU
`doctor` identity. This internal package explicitly reported **dirty=true**;
it is not a clean stage, CI reproducibility or second-machine qualification.
Pinned cuda-rust and device lockfile notices remain under review.

`portable-main1` (2027-01-01, `57464d0f`) repeated the same local internal
qualification with two fresh locked, offline Rust 1.100.1 target trees.
The Linux x86-64 archives were byte-identical (6,281,647 bytes,
`123e3dc343698d1c127c2a46fab511f22e7c40c10cb6b7b3fa57108a3c4ace4f`).
Both driver-free Bubblewrap smokes passed prepared CPU scoring and explicit
CUDA failure. ELF linkage was limited to libc, libm and libgcc_s; referenced
glibc symbols reached 2.35, not a qualified minimum distribution. No tracked
source changes; preserved untracked files kept the package dirty flag true.
No package published; this does not satisfy clean-source reproducibility CI,
second-host or driver-only GPU qualification, or remaining notice review.

Before extracting the executable, smoke validation requires a known archive
schema and a well-formed lock digest. Internal archives must carry `Cargo.lock`
matching that digest. Versioned packages may omit the lockfile; if present it is checked too.
New versioned receipts record the HEAD tree and hash of the tracked Git
binary diff separately from the broader dirty flag. Packaging refuses to
publish its local output directory if those tracked Git observations differ
between capture and staging. This can distinguish recorded tracked edits
from untracked-only dirtiness, but does not snapshot the source or exclude
transient changes. Archive smoke checks the new fields when present; these
checks establish consistency, not publisher authenticity.

`portable-source2` repeated the same-host build at `3aab0f2c`: two byte-identical
6,282,204-byte internal archives (`3a67b3d6e885dfd6d7872e82fcbd4aeaf3daa0c382527b6a388f5ffa717389a9`),
with `dirty=true`, `tracked_modified=false`. Driver-free CPU and explicit
CUDA-failure checks passed on both. The same exact package passed
`portable-driver4`: a read-only Bubblewrap root with empty PATH, no network,
no CUDA Toolkit or compiler, and only the needed host libraries, NVIDIA driver
libraries and assigned device nodes mounted. Driver `580.196.07` on one
Blackwell device loaded bundled PTX and passed `doctor --backend cuda --smoke`;
CPU doctor did not probe the mounted driver. This is a same-host numerical
pair smoke, not full scientific or operational conformance, minimum OS/device
qualification, second-host reproducibility, or authorization to publish.

`portable-device4` at `011e798a` built two byte-identical locked/offline
6,285,450-byte archives on the same host (`c05e2f766615a10173d8aa40d0bac5cbc28c9a5fc2f1271c5fcec35caaa68219`).
Both passed driver-free smoke and contained the same device lock and 20 exact
external package entries bound to the bundled kernel manifest. The build was
untracked-only dirty (`dirty=true`, `tracked_modified=false`). The exact
new archive also passed the same host's driver-only CUDA module and pair
smoke (`portable-device-driver1`), followed by all 19 WS26 rows on that exact
executable (`portable-whole1`, 15 CPU and four live CUDA). CPU and ordered
CUDA each recovered a 256-task screen from actual ENOSPC on a privately
size-limited tmpfs with identical backend-specific clean and restored
outputs. For the separately labeled `acc54e45` checkout binary the expanded
release inventory is **incomplete**: 19 passed, 85 not run, two unsupported.
The expanded checkout-label validation refuses substituting the older
archive; its exact-binary WS26 results remain valid. None of this is a
clean build, second-host check, or closure of any licensing blocker.

The [versioned package and user-level installer](install.md) extend these
internal checks. The package reuses the ELF, kernel identity, and prepared
3ptb reference checks and adds a stripped executable, build provenance,
checksums, and third-party license inventory. The release workflow builds
on manual and tag-triggered runs. It uploads the artifacts only for a
private repository.

**Versioned package rehearsal (2026-12-07, dirty worktree based on `b2c0965`).**
Two independent locked, offline Rust 1.85.1 builds with a baseline x86-64
CPU target produced byte-identical packages. The 4,655,666-byte
`ferrumdock-0.1.0-x86_64-linux-gnu.tar.gz` has SHA-256
`5f2403b898d8c05cc2bf6940b6e975087f36bdd7aa45596a58ecda614a7cadbe`.
The worktree provenance records `SOURCE_DATE_EPOCH=1796571897` and the
bundled kernel manifest, source and PTX hashes.

On the Linux x86-64 validation host (glibc 2.43), the stripped executable
required symbols through `GLIBC_2.39`. ELF startup dependencies were
`libc.so.6`, `libm.so.6`, and `libgcc_s.so.1`. CUDA discovery and
execution load the NVIDIA driver dynamically. Installation, repeat installation and repeat
uninstall passed with an empty environment, temporary HOME and minimal
PATH. The installed binary passed `--version`, `--help`, `status`, and
`doctor --backend cpu` without CUDA discovery. Prepared 3ptb direct CPU
scoring returned `-5.806419363766`, within the pinned reference tolerance.
The same archive passed the existing read-only, driver-free Bubblewrap
smoke for CPU execution and explicit CUDA failure.

Before a supported distribution, repeat the reproducibility checks from a
clean release checkout on the selected build image, qualify the minimum
OS and run the exact artifact on assigned driver-only NVIDIA hardware.
The license and attribution review, broader device and driver matrix,
scientific conformance and release notes remain FD-013 gates.

On an assigned GPU host, `ferrumdock doctor --backend cuda --device-ordinal 0
--smoke --json` checks a single energy and gradient on the visible device.
The diagnostic records the embedded PTX identity, driver API version, observed
limits, module outcome and numerical smoke separately. Qualification still
requires the [scientific](../benchmarks/conformance_gate.py) and
[operational](../benchmarks/ops_qualification.py) evidence for that exact binary,
device and driver. Build the conformance runner on the QA build host using `cargo test -p fd-cli
--release --locked --offline --test ws26_conformance --no-run`. With a matching
source tree and that test executable copied onto the validation host, run
`python3 benchmarks/conformance_gate.py --run --require-gpu --artifact
/path/to/extracted/ferrumdock --test-runner /path/to/ws26_conformance`.
The collector runs and hashes the nominated executable without rebuilding it
or requiring Cargo on the validation host. Use the identical extracted
binary across hosts. Public distribution remains subject to license and notice review.

For the AD4 fixed-pose scorer and persistent population bank, run the
hardware-gated numerical regressions on the same checkout and device. They
compare AD4 components, ligand derivatives, flexible pose scores and
diversity decisions against CPU references.

```sh
cargo test --release --locked --offline -p fd-cuda --test ad4_direct -- --ignored
cargo test --release --locked --offline -p fd-cuda --lib population::tests::ordered_bank_and_archive_updates_match_reference_boundaries -- --ignored
cargo test --release --locked --offline -p fd-cli --test ws21_operations -- --ignored
```

## 2. Environment & Toolchain Matrix

| Axis | Baseline / Target | Required Evidence Before Advertising Support | Current Verification Status |
| --- | --- | --- | --- |
| Linux x86_64 CPU | Pinned host Rust `1.100.1`, the only host compiler, locked dependencies provisioned with `cargo fetch --locked` before offline checks | `cargo fmt`, `cargo clippy -- -D warnings`, `cargo test --workspace`, real PDB smoke tests (`3ptb`, `10gs`) | Required gate on every PR/commit |
| NVIDIA GPU hardware | NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition (CC 12.0, 188 SMs, 94.97 GiB) | Live GPU numerical agreement within declared tolerances vs FP64 CPU, OOM/capacity/error tests, warm-up & synchronized kernel/HtoD/DtoH timing, E2E docking smoke | Historical one-GPU evidence includes `fd-cuda` live tests, `fd005_profile`, `dock_real_pdb` GPU E2E and the four-complex `fd009_optimizer_bench`; it does not establish broader post-O17 CUDA validation |
| CUDA toolkit & driver | Historical C++ PTX evidence: CUDA Driver API 13000 (driver 580.178.04 / CUDA 13.0), `sm_75` | Revalidate the Rust PTX manifest target, module load and non-mocked device execution for the declared matrix | Historical verification on Driver 580.178.04 / CUDA 13.0 is recorded in section 3; it does not establish O17 post-cutover coverage |
| Rust device compiler | Isolated CUDA Rust toolchain for artifact generation; checked-in PTX used at runtime | Reproducible artifact generation and PTX manifest/hash checks | See CUDA Rust migration; not established by CPU CI |
| Multi-GPU | 1..N visible CUDA device ordinals | Per-device context/stream isolation, deterministic work partitioning, failure isolation without fabricated success | At `3ff0aa7`, the two-device integration and single-device CLI tests passed on the RTX 5070 Ti and RTX 4070 Ti SUPER pairs. On one node per GPU model, the static resident Vina MC workload matched task work and artifacts within each of two paired 32-task repeats. The two-device arm was 1.74× as fast as the one-device arm on RTX 5070 Ti and 1.72× as fast on RTX 4070 Ti SUPER, by median paired wall-time ratio. Four-device scaling, dynamic-schedule throughput and this workload on other GPU types remain unverified. The RTX 4070 Ti SUPER single-device CUDA crate lane failed the CR-06 cooperative optimizer regression. Broader workload qualification remains open. [2026-12-10 hardware report](../benchmarks/results/multigpu_validation_2026-12-10/RESULTS.md) |
| Windows / macOS / non-NVIDIA | Out of initial release scope | Full platform-specific build, runtime, and numerical verification | Not supported; not implied by Rust portability |
| Binary / container / crate publish | Clean-room artifact | Clean-machine qualification, reproducible build hashes, and verified notices and asset rights. Crate publishing requires a deliberate change to `publish = false` | Apache-2.0 adopted for FerrumDock-owned code. Public distribution awaits the remaining FD-013 gates |

## 3. Recorded verification (2026-12-02)

- **Wave O19 ensemble follow-up (2026-12-04, base `6d4ee05`):**
  Format and strict workspace Clippy passed with Rust 1.85.1. Locked offline
  release workspace tests passed **684** with **53 ignored**. The FD-009
  and search-policy examples passed **3** and **5** tests. The release build
  and CLI `status` and `--help` passed. Equal-policy artifacts matched the
  base apart from the two additive rank metadata fields. Singleton pose
  and score files matched byte for byte, and the manifest matched excluding
  timings. On one RTX PRO 6000 Blackwell Max-Q (driver 580.178.04), locked
  release lanes passed **118** `fd-cuda`, **9** real-PDB, **4** screening,
  and **2** ensemble tests. The physical two-device screening case was skipped.
  A CPU 2×2 adaptive run used 32/32 proposals and 1,522/1,928 evaluations.
  A separate bounded counterexample preserved both broad misses and retained
  a Stage 2 pose for the alternate receptor. The ledger also preserved an
  interrupted Stage 2 dispatch without charging it again on retry. Physical
  multi-GPU and comparative scientific or throughput evidence for external
  double ensembles remain open.
  Python 3.12 syntax checks and the **39** tool and **18** benchmark unit tests
  passed. Prepared bundles with two receptor and two ligand members loaded
  through the Rust CLI and preserved input digests. The equal and adaptive
  round-trips completed four and eight starts respectively. The ETKDGv3
  missing-pin check failed cleanly as expected, and the mock covered the
  conformer path. Live ETKDGv3/MMFF94 remains unverified on this host.

- **Wave O18 external double ensembles (2026-12-04, base `a3f5275`):**
  Rust 1.85.1 format and strict workspace Clippy passed. Locked offline release
  workspace tests passed **660** with **52 ignored**. The FD-009 example passed
  **3** tests and the release build, `status` and `--help` passed. The singleton
  PDBQT, SDF and score TSV matched the base byte for byte. Its manifest matched
  after excluding timings. The CPU and NVIDIA RTX PRO 6000 Blackwell Max-Q
  (driver 580.178.04) 2×2 ensemble tests matched independent pair outcomes,
  effort, retained poses and receptor provenance within each backend. The
  Blackwell lanes passed **118** `fd-cuda` tests, **9** real-PDB docking tests,
  **4** screening tests and **1** ensemble test. All lanes had zero failures.
  The two-device screening test was skipped on the single-device host.
  The work ledger preserves completed effort after interruption. Automatic
  recovery and scientific or throughput comparisons remain open.

- **Wave O17 Rust CUDA cutover (2026-12-04):** Format, strict workspace Clippy,
  the release CLI build, and `status`, `--help` and CUDA `plan` passed. The
  release workspace suite passed 591 tests with 50 ignored. The FD-009 and
  search-policy examples passed 3 and 5 tests. On the RTX PRO 6000 Blackwell
  Max-Q (driver 580.178.04), the locked CUDA and CLI lanes passed 117 and
  13 tests. All recorded lanes had zero failures. The updated CR-08 example
  completed a single-seed `3ptb` Rust CUDA and CPU FP64 smoke run. This cutover
  run covered one GPU. The environment matrix above records the later
  two-device screening results and remaining validation gaps.

- **Wave O16B pure-Rust CUDA host pipelining & Blackwell triage (2026-12-04):**
  Lands CUDA stream event timing/pipelining in `fd-cuda/src/local_opt.rs`
  (removing one intermediate `stream.synchronize()` and one
  `cuda.end.synchronize()` per batch),
  zero-copy singleton group slicing in `fd-cuda/src/cross_ligand.rs`,
  `live_mc_failed_initialization_respects_each_budget_and_retry_limit` in
  `fd-cuda/src/mc.rs`, and `scoring-hotpath-optimization.md` PTX cleanup,
  keeping the `8170aae` bundled Rust PTX unchanged (`76b339b2...`). Paired
  Blackwell comparison against `8170aae` (under concurrent background GPU load
  from another workstation process) passed all 4 `cr07` cases (`3ptb/Opt00Bfgs`
  `host_loop` `154.484 -> 122.752 ms`, `resident_total` `114.478 ms`;
  `ws05_ragged_blackwell` ragged median `182.710 ms` vs sequential homogeneous
  `224.174 ms`). Kernel experiments from the raw O16B proposal (`OptCtx<'a>`
  pointer fields, `#[inline(always)]` on `eval_chart_pose_warp`, and merged MC
  chunk loop) were rejected after live Blackwell tests showed `fd_o7_resident_mc_bench`
  (`392.7 -> 402.1 ms` single, `405.3 -> 416.0 ms` packed), `cr08` (+9–20%), and
  `cr07` (`3ptb/Opt00Bfgs` assertion failure `78.859 ms` vs `64.503 ms`) regressions.
  Broadening `McWarpPolicy::Auto` to `Warp1`/`Warp2` on `1stp` was likewise
  rejected after `FD_CUDA_MC_WARPS_PER_BLOCK=1,2` failed `cr07` chunk-split
  determinism (`8 == 4 + 4`).

- **Waves L–N single-GPU RTX PRO 6000 Blackwell updates (2026-12-03):**
  - Wave L (`7662325`): historical 48-run CR-08 Rust-vs-C++ PTX comparison recorded in
    [CR-08 report](../benchmarks/cr08_rust_vs_cpp_report.md) and
    [CR-08 manifest](../benchmarks/cr08_manifest.json). O17 made a separate owner cutover decision; these measurements remain historical evidence.
  - Wave M (`52da337`): opt-in `dock --resident-mc`, `grid_binning` receptor
    cell lists, `custom` F0/F1 element profiles, and `ad4_map` reader; live
    Blackwell `dock` check (`8x16x128`, seed 42, `opt00`, `vina`) measured
    `3ptb` host (`kernel 116.956 ms`, `total 491.875 ms`) vs `--resident-mc`
    (`kernel 49.161 ms`, `total 348.470 ms`) and `1stp` host (`kernel 454.269 ms`,
    `total 735.739 ms`) vs `--resident-mc` (`kernel 164.054 ms`, `total 466.725 ms`).
  - Wave N (on base `52da337`): `fd-optim::lga`, `screen --resident-mc`, and
    `GridKey`/`grid_identity` kernel+PTX SHA-256 provenance; timed live
    Blackwell 5-task batch (`3ptb-a`, `1stp`, `1hsg`, `10gs`, `3ptb-b`,
    `vina`/`opt00`, `8x8x128`, spacing `0.5`) measured host-MC (`total_ms
    3820.952`, `cuda_kernel_ms_total 3273.433`, `1.309 tasks/s`) vs
    `--resident-mc` (`total_ms 1459.325`, `cuda_kernel_ms_total 924.091`,
    `3.426 tasks/s`, `5/5` completed). Single-seed throughput only; CR-08
    multi-complex quality parity remains open.
  - Multi-seed `dock` & homogeneous GPU batch packing (on base `209ee5d`):
    `dock --seeds`/`--num-seeds` (`fd-dock-multiseed-v1`), `GpuMcWorkspace::init_chains_with_specs`,
    `run_mc_search_batch`, and compatible identical-ligand packing in `dock` and
    `screen`. Live Blackwell tests verified exact `0.0e+00` score and evaluation
    parity between sequential and packed runs (`3ptb`, `1stp`, `1hsg`, `N=16`
    Host-MC & `--resident-mc`; plus 128-chain bit-for-bit `init_chains_with_specs`
    test). Scaled homogeneous benchmarks (`vina`/`opt00`, `8x8x128`, spacing
    `0.5`) measured `1hsg` N=64 `--resident-mc` (`total_ms 1286.630`, `kernel_ms
    574.912`, `49.742 tasks/s` vs N=16 sequential Host-MC `0.515 tasks/s`),
    `1stp` N=256 `--resident-mc` (`total_ms 2380.246`, `kernel_ms 196.096`,
    `107.552 tasks/s`), `3ptb` N=256 Host-MC (`total_ms 1596.881`, `kernel_ms
    255.488`, `160.312 tasks/s`), and `dock --num-seeds 64 --resident-mc` (`3ptb`
    `488.057 ms`, `1stp` `643.632 ms`). Single-threaded CPU `--backend cpu`
    baseline (`8x16x128`, spacing `0.375`, seed `42`) measured `5724.124 ms`
    (`3ptb`), `5651.496 ms` (`1stp`), `6914.398 ms` (`10gs`), `6490.190 ms` (`1hsg`).
  - **CPU grid/search optimization and DOF-scaled `auto` budgets (above base `25590a9`)**:
    Adding parallel active-ligand-type FP64 grid construction (`build_for_ligand_types`
    with early `norm_sq()` cutoff culling and energy-only term evaluation),
    parallel CPU chain optimization (`--cpu-threads`), and default
    `dof-scaled-v1` budgets (`--mc-steps auto`, `--local-evals auto`) preserves
    bit-for-bit FP64 grid and single/multi-thread pose parity while cutting
    fixed `8x16x128` CPU release runtime (`seed=42`, `spacing=0.375`, `vina`/`opt00`)
    from `5.65-6.91 s` to `0.547-0.901 s` (`--cpu-threads 8`, grid `210.7-272.1 ms`)
    and `0.450-0.805 s` (default 20 threads, grid `108.5-154.4 ms`). Under
    `--mc-steps auto --local-evals auto` (`8x249x352` on `10gs` = `1992`
    proposals, `8x237x320` on `1hsg` = `1896` proposals), CPU 8-thread `1hsg`
    reaches `17.35 s` with top-1 Sym-RMSD `0.43 A` and score `-11.044` (`-11.610`
    with `--refine-direct minimize`, vs Vina 1.2.7 `cpu=8` `23.90 s`, `0.49 A`,
    `-11.555`), while single-complex `--resident-mc` reaches `0.42 s` (`3ptb`),
    `1.79 s` (`1stp`), `21.98 s` (`10gs`), and `29.00 s` (`1hsg`) (8-chain GPU runs
    remain occupancy-bound compared to batched GPU multi-seed/screening workloads).
  - **Clean `main` integration gate (`53b663e`, Rust 1.85.1, `--locked --offline`)**:
    Tracked Markdown link check (`45` files, `0` broken links), Python `py_compile` +
    `tools/tests` (**19 passed**) + `benchmarks/tests` (**18 passed**),
    `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`,
    `cargo test --workspace --release` (**499 passed, 0 failed, 33 ignored**),
    `fd009_optimizer_bench` (**3/3**), CLI `status`/`--help`, and live single-GPU
    RTX PRO 6000 Blackwell (`flock`): `fd-cuda --include-ignored` (**83/83**),
    `dock_real_pdb --ignored` (**7/7**), `screen_cli --ignored` (**3/3**, skipping
    `live_two_device_screen_preserves_task_identity` on the 1-GPU host).

On integration baseline `e684a00` with Rust 1.85.1,
`cargo test --workspace --locked --offline` reported **330 passed, 0 failed,
19 ignored** across 18 test binaries. The ignored cases are 18 live-GPU
tests (including the two-device test) and one release-only Vinardo grid
convergence test. The separate `fd009_optimizer_bench` example passed all
**3 tests**. Python syntax checks passed, with **3 preparation** and
**2 benchmark** policy tests passing. Formatting, strict Clippy, release
build and 13 release CLI smoke invocations passed. The development
`status` and top-level `--help` ran with a temporary Cargo target directory
and confirmed the 13-command surface. This integration run had no accessible
NVIDIA driver.

### Earlier single-device and comparison evidence

On Wave G1 base `285db4f` with Rust 1.85.1,
`cargo test --workspace --locked --offline` reported **309 passed, 0 failed,
18 ignored** across 18 test binaries. The ignored cases include 17 live-GPU
tests and the release-only Vinardo convergence test. The separate
`fd009_optimizer_bench` example reported **3 passed**. Formatting and Clippy
with warnings denied passed. CLI `status` and top-level `--help` ran
successfully. Both list the `dock` option `--refine-direct none|rescore|minimize`,
and the CPU docking tests exercise it for Vina and Vinardo.

The earlier single-device GPU lane at `b141a18` passed 29 `fd-cuda` tests
(including the live cases) and four live `fd-cli` tests covering docking,
Vinardo and cached screening. It ran on one RTX PRO 6000 Blackwell Max-Q with
driver 580.178.04. The FD-003.04 follow-up records live GPU cutoff validation,
and the FD-011 pool has one-live-ordinal coverage plus simulated multi-device
failure tests. [Cutoff validation](compatibility-and-validation.md#93-gpu-grid-8-a-cutoff-residual-root-cause),
[pool tests](../crates/fd-cuda/tests/multi_gpu_and_batch.rs)

The benchmark manifests record the revisions and settings for the 86-run
upstream comparison, three-seed optimizer comparison and single-device
screening measurements. The FD-008.04 runs used the grid-reporting CUDA
baseline and PyPI Vina for separate direct rescoring. FD-010.02 measures the
single-device CLI. The environment matrix above records the separate
two-device screening measurements.
[FD-008.04](../benchmarks/fd008_upstream_comparison.md),
[FD-009](../benchmarks/fd009_optimizer_report.md),
[FD-010.02](../benchmarks/fd010_screening_report.md)

### Wave O12 verification (2026-12-03, branch `feat/o12-cli-p6-ferrum-docs` on `e7e27bd`)

Rust 1.85.1, `--locked --offline`, one RTX PRO 6000 Blackwell Max-Q. Formatting
and Clippy with warnings denied passed. `cargo test --workspace --release`
(`--no-fail-fast`) reported **567 passed, 0 failed, 47 ignored**; the ignored
cases need live GPUs or are release-only. The GPU lane
(`flock /tmp/fd-gpu-bench.lock`, `dock_real_pdb` + `screen_cli` with `--ignored
--test-threads=1`, skipping `live_two_device_screen_preserves_task_identity`)
passed **9 + 4** live tests. The two-device test was not run (one visible GPU).
CPU `dock` artifacts (`scores.tsv`, `poses.pdbqt`, `poses.sdf`) are
byte-identical to the `e7e27bd` binary on all four pinned complexes at 1 and 4
threads for the timed runs (WS16-only build, seed 7, `--mc-steps 200`), and for
the final tree with `--rmsd-metric symmetry --refine-direct minimize
--refine-top-k 3` (seed 11, `--mc-steps 60`) plus a three-seed `1stp` run (per-seed
artifacts, `multi_seed_summary.tsv` and every existing `multi_seed_manifest.json`
field unchanged apart from added `ensemble_*` keys); timings are in the
[Uni-Dock report addendum](../benchmarks/unidock_comparison_report.md).
Relative Markdown links and `#fragment` anchors across all tracked `.md` files
were checked with a script: 0 broken.

### Wave O15 verification (2026-12-04, branch `feat/o15-ws03-ws09-s1-cli-wiring` on `d5b2561`)

Rust 1.85.1, `--locked --offline`, one RTX PRO 6000 Blackwell Max-Q. Formatting
and Clippy with warnings denied passed. `cargo test --workspace --release`
reported **593 passed, 0 failed, 47 ignored**. The GPU lane (same command and
skip as Wave O12) passed **9 + 4** live tests; the two-device test was not run
(one visible GPU). CPU `dock` artifacts (`scores.tsv`, `poses.pdbqt`,
`poses.sdf`) and `config_sha256` are byte-identical to a `d5b2561` binary on
`3ptb` and `1stp` for the defaults, for `--search-strategy lga --optimizer
opt01`, and for `--rmsd-metric symmetry --refine-direct minimize
--refine-top-k 2` (seed 5, `--mc-steps 40`, 2 threads). New coverage:
`crates/fd-cli/tests/search_opt_ins.rs` (exit-2 rejections, provenance, steering,
artifact change and rerun determinism for Halton and `--precondition diagonal`
under `mc`/`lga`/`csa` at `--local-evals 8`, a two-seed run with all three
opt-ins, and restraint penalties kept out of reported scores),
`ferrum_reference.rs` (S1 components and finite differences) and
`ferrum_score.rs` (`ferrum-s1`). The new test targets also pass in a debug
build. The S1 finite-difference oracle error over every ligand coordinate,
eight jittered poses and two partners per saturation row is 1.5e-9 for the
interaction terms and 1.1e-8 for the S1 total (bound 1e-6); numerical parity
with the EFF Python reference is unverified (no reference environment was
available). Relative Markdown links and `#fragment` anchors across all tracked
`.md` files were checked with a script.

## 4. CPU vs GPU validation

The Ubuntu Rust workflow runs one CPU reference job on push and pull request,
with a 30-minute job limit. It installs Rust 1.100.1 with rustfmt and Clippy
into an isolated Rustup home. No compatibility compiler runs. The same job also
checks the release installer and notices tooling by syntax validation and
`tools/release` test discovery, while the package comparison stays manual or
tag-only.
[Rust CI](../.github/workflows/ci.yml)

The host gate on 1.100.1 covers formatting, strict Clippy, locked offline
workspace tests and the FD-009 and search-policy example tests. It also builds
the internal release archive, runs its driver-free smoke, cross-reads Parquet
output with PyArrow and runs CLI smoke checks. Hosted runs of this
single-compiler job passed on main from #290 through #298 on 2026-12-14, and the
#298 main `reference` job took 374 s against the 30-minute limit.
[Post-Wave 4 ledger](handoffs/2026-12-13/integration-queue-drain.md#post-wave-4-main-evidence-2026-12-14)
Results recorded with Rust 1.85.1 keep their original scope and do not qualify
the 1.100.1 binary.

**Host compiler replay caveat (2026-12-14).** A controlled observation on the
same source `6fbdbfc` ran 1stp with seed 42 twice per host compiler. The
repeats matched within each compiler, time excluded. Rust 1.85.1 gave 420627
evaluations and top candidate 3802. Rust 1.100.1 gave 418209 evaluations and
top candidate 3406. 49 of the first 80 matched cube-root inputs differed by one
or two ULP in output, and no sole cause was established. Replay needs matched
host compilers. This caveat establishes no portable
numerical or replay equivalence, changes no default and completes no FD-013
gate. Release qualification remains open.

The local commands below correspond to the host checks on the pinned
toolchain.

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --locked --offline -- -D warnings
cargo test --workspace --locked --offline
cargo test -p fd-cuda --example fd009_optimizer_bench --locked --offline
cargo test -p fd-cli --example search_policy_bench --locked --offline
cargo build --release --locked --offline -p fd-cli
cargo run -p fd-cli --locked --offline -- status
cargo run -p fd-cli --locked --offline -- --help
```

The CR-08 example test is an additional local check outside the CI steps.

```bash
cargo test -p fd-cuda --example cr08_rust_vs_cpp_bench --locked --offline
```

The two Python policy jobs have five-minute limits and trigger for changes to
each tool, its tests or its workflow. They check syntax and dependency-free
unit tests. [Preparation policy](../.github/workflows/preparation-policy.yml),
[Benchmark policy](../.github/workflows/benchmark-policy.yml)

```bash
python3 -m py_compile tools/meeko_offline.py benchmarks/compare_engines.py
python3 -m unittest discover -s tools/tests -v
python3 -m unittest discover -s benchmarks/tests -v
```

Run the explicit GPU lane outside CPU CI on an assigned NVIDIA GPU. The
recorded device is one RTX PRO 6000 Blackwell Max-Q (CC 12.0) with driver
`580.178.04` and CUDA Driver API version `13000`.

```bash
cargo test -p fd-cuda --locked --offline -- --include-ignored --test-threads=1 --nocapture
cargo test -p fd-cli --test dock_real_pdb --test screen_cli --locked --offline -- \
  --ignored --test-threads=1 --skip live_two_device_screen_preserves_task_identity
```

With at least two assigned visible ordinals, run the two-device integration
test and record task identity and device assignments.

```bash
cargo test -p fd-cli --test screen_cli --locked --offline -- \
  live_two_device_screen_preserves_task_identity --ignored --test-threads=1
```

Record GPU model, driver, CUDA/compiler, PTX provenance, precision, math flags,
workload, warm-up, synchronization/timing boundaries and a profile. Exercise
live capacity, invalid-handle and non-finite output checks. Compare quality
at fixed wall time and time at matched pose quality against pinned baselines.

## 5. License, Provenance, and Dependency Notices

- **Workspace dependencies.** The root lockfile covers multiple platforms.
  For the rehearsal based on `b2c0965`, Cargo metadata filtered to Linux
  x86-64 resolved 53 external crates across the workspace, including Arrow,
  Parquet and Zstandard dependencies. The package inventory recorded each
  name, version, declared license and source, and included 108 cached
  license and notice texts. Derive the notice requirements from the actual
  target artifact and verify upstream texts when a cached crate omits them,
  as FlatBuffers 25.12.19 did in that rehearsal.
  [Package notice](../tools/release/NOTICE.txt)
- **Project license.** FerrumDock-owned code is Apache-2.0. The workspace sets
  `publish = false`. Verify applicable third-party notices against the exact
  artifact and its target-specific dependency graph before public distribution.
  Third-party code and data carry their own terms.
  [License](../LICENSE) · [D-015 decision record](open-decisions.md#d-015--q-019-resolution)
- **Bundled PTX.** Finalize the applicable cuda-rust and cuda-oxide notices
  from the pinned upstream sources for the actual bundled PTX before public
  distribution. The root Apache-2.0 license covers FerrumDock-owned kernel
  source; it does not settle the separate review of NVIDIA libdevice routines
  linked into the PTX or Rust toolchain components (device core and host std).
  Both are recorded as open packaging blockers. Archive smoke checks the
  pinned cuda-rust root LICENSE and the three bytemuck texts, rejecting changed
  text even when an archive's own checksums are regenerated. New archives
  carry the isolated device Cargo.lock and tie its crate inventory, upstream
  pin, libdevice digest and device Rust version to the PTX manifest. The
  inventory is not a list of linked runtime code. This is not publisher
  authentication or notice clearance. [Third-party notices](third-party-notices.md)
- **Embedded rotamer data.** The Richardson Lab Top8000 tables retain
  CC BY 4.0 and are excluded from FerrumDock's Apache-2.0 grant. Carry the
  attribution, upstream license, upstream README and input checksums in
  release archives. [Third-party notices](third-party-notices.md)
- **Artwork.** Open: `docs/assets/ferrumdock-banner.jpg` has unrecorded
  authorship and license (audit 2026-12-10). Confirm them before including it
  in a public source distribution. [Asset provenance](assets/PROVENANCE.md)
- **Dependency inventory.** The 2026-12-22 audit recorded 60 external host
  crates in Linux x86-64 Cargo metadata (`tiny-keccak` is CC0-1.0); this count
  excludes the device lock. The bundled PTX digest and notice texts have
  separate checks. Open FD-013 gates include per-file cuda-rust/cuda-oxide
  notices, the isolated device-lock packages, libdevice and Rust toolchain
  notices, banner rights, a clean-machine rehearsal on a second host, and
  reproducibility CI evidence.
- **Upstream source provenance:**
  - AutoDock Vina (`bb64e5e26b520569a86360d69248069b5e665b3f`): PDBQT field offsets, XS radii, pair-potential equations, and rotational reporting weight `0.05846` are independently implemented from documented equations and checked against pinned reference values; no upstream docking engine code was copied.
  - GNINA (`0002d8b59bbc62aa1d1ff165cacc79e76b0d4452`) & Uni-Dock (`ebde3b4a22c8b2c7b26e523cc15109aab815be21`): comparator anchors only.
- **Benchmark fixture provenance:**
  - `fixtures/pdb_complexes/` (`10gs`, `3ptb`, `1stp`, `1hsg`) are derived from RCSB PDB / Chemical Component Dictionary entries (CC0 1.0) prepared with pinned `rdkit 2026.9.3` + `meeko 0.8.0` and verified by SHA-256 checksums in [fixtures/pdb_complexes/manifest.json](../fixtures/pdb_complexes/manifest.json).

## 6. Pre-Release Verification & Artifact Integrity Gates

Before tagging or distributing any milestone build:

1. **Schema & version checks:**
   - Verify prepared input schema (`fdmol-v1`), typing policy (`vina-xs-bb64e5e-v1`), and run manifest schema (`fd-dock-run-v1`) reject unknown versions explicitly.
2. **Backend honesty checks:**
   - `ferrumdock dock --backend cuda --device-ordinal 9999 ...` (or missing CUDA driver) fails explicitly with exit code 1 (`CPU fallback is disabled`) without creating output files.
   - `ferrumdock dock --out ...` reports an unknown option with a `--out-dir` hint, exits 2, and creates no files.
3. **Output integrity checks:**
   - Existing run directories are protected unless `--overwrite` is supplied.
   - `poses.pdbqt`, `poses.sdf`, and `scores.tsv` are staged atomically and checksummed before writing `manifest.json` as the completion marker.
   - Check Linux `O_NOFOLLOW | O_NONBLOCK` regular-file reads and `/proc/self/fd` containment on preparation paths, `0o700` scratch and `0o600` file-backed `Stdio`, and `(dev, ino)`-checked no-clobber hard-link publication and rollback.
   - Verify finite classical scores and both score components in direct-refinement output; confirm the removed external `rescore` command is rejected.
   - Atom order, PDBQT serials, SDF authoritative bond orders, and score breakdown separation (`intermolecular`, `intramolecular`, `intramolecular_reference`, `box_penalty`, `reported_score`) are verified by `crates/fd-cli/tests/dock_real_pdb.rs`.
4. **Release note requirements:**
   - Disclose exact commit hash, toolchain, tested platform(s), supported chemical subset, known limitations, and unexecuted GPU/benchmark gates.
