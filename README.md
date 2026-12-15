![FerrumDock](docs/assets/ferrumdock-banner.jpg)

# FerrumDock

**Experimental empirical molecular docking for Linux x86-64 CPUs and NVIDIA GPUs.**

FerrumDock docks flexible small molecules against rigid protein receptor
structures. Its Rust CLI scores and minimizes prepared poses, docks individual
complexes, and screens task manifests. Vina and Vinardo are the standard
search objectives.
The CUDA backend uses bundled Rust-authored PTX. Run manifests
record the resolved search path and, for CUDA, kernel provenance.
[CLI and artifacts](docs/cli-and-artifacts.md)

## Installation

The Linux x86-64 package contains a native executable, checksums, build
provenance, a kernel manifest, and notices. The packaging workflow builds
and checks reproducibility and uploads an internal artifact on private
repository runs. With an authorized archive and its trusted SHA-256, use
`tools/release/install.sh` to install under `~/.local/bin`, or extract and run
the executable directly. The binary runs CPU workflows without an NVIDIA
driver and needs no CUDA Toolkit or Python for native workflows.
[Install and package instructions](docs/install.md) · [Packaging workflow](.github/workflows/release.yml)

FerrumDock-owned code is Apache-2.0. Public distribution is pending FD-013
qualification, final notices for bundled PTX and cuda-oxide, banner
redistribution provenance, and attribution and supporting notices for the
embedded CC BY 4.0 Richardson Lab rotamer data.
[License](LICENSE) · [Third-party notices](docs/third-party-notices.md) · [Release checklist](docs/release-checklist.md)

## Quick start

Build from the repository root using Rust **1.100.1**, a linker and a C compiler
for Zstandard. These compilers are for developer builds. The
packaged executable needs none. Provision the pinned host dependencies once on
the build host.

```bash
cargo fetch --locked --target x86_64-unknown-linux-gnu
cargo build --release --locked --offline -p fd-cli
fd=./target/release/ferrumdock
fixture=fixtures/pdb_complexes/3ptb
out=$(mktemp -d)

"$fd" --help
"$fd" status
"$fd" doctor --backend cpu
"$fd" inspect-pdbqt examples/atom-records.pdbqt
"$fd" inspect-input "$fixture/receptor.pdbqt" --format pdbqt
"$fd" score-complex --receptor "$fixture/receptor.fdmol" \
  --ligand "$fixture/ligand.fdmol" --scoring vinardo
"$fd" dock --receptor "$fixture/receptor.fdmol" \
  --ligand "$fixture/ligand.fdmol" --box-json "$fixture/box.json" \
  --backend cpu --scoring vina --seed 42 \
  --exhaustiveness 2 --mc-steps 4 --local-evals 64 --num-modes 3 \
  --out-dir "$out/3ptb"
```

Use the default search budgets for CPU docking with direct refinement, or run
eight seeds on one GPU with the same prepared inputs.

```bash
# Default DOF-scaled search budgets (auto) on 8 CPU threads with direct refinement
"$fd" dock --receptor "$fixture/receptor.fdmol" \
  --ligand "$fixture/ligand.fdmol" --box-json "$fixture/box.json" \
  --backend cpu --cpu-threads 8 --refine-direct minimize --out-dir "$out/3ptb-cpu"

# Eight seeds on one GPU, sharing the receptor grid
"$fd" dock --receptor "$fixture/receptor.fdmol" \
  --ligand "$fixture/ligand.fdmol" --box-json "$fixture/box.json" \
  --backend cuda --num-seeds 8 --out-dir "$out/3ptb-cuda"
```

`dock` writes `poses.pdbqt`, `poses.sdf`, `scores.tsv`, and `manifest.json`.
CUDA requires a compatible NVIDIA GPU and driver. The driver JIT-compiles
the bundled `sm_75` PTX at runtime. An unavailable CUDA backend fails
explicitly. On an assigned GPU, use `ferrumdock doctor --backend cuda --smoke`
to check module loading and run a numerical smoke test. Single-seed docking
can also write a preview Parquet dataset with `--parquet-dir NEW_DIR`. Canonical
`fd-result-v1` is opt-in on Linux with `--result-schema v1`. Single-seed canonical `dock`
accepts CPU or CUDA, while canonical multi-seed `dock` and `screen` are CPU only. See
[Wave 2 results](#wave-2-results-2026-12-13). FerrumScore was retired on
2026-12-14 and its code, including S0, S1 and S2, was removed. Reading a
preview-2 dataset now fails closed. Preview-1 and `fd-result-v1` datasets
are retained, and the default search is unchanged.
[Result dataset](docs/result-dataset.md) · [CLI and artifacts](docs/cli-and-artifacts.md) · [CUDA kernels](kernels/README.md)

## CLI commands

| Command | Purpose |
| --- | --- |
| `status`, `doctor` | List implemented capabilities or diagnose the runtime and optionally smoke-test CUDA. |
| `inspect-input`, `inspect-pdbqt`, `inspect-prepared`, `atom-types` | Inspect raw records, validate the prepared molecule contract, or list atom types. |
| `prepare-input`, `conformers`, `receptor-sidechains` | Validate preparation adapter outputs, sample prepared ligand torsions, or generate fixed-backbone receptor members. |
| `score-complex`, `score-pair`, `minimize` | Score a molecular pose or typed atom pair, or run local minimization. The opt-in `score-complex --native` prototype accepts a restricted raw input pair. |
| `dock`, `screen` | Dock prepared complexes or screen a JSON task manifest. |
| `inspect-results`, `validate-results`, `export` | Inspect, validate, or export stored preview or canonical results. See the table below. |
| `plan`, `demo` | Print a dry-run docking configuration or run a synthetic optimizer demonstration. |

Use `ferrumdock --help` and command help for the current options. Use
`--cpu-threads` to set the host thread budget.

| Command | Preview dataset | Canonical `fd-result-v1` dataset |
| --- | --- | --- |
| `inspect-results DATASET_DIR` | Summarizes the stored dataset. | Summarizes canonical `dock` and `screen` datasets. |
| `validate-results DATASET_DIR` | Validates the stored dataset. | Validates canonical `dock` and `screen` datasets. |
| `export DATASET_DIR --out NEW_PATH [--top-k N]` | Writes `.sdf`, `.pdbqt` or `.tsv`. | Writes `.tsv` only, for one chunk of `dock` tasks. `--top-k` applies per task. Canonical screen datasets cannot be exported. |

## Docking and screening

- **Search.** The default prepared-complex search uses Monte Carlo with random
  starts and DOF-scaled effort. CPU and host-controlled CUDA also expose LGA
  and CSA. The CUDA CLI supports resident MC and opt-in resident CSA and LGA
  for prepared-complex `dock` on 64-bit Linux. For native CSA or LGA use
  `--backend cuda --init-sampler halton --rmsd-metric direct` with the matching
  `--search-strategy` and `--resident-csa` or `--resident-lga`. These two paths
  use Vina or Vinardo grids and the `opt00` local optimizer.
  [CUDA population search](docs/cli-and-artifacts.md#population-diversity-on-cuda)
- **Pockets and receptor members.** CPU `dock --pocket-set` distributes a
  declared start budget across explicit boxes, searches with Vina Monte Carlo,
  and ranks retained poses using a common reference objective (MP-1).
  Equal allocation remains the default. Opt in with
  `--pocket-start-allocation primary-weighted:ID` to give a known pocket
  more starts within the same total budget.
  `receptor-sidechains` generates
  fixed-backbone prepared receptor members from Richardson Lab rotamers
  (SC-0). Ensemble docking searches supplied receptor and ligand members.
  In the matched-trajectory audit, reallocating starts to the primary
  pocket recovered the missed hit for 1STP seed 45. The panel-wide contribution
  of this mechanism remains unmeasured. Across all 20 replay seeds on 1STP,
  primary weighting recovered 12/20 top-1 hits within 2 Å versus 10/20
  for equal allocation. The replay is inconclusive for a policy change
  because it covers one target with a crystal-derived primary pocket and
  realized evaluation counts differed. [20-seed replay](benchmarks/results/pocket_start_allocation_2026-12-09/README.md)
  [Pocket allocation audit](https://github.com/eightmm/FerrumDock/pull/141) · [Multi-pocket docking](docs/cli-and-artifacts.md#multi-pocket-dock-on-prepared-inputs) · [Receptor members](crates/fd-cli/src/receptor_sidechains.rs)
- **Scoring and refinement.** Fixed-pose Vina and Vinardo support direct and
  grid evaluation on CPU and CUDA. AD4 supports direct scoring on both
  backends, imported AutoGrid maps via a CPU scoring command and CUDA Rust
  APIs, and native analytic-grid CUDA minimization with opt00. Experimental
  single-seed AD4 docking (`dock --scoring ad4`, grid host MC with opt00, CPU or
  CUDA, CPU FP64 replay) is available; AD4 screening, multi-seed and resident
  search remain open. After Vina or Vinardo search,
  `--refine-direct rescore|minimize` runs CPU direct refinement.
  [AD4 evidence](docs/workstreams/22-native-ad4-cuda.md)
- **Native preparation prototype.** `score-complex --native` prepares and
  scores a restricted 3D SDF and explicit-H single-residue glycine PDB in
  memory, using CPU direct Vina or Vinardo. Docking and screening use prepared
  inputs. [Native preparation contract](docs/workstreams/29f-native-preparation-pipeline.md#c1-cpu-direct-prototype)
- **Screening.** `screen` reuses receptor grids and groups compatible CUDA
  tasks. Live resident MC checks covered mixed-width parity and preserved
  terminal ledgers through device-budget splits and the final partial batch.
  Admission accounts for measured retained ticket bytes. Eligible jobs can use two
  bounded artifact writers in fresh single-device Linux CUDA runs.
  On Linux, `screen --resume` starts a journaled run or recovers a matching run
  at task boundaries. `--shard-index` and `--shard-count` select independent
  shards. `screen --merge-shards` verifies completed shards and publishes a
  manifest-ordered ledger.
  [Resident mixed-ligand checks](https://github.com/eightmm/FerrumDock/pull/130) ·
  [Output workers](docs/output-worker.md) · [Resumable screening](docs/cli-and-artifacts.md#resumable-screening-and-independent-slurm-shards)
- **Research search.** The CPU FP64 `search_policy_bench` example includes
  RE-BH R2 steric Hamiltonian exchange and a no-swap control, with a shared
  reference local-solve reserve. The Panel v2 results below predate R2.
  [R2 evaluation protocol](docs/cli-and-artifacts.md#steric-replica-exchange-benchmark)

## Experimental cooperative search on CPU

For one prepared Vina pair, pocket and seed, select
`--policy-preset steric-cooperative-v1 --search-evaluation-budget 32768`.
The preset uses 16 opt00 walkers. Candidates from softened objectives
must pass hard-reference minimization and geometry checks before ranking.
Independent MC remains the default. See the
[paired CPU results](benchmarks/results/steric_cooperative_cpu_2026-12-15/RESULTS.md)
for timing, accuracy and pose diversity on 82 development targets.

For a GPU control, use independent MC on one prepared Vina pair with one
seed and `--backend cuda --resident-mc --optimizer opt00 --search-evaluation-budget 32768`.
This caps the total search work across chains. The proposal limit can end
the search sooner, so compare the actual evaluation counts as well.
See [counted search budgets](docs/workstreams/04-search-effort-accounting.md)
for the supported CPU and CUDA options.

## Results through #298, 2026-12-14

After Wave 4, main took 21 merges through `fb1cb16d` (#298, merged at 2026-12-14T21:54:08Z),
including the nine Wave 5 features. At #298 the workspace tests gave 1521 passed, 0 failed and 86
ignored on the pinned host Rust 1.100.1. Python tools passed 45 tests, benchmark totals were 395
including 4 environment skips that passed when rerun individually, and the two standard
single-device lanes passed 222 tests. Pre-merge and post-merge CPU, GPU and hosted CI checks passed.

- FerrumScore S0, S1 and S2 code was retired in #289, and the counts fell only for that deleted
  behavior. #293 restored the missing PB2 aggregate ion metadata without changing preparation
  results. No default changed.
- `prepared-library build|inspect|verify` is experimental. `build` runs bounded
  `--prepare-workers N` CPU threads, one by default, and writes rows in source order. Plain
  `inspect` opens the directory and manifest, `inspect --row` checks one shard and `verify` checks
  all shards. It has no resume or screen intake.
- A same-source replay observation gave different results under Rust 1.85.1 and 1.100.1. Use matched
  compilers for replay.
- These results make no claim of all PB2 targets, AD4 screening, dual-device coverage, GPU speedup
  or release. CR-06 reproduction on RTX 4070 Ti SUPER and the two-device integration test remain
  BLOCKED. Draft #263 is blocked by unchecked indexing.

[Ledger through #298 at `fb1cb16d`](docs/handoffs/2026-12-13/integration-queue-drain.md#post-wave-4-main-evidence-2026-12-14)

## Wave 4 results, 2026-12-14

This Wave 4 record is historical. The results through #298 above supersede its counts and open
items.

Wave 4 merged 26 PRs, ending at accepted main `acd814a6` (#270, merged at 2026-12-14T13:24:32Z),
with all checks finished by 2026-12-14T13:33:35Z. Across the 26 merges the workspace tests went
from 1387 to 1541 passed with 104 ignored, and the 3 FD-009 optimizer example tests passed
separately at each merge. Python tools passed 45 tests. Benchmark totals went from 262 to 376,
including 4 environment skips that passed when rerun individually with NumPy. Both single-device
lanes passed 259 tests in total at each merge. Pre-merge and post-merge CPU, GPU and hosted CI
checks passed. CPU CI alone is insufficient for GPU claims.

- No default changed except the approved PB2 `--native-prep` change, which now rejects hetero
  records by default with explicit bounded policies only. Spectator cleanup remains disabled.
- Raw PB2 preparation on CPU at #270 over 308 IDs passed all stages for 44/308 in strict mode and
  51/308 with opt-in selected omission. This is not docking success.
- These results make no claim of AD4 compatibility, metal qualification, performance, GPU
  portability or release. CR-06 reproduction on RTX 4070 Ti SUPER and the two-device integration
  test remain BLOCKED. #263 is blocked and 9 other drafts are deferred to Wave 5. The candidate CLI
  `status` and `--help` update is pending and is not part of #270.

[Wave 4 ledger](docs/handoffs/2026-12-13/integration-queue-drain.md#wave-4-main-evidence-2026-12-14)

## Wave 3 results, 2026-12-14

This Wave 3 record is historical. The Wave 4 results above supersede its counts.

At the checkpoint ending 2026-12-14T02:37:13Z, Wave 3 had merged 13 PRs on top of the #211
baseline, ending at `59d571c6c4` (#194, merged at 2026-12-14T02:14:25Z). Workspace tests went from
1342 to 1387 passed, and 37 PRs were open. The coordinating session reported that each updated head
and its identical merge tree passed the pinned CPU, Python and single-device GPU gates with zero
failures.

- FP64 shared bonded, torsion and planarity analytics, fixed-atom `opt00`, the conformer-relative
  `GeometryModel` and the FP64 two-sidechain joint oracle are library code. The one-sidechain CLI
  records rejected work.
- CPU Vina automatic pockets are explicit. `steric-cooperative-v1` is a CPU library reference only.
  `opt00` stays the default and no default changed.
- PB2 validity, paired receipt analysis, failure and engine effort, and opt-in durable journal
  resume landed. [PB2 runner](benchmarks/posebusters_v2/README.md#opt-in-durable-resume)
- CR-06 reproduction on RTX 4070 Ti SUPER and the multi-device run remain BLOCKED. These results
  make no claim about performance, GPU portability, all PB2 targets, real corpus validation, a Rust
  upgrade or release.

[Wave 3 ledger](docs/handoffs/2026-12-13/integration-queue-drain.md#wave-3-main-evidence-2026-12-14)

## Wave 0 checks, 2026-12-13

The coordinating session reported that five revisions from `b64559ef` through
#281 merged main `29facd4` passed the pinned Rust 1.85.1 CPU commands, the
Python checks and both single-device commands on an assigned Blackwell GPU.
CR-06 on RTX 4070 Ti SUPER and a new multi-device run are BLOCKED. The ledger
lists the revisions, counts and the timing of the Python recheck.
[Wave 0 ledger](docs/handoffs/2026-12-13/integration-queue-drain.md#wave-0-main-evidence-2026-12-13)

## Wave 1 results, 2026-12-13

Eight PRs merged, ending at `1c72538` (#218). The coordinating session reported that each
candidate and merged revision passed the Wave 0 command list, with CR-06 run on the assigned
Blackwell GPU only.

- Status and help evidence is corrected (#280), pose geometry references are validated (#272)
  and CR-06 has more diagnostics (#215).
- A bounded contact check (#267) and a heavy-atom contact fingerprint (#228) are available as
  library code.
- At this checkpoint, `--search-evaluation-budget` applied only to single-pair, single-seed
  CPU Vina/Vinardo MC `dock`. It limited search work, counted direct work separately and
  rejected `--parquet-dir` (#239,
  [WS04](docs/workstreams/04-search-effort-accounting.md)).
- Partial automatic ragged packing applies to single-device CUDA `screen` with host-controlled MC
  and the default local solver. It packs an eligible mixed subset only when the planned group
  count drops (#235,
  [WS05](docs/workstreams/05-resident-heterogeneous-gpu.md#mixed-compatible-subset-in-automatic-host-ragged-packing)).
- Canonical one-chunk `dock` datasets export to TSV (#218).

At the Wave 1 snapshot, the canonical producer was single-seed `dock` only, canonical datasets
had no screen, SDF or PDBQT export, and the search quota excluded direct refinement work. Wave 2
later added multi-seed `dock` and `screen` producers. CR-06 on RTX 4070 Ti SUPER and a new
multi-GPU run were BLOCKED. The ledger recorded holds on #237 until #209 landed, on #217 and on
#211. No throughput, physical validation or release claim followed from these checks.
[Wave 1 ledger](docs/handoffs/2026-12-13/integration-queue-drain.md#wave-1-main-evidence-2026-12-13)

## Wave 2 results, 2026-12-13

At the end of Wave 2, 19:50:46 UTC, after main CI run `49153744986` passed, six PRs had merged,
ending at `c2ff54cbf4` (#211). The counts here are historical. 50 implementation PRs were open
after #211. #211 adds the opt-in `screen --policy-preset resident-wide@1` CUDA preset and changes
no default. The pinned CPU, Python and assigned GPU 0 gates passed for the candidate and the merged
main with zero failures. CR-06 on RTX 4070 Ti SUPER and the multi-GPU rerun remain BLOCKED.
[End-of-wave ledger](docs/handoffs/2026-12-13/integration-queue-drain.md#end-of-wave-main-evidence-at-195046-utc)

Earlier, at the 2026-12-13 18:31 UTC snapshot, after the #266 post-merge run, 51 implementation PRs were
open. Wave 2 had merged #217, #273, #221, #240 and #266, ending at `eb1022badb`.
[Wave 2 ledger](docs/handoffs/2026-12-13/integration-queue-drain.md#wave-2-main-evidence-2026-12-13)

- `--result-schema v1` requires `--parquet-dir` and is opt-in on Linux. Preview stays the default.
  v1 rejects minimize.
- `dock --result-schema v1` covers single-seed runs and CPU independent MC multi-seed runs
  (`--seeds` or `--num-seeds`) with Vina or Vinardo and `--refine-direct none` or `rescore`
  (#221). Multi-seed runs exclude `--refine-top-k`, `--restraints-json` and `--precondition`.
- `screen --result-schema v1` covers unsharded CPU Vina or Vinardo independent MC with an explicit
  `--refine-direct rescore` (#240). It rejects `--refine-top-k`.
- `screen --resume --result-schema v1 --parquet-dir NEW_DIR` resumes from a sealed canonical
  journal (#266). Crash tests cover named checkpoints only.
- Direct finalization is shared (#217, #273). The geometry check runs only after a performed
  refinement, so `dock --refine-direct none` has no final geometry check, as `status` and
  [Result dataset](docs/result-dataset.md) state.
- `screen --backend cuda --policy-preset resident-wide@1` uses 256 implicit chains and explicit
  flags override it (#211, merged at 19:31:27 UTC). `dock` already accepted this preset. `opt00` stays pinned up to 256 ligand DOF, and a larger ligand needs an
  explicit `--optimizer opt01`. No default changes.

The ledger records the Rust 1.85.1 CPU, Python and single-device GPU results and their limits.
The #266 post-merge results matched its candidate, including the 4 separate NumPy tests, and main
CI run `49145850817` succeeded at 18:31:24 UTC.
CR-06 on RTX 4070 Ti SUPER and a multi-GPU rerun were BLOCKED.

## Measured search and pose recovery

The consolidated results cover optimizer and batch performance, screening
memory and publication, scorer parity and release qualification. They
also record the MC manifest correction and the Linux journal-lock test fix.
[Consolidated results](docs/results-summary-2026-12-08.md)

Panel v2 measured CPU search on prepared holo self-redocking targets in
native boxes at runtime revision `fd7fed5`. The protocol used a 32,768
evaluation cap, 16 starts, and 30 seeds per arm and target. The endpoint is
top-1 direct receptor-frame RMSD ≤ 2.0 Å, averaged across seeds per target
with failures retained in the denominator. Brackets give target bootstrap
95% confidence intervals. The CPU search-only comparison used no common
final reference refinement reserve.
[Results summary](benchmarks/results/search_policy_rebh_2026-12-07/RESULTS_SUMMARY.md) · [Dev analysis](benchmarks/results/search_policy_rebh_2026-12-07/stage_e_panel_v2_dev_analysis.md) · [Held-out analysis](benchmarks/results/search_policy_rebh_2026-12-07/stage_e_panel_v2_heldout_confirmatory.md)

| CPU arm | Dev (82 targets) | Held out (39 targets) |
| --- | ---: | ---: |
| MC | 32.89% [25.73%, 40.20%] | 33.59% [23.42%, 44.70%] |
| LGA | 31.75% [24.47%, 39.39%] | 36.92% [26.75%, 47.78%] |
| CSA | 33.58% [26.14%, 41.18%] | 36.58% [26.15%, 47.61%] |
| RE-BH no swap | 31.99% [24.88%, 39.23%] | 33.93% [23.76%, 45.13%] |
| RE-BH swap | 31.79% [24.76%, 38.98%] | 34.53% [24.27%, 45.81%] |

On the 82-target development split, matched-evaluation CUDA resident MC
reached 29.92% [23.05%, 36.99%] direct top-1, 2.97 percentage points below CPU
MC, with 31,865 mean evaluations versus 32,765 on CPU. The **10.79× batch
and 29.86× search** timing ratios are indicative under concurrent node load.
Each GPU job had four host CPUs contributing to grid
construction in batch wall time. The CPU baseline requested one CPU and used
one grid thread per task. The search interval starts after grid construction.
Actual task affinity and the effect of shared-node contention were unrecorded.
The higher-budget CUDA arm reached 54.39% [44.55%, 63.94%] with 381,024 mean
evaluations versus 32,765 for CPU MC. Its 2.54× batch and 2.95× search ratios
compare different amounts of work. The held-out split ran on CPU only.
[CUDA timings and baseline caveats](benchmarks/results/search_policy_rebh_2026-12-07/RESULTS_SUMMARY.md#3-cuda-gpu-docking--direct-ferrum-s0)

Paired CLI runs of small-cohort CUDA OPT02 reported exact output parity and
1.71–1.86× and 1.82–1.83× speedups on two measured GPUs.
[OPT02 measurements](https://github.com/eightmm/FerrumDock/pull/124)

Panel v2 CUDA CSA and LGA used host controllers with batched CUDA local
optimization. In a separate 24-target development test, native CUDA LGA was
slower than host-controlled CUDA LGA on both devices and remains opt-in.
Its paired direct top-1 difference was −1.88 percentage points (pointwise
95% CI [−4.79, +0.63]). The subsequent four-target archive-update pilot
reduced native LGA time on both tested GPUs. Host-controlled CUDA LGA
remained faster. Matched-quality validation remains a promotion gate.
[G04 verification](docs/workstreams/24-native-population-search-and-ensemble.md#g04-verification-2026-12-07) · [Archive-update pilot](docs/workstreams/24-native-population-search-and-ensemble.md#g04-archive-update-pilot-2026-12-08)

### External development baselines

Vina and FerrumDock were measured on the same prepared structures and
receptor-frame boxes. The AutoDock-GPU stage reused those results and ran
on the same 24 frozen development targets with ten shared seeds per target
and setting, using covering AD4 grids. A hit is direct receptor-frame heavy-atom RMSD ≤ 2 Å
for the first pose or any of up to nine returned poses. Median end-to-end
time covers each prepared-input command from launch to exit. CUDA sweep
settings give the number of proposals per chain.

| Engine | Setting | Top-1 hits | Top-9 hits | Failures | Median command time |
| --- | --- | ---: | ---: | ---: | ---: |
| Vina 1.2.7 CPU | Exhaustiveness 2 | 113/240 | 140/240 | 0 | 6.1241 s |
| Vina 1.2.7 CPU | Exhaustiveness 8 | 124/240 | 160/240 | 21 | 22.7740 s |
| FerrumDock CPU MC | 4 chains | 46/240 | 55/240 | 0 | 0.8659 s |
| FerrumDock CPU MC | 16 chains | 79/240 | 94/240 | 0 | 1.1165 s |
| FerrumDock CUDA resident MC | 4 chains | 43/240 | 43/240 | 0 | 0.7713 s |
| FerrumDock CUDA resident MC | 16 chains | 78/240 | 86/240 | 0 | 0.7239 s |
| FerrumDock CUDA resident MC | 32 chains × 15 proposals | 96/240 | 100/240 | 0 | 0.6766 s |
| FerrumDock CUDA resident MC | 64 chains × 15 proposals | 103/240 | 117/240 | 0 | 0.6796 s |
| FerrumDock CUDA resident MC | 128 chains × 15 proposals | 112/240 | 133/240 | 0 | 0.6985 s |
| FerrumDock CUDA resident MC | 128 chains × 30 proposals | 120/240 | 147/240 | 0 | 0.9364 s |
| AutoDock-GPU 1.6 (AD4) | 4 LGA runs | 56/240 | 68/240 | 0 | 0.4204 s |
| AutoDock-GPU 1.6 (AD4) | 16 LGA runs | 78/240 | 104/240 | 0 | 0.4227 s |

Every attempt counts toward the hit-rate denominator, including 21
150-second timeouts at Vina exhaustiveness 8. Vina used one CPU thread.
FerrumDock used one pinned host CPU per command and one GPU for each CUDA
task. The fresh RTX 5070 Ti sweep ran with memory instrumentation, up to two
concurrent GPU slots, and uneven first-command JIT exposure across settings.
The engines used different search budgets. The full-run command medians
describe those operating points. The later deadline control appears below.
GNINA and Uni-Dock were absent from the benchmark environment.
Broader external qualification remains open.
[External benchmark results and protocol](benchmarks/results/external_comparator_2026-12-08/RESULTS.md) · [Historical four-complex Vina comparison](benchmarks/fd008_upstream_comparison.md)


AutoGrid enclosed the Vina box on every axis. It expanded at least one
axis for 18 of 24 targets, with center shifts ≤ 0.0005 Å per axis and
full-width increases ≤ 0.50 Å per axis. AutoDock-GPU command times use
prebuilt maps. Median map preparation took 7.2064 s per target, with one
map build reused across both settings and ten seeds. The four-run setting
can return at most four cluster representatives to the top-9 metric.
Cross-engine pose quality uses RMSD only. The engine-specific budgets and
timing boundaries leave matched-effort speedup against Vina or AutoDock-GPU
unestablished. [AutoDock-GPU results](benchmarks/results/autodock_gpu_comparator_2026-12-08/RESULTS.md) · [Per-target grid geometry and map timings](benchmarks/results/autodock_gpu_comparator_2026-12-08/RESULTS.md#autogrid-geometry-and-preprocessing)

At 128 chains and 30 proposals per chain, the separate medians were
0.441 s for search and 0.936 s for the full command. The exploratory setting
reused the development cohort used to select its chain count. Doubling proposals at 128 chains added
eight top-1 hits (+3.3 percentage points, paired target-cluster 95% CI
−0.8 to +8.7) and 14 top-9 hits (+5.8 points, +2.5 to +9.6).
All CUDA settings in that sweep fell below the full-run Vina
exhaustiveness-8 counts.
[CUDA budget sweep](benchmarks/results/cuda_budget_sweep_2026-12-09/RESULTS.md)

#### What the pose recovery diagnostics show

A shared finite local probe classified more FerrumDock misses as search-consistent
than scoring/ranking-consistent at 16 chains, while scoring/ranking-consistent
misses predominated for Vina exhaustiveness 8. At 128 chains × 30 proposals,
the CUDA counts were 23 and 83 of 120 misses, respectively. These labels
describe returned poses under the shared CPU FP64 direct Vina-form objective.
Minimizing those poses under that objective and reranking by its
intermolecular term moved top-1 from 120 to 119 hits. An RMSD oracle on the
native list found 132 top-3 and 147 top-9 hits.
[Full diagnosis](benchmarks/results/search_vs_scoring_full_2026-12-09/RESULTS.md) · [Frozen reranking](benchmarks/results/frozen_candidate_rerank_2026-12-09/RESULTS.md)

Of 93 top-9 misses, 73 lacked a near-native among the exposed feasible host
snapshots. A smaller final-only cutoff or larger rolling cap left hit counts
unchanged. Tightening both cutoffs left top-1 unchanged, moved top-3 to
130/240 and top-9 to 148/240. Retaining depth 16 or 22 gives same-bank oracle
bounds of 157/240 and 162/240, respectively.
[Candidate-diversity audit](benchmarks/results/candidate_diversity_audit_2026-12-09/RESULTS.md)

#### Fixed-work CUDA comparison at the Vina e8 deadline

The follow-up counted hits from commands that returned by 22.774 s, the
archived median for Vina exhaustiveness 8 on one CPU, including 21 timeouts.
Each CUDA shard used one RTX 5070 Ti and one pinned host CPU. The three CUDA
arms requested the same total number of proposals. Realized proposal counts
met the three-way 5% tolerance on 239/240 paired keys. The table lists
proposals per chain.

| Setting | Top-1 by deadline | Top-9 by deadline | Median CUDA command |
| --- | ---: | ---: | ---: |
| CUDA 256 chains × 15 proposals | 116/240 | 149/240 | 0.673 s |
| CUDA 64 chains × 60 proposals | 125/240 | 151/240 | 1.275 s |
| CUDA 128 chains × 30 proposals | 120/240 | 147/240 | 0.864 s |
| Archived Vina exhaustiveness 8 | 84/240 | 86/240 | — |

All CUDA commands returned by the deadline. Late commands and timeouts
count as misses. Paired target-cluster intervals against 128 × 30 include
zero for both metrics, so the experiment did not establish a winner among
CUDA settings. Over its full measured run, Vina returned 124/240 top-1
and 160/240 top-9 hits, compared with 125/240 and 151/240 for CUDA 64 × 60.
The deadline comparison leaves matched-effort speedup unestablished.
[Fixed-work comparison](benchmarks/results/snapshot_coverage_fixed_time_2026-12-09/RESULTS.md#fixed-work-outcomes-at-the-vina-e8-command-deadline)

Finer observation exposed eligible near-natives in 21 of the 73 misses
with no previously observed near-native. The remaining 52 had no finer hit. Rejected
non-best trials and local minimizer intermediates remain unobserved. Nine
cases showed a near-native current state at the original final boundary.
That supports testing opt-in admission from the existing final snapshot
without another kernel launch. A top-1 gain remains unmeasured.
[Snapshot coverage](benchmarks/results/snapshot_coverage_fixed_time_2026-12-09/RESULTS.md#snapshot-coverage)

## Architecture

| Path | Responsibility |
| --- | --- |
| [`crates/fd-core`](crates/fd-core) | Pose and torsion kinematics, fixed local charts, and the CPU geometry metric. |
| [`crates/fd-chem`](crates/fd-chem) | Input parsing, prepared chemistry and provenance, typing, and preparation adapters. |
| [`crates/fd-scoring`](crates/fd-scoring) | Direct and grid empirical scoring and analytic derivatives. |
| [`crates/fd-optim`](crates/fd-optim) | CPU optimizers, global search, candidate selection, and scheduling. |
| [`crates/fd-cuda`](crates/fd-cuda) | Driver and device ownership, kernel ABI, and checked host packing. |
| [`crates/fd-cli`](crates/fd-cli) | Commands, screening workers, manifests, and result artifacts. |
| [`kernels/`](kernels) | Rust-authored CUDA device kernels and bundled PTX. |
| [`tools/`](tools) | Optional standalone Python preparation with pinned RDKit and Meeko. |
| [`benchmarks/`](benchmarks) | Benchmark protocols, recorded runs, and an external-engine comparison harness. |

## Documentation map

| Topic | References |
| --- | --- |
| Run FerrumDock | [CLI and artifacts](docs/cli-and-artifacts.md) · [Prepared input](docs/prepared-input-spec.md) · [Raw preparation bridge](docs/raw-preparation-bridge.md) |
| Understand the engine | [Architecture](docs/architecture.md) · [Pose and search](docs/search-and-pose-spec.md) · [CUDA backend](docs/cuda-backend-spec.md) |
| Evaluate results | [Consolidated results](docs/results-summary-2026-12-08.md) · [Compatibility and validation](docs/compatibility-and-validation.md) · [Benchmark protocol](docs/benchmarks.md) · [Release checklist](docs/release-checklist.md) |
| Follow development | [Project charter](PROJECT.md) · [Implementation backlog](docs/implementation-backlog.md) · [Full documentation index](docs/README.md) |
