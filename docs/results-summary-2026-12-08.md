# FerrumDock results through December 9, 2026

## Current status and what to run

On merged main at `ec9189d`, FerrumDock provides experimental prepared-input
docking and screening on Linux x86_64 CPU and NVIDIA CUDA. Vina and Vinardo
workflows retain CPU reference scoring, host-controlled search and opt-in
resident CUDA search. Run the prepared 3PTB CPU quick start from the
repository root once the locked build dependencies are available. Use the
CUDA doctor command on an assigned GPU. The `status` footer still lists
CUDA AD4 grids and CUDA FerrumScore docking as open. The capability rows
give the implemented scope.
[CLI status source](../crates/fd-cli/src/main.rs) · [Build prerequisites](../README.md#quick-start) · [CLI and artifacts](cli-and-artifacts.md)

```sh
cargo build --release --locked --offline -p fd-cli
fd=./target/release/ferrumdock
fixture=fixtures/pdb_complexes/3ptb
out=$(mktemp -d)
"$fd" status
"$fd" doctor --backend cpu
"$fd" dock --receptor "$fixture/receptor.fdmol" \
  --ligand "$fixture/ligand.fdmol" --box-json "$fixture/box.json" \
  --backend cpu --scoring vina --seed 42 \
  --exhaustiveness 2 --mc-steps 4 --local-evals 64 --num-modes 3 \
  --out-dir "$out/3ptb"
# On an assigned NVIDIA GPU
"$fd" doctor --backend cuda --smoke
```

| Development setting | Command median | Top-1 by 22.774 s | Top-9 by 22.774 s |
| --- | ---: | ---: | ---: |
| CUDA 256 chains × 15 proposals | 0.673 s | 116/240 | 149/240 |
| CUDA 64 chains × 60 proposals | 1.275 s | 125/240 | 151/240 |
| CUDA 128 chains × 30 proposals | 0.864 s | 120/240 | 147/240 |
| Archived Vina 1.2.7 exhaustiveness 8 | 22.774 s | 84/240 | 86/240 |

Proposals are per chain. Hit counts use direct heavy-atom RMSD ≤ 2 Å and
include late commands and failures as misses. Each CUDA shard used one
RTX 5070 Ti and one pinned host CPU. The one-CPU Vina median includes 21
timeouts. The CUDA arms each requested 3,840 total proposals. On 239/240 paired
keys, the highest and lowest realized proposal counts differed by at most 5%
of the lowest count. Paired target-cluster 95% intervals
against 128 × 30 include zero for both metrics. Vina returned 124/240
top-1 and 160/240 top-9 over its full measured run. The deadline results
leave matched-effort speedup unestablished.
[Deadline control](../benchmarks/results/snapshot_coverage_fixed_time_2026-12-09/RESULTS.md#fixed-work-outcomes-at-the-vina-e8-command-deadline)

The two tracked issues below have merged fixes. #144 corrected MC manifest
accounting, and #145 guarded the Linux journal test flake. The historical
NFS journal-header limitation remains part of the release evidence. FD-013
qualification and representative external comparisons remain open.
[Merged fixes](#merged-fixes-and-december-9-follow-up) · [Release and comparator gates](#release-and-comparator-gates)

## Implemented on main

- FerrumScore S0 supports direct CUDA values and Cartesian gradients, a standalone prepared-pose opt00 Rust API, and single-seed host MC docking with CUDA opt00 cohorts. Standalone CUDA S0 minimization through the CLI remains open. S0 resident CSA and LGA are opt-in APIs. S1 and S2 remain CPU-direct experiments. [FerrumScore implementation and pilot](workstreams/23-native-ferrumscore-cuda.md)
- AD4 supports native CUDA grids, pose values and gradients, and CLI opt00 minimization via `minimize --scoring ad4 --mode grid --backend cuda`. Native raw-input chemistry is a separate CPU-direct Vina/Vinardo scoring lane for a restricted glycine receptor and neutral, acyclic, single-bonded 3D C/O/H ligands with explicit hydrogens. Broader native preparation and docking remain open. [AD4 CUDA scope](workstreams/22-native-ad4-cuda.md) · [Native preparation contract](workstreams/29f-native-preparation-pipeline.md)
- Screening uses measured-byte ticket admission. Fresh non-journaled Linux single-device CUDA screens use two enabled writers when the run can claim a new task directory under lock, has at least two pending tasks and in-flight slots, and at least three available and configured CPU threads. Overwrite, prefetch and direct refinement must be disabled. Mixed-ligand resident parity and width checks landed. Parquet preview-2 retains search and rescore identities for single-seed CPU Vina/Vinardo grids followed by full-archive direct S0 rescoring. The native validator independently replays S0 in FP64 from stored coordinates. Inspect, validate and export also read preview-1. [Admission](https://github.com/eightmm/FerrumDock/pull/133) · [Publication](output-worker.md) · [Width checks](https://github.com/eightmm/FerrumDock/pull/130) · [Result dataset](result-dataset.md)

## Direct top-1 on panel v2

These CPU holo redocking runs used crystal-derived boxes, 16 starts, a 32,768-evaluation cap and 30 seeds per arm and target. Success means the top-ranked pose had direct receptor-frame RMSD ≤2 Å. Each target contributes its mean across seeds, including failures. Intervals are target-bootstrap 95% CIs. Development comprised 82 targets and 12,300 runs, followed by a frozen, one-shot held-out split of 39 targets and 5,850 runs. All runs completed. [Panel summary and split freezes][panel]

| CPU search arm | Development, % [95% CI] | Held out, % [95% CI] | Measurements |
| --- | ---: | ---: | --- |
| MC | 32.89 [25.73, 40.20] | 33.59 [23.42, 44.70] | [Dev][dev] · [Held out][held] |
| LGA | 31.75 [24.47, 39.39] | 36.92 [26.75, 47.78] | [Dev][dev] · [Held out][held] |
| CSA | 33.58 [26.14, 41.18] | 36.58 [26.15, 47.61] | [Dev][dev] · [Held out][held] |
| RE-BH without swaps | 31.99 [24.88, 39.23] | 33.93 [23.76, 45.13] | [Dev][dev] · [Held out][held] |
| RE-BH with swaps | 31.79 [24.76, 38.98] | 34.53 [24.27, 45.81] | [Dev][dev] · [Held out][held] |

The paired top-1 effect of enabling swaps was −0.20 percentage points on development and +0.60 on held-out targets. Both paired intervals span zero. CPU results do not establish a preferred search policy for general use. [Development contrasts][dev] · [Held-out contrasts][held]

## Measured CUDA, screening and replay results

| Comparison | Observed result | Controls and limits | Source |
| --- | --- | --- | --- |
| Panel v2 development, resident CUDA MC vs CPU MC | 10.79× batch and 29.86× post-grid search timing ratios. CUDA top-1 was 29.92%, 2.97 percentage points below CPU. | Mean evaluations were 31,865 vs 32,765. GPU jobs had four host CPUs for grid building, CPU jobs had one CPU and one grid thread. Nodes were shared, with actual affinity and contention effects unrecorded. Stage D CPU ratios were retracted. | [GPU timing][gpu] · [CPU baseline environment][cpu] · [Validity analysis][panel] |
| Higher-budget CUDA MC | 54.39% direct top-1, about 54.4%. | The arm labelled 12× used 381,024 mean evaluations vs 32,765 for CPU MC. The success rate measures increased effort on development targets. Held-out CUDA was unmeasured. | [GPU arms][gpu] · [Budgets][panel] |
| Native CSA | Resident controller and bank operations implemented for prepared Vina/Vinardo grid docking. | Panel v2 CSA used a host controller. The separate native and host pilot used different controller configurations. Its merged implementation PR gives no reproducible prepared-time ratio. | [CSA implementation](https://github.com/eightmm/FerrumDock/pull/121) · [Panel scope][panel] |
| Native LGA archive update | Prior/updated prepared time was 2.95× on the RTX 4070 Ti SUPER and 4.98× on the RTX 5070 Ti. Updated native took 1.31× and 1.88× the respective host CUDA times. | Four-target pilot, warm search plus selection. Native builds matched ordered archive fingerprints. Host CUDA can follow a different trajectory. Native LGA remains opt-in. | [Matched archive pilot](workstreams/24-native-population-search-and-ensemble.md#g04-archive-update-pilot-2026-12-08) |
| OPT02 small-cohort CTA geometry | Paired CLI speedup of 1.71–1.86× on the RTX 4070 Ti SUPER and 1.82–1.83× on the RTX 5070 Ti, with exact result parity in these runs. | Selection uses SM count. A grid-axis prefilter was 7.6–9.9% slower and was rejected. Results cover the measured workloads and devices. | [OPT02 measurements](https://github.com/eightmm/FerrumDock/pull/124) |
| Screen admission | Peak process RSS fell from 502 to 327 MiB for 257 tasks under a 64 MiB scheduler budget. The merged report gives a 1.10× whole-run ratio with identical scientific outputs. | The scheduler budget covers admitted work. Process RSS includes memory outside this accounting. Artifact publication and hashing dominated. | [Admission measurement](https://github.com/eightmm/FerrumDock/pull/133) |
| Screen publication | Artifact publication and hashing took 16.050 s on NFS4 vs 0.087 s on tmpfs. Two writers changed whole-run NFS times from 22.29 to 22.10 s and from 23.27 to 20.93 s. | Filesystem timing excludes run manifests. The two counterbalanced writer pairs matched scientific hashes and effort. Journaled/resumed runs retain their original publication policy. | [Publication profile and paired runs](output-worker.md) |
| Mixed-ligand resident width | Live parity and width-profile tests merged. | The merge gate had no qualifying GPU. The merged PR gives no numerical whole-screen timing, occupancy or VRAM result. | [Width-profile scope and verification](https://github.com/eightmm/FerrumDock/pull/130) |
| Pocket allocation | Three pockets × six starts trailed the known primary pocket × 18 starts by 19 percentage points. The multipocket winner was already in the correct pocket for 43 of 46 paired misses. | Decoy winners alone cannot explain the loss. On 1STP seed 45, common direct ranking missed with six primary starts, including when decoys were admitted. Reallocating 12 starts to the primary recovered a 0.798 Å hit. Different RNG paths and missing archived losers leave the panel-wide share due to allocation unmeasured. | [Matched-start replay and paired counts][pocket] |
| AD4 imported-map parity | Maximum CUDA FP32 intermolecular-energy difference from AutoDock 4.2.6 was 4.30 × 10⁻⁵ kcal/mol on three pinned 1IEP poses. | The upstream comparison covers imported-map intermolecular values. Gradients used the CPU map evaluator. Full docking parity remains open. | [AD4 fixture and component comparison](workstreams/22-native-ad4-cuda.md) |
| S0 population pilot | Host MC, resident CSA and resident LGA each had 0/3 top-1 and 0/3 best-of-up-to-nine hits on 1STP at ≤2 Å. | Shared starts and 120 objective attempts per run. The pilot checked receipts and CPU FP64 replay. Timing boundaries differed, with cold JIT in the first MC run. | [Matched-budget pilot](workstreams/23-native-ferrumscore-cuda.md#matched-budget-1stp-pilot) |
| Release capability matrix | Of 147 rows, 19 passed, one passed with a defect, 64 were blocked, 58 were not run and five were unsupported. | Artifact-specific snapshot at `d92e7c3`. Historical GPU receipts cannot qualify this binary. | [Matrix](../benchmarks/results/release-capability-evidence-d92e7c3.md) · [Smoke and exclusions](release-checklist.md) |

## External Vina development baseline

Stage one measured Vina 1.2.7 CPU, FerrumDock CPU MC and FerrumDock
resident CUDA MC at two engine-specific settings on 24 frozen development
targets with ten shared seeds per setting. The analysis includes all 1,440
attempts and independently verifies coordinates for all 1,419 completions.
The 21 failures were timeouts at Vina exhaustiveness 8 and count as misses
for direct heavy-atom top-1 and top-9 at ≤ 2 Å. Vina recorded more hits and
longer median prepared-input command latency than FerrumDock at the
measured settings. The measured settings and timeout-censored latency
provide no basis for a matched-time or matched-quality comparison against
Vina. Stage one covers command latency on the recorded host and CUDA
device. [Operating points](../README.md#external-development-baselines) · [Run report and measured comparisons][external] · [Analysis JSON](../benchmarks/results/external_comparator_2026-12-08/analysis.json)

## AutoDock-GPU AD4 development baseline

AutoDock-GPU 1.6 ran four- and sixteen-run LGA presets on the same 24
development targets and ten seeds per target as stage one. All 480
attempts completed. With prebuilt maps, the four-run preset recovered
56/240 top-1 and 68/240 top-9 hits at 0.4204 s median command latency. The
sixteen-run preset recovered 78/240 and 104/240 at 0.4227 s. The earlier
Vina and FerrumDock CPU/CUDA results were reused. Comparison uses direct
receptor-frame heavy-atom RMSD at ≤2 Å. AutoDock-GPU ranks AD4 cluster
representatives, so the four-run preset contributes at most four poses to
top-9. Engine-specific scores and work counters have separate meanings.
[Operating points](../README.md#external-development-baselines) · [AutoDock-GPU results][adgpu]

AutoGrid used 0.25 Å spacing and covering grids that enclosed every
original Vina box. Eighteen of 24 targets had at least one wider axis.
The maximum absolute center shift per axis was 0.0005 Å and the maximum
increase in full width was 0.50 Å. Full map preparation took a median of
7.2064 s per target and the maps were reused for its 20 docking commands.
Adding each command to its target's map preparation gives median
component sums of 7.6523 s and 7.7028 s for the four- and sixteen-run
settings. The different grids, search budgets and timing boundaries
leave matched effort and comparative speedup unestablished.
[Per-target geometry and map timings](../benchmarks/results/autodock_gpu_comparator_2026-12-08/RESULTS.md#autogrid-geometry-and-preprocessing)

Both presets requested a 2,048-evaluation threshold per LGA run. The
separate exact-box 1C86 smoke reported a floor mean of 14,292 realized
evaluations per run. In the measured covering-grid cohort, medians of that
reported floor mean were 11,712 for four runs and 12,091.5 for sixteen
runs. [Smoke and measured distributions](../benchmarks/results/autodock_gpu_comparator_2026-12-08/RESULTS.md#autodock-gpu-timing-and-failures) · [Analysis JSON](../benchmarks/results/autodock_gpu_comparator_2026-12-08/analysis.json)

## Merged fixes and December 9 follow-up

### MC manifest accounting fix (#144)

The `d92e7c3` CPU smoke recorded six total proposals in the effort ledger and incorrectly reported six per chain. The fixed release executable from `9a29dce` plus the MC manifest patch passed the same prepared 3PTB CPU smoke with `configuration.mc_steps_per_chain` equal to three and six total requested and completed proposals in the effort ledger. Both pose files and the score table matched the historical checksums. The prepared CPU smoke row is `passed` for the fixed executable. [Smoke receipts](release-checklist.md#release-capability-evidence)

### Linux journal test guard (#145)

The PR #134 gate recorded an intermittent failure when the journal-lock test dropped one handle and immediately reopened the journal. PR #145 added a shared Linux test-only mutex around the affected journal and screen tests. A spawned child could retain another test's file lock until exec closed the inherited descriptors. The guard serializes the tests that could interfere. The PR reports four failures in 50 parallel runs before the fix and zero in 50 after it. The separate NFS journal-header publication failure still applies to the recorded checks. That filesystem returned `EINVAL` on `renameat2(RENAME_NOREPLACE)`. [Test guard](https://github.com/eightmm/FerrumDock/pull/145) · [Historical PR gate](https://github.com/eightmm/FerrumDock/pull/134) · [NFS and node-local observations](output-worker.md)

### Primary-weighted multi-pocket starts (#148)

The `--pocket-start-allocation primary-weighted:ID` policy is opt-in and equal allocation remains the default. On one prepared 1STP development target with a crystal-known primary pocket and 20 shared seeds, primary-weighted allocation recovered 12/20 direct top-1 poses within 2 Å, compared with 10/20 for equal allocation. Both arms reserved 18 starts under the same caps, with starts distributed 11/4/3 and 6/6/6 across the three pockets, respectively. Realized initialization and proposal evaluations differed. This single-target replay is inconclusive about panel-wide benefit. [Paired replay and realized work](../benchmarks/results/pocket_start_allocation_2026-12-09/README.md) · [Allocation CLI](cli-and-artifacts.md#multi-pocket-dock-on-prepared-inputs) · [PR #148](https://github.com/eightmm/FerrumDock/pull/148)

## Unmeasured work and next gates

The draft workstreams below describe remaining gates. The implemented slices and their measured limits appear above. [Implementation backlog](implementation-backlog.md)

| Draft | Next gate |
| --- | --- |
| [#110](https://github.com/eightmm/FerrumDock/pull/110) | Compare search policies at matched quality and fixed wall time, with recorded CPU affinity and a held-out CUDA cohort. |
| [#111](https://github.com/eightmm/FerrumDock/pull/111) | Extend FerrumScore CUDA conformance and integration beyond the measured S0 operations. |
| [#112](https://github.com/eightmm/FerrumDock/pull/112) | Validate AD4 docking and classical upstream parity beyond imported-map intermolecular energies. |
| [#113](https://github.com/eightmm/FerrumDock/pull/113) | Measure heterogeneous screen throughput, latency, occupancy and memory across widths and assigned devices. |
| [#114](https://github.com/eightmm/FerrumDock/pull/114) | Validate preview-2 interoperability and extend mixed-profile result coverage. |
| [#115](https://github.com/eightmm/FerrumDock/pull/115) | Qualify native preparation and conformer generation against independently prepared chemistry before extending docking admission. |
| [#116](https://github.com/eightmm/FerrumDock/pull/116) | Qualify pocket allocation and cross-member ranking beyond the fixed-start replay and evaluate gated side-chain refinement. |
| [#117](https://github.com/eightmm/FerrumDock/pull/117) | Extend the development comparator baseline to representative matched-quality runs and qualify the same release artifact across declared capabilities and environments. |

On five paired development cases, six FerrumDock CPU misses were consistent with search error and four with scoring or ranking under the shared objective. The development-set gap and effort needed to match Vina remain unresolved. [Search versus scoring diagnostic](../benchmarks/results/search_vs_scoring_diagnostic_2026-12-09/RESULTS.md)

## Earlier CUDA budget sweep

The RTX 5070 Ti sweep used the same 24 development targets and ten seeds.
Fresh settings used one GPU and one pinned host CPU per shard, with up to two
concurrent GPU slots. Vina exhaustiveness 8 used one CPU thread. All planned
attempts count, including Vina's 21 timeouts. Search time comes from the
native CUDA manifest. CUDA settings give proposals per chain. Fresh command
times include uneven first-command JIT exposure and memory instrumentation.
[CUDA budget sweep and environments](../benchmarks/results/cuda_budget_sweep_2026-12-09/RESULTS.md)

| Setting | Top-1 hits | Top-9 hits | Median command | Median search |
| --- | ---: | ---: | ---: | ---: |
| CUDA resident MC, 32 chains × 15 proposals | 96/240 | 100/240 | 0.677 s | 0.232 s |
| CUDA resident MC, 64 chains × 15 proposals | 103/240 | 117/240 | 0.680 s | 0.237 s |
| CUDA resident MC, 128 chains × 15 proposals | 112/240 | 133/240 | 0.699 s | 0.239 s |
| CUDA resident MC, 128 chains × 30 proposals | 120/240 | 147/240 | 0.936 s | 0.441 s |
| Vina 1.2.7 CPU, exhaustiveness 8 (archived) | 124/240 | 160/240 | 22.774 s | Unavailable |

The exploratory 30-proposal arm used the best-performing chain count at
15 proposals and reused the development seeds. At 128 chains, doubling
proposals added eight top-1 hits (+3.3 percentage points, paired target-cluster
95% CI −0.8 to +8.7) and 14 top-9 hits (+5.8 points, +2.5 to +9.6).
No CUDA setting in that sweep reached the archived Vina hit counts.
[Selection and paired intervals](../benchmarks/results/cuda_budget_sweep_2026-12-09/RESULTS.md)

### What the pose recovery diagnostics show

The full diagnosis replayed 1,200 development attempts. Paired four-to-sixteen-start
comparisons added 33 CPU and 35 CUDA top-1 hits. At 16 chains, FerrumDock
misses were more often search-consistent than scoring/ranking-consistent.
Vina exhaustiveness 8 showed the opposite pattern on primary replays, with
timeouts retained. At the largest CUDA budget, the shared probe classified
23 of 120 misses as search-consistent and 83 as scoring/ranking-consistent.
These proxy labels describe returned candidates and finite local minima under
the shared CPU FP64 direct Vina-form objective.
[Full search versus scoring diagnosis](../benchmarks/results/search_vs_scoring_full_2026-12-09/RESULTS.md) · [Largest-budget probe](../benchmarks/results/cuda_budget_sweep_2026-12-09/RESULTS.md)

Minimizing the retained candidates under the same objective and reranking by
minimized intermolecular energy moved top-1 from 120/240 to 119/240 on the
original geometries, with four gains and five losses. The original list gave
RMSD oracle bounds of 132/240 at top-3 and 147/240 at top-9.
[Frozen-candidate reranking](../benchmarks/results/frozen_candidate_rerank_2026-12-09/RESULTS.md)

The hidden, unsupported `--audit-resident-mc-candidates` diagnostic
reproduced ranked heavy-atom coordinates, direct RMSDs and effort in all
240 attempts. It writes a private trace to stderr. Trace I/O affects timing,
which was outside the parity comparison. Among 93 top-9 misses, 73
lacked a near-native in the exposed feasible host snapshots, five lost all
near-natives in rolling merges and 15 retained one beyond rank nine.
Final-only cutoff and rolling-cap changes left counts unchanged. Tightening
both cutoffs left top-1 unchanged and moved top-3 from 132 to 130 and top-9
from 147 to 148. At depths 16 and 22 the same-bank oracle reached 157/240 and
162/240. These are candidate-availability bounds.
[Candidate-diversity audit](../benchmarks/results/candidate_diversity_audit_2026-12-09/RESULTS.md)

The finer audit exposed eligible near-natives in 21 of the 73 prior misses
while all 146 case and control runs preserved ranked poses, effort ledgers
and the original candidate stream. The other 52 misses had no observed
fine hit. Rejected non-best trials and local minimizer intermediates remain
unobserved. Of the 21, nine exposed a near-native current state at the original
final boundary.
[Snapshot coverage](../benchmarks/results/snapshot_coverage_fixed_time_2026-12-09/RESULTS.md#snapshot-coverage)

The opt-in final-snapshot experiment retained the same top-ranked pose in
all 240 paired development runs at 128 chains × 30 proposals. Top-1 remained
120/240. Top-3 rose from 132 to 133 and top-9 from 147 to 153. The paired
top-9 change was +2.50 percentage points with a target-clustered 95%
interval of [0.00, +5.83]. Ranked coordinates changed in 99 pairs and no
admitted pose ranked first. All 480 commands completed, and all pairs ran
three CUDA batches with identical effort ledgers. The median paired
command-time change was about +0.05 ms, with an interval spanning zero.
Keep admission diagnostic. Any follow-up on deeper candidate recovery
needs frozen held-out validation.
[Final-snapshot bank experiment](../benchmarks/results/final_snapshot_bank_2026-12-09/RESULTS.md)

### Fixed-coordinate FerrumScore S0 reranking

CPU FP64 direct S0 reranked the original nine poses per key from #153’s
128 × 30 CUDA Vina-profile runs. All 240 archived pose lists matched their
original hashes and RMSDs. S0 scored 210 lists and rejected 30 with
unsupported receptor elements. In the same 210 scorable pairs, top-1
changed from 109 to 89, with nine gains and 29 losses. The paired change
was −9.52 percentage points (target-clustered 95% CI [−25.00, +6.00]).
Top-3 changed from 121 to 123 and top-9 remained 133. The winning rank
changed in 102 lists. The full original pool had an oracle bound of
147/240, or 27 more hits than its original top-1.

S0 ranks by the sum of intermolecular Lennard-Jones terms, a steric
barrier and variable intraligand Lennard-Jones terms. The fixed-coordinate
experiment uses the CPU reference for the same physical terms implemented
by the direct CUDA value and gradient path. Its paired results cover the
frozen development lists.

In the separate CUDA feasibility pilot, the 128 × 30 host-MC commands on
10GS and 1STP reached the 150 s cap without validated work receipts. Main
exposes experimental CUDA S0 host MC. Resident S0 MC and standalone CPU
S0/S2 docking remain unavailable. The reranking study leaves FerrumScore
docking quality unmeasured.
[Fixed-coordinate reranking and CUDA feasibility](../benchmarks/results/ferrumscore_vs_vina_dev_2026-12-09/RESULTS.md)

### CUDA S0 host-MC launch profiling

On the RTX 5070 Ti, baseline 128 × 30 runs exceeded the 150 s cap on
10GS and 1STP. Nsight Systems identified the CUDA opt00 solver as the
dominant cost after cold module loading. Spreading small cohorts across
multiprocessors cut uninstrumented command time to 106.60 s on 10GS and
30.31 s on 1STP. Both paired 16 × 5 controls preserved exact work receipts
and bit-identical output artifacts.

The partial development run recorded 64 successes and 10 3PTB failures
from unsupported chemistry. Of the 166 keys classified as not run, two
were interrupted before a terminal receipt and 164 never started. The
partial run supports no full-panel quality inference.
[Profiling, parity and partial-run receipts](../benchmarks/results/ferrumscore_s0_dock_profile_2026-12-09/RESULTS.md)

## Release and comparator gates

FerrumDock's own code is Apache-2.0. FD-013 still requires a second-host clean-machine rehearsal, reproducibility CI evidence, candidate-matched GPU qualification, final bundled PTX/cuda-oxide notices and verified banner provenance. Preserve the Richardson Top8000 data's separate CC-BY-4.0 attribution and notices. Representative matched-quality Vina runs, GNINA with CNN disabled and Uni-Dock batch mode remain open. GNINA and Uni-Dock were absent from the benchmark environment’s command path and shared installation, so neither was compared. The reported Vina and AutoDock-GPU results establish no matched-effort speedup. The AutoDock-GPU AD4 baseline covers development-set pose RMSD and command latency with separately timed AutoGrid preprocessing. [Stage-one protocol](../benchmarks/results/external_comparator_2026-12-08/PROTOCOL.md) · [Release checklist](release-checklist.md) · [Third-party notices](third-party-notices.md) · [Banner provenance](assets/PROVENANCE.md) · [Comparator protocol](external-benchmark-runner.md)

[panel]: ../benchmarks/results/search_policy_rebh_2026-12-07/RESULTS_SUMMARY.md
[dev]: ../benchmarks/results/search_policy_rebh_2026-12-07/stage_e_panel_v2_dev_analysis.md
[held]: ../benchmarks/results/search_policy_rebh_2026-12-07/stage_e_panel_v2_heldout_confirmatory.md
[gpu]: ../benchmarks/results/search_policy_rebh_2026-12-07/stage_e_panel_v2_gpu.md
[cpu]: ../benchmarks/results/search_policy_rebh_2026-12-07/stage_e_cpu_baseline_environment.md
[pocket]: https://github.com/eightmm/FerrumDock/blob/ba2e11bac4f4b0f7a8eeafe93cf172842cfde2e9/benchmarks/results/search_policy_rebh_2026-12-07/pocket_allocation_replay.md
[external]: ../benchmarks/results/external_comparator_2026-12-08/RESULTS.md
[adgpu]: ../benchmarks/results/autodock_gpu_comparator_2026-12-08/RESULTS.md
