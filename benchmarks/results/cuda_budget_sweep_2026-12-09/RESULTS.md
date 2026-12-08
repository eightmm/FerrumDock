# CUDA resident Monte Carlo budget sweep

The sweep used 24 frozen development targets and seeds 42–51. Each setting contributes 240 planned attempts. The RTX 5070 Ti measured the fresh resident MC settings, with two concurrent GPU slots and one assigned GPU and pinned host CPU per shard. The archive supplies CUDA 16 starts from #146 and its exact-pose diagnoses from #151. Vina 1.2.7 exhaustiveness 8 and AutoDock-GPU 1.6 at 16 LGA runs also come from the archived development comparisons. Setting labels give the requested chain count and proposals per chain. All fresh commands used Vina scoring, resident MC and opt00 with a 128-evaluation local cap. [Original comparator](../external_comparator_2026-12-08/RESULTS.md) · [AD4 comparator](../autodock_gpu_comparator_2026-12-08/RESULTS.md) · [Prior classification](../search_vs_scoring_full_2026-12-09/RESULTS.md)

Top-1 and top-9 use direct heavy-atom receptor-frame RMSD ≤2 Å, with up to nine returned ranks. Failures remain in the planned denominator. Intervals resample complete targets with all ten paired seeds using 10,000 deterministic percentile bootstrap draws, seed 20261209. The paired difference subtracts archival CUDA16 within each target draw.

| Setting | Completed | Top-1 hits and 95% CI | Top-9 hits and 95% CI | Paired top-1 delta vs CUDA16, pp [95% CI] |
| --- | ---: | ---: | ---: | ---: |
| c16-s15 | 240/240 | 78/240 [17.9%, 48.3%] | 86/240 [21.2%, 51.2%] | +0.0 [+0.0, +0.0] |
| c32-s15 | 240/240 | 96/240 [23.3%, 57.9%] | 100/240 [25.0%, 58.8%] | +7.5 [+3.3, +12.1] |
| c64-s15 | 240/240 | 103/240 [25.4%, 60.8%] | 117/240 [32.1%, 65.4%] | +10.4 [+4.2, +17.5] |
| c128-s15 | 240/240 | 112/240 [29.2%, 64.2%] | 133/240 [38.3%, 72.5%] | +14.2 [+6.2, +22.9] |
| c128-s30 | 240/240 | 120/240 [31.7%, 68.8%] | 147/240 [43.8%, 78.3%] | +17.5 [+7.5, +28.3] |

The largest observed CUDA top-1 count was 120/240 at c128-s30, and the largest top-9 count was 147/240. The archived Vina e8 counts were 124/240 and 160/240, respectively.

The exploratory 30-proposal arm was c128-s30. The rule selected the highest planned-denominator top-1 count at 15 proposals, including the archive, with ties resolved toward fewer chains. The follow-up used the same development seeds. Its comparison reflects an adaptively selected setting. [Selection receipt](selection.json)

| Metric | Hit change at the selected chains, 30 minus 15 | Paired percentage-point change [95% CI] |
| --- | ---: | ---: |
| top1 | +8 | +3.3 [-0.8, +8.7] |
| top9 | +14 | +5.8 [+2.5, +9.6] |

| Archived setting | Top-1 hits and 95% CI | Top-9 hits and 95% CI |
| --- | ---: | ---: |
| Vina e8, one CPU | 124/240 [32.9%, 70.4%] | 160/240 [50.0%, 82.1%] |
| AutoDock-GPU 16, prebuilt maps | 78/240 [16.2%, 50.0%] | 104/240 [26.7%, 60.4%] |

## Time, serial throughput and memory

Command E2E covers launch through exit or timeout, including loading, grid work, search and native output. Search time comes from the native manifest. First-use JIT and cache state contribute to observed command variation. The primary launch rotates chain order across seed positions. Fresh commands ran with memory instrumentation and up to two concurrent GPU slots. Archived CUDA16 used the earlier uninstrumented command wrapper. Reported latency includes observed failed-command durations when available; timeouts are capped observations. Serialized throughput uses successful completions divided by the sum of observed command durations across all planned attempts. It describes one sequential command slot and excludes scheduling, external preparation, and diagnostic rescoring.

| CUDA setting | E2E observed/planned | E2E median / P90 (s) | Search observed/planned | Search median / P90 (s) | Completed ligands/h, serialized |
| --- | ---: | ---: | ---: | ---: | ---: |
| c16-s15 | 240/240 | 0.7239 / 0.9216 | 240/240 | 0.2245 / 0.3642 | 4,547 |
| c32-s15 | 240/240 | 0.6766 / 1.7749 | 240/240 | 0.2324 / 0.3688 | 2,004 |
| c64-s15 | 240/240 | 0.6796 / 0.8459 | 240/240 | 0.2365 / 0.3819 | 4,956 |
| c128-s15 | 240/240 | 0.6985 / 1.8486 | 240/240 | 0.2392 / 0.3854 | 1,983 |
| c128-s30 | 240/240 | 0.9364 / 11.8782 | 240/240 | 0.4407 / 0.7012 | 1,137 |

First-command positions were uneven across chains. At 15 proposals the seed rotation put 32 chains first in each seed-42 shard and 128 chains first in each seed-47 shard. The single-setting 30-proposal stage put 128 chains first in both shards. These positions expose each process to a potentially cold shard JIT cache. The full serialized rates describe the launch schedule, with first-command cache costs confounded with setting.

The warm-position sensitivity below drops seeds 42 and 47 from every fresh setting. It aligns the remaining 192 target/seed keys and excludes the first seed of both shards. The archival CUDA16 setting has a different launch policy. Quality counts and all deadline comparisons still use all 240 attempts per setting.

| Fresh setting | First commands across shards | Common warm-position keys | E2E median / P90 (s) | Search median / P90 (s) | Completed ligands/h, serialized |
| --- | ---: | ---: | ---: | ---: | ---: |
| c32-s15 | 24 | 192 | 0.6696 / 0.8742 | 0.2324 / 0.3748 | 4,990 |
| c64-s15 | 0 | 192 | 0.6810 / 0.8553 | 0.2365 / 0.3819 | 4,944 |
| c128-s15 | 24 | 192 | 0.6857 / 0.8551 | 0.2398 / 0.3838 | 4,900 |
| c128-s30 | 48 | 192 | 0.8757 / 1.1482 | 0.4423 / 0.7012 | 3,784 |

Host values are child-process peak RSS from wait4. GPU values are NVML device-wide samples around the command. The sampled baseline and peak include other device allocations, and polling can miss short peaks. Peak-minus-baseline is descriptive device usage. Process-allocation and total VRAM high-water metrics remain unmeasured.

| Setting | RSS attempts/planned | RSS median / max (MiB) | Device-sampled attempts/planned | Device baseline median / max (MiB) | Device peak median / max (MiB) | Peak minus baseline median / max (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| c16-s15 | 0/240 | Unavailable | 0/240 | Unavailable | Unavailable | Unavailable |
| c32-s15 | 240/240 | 179.2 / 408.8 | 240/240 | 465.2 / 465.2 | 760.5 / 764.6 | 295.3 / 299.4 |
| c64-s15 | 240/240 | 179.1 / 197.4 | 240/240 | 465.2 / 465.2 | 760.5 / 764.6 | 295.3 / 299.4 |
| c128-s15 | 240/240 | 179.2 / 394.6 | 240/240 | 465.2 / 465.2 | 760.5 / 764.6 | 295.3 / 299.4 |
| c128-s30 | 240/240 | 179.2 / 394.7 | 240/240 | 465.2 / 465.2 | 760.5 / 764.6 | 295.3 / 299.4 |

Configured device polling interval in seconds was 0.05.

| Setting | Attempts with an effort ledger | Fewer than requested chains completed | Objective evaluations, median / P90 |
| --- | ---: | ---: | ---: |
| c16-s15 | 240/240 | 64 | 32,204 / 32,692 |
| c32-s15 | 240/240 | 110 | 64,101 / 65,112 |
| c64-s15 | 240/240 | 161 | 127,704 / 129,839 |
| c128-s15 | 240/240 | 202 | 255,846 / 258,623 |
| c128-s30 | 240/240 | 202 | 494,190 / 499,476 |

## Archived quality and timing landmarks

Each reference supplies its planned-denominator hit count and observed median command duration. A hit counts by a shared deadline only when the successful command exited by that deadline. These are predeclared landmarks on observed command-return data. The earliest deadline at the target count is the corresponding ordered hit completion time, and the fastest median meeting the count describes whole-setting latency. These thresholds are descriptive, with no interpolation, time-until-internal-discovery estimate or independent interval for the selected deadline. Vina used one CPU and its 21 timeouts remain in all denominators and observed durations. AutoDock-GPU uses AD4 and different search and grid rules. The one-map boundary adds the observed map build once per compared command. Cross-engine quality compares pose RMSD.

| Reference | Metric | Reference hits | Reference median E2E (s) | Fastest CUDA median at threshold | Earliest observed CUDA deadline at threshold | Best CUDA hits by reference deadline | Reference hits by deadline |
| --- | --- | ---: | ---: | --- | --- | --- | ---: |
| Vina e8, one CPU | top1 | 124/240 | 22.7740 | Unavailable | Unavailable | c128-s30, 120/240 | 84/240 |
| Vina e8, one CPU | top9 | 160/240 | 22.7740 | Unavailable | Unavailable | c128-s30, 147/240 | 86/240 |
| AutoDock-GPU 16, prebuilt maps | top1 | 78/240 | 0.4227 | c32-s15, 0.6766 s, 96 hits | c128-s15, 0.7277 s | 0/240 across settings | 67/240 |
| AutoDock-GPU 16, prebuilt maps | top9 | 104/240 | 0.4227 | c64-s15, 0.6796 s, 117 hits | c64-s15, 0.7818 s | 0/240 across settings | 86/240 |
| AutoDock-GPU 16, one map build | top1 | 78/240 | 7.7028 | c32-s15, 0.6766 s, 96 hits | c128-s15, 0.7277 s | c64-s15, 103/240 | 43/240 |
| AutoDock-GPU 16, one map build | top9 | 104/240 | 7.7028 | c64-s15, 0.6796 s, 117 hits | c64-s15, 0.7818 s | c128-s15, 121/240 | 61/240 |

## Residual top-1 misses under the shared objective

The shared CPU FP64 direct Vina-form opt00 probe reused the #151 rules and ±0.05 kcal/mol gap band. The fresh minimized crystal was feasible and within 2 Å for 24/24 targets. Search-consistent and scoring/ranking-consistent labels describe returned candidates and finite local optima. The long-budget scoring-miss fraction remains unmeasured.

| Setting | Successful top-1 misses | Search-consistent | Search / successful misses | Scoring/ranking | Local rescue | Ranking rescue | Ambiguous | Probe failures | Dock failures/timeouts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| c16-s15 | 162 | 110 | 67.9% | 44 | 0 | 3 | 5 | 0 | 0 |
| c32-s15 | 144 | 87 | 60.4% | 53 | 0 | 2 | 2 | 0 | 0 |
| c64-s15 | 137 | 70 | 51.1% | 64 | 0 | 2 | 1 | 0 | 0 |
| c128-s15 | 128 | 45 | 35.2% | 68 | 0 | 12 | 3 | 0 | 0 |
| c128-s30 | 120 | 23 | 19.2% | 83 | 0 | 10 | 4 | 0 | 0 |

Scoring/ranking classifications persisted for 44/240 paired target/seed keys at every measured setting. Candidate sets and classification can change as the budget changes. This persistence describes only the tested search range.

At c128-s30, the probe found 83 scoring/ranking-consistent misses and 23 search-consistent misses. A frozen-candidate reranking test is the next diagnostic for the larger residual class, alongside a fixed-time search control.

| Setting | Search-consistent gap count | Min (kcal/mol) | Median | P90 | Max |
| --- | ---: | ---: | ---: | ---: | ---: |
| c16-s15 | 110 | 0.0504 | 2.5088 | 3.3988 | 5.0167 |
| c32-s15 | 87 | 0.0504 | 1.9495 | 3.2188 | 4.6108 |
| c64-s15 | 70 | 0.0504 | 1.7365 | 2.9048 | 3.4561 |
| c128-s15 | 45 | 0.0504 | 0.9559 | 2.5748 | 2.9736 |
| c128-s30 | 23 | 0.0616 | 0.6177 | 1.4081 | 2.9729 |

## Evidence

Use the frozen prepared panel and the verified CUDA worker receipts. The recorded environment identifies launch placement, resource binding and timer/memory boundaries. The CUDA binary was built from the pinned e1854f4 source. Private retained rank files and raw receipts are preserved in a checksummed bundle referenced by the setting environments. Initial array 3075 had 47 pre-docking setup failures when GPU indices were resolved inside one-device cgroups. Corrected array 3124 retried those shards. The original 15 completed commands remain in the study, and each scientific key was measured once. Array 3127 performed the 15-proposal probes. Arrays 3183 and 3190 performed the selected 30-proposal docking and probes. [Launch script](sweep.sbatch) · [Worker](sweep_worker.py) · [Environment collector](collect_environments.py)

Lint the supplied Slurm script with oms slurm-lint. The selection command emits the 30-proposal chain count from all 15-proposal dock receipts. After both planned docking and probe stages finish, use a fresh output directory for the scalar report.

~~~sh
DIAG=benchmarks/results/cuda_budget_sweep_2026-12-09
PYTHONDONTWRITEBYTECODE=1 python3 "$DIAG/analyze.py" --private "$PRIVATE" --panel-root "$PANEL" --select-chains
OUT=$(mktemp -d target/cuda-budget-sweep/analysis.XXXXXX)
PYTHONDONTWRITEBYTECODE=1 python3 "$DIAG/analyze.py" --private "$PRIVATE" --panel-root "$PANEL" --include-double --out-dir "$OUT"
~~~

[Attempt archive](attempts.jsonl.xz) · [Crystal probes](crystal_baselines.jsonl.xz) · [Checksums](SHA256SUMS)

Environments by fresh setting [c32-s15](environment-c32-s15.json) · [c64-s15](environment-c64-s15.json) · [c128-s15](environment-c128-s15.json) · [c128-s30](environment-c128-s30.json).

- #146 measure-cpu/runs.jsonl.xz SHA-256 80788a0d54b360b19327e7273037eb94a2e28db2766d1ce140174ccd2ef947a7.
- #146 measure-cuda/runs.jsonl.xz SHA-256 91d691d072dfe6bcca61dda89538571187175d24c8844758952b04a074cf269a.
- #151 attempts.jsonl.xz SHA-256 bff9c2a379b66f21efe81e6a108702a028a5fc8602334fab03619a3a64a75f5c.
- #147 build-maps/maps.jsonl.xz SHA-256 e102d98fccbe7dcbff224ef6f3ac6289bbae99e704df0635c0bab295e6cd4612.
- #147 dock/runs.jsonl.xz SHA-256 af7a5c61847fd01671833bc05b9897f8626244d3f0b4b1776f1b7157a44fffcd.
