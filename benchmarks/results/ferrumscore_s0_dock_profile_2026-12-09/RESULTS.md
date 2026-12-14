# FerrumScore S0 CUDA host-MC profile

Prepared 10GS and 1STP, seed 42, one pinned host CPU and one assigned NVIDIA GeForce RTX 5070 Ti.
The fixed scoring profile is `ferrum-s0-eff-ff-2.2-v1`.
Both budgets used direct S0, host MC, CUDA opt00, FP32 device evaluation, a 128-joint-evaluation local cap
plus separately counted pose replay, and up to nine modes. Each target ran 16×5 with a fresh CUDA cache
before 128×30 reused that cache. These are single-command observations, without repeat intervals.

| Build | Target | Chains × steps | Status | Command s | Search s | Module load s | Solver s | Replay s | H2D s | D2H s | Sync API s |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 10gs | 16×5 | success | 60.2900 | 59.6958 | 11.0989 | 48.5599 | 0.0007 | 0.0008 | 0.0001 | 48.5610 |
| baseline | 10gs | 128×30 | timeout | 150.0700 | — | — | — | — | — | — | — |
| baseline | 1stp | 16×5 | success | 24.5800 | 24.0299 | 11.0901 | 12.9172 | 0.0005 | 0.0005 | 0.0000 | 12.9180 |
| baseline | 1stp | 128×30 | timeout | 150.0700 | — | — | — | — | — | — | — |
| candidate | 10gs | 16×5 | success | 19.7600 | 18.8704 | 11.6476 | 7.1567 | 0.0007 | 0.0008 | 0.0001 | 7.1578 |
| candidate | 10gs | 128×30 | success | 106.9400 | 106.2105 | 0.0289 | 105.3201 | 0.0289 | 0.0342 | 0.0016 | 105.3637 |
| candidate | 1stp | 16×5 | success | 13.8900 | 13.2970 | 11.6797 | 1.5929 | 0.0005 | 0.0005 | 0.0000 | 1.5954 |
| candidate | 1stp | 128×30 | success | 30.7400 | 30.0746 | 0.0280 | 29.3495 | 0.0202 | 0.0176 | 0.0015 | 29.3858 |
| candidate_plain | 10gs | 16×5 | success | 18.1500 | 17.7691 | — | — | — | — | — | — |
| candidate_plain | 10gs | 128×30 | success | 106.6000 | 106.2418 | — | — | — | — | — | — |
| candidate_plain | 1stp | 16×5 | success | 12.4400 | 12.1026 | — | — | — | — | — | — |
| candidate_plain | 1stp | 128×30 | success | 30.3100 | 29.9669 | — | — | — | — | — | — |

Command timing excludes profiler startup/export. CUDA activity durations are sums. The stream
synchronization calls wait for the GPU and overlap device activity. Their durations cannot be added to
kernel time. The cold module-load API interval includes PTX compilation/loading and is separate from
the repeated solver. On the completed baseline 16×5 traces, command time minus module-load and solver
durations leaves under 0.65 seconds per command, an upper bound on the remaining time when these
intervals do not overlap. It includes initialization, transfers, host MC, scoring/selection, and output.
The traces do not isolate those host components. Capped traces and missing activity cannot establish a
settled effort ledger.

The host fix distributes each small S0 solver cohort across one-thread blocks when the device launch
limits and multiprocessor count allow it. Otherwise it retains the 32-thread block layout.
The baseline solver launches one 32-thread block per cohort in the observed traces, using 221 registers
per thread with zero reported local or shared bytes. Replay uses 128-thread blocks and 43 registers
per thread. Nsight device records identify 70 multiprocessors and 32 threads per native warp.
These trace resource and device fields do not measure achieved occupancy or spill traffic.
The one-second device-memory samples include all use on the assigned GPU. They do not attribute peak
memory to FerrumDock. The sampled driver reports `RmProfilingAdminOnly: 1`. Achieved occupancy and
hardware performance counters were unavailable. See the scalar environment for driver and profiler versions.

Bundled PTX SHA-256 is `6848831bd0997ba315d9e66baedcc7e4654c9c6bf4d42a6e388c73d96d6f03f5`.

## Control and launch evidence

| Build | Target | Chains × steps | Solver layout (grid X × block X × calls) | Device peak MiB | Host peak RSS KiB |
| --- | --- | --- | --- | ---: | ---: |
| baseline | 10gs | 16×5 | 1×32×10 | 266 | 940404 |
| baseline | 10gs | 128×30 | — | 270 | 734992 |
| baseline | 1stp | 16×5 | 1×32×7 | 266 | 940048 |
| baseline | 1stp | 128×30 | — | 266 | 729988 |
| candidate | 10gs | 16×5 | 1×1×3, 2×1×1, 16×1×6 | 266 | 940480 |
| candidate | 10gs | 128×30 | 1×1×1, 4×1×1, 10×1×1, 23×1×1, 32×1×124 | 270 | 760644 |
| candidate | 1stp | 16×5 | 4×1×1, 16×1×6 | 266 | 939212 |
| candidate | 1stp | 128×30 | 1×1×2, 3×1×1, 25×1×1, 32×1×124 | 266 | 758516 |
| candidate_plain | 10gs | 16×5 | — | 236 | 402156 |
| candidate_plain | 10gs | 128×30 | — | 240 | 191072 |
| candidate_plain | 1stp | 16×5 | — | 236 | 400460 |
| candidate_plain | 1stp | 128×30 | — | 236 | 185760 |

| Build | Target | Chains × steps | Initialized | Proposals attempted | Joint evaluations | Replays | Poses |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| baseline | 10gs | 16×5 | 16 | 80 | 12360 | 101 | 9 |
| baseline | 10gs | 128×30 | — | — | — | — | — |
| baseline | 1stp | 16×5 | 16 | 80 | 11965 | 100 | 9 |
| baseline | 1stp | 128×30 | — | — | — | — | — |
| candidate | 10gs | 16×5 | 16 | 80 | 12360 | 101 | 9 |
| candidate | 10gs | 128×30 | 128 | 3840 | 500322 | 4006 | 9 |
| candidate | 1stp | 16×5 | 16 | 80 | 11965 | 100 | 9 |
| candidate | 1stp | 128×30 | 128 | 3840 | 486331 | 3998 | 9 |
| candidate_plain | 10gs | 16×5 | 16 | 80 | 12360 | 101 | 9 |
| candidate_plain | 10gs | 128×30 | 128 | 3840 | 500322 | 4006 | 9 |
| candidate_plain | 1stp | 16×5 | 16 | 80 | 11965 | 100 | 9 |
| candidate_plain | 1stp | 128×30 | 128 | 3840 | 486331 | 3998 | 9 |

- 10gs 16×5 completed in both builds. Effort exact: True. Output artifact hashes exact: True.
- 1stp 16×5 completed in both builds. Effort exact: True. Output artifact hashes exact: True.
- 10GS 16×5 traced opt00 duration fell from 48.5599 to 7.1567 s (6.79×). Command duration fell from 60.29 to 19.76 s.
- 1STP 16×5 traced opt00 duration fell from 12.9172 to 1.5929 s (8.11×). Command duration fell from 24.58 to 13.89 s.

## Exact-budget before and after

- 10GS: 150.0700 s (timeout) before, 106.9400 s (success) after. Timeout observations are censored at the 150 s cap.
- 1STP: 150.0700 s (timeout) before, 30.7400 s (success) after. Timeout observations are censored at the 150 s cap.

### Capped baseline trace prefix

This separate capture covers the first 75 seconds of the warmed 128×30 command.
Incomplete intervals and work outside the capture window are excluded.

| Target | Solver s | Replay s | H2D s | D2H s | Bounded command s |
| --- | ---: | ---: | ---: | ---: | ---: |
| 10gs | 71.9942 | 0.0012 | 0.0014 | 0.0001 | 150.0700 |
| 1stp | 74.3920 | 0.0037 | 0.0033 | 0.0003 | 150.0700 |
The uninstrumented candidate run measures the same command without Nsight Systems. It is reported separately from the traced candidate.
The traced and uninstrumented candidate commands matched complete effort ledgers and native artifact hashes in all four controls.
- 10GS uninstrumented candidate: 106.6000 s (success).
- 1STP uninstrumented candidate: 30.3100 s (success).

## Partial development panel (cancelled)

Slurm array #3626 was cancelled. The archive contains 74 actual terminal receipts from 240 planned keys. 2 in-flight keys were cancelled before emitting a receipt. 164 keys never started. Neither group counts as a docking failure or a miss. Slurm tasks 0–5 completed, tasks 6–7 were cancelled after starting, and tasks 8–23 were cancelled before allocation.
Counts below are descriptive, paired to archived #152 on exactly the listed keys. Hit means direct receptor-frame heavy-atom RMSD ≤2 Å. There is no full-panel efficacy estimate or confidence interval. Held-out targets were untouched.

| Subset | Pairs | Archived top-1 / top-9 | S0 top-1 / top-9 |
| --- | ---: | ---: | ---: |
| Terminal keys, including recorded failures | 74 | 41 / 46 | 30 / 32 |
| Successful S0 keys | 64 | 31 / 36 | 30 / 32 |

S0 terminal status counts are failure 10, success 64.
Recorded non-success reasons are unsupported_prepared_element_or_metal 10.

| Target | Terminal receipt seeds | Active cancelled seeds | Other seeds without receipts |
| --- | --- | --- | --- |
| 3ptb | 42, 43, 44, 45, 46, 47, 48, 49, 50, 51 | — | — |
| 10gs | 42, 43, 44, 45, 46, 47, 48, 49, 50, 51 | — | — |
| 1az8 | 42, 43, 44, 45, 46, 47, 48, 49, 50, 51 | — | — |
| 1c83 | 42, 43, 44, 45, 46, 47, 48, 49, 50, 51 | — | — |
| 1c86 | 42, 43, 44, 45, 46, 47, 48, 49, 50, 51 | — | — |
| 1elb | 42, 43, 44, 45, 46, 47, 48, 49, 50, 51 | — | — |
| 1epr | 42, 43, 44, 45, 46, 47 | 48 | 49, 50, 51 |
| 1etr | 42, 43, 44, 45, 46, 47, 48, 49 | 50 | 51 |
| 1h1p | — | — | 42, 43, 44, 45, 46, 47, 48, 49, 50, 51 |
| 1h1q | — | — | 42, 43, 44, 45, 46, 47, 48, 49, 50, 51 |
| 1hpx | — | — | 42, 43, 44, 45, 46, 47, 48, 49, 50, 51 |
| 1hsg | — | — | 42, 43, 44, 45, 46, 47, 48, 49, 50, 51 |
| 1if7 | — | — | 42, 43, 44, 45, 46, 47, 48, 49, 50, 51 |
| 1jla | — | — | 42, 43, 44, 45, 46, 47, 48, 49, 50, 51 |
| 1k1i | — | — | 42, 43, 44, 45, 46, 47, 48, 49, 50, 51 |
| 1ppc | — | — | 42, 43, 44, 45, 46, 47, 48, 49, 50, 51 |
| 1stp | — | — | 42, 43, 44, 45, 46, 47, 48, 49, 50, 51 |
| 1t5z | — | — | 42, 43, 44, 45, 46, 47, 48, 49, 50, 51 |
| 1tlp | — | — | 42, 43, 44, 45, 46, 47, 48, 49, 50, 51 |
| 1v0p | — | — | 42, 43, 44, 45, 46, 47, 48, 49, 50, 51 |
| 1x7j | — | — | 42, 43, 44, 45, 46, 47, 48, 49, 50, 51 |
| 1xow | — | — | 42, 43, 44, 45, 46, 47, 48, 49, 50, 51 |
| 2p16 | — | — | 42, 43, 44, 45, 46, 47, 48, 49, 50, 51 |
| 4er1 | — | — | 42, 43, 44, 45, 46, 47, 48, 49, 50, 51 |

## Verification

CPU gate passed formatting, all-target workspace Clippy with warnings denied, locked offline workspace tests (1006 passed and 101 ignored), the optimizer example (3 passed), and release status and help.
Live S0 CUDA integration passed 11 tests. The CLI CPU FP64 replay comparison passed 1 test. The launch-shape fallback is covered by the CPU workspace tests.

## Reproduction

- Baseline Slurm array 3615.
- Candidate Slurm array 3618.
- Candidate plain Slurm array 3624.
- Warm baseline prefix Slurm array 3622.
- Development panel Slurm array 3626.

Profile rows retain per-target job IDs and executable hashes. Panel environments retain their array
job ID, binary seal and prepared-panel manifest hash. Reproduce with the profile launcher and the
existing S0 panel worker on an assigned compatible GPU. The generator consumes sealed scalar
receipts. It archives neither raw traces nor molecular coordinates.
The baseline revision is `81718f002cc1d0d0a16b58a4078baa3eaa2b2774`. The measured driver patch SHA-256 is `4a47cb3379c88b5a93572b33df6236c0b36bd5b59f50db1443fb10b6e4ee94cd`.

[Profile launcher](https://github.com/eightmm/FerrumDock/blob/acd814a656ee1d2f961a9d985ac10661b946b30c/benchmarks/results/ferrumscore_s0_dock_profile_2026-12-09/profile.sbatch) · [Profile worker](https://github.com/eightmm/FerrumDock/blob/acd814a656ee1d2f961a9d985ac10661b946b30c/benchmarks/results/ferrumscore_s0_dock_profile_2026-12-09/profile_worker.py) · [S0 panel worker](https://github.com/eightmm/FerrumDock/blob/acd814a656ee1d2f961a9d985ac10661b946b30c/benchmarks/results/ferrumscore_vs_vina_dev_2026-12-09/s0_worker.py) · [Archived Vina-profile baseline](../cuda_budget_sweep_2026-12-09/RESULTS.md)

Historical note. The original study code, source digests, original checksums, reproduction commands and study-specific build launcher belong to the pinned pre-removal checkout. View the byte-exact original materials in the [original study directory](https://github.com/eightmm/FerrumDock/tree/acd814a656ee1d2f961a9d985ac10661b946b30c/benchmarks/results/ferrumscore_s0_dock_profile_2026-12-09). That commit pins these materials and does not identify the revision that built the measured binaries.

## Conclusion

1. The CUDA opt00 solver dominated the completed traces after cold module loading.
2. Replay kernels and memory transfers contributed little to measured device activity.
3. Stream API wait overlaps kernel execution. It is not an independent host cost.
4. Both 16×5 controls retained exact effort and artifacts. Both traced 128×30 candidates completed within the cap.
5. The interrupted panel supplies descriptive counts for terminal keys only.

[Environment and provenance](environment.json) · [Scalar measurements](measurements.json) · [Scalar attempts](attempts.jsonl.xz) · [Checksums](SHA256SUMS)
