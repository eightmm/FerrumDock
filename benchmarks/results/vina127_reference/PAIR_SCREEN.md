# Ordered screening: 10k replay and intramolecular gradients

Working tree based on `ea330151`, RTX PRO 6000 Blackwell Max-Q, driver 580.178.04, compute 12.0. Host Rust 1.100.1, kernel Rust 1.99.1, sm_75, unchanged build math. All screens use the common 3PTB receptor; timing and replay only, not redocking accuracy. External preparation and GPU lock wait excluded.

## Integrated Armijo projection gate, not a new pair kernel

`data/local/speed8/control` SHA-256 `af7f9a92ffb4a481a11c8843c40574875377dfa8103d3ed454ad164e302836ab`, PTX `93605bb3efc1d72dcdc16b7597e944e9ad2950cf4343b33dd07786f6296c16ba`. One process, [same 10,000 distinct inputs](RESIDENT_10K.md), original order, seed 42, Vina FP32, ordered resident OPT-00, 1024×15 local cap 128, 9 modes, window 16, output worker, no reuse or dynamic slots. No warm-up subtraction. Wall 450.13 s, **22.22 ligands/s**, peak host RSS 170,740 KiB. 10,000 completed, no failed or cancelled tasks, drained and credits released, 769 waves, 9999 cache hits and one miss. All task IDs in order, 90,000 poses, all 10,000 PDBQT SHA-256 hashes and all effort fields equal to the [historical ordered run](ORDERED_PAIRS.md). 20,393,418,181 evaluations, 151,863,870 proposals, 165,688,617 local solves (155,091,054 truncated + 10,597,563 failed, zero gradient convergence). No direct refinement. The sum of overlapping CUDA events is not wall time.

The prior 327.40 s / 30.54 ligands/s result is faster. The [128-task paired speedup](DENSE_BFGS.md) does not establish sustained 10k improvement. Per-task manifest search means by input position:

|1-based rows|historical ms|new ms|new mean evaluations|
|---|---:|---:|---:|
|1–6000|28.715|26.693|2,039,283|
|6001–7000|28.986|30.123|2,039,501|
|7001–9000|28.320|80.867|2,039,464|
|9001–10000|28.455|55.611|2,039,288|

Rows 7001–9000 averaged 20.85 atoms and 4.31 torsions, versus 20.93 and 4.34 for rows 1–6000. Mean kernel event time rose from 166.51 to 349.71 ms. Host preparation means stayed near 3 ms. No device telemetry was captured during the 10k run; timing alone does not establish contention, thermal throttling or a software regression. There is no matched Uni-Dock 10k measurement.

## Paired investigation of the slow interval

Four nonoverlapping 256-task slices, zero-based offsets 0, 7000, 8000 and 4000, original relative order, alternating which binary goes first, one invocation per arm per slice, no warm-up subtraction. Compared Speed7 `before` and `after` from [DENSE_BFGS](DENSE_BFGS.md), not the newer isolated pair variants. 2,048/2,048 complete; all pose hashes and effort fields matched the 10k replay. Before 35.049 s (29.22/s), after 32.123 s (31.88/s, +9.11%). Both affected slices ran normally again: 30.47 → 32.91/s and 28.37 → 31.06/s. The slowdown did not recur on those ligands in short runs. This does not rule out sustained-load effects. GPU clock snapshots at the start and end of the short runs were 2317 MHz, not measurements from the long run. Raw `slowcheck/paired.csv` includes these snapshots (SM MHz, °C, W, used MiB, GPU utilization %).

## Boundary check

The ordered resident CR07 initial-gradient check now also truncates the 1HSG numerical test descriptor to 0, 1, 31, 32, 33, 63, 64 and 65 pairs. Nine starts per width exercise partial blocks, empty, full and partial tiles against the thread-per-pose oracle. These synthetic subsets are never used for docking. The existing full 3PTB and 1HSG split-chunk replay and independent CPU endpoint checks remain intact. The baseline passed on device.

## Integrated ordered variant

Only exact zero-vector elision was retained for the opt-in ordered path. The default atomic policy and existing scientific settings remain unchanged. After integration, a clean rebuild reproduced the PTX and manifest byte for byte, and the PTX matched the isolated sparse pilot (`86641d8c2bd9a145f02c0d225cb710fee58d3b9a6c4c6915c92824d874447cf7`). Integrated source digest `b87b0e432a90d8fc5ac3076feb9f36a75086b9a083777bff53ba27d452169c6f`, manifest `3009da53955f8f74b48f3260bc51e47ccce7b084e5eb0fdf46a4e7656225b276`. This kernel was **not** used in the 10k replay above.

The integrated release executable also matched the sparse pilot SHA-256 below. Formatting, strict workspace Clippy, release build and CLI smoke checks passed; workspace and three example suites reported 1,156 passed and 100 ignored.

Driver resource attributes were identical for the control, sparse and combined PTX: standalone warp BFGS 194 registers and 560 local bytes per thread; resident warp MC 255 registers and 1,320 local bytes per thread. Both reported zero static shared memory. With 128 threads per block, 0 dynamic bytes for standalone and 3,360 for resident (21 atoms), both reported at most two active blocks per SM (8/48 warps, 16.7% theoretical ceiling). These values do not measure achieved occupancy, instruction count or memory traffic.

## Follow-up: two contributions per warp loop

Isolated same-host-source builds `3e28dee9667c156d756ba682ba133d7a3f92f9cb67cc0b0874aa9c38975fc85b` (sparse) and `ff38e72a2de62d1d27bce3d09d0c820f3f108650221f144a9035c3f21a96cb4b` (sparse + dual, PTX `b7a40eecc51da651e256c20c19cd8784858833a0402709a54362b7e90acab1fb`). No receptor reuse changes in either build. The variant fetches two peer contributions per iteration but still adds in ascending lane order. Same ordered 1024×15, cap 128, window 16, output worker, seed 42. Exclude one warm-up per arm per cohort and alternate process order. All 7,864 tasks including warm-ups completed with identical pose hashes and effort per ligand within cohort.

| Cohort | Timed pairs | Sparse / variant ligands/s (median wall) | Paired throughput change range |
|---|---:|---:|---:|
|128 mixed|4|31.02 / 31.14|+0.17 to +1.04%|
|44 flexible|4|11.25 / 11.36|+0.30 to +1.43%|
|1,024 distinct|2|32.89 / 33.38|+0.46 to +2.57%|

All ten pairs favored the variant, but the largest cohort had only two timed pairs. Keep the variant isolated: no bundled PTX change or sustained throughput claim.

## Host receptor reuse (no PTX change)

Compared the sparse baseline above with release `1ae10b7b87bcb748ea7d8cc70aa59552153344b52cdfd0d045916d24751375ab`, same workload, pairing and warm-up exclusions. Each preparation still reads and checks both files. Reuse requires a live, validated molecule and matching manifest and PDBQT hashes. All 7,864 tasks including warm-ups completed with no within-cohort change to pose hashes or effort fields.

| Cohort | Timed pairs | Baseline / reuse ligands/s | Median summed preparation ms, before / after |
|---|---:|---:|---:|
|128 mixed|4|31.06 / 33.15|382 / 152|
|44 flexible|4|11.24 / 11.50|139 / 59|
|1,024 distinct|2|33.78 / 36.19|3,049 / 1,186|

On 1,024 tasks, median wall fell from 30.315 to 28.298 s. Throughput gains were 6.94% and 7.31%; summed search times were nearly unchanged (25.882 vs 25.857 s). This is primarily a host preparation gain, not a faster GPU kernel. Managed peak host charge increased by 384 bytes, not a measurement of RSS. The two experiments have separate controls and their percentages are not additive.

### Full 10k receptor-reuse replay

The same ordered 1024×15, local 128, single-process 3PTB screen completed 10,000/10,000 in 279.48 s external wall (35.78/s; internal 35.791/s), peak host RSS 155,500 KiB. No failures or cancellations; 769 waves, 9,999 grid hits, one miss, drained and credits released. All 10,000 pose hashes and effort records matched the historical ordered run: 90,000 modes, 20,393,418,181 evaluations, 151,863,870 proposals completed, 155,091,054 truncated and 10,597,563 failed solves, zero gradient convergence. The previous sparse run took 334.02 s. Preparation fell from 30.36 to 11.54 s, but search also fell from 292.60 to 258.63 s. These separate runs do not isolate the effect of reuse; use the paired results above for attribution. Common-receptor timing only, not a redocking-quality or Uni-Dock comparison.

## Integrated sparse GPU regression

66 passed, zero failures on one device: CR06 2, CR07 8, CUDA library 27, screen 12, real-PDB dock 11, Vina reference 6. The two-device test was excluded.

## Full sparse replay

The subsequent single-process run with the sparse executable completed **10,000/10,000** in 334.02 s (29.94/s external wall, 29.946/s internal), 170,896 KiB peak host RSS. All 10,000 pose hashes and every effort field matched the original ordered records, including 20,393,418,181 evaluations and 90,000 modes. 769 waves, 9999 hits, one miss, no failures or cancellations, drained with all credits released. Same options as the initial replay. The 450.13 s control was affected by a late slowdown not reproduced in the short tests. These separate runs do not isolate a 10k speedup. The new result did not surpass the historical 327.40 s run.

## Ordered resident sparse pilot

Isolated CLI SHA-256 `f3de50c6b470bfb7444e69cd609b41f8a6536b4ef8de04377e81c5592a14c55a`, same host sources as control. CR07 boundary and replay test passed. Same 128 distinct ligands and options as the previous paired run, one warm-up per arm, four alternating pairs. Median process wall 4.23242 → 4.12494 s (30.24 → 31.03/s, +2.61% throughput); all four pairs improved. All 1,280 tasks including warm-ups matched control PDBQT hashes and effort fields; each invocation used 260,845,658 evaluations. These measurements concern this sample only.

On the 44 distinct mixed-library ligands with ≥13 torsions and ≤64 retained atoms, same options and repeat policy, wall 4.25407 → 3.93318 s, 10.34 → 11.19/s (+8.16%). All four paired time reductions were 7.53–7.81%. All 440 tasks including warm-ups matched poses and effort. Each process spent 89,354,819 evaluations. This fixed receptor experiment does not measure pose quality.

The 1,024-task follow-up concatenated four distinct 256-row slices (offsets 0, 4000, 7000 and 8000) into one process per arm per repeat. This differs from the four separate processes above. Warm-ups 31.057 s control and 30.381 s sparse excluded. Alternating timed pairs (control → sparse): 37.205 → 31.590 s and 31.707 → 30.475 s. Across two timed processes per arm, 29.72 → 33.00 ligands/s (+11.03% throughput). The two paired gains were +17.78% and +4.04%; the slower first control heavily influences the aggregate. All 6,144 tasks including warm-ups agreed with the first control on PDBQT SHA-256 and all effort fields, 2,087,862,322 evaluations per process. Both pairs favored sparse, but two repeats do not establish a stable effect size.

## Isolated pair experiments

Standalone ordered BFGS warp microbenchmark as in [the dense sweep](DENSE_BFGS.md), four Vina fixtures, 64/1024/4096/16384 poses, one warm-up and three timed calls per width per process, mirrored order across two processes/arm. Pair-tile order is all first endpoints then all second endpoints, ascending contributing lane within each endpoint group, not serial CPU accumulation. Below are CUDA-event medians for 16,384 starts, not application times.

|fixture|pairs|control ms|skip zero vectors ms|peer-mask shuffles ms|
|---|---:|---:|---:|---:|
|3PTB|6|13.00|13.01|13.14|
|1STP|55|24.09|24.04|24.94|
|1HSG|786|111.47|96.41|120.98|
|10GS|403|72.20|67.95|77.22|

A separate two-source unroll kept full warp masks and ascending contribution order, loading the next two vectors before accumulation. At 16,384 poses its own controls → trial were 12.99 → 13.07, 24.12 → 24.02, 111.71 → 106.72, 72.30 → 70.16 ms in table order. PTX `129d87f05482cca59ec6fe3c216a590574c1dba0f9a4e6ae37a17629753b465d`.

Combining sparse accumulation with the two-source unroll (isolated PTX `b7a40eecc51da651e256c20c19cd8784858833a0402709a54362b7e90acab1fb`) matched 96/96 sparse batch receipts. In another mirrored run at 16,384 starts, sparse → combined medians were 13.05 → 13.05, 23.96 → 23.93, 96.50 → 93.17 and 68.29 → 66.97 ms. The additional unroll remains isolated; no corresponding end-to-end benefit demonstrated.

Each of the three individual variants matched 96/96 corresponding timed batch result digests and work counts. Peer-mask loops were slower in every cell. Sparse accumulation leaves all validation and energy evaluation intact; a finite all-zero vector uses the sentinel instead of contributing to either endpoint. This can affect signed zero and is not a general bitwise proof. No early cutoff approximation or chemistry change. PTX sparse `86641d8c2bd9a145f02c0d225cb710fee58d3b9a6c4c6915c92824d874447cf7`, masked `5be4393a9264b395183ae2532f520dc5e4edb8c29104cfb3478065f57d934d4f`.
