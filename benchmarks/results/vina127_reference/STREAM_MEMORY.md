# CUDA stream width and memory pilot

Working tree based on `ea330151`. One RTX PRO 6000 Blackwell Max-Q (97,887 MiB reported total; 47,689 MiB free at the preflight snapshot only). Frozen `fd` SHA-256 `9f0813737f754e5c7533a658e9a375e83ddf273e1abab186a1f336f3006ae6f0`, unchanged sparse ordered PTX. Worker-local receptor reuse enabled. Same prepared 3PTB screen as the [prior 1,024-ligand comparison](PAIR_SCREEN.md). Seed 42, ordered OPT00, 1,024 chains × 15 steps, local cap 128, nine modes, output worker. Timing only, not redocking accuracy.

```
flock -E 73 -w 1800 /tmp/fd-gpu-bench.lock timeout 1500 \
 python3 benchmarks/resident_memory_sweep.py --binary data/local/speed15/fd \
 --manifest data/local/speed8/slice.json --count 1024 --out new-run
```

Use `--count 256` for the pilot. Each configuration starts with a discarded warm-up. Two timed comparisons reverse process order, reporting tasks divided by median wall. Each process includes CUDA startup, grid build, preparation, search, output and shutdown. GPU lock wait is excluded. The digest includes task order, effort, PTX and pose hashes. Both 128-window arms share the same 24 GiB ceiling so the submission cap can be separated from the host input window. This is not a reservation, nor is the 24 GiB choice a recommended minimum.

`peak_pending_chunks` is the largest number of uncollected handles in a pooled wave, not concurrent kernel execution. `peak_estimated_workspace_bytes` sums checked per-slot workspace charges including cached excess; this excludes grid, driver and context memory. The benchmark samples NVIDIA compute-process memory every 100 ms and filters on the child PID. The largest sample is a lower bound on peak, not device-wide utilization or a driver allocation trace. Host charge is a scheduler metric, not RSS. Do not compare summed overlapping CUDA events as wall time.

## First 256 unique ligands

3,840/3,840 tasks completed over 15 processes including warm-ups. All process digests matched, 521,844,082 evaluations each. Timed peaks and median-wall rates:

| Cap / window | Pending peak | Estimated workspace MiB | Sampled process MiB | Ligands/s |
|---|---:|---:|---:|---:|
|16 / 16|16|30.04|694|32.98|
|32 / 32|32|61.29|732|33.29|
|64 / 64|64|125.20|814|32.28|
|128 / 128|128|248.72|974|34.35|
|16 / 128|16|33.41|696|32.89|

The largest observed process sample was under 1 GiB. No evidence the original 4 GiB ceiling was binding. The 64-stream repeats varied from 30.19 to 34.69/s; the two-repeat pilot is not a stable estimate of a small speedup.

## 1,024 unique ligands

All 15,360 tasks completed. The 15 process digests matched; each process reported 2,087,862,322 evaluations. Single-GPU screen regression: 12 passed, two-device test excluded. Workspace: 1,128 passed, 100 ignored.

| Cap / window | Pending peak | Waves | Workspace MiB | Sampled process MiB | Ligands/s |
|---|---:|---:|---:|---:|---:|
|16 / 16|16|79|30.30|694|36.06|
|32 / 32|32|36|61.47|732|37.18|
|64 / 64|64|17|125.20|814|37.25|
|128 / 128|128|9|248.72|974|37.33|
|16 / 128|16|95|34.58|698|31.27|

32/32 gave +3.09% over 16/16; 128/128 added only 0.41% over 32/32 and used 242 MiB more observed process memory. The 16/128 control ranged from 27.92 to 35.54/s. Prefer 32/32 for the next common-receptor experiment, not a new general default. The sweep varied budget ceilings too; it does not show that a higher byte budget is needed. No sustained 10k or multi-device extrapolation.

## Pair tables at 32/32 (isolated builds, not adopted)

Same GPU, seed, ordered FP32 workload, output worker and 8 GiB ceiling. Two isolated variants append read-only data to the per-ligand pair buffer, updating capacity estimates, initial upload and workspace rebind. Only the experimental ordered MC path consumes the extra data. No fast-math change.

* `pre`: preclassify hydrophobic and hydrogen-bond flags and store both radii, retaining `(r - ra) - rb` rather than subtracting a rounded sum. PTX `49cb2effb6fda062b816cff67cd6f82b08545a289f4cf5e04b92fb609ed12dc3`.
* `linked`: precompute endpoint adjacency masks for each 32-pair tile and intersect with the warp ballot of nonzero contributions. Keep a then b endpoint order and ascending lane reduction. This tests tile masks, not full per-atom CSR. PTX `f07efa2f0c54bc7950cef86991851f282abc725de4a419825c3ee95a259e75cb`.

| Unique inputs | Timed runs per build | Baseline/s | Preclassified/s | Tile masks/s |
|---|---:|---:|---:|---:|
|128|4|33.73|33.50|33.29|
|44 flexible|4|11.67|11.52|11.51|
|1,024|2|37.16|37.08|36.74|

Reverse order on alternate repeats; one excluded warm-up per build and cohort. Wall includes process launch and exit detection (Python timed wait may add up to about 50 ms). Across 39 processes, 11,796/11,796 tasks completed with identical within-cohort effort and pose digests, checking PTX identities separately. Both variants passed the GPU ordered-gradient tail/CPU endpoint test and workspace rebind test. On 1,024 inputs each process used 2,087,862,322 evaluations; all three timed process peaks sampled at 732 MiB. Estimated peak workspace was 61.475/61.529/61.502 MiB. No measured gain; no integrated kernel or default change. No inference of bandwidth saturation from these timings. Baseline candidate selection accumulated 2.975 s within 25.014 s search, potentially overlapping device work; this is not a recoverable wall-time estimate.
