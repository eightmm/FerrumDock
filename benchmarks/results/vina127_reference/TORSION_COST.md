# Warp torsion probes

Isolated experiments based on `ea330151` with the same control and timing protocol as [candidate cost](CANDIDATE_COST.md). Shared RTX PRO 6000 Blackwell Max-Q, ordered FP32 Vina OPT00, 32/32, seed 42, 1,024 × 15, cap 128. Timing only. One warm-up per arm and cohort excluded from rates. Four alternating timed pairs for 128 and 44 flexible inputs, two pairs for 1,024. Each variant passed two CR06 and seven CR07 tests with its own embedded PTX; the CR07 timing benchmark was excluded.

## Trigonometry

For 2–32 torsions each warp lane precomputes one sine/cosine pair and broadcasts it at the original joint position. Keep parent-before-child updates and the existing trigonometric implementation. PTX `8b912e26f06d8d890d83f56a34674830930223537c4979ee23641167c471be68`.

26 processes, all 7,864 tasks completed with matching effort and pose digests. Median-wall rates (control → variant): 128 ordinary 33.509 → 33.505/s; flexible 44 11.671 → 11.825/s (+1.32%); 1,024 distinct 37.183 → 37.067/s (−0.31%). Both large timed pairs were slower. The flexible result alone does not justify changing the general kernel.

## Paired torque projection

When two consecutive joints each move at most 16 atoms, use half a warp per joint for gradient projection only. Reproduce the zero-torque contribution from the former XOR-16 partner before reducing within each half. Larger joints, odd tails and block mapping retain the full-group projection. PTX `5d802593f34425d1ead90683e3d25ce26fc498260e66e413553721e7bc0e4a0b`.

26 processes, 7,864/7,864 completed with matching task, effort and pose digests. Median-wall throughput:

| Input | Control/s | Paired/s | Change |
|---|---:|---:|---:|
|128 ordinary|33.726|33.951|+0.67%|
|44 flexible|11.669|11.830|+1.38%|
|1,024 distinct|37.110|37.692|+1.57%|

Both large pairs improved (27.624 → 27.166 s and 27.563 → 27.168 s), with 2,087,862,322 evaluations per process. The small effects warranted a longer paired replay. No bundled kernel change.

### 10,000-input replay

Frozen binaries, original file inputs (not the pack reader), 32/32, two 128-input warm-ups excluded. All four 10k processes shared one task/effort/pose digest, 20,393,418,181 evaluations each and 734 MiB sampled peak process VRAM. Both orders were retained:

| Run order | Control wall, s | Torque wall, s | Control/s | Torque/s |
|---|---:|---:|---:|---:|
|Torque first|282.36|345.09|35.42|28.98|
|Control first|273.26|270.26|36.59|37.00|

Aggregate throughput 36.00 → 32.50/s (−9.7%). Search accounted for most of the first-pair difference (261.35 vs 322.15 s). The cause of the slowdown is unverified. Do not discard the first run or promote the variant based on the second. Keep the original kernel.

## Driver attributes

Control / trigonometry / paired torque: standalone BFGS registers per thread 194/195/197, local bytes 560 each. Resident MC registers 255 each and local bytes 1320/1328/1320. At 128 threads and 3,360 B dynamic shared memory for a representative 21-atom resident launch, all three returned the same two-block per SM upper bound. These are not measured occupancy, spill traffic or evidence of a register bottleneck.
