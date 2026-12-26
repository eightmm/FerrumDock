# Native resident MC follow-up (not the Vina 1.2.7 oracle)

Working tree based on `ea330151`. The quality, cap and screening runs use the frozen native executable `4f9bbcafc028c6d5f51b3d70bf350d5769ede56d066f58f9e66096c51143587c`, **before** the host counter guards and exchange primitive. Neither exchange nor the normalized CPU comparator was used to generate those poses. Single shared RTX PRO 6000 Blackwell Max-Q (driver 580.178.04); cooperating processes serialized on `/tmp/fd-gpu-bench.lock`, not exclusive machine access. Times are process wall sums, not CUDA events.

## Pocket-v1 redocking

139/308 prepared PB2 complexes, seeds 42 and 43, 834/834 completed. Each seed rotates arm order. Crystal coordinates were evaluated only after docking; the isolated runner omitted the co-crystal fixture's 0.002 Å starting-coordinate equality check, retaining serial and element checks. Chiral RDKit substructure symmetry, receptor-frame RMSD ≤2 Å, at most nine outputs. No PoseBusters validity or joint success measurement. This previously used subset is not a blind holdout or the strict 111. For an all-308 preparation-inclusive RMSD rate the denominator would be 616 per arm, with 338 unprepared cases counted as misses.

| arm | symmetric top 1 / 9 of 278 | direct top 1 / 9 | ≥13 torsions of 50 (symmetric) | seconds | completed proposals | joint evaluations |
|---|---:|---:|---:|---:|---:|---:|
| opt00 384×40 | 144 / 221 | 138 / 220 | 22 / 27 | 421.424 | 4,186,400 | 540,603,591 |
| opt00 1024×15 | 146 / 227 | 139 / 224 | 23 / 28 | 209.977 | 4,186,875 | 564,854,126 |
| Uni-Dock 1.2.0 balance | 151 / 210 | 145 / 210 | 19 / 25 | 463.838 | not instrumented | not instrumented |

1024×15 vs balance paired differences in percentage points: top 1 −1.80 [−6.47, 2.88], top 9 +6.12 [1.80, 10.79]. Bootstrap 10,000 target resamples with both seeds kept together (Python Random 42, percentile indices 250/9750). Top 1 by seed 73/73 vs 78/73. The 2.21× wall ratio is not a matched-work or matched-quality speedup. Native requested 4,270,080 proposals per arm. No assertion of top-1 superiority.

## Termination and optimizer controls

On every native row, local solves minus failed minus truncated was zero. At 1024×15: 294,676 failures and 4,295,775 truncations; 384×40: 194,718 and 4,142,945. The counts include initialization. A truncated finite solution may supply a candidate but is not gradient convergence. The new checked `McLocalSolveCounts` validates per-chain identities before accepting native homogeneous or ragged results. It does not distinguish line-search from numerical failure within the combined device counter.

Four fixtures (3PTB, 1STP, 1HSG, 10GS), seed 42, 1024×15, 16/16 runs completed. All four settings had **zero** gradient-converged solves, checked against each manifest. Iteration and evaluation limits both follow `--local-evals`.

| optimizer / cap | truncated | failed | evaluations | seconds |
|---|---:|---:|---:|---:|
| opt00 / 128 | 62,134 | 4,128 | 8,163,202 | 3.26 |
| opt00 / 256 | 58,172 | 7,817 | 15,786,567 | 5.04 |
| opt00 / 512 | 37,857 | 24,354 | 26,515,651 | 8.56 |
| opt01 / 128 | 64,161 | 1,811 | 8,338,729 | 3.31 |

Raising the cap alone is not a fix. Keep defaults; next instrument the last gradient, accepted displacement, line-search residual and failure status at identical starts. Do not loosen tolerance to relabel truncations.

FD009 `--grid-repeats 1 --lbfgs-history 1,3,5,7,11 --skip-dock --box-clamped`: CPU FP64 m=1 matched-start control, four Vina and two Vinardo fixtures ×64 starts each. Mean evaluations 127.74 Armijo, 123.17 cautious weak Wolfe with Armijo fallback, 126.97 cautious with first trial normalized to inverse direction norm. Normalization lowered mean final search objective in all six pairs (3PTB/1STP/1HSG/10GS Vina: 12.96→7.79, 22.51→15.06, 55.85→43.00, 23.09→11.74; 3PTB/10GS Vinardo: 11.85→9.24, 26.93→16.66). All three arms converged 0/384. This isolates one RILC-inspired rule; not exact RILC-BFGS, GPU implementation, final affinities or docking quality.

## Same-receptor throughput (timing only)

`benchmarks/screen_batch_compare.py --arms fd_screen_rmc_1024x15 unidock_gpu_balance_batch --seeds 42 --batch-max 64` with the 3PTB receptor/box and 139 prepared pocket-v1 ligands (distinct canonical isomeric SMILES checked separately), groups 64/64/11. Unrelated ligands: no redocking RMSD. Both produced 139/139 parseable outputs. Native `screen` 45.216 s (3.07 ligands/s), Uni-Dock `--gpu_batch` 31.278 s (4.44/s). The native cache had 136 hits, three misses. Native reported 66 packed launches covering 138 tasks, zero ragged packed launches and 282,197,884 evaluations. Thus 64 inputs per process is **not** 64 per GPU launch. Inspect packing and per-chain cost before changing batch limits. Single pass, not a 1k–10k library measurement. Staging is outside subprocess timing; per-task wall is amortized, not latency.

## Exchange boundary

`GpuStericEpoch::exchange` is a separate experimental call after settlement, not a CLI strategy. Four 128-thread blocks; destination λ, source current pose, unique scratch, FP32 joint evaluation, FP64 acceptance comparison against host T log(u). Both active endpoints are charged even when invalid, matching cooperative bank behavior rather than the separate replica controller's short circuit. Only current walkers and destination-scored current energies/gradients change on acceptance. Fixed-slot best and RNG stay put. Extra 128 B upload and 64 B readback per exchange beyond regular chunk traffic. PTX `55c836021ceaf6a7403e4e6c6d3da860582e55e30aba5d63ac3f06d4709621b9`, source `ae7b5802c3bdb977a5c4f9eb9b14b19ddd54278b27ab56a829ff9d74cf9236af`, fresh rebuild byte-identical. Live tests covered both parities, independent fixed-coordinate energies, invalid destinations, the protected last evaluation, and two eight-proposal intervals with eight torsions. No performance/occupancy claim. The end-to-end cooperative controller still needs interval, domain-separated RNG, reservation, lineage and publication accounting before an RE arm can be enabled.
