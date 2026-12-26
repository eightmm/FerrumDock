# Warp BFGS: where the cycles go

Working tree based on `ea330151`, Linux x86_64, NVIDIA RTX PRO 6000 Blackwell Max-Q, CC 12.0, driver 580.178.04. Rust 1.100.1 host, 1.99.1 device, existing sm_75 build and math flags, no fast-math changes. No change to the reference engine, optimizer choice, step schedule, stopping tolerances, launch ABI or scientific budget.

## Verification

Formatting, strict workspace Clippy and release build passed. Offline workspace plus three example suites: 1,156 passed, 100 ignored. The single-GPU qualification runs passed 66 tests: CUDA library 27, CR06/07 2+8, dock 11, screen 12, Vina reference 6. The combined 480 s run timed out after nine screen passes; the remaining three screen tests and six reference tests passed separately. A lock wait expired before CR06/07 started; both suites passed after reacquiring the lock. No multi-GPU claim.

## Reproduction and scope

```sh
cargo run --release --locked --offline -p fd-cuda --example fd009_optimizer_bench -- --warp-bfgs-sweep > warp.csv
```

The checked-in command measures the installed bundle, not the discarded variants. It uses device 0, Vina FP32 standalone warp BFGS, box-clamped grid, one workspace of 16,384 poses per complex, nested prefixes of the same seed 0xFD009000, local cap 128. Widths 64/1024/4096/16384 each have one warm-up and three synchronized calls. CUDA events exclude copies; wall includes host transfer and conversion, but excludes grid and workspace setup, result formatting and hashing. SHA-256 covers finite Debug-formatted results in input order (same Rust build only), including poses, energy, gradients and counters. No docking or RMSD inference from this microbenchmark.

Local evidence under `data/local/speed7/`. Do not mix timing blocks: other GPU load changed substantially. For example the unchanged 16,384-start 1HSG control median was 1218 ms in the first block and 568 ms in the second. Within-block median differences below are exploratory, not confidence intervals.

## Cycle attribution

Isolated `trace` PTX `946dd2da281f4175767920392570851158532abda0ae64b6dc470c0631473266`, not shipped. `cuda_device::debug::clock64()` brackets the direction matrix-vector multiply, curvature check through update/reset, and all evaluated line-search trials. A lane-zero record in the last scratch vector is copied after stream completion. The denominator begins after initial pose evaluation and ends after result writing. Other work includes vector differences, stopping checks, trial generation, reductions and synchronization. These are sums of per-warp elapsed cycles, including stalls and instrumentation, **not** additive GPU wall time or measured utilization. Width 16,384, three timed calls pooled by cycle count:

|fixture / DOF|pair accumulation|direction %|curvature + update %|trial evaluator %|
|---|---|---:|---:|---:|
|3PTB / 7|atomic|0.56|4.48|89.48|
|1STP / 12|atomic|0.19|3.06|94.04|
|1HSG / 20|atomic|0.04|0.89|98.51|
|10GS / 22|atomic|0.06|1.56|97.46|
|3PTB / 7|ordered|1.62|13.10|69.47|
|1STP / 12|ordered|0.75|11.89|77.18|
|1HSG / 20|ordered|0.20|4.37|92.66|
|10GS / 22|ordered|0.35|7.75|87.44|

Ordered standalone is an isolated host control activating the existing ordered warp policy, not a new public optimizer mode. Its 48 timed result hashes matched the corresponding uninstrumented ordered runs. The four fixtures vary in pair and torsion counts as well as DOF; do not fit a general complexity law to these data.

## Experiments

* Block 1 (`base`, `column`, `fused`): D≤12 column-major inverse Hessian storage retaining original arithmetic indices and j order, then a row-owned update computing the next direction with fallback after a reset. At width 16,384, 3PTB changes were +0.0% and +0.2% time; 1STP +0.1% and +1.4%. Only 25/48 and 23/48 batch hashes matched the baseline. Atomic repeats differed even above D12 where the alternative storage was inactive. No replay guarantee or speed case. Neither variant adopted.
* Block 2 (`gate2`, `shared2`, `base2`): shared 12×12 FP32 matrices for up to eight warps did not help (3PTB +0.4%, 1STP +0.6% time at 16,384); all 48 hashes matched. Not adopted.
* The retained change moves the finite Armijo bound check just after the combined energy reduction in cooperative BFGS. It skips **only the final chart projection** for rejected trials. Coordinates, grid and pair evaluation, and atom gradients are still calculated. A trial is charged once, never rescored. Acceptable energies still require valid derivatives. All other callers pass the maximum finite bound. No new energy-only evaluations or speculative trials.

|fixture|atomic baseline → bound, ms|ordered baseline → bound, ms|
|---|---:|---:|
|3PTB|37.34 → 32.59|14.01 → 12.99|
|1STP|98.48 → 88.98|26.69 → 24.09|
|1HSG|568.07 → 547.66|116.56 → 111.24|
|10GS|375.27 → 353.44|77.60 → 72.23|

Medians for 16,384 starts. Excluding each solve's initialization, 56.24–59.14% of evaluated trials across these sets did not produce an accepted update (`1 - updates / (evaluations - starts)`). This is not the fraction of all proposed steps: chart-invalid or unchanged trials can skip evaluation. Small widths sometimes showed no gain. Atomic `base2` vs `gate2` gave 48/48 matching hashes, 27,689,766 evaluations per arm. `ordered` vs `ordergate` gave 48/48, 27,677,847 evaluations per arm. This does not establish determinism of atomic accumulation.

Baseline PTX `fc0af36bc22180f5797886962c55a29cfcdcc88d3e234f1697189e3fa30999c1`. Integrated PTX `93605bb3efc1d72dcdc16b7597e944e9ad2950cf4343b33dd07786f6296c16ba` matches the isolated gate byte for byte. Integrated source digest `2fda44d7806683481925cf6f97ec972dbe5c10cadb5d97c233379ccedd25f4a1`, manifest `dcdaeb92de31258529f85ae8fe0c5ab53359a9baf39049b0afc7bf5b168cf6bb`. Fresh isolated regeneration reproduced both files.

## Separate energy-only pass (not adopted)

Isolated `energy3` (`179c31a677e9e32b3f39e3e13fa5d17204686e98db5d7d89693662a780bb3b00`) versus ordered `ordergate3` with the retained projection gate. Screen every trial without gradients; recompute coordinates and the full objective/gradient for a passing trial before committing. Same 48/48 timed result hashes and 27,677,847 logical evaluations per arm. The experimental receipt does **not** count extra physical passes: at least 11,428,308 full reevaluations (one per accepted update), hence at least 39,106,155 physical calls. Unsuccessful full rechecks were not separately instrumented.

|fixture|projection gate → two passes, median event ms at 16,384 starts|change in time|
|---|---:|---:|
|3PTB|12.983 → 15.022|+15.7%|
|1STP|24.227 → 27.612|+14.0%|
|1HSG|111.675 → 99.717|−10.7%|
|10GS|72.092 → 72.426|+0.5%|

Slower in 13 of 16 fixture/width combinations. Even 1HSG was slower at 64 and 1,024 starts. This is insufficient to select a policy by pair count. Retain the single-pass gate and test coordinate reuse separately.

## Resident ordered screen

Same 128 distinct ligands from the 10k library (`speed3/sample.json`), 3PTB common grid, seed 42, Vina, resident OPT-00 ordered warp, 1024×15, local cap 128, nine modes, 16 inflight and output worker. One process per run, one warm-up per arm then four alternating pairs. Process wall includes initialization and publication, excludes preparation and GPU lock waits. Old binary `a304ccb5d1a29752c0b4888c28be1ac943208a0b01ed45fc4fcdeba3d28362f9`; new `af7f9a92ffb4a481a11c8843c40574875377dfa8103d3ed454ad164e302836ab`. A separate initial baseline-only invocation was excluded because the new binary had not finished building; the complete paired experiment was restarted.

Median 4.57147 → 4.21435 s, 28.00 → 30.37 ligands/s (+8.47% throughput). All four pairs improved (7.76–8.04% less wall). All 1,280 tasks including warm-ups completed, drained and released credits. Per task, pose-file hashes and every effort field agreed across all ten runs. Per run: 1,152 modes, 1,942,680 proposals, 260,845,658 evaluations, 2,119,724 solves (1,983,018 truncated, 136,706 failed, zero gradient convergence). Timing only, not a new 10k result or docking quality comparison.

Driver function attributes for 128 threads/block: standalone BFGS 192 → 194 registers and 560 → 560 local bytes per thread, resident warp 255 → 255 registers and 1328 → 1320 local bytes per thread. Static shared zero in both builds; resident sampled at 21 atoms (3360 dynamic shared bytes). All variants including the isolated shared Hessian (4608 extra static bytes/block) reported at most two blocks per SM, 8/48 warps, not measured utilization.
