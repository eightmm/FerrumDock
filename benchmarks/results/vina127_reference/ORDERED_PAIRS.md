# Warp-ordered intramolecular pair gradients

Linux x86_64, working tree based on `ea330151`, shared RTX PRO 6000 Blackwell Max-Q, driver 580.178.04. Jobs use `/tmp/fd-gpu-bench.lock`, which does not control external loads. All comparisons use the same prepared inputs within an arm pair. This is a change to FP32 reduction order, not an output-preserving scheduling optimization.

## Reason for the experiment

Warp OPT-00 evaluates up to 32 intramolecular pairs concurrently. Several lanes can contribute to one atom. Atomic addition protects the updates, but not their order. The new path matches lanes by destination and elects the lowest lane. It reads the starting gradient once, adds each contribution in ascending lane order, and writes once per distinct destination. The warp processes all first endpoints, then all second endpoints, before the next tile. The last partial tile uses invalid keys and full-warp participation. Grid and pair energies, the optimizer formulas, the trial cap, the MC RNG and archive schedule are unchanged. Small gradient differences can change the entire selected trajectory. No cross-platform bitwise guarantee.

## Isolated prototype (not the bundled entry)

Local build SHA-256 `2e6f7ea07eb50bb1a2433a96a8a7c94a6a4d05608c2462b2bb3286e385c4a2a0`, PTX `919919b2dedc6b9141f0706fa321d12094765bdb41f05c4866c3346f6d953e6a`. This build replaced warp accumulation broadly for diagnosis. The ordinary block mapping retained atomics. CUDA library live tests (26) and the CR06 cooperative CPU FP64 endpoint check passed in the isolated copy.

* Selected the 22 tasks with any work or pose discrepancy in the [dynamic scheduling pilot](DYNAMIC_SLOTS.md). Four runs per executable, first two FIFO16 then two dynamic32, interleaving the executables. Ordinary wall seconds 5.430/5.418/5.438/5.474; ordered 12.745/2.302/2.292/2.254. Do not hide the first-run penalty. Within each executable all four pose-file hashes agreed per task. The ordinary build had a work difference on one task, the ordered build on zero. Across executables all 22 pose files and best scores differed. This is a selected diagnostic panel, not proof of determinism or accuracy.
* [10k library](RESIDENT_10K.md) first 1,000 tasks in 16 batches (64 × 15 + 40), seed 42, 3PTB common receptor, native 1024×15 local 128, inflight 16, 9 modes. Prototype 40.983 s (24.40/s) vs Uni-Dock 1.2.0 balance GPU batch 75.278 s (13.28/s); 1,000 completions each. Comparing the prototype to the prior FIFO16 run, 799 pose files and 454 printed best affinities differed. This common-receptor benchmark measures throughput only.

## First integrated entry — rejected (CUDA 700)

The integrated implementation is opt-in only: `screen --backend cuda --resident-mc --optimizer opt00 --ordered-pair-gradients`. The new entry is not used by the default warp, block, steric, ragged or standalone optimizer paths. The bundled module contains 41 entries. PTX `a0f0b4200f95cbbb9bc8b70e39679c90556667b9c7cc2b4a8d3e5ae054021041`, source `d8505296c50d9590ff02fb00050141e25d5e1702e6a5b9f6dbe3ef1bcf6cc8c9`, manifest `d01f3194729957b76f4333cda002516f73419987c27291de321ed26142d340da`; fresh isolated rebuild byte-identical. Frozen release binary `4497ad9fab79c99e1825e6569c1476864629cd0b17cea6074d7d5a8311b8fef7`. Prototype timing and endpoint tests above do not qualify this build.

The ordered arm **failed 1,000/1,000 tasks** over 16 processes, 10.354 s failure wall, zero successful tasks/s. Each process reported CUDA 700 (illegal address) on its first failed snapshot synchronization. Another 240 tasks failed in execution with an unusable session and 744 could no longer create a workspace. Work after failed synchronization is indeterminate. No speedup can be inferred. The same run completed FIFO16 1,000/1,000 in 82.904 s and Uni-Dock 1,000/1,000 in 75.085 s. A separate 240 s test timeout is not a numerical result. The ordered solo/packed test also timed out after 600 s including lock acquisition; its executable predates the revised PTX. This build must not be used for production.

Panel v2 on the same failed build completed the ordinary seed 42 arm (121/121 in 40.083 s; symmetry-aware Top-1/9 79/103, direct 73/100 at 2 Å). Both ordered runs (seeds 42 and 43) failed 121/121 with one CUDA 700, three further execution errors and 117 grid failures per seed. The job timed out before a second baseline was recorded. These failures cannot be treated as measured poses.

## Revised integration — rejected (timeout)

Restore the isolated kernel's runtime block-width expression, 256-thread compilation bound and uniform pair-tile loop condition. The host still requests exactly 128 threads (four warps) per block. The revised PTX SHA-256 is `7a5fa0bc722fd037c1e4b8d26eac8223c32b9f9aa5364429454e5f400b83133e`, source `907a4a004259abd31a9e02f11bc0b9f52010b88fb7275f409dcc2befe31325f7`, manifest `28868cbd10725139d4aadd4da0f542eaf74c2e88277e154ee1cdaae775dd6387`. The ordered entry, `run_opt_for_mc`, `run_bfgs_group_cfg` and `eval_chart_pose_group` matched the isolated warp implementation after normalizing names, block labels, local depot symbols and comments. This is not proof of equivalent generated machine code, runtime behavior, or the precise cause of CUDA 700. The ordinary snapshot control passed. After lock acquisition, the hash-identified ordered test on 3PTB completed nine zero-iteration initialization evaluations and the initial gradient-norm comparison, but did not return the four-step snapshot before the 50 s timeout. The larger replay gates were not run. A full-mask shuffle variant with a separate entry (`e04e09b1…`) also timed out at the four-step launch. The same endpoint probe on the isolated warp prototype passed in 2.44 s.

## Shared warp entry — numerical smoke passed

The current 40-entry module uses the existing `fd_vina_mc_chunk_warp_f32` with a uniform, full-mask reduction selected by private history bit 30 only for validated ordered OPT-00 MC. The host rejects caller-supplied bit 30. Ordinary runs retain atomic accumulation. PTX `ded3c7a901632a1f8f4282c7e6c958ec44ec940cc2e33114d0c40b179a818566`, source `fedd3d2558c08a2a7c11c1aa6c747998bdb8b52e28cf1c574c4260d1f850f582`, manifest `6d502d0fa9b40ddc2c23e9c9313cc9c8aa1f2c1e09dbf59548bb05172641ad09`. Fresh PTX and manifest reproduction passed.

Nine-chain 3PTB and 1HSG probes passed initial gradient-norm comparisons, CPU endpoint rescoring and four-step versus split 2+2 replay. Cumulative evaluations (31,469 and 33,724) matched the isolated probe. All five CR07 tests including ignored hardware cases passed in 6.69 s. Separately, `fd-cuda --lib` passed 107 tests with 26 ignored. Release `f0a11d03985b667b580162d96670010050fa71c5ec82ce3d3a5fcbe0bc0793b6` completed all five smoke runs (1, 16, 22, 22, 128 tasks; overlapping inputs). Every run drained and released credits. The two 22-task diagnostic runs (FIFO16, dynamic32) reproduced pose hashes and evaluation counts (44,731,688 each). The 128-task prefix took 4.469 s (28.64/s; 260,845,658 evaluations), one process, no matched comparator. The CLI solo/packed replay test also passed. These checks do not establish panel accuracy, sustained throughput or the cause of the separate-entry failures.

### Matched 1,000-ligand timing (shared release)

First 1,000 unique ligands of the [10k library](RESIDENT_10K.md), common 3PTB grid, seed 42. Same order, 15 batches of 64 plus 40, one process per batch per arm. Native OPT-00, 1024×15, local cap 128, window 16. Process wall sums exclude GPU lock waits and external preparation. Uni-Dock 1.2.0 balance uses 384×40; actual internal effort is unreported.

| Arm | Completed | Wall s | Ligands/s | Poses | Actual proposals | Evaluations |
|---|---:|---:|---:|---:|---:|---:|
| Atomic | 1000 | 84.32738 | 11.86 | 9000 | 15,187,860 | 2,039,518,928 |
| Ordered | 1000 | 38.69683 | 25.84 | 9000 | 15,186,855 | 2,039,336,135 |
| Uni-Dock | 1000 | 75.44141 | 13.26 | 8462 | — | — |

Ordered won all 16 matched batches against both controls: 2.18× atomic, 1.95× Uni-Dock. This is timing only, not equivalent quality. Compared with atomic, 885 pose hashes, 483 best affinities, 899 evaluation counts and 743 proposal counts changed. Atomic and ordered had respectively 15,511,965 and 15,510,364 truncated solves, 1,056,091 and 1,056,381 failed solves, and zero gradient-converged solves. Neither task completion nor a shared nominal proposal limit establishes convergence.

### Sustained 10,000-ligand run (shared release)

Same ordered release, full [10k library](RESIDENT_10K.md) in one process, same order, receptor, seed and native settings. All 10,000 completed with 90,000 poses in 327.40 s external wall (**30.54 ligands/s**); peak process RSS 170,724 KiB, not GPU memory. No cancellations or failed tasks; pipeline drained and credits released. One grid build and 9,999 hits, 769 resident waves, no workspace reuse or dynamic refills. The first 1,000 task IDs, pose hashes, evaluation counts, proposal counts and failed solve counts matched the separate 16-process ordered arm exactly.

20,393,418,181 evaluations; 10,124,258/10,240,000 chains and 151,863,870/153,600,000 proposals completed. All 165,688,617 local solves were either truncated (155,091,054) or failed (10,597,563); zero gradient-converged. No direct refinement. The historical 768.02 s run used another binary and workspace reuse, so the 2.35× ratio is not an isolated kernel comparison. No matched Uni-Dock 10k result, peak VRAM, fault recovery or docking quality measurement in this run.

### Paired redocking panel (same release)

Panel v2 (82 development, 39 held-out targets; previously examined), seeds 42 and 43. One 121-target screen per arm and seed, reversing arm order for seed 43. All 484 tasks completed. Screen wall excluding RMSD analysis and lock waits: atomic 80.728 s, ordered 47.710 s (1.69×). Evaluations 493,185,704 vs 493,156,492, proposals 3,650,970 vs 3,650,820, failed solves 247,968 vs 248,231, gradient-converged solves zero for both.

Hits at ≤2 Å, 242 runs per arm. Symmetry uses RDKit chiral substructure matching throughout. Intervals are paired percentile bootstrap differences (ordered minus atomic), resampling 121 targets with both seeds together, 10,000 draws, NumPy seed 42.

| Metric | Atomic | Ordered | Gains/losses | Δ pp [95% interval] |
|---|---:|---:|---:|---:|
| Symmetry Top-1 | 152 | 152 | 5/5 | 0 [−2.89, 2.89] |
| Symmetry Top-9 | 210 | 210 | 9/9 | 0 [−3.72, 3.72] |
| Direct Top-1 | 144 | 141 | 5/8 | −1.24 [−4.55, 1.65] |
| Direct Top-9 | 206 | 203 | 8/11 | −1.24 [−4.55, 2.07] |

Held-out symmetry Top-1 fell 52→50/78 and Top-9 rose 68→70/78. At ≥13 torsions Top-1 fell 15→13/48 and Top-9 32→30/48. These exploratory subgroups and equal pooled counts do not establish equivalence. No PoseBusters validity measurement. Keep ordered opt-in pending broader testing.
