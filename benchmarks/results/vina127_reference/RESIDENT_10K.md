# Resident MC: workspace reuse, 10k screen and optimizer controls

Working tree based on `ea330151`, Linux x86_64, one shared RTX PRO 6000 Blackwell Max-Q (CC 12.0, driver 580.178.04). Single measurements unless specified. GPU benchmark lock does not exclude external applications. These are not matched-quality docking tests.

## Same-receptor screen

Frozen pilot executable SHA-256 `9f5e80257e02957e5ef70e6646ac60c873f51c2eb3ecea84e292c0353cf7ccda`, PTX `55c836021ceaf6a7403e4e6c6d3da860582e55e30aba5d63ac3f06d4709621b9`. This predates the new OPT-01 PTX and the tighter per-group reuse guard. Reuse was always enabled in this binary; use `--reuse-workspaces` to request it in current sources. Fixed 3PTB receptor and fixture box, seed 42, CUDA Vina, opt00, resident MC, 1024×15, local cap 128, 9 modes, inflight 16, output worker, no direct refinement. Process wall includes startup and output, excludes external preparation and pack verification.

* Sorted 248-ligand panel from [the preceding experiment](HETERO_SCREEN.md), descending torsions then atoms: control 34.030 s; pooled 34.198 s (232 rebindings); ragged 61.831 s. All completed. Pooled vs control: 247/248 pose files equal; `pb_6YT6_PKE` had 114 fewer evaluations, same printed best −7.913. Unsorted pooled vs previous stream: 248 identical files, 181 fewer evaluations across `pb_6YT6_PKE` and `panel_1c1b`. Neither a speedup nor general bitwise equivalence established.
* External RDKit/Meeko preparation of local example collections produced 10,328 distinct passing canonical keys, 10,151 with ≤64 retained atoms and ≤16 branches. An initial unfiltered build failed on an oversized input. Shuffle the eligible set with Python seed 42, take the first 10,000 (WEHI 5954, NCI 2892, other CSV 724, SDF 430). 471 distinct atom/branch count pairs, 3–64 atoms (median 21), 0–16 branches (median 4). Counts for 0–3 / 4–7 / 8–12 / ≥13 branches: 4120 / 4880 / 892 / 108. This size-selected panel is **not** the earlier 248-ligand distribution. No structure redistribution. Prepared-library v2 verified 10,000 rows and pack payloads matched source bytes. Pack SHA-256 `26e0420b67dcd8dd33d43882f300f95d72bc480378f102fed69fdb70a6d32922`; rows `3dbfc7e3b55156031e4b0f3fb3c827475be0bdf75d9ce3240ed3c0e1edcbcd5d`. Screen read the corresponding prepared files, not the pack directly.
* One process: **10,000/10,000** task completions, 90,000 pose records verified, 768.02 s wall (**13.02/s**), 172,820 KiB peak RSS, 9,999 grid hits, 1 miss, 769 stream waves, 9,549 rebindings. Credits released, pipeline drained, task IDs/order and evaluation sums checked. 10,124,363/10,240,000 chains completed, 151,865,445/153,600,000 proposals, 20,393,659,485 evaluations. Of 165,689,872 local solves, 155,092,062 were truncated, 10,597,810 failed, **zero** gradient-converged. Task success is not convergence. No VRAM peak, fault recovery, enrichment, or RMSD measurement.
* Separate comparison on the first 1,000 selected tasks, `screen_batch_compare.py`, max 64 (16 processes each), same input order, seed and box. Native 1,000/1,000 in **82.582 s (12.11/s)**; Uni-Dock 1.2.0 balance `--gpu_batch` 1,000/1,000 in **76.201 s (13.12/s)**. Native took 8.4% longer, winning 5/16 batches. Native used 2,039,474,568 evaluations. All 1,000 native pose hashes matched the single-process run, but evaluation counts differed for `nci_02636` (+86) and `wehi_02035` (−58). No matched 10k Uni-Dock result; do not divide a one-process time by a multi-process time.

* First 128 tasks, single process, one pass per mapping: 4/8/2/1 warps per block yielded 13.016/12.968/13.002/12.596 tasks/s respectively (manifest times). All 128 pose files and 260,836,483 evaluations matched across mappings. This sweep did not identify a faster replacement for the auto choice.

## GPU RE8 receipt and replay smoke

Separate release build, seed 42, CUDA `--policy-preset steric-cooperative-v1 --search-evaluation-budget 32768 --local-evals 48` with and without `--benchmark-steric-re8`. One v1 and two RE8 executions per fixture. All 12 succeeded. The two RE8 runs matched pose-file SHA-256, evaluation, proposal and exchange counts on each fixture. Of 64 attempts in the first RE8 pass, 42 were accepted and 6 destination evaluations were invalid. All 128 cross evaluations were charged. Each run's search work plus unused credit equalled the cap. These fixtures do not establish pose quality or performance superiority.

| fixture | RE8 evaluations | proposals (v1 → RE8) | accepted / attempted | invalid destinations |
|---|---:|---:|---:|---:|
|3PTB|32470|589 → 589|9/16|1|
|1STP|32768|592 → 592|12/16|2|
|10GS|32768|590 → 590|12/16|0|
|1HSG|32768|591 → 589|9/16|3|

## CUDA OPT-01 control

`fd009_optimizer_bench --skip-dock --box-clamped --grid-repeats 1 --lbfgs-history 1,3,5,7,11` with either `--opt01-warp` or `--opt01-normalized-first-trial`. Same 64 starts per fixture/profile, six combinations, one warm-up and three timed repeats. Separate invocations; 11 rejected. Armijo with first step `max(min_step,initial_step/max(1,|g|))` only at iteration zero. No new evaluations for computing the norm. Not cautious Wolfe, not full RILC. No matched CPU normalized Armijo oracle. Only the history sweep changes.

| history | mean final objective, base → capped | mean evaluations | line-search failures /384 | feasible /384 | mean kernel ms /64 |
|---:|---:|---:|---:|---:|---:|
|1|22.49 → 17.40|119.29 → 123.79|64 → 42|350 → 351|23.87 → 23.54|
|3|19.62 → 14.56|119.29 → 125.95|47 → 15|360 → 345|24.05 → 23.85|
|5|17.67 → 12.60|117.92 → 125.39|53 → 17|355 → 350|24.09 → 24.02|
|7|17.72 → 12.55|119.23 → 125.08|46 → 21|358 → 348|24.46 → 24.18|

21/24 fixture/profile/history mean objectives decreased. All timed repeats internally repeatable. No numerical failures or gradient convergence. Feasibility fell for three histories; no production promotion or docking-quality claim. PTX `3d0da8e1386556e994c8feaa5027be5d18b609657342298736a121ddc8809d0d`, source `74fb2c4279e1d40860fbf095d33cdfb25cab2aa420f2422ec4e16fcd0100f9d1`, manifest `fda4a949ed1f3b4a8c61aa1822b001fe7dbd2905ad32c02041ed52a6630b9397`, clean rebuild byte-identical. Live tests checked explicit first-step equivalence and workspace rebind lifecycle. Occupancy and memory bandwidth not profiled for this change.
