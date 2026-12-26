# Heterogeneous prepared-library trial

Working tree based on `ea330151`. Single shared RTX PRO 6000 Blackwell Max-Q, driver 580.178.04. Jobs serialized with a local advisory lock; other users of the device are not controlled. These are research timings, not qualification across GPUs.

## Separate single-complex test

Panel v2 (82 development + 39 held-out), one subprocess per target, seed 42. All 363 processes completed. Native 1024×15 local 128: original 94.642 s vs automatic kernel selection and queued copies 71.220 s (median 0.736 vs 0.554 s). Faster on 118/121 vs the original, 121/121 vs Uni-Dock balance (191.086 s, median 1.425 s). The 2.68× summed wall ratio is not a matched-quality benchmark. Native evaluation counts, top-1 scores and top-1/top-9 symmetry-aware RMSD matched on every target (246,572,375 evaluations; 1,825,245 proposals). Native hits at 2 Å: 79/103 of 121 vs Uni-Dock 74/94. Held-out only: 27/35 vs 27/32 of 39. These are single-seed observations on a previously used panel, not proof of general accuracy superiority. The running release binary was frozen before additional test-only edits.

## Inputs and verification

Take the 139 pocket-v1 prepared PB2 ligands, then the 121 panel-v2 ligands, in lexical target order within each source. Read the existing Meeko `REMARK SMILES` (not the `IDX` lines), canonicalize as RDKit isomeric SMILES and keep only the first instance of each key. No docking scores used in selection. Twelve duplicates removed; 139 + 109 = 248 distinct prepared structures. This is not a salt, tautomer or stereochemical family split. Shuffle using Python `random.Random(42)`; this interleaves the sources rather than pre-sorting by shape.

- 8–66 retained PDBQT atoms (four ligands exceed 64), 8–60 heavy atoms, 0–29 BRANCH records, 183 distinct (retained atoms, BRANCH count) pairs. Counts for 0–3 / 4–7 / 8–12 / ≥13 branches: 32 / 109 / 59 / 48.
- Pack `ligand.fdmol` and `ligand.pdbqt` with `prepared-library build --fdmol-list list.txt --out pack`, then `prepared-library verify pack`. 248/248 verified, 1,367,111 bytes, pack SHA-256 `0917e92fd8e0d7fd2159cde1ddcc3e749d4283a54241eaffe147d82d15043849`.
- For this trial only, materialize both payloads by verified row offset and length into isolated task directories. Check both row SHA-256 values and equality to original bytes. Pass these files to `screen` and Uni-Dock. The CLI does **not** read the pack directly. Packaging, extraction and validation are outside the process timer.
- One 3PTB receptor, fixed 20 Å cube, seed 42, maximum nine poses. These unrelated ligands have no co-crystal reference for this receptor. This is an execution, identity and throughput test, not a hit-rate, RMSD or enrichment test. No structures are published in the report.

## Matched batch sizes (64/64/64/56)

Same task order, four subprocesses per arm, seed 42, all 744 attempts completed. The runs were serialized, not interleaved. Times are subprocess wall seconds; staging and evaluation excluded.

| Arm | Batch 1 | Batch 2 | Batch 3 | Batch 4 | Sum | Ligands/s |
|---|---:|---:|---:|---:|---:|---:|
| Native streams | 8.876 | 8.548 | 9.259 | 9.061 | 35.745 | 6.94 |
| Uni-Dock balance | 12.723 | 11.661 | 13.121 | 13.358 | 50.863 | 4.88 |
| Native ragged | 16.178 | 15.466 | 17.782 | 15.101 | 64.526 | 3.84 |

Streams were faster in all four groups (1.42× aggregate throughput vs balance). Both native arms retained all per-task work counts and best printed affinities versus the single-process native stream run. Stream pose files matched 248/248; ragged matched 247/248. `pb_7MSR_DCA` had nine poses in both but a different file hash. The hash alone cannot establish the geometric difference. Four CR-07 live tests passed. This comparison matches grouping, not scientific effort across engines.

## Single-process native screening

All 248 tasks completed for each native arm. Automatic streams took 34.722 s (7.14/s), the preceding forced four-warp build 34.712 s (7.14/s), and ragged MC 62.789 s (3.95/s). This does **not** establish a speedup over the previous manual setting. All 248 PDBQT file hashes, printed best scores, evaluation counts, completed proposal counts, failed and truncated solve counts matched across the three native runs. Each spent 504,237,035 joint evaluations and completed 3,752,820 proposals. Each built one grid with 247 cache hits, drained the pipeline and released credits. Ragged dispatched 19 groups, at most 16 tasks each, with 57 ragged launches. The streams counter of 19 refers to waves, not 19 GPU launches. Uni-Dock balance completed 248/248 in 50.863 s (4.88/s) across **four** processes; do not interpret the ratio against one native process as a matched batching result.

## Controls

Native Vina opt00 resident MC, 1024 chains × 15 steps, local cap 128, 16 tasks in flight and output worker. The auto kernel now uses the alternate four-warp entry on compute capability major 12 with a positive SM count, 1024 active chains and at most 64 atoms. The separate `--ragged-mc` arm packs heterogeneous topologies into one launch, not merely concurrent streams. The old control forces the alternate four-warp kernel on the preceding executable. Pinned state readback is now submitted directly after each kernel on its owner stream. The reported D2H interval changed from host wait time to CUDA event time; compare process wall across builds instead.

For the matched comparison use `benchmarks/screen_batch_compare.py --manifest bench.json --batch-max 64 --seeds 42 --arms fd_screen_rmc_1024x15_stream16 fd_screen_rmc_1024x15_ragged16 unidock_gpu_balance_batch` with `FD_CUDA_MC_WARPS_PER_BLOCK` unset. The groups contain 61, 59, 57 and 49 distinct shape pairs respectively. The one-process screening runs are a different timing boundary.
