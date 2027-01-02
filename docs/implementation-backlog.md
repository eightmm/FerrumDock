# Implementation backlog

- **2026-12-31, CH75 MC initialization.** Reuse the pinned current pose as the source for the identical best pose upload on the same FIFO. This removes `chains × (32 + 4 × torsions)` bytes of duplicate host writes (65,536 B for 1,024 chains/8 torsions), not PCIe traffic, pinned capacity or device allocations. Both D2H destinations remain separate. Mock tests cover the strict default, cross-stream rejection, partial completion, byte counts and zero length. fd-cuda offline 210 passed/61 ignored; real initialization failure, asynchronous reuse and bitwise GPU checks remain required.

- **2026-12-31, CH75 final archive ownership.** Continuous, pooled and ragged resident finalizers count unique-chain support against the complete archive before moving poses. `resident_candidate_selection` now includes dropping discarded poses and shrinking storage; do not directly compare this stage with older receipts. No support, empirical features or audit rows dropped. `archive_compaction --final-support` (release, CPU 6, synthetic 32 heavy/40 total atoms, 1,024-chain ID range) compares clone/unzip against consuming the archive. Two series, warm pair plus five crossover blocks each; equality checked after every iteration. For 64 distinct inputs/9 modes, 6.739→5.477 and 6.772→5.425 µs (paired −18.79/−19.95%); 64 inputs/4 distinct −2.87/−3.49%. Includes discarded pose destruction, excludes input construction and docking. Local `data/local/six-e976c1c0/owned-ab{2,3}`. See [resident review](resident-throughput.md#review-and-revalidation) for separate experimental F1/G1 memory and spill results.

- **2026-12-31, staged workspace qualification.** `070740a2` adds an experimental screen path, not a default. For a single-axis comparison add `--staged-opt00-workspace` to `scale_wave.py` and `--expect-staged-opt00-workspace` to `verify_scale.py` only for the candidate. Both batch configuration and per-row mappings must match. PyArrow replay of 42 historical ordinary runs (51,000 tasks) produced byte-identical verification records; 10,000 in-memory mixed-mapping controls were rejected. No changed GPU trajectories were measured. Separate `c4d62f23` vs `b9aa37ea` CPU direct checks on 4 fixtures × Vina/Vinardo × 16 poses matched all 25,440 FP64 values and 72 invalid-input errors (`data/local/six-e976c1c0/xs-bitwise1`).

- **2026-12-31, CH75 100k replay.** `6bcdff47` vs `b5e2bd13`, 3PTB Vina, CPU 6, 20 launches on the same 100,000 packed ligands. Every output pair matched the scalar exclusion predicate in XS site order (24,282,371 pairs/launch); both input hashes checked per row. Median sum of molecular-system construction timers 8.275→5.394 s, paired −34.45% [−35.16, −33.80], 10/10 wins (five crossover blocks, bootstrap seed 20261226, 10k draws). No warm-up; excludes input decoding, oracle, descriptor validation, docking and publishing. Local `data/local/six-e976c1c0/packed-setup-ab1`. Separately, the frozen `b9aa37ea` workspace passed 1,399 tests with 113 ignored, 31 example tests, formatting, Clippy and offline release build. No live GPU result implied.

- **2026-12-31, CH75 XS template lookup and packing.** `d55f9cb4` switched small system validation to checked masks (1STP/3PTB/1HSG/10GS host validation −0.67/+0.94/−27.73/−7.01%). `6bcdff47` resolves only one type rather than materializing the 19-entry probe table for every site. Against the mask binary the same fixtures took −90.95/−90.28/−89.98/−89.96% paired time. Both profiles checked for all 256 IDs; no formula or parameter change. Separately, counting active sites before packing removed temporary index lists. For prepared inputs `build_molecular_system_with_profile` times changed −29.87/−26.95/−16.54/−24.03% against `6bcdff47`. Five crossover blocks per exploratory series, pinned CPU 4 or 8; some timings overlapped other CPU runs. Do not sum these changes or infer docking speed. Evidence `data/local/six-e976c1c0/{system-ab1,system-direct-ab1,setup-pack-ab1}`. An isolated branch-mask pair builder regressed three setup fixtures; not adopted.

- **2026-12-31, CH75 packed validation replay.** All 100,000 manifest rows, 2,878,593 atoms, 607,440 joints and 24,282,371 pairs passed the tree and `1b42d148` mask validators. Pinned CPU 6, 500-row batches × five validations, 20 processes `ABBABAABABBABAABABBA`, no separate warm-up. Median host time per validation 10.189→0.757 µs; median paired change −92.72% (10/10 faster; five-block bootstrap 95% interval −92.72 to −92.51%, 10,000 draws, seed 20261226). Rechecked every cumulative counter and both executable hashes in `data/local/six-e976c1c0/packed-ab1`. The baseline program linked before the source edit but logged its source digest afterwards: fixed-binary comparison only, not clean-build certification. No input decoding, descriptor creation or docking in these timers.

- **2026-12-31, CH75 standalone conversions.** The old 1HSG host fixture panicked on pair site 45 of 45; a checked descriptor now rejects bad indices and atom IDs above u32. Checking each narrowing inside the pair loop cost ~17% in this probe. Checking once per site and bounding each pair instead gave +0.20/+0.11% (both block intervals cross zero). Preallocating and moving the pose reduced median paired `cuda_pose_geometry` time 6.89/6.86%, receptor packing 75.34/75.18% and single-pose coordinate packing 45.05/45.30%. Two exploratory rustc -O series, CPU 4, 1HSG Vina, warm pair then five crossover blocks each; median of five samples/launch. Not resident extraction or GPU docking. Local evidence: `data/local/six-e976c1c0/runtime{8,9}`.

- **2026-12-31, CH74–83 host validation.** `1b42d148` checks CUDA ligand topology with low-index bit masks and sparse overflow. The old tree oracle agrees on 20,000 deterministic topology cases and explicit 63/64 boundaries. Release CPU 4, one warm pair then five ABBA/BAAB blocks, median of five samples of 5,000 validations per launch: 1STP/3PTB/1HSG/10GS paired time −80.36/−53.17/−92.30/−86.83%. This is one host validation, not screening. `29559902` covers task-local candidate IDs, prior winners and fallback geometry. A separate extraction microbenchmark (`c4598507`, ten pairs) measured −23.59% for descending objectives, −23.64% for infeasible snapshots, −1.48% for ties and +0.33% with mixed inputs and clustering (4/10 faster); no general selection speedup established.

- **2026-12-31, CH74–83/97.** [Resident review](resident-throughput.md#review-and-revalidation) separates CPU archive/torsion timings, checked requested bytes and compile-only K3a experiments. `3adc5e7c` reproduces and prevents a pending cross-stream byte-staging upload in the mock driver; no claim of a live race fix. `635ecd53` keeps DOF export task metadata but borrows IDs and partitions before sorting. A same-seed, four-way CPU tie crossing the top-two cutoff preserved ID order and SDF ranks. The release `dof_top_selection_microbenchmark` compares reconstructed ranking strategies only: 100,000 tasks/top 100, median of 15 runs 22.79→1.07 ms including ID handling, not Parquet scan or export wall time. Pending: real same-device trajectory/effort replay, end-to-end paired timings and memory attribution before promoting any device probe.

- [CH74–83 resident review](resident-throughput.md#review-and-revalidation): two CPU regressions reproduced before correction. With free capacity but no input progress, wait for a pending chunk; grid backpressure must not erase earlier progress. Never commit cancellations for unsettled executing tickets. Aborted, unobserved launches leave effort incomplete. Preserve the current pose on any counted suffix that might terminate an opt-in final bank. These are scheduler and snapshot-policy tests, not a live CUDA stall or early-stop replay. Continuous task latency includes overlapping work; sum neither task latencies nor nested wait timers as wall. Async initialization reports host submission time, not GPU transfer duration; the kernel start event follows the uploads on the same stream.

- [Qualification waves](validation-waves.md): P0rc1 clean CPU evidence, independent P5/PR371 replay, cache and all-pair cohort gates. R0 serial/batch CUDA comparison blocked. [CI lanes](ci-lanes.md) require private runner provisioning.
- [Q38–39](quality-38.md): suffix transfer, state-preserving symmetry and protected-three replay; no production policy change.

- [CASF-2016 fixed-pose affinity](casf-affinity.md): CPU Vina/Vinardo scoring power and paired target bootstrap separate from docking. Partial coverage; no affinity training or production parameter changes.
- [Q34–37 pooling, ring geometry and stream allocation](conformer-34.md): score offset, agreement, symmetry and pruning controls on Q33; distinguish first-hit suppression from ranking below nine. Research scripts only; no production policy change.
- [Q33 conformers](conformer-33.md): opt-in MMFF94s before state-library deduplication; typed candidate strain and paired four-conformer CUDA benchmark. Panel and PB2 pilot outcomes diverge; no automatic multi-start or rescoring change.

- [Q27–32](quality-27-32.md): network, confidence, rigid stability, 4,096 masks, PB-valid and transfer diagnostics, CUDA sampler replay and CPU allocation controls. No default adoption. [Speed55](resident-throughput.md#speed55--reproducibility-and-bounded-input-ordering) failed 1,024 scaling and isolated projection reproducibility remains open.

- [Interaction 26](interaction-26.md): implemented six rank-only research features and checked all 64 subsets on frozen PB2 and Panel v2 pools. No production promotion; review polar validity losses before a new blind experiment.

The project charter
sets current workstream priorities. The milestone plan records dependencies
and historical evidence. This backlog defines reviewable increments and their
completion evidence. The default status is **planned**. Implementation status
requires code and verification evidence.
[Project charter](../PROJECT.md), [Milestone plan](implementation-plan.md)

### Compressed screen artifact DB

`screen --result-db [--store-modes N]` accepts file or packed inputs. It
streams Zstd Parquet row groups instead of writing task directories, retains
failure rows and applies storage limits only after final selection. `export
SCREEN_DIR --task-id ID --out NEW_DIR` verifies the batch receipt digest and
extracts stored artifacts. This is separate from canonical and preview
Parquet schemas. [Usage and limits](cli-and-artifacts.md#compressed-screen-results).
CPU packed input smoke: four completed, no per-task folders, one stored pose
from three requested, four artifacts extracted.

Speed21: opt-in unsharded `--result-db --resume` from the first invocation.
Uses one append-only temporary payload file plus SHA-256 spans in the existing
journal, replays committed rows before new launches, and publishes a digest-bound
DB before the final batch marker. CPU subprocess exits before seal, after commit,
before/after finalization and after DB publication were recovered and exported;
corrupt committed spans and changed storage caps were rejected. A plain DB
without its journal cannot be resumed. The checkpoint is uncompressed and
uncommitted work may be repeated, not recovered mid-trajectory.

Frozen `d6caef4910cc474265897bc8da687288da253ba61662d8af123afd43938bcfe2`,
512 packed CUDA tasks, ordered OPT00, 1024 × 15 × 128, Top-3 storage:
SIGKILL at six seconds, 91 committed tasks reused, 421 completed on restart,
including five with another attempt. 512 unique terminal tasks, drained and
credits released. Full Arrow readback matched the original 512 PDBQT, SDF,
TSV prefixes and terminal search effort. Finalized replay left SHA unchanged.
Resume invocation throughput 15.94/s, not the non-journaled 10k rate. Local
`data/local/speed21/{crash.py,crash_gpu.log,check.rs}`. This run predates the
private temporary-file cleanup change and allocation-pressure splitting.

Final release binary `cf9ac17826d1accab71503b92957dc04bc0db2ee7f9f557ef63f7de01441da74`:
repeated the 512-task CUDA interruption test, reused 88 committed results,
completed 424 on restart, and matched all 512 unique Top-3 PDBQT, SDF, TSV
and terminal effort records. Finalized replay preserved the database hash.
Only the three public outputs and `journal.jsonl` remained. Evidence:
`data/local/speed21/final-restart.log`. Workspace: 1,140 passed, 100 ignored;
single-GPU screen: 12 passed, two-device case excluded.

Speed21 allocation-pressure test: isolated binary `d518f94315d1abb7398fab051cc65cd34039cd4fc892d4625748c1a9565ca203`
injected `cuMemAlloc_v2` code 2 before new workspace construction when three
slots were active. The GPU completed 64/64 tasks after 20 splits; all IDs,
Top-3 SDF/PDBQT/TSV and terminal effort matched the original run. The resident
wave drains the initialized prefix, then retries only the untouched suffix.
No retry for a first-slot failure, launch/sync error or unknown spent work.
This is not actual device memory exhaustion. Evidence: `data/local/speed21/{split.py,split.log,check.rs}`.

Speed20 frozen binary `8d32b5270fadf9ebcfed001212ecea0cac8b3409c26a7f2d10d53af4c7fb3c71`,
10,000 distinct packed ligands against 3PTB, CUDA ordered resident OPT00,
seed 42, 1024 × 15, local cap 128, nine requested modes, 32 streams/window.
Single process wall per setting, including output, not a paired speed study:

| Output | Files | Logical MiB including sidecars | Wall s | Ligands/s |
|---|---:|---:|---:|---:|
| Speed19 task files, 9 | 40,002 | 575.12 | 273.446 | 36.57 |
| Speed20 DB, 3 | 3 | 35.08 | 274.144 | 36.48 |
| Speed20 DB, 9 | 3 | 77.15 | 277.460 | 36.04 |

Both DB runs completed 10,000/10,000 with drained pipeline, credits released
and 20,393,418,181 evaluations each. Full Arrow readback verified unique IDs,
PDBQT, SDF, TSV and effort against Speed19 (rank prefixes for Top-3).
Local evidence `data/local/speed20/{run.py,verify.rs,top3,top9}`.

### Speed25 — ranked screen export

`export SCREEN_DIR --top-ligands N --out NEW_DIR` ranks completed tasks by
stored score then ID and retrieves their retained poses. On the Speed20 10k
Top-3 DB, a single Top-100 export took 0.15 s, peak RSS 21,928 KiB. All 100
IDs agreed with the summary ranking; 400 files and 300 SDF poses plus the
index. This is retrieval, not screening throughput. Release binary
`c6a20b3350348cbd5cc942f31231113658911ef5a8bd2de8c9d781fcfc962348`.

### Speed24 — restartable output overhead

For DB journals only, skip empty per-task staging directories and combine
seal and commit in one durable `db_commit` frame after checkpoint sync.
The legacy directory publication sequence is unchanged. Six CPU process-exit
boundaries including `after_observed` passed recovery. Against Speed23, four
alternating CPU pairs after one warm-up pair, 128 packed tasks with `--resume`
from the first run, two chains × two steps, local cap 32 and Top-1 storage:
median fresh wall 5.274 → 3.642 s, private directories 129 → 1, journal
records 514 → 386, median journal bytes 254,909 → 212,276. All 126 completed
and two no-pose outcomes matched by ID, score, effort and mode count;
finalized replay verified for every run. Timing excludes replay. Not a GPU
throughput result. Candidate `6e5f152b23ce1cba60396b18691f75698bd1e21227f6ca9a318e2d8eb83f940c`;
local `data/local/speed24/{recovery.py,measure-l2d06jej/times.csv}`.

### Speed23 — prepared inputs and selective result export

Against Speed21, candidate `9fb0c8c02c73f80b6490b6a4c15d2b6c4328b9dfe9a085b24c3a4225578b578e`
buffered pack writes, removed duplicate index text, stored binary digests and
reused the parsed receptor companion name without skipping either file hash.
Four alternating pairs after one warm-up pair: 10k build median wall 871 →
829 ms, peak RSS median 17,240 → 10,248 KiB; inspect 16.80 → 16.35 ms,
11,688 → 9,192 KiB. Pack and manifest SHA-256 matched. CPU 128-task journal
screen median 5.942 → 5.887 s, not a clear speed gain. All IDs, statuses,
mode counts, scores and evaluations matched, including the two no-valid-pose
rows. Local `data/local/speed23/{bench.py,trial-5fiehni1/measure.csv}`.

On the Speed20 10k × 9-mode DB, `export --task-id` still verifies the whole
file SHA-256 and scans IDs for duplicates, but filters before decoding payload
columns. Six alternating pairs after one warm-up pair: median wall 463.6 →
197.4 ms, median process peak RSS 23,608 → 12,974 KiB. All four extracted
files matched byte-for-byte for each pair. This measures single-task export,
not docking. Speed21 release vs `583fb9ee938b7b774b762615a8ca17b63ae329dae7a3e91d56d2f8e425693ba4`;
local `data/local/speed23/{export.py,export-coedqimy/times.csv}`.

### Packed screen intake and scale gates

`screen --ligand-library DIR` consumes `ligand_row` tasks directly from a v2
pack with on-demand paired SHA checks, a shared serialized file cursor and
worker-local validation. CPU coverage includes source removal, file/pack pose
equality, repeated content, switched ordinal, corrupt replay and terminal
artifact tampering. Parquet and mixing paths with rows are rejected. Planning
still retains the index and task metadata. `benchmarks/prepared_scale.py`
found 10,000 distinct PDBQT payloads in the selected pack, 90,000 short of
100k. Direct 10k CUDA replay (binary SHA-256 `e655a5880432f947d2d47bf0befa83238c136283c7015afa7036f7af0b4444e2`,
rows SHA-256 `3dbfc7e3b55156031e4b0f3fb3c827475be0bdf75d9ce3240ed3c0e1edcbcd5d`):
3PTB shared receptor, seed 42, ordered Vina OPT00 1024×15, local cap 128,
9 modes, window/stream limit 32/32, 8 GiB ceiling. 10,000/10,000 completed,
273.446 s process wall (36.57/s), 20,393,418,181 evaluations. All pose hashes
and effort records matched the earlier file-based 10k run. 345 waves, 32
peak pending, drained and credits released. Preparation 10.918 s, search
252.305 s. Single timing-only run, not a paired speedup or accuracy test.
Multi-pack execution, safe prelaunch OOM splitting at the CLI boundary,
real two-device recovery, and a sustained 100k run remain unqualified.
Current scale target stops at 100,000 unique ligands, not one million.
Speed22 input gate passed independently of docking: ChEMBL data from
http://www.ebi.ac.uk/chembl, release chembl_35 (CC BY-SA 3.0), `chemreps`
SHA-256 `bb7835f5cd7ce2d7206d4e4596bc58bf0108eb1e1ac159e00ff0c120b9cc3f64`.
Of 147,318 shuffled, prefiltered candidates attempted, 100,000 were admitted
with distinct source InChIKey connectivity blocks, RDKit canonical SMILES
hashes and PDBQT hashes. Median 28 retained atoms, six active branches.
Verified 555,862,045-byte pack, SHA-256 `1bf5dc03f14f8482b6e670905c3bea236cdb0e387a106db1825e6ee39a6841e5`.
Local `data/local/speed22/{prepare.py,source.json,ledger.csv,inventory.json}`;
not a redistribution or an accuracy benchmark. This is a different cohort
from the 10k pack, not 90k additions to that pack.

Speed22 GPU screen completed with frozen Speed21 binary
`cf9ac17826d1accab71503b92957dc04bc0db2ee7f9f557ef63f7de01441da74`:
3PTB, Vina OPT00 ordered resident MC 1024 × 15, cap 128, seed 42, 32 streams,
9 modes requested, 3 stored, journal enabled. 100,000 completed, zero failed,
cancelled or reused. Wall 8,003.262 s (12.495 tasks/s), peak RSS 813,216 KiB,
204,230,590,901 evaluations; drained, credits released, no allocation splits.
Arrow readback: 343 groups, 300,000 poses, DB 358,015,384 bytes, journal
208,960,063 bytes. Pipeline overhead 3,666.236 s is a residual, not measured
journal cost. Do not compare this as a paired slowdown against 10k without a
journal. See `data/local/speed22/run-1797812175159366343.report` and
`readback.log`. This predates the streamlined DB journal.

Speed26: `--top-ligands 100 --sdf` on that database took 0.98 s (15,168 KiB
peak RSS); all 300 record IDs matched summary rank order. CPU integration
covers `--progress` and read-only finalized parent `--retry-failed` selection,
child replay, setting mismatch, nested output and corrupt DB refusal. Strict
same-build retries do not apply to older binaries.

### Speed27: isolate recovery cost

Same first 512 Speed22 molecules, GPU protocol and Top-3 storage as above.
Two reversed passes, warmup and syscall tracing excluded. Speed26 journal on:
33.085/34.170 s; off: 21.605/21.465 s. Aggregate 15.23 vs 23.78 tasks/s;
recovery added 23.62 ms/task while search stayed within 19.55–19.78 s.
Speed21 journal: 73.621/41.269 s, including a 55.148 s first search vs
19.889 s second search; do not attribute that outlier to I/O. All six runs
matched task IDs, Top-3 SDF/PDBQT/TSV bytes and effort (1,045,635,258
evaluations/run). Independent 128-task `strace -f -c -w` samples counted
788 vs 532 sync calls for Speed21 vs Speed26; summed syscall time can overlap.
Local evidence: `data/local/speed27/{run.py,times,verify.py,told.sync,tbase.sync}`.

Grouped DB observations and checkpoint barriers vs the same Speed26 control,
order group/control/control/group: 28.666/33.423/33.583/29.170 s. Throughput
15.28 → 17.71 tasks/s (+15.86%); total wall −13.69%. All four runs matched
stored artifacts and effort as above. Packed launches 17 → 16; search wall
19.59 → 19.80 s on average, not a GPU kernel speedup. Separate 128-task trace
532 → 288 sync calls (280 fsync, 8 fdatasync). See `group-times`, `tgroup.sync`.
No extrapolation to a full 100k rerun.

Separate GPU interruption on the original 512-task Speed21 recovery fixture:
128 reused, 384 restarted after SIGKILL, 512 completed and all Top-3 artifact
bytes and effort matched. Finalized replay preserved DB, journal and both
public receipts. The harness rejected one empty `batch-*` staging directory.
Cleanup now targets only the verified finalized DB stage using nonrecursive
`remove_dir`; preserve pre-finalization orphan files and archived torn tails.
The corrected release passed the repeated SIGKILL test (128 reused, 512/512
complete, exact Top-3 PDBQT/SDF/TSV and effort, unchanged finalized DB,
empty private stage root). See `data/local/speed27/final-restart.log`.

### Speed28: resident execution and asynchronous transfers

[Plan, definitions, safety gates and paired measurements](resident-throughput.md).
Added opt-in host timings for the resident path including setup components,
no-pending spans and overlapping tail, device metadata from the owning grid,
a single completion wait preserving stream retirement, and same-stream pinned
chain initialization with one barrier. The 256-row tests establish matched
stored artifacts and effort, not a sustained speedup. The large change in
shared-device conditions was visible even *within* the final control run:
mean attributed search per 32 consecutive input rows fell from 114.3 to
38.8 ms/task. Do not use standalone before/after times to attribute this
change to the code. No bundled PTX change. Continuous cross-wave refill and
a device-level timeline remain separate gates.

### Speed31: resident warp launch bounds

The `(256,2)` launch bound targets additional resident blocks, not a fixed
register count across hardware. On the assigned Blackwell GPU the ordered
Warp4 screen gained 26.10% on 10,000 ChEMBL rows at matched effort and stored
Top-3 artifacts. Isolated fd-cuda and live single-GPU CLI tests passed (254).
A fresh isolated regeneration matched both PTX and manifest byte-for-byte;
the Rust launch bound and matching generated bundle were integrated together.
The PTX interface digest now includes optional `.minnctapersm` following
`.maxntid`. See [paired evidence and remaining gates](resident-throughput.md#speed31-first-10000-chembl-35-rows-paired-confirmation).
Speed33 subsequently completed all 100,000 ChEMBL tasks with `--resume`
from a fresh directory, 21.03/s including publication (4,755.350 s). See
[100k evidence](resident-throughput.md#speed33-measured-100000100000-completed-no-reuse).
This does not qualify other devices.

**2026-12-22 — Speed50 integration.** Ordered resident pair staging is now
allocated only for the staged path. Pinned verification overlap shares up to
32 credits with preparation and pending writes. Integrated CPU checks and
20 focused GPU tests passed; 256 full-nine signatures and interrupted replay
matched. Delayed DB drain excluded after a poisoned-append regression.

**2026-12-23 — Speed52.** Integrated ordered staged MC torsion rounds,
per-ligand plan allocation and rebind, and the bounded quaternion rounding
fix. Full-nine parity and SIGKILL replay passed on one GPU. The isolated
10k comparison (+2.08% pooled) was followed by integrated 10k ABBA
(+2.02%, both wall pairs improved) and one fresh durable 100k run at
37.11/s. The 40/s goal remains open. [Validation](resident-throughput.md).

**2026-12-23 — Speed51.** Selected the isolated explicit Block incident
index for the working tree after 1,728 boundary records matched serial and
256 resident tasks matched Speed50. Integrated checks passed: 1,195 workspace
tests, 27 example tests, 23 focused GPU tests and SIGKILL replay with 256
unique commits. See
[measurements and scope](resident-throughput.md).

### Resident memory and submission width

[Stream memory experiment](../benchmarks/results/vina127_reference/STREAM_MEMORY.md)
adds explicit 16/32/64/128 per-owner submission limits, measured pending
handles and estimated pooled workspace peak. Keep default cap 16; 256-case
pilot sampled 694–974 MiB process memory, with identical poses and effort.
At 1,024 inputs 32/32 reached 37.18/s vs 37.33/s at 128/128. Separate
32/32 experiments with preclassified pair parameters or tile adjacency
masks matched the control digests but did not improve throughput; neither
kernel was adopted. [Candidate cost probes](../benchmarks/results/vina127_reference/CANDIDATE_COST.md)
matched pose and effort digests across 27,524 executions. Geometry reuse,
compact suffix readback, terminal archive trimming and flat grid indexing
showed no consistent material end-to-end improvement; none adopted.
[Warp torsion probes](../benchmarks/results/vina127_reference/TORSION_COST.md)
matched 15,728 task executions. Parallel trig was not adopted. Paired torque
projection improved both 1,024-input pairs (+1.57% aggregate), but the two
10k comparisons disagreed (36.00 → 32.50/s aggregate, identical effort and
poses). Keep the original kernel.

### Repeated-receptor screen preparation

[Paired measurements](../benchmarks/results/vina127_reference/PAIR_SCREEN.md#host-receptor-reuse-no-ptx-change):
worker-local weak reuse after rereading and validating both files, full per-task
charge, no score or PTX change. 1,024 shared-receptor inputs 33.78 → 36.19/s;
7,864 tasks across all runs matched pose hashes and effort. Workspace tests
1,127 passed / 100 ignored, live single-GPU screen 12 passed. Separate dual
shuffle kernel probe remained isolated.

### Chain overlap and local optimization diagnostics

[24-case Vina audit](../benchmarks/results/vina127_reference/BASINS.md):
step-15 overlap varied from 77.6% to 5.1% across torsion strata. Five later
winning chains were inside 2 Å of an earlier representative. CPU diagonal
scaling improved many Halton objectives but did not improve redocking.
[Protected restart follow-up](../benchmarks/results/vina127_reference/REDEPLOY.md):
968 policy rows on 121 targets × two seeds, plus three paired GPU replays.
Protected vs continuation Top-1 150 vs 149 and Top-9 190 vs 192 of 242.
Keep continuation; no evidence to justify device-side relocation.

### Cooperative search and bank replay

**2026-12-28 — CPU search controls.** The [crossover and epoch arms](search-and-pose-spec.md#cooperative-csa-crossover-cpu-research-2026-12-28)
are opt-in `search_policy_bench` experiments, not a new default. Panel v2
82 dev targets × seeds 42–46, 16 starts, cap 32,768, local cap 128:
all 1,640 runs verified and each arm used 13,433,151 actual joint evaluations.
Common Top-1 / Top-9 hits were S1 159/218, cooperative v1 157/214,
RE8 163/224, whole-vector CSA RE8 168/226. CSA installed 755/820 children,
spending 80,214 evaluations inside the total. Paired Top-1 change vs RE8
+1.22 pp [0.24, 2.20] using `cooperative_panel.py` (target bootstrap, not
independent seeds). This development result does not qualify a held-out win,
CUDA crossover, a speedup or a change to production MC. Earlier ad hoc CSV
used a different resampling implementation; use the checked panel export.
The 2026-12-30 replay matched all prior checked columns across all four arms.
CSA vs RE8 had zero differing-effort pairs, five Top-1 gains and no losses.
Top-9 had five gains and three losses (+0.49 pp [−0.98, 1.95]); the interval
includes zero. The expanded CSV adds 11 accounting and protocol columns.

A second six-arm run matched all 1,640 common non-time run records (apart
from arm rotation). Fragment exchange gave 168/227 (6 gains and 6 losses at
Top-1 vs whole exchange, 741/790 children installed). Progress-gated restarts
skipped 314 interventions, 167/225. Neither established a gain. A separate
hard-only four-arm run used 13,430,802 calls per arm: independent MC 149/216,
E3 156/218, E4 165/224, E4 annealed 162/224. Fixed E4 minus independent MC
Top-1: 27 gains, 11 losses, +3.90 pp [1.22, 6.83]; Top-9 +1.95 pp
[−1.22, 5.12]. All 4,100 runs passed effort checks. Do not rank the two
protocols as if their hard pool admission and budgets were identical. Timing
under concurrent panel jobs is descriptive. Rerun with `--split held_out`
for the 39-target Panel v2 split, previously exposed in other studies.

**Held split check.** Copied the two development executables byte-for-byte
(SHA256 `a0d0d92fd4b7058eb8f53f4446e347db9d6c4b9e8976da5128fcda483af1fa10`
for steric, `bd1228458b552f17e62e26288603fe75e117359969685e0a34e74de5626d1479`
for epochs). All 1,950 runs completed, 6,389,760 evaluations per arm.
S1, v1, RE8, whole, fragment, restart Top-1/9: 86/107, 87/111,
84/111, 83/111, 84/111, 83/110 (195 per arm). Whole vs RE8 −0.51 pp
[−2.05, 1.03]. Independent MC, E3, E4 and annealed E4: 76/100, 76/102,
78/101 and 78/101. E4 vs MC +1.03 pp [−2.56, 5.13]. Neither development
Top-1 advantage was established on this split. No default promotion.

**Local depth screen.** Reused the epoch executable, starts and total cap on
82 dev × 5 seeds, varying both local iteration and evaluation ceilings. All
1,640 additional runs completed. Per-arm totals for 64/128/192 were
13,434,880 / 13,430,802 / 13,422,654 calls (2/410 and 4/410 paired effort
mismatches vs 128). Independent MC Top-1/9: 133/194, 149/216, 133/189;
fixed E4: 134/200, 165/224, 137/197. E4 Top-1 vs 128 fell 7.56 pp
[−12.93, −2.68] at 64 and 6.83 pp [−11.46, −2.44] at 192. Although
161,800/161,820 baseline MC solves hit evaluation limits, increasing that
limit reduces exploration under a total cap. Keep 128 as the comparator;
this is not an equal-time or fully equal-actual-work experiment.

`MultiEpochConfig::validate` now rejects a restart count sum overflowing
`usize` before dispatch. An extreme-count test reproduced a debug panic
before the fix. No selection thresholds or production defaults changed.

[GPU v1/RE8 vs Vina](../benchmarks/results/vina127_reference/STERIC_VINA.md)
and [ordered MC + RE8 replay](../benchmarks/results/vina127_reference/HYBRID.md)
use the same 121 redocking cases. Seed 42 found four extra recoverable
cases in the exported union but no net Top-9 benefit from common direct
ranking. Keep this separate from GPU-resident search; confirm on additional
seeds before changing candidate selection or allocating more replicas.

### CH95–99 verification and canonical readback — 2026-12-31

- CH95: hidden MSE chain controls reproduced false independence on either
  side. Read both protein record types on the verified bytes. The sealed
  PB308 prepared overlap report remained identical; this is not blind data.
- CH97: reject workspace splits/exact retries unless explicitly checking
  recovery. Archived 42-run replay: 51,000 task rows, no OOM counters set.
- CH99: reject missing/altered Top8000 license, README or checksum inventory
  despite regenerated package checksums (12 negative controls, two layouts).
  Two existing local archives passed the new check, not a second-host test.
- Canonical validation: index each chunk's foreign keys once and group
  borrowed poses in input order instead of rescanning and copying them for
  each task. Release `validate_interleaved_task_poses_and_cross_task_parent`
  with `FD_BENCH_CHUNK_VALIDATE=1`, 250 synthetic tasks × 10 two-atom poses,
  ten validations per process, same paired protocol as below. 73.21 → 27.89 ms
  (paired −63.28%, interval −65.10 to −56.61, 10/10); repeat 71.77 → 34.68 ms
  (−57.32%, −62.77 to −2.97, 9/10). Second series noisy. Excludes decoding,
  I/O and docking; percentages cannot be added to codec improvements.
- Canonical result codec: move list children and transpose columns without
  cloning nested cells. Keep schema-driven decoding and all null checks rather
  than adding four parallel decoders. Release `result_dataset_canonical`
  `pose_decode_preserves_coordinate_bits_across_sliced_batches` with
  `FD_BENCH_POSE_DECODE=1`: 40 decodes of 257 synthetic 50-atom rows per
  process, two slices per Arrow batch, after an untimed decode. Pinned one CPU, one
  warmup process per build, ABBABAABABBABAABABBA, 10 adjacent pairs; 10,000
  four-run block resamples, seed 20261226. Median elapsed 51.53 → 31.06 ms
  (paired −39.81%, 95% interval −40.73 to −39.55); repeat 50.91 → 30.86 ms
  (−39.49%, −39.79 to −39.36). Both 10/10 wins. Repeated IDs, decode and
  drop only: excludes Parquet, validation, file output, and docking.

### CH73 and CH99 verification — 2026-12-30

`strict_traces.py` now checks each of eight C++ chain footers against the
ligand schedule, prefix shape, per-solve call bounds and remaining work.
Replaying archived `trace36-span1` and `trace54-1` stderr against the saved
hashes passed 36/36 and 54/54 logs (290,804,266 and 437,837,874 calls).
These are two historical cohorts, not 90 independent targets. Only the first
16 proposals are traced per chain; this does not prove full trajectory parity.

Linux internal staging now records the kernel manifest digest too. Archive
smoke checks compare manifest source-file hashes in builder order, source and
PTX identities, and the CPU doctor's embedded PTX digest. The bundled source
list reproduced its digest; 24 focused packaging tests passed. This is an
internal consistency check, not independent authentication, a second-host
rehearsal or a public release qualification.

### CH69 verification-depth pilot — 2026-12-30

Replayed `data/local/fix-1798601095/pilot1` with
`benchmarks/empirical_scoring/overlap_pilot.py ROOT READER OUT`. Four
receptors, same 256 tasks each run, ordered OPT00 1024 × 15 × 128, 9 modes
requested / 3 stored. The binary was `ca8ffd0c…` (before CH68), not a
comparison of CH68 builds. ABBA, 32 credits, verification depth A=16 vs
B=8: peak pending 16 → 24, total verification wait per run ~86 → ~933 ms.
Pooled throughput 32.21 → 29.63 tasks/s (−8.01%; pairs −6.94/−9.08%).
All four independent receipts and per-ID signatures matched, 523,877,619
evaluations and 768 stored poses per launch; 259,301/262,144 requested
chains completed. Reject this tuning change, not a scale qualification.
The separate Warp4 checkpoint diagnostic passed eight processes; a prior
intermittent default-path failure is not resolved by those clean repeats.

### CH68 recovery test isolation and resident snapshot decoding — 2026-12-30

`42e6f8f7` serializes the Result DB crash-test parent with the journal
reopen tests, not the child or production writer. Delayed `execve` (750 ms)
and `flock` return (160/380/500 ms) reproduced sibling inherited-lock
contention in 3/3 runs before the guard and 0/3 after. The unmodified
`14fd7dc6` CI rerun also passed; rerunning alone was not a fix.

The host snapshot decoder reserves the exact torsion count and relies on
both `apply_pose` implementations checking the pose and all atom coordinates.
Malformed dimensions and nonfinite values still fail closed. Local
`data/local/fix-1798601095/geometry.py` compared the old and new functions
with fd-core, rustc opt-level 3, CPU 2, 40 synthetic atoms, 512 poses per
shape, 32 passes per timing, one warm pair and five ABBA/BAAB blocks. All
2,560 decoded poses agreed, including atom coordinate bits. Median paired
time change for 0/4/8/12/20 torsions: −28.14/−8.50/−9.22/−6.67/−7.34%.
The 4-torsion block bootstrap interval crosses zero. This is an isolated
CPU decode measurement, not a docking or GPU throughput result.

For `live_cr07_first_resident_mc_divergence`, set
`FD_CUDA_MC_WARPS_PER_BLOCK=4` to compare ordinary and in-loop ordered
replay on the same Warp4 kernel and unstaged workspace. Staged ordered is
a separate control. Compare each arm against itself, not against a different
FP32 sum order. A clean run does not resolve prior intermittent failures.

Set `FD_CR07_PREFIX_REPLAYS=4` (optional, 1–32) to add fresh single-launch
comparisons at initialization caps 1–4 with zero proposals, then at each
proposal prefix with the normal initialization cap. The original unsplit and
stepwise comparisons still run. Each prefix starts from new workspaces, not a
checkpoint of a divergent run. The first unequal snapshot only bounds the
observed divergence; invisible rejected solves and intermittent differences
can escape detection. Queueing distinct streams does not prove kernel overlap.
The CPU schedule regression covers prefix order, not device determinism.
For the direct test executable's merged `--exact --nocapture` log, run
`python3 -B benchmarks/empirical_scoring/cr07_receipt.py LOG --ptx-sha256 SHA --replays 4 --exit-code CODE`
using the independently recorded command exit code and intended PTX digest.
Require 408 prefix groups and 804 fixture comparisons in order, not merely
one prefix marker and a libtest success line. With prefixes disabled, pass
`--replays 0` (36 comparisons). All eight archived `4d26f615…` no-prefix logs
matched this schedule; this says nothing about `d0a2dd3a…` or fresh prefixes.
A reservation timeout before process start is NOT_RUN, not a diagnostic log.

### CH65–67 selection and ordered ragged MC — 2026-12-29

[Evidence](ensemble-64.md#ch6567-host-selection-route-check-and-ordered-mixed-ligand-execution):
window prefilter and same-snapshot geometry reuse cut paired host selection
23.77% without an established wall gain. ABBA 128 × 20 and held 39 × 5 × 3
comparisons preserved task outputs and work. G1 Top1 130 vs 116 on exposed
held, but 35 vs 36 on 8+ torsions. No new default. Explicit ordered ragged
OPT00 uses the existing in-loop warp fold; four live ordered parity sweeps
passed. Unordered mixed-16 score drift reproduced; causal tracing and
steric/exchange, independent-panel and multi-device qualification remain open.

### CH64 Vina routes — 2026-12-29

[Fixed-roster checks](ensemble-64.md#ch64-use-the-simple-vina-route-first):
keep single-row ordered analytic Vina as the practical control. Shared 64
plain 30-step 16.02/s vs two/eight G1 streams 10.85/5.70. Native Top9
52/50/49. Strict CPU measured separately on 16. No default change. Next:
independent multi-seed recovery, harder flexible cases and matched-time tests;
repeat 1k DB on isolated hardware. These runs do not clear CUDA drift below.

### Text Result DB candidate preservation — 2026-12-29

[CH63](ensemble-64.md#ch63-preserving-full-empirical-pools-in-the-text-result-db):
opt-in full empirical pool column, checkpoint recovery and directory export.
16 CPU stream tasks verified via PyArrow and CLI extraction. GPU DB 10 pairs
verified: resumable files 1.24 → DB 3.38 ligands/s, zero artifact drift.
Independent-scale qualification and native cross-stream selection remain open.
On the earlier `8b41483b` file-output test build two live GPU comparisons
failed: concurrent 10GS PDBQT and ragged mixed-256 task 115 best score
−3.129791 vs −3.630971. Preserve exact checks (`coop-speed-62/live.log`);
these are separate from the ordered CH62 lane. No global repeatability claim.

### Shared receptor and pool integrity — 2026-12-29

[CH62](ensemble-64.md#ch62-different-ligands-at-one-receptor-2026-12-29):
10GS cross-target throughput 1.36→3.39/s (16 distinct strings, 10 pairs),
1.82→4.69/s (64 strings, one pair). No drift or 10/s qualification.
A separate file-output regression reproduced `--resume` accepting a pool
replaced by `{}`. Journal the requested pool on successful tasks, check it
on resume and protect the path on output preflight. Do not claim historical
pool integrity from the old journal alone.

### Diverse2 batching — 2026-12-29

[CH59–61](ensemble-64.md#ch5961-high-throughput-admission-with-diverse2-2026-12-29):
width 5→32 cut paired process wall by 21.87% on eight dev targets, 45.51%
when amortizing grids over five seeds (3.22→5.81 target-seed trials/s).
Unchanged ranked index, artifacts, effort and pool bytes. Packed four-receptor
journal verification overlap separately saved 4.28%. Next gate: matched
unique ligands at shared receptors, preserving pool and journal durability;
measure final publication, not just screen. CH63 adds opt-in text DB storage
for the per-stream pools. Do not extrapolate to the 100k workload.

### Diversity per unit time — 2026-12-29

[CH57–58](ensemble-64.md#ch57-measured-diversity-and-prepared-input-gpu-cost-2026-12-29):
two-conformer prepared screening pilot +0.39% median paired wall overhead
on eight dev targets. Separate frozen GPU pools: symmetry-aware fill recovered
nine distinct poses in all 1,210 lists without additional docking. Exposed
held diverse2 Top-9 156→160/195; CI includes zero. Next: verify on independent
targets, including flexible ligands, and time preparation, screen, selection
and final publication together. Do not promote from the pilot alone.

### Cooperative CPU controls — 2026-12-29

[CH33, CH43 and CH45–56 research controls](cooperative-ensemble.md#cooperative-follow-up-2026-12-29):
PB2 CPU retained-graph Top-9 was 846→859/1,515 for RE8→CSA+RE8,
29 gains and 16 losses. All five unresolved identities still count as misses
on 1,540. This is not a symmetry/PoseBusters or production GPU comparison.
No default change. Investigate the new mixed-width CUDA ledger mismatch,
then qualify repeatability, independent quality, time, and recovery before
CH44. CH52/55 is a first-half CPU replay, not a persistent GPU archive.

### Cooperative depth and final-stage controls — 2026-12-29

[CH41–42](cooperative-ensemble.md#local-depth-and-hard-refinement-ch4142-2026-12-29):
CSA+RE8 held Top-9 at local 64/128/192 was 110/111/99 of 195. On separate
frozen CE pools, direct OPT00 reduced the objective for 5,378/5,445 poses
but cost 171,696 extra calls and lost one held Top-9. Keep the defaults.
CH43 input preflight only: verified the Q23 paired prepared hashes and
`inspect-prepared` on 308 ligands + 308 receptors, checked source reference
and receptor hashes, and confirmed the holo box policy. 140/308 ligands
have ≥8 prepared active torsions (136/303 after the five existing identity
exclusions). `coop-main-20261229/ch43-preflight1` is **not** new docking,
PB-valid evidence or a blind panel. GPU repeatability, integrated redocking,
independent validation and production CLI/DB qualification remain open.

### Cooperative search follow-up — 2026-12-29

[CH33/36](cooperative-ensemble.md#ordering-probe-and-continuation-ch3336-2026-12-29):
new stock and diagnostic ordered traces each matched 216/216 within build,
but all 24 cross-build populations diverged and historical stock failures
remain. Live test-only continuation at two exact proposal boundaries passed.
[CH34–35](ensemble-64.md#adaptive-generation-and-suffix-audit-ch3435-2026-12-29):
44,544/61,952 attempts on 121 ligands, 137 failed attempts; two held ligands
lost a center. [CH37–39](cooperative-ensemble.md#repeated-archive-and-adaptive-quota-ch3739-2026-12-29):
repeated contact donors improved held Top-9 by three but lost four Top-1;
adaptive hard quotas had no ≥8-torsion Top-9 gain. [CH40](cooperative-ensemble.md#heavy-balanced-fragment-crossover-ch40-2026-12-29)
changed 300/605 subtree masks but lost four dev Top-1 hits. No production promotion.
Resolve the CUDA divergence before integrating the generations, local and
final refinement studies, independent qualification and CLI/DB support.

### Receptor-guided starts and population diagnostics — 2026-12-29

[Live early stopping](ensemble-64.md#adaptive-prefix-pilot-2026-12-29)
reproduced the chosen prefixes in 2,304/4,096 attempts on eight dev targets.
[CPU controls](cooperative-ensemble.md#pocket-and-contact-controls-2026-12-29):
matched search calls, held Top-9 spread→pocket 111→108, migrate→novel/contact
110→113/110. No confirmed benefit. [Four GPU populations](cooperative-ensemble.md#resident-population-restarts-and-repeatability-2026-12-29)
re-evaluated carried elites on 10GS and 1HSG. Work accounting passed, but
nine of 192 traced population comparisons differed. Isolate the earliest
initialization-solve gradient/pose discrepancy before considering a persistent
bank or any promotion. Keep adaptive depth and all start policies experimental.

### Energy and frame diversity controls — 2026-12-29

[Generation and selection](ensemble-64.md#energydiversity-tradeoff-and-generation-depth-2026-12-29):
repeatable 8-target 512-attempt depth pilot and 7,470 CUDA jobs on Panel v2.
Pareto8 lowered mean relative energy for 74/86 full-width sets. Held Top-1/9
126/162→131/165 but dev 235/323→234/323, unequal realized work. [CPU CSA+RE8](cooperative-ensemble.md#conformer-and-frame-controls-2026-12-29):
changing only the second conformer was neutral on held Top-1/9; spreading two
hard starts improved the separation metric but not reliably hit rates. No
promotion. Check pocket occupancy versus boundary-seeking starts and use an
independent evaluation cohort before choosing an initialization policy.

### Hybrid starting conformers — 2026-12-29

[External state-library](ensemble-64.md#opt-in-library-selection-2026-12-29)
can oversample up to the existing 128-attempt parent cap and export a bounded
energy-windowed set by shape, chain/ring torsions and polar distance changes.
Synthetic native round trip: auto 288 attempts across four parents → 8/1/1/8
rows, zero rejected, 270 unselected. Fixed 8/16/32/64/128 attempts per parent
also verified these widths. The auto library (including original attempt IDs
above 99) completed 18/18 mini-receptor CPU tasks and aggregated to four parents
in JSON, TSV and SQLite. This is not evidence for an optimal generation
budget. Panel selection replay improves chain TFD but not minimum RMSD vs
shape-only selection. No default change; adaptive early stopping, larger
research budgets and MC starting-frame design are separate work.

### Conformer flexibility and elite transfer — 2026-12-29

[CH23 replay](ensemble-64.md#ch23-flexibility-replay-2026-12-29) retained 183/195
held pool hits but no Top-1 gain over fixed diverse8. [CH24–26](cooperative-ensemble.md#prepared-starts-and-frame-migration-2026-12-29)
add prepared-torsion controls and cross-conformer rigid-frame transfer at CPU
stage boundaries. Two-stage held Top-1 81→83 and Top-9 110→110, with equal
measured search calls and different post-search direct calls. The four-stage
control doubles the cap and is a separate comparison. No default change.

### Cooperative conformers and resident checkpoint — 2026-12-29

[Protocol and evidence](cooperative-ensemble.md). A two-stream CPU ensemble
uses separate prepared trees, shared hard-pool selection, and uniform vs
prepared torsion controls. Three-target wiring checks passed. A separate
10GS live CUDA test installed two reciprocal children in each of three RE8
runs within the unchanged cap. No production preset, cross-conformer exchange,
repeated migration or GPU ensemble claim.

### Expanded conformer generation — 2026-12-28

[Ensemble64](ensemble-64.md): 121/121 Panel v2 ligands prepared, including
13 separate stereo-H cases. 4,031 nonduplicate conformers from 7,744 attempts;
2,558 inside the ligand-relative 10 kcal/mol window. Fixed chain allocation,
energy versus diversity controls, and separate primary/supplement replay.
Generation coverage does not establish improved docking accuracy.

### Proposal and island follow-up — 2026-12-28

[CH11–20 definitions and replay](search-and-pose-spec.md#proposal-and-island-experiments-2026-12-28).
Panel v2 82 dev × 5 + 39 held × 5. CPU common Top-1/9 (≤2 Å).
All five proposal arms completed, 13,430,802 / 6,389,760 evaluations each,
zero pairwise effort mismatches. Independent MC reproduced all 605 earlier
run receipts apart from execution order and timing. Dev / held hits:

| CPU proposal | dev /410 | held /195 |
|---|---:|---:|
| MC |149/216|76/100|
| lever |147/202|74/91|
| adjacent pair |152/213|74/100|
| progress-based local cap |153/217|75/100|
| rigid proposals first |141/207|71/87|

The progress rule shortened 21,511 / 10,478 solves and increased solve count
from 161,820 to 174,109 on dev, but did not improve held accuracy. None of
these arms qualified for promotion. This is not evidence for reducing effort.

**Island controls.** All seven arms completed with zero local errors and
13,433,151 / 6,389,760 measured calls per arm, identical within each pair.
The four original arms replayed across 2,420 runs excluding timing, execution
order and the newly added second donor rank. The 605 S1 runs also reproduced
the earlier S1 panel. Separate admission rules from the MC panel apply.

| CPU island | dev /410 | held /195 |
|---|---:|---:|
| S1 |159/218|86/107|
| continue |156/217|86/110|
| donate |157/216|86/106|
| stalled |157/216|86/106|
| novel |157/217|86/107|
| early |155/213|87/109|
| early + novel |158/216|87/110|

Early + novel replaced the second-ranked donor with rank 3 or 4 in 281 / 143
runs. Against early alone, Top-9 gained 3 / 1 hits net, with target-bootstrap
95% intervals [0,1.71] / [0,1.54] pp including zero. In the exploratory ≥8
active torsion held stratum (`--by-flexibility`), early + novel and continue
both reached 30/70 Top-9, versus 27/70 S1. No promotion or speed claim.
The final receipt guard also rejects island diagnostics on production paths,
even if the second donation was skipped; the panel predates this guard.

**CH13 historical replay, not a new docking run.** Q33 sealed GPU pools
regenerated both coverage CSVs byte-for-byte. Among 344 selected conformers
from 86/121 eligible targets, the heavy rotatable edges agreed after mapping.
Only 31 targets kept the same ordered directed axes across all four inputs;
50 reordered axes and 5 had at least one reversal. No torsion vectors were
transferred. Among 56 dev targets, single→multi Top-1 147→154/280, Top-9
209→209. Among 30 held targets, Top-1 79→98/150 (+12.67 pp [3.33,24.00]),
Top-9 114→129 (+10 pp [1.33,20.67]). These are descriptive, post hoc splits
of previously examined data with 35 exclusions, unequal actual effort, a
different search budget and ranking policy; not a blind test or comparison
to the CPU arms. A transfer requires fully checked chemical identity, axes
and reference frames, or direct use of separately prepared conformers.

### Ordered search budget measurements

[Budget sweep](../benchmarks/results/vina127_reference/BUDGET.md) separates
per-solve caps, search width, depth, structure-based allocation and a direct
refinement stage. Compare panel hits and library throughput separately;
retain OPT-00 and existing defaults until independent confirmation.

### Ordered intramolecular gradient experiments

[10k replay and pair kernels](../benchmarks/results/vina127_reference/PAIR_SCREEN.md):
all 10,000 pose hashes and effort records replayed. The Armijo-gated binary
measured 22.22/s overall despite a short paired rate of 31.88/s; a late
slowdown was not reproduced by the same ligand slices in fresh processes.
Do not extrapolate the short runs. CR07 now probes exact and partial pair tiles.
The opt-in ordered warp skips endpoint writes for exact zero vectors while
keeping full-warp participation, scoring and work counts. The integrated PTX
matches the sparse pilot (+2.61% on 128 distinct ligands, +8.16% on 44 flexible
ligands). Sparse 10k replay completed 10,000/10,000 in 334.02 s (29.94/s),
matching all original ordered pose hashes and effort fields. Peer-mask and
unroll variants remain isolated.

### Cooperative BFGS trial projection

[Warp sweep and clock probes](../benchmarks/results/vina127_reference/DENSE_BFGS.md):
retain dense OPT-00; skip chart projection after a failed Armijo energy check.
The call still counts against the budget. D≤12 transposed storage, direction
fusion and shared Hessian storage were measured in isolation and not adopted.
Next isolate torsion projection and pair accumulation costs, and validate on a
larger screen before extrapolating kernel gains.

### Non-BFGS staged search (research)

[First-order evidence](../benchmarks/results/vina127_reference/FIRST_ORDER.md):
standalone CUDA FIRE/BB1 ± fixed RMS scaling, cell shortlist, CPU MAP-Elites/DE,
optional GPU steric intervals and FP64 finalization. FIRE → AdaDelta avoids
BFGS when RE8 is disabled. No runtime preset change. No convergence or
matched-quality speed win established; next compare actual work and wall,
validate chemistry coverage and test a larger symmetry-aware panel.

### Native screen throughput

[Dynamic launch slots](../benchmarks/results/vina127_reference/DYNAMIC_SLOTS.md): `--dynamic-slots` can pre-stage a second bounded window, check snapshot events once per selection, and refill up to 16 outstanding launch positions. It is opt-in: the 128/248 pilots improved against FIFO32 but did not consistently beat FIFO16. The resume identity now distinguishes both dynamic slots and cached workspaces. Keep the candidate-admission schedule fixed and investigate differences in pair-gradient accumulation before making replay claims.

[Conditional CUDA OPT-01 rechart](../benchmarks/results/vina127_reference/RECHART.md) is implemented for standalone and resident warp controls. At cap 128, line-search failures fell from 204 to 35 of 1,536 plain solves and 97 to 54 normalized, with more actual evaluations and no gradient convergence. Preserve defaults. CR07 seven and screen ten live checks passed on the revised module; the earlier CUDA 700 modules were rejected.

[FD-009 budget and parallel first-step diagnostics](../benchmarks/results/vina127_reference/ARMIJO.md): 384/384 eight-way packed OPT-00 first steps matched serial selection, but 3,754 physical evaluations vs 810 consumed. This does not implement multi-iteration resident speculative search. OPT-01 budget sweeps up to 512 evaluations did not establish convergence. [Flexible panel](../benchmarks/results/vina127_reference/FLEXIBLE.md): no automatic schedule or history change justified.

[Shared warp ordered gradients](../benchmarks/results/vina127_reference/ORDERED_PAIRS.md): matched 1k ordered 38.697 s vs atomic 84.327 s and Uni-Dock 75.441 s. Single-process 10k ordered 327.40 s. Paired 121-target, two-seed symmetry totals tied, but the flexible subgroup lost two Top-1 and two Top-9 hits. Keep opt-in. `screen --opt01-trial` now separately compares atomic resident L-BFGS histories and first-trial normalization; the singleton GPU smoke and replay identity tests passed. Do not infer convergence from completion.

[10k pilot and matched OPT-01 controls](../benchmarks/results/vina127_reference/RESIDENT_10K.md): all 10,000 selected inputs completed in 768.02 s. The separate matched 1k comparison **favored Uni-Dock** (76.201 vs 82.582 s). Retain opt-in allocation reuse pending repeat and race analysis. The normalized first trial reduced line-search failures but did not establish convergence or pose quality. The separate `--benchmark-steric-re8` control now connects bounded CUDA exchange to both resident epochs; 3PTB live receipt checks passed. Lineage, population-level quality and multiple devices remain unqualified.

[Same-receptor speed trial](../benchmarks/results/vina127_reference/STREAM_SPEED.md): bounded FIFO stream refill and opt-in alternate four-warp/16-task operating point. On one shared device the 139-task run exceeded Uni-Dock balance throughput with unchanged native 1024×15 limits. Do not infer matched pose quality, bitwise parity with every window, or support for an automatic policy change. Validate larger libraries and additional architectures before automatic selection.

### Native MC and exchange follow-up

[Two-seed PB2, shared receptor timing, termination audit and CPU optimizer control](../benchmarks/results/vina127_reference/NATIVE_FOLLOWUP.md). The GPU exchange primitive is tested separately; the resident v1 controller does not schedule it. Remaining: account for exchange work in the controller, isolate line-search failures and gradient stagnation, and increase effective heterogeneous packing. No preset change.

### Vina reference and FerrumScore

Owner direction, 2026-12-19. These are targets, not existing CLI presets.

The [first reference probe](../benchmarks/results/vina127_reference/RESULTS.md)
adds side-by-side `fd-scoring` and `fd-optim` `vina127` modules, a research
example and live comparison script. The CUDA mode samples uploaded maps in
FP32 with the existing bundled PTX; host control and direct refinement remain
FP64. Do not mistake local fixture agreement for seeded search equivalence.
The [stream audit](../benchmarks/results/vina127_reference/STREAM.md) matches
32/32 first proposals at seed 42 against instrumented Vina 1.2.7; only 13/32
first hunt solves also matched pose and evaluation count. The repeated site
sampler keeps device buffers, not MC state. The separate [resident pilot](../benchmarks/results/vina127_reference/RESIDENT.md)
puts FP64 independent-chain MC, BFGS and per-chain archives on CUDA. It is
not a product backend; merge and direct refinement are still on CPU. The
[warp follow-up](../benchmarks/results/vina127_reference/WARP.md) adds one
warp per chain, exact channel reuse, multiple ligand models per launch,
opt-in mixed map storage and independent CPU chain workers. The [CPU follow-up](../benchmarks/results/vina127_reference/CPU.md)
separates output-preserving work-buffer reuse from the CPU-only `--cpp-order`
experiment (21/32 first hunts match pose and calls). Finish reference parity
and speed before accelerating the in-house methods: isolate remaining first
divergences, audit the final box criterion on partial archives and profile
flexible-ligand pair evaluation. The [warp scratch and seed batch](../benchmarks/results/vina127_reference/LANES.md)
reduced kernel time without changing the five measured CUDA outputs. A shared-grid
3PTB probe reached 94.1 completed seeds/s vs 42.9 on the CPU arithmetic audit,
but returned fewer successes (118 vs 123 of 128); all failed seed rows count.
[Direct comparisons](../benchmarks/results/vina127_reference/DIRECT.md) separate
the unmodified wheel from external C++ with an explicit proposal count. At
8 × 32 on the 139 prepared PB2 inputs, single-target process sums were 81.69 s
C++, 19.67 s CPU, 83.81 s GPU including failures. This is a setup-dominated
probe, not a stock-search benchmark. `--dock-only` in the research example
allows off-site input conformers without skipping final validation. Full PB2
CPU comparison: 139/139 completed stock vs 136/139 Rust; symmetry Top-1
79 vs 74, Top-9 112 vs 106. The opt-in [Vina finalization probe](../benchmarks/results/vina127_reference/FINALIZE.md)
restores all three rejected winners without hiding rank-nine penalties. Keep
strict results separate. The [CPU search arithmetic audit](../benchmarks/results/vina127_reference/CPP_SEARCH.md)
matched 512/512 prefix Hunts, 38,862,917 full search calls and all 36 wheel
ranks on four fixtures. Keep `--cpp-search` opt-in pending broader validation;
this evidence does not transfer to GPU trajectories. The [multi-warp experiments](../benchmarks/results/vina127_reference/BLOCK.md)
add seven pair stripes, two concurrent Armijo trials and a combined mapping
as separate opt-ins. Charge all physical calls, including discarded trials;
keep the default warp and product presets unchanged. The [GPU latency and
batch increment](../benchmarks/results/vina127_reference/LATENCY.md) trades
cold shared archive storage for lane-local coordinates, fuses BFGS direction
updates, reuses row candidates and overlaps initial map and module work.
[Wide search](../benchmarks/results/vina127_reference/WIDE.md) raises the
per-search limit to 1,024 and compares the default archive with experimental
best-only retention. Neither short search nor reduced retention is promoted.
Bound long GPU launches
with persistent state and qualify sustained screening separately.
Keep alternative prepared typing and symmetry cases in the qualification.

1. Freeze the upstream 1.2.7 source identity, license review and CPU oracle.
   Extend the [existing comparisons](compatibility-and-validation.md) from four
   poses to probes for typing, exclusions, radial tables, cutoff boundaries,
   grid alignment/interpolation, box penalty, direct and map gradients,
   intra reference and torsion reporting. Compare components, not just totals.
   Keep the upstream executable/package external to the native runtime.
2. Match independent MC to upstream, not a collection of tuned variants.
   Audit RNG and initialization, mutation selection and scale, BFGS and line
   search, acceptance, extra solves, effort heuristics, merging, clustering,
   direct refinement and reporting. Replay controlled single-chain steps first,
   then multi-start runs with actual work counters. Distinguish policy parity,
   numerical tolerances and exact seeded trajectories. Do not silently relabel
   historical `mc-chains-v1` or change prior `vina` receipts.
3. Develop the [FerrumScore](ferrumscore-calibration.md) objective separately.
   Compare both scorers on identical poses, then cross each with independent
   and Cooperative search. Keep ring fields and other new terms out of the
   Vina reference. Qualify CPU first, then CUDA independently; keep current
   defaults until reviewed. Reuse shared primitives, not duplicate runtimes.

### Hard-pool replay and directional field pilot (2026-12-19)

The [CPU pilot](../benchmarks/results/hard_pool_cpu_2026-12-19/RESULTS.md)
freezes the pre-clustering pool via `search_policy_bench --capture-hard-pool`.
Use `benchmarks/hard_pool_replay.py` for fixed-pose experiments only. Separate
post-search diagnostics from search effort. In one seed the upstream Vina
Top-9 exceeds RE/8 pool coverage. Next: validate wider search and direct
refinement on development targets before changing defaults. The parallel-ring
field is offline only; no CUDA or gradient qualification.

### Cooperative RE parameter screen (2026-12-19)

The [parameter study](../benchmarks/results/steric_cooperative_re_cpu_2026-12-18/PARAMETERS.md)
adds seven single-variable CPU arms to `search_policy_bench`, with explicit
ladder/temperature receipts. The benchmark uses one arm table and the existing
`StericBankCell` instead of duplicating factorial labels. `BankPolicy` replaces
independent cell/cooperation/exchange flags; the two directions of an exchange
share one checked charge path. Existing Rust entry points, default independent
MC and CUDA policies remain unchanged. The development panel selected
`coop_re8_strong` for PB2 follow-up, not for default deployment.

### Resident RE preparation (2026-12-19)

The CPU sweep now consumes tested disjoint edge and quota helpers. No
resident exchange launch is enabled. Split resident proposal chunks at each
exchange boundary; run destination-lambda cross scoring separately after all
warps settle (no new block barriers in independently retiring MC warps).
Reserve two calls per eligible edge, charge each started destination even on
invalid outcomes, then swap only current walker pose and destination energy
on joint acceptance. Keep RNG, best, quotas and counters slot-owned. Validate
`last_states`, cross receipts, suffix parity and failure accounting; disable
lineage until it tracks swapped walkers. The current v1 hard-only evaluator
array is not a valid implementation of Hamiltonian exchange.

### Cooperative exchange CPU research (2026-12-18)

`search_policy_bench` now compares `coop_re8`, `coop_re16` and `coop_re32`
with both no-swap controls. `StericBankDiagnostics` gains exchange interval,
started cross-call count and invalid count (source change for external struct
literals). Existing v1 `dock` manifests reject exchange diagnostics. No CUDA,
production preset, equilibrium sampling or default change. See the
[paired development results](../benchmarks/results/steric_cooperative_re_cpu_2026-12-18/RESULTS.md)
and [exchange contract](search-and-pose-spec.md#cooperative-replica-exchange-cpu-research-only).
RE/8 is exploratory: +6 Top-1 hits in 410 pairs, CI includes no effect. The
RE/32 negative control reproduced v1 common/native metrics and controller
accounting in all 410 pairs with zero attempted swaps.

### PB2 external preparation (2026-12-18)

On the prepared-only working tree based on `ea330151`, RDKit 2026.9.3 and
Meeko 0.8.0 prepared 111/308 strict pairs and 139/308 in the separate
[meeko_pocket_v1 arm](../benchmarks/posebusters_v2/README.md#external-pocket-sensitivity-arm).
All 111 common ligand/receptor PDBQT pairs and boxes were unchanged. The new
arm omitted 117 incomplete residues on 23 targets (599 observed heavy atoms,
minimum box distance 8.3827 Å). Rechecked retained coordinates and verified
all 139 packed ligand rows. First failures: 107 incomplete pocket residues,
55 other receptor failures, five reference identity and two output validation
failures. No general flexible macrocycle support or accuracy gain implied.

### Prototype retirement (2026-12-18)

Breaking experimental Rust API changes on the prepared-only tree, base
`ea330151`. A workspace caller audit found no runtime or benchmark consumers
for these separate prototypes. External library consumers are not observable.

- Retired `fd-cli::screen_intake` (standalone JSONL), `fd-optim::scheduler`,
  `fd-optim::telemetry` and `fd-cuda::hetero_dispatch`. Use the bounded JSON
  `screen` manifest, `streaming`, `heterogeneous` and `cross_ligand` paths.
  The actual screen metrics, memory admission and device ownership stay in place.
- Removed the unused persistent `DiskCache`, entry/grid codecs and `checkpoint`
  state serializer, which never restored a running search. Kept journal digest
  tags and version, key golden vectors, in-memory grid reuse and task-level
  `--resume`. Counted and legacy MC still compare candidates and work directly.
- Removed `fd-optim::decoy_dataset`, `fd-scoring::plugin_registry` and the
  test-only T09 adaptive MC allocator. No automatic substitute for these APIs.
  Custom pair terms, adaptive ensemble allocation, the checkpoint/restart
  research benchmark, independent numerical references and evidence remain.

Rust: 271 → 258 files; 210,474 → 201,393 lines (−9,081). Dedicated tests and
support account for −3,187; the other −5,894 include inline tests and T09.
This does not measure executable size or throughput.

### Prepared-only cutover (2026-12-18, base `ea330151`)

Owner decision: retire product raw chemistry, adapter subprocesses, the standalone
preparation bridge, input conformer and receptor member generation, and their
cache. Preserve prepared graph/stereo checks, historical AD4 charge exclusions,
external ensemble docking, joint refinement, and scientific benchmark receipts.
The new `fd-prepared-library-v2` stores exact ligand file pairs; no migration
from raw SMILES snapshots or direct library-to-screen dispatch is implied.
CLI cases cover order, source removal, corruption, unsupported versions,
no overwrite, links and refusal of the retired build option. Receptor inputs
remain ordinary prepared files. Old WS29 evidence is historical only.

Local release check: `3ptb`, `1stp`, `1hsg`, `10gs` ligand pairs packed in
that order into 20,840 bytes and all four rows verified. For the 3PTB WS18
case, CPU Vina and Vinardo `scores.tsv`, `poses.pdbqt` and `poses.sdf` matched
the pre-cutover artifacts byte for byte, with unchanged configuration and
effort. All 16 top-level commands matched the CLI table. No live external
preparation or CUDA validation is implied.

The Rust snapshot went from 339 files / 276,006 lines to 277 / 211,892
(`rg --files -g '*.rs'`, including comments). Of the 64,114-line reduction,
28,053 lines are dedicated test/support files; the other 36,061 include inline
tests. This is a scope reduction, not a runtime speed or binary size claim.

The historical starting point is the [bootstrap](bootstrap-validation.md).

### CLI test consolidation (2026-12-18, base `ea330151` plus cutover)

Combined repeated help/status calls, device preflight checks and canonical
schema rejection cases. Preset builder checks now run as unit tests; the
CLI rejection table runs in `tests/cli.rs` instead of a separate WS25 target.
Shared launch and TSV helpers preserve the separate clean-environment tests.
Across `cli`, WS25, canonical dock and the affected screen validation tests,
`strace -f -e execve` counted 276 → 256 FerrumDock invocations (20 fewer
help/status calls and one fewer device discovery, plus a new CSA rejection).
This is a subset count, not a timing measurement. Net Rust change: −366 lines
(−451 integration/support, +85 inline tests), −13 test functions, −1 file.
No scoring, search or CUDA execution changes.

### Prepared-input deduplication (2026-12-18, base `ea330151` plus cutover)

FD-005, FD-009 and batch tests now load the prepared graph with `fd-chem`.
They retain the benchmark's all-ROOT pivot, independent FP64 arithmetic and
FD-009 symmetry enumeration. FD-009 and the batch suite share CPU grid layout,
site packing and seeded starts. Across 3ptb, 1stp, 1hsg and 10gs, before/after
FD-009 inputs (including both profile descriptors, permutations and 64 starts)
matched. FD-005 CPU grid values, headers, templates, pairs and 64 generated
poses per complex matched byte-for-byte in a local comparison. No device timing.

The CLI shares non-final JSON field formatting and capability qualifications.
Registry and AD4 tests use their existing CLI suites; the unused raw-preparation
fixture helper is gone. Rust totals: 277 → 272 files, 211,892 → 210,840 lines
(−315 in `src`, −260 in examples, −477 in tests and test support).

### Host and fixture deduplication (2026-12-18, base `ea330151` plus WS18)

MC, CSA and LGA now share initialization and heavy-coordinate checks. Dock,
minimize and the research API share energy conversion. The file and screen
JSON readers share grammar but retain distinct depth, escape and integer
policies. Their parser tests run once, not in every importing test binary.
FD-005, FD-009 and batch tests share fixture helpers in `fd-cuda/test-support`.
On the WS18 case below, post-change release scores, PDBQT and SDF matched the
prior debug artifacts byte-for-byte for both profiles. This is not device or
throughput evidence. The separate JSONL intake was subsequently retired.

### WS18 — Final distance windows (2026-12-18, base `ea330151`)

Implemented [opt-in CPU release filtering](cli-and-artifacts.md#final-distance-windows)
for one prepared pair. `fd-scoring` checks the same resolved distances used by
search; `fd-cli` filters before ranking and records outcomes and configuration
identity. No default, kernel or objective change. On 3ptb with the documented
windows, seed 11, four chains and 40 MC steps, both debug and release Vina
retained 6/9 in-window before final selection (4 written), Vinardo 9/9 (8
written). Independent distance checks on the 12 debug PDBQT poses passed.
This tests filtering, not pose recovery. The `search_opt_ins` tests cover
incompatible options, unchanged direct scoring and empty output after a miss.
[WS18 scope and comparison](workstreams/18-explicit-docking-restraints.md)

### Native runtime and result implementation (2026-12-05)

| Area | Implemented | Remaining acceptance |
| --- | --- | --- |
| Fixed-pose evaluation | Vina/Vinardo CUDA direct and flexible grids, AD4 CUDA direct terms and atom gradients, CPU imported AutoGrid maps | Live CUDA comparisons for the new kernels, AD4 GPU grids and molecular search |
| Local optimization | CPU direct bounded opt00 on AD4 with profile-specific pose and score output | CUDA minimization for this profile |
| Population search and devices | LGA and CSA reuse a persistent direct-RMSD coordinate bank on a selected device. Device-specific launch validation and driver-free diagnostics are available. | Resident candidate generation and selection, population-search multi-device equivalence and throughput |
| Prepared chemistry | Ring membership from declared bonds and reproducible sampling of prepared ligand torsions with symmetry, stereo and RMSD checks | General raw-input chemistry perception and receptor conformer generation |
| Result datasets | Single-seed `dock --parquet-dir`, bounded independent reader, atomic Linux publication, SDF/PDBQT/TSV export. Preview-2 datasets are no longer written or read | Coordinate-changing refinement lineage, screen/ensemble output, multi-task restart/merge, larger workload qualification |

[AD4 molecular evidence](ad4-scoring-parity.md), [CLI contracts](cli-and-artifacts.md), [Release gates](release-checklist.md)

### Resident CUDA LGA (2026-12-07 candidate)

G04 adds opt-in `dock --resident-lga` for Vina/Vinardo prepared-pair docking
on 64-bit Linux with CUDA `opt00`, direct RMSD and seeded Halton starts.
The candidate passed live mixed-work and fixture checks on the RTX 4070 Ti
SUPER and RTX 5070 Ti. It records joint and value-only evaluations separately
and identifies unresolved effort.

In the original 24-target development panel at local-search rate 0.25,
native LGA ran slower than host-controlled CUDA LGA. Median paired prepared
search and selection took 3.24× as long on the RTX 4070 Ti SUPER and 7.48×
as long on the RTX 5070 Ti. The native top-1 delta was −1.88 percentage points (pointwise
95% CI [−4.79, +0.63]). The December 8 four-target pilot measured the
archive update optimization. It reduced native search and selection time
on both GPUs, where host-controlled CUDA LGA remained faster. Native LGA
remains opt-in. G05 retains the heterogeneous and ensemble qualification gates.
[G04 verification](workstreams/24-native-population-search-and-ensemble.md#g04-verification-2026-12-07),
[Archive-update pilot](workstreams/24-native-population-search-and-ensemble.md#g04-archive-update-pilot-2026-12-08),
[CLI options and artifacts](cli-and-artifacts.md#population-diversity-on-cuda)

### Native chemistry score prototype (#115 C1)

An opt-in [CPU direct score path](workstreams/29f-native-preparation-pipeline.md#c1-cpu-direct-prototype)
prepares a narrow explicit-H 3D SDF and a rigid one-residue glycine PDB in
memory. The synthetic fixture covers both analytic XS profiles. The next
chemistry gate is independent toolkit comparison on the admitted state and
qualification of complete standard-protein receptor templates.

### Native ligand embedding (#167)

The WS29-C library reads restricted SMILES and 2D SDF using shared WS29-A
topology and passes validated conformers to native profile preparation.
Fixtures cover aromatic encoding parity, nitrile and alkyne preparation,
and stereo-dependent substituent rejection. External conformer quality
and downstream docking recovery remain unmeasured.
[Scope and verification](workstreams/29c-native-distance-geometry.md#native-library-implementation)

### Recorded status (2026-12-02)

| Items | Status | Evidence and limits |
| --- | --- | --- |
| FD-001.01–.06 | Implemented for `fdmol-v1` | [Completion note](implementation-plan.md#fd-001-completion-note); external preparation, no chemical perception |
| FD-002.01–.04 | Implemented, CPU | [Completion note](implementation-plan.md#fd-002-completion-note), including the alignment follow-up |
| FD-003.01–.03 | Implemented, CPU | [Completion note](implementation-plan.md#fd-003-completion-note); analytic pairs, FP64 grid |
| FD-003.04 | **Partial** | Four Vina/Vinardo 1.2.7 crystal-pose references, including versioned `vinardo_reference.json` fixtures, release Vinardo grid convergence and upstream `no_refine=True` map checks. The 8 A GPU grid residual was traced to FP32 input quantization. Upstream per-term, pair-membership and gradient references, detailed grid agreement and remaining direct residuals are open. [References and convergence](compatibility-and-validation.md#92-vinardo-127-crystal-pose-comparison), [cutoff proof](compatibility-and-validation.md#93-gpu-grid-8-a-cutoff-residual-root-cause) |
| FD-004 / FD-005 | Implemented & GPU-verified (`24f3888`, `a51b8d4`, `caf4741`) | [Kernel notes](../kernels/README.md), [FD-005 report](../benchmarks/fd005_blackwell_report.md): PROCEED on RTX PRO 6000 Blackwell |
| Real-PDB inputs (10GS, 3PTB, 1STP, 1HSG) | Committed (`cceaed6`) | [Fixtures](../fixtures/pdb_complexes/README.md); integrity, scoring and (now) docking inputs |
| FD-006 | Implemented & GPU-verified | CUDA fixed-chart local optimizer: `opt00` BFGS (`921e476`, `70f8574`), `opt01` L-BFGS, `opt02` cautious L-BFGS, `opt03` ADADELTA (`91ba1e4`); FP32 with tolerance-based agreement to the FP64 CPU reference |
| GPU receptor-grid builder | Implemented and GPU-verified (`91ba1e4`, `7eafc82`) | `CudaSession::build_grid_on_device` uses FP32 inputs/storage and FP64 accumulation for Vina/Vinardo. FD-009 measured 5–16x vs the single-thread CPU grid reference at 0.375 A. Using identical FP32 inputs, GPU and CPU grids agree within 1.907e-6 kcal/mol. [Cutoff proof](compatibility-and-validation.md#93-gpu-grid-8-a-cutoff-residual-root-cause) |
| FD-007 | Implemented (`4f2cdda`, `988fa87`) | CPU MC search + RMSD; device used for batched local solves only |
| FD-008 | Implemented for single and multi-seed complexes (`53b663e`); Wave O12 adds prepared CPU evaluators (WS16), `screen --refine-direct`/`--refine-top-k`, `pose_geometry` (WS17) and multi-seed `ensemble_poses` (WS13) | CPU/CUDA, `opt00`–`opt03`, Vina/Vinardo, `--seeds`/`--num-seeds` (`fd-dock-multiseed-v1` + bounded CUDA batch packing), opt-in `--resident-mc`, default `dof-scaled-v1` budgets (`--mc-steps auto`, `--local-evals auto`), parallel active-type CPU grids/search (`--cpu-threads`). Q-007 adds final CPU direct `--refine-direct none\|rescore\|minimize` (default `none`). FD-008.04 records 86 total runs across CUDA and PyPI `vina 1.2.7`. [Q-007](open-decisions.md#q-007-resolution), [report](../benchmarks/fd008_upstream_comparison.md) |
| FD-009 | **Measured, no promotion** | Automorphism-corrected RMSD, seeds 42–44, and matched-start `opt01` history ablation (`m = 3, 5, 7` measured, `m = 11` rejected at `FD_LBFGS_MAX_HISTORY=7`). `opt00` stays the default. [Report](../benchmarks/fd009_optimizer_report.md), [manifest](../benchmarks/fd009_manifest.json) |
| FD-010 | Single-device CLI measured; homogeneous GPU packing, `--resident-mc`, prefetch/output workers implemented | `screen` caches receptor grids (`grid_ptx_sha256` provenance), packs compatible identical-ligand CUDA tasks under `--max-inflight` with exact parity, supports `auto` budgets and `--cpu-threads`, and exposes opt-in `--resident-mc`. Mixed-ligand packing uses `fd-cuda::heterogeneous` and `cross_ligand`; overlap measurement and actual memory accounting remain open. [Report](../benchmarks/fd010_screening_report.md), [prefetch](prepared-prefetch.md), [output worker](output-worker.md), [solver](../crates/fd-cuda/src/cross_ligand.rs) |
| FD-011 | Device pool and CLI sharding implemented, hardware validation partial | `fd-cuda::multi_gpu` has one-live-GPU and simulated 2/4-device evidence. PR #9 adds static `screen --devices` sharding, device-thread sessions and manifest-order aggregation. Static Vina resident MC was measured on one node per model, with 32 tasks per arm and two paired repeats. The median one-device to two-device wall-time ratios were 1.74× for 2× RTX 5070 Ti and 1.72× for 2× RTX 4070 Ti SUPER. Four-device scaling, dynamic-schedule throughput and this paired workload on other GPU models remain open. [Two-device results](../benchmarks/results/multigpu_validation_2026-12-10/RESULTS.md) |
| CR-00..CR-08 | Rust PTX selected as sole CUDA backend by owner-authorized O17 cutover; historical CR-08 parity gates remain open | `rust-bundled` is the sole provenance; `--cuda-kernels` selection is removed. `--resident-mc` stays opt-in (`opt00`/`opt01`), and `--cuda-mapping` remains available. The cutover does not claim multi-complex parity, Compute Sanitizer, or wider CUDA validation. [Historical RFC/evidence](cuda-rust-migration.md), [Q-023](open-decisions.md) |
| FD-012 | Out of scope | External AI rescoring removed; native direct scoring/refinement remains. Do not reactivate without an explicit new owner decision. |
| FD-013 | Checklist current | Rust and Python policy CI are implemented. FerrumDock adopted Apache-2.0 for its own code on 2026-12-07. FD-013 still requires a clean-machine rehearsal on a second host, reproducibility CI evidence, final bundled PTX/cuda-oxide notices, and confirmation of the banner rights in `docs/assets`. The embedded Richardson Top8000 rotamer data retain CC BY 4.0 and are excluded from the Apache-2.0 grant. [THIRD_PARTY_NOTICES](../THIRD_PARTY_NOTICES) [D-015](open-decisions.md#d-015--q-019-resolution) [Release checklist](release-checklist.md) |
| FD-014.01/.02 | Vina/Vinardo CPU and CUDA profiles | CPU reference and profile oracle, CPU/CUDA grids, `score-complex`, `dock`, and `screen` with `--scoring vinardo`. [Crystal-pose comparison](compatibility-and-validation.md#92-vinardo-127-crystal-pose-comparison) |
| FD-014.03/.04 | CPU pair, grid, `.map`, F0/F1 implemented | `score-pair --ad4` exposes typed AD4.2 pair energy and Cartesian gradients; `fd_scoring::ad4_grid` provides a binned CPU FP64 trilinear AD4 grid and `ad4_map` parses AutoGrid `.map` files. `fd_scoring::custom` adds seven composable CPU terms plus `ElementRadialProfile` and `ElementFeatureProfile`. Experimental single-seed AD4 grid docking (`dock --scoring ad4`) runs on CPU or CUDA, without AD4 screening or multi-seed docking. [AD4](../crates/fd-scoring/src/ad4.rs), [custom terms](../crates/fd-scoring/src/custom.rs) |
| Raw-input gateway and preparation | Retired | Use externally prepared `fdmol-v1` and PDBQT inputs. |
| Heterogeneous CUDA layout (PR #12 and Wave H) | Library candidates | `fd-cuda::heterogeneous` packs independent ligands and chains; `cross_ligand` supports compatible mixed layouts and `resident_mc` adds library-side contracts for bounded GPU MC chunks. [Device search](device-resident-search-next.md) |
| Geometry scaling (PR #13) | CPU reference | `fd-core::geometry_metric` and `ScaledObjective` have fixed-chart derivative tests. The CPU molecular local solve uses them behind the opt-in `dock --precondition diagonal` for `opt00`/`opt01` (WS10 K02; CPU only, default `none`). Matched-quality ablations and any CUDA variant remain open. [Geometry experiment](geometry-aware-optimizer.md) |
| Offline Python tools | Prepared latency runner | `benchmarks/compare_engines.py` records latency; external chemistry is benchmark tooling, not part of the executable. |

### Controlled search comparison (2026-12-03)

Runtime source `105f29b` implements a bounded WS04 / WS12 CPU evidence increment:
validated shared raw initialization for MC/LGA/CSA, an existing-runtime
comparison example, independent actual-work guards/counters, optional elapsed
search-time budgets, and common/native output artifacts. The four prepared
fixtures and seeds 42–44 produced 216 equal-evaluation and 216 equal-search-time
runs. Both complete run sets and all saved candidate metrics passed independent
validation. [Measured report](../benchmarks/search_policy_cpu_report.md),
[protocol](../benchmarks/search_policy_protocol.md).

This does not complete production search integration or the ordered local-solver
selection experiment. BFGS and MC defaults are unchanged. Native failed-local
work accounting differs from actual work when the benchmark deadline interrupts
a solve; the observer records exact actual calls, while the runtime error-result
contract remains an open WS04 task. Next gates are native accounting, the frozen
local-solver comparison, broader untuned quality validation, and GPU execution
evidence. RNA/DNA and solvation capabilities are not inferred from this pilot.

Wave H/I/J integrate additional library modules and a standalone Pareto
protocol; see the [module inventory](../PROJECT.md#workspace-and-implementation-evidence).
The Rust candidate PTX is [bundled separately](../kernels/rust-ptx/fd_cuda_kernels.ptx);
its owner-authorized default cutover has occurred; CR-08 parity/validation gates
remain deferred.

Wave E1 synchronized `status`, `plan` and CPU CI (`8e33d29`). Wave G1
(`285db4f`) integrated the then-current 13-command CLI. Wave G3–G5 hardened
the since-retired adapter. With the integrated CLI, one CUDA ordinal
selects the single-device path and two or more visible ordinals use static
shards. Argument, manifest-content and output-conflict checks exit 2 before
probe. Unavailable CUDA or invisible ordinals exit 1.
[CLI inventory](cli-and-artifacts.md#1-current-command-surface),
[Integrity contract](cli-and-artifacts.md#5-failure-cancellation-and-output-integrity),
[Release verification](release-checklist.md#3-recorded-verification-2026-12-02)

Open work includes FD-013 release qualification, broader multi-GPU qualification,
FD-003.04 upstream term/gradient comparisons and Vina spline tables,
broader CR-08 parity validation, single-launch heterogeneous
distinct-ligand GPU batches, single-ligand warp-cooperative (`CR-06`) CLI
wiring, AD4 GPU grids/docking and trained external model weights.

### Parallel execution update (2026-12-04)

CUDA execution adds opt-in same-grid variable-topology MC, four-warp
BFGS/L-BFGS per pose, explicit resident starts, and FP64 direct-RMSD
population diversity selection. CSA/LGA reproduction and round control
continue on the host. Ensemble search supports bounded CPU start workers
and per-receptor device ownership in both equal and adaptive policies.
The focused stage preserves receptor-to-device mapping and reserves its own
starts before dispatch. The O21 integration on `1b5f07a` passed 691 release
workspace tests. Serial and parallel CPU adaptive runs produced the same
artifacts and the same ledger records, with worker-dependent event ordering.
The bundled PTX and its six source hashes match the manifest. Live GPU qualification for these population and ensemble paths remains open.
See the [CLI contracts](cli-and-artifacts.md),
[ensemble evidence](workstreams/20-double-ensemble-docking.md) and
[multi-device qualification](multi-device-runtime.md).

## 1. Priority and work rules

| Priority | Purpose | Milestones |
| --- | --- | --- |
| P0 | Establish prepared chemistry, reference math and a useful CUDA prototype | FD-001 through FD-005 |
| P1 | Produce and validate real end-to-end docking | FD-006 through FD-008 |
| P2 | Improve an established baseline and make a supported release | FD-009, FD-010, FD-013; FD-014 as prioritized |
| P3 | Scale or extend after prerequisites and a concrete workload justify it | FD-011 and deferred research |

Work on one small increment at a time. Dependencies below refer either to a
milestone gate or to an earlier item in the same milestone. Existing reference
code is a foundation, not a substitute for a named acceptance criterion.
Path names for future modules are suggestions, not claims that files exist.

Each completion note must link its commit/PR, supported subset, relevant tests
or measurements, source/preparation versions, remaining limitations and next
eligible item. Do not change a status to complete solely because an enum or
configuration field was added. GPU tasks require actual GPU evidence.

## 2. P0 — Inputs, geometry, objectives and feasibility

### FD-001 — Prepared molecular input

Specification: [prepared input](prepared-input-spec.md) and
[chemistry/scoring](chemistry-and-scoring.md). Status is recorded above.

| ID | Depends on | Work and likely location | Completion evidence |
| --- | --- | --- | --- |
| FD-001.01 | FD-000 | Freeze a versioned prepared-molecule schema and stable source/internal/output atom maps; `fd-core`, `fd-chem` | Valid and invalid schema examples; required/unknown fields, profile/version rejection and deterministic serialization defined |
| FD-001.02 | .01 | Whole-file ligand and rigid-receptor parsing, ROOT/BRANCH nesting and raw TORSDOF preservation; `fd-chem` | Noncontiguous serials round-trip; malformed nesting/endpoints, duplicate atoms and unsupported containers fail with locations |
| FD-001.03 | .01, .02 | Validate authoritative connectivity, formal/partial charge distinctions, aromaticity and hydrogen preparation state | Unknown graph/H state cannot become a negative feature; explicit source maps and merged-H parents survive normalization |
| FD-001.04 | .03 | Contextual AD-to-XS assignment under a pinned ordinary-atom profile | Carbon hetero-neighbor cases, all N/O donor/acceptor combinations, sulfur and supported metal/halogen cases match independent expected fixtures |
| FD-001.05 | .02, .03 | Build rigid groups, independent torsion tree, mobility and exclusion inputs | Direct rigid fragments have unique atom ownership; nested descendant moving sets may overlap; axes are valid with no unsupported closure; active torsions, raw TORSDOF and effective reporting torsions remain distinct |
| FD-001.06 | .01–.05 | Prepared fixture suite and provenance/round-trip report | Small rigid, one-torsion, nested-torsion and rejected cases reproduce atom identity, chemistry decisions and expected typed data |

Do not make a complete chemical perception toolkit a prerequisite. Begin with
external preparation plus authoritative graph/mapping data. Bare-PDBQT bond
inference is a separately named future compatibility policy, not an implicit
fallback. Rigid rings may exist; unsupported macrocycle closure is different
from the presence of any ring.

### FD-002 — Pose geometry and derivatives

Specification: [search and pose](search-and-pose-spec.md).

| ID | Depends on | Work and likely location | Completion evidence |
| --- | --- | --- | --- |
| FD-002.01 | FD-001 | Define prepared reference coordinates, fixed anchor, receptor frame and rotation storage; `fd-core` | Serialization and identity/rigid-transform fixtures establish one unambiguous coordinate convention |
| FD-002.02 | .01 | Implement pose retraction, rigid rotation and parent-ordered torsion subtree transforms | Unit rotations, angular wrapping, nested torsions and rigid-ring distances are preserved; closure-required cases fail |
| FD-002.03 | .02 | Cartesian-to-parameter gradient projection and optimizer coordinate/history policy | Translation, tangent rotation and torsion derivatives match the same retraction; wrap/sign changes do not create spurious history |
| FD-002.04 | .01–.03 | Geometry fixture and gradient report | Multiple orientations/axes, near-zero increments and coupled torsions pass finite-difference sweeps with declared tolerances |

### FD-003 — Molecular energy and reporting reference

Specification: [chemistry/scoring](chemistry-and-scoring.md) and
[compatibility/validation](compatibility-and-validation.md).

| ID | Depends on | Work and likely location | Completion evidence |
| --- | --- | --- | --- |
| FD-003.01 | FD-001, FD-002 | Construct receptor–ligand and variable-distance internal pair lists with exact exclusions; `fd-scoring` | No duplicate/self pairs; graph-distance and mobility exclusions checked independently |
| FD-003.02 | .01 | Direct CPU molecular objective, coordinate/parameter gradients and named reporting components | Search penalties and reported affinity/reference correction stay separate; score-only and docking-reference fixtures are explicit |
| FD-003.03 | .02 | Receptor grid layout/build, trilinear evaluation, exact interpolation derivative and boundary policy | Nodes/linear fields/interior gradients, box edges, cache invalidation and grid-resolution error are measured |
| FD-003.04 | .02, .03 | Pin upstream executable/configuration and compare the declared supported subset | Chemistry, each energy term, gradients and reporting differences have a compatibility report; mismatches are explained rather than hidden |

Full GNINA feature parity is not this gate. A scorer profile must identify the
chosen reference and its differences. Fixed cutoffs, singularity treatment,
grid/curl behavior and final refinement rules cannot remain implicit.

### FD-004 — Small CUDA prototype

Specification: [CUDA backend](cuda-backend-spec.md).

| ID | Depends on | Work and likely location | Completion evidence |
| --- | --- | --- | --- |
| FD-004.01 | FD-002, FD-003 | Optional CUDA build, target/toolchain policy and minimal versioned C ABI; `fd-cuda`, `kernels` | CPU-only build remains independent; ABI sizes/alignment and missing-toolkit/device errors are verified |
| FD-004.02 | .01 | Checked host packing, device/context/stream ownership and buffer lifetimes | Invalid offsets/sizes/types fail before launch; queued work cannot access freed/recycled buffers |
| FD-004.03 | .02 | Batched geometry, energy and gradient/projection kernels for the supported profile | Identical prepared inputs and parameters can be evaluated on CPU and device with per-pose status |
| FD-004.04 | .03 | Numerical and device-error validation | Term/gradient errors, boundary behavior, unsupported limits and asynchronous failure propagation are recorded on a real GPU |
| FD-004.05 | .04 | Profile plausible thread/warp/block mappings and data layouts | Batch-size/ligand-size/torsion measurements, transfer time, occupancy/spills and complete evaluation time are recorded |

### FD-005 — Feasibility decision

| ID | Depends on | Work and likely location | Completion evidence |
| --- | --- | --- | --- |
| FD-005.01 | FD-004 | Reproducible prototype experiment manifest and comparison scripts | Build/input/profile hashes, timing boundaries, warm-up and selected workloads can reproduce the measurements |
| FD-005.02 | .01 | Representative evaluation benchmark and bottleneck analysis | Raw per-case errors/times and distributions; small and saturated batches; one-complex and screening-relevant conditions |
| FD-005.03 | .02 | Proceed/revise/pause decision with bounded follow-up | Explain whether correctness and workload benefit justify device local optimization; no arbitrary speedup target substitutes for evidence |

This gate does not require rewriting the entire CPU docking engine. Use the
small reference components and version-pinned upstream executables where useful.

## 3. P1 — Device local optimization and real docking

### FD-006 — Local optimizer baseline

Specification: [search/pose](search-and-pose-spec.md), [optimizers](optimizers.md),
and [CUDA backend](cuda-backend-spec.md).

| ID | Depends on | Work and likely location | Completion evidence |
| --- | --- | --- | --- |
| FD-006.01 | Proceed decision in FD-005 | Molecular CPU local-solve adapter using the declared geometry/objective | Generic BFGS is not applied to four unconstrained quaternion coordinates; molecular starts and gradients are validated |
| FD-006.02 | .01 | Device optimizer state/layout and baseline BFGS/Armijo computation | Checked workspace sizing and batch/local-solve API; measured storage/reduction behavior |
| FD-006.03 | .02 | Curvature safeguards, line-search limits, finite checks, per-solve evaluation budgets and termination | Rejected/nonfinite trials do not overwrite accepted state; exhausted budgets and failed search are not called convergence |
| FD-006.04 | .01–.03 | Matched-start CPU/device local-optimization report | Final energy/gradient distributions, evaluation counts, failures and timing; coordinate/precision differences disclosed |

### FD-007 — Global search and candidates

| ID | Depends on | Work and likely location | Completion evidence |
| --- | --- | --- | --- |
| FD-007.01 | FD-006 | Logical trajectory IDs, seed derivation and versioned RNG policy | Repeatability under the declared scheduling scope; independent streams and compaction preserve identity |
| FD-007.02 | .01 | Pose initialization and translation/rotation/torsion mutations | Sampling distributions and step units are specified; rotations stay normalized; unsupported moves are rejected |
| FD-007.03 | .02 | Local-solve/MC acceptance state machine with current and best states | Downhill/uphill/equal-energy paths, rejected local solves, numeric failures and temperature semantics are verified |
| FD-007.04 | .03 | Candidate retention, diversity and stable ranking | Heavy-atom mapping and symmetry policy are explicit; no independent ligand alignment hides positional errors; valid diverse Top-k output |
| FD-007.05 | .03, .04 | Whole-search budgets, cancellation and terminal task accounting | Completed effort, partial state, no-valid-pose and failures are distinct; no unbounded loop or per-step Python callback |

The CPU reference for steric replica exchange adds an explicit Vina/Vinardo
repulsion component and opt-in F/G arms to the existing search comparison.
The reference local-solve stage uses part of the fixed cap. Qualification
on representative inputs and speed or quality comparisons remain open.
[Benchmark arms and receipts](cli-and-artifacts.md#steric-replica-exchange-benchmark)

The [cooperative CPU path](cli-and-artifacts.md#experimental-cpu-cooperative-docking)
connects the existing 16-slot reference to prepared single-pair Vina docking.
The 3PTB regression covers the fixed cap, hard-grid replay, both promotion
stages and deterministic outputs. The resident CUDA implementation, lineage
analysis and matched-budget quality comparisons remain open. The independent
MC default and T08 search behavior are unchanged. The shared T08 counters
classify unusable truncated solves as failures and count denied mutations
and fresh restarts as local failures. Each solve has one outcome.

### FD-008 — First end-to-end docking command

Specification: [CLI and artifacts](cli-and-artifacts.md) and
[compatibility/validation](compatibility-and-validation.md).

| ID | Depends on | Work and likely location | Completion evidence |
| --- | --- | --- | --- |
| FD-008.01 | FD-007 | Validated input/configuration CLI with capability checks | Effective configuration and units are recorded; unsupported chemistry/backends/combinations fail before execution |
| FD-008.02 | .01 | Pose writers, score breakdown, task results and run manifest | Atom identity/graph fidelity, checksums, completion markers and overwrite/cancellation policy are tested |
| FD-008.03 | .01, .02 | One-complex integration fixture and documented workflow | A clean supported environment produces real valid poses from prepared inputs and records limits honestly |
| FD-008.04 | .03 | First docking-quality/runtime comparison | Pinned baselines, seeds, preparation, receptor frame, symmetry-aware metrics and failures are reported together. **Measured:** four complexes, both profiles, seeds 42–44, 86 runs including CUDA and PyPI `vina 1.2.7`. [Report](../benchmarks/fd008_upstream_comparison.md), [manifest](../benchmarks/fd008_upstream_manifest.json) |
| FD-008.05 | .04 | Supported-subset report and CLI handoff update | Every advertised operation has evidence; unresolved parity/chemistry limitations and next tasks remain visible |

## 4. P2/P3 — Improvements and extensions

### FD-009 — Controlled optimizer experiments

The existing [optimizer protocol](optimizers.md) owns the experiment definitions.
These tasks do not promote a method to default in advance.
The [focused experiment protocol](focused-search-optimizer-experiments.md)
proposes the next bounded selection under existing FD-007/009 work, not new
canonical task IDs or implemented capabilities.

| ID | Depends on | Work | Completion evidence |
| --- | --- | --- | --- |
| FD-009.01 | FD-008 | Reproducible full-BFGS/Armijo baseline and evaluation counters | Baseline includes local quality and end-to-end docking outcomes, not iteration counts alone. **Done** in the [FD-009 report](../benchmarks/fd009_optimizer_report.md) (matched-start and four-complex docking) |
| FD-009.02 | .01 | L-BFGS under the same objective and line search | History-size ablation separates memory/direction changes from other algorithm changes. **Measured:** matched-start `m = 3, 5, 7`, with explicit `m = 11` rejection at `FD_LBFGS_MAX_HISTORY=7`. [Report](../benchmarks/fd009_optimizer_report.md) |
| FD-009.03 | .02 | Separate line-search/cautious-update comparison | Pin the reproduced method; do not label a partial implementation RILC-BFGS without its full contract. **Partial:** `opt02` measured as one combined variant, not separated |
| FD-009.04 | .01 | ADADELTA comparison and promotion decision | Same prepared starts/profile; equal-time/equal-quality outcomes; retain baseline when no measured advantage exists. **Done at default parameters:** baseline retained, no re-tuning performed |

**CPU fixed-chart tie selection (2027-01-03):** `f7c8e256` defers the
ordered FP64 gradient norm used for exact objective ties. It does not change
optimizer stopping norms, score ordering, or which tied pose is retained.
Against `224c9bb3`, Rust 1.100.1 on one pinned i5-14600KF logical CPU ran
five ABBA/BAAB blocks (ten pairs) on 10GS, 1HSG, 1STP and 3PTB with seeds
42–44, Vina/MC `opt00`, 12 chains × 24 proposals, local cap 128 and nine modes.
The 40 task pairs matched all saved artifacts and per-task work
(1,246,866 evaluations and 360 poses per arm); a separate four-task `opt03`
check matched 153,600 evaluations and 36 poses per arm. Mean search-stage time
was 589.65 → 581.21 ms/task; paired median reduction 1.60%
(whole-block bootstrap 95% interval 1.40–1.73%, 9/10 faster). CLI wall was
1,238.58 → 1,232.12 ms/task; paired reduction 0.51% (−0.01% to +1.03%),
which meets the −2% non-regression gate but does not establish a wall speedup.
This is a single-host, single-thread CPU result, not CUDA or an independent
accuracy comparison.

**T09 staged MC allocation (WS19)** is deferred. Qualify a single initialization
policy on development and holdout data, then evaluate one bounded allocation
policy with matched work and static MC parity. The prototype is test-only.
[Experiment protocol](focused-search-optimizer-experiments.md#deferred-t09-staged-budget-allocation)

### FD-010 — One-receptor batch screening

| ID | Depends on | Work | Completion evidence |
| --- | --- | --- | --- |
| FD-010.01 | FD-008 | Bounded batch/queue scheduler and immutable receptor-grid reuse | Cache keys include scientific inputs; shared state cannot be mutated by another task |
| FD-010.02 | .01 | Ligand-size/torsion bucketing and batch-width experiments | **Measured scope:** size/torsion buckets, stage timings, cache reuse and throughput/tail latency at fixed per-task effort in the single-device CLI. Shared-grid solver packing has separate library tests. Wider workload and device memory/occupancy characterization remain open. [Report](../benchmarks/fd010_screening_report.md) |
| FD-010.03 | .01 | Overlap preparation/transfer/compute/output where useful | **Partial:** prepared-input prefetch and bounded CPU writing use scoped workers and completion acknowledgements. Actual memory and transfer/compute overlap still need evidence. [Prefetch](prepared-prefetch.md), [output worker](output-worker.md) |
| FD-010.04 | .01–.03 | Explicit continuation/retry policy and full batch accounting | Duplicate IDs, mixed failures, OOM and cancellation preserve task identity and requested budgets |

### FD-011 — Paired receptors and multiple GPUs

| ID | Depends on | Work | Completion evidence |
| --- | --- | --- | --- |
| FD-011.01 | FD-010 | Receptor-aware memory budget, grid lifetime and eviction | Per-device byte-bounded LRU and receptor/box identity are implemented. Cache accounting and eviction are covered in tests. Workload-level turnover costs remain open |
| FD-011.02 | .01 | Independent paired-complex workload and Uni-Dock paired-batch comparator | PR #10 implements single-complex latency runs. A real paired-batch workload and comparable results remain open. [Runner](external-benchmark-runner.md) |
| FD-011.03 | FD-010 | Multi-device task ownership and error isolation | CLI static shards and library per-ordinal ownership are implemented. Single-GPU live and simulated 2/4-device pool tests cover cache behavior and failures. The CLI two-device test passed on RTX 5070 Ti and RTX 4070 Ti SUPER for static and dynamic task ownership. [Two-device results](../benchmarks/results/multigpu_validation_2026-12-10/RESULTS.md) |
| FD-011.04 | .02, .03 | Fixed-work and scaled-work measurements | Fixed-work static one-to-two-device wall time, paired task results and sampled memory were recorded. Four-device scaling, dynamic-schedule throughput, this paired workload on other GPU models and scaled-work measurements remain open. [Two-device results](../benchmarks/results/multigpu_validation_2026-12-10/RESULTS.md) |

**Open CR-06 gap.** On RTX 4070 Ti SUPER, the 1HSG/opt00 batch-16 comparison
had a 0.23356 absolute gap in mean energy against the <0.2 requirement. The
warp mean energy was lower (better) than the thread mean. The focused recheck
reproduced the exact means deterministically on the same physical device.
[Test results](../benchmarks/results/multigpu_validation_2026-12-10/RESULTS.md#test-gates), [same-device recheck](../benchmarks/results/multigpu_validation_2026-12-10/rtx4070-recheck-tests.log)

### FD-012 — External AI rescoring (retired)

The previously implemented external subprocess runner, CLI and tests are
removed. Historical source and results remain in Git history. Do not restore
this path, create another model adapter, or make neural inference part of
the current release. Native classical direct scoring/refinement is unrelated
to this removal. Data fitting #40 stays deferred.

### FD-013 — Initial supported release

Specification: [runtime and release](runtime-and-release.md).

| ID | Depends on | Work | Completion evidence |
| --- | --- | --- | --- |
| FD-013.01 | FD-004, refined after FD-008 | Record supported toolchain/device/platform matrix | Observed build/runtime/numerical results for each advertised combination |
| FD-013.02 | FD-008 | Separate fast CPU CI, GPU validation and benchmark artifact collection | CPU Rust checks and path-filtered Python policy checks run in CI. The recorded live GPU lane is separate. [Verification matrix](../PROJECT.md#ci-and-verification-matrix) |
| FD-013.03 | FD-008. Project licensing resolved by [D-015](open-decisions.md#d-015--q-019-resolution) on 2026-12-07 | Source/binary/container distribution and dependency provenance | A clean-machine rehearsal on a second host, reproducibility CI evidence, final bundled PTX/cuda-oxide notices, and confirmation of the banner rights in `docs/assets`. Archives carry the [canonical attribution and Apache-2.0 exclusion](../THIRD_PARTY_NOTICES) for the embedded CC BY 4.0 Richardson Top8000 data, along with the upstream license, upstream README, and checksums. Record matching source and checksums and limit portability claims to tested configurations |
| FD-013.04 | FD-008 | Version/schema policy, release notes, examples and troubleshooting | Unknown versions and migrations are explicit; examples match actual CLI capabilities |
| FD-013.05 | .01–.04 | Release readiness review and reproducibility package | Scientific and runtime gates met for the declared subset; unsupported cases remain documented |

### FD-014 — Additional empirical scorer profiles

[Quality 24](quality-round-24.md) records frozen-pool feature export,
coefficient/term ablations, grouped validation, pool-width and CPU late-MC
experiments. These are ranking studies, not new affinity units or a default
scoring profile.

This records the earlier extensibility goal without making every SF a first
release requirement. Vina remains the initial reference profile.
The profile and adapter contracts are in
[scoring-extension-spec.md](scoring-extension-spec.md).

| ID | Depends on | Work | Completion evidence |
| --- | --- | --- | --- |
| FD-014.01 | FD-008 | Typed scorer/profile capability contract and native variant dispatch | Each profile owns types, radii, weights, cutoffs, corrections and gradient behavior |
| FD-014.02 | .01 | Vinardo profile if prioritized | Independently pinned parameter/typing/objective/reporting fixtures and CPU/device comparison |
| FD-014.03 | .01 | AD4 profile if prioritized | **CPU pair + grid + map reader implemented:** typed AD4.2 radial energies and Cartesian gradients (`ad4`), CPU FP64 trilinear grid (`ad4_grid`) with `ReceptorCellList` binning, and strict AutoGrid `.map` parser/evaluator (`ad4_map`). AD4 GPU grids and `dock`/`screen` integration remain open |
| FD-014.04 | .01 | Documented custom term/weight extension mechanism | **CPU pair scope + F0/F1 profiles implemented:** validated weighted combinations of Gaussian, repulsion, hydrophobic, H-bond, Lennard-Jones 12–6, electrostatic and desolvation terms plus `ElementRadialProfile` and `ElementFeatureProfile` (`custom`), with Cartesian derivatives. Device and molecular-search integration remain open |

The FerrumScore S0/S1/S2 runtime, including its CPU refinement path, is removed.
No further S0/S1/S2 work is planned.
[Historical artifact note](cli-and-artifacts.md#ferrum-refinement-artifacts)

## WS20 — External double-ensemble docking (Wave O18)

The experimental `dock --receptor-ensemble ... --ligand-ensemble ...` path
accepts externally prepared `fdensemble-v1` inputs and writes
`fd-dock-ensemble-v1` output. The initial E20-01–03 scope covers validation of
member identity and chemistry, bounded deterministic pair/start planning,
CPU/CUDA execution with independent receptor grids, common-reference candidate
pooling, symmetry-aware clustering, matched receptor snapshots, and partial
work accounting. It uses Vina host-MC `opt00` with external conformers and
rigid receptor members. E20-04 adds prepared-member bundling and optional
pinned RDKit/Meeko ETKDGv3/MMFF94 ligand conformers from the preparation
sidecar; the prepared path adds no dependency. E20-05 adds opt-in bounded
adaptive staging; equal allocation remains default and `--ensemble-starts`
conflicts with adaptive policy. The ledger records terminal pair outcomes and
does not double-charge stage-1 work.
[CLI contract](cli-and-artifacts.md#external-double-ensemble-dock-experimental-wave-o18),
[Release evidence](release-checklist.md),
[WS20 plan](workstreams/20-double-ensemble-docking.md)

[E20-06](workstreams/20-double-ensemble-docking.md#8-e20-06--selective-flexible-refinement-and-fixed-parameter-physics)
provides an experimental CPU FP64 library objective and optimizer chart for
joint ligand pose and torsion refinement with one receptor side-chain χ.
The objective rejects multi-χ inputs because it lacks mobile–mobile receptor
nonbonded terms. Ensemble CLI integration, E20-07 grid optimization and
E20-08 comparative scientific and performance evidence remain open. E20-04
automatic receptor conformer generation and project decision #40 remain deferred.

## 5. Deferred topics, retained without making them release gates

| Topic | Prerequisite and reason to revisit |
| --- | --- |
| CLS, molecular geometry scaling, parallel trial evaluation | Use the existing CPU metric reference for an independent scaling ablation. CLS and parallel trials have separate baselines and accounting. [Geometry reference](geometry-aware-optimizer.md) |
| FIRE, Adam, nonlinear CG, diagonal/BB methods, trust-region methods | A concrete weakness in the supported optimizer; no broad optimizer collection without evidence |
| Coarse/fine hybrid minimization and adaptive budgets | Default DOF-scaled budgets (`--mc-steps auto`, `--local-evals auto` = `dof-scaled-v1`) are implemented across `dock`/`screen`; coarse/fine hybrid minimization remains deferred pending separate global-search attraction-basin studies |
| Alternative global search: GA, differential evolution, tempering | Measured search-quality limitation after a working baseline; `csa` and Wave N `lga` (`fd-optim::lga`, `StrategyConfig::Lga`) have library implementations following the [bounded staged experiment protocol](focused-search-optimizer-experiments.md) |
| Flexible receptor residues, macrocycle closure, covalent docking, multiple ligands | New chemistry/geometry contract and fixtures; separate feature scope |
| Specialized metal/water/cofactor models | Explicit preparation and scientific validation, beyond recognizing a raw label |
| Checkpoint/resume | Task-level screen journals support resume; the retired checkpoint serializer did not implement mid-search restore |
| Python/in-memory SDK and native binary plugins | Stable supported operations and an actual integration need |
| Portable GPU backends, web UI, remote services or cluster orchestration | Separate prioritization after the CUDA CLI serves its intended workload |

## 6. Next-session instruction

Confirm the current source, then choose an eligible increment in the
assigned workstream. Opt-in `dock --resident-mc` and `screen --resident-mc` are
wired on Rust bundled PTX; the backend cutover is complete by owner decision,
while broader CR-08 parity/validation remains open. FD-007/010 can validate single-launch heterogeneous
batches across distinct ligands.
FD-003.04 can close upstream per-term and
gradient comparisons. FD-009 can extend the evaluation-budget and
time-to-target study before reconsidering `opt01`. FD-011 can measure
four-device scaling and dynamic-schedule throughput when assigned hardware
is available. Update the status for the work actually demonstrated.
[Project roadmap](../PROJECT.md#execution-roadmap), [Open decisions](open-decisions.md)

The draft schemas and proposed CUDA/search conventions may be refined during
implementation. A necessary routine design choice can be resolved within the
task and documented; this backlog does not create a blanket requirement to stop
and ask for permission at every unresolved field.
