# Implementation and qualification ledger

## 2026-12-27 local checkpoint (not release qualification)

P0rc1 = clean detached `e23e7969764068f4443ea2b5c8c501b22822f8be`, tree `c38e96247b21668e560e7997b44e67d4efd2c2a2`. Not C0/C1/C2. `P0rc1.build` records compiler, hashes and commands. The CPU binary SHA-256 is `e6720b4f12decf584a1f9536d2b82d100147b7e4eb99a6ad0bc0a6b38324c1e8`, P5 example `c3df321a53741e65928afabf95f635331dce6860cc2b7fd97884764390fa8057`. `defaults-P0rc1` compares four CPU fixture runs against B0: scores, PDBQT, SDF and effort equal, including omitted versus explicit default. `upstream-P0rc1.json` and B0/B1: 8 identical numerical rows, with an added empty `failed_checks` field vs calibration. No assertion about default GPU trajectories.

| Item | Change and observed evidence | Remaining qualification |
|---|---|---|
| P0-01 | `2c4b804f` production CPU grid evaluation and single pivot conversion. 10GS deliberately omitted shift: 30.004192 Å RMSD, 5,038,860.521 objective drift; corrected bit-exact. 3 fixture tests pass. | Already fixed in pre-wave main; not a new main failure. |
| P0-02 | `8d3cd213` added opt-in pool provenance; red missing input rank/schema, 13 integration tests pass, including changed winner. | No stale main rank reproduced. Check all optional storage layouts separately. |
| P0-03 | `1e748949` wrong Python intra field read zero on all four Vina fixtures. Rust used the correct field. See limits below. | Four complexes only. |
| P0-04 | `d2ab44e9` old keyword mismatch on both baselines. Cache now requires source, configuration, artifacts and receipts; rejected wrong 9-mode SC05 archive. | Failed and no-pose work must not masquerade as a verified cache hit. |
| P0-05 | `e23e7969` failed warmup previously yielded success; P9 now fails closed. Only report p95 for ≥100 independent calls. R0 run 5 paired dock repeats and cold-process screens, not G0/G1 qualification. | Mixed resident workload, warm timings, replicated tail and CI pending. |
| P0-06 / P1-06 | `2c4b804f` zero-fast hang, cap overrun, false incumbent-free audit improvement fixed. 19 controller tests. Fixed audit partition independent of sampling, unused reserve never spent by search. | Compare ON/OFF with identical reserve, not the older inline audit. |
| P1-02 | `13754837` four regressions: invalid buffer, missing saturation derivative, supplied scalar base without gradient, torsion panic. Guard invalid requests; buried polar ranking only. | Full derivative not implemented. |
| P1-03/04 | `generalization-v2.json` same-pool CPU rerank, R0 scorer. Dev A00/A03/core 284/280/290 of 820, held 133/136/137 of 390, PB139 359/374/398 of 695, historical Clean120 284/299/323 of 600. Dev/held direct; PB joint symmetry and valid. New all-pair strict subsets held 29/30/30 of 80 and PB 215/227/238 of 475. | 64 RDKit kekulization warnings. No blind holdout claim. Do not add the two held coordinate modes as independent cases. |
| P2-03 | `b08e3776` CPU preconditioner audit, 4 fixtures × 64 starts × 4 caps × 2 optimizers × 2 settings, repeated. All 4096 solves hit MaximumEvaluations. At cap 128 opt00 OFF/ON 14243/21887 actual calls; median objective 27.75/−0.24. | Same cap is not matched actual work. No default change or speed claim. |
| P3-05/06 | R0 RTX PRO 6000 CR06 3 passed. `R0-controls` all 160 completed, exit 3. Serial/batch disagreement on 1xjd 42 cap32768 and 1tlp 43 cap65536. 40 subsequent score repeats did not reproduce this. Independent replay returns 3 again. | First failure stands; original 4070 Ti SUPER and multi-device hardware not qualified. |
| P6 | `309283b1` aggregate 3 red → 7 pass. Native regular 256 + DOF 1 read, PyArrow 27.0.0 regular 256 and DOF 1/1/3 tables. `a7eb5a31` workflow contract 6 passed locally, PTX 42 entries/32 source hashes. | No claim of live GitHub checks or hosted hardware. |

### P5 comparison

B1 S04 65/72 empty, 65 NaNs. First dirty correction 3/72 empty. Clean P0rc1 `p5-P0rc1` 432 attempts in 106.4 s, 32,203–32,768 evaluations; S04 audit reserve 1,024 of cap 32,768. `1odw` seed 42 rejected all 31,726 proposals by clash filter; 1,024 audit evaluations, no archived pose. Top1/3/9, denominator 72 per arm: S00 17/25/29, S01 19/25/29, S02 17/23/25, S03 19/24/27, S04 10/14/14, S04b 17/25/25. S04 minus S00 −9.72 pp [−19.44,−1.39]. Multiple fixes changed together. No promotion.

From the root, set `w=$PWD/data/local/wave-20261226T142448Z`, `b=benchmarks/empirical_scoring`. Use fresh output paths. `python3 -B $b/run_p5_search_ablation.py --binary $w/target-P0rc1/release/examples/p5_search_bench --targets-dir $PWD/data/local/panel_v2/targets --max-evals 32768 --workers 8 --out-dir $w/new-p5`. `python3 -B $b/replay_wave.py $w/new-p5 $w/new-replay` verifies raw stdout and every identity without reading summary.json. The same replay command accepts the PR371 control directory. Run `sha256sum -c SHA256SUMS` inside each replay directory.

### Follow-up checks

- `13754837` and host staging, before the MC refactor: `pre-workspace.log` 1,328 passed, 103 ignored across workspace plus the two named examples. Pinned live Python tools 347 tests (6 skipped), system Python benchmarks 608 (51 skipped). The 51 include chemistry dependencies absent in system Python. P0rc1 release tests 24 passed; PyArrow 27.0.0 validated all four preview tables and two finalized poses. Isolated internal package `241d5b75…`, CI-style internal stage `742ee25a…`; `tools/smoke_linux_archive.py --engine bwrap` passed driver-free CPU and explicit CUDA failure. No second-host/public qualification.
- P1-01/05: red test observed `search_objective=-42` instead of the actual 0. `b3ec885a` separates archive score and acceptance from local energy, reuses `CandidatePose::from_local` and lazy Metropolis policy (production log versus experimental exponential preserved). Preliminary isolated example before the shared MC change: `p5-roles`, `--role-controls`, 24×3×3. Score-cost control, acceptance-only, retention-only Top1 17/16/18 of 72. Both intervals include 0. The six historical arms reproduced 432/432 non-timing fields. The controllers are not yet unified in budget dispatch, mutation and scheduling.
- P2-02: `a7eb5a31` vs `f70169c1` clean targets, `cpu_cache_pairs.py` pinned CPU 8, 4 receptors × 16 seeds each, 8 chains × 4 proposals × 32 local, pool 8 / retain 3. One warm-up per build then 10 alternating pairs. Reverified 22×64 terminal rows against `science.json`, including exact output digests and work. Receptor cache uses weak identity of revalidated live inputs, charged per task. Setup moved from ranking to preparation. Median paired empirical −33.78%, **combined −19.45% [−20.45,−19.03]**, whole process +0.84% [−0.10,+1.18]. Do not claim end-to-end gain or 20% combined. Use `cache-pairs1-recomputed.json`: the initial 10,000-draw report indexed the upper bound at 974, not 9,749. Original bad report retained. This is not a C0/C2 comparison.
- P3-01 static only: cached NVIDIA ptxas and cuobjdump, sm_89 and sm_120. B0/R0 37/42 entries. R0 sm_120 MC warp 128 registers, 1,528 B stack; local BFGS warp 216 registers, 560 B stack. Static spill stores/loads for MC entry 1,180/1,412 B. These are offline cubins, not the runtime JIT, dynamic traffic or active occupancy.
- P4-03: `recovery_wave.py $w/target-P0rc1/release/ferrumdock data/local/speed22 data/local/speed52-main-100k/readback $w/new-recovery`. First whole-file comparison failed: physical row order followed completion; sorted readback was identical. `recovery-cpu3`: signal 9 after progress 45/256, 45 verified commits reused, three retries. Cold, resumed and EFBIG-restored outputs: 256 tasks, 768 poses, 1,035,954 final evaluations each, exact manifest order and per-ID digests/effort. `prlimit --fsize=32768:32768` produced OS error 27 before publication. Journal bit flip, DB bit flip, duplicate ID and non-directory output all rejected. No claim for power loss, ENOSPC, DOF resume or device loss.

### Follow-up evidence: frozen MCrc1, R0 scale and P0rc1 controls

- MCrc1 `b3ec885ab5e7a9bb84acbfcf38b8b6a61511f911`, tree `f62a669f635594dc5790549d4f04afbf0b03f345`: detached Rust 1.100.1 fmt, clippy, workspace and four examples (`MCrc1-test.log`): 1,341 passed, 0 failed, 103 ignored. The 432 historical and 216 role runs matched their respective pre-freeze non-timing results. Four default CPU fixture outputs and effort remained exact against B0. This is not C1.
- `d970991e` P1-07 `retention1`: replay only. 820 frozen tasks, 443 with eligible hits. Selection cutoff 2.0→1.0 Å, hit criterion unchanged at 2 Å: Top1/3/9/20/50 284/356/394/408/415 → 284/355/405/423/435. At depth 50, +22/−2, paired target bootstrap CI [+1.22,+3.90] pp. At 1.5 Å, Top9 407 (+16/−3, CI [+0.37,+3.05] pp). Neither changes Top1 or searches missing poses. Multiple exploratory comparisons; no default change.
- `787424ec` P3-03/05: first queued live runs exited 255 without logs. Retries on RTX PRO 6000: `ad4-frame2.log` 5 passed including nonidentity decimal frame, `observation-live2.log` 1 snapshot test passed. Detached P0rc1 `P0rc1-live-cli2.log` 11 dock + 12 screen passed (single GPU). No staging speedup claim or 4070 Ti SUPER qualification.
- P3-06 P0rc1 `P0rc1-controls` 160/160 processes completed, **exit 3** confirmed independently in `evidence-P0rc1-controls`. 1xjd serial vs grouped discrepancies: seed 42 cap 65536 and seed 43 cap 65536 outputs differ; seed 43 cap 16384 identical outputs but accepted mutations 100 vs 101 and local iterations 4871 vs 4881. Five output triples differ across the two revisions. Do not combine these with R0's two within-run mismatches or claim matched execution. Atomic gradient accumulation is a hypothesis, not a confirmed cause.
- P4-01 R0 `scale-R0b`, one RTX PRO 6000, 3ptb, ordered resident OPT00 1024×15×128, nine requested, three stored. Distinct connectivity within each nested prefix. Warm-up 32 then independent cold processes, one observation per size. `scale-R0` initial verifier failed on a terminal event; not a successful replicate. 1k/10k/100k: 38.11/37.13/36.46 tasks/s; sampled process VRAM maxima 842/854/854 MiB. Peak open intents 32. 100k: 2742.75 s, first visible journal commit 2.114 s (not durable acknowledgement), 800.27 MiB RSS, task p50/p95 24.126/29.384 ms (not independent process p95). 30,107 ≤24 atoms, 47,464 ≤5 torsions. 300k poses, 204,230,590,901 evaluations. Zero failed tasks **does not mean every solve succeeded**: 101,322,927/102,400,000 chains completed, 103,882,939 failed and 1,553,427,340 truncated local solves. No 40/s or matched speedup claim.
- `8071b5c2` scale tools plus independent `verify_scale.py` rerun `arrow-scale2.json`: PyArrow 27 streamed 111,000 records, checked packed ligand hashes, receptor/box, GPU mapping/PTX, effort, three embedded artifact hashes and rank identity. The embedded source revision/dirty fields are null: binary `45c2f6da3d3727b6d8b56b236e71fb5445d5a3e43cb1c01b6af3e273aa5c825a` links to `R0.build`, not a self-contained source attestation. Use `python verify_scale.py ROOT NEW.json --ptx PTX --library data/local/speed22/pack/prepared-library.manifest` from the benchmark tool directory with paths resolved to the original inputs.

### Additional checks (after MCrc1)

- `e128f864`: missing final reported score and MS3 selection keys reproduced on 10gs. New opt-in metadata checked against rank, chain, proposal, candidate, final score and RMSD; 13 integration tests. MS3 scores.tsv, PDBQT and SDF unchanged across the key addition. `baa2144b`: a real 1 Å 10gs box returned exit 1 but lost elapsed time. Two attempts now retain distinct no-pose receipts and measured wall (0.839/0.681 s); neither publishes a reusable bank.
- P0rc2 is a **candidate**, detached `c7f1d436`, binary `cc1c47792b2b2b077e82202593a638b86f57dda7ddc98a3bedbfad49c9182e16`. Rust 1.100.1 fmt, clippy, workspace + four examples (1,342 passed, 104 ignored), release bins/examples, status/help. Vina 1.2.7 fixture gates passed; the six-arm 432 attempts matched MCrc1 outside timings and argv. The later fixed-chart tests, replay changes and P5b fixes are not in this candidate.
- `3fef25ec`: `fd-chart3.log` 172 tests passed. 23 Cartesian + nonzero chart probes; largest chart absolute error 5.680e-6 for vdW, passed the pre-existing relative criterion. No buried-polar derivative claim. `539aac3b`: recomputing direct RMSDs from pinned inputs and all R0/P0rc1 control PDBQTs reproduced both exit-3 reports byte for byte.
- P5b `S01r` 10gs seed 42, search cap 4096: baseline measured 593 optimizer calls but omitted 20 baseline and 20 verification calls; corrected total **4729**, not 4689. Historical wide arms keep search-only budgets. Opt-in `--cap-search-and-final` reserves `(32+2)×20` on refinement or `2×20` on wide reranking; the same example then used 3416 search + 619 final = 4035. This is a different search budget, not acceleration. Torsion-bank generation is outside the cap, inside wall time. The main six-arm comparison does not use the wide experiments.
- P5-01 `held-vina1`: Vina 1.2.7 Python API CPU 1, exhaustiveness 8, 9 modes, 7 workers, held 39 × seeds 42–46. Completed 174/195. Timeouts at 180 s: all five seeds of 1epo/1eby/1hxw/1ppm and one 1ppk. Direct Top1/9 110/151; symmetry 115/151 (all denominators 195). Three RDKit kekulization warnings. Historical panel, not blind; no matched-time, Top10 or PB-valid conclusion. Longer retries are diagnostic only.

- `6a55adfc` P0rc2: `python3 -B $b/default_wave.py "$w/target-B0/release/ferrumdock" "$w/target-P0rc2/release/ferrumdock" NEW` ran 24 CPU jobs (10gs, 1hsg, 1stp, 3ptb × Vina/Vinardo × B0, candidate omitted, candidate explicit default). All artifact hashes, pose records, effort, objective and box matched. Independent tampered SDF copy rejected. Not a CUDA or speed comparison.
- `63dad146` and `8349adb0`: use `run_p5b_sampling_ablation.py --split dev --cap-search-and-final --out-json NEW.json` (and separately `held_out`) with the corresponding example binary. `replay_wave.py NEW.json.run NEW-replay` expects the complete seven-arm five-seed strict protocol. Uncapped historical wide runs cannot be substituted.

- P5-01 `held-vina-tail900`: all five seeds for each timeout-affected target, Vina 1.2.7 exhaustiveness 8 CPU 1, 900 s timeout and 5 workers instead of 180 s and 7. 25/25 completed, median subprocess wall 328.32 s (135.01–629.45). All 21 previously timed-out cases completed: Top1/9 9/16 hits respectively, for both direct and symmetry. Four repeated 1ppk successes matched every recorded non-timing, non-protocol field, not a raw pose identity check. Direct Top1/9 by target out of five: 1eby 5/5, 1epo 4/4, 1hxw 0/4, 1ppk 0/0, 1ppm 0/3. Selected tail diagnostic only. Do not replace original timeouts, combine protocols, or infer a speed difference.

### P5b strict CPU replay — no policy promotion

Detached clean `63dad146e7f0d29a2b0a4d06cf0878b9b2f8f819`, release example SHA256 `5ed0eff7ce85d6a7eed0fa7262040043abe600090aceffcef409e6c86248e796`. Commands above with `--workers 7 --seeds 42,43,44,45,46 --max-evals 32768`. `P5brc1-{dev,held_out}.json.run` raw stdout independently replayed by `fd9ace87`, both replay checksums passed. No failed or empty attempts. The newer termination fields were not in this binary. Direct receptor-frame RMSD ≤2 Å; denominators per arm are 410 and 195.

| Arm | Dev Top1/3/9 | Held Top1/3/9 |
|---|---:|---:|
| S00 | 111/148/168 | 59/68/75 |
| S01w | 113/151/171 | 58/68/74 |
| S01r | 108/147/166 | 59/68/77 |
| S02w | 116/148/167 | 60/72/77 |
| S03w | 117/149/171 | 59/70/75 |
| S05 | 121/147/170 | 64/76/81 |
| S05r | 123/148/165 | 65/77/83 |

Dev 2,870 attempts, 94,003,407 evaluations (32,286–32,768), 831.03 s. Held 1,365 attempts, 44,702,304 evaluations (32,252–32,768), 352.29 s. Overlapping CPU workers; not a throughput gate. Torsion-bank generation is timed outside the search+final evaluation cap. To isolate that initialization, compare S05r against S01r, not S00: Top1 +3.66 pp [−0.49,+7.80] dev and +3.08 [−4.62,+10.26] held; Top9 −0.24 [−4.63,+3.90] and +3.08 [−4.62,+10.77]. Paired target bootstrap, all five seeds together, 10,000 resamples, seed 20261224. Exploratory, not multiplicity-adjusted or independent validation. `P5brc1-report/{paired.csv,by-target.csv,attempts.csv,intervals.svg}`.

### R0 four-receptor scale and separate CUPTI activity run

`multirec1` used the `8071b5c2` version of `scale_wave.py --multi` (script SHA256 `6ac9b47c757a405833b62d1c5344b7b1e142aac6f35720bfdbbe38d974235dc8`), **32-task windows** cycling 3ptb/10gs/1stp/1hsg. Warm-up 32 used 3ptb only. This is not evidence of concurrent receptors, interleaved input or multiple GPUs. The newer runner interleaves receptors. Cold processes, single run per size, no `--verify-overlap` (single-receptor only), so throughput changes versus `scale-R0b` cannot be attributed to receptor count alone.

| Tasks | Wall s | Tasks/s | Peak RSS MiB | Sampled process VRAM MiB | Task p50/p95 ms |
|---:|---:|---:|---:|---:|---:|
| 1,000 | 34.880 | 28.67 | 206.52 | 982 | 23.111/26.327 |
| 10,000 | 335.525 | 29.80 | 255.92 | 1,016 | 24.390/30.991 |
| 100,000 | 3,494.991 | 28.61 | 821.97 | 1,016 | 24.488/32.836 |

`arrow-multirec1.json`: checked all 111,000 records against inputs, box, build binary, PTX, effort and pose artifacts. All tasks completed. Four grid misses and zero evictions per measured process, peak open intents 32. 100k: first visible journal commit 3.785 s, 300k stored poses, 204,471,335,970 evaluations, 101,245,475/102,400,000 completed chains and 99,602,905 failed local solves. `gpu-report1/by-receptor.csv` groups task times, not standalone throughput. Source fields null; external R0 build receipt required.

`cupti3` used `profile_wave.py` with a separate local NVIDIA CUPTI collector (SHA256 `76c0592925267dc4133f81c94970ffda84d685965ef32772ad9b52da42182d10`). Prior queue failure and prelaunch Python `NameError` were not profiles. 3ptb, 256 tasks with overlap 16; 768 poses, 523,194,362 evaluations, native per-ID readback matched. `activity_report.py` replay matched the captured reduction; collector checks dropped records before successful flush. Monitored wall 7.482 s, process-reported 7.308 s, activity span 6.835 s. Kernel union 5.817 s, concurrent kernels for 5.472 s, peak eight. Copy union 12.16 ms including 7.47 ms overlapping kernels; not host synchronization time. MC warp 768 calls (grid 256 × block 128, 128 registers), summed 23.131 s versus 0.099 s for one grid build. Neither summed kernel time nor CUDA event totals are wall time. Prioritize MC profiling; no measured SM occupancy, spill rate or kernel speedup yet.

### P3-06 isolated ordered steric diagnostic, first sweep

`steric-order-probe` is a **modified** detached P0rc1 tree, not a new baseline. In `eval_chart_pose_bounded`, forced the existing unstaged ordered warp fold for `C::STERIC` only. Rebuilt with `tools/build-kernels/build_rust_ptx.sh`, Rust 1.99.1, then host Rust 1.100.1 release. The generated PTX difference lies within the `StericSlot` evaluator, with six CAS instruction sites removed. All 42 entry wrappers are unchanged; that does not imply unchanged called functions. Source bundle `f24f0cd727f22fecfef8a6d3bfb1f0831e055e18d676c9e07a1f869803edc521`, generated and loaded PTX `9c7f8c4e1bfd885a5c48d2162925a2ed45f5f1dd7a90350bb6c76a4322cc826a`, executable `12175bdb8fdbf3499733bca12830ec735b7b3da2e2a640bba3cd5b4a78b97210`.

`steric-order-controls1` and `probe1-replay`: 160/160 completed, exit 0; all 48 batched attempts actually grouped promotions, all 48 serial/batch pairs agreed on three output digests and scientific counters. **Not equivalent to stock**: against P0rc1 all 96 steric output triples and effort records changed. One independent MC result also differed (1xjd seed 42 cap 131072, 978 vs 979 local solves). Primary cap 32768, grouped vs independent Top1 5/16 vs 5/16 (+2/−2, paired target CI [−25,+25] pp), Top9 9/16 vs 7/16. Cold process medians serial/grouped/independent 0.967/0.592/0.566 s. Single exploratory run, not a speed gate, root-cause proof or fix for the original stock failures. No product source or PTX promotion.

### P5-01 held panel and P4 recovery follow-up

`held-fd1` P0rc1 vs `held-vina1` Vina 1.2.7, Panel v2 held 39 × seeds 42–46, direct and symmetry RMSD ≤2 Å. Verified runner and panel digests across lanes, all pinned input files and the 585 unique arm/target/seed rows. Recomputed from attempts, not discarded temporary poses. CUDA requested and externally locked; this runner did not retain per-job loaded PTX receipts. Three RDKit kekulization warnings per lane. No 900 s retry substitutions.

| Arm | Completed | Direct Top1/9 | Symmetry Top1/9 | Median process s |
|---|---:|---:|---:|---:|
| FD resident auto | 195 | 125/165 | 131/170 | 0.635 |
| FD resident 1024×15×128 | 195 | 122/168 | 129/170 | 0.539 |
| Vina CPU 1 exhaustiveness 8 | 174 | 110/151 | 115/151 | 27.300 |

All hits out of 195. At 180 s timeout, auto minus Vina direct Top1 +7.69 pp [−2.05,+17.95], Top9 +7.18 [−0.51,+16.41]. Paired target bootstrap 10,000 draws, seed 20261226. On the 174 jointly completed pairs alone, direct Top1 116 vs 110, Top9 155 vs 151; diagnostic only. Auto requested 7,680 proposals on 155 attempts and 15,360 on 40; 229,450,047 total evaluations vs 396,453,612 fixed. Not matched effort or time, blind, PB-valid, or a speedup gate. `held-recovery-report/{by-target,paired}.csv`.

P4-03 `recovery-cpu4` / `recovery-cuda1` P0rc1: SIGKILL on progress 34/177, verified journal commits 34/190 respectively (additional commits before exit), 6/18 in-flight retries. For each backend separately, clean, resumed and EFBIG-restored outputs matched per ID with identical logical order, 256 tasks, 768 poses, 1,035,954 CPU or 523,194,362 CUDA evaluations. Physical row order differed. Rechecked reader, log and DB hashes, journal commits, and corruption/duplicate/path rejection. Not power loss, ENOSPC, or device OOM.

P4-01 `multirec2` R0 interleaved four receptors in input order, 250 tasks each, 1,000/1,000 complete. `arrow-mix2.json` independently verified 3,000 poses, 2,044,349,731 evaluations. 35.392 s, 28.26/s, 982 MiB sampled process VRAM, RSS 237.72 MiB, four misses, no evictions. This confirms input interleaving, not simultaneous receptor kernels. Assignment differs from `multirec1`.

### R0 inline verification control

`single-no-overlap1` omitted exactly `--verify-overlap 16` from `scale-R0b`; reproduce with `scale_wave.py FD LOCAL READER NEW 1000 10000 --inline-verify`. `arrow-no-overlap1.json` and direct native reader comparisons: identical input manifest hashes and every per-ID field at both sizes. Two input verifications per task in both modes, 2,041,956,052 and 20,423,123,657 evaluations. Process throughput inline → overlap: 29.84 → 38.11/s (+27.72%) at 1k and 30.63 → 37.13/s (+21.22%) at 10k. At 10k, wall 326.472 → 269.321 s, residual pipeline overhead 87.478 → 27.501 s, search sum 229.689 → 233.929 s. Overlap changes pending peak 32 → 16 and packed launches 313 → 625. This is not isolated verification time, a kernel speedup, or the repeated warm performance gate. Each point is one monitored cold run.

Against the **inline** control, `multirec1` throughput differed by −3.92% at 1k and −2.70% at 10k. Receptor, box and work changed, so this does not measure receptor switching cost alone. Do not extrapolate to 100k. `inline-report/comparison.csv`.

### Four-receptor stride-one runs and overlap pilot

R0 `multirec2` (1k) and `multirec3` (10k/100k) are synchronous, with each successive ligand assigned one of 3ptb, 10gs, 1stp, 1hsg. Replayed all 111,000 rows with `verify_scale.py ... --source data/local/speed22/screen.json --fixtures fixtures/pdb_complexes` (`source-mix{2,3}.json`). This checks the original prefix and planned hashes, including the 32-task warm-up roster, independently of the embedded output checks. The multirec3 launcher hash `b01bedfd9a47` matches the script at 41ffda83, but the executable hash `45c2f6da3d37` binds to R0, not that revision. Embedded source revision is null.

10k/100k: 354.040/3562.167 s, 28.245/28.073 tasks/s, 20,447,882,825/204,467,451,175 evaluations. At 100k, 25k tasks per receptor, 300k poses, no failed tasks but 99,643,063 failed local solves and 101,243,596/102,400,000 completed chains. Sampled RSS 834.98 MiB, process VRAM 1016 MiB, task p50/p95 26.757/31.302 ms, first observed journal commit 3.095 s. Both sizes had four grid misses, no eviction, peak 32 open intents. Single monitored cold processes, not a soak or simultaneous receptor-kernel measurement. Different ligand assignments from stride 32.

The first Overlap1 invocation resolved the library relative to the detached checkout and failed before any docking (`Overlap1-inline.log`). Use **absolute** paths for LOCAL, READER, the PyArrow environment and library. The clean 41ffda83 `Overlap1b` retry matched all 1,000 signatures and 2,044,349,731 evaluations, 2,000 checks per arm. Synchronous vs overlapped: 34.528/30.635 s (28.962/32.642 tasks/s, +12.71%), sampled process VRAM 982/884 MiB. This is one pilot pair, not an adoption gate. Its fixture paths differ from R0 and the new policy also changes wave width.

### Overlap1 ABBA — ten paired 1k measurements

`overlap_pairs.py Overlap1-ABBA1 READER NEW_OUT` checks five ABBA blocks, original-source verification receipts and matching per-ID science across all 20 launches, not just within pairs. A = inline; B = `--verify-overlap 16 --verify-overlap-receptors 4`. Both used the clean 41ffda83 binary, RTX PRO 6000 Blackwell Max-Q, seed 42 and four alternating receptor/box pairs. Each monitored cold process follows a separate 32-task warm-up process. The pilot is excluded. The same 1,000 ligands were repeated; this is not 20,000 distinct ligands.

| Median | A | B | Median paired change (95% bootstrap interval) |
|---|---:|---:|---:|
| tasks/s | 27.53 | 31.94 | +15.14% [13.15, 17.30] |
| wall s | 36.328 | 31.312 | −13.15% [−14.74, −11.62] |
| first visible commit s | 1.820 | 1.277 | −28.96% [−31.40, −27.60] |
| sampled RSS MiB | 240.15 | 206.08 | −14.08% [−15.53, −13.41] |
| sampled process VRAM MiB | 982 | 884 | −9.98% [−9.98, −9.98] |

B was faster in all ten pairs. Intervals resample pairs 10,000 times with seed 20261226. All 20 launches had 2,044,349,731 evaluations, 3,000 stored poses, 1,012,358/1,024,000 completed chains, 998,750 failed local solves, zero failed tasks and peak 32 open intents. Device-wide median usage per launch was 50,463–50,567 MiB, much higher than measured process usage: the lock does not establish exclusive hardware. No independent launch p95, warm resident speedup or kernel-only conclusion. Keep this opt-in: the point estimate is below 20% and wave width also changes. See `Overlap1-report1/{summary.json,launches.csv}`.

### Overlap1 10k follow-up

`Overlap1-10k1` ran overlap first, then inline, once each with the same clean 41ffda83 build as the ABBA test. `compare_overlap.py ... 10000` and `overlap_pairs.validate_receipt` replayed the source-bound receipts and native signatures. All 10,000 tasks per arm matched, including 30,000 stored poses, 20,447,882,825 evaluations and 10,124,891/10,240,000 completed chains. Zero failed tasks, 9,961,689 failed local solves, 20,000 checks, peak 32 open intents and four grid misses without eviction per arm.

Inline → overlap: 355.833 → 304.992 s, 28.103 → 32.788 tasks/s (+16.67%), first visible commit 1.933 → 1.396 s, sampled RSS 295.8 → 260.0 MiB and process VRAM 1012 → 896 MiB. Residual pipeline overhead fell 86.900 → 31.369 s while summed search **rose** 228.535 → 234.299 s. Summed verification was only 9.283 → 4.292 s. Do not attribute the wall difference to verification alone or GPU kernel acceleration. This single pair is not a repeat gate. The 37.412 s summed overlap preparation stage motivates testing bounded weak reuse when receptor paths alternate.

### Overlap1 100k mixed follow-up and full regular SDF export

`Overlap1-100k1`: clean 41ffda83, stock PTX, same 100,000 ChEMBL35 tasks, seed 42, 25,000 each across four cyclic receptor/box pairs. Inline then overlap, one monitored cold process each with a separate 32-task warm-up. The native signature check and source-bound PyArrow receipts matched all 204,467,451,175 evaluations, 300,000 stored poses, 101,243,596/102,400,000 completed chains and 99,643,063 failed local solves per arm. No task failures. Each arm performed 200,000 input checks, peaked at 32 open intents and had four grid misses without eviction.

Inline → overlap: 3597.935 → 3088.191 s, 27.794 → 32.381 tasks/s (+16.51%, 509.745 s saved). First visible commit 3.188 → 2.678 s, sampled RSS 847.6 → 814.5 MiB and process VRAM 1012 → 896 MiB. Device-wide median usage exceeded 50,000 MiB; no exclusivity claim. Task p95 rose 31.283 → 33.040 ms, summed preparation 400.634 → 419.118 s and search 2291.383 → 2327.045 s. Residual overhead fell 878.756 → 327.600 s. This is not a kernel speedup, independent process p95 or a soak. Other CPU work may overlap. Neither 40/s nor a 20% uplift was reached.

`export SCREEN --top-ligands 100000 --modes-per-ligand 3 --sdf --out NEW.sdf` took 2.11/2.06 s with max RSS 43,928/42,388 KiB (GNU time; cache state uncontrolled). Both DB hashes remained unchanged across export. `verify_sdf_export.py PROOF DB SDF NEW.json` streamed each full regular export, checking task ID, score/ID order, task rank, mode, and reconstructed original record bytes against Parquet. The two 1,119,625,763-byte exports were byte-identical (`7ffa2e4913992cb4111ed2152bac5aff6a4f47e6df89ad1caa9988e682eae34c`). This checks stored payload fidelity, not chemical validity, cross-receptor score comparability or DOF reconstruction. See `Overlap1-export1` and `Overlap1-100k-report`.

### Overlap2 weak reuse candidate

The overlap owner now keeps one weak reuse slot per admitted receptor path (up to four), selected from the checked task list. Path equality only selects a slot: the current manifest and companion still require length and digest verification before reuse. The live task owns the prepared molecule, and charges are not discounted on hits. Neither the worker nor the grid cache owns these slots. Single-path overlap keeps one slot; inline processing is unchanged.

`weak-overlap1.log`: fmt and fd-cli all-target clippy clean, 286 binary and 39 screen CLI tests passed, 14 ignored. `weak-overlap-focused2.log`: all three interleaving tests passed again, including live same-length input mutations, weak expiration, per-path reuse and interrupted recovery. These checks do not establish a speedup. Compare the clean Overlap1 and Overlap2 executables with the same Overlap1 `scale_wave.py` and fixture paths, `--multi --multi-overlap`, then `compare_reuse.py ROOT BASE CANDIDATE READER OUT SIZE` after both source-bound PyArrow checks.

### Overlap2 weak reuse — fixed overlap policy, 10 pairs

`compare_reuse.py Overlap2-ABBA1 BASE CANDIDATE READER NEW_OUT 1000 --abba` rechecked 20 monitored cold launches (five ABBA blocks). A = 41ffda83, B = 58cd8dc2; both ran `--multi --multi-overlap` via the same Overlap1 launcher with identical flags, inputs, PTX and verification scripts. All 20 launches matched the same per-task signature set, including 2,044,349,731 evaluations and 3,000 stored poses per launch. Each completed 1,000 tasks with 998,750 failed local solves, 1,012,358/1,024,000 completed chains and peak 32 open intents. The same roster was repeated. The comparison measures host reuse while overlap is enabled, not the policy change from inline.

| Median | A | B | Median paired change, 95% interval |
|---|---:|---:|---:|
| tasks/s | 32.36 | 35.00 | +8.15% [7.76, 8.54] |
| process wall s | 30.907 | 28.571 | −7.54% [−7.87, −7.20] |
| summed preparation s | 3.724 | 1.564 | −58.11% [−58.65, −57.38] |
| sampled RSS MiB | 206.87 | 190.78 | −7.06% [−9.21, −6.46] |
| sampled process VRAM MiB | 884 | 884 | 0% [0, 0] |

All ten pairs favored B. Bootstrap: 10,000 replicates, each drawing 10 pairs with replacement, seed 20261226. Device-wide usage medians were 50,465–50,471 MiB; not an exclusive GPU or warm-resident result. Summed preparation is neither a wall-time breakdown nor empirical reranking time. Do not multiply this result by the prior overlap improvement: the combined switch requires its own matched test. `Overlap2-ABBA1-report/{launches.csv,summary.json}`; replay of the prior same-build Overlap1 comparison still produced identical reports.

### Overlap2 combined switch — direct 1k ABBA

`Overlap2-direct1`, same clean 58cd8dc2 binary for both arms. A = synchronous input verification, B = `--verify-overlap 16 --verify-overlap-receptors 4` with weak reuse. The 1,000-task four-receptor roster, warm-up and scientific settings match the fixed-policy test above. This measures the combined change directly. All 20 cold launches matched per-ID results, effort and input verification counts; 2,044,349,731 evaluations, 3,000 stored poses, 998,750 failed local solves and zero failed tasks per launch. Replaying with the refactored `overlap_pairs.py` produced byte-identical launch CSV and summary JSON.

| Median | A | B | Median paired change, 95% interval |
|---|---:|---:|---:|
| tasks/s | 28.085 | 35.013 | +24.74% [24.44, 25.02] |
| wall s | 35.606 | 28.561 | −19.83% [−20.01, −19.64] |
| first visible commit s | 1.797 | 1.234 | −31.19% [−31.49, −30.81] |
| sampled RSS MiB | 240.10 | 191.58 | −20.31% [−21.15, −19.47] |
| sampled process VRAM MiB | 982 | 884 | −9.98% [−9.98, −9.98] |

Ten of ten wins, five ABBA blocks, 10,000 paired bootstrap replicates (seed 20261226). Median summed preparation 3.993 → 1.577 s and pipeline overhead 7.924 → 2.930 s; summed search 23.028 → 23.373 s. Median within-run task p95 31.214 → 31.115 ms. This exceeds 20% on the monitored cold throughput comparison only. It is not a warm resident or kernel gate, nor 40 tasks/s. Device-wide median usage per launch 50,467–50,567 MiB; no exclusivity claim. See `Overlap2-direct1-report`.

### Overlap2 mixed CPU recovery

`recovery_wave.py FD LOCAL/speed22 READER NEW --multi-overlap` (`Overlap2-recover-cpu1`, clean 58cd8dc2 executable) exercised CPU verification overlap 4 with 8 inflight tasks and four cyclic receptor/box pairs. SIGKILL after observed progress 5/256 left five committed tasks reused and six open intents retried. Three same-length changes to private copies of 10gs receptor manifest, 1stp PDBQT and 1hsg box each failed resume with request digest mismatch, without rewriting the interrupted journal. Restoring input bytes allowed restart. Corrupt journal, corrupt published DB, duplicate ID and blocked output path were also rejected. A separate 32 KiB per-file limit caused EFBIG; restart without the limit reused one task. This is not ENOSPC or a power-loss test.

Clean, SIGKILL-resumed and EFBIG-restored runs had 512, 502 and 510 verification calls respectively (twice the freshly processed task count). All three had 256 completed tasks, 768 poses and 1,078,042 evaluations with identical per-ID signatures and logical order. Physical Parquet order differed. The runner now shares cyclic fixture assignment with `scale_wave.py`; its mutation probes never edit the checked-in fixtures. The combined wave and replay unit suites passed 20 tests.

### Overlap2 direct scale and recovery

`Overlap2-direct-scale1`: clean 58cd8dc2, four cyclic receptor/box pairs, same binary and ordered CUDA policy for inline and overlap with weak reuse. The launch order was B/A at 10k and A/B at 100k, one monitored cold launch per arm and size with separate 32-task warm-ups. Signatures and effort matched within each pair. Neither comparison is a warm-resident measurement or a repeated timing gate.

| Tasks | Wall A → B (s) | Tasks/s A → B | Change | Evaluations per arm |
|---|---|---|---|---|
| 10,000 | 347.573 → 277.931 | 28.77 → 35.98 | +25.06% | 20,447,882,825 |
| 100,000 | 3501.387 → 2773.818 | 28.56 → 36.05 | +26.23% | 204,467,451,175 |

100k saved 727.57 s. First visible commit 3.180 → 2.636 s, task p95 31.487 → 31.327 ms, sampled RSS 844.87 → 816.03 MiB, process VRAM 1016 → 896 MiB. Device-wide median power 228.61 → 280.19 W and median temperature 77 → 81 °C; device-wide usage exceeded 50,000 MiB. Not exclusive GPU or energy evidence. Summed preparation 408.597 → 160.844 s and residual overhead 797.018 → 262.098 s fell while summed search rose 2281.890 → 2336.928 s. No kernel speedup claim. Each arm had 101,243,596/102,400,000 completed chains, 99,643,063 failed local solves, no task failures and 300,000 stored poses. `Overlap2-export1`: full regular SDF exports passed independent Parquet payload verification and matched each other and Overlap1 byte for byte (SHA-256 `7ffa2e4913992cb4111ed2152bac5aff6a4f47e6df89ad1caa9988e682eae34c`). 40/s remains unmet.

`Overlap2-recover-cuda1`: the 256-task CUDA counterpart to the mixed CPU fault test. Progress showed 161 completed when SIGKILL was requested; 174 commits were recovered and 18 open tasks retried. Resume, clean and EFBIG restart had 164/512/512 checks and identical 523,877,619 evaluations each. All seven rejection probes passed. CPU and CUDA each had byte-identical regular exports across clean, SIGKILL restart and EFBIG restart within backend, independently checked against all 768 stored records per export. Physical Parquet order differed. This is not proof of power-loss or ENOSPC safety.

### Midpoint restart and continuous-run protocol

Clean 58cd8dc2, `recover_scale.py BINARY PACK READER CLEAN PROOF NEW`, terminated at the first progress report at or beyond halfway. 1k: progress 545, committed 558, retried 18, resume 12.849 s. 100k: progress 50,097, committed 50,110, retried 18, resume 1,383.411 s. Both returned −9 at interruption. The 18 retries are a subset of the remaining tasks, not extra results. Restart performed 884 and 99,780 input checks. Each final DB had exactly the clean per-ID signatures, logical order and effort (2,044,349,731 and 204,467,451,175 evaluations). This does not count discarded work in the killed process. `verify_scale.py ... --restart NEW` and the regular SDF verifier rechecked 101,000 rows; the 300,000-pose export was byte-identical to the clean 100k export. See `Overlap2-restart1-{1k,100k}` and `Overlap2-restart-export1`.

For the continuous GPU lane, `scale_wave.py FD LOCAL READER NEW 100000 --multi --multi-overlap --soak-hours 1` fixes 24 MC steps per chain (6 hours: 160) before launching one 100k process after a separate 32-task warm-up. These deeper workloads are not speed comparisons. The time gate excludes warm-up, queue and postprocessing. Keep the logged progress and process RSS/VRAM trace, verify the embedded budget and all rows, and distinguish final drain from per-wave lease or ready-wait evidence. A duration pass alone cannot qualify `ops_qualification.py` sustained mode.

### Overlap2 one-hour continuous process — duration passed, growth unresolved

`Overlap2-soak-1h1`, 58cd8dc2 executable, 39d3e84c runner, RTX PRO 6000 Blackwell Max-Q. `--multi --multi-overlap --soak-hours 1` at 1024 chains × 24 proposals × local cap 128 ran for 4064.968 s excluding the separate 32-task warm-up and post-checks. Source-bound PyArrow verification covered 100,000 rows, 300,000 stored poses, 318,736,783,048 evaluations and 200,000 input checks. Zero task failures/cancellations, 101,243,596/102,400,000 chains completed, 131,214,043 failed local solves. Four grid misses, no eviction, peak 32 open intents. Terminal pipeline drained and credits released.

`soak_report.py ROOT PROOF NEW` checked 773 progress reports and 3,991 process memory samples (max interval 1.026 s; two initial VRAM readings absent). Across equal time deciles median process VRAM stayed at 852–854 MiB, sampled peak 894 MiB. Host RSS medians rose from 353.62 to 688.29 MiB. Final sampled `/proc` peak 820.51 MiB and GNU time maximum 818.32 MiB are separate measurements. Do not infer a leak or bounded steady-state RSS from this single increasing trace. Median device-wide use 50,469 MiB, 81 °C, 281 W. Deeper workload, not a comparison against 15 steps. No per-wave lease counts or ready-queue wait bounds: full sustained qualification remains open.

### DB journal retention experiment

`State::apply` retains a `Terminal` for each committed task. Previously the DB case retained all per-field JSON allocations through finalization. The 100k Overlap2 overlap journal contains 100,000 `db_commit` events with 29 record fields each and 91,649,623 raw event bytes in total. The candidate keeps the exact already-validated event bytes plus completion status, and parses the record again on demand for recovery. File-mode terminals remain parsed. No change to serialized journal frames, checkpoint hashes, validation order, sync boundaries, attempts or build identity checks. Memory is still O(tasks), not constant. Extra parsing on unfinalized restart is a potential cost.

`journal_memory.py BASE CANDIDATE OUT SCREEN_DIR...` is a read-only load-and-verify probe using the existing `screen --merge-shards` command. DB inputs are deliberately unsupported for merge: the probe requires the specific post-verification rejection and no output directory. It does not measure a successful merge, live search or restart. One warm-up pair precedes ten alternating pairs per size. The isolated probe cannot establish the cause of all RSS growth in the continuous GPU run.

The 58cd8dc2 control also verified copied finalized DB directories with the original `--resume` commands (`journal-finalized1`). All three returned `Verified finalized screen journal` and preserved every public file digest. GNU time peak RSS at 1k/10k/100k: 44,540/76,060/497,864 KiB. The corresponding preliminary read-only load-and-reject measurements were 9,208/40,284/350,656 KiB (`journal-mem1`). Finalized resume also plans all inputs and verifies the published DB; it does not exercise reconstruction of unfinished checkpoints. No heaptrack executable was available.

### Journal1 repeated RSS results

`Journal1-abba1`: clean 58cd8dc2 vs e55e98b9 (`89e84c5f1911…`), same finalized Overlap2 journals, one warm-up pair then 10 alternating pairs per size. The explicit unsupported-merge rejection was observed on all 66 invocations and no destination was published. The script verified source journal hashes and both executable hashes before and after. Recomputing the 30 measured pairs from the GNU time files matched the saved statistics. All 30 saw lower peak RSS. Intervals bootstrap ten pairs with replacement 10,000 times (seed 20261226).

| Tasks | Median peak RSS before → after (MiB) | Median paired change [95% interval] |
|---:|---:|---:|
| 1,000 | 9.17 → 7.62 | −16.34% [−17.67, −12.42] |
| 10,000 | 39.60 → 20.28 | −48.62% [−49.17, −48.43] |
| 100,000 | 342.91 → 146.86 | −57.16% [−57.21, −57.10] |

These are read-only journal-load and batch-verification process peaks, **not** live screen RSS savings. The timeout-based timer is unsuitable for fine timing claims. `Journal1-cpu1`: a fresh 256-task CPU run recovered six committed tasks after SIGKILL and retried five open intents. Clean, resumed and EFBIG-restored each had 768 poses and 1,078,042 evaluations. The three regular SDF exports passed independent record and rank verification against their own DBs and byte comparison to the prior CPU control (SHA-256 `cdce39cba81e03e4cbd50e7bcbc0c04f08a61eca479b509fd1775135f0e67fd4`). All seven negative probes passed. The earlier focused fd-cli tests on matching sources passed 335 with 14 ignored. For live RSS use `soak_report.py ROOT PROOF OUT --compare BASE BASE_PROOF READER`, requiring plans that differ only in binary, plus identical PTX, effort and per-ID readbacks.

### Journal1 clean CPU regression

Detached `e55e98b9294d838e326f88ce841d6c2891c62440`, tree `05a26e9fa32ab73b6cf4c6292e59f23e234f5b83`, Rust 1.100.1, separate `target-Journal1`. Formatting, locked/offline workspace all-target clippy with warnings denied, workspace tests, four explicit examples (`fd009_optimizer_bench`, `search_policy_bench`, `p5_search_bench`, `staged_search`), CLI status and help passed. `Journal1-cpu.log` SHA-256 `c29841877cba4ab5ed54a5b8a792a67582e4eda68076499eccc07f6591ca535a`: 92 summaries, 1,347 passed, 0 failed, 104 ignored. The multiset of all 1,451 reported test names and pass/ignore outcomes matched the Overlap2 log, not just the totals. The ignored tests remain unqualified by this CPU run.

Release binary `89e84c5f1911…`: `defaults-Journal1` passed all 24 B0/default/explicit CPU attempts (`attempts.jsonl` SHA-256 `c7399acaad6eaa52a040d0097e81f0460936b6897fb0c2062a8ed28dd36c0123`). `upstream-Journal1.json` passed the eight Vina 1.2.7 Vina/Vinardo fixture checks; every numerical row matched Overlap2 exactly. The checks cover the specified fixtures and operations, not general upstream trajectory equivalence.

### Sustained qualification: ready wait instrumentation

P4-04: profile-only `ready_wait_attempts` and `max_ready_wait_ms` now use first grid eligibility through scheduler dispatch, distinct from the synthetic scheduling ticks. `ready-wait-red.log` reproduced absent telemetry. `ready-wait-green1.log`: 23 streaming, 39 screen CLI and 10 result DB tests passed (13 ignored), strict fd-cli/fd-optim all-target clippy passed. The prelaunch OOM test counts four initial attempts and four retries; an additional failed-preparation-only test confirms null and reason rather than a fabricated zero. This is not a per-wave lease audit or a retrospective pass for earlier soaks.

`Ready1-cpu1` (`a47af587`, 256 tasks): clean / SIGKILL resume / EFBIG recovery dispatched 256 / 249 / 255 fresh attempts with 0 / 7 / 1 reused and maximum waits 242.548 / 258.719 / 285.580 ms. All produced 768 poses, 1,078,042 evaluations and byte-identical exports to Journal1. Physical completion order differed. Seven negative probes passed.

The subsequent `recovery_wave.py --multi-overlap --require-drain` check requires nonempty scheduler exit sampling, all six residual counters explicitly zero, and exactly one measured dispatch per fresh task in these no-OOM controls. An actual prelaunch retry violates this specific control, not the runtime retry policy. `drain-usage1.log`: 73 Rust tests passed, 13 ignored; strict clippy passed. Wave and replay suites: 28 passed. Exit snapshots are not a substitute for independent per-wave traces, device teardown, or the sustained growth gate.

### Journal1 packaging and Python checks

On the same Linux x86_64 host, two clean `e55e98b9` package builds with separate empty Cargo targets (`target-Journal1-package-{a,b}`) produced byte-identical 6,419,896-byte archives (SHA-256 `3e11da42881bec6d50b464458e8eabca076c1ae31f18bbc82963457c5105354e`). Both `stage_linux.py` builds embed the revision and use the portable release flags; the packaged binary `8f687c3efd80fb6a66fa39626a67d3ca125786850d75c305595b51db42d958d3` is not the benchmark binary. Independently verified all 139 checksums per archive including Top8000 attribution files. Both passed `smoke_linux_archive.py --engine bwrap` (driver-free CPU and explicit CUDA rejection). Release unit tests 24/24; `tools/check_result_dataset.py` on packaged build A with PyArrow 27.0.0 verified four tables and two finalized poses. The CPU workflow now requires a second build and `cmp` before smoke; local workflow tests 7/7 and shell syntax passed, not hosted CI evidence. Second host, device lockfile licenses, NVIDIA/cuda-rust notices and asset rights remain open. Internal only.

Detached Python snapshot `484ccb8a`: `Journal1-report-{tools,benchmarks}.log` 347 and 636 tests respectively, 15 and 2 skipped. `Journal1-report-skips1.log` separately passed those exact 17 test IDs (system PyYAML 2, repair environment 6, chemistry environment with local PB2 snapshot 9). No single environment ran all 983. The new CI rebuild test postdates this snapshot.

### Overlap2 CPU baseline and replay hardening

Detached `58cd8dc28867ee451f0fbfffd1d045d12f883c78`, tree `9a7bec0349ef399a8a54e8f9baaf2b74f49d716b`, separate `target-Overlap2-cpu`, Rust 1.100.1, locked/offline: fmt, workspace all-target clippy with warnings denied, workspace tests, examples fd009_optimizer_bench, search_policy_bench, p5_search_bench and staged_search, CLI status/help passed. `Overlap2-cpu.log` SHA-256 `f5827ec7fe535137a15cc6d7cc96b829b3f66705014a1a9f1075bc6f5720e369` contains 92 test summaries: 1,347 passed, zero failed, 104 ignored. This does not qualify the ignored GPU tests.

Separately, `termination-types-red.log` exposed acceptance of partial telemetry and non-integer counters by the Python replay, including false/zero equivalence. The revised replay accepts prior records with no termination fields but requires the complete integer set when any are present. Replay and wave control tests passed (17); the 432 P0rc2 historical, 216 MCrc1 role and 4,235 P5brc1 strict rows replayed successfully with checksums (`typed-*`). These are legacy records, not new docking measurements.

### Overlap2 release CPU compatibility and termination replay

Clean 58cd8dc2 release CLI `bc36504a423c…`, P5 example `7614edaa7e47…` (`Overlap2-cpu-release.build`). `defaults-Overlap2` passed all 24 baseline/default/explicit attempts on the four CPU fixtures. `upstream-Overlap2.json` passed all eight Vina 1.2.7 Vina/Vinardo fixture checks; the numerical rows were identical to P0rc2. This is not docking trajectory parity.

`Overlap2-historical` and `Overlap2-roles` used six workers, 24 dev targets, seeds 42–44 and cap 32,768. Both passed raw replay, and replay with 92f14782 produced byte-identical reports. Comparing every prior attempt field except command and timing to P0rc2 historical and MCrc1 role controls found zero differences across 432 + 216 attempts. Five termination fields are new. Historical: 14,153,260 evaluations, 364 budget-exhausted and 68 insufficient-proposal-credit; roles: 7,077,785 evaluations, 113 and 103 respectively. One historical S04 empty archive (1odw, seed 42, 31,726 clash rejections, 1,024 audit evaluations) remains a miss. No other empty archives. No policy promotion or timing comparison; these runs may overlap other work. See `Overlap2-results1/{arms.csv,attempts.csv,evidence.json}`.

### Strict P5b telemetry replication

`compare_p5_telemetry.py OLD_RUN NEW_RUN OLD_BINARY NEW_BINARY NEW_OUT` independently replays both sides, checks executable digests, case keys, plans except binary/workers, all arguments after the executable, and all existing non-time attempt fields. Only the five new termination fields may be added. `matched2-Overlap2-{dev,held_out,historical,roles}`: 4,883/4,883 matched. The first export used the S00 header for every arm and failed on refinement-only fields; the successful export uses the column union and leaves inapplicable cells empty.

Strict P5b used the same cap (32,768 including final work), arms, targets and seeds as P5brc1. Clean 58cd8dc2 ran with four workers instead of seven; no timing comparison. All 2,870 dev and 1,365 held-out attempts returned poses, with 94,003,407 and 44,702,304 evaluations. 3,662 exhausted the search allocation; 573 left one search evaluation, insufficient for the next proposal. There were 2,825,932 truncated search solves and three ineligible solves: 1xuc seed 45, one each in S00, S01r and S01w. All three tasks still returned nine modes. No evidence that the underlying numerical causes were identical. These are repeat measurements on the same panel, not additional independent targets. S05r vs S01r Top1 was 123 vs 108 of 410 dev and 65 vs 59 of 195 held-out; the prior confidence intervals still include zero. No policy promotion.

### Final rank output checks

`cargo test --locked --offline -p fd-cli --test empirical_pose_ranking --test screen_result_db` passed 13 + 10 tests (`ranking-matrix2.log`). The CPU matrix covers 10gs/1stp × two search efforts × eight settings. Every SDF record and PDBQT rank/energy remark is checked against the TSV, including original candidate/chain/proposal, reference intra and final rank. Direct RMSD is checked from rounded heavy coordinates; symmetry is bounded by the identity permutation, not independently recomputed. Enabling polish does not guarantee an accepted polish step. The separate empirical-core-v1 regular/DOF export check now requires identical six-decimal score, inter, intra and RMSD plus rank for each exported mode of g1/s1. DOF-v1 does not store candidate IDs. This is not full coverage of all profile/storage combinations.

### PR371 repeat audit — still blocked

`repeat_controls.py OUT P0rc1-controls order-stock2 order-stock3 steric-order-controls1 order-probe2 order-probe3` replays the raw 960 attempts, including the initial stock comparison failure. The additional four sweeps ran probe, stock, stock, probe under the same GPU lock. All six runs grouped 48/48 batch cases. Serial vs batch agreement was 45/48, 48/48, 48/48 for stock and 48/48 three times for the isolated ordered probe. The aggregate exit is **3**, not success (`controls-repeat1/{repeats.json,paired.csv}`).

Against either stock repeat, initial stock differed on four 1xjd cases: batch 65,536 seeds 42/43 changed outputs, batch 16,384 seed 43 changed counters only, and independent MC 131,072 seed 42 changed outputs and effort. The two later stock runs agreed on all 160 cases. All three probe runs agreed internally. Comparing second runs across builds, all 96 steric cases changed outputs and effort; all 64 independent cases matched. These observations do not isolate atomics as the cause, prove determinism, or qualify the diagnostic module for production.

### Bounded multi-receptor verification candidate

The hidden research option `screen --verify-overlap-receptors N` accepts 2–4 **path spellings** only alongside `--verify-overlap`. Omitting it preserves the one-path guard. All other limits remain: packed library, resume, one device, no shards or prep prefetch, and at most 32 open tasks including permits. Each task has its own planned receptor, companion and box identity. A single verification worker streams the first hash check; the owner prepares with checked pins and repeats the hash check. No new persistent receptor payload cache, no change to GPU kernels or search effort. The bound enters both the journal request key and the batch configuration only when specified. Fresh output is required to switch policy.

Reproduce on the same build and roster with `scale_wave.py FD LOCAL READER NEW_A 1000 --multi` versus `NEW_B 1000 --multi --multi-overlap`. Check the per-ID reader and embedded artifacts, not physical row order, before comparing time. The first negative tests captured the unknown option; the first recovery comparison also exposed a restart-dependent cache miss. Compare every non-timing summary column except grid-cache warmth, plus file payloads. CPU fixtures use distinct paths, synthetic IDs and centers, not four real chemistries. No GPU speedup claim from those tests. `multi-overlap3.log`: 285 binary and 39 screen CLI tests passed (14 ignored), with fmt and fd-cli all-target clippy clean. `compare_overlap.py INLINE OVERLAP READER OUT N` checks the journal PTX, roster, build, policies, credit bounds and per-ID native reader signatures. Replaying the prior single-receptor R0 controls reproduced +27.72% and +21.22% throughput at 1k/10k; these are not new runs.

## Initial snapshots and gates

Run root `data/local/wave-20261226T142448Z` (private). Start `b9a9cf85f6a853dc7ec4a3c1881d1ed15c823b51`, nine commits ahead of remote main. Preserve untracked evidence, running Q38/CR07 experiments, and local `51457143` separately. PR #317/#319/#374 open against main; review and check JSON recorded separately. No upstream changes. Each issue requires independent implementation and verification status. C0 is reserved for a fully corrected P0, not a synonym for HEAD. C1 follows commonization, C2 follows qualified optimization. Use separate detached worktrees and target directories. Do not silently repoint fixed labels.

- B0 `ea330151d5bfbb616db8247f697f1b2f4bdf2d34`, B1 `05a5e377ef735f2640cd11aec507f8a6f508741a` have identical Cargo.lock `9c0cfd5b1b28e2c8b8483072e7b0b732914bf971ecd4e6c7acc51f4d6319b0fd` and bundled PTX `80f4ecbaa919c07f8d6ff017956c0f1aa7a6e860f4b43055ae438eb3e5c9b3f4`.
- Start revision Cargo.lock `361de599387632a22858a9a52c397907b1644f3c6dca231f707742af9d112f88`, bundled PTX `4d26f6155d362eef8596b2852e1d666e58888b4dc565ae2eec45d196618d3af9`. Both changes enter main history at local integration `45eb7e3a` (SHA-2 dependency chain and updated resident kernels including Speed52). A bundled file digest alone does not prove runtime loading.
- Phase 0: `CARGO_TARGET_DIR=... CARGO_BUILD_JOBS=5 cargo build --locked --offline --release -p fd-cli --bins --examples` and `cargo test --locked --offline --release -p fd-chem --test real_pdb_scoring -- --include-ignored --test-threads=1 --nocapture`. Measure B0 before setting analytic direct/grid tolerances. Stored Vina 1.2.7 ligand intra (10GS, 1HSG, 1STP, 3PTB) −1.564, −1.674, −0.186, −0.043 at three decimals. Use score() with current intra for score-only; unbound=0 is a diagnostic, not the same reporting mode. Distinguish optimize() from score().
- P0-03 B0 calibration before candidate checks: `upstream-B0.json` Vina absolute maxima direct inter/intra/total/torsion 0.010465/0.000820/0.005503/0.003963; matched grid inter/total 0.227806/0.123589; optimize vs direct minimize 0.339669. Freeze Vina gates 0.011/0.001/0.006/0.0045, grid 0.23/0.13, local 0.35 kcal/mol. Vinardo separately 0.005/0.002/0.004/0.0015, grid 0.25/0.15, local 0.24. Grid engine uses upstream no_refine=True, *not* deposited direct score_only. Local guard is for fixture drift, not trajectory equivalence or convergence. Require unchanged FD numbers vs B0 independently.
- Wave 1: red tests before P0-01 pivot, -02 ordering, -03 Vina, -04 cache, -05 P9, -06 budgets. No test tolerance relaxation. Wave 2: reuse evaluators and MC, gradient domains, benchmark provenance. Wave 3: fixed cohorts before ablation, P5 432, CUDA 160 and profiling. Wave 4: only validated opt-in CUDA changes. Wave 5: distinct ligand and recovery runs, devices, soak, external validation. Wave 6: clean checkout and recompute evidence. Keep failed measurements, distinguish unmeasured fields from zero, and report no aggregate success for incomplete rosters.
