# Conditional GPU rotation-chart reset (research only)

Follow-up to [the unconditional 64+64 restart](ARMIJO.md). In warp OPT-01, bit 29 requests at most one reset per local solve. At an accepted iterate with rotation norm within 0.001 rad of the configured limit (default 3.1), check termination first. Require at least two evaluations left. Compose the rotation on the left of the base quaternion, normalize, zero the rotation displacement only, and refresh energy and gradient in trial buffers. A failed refresh is charged and returns numerical failure with the old pose. Clear the ring only on success; neither iteration count nor evaluation count resets. A normalized solve does not normalize again. Other chains are independent. This is not the fixed 64+64 experiment.

## Build and regression controls

RTX PRO 6000 Blackwell Max-Q CC 12.0, driver 580.178.04, FP32, generic sm_75 PTX 7.0. Source `ad422453c9051f504a163816b3ec3acd869c8f1599685ff4c96477a3a9214a66`, PTX `4afe16e53f147be9f50315dfb19443e0c5d51e0dd17ccad4b965880739409beb`, manifest `6c22a04713e3a441da2fcc1dfc7bd2e694669baa0e8e84511937abdf5436a4c8`, byte-identical rebuild. Earlier modules `c90d04c7…` and `450e3bbb…` produced CUDA 700 on ordinary OPT-00. Reducing the local frame and a separate 8 KiB stack-limit experiment did not resolve it. Inlining `run_opt_for_mc` removed the observed failure; the exact JIT/runtime cause is unknown. No stack override shipped.

On the revised module, the legacy 64-chain 3PTB performance check narrowly missed twice (103.064 vs 102.761 ms and 102.692 vs 102.255 ms, resident vs host-loop). In a subsequent forced dispatch comparison, legacy resident 3PTB OPT-00/01 102.112/99.091 ms vs two-warps 69.516/72.979 ms; 1STP 280.896/236.059 vs 155.594/140.372 ms. These are short resident microbenchmarks, not docking wall. Extend two-warp auto selection to 1–31 atoms on CC major 12 when legacy blocks underfill the SMs, retaining explicit overrides and the 1024-chain rule. Research trial arms always use Warp4.

Release `326f40c712b6f6e77a815b4f58c378997fe739870faf1de075fcffa929f0a677`. Final validation: 1,120 workspace tests passed, 98 ignored; separate FD-009 and search-policy examples 10 and 17 passed. On GPU, 26 ignored CUDA library tests, seven CR07 and ten `live_gpu_screen_` tests passed. No multi-device claim.

Driver attributes (registers/thread, local bytes/thread): shared warp MC 255/1328, legacy MC 255/1344, standalone warp L-BFGS 188/560. Static shared memory was zero. With 128 threads per block the driver reported at most two blocks/SM for each sample, or 8/48 warps on this device. Shared warp MC requested 3,360/10,240/0 dynamic shared bytes for 21/64/65 atoms. This is a resource ceiling, not measured utilization, a spill count or evidence of the limiting factor in end-to-end timing.

## Local controls

FD-009 `--skip-dock --box-clamped --grid-repeats 1 --lbfgs-history 1,3,5,7 --budget-diagnostics` with `--opt01-warp` and `--opt01-normalized-first-trial`. Same six fixture/profile combinations and 64 starts as the earlier probe. `boundary_only` is an extra untimed solve per start and history, not part of the timed baseline. At most 128 evaluations per solve. No endpoint reached gradient tolerance. Each row represents 1,536 solves with repeated inputs across histories.

| First trial | Lower / equal / higher objective after reset policy | Line-search failures | Median gradient norm | Actual evaluations |
|---|---:|---:|---:|---:|
| Plain | 287 / 1227 / 22 | 204 → 35 | 5.539 → 4.635 | 183,169 → 195,473 |
| Normalized | 72 / 1460 / 4 | 97 → 54 | 5.204 → 4.920 | 192,241 → 195,300 |

Equal objectives are not proof of identical trajectories or of a reset not being taken. Among 263 plain controls ending near the chart boundary, 258 improved; this is a post-hoc subgroup, not an observed reset count. The device reports total evaluations including a possible refresh, without a separate trigger counter. Fewer line-search failures mostly mean more budget-limited solves, not convergence.

## Common-receptor screening

128 distinct ligands from the 10k prefix, 3PTB receptor, seed 42, 1024×15, local cap 128, output worker and window 16. Three repeats per arm, rotating order, one process per batch. All 1,920 task executions completed and drained. Timing only. Medians use process wall; effort totals sum all three repeats. The resident failed-solve counter includes numerical errors, not just line-search failures.

| Arm | Median s | Ligands/s | Evaluations | Failed solves |
|---|---:|---:|---:|---:|
| OPT-01 m7 | 11.302 | 11.33 | 797,351,310 | 226,932 |
| + rechart | 11.229 | 11.40 | 804,502,863 | 57,477 |
| Normalized m7 | 11.317 | 11.31 | 804,828,718 | 78,037 |
| Normalized m7 + rechart | 11.323 | 11.30 | 804,533,565 | 51,255 |
| Ordered OPT-00 | 4.567 | 28.03 | 782,536,974 | 410,118 |

Rechart reduced plain m7 failed solves by 74.7%, but its 0.65% wall reduction did not carry over to normalized m7. Ordered OPT-00 was 2.46× faster than plain m7 with rechart. This changes both solver and gradient accumulation policy. No solve reached gradient tolerance. Within-arm repeats differed in one normalized-rechart pose hash (`wehi_01558`) and one normalized-only evaluation count. No performance or accuracy default changed.

## Flexible ligand redocking

Same release, 24 previously examined panel v2 targets with ≥13 torsions, seeds 42–46, one process per arm and seed, reversing order on alternate seeds. All 480 tasks completed. Same 1024×15, local cap 128, nine modes, atomic gradients and four warps/block. Hits are ≤2 Å in the receptor frame, 120 runs per arm. Symmetry uses RDKit chiral substructure matching. No PoseBusters validity measurement.

| m7 policy | Sym Top-1/9 | Direct Top-1/9 | Wall s | Proposals | Evaluations | Failed solves |
|---|---:|---:|---:|---:|---:|---:|
| Plain | 34/66 | 27/58 | 70.475 | 1,840,290 | 251,195,326 | 35,020 |
| Rechart | 28/67 | 24/59 | 67.479 | 1,843,185 | 251,552,620 | 6,897 |
| Normalized | 26/59 | 22/50 | 69.667 | 1,842,705 | 251,764,518 | 12,084 |
| Normalized + rechart | 29/56 | 24/46 | 66.566 | 1,843,200 | 251,530,929 | 6,408 |

Paired target bootstrap (10,000 resamples, seed 42, keeping five seeds together): plain rechart symmetry Top-1 −5.00 pp [−10.00,+0.83], Top-9 +0.83 [−5.83,+7.50]; normalized rechart Top-1 +2.50 [−0.83,+6.67], Top-9 −2.50 [−8.33,+2.50]. Rechart reduced wall by 4.25% and 4.45% respectively. Fewer failed solves did not establish improved docking quality. All remaining local solves hit a limit; none met gradient tolerance. Retain the experimental option without promotion.
