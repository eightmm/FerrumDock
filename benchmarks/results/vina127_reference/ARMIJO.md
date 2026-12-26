# FD-009: line-search diagnostics and parallel first-step probe

Research only. Same GPU and bundled PTX as [the shared warp run](ORDERED_PAIRS.md). Six fixture/profile combinations (3PTB, 1STP, 1HSG, 10GS Vina; 3PTB and 10GS Vinardo), each with 64 prepared starts and box-clamped grids. These are local solves, not docking or a test of pose validity. No production tolerance, objective or solver default changed.

## OPT-01 evaluation budgets

Run `fd009_optimizer_bench --skip-dock --box-clamped --grid-repeats 1 --lbfgs-history 1,3,5,7 --opt01-warp --budget-diagnostics --json PATH`, then replace `--opt01-warp` with `--opt01-normalized-first-trial` and use a fresh output. Diagnostics are separate solves outside the timed repeats; the 128 row reuses the first timed result. Each row pools 1,536 outcomes, **not** 1,536 independent starting structures. Each cap starts from the same input, with iteration cap 200 and gradient tolerance 1e-4. The norm is in the mixed translation/rotation/torsion chart. Objective medians describe this fixture mixture only.

| Arm | Eval cap | Median gradient norm | Median objective | At eval limit | At iteration limit | Line-search failure |
|---|---:|---:|---:|---:|---:|---:|
| Plain | 1 | 218.421 | 168.202 | 1536 | 0 | 0 |
| Plain | 32 | 12.110 | 1.987 | 1487 | 0 | 49 |
| Plain | 64 | 7.215 | −1.904 | 1414 | 0 | 122 |
| Plain | 128 | 5.512 | −2.796 | 1332 | 0 | 204 |
| Plain | 256 | 4.767 | −3.218 | 1045 | 18 | 473 |
| Plain | 512 | 4.687 | −3.279 | 327 | 314 | 895 |
| Normalized | 32 | 11.956 | 1.190 | 1523 | 0 | 13 |
| Normalized | 64 | 6.981 | −2.145 | 1508 | 0 | 28 |
| Normalized | 128 | 5.204 | −3.013 | 1439 | 0 | 97 |
| Normalized | 256 | 4.481 | −3.520 | 1188 | 11 | 337 |
| Normalized | 512 | 4.372 | −3.591 | 356 | 406 | 774 |

No gradient convergence. A higher budget changes which limit is reached, with diminishing objective gains. At 128, plain vs normalized: 106,829 vs 112,960 accepted updates; 74,804 vs 77,745 objective evaluations without acceptance; 195,254 vs 44,382 trial steps without an objective evaluation. The last counter includes unchanged, nonfinite or chart-invalid trial points, **not** exclusively Armijo rejections. For every row: evaluations = 1 + accepted updates + evaluated but not accepted. No objective is charged for a skipped chart trial.

### Rotation boundary check

A separate rerun recorded the shortest rotation between input and final orientation. At 128 evaluations, 174/203 plain line-search failures ended within 0.001 rad of the 3.1 rad fixed-chart limit, vs 88/1,333 evaluation-limit exits. Normalized: 47/97 vs 23/1,439. Only two failures per arm ended with positive box penalty. This association suggests chart-boundary pressure, not proof of the reason every trial failed. Exact replay is not assumed: across the six caps, 30/9,216 plain and 26/9,216 normalized rows differed on at least one common diagnostic field between runs.

### Fixed 64+64 restart versus uninterrupted 128

`restart_second_half` starts at the 64-cap output with a fresh chart and empty L-BFGS history. In the normalized arm it also repeats first-step normalization. Count the second initialization within its cap. Do not transfer unused first-half budget. Compare the second output directly, without taking a best-of-two minimum. The following subgroups use the **64-cap** orientation, not a future 128-cap endpoint. Near means rotation from start ≥3.099 rad (limit 3.1). This is exploratory stratification, not an executed adaptive policy.

| Arm / group | n | Lower / equal / higher objective | Median paired Δ | Actual evals 128 → split | Failed searches 128 / first / second |
|---|---:|---:|---:|---:|---:|
| Plain near | 243 | 240 / 0 / 3 | −14.4100 | 18,623 → 27,778 | 163 / 121 / 2 |
| Plain far | 1,293 | 399 / 7 / 887 | +0.0315 | 164,546 → 165,441 | 41 / 1 / 2 |
| Normalized near | 53 | 53 / 0 / 0 | −6.1278 | 3,739 → 6,013 | 39 / 26 / 0 |
| Normalized far | 1,483 | 489 / 8 / 986 | +0.0308 | 188,502 → 189,786 | 58 / 2 / 4 |

Plain had 125 starts with a failure in either half vs 204 uninterrupted; normalized 32 vs 97. Neither split arm converged. The split used 193,219 vs 183,169 evaluations plain, 195,799 vs 192,241 normalized. Reinitialization can spend work that would otherwise stop early. Most starts outside the boundary worsened, so avoid unconditional restart. A device-side boundary-only restart with retained history for unaffected solves needs separate validation. No speed or pose-quality inference.

## Eight-way CUDA first-step Armijo probe

Add `--parallel-armijo-probe --skip-dock`. The probe uses existing ragged OPT-00 CUDA launches, not the OPT-01 history sweep. Compare one iteration of serial backtracking (at most eight trials) to eight independent one-trial configurations packed into one CUDA launch, steps 1 through 1/128. Select the earliest acceptance on the host; if none accepts, keep the initial pose. Assert identical pose, total energy, gradient norm, accepted update count and consumed evaluations versus serial. The tested outputs are not a reusable quasi-Newton state.

All 384 starts matched. First accepted counts in step order were 2, 0, 4, 7, 11, 42, 77, 65; 176 accepted none. Physical 3,754 = 810 serial-consumed + 2,688 duplicate initial evaluations + 256 unused evaluated trials. One unreplicated pass summed 9.240 ms serial vs 5.503 ms packed CUDA kernel events (serial first); no end-to-end speed claim. Extra work, host selection, setup and eightfold pose storage preclude treating this as a resident search acceleration. A resident implementation must share the initial evaluation, retain the selected gradient and account for the physical budget.
