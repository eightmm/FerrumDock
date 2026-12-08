# Frozen-candidate reranking diagnostic

The nine settings contribute 2,160 planned attempts over 24 frozen development targets and ten seeds. CUDA16 appears once, from #151. The cohort covers development targets only. The top-1 and oracle results use the original ranked PDBQT poses. The reranker minimizes each retained candidate under the same CPU FP64 direct Vina-form objective and ranks by minimized intermolecular energy alone. The primary rerank result evaluates the selected pose at its original coordinates. [Frozen full-classification source](../search_vs_scoring_full_2026-12-09/RESULTS.md) · [Frozen CUDA-sweep source](../cuda_budget_sweep_2026-12-09/RESULTS.md)

At 128 chains × 30 proposals, original top-1 was 120/240 and oracle top-9 was 147/240. A near-native candidate was present in 27/120 original misses and 17/83 misses previously labelled scoring/ranking-consistent. The other 93/120 original misses lacked a retained near-native under the 2 Å criterion. The returned lists leave search coverage and archive truncation unresolved for those misses.

The intermolecular-only reranker at 128 × 30 recorded 119/240 top-1 hits on frozen coordinates, gaining 4 and losing 5.

Prioritize a candidate-generation and diversity control at fixed search work. Use the retained-hit subset to test ranking or scoring changes on frozen poses, including the cases with a large energy preference for a wrong pose.

## Oracle headroom in the original rank lists

A hit requires direct receptor-frame heavy-atom RMSD ≤2 Å. Oracle top-3 uses the first up to three original ranks. Oracle top-9 uses the first up to nine. Native failed or timed-out commands remain in every denominator. Independent PDBQT checks cover source hash, original rank order, coordinates and atom identities including explicit H/HD.

Intervals are 95% percentile target-cluster bootstrap intervals from 10,000 draws with seed 20261209. Each resample draws whole targets, preserving the ten seeds and their pairing. The headroom interval uses paired oracle minus original top-1.

| Setting | Retained pose sets / planned | Original top-1 [95% CI] | Oracle top-3 [95% CI] | Oracle top-9 [95% CI] | Top-9 headroom, hits and paired pp [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: |
| vina-e8 | 213/240 | 123/240 (51.2%) [32.5%, 70.0%] | 137/240 (57.1%) [38.8%, 74.6%] | 159/240 (66.2%) [49.6%, 81.7%] | +36 (+15.0 pp) [+5.4, +27.1] |
| fd-cpu-c4 | 240/240 | 46/240 (19.2%) [8.8%, 31.2%] | 49/240 (20.4%) [10.0%, 32.1%] | 55/240 (22.9%) [12.5%, 34.6%] | +9 (+3.8 pp) [+0.8, +7.5] |
| fd-cpu-c16 | 240/240 | 79/240 (32.9%) [17.9%, 49.2%] | 83/240 (34.6%) [20.0%, 50.4%] | 94/240 (39.2%) [25.4%, 53.8%] | +15 (+6.2 pp) [+1.7, +12.1] |
| fd-cuda-c4 | 240/240 | 43/240 (17.9%) [7.5%, 30.0%] | 43/240 (17.9%) [7.5%, 30.0%] | 43/240 (17.9%) [7.5%, 30.0%] | +0 (+0.0 pp) [+0.0, +0.0] |
| fd-cuda-c16 | 240/240 | 78/240 (32.5%) [17.9%, 48.3%] | 81/240 (33.8%) [19.2%, 49.6%] | 86/240 (35.8%) [21.2%, 51.2%] | +8 (+3.3 pp) [+0.8, +6.7] |
| c32-s15 | 240/240 | 96/240 (40.0%) [23.3%, 57.9%] | 98/240 (40.8%) [24.2%, 58.3%] | 100/240 (41.7%) [25.0%, 58.8%] | +4 (+1.7 pp) [+0.0, +4.6] |
| c64-s15 | 240/240 | 103/240 (42.9%) [25.4%, 60.8%] | 111/240 (46.2%) [29.6%, 63.3%] | 117/240 (48.8%) [32.1%, 65.4%] | +14 (+5.8 pp) [+0.8, +13.8] |
| c128-s15 | 240/240 | 112/240 (46.7%) [29.2%, 64.2%] | 123/240 (51.2%) [33.8%, 68.8%] | 133/240 (55.4%) [38.3%, 72.5%] | +21 (+8.8 pp) [+2.5, +17.1] |
| c128-s30 | 240/240 | 120/240 (50.0%) [31.7%, 68.8%] | 132/240 (55.0%) [36.7%, 72.9%] | 147/240 (61.2%) [43.8%, 78.3%] | +27 (+11.2 pp) [+4.2, +21.2] |

## Reranking the original geometries

Local minimization used opt00 with a 128-evaluation cap and the same Vina-form search objective as the frozen probes, including intermolecular, variable intramolecular and box terms. The ordering key uses only the final intermolecular component. Exact ties retain the earlier native rank. Vina-reported, FerrumDock-reported, AD4 and FerrumScore values stay outside this comparison.

There were 0 retained pose sets lacking a completed rerank probe. Gains and losses use completed paired comparisons. Reported rerank hits and bootstrap net changes use all planned attempts.

| Setting | Evaluated / retained | Reranked top-1 [95% CI] | Rank flips [95% CI] | Hits gained [95% CI] | Hits lost [95% CI] | Net change, hits and paired pp [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| vina-e8 | 213/213 | 122/240 (50.8%) [31.7%, 70.0%] | 38/240 (15.8%) [6.7%, 26.7%] | 1/240 (0.4%) [0.0%, 1.2%] | 2/240 (0.8%) [0.0%, 2.1%] | -1 (-0.4 pp) [-1.7, +0.8] |
| fd-cpu-c4 | 240/240 | 44/240 (18.3%) [7.9%, 30.0%] | 62/240 (25.8%) [18.3%, 34.6%] | 1/240 (0.4%) [0.0%, 1.2%] | 3/240 (1.2%) [0.0%, 3.3%] | -2 (-0.8 pp) [-2.1, +0.0] |
| fd-cpu-c16 | 240/240 | 75/240 (31.2%) [17.1%, 46.2%] | 80/240 (33.3%) [22.9%, 44.2%] | 1/240 (0.4%) [0.0%, 1.2%] | 5/240 (2.1%) [0.0%, 5.0%] | -4 (-1.7 pp) [-5.0, +0.4] |
| fd-cuda-c4 | 240/240 | 42/240 (17.5%) [7.1%, 29.6%] | 64/240 (26.7%) [18.8%, 35.0%] | 0/240 (0.0%) [0.0%, 0.0%] | 1/240 (0.4%) [0.0%, 1.2%] | -1 (-0.4 pp) [-1.2, +0.0] |
| fd-cuda-c16 | 240/240 | 77/240 (32.1%) [17.1%, 48.3%] | 68/240 (28.3%) [17.9%, 39.2%] | 1/240 (0.4%) [0.0%, 1.2%] | 2/240 (0.8%) [0.0%, 2.1%] | -1 (-0.4 pp) [-1.7, +0.8] |
| c32-s15 | 240/240 | 96/240 (40.0%) [23.3%, 57.5%] | 64/240 (26.7%) [16.7%, 37.1%] | 1/240 (0.4%) [0.0%, 1.2%] | 1/240 (0.4%) [0.0%, 1.2%] | +0 (+0.0 pp) [-1.2, +1.2] |
| c64-s15 | 240/240 | 104/240 (43.3%) [25.8%, 60.8%] | 62/240 (25.8%) [15.8%, 36.7%] | 4/240 (1.7%) [0.0%, 4.6%] | 3/240 (1.2%) [0.0%, 2.5%] | +1 (+0.4 pp) [-2.1, +3.8] |
| c128-s15 | 240/240 | 112/240 (46.7%) [29.2%, 64.6%] | 70/240 (29.2%) [17.9%, 40.8%] | 9/240 (3.8%) [0.0%, 9.6%] | 9/240 (3.8%) [0.8%, 7.1%] | +0 (+0.0 pp) [-5.0, +6.7] |
| c128-s30 | 240/240 | 119/240 (49.6%) [31.2%, 67.9%] | 56/240 (23.3%) [12.9%, 35.0%] | 4/240 (1.7%) [0.4%, 3.3%] | 5/240 (2.1%) [0.4%, 3.8%] | -1 (-0.4 pp) [-2.1, +1.2] |

The primary order uses every finite measured intermolecular endpoint. The sensitivity restricts eligibility to feasible minimized endpoints and still evaluates original geometry. The minimized-geometry column instead measures the selected minimized pose and therefore combines geometry change with ranking.

| Setting | Primary winner infeasible after minimization | Feasible-only winner unavailable | Feasible-only top-1 on original coordinates | Selected minimized geometry top-1 |
| --- | ---: | ---: | ---: | ---: |
| vina-e8 | 0 | 0 | 122/240 | 122/240 |
| fd-cpu-c4 | 2 | 0 | 44/240 | 47/240 |
| fd-cpu-c16 | 0 | 0 | 75/240 | 79/240 |
| fd-cuda-c4 | 1 | 0 | 42/240 | 42/240 |
| fd-cuda-c16 | 3 | 0 | 77/240 | 77/240 |
| c32-s15 | 1 | 0 | 96/240 | 96/240 |
| c64-s15 | 1 | 0 | 104/240 | 104/240 |
| c128-s15 | 0 | 0 | 112/240 | 113/240 |
| c128-s30 | 0 | 0 | 119/240 | 120/240 |

## Intermolecular preferences within original misses

The signed gap subtracts the minimized intermolecular energy of the original wrong rank-one pose from that of the candidate with best original RMSD. Positive values favor the original wrong winner. Negative values favor the best-RMSD candidate. The near-tie band is ±0.05 kcal/mol. Self comparisons, where native rank one already has the best RMSD in a miss, create zero gaps. The table retains them in the all-miss group and separates distinct alternatives. The near-native rows restrict interpretation to misses with an actionable retained hit. An energy-first near-native sensitivity selects the lowest-intermolecular-energy candidate among all original RMSD hits.

| Setting | Frozen original miss subset | Gaps | < −0.05 | Within band | > +0.05 | Min | Median | P90 | Max |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| vina-e8 | All pose-bearing measured misses | 90 | 7 | 9 | 74 | -0.5307 | 0.6674 | 1.2693 | 2.6471 |
| vina-e8 | Best RMSD at a distinct rank | 82 | 7 | 1 | 74 | -0.5307 | 0.7058 | 1.4685 | 2.6471 |
| vina-e8 | Near-native present, best RMSD | 36 | 5 | 0 | 31 | -0.5307 | 0.6524 | 1.5256 | 2.6471 |
| vina-e8 | Near-native present, best energy | 36 | 5 | 0 | 31 | -0.5307 | 0.6524 | 1.5256 | 2.6471 |
| fd-cpu-c4 | All pose-bearing measured misses | 194 | 19 | 42 | 133 | -3.9288 | 0.8701 | 2.7773 | 8.0635 |
| fd-cpu-c4 | Best RMSD at a distinct rank | 156 | 19 | 4 | 133 | -3.9288 | 1.1472 | 2.9969 | 8.0635 |
| fd-cpu-c4 | Near-native present, best RMSD | 9 | 1 | 0 | 8 | -0.4861 | 0.9727 | 2.2709 | 2.2709 |
| fd-cpu-c4 | Near-native present, best energy | 9 | 1 | 0 | 8 | -0.4861 | 0.9727 | 2.2709 | 2.2709 |
| fd-cpu-c16 | All pose-bearing measured misses | 161 | 31 | 25 | 105 | -3.2860 | 0.5399 | 2.0081 | 5.0540 |
| fd-cpu-c16 | Best RMSD at a distinct rank | 137 | 31 | 1 | 105 | -3.2860 | 0.7638 | 2.1067 | 5.0540 |
| fd-cpu-c16 | Near-native present, best RMSD | 15 | 1 | 0 | 14 | -0.4187 | 0.7646 | 2.1067 | 2.2709 |
| fd-cpu-c16 | Near-native present, best energy | 15 | 1 | 0 | 14 | -0.4187 | 0.7646 | 2.1067 | 2.2709 |
| fd-cuda-c4 | All pose-bearing measured misses | 197 | 20 | 62 | 115 | -3.0542 | 0.4641 | 3.3544 | 116.9803 |
| fd-cuda-c4 | Best RMSD at a distinct rank | 138 | 20 | 3 | 115 | -3.0542 | 1.0851 | 4.0953 | 116.9803 |
| fd-cuda-c4 | Near-native present, best RMSD | 0 | 0 | 0 | 0 | Unavailable | Unavailable | Unavailable | Unavailable |
| fd-cuda-c4 | Near-native present, best energy | 0 | 0 | 0 | 0 | Unavailable | Unavailable | Unavailable | Unavailable |
| fd-cuda-c16 | All pose-bearing measured misses | 162 | 23 | 36 | 103 | -4.5809 | 0.6367 | 2.1255 | 4.4009 |
| fd-cuda-c16 | Best RMSD at a distinct rank | 127 | 23 | 1 | 103 | -4.5809 | 0.9387 | 2.4231 | 4.4009 |
| fd-cuda-c16 | Near-native present, best RMSD | 8 | 1 | 0 | 7 | -1.4783 | 0.9713 | 1.5847 | 1.5847 |
| fd-cuda-c16 | Near-native present, best energy | 8 | 1 | 0 | 7 | -1.4783 | 0.9713 | 1.5847 | 1.5847 |
| c32-s15 | All pose-bearing measured misses | 144 | 20 | 38 | 86 | -2.4425 | 0.3828 | 1.4745 | 4.3028 |
| c32-s15 | Best RMSD at a distinct rank | 111 | 20 | 5 | 86 | -2.4425 | 0.7260 | 1.5651 | 4.3028 |
| c32-s15 | Near-native present, best RMSD | 4 | 1 | 0 | 3 | -0.4769 | 0.7826 | 1.0993 | 1.0993 |
| c32-s15 | Near-native present, best energy | 4 | 1 | 0 | 3 | -0.4769 | 0.7826 | 1.0993 | 1.0993 |
| c64-s15 | All pose-bearing measured misses | 137 | 26 | 31 | 80 | -2.4425 | 0.2441 | 1.3635 | 3.3635 |
| c64-s15 | Best RMSD at a distinct rank | 110 | 26 | 4 | 80 | -2.4425 | 0.5041 | 1.3787 | 3.3635 |
| c64-s15 | Near-native present, best RMSD | 14 | 7 | 0 | 7 | -0.8250 | -0.0008 | 0.7163 | 1.4889 |
| c64-s15 | Near-native present, best energy | 14 | 7 | 0 | 7 | -0.8250 | -0.0164 | 0.7163 | 1.4889 |
| c128-s15 | All pose-bearing measured misses | 128 | 29 | 23 | 76 | -3.3934 | 0.2637 | 1.2413 | 3.6351 |
| c128-s15 | Best RMSD at a distinct rank | 107 | 29 | 2 | 76 | -3.3934 | 0.4587 | 1.2750 | 3.6351 |
| c128-s15 | Near-native present, best RMSD | 21 | 12 | 0 | 9 | -3.3367 | -0.1061 | 0.6951 | 0.8057 |
| c128-s15 | Near-native present, best energy | 21 | 12 | 0 | 9 | -3.3367 | -0.2589 | 0.6951 | 0.7673 |
| c128-s30 | All pose-bearing measured misses | 120 | 21 | 28 | 71 | -3.2163 | 0.5450 | 1.1433 | 2.3762 |
| c128-s30 | Best RMSD at a distinct rank | 96 | 21 | 4 | 71 | -3.2163 | 0.7113 | 1.2800 | 2.3762 |
| c128-s30 | Near-native present, best RMSD | 27 | 4 | 3 | 20 | -3.2163 | 0.6509 | 1.1433 | 1.1881 |
| c128-s30 | Near-native present, best energy | 27 | 5 | 3 | 19 | -3.2163 | 0.6383 | 1.0109 | 1.1433 |

At 128 × 30, 20/27 near-native-containing misses favored the native wrong winner by more than 0.05 kcal/mol, and 3 fell within the near-tie band. The median signed gap was +0.6509 kcal/mol. This preference is specific to the tested minimized-intermolecular rule.

## Separate Vina recovery sensitivity

The six exact-pose longer-timeout recoveries contributed 1/6 original top-1, 1/6 oracle top-3 and 1/6 oracle top-9. Reranking returned 1/6 original-geometry hits, with 0 gains and 0 losses. The primary Vina row retains all 27 original replay timeouts. The six recovered poses are a selected sensitivity.

## Reproduction and evidence

CPU build job 3267 supplied the pinned scorer. CPU array 3268 completed 24 development target shards. The primary set reused 11,888 rank minima and measured 6,643 fresh ones. The separate recovery set reused 45 and measured 9 fresh. Complete rank lists reuse their recorded build. For incomplete coverage, one build remeasures every candidate in the attempt and checks overlapping intermolecular energies within 1e-8 kcal/mol. [Attempt scalars](attempts.jsonl.xz) · [Recovery scalars](recovery.jsonl.xz) · [Environment](environment.json) · [Checksums](SHA256SUMS) · [Bundle preparation](prepare_bundles.py) · [Slurm script](rerank.sbatch) · [Worker](rerank_worker.py)

Select a fresh output directory and supply the private terminal receipts, extracted frozen bundles and frozen development panel root.

~~~sh
DIAG=benchmarks/results/frozen_candidate_rerank_2026-12-09
OUT=$(mktemp -d target/frozen-candidate-rerank/analysis.XXXXXX)
PYTHONDONTWRITEBYTECODE=1 python3 "$DIAG/analyze.py" --receipts "$RAW" --frozen "$FROZEN" --panel-root "$PANEL" --out-dir "$OUT"
~~~

- #151 attempt archive SHA-256 bff9c2a379b66f21efe81e6a108702a028a5fc8602334fab03619a3a64a75f5c.
- #152 attempt archive SHA-256 03871e9f70085e5ee874344a1b5ab1387434b21aabce415b1151bfd063ac3208.
