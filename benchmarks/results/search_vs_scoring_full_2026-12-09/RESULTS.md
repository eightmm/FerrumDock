# Full development search versus scoring diagnostic

The study replayed five settings from #146 for 24 frozen development targets and seeds 42–51, giving 1,200 planned attempts. FerrumDock CPU and resident CUDA used four and sixteen starts. Vina 1.2.7 used exhaustiveness 8. New poses are diagnosed prospectively under one common objective. Historical pose identity is audited separately. No held-out cases were used. [Original comparator](../external_comparator_2026-12-08/RESULTS.md) · [Sentinel diagnostic](../search_vs_scoring_diagnostic_2026-12-09/RESULTS.md)

| Arm | Planned | Replay top-1 hits | Replay misses | Replay failures | Diagnosed misses | Search | Scoring/ranking |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| vina / 8 | 240 | 123 | 90 | 27 | 90 | 6 | 81 |
| fd-cpu / 4 | 240 | 46 | 194 | 0 | 194 | 154 | 36 |
| fd-cpu / 16 | 240 | 79 | 161 | 0 | 161 | 111 | 43 |
| fd-cuda / 4 | 240 | 43 | 197 | 0 | 197 | 165 | 30 |
| fd-cuda / 16 | 240 | 78 | 162 | 0 | 162 | 110 | 44 |

Prioritize a fixed-wall-time resident CUDA search-budget sweep. The paired start-count increase improved top-1 recovery, and search-consistent labels outnumbered scoring/ranking labels at sixteen starts. A separate frozen-pose reranking check should cover the remaining scoring/ranking cases. The lower target-interval margin at sixteen starts is small enough that unresolved cases still matter.

## Historical replay audit

Both executions had ranked poses for 1,173 attempts. Of these, 1,173 reproduced the full ranked heavy-atom coordinate payload byte for byte under #146's canonical encoding. Rank files and RMSD were independently checked. All-atom serial, name and AutoDock-type identity with the frozen prepared ligand was verified across the retained poses of 1,173 replay attempts, including explicit H/HD records. The #146 archive contains only heavy-coordinate hashes for this comparison. A different hash can reflect a change in any returned rank. The outcome transitions separately show when top-1 hit or miss status changed.

| Arm | Exact heavy payload | Different heavy payload | No two pose payloads | Top-1 RMSD differences >1e-8 Å | Max absolute RMSD difference (Å) |
| --- | ---: | ---: | ---: | ---: | ---: |
| vina / 8 | 213 | 0 | 27 | 0 | 0 |
| fd-cpu / 4 | 240 | 0 | 0 | 0 | 0 |
| fd-cpu / 16 | 240 | 0 | 0 | 0 | 0 |
| fd-cuda / 4 | 240 | 0 | 0 | 0 | 0 |
| fd-cuda / 16 | 240 | 0 | 0 | 0 | 0 |

| Arm | #146 outcome | Replay hit | Replay miss | Replay failure |
| --- | --- | ---: | ---: | ---: |
| vina / 8 | hit | 123 | 0 | 1 |
| vina / 8 | miss | 0 | 90 | 5 |
| vina / 8 | failure | 0 | 0 | 21 |
| fd-cpu / 4 | hit | 46 | 0 | 0 |
| fd-cpu / 4 | miss | 0 | 194 | 0 |
| fd-cpu / 4 | failure | 0 | 0 | 0 |
| fd-cpu / 16 | hit | 79 | 0 | 0 |
| fd-cpu / 16 | miss | 0 | 161 | 0 |
| fd-cpu / 16 | failure | 0 | 0 | 0 |
| fd-cuda / 4 | hit | 43 | 0 | 0 |
| fd-cuda / 4 | miss | 0 | 197 | 0 |
| fd-cuda / 4 | failure | 0 | 0 | 0 |
| fd-cuda / 16 | hit | 78 | 0 | 0 |
| fd-cuda / 16 | miss | 0 | 162 | 0 |
| fd-cuda / 16 | failure | 0 | 0 | 0 |

The #146 scalar archives contain no native top-1 energies, so historical engine-native energy reproduction is unavailable. The new per-rank reported scores are retained with their native source and precision. Vina scores come from three-decimal PDBQT headers. FerrumDock scores come from its six-decimal score table. Cross-engine comparisons use the common objective and RMSD.

### Separate Vina recovery at a longer timeout

The 6 attempts below had completed in #146 and timed out in the primary 150-second replay. They were retried with a 210-second command cap. Each primary timeout remains in every main table and interval. A recovery can diagnose an original miss only when its full ranked heavy payload matches #146 and the shared-objective probe succeeds.

| Target | Seed | Stage | #146 outcome | Recovery outcome | Archive pose identity | Original-case result |
| --- | ---: | --- | --- | --- | --- | --- |
| 1hpx | 43 | Initial recovery | miss | miss | exact | scoring/ranking |
| 1hpx | 44 | Initial recovery | miss | timeout | unavailable | unverified recovery |
| 1hpx | 47 | Initial recovery | miss | miss | exact | scoring/ranking |
| 1hpx | 50 | Initial recovery | miss | miss | exact | scoring/ranking |
| 1hpx | 51 | Initial recovery | miss | miss | exact | scoring/ranking |
| 1hsg | 43 | Initial recovery | hit | hit | exact | original hit recovered |
| 1hpx | 44 | Isolated retry | miss | miss | exact | scoring/ranking |

The single isolated retry retained the 210-second cap and ran after the first recovery for that key timed out.

Archive-exact recovery diagnosed 5 original misses (5 scoring/ranking-consistent) and recovered 1 original top-1 hit.

The primary and supplemental probes evaluated 809/809 historically completed top-1 misses in these five settings. The 21 historical Vina timeouts remained pose-free.

The #150 minimized-objective check covered 15/15 sentinel overlaps (5/5 at four starts and 10/10 at the high settings). Both endpoints agreed within 1e-08 kcal/mol for 15/15 comparisons. Maximum absolute changes were 0 kcal/mol for best found and 0 kcal/mol for crystal. These are shared-objective checks.
The separate #150 fixed initial top-1 common-objective check agreed in 15/15 cases, with maximum absolute difference 0 kcal/mol.

## Prospective diagnosis and uncertainty

The common endpoint uses FerrumDock CPU FP64 direct Vina-form scoring with opt00 and 128 local evaluations, as in #150. The objective includes intermolecular, variable intramolecular and box terms. The minimized crystal remained feasible and within 2 Å for 24/24 targets. A feasible, wrong lowest-objective returned pose above the minimized crystal by more than 0.05 kcal/mol is search-consistent. A wrong pose below that band is scoring/ranking-consistent under the shared model, even when a different retained rank reached near-native geometry. That rule takes precedence over rescue labels. Local rescue, ranking rescue, crystal escape, infeasible endpoints, and near ties retain separate labels. The procedure diagnoses the retained candidate set and finite local minima. Vina and FerrumDock can differ in their native scoring grids, local refinement and ranking.

Intervals are 95% percentile target-cluster bootstrap intervals from 10,000 deterministic replicates with seed 20261209. Resamples select entire targets and retain all ten seeds and the same target draws across arms. The planned denominator keeps failures and hits. The diagnosed-miss denominator conditions on a replay miss with the shared probe and includes ambiguous diagnoses. Intervals describe variation across this development panel.

| Arm | Classification | Count | % of planned [95% CI] | % of diagnosed misses [95% CI] |
| --- | --- | ---: | ---: | ---: |
| vina / 8 | hit | 123 | 51.2% [32.5, 70.0] | — |
| vina / 8 | replay_timeout | 27 | 11.2% [0.4, 24.2] | — |
| vina / 8 | replay_failure | 0 | 0.0% [0.0, 0.0] | — |
| vina / 8 | probe_failure | 0 | 0.0% [0.0, 0.0] | — |
| vina / 8 | search | 6 | 2.5% [0.0, 6.2] | 6.7% [0.0, 20.6] |
| vina / 8 | scoring_or_ranking | 81 | 33.8% [16.2, 52.1] | 90.0% [75.0, 98.0] |
| vina / 8 | local_rescue | 0 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] |
| vina / 8 | ranking_rescue | 3 | 1.2% [0.0, 3.3] | 3.3% [0.0, 8.9] |
| vina / 8 | ambiguous | 0 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] |
| vina / 8 | Search minus scoring/ranking | -75 | -31.2% [-50.8, -12.9] | -83.3% [-97.2, -54.8] |
| fd-cpu / 4 | hit | 46 | 19.2% [8.8, 31.2] | — |
| fd-cpu / 4 | replay_timeout | 0 | 0.0% [0.0, 0.0] | — |
| fd-cpu / 4 | replay_failure | 0 | 0.0% [0.0, 0.0] | — |
| fd-cpu / 4 | probe_failure | 0 | 0.0% [0.0, 0.0] | — |
| fd-cpu / 4 | search | 154 | 64.2% [48.8, 78.8] | 79.4% [62.0, 94.0] |
| fd-cpu / 4 | scoring_or_ranking | 36 | 15.0% [2.9, 30.0] | 18.6% [3.7, 36.2] |
| fd-cpu / 4 | local_rescue | 0 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] |
| fd-cpu / 4 | ranking_rescue | 3 | 1.2% [0.0, 3.3] | 1.5% [0.0, 4.4] |
| fd-cpu / 4 | ambiguous | 1 | 0.4% [0.0, 1.2] | 0.5% [0.0, 1.6] |
| fd-cpu / 4 | Search minus scoring/ranking | 118 | 49.2% [21.2, 73.3] | 60.8% [25.9, 89.5] |
| fd-cpu / 16 | hit | 79 | 32.9% [17.9, 49.2] | — |
| fd-cpu / 16 | replay_timeout | 0 | 0.0% [0.0, 0.0] | — |
| fd-cpu / 16 | replay_failure | 0 | 0.0% [0.0, 0.0] | — |
| fd-cpu / 16 | probe_failure | 0 | 0.0% [0.0, 0.0] | — |
| fd-cpu / 16 | search | 111 | 46.2% [31.2, 61.7] | 68.9% [49.6, 87.3] |
| fd-cpu / 16 | scoring_or_ranking | 43 | 17.9% [5.0, 33.3] | 26.7% [8.2, 46.7] |
| fd-cpu / 16 | local_rescue | 0 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] |
| fd-cpu / 16 | ranking_rescue | 2 | 0.8% [0.0, 2.1] | 1.2% [0.0, 3.1] |
| fd-cpu / 16 | ambiguous | 5 | 2.1% [0.4, 4.2] | 3.1% [0.6, 6.1] |
| fd-cpu / 16 | Search minus scoring/ranking | 68 | 28.3% [2.1, 52.5] | 42.2% [3.3, 79.1] |
| fd-cuda / 4 | hit | 43 | 17.9% [7.5, 30.0] | — |
| fd-cuda / 4 | replay_timeout | 0 | 0.0% [0.0, 0.0] | — |
| fd-cuda / 4 | replay_failure | 0 | 0.0% [0.0, 0.0] | — |
| fd-cuda / 4 | probe_failure | 0 | 0.0% [0.0, 0.0] | — |
| fd-cuda / 4 | search | 165 | 68.8% [53.8, 82.9] | 83.8% [67.7, 97.4] |
| fd-cuda / 4 | scoring_or_ranking | 30 | 12.5% [0.8, 26.2] | 15.2% [1.2, 31.4] |
| fd-cuda / 4 | local_rescue | 0 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] |
| fd-cuda / 4 | ranking_rescue | 0 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] |
| fd-cuda / 4 | ambiguous | 2 | 0.8% [0.0, 2.1] | 1.0% [0.0, 2.6] |
| fd-cuda / 4 | Search minus scoring/ranking | 135 | 56.2% [30.0, 78.3] | 68.5% [36.1, 96.2] |
| fd-cuda / 16 | hit | 78 | 32.5% [17.9, 48.3] | — |
| fd-cuda / 16 | replay_timeout | 0 | 0.0% [0.0, 0.0] | — |
| fd-cuda / 16 | replay_failure | 0 | 0.0% [0.0, 0.0] | — |
| fd-cuda / 16 | probe_failure | 0 | 0.0% [0.0, 0.0] | — |
| fd-cuda / 16 | search | 110 | 45.8% [30.4, 61.7] | 67.9% [48.3, 85.9] |
| fd-cuda / 16 | scoring_or_ranking | 44 | 18.3% [5.4, 33.8] | 27.2% [9.2, 47.0] |
| fd-cuda / 16 | local_rescue | 0 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] |
| fd-cuda / 16 | ranking_rescue | 3 | 1.2% [0.0, 2.5] | 1.9% [0.0, 4.4] |
| fd-cuda / 16 | ambiguous | 5 | 2.1% [0.0, 4.6] | 3.1% [0.0, 6.8] |
| fd-cuda / 16 | Search minus scoring/ranking | 66 | 27.5% [1.2, 52.1] | 40.7% [1.6, 76.5] |

| Arm | Replay terminal failure | Cause | Count |
| --- | --- | --- | ---: |
| vina / 8 | timeout | timeout | 27 |

## Per-target replay classification

| Target | Arm | #146 hits | Replay hits | Timeouts | Other failures | Probe failures | Search | Scoring/ranking | Local rescue | Ranking rescue | Ambiguous |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10gs | vina / 8 | 0 | 0 | 0 | 0 | 0 | 0 | 8 | 0 | 2 | 0 |
| 10gs | fd-cpu / 4 | 0 | 0 | 0 | 0 | 0 | 10 | 0 | 0 | 0 | 0 |
| 10gs | fd-cpu / 16 | 0 | 0 | 0 | 0 | 0 | 10 | 0 | 0 | 0 | 0 |
| 10gs | fd-cuda / 4 | 1 | 1 | 0 | 0 | 0 | 9 | 0 | 0 | 0 | 0 |
| 10gs | fd-cuda / 16 | 1 | 1 | 0 | 0 | 0 | 8 | 0 | 0 | 1 | 0 |
| 1az8 | vina / 8 | 10 | 10 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 1az8 | fd-cpu / 4 | 3 | 3 | 0 | 0 | 0 | 7 | 0 | 0 | 0 | 0 |
| 1az8 | fd-cpu / 16 | 7 | 7 | 0 | 0 | 0 | 3 | 0 | 0 | 0 | 0 |
| 1az8 | fd-cuda / 4 | 2 | 2 | 0 | 0 | 0 | 8 | 0 | 0 | 0 | 0 |
| 1az8 | fd-cuda / 16 | 6 | 6 | 0 | 0 | 0 | 4 | 0 | 0 | 0 | 0 |
| 1c83 | vina / 8 | 9 | 9 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 0 |
| 1c83 | fd-cpu / 4 | 1 | 1 | 0 | 0 | 0 | 9 | 0 | 0 | 0 | 0 |
| 1c83 | fd-cpu / 16 | 2 | 2 | 0 | 0 | 0 | 8 | 0 | 0 | 0 | 0 |
| 1c83 | fd-cuda / 4 | 0 | 0 | 0 | 0 | 0 | 10 | 0 | 0 | 0 | 0 |
| 1c83 | fd-cuda / 16 | 2 | 2 | 0 | 0 | 0 | 8 | 0 | 0 | 0 | 0 |
| 1c86 | vina / 8 | 6 | 6 | 0 | 0 | 0 | 4 | 0 | 0 | 0 | 0 |
| 1c86 | fd-cpu / 4 | 0 | 0 | 0 | 0 | 0 | 10 | 0 | 0 | 0 | 0 |
| 1c86 | fd-cpu / 16 | 4 | 4 | 0 | 0 | 0 | 6 | 0 | 0 | 0 | 0 |
| 1c86 | fd-cuda / 4 | 0 | 0 | 0 | 0 | 0 | 10 | 0 | 0 | 0 | 0 |
| 1c86 | fd-cuda / 16 | 1 | 1 | 0 | 0 | 0 | 9 | 0 | 0 | 0 | 0 |
| 1elb | vina / 8 | 0 | 0 | 0 | 0 | 0 | 0 | 10 | 0 | 0 | 0 |
| 1elb | fd-cpu / 4 | 0 | 0 | 0 | 0 | 0 | 0 | 10 | 0 | 0 | 0 |
| 1elb | fd-cpu / 16 | 0 | 0 | 0 | 0 | 0 | 0 | 10 | 0 | 0 | 0 |
| 1elb | fd-cuda / 4 | 0 | 0 | 0 | 0 | 0 | 0 | 10 | 0 | 0 | 0 |
| 1elb | fd-cuda / 16 | 0 | 0 | 0 | 0 | 0 | 0 | 10 | 0 | 0 | 0 |
| 1epr | vina / 8 | 0 | 0 | 10 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 1epr | fd-cpu / 4 | 0 | 0 | 0 | 0 | 0 | 10 | 0 | 0 | 0 | 0 |
| 1epr | fd-cpu / 16 | 0 | 0 | 0 | 0 | 0 | 10 | 0 | 0 | 0 | 0 |
| 1epr | fd-cuda / 4 | 0 | 0 | 0 | 0 | 0 | 10 | 0 | 0 | 0 | 0 |
| 1epr | fd-cuda / 16 | 0 | 0 | 0 | 0 | 0 | 10 | 0 | 0 | 0 | 0 |
| 1etr | vina / 8 | 10 | 10 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 1etr | fd-cpu / 4 | 0 | 0 | 0 | 0 | 0 | 10 | 0 | 0 | 0 | 0 |
| 1etr | fd-cpu / 16 | 1 | 1 | 0 | 0 | 0 | 9 | 0 | 0 | 0 | 0 |
| 1etr | fd-cuda / 4 | 0 | 0 | 0 | 0 | 0 | 10 | 0 | 0 | 0 | 0 |
| 1etr | fd-cuda / 16 | 0 | 0 | 0 | 0 | 0 | 10 | 0 | 0 | 0 | 0 |
| 1h1p | vina / 8 | 0 | 0 | 0 | 0 | 0 | 0 | 10 | 0 | 0 | 0 |
| 1h1p | fd-cpu / 4 | 0 | 0 | 0 | 0 | 0 | 0 | 10 | 0 | 0 | 0 |
| 1h1p | fd-cpu / 16 | 0 | 0 | 0 | 0 | 0 | 0 | 10 | 0 | 0 | 0 |
| 1h1p | fd-cuda / 4 | 0 | 0 | 0 | 0 | 0 | 2 | 8 | 0 | 0 | 0 |
| 1h1p | fd-cuda / 16 | 0 | 0 | 0 | 0 | 0 | 0 | 10 | 0 | 0 | 0 |
| 1h1q | vina / 8 | 0 | 0 | 0 | 0 | 0 | 0 | 10 | 0 | 0 | 0 |
| 1h1q | fd-cpu / 4 | 0 | 0 | 0 | 0 | 0 | 0 | 10 | 0 | 0 | 0 |
| 1h1q | fd-cpu / 16 | 0 | 0 | 0 | 0 | 0 | 0 | 10 | 0 | 0 | 0 |
| 1h1q | fd-cuda / 4 | 0 | 0 | 0 | 0 | 0 | 0 | 10 | 0 | 0 | 0 |
| 1h1q | fd-cuda / 16 | 0 | 0 | 0 | 0 | 0 | 0 | 10 | 0 | 0 | 0 |
| 1hpx | vina / 8 | 0 | 0 | 6 | 0 | 0 | 0 | 4 | 0 | 0 | 0 |
| 1hpx | fd-cpu / 4 | 1 | 1 | 0 | 0 | 0 | 9 | 0 | 0 | 0 | 0 |
| 1hpx | fd-cpu / 16 | 1 | 1 | 0 | 0 | 0 | 8 | 1 | 0 | 0 | 0 |
| 1hpx | fd-cuda / 4 | 0 | 0 | 0 | 0 | 0 | 10 | 0 | 0 | 0 | 0 |
| 1hpx | fd-cuda / 16 | 1 | 1 | 0 | 0 | 0 | 9 | 0 | 0 | 0 | 0 |
| 1hsg | vina / 8 | 10 | 9 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 1hsg | fd-cpu / 4 | 0 | 0 | 0 | 0 | 0 | 10 | 0 | 0 | 0 | 0 |
| 1hsg | fd-cpu / 16 | 2 | 2 | 0 | 0 | 0 | 7 | 0 | 0 | 1 | 0 |
| 1hsg | fd-cuda / 4 | 1 | 1 | 0 | 0 | 0 | 9 | 0 | 0 | 0 | 0 |
| 1hsg | fd-cuda / 16 | 3 | 3 | 0 | 0 | 0 | 7 | 0 | 0 | 0 | 0 |
| 1if7 | vina / 8 | 0 | 0 | 0 | 0 | 0 | 0 | 10 | 0 | 0 | 0 |
| 1if7 | fd-cpu / 4 | 0 | 0 | 0 | 0 | 0 | 8 | 1 | 0 | 1 | 0 |
| 1if7 | fd-cpu / 16 | 0 | 0 | 0 | 0 | 0 | 4 | 5 | 0 | 0 | 1 |
| 1if7 | fd-cuda / 4 | 0 | 0 | 0 | 0 | 0 | 8 | 1 | 0 | 0 | 1 |
| 1if7 | fd-cuda / 16 | 1 | 1 | 0 | 0 | 0 | 3 | 4 | 0 | 0 | 2 |
| 1jla | vina / 8 | 10 | 10 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 1jla | fd-cpu / 4 | 4 | 4 | 0 | 0 | 0 | 6 | 0 | 0 | 0 | 0 |
| 1jla | fd-cpu / 16 | 9 | 9 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 0 |
| 1jla | fd-cuda / 4 | 1 | 1 | 0 | 0 | 0 | 9 | 0 | 0 | 0 | 0 |
| 1jla | fd-cuda / 16 | 8 | 8 | 0 | 0 | 0 | 1 | 0 | 0 | 1 | 0 |
| 1k1i | vina / 8 | 1 | 1 | 0 | 0 | 0 | 0 | 9 | 0 | 0 | 0 |
| 1k1i | fd-cpu / 4 | 0 | 0 | 0 | 0 | 0 | 10 | 0 | 0 | 0 | 0 |
| 1k1i | fd-cpu / 16 | 0 | 0 | 0 | 0 | 0 | 9 | 0 | 0 | 0 | 1 |
| 1k1i | fd-cuda / 4 | 0 | 0 | 0 | 0 | 0 | 10 | 0 | 0 | 0 | 0 |
| 1k1i | fd-cuda / 16 | 0 | 0 | 0 | 0 | 0 | 8 | 2 | 0 | 0 | 0 |
| 1ppc | vina / 8 | 8 | 8 | 0 | 0 | 0 | 0 | 1 | 0 | 1 | 0 |
| 1ppc | fd-cpu / 4 | 2 | 2 | 0 | 0 | 0 | 8 | 0 | 0 | 0 | 0 |
| 1ppc | fd-cpu / 16 | 2 | 2 | 0 | 0 | 0 | 8 | 0 | 0 | 0 | 0 |
| 1ppc | fd-cuda / 4 | 0 | 0 | 0 | 0 | 0 | 10 | 0 | 0 | 0 | 0 |
| 1ppc | fd-cuda / 16 | 1 | 1 | 0 | 0 | 0 | 9 | 0 | 0 | 0 | 0 |
| 1stp | vina / 8 | 10 | 10 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 1stp | fd-cpu / 4 | 6 | 6 | 0 | 0 | 0 | 4 | 0 | 0 | 0 | 0 |
| 1stp | fd-cpu / 16 | 9 | 9 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 0 |
| 1stp | fd-cuda / 4 | 5 | 5 | 0 | 0 | 0 | 5 | 0 | 0 | 0 | 0 |
| 1stp | fd-cuda / 16 | 8 | 8 | 0 | 0 | 0 | 1 | 0 | 0 | 1 | 0 |
| 1t5z | vina / 8 | 10 | 10 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 1t5z | fd-cpu / 4 | 9 | 9 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 0 |
| 1t5z | fd-cpu / 16 | 10 | 10 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 1t5z | fd-cuda / 4 | 8 | 8 | 0 | 0 | 0 | 2 | 0 | 0 | 0 | 0 |
| 1t5z | fd-cuda / 16 | 10 | 10 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 1tlp | vina / 8 | 1 | 1 | 0 | 0 | 0 | 0 | 9 | 0 | 0 | 0 |
| 1tlp | fd-cpu / 4 | 0 | 0 | 0 | 0 | 0 | 10 | 0 | 0 | 0 | 0 |
| 1tlp | fd-cpu / 16 | 0 | 0 | 0 | 0 | 0 | 9 | 0 | 0 | 0 | 1 |
| 1tlp | fd-cuda / 4 | 0 | 0 | 0 | 0 | 0 | 10 | 0 | 0 | 0 | 0 |
| 1tlp | fd-cuda / 16 | 0 | 0 | 0 | 0 | 0 | 7 | 1 | 0 | 0 | 2 |
| 1v0p | vina / 8 | 0 | 0 | 0 | 0 | 0 | 0 | 10 | 0 | 0 | 0 |
| 1v0p | fd-cpu / 4 | 1 | 1 | 0 | 0 | 0 | 4 | 5 | 0 | 0 | 0 |
| 1v0p | fd-cpu / 16 | 0 | 0 | 0 | 0 | 0 | 2 | 7 | 0 | 1 | 0 |
| 1v0p | fd-cuda / 4 | 1 | 1 | 0 | 0 | 0 | 8 | 1 | 0 | 0 | 0 |
| 1v0p | fd-cuda / 16 | 1 | 1 | 0 | 0 | 0 | 2 | 7 | 0 | 0 | 0 |
| 1x7j | vina / 8 | 10 | 10 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 1x7j | fd-cpu / 4 | 7 | 7 | 0 | 0 | 0 | 1 | 0 | 0 | 2 | 0 |
| 1x7j | fd-cpu / 16 | 10 | 10 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 1x7j | fd-cuda / 4 | 8 | 8 | 0 | 0 | 0 | 2 | 0 | 0 | 0 | 0 |
| 1x7j | fd-cuda / 16 | 10 | 10 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 1xow | vina / 8 | 10 | 10 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 1xow | fd-cpu / 4 | 7 | 7 | 0 | 0 | 0 | 3 | 0 | 0 | 0 | 0 |
| 1xow | fd-cpu / 16 | 10 | 10 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 1xow | fd-cuda / 4 | 9 | 9 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 0 |
| 1xow | fd-cuda / 16 | 10 | 10 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 2p16 | vina / 8 | 9 | 9 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 0 |
| 2p16 | fd-cpu / 4 | 0 | 0 | 0 | 0 | 0 | 10 | 0 | 0 | 0 | 0 |
| 2p16 | fd-cpu / 16 | 4 | 4 | 0 | 0 | 0 | 6 | 0 | 0 | 0 | 0 |
| 2p16 | fd-cuda / 4 | 4 | 4 | 0 | 0 | 0 | 6 | 0 | 0 | 0 | 0 |
| 2p16 | fd-cuda / 16 | 7 | 7 | 0 | 0 | 0 | 2 | 0 | 0 | 0 | 1 |
| 3ptb | vina / 8 | 10 | 10 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 3ptb | fd-cpu / 4 | 5 | 5 | 0 | 0 | 0 | 5 | 0 | 0 | 0 | 0 |
| 3ptb | fd-cpu / 16 | 8 | 8 | 0 | 0 | 0 | 2 | 0 | 0 | 0 | 0 |
| 3ptb | fd-cuda / 4 | 3 | 3 | 0 | 0 | 0 | 6 | 0 | 0 | 0 | 1 |
| 3ptb | fd-cuda / 16 | 8 | 8 | 0 | 0 | 0 | 2 | 0 | 0 | 0 | 0 |
| 4er1 | vina / 8 | 0 | 0 | 10 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 4er1 | fd-cpu / 4 | 0 | 0 | 0 | 0 | 0 | 9 | 0 | 0 | 0 | 1 |
| 4er1 | fd-cpu / 16 | 0 | 0 | 0 | 0 | 0 | 8 | 0 | 0 | 0 | 2 |
| 4er1 | fd-cuda / 4 | 0 | 0 | 0 | 0 | 0 | 10 | 0 | 0 | 0 | 0 |
| 4er1 | fd-cuda / 16 | 0 | 0 | 0 | 0 | 0 | 10 | 0 | 0 | 0 | 0 |

## Shared objective gaps

The gap is the lowest-objective returned endpoint minus the minimized crystal objective in kcal/mol. The gap comparison requires the winning endpoint and the crystal endpoint to both be feasible. Original archive matching is a separate restriction on pose identity. Negative and positive values remain available even when the categorical result is a rescue or tie.

| Arm | Included endpoints | Count | Min | Median | P90 | Max |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| vina / 8 | All prospective signed gaps | 90 | -3.3882 | -1.1084 | -0.1738 | 3.5399 |
| vina / 8 | Archive-exact signed gaps | 90 | -3.3882 | -1.1084 | -0.1738 | 3.5399 |
| vina / 8 | Search-consistent gaps | 6 | 2.4307 | 2.5950 | 3.5399 | 3.5399 |
| fd-cpu / 4 | All prospective signed gaps | 193 | -2.7163 | 2.5591 | 5.0798 | 8.2526 |
| fd-cpu / 4 | Archive-exact signed gaps | 193 | -2.7163 | 2.5591 | 5.0798 | 8.2526 |
| fd-cpu / 4 | Search-consistent gaps | 154 | 0.0588 | 2.9825 | 5.3571 | 8.2526 |
| fd-cpu / 16 | All prospective signed gaps | 159 | -2.7163 | 1.5682 | 3.5605 | 4.9933 |
| fd-cpu / 16 | Archive-exact signed gaps | 159 | -2.7163 | 1.5682 | 3.5605 | 4.9933 |
| fd-cpu / 16 | Search-consistent gaps | 111 | 0.0588 | 2.4821 | 3.6764 | 4.9933 |
| fd-cuda / 4 | All prospective signed gaps | 196 | -2.5090 | 2.7106 | 5.0167 | 7.9927 |
| fd-cuda / 4 | Archive-exact signed gaps | 196 | -2.5090 | 2.7106 | 5.0167 | 7.9927 |
| fd-cuda / 4 | Search-consistent gaps | 165 | 0.1539 | 3.1527 | 5.1709 | 7.9927 |
| fd-cuda / 16 | All prospective signed gaps | 160 | -2.8574 | 1.6068 | 3.3215 | 5.0167 |
| fd-cuda / 16 | Archive-exact signed gaps | 160 | -2.8574 | 1.6068 | 3.3215 | 5.0167 |
| fd-cuda / 16 | Search-consistent gaps | 110 | 0.0504 | 2.5088 | 3.3988 | 5.0167 |

## Paired outcomes at four and sixteen FerrumDock starts

Every target/seed pair remains in the transition tables. The CPU-to-CUDA rows pair identical nominal start counts and optimizer controls. Equal seed labels identify paired cases. Trajectories, realized evaluations and hardware time can vary by engine. Vina exhaustiveness and FerrumDock start count describe engine-specific settings.

| Comparison | First-setting outcome | Second hit | Second miss | Second failure |
| --- | --- | ---: | ---: | ---: |
| fd-cpu 4 → 16 | hit | 45 | 1 | 0 |
| fd-cpu 4 → 16 | miss | 34 | 160 | 0 |
| fd-cpu 4 → 16 | failure | 0 | 0 | 0 |
| fd-cuda 4 → 16 | hit | 42 | 1 | 0 |
| fd-cuda 4 → 16 | miss | 36 | 161 | 0 |
| fd-cuda 4 → 16 | failure | 0 | 0 | 0 |
| CPU → CUDA at 4 | hit | 29 | 17 | 0 |
| CPU → CUDA at 4 | miss | 14 | 180 | 0 |
| CPU → CUDA at 4 | failure | 0 | 0 | 0 |
| CPU → CUDA at 16 | hit | 61 | 18 | 0 |
| CPU → CUDA at 16 | miss | 17 | 144 | 0 |
| CPU → CUDA at 16 | failure | 0 | 0 | 0 |

| Engine | Hit-count change (16 minus 4) | Percentage-point change [95% CI] |
| --- | ---: | ---: |
| fd-cpu | +33 | +13.8 [+7.1, +20.8] |
| fd-cuda | +35 | +14.6 [+7.9, +22.5] |

Gap changes below use repeated top-1 misses with exact archived heavy-coordinate identity at both start counts, the same objective fingerprint, feasible endpoints and a minimized crystal that stays within 2 Å. The miss groups differ as hits change. These gap distributions describe selected repeated misses. The budget needed to match Vina remains unmeasured.

| Engine | Repeated misses | Exact shared endpoint pairs | Gap shrank | Gap unchanged | Gap widened |
| --- | ---: | ---: | ---: | ---: | ---: |
| fd-cpu | 160 | 158 | 94 | 59 | 5 |
| fd-cuda | 161 | 159 | 130 | 29 | 0 |

| Engine | Exact repeated-miss gap | Count | Min | Median | P90 | Max |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| fd-cpu | 4 starts | 158 | -2.7163 | 2.2372 | 5.0315 | 8.2526 |
| fd-cpu | 16 starts | 158 | -2.7163 | 1.5758 | 3.5605 | 4.9933 |
| fd-cpu | 16 minus 4 | 158 | -8.6445 | -0.2911 | 0.0000 | 0.2746 |
| fd-cuda | 4 starts | 159 | -2.5090 | 2.5079 | 4.8661 | 7.9927 |
| fd-cuda | 16 starts | 159 | -2.8574 | 1.6247 | 3.3265 | 5.0167 |
| fd-cuda | 16 minus 4 | 159 | -4.9537 | -0.7779 | 0.0000 | 0.0000 |

The earlier #150 result used 5 selected CPU sentinel pairs and gave a median gap change of -0.3197 kcal/mol. [Paired sentinel evidence](../search_vs_scoring_diagnostic_2026-12-09/RESULTS.md#objective-gaps-in-the-exact-subset)

## Reproduction and receipts

Use the pinned historical build and frozen prepared panel. Generate the 48 Vina shards with the included planner, then lint the build, dock and probe scripts with `oms slurm-lint`. The docking arrays used one bound CPU per worker. CUDA used one RTX 5070 Ti per active shard. Probes depended on completion of their docking arms. The environment records worker CPU allocation, runtime hashes and Slurm accounting for every stage. [Historical build](../search_vs_scoring_diagnostic_2026-12-09/build.sbatch) · [Shard planner](plan.py) · [Docking arrays](dock.sbatch) · [CPU probes](probe.sbatch) · [Four-start companion arrays](companion.sbatch) · [Environment](environment.json)

Collect the stage evidence using `collect_environment.py` with the build receipt and each completed array’s ID and task count. The ranked coordinates and raw receipts are retained in a private bundle whose digest is recorded in the environment. The tracked archives contain scalar measurements and hashes. Use the private common worker root and frozen prepared panel path for the scalar analysis.

```sh
DIAG=benchmarks/results/search_vs_scoring_full_2026-12-09
OUT=$(mktemp -d target/search-vs-scoring-full/analysis.XXXXXX)
PYTHONDONTWRITEBYTECODE=1 python3 "$DIAG/analyze.py" --receipts "$PRIVATE" --low-receipts "$PRIVATE_FOUR" --panel-root "$PANEL" --out-dir "$OUT"
```

Pass `--vina-recovery` with the separate recovery root and `--vina-recovery-retry` with the isolated retry root to reproduce the supplemental table. [Recovery array](recover-vina.sbatch)

[Attempt archive](attempts.jsonl.xz) · [Crystal probes](crystal_baselines.jsonl.xz) · [Environment collector](collect_environment.py) · [Checksums](SHA256SUMS)

Original comparator scalar archive SHA-256 values

- `measure-cpu/runs.jsonl.xz` `80788a0d54b360b19327e7273037eb94a2e28db2766d1ce140174ccd2ef947a7`
- `measure-cuda/runs.jsonl.xz` `91d691d072dfe6bcca61dda89538571187175d24c8844758952b04a074cf269a`
