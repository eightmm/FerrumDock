# MC / LGA / CSA / RE-BH no swap / RE-BH swap CPU search comparison

Validated **12300 / 12300 planned runs**, 82 structures, 30 seeds, 1 repetitions.

Source revision: fd7fed5e0071cce2c9dba4f98e644cae312e28f7. Harness SHA-256: ffe9b7beccdbd8007f34505aec68513de8333228a9e732cb17b2af7ffb3d2ef6.

Quality repetition policy: one verified deterministic outcome per complex/seed/budget/arm.

Time entries are medians across complex/seed units after taking each unit's median over repetitions. Success denominators include every planned quality observation; errors and incomplete initialization count as failures.

## 32768 joint-evaluation cap

### Common output policy

| Arm | Seed units | Direct top-1 / top-K ≤2 Å | Graph top-1 / top-K ≤2 Å | Graph + limited validity top-1 / top-K | Search / search + selection ms | Mean actual calls / cap |
| --- | ---: | --- | --- | --- | ---: | ---: |
| MC | 2460 | 809/2460 (32.9%) / 1115/2460 (45.3%) | 898/2460 (36.5%) / 1248/2460 (50.7%) | 898/2460 (36.5%) / 1248/2460 (50.7%) | 226.366 / 226.488 | 32764.7 / 32768 |
| LGA | 2460 | 781/2460 (31.7%) / 1147/2460 (46.6%) | 854/2460 (34.7%) / 1265/2460 (51.4%) | 854/2460 (34.7%) / 1265/2460 (51.4%) | 339.514 / 339.637 | 32768.0 / 32768 |
| CSA | 2460 | 826/2460 (33.6%) / 1157/2460 (47.0%) | 897/2460 (36.5%) / 1268/2460 (51.5%) | 897/2460 (36.5%) / 1268/2460 (51.5%) | 223.435 / 223.578 | 32768.0 / 32768 |
| RE-BH no swap | 2460 | 787/2460 (32.0%) / 1086/2460 (44.1%) | 874/2460 (35.5%) / 1212/2460 (49.3%) | 874/2460 (35.5%) / 1212/2460 (49.3%) | 226.435 / 226.573 | 32764.7 / 32768 |
| RE-BH swap | 2460 | 782/2460 (31.8%) / 1081/2460 (43.9%) | 860/2460 (35.0%) / 1210/2460 (49.2%) | 860/2460 (35.0%) / 1210/2460 (49.2%) | 227.283 / 227.393 | 32764.7 / 32768 |

### Native output and failures

| Arm | Native graph top-1 / top-K ≤2 Å | Native graph + limited validity top-1 / top-K | Terminal status counts (all repetitions) | Local errors (incl. deadline) / backend errors |
| --- | --- | --- | --- | ---: |
| MC | 898/2460 (36.5%) / 1247/2460 (50.7%) | 898/2460 (36.5%) / 1247/2460 (50.7%) | ok: 2460 | 0 / 0 |
| LGA | 854/2460 (34.7%) / 1259/2460 (51.2%) | 854/2460 (34.7%) / 1259/2460 (51.2%) | ok: 2460 | 0 / 0 |
| CSA | 897/2460 (36.5%) / 1241/2460 (50.4%) | 897/2460 (36.5%) / 1241/2460 (50.4%) | ok: 2460 | 0 / 0 |
| RE-BH no swap | 874/2460 (35.5%) / 1210/2460 (49.2%) | 874/2460 (35.5%) / 1210/2460 (49.2%) | ok: 2460 | 0 / 0 |
| RE-BH swap | 860/2460 (35.0%) / 1207/2460 (49.1%) | 860/2460 (35.0%) / 1207/2460 (49.1%) | ok: 2460 | 0 / 0 |

| Arm | Median distinct basins | First improvement runs | Median first improvement ms | Median stagnation calls | Exchange accepts / attempts through return | Round trips through return | Accepts / attempts before fatal errors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MC | 125 | 2456/2460 | 10.625 | 9113.5 | — | — | — |
| LGA | 99 | 2460/2460 | 9.519 | 2967.0 | — | — | — |
| CSA | 91 | 2458/2460 | 8.341 | 6499.5 | — | — | — |
| RE-BH no swap | 127 | 2457/2460 | 10.688 | 9812.5 | 0 / 0 | 0 | — |
| RE-BH swap | 127 | 2457/2460 | 10.671 | 8866.5 | 20977 / 28006 | 0 | — |

## Interpretation limits

- Equal-evaluation mode matches configured hard caps, not necessarily actual calls, wall time or achieved quality; actual usage is reported.
- Search-time mode matches search deadlines with a separate hard evaluation safety cap; boundary checks and native finalization can overshoot. Common output selection, metrics, setup and output I/O are outside that deadline.
- Timing repetitions in equal-evaluation mode are collapsed only after identical outcomes, poses and accounting are verified. Deadline repetitions may change outcomes and are repeated observations of the same complex/seed, not independent structures.
- All planned runs remain in success denominators. Search errors and initialization-deadline failures count as unsuccessful; observed partial candidates and their metrics are reported separately without hiding failures.
- RMSD is recomputed from serialized retained heavy-atom coordinates in the receptor frame without alignment. Input hashes and cohort hashes bind the declared prepared fixtures; this audit does not independently establish chemical correctness or external dataset provenance.
- Retained-graph permutations are audited as bijections and used as emitted; the artifact lacks a complete stereochemical graph proof. Direct RMSD is reported alongside graph RMSD, and truncated automorphism sets are disclosed.
- Limited geometry checks are the harness's retained-atom bond/overlap/box checks, not PoseBusters or complete chemical/stereochemical validation. This script checks their consistency, not all chemistry from first principles.
- Common selection uses every captured eligible local outcome; native selection preserves each policy's retention. These are untuned complete MC/LGA/CSA policies, not isolated proposal operators.
- Reported Vina scores have output-specific intramolecular references; cross-arm energy summaries use the search objective rather than treating reported-score offsets as identical.
- Prepared CPU grid/search measurements exclude raw preparation, process startup and output I/O. Shared-setup amortization is experiment-specific; standalone prepared time is an estimate, not end-to-end measured latency. No GPU conclusion follows.
- Small fixture and seed counts support descriptive pilot comparisons only; no optimizer promotion, general docking winner or independent timing-repeat confidence interval is inferred.
- The replica comparison is search-only. The proposed common final reference-refinement reserve is absent.
- Basin counts use objective-ordered greedy clustering over the entire captured pool and depend on the retained-graph RMSD threshold. The audit checks count bounds against the saved common output.
- Reference diagnostics describe observed progress, including partial runs. Times and basin summaries include timing repeats. Exchange totals use the quality observations for each budget mode.
- Exchange counters collected before a fatal error remain available in a separate subtotal. The failed run remains in the quality denominator.
