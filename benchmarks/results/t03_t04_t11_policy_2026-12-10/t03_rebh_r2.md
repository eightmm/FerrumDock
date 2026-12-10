# MC / Steric RE-BH no swap / Steric RE-BH swap CPU search comparison

Validated **360 / 360 planned runs**, 24 structures, 5 seeds, 1 repetitions.

Source revision: 3113e0b. Harness SHA-256: 73595a3e9b475081419a87c93ff4df752a26fdc554e1cb126bdf239fc78cd1c3.

Quality repetition policy: one verified deterministic outcome per complex/seed/budget/arm.

Time entries are medians across complex/seed units after taking each unit's median over repetitions. Success denominators include every planned quality observation; errors and incomplete initialization count as failures.

## 393216 joint-evaluation cap

### Common output policy

| Arm | Seed units | Direct top-1 / top-K ≤2 Å | Graph top-1 / top-K ≤2 Å | Graph + limited validity top-1 / top-K | Search / search + selection ms | Mean actual calls / cap |
| --- | ---: | --- | --- | --- | ---: | ---: |
| MC | 120 | 59/120 (49.2%) / 76/120 (63.3%) | 59/120 (49.2%) / 77/120 (64.2%) | 59/120 (49.2%) / 77/120 (64.2%) | 5357.127 / 5357.882 | 385672.3 / 393216 |
| Steric RE-BH no swap | 120 | 64/120 (53.3%) / 84/120 (70.0%) | 67/120 (55.8%) / 89/120 (74.2%) | 67/120 (55.8%) / 89/120 (74.2%) | 5798.801 / 5799.021 | 391100.5 / 393216 |
| Steric RE-BH swap | 120 | 63/120 (52.5%) / 78/120 (65.0%) | 63/120 (52.5%) / 82/120 (68.3%) | 63/120 (52.5%) / 82/120 (68.3%) | 6027.104 / 6027.363 | 391189.5 / 393216 |

### Native output and failures

| Arm | Native graph top-1 / top-K ≤2 Å | Native graph + limited validity top-1 / top-K | Terminal status counts (all repetitions) | Local errors (incl. deadline) / backend errors |
| --- | --- | --- | --- | ---: |
| MC | 59/120 (49.2%) / 77/120 (64.2%) | 59/120 (49.2%) / 77/120 (64.2%) | ok: 120 | 0 / 0 |
| Steric RE-BH no swap | 67/120 (55.8%) / 89/120 (74.2%) | 67/120 (55.8%) / 89/120 (74.2%) | ok: 120 | 0 / 0 |
| Steric RE-BH swap | 63/120 (52.5%) / 82/120 (68.3%) | 63/120 (52.5%) / 82/120 (68.3%) | ok: 120 | 0 / 0 |

| Arm | Median distinct basins | First improvement runs | Median first improvement ms | Median stagnation calls | Exchange accepts / attempts through return | Round trips through return | Accepts / attempts before fatal errors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MC | 511.5 | 120/120 | 20.041 | 34546.0 | — | — | — |
| Steric RE-BH no swap | 231.5 | 114/120 | 24.251 | 57759.0 | 0 / 0 | 0 | — |
| Steric RE-BH swap | 234.5 | 114/120 | 23.493 | 58615.5 | 12193 / 15891 | 1430 | — |

| Arm | Mean search calls | Mean cross calls | Mean reference calls | Qualified soft promotions | Median search/controller ms | Median reference stage ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MC | 334234.0 | 0.0 | 51438.3 | 0 | 4678.497 | 702.492 |
| Steric RE-BH no swap | 334234.0 | 0.0 | 56866.5 | 52343 | 4997.405 | 812.111 |
| Steric RE-BH swap | 334234.0 | 264.9 | 56955.5 | 52585 | 5114.638 | 803.804 |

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
- The steric comparison reserves 15% of the joint-call cap for hard refinement on every arm. The optional time deadline covers both stages and can leave reserved work unused.
- Basin counts use objective-ordered greedy clustering over the entire captured pool and depend on the retained-graph RMSD threshold. The audit checks count bounds against the saved common output.
- Reference diagnostics describe observed progress, including partial runs. Times and basin summaries include timing repeats. Exchange totals use the quality observations for each budget mode.
- Exchange counters collected before a fatal error remain available in a separate subtotal. The failed run remains in the quality denominator.
