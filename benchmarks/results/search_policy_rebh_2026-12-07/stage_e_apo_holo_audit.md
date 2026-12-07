# MC / LGA / CSA / RE-BH no swap / RE-BH swap CPU search comparison

Validated **450 / 450 planned runs**, 3 structures, 30 seeds, 1 repetitions.

Source revision: fd7fed5e0071cce2c9dba4f98e644cae312e28f7. Harness SHA-256: ffe9b7beccdbd8007f34505aec68513de8333228a9e732cb17b2af7ffb3d2ef6.

Quality repetition policy: one verified deterministic outcome per complex/seed/budget/arm.

Time entries are medians across complex/seed units after taking each unit's median over repetitions. Success denominators include every planned quality observation; errors and incomplete initialization count as failures.

## 32768 joint-evaluation cap

### Common output policy

| Arm | Seed units | Direct top-1 / top-K ≤2 Å | Graph top-1 / top-K ≤2 Å | Graph + limited validity top-1 / top-K | Search / search + selection ms | Mean actual calls / cap |
| --- | ---: | --- | --- | --- | ---: | ---: |
| MC | 90 | 30/90 (33.3%) / 37/90 (41.1%) | 30/90 (33.3%) / 39/90 (43.3%) | 30/90 (33.3%) / 39/90 (43.3%) | 242.563 / 242.621 | 32768.0 / 32768 |
| LGA | 90 | 26/90 (28.9%) / 37/90 (41.1%) | 26/90 (28.9%) / 39/90 (43.3%) | 26/90 (28.9%) / 39/90 (43.3%) | 379.274 / 379.380 | 32768.0 / 32768 |
| CSA | 90 | 30/90 (33.3%) / 36/90 (40.0%) | 30/90 (33.3%) / 38/90 (42.2%) | 30/90 (33.3%) / 38/90 (42.2%) | 237.778 / 237.907 | 32768.0 / 32768 |
| RE-BH no swap | 90 | 30/90 (33.3%) / 34/90 (37.8%) | 30/90 (33.3%) / 35/90 (38.9%) | 30/90 (33.3%) / 35/90 (38.9%) | 243.113 / 243.160 | 32768.0 / 32768 |
| RE-BH swap | 90 | 29/90 (32.2%) / 31/90 (34.4%) | 30/90 (33.3%) / 34/90 (37.8%) | 30/90 (33.3%) / 34/90 (37.8%) | 243.054 / 243.114 | 32768.0 / 32768 |

### Native output and failures

| Arm | Native graph top-1 / top-K ≤2 Å | Native graph + limited validity top-1 / top-K | Terminal status counts (all repetitions) | Local errors (incl. deadline) / backend errors |
| --- | --- | --- | --- | ---: |
| MC | 30/90 (33.3%) / 39/90 (43.3%) | 30/90 (33.3%) / 39/90 (43.3%) | ok: 90 | 0 / 0 |
| LGA | 26/90 (28.9%) / 38/90 (42.2%) | 26/90 (28.9%) / 38/90 (42.2%) | ok: 90 | 0 / 0 |
| CSA | 30/90 (33.3%) / 37/90 (41.1%) | 30/90 (33.3%) / 37/90 (41.1%) | ok: 90 | 0 / 0 |
| RE-BH no swap | 30/90 (33.3%) / 35/90 (38.9%) | 30/90 (33.3%) / 35/90 (38.9%) | ok: 90 | 0 / 0 |
| RE-BH swap | 30/90 (33.3%) / 35/90 (38.9%) | 30/90 (33.3%) / 35/90 (38.9%) | ok: 90 | 0 / 0 |

| Arm | Median distinct basins | First improvement runs | Median first improvement ms | Median stagnation calls | Exchange accepts / attempts through return | Round trips through return | Accepts / attempts before fatal errors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MC | 162 | 90/90 | 8.611 | 10046.5 | — | — | — |
| LGA | 151.5 | 90/90 | 8.661 | 2270.0 | — | — | — |
| CSA | 128 | 90/90 | 7.758 | 4968.0 | — | — | — |
| RE-BH no swap | 168.5 | 90/90 | 8.614 | 10199.0 | 0 / 0 | 0 | — |
| RE-BH swap | 164 | 90/90 | 8.586 | 9134.0 | 752 / 990 | 0 | — |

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
