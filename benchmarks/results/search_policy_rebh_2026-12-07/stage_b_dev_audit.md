# MC / LGA / CSA / RE-BH no swap / RE-BH swap CPU search comparison

Validated **2400 / 2400 planned runs**, 24 structures, 20 seeds, 1 repetitions.

Source revision: fd7fed5e0071cce2c9dba4f98e644cae312e28f7. Harness SHA-256: ffe9b7beccdbd8007f34505aec68513de8333228a9e732cb17b2af7ffb3d2ef6.

Quality repetition policy: one verified deterministic outcome per complex/seed/budget/arm.

Time entries are medians across complex/seed units after taking each unit's median over repetitions. Success denominators include every planned quality observation; errors and incomplete initialization count as failures.

## 32768 joint-evaluation cap

### Common output policy

| Arm | Seed units | Direct top-1 / top-K ≤2 Å | Graph top-1 / top-K ≤2 Å | Graph + limited validity top-1 / top-K | Search / search + selection ms | Mean actual calls / cap |
| --- | ---: | --- | --- | --- | ---: | ---: |
| MC | 480 | 161/480 (33.5%) / 183/480 (38.1%) | 163/480 (34.0%) / 188/480 (39.2%) | 163/480 (34.0%) / 188/480 (39.2%) | 1069.916 / 1070.076 | 32763.7 / 32768 |
| LGA | 480 | 158/480 (32.9%) / 204/480 (42.5%) | 160/480 (33.3%) / 207/480 (43.1%) | 160/480 (33.3%) / 207/480 (43.1%) | 1208.983 / 1209.133 | 32768.0 / 32768 |
| CSA | 480 | 166/480 (34.6%) / 197/480 (41.0%) | 168/480 (35.0%) / 203/480 (42.3%) | 168/480 (35.0%) / 203/480 (42.3%) | 1049.187 / 1049.303 | 32768.0 / 32768 |
| RE-BH no swap | 480 | 161/480 (33.5%) / 188/480 (39.2%) | 161/480 (33.5%) / 192/480 (40.0%) | 161/480 (33.5%) / 192/480 (40.0%) | 1080.805 / 1080.969 | 32763.7 / 32768 |
| RE-BH swap | 480 | 158/480 (32.9%) / 187/480 (39.0%) | 159/480 (33.1%) / 191/480 (39.8%) | 159/480 (33.1%) / 191/480 (39.8%) | 1018.265 / 1018.364 | 32763.7 / 32768 |

### Native output and failures

| Arm | Native graph top-1 / top-K ≤2 Å | Native graph + limited validity top-1 / top-K | Terminal status counts (all repetitions) | Local errors (incl. deadline) / backend errors |
| --- | --- | --- | --- | ---: |
| MC | 163/480 (34.0%) / 188/480 (39.2%) | 163/480 (34.0%) / 188/480 (39.2%) | ok: 480 | 0 / 0 |
| LGA | 160/480 (33.3%) / 207/480 (43.1%) | 160/480 (33.3%) / 207/480 (43.1%) | ok: 480 | 0 / 0 |
| CSA | 168/480 (35.0%) / 201/480 (41.9%) | 168/480 (35.0%) / 201/480 (41.9%) | ok: 480 | 0 / 0 |
| RE-BH no swap | 161/480 (33.5%) / 192/480 (40.0%) | 161/480 (33.5%) / 192/480 (40.0%) | ok: 480 | 0 / 0 |
| RE-BH swap | 159/480 (33.1%) / 191/480 (39.8%) | 159/480 (33.1%) / 191/480 (39.8%) | ok: 480 | 0 / 0 |

| Arm | Median distinct basins | First improvement runs | Median first improvement ms | Median stagnation calls | Exchange accepts / attempts through return | Round trips through return | Accepts / attempts before fatal errors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MC | 139.5 | 480/480 | 25.392 | 8753.5 | — | — | — |
| LGA | 125 | 480/480 | 22.773 | 3048.5 | — | — | — |
| CSA | 105 | 480/480 | 18.165 | 6078.0 | — | — | — |
| RE-BH no swap | 140.5 | 480/480 | 24.527 | 9559.0 | 0 / 0 | 0 | — |
| RE-BH swap | 142 | 480/480 | 25.465 | 9354.0 | 4111 / 5480 | 0 | — |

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
