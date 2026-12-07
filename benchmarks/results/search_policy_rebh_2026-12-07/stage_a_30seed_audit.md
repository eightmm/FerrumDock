# MC / LGA / CSA / RE-BH no swap / RE-BH swap CPU search comparison

Validated **600 / 600 planned runs**, 4 structures, 30 seeds, 1 repetitions.

Source revision: fd7fed5e0071cce2c9dba4f98e644cae312e28f7. Harness SHA-256: ffe9b7beccdbd8007f34505aec68513de8333228a9e732cb17b2af7ffb3d2ef6.

Quality repetition policy: one verified deterministic outcome per complex/seed/budget/arm.

Time entries are medians across complex/seed units after taking each unit's median over repetitions. Success denominators include every planned quality observation; errors and incomplete initialization count as failures.

## 32768 joint-evaluation cap

### Common output policy

| Arm | Seed units | Direct top-1 / top-K ≤2 Å | Graph top-1 / top-K ≤2 Å | Graph + limited validity top-1 / top-K | Search / search + selection ms | Mean actual calls / cap |
| --- | ---: | --- | --- | --- | ---: | ---: |
| MC | 120 | 62/120 (51.7%) / 66/120 (55.0%) | 63/120 (52.5%) / 69/120 (57.5%) | 63/120 (52.5%) / 69/120 (57.5%) | 396.714 / 396.761 | 32768.0 / 32768 |
| LGA | 120 | 61/120 (50.8%) / 74/120 (61.7%) | 61/120 (50.8%) / 75/120 (62.5%) | 61/120 (50.8%) / 75/120 (62.5%) | 500.694 / 500.784 | 32768.0 / 32768 |
| CSA | 120 | 66/120 (55.0%) / 73/120 (60.8%) | 68/120 (56.7%) / 76/120 (63.3%) | 68/120 (56.7%) / 76/120 (63.3%) | 374.311 / 374.414 | 32768.0 / 32768 |
| RE-BH no swap | 120 | 61/120 (50.8%) / 66/120 (55.0%) | 61/120 (50.8%) / 66/120 (55.0%) | 61/120 (50.8%) / 66/120 (55.0%) | 391.873 / 391.930 | 32768.0 / 32768 |
| RE-BH swap | 120 | 60/120 (50.0%) / 67/120 (55.8%) | 60/120 (50.0%) / 67/120 (55.8%) | 60/120 (50.0%) / 67/120 (55.8%) | 391.420 / 391.477 | 32768.0 / 32768 |

### Native output and failures

| Arm | Native graph top-1 / top-K ≤2 Å | Native graph + limited validity top-1 / top-K | Terminal status counts (all repetitions) | Local errors (incl. deadline) / backend errors |
| --- | --- | --- | --- | ---: |
| MC | 63/120 (52.5%) / 69/120 (57.5%) | 63/120 (52.5%) / 69/120 (57.5%) | ok: 120 | 0 / 0 |
| LGA | 61/120 (50.8%) / 75/120 (62.5%) | 61/120 (50.8%) / 75/120 (62.5%) | ok: 120 | 0 / 0 |
| CSA | 68/120 (56.7%) / 74/120 (61.7%) | 68/120 (56.7%) / 74/120 (61.7%) | ok: 120 | 0 / 0 |
| RE-BH no swap | 61/120 (50.8%) / 66/120 (55.0%) | 61/120 (50.8%) / 66/120 (55.0%) | ok: 120 | 0 / 0 |
| RE-BH swap | 60/120 (50.0%) / 67/120 (55.8%) | 60/120 (50.0%) / 67/120 (55.8%) | ok: 120 | 0 / 0 |

| Arm | Median distinct basins | First improvement runs | Median first improvement ms | Median stagnation calls | Exchange accepts / attempts through return | Round trips through return | Accepts / attempts before fatal errors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MC | 134.5 | 120/120 | 13.304 | 9269.0 | — | — | — |
| LGA | 123 | 120/120 | 14.052 | 2905.5 | — | — | — |
| CSA | 100.5 | 120/120 | 11.394 | 5898.0 | — | — | — |
| RE-BH no swap | 134 | 120/120 | 15.605 | 10012.5 | 0 / 0 | 0 | — |
| RE-BH swap | 134 | 120/120 | 13.417 | 10444.0 | 961 / 1330 | 0 | — |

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
