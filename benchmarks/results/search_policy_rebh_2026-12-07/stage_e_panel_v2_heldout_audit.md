# MC / LGA / CSA / RE-BH no swap / RE-BH swap CPU search comparison

Validated **5850 / 5850 planned runs**, 39 structures, 30 seeds, 1 repetitions.

Source revision: fd7fed5e0071cce2c9dba4f98e644cae312e28f7. Harness SHA-256: ffe9b7beccdbd8007f34505aec68513de8333228a9e732cb17b2af7ffb3d2ef6.

Quality repetition policy: one verified deterministic outcome per complex/seed/budget/arm.

Time entries are medians across complex/seed units after taking each unit's median over repetitions. Success denominators include every planned quality observation; errors and incomplete initialization count as failures.

## 32768 joint-evaluation cap

### Common output policy

| Arm | Seed units | Direct top-1 / top-K ≤2 Å | Graph top-1 / top-K ≤2 Å | Graph + limited validity top-1 / top-K | Search / search + selection ms | Mean actual calls / cap |
| --- | ---: | --- | --- | --- | ---: | ---: |
| MC | 1170 | 393/1170 (33.6%) / 497/1170 (42.5%) | 428/1170 (36.6%) / 553/1170 (47.3%) | 428/1170 (36.6%) / 553/1170 (47.3%) | 261.646 / 261.777 | 32766.3 / 32768 |
| LGA | 1170 | 432/1170 (36.9%) / 556/1170 (47.5%) | 463/1170 (39.6%) / 608/1170 (52.0%) | 463/1170 (39.6%) / 608/1170 (52.0%) | 347.737 / 347.860 | 32768.0 / 32768 |
| CSA | 1170 | 428/1170 (36.6%) / 545/1170 (46.6%) | 463/1170 (39.6%) / 602/1170 (51.5%) | 463/1170 (39.6%) / 602/1170 (51.5%) | 257.550 / 257.681 | 32768.0 / 32768 |
| RE-BH no swap | 1170 | 397/1170 (33.9%) / 494/1170 (42.2%) | 431/1170 (36.8%) / 553/1170 (47.3%) | 431/1170 (36.8%) / 553/1170 (47.3%) | 261.678 / 261.817 | 32766.3 / 32768 |
| RE-BH swap | 1170 | 404/1170 (34.5%) / 506/1170 (43.2%) | 441/1170 (37.7%) / 571/1170 (48.8%) | 441/1170 (37.7%) / 571/1170 (48.8%) | 261.703 / 261.869 | 32766.3 / 32768 |

### Native output and failures

| Arm | Native graph top-1 / top-K ≤2 Å | Native graph + limited validity top-1 / top-K | Terminal status counts (all repetitions) | Local errors (incl. deadline) / backend errors |
| --- | --- | --- | --- | ---: |
| MC | 428/1170 (36.6%) / 553/1170 (47.3%) | 428/1170 (36.6%) / 553/1170 (47.3%) | ok: 1170 | 0 / 0 |
| LGA | 463/1170 (39.6%) / 605/1170 (51.7%) | 463/1170 (39.6%) / 605/1170 (51.7%) | ok: 1170 | 0 / 0 |
| CSA | 463/1170 (39.6%) / 585/1170 (50.0%) | 463/1170 (39.6%) / 585/1170 (50.0%) | ok: 1170 | 0 / 0 |
| RE-BH no swap | 431/1170 (36.8%) / 553/1170 (47.3%) | 431/1170 (36.8%) / 553/1170 (47.3%) | ok: 1170 | 0 / 0 |
| RE-BH swap | 441/1170 (37.7%) / 572/1170 (48.9%) | 441/1170 (37.7%) / 572/1170 (48.9%) | ok: 1170 | 0 / 0 |

| Arm | Median distinct basins | First improvement runs | Median first improvement ms | Median stagnation calls | Exchange accepts / attempts through return | Round trips through return | Accepts / attempts before fatal errors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MC | 131 | 1169/1170 | 11.050 | 9240.5 | — | — | — |
| LGA | 106.5 | 1170/1170 | 10.015 | 3271.0 | — | — | — |
| CSA | 99 | 1170/1170 | 8.793 | 6467.0 | — | — | — |
| RE-BH no swap | 132.5 | 1170/1170 | 11.129 | 8971.0 | 0 / 0 | 0 | — |
| RE-BH swap | 132 | 1170/1170 | 11.065 | 8853.0 | 10003 / 13495 | 0 | — |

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
