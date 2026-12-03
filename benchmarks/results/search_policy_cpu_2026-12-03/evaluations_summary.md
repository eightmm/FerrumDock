# MC / LGA / CSA CPU search comparison

Validated **216 / 216 planned runs**, 4 structures, 3 seeds, 3 repetitions.

Source revision: 105f29b60f2b1e2b4d2db763772d15a426924f83. Harness SHA-256: 6a48df6c4250dfcd2e760d52f6036e82214b3b39299a39d69e516d6bd291cb09.

Quality repetition policy: one verified deterministic outcome per complex/seed/budget/arm.

Time entries are medians across complex/seed units after taking each unit's median over repetitions. Success denominators include every planned quality observation; errors and incomplete initialization count as failures.

## 8192 joint-evaluation cap

### Common output policy

| Arm | Seed units | Direct top-1 / top-K ≤2 Å | Graph top-1 / top-K ≤2 Å | Graph + limited validity top-1 / top-K | Search / search + selection ms | Mean actual calls / cap |
| --- | ---: | --- | --- | --- | ---: | ---: |
| MC | 12 | 3/12 (25.0%) / 3/12 (25.0%) | 3/12 (25.0%) / 3/12 (25.0%) | 3/12 (25.0%) / 3/12 (25.0%) | 181.154 / 181.186 | 8192.0 / 8192 |
| LGA | 12 | 7/12 (58.3%) / 7/12 (58.3%) | 7/12 (58.3%) / 7/12 (58.3%) | 7/12 (58.3%) / 7/12 (58.3%) | 185.681 / 185.707 | 8192.0 / 8192 |
| CSA | 12 | 4/12 (33.3%) / 5/12 (41.7%) | 4/12 (33.3%) / 5/12 (41.7%) | 4/12 (33.3%) / 5/12 (41.7%) | 171.400 / 171.429 | 8192.0 / 8192 |

### Native output and failures

| Arm | Native graph top-1 / top-K ≤2 Å | Native graph + limited validity top-1 / top-K | Terminal status counts (all repetitions) | Local errors (incl. deadline) / backend errors |
| --- | --- | --- | --- | ---: |
| MC | 3/12 (25.0%) / 3/12 (25.0%) | 3/12 (25.0%) / 3/12 (25.0%) | ok: 36 | 0 / 0 |
| LGA | 7/12 (58.3%) / 7/12 (58.3%) | 7/12 (58.3%) / 7/12 (58.3%) | ok: 36 | 0 / 0 |
| CSA | 4/12 (33.3%) / 5/12 (41.7%) | 4/12 (33.3%) / 5/12 (41.7%) | ok: 36 | 0 / 0 |

## 32768 joint-evaluation cap

### Common output policy

| Arm | Seed units | Direct top-1 / top-K ≤2 Å | Graph top-1 / top-K ≤2 Å | Graph + limited validity top-1 / top-K | Search / search + selection ms | Mean actual calls / cap |
| --- | ---: | --- | --- | --- | ---: | ---: |
| MC | 12 | 6/12 (50.0%) / 7/12 (58.3%) | 6/12 (50.0%) / 7/12 (58.3%) | 6/12 (50.0%) / 7/12 (58.3%) | 703.202 / 703.284 | 32768.0 / 32768 |
| LGA | 12 | 8/12 (66.7%) / 8/12 (66.7%) | 8/12 (66.7%) / 8/12 (66.7%) | 8/12 (66.7%) / 8/12 (66.7%) | 775.947 / 776.070 | 32768.0 / 32768 |
| CSA | 12 | 6/12 (50.0%) / 8/12 (66.7%) | 6/12 (50.0%) / 8/12 (66.7%) | 6/12 (50.0%) / 8/12 (66.7%) | 693.919 / 694.026 | 32768.0 / 32768 |

### Native output and failures

| Arm | Native graph top-1 / top-K ≤2 Å | Native graph + limited validity top-1 / top-K | Terminal status counts (all repetitions) | Local errors (incl. deadline) / backend errors |
| --- | --- | --- | --- | ---: |
| MC | 6/12 (50.0%) / 7/12 (58.3%) | 6/12 (50.0%) / 7/12 (58.3%) | ok: 36 | 0 / 0 |
| LGA | 8/12 (66.7%) / 8/12 (66.7%) | 8/12 (66.7%) / 8/12 (66.7%) | ok: 36 | 0 / 0 |
| CSA | 6/12 (50.0%) / 8/12 (66.7%) | 6/12 (50.0%) / 8/12 (66.7%) | ok: 36 | 0 / 0 |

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
