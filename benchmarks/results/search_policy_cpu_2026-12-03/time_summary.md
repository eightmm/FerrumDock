# MC / LGA / CSA CPU search comparison

Validated **216 / 216 planned runs**, 4 structures, 3 seeds, 3 repetitions.

Source revision: 105f29b60f2b1e2b4d2db763772d15a426924f83. Harness SHA-256: 6a48df6c4250dfcd2e760d52f6036e82214b3b39299a39d69e516d6bd291cb09.

Quality repetition policy: all deadline repetitions retained; same complex/seed repetitions are dependent observations.

Time entries are medians across complex/seed units after taking each unit's median over repetitions. Success denominators include every planned quality observation; errors and incomplete initialization count as failures.

## 500 ms search deadline

### Common output policy

| Arm | Seed units | Direct top-1 / top-K ≤2 Å | Graph top-1 / top-K ≤2 Å | Graph + limited validity top-1 / top-K | Search / search + selection ms | Mean actual calls / cap |
| --- | ---: | --- | --- | --- | ---: | ---: |
| MC | 12 | 18/36 (50.0%) / 18/36 (50.0%) | 18/36 (50.0%) / 18/36 (50.0%) | 18/36 (50.0%) / 18/36 (50.0%) | 500.142 / 500.246 | 85048.0 / 4194304 |
| LGA | 12 | 23/36 (63.9%) / 23/36 (63.9%) | 23/36 (63.9%) / 23/36 (63.9%) | 23/36 (63.9%) / 23/36 (63.9%) | 502.444 / 502.599 | 75131.4 / 4194304 |
| CSA | 12 | 21/36 (58.3%) / 21/36 (58.3%) | 21/36 (58.3%) / 21/36 (58.3%) | 21/36 (58.3%) / 21/36 (58.3%) | 500.070 / 500.222 | 88598.3 / 4194304 |

### Native output and failures

| Arm | Native graph top-1 / top-K ≤2 Å | Native graph + limited validity top-1 / top-K | Terminal status counts (all repetitions) | Local errors (incl. deadline) / backend errors |
| --- | --- | --- | --- | ---: |
| MC | 18/36 (50.0%) / 18/36 (50.0%) | 18/36 (50.0%) / 18/36 (50.0%) | ok: 36 | 293 / 0 |
| LGA | 23/36 (63.9%) / 23/36 (63.9%) | 23/36 (63.9%) / 23/36 (63.9%) | ok: 36 | 283 / 0 |
| CSA | 21/36 (58.3%) / 21/36 (58.3%) | 21/36 (58.3%) / 21/36 (58.3%) | ok: 36 | 292 / 0 |

| Arm | Deadline overshoot median / max ms | Interrupted initialization | Safety cap reached |
| --- | ---: | ---: | ---: |
| MC | 0.132 / 0.427 | 0 | 0 |
| LGA | 1.876 / 16.436 | 0 | 0 |
| CSA | 0.084 / 15.468 | 0 | 0 |

## 2000 ms search deadline

### Common output policy

| Arm | Seed units | Direct top-1 / top-K ≤2 Å | Graph top-1 / top-K ≤2 Å | Graph + limited validity top-1 / top-K | Search / search + selection ms | Mean actual calls / cap |
| --- | ---: | --- | --- | --- | ---: | ---: |
| MC | 12 | 18/36 (50.0%) / 21/36 (58.3%) | 18/36 (50.0%) / 21/36 (58.3%) | 18/36 (50.0%) / 21/36 (58.3%) | 2000.116 / 2000.647 | 340673.5 / 4194304 |
| LGA | 12 | 24/36 (66.7%) / 24/36 (66.7%) | 24/36 (66.7%) / 24/36 (66.7%) | 24/36 (66.7%) / 24/36 (66.7%) | 2001.738 / 2003.078 | 245191.0 / 4194304 |
| CSA | 12 | 21/36 (58.3%) / 24/36 (66.7%) | 21/36 (58.3%) / 24/36 (66.7%) | 21/36 (58.3%) / 24/36 (66.7%) | 2000.088 / 2000.789 | 343130.2 / 4194304 |

### Native output and failures

| Arm | Native graph top-1 / top-K ≤2 Å | Native graph + limited validity top-1 / top-K | Terminal status counts (all repetitions) | Local errors (incl. deadline) / backend errors |
| --- | --- | --- | --- | ---: |
| MC | 18/36 (50.0%) / 21/36 (58.3%) | 18/36 (50.0%) / 21/36 (58.3%) | ok: 36 | 326 / 0 |
| LGA | 24/36 (66.7%) / 24/36 (66.7%) | 24/36 (66.7%) / 24/36 (66.7%) | ok: 36 | 305 / 0 |
| CSA | 21/36 (58.3%) / 24/36 (66.7%) | 21/36 (58.3%) / 24/36 (66.7%) | ok: 36 | 266 / 0 |

| Arm | Deadline overshoot median / max ms | Interrupted initialization | Safety cap reached |
| --- | ---: | ---: | ---: |
| MC | 0.116 / 3.900 | 0 | 0 |
| LGA | 1.824 / 18.779 | 0 | 0 |
| CSA | 0.096 / 4.155 | 0 | 0 |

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
