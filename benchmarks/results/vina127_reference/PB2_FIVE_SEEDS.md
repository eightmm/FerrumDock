# PB2 redocking — Speed19 frozen native CUDA dock

Full roster: 308 targets × seeds 42–46. Pocket preparation `meeko_pocket_v1`
covered 139 targets; all 695 prepared runs completed. The other 169 targets
account for all 845 preparation failures. The full denominator retains them.
Reference graph verification enabled; RDKit chiral symmetry, 2 Å inclusive,
PoseBusters 0.6.5. Joint requires the same pose to pass both checks.

| Metric | Hits | Prepared /695 | Full /1540 |
|---|---:|---:|---:|
| Direct Top-1 |340|48.92%|22.08%|
| Direct Top-9 |542|77.99%|35.19%|
| Symmetry Top-1 |358|51.51%|23.25%|
| Symmetry Top-9 |551|79.28%|35.78%|
| PB-valid Top-1 |687|98.85%|44.61%|
| Joint Top-1 |358|51.51%|23.25%|
| Joint Top-9 |540|77.70%|35.06%|

Joint counts by seed (Top-1 / Top-9): 75/109, 71/110, 70/107, 71/105,
71/109. Full target bootstrap 95% intervals: 18.77–27.86%, 29.81–40.19%.
Top-1 failed checks: minimum protein distance (5), internal energy (3).

Native Vina OPT00 resident MC 1024 × 15, local cap 128, nine modes;
1,412,180,750 evaluations. Median completed process wall 0.6145 s, median
search 0.1707 s. Not ordered-gradient screen throughput, not the Vina 1.2.7
reference, and not a paired comparison with another engine.
Frozen binary SHA-256 `e655a5880432f947d2d47bf0befa83238c136283c7015afa7036f7af0b4444e2`.
Local evidence: `data/local/speed19/pb5/{summary.json,runs.jsonl.xz}`.
