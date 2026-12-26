# Steric cooperative CUDA vs AutoDock Vina 1.2.7

Reused panel_v2, 121 target-specific redocking cases, seed 42. Prepared ligand coordinates agree with the crystal reference within 0.002 Å by the panel loader; this is not independent-conformer or blind validation. Same receptor/ligand PDBQT and box per case, up to nine returned poses, receptor-frame heavy RMSD ≤2 Å. All tasks succeeded. Symmetry uses RDKit chiral substructure permutations; validity was not measured.

`benchmarks/steric_vina_panel.py --panel data/local/panel_v2/targets --binary data/local/speed8/final --lane vina --out <fresh-dir>` uses the PyPI wheel, CPU 8, exhaustiveness 8, default output energy window. Run separately with `--lane gpu --budget 32768` or `--lane gpu --budget 131072` under the GPU lock, each with a fresh output. GPU v1 and RE8 alternate order by target, OPT00 local cap 48, 16 slots. RE8 attempts exchanges every eight proposals. Timings sum fresh subprocess walls including startup and output, excluding RMSD evaluation. CPU and GPU jobs overlapped on the host. Different hardware, search effort, scoring/refinement and output filtering; not equal-work, isolated latency or matched-quality speedups. Vina did not report evaluations and returned nine modes on 91/121 targets.

| Method | Sym Top-1/9 | Direct Top-1/9 | Wall s | Median s | Evaluations |
|---|---:|---:|---:|---:|---:|
| Vina |73/100|68/98|871.14|3.973|unknown|
| v1 32k |46/62|43/59|110.05|0.866|3,960,458|
| RE8 32k |48/68|42/62|111.80|0.866|3,960,612|
| v1 131k |62/86|59/83|231.47|1.716|15,791,392|
| RE8 131k |70/91|63/88|234.78|1.717|15,805,398|

At 131,072, RE8 accepted 9,288/12,664 attempts, charging 25,328 cross evaluations. Target-paired percentile bootstrap (10,000 draws) vs v1: Top-1 +6.61 pp [0.83,12.40], Top-9 +4.13 [−1.65,10.74]. Vs Vina: −2.48 [−9.92,4.96] and −7.44 [−14.05,−0.83]. RE8 gained/lost 9/12 Top-1 and 4/13 Top-9 targets vs Vina. Faster observed aggregate wall did not imply better recovery.

## Replication at 131,072 evaluations

`--lane gpu --budget 131072 --seeds 43 44`: all 484 tasks completed. On seed 43 v1 → RE8 Top-1 was 71 → 70 and Top-9 97 → 92; on seed 44, 68 → 71 and 96 → 93. Combined follow-up Top-1 139 → 141 of 242 (+0.83 pp, 95% CI [−2.48,+4.13]); Top-9 193 → 185 (−3.31 pp [−7.85,+0.83]). Process wall 453.85 → 459.64 s and evaluations 31,496,260 → 31,518,762. Accepted 18,503/25,189 exchanges; 50,378 cross evaluations. The seed-42 gains did not replicate convincingly.

Across all three seeds, Top-1 201 → 211 of 363 (+2.75 pp [0.00,+5.79]), Top-9 279 → 276 (−0.83 pp [−4.13,+2.75]). Bootstrap resamples the 121 targets with seeds together. The Vina comparator was only measured for seed 42; never compare its single seed to this pooled result as paired data. RE8 remains experimental.

For context, the earlier [ordered independent MC](BUDGET.md) 1024×15×128 on these same IDs and seed returned 76/104 sym hits (246,492,959 evaluations): +2.48 pp [−2.48,7.44] and +3.31 [−3.31,9.92] vs Vina. That was a batched screen, not comparable single-process latency. No accuracy superiority established.
