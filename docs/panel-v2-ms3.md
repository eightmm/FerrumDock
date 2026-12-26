# Panel v2 transfer check — plan

At 143cebfe, compare G1 and the frozen top-three MS3 policy with no parameter search. Verify all six pinned files for 121 targets. Fresh ordered CUDA independent MC opt00, 1024 × 30 × 128, nine modes from 20, seeds 42–46; 605 slots/arm. Warm up separately, swap execution order across two target halves. Require matching inputs, search effort and preserved candidate identities/coordinates; report failures rather than replace slots. Primary: paired target mean change in symmetry-aware Top1 at 2 Å, retaining all five seeds together in 10,000 bootstrap replicates, seed 20261226. Also report direct RMSD, Top3/9, metal, dev/held-out and method strata. Report all gains and losses. No PB claim. Crystal-derived starts and prior exposure preclude an independent validation claim. No change to defaults.

Pre-outcome overlap check against all PB2-308 targets: zero exact PDB intersections but 6 same non-stereo SMILES, 27 same nonempty Murcko scaffold, 27 receptor sequence 5-mer Jaccard ≥0.5 (overlapping categories). A secondary lower-overlap slice excludes all three flags: 74 targets, including 27 held-out and 14 retained-ion targets. Prepared receptor chains are concatenated, so this is a heuristic filter, not a validated sequence-identity split. Evaluate native PDBQT heavy coordinates at output precision, with a helper that validates serial order and attempts RDKit chiral automorphisms before a separately reported pure Python graph fallback. No reference coordinates in arm selection.

Post-hoc diagnostic: after observing losses on 1YW7 (two Mn sites) and 1TMN (Zn), regenerate tagged raw terms in a separate ordered G1 dump and require native matching effort and IDs before comparing metal and strain alone. Report whether one oxygen approaches two metals, and whether taking a more crystal-like local contact still worsens the ligand's overall RMSD. Do not forbid chemically possible bridges or retune against these examples. Post-hoc sensitivity only: if any G1 top-three pose places one ligand N/O/S atom within 2.8 Å of two receptor metals, omit the metal bonus for the entire comparison, keeping the strain term. Fixed distance inherited from the panel contact check; no parameter grid. Check PB2 and Panel v2. This is a diagnostic abstention rule, not a coordination model.

## Evidence

`data/local/panel-ms3/paired1`, binary `0b92342bb1a7a201a3ecc7ae7957b4795bdebb1dc33f5492d9ac35c6aaf15518`. All 605 pairs matched search work (2,380,134,984 evaluations per arm), input manifests and nine heavy coordinate sets by candidate ID. All 24 changes of rank 1 preserved the G1 top three. Excluding warmups, G1 48.490 s vs MS3 48.384 s, not a speed claim. Independent G1 dump `terms1` verified native IDs, poses and search effort for all 605 tasks. RDKit chiral graph 106 targets; graph fallback 15 targets (no net hit change, no claim of full stereochemical equivalence). Retained ions define the 24-target metal stratum, not the 21 metal-adjacent targets.

| Panel | G1 | MS3 | paired delta pp [95% CI] |
|---|---:|---:|---:|
| All 605 | 375 | 371 | −0.66 [−2.64,+0.66] |
| Held-out 195 | 132 | 128 | −2.05 [−7.69,+1.54] |
| Metal 120 | 63 | 57 | −5.00 [−14.17,0] |
| Lower-overlap 370 | 231 | 233 | +0.54 [0,+1.35] |

Top3 456, Top9 523 unchanged; direct Top1 364→360. Panel top-three single-term ablations: metal 368 (+0/−7), strain 376 (+2/−1). PB2: G1 851, metal 881, strain 861, MS3 890. Results are not interchangeable across panels.

1YW7 seed 42: G1 0.739 Å → MS3 3.459 Å. G1 ordering gap +0.426, weighted strain +0.028, weighted metal −0.562. The promoted oxygen (serial 21) sits 2.18 and 2.04 Å from two manganese sites; crystal oxygen 20 is 2.35 Å from Mn481 only within 2.8 Å. Do not assume a bridge is chemically impossible. 1TMN seed 43: 0.842→2.687 Å, both single-term variants lose; closer Zn coordination alone is insufficient. Gains on 1OIP and 1TOW are strain-driven. Post-hoc bridge abstention fires on only two Panel targets (10 trials) and five PB2 targets (24 trials); Panel 371→376 due solely to 1YW7, PB2 890→889 due to 7L5F seed 46. All matching label comparisons agreed between the separate dump and original results. Keep MS3 opt-in and do not promote the abstention rule.

Scripts in `benchmarks/empirical_scoring/`: `panel_ms3.py BINARY PANEL_ROOT NEW_RUN`, `eval_panel_ms3.py PANEL_ROOT PB2_ROOT RUN NEW_REPORT`, `panel_ms3_terms.py PANEL_ROOT RUN G1_DUMP REPORT OUT.csv`, `bridge_ms3.py PB2_ROOT PANEL_ROOT G1_DUMP OUT.csv`. For the separate dump concatenate a/b input tasks and use the same G1 flags with `--dump-empirical-pool`. No output ligand structures are distributed.
