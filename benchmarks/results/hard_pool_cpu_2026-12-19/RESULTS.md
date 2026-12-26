# Frozen CPU hard pools — exploratory PB2 pocket pilot, 2026-12-19

This is **not** a PoseBusters validity run, a new default, or a matched-time
comparison. 139/308 prepared targets, `meeko_pocket_v1`, seed 42 only, no
reruns selected by quality. 169 preparation failures remain outside this
conditional table. PB2 has been used before and is not a blind test. Native
benchmark binary SHA256 `d569a80f061fefae71d1459a1db01a28a2f8c18d1f9f5bff49a47a16a5344fc8`.

For each target ID and each panel (`mc,lga,csa` or
`factorial_s1,steric-cooperative-v1,coop_re8,coop_re8_strong`):

```sh
target/release/examples/search_policy_bench --fixtures "$ROOT" --complexes "$ID" \
  --arms "$PANEL" --capture-hard-pool --grid-threads 1 --seeds 42 \
  --budgets 32768 --local-evals 128 --repeats 1 --output "$FILE"
data/local/chem-venv/bin/python benchmarks/hard_pool_replay.py "$FILE" \
  --vina-fixtures "$ROOT" --aromatic-field
```

Only MC and bank pools are recorded. Keep these coordinate-bearing JSONL files
private. Revalidate the manifest, all six fixture digests, and the initial
cohort digest across panels. The hard pool is the pre-clustering common pool,
not every evaluation, a soft archive, or an MC acceptance trace. 695 runs,
117,735 candidates, common selection replayed exactly in all runs. At cap
32,768, only MC 7ROR_69X (30,729) and Strong 7ELT_TYM (31,033) fell short.
Post-search FD direct calls: one per candidate, max coordinate drift
7.63e-14 Å or less. Never included in search accounting. The legacy example's
MC controller is not upstream AutoDock Vina or a production CLI comparison.

## Counts out of 139

Selection uses retained-graph symmetry, objective order, then chain, proposal,
candidate ID. Suppress at strict RMSD < cutoff, keep at most nine. No energy
window. For **evaluation only**, take each returned ID back to its original
heavy coordinates in the frozen pool and compare in the receptor frame to the
reference, using `run_external_panel.rdkit_symmetry_permutations` and minimum
RMSD ≤2 Å. RDKit chiral symmetry was available on 139 targets; five permutation
sets differ from the retained graph used by the replay command. Do not simply
sum the command's retained-graph hit flags for this table. No geometry filter.

| arm | pool size | any hit | raw first 9 | greedy Top-9 at 1 / 1.5 / 2 / 3 / 4 Å | Top-3 at 2 | Top-1 | direct RMSD Top-1 |
|---|---:|---:|---:|---|---:|---:|---:|
| MC | 48089 | 77 | 55 | 69 / 68 / 69 / 66 / 57 | 59 | 47 | 44 |
| S1 | 17126 | 88 | 71 | 82 / 81 / 80 / 71 / 63 | 73 | 56 | 54 |
| Cooperative v1 | 17544 | 90 | 68 | 81 / 82 / 79 / 73 / 64 | 73 | 56 | 54 |
| RE/8 | 17432 | 90 | 68 | 84 / 84 / 81 / 74 / 69 | 74 | 60 | 57 |
| Strong RE/8 | 17544 | 90 | 67 | 79 / 78 / 78 / 70 / 64 | 71 | 57 | 55 |

RE/8: 49 pools have no hit. Of nine losses before Top-9, the first hit
was suppressed before filling the list in five and was below the ninth
representative in four. Another 21 have a hit at ranks 2–9. Top-1 vs MC
+9.35 percentage points [1.44, 17.27], exploratory paired target bootstrap
(NumPy default_rng 42, 10,000 resamples, percentile interval). The single
seed does not establish generalization across seeds or panels.

| Top-1 | grid | FD direct objective, whole pool | FD direct inter only, whole pool | FD direct objective, fixed 9 | Vina 1.2.7, fixed 9 | grid + parallel ring field, whole pool |
|---|---:|---:|---:|---:|---:|---:|
| MC | 47 | 49 | 49 | 49 | 49 | 48 |
| S1 | 56 | 56 | 59 | 57 | 57 | 57 |
| Cooperative v1 | 56 | 57 | 58 | 57 | 57 | 58 |
| RE/8 | 60 | 60 | 61 | 61 | 61 | 62 |
| Strong RE/8 | 57 | 57 | 61 | 57 | 56 | 57 |

Inter-only omits strain and box penalties; not recommended as an objective.
For Vina, replace atom positions by prepared serial in the original tree,
round to PDBQT precision, reload ligand and call `score(unbound_energy=0.0)`
without optimization. 6,255 calls on the grid-selected nine. Break rounded
ties by original rank. Not a docking affinity or an independent Vina search.

## Follow-up: upstream fixed-coordinate scores before clustering

Score all 117,735 candidates as above, caching by target and SHA256 of the
posed PDBQT (83,672 distinct inputs, zero failed scores). The earlier 6,255
selected scores matched. Rank by the Python API's three-decimal score, break
ties by chain/proposal/candidate ID, then repeat the same 2 Å greedy selection.
Re-evaluate selected IDs using original coordinates and RDKit symmetry.
The replay CLI above scores only the fixed nine; this follow-up used a local
batch driver with `vina_scorer` and the `replay` extra-score callback.

| arm | full Vina Top-1 / 3 / 9 | changed winner IDs | Top-1 gains / losses vs grid |
|---|---|---:|---:|
| MC | 48 / 58 / 69 | 86 | 2 / 1 |
| S1 | 56 / 74 / 80 | 71 | 0 / 0 |
| Cooperative v1 | 57 / 74 / 79 | 83 | 1 / 0 |
| RE/8 | 60 / 75 / 83 | 82 | 0 / 0 |
| Strong RE/8 | 56 / 71 / 79 | 84 | 0 / 1 |

Different IDs need not be different basins. For RE/8, no target changed
Top-1 success, and Top-9 gained two with no losses (+1.44 pp, paired 95%
bootstrap [0, 3.60]). This tests a scoring substitution, not the effect of
upstream optimization or independent search.

## Independent upstream control

`run_external_panel.build_command('vina_cpu_exh8', ...)` with the same
prepared PDBQT files and box, CPU=1, seed 42, Vina 1.2.7, exhaustiveness 8,
up to nine modes. 136 completed with output hash and heavy identity checked;
three 600 s timeouts (7EPV_FDA, 7PK0_BYC, 7PT3_3KK) count as misses.
Direct RMSD Top-1 76/139; RDKit symmetry Top-1/3/9 **78/97/109** out of 139.
Median process wall 28.19 s with ten concurrent processes. Exhaustiveness 8
is not matched to 32,768 evaluations. The upstream Top-9 exceeds even the
RE/8 whole-pool hit count by 19 targets in aggregate. Fixed-pose reordering
alone cannot close this gap. Investigate search effort, basin refinement and
proposal generation separately. Do not infer a speedup from these runs.

## Parallel-ring hypothesis

`benchmarks/aromatic_field.py` uses 5/6-member cycles in the explicitly
aromatic prepared bond graph only. Ring directions are normalized oriented
area vectors. At node x, for each receptor ring with unit normal m, axial
separation h (absolute), and lateral displacement r, add
`exp(-0.5 * (((h-3.6)/0.6)^2 + (r/1.6)^2)) * m mᵀ` to a symmetric tensor.
Interpolate its six independent components at the ligand ring center and
contract with ligand normal n on both sides. This implements weighted
`(m·n)^2` invariant to either normal flipping. Subtract 0.5 times the summed
feature from the grid objective, an **unfitted** trial weight. This is not a
physical decomposition: fused rings can double count; no edge-to-face,
solvation or electrostatics correction. No new perception or missing bonds.

107 targets have ligand rings. At 0.375 Å spacing, 222,027 ring queries,
feature MAE 0.001381, maximum 0.09861 vs explicit ring pairs. RE/8 changed
16 winners, net +2/139 [0, +3.60 pp]. This was exploratory, not a decision
rule. Dense six-channel FP32 storage alone would be 3.81 MiB median, up to
7.61 MiB using `ceil(size/spacing)+1` nodes per axis. The offline implementation
materializes queried corners in FP64. No production grid, CUDA, derivative,
end-to-end speed, or formal PB-valid claim. Test on development seeds first;
compare against an orientation-free control before any further promotion.
