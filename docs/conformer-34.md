# Q34–36 — conformer selection and allocation ledger

Base `170b5ee3` on local main. Keep default preparation, docking, score reporting and PTX unchanged. Do not remove failed trials or archived local evidence. All cohorts are previously examined; none are independent.

## Q34: energy offsets and cross-start agreement

Recompute G1 scores and greedy 2 Å direct heavy selection on Q33 4 × 20 sealed candidate pools for both the single-geometry and diverse-geometry arms, requiring the original winner ID, Top1/3/9 and coverage on all 610 pairs. Use only prepared inputs and predicted coordinates to select. Per-pose controls: (1) subtract stream minimum Vina intra (constant within a stream), (2) add 0.15 × tanh((isolated MMFF94s energy − lowest input)/5), (3) reward 0.30 × fraction of other streams having a pose within 2 Å (vote once per stream, no self), (4) use heavy-graph symmetry RMSD in that vote and (5) use symmetry in diversity. Predeclare 2×2×3×2 variants. Do not mix physical energy units in reporting. Score ties retain original insertion order. Evaluate input energy bias, ring effects, hit losses with a hit present and transfer between Panel and PB2, resampling whole targets 10,000 times with seed 20261226. Recheck PB-valid and Joint1 from native SDF for changed PB2 rank-one selections; no invented atoms for missing winners. Require no losses in PB2 Top1/9, PB-valid and Joint1 and Panel Top1/9 vs multi before considering promotion. No optimization on the selected failures.

## Q35: ring states

Quantify within-state ring geometry differences from the four input conformers, not from reference structures. Use graph symmetries and proper rotation, avoid conflating exocyclic rotors or mirrored enantiomers with ring puckering. No claim of macrocycle support from a ring diversity heuristic.

## Q36: bounded allocation

Compare one, two and four distinct inputs under 4 × 256 budgets. Assess a fixed input-only policy (one if only one representative, otherwise two for ≤5 rotors, four above five; if a distinct nonaromatic ring state exists prioritize that state). Separate what is supported by existing streams from counterfactual allocations that need new docking. Verify task IDs, seeds, efforts, eligibility and actual work. Avoid outcome-based branch choice. Keep empirical energy and reported Vina distinct. Use the most different ring alternative for the two-input branch (otherwise c1), keep all four on the >5 branch. Compare each c1/c2/c3 separately to expose sensitivity, not as target-specific oracle picks.

## Q37: distinguish pruning from low ranking

Post hoc Q34 `loss34.py` traced 8 of the 23 multi PB2 misses with hits present to complete suppression under direct diversity. In 7ZXV the best hit ranks 5–6 before pruning, whereas 8GFD ranks 30–32. Compare final cross-input greedy cutoffs 1, 1.5, 2, 2.5 Å with direct and symmetric distances, each on single and multi Q33; do not change the upstream per-task 2 Å filter. Test a separate hybrid: 2 Å on same-input pairs, 1.5 Å across distinct geometries. Preserve ordered G1 rank one. Check both panels and both arms. This is retrospective; do not optimize on named examples or claim new search.

## Evidence: Q34, Q35, Q37

`data/local/quality34/replay1` recomputed all 1,220 Q33 controls including winner (task, candidate), effort, mode and hit counts. 29,280 predictions, **not** new GPU runs. Native PB2 redock checks for 153 additional unique winners on 33 targets, reusing 346 prior unique (task, candidate) labels. Zero winners outside their native SDF. Reuse is only for identical candidates at the same graph/pose, not for similar coordinates. No Panel PB scores. In `report1/summary.csv` the i/e/v/d fields are intra correction / isolated penalty / vote (0 none, 1 direct, 2 symmetry) / symmetric diversity. Lower ordering key is preferred. Top1/9 below.

| Four starts | Panel /430 | PB2 /180 | PB-valid / Joint1 |
|---|---|---|---|
| Q33 baseline |252/338|100/136|162/96|
| stream intra correction |249/342|98/136|164/94|
| isolated input penalty |249/340|100/136|163/96|
| symmetry diversity alone |252/351|100/137|162/96|
| symmetry vote + symmetry diversity |252/354|96/137|162/92|

Only symmetry diversity alone meets the multi minimum besides baseline. Panel Top9 +16/−3, 5 targets up and 2 down, +3.02 pp [0,6.51]. PB2 +1/−0, one target. Same rule on single geometry: Panel 323→334 but PB2 143→138. A gain on one arm cannot justify changing all native filters. No ranking promotion.

Ring analysis (`rings35.py`): 17/86 Panel, 11/36 PB2 targets had a ≥0.35 Å difference versus the lowest input after independent proper fits for connected nonaromatic ring systems under one shared chirality-aware graph mapping. Two targets had a ring of ≥8 atoms (operational flag only). Among the 17 Panel targets, single→multi Top1 35→49, Top9 58→60, coverage 66→73 of 85. On PB2 28→30, 31→30, 34→41 of 55. This does not isolate the effect of ring conformation from all other changes.

`loss34.py` continues each greedy trace past rank nine. Of 180 PB2 multi slots: 100 rank one, 36 ranks 2–9, 15 below nine, 8 with every hit suppressed, 21 absent. Of 11 previously identified Top9 losses versus single, four were wholly suppressed, six still survived below nine and one was absent. On 7ZXV the raw best hit ranked 5–6 on all seeds; the intra term contributed +0.61 to +0.68 to its disadvantage. On 8GFD the three losses ranked 30–32 before pruning, with more favorable intra but worse inter. These are retrospective contrasts, not calibrated free energies.

Q37 `cuts1` (12,200 predictions) showed direct 1 Å increases PB2 multi Top9 to 141 but reduces Panel multi to 323. Direct hybrid 136/333 and symmetric hybrid 136/341 (PB2/Panel). No nonbaseline variant among ten met or exceeded direct 2 Å on both arms of both cohorts. No native cutoff change.

## Q36 execution and decision

`gpu1` was run with the Q33 binary and flags, five separate warmups (0.565 s), 2,440 fresh measured tasks (125.227 s batch wall), no failures. The 6,710-task combined archive **includes** 4,270 checked Q33 tasks. Only (stream,input) pairs (1,2), (1,3), (3,1), (3,2) were missing. The synthetic combined archive has no combined wall time; its `wall` is only the additional batch. Every two-input comparison uses [0,a,0,a]. Inputs ordered by isolated energy, not docking outcomes. All local rank-one states and coordinates passed native checks; `verify36.py` additionally verified the union of 739 unique PB2 winners across Q34 and Q36, including 17 below local rank one. Q36 reused 346 Q33 labels and measured 265 novel winners relative to Q33. Across comparisons there is overlap, not 153+265 independent new labels.

| Input choice | Panel 1/3/9/pool of 430 | PB2 1/3/9/pool of 180 | PB-valid / Joint1 |
|---|---|---|---|
| 0 only |226/274/323/384|103/128/143/153|165/101|
| 0+1 |244/288/331/390|104/125/138/161|159/99|
| 0+2 |243/280/324/385|100/125/141/153|166/96|
| 0+3 |237/284/334/394|105/123/136/158|166/101|
| ring pair |249/292/336/395|103/124/138/153|163/98|
| adaptive |252/297/336/397|100/121/136/159|162/96|
| four |252/293/338/397|100/121/136/159|162/96|

Q36 intervals in `report36` compare to four starts. Requested work identical per trial, actual work differs: Panel 433,825–433,955 initialized chains, 1,697,288,819–1,697,704,306 evaluations; PB2 180,570–180,686 and 706,732,941–707,211,986 (five fixed arms). Do not treat streams reused across arms as independent replicates. Pair 0+1 had the highest PB2 pool coverage, but not the highest Top9 or validity. No tested replacement preserved PB2 single-input Top9. **Do not change default search, preparation, scoring or output.** Next confirm the frozen control, four-start and ring-pair rules on the remaining PB2 roster, separately accounting for ineligible compounds. Still not independent evidence.

### Reproduce

Run the following from the repository root with fresh output paths, chemistry Python except the two explicit PB steps. Keep `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`. Assertions required. Run only the `streams36` command on an assigned GPU in the private single-slot queue under `/tmp/fd-gpu-bench.lock`.

```sh
b=benchmarks/empirical_scoring; w=data/local/quality34; c=data/local/quality33
py=data/local/chem-venv/bin/python; pb=data/local/pb-venv/bin/python
mkdir "$w"
$py $b/rings35.py $c $w/rings.csv
$py $b/pool34.py data/local $w/replay1
$pb $b/pb34.py data/local $w/replay1
$py $b/report34.py $c $w/replay1 $w/rings.csv $w/report1
$py $b/loss34.py data/local $w/loss.csv
$py $b/prune37.py data/local $w/cuts1
TS_SOCKET=$PWD/$w/ts36.sock TS_SLOTS=1 tsp -f -n flock /tmp/fd-gpu-bench.lock $py $b/streams36.py data/local/panel-ms3/fd $c $w/gpu1
$py $b/pool34.py data/local $w/arms1 $w/gpu1
$pb $b/pb34.py data/local $w/arms1 $w/gpu1
$py $b/report34.py $c $w/arms1 $w/rings.csv $w/report36
$py $b/verify36.py $w/gpu1 $w/replay1 $w/arms1 $w/native.csv
$py $b/share34.py $w NEW_SHARE
```
