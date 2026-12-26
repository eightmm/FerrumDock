# Quality 24 — G1 speed, width, late search and coefficient experiments

Plan before new pool labels. Base ea330151 + local changes, chair control `quality23/ordered1`. Keep default and PTX unchanged. Raw features and ranking scores are not binding energies.

1. Extend diagnostic pool export only: retain all 20 raw terms, exact heavy coordinates, validity flags. Run separate 20/32/50 ordered searches (not inferred prefixes), same ordered1 manifests, 308×5, 1024×30 local128, no polish/refine. Seal pool hashes before opening labels; check search work per task, pool membership and reproduce original core scores/order. Dump timings are not production timings.
2. Predefine target folds as SHA256(target ID) modulo 5; keep all seeds together, exclude five unresolved identities from tuning and count them as misses on full roster. PB2 has already informed earlier designs; this is cross-validation, not a new independent test set. Preserve all failures. Raw pool ranking selection by unrounded score then index; evaluate chiral symmetry RMSD ≤2 Å. Separate PB-valid and same-pose joint on selected outputs; no pose substitution. Primary tuning metric: mean target Top1 symmetry hit; tie by fewer terms then lower grid index. Secondary Top9 and paired target bootstrap, 10k draws. No promotion based on training maxima.
3. Pool20: fixed G1 + full powerset of the 12 inactive non-base terms including both pi geometries, hbond, cation-pi, torsion, electrostatic, vdW, buried polar, PB wall, metal, H-bond residual and torsion hinge; Vinardo blend 0/0.25. Investigate vdW double-count only as explicitly flagged offline diagnostic, excluded from selection. Test all four active G1 switches too. Scan individual term multipliers 0,0.25,0.5,1,2,4 and joint coefficients by fold-local search; not a continuous global optimum. No parameter tuning on held-out folds. No chemical state or receptor selection from labels.
The binary grid uses all 16 optional switches × two base blends (131,072 masks, including 65,536 vdW diagnostics). In `raw_terms` order after the four base entries, fixed on-values are 0.6/0.5/0.35/0.5/0.6/0.4/0.15/0.25/0.25/0.35/0.15/0.3/1/1.5/0.5/0.10 (profile and earlier panel trial scales). Set electrostatic contribution to zero for marked unqualified charge domains, report as gated diagnostic. For each train split pick the best selectable mask then two forward coordinate passes, each coefficient 0/0.25/0.5/1/2/4 × its on-value plus incumbent, blend 0/0.125/0.25/0.5/0.75/1; do not score on test labels during selection. Keep all 5 seeds; SHA fold uses entire hex digest. Width comparison and held-out score checks use fixed weights, not refitting.

The four G1 add-ons also get a full 6⁴ = 1,296 coefficient grid; `core_grid_cv` is selected separately. The four output policies are G1, core_grid_cv, mask_cv, coef_cv. Compare those policies at all three widths using the same pool-20 fit per fold. Confidence intervals resample targets on fixed out-of-fold predictions, not training instability or independent generalization.

4. G1-Fast: isolated cell-list reuse, require direct scoring equivalence before integration; paired ABBA/BAAB warm timing without dump. Hybrid: distinguish post-search empirical BFGS vs genuine late search intervention; keep track of all extra evaluations. No claims of fixed effort across different optimizers. Preserve baseline controls, artifacts and validation. Document untested combinations and resource limits.

## Exploratory follow-up (after viewing primary outcomes)

The full-panel one-at-a-time sweep favored metal_coord=1.5 (880 vs 851 Top1, 1263 vs 1268 Top9), and hbond=0.15 (869/1273). These are in-sample signals, not validated gains. Test metal × hbond on a 6×6 finer grid around 0, and the combined setting against G1 in both the metal-responsive and other strata. Secondary trial with weak interaction terms: triple of metal, hbond and pi_parallel × smaller strain corrections. Use the same target folds; this is adaptive exploration on PB2 and cannot establish external validation. Select no default. Use PB checks independently of score selection.

### Common-scale interaction sensitivity (secondary)

Retest the full binary powerset at optional-term multipliers 0.25, 0.5, 1, 2, 4, keeping base profiles fixed. Count 655,360 grid entries, not unique predictions. Compare fold-selected Top1 vs unchanged G1, restricting out-of-fold choices to non-vdW rows as above. This adds joint scale sensitivity, not a full Cartesian product of 16 independent continuous parameters.

### Base weight sensitivity (secondary)

A positive common multiplier cannot change a ranking. Fix intermolecular scale to 1, sweep Vinardo fraction 0, 0.125, 0.25, 0.5, 0.75, 1 separately for inter and intra and total intra coefficient 0, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 2. Omit duplicate intra mixtures when its weight is zero. Compare G1 and the post-hoc metal+strain recipe. These are ranking coefficients only, not altered search forces or reported affinity.

## Frozen results

All three widths produced 1,540/1,540 completed CUDA screens with identical per-task search effort to Q23 ordered G1. 30,800 + 49,280 + 77,000 candidates. G1/20 regenerated all 1,540 native SDF hashes and matched the previous first symmetry hit for every trial. The first 20 candidate IDs agreed across widths in every trial. Among 1,540 slots, coverage at 20/32/50 was 1,323/1,357/1,370; G1 picked 851 Top1 at every width and 1,268/1,267/1,267 Top9. 55 slots have unqualified charge domains. No measured ranking benefit from increasing the default pool.

| Pool 20 strategy | Top1 | Top3 | Top9 |
|---|---:|---:|---:|
| G1 | 851 | 1117 | 1268 |
| four original coefficients, CV | 841 | 1119 | 1270 |
| optional term mask, CV | 860 | 1108 | 1268 |
| mask + coefficient passes, CV | 849 | 1113 | 1265 |
| post-hoc 576-grid CV | 891 | 1121 | 1260 |
| post-hoc metal 1.125 + strain 0.0625, full-panel optimum | 896 | 1122 | 1260 |
| same fixed correction, reorder only G1 first three | 890 | 1117 | 1268 |

Initial mask CV Top1 +9/1,540 (+0.58 pp, 95% paired target interval −1.75 to +2.99) is inconclusive. The 576-grid CV chose metal 1.125 in all folds and strain 0.0625 in four, 0.03125 in one, with no extra H bond or parallel pi. Gain/loss 46/6 Top1 but 13/21 Top9. Only 15 targets gained and six lost Top1 by net seed count. Keeping membership fixed at G1's first three produced 885/1117/1268 with these out-of-fold corrections. Metal is a saturated distance-window/vacancy heuristic, not an oxidation or angular coordination model. The secondary 516 base-weight settings retained Vina inter/intra 1/1 for the best metal+strain Top1. All secondary results are exploratory: scale families and follow-up hypotheses reflect the panel itself. No default change. The initial joint audit failed on two explicit imine H cases; use their actual selected native SDF when available and refuse reconstruction of missing stereo H.

Sensitivity: transitive groups by equal non-stereo canonical SMILES, equal non-empty Murcko scaffold, or receptor 5-mer Jaccard ≥0.50 gave 218 groups (largest 31). This is not an exact sequence alignment. Repeating the post-hoc grid selection with group folds gave 891/1122/1259; restricting reordering to three gave 885/1117/1268. Report this as sensitivity, not an independent replication.

## Reproduction

Use the pinned benchmark Python (NumPy + RDKit; PB redock also needs PoseBusters 0.6.5), set OPENBLAS/OMP/MKL thread limits to 1. `B=benchmarks/empirical_scoring`, `D` is the PB2 root, `Q` a new experiment directory; `ordered1` requires its two manifests and sealed task controls. Run each CUDA command under the assigned device lock. Scripts in the repository reproduce the procedure; original run paths and hashes are in local seals.

```sh
for w in 20 32 50; do
  python "$B/pools24.py" "$FD" "$D/quality23/ordered1" "$Q/pool$w" "$w"
  python "$B/frozen24.py" "$Q/pool$w" "$D/source" "$Q/x$w.npz"
done
python "$B/sweep24.py" "$Q/x20.npz" "$Q/sweep1"
python "$B/width24.py" "$Q" "$Q/sweep1" "$Q/width1"
python "$B/joint24.py" "$Q" "$D/source" "$Q/width1/predictions.csv" "$Q/pb"
python "$B/weak24.py" "$Q" "$Q/weak"
python "$B/group24.py" "$Q/x20.npz" "$D/quality23/all23b" "$Q/weak/weak.csv" "$Q/group.csv"
python "$B/base24.py" "$Q/x20.npz" "$Q/base.csv"
python "$B/guard24.py" "$Q" "$Q/weak" "$Q/guard"
```

### PoseBusters audit of primary fold-selected predictions

18,480 policy/trial rows (not new docking runs). G1/20 reproduced all 1,540 previous PB1 and first joint-hit labels, including identity exclusions. At width 20, PB1 and joint1/3/9 were G1 1448 and 823/1088/1235, core_grid_cv 1446 and 814/1090/1236, mask_cv 1436 and 832/1079/1233, coef_cv 1434 and 821/1084/1230. Width 32 or 50 did not change any policy's aggregate PB1 or joint1, and G1 joint9 dropped to 1234. A larger pool alone is not supported.

### Guarded reranking and broader scale results

On the full 1,540 slots, reordering the G1 top three only gave PB1 1,448→1,457 and joint1 823→857 for the secondary grid CV. Joint1 gains/losses 40/6, paired target delta +2.21 pp [0.71,3.90]; PB1 9/0, +0.58 pp [0.06,1.30]. The fixed full-panel optimum gave PB1 1,456 and joint1 862 (45/6). Reused 2,821 unchanged rank-1 checks across the two comparisons and rechecked changed poses on 49 targets. Top3/9 membership and hence joint hits remain unchanged. Intervals are descriptive, without multiplicity adjustment. The 655,360 common-scale rows gave in-sample maxima 890/883/885/868/847 by ascending scale, but CV picked 843/1121/1261; no promotion. `scales24.py DATA OUT` reproduces this grid.

## G1-Fast

Integrated host-only reuse of the direct evaluator's immutable receptor cells and scratch within each rerank. Each Cartesian candidate still gets a rigid zero-pivot, zero-torsion chart and unchanged FP64 energy/gradient order. Reject wrong counts before evaluating any restraint, including non-XS atoms. No cross-task cache or additional strong receptor reference. The isolated build `a6f3d0b1df4e6588d10860487b98938829a45093fd29accac0b40842c4158de4` passed 40 chart comparisons per profile for Vina and Vinardo, error controls and 11 CLI regressions. In the 1,540-task ordered G1 replay, all effort counters, per-pose manifest records, and SDF/PDBQT/scores.tsv bytes matched Q23. Standalone parity wall 143.95 s, no paired full-panel speed comparison.

Warm 32 targets selected by SHA256 order × five seeds, alternating ABBA BAAB, no pool dump, GPU locked. A `fd24` 17.447/17.635/17.705/16.572 s vs paired B 16.182/16.872/16.733/15.698. Mean wall 17.340→16.371 s (−5.59%, pooled throughput 9.23→9.77 tasks/s). All four pairs positive, outputs identical. Concurrent CPU experiments on this host, no controlled clock/power or GPU kernel claim. Do not extrapolate to default Vina 100k. The first queue wrapper failed to attach output; no timing samples from it. `fast2` is the complete foreground-queue sequence.

## Implementation and pilot

`fd24` SHA-256 `797a202cb9d477e1a55da5933aceb38b1619f9ca3f7e921c87009aff6fb802ba` adds `heavy_serials`, named round-trip FP64 `raw_terms` and full precision coordinates to the optional JSON pool. Invalid/non-finite features fail export. The fitted v2 16-feature interface is unchanged. No changes to PTX or product weights. 11 focused Rust CLI tests passed.

`fd-optim::adaptive_search::LateMixed` and the P5 CPU example L0/L50/L100 arms retain the Vina pool and optimize on Vina, but use the empirical correction at 0/50/100% for MC acceptance after 75% of the 32,768 evaluation budget. Both incumbent scales are carried throughout. Penalties retained. All arms evaluate the empirical callback even before switching and rerank up to 20 by direct core-v1 after search. This is a research score heuristic, not thermodynamic sampling or GPU G1 parity. First 32 identity-confirmed targets sorted by SHA-256, seeds 42–44: 288/288 pilot runs, each arm 3,145,728 grid evaluations, Top1/3/9 28/38/43 per 96. Actual callback counts 64,024/64,006/64,003 and post scores 1,874/1,874/1,873. No speed comparison. Full 303×5 (including pilot targets, not additive) uses the same policy; no RMSD lookup during search.

Full CPU hybrid trial: 4,545/4,545 completed, 49,643,520 grid evaluations per arm. L0/L50/L100 empirical acceptance calls 1,021,876/1,021,838/1,021,931; post evaluations 29,969/29,971/29,969. Symmetry Top1/3/9 hits per 1,515: L0 525/651/722, L50 522/645/720, L100 521/645/720. Paired 10k target-bootstrap Top1 differences −0.20 pp [−0.53,+0.07] and −0.26 pp [−0.66,+0.07]. No improvement demonstrated; do not promote this acceptance switch. Separate lower-budget CPU research protocol, not a GPU G1 accuracy or wall comparison.
