# FerrumScore v2 — exploratory frozen-list pilot

Before evaluation: reuse Speed36 FD ordered 139 × seeds 42–46 (up to nine
poses), no redocking or relaxation. This panel has already been examined;
not a holdout. No coefficient selection or fitting on PB2. Rank ascending by
reported Vina score plus one correction or their unweighted sum, original
rank breaks ties. Also retain original order. All coefficients below are
heuristic score units, not calibrated energies. No production changes.

* HB: −0.5 per explicit HD to OA/NA/SA across the interface, Gaussian
  H–A distance (centre 1.95 Å, sigma 0.4 Å, cutoff 3.5 Å), times squared
  positive cosine between D→H and H→A. D from retained_parent.
* Charge: +8 times sum of prepared partial charge products divided by
  max(distance,2 Å)², multiplied by (1−(distance/8 Å)²)² inside 8 Å.
* Internal: +0.25 times excess intramolecular term above retained-list
  minimum. This tests extra weight on an existing term, not physical strain.
* Burial: +0.25 per ligand OA/NA/SA with ≥8 receptor heavy neighbours within
  4.5 Å and no receptor HD within 2.5 Å. A contact proxy, not solvation.

Keep labels out of scoring. Verify frozen hashes, recompute per-pose symmetry
RMSD and require baseline joint Top-1/9 reproduction. Count gains/losses in
same-pose joint Top-1 (≤2 Å and PB-valid); paired target bootstrap 10,000,
seed 20240601. Report all arms, including losses; intervals exploratory, not
multiplicity corrected. Top-9 invariant under permutation. No affinity,
enrichment, hardware speed or independent validation claims.

## Speed39 results

Run `rerank_pilot.py MANIFEST SPEED36_FULL NEW_DIR` in the pinned chemistry
environment. Local evidence `data/local/speed39/{run.log,results/}`. Original
joint Top-1 and Top-9 reproduced per trial (359 and 545 of 695). RDKit emitted
kekulization diagnostics; the same symmetry evaluator as Speed36 returned the
required method for all targets. Two focused tests passed.

| Arm | Top-1 | Gain/loss trials | Net better/worse targets | Δ pp [95% CI] |
|---|---:|---:|---:|---:|
| Original | 359 | 0/0 | 0/0 | 0 |
| HB | 387 | 54/26 | 19/10 | +4.03 [−0.86, 8.92] |
| Charge | 375 | 27/11 | 14/5 | +2.30 [−0.29, 5.04] |
| Burial | 370 | 38/27 | 11/12 | +1.58 [−2.73, 6.04] |
| Internal | 348 | 4/15 | 1/9 | −1.58 [−3.60, 0.29] |
| Combined | 377 | 60/42 | 19/17 | +2.59 [−2.73, 7.91] |

All intervals include zero. Retain the original production ranking. Prioritize
locked HB replication on independent targets rather than refitting here.
