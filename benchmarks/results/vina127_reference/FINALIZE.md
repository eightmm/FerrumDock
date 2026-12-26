# Vina 1.2.7 docking finalization and loss attribution

Uncommitted research example based on `ea330151`. This is **not** a change
to `dock`, `screen`, score-only validation or the default strict reference.
The [original failures](DIRECT.md#paired-top-1-diagnosis-same-full-cpu-runs)
remain failures of that earlier arm. The new option is `--vina-finalize`:

```sh
cargo build --release --locked --offline -p fd-cli --example vina127_reference
target/release/examples/vina127_reference fixtures/pdb_complexes/3ptb \
    --dock-only --chains 16 --steps 256 --seed 48 --grid-threads 8 \
    --cpu-workers 8 --cpp-order --vina-finalize
```

Compare `vina.cpp:global_search`, `non_cache.cpp:within`, `Vina::score(double)`
and `get_poses` in the pinned 1.2.7 source. The margin controls whether to
repeat direct minimization, **not** whether to waive the penalty. Test all
three axes of every non-hydrogen atom against the inclusive box expanded by
0.0001 Å per face. At most five solves use wall slopes 100, 10⁴, 10⁶, 10⁸,
10¹⁰. Even on retry exhaustion, reevaluate every pose with slope 10⁶ and
sort on total energy including the wall. Use the best pose's intra energy
as the common reference. Include the wall once before torsion normalization.
Record the actual penalty per rank and report any exclusions beyond the
wheel comparator's energy range of 100 kcal/mol. This is not a claim that a
penalized pose is in-box or PoseBusters-valid. Keep all original failures
for nonfinite values and invalid inputs. The default mode still rejects a
bank with any nonzero wall.

## Seed 42 diagnoses on prepared PB2 pocket inputs

Frozen CPU audit binary SHA-256 `7730a4ab77e36bc0a11c9c59b4c81c142ff6d70cf6e9aaba60a827f02ebe81d8`.
Use the command above without `--steps`, with `--chains 8 --seed 42`.
Matching the [stock comparison](DIRECT.md), all RMSDs are receptor-frame
RDKit chiral symmetry RMSDs. The three previously rejected searches retained
identical proposal, acceptance, extra solve and search evaluation counts.
All three now emit nine poses. The winner has zero penalty in each case.

| target | search calls | refinement calls old → new | rank 9 wall | winner Å |
|---|---:|---:|---:|---:|
| 7LZD_YHY | 7186122 | 1121 → 1121 | 117.32534 | 0.612 |
| 7V43_C4O | 3438840 | 616 → 377 | 13.87259 | 0.488 |
| 8AEM_LVF | 3154441 | 577 → 336 | 0.26676 | 0.487 |

A separate short 3PTB replay (seeds 42–169, 16 chains × 256) returned
128/128 winners with zero winner penalty for CPU audit, warp32, trials64
and combo192. The counts of penalized tail poses were 9, 11, 11 and 6;
none exceeded the energy range. All 1,152 printed rank lines matched
between warp32 and trials64. These are repeated seeds, not 128 ligands.

## Full prepared pocket panel, seed 42

| arm | completed | Top-1 | Top-3 | Top-9 |
|---|---:|---:|---:|---:|
| PyPI 1.2.7 | 139 | 79 | 100 | 112 |
| strict CPU audit | 136 | 74 | 96 | 106 |
| CPU audit with `--vina-finalize` | 139 | 77 | 99 | 109 |

All 139 search-call counts matched strict (1,234,528,101 total), with 58,252
new-arm refinement evaluations. All 136 previously successful targets had
identical printed rank lines. No pose was energy-filtered; three tail poses
had wall penalties and all 139 winners had none. Paired target bootstrap
(10,000 samples, seed 42), revised minus wheel, percentage points: Top-1
−1.44 [−5.76, +2.16], Top-3 −0.72 [−5.76, +3.60], Top-9 −2.16 [−6.47, +2.16].
These are RMSD hits, not joint validity, and do not establish equivalence.
The revised run summed to 769.49 s (median 3.101 s); concurrent diagnostics
and regression tests make it unsuitable for an isolated speed comparison.

## What happened to the other five wheel-only Top-1 hits?

An isolated diagnostic build recorded every post-Save minimum offered to
per-chain retention, the eight final banks, the merged nine and the final
nine. All five had matching search counters and final coordinates against
the earlier CPU audit run. Reference coordinates were used only offline.
Counts below are hits ≤2 Å / candidates, not independent successes.

| target | Save | chain banks | merged | refined | final hit rank |
|---|---:|---:|---:|---:|---:|
| 7C0U_FGO | 0/1095 | 0/72 | 0/9 | 0/9 | – |
| 7T0D_FPP | 0/429 | 0/72 | 0/9 | 0/9 | – |
| 8DP2_UMA | 5/856 | 2/72 | 0/9 | 0/9 | – |
| 6YT6_PKE | 3/355 | 2/72 | 1/9 | 1/9 | 4 |
| 7R9N_F97 | 23/314 | 11/72 | 1/9 | 1/9 | 2 |

The first two never offered a correct Save minimum (best 4.027 and 3.159 Å);
this does not rule out transient hits before Save. For 8DP2 the closest
bank candidate (1.421 Å) ranked 11/72 by map objective, −19.8875 vs the
worst retained −19.9436. The other hit ranked 27/72. The two final ranking
misses also kept the same winner on upstream fixed-pose rescoring. The
selected five are not an unbiased validation panel.

## Post-search candidate budget pilot (not Vina reference)

Keep each of the five full searches fixed. In an isolated build fork only
at the merge of the eight banks. Reproduce baseline counters and all printed
final coordinates before comparing other policies. Greedy comparison uses
direct heavy-atom RMSD in receptor coordinates; evaluate symmetry against
crystal only after selection. The starting two hits are 6YT6 and 7R9N.

| merge cutoff Å | cap | total refinement calls | Top-9 hits / 5 |
|---|---:|---:|---:|
| 2 | 9 | 2439 | 2 |
| 2 | 18 | 5066 | 2 |
| 2 | 36 | 9436 | 2 |
| 2 | 72 | 11021 | 2 |
| 1 | 72 | 17772 | 2 |
| 0 | 72 | 20795 | 1 |

At cap 18, 8DP2's first hit moves from map rank 11 to direct rank 10.
It remains outside the output even with all 72 poses refined. An additional
strict 2 Å greedy pass on the 18 refined poses suppresses rank 9 and recovers
the 1.414 Å hit at output rank 9. Post-cutoffs 1/1.5/2/2.5/3/4 Å give
2/2/3/1/0/0 hits respectively on this selected sample. This is a sensitive,
post-hoc observation, not an independent validation or a change to defaults.

## Expanded merge on all 139 prepared inputs

Same seed-42 `--cpp-order` CPU audit (not the newer `--cpp-search`). Isolated
binary `d94fcffd36f52ddd616fc2028369882fd86b5694a1affc080412e179490ac26b`
reproduced every baseline Work record and final coordinate list. Each input
used one search, then two separate merge/refinement budgets. Offline greedy
2 Å filtering after direct ranking keeps up to nine; no reference is used for
selection. The raw and clustered outputs at each cap reuse the same refinement.

| cap | post-filter | refinement calls | score calls | emitted | Top-1/3/9 |
|---|---|---:|---:|---:|---:|
| 9 | none | 58,252 | 1,251 | 1,251 | 77/99/109 |
| 9 | 2 Å | 58,252 | 1,251 | 1,155 | 77/99/109 |
| 18 | none | 118,486 | 2,450 | 1,251 | 77/99/110 |
| 18 | 2 Å | 118,486 | 2,450 | 1,251 | 77/99/111 |

Cap 18 alone recovered 7WJB_BGC; the second pass also recovered 8DP2_UMA.
No target lost a hit at any cutoff. Combined Top-9 gain +1.44 percentage
points (paired bootstrap 95% interval 0 to +3.60, 10,000 draws, seed 42).
One gain is the motivating case. Excluding that case leaves one gain in 138.
The roughly doubled refinement work does not improve Top-1. No default change.

## Additional seeds on the eight selected wheel-only hits

Seeds 43 and 44, full schedule, same inputs and eight workers each. The
wheel and revised CPU audit both completed 16/16 and both had 9 Top-1 hits;
Top-3/9 were 14/14 vs 12/13. Both hit all six trials of the three formerly
rejected inputs. 7C0U and 7T0D both had a Rust Top-1 hit on seed 44, so the
seed-42 failures do not establish that either target is unreachable. These
are intentionally selected cases; do not extrapolate to the entire panel.

## Numerical audit

In a separate isolated CPU diagnostic, reorder ligand scoring sites to rigid
body traversal with branch endpoints inserted next to their parents, remap
and sort intra pairs, and preserve coordinate identity. On the four seed-42
fixtures, first Hunt pose within 1e−5 plus equal cumulative calls improved
21 → 22 / 32, but across the first 16 Hunts per chain the same criterion
remained 46 / 512 (20/14/8/4 → 20/13/9/4). A separate absolute-origin
experiment avoided subtracting and re-adding the pivot for each BFGS step:
23 / 32 and 57 / 512, with zero initial and first-trial discrepancy. Combining
both gave 24 / 32 and 56 / 512. These were isolated diagnostic builds only;
the common Pose translation remains relative to the pivot. No parity claim.
