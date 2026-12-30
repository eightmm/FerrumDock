# Experimental CASF-2016 native-pose affinity evaluation

**Goal:** measure scoring power separately from docking pose recovery, screening enrichment and within-target ranking. A low ligand RMSD, a high within-pocket rank correlation or faster search does not establish an affinity predictor. This evaluation does not authorize parameter selection on CASF or turn Vina scores into measured binding free energies.

## Protocol fixed before comparison (2026-12-27)

- Local CASF-2016 `power_scoring/CoreSet.dat` (SHA-256 `16d21363f368b0d92fca3c70c35627d11efa2ed5169b7c97e21cdf9aca80d9da`) and `coreset/`, Su et al., J. Chem. Inf. Model. 2019, 59, 895–913. 285 complexes, 57 target groups of five; 178 Ki and 107 Kd. Use the table's logKa without reinterpreting Ki as a measured Kd. Report both assay subsets. No IC50 conversion. Local data only: no structures, labels, example scores or per-complex records in Git or public archives.
- Original `<code>_ligand.mol2`, **not** `_ligand_opt`, redocked or generated molecules. The pinned RDKit read 285/285 MOL2 inputs vs 193/285 SDF inputs in a parser-only pilot. Use the same MOL2 path for all cases. Preserve atom order and coordinates through SDF conversion, compare the parsed graph and audit the Meeko serial mapping and every heavy coordinate to PDBQT precision. Preparation is not a search. The input structure is the pose under test.
- Whole `<code>_protein.pdb`, `fdprep receptor --preset biological --water none`. Primary `--protein-h rebuild` explicitly removes input H and H-only connectivity from the working copy before template H assignment. The source is immutable. Separate `--protein-h source` passes the original file to the same preparer. Neither policy requests missing-heavy repair or bad-residue deletion. Keep failures separate; these are not a combined best-of-two protocol.
- `score-complex --mode direct --backend cpu --scoring vina` and `vinardo` on **identity**, FP64 analytic `ScoreOnly`, no minimization. Intra cancels against its own reference, no search/constraint penalty; the evaluated response is `reported_score`, never `search_objective`. Compare the same prepared PDBQT with upstream Vina 1.2.7 CPU `score()` (default current intra reference). Separately, the distributed `AutodockVina.dat` example is a statistics control, not a same-preparation engine comparison.
- Primary Pearson is `corr(-reported_score, logKa)` on all successfully scored complexes, with the full failures denominator and a paired common-ID comparison. Spearman and Kendall tau-b global correlations are separate from the mean of complete five-ligand groups. The strong/weak strict hit requires the unique observed extreme to be uniquely predicted. Inclusive allows prediction ties. This is not CASF ranking-power predictive index. Tied measured extremes are undefined. The legacy scoring script excludes nonfavorable scores; reproduce this filter separately, never silently in the primary estimate.
- Raw apparent pK proxy = `-score / (RT ln 10)` at 298.15 K; bias, MAE, RMSE in log10 units are diagnostics **without** fitting. Vina is not an absolute ΔG model. Also report descriptive on-sample regression residual SD with `n−1` (CASF) and `n−2`; neither is held-out RMSE. Bootstrap whole target groups 10,000 times, seed 20261226, percentile 95% CI. Paired ΔPearson reuses target draw indices for both arms. Undefined samples and incomplete groups remain counted.
- Panel v2 already contains five exact CASF PDB IDs. Do not claim full-panel blindness. `casf_overlap.py` checks all 121 previous Panel v2 systems, including its held split, against each CASF entry by ID, connectivity SMILES, nonempty Murcko scaffold and global chain identity with paired coverage. A ≥30% identity hit or incomplete evidence excludes a strict candidate. This does not by itself certify independence from every previous study. A future calibration requires separately authorized development data and training/exposure audit per [FerrumScore](ferrumscore-calibration.md); no CASF-driven weights, cutoffs or model selection.

## Replay

Use fresh private output directories, an independently built CPU binary and the same revision of `tools/fdprep`. `CHEM` is the pinned RDKit/Meeko/Vina Python; `ALIGN` needs Biopython and RDKit. Limit numerical-library threads to one. Preserve exit 3 (partial) and inspect failures before interpretation.

```sh
B=benchmarks/empirical_scoring
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
"$CHEM" -B "$B/casf_native.py" "$CASF" "$FD" "$PREP" "$RUN" --protein-h rebuild --workers 5
"$CHEM" -B "$B/casf_report.py" "$CASF" "$RUN" "$REPORT"
"$CHEM" -B "$B/casf_compare.py" "$CASF" "$RUN" "$UPSTREAM" --workers 3
"$ALIGN" -B "$B/casf_overlap.py" "$CASF" benchmarks/panel_v2/manifest.json "$PANEL_TARGETS" "$OVERLAP"
"$CHEM" -B -m unittest benchmarks.tests.test_affinity_stats benchmarks.tests.test_casf_native
```

## Docking power is separate from affinity (2026-12-27)

```sh
cargo build -p fd-cli --example pose_panel --release --locked --offline
B=benchmarks/empirical_scoring
"$CHEM" -B "$B/casf_docking.py" "$CASF" "$RUN" target/release/examples/pose_panel "$NEW" --normalize
```

Use private paths; exit 3 means incomplete coverage. This is a CPU FP64
fixed-pool diagnostic, **not a search** or an official comparator run. Reuse
native typing, H and torsions from `na1`. Require indexed MOL2 atom types and
bond endpoints/orders (display names may change). The optional normalized
arm admits alternative encodings only if connectivity and sanitized indexed
atom states and bonds agree, without moving or reordering atoms. This is not
an independent stereo or strain validation. Use original MOL2 coordinates
for all candidates, including the crystal. A separate unranked PDBQT-precision
control checks Vina and Vinardo inter/intra against native scores. Fail the
whole complex on missing candidates, graph drift or missing RMSD labels.
The scorer never sees RMSDs. Sort ascending, ties by ID; threshold ≤2 Å on
supplied CASF labels. `inter` excludes internal strain, `total` includes it;
within one ligand a fixed divisor/reference does not change ordering.

`docking1` scored 172 complete panels. `docking2` and `docking3` with
normalization scored 246/285 (19,593 poses; 3,292 normalized). All 172 prior
score outputs matched byte-for-byte, and both normalized runs agreed. Missing:
27 native preparation, 11 sanitization, one connectivity mismatch. All 246
contained a hit even without the crystal; no first-place ties.

| Key | With crystal Top1/3/9 | Without crystal Top1/3/9 |
|---|---|---|
| Vina inter | 219/238/243 | 206/224/242 |
| Vina total | 216/235/244 | 202/226/241 |
| Vinardo inter | 219/238/244 | 205/228/239 |
| Vinardo total | 216/235/245 | 201/229/241 |
| G1 | 220/237/242 | 209/226/239 |

Among the 246 scored panels, without crystal, G1 minus Vina total Top1
+2.85 pp [0.81,5.33] (7 gains, 0 losses); vs Vina inter +1.22 pp
[−1.21,3.61]. Paired bootstrap, 56 target groups, 10,000 draws, seed
20261226. Exploratory contrasts, no multiple-testing correction. G1 has
fewer Top9 hits than Vina total; no promotion or general superiority claim.
The 39 missing complexes remain misses for full-roster rates.

## Opt-in preparation recovery (2026-12-28)

```sh
"$CHEM" -B "$B/casf_native.py" "$CASF" "$FD" tools/fdprep "$NEW" \
  --workers 5 --protein-h rebuild --normalize-records --repair-python "$REPAIR" \
  --ccd "$CCD" --repair-carbonyl --ccd-sodium --model-thiol --protein-graph --modern-stereo
"$CHEM" -B "$B/casf_report.py" "$CASF" "$NEW" "$NEW_REPORT"
```

Three separate additions to the 258/285 `na1` protocol, never selected by score:

- `--model-thiol`: A133 in 1owh and 1sqa only. Model one missing SG as a
  reduced thiol with `fdprep --free-thiol`. Reject implicated or ambiguous
  SSBOND records, require reciprocal source SG connectivity and compatible
  distance for unrelated declared bridges. Check preserved disulfide edges and
  new neutral SG bonded to CB and HG. This is a **hypothesis**, not observed SG.
- `--protein-graph`: 4k18 and 1pxn only. Preserve severe clashes (1.581 and
  1.694 Å). The pinned companion protein MOL2 has no edge between these
  residues. Exclude the spurious proximity guess in the Meeko parser only;
  require the entire final heavy connectivity to agree (2,313 and 2,427 edges).
  This does not establish bond-order identity or fix the underlying geometry.
- `--modern-stereo`: 2wvt only. The legacy RDKit reader lost a stereocenter.
  Compare modern perception on original MOL2 and supplied-coordinate SDF in
  a separate process. Require all five tetrahedral tags and isomeric identity;
  no stereoisomer enumeration, embedding, manual tag or coordinate edits.

`graph-pilot1` and `stereo-pilot2` passed per-case CPU Vina/Vinardo replay
for all five. Initial `stereo-pilot1` exceeded a 30 s outer diagnostic timeout;
the longer replay retained the original input and showed zero heavy-axis drift.
The three subsequent full 285-entry runs finished with unchanged inputs. The
first report attempts failed *after* writing the private CSV because the frozen
runner imported statistics via PYTHONPATH rather than a sibling file. Hashing
the imported module fixed reporting. All three replay CSVs match the initial
exports byte for byte. Both score dictionaries match exactly on every shared
successive case; this changes coverage, not the scoring function.

| cumulative arm | both scored | complete / 57 | Vina r | Spearman | apparent pK RMSE | Vinardo r |
|---|---:|---:|---:|---:|---:|---:|
| na1 | 258 | 39 | .59722 | .59603 | 1.88557 | .52822 |
| thiol1 | 260 | 40 | .59422 | .59237 | 1.89530 | .52369 |
| graph1 | 262 | 42 | .59497 | .59323 | 1.89469 | .52388 |
| stereo1 | 263 | 43 | .59365 | .59229 | 1.89709 | .52375 |

`stereo1`: Vina target-bootstrap 95% CI [.50469,.67865], tau-b .42004;
22 failures remain. No imputation or fitting.

### Companion topology and terminal model (opt-in)

Append `--topology` to the above protocol for 1gpn, 1e66, 2p15 and 2wer.
Only SHA-pinned PDB/MOL2 pairs qualify. Supply observed heavy adjacency to
Meeko instead of relying on distance perception. Check CONECT and disulfides;
retain peptide links even when another close contact joins the same residues.
Only PDBFixer template edges incident to modeled atoms in the same residue
may extend the graph. Meeko templates assign orders and charges. Check the
whole heavy adjacency again from the exported FDMOL. This does **not** fix
severe observed geometry, establish bond-order parity or make modeled atoms
observations. The four cases respectively add 86, 176, 39 and 48 heavy atoms.

Further `--terminal-oxygen` enables only 1gpk. Original CA/C/OXT define the
plane and external bisector for one missing A535 O at 1.231 Å, occupancy zero;
57 other heavy atoms are modeled by the side-chain policy. No TER-only inference.
O alone failed template matching; the combined model and topology succeeded.
All five new individual CPU Vina and Vinardo pilots passed replay. The full
`topology1` arm (without terminal modeling) scored **267/285**, 45 complete
groups; all 263 common score dictionaries matched. Vina r .60293, Spearman
.59779, apparent pK RMSE 1.88580; Vinardo r .53505. The separate 1gpk pilot
is not counted in those numbers.

The full `terminal1` run (`--topology --terminal-oxygen`) scored **268/285**
with 45 complete groups. The saved ledger and CSV replay on 2026-12-30
confirmed exact Vina and Vinardo score preservation for all 263 `stereo1`
and all 267 `topology1` successes. Only 1gpk was added over `topology1`.
The 17 failures (15 receptor, two protein-H) remain in the coverage denominator.
On the 268 scored cases, Vina Pearson r was .59938 (10,000 target bootstrap
95% interval [.51158, .68220]), Spearman .59301 and apparent pK RMSE 1.88648;
Vinardo r was .53149. These changes reflect coverage, not a scoring change.

The multiple-carbonyl failures include two N-only residues per complex; simply
allowing more missing oxygens would not restore their backbones. Do not infer
calcium from isolated `CAS` records or sever sodium CONECT edges.

## Holo redocking pilot (2026-12-28)

```sh
B=benchmarks/empirical_scoring
"$CHEM" -B "$B/casf_redock.py" "$CASF" "$RUN" "$FD" "$SEARCH" --workers 5
"$CHEM" -B "$B/casf_redock_report.py" "$CASF" "$RUN" "$SEARCH" "$NEW"
```

Private `na1` → `redock1` → `redock1-report3`, CLI SHA-256
`164d344a92b0085dec318719f1e5a0c3411ce47f79a0beb9a2a85964608e96d9`.
This diagnostic intentionally retains crystal internal geometry and a holo
box (prepared ligand bounding span + 8 Å, minimum side 20 Å). Not a blind or
unbound-conformer test. No decoys or labels enter MC. Eight CPU chains,
30 proposals, local cap 128, OPT00, single CPU thread per trial, seeds 42–46,
G1 pool 20, nine saved. 258 complexes × five attempts all completed;
27 missing complexes (135 trials) retained, exit 3. 34,293,591 evaluations;
319,921 local solves, 319,872 truncated, 43 failed and six converged.

| Receptor-frame RMSD ≤2 Å | Input rank 1 | G1 Top1 | Top3 | Top9 | Pool |
|---|---:|---:|---:|---:|---:|
| Direct | 504 | 508 | 602 | 645 | 662 |
| Chiral, state-preserving symmetry | 511 | 516 | 615 | 663 | 681 |

The 2026-12-30 offline replay checked the search ledger, artifact hashes,
atom mapping, ranks and effort. It reproduced report 3 byte-for-byte
(trials SHA-256 `c8ba2e034ba8649de9517ed1f0cf61e0cbeedbe6d11bc6a0d74ebd37a7a47dfa`).
All 1,290 rows matched report 2 after excluding the later `dof` field.
This was not a new search. Including missing trials as misses, symmetry
Top9 was 663/1,425 (46.5%) and pool coverage was 681/1,425 (47.8%).

Symmetry Top1 516/1,290 (40.0%) or 516/1,425 (36.2%) including missing.
14 gains and nine losses vs input rank one in the same pool, +0.39 pp
[−0.38,+1.16], resampling 56 represented target groups, not individual seeds.
165 ranking misses vs 609 misses already absent from the retained pool.
For ≥8 active torsions only 69/400 Top1 and 111/400 pool hits. Pool absence
cannot separate sampling, archive and clustering losses. Top1 for 0–3 and
4–7 was 191/375 and 256/515. Do not compare to fixed-decoy power as a speed
or accuracy improvement. Alternate arms `--chains 32` and `--chains 32
--local-evals 32` test greater effort and an equal nominal local cap product,
respectively. `casf_redock_pairs.py BASE BASE_REPORT ARM ARM_REPORT NEW.json`
checks the matched input, binary, trial identities and budgets. Both arms also
completed all 1,290 prepared trials, with the same 135 missing:

| Chains × local cap | Actual evaluations | Sym Top1 / Top9 / pool | Top1 delta vs 8×128 (pp, 95% CI) |
|---|---:|---:|---:|
| 32×128 | 137,111,412 | 732 / 943 / 988 | +16.74 [13.13,20.40] |
| 32×32 | 23,899,420 | 424 / 604 / 636 | −7.13 [−10.27,−4.06] |

Neither is a matched-evaluation or matched-time improvement. Do not use these
CASF results to select production settings.

## Within-target ranking and screening control (2026-12-28)

```sh
B=benchmarks/empirical_scoring
"$CHEM" -B "$B/casf_ranking.py" "$CASF" "$RUN" "$NEW_RANK" \
  --overlap "$OVERLAP" --g1 "$FEATURE_RUN" "$FEATURE_BINARY"
python3 -B "$B/casf_screen_control.py" "$CASF" "$NEW_CONTROL"
```

`na1` + `na1-features1` → `ranking1`: G1 replay required identical stdout
and native score checks. 258/285 scored, 39/57 complete groups; partial exit 3.
Each complete group gets equal weight. PI weights pair concordance by absolute
experimental logKa gaps. Exact order and unique strongest are extra diagnostics.

| Native profile | Spearman | Kendall tau-b | PI | Exact order | Unique strongest |
|---|---:|---:|---:|---:|---:|
| Vina | .5487 | .4718 | .5749 | 5/39 | 18/39 |
| Vinardo | .4410 | .3744 | .4644 | 4/39 | 18/39 |
| G1 | .6487 | .5692 | .6534 | 9/39 | 23/39 |

G1 minus Vina Spearman +.1000 [−.0359,.2333] by paired target bootstrap;
whole Panel-v2-strict groups 13/19, +.1077 [−.1000,.3385]. Not evidence of
superiority or independent model validation. No fitting or calibration.

`screen-control1` uses **distributed AutoDock Vina example scores only**.
57 targets × 285 ligands × 100 poses; minimum score per ligand, all known
binders from TargetInfo including cognate, remaining library treated as negatives
(not confirmed inactive). Macro ROC AUC .6389, AP .1321, BEDROC20 .2100,
EF0.5/1/5% 8.385/7.317/3.983. Cutoffs round up, ties averaged over permutations.
These are diagnostic metrics, not official challenge results or a FerrumDock run.
Keep inputs and per-target reports private.

## FerrumDock cross-target fixed-pose pilot

`casf_screen_pilot.py CASF_ROOT NATIVE_RUN POSE_PANEL NEW [--all]` uses the
first listed target by default. Only the 100 supplied screening poses enter the
minimum for each ligand. A duplicate first-pose consistency check is not ranked.
Retain only complete pools, using the native paired-preparation cohort and
indexed graph checks from fixed-pool docking. Labels are applied after scoring.
Raw inter, inter + intra and G1 are diagnostics, not calibrated affinities.
`--all` keeps unavailable targets and reports available-only macro metrics.

`screen-pilot1` exposed an example-only reference-frame bug: the rejection
box was centered on the ligand's original preparation rather than the target.
A 400 Å translated source fixture reproduced the failure. `screen-pilot2`
centers the same 256 Å box on the target receptor centroid, still rejecting
any nonzero penalty. All four failures recovered with the original 244 score
streams unchanged; `docking4` vs `docking3` also preserved 246 score streams
and all 285 statuses. First target: 248/285, four of five known binders,
27 unavailable native pairs and ten graph failures. Vina inter ROC AUC .4488,
G1 .3678, both EF5% zero. Not comparable to the bundled full-panel control.

## Vina scoring experiments (2026-12-28)

`vina_competition.py CASF_ROOT NATIVE_RUN AFFINITY_FEATURES NEW` runs the
CPU example with `--vina-competition`. It bypasses empirical ranking. Raw
Gauss1, Gauss2, repulsion, hydrophobic and hydrogen-bond sums are recorded
separately for inter and intra, with effective torsions. The existing pair
oracle provides an independent check; the runner reconstructs both energies
and the score-only divisor before accepting a row. `competition2` reproduced
`competition1` on all 258 evaluable native pairs (27 missing). Maximum
absolute inter/intra discrepancies 5.33e−14 versus oracle, 4.27e−14 versus
term reconstruction. This checks arithmetic, not preparation or affinity truth.

For each nonmetal XS site, replace the sum of radial H-bond contacts h by
`1 − product(1 − h)` and average the ligand and receptor endpoint estimates.
Metal edges are unchanged. A single contact is unchanged; multi-contact
occupancy is not a valence or directional model. This CPU-only additive
correction includes an analytic Cartesian derivative, not a grid/search path.
No fitting. 181 scores changed. Pearson .5972 → .5982 (paired difference
+.0010 [−.0219,.0237]); Spearman .5960 → .6026; mean complete-target rho
.5487 → .5436. Apparent pK MAE 1.4943 → 1.5513, RMSE 1.8856 → 1.9756.
**Rejected as a default.** Do not tune the penalty using CASF.

Separate reporting control: `vina_screen_reporting.py CASF_ROOT NATIVE_RUN
SCREEN57 NEW` replays `screen57-1` → `vina-report1` using only raw Vina inter
and the verified native Vina conformational divisor. No competition adjustment.
For each ligand the divisor is constant across its 100 poses; it can change
between-ligand rankings. 12,400/16,245 pairs (274/336 known binders), 50/57
available targets. Macro inter → score-only: AUC .6312 → .6365, AP .1082 →
.1326, BEDROC20 .1591 → .2023, EF1% 4.56 → 6.47. All paired target 95%
intervals for differences include zero. This is a replay of a diagnostic
raw-energy baseline, not a change to production scoring or a docking run.

## Statistics control

On the bundled AutoDock Vina example, 285/285: Pearson 0.604209 [0.522183, 0.682845], Spearman 0.604665, Kendall tau-b 0.431049. Mean within-group Spearman 0.528070. CASF descriptive SD 1.732527 versus uncalibrated apparent-pK RMSE 1.876898. This reproduces an **external score file**, not FerrumDock performance.

## CPU observation: partial coverage, not a 285-case pass

`data/local/affinity-20261227/`, detached `7f4b6e0c`, CLI SHA-256 `164d344a92b0085dec318719f1e5a0c3411ce47f79a0beb9a2a85964608e96d9`. Both original arms exited 3. No scoring failures after preparation. `rebuild1` scored 157/285 across 51 groups (13 complete), excluding 127 receptor preparation failures and one ligand with unresolved stereo. `source1` scored 77/285 (3 complete). On those 77 common inputs, Vina Pearson Δ(rebuild−source) = −0.0038 [−0.0210, +0.0091]. The very different unmatched estimates (0.5926 vs 0.3010) are not evidence of an H-policy scoring improvement.

| `rebuild1` common 157 | Pearson (95% target CI) | Spearman | Kendall tau-b | apparent pK MAE / RMSE | descriptive SD | mean group Spearman |
|---|---|---:|---:|---:|---:|---:|
| FD Vina | 0.5926 [0.4766, 0.6997] | 0.5948 | 0.4205 | 1.5180 / 1.9673 | 1.7981 | 0.5231 |
| FD Vinardo | 0.5115 [0.3786, 0.6335] | 0.4986 | 0.3538 | 2.3834 / 2.9177 | 1.9181 | 0.4231 |
| CASF example Vina | 0.5825 [0.4687, 0.6903] | 0.5880 | 0.4154 | 1.5483 / 2.0054 | 1.8145 | 0.5231 |

Matched Pearson Δ(Vinardo−Vina) = −0.0810 [−0.1383, −0.0290]; Δ(FD Vina−example) = +0.0101 [−0.0059, +0.0276]. This does not establish superiority. FD Vina Ki 92/178 r=0.6402, Kd 65/107 r=0.5120; the panels differ. The 10,000-draw intervals do not capture selection bias from failed preparation.

`overlap1` vs the union of Panel v2 dev and held: 5 exact IDs, 4 connectivity SMILES, 36 scaffolds, 157 ≥30% chain identity, 95 ≥50% (overlapping). 118 strict complexes, 19 fully strict groups. On just 65/118 successfully scored strict complexes FD Vina r=0.5358 [0.3389, 0.7052]. Not independent of other development data. A separate `--protein-h rebuild --repair-python "$REPAIR"` arm explicitly enables PDBFixer side-chain modeling; never pool it into the original denominator. `--normalize-records` is another opt-in arm for header whitespace and disambiguating singleton CA/MG/ZN/NA heterogen site IDs, recording each changed line. It does not change serials, coordinates, chemical names, charges or CONECT edges. An optional local `--ccd` index is not a network fallback.

`rebuild1-upstream1`: the same PDBQTs produced 157/157 score pairs per profile and no further upstream failures; the benchmark returned 3 because the original 128 missing inputs remain missing. FD versus Vina 1.2.7 Pearson 0.592570 vs 0.592549 (Vina), 0.511529 vs 0.511329 (Vinardo). Mean/max absolute reported-score differences were 0.002983/0.013010 and 0.002996/0.010269 kcal/mol. This is not exact equality or a new pass tolerance. Matching an upstream approximation does not establish absolute affinity accuracy.

## Side-chain and record normalization arms (2026-12-27)

Using the same `7f4b6e0c` binary and inputs, explicit side-chain repair (`repair1`) scored 237/285, Pearson 0.61942. Adding `--normalize-records` (`normal1`) scored 245/285 across 55 groups, 33 complete. The latter added 89 vs `rebuild1` but lost one, with **zero Vina score changes on 156 common cases**. 81 successful complexes used 1,749 modeled receptor heavy atoms in aggregate. This is a coverage result, not proof of better affinity prediction. No best-of-arm pooling. `normal1` has 40 failures including two timeouts and one unresolved stereochemistry case. The separate `--ccd LOCAL_CACHE --repair-carbonyl` arm also allows a longer outer timeout for the 1,200-second repair worker. It does not override unsupported valence or stereochemistry.

| Same 245 native poses | Pearson | global Spearman | mean group Spearman | apparent pK RMSE |
|---|---:|---:|---:|---:|
| FD Vina | 0.61806 | 0.61468 | 0.52424 | 1.87542 |
| Vina 1.2.7, same PDBQT | 0.61795 | 0.61466 | 0.52424 | 1.87613 |
| FD Vinardo | 0.55241 | 0.54997 | 0.43636 | 2.85589 |
| G1 ranking key | 0.60523 | 0.61888 | 0.63939 | not an energy |

FD Vina Pearson CI [0.5321,0.7012]; same-input Vina mean/max score gap 0.003227/0.013010 kcal/mol. All 245 upstream pairs per profile succeeded. G1−Vina ΔPearson −0.01283 [−0.06672,+0.04622], receptor flags on 67 G1 cases. No promotion. Panel-v2-strict subset 97/118 scored, FD Vina r=0.53499 [0.3779,0.6789]. Private receipts `normal1-report1`, `normal1-upstream1`, `normal1-features1`, `contrast2`.

### Offline CCD and carbonyl arm (2026-12-27)

`ccd1` added `--ccd LOCAL_CACHE --repair-carbonyl` and a 1,350 s outer
receptor deadline. All 245 prior Vina scores were unchanged and ten were
added (no losses). 255/285 scored, 56 represented groups, 37 complete;
29 receptor and one ligand failure remain. Exit 3 denotes partial coverage.
No single-factor attribution: this arm changed both resources and timeout.
On these 255, FD Vina r=0.59977 [0.5100,0.6868], rho=0.59879, apparent pK
MAE/RMSE 1.4911/1.8797. Same-PDBQT upstream Vina r=0.59960, RMSE=1.8805,
no additional failures, mean/max absolute score gap 0.00323/0.01301 kcal/mol.
FD Vinardo r=0.53198, RMSE=2.8099. G1 r=0.60331, rho=0.61776; mean
complete-group rho 0.64054 vs Vina 0.55135. G1 minus Vina paired Pearson
+0.00354 [−0.05098,+0.06314]; 68 receptor flags. Not evidence of superiority.
Private receipts: `ccd1-report1`, `contrast3`, `ccd1-upstream1`, `ccd1-features1`.

### Explicit isolated sodium model and training-index audit (2026-12-27)

`na1` adds `--ccd-sodium` to `ccd1`. This opt-in preparation **models** a
missing formal charge from the pinned monatomic RCSB NA component, not from
an experimental affinity or a generic atom-name guess. It requires an exact
atom/residue/element match and singleton site, and sends edited cases through
`fdprep --ion02` (experimental Vina metal donor convention). Preserve edits,
verify all 40 source serials and Na+ charges across the three added cases,
and reject connectivity conflicts. Do not enable this by default or interpret
it as a general metal model. No prior score was lost or changed on the 255
common Vina rows. 258/285 scored, 39 complete groups, 27 failures retained;
no new upstream Vina failures. Vina r=0.59722, apparent pK RMSE=1.88557;
G1 r=0.59578, paired delta −0.00143 [−0.05632,+0.05837]. No raw G1 pK.
Private receipts: `na1-report1`, `na1-report2` (identical score CSV),
`contrast4`, `na1-upstream1`, `na1-features1`.

`python3 benchmarks/empirical_scoring/affinity_index.py INDEX_general_PL_data.2020 CASF_ROOT/power_scoring/CoreSet.dat`
checks pinned local metadata only. Of 19,443 rows, 4,918 exact Ki, 7,059
exact Kd, 6,962 exact IC50, 372 inequalities and 132 approximate. After
excluding 285 exact CASF IDs, 4,740 Ki and 6,952 Kd pass these syntax checks.
These are **not** 11,692 independent training examples. Rights, structural
quality, affinity provenance, homologs and scaffolds remain separate gates.
No fitting on CASF, no learned parameters or production changes.

### G1 exposure and chemistry sensitivity

Pass `--overlap OVERLAP_DIR` to `casf_features.py` to verify the Panel v2
exposure receipt and recompute paired metrics. In `na1-strata1`, the full
`na1-features1` metrics reproduced exactly. The strict Panel v2 filter retained
104/118 scored (Vina/G1 Pearson 0.4931/0.5107; paired delta 95% CI
[−0.0819,+0.1399]). Excluding whole exposed groups left 82/95 scored
(0.4325/0.4737; [−0.0757,+0.1969]). These are sensitivity checks, not an
independent training holdout. Among scored rows, 71 flagged receptor metal
cases had r=0.5906/0.6026, 187 unflagged cases 0.5955/0.5895. Flag strata
cannot classify the 27 unprepared cases. No evidence of G1 superiority.

For a paired change of preparation run `casf_contrasts.py CASF FIRST SECOND OVERLAP NEW`. `cargo build -p fd-cli --release --locked --offline --example affinity_features` and `casf_features.py CASF RUN FEATURE_BINARY NEW` evaluate the existing G1 ranking key on the native coordinates, with per-profile reported-score cross-checks, feature diagnostics and unsupported flags. G1 contains uncorrected intra terms, has empirical units and is not a free-energy prediction. Raw apparent-pK metrics are disabled for it.
