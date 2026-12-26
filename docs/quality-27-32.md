# Q27–32 and Speed55 execution ledger

Base 5afaab9d. Keep working defaults unchanged. All frozen comparisons below are exploratory: both PB2 and Panel v2 influenced previous decisions. Separate verified experiments from proposed production changes. Never use reference structures for prediction.

- [x] Q27 (offline): compare ligand unsatisfied polar burial, desolvation and a capacity-limited complementary contact network. Avoid duplicated hydrogen credit. Use typed heavy atoms; no hydrogen placement claims.
- [x] Q28 (offline): assess receptor hotspot accessibility and confidence in directional contacts. Compare against Q26 polar and anchor changes on both panels.
- [x] Q29 (offline): deterministic small rigid perturbations, local curvature/width sensitivity, agreement of independent scores. Do not call a stencil entropy, relaxation or a measured free energy. Separate optimizer-based return-to-basin experiment.
- [x] Q30 (offline proxies): water-compatible geometry, metal, aromatic and screened electrostatics on qualified inputs only. No inferred waters or charges written to prepared inputs. Compare raw vs bounded scores.
- [ ] Q31 (partial): same-pool interaction diversity vs RMSD selection and hit retention. Treat initiation retries, pocket/torsion stratification, replica exchange and adaptive reallocation as separate fresh-run interventions with chain-level work checks.
- [ ] Q32 (partial): check pinned rosters, held-out/low-overlap/metal and concentration of gains, primary PB-valid and same-pose Joint, direct vs symmetry, invariant IDs, coverage and hashes. Inventory truly unused qualified inputs before independent evaluation. Do not combine panels to hide regressions.
- [ ] Speed55 (partial): qualify stock repeatability and profile stage costs first; isolate host scheduling, bucketing, graph/persistence, gradient/grid and GPU reranking candidates. Preserve 32 credits and recovery. No speed claim without matched ordered search, ABBA and scale gates.

Protocol: reuse verified Q26 keys for G1 top three (unchanged membership) on 308×5 and 121×5, i.e. 6,435 poses. Freeze each additional key before measuring. Lower-is-better additive rank-only changes to MS3, zero or 0.15 per bounded dimensionless feature; stable G1 ties. Compare single switches and subsets, explicitly label any post-hoc screening. Primary gate: no loss vs MS3 in PB2 Top1/Joint1/PB-valid and Panel Top1 ≥375 (G1); inspect target bootstrap 10,000 draws seed 20261226 and family concentration before promotion. Budget no changes to reported Vina kcal/mol or gradients. No new default from this study.

Fresh Q31 initiation comparison: all 121 Panel targets × seeds 42–46, pinned Panel G1 ordered command with random, Halton and torsion-bank starts. Same upper limits 1024×30×128; count actual initialized chains, proposals, evaluations, failures and per-target hit deltas. Two halves reverse order with warmups. Retain failed attempts. Do not require exact effort parity between intentionally different initial states; do not rank throughput at unequal effort. Speed55 pilot: sorted `(branches,atoms)` inside fixed 32-task input windows versus original ordering, warm each then ABBA 256, ordered resident 1024×15×128, compare all retained task signatures before timing. Does not include sorting startup cost.

Q30: use existing typed pi_parallel, pi_tshaped, cation_pi and screened electrostatic raw terms, 0.15 × tanh(sum) or 0.15 × raw as sensitivity. Exclude electrostatic contribution for charge-domain with unassigned sites. Compare metal angle+shared budget, water-compatible geometry only. Q29 sensitivity: mean perturbation rise and negative within-0.5 fraction as separate bounded features. Q32 no hyperparameter fitting. Record every combination prediction by candidate ID and validate the union of previously untested native choices. Core binary axes in increasing bit order: unsatisfied, desolvation, network, confidence, water, mean stencil rise (tanh), negative width fraction, aromatic (tanh), electrostatic (tanh), angle+shared replacing MS3 metal, Vinardo relative agreement (tanh of Vinardo sum minus Vina sum, centered on first G1 candidate), negative fraction returning after short local relaxation. Extra unbounded aromatic and electrostatic controls separate from the grid. Do not choose coefficients or alter search from this grid. Runtime-only standalone labels separate from Joint and direct RMSD.

Additional Q31 CPU controls: four historical fixtures × seeds 42–46 × caps 8192/32768, local 128. Measure `rebh_noswap`/`rebh_swap` and `rebh_r2_noswap`/`rebh_r2_swap` against MC, and a separate checkpoint panel (continue/fresh/energy/CSA). These are algorithm/receipt controls on familiar inputs, not the full ordered GPU arms. `mc_adaptive` remains explicitly gated on WS19; no bypass.

Post hoc diagnostics: after observing 453,874 initialized Halton vs 608,358 random chains, use a private build from 5afaab9d with explicit `research-halton-mutate4` label and 4 resident attempts (one Halton start, up to three existing kernel mutations). Only run isolated Panel screens, never apply the global explicit-start attempt change to production or ensemble inputs. Recheck random arm. After observing every 12-evaluation rigid solve truncated, also test an isolated 128-evaluation cap without changing the 12-call grid. Record failed, truncated and converged solves separately and do not assume numerical convergence.

Post-hoc selection stress after seeing 11 combinations cross the minimum screen: select by training-panel symmetry Top1 alone (PB2 requires nondecreasing valid and Joint, Panel has no PB). Tie by fewer enabled axes then smaller mask. Transfer unchanged to the other panel. Also repeat selection in 5-fold target splits within each panel, comparing fixed predictions, never splitting seeds. No independent holdout or multiplicity-adjusted inference. Raw arms excluded from selection.

## Measurement record

Artifacts under `data/local/quality27/`. `fixed/network.npz` is authoritative: a first pass could reward an amphoteric pair twice and exempt nonligating polar atoms near metals. Before ranking, corrected those two cases; 1,217 of 6,435 network values and 30 burial values changed. Greedy role capacities, projected clearance and a 12-position water ring are hypotheses, not optimized H orientations, actual waters, pKa or a free energy. Electrostatic keys suppressed for 11 marked PB2 targets; otherwise partial charges as supplied, not an independent charge qualification.

`basin.npz`: heavy direct inter exactly reproduced frozen energy on all 6,435 poses; evaluated 12 rigid perturbations per pose. `relax.npz`: 83,655 six-DOF opt00 solves, 1,003,860 evaluations, all truncated at 12. `long29/relax.npz`: changing only MAX_EVALUATIONS_PER_SOLVE to 128 gave 9,725,402 evaluations, 12,846 converged, 70,801 truncated and 8 failed. All twelve perturbations returned within 0.5 Å of the short-run reference endpoint on 96.57% of poses, 98.55% for the longer budget. Neither return-only arm changed the hit totals. These endpoints are not proven local minima. No torsional relaxation, protein flexibility or explicit water sampling here.

`pb3/labels.csv`: retained 1,540 Q23 native rank-one PB labels and evaluated the other 3,080 native candidates. All 1,851 overlapping Q26 labels match. 20 RDKit bond-direction warnings in PB logs. `stereo32.py` found zero isomeric SMILES changes across 4,620 native H removal/re-addition and SDF roundtrips. Rechecking 3D stereo assignment on these and 308 references did not reproduce the warning; source within the full PB workflow unresolved. `direct32.py` uses first chiral graph permutation for PB2, heavy serial identity for Panel, without alignment, reproduces symmetry minima and keeps 25 identity misses. Panel uses the disclosed graph fallback on 15/121 targets.

| Frozen top-three selection | PB2 Top1 /1540 | valid | Joint1 | Panel Top1 /605 | direct PB2 / Panel |
|---|---:|---:|---:|---:|---:|
| MS3 |890|1456|862|371|866 / 360|
| confidence (8) |891|1456|863|373|867 / 360|
| network + confidence + rise + width + aromatic + metal (748) |891|1458|863|381|861 / 366|
| all 12 (4095) |867|1458|839|379|841 / 364|

`screen1`: 4,096 masks + 2 raw sensitivity arms, 3,834 distinct selection vectors. Eleven pass minimum counts, **none preserve PB2 direct hits**. Mask 748 is post hoc: PB2 +8/−7, paired delta CI −0.84…+0.91 pp. Panel +10/−0, all on 1YW7 (+5), 1TOW (+4) and 3TWD (+1). Five-seed cohorts preserved. Top3/9 memberships fixed. `longscreen` 12 masks pass, not a confirmatory study. `transfer1`: PB2 training selected confidence alone, 373 Panel hits; Panel training selected mask 1027, 871 PB2 hits and 843 Joint1. Within-panel target-held-out predictions 877 PB2 and 377 Panel. PB2 deterioration vs MS3, delta −0.84 pp [−1.88,−0.06], not adjusted for trying multiple hypotheses. **No ranking promotion.** No unused independent panel among the local qualified rosters. Do not mistake lower overlap for independence.

### Q31 search and retention

`diversity1`: same 30,800 frozen candidates, unchanged first three. Jaccard 0.50 recovered 25 but lost 68 Top9 hits (1,225); 0.75 +8/−14 (1,262) vs 1,268. No fresh search or PB labels for these substitutions; reject both.

`init1` and `retry1`: 3,025 measured fresh ordered GPU tasks plus warmups, including a second random control. Both random arms reproduce baseline IDs, poses and effort. Actual proposals equal 30 times initialized chains for every original sampler task. Shared limits, not matched work.

| arm | Top1/3/9 of 605 | initialized of 619,520 | search eval |
|---|---|---:|---:|
| random |375/456/523|608,358|2,380,134,984|
| Halton |372/451/520|453,874|1,774,341,212|
| torsion bank |373/449/523|608,107|2,379,259,937|
| isolated Halton + mutations |370/453/529|608,304|2,379,978,671|

Retry restored work but Top9 gain +23/−17, CI −1.32…+3.47 pp and Top1 loss +9/−14. Preserve zero-retry explicit starts; no new default. `cpu31/checked.csv`: 360 CPU control runs, cohort and accounting checks passed. At 32,768 cap MC common Top1/9 10/11 of 20, replica no-swap 11/11, swap 11/12, R2 no-swap 8/9, swap 8/8. Checkpoint continue/energy/CSA 10/11, fresh 11/12. Too small for adoption. Full adaptive allocation remains gated. No claim of GPU replica equivalence.

### Reproduction

Use `benchmarks/empirical_scoring/` scripts from repo root, Python chemistry environment unless noted. Build `fd-chem` examples `network27`, `basin29` and `fd-cli` example `relax29` release locked offline. Run `probe27.py data/local BINARY WORK/{network,basin,relax}.npz` once per matching binary, `direct32.py data/local WORK/direct.npz`, PB environment `interaction26_pb.py data/local/pb2-308-v1 data/local/interaction26/run1 WORK/pb3 --all-three`, then `screen32.py data/local WORK SCREEN`, `transfer32.py data/local WORK SCREEN NEW_DIR`. `diversity31.py PB2_ROOT NEW_DIR`, `init31.py BINARY PANEL_ROOT PANEL_MS3_PAIRED1 NEW_DIR` (private GPU lock), `summary31.py CPU_RUN OUT.csv`. The isolated `--retry-digest` requires a separately labeled research binary. See `docs/resident-throughput.md` for the failed Speed55 gate.
