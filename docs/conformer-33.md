# Q33 conformer generation and strain — plan

Base bd953809. No change to default docking or chemistry. External preparation only. Keep chemical identity, stereochemistry, protonation and graph fixed; fail closed on missing parameters, changed stereochemistry or incomplete mappings. No binding-site reference ligand in selection or conformer generation.

1. Opt-in MMFF94s relaxation of ETKDGv3 starts before per-state symmetry-aware deduplication in fdprep state-library. Deterministic, retain failures and charge/stereo provenance. No implicit UFF or pH claim. Inspect production CLI/API and test at least two parents through actual native library generation.
2. Frozen pose diagnostic: PB2 and Panel v2 native G1 top three. From native poses only, use same-state, hydrogen-relaxed / fixed-heavy MMFF94s energy relative to a local isolated minimum. Compare to separately generated ETKDGv3 conformer minima on a subset; the same reference shift cannot change within-state linear ranking. Reject chemistry mismatch, keep ineligible trials as MS3 unchanged, report full denominators. No selection by reference coordinates. Compare 0.15 × tanh(strain/5) vs uniform local penalty (0.03 × strain) added to MS3; no Vina energy changes. Report Top1, Joint and target bootstrap, changed ranks and coverage, not calibrated free energies.
3. Fresh conformer pilot: choose targets by input eligibility and fixed order only, no outcome filters. Hold total requested chains, MC steps and local caps constant, record actual efforts and failures. Compare one versus multiple starts with fixed receptor and box, distinguish per-conformer pooling from native global reranking and crystal-start history. No scale-up without ID and stereo checks. Pilot: first 32 Panel IDs in the existing SHA order, require unambiguous heavy Meeko SMILES index map, four ETKDGv3/MMFF94s conformers separated by ≥0.5 Å proper rigid symmetry RMSD within eight attempts (3330–3337). Exclude unresolved stereo and retained stereo H from this pilot only. Use all eligible parents, five seeds. Paired 4×256 chains with identical four seed schedules: control uses lowest isolated-energy conformer four times, experimental arm uses four distinct conformers. Both pool four sets of 20 frozen G1 candidates, lower G1 score first, 2 Å direct heavy diversity to nine using the same graph order. This is post-hoc pooling, not native global refinement or a 1,024-chain single invocation. No change to production policies.

After the first 32 yielded 24 eligible parents and Top1 61→71 on 120 trials (three improved, one worsened target), retain the remaining 89 Panel entries as a second descriptive block under identical preparation, ordering, eligibility and docking conditions. No changes to thresholds, no retries of failed parents. Pool the two blocks only after separate reporting. Preserve counts of all ineligible parents; neither block is an independent external holdout.

PB2 transfer pilot: first 48 IDs by SHA256 from the full roster; same eight attempts and four-way treatment. Identity-unresolved targets are ineligible for conformer quality claims. No selection by measured hits. Use original prepared SMILES, current Q23 box/receptor, chirality-preserving reference graph mappings only after pooling. Evaluate Top1/3/9 and native SDF PB-valid/Joint1 where the selected candidate has native coordinates. Report any missing modes, failures and all exclusion reasons.

After observing median local strain 31.50/43.85 kcal/mol in PB2/Panel and saturation of the bounded arm, add one diagnostic only: subtract the minimum strain of the same three poses before the fixed 0.15 × tanh(Δ/5) transform. No retuning. Absolute MMFF energies for a ligand state share a reference; pose-specific relaxed local minima do not.

After coverage replay found PB2 10/11 Top9 losses still contained a hit among the 80 inputs, evaluate an exploratory rank-one-preserving quota of one or two diverse poses per input stream followed by G1 fill. Apply to both single (seed stream) and multi (conformer stream). Keep the same absolute 2 Å cutoff, no crystal signal and no new docking. Do not use this as prospective evidence.

## Verified scope and decisions

**Implemented opt-in only:** `tools/fdprep state-library parents.smi -o library --conformers 8 --conformer-relax mmff94s --binary PATH`. External pinned RDKit/Meeko only. No Rust runtime or PTX change. Same state, fixed stereo, full explicit-H optimization, no fallback. Attempt energies and failure statuses in receipt; no MMFF energy is exported as Vina. Production deduplication keeps first representatives. Pilot uses energy order instead. Neither specifies pH or tautomer populations.

**Prep evidence:** 86 eligible Panel parents × eight attempts. First bounded replay exposed a historical truncation at 64 graph symmetries: 1EPR needs 384, 1ODX and 1ODW 288. Bounded exact matching now detects overflow above 512; no match enumeration for a single attempt or explicitly disabled deduplication. With 500 MMFF iterations 1HXW failed all eight and blocked publication as designed. Testing identical embedded blocks with 1,000 iterations and unchanged tolerances converged 8/8. Full regeneration at 1,000: 559 accepted, 125 duplicates, four embedding failures versus 604/80/4 unrelaxed. Four-parent real input twice: 24 accepted, eight duplicates, all library/receipt files byte-identical. Not a claim that fewer or lower-energy conformers dock better.

**Fixed pose strain:** `data/local/quality33/strain2` used 6,435 native poses and checked SDF serial maps and heavy xyz against the Q26 sources. First pass omitted 225 poses with stereo-defining H. Corrected by carrying those H through the heavy-coordinate update and validating stereo before and after force-field relaxation. 6,298 successful energies; 135 Panel poses on nine legacy inputs rejected by RDKit valence/kekulization or state checks, two isolated relaxations did not converge. No charge invention. An incomplete triple receives unchanged MS3 for all candidates. Complete PB2/Panel slots 1,538/1,540 and 560/605. Full PB2/Panel symmetry Top1 hits: MS3 890/371, bounded strain 884/371, linear strain 857/376, centered bounded 873/378. PB2 Joint1 862/856/829/845 respectively. Large common strain offsets saturate tanh; centering did not fix transfer. On 305 complete slots with a sampled free-state reference, subtracting a shared reference did not change any linear energy ordering. No scoring adoption.

### CH84–95 replay controls

`pair33.py` now joins PB checks by target, seed and arm, preserving every
original docking column including winner, candidate and effort. It rejects
duplicate, missing or changed trials, inconsistent nested hits, nonfinite RMSD,
and Joint1 not equal to the **same winner's** Top1 and PB-valid conjunction.
A corrupted nonhit with `joint=1` and one evaluation previously passed.
`check33.py` rechecked 840 + 2,170 + 1,260 archived tasks and reproduced the
verification CSV; all four paired tables also replayed byte-for-byte. This
checks archived outcomes, not a fresh PB calculation, new GPU run or blind
validation. Do not transfer the later PB308 leakage subset across preparations.

### Matched-limit CUDA pilot

Seed schedules 42–46 plus 1,000 times stream number. Same requested chains 4×256, local 128, MC 30, ordered OPT00, 4×20 G1 candidates then common 2 Å greedy direct heavy diversity. First stream is shared: seven unique tasks, not eight, per pair. Numerical effort is close, **not identical**; changing conformer changes the input digest and may change initialization streams. Rigid and flexible geometry can change together. These are not the original crystal starts. All 4,270 unique measured tasks passed native local winner graph, stereo, serial, coordinate and input checks. Three 5-task warmups excluded. No throughput conclusion.

| Eligible paired slots | Top1 single → multi | Top3 | Top9 | pool hit | Top1 paired 95% CI, pp |
|---|---|---|---|---|---|
| Panel pilot 24/32 ×5 |61→71|83→85|92→93|—|−0.83…+20.83|
| Panel remainder 62/89 ×5 |165→181|191→208|231→245|—|+0.65…+10.65|
| Panel pooled 86/121 ×5 |226→252|274→293|323→338|384→397|+1.63…+11.17|
| PB2 pilot 36/48 ×5 |103→100|128→121|143→136|153→159|−6.67…+2.78|

Eligibility: 13 Panel targets with stereo-defining explicit H outside the pilot index mapping, 22 Panel and 12 PB2 with fewer than four representatives. The three sets are disjoint. No replacement or claim on all 308. Bootstrap resamples whole targets 10,000 times with seed 20261226. Known Panel held-out subset 79→98/150 Top1; not blind external validation. Panel gain 32/loss 6, ten improved and three worsened targets. On PB2, native PB-valid 165→162, Joint1 101→96. All six Top1 losses and ten of eleven Top9 losses retained a hit somewhere in the merged candidate pool. Five Top9 losses on 7ZXV, three on 8GFD. Multi-stream quota one/two: Panel Top9 339/337 vs 338, PB2 136/137 vs 136; rank one invariant. **Do not enable automatic four-conformer docking.** Next: test pooling bias from different rigid fragment geometries versus selection/calibration without using crystal labels at inference. Separate pH/tautomer and receptor flexibility studies remain open.

### Reproduction

Scripts in `benchmarks/empirical_scoring`, run from repository root under chemistry Python; use PB environment for `pbconf33.py`. `LOCAL=data/local`, `WORK=$LOCAL/quality33`, binary pinned by `panel-ms3/paired1/plan.json`. `strain33.py LOCAL NEW_STRAIN`, `eval33.py LOCAL NEW_STRAIN NEW_REPORT`. For `pilot1`, `rest1`, `pb1`, run `conf33.py MODE BINARY LOCAL WORK/BLOCK` with `prepare`, `prepare-rest`, `prepare-pb2` respectively, followed by `dock` under the private GPU lock, `evaluate`, `coverage`, `quota1`, `quota2`. `pbconf33.py LOCAL WORK/pb1`, `pair33.py WORK NEW_PAIRED`, `check33.py WORK WORK/verified.csv`, `groups33.py WORK NEW_PAIRED NEW_GROUPS`. Use fresh destinations; do not redistribute structures.
