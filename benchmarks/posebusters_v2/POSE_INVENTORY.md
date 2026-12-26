# PB2 pose inventory — Speed40

## Round 23: separate mixed-policy panel

The 292-target figure below is historical. Recovery22 introduced 14 more
full-scope hypotheses and two explicitly cropped models. 306 full-scope is
not 306 unaltered structures: e.g. 7XRL excludes an original link. 7M31 and
8F4J still lack full-receptor reconstructions. The later three-seed
[GPU comparison](../results/pb2_308_gpu_rematch_2026-12-25/RESULTS.md)
uses 275 biological, 31 experimental and two pocket-only targets. On those
saved coordinates, a separate same-pose RMSD ≤ 2 Å plus PB redock audit gave
G0 vs G1 Top1 467 vs 498, Top3 639 vs 655 and Top9 728 vs 741 per 924
trials (15 identity exclusions counted as misses). Target bootstrap 10,000
resamples, seed 20261226: Top9 +1.41 pp, 95% percentile CI −0.11 to +3.14;
no established Top9 superiority. See [score correction and fresh replay
protocol](../../docs/quality-round-23.md). Do not mix with prep12 below.

## Historical receptor-only evidence (PB2-308-v1)

Recovery20 added a pinned, explicit no-boric-acid 7Q27 model. Recovery21
adds 7TOM with two LPP completions, unknown SF4 Fe charges and enforced
AD4 rejection (292/308 historical receptor union across policies, not a
single protocol). No new dock or RMSD/PB result;
this does not change the single-policy denominators. The 56 checked 8F8E
terminal variants are one already represented target. See
[fdprep](../../docs/fdprep.md) for model differences and exclusions.

## Full-roster comparison

**Clean restart, not an aggregate of pilot arms.** Reserve
`data/local/pb2-308-v1/` exclusively for the new cohort. Initialize from the
pinned author roster and Zenodo archive only. Keep raw receptor/start input
separate from reference labels; derive the known box independently. Do not
import earlier prepared structures, predictions, SDFs, rank changes, CSVs,
metrics or binaries. Keep Speed19/36–40 in place as historical experiments;
Speed40 recovery trials qualify methods only. `speed40/full308.py` is a
historical cross-arm diagnostic, not the new report. Do not use it for v1.

Before launching v1 freeze a single preparation protocol, per-ID hashes and
one binary identity per engine. Require the exact 308 IDs × seeds 42–46,
separate engine directories, and fresh outputs. Missing outputs are misses,
not evidence that all 308 were docked. Do not replace missing FD poses with
another method's results. Only a new verified result ledger may supply SR.
Before freezing preparation, independently audit each of the 308 new raw
start/reference pairs and receptor inventories. This is a source audit only:
no legacy inputs, predicted poses, score or success rate. Keep mismatches
explicit, including if the submitted start structure has different stereo.

Provision v1 chemistry resources separately: inspect both ATOM and HETATM
residue names on all 308, fetch only missing CCD entries from RCSB into a
new cache, pin component IDs and checksums, then disable network for the
receptor audit. Run unmodified observed-receptor checks without accepting
any omitted residues. Separately audit Meeko conversion of all 308 supplied
start conformers, without using reference coordinates or suppressing cases
that fail the independent identity check. Audit diagnostics are not final
prepared inputs; conversion alone does not authorize a comparison.

The fresh default conversion audit flagged three internal alkynes, distinct
from the five identity mismatches. Audit a uniform rule over all 308: for
an active internal alkyne use the adjacent non-ring single at its lower
start-index carbon, prior to tree construction. Check unchanged setup atom
coordinates, types, charges, omissions and active count. Do not reinterpret
this as identical torsional motion. Store neither poses nor ranking results.

The first audit exposed a pre-tree vs final-tree distinction: 8G0V_YHT
would have gained an inactive axis (10 → 11). Restrict the substitution to
edges in the original final rigid-body connectivity. Rechecking all 308
preserved branch counts and exact axis sets except the intended three
substitutions (7JXX_VP7, 7ZHP_IQY, 8A2D_KXY); 305 unmodified PDBQT texts
were identical. All 308 converted, but five identity discrepancies remain.

Fresh receptor audit, 168 pinned CCD entries: 119 observed-only passes,
24 requiring omissions (not accepted), 165 review (109 incomplete pocket,
40 parsing, 10 untyped, 3 unsupported and 3 other residue mismatches).
Independently inventory standard-residue atom sets across all 308, including
those with earlier parsing failures. Rebuild only missing side-chain atoms
from the fresh raw receptor with CPU PDBFixer/OpenMM, seed 42, no ligand
coordinates, missing residues, backbone or terminal additions. Record each
receipt independently and keep every original record byte-identical. Mark
outputs as candidates pending geometry and native verification, not poses.

Of 151 flagged receptors, 142 generated 8,013 candidate heavy atoms total;
nine lacked backbone atoms, including missing carbonyl O or CA. Do not
replace these with side-chain-only candidates. Check fitted coordinates with
0.10 Å maximum added-bond deviation, signed stereocentres, planarity and
inter-residue contact >2.5 Å. Retry a failed fit once under stronger repulsion
without changing these gates. Recheck the full original-record subsequence,
then rerun the offline receptor audit for geometry passes only. Keep all
other IDs in the per-receptor ledger, including would-omit cases.

First fit: 137 passed geometry (2,040 residues, 7,533 inserted atoms; eight
stronger-repulsion retries). Five failed: one nonconvergence, four bond or
contact failures. Test an isolated diagnostic retry on these five from the
same fresh candidates: cap 600 function calls per residue, intermediate
contact restraint (2.75 Å, scale 0.045 Å), then original scale for slow
convergence. Keep geometry checks unchanged. Separate output only; no
replacement of the 308-row primary audit or automatic admission.

Post-fit audit: 119 observed passes, 98 model passes, 89 review, two
would require omissions. Three receptor passes fail ligand identity, leaving
214 candidates (118 observed, 96 fitted). A retry of 7PJQ_OWH passed
side-chain geometry but Gly A344 lacks N. The independent backbone check
covering all 20 standard residues identified 15 incomplete residues in 13
IDs; none of those IDs passed the receptor audit. Do not merge the retry.

Next: build a dedicated locked offline executable from current sources.
Validate all 308 IDs under one versioned input policy (original observed
receptor or validated inserted-sidechain model, no omissions, unchanged
start/reference identity, active internal-alkyne rule). Freeze input hashes
only after native inspection, scoring, graph checks and explicit source links.
Retain unresolved rows with reasons and separate candidate preparation from
completed docking. No experimental non-AD executable in this lane.

Fresh release SHA-256 `c5d2e68de4d618297ac3aa0d18c08393c91bcbc85520f380e972bac9bf6d64fe`.
For the v1 FD pose inventory pin CUDA ordered FP32, Vina OPT00, independent
MC 1024×15 cap 128, seeds 42–46, nine requested modes. Only freshly verified
v1 inputs are eligible. One receptor per invocation, five tasks. Audit actual
seed, input and output digests, pose/score rows, heavy serials and coordinates.
Report 308 IDs and 1,540 planned trials even when blocked. This is not an
accuracy or PB-validity measurement. No CPU fallback or synthetic poses.

`prepared/stock01/manifest.json` SHA-256
`b1bcd34b6edd42ee41d7f0d1f49c26886f9fc0fb005f411827305538a24173f1`:
308 rows, 214 native checks passed (1,070 prepared-file hashes rechecked),
94 blocked. Primary classifications, identity first: 21 linked-template,
18 untyped metal, 17 other residue, 13 Meeko component, nine incomplete
backbone, seven histidine ties (no HD1/HE2 in affected raw residues), five
identity mismatches, four geometry. Counts are mutually exclusive first
blockers, not all causes. No silent histidine assignment or partial SR.

Fresh FD stock01 ledger SHA-256
`ef2c27824d53f2f59ffbe8a4b7e1e3a2ed76e5a7b85e4c4f297df0450975e402`:
1,070 docked, 470 blocked before launch, 214/308 IDs each with 45 poses.
`pack_stock.py` checked 9,630 SDF/PDBQT serial bijections and elements,
max component difference 0.0005001 Å or less, and archive CRC. No PB validity
or accuracy inferred. Keep `reports/stock01/partial-poses.zip` immutable and
separate from any future policy. Of the 94 blocked IDs, 43 contain at least
one Na/K/Cu/Co/Cd/Ni HETATM; presence does not establish causality.

### Isolated clean ion02 protocol

Never append to stock01. Start from the clean v1 sources and validated
side-chain candidates, not any previous prepared files, poses or binaries.
Build a fresh isolated executable with explicitly tagged monatomic receptor
ions using Vina 1.2.7 non-AD metal XS Met_D dispatch. Limit to PDB-explicit
Na+ / K+ / Cu2+ / Co2+ / Cd2+ only, case-sensitive, disconnected, no LINK
or CONECT involving an ion, no implicit repair of unknown elements. Retain
raw serial, charge, coordinates and residue identity in a sidecar. Recheck
all gates including source heavy coordinates. Full roster, uniform policy;
spot-check identical ordinary inputs and predictions versus stock01 for
regression only. New measurements must not use stock01 output as input.
Keep original 308 denominator and report newly unblocked IDs separately.

Ion02 preparation: 244/308 passed native validation, 64 blocked. All 214
stock01 receptor/ligand PDBQT and box hashes matched in the newly generated
inputs; 30 additional IDs retained 77 explicit ions (46 Na, 20 K, eight Co,
two Cd, one Cu). Experimental executable SHA-256
`08e2db8502aed854a0f5efa2e22a72d8b19a72bf1a8c3de396c370dbbdf2cebf`.
Fresh ion02 GPU ledger SHA-256
`2cda9c2eaf1960cc934762fc369918bd7f7e62b77a087f5ba127251e63d1de94`:
244 distinct IDs × five seeds × nine poses = 10,980 poses. All 1,070
shared trials had identical PDBQT, SDF and score TSV hashes. Of 1,540
planned trials, 320 were blocked before launch. This is pose coverage,
not PB validity or SR. Among 30 remaining receptor parse failures, 19
involve linked fragments, seven histidine ties, three NoneType errors
and one other parse error.

Everything below refers to historical Speed40, not v1.

The legacy CCD retry restored 4/7 (20 runs, 180 poses). Three failed on
missing UDP/KCX resources. No results or pilot cache imported into v1.

Priority over rescoring: one validated FerrumDock pose set per official ID and
seed 42–46, original ranks and up to nine modes. Do not count source conformers,
crystal structures, placeholders or other engines as FD predictions. Distinguish
complete pose files from PB validity and accuracy. Preserve Speed36, Speed38,
and their different preparation policies. Audit native output hashes, graph,
atom order, coordinates, seed, score and pose counts. Keep per-ID failures in
308 and per-seed failures in 1,540. Record omissions and modelled atoms.

For remaining targets, test the conjunction of already reviewed fit and
alkyne-axis policies first. Check whether the historical prepared inventory
contains any additional usable targets, but never import unverified inputs.
Reject untyped elements, missing backbone, unknown links or stereo mismatch
rather than silently changing chemistry. Use the same frozen FD binary, search
budget and known holo box. Isolate all outputs and preserve original receptors
for evaluation. No weight fitting or reranking.

7JXX_VP7 passed the combined ligand-axis step but exposed a Na blocker.
Test isolated, experimental Vina-only support for disconnected monatomic
Na/K/Cu/Co/Ni/Cd receptor ions. Vina 1.2.7 atom_constants.h and parse_pdbqt.cpp
recognize these case-sensitive non-AD metals as XS Met_D. Preserve actual
elements, source coordinates, ionic charges and separate provenance, no
mapping to Mg or nitrogen NA, no inferred coordination bonds, no AD4 use.
Do not change the production registry. For six short-contact failures test a
separate stronger clash restraint on inserted atoms (same geometry gates).
No crystal ligand used in fitting. For baseline coverage distinguish the 23
historical pocket preparations with documented distant-residue exclusions.

## Verified starting point

`data/local/speed40/inventory.py` verified 210 unique targets, 1,050 runs,
9,450 ranked poses (nine each), native artifact hashes, input digests, seed,
rank, PDBQT atom identities and score agreement. This includes 23 historical
pocket targets, not 210 full observed receptors. Separate full-receptor retries
must replace rather than duplicate IDs in the complete-receptor inventory.
The historical preparation manifests contain fewer receptor heavy atoms for
additional candidate targets; do not import these as complete receptors.

Isolated experimental executable SHA-256
`e05f9f4616551108168cf882bcf5971b0bb32eea3354a4f2e1350a3a31b77b40`.
`metal_check.py` compared a synthetic single-ion receptor at fixed coordinates:
Mg scores agreed between executables, six additional symbols were rejected
by the baseline and reproduced the same XS metal direct score in the isolated
build. This checks type dispatch, not element-specific coordination chemistry.
Stronger repulsion restored five of six short-contact cases: 25 additional
runs / 225 poses verified, no residue omissions. 7KB1_WBJ instead exposed
missing C1 and O1 on PGE B502. Test a separate terminal-glycol modelling arm
for that case and PEG A613 on 7PGX_FMN only. Validate exact missing names
and bonds in cached CCD, sample staggered terminal conformations with CCD
bond lengths and angles on fixed observed anchors, choose by receptor-only
clashes, record synthetic atoms, rerun native gates; never use ligand
coordinates for placement. No extrapolation to long unobserved lipid tails.

`speed40/ion1` (pilot only): 25/42 inputs passed, 125 completed FD trials,
1,125 poses. Included 37 Na, 16 K, seven Co, two Cd and one Cu ions; no
residue omissions. RDKit emitted valence/kekulization diagnostics. Completion
does not imply PB validity. The job's 235-ID aggregate includes previous
pilots and is not a v1 result. Do not publish it as a full-roster run.

No changes to product metal support; use only with reviewed disconnected
receptor ions, not for ligand, bonded-metal, AD4 or ensemble workflows. Validate against the frozen binary on
a previously supported control and keep new predictions separately labelled.
