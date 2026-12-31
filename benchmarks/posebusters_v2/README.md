# PoseBusters v2 — canonical FerrumDock pose-recovery benchmark

> **Prepared-only cutover (2026-12-18):** The current binary supports the
> externally prepared arm. Native-preparation commands and diagnostics below
> are retained only for reproducing historical results with their original
> binary. Do not substitute external preparation in a native-arm comparison.

**Decision:** use only the final published 308-complex PoseBusters v2 cohort for
the next representative search evaluation. Keep existing panel_v1/v2 for
development/regression; do not add another new dataset now. The Python tooling
imports frozen sources, prepares inputs and records docking/evaluation attempts.
Its implementation is not evidence of benchmark results or scientific qualification.

## Source and freeze

Buttenschoen, Morris & Deane, Chemical Science 15, 3130–3139 (2024),
[doi:10.1039/D3SC04185A](https://doi.org/10.1039/D3SC04185A).
[Zenodo record 8278563](https://zenodo.org/records/8278563), data CC BY 4.0.
Archive contains the 428 preprint structures and Astex data. Only the
[authors' final 308 PDB_CCD identifiers](https://github.com/maabuu/posebusters/files/14516485/posebusters_pdb_ccd_ids.txt)
are eligible; the authors removed crystal-contact cases during peer review
([clarification](https://github.com/maabuu/posebusters/issues/26)).
Do not rebuild or silently replace the list. Preserve upstream attribution.
Raw data and generated files remain in ignored data/local, not in git.

```sh
mkdir -p data/local/posebusters_v2
curl -fL 'https://zenodo.org/records/8278563/files/posebusters_paper_data.zip' \
  -o data/local/posebusters_v2/posebusters_paper_data.zip
curl -fL 'https://github.com/maabuu/posebusters/files/14516485/posebusters_pdb_ccd_ids.txt' \
  -o data/local/posebusters_v2/posebusters_pdb_ccd_ids.txt
python3 benchmarks/posebusters_v2/freeze_sources.py \
  --archive data/local/posebusters_v2/posebusters_paper_data.zip \
  --roster data/local/posebusters_v2/posebusters_pdb_ccd_ids.txt \
  --out data/local/posebusters_v2/source_manifest.json
python3 -m unittest discover -s benchmarks/tests -p test_posebusters_v2.py -v
```

Importer checks archive MD5, records SHA-256 of archive, roster and members,
requires 308 unique IDs, marks exact PDB overlap with current panel_v2 and
keeps every planned row. It assumes upstream per-ID protein, ligand, ligands
and start_conf filenames, and fails visibly on ambiguous or missing inputs.
Author roster attachment and archive bytes were not fetched or inspected
during authoring; operator must verify roster authenticity and member layout,
then freeze the generated digest and review missing entries before execution.
No synthetic roster or invented overlap counts.

## Preparation contract

Reuse existing FerrumDock pinned preparation and metric helpers rather than
a new chemistry engine. Use supplied protein PDB (preserve relevant cofactors
and ions; reject unsupported chemistry explicitly) and ligand_start_conf.sdf
as the independent starting conformer. Verify ligand graph, charge, stereo
and atom mapping against references; do not initialize from crystal coordinates
or optimize the box around predictions. Use the same prepared graph and
fixed receptor-frame box for every arm. Define box from reference heavy-atom
bounding box plus 5 Å padding on each face (minimum full width 20 Å per axis),
record dimensions and label as known-pocket holo redocking, not blind docking.
If a source is missing or preparation fails, retain its planned terminal row.
Do not modify the source to make a difficult case pass. Keep native chemistry
qualification separate; benchmark-only RDKit/Meeko and PoseBusters are allowed.
Pin actual package versions, input and prepared SHA-256, reference map, CLI
revision and PTX hash before running.

### External pocket sensitivity arm

The default `meeko_canonical` run requires the entire supplied receptor. For a
**separate** preparation cohort, use the pinned external environment:

```sh
p=data/local/posebusters_v2
d=$(mktemp -d "$p/pocket.XXXXXXXX")
data/local/chem-venv/bin/python benchmarks/posebusters_v2/prepare_posebusters_v2.py \
  --source-manifest "$p/source_manifest.json" --archive "$p/posebusters_paper_data.zip" \
  --data-dir "$d" --ferrumdock target/release/ferrumdock --meeko-pocket-v1
```

`prepared_pocket_v1_manifest.json` (`meeko_pocket_v1`) and `targets_pocket_v1/`
are separate from strict outputs. Meeko uses rigid macrocycles: no opening
bonds or closure pseudoatoms, and **no ring sampling**. Ligand ring geometry
comes from `ligand_start_conf.sdf`, never the reference. For each rejected
receptor residue the adapter compares raw heavy atom names against Meeko's
standard amino acid template. Only incomplete standard ATOM residues with
unambiguous names, all observed heavy atoms **strictly farther than 8 Å from
the closest point of the final box**, are eligible for omission. This is not
a guarantee of identical energetics: truncation changes the receptor model.
**CH94–95: full-roster leakage audit.** From the repository root, use the
explicit 308 manifest, not the legacy prepared-only default:

```sh
python -B benchmarks/empirical_scoring/leakage_audit.py \
  --pb2-manifest data/local/pb2-308-v1/pb2_308_bench_2026-12-24/prepared_manifest.json \
  --out data/local/pb308-leakage.json
```

The loader verifies the frozen ID set, row digest and both PDBQT digests
per target. RDKit 2025.09.5 / Biopython 1.88 replay: 25,256 dev and 12,012
held-out comparisons. Strict separation requires no matching PDB, ligand
connectivity or nonempty Murcko scaffold, best global chain identity below
30%, and complete evidence. Of 308, 196 passed against dev, 206 against
held-out and **182 against both** (`pb2_strict_against_both`). Five unresolved
ligand identities and 31 unknown-residue cases remained in the denominator
but could not qualify. These are prepared-chain comparisons (including two
cropped receptors), not full-sequence or binding-site independence. PB2 and
both Panel splits have already been examined; this is an overlap diagnostic,
not a blind test, a quality score or permission to shrink the 308 denominator.
Keep pair-level results private. A different preparation requires a fresh audit.

Protein overlap checks include both `ATOM` and `HETATM` records in file
order from the same digest-verified receptor bytes. This includes MSE chains
formerly missed by the ATOM-only parser. Unknown residues with a backbone
still block certification. Recheck older rosters before claiming independence.

**CH95 external roster preflight.** `benchmarks/empirical_scoring/independent_panel.py`
checks a named external roster against both frozen Panel splits and PB2-308.
Use `--external-manifest FILE --external-targets DIR --panel-v2-targets DIR
--pb2-manifest FILE --out NEW.json` from the repository root. The external
manifest needs a name, a `fresh: true` declaration, and a `targets` list with
`target_id`, boolean `ligand_identity_match` and `files` indexed by
`receptor.pdbqt` and `ligand.pdbqt`, each with a `sha256` string. Inputs are
under `DIR/target_id/`. Keep the output private. Freshness is a declaration,
not proof of blindness. A detected overlap is FAIL; missing evidence without
an observed overlap is BLOCKED. Exit 1 preserves the complete report for
both; exit 2 means invalid inputs. The current reference has **36 incomplete
PB2 records**, so no external roster can yet receive a strict PASS. Do not
drop these records; qualifying requires reviewed additional evidence and a
new reference version. Two negative controls (known overlap, missing input
evidence) exercised 858 comparisons; no independent docking was performed.

**Separate side-chain recovery experiment (Speed37).** Keep the frozen 139-target
pocket comparison unchanged. For rejected inputs only, test offline PDBFixer
1.12.0 / OpenMM 8.6.0 CPU with fixed existing atoms and seed 42. No reference
ligand coordinates in reconstruction, no missing residues, backbone, terminal
atoms, heterogen deletion or residue replacement. Only insert missing standard
side-chain heavy atoms in unambiguous residues with intact backbone. Preserve
original records, record added atoms and provenance separately, and re-run
Meeko, graph, coordinate and native validation. Keep original receptor for PB
reference evaluation. Modelled atoms are hypotheses, not observations. Report
coverage separately from the unmodified arm; keep all remaining rejections.

**Speed37 geometry follow-up.** The initial 40-minute job persisted 106/107
receipts: 101 modelled (6,037 inserted atoms), five rejected, 8DKO_TFB pending
separate retry. Only 12/101 passed the initial geometry-only screen; the first
failure was bond deviation for 82 and stereocentre geometry for seven. Test a
separate offline constrained fit of inserted atoms only to PDBFixer template
bond and 1–3 distances, signed stereocentre volumes and planar groups, with
clash penalties and displacement restraint. Keep the same final geometry and
native validation gates. No crystal ligand coordinates or pose ranking.

The initial, **unrefitted** pass (`data/local/speed37/rescue/verified.json`)
accepted six of 101 generated structures: 6YR2_T1C, 7F51_BA7, 7LOE_Y84,
7N4W_P4V, 7UYB_OK0 and 8EX2_Q2Q. Across these, 50 synthetic atoms in 13
residues, no omissions; original evaluation receptor and prepared hashes
rechecked. First failures in full check order: bond deviation 62, heavy clash
25, stereocentre 4, other short contact 3, Meeko parse 1. Counts differ from
the geometry-only screen because clash checks can reject first. Separately,
all nine historical writer failures reproduced an untyped Na (Z=11) as the
first untyped atom. No aliasing to nitrogen or removal was applied.

The separate 8DKO_TFB retry completed the 107-target inventory (102 models,
6,275 inserted atoms total; five rejected). It failed the original GLU A210
bond check, then passed `template_fit_v1` with 238 inserted atoms across 58
residues, no omissions and maximum checked bond deviation 0.0114 Å. Largest
inserted-atom displacement from the initial model was 2.164 Å, not an error
relative to observed coordinates. This is not evidence of rotamer accuracy.

Final `template_fit_v1` preparation: 69/102 models passed (including all six
initial successes), 3,746 inserted atoms in 1,034 residues. Of 33 remaining
model failures, seven failed geometry, eight Meeko parsing, seven atom typing
(six Na, one Cu), ten residue/omission policy and one ligand triple BRANCH.
Together with five not modelled this leaves 38/107 unresolved. The local
`data/local/speed37/ledger.py` audit verified prepared hashes, original
reference and receptor hashes, no omissions and disjoint recovery arms.
Across the 308 IDs, 139 frozen + 69 refitted + 2 single-axis = 210 IDs
with prepared inputs; 98 rejected. This inventory is not a pooled benchmark
or evidence of docking success. The experimental fit and axis runners are
local, not default preparation policies.

**Speed37 ligand audit.** All five start/reference mismatches reproduced on
hash-verified sources: three phosphorus stereo differences and two cases where
RDKit retained a stereo-defining H and an additional E/Z assignment in the
start only. Do not strip this information. Meeko 0.8.0 deliberately represents
an internal alkyne's relative rotation by a central triple-bond BRANCH and
freezes both adjacent singles. This conflicts with fdmol-v1 for 7ZHP_IQY and
8A2D_KXY. Test a separate single-axis sensitivity arm: before building the
Meeko tree, substitute exactly one adjacent non-ring single bond (lower input
index of the two alkyne carbons), retaining the same DOF count. Require
unchanged start coordinates, graph, typing, charge and native validation.
This is not an equivalent rotation for non-collinear coordinates. Never edit
the bond order or pool these results with the frozen comparison.

Local `alkyne_single_v1` result (`data/local/speed37/axis1`): both inputs
passed native inspection/scoring, reference graph and symmetry checks with no
receptor omissions. Zero-based start indices: 7ZHP_IQY (3,11) → (3,4), 5
active torsions; 8A2D_KXY (31,32) → (26,31), 10. Meeko setup coordinates,
types, charges, ignored flags and total BRANCH counts matched the respective
unmodified setups. All five prepared-file hashes per target were rechecked.
This is preparation evidence only, not a pose recovery or validity result.

`receptor_info.omitted_residues` reports identities, missing names, omitted
heavy serials and minimum distances. Retained heavy coordinates must match
the source multiset. Unsupported heterogens are not an omission category.
The score/inspect gates, start/reference stereochemistry check and original
PoseBusters conditioning receptor remain mandatory. Do not pool arms, change
the denominator, or reuse a prepared manifest with a different target tree.

Independent preparation diagnostics: the joined `--native-prep` run records only
its first failure. `collect_preparation_diagnostics.py --source-manifest M --archive Z
--joint-prep-manifest J --ferrumdock BIN --out NEW.json [--stage-timeout 60]` runs three
stages per source row regardless of the others: raw reference/start identity, native
`prepare-ligand-native` on the start SDF and native `prepare-receptor-native` on the PDB,
with options from the joined manifest's recorded policy (same `native_policy_args` as the
combined command; no cache directory). Inputs are pinned: archive and source digests,
executable digest equal to the joined manifest's, `rust_native` arm and identical ordered
target ids; any mismatch or duplicate is rejected. Statuses are `pass`, `fail`, `blocked`
(source role gap, unsupported CLI switch, or the box-scoped `--omit-incomplete-outside-box`
policy without a valid reference box) and `timeout`; joined decisions are copied unchanged.
A stage killed by a signal (negative exit code) or that could not be executed (exit
126/127) is `blocked` as `cli_unrunnable`, never a scientific `fail`.
`hetero` counts HETATM groups per residue name by the named method
`any-hetatm-atom-inside-reference-box-v1` (any atom in the closed reference box, no
padding), with `unknown_box` when the box is unavailable. Output is exactly the
`fd-pb2-stage-diagnostics-v1` input of `audit_preparation.py`, is exclusive-create and
host paths are scrubbed from reasons. It is local diagnostic evidence, not admission.

Native receptor policies are opt-in and recorded in the manifest
`native_preparation_policy` (`hetero`, name, CLI preflight). The default
rejects every receptor HETATM. `--allow-fixed-zinc` (`hetero=fixed-zinc-pdb`)
and `--allow-fixed-divalent-ions` (`hetero=fixed-divalent-pdb`, Zn/Mg/Ca/Mn,
CLI #227) are native-only and mutually exclusive; the builder scores with
Vina, matching the CLI's Vina/Vinardo-only restriction. A binary lacking the
requested switch fails the run before any target.
`--model-gol-oh` and `--retain-peg` are independent native-only opt-ins,
both off by default. The former requests retention of eligible complete EDO/GOL
and modeling of exactly one otherwise missing GOL OH; the latter requests PEG
retention. The harness records distinct versioned policy segments and forwards
only requested switches to the receptor and joined commands. Each requested option
requires its versioned native report, including an explicit zero count and empty
list when absent (whereas fixed-ion fields are omitted by the CLI when zero ions
are retained); unrequested selection fields and unrequested, duplicate or
conflicting option provenance tokens (including opposite fixed-ion policies) are
rejected on the composed gate. GOL modeled OH rows require explicit
`model`/`chain`/`residue_seq`/`insertion_code` keys and are checked against the seven observed
hydrogens and their group identities; PEG groups require the CCD heavy atoms and
either modeled hydrogens or the complete observed set. The receipt validates
reported identities and finite coordinates, not the scientific placement itself.
`--observed-v2000-carbon-stereo` (ligand) and `--retain-edo-gol` (complete
neutral unlinked EDO/GOL kept as fixed receptor atoms, never omitted) are
independent native-only opt-ins; each adds a policy-name segment and, per
prepared row, a `native_preparation_receipt` with the CLI-reported options,
observed-parity source atoms and retained-group source/output serials.
`--retain-sulfate` (complete standalone SO4 kept as fixed receptor atoms, CLI
`--retain-sulfate`) is a third independent native-only opt-in: it adds a
`sulfate=retain-so4-ccd` policy segment, does not imply or require
`--retain-edo-gol` or a fixed-ion option, and its receipt (policy `so4-ccd-v1`,
approximate charge domain, group count, five-atom source/charge/output arrays)
is validated field by field against the CLI's emission (SO4 residue identity,
CCD atoms `S,O1..O4`, formal charges `[0,0,0,-1,-1]` and total -2, declared charges
null or equal, finite partial charges whose sum equals the total and conserves -2
within 1e-5, distinct positive lines/ordinals/output serials); a count of 0 is an
explicit empty receipt and a missing or malformed receipt fails the row (an older
CLI is never read as zero sulfate). The EDO/GOL receipt validates the report
envelope, policy `edo-gol-ccd-v1`, count equal to the groups, the complete CCD
heavy-atom identity and every group, and records
`retained_solvent_hydrogen_provenance`: `none` (a true zero: no retained group),
`observed-source` / `modeled-heavy-only` / `mixed` (the complete CCD hydrogen set per
observed group: carbon hydrogens `merged-into-parent` with parent output serial and
finite transferred charge, oxygen hydrogens `retained` with their output serial), or
`unknown` only when every group is an older-CLI group lacking both source-hydrogen
fields. A half-present field, a mix of older and current groups (in any order), a
partial or contradictory hydrogen set or any NaN/inf/bool/non-integer value fails the
row. A requested stereo receipt must carry the observed-parity policy and
coordinates ids and positive unique source atoms. When `--omit-incomplete-outside-box` is
requested, the receipt also carries `incomplete_residue_omission`, a derived
audit observation (no gate, no changed prep option) read from
`complex-preparation.json:receptor.omitted_incomplete_residues`:
`status` `none` (key present, empty; `count` 0), `omitted` (`count` > 0, with up
to 64 listed `chain/resseq/insertion_code/resname` and `residues_truncated`) or
`unknown` (key or report absent, e.g. an older CLI; `count` null, never zero).
`--retain-dms` (standalone neutral DMS kept as fixed receptor atoms with approximate
charges, CLI `--retain-dms`) is a fourth independent native-only opt-in with a
`dms=retain-dms-ccd` policy segment; the default policy name and CLI command are
unchanged. Its receipt (policy `dms-ccd-v1`, charge domain
`native-gasteiger12-dms-approx-v1`, group count, groups) is validated against the CLI's
emission: residue `DMS`, atoms `S,O,C1,C2`, exactly four united-atom output serials,
mandatory `hydrogen_source`/`source_hydrogens` (`modeled-heavy-only` with an empty list, or
`observed-source` with the six `H11-H13,H21-H23` in CCD order, each `merged-into-parent`
with the matching carbon's output serial, a finite `transferred_charge_e` and a null or
zero declared charge), distinct source lines/serials and output serials across groups, and
disjoint output serials/source lines against any EDO/GOL or SO4 groups. The report options
must carry `retain-dms=dms-ccd-v1` iff groups exist and `dms-hydrogens=observed-complete-v1`
iff a group is observed; the receipt adds `retained_dms_hydrogen_provenance`
(`none` for an opted-in true zero, `modeled-heavy-only`, `observed-source`, `mixed`). A missing,
malformed or contradictory receipt, including an older CLI, fails the row and is never
read as zero DMS. Every entry is validated and counted (only the first 64 are listed). A malformed entry, or a present but wrongly typed report/`receptor` object, fails that row like other receipt errors; only a truly absent report, `receptor` or key is `unknown`. Results prepared under
different policies are separate and must not be pooled; every planned row,
including failures with their `failure_stage`, stays in the denominator.

## Frozen evaluation (defer execution until search is implemented)

- Two initial arms only: current standard MC/opt00 and selected
  steric-cooperative-v1 (#194), same scorer (Vina), geometry and seeds
  42–46. Compare the same backend; CPU reference first if needed, CUDA vs
  CUDA once the resident implementation exists. No hidden CPU fallback.
- Fixed total counted objective/gradient budget including all promotion,
  restart and refinement work; compare equal-work and separately measured
  equal-wall-time endpoints. Do not equate chains/proposals with evaluations.
  Freeze exact cap and policy before evaluation; no tuning on PB outcomes.
- Primary endpoint: Top-1 receptor-frame symmetry-corrected heavy-atom
  RMSD <= 2 Å AND PB-valid on that same pose. Secondary: Top-1 RMSD-only,
  Top-1 PB-valid, Top-9 joint success (same pose passes both), direct RMSD,
  per-check failure, time and evaluation counts. Use independent
  PoseBusters redock configuration with original conditioning receptor and
  reference ligand; record version, exact checks and per-pose output.
  Use validated graph/stereo-aware symmetry RMSD without ligand alignment.
  Evaluate native output ranks; no RMSD oracle reranking.
- Keep all 308 targets × five planned seeds per arm in official denominator,
  including preparation failures, unsupported molecules, missing results,
  and timeouts. Report completed/scorable counts separately. Also report
  predeclared exact-PDB-nonoverlap subset, and audit protein family and
  ligand scaffold exposure before calling it independent confirmation.
  Do not claim absence of related targets from exact-PDB exclusion alone.
- Bootstrap paired differences at target (or family-cluster) level, not
  individual seeds. Report torsion strata 0–2, 3–6, 7–12, 13+, and per-target
  receipts, first-result/total time and resource evidence. No promotion
  of experimental default until criteria are frozen and tested.

Scope: one benchmark, no additional cohort, no benchmark runs or large
data commits in this PR. Existing search policy handoff #190 remains
responsible for algorithm implementation.

Native preparation also accepts the independent ligand opt-in
`--observed-v2000-phosphorus-stereo`. It requires CLI support and records the
native phosphorus policy and source/prepared atom-map receipts, including an
explicit empty list when no phosphorus centers were admitted. It can be
combined with the carbon stereo and receptor options; diagnostics replay the
same resolved ligand policy.

A prepared native row may carry an optional `native_structure_counts` object with
`receptor` and `ligand` entries: the formal charge sum, reported structure counts
and digests from a digest-bound report. An absent field, role or entry means
unknown, never zero.

## Runner receipts and offline checks

`run_posebusters_v2.py` defaults to full-cohort scope: exactly the frozen author
roster's 308 distinct target IDs, seeds 42–46 in order, nine requested modes and
PB evaluation. Supply `--expected-roster` with the reviewed author roster file;
the runner checks exact membership, not just count or identifier grammar, and
records its SHA-256. The operator still owns roster authenticity. Failed
preparation and missing-source rows must remain in the prepared manifest.
Roster and prepared-manifest receipts hash the same byte snapshots that are
parsed and validated. `exact_roster_checked` describes the selected target set;
a smoke subset can pass `roster_membership_checked` without being the full roster.

Starting coordinates need not match the crystal. The evaluator checks prepared
heavy serial order, elements, finite reference coordinates and the graph-map
bijection. Add `--verify-reference-graph` to check heavy-atom connectivity,
indices, elements and reference coordinates against the evaluation SDF with
RDKit. This does not certify stereochemistry or prove how a conformer was
generated. Crystal coordinates are not supplied to the docking search.

Use `--smoke` for diagnostic runs, including partial manifests, alternate seeds,
fewer requested modes or `--skip-pb`. A positive `--max-targets N` implies smoke scope,
even if N does not truncate the manifest. The retained `--require-full-cohort`
flag explicitly requires full scope and conflicts with either smoke option.
Existing budget, backend, scorer, optimizer and `--no-resident-mc` flags retain
their names. Zero budget overrides leave the engine default in effect; no
budget or seed is silently reduced. Resident MC is omitted for CPU and AD4,
with requested/resolved policy and reason recorded. This runner uses the legacy
`dock` CLI and its JSON manifests; it does not request canonical dataset output.

For example, after separate source/preparation validation:

```sh
data/local/chem-venv/bin/python benchmarks/posebusters_v2/run_posebusters_v2.py \
  --manifest data/local/posebusters_v2/prepared_manifest.json \
  --expected-roster data/local/posebusters_v2/posebusters_pdb_ccd_ids.txt \
  --ferrumdock target/release/ferrumdock \
  --pb-python data/local/pb-venv/bin/python \
  --out-dir data/local/posebusters_v2/run_receipts
```

Here `data/local/chem-venv/bin/python` denotes the pinned chemistry interpreter
with RDKit 2026.9.3 (the preparation environment also pins Meeko 0.8.0); adapt
the relative environment location to the reviewed installation. The outer
interpreter computes symmetry RMSD, while `--pb-python` independently selects
the PoseBusters environment and reconstructs predicted SDFs there. Full runs
require a successful outer RDKit import and symmetry-capability probe before
creating output or starting helpers/docking. A healthy PB helper alone is
insufficient. `--smoke` permits direct-only evaluation if outer RDKit is absent;
its symmetry/joint endpoints remain unavailable. Per-target unavailable
symmetry remains distinct from a missing run-wide evaluation environment.

Each selected target × seed must have exactly one terminal record. Prepared
artifact or digest failures are `input_failed`; docking failures, timeouts and
result/manifest/PB evaluation failures are `dock_failed`, `timeout` and
`eval_failed`. Every terminal remains in the overall, nonoverlap and stratum
denominators to which its target belongs. `prepared_only` uses preparation
status, so it includes every failure after successful preparation. A terminal
identity check detects missing, duplicate, substituted or nonterminal records.
Only explicit `exact_pdb_overlap: false` establishes nonoverlap. Absent flags
stay out of that subgroup; omitted torsion strata count as `unknown` rather
than disappearing from the stratified denominator. The runner rejects
inconsistent subgroup assignments across seeds, malformed boolean endpoints,
and negative or nonfinite RMSDs and durations. Missing measurements remain
unavailable, not successful observations.

The paired reader recomputes modern summary values using the runner's
aggregation and deterministic target bootstrap. It checks supplied counters,
subgroup membership, percentages, intervals and timing summaries. Abbreviated
receipts may omit optional metrics; a supplied null is not an omitted field.
Legacy receipt mode checks planned/status counts but does not reinterpret
historical endpoint denominators. Replaying aggregate values does not rerun
docking or re-evaluate PoseBusters.

The summary keeps schema `fd-posebusters-v2-summary-v1` and declares endpoint
semantics as `fd-posebusters-v2-metrics-v2`. It records scope, requested options,
resolved resident policy, PB version, plan coverage, executable/prepared-manifest
hashes, roster receipt and the compressed records' hash. The `ferrumdock`
executable is hashed once before any run, has no expected digest and is not
rechecked. For each prepared target, the runner verifies `receptor.pdbqt`,
`receptor.fdmol`, `ligand.pdbqt`, `ligand.fdmol` and `box.json` against the
digests in `prepared_sha256`. A row's `prepared_sha256` field copies those
declared digests, which are verified only when input validation passes. The
computed values are in `input_sha256`. The runner also hashes
`ligand_graph_map.json`, `crystal_ligand_heavy.json` and the `ref_sdf` and
`rec_pdb` files named by the graph map. These four have no expected digest for
comparison. Input hashes are taken once before the target's seeds run, and later
reads are not rechecked. Rows that fail input validation may hold only some of
these hashes. An attempt that reaches result evaluation hashes its poses and
engine manifest before scratch cleanup when those files can be read. These two
hashes are records with no expected value. `wall_seconds`, `wall_median_s` and
`wall_p90_s` include any wait for the `--gpu-lock` file and do not support a
per-device throughput claim. Receipts contain basenames and digests, with no absolute
machine paths or raw subprocess/exception messages; failure details remain in
the hashed prepared manifest where applicable.

A `dock_failed` row from a nonzero exit or missing poses keeps its status and
planned denominator and adds the engine's own receipt: `engine_receipt`
(`valid`, `absent` or `invalid`), `engine_status`, `engine_exit_code`,
`run_manifest_sha256` and the same stored metrics as completed rows
(`search_seconds`, `total_evaluations`, ...). Digest, parse and metrics derive from one read of the
manifest bytes (the same extraction `_read_manifest_metrics` uses); a non-string
or unknown status makes the receipt `invalid`. Without a valid manifest they are `null`
(unknown), never zero. `engine_inconsistency` lists a declared status/exit-code
mismatch, a declared exit code that differs from the process return code, or a
`completed` manifest on a failed row. Subprocess stdout/stderr is not stored.

Engine metric dispatch accepts only `fd-dock-run-v1` and `fd-ad4-dock-v1`.
Their search timings, execution labels, precision and evaluation counters have
different locations and meanings. Missing quantities stay JSON null, including
Vina search precision and AD4 total evaluations; joint and energy-only counts
are separate. Invalid manifests become evaluation errors. An unavailable
symmetry method leaves symmetry/joint endpoints null and cannot count as a hit;
the available direct RMSD and PB-only endpoints remain separate. Aggregate
unavailable/timing counts accompany planned denominators.

Required PB binary columns come from the installed redock configuration.
Missing, NaN and nonbinary values fail closed. PB RMSD is separate from
geometry validity. Per-pose check maps and failed/missing check names are
retained; unique contiguous PB positions and exact returned-pose cardinality
preserve rank. Top-9 joint success requires the same pose to satisfy both tests.

Use fresh output locations. Existing receipts, including dangling symlinks,
are rejected before work. Completed files are staged privately under the output
directory, then published with atomic no-replace hard links: compressed records
first, `summary.json` last as the completion marker, bound to those records by
SHA-256. No partial or empty summary is exposed. Competing outputs and unrelated
files are preserved. Exceptions and interruptions remove only private staging;
a failure between the two links may leave complete records without a summary.
Such a run is incomplete and requires a fresh output location. Final paths are
never deleted for rollback because they may have been replaced by another writer.

### Opt-in durable resume

By default nothing changes: no journal is written and existing receipts are never
overwritten. `--journal` (new run) or `--resume` (reopen) adds a private
append-only `.runs.journal` (mode 0600) beside the receipts. It is not a result
artifact and the summary/records schemas are unchanged. `--journal` refuses an
existing journal; `--resume` refuses a missing one and any committed
`summary.json`, checked again once the journal lock is held. A run without either
flag refuses a directory that holds a journal.

- Each frame is `sha256 body` on one line with sequence number and previous
  checksum, fsynced before the runner makes progress. The header binds the
  normalized policy digest: manifest digest and published basename, roster,
  binary digest and published basename, `--max-targets`, backend, scorer,
  optimizer, seeds, modes, budgets, timeout, scope, RDKit version, plan and the
  source digests of the files actually imported: runner, journal,
  `compare_engines.py` and `run_external_panel.py` (which compute row content)
  and `freeze_sources.py` (plan admission and roster coverage). Identity and
  static row fields compare as canonical JSON, so `1`, `true` and `1.0` differ.
  Any difference is `identity_mismatch` (header) or `foreign_row` (row).
- The PoseBusters version is not part of the header. It is recorded once in a
  separate `pb` frame and compared with the helper of a resumed run that still
  has unreplayed rows (`identity_mismatch` on a difference). A complete
  journal, with every row replayed or a `final` marker, needs no helper and
  publishes the journaled version. The version must match `--skip-pb`: none
  without PoseBusters, a nonempty version string with it. A journaled `pb` frame that
  does not is `corrupt`, refused before any helper starts, also for complete
  and `final` replays; a helper version that does not is refused
  (`identity_mismatch`) before it is journaled.
- Replayed rows must also hold values that the producer for their status could
  have written, checked before any new work and before the file is modified:
  input digests (none for `prep_failed`/`missing_source`; the recorded prefix,
  in validation order, for a partial `input_failed`; all nine for docked rows,
  with prepared files equal to their declared digests), finite non-negative
  float timings and RMSDs, integer exit codes and counts, failure receipts,
  exact failure reasons, evaluation stages, PoseBusters pose-check lists
  consistent with the top-1/top-9 fields and `--skip-pb`, every evaluated field
  of a completed row, and no other fields. Engine metrics that a manifest
  schema does not serialize must be null wherever metrics are present. A
  valid failed-dock receipt has an exit code exactly for `fd-dock-run-v1`, and
  its ordered `engine_inconsistency` list is the one the runner derives from
  the engine status, declared exit code and process exit code. A Top-9 RMSD
  never exceeds its Top-1 value and equals it for a single pose, a measured
  symmetry RMSD never exceeds the direct RMSD of the same rank, and a Top-9
  joint hit needs at least one PoseBusters-valid pose. RMSD cutoffs are not
  re-derived from the stored rounded values in either direction: the joint test
  uses the unrounded RMSD of pose atoms looked up by template serial, while the
  stored RMSDs are rounded and may use the renumbered-serial fallback, so a
  joint hit beside a stored Top-9 symmetry RMSD above 2.0, and a single valid
  pose stored at exactly 2.0 without a joint hit, are both valid rows. A helper transport fault on a run with
  `--skip-pb` is impossible, as is any restart following it. Rows of one target must share their
  input outcome, and a partly finished target must reproduce it on resume.
  Violations are `foreign_row`, or `identity_mismatch` for a changed input outcome.
- A dock attempt journals `start` before launch and its exact terminal row
  (including failed-work receipts) after it. Reopening accepts only an exact,
  in-order prefix of the planned target x seed identities; replayed rows are
  never re-docked or re-evaluated, and prepared inputs of a partly finished
  target must still match their journaled hashes.
- Helper recovery continues across `--resume`. A `restart` frame is journaled
  between attempts after each counted restart. Replay recovers the restart count
  and an unrecovered transport fault from the stored rows: an `eval_failed` row
  with `failure_reason` `result evaluation: PoseBustersTransportError`. A
  helper-reported evaluation error (`result evaluation: RuntimeError`) is not a
  transport fault. The resumed run applies the same rule as an uninterrupted
  one: the next prepared attempt first uses the one restart, or, if it is spent,
  aborts without a summary before dispatching or journaling that attempt.
  A restart inside an open attempt, without a preceding unrecovered fault, or
  beyond one per run, a docked attempt after an unrecovered fault, and a `final`
  restart count that differs from the journaled restarts are all `corrupt`.
- On the journaled path a replacement helper must report the journaled
  PoseBusters version, consistent with `--skip-pb`. A mismatch, including a
  missing version, raises `identity_mismatch` before the restart is counted or
  journaled and before the next attempt journals `start`. The rejected helper is
  closed and the journal keeps its committed rows. The restart allowance stays
  unspent, so a later `--resume` with a matching helper recovers. The
  unjournaled path binds no version. It accepts the replacement helper and the
  summary records the replacement version.
- Typed refusals (`run_journal.JournalError.reason`) replace guessing: `locked`
  (one exclusive `flock` writer), `corrupt`, `duplicate_row`, `foreign_row`,
  `non_prefix_row`, `unresolved_attempt` (a started attempt without a terminal
  row, whose work is unknown), `identity_mismatch`, `committed_summary`,
  `journal_exists`, `journal_missing`, `unproven_publication`, `too_large`, `io_error`.
  Frames are capped at 1 MiB and the journal at 3 x planned rows + 3 frames
  (256 MiB), checked by writer and reader before any decode; non-finite or
  over-nested JSON and mistyped fields are `corrupt`/`foreign_row`. Each frame
  kind has an exact field set, and the `final` timestamp and digests are typed.
  Only unterminated bytes that the writer can leave are a torn write: a prefix
  of the checksum, or the full checksum, one space and a prefix of a compact
  JSON object (a complete one must pass its checksum and the chain). Reopening
  never modifies the file. The torn bytes are truncated only by the resumed
  run's first append, after every replay check. Any other damage, or torn bytes
  after the `final` marker, fails closed without modifying the file. A hard
  crash during an attempt therefore leaves an `unresolved_attempt`; use a fresh
  output directory. A dock attempt's terminal row whose frame would exceed 1 MiB
  is refused as `too_large` after its `start` frame is durable, and the writer
  then refuses every later append. That run stops without a summary and can
  leave an `unresolved_attempt` for `--resume`. Use a fresh output directory for
  it too. The frame cap applies only to the journaled path.
- A `final` frame (row count, rows digest, summary digest, timestamp, helper
  restarts) is made durable before the records/summary links. After a crash
  between the links, `--resume` rebuilds the summary from journaled rows and
  publishes only if the digests, and any existing `runs.jsonl.xz` content, match
  exactly; otherwise it fails closed. Existing records are read once through a
  no-follow descriptor, checked by bounded streaming xz decode, and the summary's
  `records_sha256` is the digest of exactly those verified bytes. Concurrent
  replacement of `runs.jsonl.xz` by another writer during recovery is
  unsupported: a replacement after that read is not detected by the runner and
  leaves a summary whose `records_sha256` no longer matches the file. Files are
  fsynced before linking and the directory is fsynced before the `summary.json`
  marker link and after it. A complete journal resumes with zero replay and
  starts no PoseBusters helper. The journal lock is released even if private
  staging setup fails.

The helper interpreter keeps its lexical venv path rather than resolving its
executable symlink. Helper responses have a timeout and 4 MiB limit; cleanup
waits ten seconds for EOF, then kills and waits at most five seconds. Transport
faults (including write/flush failures) kill and reap the helper and clear its
response buffer before attempt cleanup. The affected row is `eval_failed`;
before another prepared attempt the runner permits one helper restart per run,
recorded as `posebusters_helper_restarts`. It never repeats a docked seed.
Unavailable recovery or a second fault requiring recovery aborts without a
summary. A helper-reported evaluation error stays a per-row failure without
restarting a healthy helper. An evaluation response that parses as JSON of a
non-object type, or as an object without the expected fields, is a transport
fault and follows the same recovery on the journaled and unjournaled paths.
Interruptions propagate after helper cleanup.
Attempt scratch is removed after each terminal, and dock stdout/stderr are
discarded to avoid accumulating captured logs.

```sh
git diff --check
python3 -m unittest discover -s benchmarks/tests -v
```

These offline synthetic checks establish Python accounting and receipt
contracts only. No real cohort, helper-environment qualification, matched-budget
cooperative-policy comparison or docking performance was measured here.
