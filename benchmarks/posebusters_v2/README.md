# PoseBusters v2 — canonical FerrumDock pose-recovery benchmark

**Decision:** use only the final published 308-complex PoseBusters v2 cohort for
the next representative search evaluation. Keep existing panel_v1/v2 for
development/regression; do not add another new dataset now. This PR adds an
offline source manifest importer, not benchmark results or a completed
preparation pipeline.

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

## Preparation contract (next implementation step)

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
