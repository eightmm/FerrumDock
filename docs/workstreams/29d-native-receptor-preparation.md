# WS29-D [P0/P1] — Native receptor preparation

Parent [#60](https://github.com/eightmm/FerrumDock/pull/60); design-only.
Baseline 1b5f07a9. Extends #30 L04–L08/L11, not a second receptor schema.
Existing gateway inspects structures, tools/prepare_input.py uses Meeko
Polymer and residue templates. Reuse graph/state/atom-map validator
with A and existing prepared input; #26/#47/#48 own scorer-specific
parameterization. E owns pocket side-chain sampling, not chemical repair.

## D01: Supported standard protein domain
Start complete ordinary amino-acid heavy atoms, explicit model, chain,
altloc selection and residue insertion/auth identity. Parse PDB and
qualified mmCIF via existing gateway; inspection alone not preparation.
Validate atom names/elements/occupancy/model, exact source heavy
coordinates and chain mapping; avoid distance-based atom identity.
Build authoritative residue and polymer graph using versioned templates,
explicit peptide links, TER/gaps/termini/caps and disulfides. A residue
number adjacency or atom proximity alone is insufficient to create a
bond. Reject missing heavy atoms, ambiguous altloc, noncanonical residues,
uncertain covalent links and unsupported metals/cofactors instead of
silent reconstruction/drop. Explicit HETATM/solvent/ion selection policy;
do not remove required cofactors or change state. No automatic backbone
repair or pH state guessing. Nucleic acids and special chemistry follow
#30 capability rows, not blanket protein template support.

## D02: H/state and parameterization
Explicit standard residue templates including terminal states and
histidine tautomer, cysteine/disulfide, acid/base charge and declared
protonation. User/source selected state fixed; unknown/ambiguous
requires explicit preparation policy or rejection. Add H via tested
local geometry without heavy atom movement, handle polar H orientation
as declared and retain parent/source mapping. Separate all-atom and
united nonpolar H policies with charge transfer ledger; preserve known
isotopes and stereo. Use scorer-specific donor/acceptor/aromatic/hydrophobe,
directional/charge groups and raw AD/XS types; validate context
and residue templates, not residue names alone. Partial charge model
and total charge verified with independently pinned reference; reject
unparameterized atoms rather than zeroing. Protein-specific energy
model needed for receptor relaxation; do not substitute ligand MMFF.
Keep preparation and rotamer state identities distinct.

## D03: In-memory receptor object
Produce immutable validated graph + conformer + profile params in
common prepared runtime, no PDBQT intermediary or invented raw records.
Keep source frame, chain/residue/atom mapping and exact heavy geometry;
preserve fixed atom identity for E, actual prepared IDs for grid key and
Parquet #55. Existing fdmol-v1 importer remains; optional export
requires authoritative template/graph and roundtrip. Cache keyed by
exact coordinate/state/selection/template/profile and policy digests,
not protein filename. Reuse #30/#25 bounded cache and workers.

## D04: Acceptance
Pinned Meeko receptor preparation oracle on complete standard proteins,
multiple chains/insertions/termini/disulfide/histidine/charge states,
explicit H and retained-parent map; exact heavy geometry preservation,
graph/charge/type/feature parity under same declared state, fixed-pose
energy and gradient checks. Negative fixtures missing atoms,
ambiguous altloc/model, noncanonical/cofactor/metal/gaps and malformed
labels, no hidden chain/ligand removal. Explicit supported subset,
fail-closed unknown state, no silent fallback. Receptor input from
apo/holo separately; no use of target ligand/holo side chain to repair
apo for evaluation. Verify prepared-only regression, source-independent
export where supported and #55 atom mapping. G owns native promotion.

## D05: Opt-in fixed divalent PDB ions (#214)
Default native receptor preparation rejects every `HETATM` unless
`--drop-hetero` is requested. `prepare-receptor-native` and
`prepare-complex-native` expose two mutually exclusive PDB-only opt-in policies:
`--allow-fixed-zinc` (`FixedIonPolicy::ZincPdbHetatm`, `zn-pdb-hetatm-v1`, `Zn`
only) and `--allow-fixed-divalent-ions` (`FixedIonPolicy::DivalentPdbHetatm`,
`divalent-pdb-hetatm-v1`, `Zn`/`Mg`/`Ca`/`Mn`), both incompatible with
`--drop-hetero`, `--mmcif`, AD4 and FerrumScore.

Each admitted site must be a monatomic PDB `HETATM` with exact columns 77–78
element (`Zn`, `Mg`, `Ca`, `Mn`), matching residue and atom names (`ZN`, `MG`,
`CA`, `MN`), explicit `2+` formal charge in columns 79–80, occupancy `1.00`, no
alternate location, a unique residue key in the selected model, no exact 8.3
PDBQT coordinate co-location with another retained ion or emitted receptor atom
(including `-0.000`/`0.000`, with no inferred coordination or real-distance
clash tolerance and no change to ordinary receptor geometry behavior), and no
`CONECT`, `LINK` or `SLTBRG` involvement (clipped/unreadable `LINK`/`SLTBRG`
records and altloc-tagged unsupported `HETATM` records in selected chains also
fail closed). Retained sites stay bond-free at `+2.000 e` without perturbing
polymer Gasteiger-Marsili charges, map through existing AD labels
(`Zn`/`Mg`/`Ca`/`Mn`) to generic Vina/Vinardo `Met_D` without claiming
idealized coordination chemistry, record exact upstream source identity
(`FixedIonSite` and `preparation.json`), and emit the distinct
`native-gasteiger12-fixed-formal-ion-v1` charge domain (`fixed-ions=...`
provenance token) that `fd_chem::ad4::validate_prepared_charge_domain` rejects
on handoff. Native charge-domain protection requires explicitly sourced native
metadata (`REMARK FerrumDock charge-domain ...` or `ferrumdock-native`
provenance options), leaving ion-free inputs and unannotated external prepared
receptors unaffected.

## D06: Typed receptor lane (I2, no PDBQT text)
`fd_chem::native_receptor::prepare_pdb_receptor_typed` runs the same source
parse, residue templates, hydrogen placement, Gasteiger-Marsili charges and
XS typing as `prepare_pdb_receptor` and returns `NativeTypedReceptor`: a
`PreparedMolecule<NativeReceptorAtomRecord>` with no PDBQT/fdmol text or file.
There is no second perception, scorer or runtime; the exported PDBQT/fdmol
bytes are unchanged (pinned by hash in `ws29d_native_receptor_prep.rs`).

- Scope: ordinary standard-protein PDB with the generic `vina` profile and
  either hydrogen policy. mmCIF has no typed entry point; Vinardo, AD4,
  FerrumScore, fixed ions and an `Unknown` hydrogen policy fail closed with
  `NativeReceptorError::Policy`. Admission matches the legacy lane for
  malformed input (same errors), except coordinates: the typed lane checks
  only finiteness and keeps full FP64 (e.g. a generated hydrogen beyond
  9999.999 Å is admitted); the PDBQT 8.3-column range check lives solely in the
  export (tested); hetero precedence differs as described below.
- Hetero records (#232): under `HeteroPolicy::Reject` the typed lane checks
  each `HETATM` record of the selected model/chains before its
  alternate-location selection, so an unselected alternate
  (`AltlocPolicy::Select` of another altloc) cannot hide it, and an
  altloc-tagged `HETATM` reports `unsupported HETATM` rather than the
  ambiguous-altloc error (an earlier ambiguous `ATOM` record still fails first).
  Under `DropSelected`, `dropped_hetero_count` also counts `HETATM` records
  skipped as unselected alternates; an altloc-tagged `HETATM` still requires
  `AltlocPolicy::Select` (no relaxation). The export lane (`prepare_pdb_receptor`, mmCIF, fixed-ion
  paths) keeps its original order, errors and count (tested). Records outside
  the selected model/chains are not counted on either lane.
- Identity: `NativeReceptorAtomRecord.serial` is the 1-based prepared serial
  (the `serial_to_index`/`retained_parent_serial` key space, equal to the export
  serial). `origin` keeps the original source record (`PdbAtomInfo`: serial,
  residue, chain, insertion code, altloc, model, plus source line) for heavy
  atoms and reused source hydrogens, plus the raw-file ATOM/HETATM `ordinal`
  and the declared formal charge (`Declared::Known`, or `Unknown` for a blank
  field, which is not zero; distinct from the perceived `formal_charge`), or
  `GeneratedHydrogen` with its parent serial. A parent with only some matching source hydrogens regenerates all of
  its hydrogens. United-atom merged C–H keep only the aggregate
  `nonpolar_h_merged_count` and `nonpolar_h_transferred_charge_e`: the identity
  of each removed nonpolar source hydrogen (and its per-atom charge) is NOT
  carried, so lossless removed-H ancestry is pending (use `ExplicitAll` when
  it is required).
- Numerics: coordinates and partial charges are unrounded FP64; the export
  rounds both to three decimals, so typed and legacy values differ by at most
  5e-4 per component (tested). Charge conservation holds to 1e-8.
- Provenance: `schema_version` is `fd-native-receptor-pdb-vina-v1`
  (distinct from `fdmol-v1` and the glycine prototype policy), `input_sha256`
  is the SHA-256 of the raw PDB bytes, and `preparation_options` is the
  export's string plus ` model=<none|N> altloc=<reject-ambiguous|select:X>`
  and, for `DropSelected` only, ` hetero=drop-selected`, so two model, altloc
  or hetero selections of the same raw bytes are distinguishable
  (`molecule_id` stays source-derived; the legacy export identity is unchanged).
- Bridge: `fd-cli` still aliases `PreparedMolecule<NativeAtomRecord>`
  (`native_preparation`, glycine prototype), which has neither a partial
  charge nor a generated-hydrogen origin. The I2 CLI unit must either accept
  `PreparedMolecule<impl PreparedAtomCoordinates>` or map this record; no CLI
  code changed here.

## D07: Opt-in omission of complete far EDO/GOL (library API, experimental)
`prepare_pdb_receptor_omitting_solvent(bytes, options, &SearchBox,
grid_spacing_angstrom)` is a separate entry point (no `NativeReceptorOptions`
field). The CLI is untouched and stays held: no CLI/PB2 wiring or publication
until downstream consumers enforce the recorded scope below. Ordinary PDB with
the `vina` or `vinardo` profile only; mmCIF, the typed lane, `--drop-hetero`,
AD4 and FerrumScore fail closed, as does an `omit_incomplete_outside_box` that
differs from the solvent box. Strict `prepare_pdb_receptor` still rejects every
`HETATM`.

- Eligible group (else a `Policy` error naming line and reason): every record
  of the residue key (selected model/chains) is a `HETATM` of one code, exactly
  the CCD heavy-atom set once each (EDO `C1 O1 C2 O2`; GOL `C1 O1 C2 O2 C3 O3`,
  RCSB CCD `EDO`/`GOL`), contiguous records with no `TER` inside, declared C/O
  element, no altloc, occupancy exactly 1.00, formal charge blank or `0+`, no
  `LINK`/`SLTBRG` naming the residue key under any spelling (unreadable link
  records reject). `CONECT` is inspected separately: the standard
  intra-residue set (every CCD single bond, once per direction) or no `CONECT`
  is accepted; a partial set, a non-CCD pair, a repeated bond, a supplied bond
  declared in only one direction (one-way or mixed-direction sets), or any
  record reaching an atom outside the group rejects. Hydrogens, partial groups and
  keys shared with polymer or another residue name reject. A mixed file is
  rejected whole if any EDO/GOL group fails; any other `HETATM` rejects before
  altloc selection, with or without fixed ions.
- Scope (`PreparedReceptor.solvent_omission_scope`, also in
  `preparation_options` and so in the identity): every omitted atom lies
  strictly farther than `cutoff (8 A) + sqrt(3) * grid_spacing` (Euclidean)
  from the box (`required_clearance_angstrom`; a `ceil(size/spacing)+1`
  lattice overshoots the box by < one spacing on each axis, so a corner node
  is up to the 3-axis diagonal `sqrt(3) * spacing` outside the hull and sees
  atoms within the cutoff; regression `solvent_omission_clearance_covers_the_lattice_corner_diagonal`). The
  equivalence holds only for ligand score queries inside the box hull and
  lattices of at most that spacing; direct evaluation at out-of-box
  coordinates is not covered, and the receptor must not be reused as a generic
  receptor under another box, profile or spacing. Box distance is scaled
  against overflow; a non-finite value rejects.
- Bookkeeping: `omitted_solvent_groups` lists `OmittedSolventGroup` (key,
  code, model, atom names, source serials and lines, box distance);
  `source_sha256` hashes the full input.
- Independence: fixed-ion policies compose unchanged; water, SO4, CL, HEM and
  all other `HETATM` fail closed.
- Measured: only synthetic fixtures (`ws29d_native_receptor_prep.rs`
  `solvent_omission_*`); no dataset or PB2 run. The number of recoverable PB2
  receptors is unmeasured (the 10-case figure is an eligibility upper bound
  before links, composition and later failures; the larger clearance can only
  lower it).

## D08: Opt-in retention of complete EDO/GOL as a fixed component (library API)
`prepare_pdb_receptor_retaining_solvent(bytes, options)` keeps every complete,
neutral, unlinked standard `EDO`/`GOL` `HETATM` group as fixed receptor atoms
at any position, including inside the pocket, with the original heavy-atom
coordinates. It is a separate library entry point (CLI: see the CLI section below; no
`NativeReceptorOptions` field); strict `prepare_pdb_receptor` and the omission
API (D07, experimental, API-only, not a qualified public path) are unchanged.
`vina`/`vinardo` and ordinary PDB only: AD4, FerrumScore, mmCIF, the typed lane
and `--drop-hetero` fail closed.

- Admission is the D07 group test (complete CCD heavy-atom set once each,
  contiguous, declared C/O, no altloc, occupancy 1.00, charge blank/`0+`, no
  `LINK`/`SLTBRG`, CONECT exactly the CCD set or absent, no shared key; unlike
  D07, a heavy-only group's complete CCD CONECT set declared in one direction
  is still accepted, while the D08a observed-hydrogen lane requires reciprocal
  CONECT) plus
  CCD-plausible bond lengths (C-C 1.30-1.75 A, C-O 1.15-1.65 A). Partial or
  extra source hydrogens (see D08a), ions as substituents, HEM, water and all
  other `HETATM` reject the whole file (fixed-ion policies compose
  independently).
- The graph is the CCD C/O single-bond graph; the shared receptor processing
  then supplies hydrogens (`EDO` `HO1 HO2` plus `H11 H12 H21 H22`; `GOL` `HO1
  HO2 HO3` plus `H11 H12 H2 H31 H32`, constructed like Ser OG/CB hydrogens),
  Gasteiger charges, AD/XS typing and hydrogen merging. Heavy atoms keep source
  record identity; atoms are appended after polymer and ions as `HETATM` lines.
  An exact 8.3-column coincidence with another atom rejects.
- Bookkeeping: `PreparedReceptor.retained_solvent_groups`
  (`RetainedSolventGroup`: key, code, model, heavy-atom names, source serials
  and lines, output serials); `preparation_options` gains
  `retain-solvent=edo-gol-ccd-v1`. A receptor without such groups is
  byte-identical to the ordinary export.
- Verified (synthetic, `ws29d_native_receptor_prep.rs` `retained_*`): exact
  graph/types/charges/coordinates, rejection grades, and bit-identical Vina and
  Vinardo direct intermolecular energy against a hand-written explicit PDBQT
  fixture for a probe atom beside an in-pocket EDO (and that the EDO changes
  the score). Unmeasured: any PB2 dataset recovery count, GPU, grid scoring.

### D08a: Complete observed EDO/GOL hydrogens (retention only)
A retained group may carry its complete observed CCD hydrogen set on top of the
heavy atoms (`EDO` `H11 H12 HO1 H21 H22 HO2`; `GOL` `H11 H12 HO1 H2 HO2 H31 H32
HO3`; parents per the D08 CCD map) instead of having them constructed.
Heavy-only groups keep the exact D08 generated-hydrogen bytes (pinned by
`heavy_only_retention_bytes_match_the_244_seed_goldens`, measured on the #244
seed); the omission API (D07) stays unaware of observed hydrogens and still
rejects them; the typed lane, ordinary default, AD4/FerrumScore, mmCIF and
`--drop-hetero` are unchanged.

- Admission (all or nothing, one selected model): every atom once with literal
  CCD names and declared element `H` (heavy `C`/`O`), occupancy exactly 1.00,
  no altloc (so no altloc mixing), charge blank or `0+`, contiguous records in
  any order. A hydrogen sits 0.70-1.40 A from its named parent (the polymer
  source-hydrogen range), is the nearest heavy atom there and at least 1.5 A
  from every other heavy atom, makes 85-135 degrees with each parent heavy
  neighbour, no two group atoms are within 0.5 A (H-H within 1.0 A), and the
  two hydrogens of a CH2 parent sit in opposite hemispheres (>= 0.3 A offset)
  of the plane of its two heavy neighbours whenever that plane is defined.
  Partial, duplicate, unknown/extra names, wrong element and wrong-parent or
  coincident geometry reject with `Policy`. Source coordinates are used
  unchanged (3-decimal PDBQT rounding); no hydrogen is regenerated or replaced.
- Linkage: the D08 `LINK`/`SLTBRG`, shared-key and external-CONECT gates apply
  to all group atoms. A CONECT set is absent, the heavy CCD bonds only
  (heavy-only declaration), or the heavy bonds plus every CCD parent-H bond
  (full declaration). In the observed lane every declared covalent pair must
  be listed from both atoms (wwPDB CONECT is directed), each directed edge once;
  one-way or missing-reverse edges reject. Heavy-only groups keep the D08
  directed-set acceptance. H-only, partial, unknown pair,
  H-H, different parent, repeated or external edges reject.
- Hydrogen policy and provenance: the established policy runs unchanged. Under
  united-atom, C-H merge into the parent carbon (charge added to it, counted in
  `nonpolar_h_merged_count`/`nonpolar_h_transferred_charge_e`, group charge
  stays neutral) and polar H stay explicit `HD` atoms at observed coordinates;
  `ExplicitAll` keeps all. `RetainedSolventGroup.source_hydrogens` (additive)
  gives, per observed hydrogen in CCD order, name, parent, source
  serial/line/record ordinal, declared source formal charge (`None` if blank)
  and `Retained { output_serial }` or `MergedIntoParent { parent_output_serial,
  transferred_charge_e }`. The merge disposition and charge are recorded by the
  charge-merge loop itself (not inferred from atom absence); export fails
  explicitly if a declaration is neither exactly one retained source atom nor
  exactly one recorded merge into the declared parent;
  heavy-atom fields stay heavy-only, and observed hydrogens are never reported
  as generated. `preparation_options` gains `solvent-hydrogens=observed-complete-v1`
  only when some group was observed.
- Verified (synthetic, `observed_*` tests): reordered EDO/GOL records, source
  identity/receipts, merge/charge provenance, exact artifact round trip,
  byte-equality with heavy-only output when observed H equal the generated
  ones, bit-identical Vina/Vinardo energy against an independently written
  explicit fixture (polar H carry no pair term, so energy cannot show the
  observed torsion; coordinates do), and the rejection grades above.
  Unmeasured: PB2 dataset recovery (deeper geometry/linkage stages can still
  reject), combined complex/sulfate CLI path, GPU; the `prepare-receptor-native`
  receipt is synthetic-only (`retain_edo_gol_reports_observed_source_hydrogens_and_rejects_partial_sets`).

## D09: Opt-in retention of a standalone sulfate dianion (library API, experimental)
`prepare_pdb_receptor_retaining_sulfate(bytes, options)` and, together with the
D08 EDO/GOL retention, `prepare_pdb_receptor_retaining_solvent_and_sulfate`
keep each standalone `SO4` `HETATM` group as a fixed receptor component. They
are separate library entry points (no `NativeReceptorOptions` field, no
`FixedIonPolicy` variant; the CLI exposes them as `--retain-sulfate`, see
"CLI opt-ins" below); every pre-existing API, including EDO/GOL retention
and omission, still rejects `SO4`, and a source without `SO4` yields bytes
identical to `prepare_pdb_receptor`. Vina/Vinardo and ordinary PDB only:
AD4, FerrumScore, `ferrum-s0`, mmCIF, the typed lane and `--drop-hetero` fail
closed. The omission API does not compose. Fixed-ion policies and EDO/GOL
retention compose, each with its own receipt and provenance token.

- Identity: the RCSB chemical-component `SO4` graph (formal charge -2): atoms `S`,
  `O1`..`O4`; S=O1, S=O2 (double), S-O3, S-O4 (single); formal charge -1 on
  `O3`/`O4`. Each group is admitted on its own (several sulfates may coexist);
  "single group" means exactly the five CCD atoms of one residue key.
- Admission (`Policy` on any failure): contiguous `HETATM` records of code `SO4`
  with literal names, declared element `S`/`O`, no source hydrogen, extra or
  duplicate atom, no altloc, occupancy exactly 1.00, key not shared with
  another residue, no `TER` inside, no `LINK`/`SLTBRG`, `CONECT` absent or
  exactly the four S-O bonds listed once from both atoms. Declared formal
  charges (columns 79-80) are blank or equal to the CCD charge per atom
  (mixed blank/declared is accepted and recorded; any conflicting value, e.g.
  `1-` on `O1` or `0+` on `O3`, rejects).
- Geometry and context (new sulfate-only constants; EDO/GOL ranges unchanged):
  S-O 1.30-1.70 A, every O-S-O 95-125 degrees; no other heavy atom of the
  selected model (any chain) within 2.0 A of an O or 2.4 A of S; no metal or
  undeclared-element `HETATM` within 3.2 A of an O (a possible coordination
  context the model does not represent, including a fixed ion admitted by the
  fixed-ion policy); exact 8.3 PDBQT co-location with another atom rejects.
  These are conservative screens, not a claim that all real sulfate
  environments are modelled; `CL`, linked or coordinated metals, incomplete
  residues and experimental omission behave as before.
- Scoring semantics: existing AD labels `S` and `OA` map to generic XS `S_P` and
  four `O_A`; no new XS parameter and no electrostatics. Vina/Vinardo ignore
  partial charges, so energy parity proves graph, types and coordinates only.
- Charges (approximate, versioned `native-gasteiger12-sulfate-approx-v1`):
  the standard 12-iteration Gasteiger-Marsili loop seeded with -0.5 on each
  oxygen (the carboxylate seed, so the four oxygens are symmetric) and 0 on S,
  using the delocalized-oxygen and sp3-sulfur parameter rows. Result
  S +0.0132, O -0.5033 (re-derived by an independent script). These are not
  reference sulfate charges and carry no physical ion-energy claim. Polymer
  charges are bitwise unchanged and formal/partial totals shift by exactly -2.
- Provenance: `PreparedReceptor.retained_sulfate_groups`
  (`RetainedSulfateGroup`: key, model, versioned policy `so4-ccd-v1` and charge
  domain, CCD atom names, source serial/line/ordinal, declared source formal
  charge or `None`, written formal charge, native FP64 partial charges,
  totals, output serials); `preparation_options` gains
  `retain-sulfate=so4-ccd-v1`, the PDBQT carries
  `REMARK FerrumDock charge-domain native-gasteiger12-sulfate-approx-v1`, and
  fixed ions add their own marker (both remarks may appear).
- Downstream boundary: `ad4::validate_prepared_charge_domain` (hence
  `PreparedAd4::new`) and `ferrum::PreparedFerrum::new` reject a receptor that
  carries either the remark or the native option token, so a stripped remark or
  a relabelled tool does not pass. An artifact with both removed is
  indistinguishable from an external preparation and is not detected.
- Verified (synthetic, `ws29d_native_receptor_prep.rs` `retained_sulfate_*`): graph,
  types, charges, receipts, byte identity without `SO4`, the rejection grades
  above, bit-identical Vina and Vinardo CPU direct and grid (0.5 A) energy
  against a hand-written explicit PDBQT/fdmol fixture (coordinates from ideal
  geometry, graph from the CCD file, charges from the independent script), and
  AD4/FerrumScore refusal of loaded, remark-stripped and relabelled artifacts.
  Unmeasured: real PDB recovery counts and GPU. See the
  [retention CLI](#cli-opt-ins-retain-complete-neutral-edogol-and-standalone-sulfate)
  for flags and receipts.

## D10: Opt-in retention of standalone neutral DMS (library API, experimental)
`prepare_pdb_receptor_retaining_dms(bytes, options, DmsComposition)` retains
complete PDB CCD `DMS` (dimethyl sulfoxide, neutral C2H6OS, heavy atoms
`S`,`O`,`C1`,`C2`, S=O double plus two S-C single, no stereogenic atom)
`HETATM` groups as fixed components for Vina/Vinardo. `DmsComposition`
(`solvent`, `sulfate`) adds the D08 EDO/GOL and D09 SO4 retention; fixed ions
compose through `FixedIonPolicy`. The older entry points, defaults and
`NativeReceptorOptions` are unchanged and still refuse DMS; no DMS input is
byte-identical to the corresponding older call.
- Admission (shared EDO/GOL group code plus DMS rules): exactly the four heavy
  atoms, or four plus the complete six named methyl H (`H11-H13`, `H21-H23`);
  any partial/duplicate/unknown/misbound H rejects. Declared elements, charge
  blank or 0, no altloc (also under `AltlocPolicy::Select`), occupancy 1.00,
  contiguous records, no LINK/SLTBRG, CONECT absent or exactly the CCD bonds
  (plus all six C-H with observed H) listed from both atoms.
- Geometry (policy windows, not fitted to any dataset): S=O 1.35-1.65 A and S-C
  1.65-1.95 A (inclusive windows that meet at exactly 1.65 A; the O and C atom
  identities are still checked separately, so swapped labels reject; ideals
  1.50/1.78), O-S-C 92-122 deg, C-S-C 82-113 deg. Reference values are measured
  in the 100 K DMSO X-ray study (Reuter 2017, Acta Cryst. E 73,
  https://journals.iucr.org/e/issues/2017/10/00/wm5409/): mean O-S-C 106.57 deg,
  C-S-C 97.73 deg, S-O 1.5040 A, mean S-C 1.783 A. The policy tolerances
  (+/-0.15 A, +/-15 deg half-widths, SO4 pattern) are estimates, not measured. Other-residue heavy atoms closer than S 2.4, O 2.0,
  C 2.0 A reject; a metal or undeclared-element `HETATM` within 3.2 A of either
  O or S (both possible coordinating sites) rejects, including admitted fixed
  ions. Unknown neighbouring `HETATM` keeps the existing refusal.
- Output: source heavy-atom coordinates and identity; existing `S`/`OA`/`C`
  AD labels and generic XS types; C-H merged by the united-atom policy. Absent
  source H are generated (`source_hydrogens` empty in `retained_dms_groups`);
  observed H keep source coordinates and are receipted with serial/line/
  ordinal, declared charge and the actual retain or merge disposition with the
  transferred Gasteiger charge.
- Charges are approximate generic native Gasteiger (12 iterations; sp2 O row
  for the CCD double-bonded O, sp3 S and C rows); `native-gasteiger12-dms-approx-v1`
  with option token `retain-dms=dms-ccd-v1` (`dms-hydrogens=observed-complete-v1`
  with observed H) is refused by AD4 and FerrumScore via remark or token. No
  electrostatic, solvation or calibrated-DMS claim.
- Evidence (synthetic pinned fixtures only): independent charge script values,
  Vina/Vinardo direct and grid 0.5 A bit-equality against a hand-written
  PDBQT/fdmol fixture for heavy-only and observed-H input, rejection cases,
  composition with EDO/GOL, SO4 and zinc, byte identity without DMS.
  The [DMS CLI section](#cli-opt-in---retain-dms-fixed-standalone-dms) records
  the scoped run. Broader real PDB acceptance, recovery rate and docking
  quality remain unmeasured.

## D11: Opt-in modelled single GOL hydroxyl hydrogen (library API, experimental)

`prepare_pdb_receptor_retaining_solvent_modeling_gol_oh` is
`prepare_pdb_receptor_retaining_solvent` (D08/D08a) plus one extra admitted
shape (#214 P1): a standalone standard `GOL` group with the complete CCD heavy
set and exactly seven of the eight CCD hydrogens, the absent one being a
hydroxyl H (`HO1`/`HO2`/`HO3`). Shape evidence only (six heavy plus seven
named source H, one OH H missing); no independent numerical data exists for
the modelled direction.

- Observed heavy atoms and the seven observed H keep their source
  coordinates and `source_hydrogens` receipts (retain or united-atom merge,
  transferred charge). The missing H is placed by the existing deterministic
  normal-hydrogen geometry (identical to the heavy-only lane's position), has
  no source record, and is returned in the dedicated result
  `ModeledGolOhReceptor { receptor, modeled_hydrogens }`
  (`ModeledSolventHydrogen`: name, parent, output serials, coordinate, policy
  `gol-missing-oh-modeled-v1`). `PreparedReceptor` keeps its previous public
  field set unchanged (an exhaustive-destructure test guards this); the ordinary
  lanes never carry modelled-hydrogen state. Its direction is modelled geometry, not a
  crystal hydrogen and not affinity evidence.
- Admission reuses the D08a rules (occupancy 1.00, no altloc, declared
  elements, CCD names, no duplicate, observed-H geometry against their parents
  with the modelled H excluded, no LINK/SLTBRG). CONECT is accepted in exactly three
  variants: (1) absent; (2) exactly the five CCD heavy bonds, each listed from
  both atoms (legacy heavy-only evidence); (3) those five plus exactly the seven
  observed parent-H bonds, each listed from both atoms. Rejected: one-direction
  edges, a partial heavy or partial observed-H subset, H-only sets, a bond that
  is not a GOL CCD bond (including to the absent H), repeated edges, and any edge
  to an atom outside the group.
  Refused: a missing C-bound H, more than one missing H, missing/duplicate/
  unknown heavy atoms, EDO partials, any heavy atom of another residue within
  2.0 A of the group, a metal or undeclared-element `HETATM` within 3.2 A of the
  modelled hydroxyl O, and a generated H closer than 1.5 A to any non-parent
  heavy atom or 1.0 A to any hydrogen of the receptor.
- Provenance token `solvent-hydrogens=observed-with-modeled-gol-oh-v1`
  replaces `observed-complete-v1` and is emitted only when a hydrogen was
  modelled; without such a group every artifact is byte-identical to the base
  retention API (checked for an ordinary PDB, heavy-only and complete observed
  GOL). AD4 and FerrumScore refuse a receptor carrying the token.
- Vina/Vinardo PDB only. This library entry point composes with fixed ions
  through the options and excludes sulfate, DMS and omission. The CLI uses
  the composed entry point described below. This policy excludes mmCIF,
  typed and AD4/FerrumScore fallback, alternate locations and other partial-H
  shapes.
- Limits: synthetic tests only (no real PDB or scoring-accuracy evidence); the
  O-H torsion is one deterministic choice; the 1.5/1.0/2.0/3.2 A floors are the
  existing solvent-hydrogen and contact policy values, not fitted to data.

## D12: Opt-in retention of standalone neutral PEG (library API, experimental)
`prepare_pdb_receptor_retaining_peg(bytes, options) -> PegReceptor` retains
complete PDB CCD `PEG` (di(hydroxyethyl)ether, neutral C4H10O3) `HETATM` groups
as fixed components for Vina/Vinardo. It also retains EDO/GOL using the same
admission as `prepare_pdb_receptor_retaining_solvent`. The omission, sulfate,
DMS, modelled GOL and typed entry points still refuse PEG (`unsupported
HETATM PEG`).
`PegReceptor { receptor, retained_peg_groups }` wraps the unchanged
`PreparedReceptor` shape (the exhaustive-destructure test still holds). The
CCD graph is CC0 under the RCSB/wwPDB terms.
[RCSB component PEG](https://www.rcsb.org/ligand/PEG) ·
[PEG.cif](https://files.rcsb.org/ligands/view/PEG.cif) ·
[THIRD_PARTY_NOTICES](../../THIRD_PARTY_NOTICES)

- CCD graph: heavy atoms `O1 C1 C2 O2 C3 C4 O4`, six single bonds
  `O1-C1-C2-O2-C3-C4-O4`; terminal hydroxyls `O1/HO1` and `O4/HO4`, ether `O2`;
  hydrogens `H11 H12`, `H21 H22`, `H31 H32`, `H41 H42`. Output order is the
  heavy atoms, then hydrogens in CCD order; no stereocentre.
- Shapes: heavy-only (the ten hydrogens are modelled from heavy-atom geometry by
  the existing placement, `source_hydrogens` empty; no experimental-position
  claim) or the complete observed ten (source coordinates used as given,
  receipted with retain/merge disposition and transferred Gasteiger charge).
  Any partial, duplicate, unknown or geometrically invalid hydrogen set rejects.
- Admission reuses the D08a/DMS group code with reciprocal CONECT required:
  occupancy 1.00, no altloc, declared elements, neutral-or-blank charge, exact
  names, plausible C-C/C-O lengths, no LINK/SLTBRG, CONECT absent, exactly the
  six reciprocal heavy bonds, or those plus every parent-H bond (all listed
  from both atoms; one-way, partial, non-CCD, dangling or external edges
  reject), no other-residue heavy atom within 2.0 A of any PEG heavy atom, and
  no metal or undeclared-element `HETATM` within 3.2 A of an oxygen.
- Charges are the generic 12-iteration Gasteiger set with the existing sp3 rows;
  no new type or force-field alias. Regression references (independent RDKit
  2026.09.3, isolated unmerged PEG): O1/O4 -0.39398, C1/C4 +0.06650, C2/C3
  +0.06984, O2 -0.37669, hydroxyl H +0.21016, C1/C4 H +0.05881, C2/C3 H
  +0.05910. Roles: O1/O4 donor-acceptor, O2 acceptor, C polar (`CP`).
- Provenance: `retain-peg=peg-ccd-v1` (plus `peg-hydrogens=observed-complete-v1`
  for observed hydrogens) only when a PEG group is present; otherwise the
  artifact is byte-identical to the base retention API. The charge-domain remark
  stays generic, so the option token is the marker: `validate_prepared_charge_domain`
  (AD4) and `PreparedFerrum::new` refuse it.
- Tests (`ws29d_native_receptor_prep`, `retained_peg_*`): both shapes with
  charges/types/roles/receipts, byte identity and old-entry-point refusals,
  negative selection and contact/CONECT/LINK gates, same direct and grid score
  as an independently composed explicit fixture for Vina and Vinardo, AD4/Ferrum
  refusal. Synthetic geometry; no corpus or real-structure scoring evidence.
- Heavy-only groups construct every hydrogen; after all residues exist each is
  checked with the modelled-H geometry (O-H/C-H length, angle at the parent,
  1.5 A non-parent heavy and 1.0 A hydrogen floors against the whole receptor),
  so a constructed HO1 landing 1.15 A from a neighbouring SER OG fails closed
  (`Geometry`) although all heavy separations exceed 2 A. This guard is PEG-only,
  adds no GOL receipt, and leaves EDO/GOL output untouched. For complete
  observed-H groups, every source H must also be at least 1.5 A from heavy
  atoms and 1.0 A from H outside its group. The within-group geometry is
  checked separately. The regression
  `observed_peg_hydrogens_are_clash_checked_against_other_groups` rejects
  clashing PEG groups whose heavy atoms are more than 2.0 A apart and
  admits a separated pair.
  Coverage limit: the two geminal hydrogens of a CH2 are chemically equivalent
  in PEG, so no wrong-branch (swapped H11/H12) case is chemically
  discriminating; no angle-valid swap test is claimed.
- This library entry point excludes sulfate, DMS, modelled GOL and omission.
  The CLI uses the composed entry point described below. This policy is
  PDB-only and stays outside the typed lane.

## CLI opt-ins: retain complete neutral EDO/GOL and standalone sulfate

`prepare-receptor-native` and `prepare-complex-native` accept two independent,
PDB-only, vina/vinardo-only switches, each listed in both subcommand `--help`
texts and in the root receptor usage line. Both are parsed and validated (usage
errors naming the flag for `--drop-hetero`, mmCIF and `--scoring ad4`; a box or
input file is never read first) before any input file, cache or output is
touched; `--drop-hetero` is mutually exclusive with both. Neither implies the
other nor the fixed-ion options: EDO/GOL alone still rejects SO4, sulfate alone
still rejects EDO/GOL, and `--allow-fixed-*` composes with each.

- `--retain-edo-gol` calls `prepare_pdb_receptor_retaining_solvent` (composes
  with `--disulfides` and `--omit-incomplete-outside-box`; omission of solvent is
  not exposed). `preparation.json` gains `retained_solvent_policy`,
  `retained_solvent_group_count` and `retained_solvent_groups` (model, chain,
  residue, atom names, source serials/lines, output serials) and, per group,
  `hydrogen_source` plus `source_hydrogens`. `observed-source` groups list every
  complete-set source hydrogen (CCD name, named `parent_atom_name`, source
  serial/line/ordinal, declared charge or null) with
  `output_identity` `retained` (`output_serial`) or `merged-into-parent`
  (`merged_parent_output_serial`, `transferred_charge_e`); `modeled-heavy-only`
  groups have `source_hydrogens: []` and their hydrogens are constructed, never
  claimed as observed. A partial or invalid hydrogen set fails closed in the
  library. Reports from before this field existed lack both keys, so consumers
  treat that as unknown.
- `--retain-sulfate` calls `prepare_pdb_receptor_retaining_sulfate` (or
  `..._solvent_and_sulfate` together with `--retain-edo-gol`). `preparation.json`
  gains `retained_sulfate_policy` (`so4-ccd-v1`),
  `retained_sulfate_charge_domain`, `retained_sulfate_group_count` (0 when
  requested but absent) and `retained_sulfate_groups`: per group model, chain,
  residue and, per atom in `S,O1-O4` order, source name/serial/line/ordinal,
  declared and assigned formal charges, native FP64 partial charges (written as
  6 decimals), totals and output serials. The charge domain is the approximate
  `native-gasteiger12-sulfate-approx-v1` (not reference sulfate charges; AD4 and
  FerrumScore refuse the artifact).

Cache identity (requested policy is part of the key even with no group):
`--retain-edo-gol` appends ` retain-solvent=edo-gol-ccd-v1 report=source-h-v1`
and `--retain-sulfate` appends ` retain-sulfate=so4-ccd-v1`. The `report=`
revision versions only the EDO/GOL namespace, so bytes cached before the
source-hydrogen receipts existed are not replayed; without either switch the
option text, cache key, report and molecule bytes are unchanged. A cache hit
replays stored report bytes verbatim. Limitations: reports record what the
library admitted for the selected model and chains; no timing or recovery-rate
measurement was made, and no real PDB cohort was run.

### CLI opt-in: `--retain-dms` (fixed standalone DMS)

`prepare-receptor-native` and `prepare-complex-native` accept an independent,
explicit `--retain-dms`. It routes through
`prepare_pdb_receptor_retaining_dms` with `DmsComposition { solvent, sulfate }`
taken from `--retain-edo-gol` / `--retain-sulfate`; fixed ions compose through
the usual `--allow-fixed-*`. PDB only, Vina/Vinardo only and incompatible with
`--drop-hetero` (usage errors name `--retain-dms`; mmCIF and AD4/FerrumScore are
refused); ordinary selection and strict HETATM rejection are unchanged, and the
library's partial, altloc, linked or otherwise unsupported DMS fails closed
without touching existing output. No typed-lane fallback, scoring or chemistry
policy is added.

`preparation.json` gains, only when requested: `retained_dms_policy`
(`dms-ccd-v1`), `retained_dms_charge_domain`
(`native-gasteiger12-dms-approx-v1`; not reference charges, AD4/FerrumScore
refuse it), `retained_dms_group_count` (0 when requested but absent, with an
empty `retained_dms_groups`) and `retained_dms_groups`. Each group reuses the
EDO/GOL receipt serializer: CCD heavy atoms `S,O,C1,C2` with source
serial/line and exactly four united-atom output serials, plus
`hydrogen_source` = `modeled-heavy-only` (empty `source_hydrogens`; the six
methyl H are modeled) or `observed-source` (the complete six source H, each
`merged-into-parent` its methyl carbon with the actual transferred Gasteiger
charge). The artifact options carry `retain-dms=dms-ccd-v1` (and
`dms-hydrogens=observed-complete-v1` for observed H) from the library.

Cache identity: ` retain-dms=dms-ccd-v1` is appended after the other retention
tokens, so the requested policy is segregated even with no group, composes with
the EDO/GOL and sulfate namespaces without altering them, and the default text,
cache keys, exported bytes and report bytes are unchanged. Verified by
`retain_dms_is_an_explicit_recorded_opt_in_composing_with_other_retention`
(native_receptor_cli) and `retain_dms_cache_segregates_namespace_and_round_trips_report`
(native_prep_cache_cli). The CLI and the D10 library API above are the same
admission. The parent PB2 receipt validator (`6cecdda`) additionally required
every DMS source line (heavy and observed-H) and output serial to be disjoint
from the admitted EDO/GOL and SO4 groups. Its regression is
`test_dms_observed_h_source_line_may_not_collide_with_other_family` in that
revision.

Targeted evidence (scoped, owner-recorded; raw data and hashes are not
reproduced here): one hash-linked targeted run of 13 DMS-bearing PB2 targets plus
2 controls. 4 of 13 were newly prepared with `--retain-dms`; both controls were
byte-identical to their default-command artifacts; the 4 prepared targets were
4/4 CPU- and PoseBusters-valid, with 1/4 joint RMSD success. This is a
preparation/plumbing check on 4 targets, not a recovery-rate, docking-quality or
corpus-wide claim.

## CLI opt-ins for GOL hydroxyl modelling and PEG retention

`prepare-receptor-native` and `prepare-complex-native` add independent
switches `--model-gol-oh` and `--retain-peg`. `--model-gol-oh` admits a
standard GOL missing exactly one hydroxyl H, models that H and enables EDO/GOL
retention. `--retain-peg` keeps complete standalone PEG groups. With PEG
retention, `--retain-edo-gol` or `--model-gol-oh` enables EDO/GOL retention.
The GOL modelling and PEG switches route through
`prepare_pdb_receptor_composed` (#259/#260) with every other requested
policy (`--retain-edo-gol`, `--retain-sulfate`, `--retain-dms` from #257, and
`--allow-fixed-*`). PDB only, vina/vinardo only, no `--drop-hetero`; everything
else fails closed with no fallback, and AD4/FerrumScore refuse the artifact.

`preparation.json` adds `modeled_gol_oh_{policy,count,hydrogens}` (the modelled
H has `source_serial: null` and records the parent source/output serials; the
observed seven stay in `retained_solvent_groups[].source_hydrogens` and are
never double counted) and `retained_peg_{policy,group_count,groups}`
(`hydrogen_source` is `modeled-heavy-only` or `observed-source`). Both are
0/empty when requested but absent. Cache text appends the versioned
`model-gol-oh=… report=modeled-gol-oh-v1` and `retain-peg=… report=peg-v1`
tokens only when requested, so default and legacy-flag text, cache keys and
report bytes are unchanged.

The cross-group clash checks in [D12](#d12-opt-in-retention-of-standalone-neutral-peg-library-api-experimental)
also apply through the composed CLI.

`prepare-complex-native` composes these receptor switches with the ligand
`--observed-v2000-carbon-stereo` / `--observed-v2000-phosphorus-stereo` options
(see [WS29-A](29a-native-ligand-preparation.md#cli-opt-in-observed-v2000-phosphorus-parity)).
Requested policies report zero counts when the corresponding groups are
absent. The `native_receptor_cli`, `native_prep_cache_cli` and
`native_ligand_cli` suites check the composed routes. Real-target PB2
re-validation and older-artifact re-validation remain with the owner.

## D13: Severe undeclared heavy-atom contact check
`native_receptor::geometry::find_severe_undeclared_contact` (and the error
form `validate_no_severe_undeclared_contact`) is an explicit, read-only
library check on an existing receptor-role `PreparedMolecule` whose bond
source is `BondSource::AuthoritativeGraph`. Preparation,
`fdmol`/PDBQT bytes, options, cache keys, CLI and report schemas are
unchanged; nothing calls it implicitly. Native exact PB2 7WKL had a standard
Lys NZ and Asp OD2 at 1.3815 A with no declared bond and still prepared.

Scope: protein `ATOM` records whose element is `C`/`N`/`O`/`S`. A pair is
reported when `distance <= r(a) + r(b) + 0.20 A` (inclusive; Cordero 2008
single-bond radii, DOI 10.1039/B801115J, with the existing receptor bond
tolerance) and `b` is not within three bonds of `a`. Bond distance is derived
here by a bounded breadth-first search over `PreparedMolecule::bonds` across
all physical atoms, so `HETATM` atoms can be path intermediates; the cached
`bonded_exclusions` is neither trusted nor repaired, and no bond is inferred.
No by-residue or by-name exception exists. `HETATM` records, explicit
metals/cofactors/solvent and hydrogens are never distance candidates, and
coordinates are never written.

Decision conditions: a non-receptor role; a bond source other than
`BondSource::AuthoritativeGraph`; a bond that is out of range,
self-referential or a duplicate undirected pair; more than
`MAX_SEVERE_CONTACT_BONDS` bonds or `MAX_RECEPTOR_ATOMS` atoms; a non-finite or
`|coordinate| > 1e6 A` position on any atom; or an aggregate of more than 16
million candidate pairs examined plus neighbor (adjacency) entries visited by
the bond search fail with the existing
`NativeReceptorError` (`Policy`, `Chemistry`, `Geometry`, `Limit`) instead of
clearing. Candidates are binned on a hash grid whose cell width is the largest
cutoff plus 1e-6 A, absorbing FP64 rounding at cell boundaries while the actual
cutoff stays unchanged, so no O(N^2) pair list is built. With several
violations the one with the lowest `(atom_a, atom_b)` prepared index is
returned with serials, distance and limit.

`Ok(None)` or `Ok(())` only states that this severe geometry subset was not
observed. It is not a clashscore, strength estimate, evidence of true covalency
or full all-atom validation (distinct: DOI 10.1002/pro.3330), and no data from
either publication is imported.

## D14: Bounded isolated spectator-ion cleanup (experimental, opt-in)

`fd_chem::native_receptor::cleanup::clean_isolated_spectator_ions` returns
cleaned PDB bytes plus an audit receipt. It is a separate explicit step: it is
not wired into `prepare_pdb_receptor`, the CLI, FDmol or benchmarks, and a
cleaned receptor must not be used for official PB2 or claimed equivalent until
the explicit CPU FP64 scope (`CLEANUP_SCOPE_ID`,
`fd-pdb-spectator-ion-cleanup-v1`) is enforced at every runtime score site.

- Domain and exclusions: valid only for CPU FP64 evaluation where scored atom
  coordinates are enclosed by the declared `SearchBox` and Vina-family
  (`Vina` / `Vinardo`) finite-cutoff grids evaluate only nodes within one cell
  diagonal of that box. CUDA paths (including FP32 grid quantization) and
  unrestricted direct scoring outside the search box (unclamped atom excursions
  without a runtime box-enclosure guard) are excluded. Scope binds the exact
  validated `SearchBox` (center, full size and penalty stiffness), largest
  downstream grid spacing, and supplied Vina-family profiles (maximum finite
  cutoff via `profile_for`). A HETATM is removed only if its Euclidean distance
  to the box is strictly greater than `cutoff + sqrt(3) * spacing` plus a
  roundoff slack (`1e-9 + 64 eps * max coordinate or padded cutoff extent`). At
  or inside that bound it stays. Overflow in the derived bound or evaluated
  distance returns an error.
- Candidates: only monatomic `CL`/`NA`/`K` HETATM with residue name and atom
  name equal, declared element `Cl`/`Na`/`K`, formal charge blank or Cl -1 /
  Na, K +1, occupancy exactly 1.0, no altloc, globally unique serial, sole atom
  of its (chain, resSeq, iCode) residue. Transition metals, waters, cofactors
  and everything else are kept byte-for-byte.
- Protection is indexed once from the gateway records. CONECT and
  ANISOU/SIGATM/SIGUIJ protect atom serials. LINK/SSBOND/MODRES/CISPEP/SEQADV/
  SITE/HET protect fixed-column residue sites (chain, sequence and insertion
  code). HETNAM/HETSYN/FORMUL and SEQRES protect declared component/residue
  names, retaining matching ion identities. If a reference identity cannot be
  parsed, or a HYDBND/SLTBRG/DBREF/DBREF1/DBREF2/HELIX/SHEET record is present,
  all candidates are retained. `TER` protection crosses intervening metadata
  comments and blank lines to protect the logical preceding atom's residue
  site, protects any explicit fixed-column residue site on a `TER` record, and
  retains all candidates when a `TER` line is ambiguous. MASTER protects all
  candidates because its counts would go stale. MODEL records, parse failures,
  an invalid scope or a failed derived-source verification return an error,
  with no partial output.
- Output: unchanged line bytes, endings and order for every kept line; with no
  removal the bytes and SHA-256 equal the source. Receipt: `CLEANUP_SCOPE_ID`,
  original and derived SHA-256, removed ions (serial, source line,
  chain/residue, atom name, box distance), retained candidates with reason, the
  exact validated search box and profiles, cutoff, largest spacing and required
  clearance. The derived source is reparsed with `parse_pdb_raw_records` and
  must preserve retained atom fields (including formal charge), exact `CONECT`
  records, shifted `TER`/`END` line numbers, and all other non-atom records.

The `spectator_ion_cleanup` tests cover a fixed-column compact `LINK` with
adjacent atom name, altloc and residue name, malformed annotations, `SEQRES`
ion retention and malformed hold, `TER` protection across blank/metadata lines
and explicit `TER` residue sites, finite clearance and overflow bounds, and
byte-for-byte CRLF/LF preservation. The private `7P1M_4IU` archive replay
matched the raw and cleaned SHA-256 values in the case-normalized preparation
diagnostic. With 1.0 Å largest grid spacing, its original box gave 10.480 Å
clearance and only chloride serial 2387 (line 2390) was removed. Moving the box
center along z to the chloride coordinate kept the original bytes. Scoring and
docking effects remain unmeasured. Runtime use requires enforcing the explicit
CPU FP64 enclosure scope at all score sites.
