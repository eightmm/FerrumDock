# WS29-F [P1] — Integrated native preparation and conformer cache

> Historical only (2026-12-18): raw preparation has moved outside FerrumDock. The current CLI consumes `fdmol-v1` and PDBQT pairs.

Parent [#60](https://github.com/eightmm/FerrumDock/pull/60). C1 has a
restricted CPU direct prototype and I2a adapts standard native 3D SDF Vina
ligands directly into `PreparedMolecule` in `fd-chem`. The wider end-to-end
pipeline below remains design-only.
Baseline 1b5f07a9. Extends #30 M01–M04, #22/#46 typed runtime,
#25/#53 worker/credit scheduling, #44 ensemble and #54–59 Parquet.
A/D native preparation, B/C/E providers qualify separately. No new
scheduler, cache framework, graph or output schema.

## F01: In-memory path and capability resolution
Raw SDF/SMILES/receptor record -> validated state/topology -> conformer
set -> profile params/kinematics -> prepared task -> existing device
worker -> final result sink. Prepared fdmol/PDBQT path unchanged;
external pinned RDKit/Meeko remains explicit reference option. No
mandatory intermediate files, subprocess or Python for qualified
native path. Do not claim raw support until corresponding provider
and scorer capability row passes. Resolve effective native provider,
state/H/charge/generator policy and explicit ensemble intent before
work; record version and seed. Unsupported input is typed failure,
not silent external tool/CPU fallback, chemical state repair or
discard. Keep user interface minimal, no algorithm/codec/thread knobs;
internal versioned choices #50, scientific budget/seed/ensemble intent
separate from hardware policies.

### C1 CPU direct prototype

`ferrumdock score-complex --native --receptor GLYCINE.pdb --ligand LIGAND.sdf`
admits a synthetic-reference-sized raw input pair. The path uses the shared
`PreparedMolecule`, pose kinematics, pair exclusions and analytic Vina or
Vinardo CPU FP64 objective. It keeps native source records, atom order,
parsed FP64 coordinates, formal state and hydrogen parents in memory. The
inputs must be regular files and are each capped at 256 KiB. There is no external preparation process,
intermediate file or PDBQT export. Native atom records carry no partial charges
or AutoDock labels. The CLI rejects AD4, grid and CUDA requests
before opening the inputs. Prepared input remains the default.

- The ligand must be one declared 3D V2000 or V3000 record with up to 256
  explicit atoms and an authoritative, neutral, acyclic, single-bonded C/O/H
  graph containing carbon. Oxygen is restricted to alcohol and ether contexts. The existing
  native SDF state gate checks closed-shell valence and conservatively rejects
  unresolved stereochemistry. It rejects nondefault isotopes, ions, mixtures,
  radicals, aromaticity and unsupported elements. Oxygen is an XS acceptor and
  O-bound H marks a donor. The existing native policy makes only eligible
  acyclic bridges active. Terminal polar-hydrogen rotation is frozen and the
  XS scorer derives effective reporting torsions from the active graph.
  PDBQT `TORSDOF` is unavailable.
- The receptor must be one complete, rigid `GLY` ATOM residue with full
  occupancy, ten explicit atoms (`N CA C O OXT H1 H2 H3 HA2 HA3`), one residue
  identity, no model blocks, alternate locations, CONECT, HETATM or chemistry
  declarations, and at most one trailing TER. Source `N` must declare `1+`
  and `OXT` must declare `1-`. The exact match selects the versioned
  zwitterionic template. It supplies the single or double bonds and formal
  neutral state at other template positions, preserving blank source charge
  fields separately. The ammonium N is an XS donor and both carboxylate
  oxygens are acceptors. No hydrogen placement or protonation inference runs.

A synthetic 1-butanol/GLY fixture verifies atom mapping, torsions, exclusions
and exact reference geometry. Its intermolecular and intramolecular
energies and Cartesian gradients are compared with manually assigned XS
sites and selected atom pairs. The CLI verifies scalar reference scores
for both supported profiles with a cleared environment. The prototype does
not establish toolkit typing parity, receptor polymer or mmCIF preparation,
conformer generation, native minimization/docking/screening, cache integration
or release qualification.

### I2a native 3D SDF Vina ligand adapter

`fd_chem::native_ligand::prepared` (`adapt_vina_ligand`,
`NativeLigandPreparation::to_vina_prepared_molecule`) adapts a validated
single-record 3D V2000/V3000 SDF `NativeLigandPreparation` directly into
`PreparedMolecule<NativeAtom>` in memory without formatting or reparsing
intermediate PDBQT records or computing an artificial PDBQT digest.

- Admission is strictly `NativeProfile::Vina` on declared-3D SDF V2000/V3000
  states; `Vinardo` and `Ad4` requests, non-3D or non-SDF states,
  and relative V2000 isotope mass differences (`Isotope::MassDifference`, which
  have no absolute `u16` mass number for `PreparedAtom::isotope`) fail closed
  with typed `NativePreparedLigandError` variants.
- `NativeAtom` implements `PreparedAtomCoordinates` directly, and each retained
  `PreparedAtom<NativeAtom>` keeps the exact `NativeAtom` (`NativeAtomId::Source`
  for 1-based SDF source atoms or `NativeAtomId::GeneratedHydrogen` for
  valence-completed polar hydrogens, unquantized FP64 `position_angstrom` and
  `partial_charge_e`, `formal_charge`, `isotope`, `rigid_fragment`). The
  original `NativeLigandPreparation` remains the authoritative owner of source
  records/bonds (`source()`, `state()`, `perception()`), `ChargeProvenance`,
  explicit-H `StereoMetadata` (`stereo()`, `stereo_atom_ids()`), and
  `HydrogenProvenance` rows (`prepared_index == Some(idx)` for retained polar H,
  `None` for nonpolar carbon-bound H merged into `parent`).
- Topology, Vina XS site assignments, `retained_parent_serial`,
  `root_atom_indices`, `active_torsion_count`, `vina_effective_torsions` and
  1–2/1–3/1–4 `bonded_exclusions` reuse `PreparedLigandSystem`, rebuilding only
  the `PdbqtBranch` index view validated by `check_torsion_tree`. The returned
  `PreparedMolecule<NativeAtom>` works directly with generic
  `PreparedMolecule::to_kinematics` and `build_molecular_system`.
- `provenance.schema_version` uses `GRAPH_POLICY` (`native-sdf-graph-v1`, not
  `fdmol-v1`) so `provenance.input_sha256` is unambiguously the raw SDF byte
  digest (`state.provenance.source_sha256`) rather than a PDBQT file digest;
  `reported_torsdof` stays `None` because SDF carries no PDBQT `TORSDOF` record.
- Direct regressions through the public adapter cover heavy-only
  `CompleteValence` (generated polar H `GeneratedHydrogen{parent, ordinal}`
  with 1-based ordinals, exact FP64 coordinate/charge versus
  `HydrogenProvenance`, seven merged nonpolar rows with `prepared_index == None`
  and conserved partial-charge total), a formal +1 ammonium and an explicit-H
  absolute tetrahedral center whose stereo indices resolve to source ids.
  Native-vs-exported tolerance is checked only for the pinned Vina butanol case.
- Scope boundary: the C1 `fd_chem::native_preparation` (`NativeAtomRecord`)
  prototype remains unchanged for `score-complex --native` replay,
  `fd_chem::native_ligand::export` remains unchanged, and no CLI flags are
  added ahead of the native receptor boundary and R3a/I1 result provenance.

### I2b embedded SMILES conformer adapter

`fd_chem::native_embedding::Conformer::prepared_molecule(graph, NativeProfile::Vina)`
and `PreparedMember::prepared_molecule(graph)` run or verify `Conformer::prepare`
(source and chemical-graph identities, atom count, distance, planarity and
stereo validation, plus preparation-coordinate and explicit-H retained/merged
hydrogen parent and identity agreement on `PreparedMember`; there, retained
atoms must also carry the graph atom's element, isotope and formal charge, and
the `ChargeProvenance` receipt must keep the model and iteration count recorded
by `Ensemble::prepare`, the graph formal total, the bitwise retained
partial-charge sum and explicit-H `unmerged_charges_e` order)
and reuse the I2a adapter core (`native_ligand::prepared::adapt_parts`, shared
with `adapt_vina_ligand`) to return an `EmbeddedPreparedMember` directly, with
no PDBQT and no extra chemistry or embedder. It holds the
`PreparedMolecule<NativeAtom>` plus the single `prepare` call's full
`HydrogenProvenance` rows (merged nonpolar H have `prepared_index == None`),
`ChargeProvenance`, `stereo_atom_ids` and the coordinate-free
`chemical_graph_id()` and `source_state_id()` accessors, so code holding the
in-memory member need not re-prepare it or lose those histories. (The later
F03 `prepared-library` snapshot persists the member but re-derives it on
reopen; see below.)

- Admission is `NativeProfile::Vina` on SMILES-sourced graphs only. Other
  profiles, SDF-sourced graphs, a source state whose digest or atom origin
  disagrees with the SMILES text, foreign graph/conformer pairs (including
  distinct SMILES declarations with the same `chemical_graph_id()`), coordinates
  violating bounds or stereo, and desynchronized `PreparedMember` coordinates,
  retained/merged hydrogen provenance, retained atoms whose element, isotope
  or formal charge differs from the graph (for example a preparation of the
  other heavy isotope of `CCO`/`[13CH3]CO` at identical coordinates) or an
  inconsistent charge receipt fail closed with `Error::Input`,
  `Error::Geometry` or `Error::Chemistry`. These are unkeyed in-memory
  software-consistency checks against the graph and the model/iteration
  receipt recorded at `Ensemble::prepare`; they are not tamper resistance or
  scientific validation. Prepared bonds, perception and typing are not
  compared with the graph, and per-atom unmerged charge values are still
  checked only through the existing I2a accounting.
- `provenance.input_sha256` is the raw SMILES text digest (not a `.smi`
  source-row digest), `molecule_id` the source state ID (returned by the
  `source_state_id()` accessor), and `schema_version` is `native-smiles-graph-v1`
  (`EMBEDDED_SMILES_SCHEMA`), distinct from the SDF `native-sdf-graph-v1`;
  `preparation_options` records
  `reader=smiles-dg profile=fd-dg-v1 member_id=… member_seed=… graph=native-smiles-graph-v1 … hydrogen_geometry=fd-dg-v1 …`
  (generated H reuse the distance-geometry embedding; `native-local-h-v1` stays the 3D SDF policy).
  `chemical_graph_id()`, the coordinate-independent `fd-native-chemical-graph-v1`
  explicit-H graph digest, is an `EmbeddedPreparedMember` accessor computed
  from the graph at preparation; it is not a `PreparationProvenance` field.
  `member_id`/`member_seed` are copied from the caller-supplied `Conformer` or
  `PreparedMember` and label the member; they do not attest that the seed was
  executed. Atoms keep `NativeAtomId::Source` (SMILES ordinal) and
  `GeneratedHydrogen{parent, ordinal}` identities with unrounded FP64
  coordinates and partial charges; `graph.stereo()` remains the authoritative
  stereo owner, validated against the explicit-H id order (source atoms, then
  generated hydrogens by parent); `stereo_atom_ids` exposes that association.
- Single and non-first conformers across bounded in-memory `Ensemble` and
  `PreparedEnsemble` batches ([WS29-C](29c-native-distance-geometry.md)) share
  the exact provider chemistry, `chemical_graph_id()` and `source_state_id()`
  while preserving distinct ascending `member_id` / `member_seed` lineage
  without renumbering. When I2b landed no CLI/library conformer store existed.
  The later experimental F03 `prepared-library` snapshot (below) stores one
  member per `.smi` row; a multi-member conformer store and persistent cache
  integration remain future work.

## F02: Shared immutable state and cache
Reuse #30 DiskCache/CacheKeyBuilder and bounded memory cache.
Parent-chained keys: raw record bytes/digest and selection -> state/
graph/map and prep policy/tool/template -> conformer conditioned
geometry (or graph only for unconditioned embedding), generator/
parameter/seed/attempt policy -> typed/scorer profile/geometry ->
grid identity (box, frame, receptor member, spacing, profile/precision,
kernel version). Cache ligand ensemble once across receptors/seeds
where exact generator dependency matches; do not conflate protonation
or reference geometry. Receptor generation key includes pocket/
box/mobile partition. Immutable verified entries with byte quotas,
lease/eviction, concurrent misses single-flight under bounded ownership,
digest/schema validation, corruption not hit; never persist GPU
pointers. Shared graph arrays separate from coordinates; immutable
state atom map exact. Don't assume a cache hit eliminates scientific
work already spent; record origin/avoided work and reused identity.

## F03: Bounded execution
Reuse screen_intake multi-record SDF/JSONL, extend bounded SMILES
record intake with stable ordinal/record ID, malformed/oversized failure
row and input digest. Never load all library or all generated pairs.
CPU pool obeys total CPU budget (embedding and local solver nested
threads not multiplied); stage scheduling fairness, incremental ready
queue, dispatch when threshold/max wait/EOF/pressure, final tail flush.
Reserve prep/embedding O(N²), conformer retention, graph/cache, pinned
staging, GPU workspace, output credits in bytes and counts; safe
cancel/drain, no raw device handles crossing threads. A/D/B/C/E
generation failures retain terminal task/attempt outcomes, no pose
fabrication. Physical batch shrink cannot reduce conformer/scientific
budget. Track wall/CPU/queue/cache hit/miss, generated/accepted/rejected
and actual evaluation work, GPU idle and peak RSS/VRAM.

### F03 ingress: `.smi` rows (#214 I2)

`screen_intake::SmilesRows` streams `.smi` with an explicit convention: one
physical line per row, `SMILES` or `SMILES<TAB>label` (no CSV guessing, no
header or comment handling). Each row carries a 1-based physical ordinal,
byte offset, line ending and the SHA-256 of its exact bytes including the
terminator; the label is metadata only. Duplicates stay separate rows (no
in-memory id set). Blank, UTF-8 and syntactic row errors are yielded as
rejected rows and the next row is still read; line/total-byte/row-count/I/O
failures end the stream with an error and `boundary()` (last complete row
count and byte offset). `boundary()` is the *decoded* position only, not a
persisted/emitted checkpoint: rows buffered in an aborted partial
`BoundedIntake` batch are already counted but were never delivered, so resume
must use the consumer's durable terminal-row record. A bare CR at unterminated
EOF is row content (hashed, and rejected as an invalid SMILES/label byte), not
a CRLF. It implements `IntakeItem` for `BoundedIntake` credit, charging owned
bytes (record + digest + retained strings), not `source_bytes`. Chemistry validity, persistence schema, checkpoint/resume and screen
integration remain open; no throughput is claimed.

### F03 snapshot: prepared SMILES library (`prepared-library`)

Opt-in experimental CLI (`ferrumdock prepared-library build|inspect|verify`)
over `SmilesRows` and `Conformer::prepared_molecule`. It is a separate
`fd-prepared-library-v1` root, not an `fd-result-v1` dataset: the canonical
result codec is bound to result tables, task/pose identity and Parquet, so only
the atomic no-replace `Staging` publication is shared (re-exported from
`result_dataset/screen.rs` because `result_dataset.rs` is outside this slice's
paths; an owner may move that one line).

- Scope: Vina profile, one deterministic fd-dg-v1 conformer per row (the first
  of `embed`'s 8 attempts that succeeds, so `member_id` is 0..=7; its
  `member_seed` must equal `derive_member_seed(run seed, member_id)`), complete-valence polar H, per-row Gasteiger
  charge model recorded in the stored ledger. No dedupe set: duplicate SMILES
  are separate rows with identical members.
- Layout: `prepared-library.manifest` (written last, ends in its own SHA-256)
  and `shard-NNNNNN.fdpl`. Shard names derive from the index. Shards close at the
  row cap or byte cap (defaults 1024 rows / 8 MiB). One entry may use at most
  `--shard-bytes` minus the 16-byte shard header and the 4-byte entry frame.
  A prepared entry over that limit becomes a terminal `entry_too_large` row with
  the same ordinal, byte span, line ending, row digest and SMILES or label, and
  no member. If even that member-less row exceeds the cap (for example a long
  label under a small `--shard-bytes`), `build` aborts with `row N cannot be
  stored: ...; raise --shard-bytes` and publishes nothing. Rerun with a larger
  `--shard-bytes`. Exact byte counts of the v1 encoding are not a contract.
- Entries: exactly one per physical row with ordinal, byte offset, source bytes,
  line ending, row digest, terminal reason (`prepared`, the seven syntactic
  reasons, `unsupported_smiles`, `embedding_failed`, `prepare_failed`,
  `entry_too_large`) and, for prepared rows, the SMILES/label, the full
  `PreparedMolecule<NativeAtom>`, hydrogen and charge ledgers, explicit-H atom
  ids and `StereoMetadata`. Floats are raw bits; the encoding is canonical and
  every entry is decode-compared (and re-encoded identically) before commit.
- Capacity: input totals are derived, not the generic `SmilesRows` 1M-row /
  1 GiB cap: `max_records = rows_per_shard x 100000 shards` (default
  102,400,000 rows) and `max_total_bytes = max_records x (64 KiB line + CRLF)`,
  by checked arithmetic over the existing `IntakeLimits`; impossible products
  are rejected. Nothing counts the input first and memory stays bounded by the
  line, row-cap and shard-byte limits. Exceeding the shard ceiling is a hard
  framing abort that publishes nothing. The manifest parser enforces the same
  envelope and a canonical byte form. Tested through a scaled boundary
  (2 shards x 2 rows: 4 rows pass, 5 abort); no million-row preparation or
  benchmark was run.
- Publication: an `IntakeError` aborts and publishes nothing. Files and the
  staging directory are fsynced, then one no-replace rename. The output path
  must not exist, contain `..` or have a non-canonical parent.
- Reopen: `open` reads only the checked manifest (final digest, strict line
  order, totals) and the exact root file list; a root without a valid manifest
  is not a library. A shard is read lazily, size- and SHA-256-checked, then each
  entry is revalidated: the reconstructed row is re-run through `SmilesRows`
  (canonical syntax, line end, byte length, digest); the member is re-derived
  from its stored coordinates with `rederive_member` (the same
  `Conformer::prepared_molecule` path, and stereo against the parsed SMILES)
  and must equal the stored member exactly, which covers typing, torsion tree
  and active count, charges and ledgers; attempt id/seed are range- and
  seed-checked. `build` runs this same check before publication.
  `inspect --row` prints `chemical_graph_id` and `source_state_id` for a
  prepared row from that re-derived member. `source_state_id` is the persisted
  `provenance.molecule_id`, which re-derivation requires to equal the parsed
  SMILES source state; `chemical_graph_id` is not stored in the v1 entry and
  is recomputed from the parsed stored SMILES on each load. Frame
  checks (offset 0 for row 1, contiguity, span within the manifest total,
  `Eof` only on the last row, exact entry count with no trailing bytes) run per
  shard. Manifest and shard files open `O_NOFOLLOW|O_NONBLOCK` with an
  inode check; the root, trailing-slash links and non-regular entries are refused.
  `verify` reads all shards and reproduces counts, byte offsets and the row-digest chain.
  The ordered row walk yields individually validated rows; only `finish` after
  the end-of-walk manifest check reports success. Unit tests show `finish`
  failing for an unstarted walk and for one stopped after its last row, and an
  in-memory manifest with a wrong chain yielding every row, then one terminal
  error, then nothing, with `finish` failing and `verify` returning that error.
- Verified in tests: mixed duplicate/blank/UTF-8/unsupported/CRLF/final-row
  input, row- and byte-cap shard tails, second-shard corruption (open and shard
  1 pass, shard 2 fails), no clobber, missing/truncated manifest, hard framing
  abort, and bit-identical coordinates/charges/XS types with identical direct
  Vina evaluation after reopen. A rehashed sign-only tamper that sets `-0.0`
  in `vina_effective_torsions` (rigid) or in a retained polar H
  `transferred_charge_e` passes `Library::open`, which does not decode row
  bodies, but fails loading that row (`inspect --row`) and `verify` as
  non-canonical, because re-encoding must reproduce the stored bytes.
- Parallel preparation: `build --prepare-workers N` (1..=64, default 1 = the
  unchanged serial loop; range checked before any output is created) runs
  `classify`/`finalize` on N scoped CPU threads. Rows enter only through
  `BoundedIntake<_, SmilesRow>` with one row per batch and a window of 2N rows
  (128 KiB of byte credit each, covering the 64 KiB line cap); a row's credit is
  returned only after the single coordinating thread has written it. That
  thread alone writes shards, counts and the chain and takes results strictly by
  source sequence (a `BTreeMap` reorder buffer, never arrival order), so the
  reorder buffer and result channel hold at most 2N finalized entries. Seeds and
  attempt ids derive from the run seed and row content only, so shards, manifest
  and chain are byte-identical to the serial build. Accepted row failures
  (rows stored with a rejection reason such as `unsupported_smiles`,
  `embedding_failed`, `prepare_failed` or `entry_too_large`) are ordinary
  terminal rows: the build succeeds and the manifest counts them. A worker
  error is different: an `Err` from finalizing a row (for example a rejection
  that still cannot be stored within `--shard-bytes`) aborts the build and
  publishes nothing. Panic catching applies only to the parallel workers:
  each `fd-prepare` thread turns a panic into that row's worker error so the
  writer never waits on a missing position. The serial loop
  (`--prepare-workers 1`) is unchanged and does not catch panics. In the
  parallel path the first failing position in source order is reported,
  dropping the job channel stops the other workers, and a source failure is
  reported after all earlier rows, as in the serial loop. Memory
  bound (by construction, not measured RSS): 2N intake rows plus at most 2N
  encoded entries, each at most `--shard-bytes`, plus the current shard buffer;
  embedding work per row stays bounded by the fixed 8 attempts. Tested on a
  33-row mixed input (macrocycle retries, rejects, malformed bytes, CRLF, an
  unterminated last row) across 7 shards with 2/3/8 workers: all files equal
  the serial bytes and reopen-verify. Appending a long suffix to that input
  extends its unterminated 33rd row past the 64 KiB line cap. With
  workers the intake may read and reject that line before the 32 earlier rows
  are written; by construction the source failure is returned only once every
  submitted row has been written, and staging is removed after the abort. The
  test observes the same exit status, stdout and stderr for 1 and 4 workers and
  no output root or `.fd-stage-*` staging directory afterwards; it does not
  observe how many shards were staged. No speedup was measured.
- Not implemented: resume of a partial build, multi-process or sharded build
  integration, `screen` coupling, multi-member ensembles, profiles other than
  Vina, throughput measurement.

## F04: Canonical result integration
Record topology/conformer, original and actual used member, generator
name/version/parameter digest, policy/seed/energy/unit/model/availability,
parent and valid/invalid evidence, actual preparation effort and cache
provenance in existing #55 typed schema; update via #55 owner, no
parallel result format. Keep necessary generated geometry for standalone
SDF/paired receptor export; optional raw template unavailable explicit.
Distinguish input conformer records from final pose, not fabricated dock
rank or search effort. Preserve all task statuses in #58 durable
journal, immutable terminal retry rule, no silent rerun on recovery.
Never treat cache/conformer result as exact RNG/optimizer checkpoint.

## F05: Acceptance
Native vs prepared path same graph/coords/scorer and explicit starts
=> same scientifically selected results within declared tolerances.
No Python/C++ process or intermediate files for qualified native
fixture; explicit external reference still works. Cache exact hit/
miss/mismatch/state/seed/template changes/corruption and bounded
concurrent loads; multi-record bad input, slow prep/writer, EOF/cancel,
device failure and recovery preserve every task row and actual effort.
Multi-receptor reuse and ensemble matched IDs, source-independent
Parquet export, no duplicate pairs or oversubscription; measure actual
RSS, throughput and GPU wait. G owns promotion, actual GPU benchmark.

Typed standard-protein receptor (`prepare_pdb_receptor_typed`, Vina PDB only, no
PDBQT text) is specified in
[29d D06](29d-native-receptor-preparation.md#d06-typed-receptor-lane-i2-no-pdbqt-text);
the I2 CLI consumes it together with the typed ligand and I1 identity work.

Fixed standalone sulfate retention for Vina/Vinardo is specified in
[29d D09](29d-native-receptor-preparation.md#d09-opt-in-retention-of-a-standalone-sulfate-dianion-library-api-experimental)
and exposed by `--retain-sulfate` on `prepare-receptor-native` and
`prepare-complex-native` ([29d CLI](29d-native-receptor-preparation.md#cli-opt-ins-retain-complete-neutral-edogol-and-standalone-sulfate));
AD4 refuses its artifacts.

Fixed standalone neutral DMS retention is exposed by the independent
`--retain-dms` on `prepare-receptor-native` and `prepare-complex-native`
([29d D10](29d-native-receptor-preparation.md#d10-opt-in-retention-of-standalone-neutral-dms-library-api-experimental),
[29d CLI](29d-native-receptor-preparation.md#cli-opt-in---retain-dms-fixed-standalone-dms));
the PB2 helper passes it only on explicit `--retain-dms`, preflights the binary
help, and validates the strict `retained_dms_*` report receipt.

The PB2 helper (`benchmarks/posebusters_v2/prepare_posebusters_v2.py`) exposes
`--observed-v2000-carbon-stereo`, `--retain-edo-gol` and `--retain-sulfate` as
independent native-only opt-ins in one `prepare-complex-native` pass. Each adds a
policy name segment and a per-row `native_preparation_receipt` read from the
CLI's own report; a binary without the switch fails the run in the preflight.
A requested sulfate policy requires the validated receipt (policy, charge domain,
count equal to the groups, residue `SO4`, CCD atoms, formal charges `[0,0,0,-1,-1]`
totalling -2, finite partial charges conserving -2 within 1e-5, distinct positive
source lines/ordinals/output serials; count 0 is a valid explicit empty receipt) and
fails the row otherwise, so an older CLI is never read as "zero sulfate". For
EDO/GOL the receipt validates the envelope, policy, count and every group's heavy
and hydrogen identity, and adds `retained_solvent_hydrogen_provenance`: `none` (no
retained group, a true zero), `observed-source`, `modeled-heavy-only`, `mixed`, or
`unknown` only when every group is an older-CLI group with neither source-hydrogen
field. Half-present fields, a mix of older and current groups, a partial or
contradictory hydrogen set (C-parent hydrogens must be merged, O-parent retained,
with parent/output serial linkage) and nonfinite or mistyped numbers fail the row.
Cache namespaces stay strict: `report=source-h-v1` (EDO/GOL) and
`validation=monocycle-proof-v1` (observed-parity ligand) keep older bytes from
replaying; the strict ligand key is unchanged because failures are never cached. The Meeko/RDKit arm accepts none of these and its
manifests carry no native policy.
