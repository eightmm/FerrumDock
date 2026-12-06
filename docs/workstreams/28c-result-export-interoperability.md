# WS28-C [P0] — Explicit export and interoperable reading

Work package O28-03 for [#54](https://github.com/eightmm/FerrumDock/pull/54).
Documentation-only, main 6d4ee052. Depends on A schema and B validated reader;
D supplies committed-file list/journal, #30 owns authoritative graph/mapping.
Reuse current writer.rs and roundtrip/stereo primitives. No Python dependency
in FerrumDock, external AI, or extra canonical format.

## C01: User contract

Target CLI (not implemented):
- ferrumdock inspect-results RESULT_DIR: compact counts/schema/operation/rank
  scopes and validation level; metadata inspection must not claim full check.
- ferrumdock validate-results RESULT_DIR: full bounded verification of
  committed manifest/journal/files and scientific invariants.
- ferrumdock export RESULT_DIR --out poses.sdf [--task ID] [--top-k K]
- ferrumdock export RESULT_DIR --out scores.tsv
- ferrumdock export RESULT_DIR --out poses.pdbqt --task ID

Infer supported output from suffix; no implicit output format/profile knobs.
Use explicit task/pose and rank scope selection only when needed. Default
export final retained results in deterministic task ordinal and rank order,
not physical arrival order. Top-k is per task's declared final ranking scope,
never cross-ligand/scorer; reject unranked top-k or incompatible scopes.
Score-only evaluated structures can export without fabricated rank. For
library-wide filtering/ranking, provide read-only analysis examples and
explicit score comparison policy outside engine. Preserve original rank IDs,
not renumber on filtered export. Unsupported selectors, invalid K and ambiguous
PDBQT multi-ligand output fail before publish. A small user-facing command
summary may include counts/skipped failures, not a second canonical result.

## C02: SDF fidelity and metadata

Current format_poses_sdf uses V2000, requires AuthoritativeGraph and caps
999 atoms/bonds; records prepared atom serial mapping, charge/isotope and
some Vina-form scores. It cannot be assumed to recover source H/stereo.
Export reconstructed graph from validated typed rows and stored matching
template/provenance, actual final ligand xyz and exact mapping. Preserve
formal charge, isotope, known tetrahedral/E-Z stereo, aromatic/bond order
and authoritative atom identity. No automatic addition/removal of atoms,
guessing bonds or stereoisomers. If known stereo cannot be faithfully
represented, fail explicitly; unknown stays unknown. Use V2000 when
representable, implement V3000 and verified independent parse when required;
until then report unsupported rather than truncating. Canonical Parquet
retains precision; export rounding tolerance documented and tested.
SDF export is not restart format.

Namespace stable FERRUMDOCK_ properties: pose/task/run/member IDs, actual
receptor conformer ID, frame, original ranks/scope/role, source candidate
and seed where available, graph/mapping/H/stereo authority, profile/version,
unit/direction/reference, reported/ranking/search and typed term values.
Use deterministic safe property names from registry and lossless finite
numeric formatting (round-trip Float64 decimal for metadata); unknown/unsupported
has explicit availability status, not zero or misleading empty score.
For multi-stage/term data use documented namespaced properties or a versioned
structured property where necessary; preserve evaluation association with
actual or historical geometry. Escape/reject multiline control sequences,
SDF delimiters and invalid property names/IDs; prevent record injection from
untrusted molecule names/remarks. Never treat source metadata as paths.
Validate counts, identity and independent RDKit parsing in fixture tests.
Do not claim SDF retains every arbitrary nested structure or exact coordinates.

### Dataset SDF implementation slice (2026-12-06)

The dataset-backed `.sdf` export now writes the stored score components and
reporting context as `FERRUMDOCK_` properties. Finite score metadata uses
Rust's shortest round-trip decimal representation, including signed zero;
coordinates remain V2000 rounded and are not canonical. Properties include
the stored rank/scope/role, run/task/attempt/pose IDs, receptor and ligand
conformer IDs, ligand prepared ID, frame, profile, direction, unit, evaluation
mode, candidate identity, torsion/reporting values, feasibility and box metrics. Null torsdof
is `unavailable`, never `0`.

When refinement was requested, its stored fields are written in a separate
`FERRUMDOCK_HISTORICAL_` namespace; null fields are marked `unavailable`.
Unrefined rows emit no refinement properties. The stored `direct_post_score`
is associated with the written pose, while `search_score` and
`direct_pre_score` describe the starting search pose; the export does not
recompute or collapse these values. Legacy docking/minimization SDF formatting
is unchanged. Dataset SDF export rejects control characters, Unicode line
separators, SDF record delimiters and property-header-shaped text in untrusted string
values before publishing the staged file.

Focused acceptance coverage is in `crates/fd-cli/tests/ws28c_sdf_export.rs`
and the `dataset_sdf_rejects_control_and_property_header_injection` writer
unit test. It checks exported identifiers and score bits against the committed
Parquet rows, top-k ordering, source-file deletion and no-clobber behavior.
Stereo reconstruction, V3000 support and independent RDKit parity remain open.

## C03: PDBQT and matched receptor/complex output

Use verified prepared template and atom serial mapping, charges, AD types,
ROOT/BRANCH hierarchy, original torsion topology and actual pose coordinates.
Current writer duplicates rmsd_from_best into both REMARK VINA RESULT RMSD
slots. Do not emit those as Vina lower/upper unless computed with exact
compatible semantics; use FerrumDock native metadata otherwise. Never label
AD4/FerrumScore as Vina affinity. Check fixed-column coordinate range and
round-trip tolerance. Reject unknown template/mapping or mixed chemical states
in multi-model PDBQT; no silent truncation or type invention.

Ensemble pose always resolves actual receptor conformer (including realized
joint refinement once supported), not just reference protein. Provide explicit
matched receptor snapshot export keyed by pose ID, deduplicating only identical
receptor conformers; emit clear mapping table when multiple files generated.
Initially verified receptor PDBQT template export; optional PDB/mmCIF complex
export only after authoritative residue/chain/insertion mapping and validated
writer. Never create fictitious PDB labels or claim joint flexible receptor
support before #44/#49 gates. Exported SDF contains paired receptor ID even if
receptor not separately requested. Test two conformers with identical ligand
pose and differing receptor geometry; pair identity remains correct.

## C04: Streaming, readers and no-clobber

Consume only committed dataset files from B/D validated reader, not arbitrary
globs. Default require final manifest; explicit partial reader only when
supported by D. Do not read original input path to reconstruct export; test
after deleting source input in disposable fixture. Project score columns
for TSV/CSV without loading structures. Stable TSV fields include identifiers,
operation/status, rank/scope/direction/unit/profile/reference, all available
common score components and validity; optional component-long export only
when a concrete need is established. Escaping prevents tabs/newlines and
spreadsheet formula injection from untrusted identifiers; numeric fields
remain numeric. Define missing values and reversible quoting.

Stream bounded record batches and one molecule/conformer catalog per chunk,
apply selection without loading complete dataset. For deterministic logical
order across chunks use bounded external merge/sort or verified ordered
index, not arbitrary glob order or unbounded RAM. Write private staging path,
close/sync and publish new file atomically/no-clobber; multi-file receptor
exports use manifest-last completion under an explicit destination directory.
A failed export never invalidates canonical run. Refuse unsafe names, symlinks,
unknown schema and corrupt rows. No direct mutation or rewrite of source.

Supply minimal read-only PyArrow/NumPy and DuckDB examples using validated
committed file list and local joins on chunk_id + IDs. Reconstruct xyz N×3,
project scores, use rank scope, join actual receptor; show null handling,
no glob of staging/orphans, no unqualified global score sort. External readers
not automatically full validators: document trust and validation precondition.
No embedded SQL/SDK or new model framework.

## C05: Acceptance

- Native round trip ordinary ligand, stereo, isotope, charged ligand,
  merged-H mapping, authoritative zero bonds, missing graph, V2000 boundary
  and V3000 fixture; RDKit independently verifies chemistry/geometry.
- PDBQT hierarchy and mapping, high-coordinate overflow, incompatible states,
  exact/absent Vina remarks; scores and all representable metadata preserved
  from A without recalculation.
- Multi-seed/ensemble rank scope, top-k with fewer modes, unranked score
  rejection, mixed scoring profiles and actual receptor snapshot after source
  deletion. No rank re-numbering or silent score coercion.
- Malformed properties/IDs, traversal, interrupted/full disk, no-clobber,
  corrupted/incomplete source, large streaming export bounded memory and
  deterministic output independent of chunk arrival.
- Cross-reader examples tested against committed golden data, column projection
  and FK cardinality verified. Track output loss explicitly, not merely
  successful RDKit parse.

E owns legacy consumer migration and cutover. Existing writers remain until
parity and export support pass. Do not advertise unavailable formats.
