# WS28-C [P0] — Explicit export and interoperable reading

Work package O28-03 for [#54](https://github.com/eightmm/FerrumDock/pull/54).
The current preview covers single-seed `dock` datasets. The broader contract
below depends on the WS28-A schema and WS28-B validated reader. WS28-D supplies
the committed file list and journal. #30 owns authoritative graph and mapping.
Reuse current writer.rs and roundtrip/stereo primitives. No Python dependency
in FerrumDock, external AI, or extra canonical format.

## C01: User contract

The preview supports the following commands for a committed single-seed dataset.

- `ferrumdock inspect-results DATASET_DIR` inspects the dataset metadata.
- `ferrumdock validate-results DATASET_DIR` checks the committed preview dataset.
- `ferrumdock export DATASET_DIR --out NEW_PATH [--top-k N]` selects SDF, PDBQT
  or TSV from the `.sdf`, `.pdbqt` or `.tsv` suffix. A positive `N` writes up
  to that many retained rows in the preview's `0/final` scope and preserves
  their recorded ranks. Export still validates the complete retained pose
  table, including rows beyond `N`. The default exports all retained rows.

The broader contract adds explicit task and pose selection as needed. Infer
supported output from suffix and keep output format and scoring profile distinct.
Default export uses final retained results in deterministic task ordinal and
rank order. Top-k is per task's declared final ranking scope,
never cross-ligand/scorer; reject unranked top-k or incompatible scopes.
Score-only evaluated structures can export without fabricated rank. For
library-wide filtering/ranking, provide read-only analysis examples and
explicit score comparison policy outside engine. Preserve original rank IDs,
not renumber on filtered export. Unsupported selectors, invalid K and ambiguous
PDBQT multi-ligand output fail before publish. A small user-facing command
summary may include counts/skipped failures, not a second canonical result.

### Canonical `fd-result-v1` TSV slice (2026-12-11)

`export DATASET_DIR --out NEW.tsv [--top-k N]` now accepts a canonical
`fd-result-v1` dataset. The current producer is single-seed
`dock --parquet-dir NEW_DIR --result-schema v1`, and `dock` rejects
`--parquet-dir` with multiple seeds. Separately, the exporter accepts a
validated one-chunk dataset of `dock` tasks and reads the primary rank scope of
each task. Its multi-task ordering and per-task `--top-k` are covered by
synthetic chunks in the `canonical_tsv_tests` unit tests. A chunk containing
any other operation fails explicitly ("not implemented") before publication,
as do `.sdf` and `.pdbqt` outputs.
The whole dataset is read and validated through `canonical::read` before any
row is filtered or written, and publication reuses the existing staged,
no-clobber hard-link path.

Rows are each task's primary `task_final` rank scope, tasks in
`logical_ordinal` order and rows in stored rank order, with the original
`pose_id`, `task_id`, `rank` and `candidate_id`. Poses are grouped by task and
scope in one pass over the validated rows (no tasks x poses scan). `--top-k`
selects per task after validation and never renumbers; scores of different
tasks are never compared or merged into a global ranking. Columns copy the designated stored evaluation
(`stage`, `scoring_profile`, `profile_version`, `evaluation_mode`, `precision`,
`score_direction`, `unit`) and its `rank_score`, `reported_score` and
`search_objective`. Nothing is recomputed. Finite scores use Rust's shortest
round-trip decimal (signed zero kept); a null score is the literal
`unavailable`.

The entire canonical dataset is validated before filtering. Separate TSV checks
then apply to the metadata string cells that are emitted (`pose_id`, `task_id`,
`rank_scope_id`, `scoring_profile`, `profile_version` and `unit`). Metadata of
unselected rows does not go through these TSV checks. The export fails if an
emitted cell contains a control character (including TAB, CR, LF and C1) or a
U+2028/2029 separator. It also fails if an emitted cell begins, after leading
whitespace, with `=`, `+`, `-` or `@`, because a spreadsheet may read it as a
formula. Accepted metadata is written verbatim. These string checks do not apply
to stored numeric scores, so negative and signed-zero values are valid.

A failed or `no_valid_pose` task has no primary scope and contributes no row
(no score is invented); a dataset with no ranked task yields the header only. Score components,
multi-stage evaluations and structure formats remain open for later slices.
Preview export is unchanged. Tests: `ws28c_canonical_tsv_export.rs`.

## C02: SDF fidelity and metadata

The SDF writer uses V2000 and requires `AuthoritativeGraph`. It supports up to
999 atoms and 999 bonds and records the prepared atom serial mapping, formal
charges, isotopes and scores. It cannot be assumed to recover source H/stereo.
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
reporting context as `FERRUMDOCK_` properties. Finite Float64 metadata uses
Rust's shortest round-trip decimal digits, including signed zero. A fixed-point
representation that exceeds 200 characters is written in scientific notation.
V2000 coordinates are rounded to four decimal places in angstroms. Properties
include the stored rank/scope/role, run/task/attempt/pose IDs, receptor and ligand
conformer IDs, ligand prepared ID, frame, profile, direction, unit, evaluation
mode, candidate identity, torsion/reporting values, feasibility and box metrics.
A null `reported_torsdof` is written as `unavailable`.

When refinement was requested, its stored fields are written in a separate
`FERRUMDOCK_HISTORICAL_` namespace; null fields are marked `unavailable`.
Unrefined rows emit no refinement properties. The stored `direct_post_score`
is associated with the written pose, while `search_score` and
`direct_pre_score` describe the starting search pose; the export does not
recompute or collapse these values. The legacy docking and minimization writers
use their existing formatting.

Dataset SDF preserves accepted identifiers verbatim in properties. Dataset SDF
and PDBQT reject metadata containing control characters, Unicode line or paragraph
separators, or Unicode 16.0 format characters (General Category `Cf`), including
zero-width non-joiner and zero-width joiner. SDF also rejects blank values,
record delimiters and lines that begin with `>` after leading whitespace.
`FERRUMDOCK_EXECUTION` rejects backend or optimizer values that could introduce
an additional whitespace-separated `key=value` field. Validation errors prevent
publication of the staged export.

`dataset_sdf_roundtrips_parquet_metadata_without_source_files` compares identifiers
and Float64 score bits with committed Parquet rows, deletes source inputs before
export, verifies `--top-k 1` omits the second retained pose without renumbering,
and verifies no-clobber behavior. [CLI integration test](../../crates/fd-cli/tests/ws28c_sdf_export.rs)

The writer tests `dataset_sdf_rejects_unsafe_property_values`,
`dataset_structure_exports_preserve_or_reject_identifiers`,
`dataset_sdf_execution_values_reject_extra_fields`, and
`dataset_sdf_numbers_roundtrip_bits_within_data_line_limit` cover the text checks,
identifier behavior, compound-field checks, and Float64 edge cases. [Writer tests](../../crates/fd-cli/src/writer.rs)

Stereo reconstruction, V3000 support and independent RDKit parity remain open.

## C03: PDBQT and matched receptor/complex output

Use verified prepared template and atom serial mapping, charges, AD types,
ROOT/BRANCH hierarchy, original torsion topology and actual pose coordinates.
The legacy docking writer duplicates `rmsd_from_best` into both `REMARK VINA RESULT`
RMSD slots. The dataset writer uses FerrumDock metadata for pose identity, rank
scope and RMSD. Emit Vina lower and upper RMSD only when computed with exactly
compatible semantics. Reserve Vina affinity labels for Vina. Check fixed-column
coordinate range and
round-trip tolerance. Reject unknown template/mapping or mixed chemical states
in multi-model PDBQT; no silent truncation or type invention.

Dataset PDBQT requires ASCII metadata, so a valid Unicode molecule ID can export
verbatim in SDF and fail PDBQT export. PDBQT rejects values that can inject a
whitespace-separated `key=value` field in a generated remark. For archived source
remarks, it strips `Cf` characters, validates the ASCII `REMARK` record, and
omits stale scoring remarks. The writer tests
`dataset_structure_exports_preserve_or_reject_identifiers` and
`dataset_pdbqt_checks_metadata_and_sanitizes_emitted_remarks` cover these rules.
[Writer tests](../../crates/fd-cli/src/writer.rs)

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

The preview stages each export, syncs its contents and publishes with an atomic
no-clobber hard link outside the dataset directory.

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
