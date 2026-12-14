# WS28 [P0/P1] — Canonical Parquet result dataset and explicit molecular export

Status: proposed implementation contract (documentation-only Draft). Reviewed main
[`6d4ee052`](https://github.com/eightmm/FerrumDock/tree/6d4ee0527a40e3cee54745dfa48d3e7897ee0dfd)
and open #22, #23, #25, #26, #30, #32, #34, #36, #44–53 on 2026-12-04.
No implementation, benchmark, dependency upgrade, schema cutover or GPU qualification
is claimed by this document.

## 1. Decision and scope

Make one versioned, self-contained Parquet **result dataset** the canonical persistent
result of every supported molecular computation: dock (single, multi-seed,
double ensemble), screen, score and minimize. One result directory, one schema,
one read/validate/export implementation. No standard/screen/research storage profiles,
no mandatory SDF/PDBQT/TSV duplicates, no proprietary coordinates file, no embedded
database, no Python dependency in the Rust engine. JSON is reserved for small
control-plane manifests and the existing/planned crash-recovery journal; it must
not be an alternate scientific result format.

Keep `fdmol-v1`, preparation inputs, caches and actual search checkpoints distinct
from result storage. Do not rewrite the preparation contract or claim a result file
restores RNG/optimizer state. No external AI subprocess (owner scope #45), model
fitting, bulk training decoy generation (#40 deferred), new scorer or search policy.
Do not add an output-profile matrix, user-facing compression/shard/row-group/
writer/precision tuning flags, or a service. Operational policies are internal,
versioned and recorded; preserve scientific request identity and effort when
storage packing changes. A pure in-memory research API remains usable without
filesystem side effects; its explicit persistence path consumes the same result type.

Why: current dock.rs finalization (around 5254–5275) builds all three text
representations and writes PDBQT/SDF/TSV plus manifest per task; screen.rs uses
that task layout; ensemble_output.rs emits numbered individual PDBQT files and
member snapshots; score-complex reports stdout; research_api.rs returns separate
RankedPose/DockResult. Current writer.rs has a V2000 size limit, PDBQT rounding
and authoritative graph precondition. It writes one RMSD into both Vina lower/
upper columns. These are reasons to separate canonical storage from interoperability
exports, not evidence that current output I/O dominates. PR #53 adds ragged
execution and automatic writer selection; consume its finalized results, do not
fork its scheduler. #22 owns typed execution, #36 finalization, #30 recovery and
mapping, #25/#53 worker credits; WS28 owns persistent representation and export.

## 2. Public contract (target, not current CLI)

```text
ferrumdock dock ... --out-dir result/
ferrumdock screen ... --out-dir result/
ferrumdock score-complex ... --out-dir result/
ferrumdock minimize ... --out-dir result/       # after #46 implements the operation
ferrumdock inspect-results result/
ferrumdock validate-results result/
ferrumdock export result/ --out poses.sdf
ferrumdock export result/ --out scores.tsv
ferrumdock export result/ --out poses.pdbqt --task TASK_ID
ferrumdock export result/ --out top.sdf --top-k 5
```

The result directory is the user-facing object, including for one ligand. Stdout
is a compact human status/summary, stderr diagnostics. All persistent molecular
results use the same schema; scores-only calculations are evaluated input poses,
not fabricated docked poses. In v1 store the actual coordinates of every retained
pose (including score-only evaluated input). Do not add a coordinates omission
switch until a real workload justifies a separately specified semantic capability.
Default retention continues to be existing scientifically selected top modes;
the serialization layer never changes selection. No candidate/trajectory dumping
by default; future archive consumers use the same schema with explicit roles and
the retention evidence required by #34. Do not activate deferred dataset work.

Export infers format from the suffix, refuses unknown/ambiguous formats, defaults
to a new path, never modifies canonical data. Top-k means at most k final retained
poses per explicit ranking scope, not top k across unrelated ligands/scorers.
Optional exact task/pose selection; pooled seed/ensemble ranking scope must be
explicit and default to the task's declared final scope. Reject mixed/incompatible
global rankings rather than sorting by an arbitrary numeric column. Score-only
or unranked selections cannot pretend to have ranks. Stable ties and ordering
follow recorded ranks/IDs; filtered exports carry original IDs and ranks. For
ensembles, support explicit matched receptor/complex export as described below.
No new public format/profile switch after cutover. During migration, a single
temporary opt-in Parquet path is acceptable and removed after acceptance.

## 3. Dataset layout and physical partitioning

```text
result/
  manifest.json                  # final completion marker, schema, digests, counts
  journal.jsonl                  # bounded append-only operational records (#30)
  chunks/
    000000/
      molecules.parquet
      conformers.parquet
      tasks.parquet
      poses.parquet
    000001/
      molecules.parquet
      conformers.parquet
      tasks.parquet
      poses.parquet
```

Four **logical** tables, one physical format, same paths/schema for single and
large runs. A small run normally uses one chunk; a failed/no-pose task still has
a tasks row and schema-correct empty poses table. Empty molecular catalogs are
valid only when no corresponding prepared inputs are available. A chunk is an
immutable commit group and has local foreign-key closure: store each referenced
molecular topology and each needed conformer once per chunk. Catalog rows in
different chunks may repeat identical content IDs; the logical identity is the
same, but the physical row key includes chunk_id. Join on (chunk_id, content_id),
never on content_id alone over the union of chunks, which could multiply rows.
A duplicate content ID with differing canonical content is corruption.
Avoid global RAM dictionaries, mutable shared Parquet files and cross-chunk
publication dependencies initially. Repeated receptor snapshots across chunks
are a deliberate bounded-overhead tradeoff for independent reads, writers and
recovery, not per-pose duplication. Measure bytes attributable to repetition;
only consider a shared immutable catalog in a later schema revision if measured
cost warrants the additional dependency and recovery complexity. No separate
uncompressed SDF cache in v1.

One writer owns a chunk; group IDs allocated by a single run coordinator,
not GPU ordinals, file arrival or molecule names. Independent Slurm processes
write separate roots; validated merge is explicit (#30/#52), not concurrent
append into the same directory. A group can contain multiple bounded row
groups and, if needed for large tasks, multiple part files per table under the
same commit group; initial implementation may cap task size before dispatch
and keep one file per table. No task may be split across independently committed
groups, and no silent truncation to fit a file. Oversized valid work needs
checked reservation, safe bounded spilling within the group or explicit early
rejection. Release physical storage identity from scientific identity.

## 4. Schema: fd-result-parquet-v1

Specify machine-readable Arrow schemas and checked Rust conversion in implementation.
Every file has table kind, result schema version, run/chunk ID and units metadata.
Column types below are logical; use standard Parquet LIST/STRUCT primitives,
not JSON blobs for core queryable fields. Required means non-null; unknown is
nullable with reason/availability status (not zero/NaN/empty placeholder).
Use stable field names, UTF-8 IDs, UInt64 counts/ordinals with checked arithmetic,
Float64 coordinates/scores. All finite values validated before and after write.
Enums use stable explicit string labels, never Rust enum discriminant order.
Metadata, ordering, atom-index base, hash canonicalization and limits are
versioned; row order is not an ID. Schema negotiation rejects unknown major
versions, permits only documented additive nullable evolution with a tested reader;
incompatible change requires a migration, not implicit reinterpretation.

| Table / grain | Required content and key semantics |
| --- | --- |
| molecules: one prepared chemical state/topology per chunk | chunk_id, molecule_id (content digest), role, chemical/state identity, prepared schema and graph provenance, atom_count, ordered atoms LIST<STRUCT> (canonical/source/prepared identity, element, atom name/serial, chain/residue/insertion where available, formal/partial charge, isotope, H state, type namespace, authoritative annotations), bonds LIST<STRUCT> (zero-based atom indices, order, known stereo), mapping for generated/merged/removed H, graph/stereo availability, torsion topology, prep policy/version/digests; no fake graph or chirality |
| conformers: one referenced geometry per chunk | chunk_id, conformer_id, molecule_id, source/member identity, frame_id, atom_count, coordinates_xyz LIST<Float64>, exact source/prepared artifact identities, original template/provenance needed for export, generator/state/member annotations, optional parent conformer_id; includes starting receptor/ligand geometry and actually modified receptor snapshots |
| tasks: one terminal logical task per run | chunk_id, task_id, logical input ordinal, operation, request_digest, input identities/ensemble member sets and frame/box (nullable for score-only), resolved scientific configuration, status/termination/error code and bounded message, actual work ledger (including known vs unknown), timings and effective execution identities, attempts LIST<STRUCT> with attempt ID/parent/status/spent work/retry disposition/device provenance, selection/metric/retention policy, retained_count and ranking scope IDs; final row once, earlier attempts are not independently ranked tasks |
| poses: one persisted pose/result record | chunk_id, pose_id, task_id, attempt_id, candidate/source lineage, role/stage, ligand_molecule_id, initial_ligand_conformer_id, receptor_conformer_id (actual paired receptor), initial_receptor_conformer_id when distinct, frame_id, atom_count, coordinates_xyz LIST<Float64>, rank/rank_scope (nullable for unranked), basin_id and metric/retention metadata, typed scores, geometry/stereo/clash/box/constraint validity and status, optional parent/starting candidate identity |

Atom order: coordinates_xyz is a flat interleaved [x0,y0,z0,x1,y1,z1,...]
list in angstroms, exactly 3 * atom_count finite Float64 entries, in the
stored prepared topology order. The convention and frame are explicit, with
validated mapping to source atoms; no independent ligand alignment. This
ragged representation uses one simple numeric leaf and is easy to decode into
NumPy; no padding, bespoke binary offsets, lossy quantization or cast to FP32.
Widen native FP32 results exactly to FP64 and record actual compute precision.
A different precision/storage policy is a future measured schema decision,
not an ordinary user flag. For 10 million poses × 40 atoms, raw FP64 coordinates
alone are 9.6 decimal GB before compression; actual compressed size is unknown.
Retain the actual final Cartesian coordinates, not only a reconstructible SE(3)
and torsion parameter vector.

Content IDs use SHA-256 over a versioned domain-separated canonical encoding of
scientifically relevant topology, mapping, chemistry/provenance or conformer
coordinates/frame (explicit integer widths, ordered arrays, UTF-8 lengths,
finite IEEE values, signed-zero policy; golden cross-language test vectors).
Never derive them from paths, Parquet compression, rank, or GPU assignment.
Do not conflate prepared topology identity, prepared conformer identity and
display ID. Preserve source bytes/digests where required for exact prepared
identity and standalone export, e.g. a verified immutable PDBQT template and
fdmol snapshot payload in the conformer row (binary/text columns excluded by
projection); use existing fd-chem types and authoritative mapping, not a second
chemistry parser. Opaque source payloads are archival/interoperability evidence,
not an alternative to the typed scientific columns. Verify embedded bytes against
digests and typed rows; external input paths are provenance only, not export
dependencies. Source H reconstruction is not implied by source mapping; missing
authority remains explicit. Reject unsupported export instead of inventing bonds,
charges, H, residue/chain labels or stereo.

Task IDs unique in a run; run instance identity distinct from scientific request
digest. Request digest independent of output path, writer scheduling and codec.
Attempt IDs capture retry lineage. Pose ID derives from run/task/attempt plus
stable logical candidate/phase identity, never rank or row location; preserve
source seed/chain/proposal/logical start and pre/post refinement relationship.
Reranking changes rank, not pose ID; refinement that changes coordinates is
a new identity with parent. A parent not retained is an explicit lineage
reference, not a dangling required artifact. Score/minimize tasks preserve
input geometry and realized output semantics. For rigid ensembles reference
the actual receptor member; for joint refinement store the realized receptor
conformer as a new row; never substitute the input/reference receptor.
Use identical canonical frame, chemistry/state and comparison policy for pooled
rankings; preserve basin/seed/member evidence under #32/#44. An empirical score
across receptor members is not calibrated binding free energy. Population counts,
if emitted, must label actual observation/retention policy; no Boltzmann claims.

### Score representation

Common flat columns for projection: rank_score, reported_score, search_objective
(nullable when inapplicable), rank_direction, score_unit, profile_id and version/
parameter digest, evaluation mode, comparison_group_id and reference identity.
These are a validated projection of typed scoring records, not independently
computed values. Search objective, final rank key and reported value may differ.
A typed LIST<STRUCT> of evaluation stages contains stage, evaluated pose identity,
coordinate association (same stored geometry / stored parent / historical geometry
not retained), scorer/version/parameters, numerical mode, score direction and units,
raw inter/intra/reference and conformational correction, box and constraint
penalties, optional receptor strain, solvation, named component LIST<STRUCT>
(term_id, value, unit, availability, reason). Scorer registry owns stable term
IDs, definitions and required terms. Reject duplicate terms, nonfinite numbers,
inconsistent projections and invalid score units; preserve distinctions between
measured zero, unsupported, not evaluated, unknown, and not applicable.
Do not flatten unvalidated arbitrary score names into schema columns. No
recalculation of rank or reporting formula by serializer/exporter.

Vina/Vinardo reference convention from reporting.rs and AD4
profile-specific semantics from #26/#47/#48 are recorded, including active
torsions vs TORSDOF vs effective torsions. Grid/direct, pre/post and retained
rank versus source rank remain separate; do not use independently referenced
per-seed scores for pooled comparison. Receptor strain/solvation unavailable
must not become zero. Score-only has no fake search effort; distinguish
evaluation-only from search and finalization. A completed task with valid
poses is not a claim of native binding or local convergence. Geometry checks
record metric and status, thresholds and violations from #36; not all diagnostics
are hard filters. Missing or failed checks are explicit.

## 5. Native writer, memory and durability

Use Rust Arrow array/schema and Parquet crates at the host output boundary
(initially fd-cli/src/results modules; consider a dedicated host-only fd-results
crate only if dependency isolation/API reuse justifies it). Do not introduce
Arrow types in fd-core/fd-scoring/fd-optim, CUDA ABI or device kernels.
The historical design baseline was Rust 1.85 / pinned 1.85.1, locked offline,
with almost no third-party dependencies. Select and pin mutually compatible Arrow/Parquet
versions and transitive dependencies, minimal feature set (Arrow and ZSTD),
document MSRV/licenses/security/build size and provide a reproducible
dependency prefetch/vendor workflow or reviewed equivalent. Keep normal
prepared-only build GPU-toolkit/Python independent; no runtime downloads.
Do not assume latest crate is compatible or silently upgrade the toolchain.
Native ArrowWriter docs explain row-group buffering and explicit flush:
https://arrow.apache.org/rust/parquet/arrow/arrow_writer/struct.ArrowWriter.html
and https://github.com/apache/parquet-format. Verify APIs on the actual pinned
version. Dependency approval/build gate before default cutover.
The current host pin is Rust 1.100.1 from the root toolchain and
`rust-version`. Rust 1.85.1 is no longer a current build gate.

Pipeline: finalized typed owned result -> existing bounded CPU output workers ->
incremental RecordBatch builders -> Parquet row groups -> closed chunk files ->
durable commit -> acknowledged task. No device handles/pointers crossing owner
threads. Reuse #25/#53 scheduler, admission and worker failure propagation.
Choose writer count internally from CPU/memory budget, one owner per file.
Baseline policy to test (not a measured optimum): ZSTD level 3, approximately
16–32 MiB uncompressed row groups with max row cap and early flush, target
128–256 MiB total encoded chunk data, cap task count (e.g. 4096) and total
buffered bytes including catalogs, builder capacity, dictionary, compression
scratch and pending queues. Thresholds are versioned internal soft targets;
hard reserved byte limits and checked per-task sizes override them. Record
actual observed row groups, shard sizes, bytes, memory and codec version.
Disable dictionary encoding for high-cardinality coordinate leaves unless
measurement supports it; use stable ordinary encodings, no custom codec.
Start single writer CPU reference; only add parallel serialization using
existing worker budget and evidence. Project score columns without loading
coordinate/source payloads; filter row groups when possible, no claims of
indexed point lookup.

Prevent credit deadlocks: reserve output before dispatch; credits stay held
until committed acknowledgement; flush when memory/credits/window pressure,
idle timeout, EOF, cancellation or worker drain would otherwise stall.
Never require a minimum shard fill to acknowledge a small run. Track actual
resident memory in addition to estimates; large rows, compression, hash
verification and catalog copies are part of the budget. Bounded streaming
reader/exporter uses row/byte limits and checked nested offsets; no unbounded
read-to-string or all-task/pose collection.

Durability protocol (integrate with #30 M05/M06, not another journal engine):
1. Reserve a new run root and immutable run header/journal identity (request,
   schema, binary/kernel/scorer/config and input digests); reject output
   conflicts, symlink/path traversal and untrusted sizes. Single coordinator.
2. Write group files into private same-filesystem staging paths; finalize footer,
   flush/sync files, verify schema, row counts, relative paths, bytes, SHA-256,
   references and local invariants using bounded reads. Use existing safe
   filesystem containment/no-clobber boundaries; no unsafe workaround.
3. Publish immutable group under a unique final name, sync directory metadata
   where supported. Append and sync one complete journal commit record
   containing group ID, artifact digests/counts and attempt identity evidence.
   Only this record authorizes visibility/acknowledgement; a visible group
   without a valid commit record is not a successful result. No overwrite.
4. On completion, reconcile exact logical tasks and attempts, validate final
   journal prefix and counts, publish manifest last atomically, sync as supported.
   Root manifest is small: schema, run ID, run status, immutable request/build
   identity, journal digest/length, total committed groups/rows/tasks/status counts,
   policy version and timing boundaries. Per-group file digests live in the
   committed journal, avoiding a duplicate unbounded manifest list.
5. Reader follows only committed journal entries, not directory globs; default
   requires validated terminal manifest, with explicit partial/recovery reader
   for an interrupted run. A truncated final journal line is not a commit;
   corruption in a committed prefix or mismatched file fails closed.
   Orphan staging/published groups are quarantined/refused until a verified
   reconciliation; do not infer success from paths. Resume skips exactly verified matching terminal tasks. Retry incomplete or
   failed **nonterminal attempts** only before a final task row commits, under
   explicit attempt policy preserving spent/unknown effort. Once a final task
   row (including failure) commits, it is immutable in that run; an operator
   retry of committed failures creates a new child run with explicit parent
   run/task/attempt lineage (WS28-D). Never replace a final row in place. Use bounded
   disk-backed/external sort reconciliation when the task list exceeds memory;
   do not add a database server or unbounded hash set. Same-UID adversarial
   filesystem and crash-durability guarantees remain bounded by actual platform
   primitives and tests; do not claim power-loss atomicity on unqualified FS.
   Multi-file rename alone is not a transaction.

Distinguish run completed/partial/cancelled/failed and task completed,
no_valid_pose, rejected, execution_failed, cancelled, etc. Reuse shared
status model; every finalized logical task gets a terminal row, even with zero
poses. A run can be partially successful but cannot be marked fully successful
with missing rows, failed commits or unknown task outcomes. After fatal crash
there may be no manifest; journal distinguishes known work and unknown in-flight
attempts. Current exit 0/1/2 semantics retained initially; do not hide failures
when the file is valid. Timing separates search, finalization, queue wait,
serialization/compression/hash/fsync, and end-to-end publication; no fake
per-task elapsed time from group timing.

## 6. Interoperability and export

Reuse writer.rs as export serialization, not a search output sink. SDF exporter
reads only committed records, joins within group, reconstructs ordered graph,
writes actual pose coordinates, charge/isotope/known stereo and reversible atom
mapping; V2000 when representable, V3000 otherwise when implemented/tested.
Preserve all representable evaluated numeric scores, units, profile/version,
reference/direction, rank, validity, pose/task/member IDs and stage-specific
breakdowns as stable namespaced SDF properties (including explicit availability
where useful; no invented numeric values). Document fixed-column rounding
tolerance and how original graph/H/stereo cannot be reconstructed when not
available. Fail selected export explicitly for missing authoritative graph or
unsupported fidelity; canonical data remains valid. SDF is not the canonical
restart/precision format. Never silently add/remove atoms on export.

PDBQT export requires verified matching prepared template and mapping, exact
torsion tree/types/charges and coordinates substituted in correct order. Do not
write a misleading Vina-compatible affinity/RMSD remark for other profiles;
Vina lower/upper RMSD semantics must be correct or absent, with explicit native
metadata. TSV/CSV exports use typed projection and stable columns (optional
flattening of supported component definitions); no invented score. For ensemble
SDF carry matching receptor conformer ID and provide explicit export of matched
receptor snapshots/complexes keyed by pose ID, with original/actual member and
frame. Export receptor PDBQT only where supported; PDB/mmCIF complex export
requires authoritative chain/residue/atom mappings and a validated writer, not
fictional reconstruction. Do not advertise unsupported exports. For multi-ligand
PDBQT, require unambiguous task/ligand selection or explicitly separate files.
All exporters stage no-clobber outputs, validate finite geometry/mapping and
cleanly fail without altering canonical dataset.

Python usage uses PyArrow/Polars, SQL external DuckDB, no Python SDK dependency
in FerrumDock. Document chunk-aware reading through a validated file list (not
uncommitted globs), projection of scores, reconstruction of xyz into N×3,
group-local joins, example export to RDKit. Provide a small read-only Python
example/test for interoperability; no embedded SQL engine or separate training
API. Consumers must see rank semantics and nulls, not merely numeric energies.

## 7. Ordered implementation and ownership

| Increment | Work and gate |
| --- | --- |
| O28-01 [P0] | Freeze scientific result/score identity and schema specification with #22/#23/#26/#30/#36/#46/#48; canonical hash vectors and golden small fixtures for all currently supported operations, missing data and ensemble. Resolve conflict with #53 automatic dispatch. No hot-path change. |
| O28-02 [P0] | Add minimal pinned host-only Arrow/Parquet dependencies after MSRV/offline/license check, schema conversions, safe reader/writer, validator, single chunk CPU fixtures and fault injection. Temporary migration sink only, common typed result drives both reference exports and new dataset. |
| O28-03 [P0] | Native SDF/PDBQT/TSV export from dataset alone, source graph/stereo and mapping validation, explicit unsupported behavior, score projection and rounding tests. Keep old readers/converter for historical artifacts where fidelity is provable; do not fabricate missing fields or re-rank legacy results. |
| O28-04 [P1] | Wire bounded chunk writing to screen, multi-seed, double-ensemble and score/minimize results as those operations land. Reuse #25/#53 scheduler and #30 journal; commit/ack, recovery, cancellation, input mismatch and multi-device shard reconciliation. |
| O28-05 [P1] | Benchmark locked CPU fixtures and representative distinct-ligand GPU workload, including I/O-only replay, slow/full filesystem, single/multi-GPU and ensemble catalog repetition; #31/#51/#52 acceptance lanes. Verify no scientific differences, bounded memory and practical throughput before promotion. |
| O28-06 [P0 release gate] | Atomically cut default molecular results over to Parquet once relevant operation gates pass; update README/CLI docs/examples/status, benchmark readers and tests. Stop ordinary SDF/PDBQT/TSV dual writes and remove temporary migration flag. Preserve explicit export and documented legacy read/migration where possible. No new format/profile matrix. |

Ownership: fd-cli results/schema/read/write/export + manifest integration (WS28);
fd-chem graph/state and source mapping (#30); scorer/reporting (#26/#28/#47/#48);
typed request/result (#22/#46); search identity/ledger (#23), archive/ranking
(#32/#34/#44), finalization (#36), resource lifetimes/credits (#25/#53),
journal and task resume (#30). Baseline CI stabilization #20 first; use stacked
implementation PRs on landed dependencies and reuse existing branches when
appropriate. This is an independent documentation-only change; no parallel
implementation of runtime, scheduler or checkpointing. Update #50 policy docs
to treat output operational knobs as internal, and #51 conformance/#52 operational
qualification to include dataset acceptance. #45 removal of external AI remains
unaffected. No changes to bundled PTX, kernels, or default scientific policies.

## 8. Acceptance and evidence

- Golden schema and cross-reader round trip: Rust writer/reader, PyArrow and
  DuckDB; empty/null vs zero, nested ragged lists, 0/1/many poses, mismatched
  lengths/indices/digests/duplicate IDs, schema mismatch, missing/unsupported
  chemistry, FP64 bit preservation and FP32 exact widening. Independently
  verify projection equals typed final score and all retained ranks/IDs.
- Legacy vs canonical results: same resolved request, seed, work, backend,
  profile and finalization; same selected candidate IDs, ranking, coordinates
  within existing declared tolerance, all score/reference/penalty and work
  semantics. Compare CPU/GPU only under existing numerical guarantees; no
  assertion of bitwise CPU/GPU parity. Canonical round trip must preserve the
  actual stored finite coordinates exactly, independent of text export rounding.
- RDKit/PDBQT/ensemble export: authoritative single/multi-record graph,
  charge, isotope, known stereo and reversible mapping, V2000/V3000 limits,
  invalid graphs and nonfinite/overflow cases, paired receptor member and
  actual refined receptor (when supported). Export succeeds after original
  input files are removed from a disposable fixture; no hidden external
  dependencies. Check score metadata, rank scope and no-clobber behavior.
- Recovery/fault: empty/all-failed/mixed tasks, duplicate/reordered task and
  GPU arrivals, canceled/unknown work, injected disk-full, short write,
  compression/hash/footer/commit/ack errors and crashes at every publication
  boundary. No false terminal success, no double counting, no dropped failures,
  no implicit retries, no cross-group join multiplication. Validate orphan and
  malicious path handling with bounded readers. Test resume equivalence and
  explicit unknown work; preserve safe CUDA lease draining.
- I/O benchmark: current text layout vs Parquet from identical finalized result
  replay, then end-to-end fixed scientific workload; singleton, 1k/100k and
  representative 1M logical tasks when resources allow, 1/10 retained poses,
  varied atom counts and receptor ensembles, cold/warm filesystem, ZSTD and
  row-group candidates internally. Record wall and p50/p95 latency, actual
  serialized bytes/file counts, read/projection and SDF export throughput,
  peak RSS/queue/CPU, GPU idle/occupancy and write wait, repeated receptor bytes,
  fsync/hash costs and restart time. Include actual 1/2/4-GPU runs only when
  available/authorized; no simulated hardware speed claim. Baseline one
  successful task = up to four current files; new file count scales with
  committed chunks, not poses or tasks. New dependency build/CI cost included.
- No default promotion until exact scientific/integrity gates and practical
  singleton usability pass, bounded memory is demonstrated and measured
  workload throughput/size tradeoffs are reviewed. Do not weaken scientific
  budgets, checksums or validation to achieve a speedup. Publish measured
  thresholds/limits and blockers with benchmark environment/revision.

This document supersedes the proposed multi-output-profile idea for canonical
molecular results only. It does not describe currently implemented Parquet
support. Existing outputs remain supported until the staged cutover.

## 9. Implementation PR index (2026-12-04)

The following are independent documentation-only work packages based on
main 6d4ee052; they refine this design rather than create alternative
implementations. Stack or retarget actual code changes on landed dependencies.

| PR | Increment | Ownership / dependency |
| --- | --- | --- |
| [#55 — WS28-A](https://github.com/eightmm/FerrumDock/pull/55) | O28-01 | Typed schema, IDs, rank/score semantics; #22/#23/#26/#30/#36 |
| [#56 — WS28-B](https://github.com/eightmm/FerrumDock/pull/56) | O28-02 | Native codec, dependency/MSRV/offline build and bounded sealed group; A |
| [#57 — WS28-C](https://github.com/eightmm/FerrumDock/pull/57) | O28-03 | SDF/PDBQT/TSV export, chemistry fidelity and external readers; A/B and D committed reader |
| [#58 — WS28-D](https://github.com/eightmm/FerrumDock/pull/58) | O28-04 | Result sink, existing scheduler/journal, retry/recovery and Slurm merge; A/B, #25/#30/#53 |
| [#59 — WS28-E](https://github.com/eightmm/FerrumDock/pull/59) | O28-05/06 | Benchmark consumer migration, scientific and storage conformance, release cutover; A–D, #20/#31/#51/#52 |

Implement A and the B codec before production integration; C can develop
against validated committed golden fixtures while D wires the actual result
sink. E owns final qualification, not a premature default switch. Keep current
output compatible until all required gates pass. The child work packages add
explicit rank scopes, nested schema evolution and hostile-input limits,
dependency provisioning for locked offline CI, standalone chemistry export,
immutable terminal retry semantics, and the benchmark path migration.
No implementation or test result is implied by the creation of these Draft PRs.
