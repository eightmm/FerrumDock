# WS28-B [P0] — Native Parquet storage and reader

Work package O28-02 for [#54](https://github.com/eightmm/FerrumDock/pull/54).
Design-only; baseline main 6d4ee052. Depends on WS28-A typed schema.
Own the storage codec and private chunk write/read/validation primitives.
WS28-D owns run coordinator, existing #30 journal and commit/ack integration.
Do not implement another runtime or recovery engine.

## B01: Dependency/build gate

At baseline 6d4ee052 the root Cargo.lock had only six workspace crates and CI
used Rust 1.85.1, locked offline. The current host pin is Rust 1.100.1.
Choose a compatible pinned arrow-schema/arrow-array/parquet
set with minimal features, ZSTD and necessary Arrow bridge. Review actual
MSRV/transitive dependencies, platform/CPU-only builds, licenses and maintenance;
record crate versions and full dependency tree after resolving them. Native
ZSTD build requirements must be documented; no GPU toolkit/Python runtime.
Add deterministic dependency prefetch/vendor or equivalent trusted cache
workflow before using --locked --offline CI; ensure clean checkout reproducibility.
No silent MSRV upgrade, network during ordinary execution, new device
dependency, bundled SQL engine or broad Arrow compute stack. Keep build scope
host-only. Dependency choice and build evidence are mandatory, not implied
by this document.

## B02: Codec and layout

Implement one writer/reader registry for the four logical tables in #54/A.
Use the smallest audited Arrow builders and checked nested offsets; reject
invalid input before handing arrays to Parquet. Validate schema exactly at
open and convert to typed views/records as needed. Record file metadata with
table kind, version/fingerprint, run/chunk ID, row count, compute/storage
precision and units. Flat LIST<Float64> xyz only; no proprietary offsets file.
Close and flush complete footer before validation. Empty tables have real
schema-correct Parquet files. Use relative deterministic file names, no
molecule name paths. A chunk is locally self-contained. One file per table
in v1 initially; if a single task exceeds reservation, reject before search
or implement bounded private spill inside one commit group. Never split one
task across independently committed chunks or reduce scientific output.

Implement projection and bounded RecordBatch iterator (scores, task statuses,
catalogs or selected structures); no all-table read, no unconditional decoding
of source blobs. Validate nested offsets/count arithmetic and per-row/field
limits before materialization; handle large coordinate lists and compression
expansion safely. Fast metadata inspection is explicitly not full integrity
validation. Full validation verifies recorded SHA-256/bytes, schemas, row
counts, key closure and typed semantics from A. Unknown major/missing columns/
wrong types/corrupt footer/unsupported codec fail closed. Do not silently skip
bad rows. Expose no ad hoc user format choices.

## B03: Bounded memory and compression

Start simple single-writer CPU reference; use a private chunk builder with
explicit reservation and checked ownership. Budget counts memory for input
owned results, atom/catalog copies, Arrow builders/validity/offset buffers,
row-group/dictionary/compression memory, hashing/readback and pending
output. Reserve before dispatch through #25/#53; D supplies actual credits.
Default candidate policy (not measured): ZSTD level 3; 16–32 MiB row-group
uncompressed soft target plus row cap, 128–256 MiB encoded chunk target,
4096-task soft cap, smaller hard byte cap determined by actual reservation.
Flush early under memory/credit pressure, low task window, idle/EOF/drain;
do not require minimum fill. Disable dictionary on high-cardinality coordinates
unless proven helpful; use ordinary interoperable encodings. Include all four
table builders and compression scratch in estimates; observed RSS and allocator
capacity tracked. Bounded verification must not double the complete chunk
resident memory. Enforce a maximum compressed/uncompressed row/page size
and decoder batch limit that a supported writer can always satisfy.

Measure these parameters internally, no compression/shard/thread CLI knobs.
Record writer policy version, actual file/row-group sizes, queue wait, codec,
wall time, memory and failure point. Codec and physical order cannot affect
scientific result, rank, IDs or request hash. Do not advertise point lookup
or database semantics. Cross-chunk receptor catalog duplication is deliberate;
measure its bytes separately, defer shared global catalog unless evidence
justifies new version and recovery complexity.

## B04: Security and publication primitives

Use new same-filesystem private staging directories/files, create-new
no-clobber semantics, checked relative paths, regular-file/symlink containment,
bounded reads and file descriptor identity where supported by current safe
Rust code. Reuse manifest.rs and ensemble_output.rs patterns without adding
unsafe outside approved driver boundary. File close/sync, directory metadata
sync where supported, digest and length validation; return a sealed group
descriptor to D. Descriptor includes exact relative paths, table kind, schema
fingerprint, row counts, bytes, SHA-256, chunk/run ID, task ID/ordinal evidence.
A sealed group is not committed or acknowledged until D's journal protocol.
No second completion marker or implicit discovery by glob. Fail explicitly on
corrupt/mismatched header, footer, failed close, full disk and unsupported
filesystem guarantees. Clarify same-UID race and power-loss limits; do not
claim transactional guarantees from rename alone.

Use bounded stable key checking inside each group. Cross-group repeated IDs
and final run reconciliation belong to D; verify exact content equivalence
for any reused content IDs, not only same human name. No unbounded global
catalog/digest hash map. Validate hostile Parquet metadata (oversized counts,
nested depth, invalid paths, negative offsets, decompression expansion).
Error categories distinguish corrupt input, unsupported schema, resource
limit, I/O failure and caller cancellation; no panic on malformed file.

## B05: Tests and evidence

- Clean locked/offline Rust 1.100.1 build, fmt, strict Clippy, CPU tests and
  release build with documented dependency cache workflow. Record license/MSRV
  decision and build size/time delta, no GPU claims.
- A golden dataset round trips all finite Float64 bits (including signed zero)
  and nested types via Rust and independently PyArrow/DuckDB. FP32 widening
  exact; projection reads scores without coordinate/source materialization.
- Empty and mixed-result chunks, huge rows, null/zero, wrong metadata, corrupt
  pages/footer, malformed offsets, invalid keys/atom order/coordinate length,
  traversal/symlink, interrupted/short write, hash mismatch, ENOSPC injection.
- Instrument resource caps: slow writer/reader, small reservation, empty tail,
  pressure flush, worst supported row size, malformed/compressed inputs. No
  unbounded buffering, no loss of rows. Measure byte accounting vs actual RSS.
- Deterministic logical equality across row-group/chunk/codec options;
  Parquet bytes may differ. Test explicit refusal of unqualified formats,
  reader caps and unsupported versions.

No default CLI change here. Hand sealed-chunk contract to D and validated
projection to C. E owns benchmark/cutover and live GPU qualification.

## Implementation status (#188 R1)

`crates/fd-cli/src/result_dataset/canonical_codec.rs` derives the Arrow schema,
file metadata and identity checks from `fd_core::result_schema` (no copied
column list). `canonical.rs` adds the single-chunk (`chunks/000000`) writer,
reusing `publish_dataset` (staging, no-replace rename, post-write
`validate`) and the existing `limits::preflight`/`reader::open` bounds. The
manifest `schema` selects the reader explicitly: `fd-result-v1` versus the four
unchanged `fd-*-parquet-preview-*` tags. `validate-results` recomputes
molecule/conformer identities, checks the foreign keys that exist in the
registry (`conformers.molecule_id`, `poses.task_id`,
`poses.{ligand,receptor}_conformer_id`, conformer parents) and runs
`validate_chunk` (attempts, ranks, terminal tasks, finite scores). Not done:
multi-chunk datasets and cross-chunk reconciliation (WS28-D), `export` of
canonical data (WS28-C, refused explicitly), PyArrow/DuckDB interop, and CLI
production wiring (the writer has no operation adapter yet). Row caps per
table: 8192 molecules, 16384 conformers, 4096 tasks, 32768 poses.
