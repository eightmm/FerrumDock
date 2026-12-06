# WS28-A [P0] — Result schema and scientific identity

Implementation work package for [WS28 / #54](https://github.com/eightmm/FerrumDock/pull/54),
O28-01. Status: specification only; no implementation or passing tests claimed.
Baseline main 6d4ee052; inspect current #22/#23/#26/#30/#32/#36/#44/#46/#48/#53
before implementation. This lane owns schema and conversion contracts, not a
second docking runtime, prepared chemistry representation or scoring algorithm.

## A01: One typed boundary

- Establish the common finalized task/pose result at #22/#46, with source
  mappings from #30, scorer-defined reporting from #26/#48 and finalization
  #36. Prefer small adapters from current PoseOutputRecord/RankedPose until
  runtime converges. No Arrow dependency in scientific crates or GPU ABI.
- Define validated borrowed/owned adapters to the result sink. Preparation
  rejection may have no molecule/conformer/pose; a score-only result has an
  evaluated input geometry and no invented rank/search. A failed attempt cannot
  produce a final ranked pose. A valid task can have fewer modes than requested.
- Preserve all current scientific fields in writer.rs, manifest.rs,
  research_api.rs and ensemble_output.rs; inventory and map each (including
  FD-008 benchmark-consumed fields). Distinguish input/prepared identities,
  realized geometry, candidate lineage, actual effort, unknown effort and
  operational timing. Reject required unknown values before dispatch where
  possible; explicitly annotate optional unknowns.

## A02: Schema registry

Create a single schema registry in the host result module (or host-only crate
if justified). Arrow Schema and Rust conversions are generated from one
reviewed field definition or kept in one auditable source of truth. Freeze
schema version after testing; initial v1 field inventory below supplements #54.
No JSON blob replaces core numeric/structural columns.

Use required UTF8 IDs; UInt64 counts/indices/ordinals, Int32 or smaller signed
integer where scientifically appropriate, Float64 finite scores and coordinates,
Boolean, Binary opaque verified source payload, LIST and STRUCT. Define
nullability at every nested field and list item. Every file carries table kind,
major/minor version, run/chunk IDs, schema fingerprint and unit convention.
No enum discriminant serialization. Store exact enum strings. Schema fingerprint
covers ordered field names, nested types, nullability, units and semantic IDs,
not Rust Debug text or Parquet encoding. Maintain golden schema snapshots.
No unknown major or silent coercion. Additive minor fields must be nullable or
have a documented, provably equivalent read default; preserve unknown additive
fields on any lossless rewrite or reject that rewrite.

| Table | Physical key | Core columns / invariants |
| --- | --- | --- |
| molecules | chunk_id,molecule_id | role, prepared_schema, chemical/state identity, source and prepared mapping policy, atom_count, atoms ordered list, bonds ordered list, torsion tree, H and stereo authority/provenance |
| conformers | chunk_id,conformer_id | molecule_id, frame_id, atom_count, coordinates_xyz, source/prepared snapshot digest, member/generator IDs, optional parent and actual template payload |
| tasks | chunk_id,task_id | run-local unique task ID and logical ordinal, operation, request digest, input refs/ensemble members, resolved request and effective execution config, status/error, work, attempt history, selection/metric, retained counts and ranking scope definitions |
| poses | chunk_id,pose_id | task/attempt IDs, candidate lineage, role/stage, input ligand/receptor refs, actual receptor ref, frame, atom_count, coordinates_xyz, rank and scope, typed evaluations and flat score projection, validity |

Coordinates use flat LIST<Float64> interleaved x/y/z in angstroms with exactly
3*N finite non-null entries; zero-based prepared atom indices, checked length
and arithmetic; FP32 compute values widen exactly, FP64 stored losslessly.
Document signed-zero handling for content identity; do not normalize stored
coordinate bits as a side effect. Never derive coordinate order from SMILES or
a nearest-neighbor match. Atom fields distinguish missing formal charge from
known neutral and unknown bonds from empty authoritative graph. Store partial
charge, raw type and profile-specific typed features separately. Distinguish
template source bytes from normalized topology; include actual source state
metadata/bytes where required for export without original paths. Mapping is
partial only where explicitly declared (e.g. merged H); authoritative
present atoms require a validated mapping. Bond indices in bounds, no duplicate
undirected bonds, stereo annotation must have valid references. Receptor
auth/label chain and insertion IDs are nullable if not known; do not invent.

## A03: Identity and referential integrity

Use domain-separated, length-framed canonical hash encoding with explicit
endianness, integer widths and finite IEEE bits. Cross-language golden vectors
must include Unicode IDs, +0/-0, atom order, protonation, charge and frame
differences. Separate display name, source hash, prepared topology ID,
coordinate/frame conformer ID, scientific request digest, resolved execution
identity and run instance ID. Scientific request hash includes search budget,
seed, scorer and all result-changing policy; excludes output path, row order,
codec, shard size and writer/GPU scheduling. Effective backend/kernel/version,
precision and RNG policy are stored separately and checked for replay; never
conflate request identity and observed device identity.

Task ID unique within run, logical ordinal not storage row. Attempt ID contains
task and retry ordinal; seed/logical start is independent of routing. Pose ID
derives from run/task/attempt + logical candidate + coordinate-changing stage,
not rank/chunk or arrival. If a refinement changes geometry, retain a parent
candidate reference and new ID. A nonpersisted parent is labeled lineage-only.
Same molecule/conformer content ID across chunks requires identical canonical
content; join catalogs locally on chunk_id and content ID. Include cross-run
source IDs for shard merges without silently assigning a new scientific identity.
Local FK checks: all required actual receptor/ligand topology and conformer
refs present, atom counts/frame compatible, pose belongs to its task and
observed attempt, no duplicate IDs, no successful pose on failed attempt.

## A04: Scores and ranks

Each evaluation row/struct identifies scorer profile/version/parameter digest,
evaluation mode, numerical precision, stage, evaluated geometry ID (or explicitly
historical unavailable geometry), direction/unit, reference convention/identity
and named components with availability and optional reason. Registry defines
term IDs and expected units per scorer; unsupported/not evaluated/unknown/not
applicable are not zero. Preserve raw inter/intra/reference, penalties, divisor,
search objective, final ranking score and reported score separately. No serializer
formula or recomputation. Flat projection is checked against designated typed
evaluation, not independently written. A missing rank is null, not zero.

Rank scope is an explicit scientific entity: task final ranking, per-seed
historical rank, pooled ensemble rank; stable scope ID, comparison group,
selected final stage and direction. Primary persisted final rank unique and
contiguous 1..N within its declared scope, no requirement that score ties have
equal rank; validate recorded tie policy. Preserve source rank separately.
No cross-ligand/scorer comparison merely because kcal/mol units match. Define
comparison_group from scorer/parameters, chemical/frame comparability and
reference policy. For screening, per-ligand top pose and library-level ordering
by an explicitly compatible score policy are distinct operations; no automatic
global rank across tasks. Score-only/minimize results do not fabricate dock
rank. If pooled ranking is defined, retain per-seed scores and reference values,
but canonical final scope points to pooled selection. Receptor strain/prior
unavailable is explicit. Cluster support counts state observed/retained policy;
never thermodynamic populations.

## A05: Golden test contract

Required tests (implement alongside actual shared result adapter):
- A01 CPU dock -> task + final poses; no-valid-pose, preparation rejection,
  failed/unknown effort, one/many seeds and receptor ensemble, score-only and
  minimize fixtures when supported.
- A02 independent Arrow schema snapshot and Python/PyArrow read; empty list vs
  null, nested null item rejection, checked 3*N, nonfinite values, malformed
  atom maps, unknown stereo/charges, schema major/minor mismatch.
- A03 cross-language content IDs, input renames, coordinate/order/state changes,
  identical rows across chunks, reordering/codec invariance, rank changes and
  refinement parent links, duplicate IDs and foreign-key mismatches.
- A04 rank inversion between independently referenced seed scores, mixed
  directions/units/profiles, null vs true zero, grid vs direct, actual receptor
  identity and scope-filter behavior.
- A05 inventory-based parity against old writer/manifest/API for pinned inputs,
  seed, effort and score; no changed ranking or scientific budget.

Produce machine-readable schema and fixture files only after reviewing actual
common result types. No dependency upgrade or CLI cutover here. WS28-B consumes
this registry; C consumes validated rows, D consumes typed results; E qualifies.
