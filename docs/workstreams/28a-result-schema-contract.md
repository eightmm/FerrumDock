# WS28-A [P0] — Result schema and scientific identity

Implementation work package for [WS28 / #54](https://github.com/eightmm/FerrumDock/pull/54),
O28-01. The original planning baseline was `6d4ee052`. The first implementation
increment on `6305386` adds canonical identities and local prepared-pair
checks in [fd-chem](../../crates/fd-chem/src/result_identity.rs). The preview
Parquet writer and existing result and export formats still use their established
IDs. Storage, recovery, runtime adapter coverage and qualification remain below.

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

### Canonical encoding v1 for prepared pairs

The Rust library uses the existing SHA-256 and emits lowercase hexadecimal
digests. Each payload starts with the framed UTF-8 prefix
`ferrumdock/result-identity/v1/` followed by the domain name in the same string.
All strings, including nested digests, are UTF-8 with an unsigned 64-bit byte
length. Unicode is used verbatim. List counts, ordinals and indices use unsigned
64-bit integers. Integers and IEEE 754 binary64 bit patterns use little endian.
Boolean bytes and option tags use 0 for false or absent and 1 for true or
present. Other tags below are one byte. Coordinates are finite, interleaved
x/y/z in angstroms in prepared atom order. A producer widens finite FP32 values
exactly before passing them to the encoder. The encoder preserves all finite
bits, including the sign of zero. Frame IDs identify a coordinate system and
come from the caller.

| Domain | Field order after the domain string |
| --- | --- |
| `topology` | Prepared schema, role (receptor 1, ligand 2), typing policy, hydrogen policy (explicit-all 1, united-nonpolar-polar-retained 2), ordered atom list, sorted bond list, root index list, ordered branch list, optional PDBQT TORSDOF. |
| `conformer` | Topology digest, frame ID, atom count, one xyz triple per atom. |
| `request` | Operation (dock 1, screen 2, score 3, minimize 4), receptor conformer digest, ligand conformer digest, scorer profile, version and parameter digest, objective (direct 1, grid 2 followed by spacing), optional search box (center xyz, full size xyz, stiffness), operation-specific effort, counted scientific policy list. |
| `task` | Run instance ID and logical task ordinal. |
| `attempt` | Task fields and retry ordinal. |
| `pose` | Attempt fields, logical start ordinal and candidate ordinal, geometry stage (evaluated input 1, searched 2, refined 3 followed by refinement ordinal, minimized 4). |

Each atom record encodes the element symbol, raw AD type code, optional XS type
code, optional signed 8-bit formal charge, finite binary64 partial charge,
optional unsigned 16-bit isotope and optional prepared index of the explicitly
declared retained-hydrogen parent. Each bond record encodes the lower and upper
prepared indices, order (single 1, double 2, triple 3, aromatic 4), aromatic
flag and rotatable flag. Bond records are sorted by endpoint pair. Each branch
record encodes the parent and child prepared indices, optional enclosing branch
index and counted moving-atom index list. Atom and torsion order are scientific
input order. Effective torsions, rigid fragments and exclusions derive from the
verified prepared graph and are checked against the captured snapshot during
revalidation.

The bounded entry point revalidates a resolved [PreparedSnapshot](../../crates/fd-chem/src/molecule.rs)
with the existing `fdmol-v1` parser. It checks the caller-supplied combined source
byte and exclusion limits before parsing, caps derived exclusions at the
captured count, and verifies the public prepared fields against the parsed
snapshot. The caller supplies the source budget and accounts for parser
workspace. The combined byte limit is a bound on input size, with transient
memory depending on the existing graph and torsion validation. The existing
format requires an authoritative graph and known hydrogen policy. An
authoritative empty graph remains distinct from rejected unknown connectivity.

Exact SHA-256 digests of the manifest and PDBQT bytes are source provenance.
The prepared serial map is validated against those bytes and is used to resolve
retained-parent and branch links to prepared indices. Serial labels, atom names,
other display labels, preparation tool metadata, paths, remarks and source
formatting stay in the source snapshot. Consistent renaming, serial renumbering
and reserialization can therefore preserve canonical topology while changing
source digests. Topology identity makes no graph-isomorphism or atom-alignment
claim. The current `PreparedMolecule` has no attached stereo authority,
removed-hydrogen map or raw-format source atom map. This increment does not
infer them or claim identity coverage for those adapters.

For dock/screen the effort payload is the ordered seed list, starts per seed,
proposals per start, maximum local evaluations and requested modes. Minimize
encodes maximum local evaluations. Score has no effort payload. Policy entries
are sorted by tag and encode tag and digest of the caller's versioned canonical
scientific policy. Tags are objective 1, initialization 2, search 3, optimizer
4, retention 5, refinement 6, restraints 7 and reporting 8. Dock and screen
require objective, initialization, search, optimizer, retention and reporting.
Score requires objective and reporting. Minimize requires objective, optimizer
and reporting. Optional applicable policies still require a digest supplied by
the adapter. The public request type has no storage or device scheduling fields.
The resolved execution identity, replay checks and complete semantic policy
payloads for every CLI path require the result adapters.

The local validator requires unique catalog, task, attempt, pose and scope
keys. It checks prepared roles, conformer references, atom counts, actual
receptor and frame, task and completed attempt ownership, and refinement parent
lineage. A persisted parent must be local and must precede its child in the same
candidate's coordinate-changing stages. A lineage-only parent must be absent
and its logical key remains explicit. Score-only geometry is the prepared input
ligand in the receptor frame. Preparation rejection can carry no prepared inputs
or poses. Completed tasks can carry no poses.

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

### Implemented local score and rank checks

The prepared-pair validator uses the [`fd-score-terms-v1` registry](../../crates/fd-chem/src/result_identity/terms.rs)
for molecular evaluation rows. Definitions carry canonical term IDs, units,
presence requirements and permitted availability. The registry version identifies
the row vocabulary. Scorer version and parameter digest remain independent
provenance and must agree within a rank scope. The registry has no fields in
the canonical identity digest payloads.

| Profile | Modes | Term conventions |
| --- | --- | --- |
| `vina`, `vinardo` | Direct, grid | Molecular totals, intramolecular reference, box and constraint penalties, search objective, reporting quantities and reported score. `rank_energy` is optional when a separate rank value exists. Pair-level shape values stay outside molecular rows. |
| `ad4` | Direct, grid, imported AutoGrid | Weighted `vdw`, `hbond`, `elec` and `desolv` are intermolecular terms. Both map modes require these splits to be `NotEvaluated`. Explicit `intra_*` terms preserve the analytic ligand split. The imported-map pose evaluator always computes these terms, the ligand total, box penalty and search objective. The fixed-pose direct and native-grid producers may omit parts of that breakdown. |
| `ferrum-s0` | Direct | Retired historical row. Five physical terms. Positional search output can carry box penalty and search objective independently of the physical score. |
| `ferrum-s1` | Direct | Retired historical row. Five physical terms and three measured interaction terms with the `interaction_` prefix. Partial S1 requires `Unsupported` for `pi_stacking`, `cation_pi`, `halogen_bond`, `metal_coordination` and `torsion_strain`. |

The three registered profiles and the two retired rows use kcal/mol with lower scores preferred. Torsion counts,
rotational weight and the conformational divisor are dimensionless. Each
required term has an explicit availability even when its value is missing.
A finite known value carries no reason and preserves the sign of zero. For an
unavailable value a reason is optional and must be nonblank if supplied. An
unknown historical measurement can be declared independently of the
availability of its geometry. Fixed unavailable states take precedence over
unknown, so even a historical AD4 grid row must label its unavailable inter
split as `NotEvaluated`. Missing input `reported_torsdof` for Vina-form
reporting can be declared `NotApplicable`. A flat projection must match the
designated term bit for bit and uses null for any permitted unavailable value.

Each scope declares a comparison group. Its actual prepared receptor conformer,
ligand topology and frame must match the task and its ranked poses. Multiple
members can have different realized ligand conformers in that frame. They must
share the selected term, scorer/version/parameters, evaluation mode, precision,
evaluation stage, score direction and unit, reference policy and reference
identity. Ranking requires a known score evaluated on that pose and a known or
inapplicable reference identity. A Vina-form reported-score scope requires a
known reference identity and the same measured intramolecular reference bits
for every member. Prepared receptor ensembles or library-wide
rankings need their own comparability policy and are outside this prepared-pair
validator.

Primary scopes have unique, contiguous ranks with monotonic scores. Historical
per-start scopes can preserve sparse source ranks. Ties compare scores
numerically, so signed zeros tie in ranking and still retain their original
bits in projections. A scope records either ascending logical start, candidate
ordinal and retry, or ascending producer-supplied tie ordinal. Producer
ordinals encode the producer comparator independently of final rank. The
validator checks the declared order and rejects duplicate tie keys among tied
members. No runtime producer adapter is currently wired to this registry, so
no writer may emit `ProducerOrder` until an adapter carries the source
comparator data and tests its mapping against the producer's independent tie
comparator. The validator checks declared ordinal ordering and duplicate keys.
An adapter test must also establish that the producer comparator determines the
ordinals.
Validation consumes scores without recomputing any scoring or reporting formula.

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

The [v1 digest vectors](../../fixtures/result_identity/v1.tsv) are reproduced by
[Rust](../../crates/fd-chem/tests/result_identity.rs) from prepared snapshots and
an independent [Python](../../benchmarks/tests/test_result_identity.py) encoder.
They cover Unicode framing, source renames and serialization, atom permutation,
hydrogen state, protonation, charge, frame, exact FP32 widening, signed zero,
request policy and effort, retries and stage identities. Rust fixtures also
exercise local reference, rank, lineage and unknown score rejection paths.
