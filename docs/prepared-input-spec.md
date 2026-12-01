# Prepared molecular input specification

Status: **recommended implementation draft for FD-001; no JSON importer or
whole-molecule parser described here is implemented.** Updated 2026-12-01.

This document turns the input boundary in
[chemistry-and-scoring.md](chemistry-and-scoring.md) into a concrete implementation
contract. It supplies decisions for the next coding increments, rather than
claiming that configuration names create supported functionality. Task ordering
and status belong in [implementation-plan.md](implementation-plan.md) and
[implementation-backlog.md](implementation-backlog.md).

## 1. Evidence and decision status

| Item | Status | Consequence |
| --- | --- | --- |
| Preserve atom identity; separate raw labels, topology and scorer types | Accepted project constraint | No silent atom deletion, default typing, or index guessing |
| Rigid receptor plus one flexible ligand initially | Initial project scope | Flexible receptor and macrocycle closure need separate work |
| Strict atom-record parser, 22 AD labels, 19 explicit XS types | Implemented | See `crates/fd-chem/src/lib.rs`; this is the current executable boundary |
| Topology-dependent Vina typing, PDBQT field definitions | Verified upstream specification | Pinned source is [R8](references.md#r8--autodock-vina-pair-terms) |
| Prepared JSON sidecar as the first complete molecule contract | Recommended draft choice | Review and implement in FD-001.01; no accepted parser exists yet |
| Restricted whole-file PDBQT grammar below | Recommended draft choice | Define a deliberately explicit input profile and reject unsupported records |
| Bare-PDBQT connectivity reconstruction | Separate, deferred compatibility profile | Never silently substitute it for authoritative topology |

The current command `inspect-pdbqt` inspects atom records, detects duplicate
serials, and rejects model containers. It does not apply the state machine,
graph checks, or typing procedure specified here. `examples/atom-records.pdbqt`
is an inspection fixture, not a valid prepared molecule.

## 2. Two input paths with different evidence

### 2.1 Recommended primary path: prepared PDBQT plus authoritative graph

Take externally prepared PDBQT as the source of initial coordinates, raw AD
labels, partial charges and declared torsion records. Take a versioned sidecar
as the source of the complete prepared covalent graph, atom correspondence,
hydrogen/protonation policy, and preparation provenance.

An adapter may produce the sidecar from prepared SDF/MOL plus a validated atom
map, or from another chemistry toolkit's already prepared molecule. FerrumDock
does not regenerate protonation, aromaticity, partial charges or bond orders in
this milestone. Authoritative means that the source of each property is
declared; it does not certify that an arbitrary supplied structure is chemically
correct. Contradictions must be reported before numerical scoring.

Recommended `strict-prepared-v1` rules:

1. Hash every source artifact and validate schema/role/units before allocating
   normalized molecular arrays.
2. Parse all records, retaining input order and source locations.
3. Resolve the complete prepared graph and its exact atom map. Validate it
   against the records and preparation policy.
4. Validate root/branch declarations against the graph and derive rigid
   fragments and moving subtrees.
5. Assign contextual XS types using the pinned profile. Compare any declared
   expected type with the result; mismatches fail.
6. Build an immutable prepared molecule only after all required checks pass.
   A list of successful individual atom parses cannot be promoted directly.

Coordinates in the parsed PDBQT are canonical for this initial path. A sidecar
coordinate copy must match them within a documented round-trip tolerance
(proposed maximum absolute component difference: `1e-9` angstrom). A higher
precision original SDF coordinate set is separate provenance, not a competing
coordinate source. A later SDF-first path can make a different declared choice.

### 2.2 Bare PDBQT: explicit compatibility fallback, not a default

`ROOT` and `BRANCH` do not supply every covalent bond or its order. Therefore a
bare PDBQT cannot satisfy the primary contract solely because its atoms and
torsion tree parse.

An optional future `vina-inferred-v1` profile could reproduce the **pinned**
upstream distance/type connectivity procedure. That profile must declare its
algorithm revision, geometric thresholds, mobility assumptions, and inferred
properties; retain ambiguity diagnostics; and have its own golden fixtures.
Unknown bond order/formal charge/aromaticity remains unknown unless a separate
named source resolves it. A distance heuristic must not overwrite supplied
authoritative bonds, assign neutral formal charge by default, or claim a
chemically complete SDF round trip.

For the initial full importer, recommend `NeedsAuthoritativeTopology` for bare
PDBQT. Record-only inspection remains available. Enabling the fallback requires
a separately reviewed increment and does not replace the primary fixture path.
Meeko's SMILES/index remarks can contribute to a declared preparation/export
adapter, but arbitrary remarks do not automatically become trusted topology
([R9](references.md#r9--meeko-preparation-and-export)).

## 3. Atom identity, hydrogen handling and data states

### 3.1 Identity is independent of buffer position

Use three separate identities:

| Identity | Meaning | Required invariant |
| --- | --- | --- |
| `atom_id` | Stable identifier within a prepared molecule | Unique and unchanged across poses and output serialization |
| `source_ref` | Artifact ID, source atom ordinal, record line and external serial | Resolves to exactly one original record; serials need not be contiguous |
| `internal_index` | Dense implementation/storage index | Derived and reversible; never computed as `serial - 1` |

Also retain mappings to the original chemistry source if it has a different
atom order or a different hydrogen representation. Artifact IDs refer to hashed
content, not to a filename alone. Atom names and residue identifiers are
metadata, not primary keys. An ID reused in another ligand must be qualified by
that molecule's identity when batching.

The first normalized host ordering should preserve prepared input encounter
order. GPU packing may use another order only with checked forward/inverse maps.
Output coordinates must be restored through those maps. Atom removal from a
scoring array is not removal from the prepared molecule.

### 3.2 Hydrogens are a recorded transformation

Keep `H` and `HD` in the raw/prepared identity ledger. Donor assignment requires
the retained `HD` adjacency before ordinary XS pair sites omit hydrogen atoms.
Do not interpret “hydrogen excluded from pair scoring” as permission to delete
all hydrogen records.

For a preparation source that merges nonpolar hydrogens, retain a transformation
ledger: original hydrogen ID, original parent ID, prepared parent ID, original
charge when known, merge policy/version, and whether its charge contribution
was transferred. A many-to-one preparation map is not an invertible coordinate
map; keep the retained molecule/template needed for reconstruction. FerrumDock
must not reconstruct removed H coordinates from that map alone.

If preparation already supplied merged charges, preserve them. Do not merge a
second time or recompute charges without an explicit preparation operation.
Meeko's default `H` merge with retained `HD` is one named convention, not a
universal file property [R9](references.md#r9--meeko-preparation-and-export).

### 3.3 Required, optional, unknown and derived values

Proposed schema rules: absence means an optional field was not supplied; `null`
means explicitly unknown where that field permits it; `0`, `false` and `[]`
mean known values. An unknown neighbor list is never represented as an empty
complete list. Reject unknown top-level keys except inside a namespaced
`extensions` object, and reject unsupported schema versions.

The proposed per-molecule envelope, informally `PreparedMoleculeV1`, uses exactly
`role: "ligand"` or `role: "rigid_receptor"`. It does not combine a receptor and
ligand in one artifact. The schema name/version and role are independent of the
filename extension or a future CLI option name.

The ligand role requires `declared_torsion_tree` and `reported_torsdof`; the rigid
receptor role omits both and rejects them if supplied. Its active torsion count
is a derived zero. A receptor's disconnected selected components are represented
by its prepared graph, not by adding a synthetic ligand root or dummy bonds.

| Property | Primary ligand requirement | Rigid receptor requirement | Source/validation |
| --- | --- | --- | --- |
| Stable IDs, record map, element, finite coordinates | Required | Required | Verify source correspondence and registered AD element |
| Prepared partial charge | Required, finite | Required, finite | Preserve record value and charge-method provenance; unit is elementary charge |
| Formal charge | Known integer in authoritative fixture profile | May be explicitly unknown only under a documented prepared receptor profile | Never copy partial charge into this field or default missing values to neutral |
| Isotope | Optional/unknown allowed | Optional/unknown allowed | Preserve known isotope; do not infer it from mass or name |
| `source_identifiers` | Optional where not supplied | Preserve when present | Model/chain/residue/insertion/altloc identifiers and original atom name; unknown is not a fabricated blank selection |
| `original_atom_refs` | Required when preparation source order or atom set differs | Same rule | References into hashed original chemistry artifacts, separate from the prepared PDBQT map |
| Full covalent adjacency | Required and complete | Required for contextual typing within declared receptor components | Bond list has its own completeness flag and source |
| Bond order and aromaticity | Known for authoritative ligand graph | Supplied by the selected prepared receptor profile | Do not perceive aromaticity from coordinates in this milestone |
| Prepared hydrogen state | Required and complete | Required and complete for typed sites | Explicit H plus implicit/merged state and transformation provenance |
| Protonation/stereochemistry policy | Required provenance; state may be `not_applicable` | Required selection/preparation provenance | Preserve states rather than selecting a new tautomer/stereoisomer |
| Raw AD label | Required | Required | Exact, case-sensitive supported token |
| XS assignment | Derived after validated context | Derived after validated context | Optional expected value is an assertion, not an override |
| Rigid fragments/moving subtrees | Derived from checked graph and declarations | All selected components rigid | No caller-controlled unchecked GPU indices |
| `reported_torsdof` | Required nonnegative integer from ligand PDBQT | Not applicable | Distinct from active and effective torsion counts |
| `active_torsion_count` | Derived | Zero | Number of validated pose-variable axes |
| `vina_effective_torsions` | Derived by scoring/report profile before reported affinity | Not applicable | Can remain unresolved for FD-001 geometry fixtures; required by FD-003 reporting |

Scorer-specific exclusions also need named semantics. FD-001 supplies complete
topology and mobility so FD-003 can derive validated pair/exclusion lists; it
must not treat arbitrary sidecar index pairs as authoritative without checking
their source graph and profile.

### 3.4 Graph field conventions for the primary draft

Atom and bond IDs are nonempty strings; atom ordinals are zero-based and text
line numbers are one-based. Bond endpoints name two distinct existing atom IDs.
There is at most one covalent bond per unordered pair. All numerical values are
finite; counts are nonnegative integers. Atomic isotope, when known, is a
positive integer mass number. Formal charge is an integer, independent of the
floating-point partial charge.

Proposed bond `order` values are `single`, `double`, `triple`, and `aromatic`.
`aromatic: true` requires `order: "aromatic"` and aromatic endpoints; the reverse
does not mean every bond between aromatic atoms is aromatic. A single biaryl
connection can remain single. An external adapter must resolve a Kekule-versus-
aromatic representation using its declared chemistry toolkit/profile, rather
than asking FerrumDock to invent an aromaticity perception procedure. Unknown
order is rejected by the authoritative ligand profile and is a separately
labelled state only in a future inferred-input profile.

Bond `mobility` is `rigid` or `rotatable`, subject to graph/tree validation.
Rotatable status is prepared input, not a rule that every single bond can rotate;
amide restrictions and other preparation decisions remain traceable. Polar
donor hydrogens needed by this profile are explicit `HD` neighbors. A known
implicit nonpolar hydrogen count is allowed; it cannot stand in for missing
donor-hydrogen context. Explicit hydrogen lists must exactly match graph
neighbors of element H, without duplicating them in the implicit count.

Graph completeness refers to all retained prepared atoms, including retained H;
known implicit/merged hydrogens are represented by the separate hydrogen state
and original-source transformation map, not by missing graph edges to invented
atom IDs. For `H`/`HD`, omit `expected_xs_type`: their exclusion from ordinary XS
pair sites is a distinct derived state, not a dummy radius/type or an unresolved
heavy-atom assignment.

A partial-charge sum can be a preparation diagnostic under a declared numerical
tolerance, but must not be used to fill a missing formal charge or silently
redistribute charge. Record precision and any upstream merge policy matter.
The prepared artifact's own digest belongs in the run/fixture manifest computed
after serialization, not in a self-referential hash field inside that artifact.

## 4. Draft serialized example

The following is a **proposed v1 JSON instance**, not a schema accepted by the
current CLI. Field names and validation rules must be implemented together in
FD-001.01. The example is an authored four-heavy-atom graph resembling a neutral
chloropropane preparation. Its coordinates and zero partial charges are
synthetic test data, not a chemically validated preparation or a docked pose.

If used to create fixtures later, save the next block as `one-rotor.pdbqt` with
UTF-8, LF line endings and one final newline. Its SHA-256 is
`6cdc54d14b4aef42e7c957e91ebf6b4b7f664a91a73fc59518a07feaea10425e`.
No fixture file is added by this document.

```text
REMARK Authored synthetic graph fixture; not a docked pose
ROOT
ATOM     10  C1  LIG A   1       0.000   0.000   0.000                 0.000 C
ATOM     20  C2  LIG A   1       1.540   0.000   0.000                 0.000 C
ENDROOT
BRANCH 20 35
ATOM     35  C3  LIG A   1       2.053   1.452   0.000                 0.000 C
ATOM     90 CL1  LIG A   1       3.760   1.900   0.500                 0.000 Cl
ENDBRANCH 20 35
TORSDOF 1
```

```json
{
  "schema": "ferrumdock.prepared-molecule",
  "schema_version": 1,
  "profile": "strict-prepared-v1",
  "molecule_id": "synthetic-one-rotor",
  "role": "ligand",
  "units": {"length": "angstrom", "charge": "elementary_charge"},
  "source_artifacts": [{
    "id": "pdbqt-input",
    "format": "pdbqt",
    "path": "one-rotor.pdbqt",
    "sha256": "6cdc54d14b4aef42e7c957e91ebf6b4b7f664a91a73fc59518a07feaea10425e"
  }],
  "preparation": {
    "producer": "authored-synthetic-fixture",
    "producer_version": "1",
    "options": {"chemical_perception_performed": false},
    "charge_method": "explicit-synthetic-zero-values",
    "protonation_state": "authored-neutral",
    "stereochemistry_state": "not_applicable",
    "hydrogen_policy": "known-implicit-nonpolar-no-removed-source-atoms",
    "hydrogen_transformations": [],
    "typing_profile": "vina-bb64e5e-ordinary-v1"
  },
  "topology": {
    "authority": "authored-fixture-graph",
    "complete": true,
    "bond_orders_complete": true,
    "hydrogen_state_complete": true
  },
  "atoms": [
    {
      "atom_id": "a10",
      "source_ref": {"artifact_id": "pdbqt-input", "atom_ordinal": 0, "record_line": 3, "serial": 10},
      "element": "C", "isotope": null, "formal_charge": 0,
      "position_angstrom": [0.0, 0.0, 0.0], "partial_charge": 0.0,
      "raw_ad_type": "C", "aromatic": false,
      "hydrogens": {"implicit_nonpolar_count": 3, "explicit_neighbor_ids": []},
      "expected_xs_type": "C_H"
    },
    {
      "atom_id": "a20",
      "source_ref": {"artifact_id": "pdbqt-input", "atom_ordinal": 1, "record_line": 4, "serial": 20},
      "element": "C", "isotope": null, "formal_charge": 0,
      "position_angstrom": [1.54, 0.0, 0.0], "partial_charge": 0.0,
      "raw_ad_type": "C", "aromatic": false,
      "hydrogens": {"implicit_nonpolar_count": 2, "explicit_neighbor_ids": []},
      "expected_xs_type": "C_H"
    },
    {
      "atom_id": "a35",
      "source_ref": {"artifact_id": "pdbqt-input", "atom_ordinal": 2, "record_line": 7, "serial": 35},
      "element": "C", "isotope": null, "formal_charge": 0,
      "position_angstrom": [2.053, 1.452, 0.0], "partial_charge": 0.0,
      "raw_ad_type": "C", "aromatic": false,
      "hydrogens": {"implicit_nonpolar_count": 2, "explicit_neighbor_ids": []},
      "expected_xs_type": "C_P"
    },
    {
      "atom_id": "a90",
      "source_ref": {"artifact_id": "pdbqt-input", "atom_ordinal": 3, "record_line": 8, "serial": 90},
      "element": "Cl", "isotope": null, "formal_charge": 0,
      "position_angstrom": [3.76, 1.9, 0.5], "partial_charge": 0.0,
      "raw_ad_type": "Cl", "aromatic": false,
      "hydrogens": {"implicit_nonpolar_count": 0, "explicit_neighbor_ids": []},
      "expected_xs_type": "Cl_H"
    }
  ],
  "bonds": [
    {"bond_id": "b0", "atoms": ["a10", "a20"], "order": "single", "aromatic": false, "mobility": "rigid"},
    {"bond_id": "b1", "atoms": ["a20", "a35"], "order": "single", "aromatic": false, "mobility": "rotatable"},
    {"bond_id": "b2", "atoms": ["a35", "a90"], "order": "single", "aromatic": false, "mobility": "rigid"}
  ],
  "declared_torsion_tree": {
    "root_fragment": "f0",
    "fragments": [
      {"fragment_id": "f0", "atom_ids": ["a10", "a20"]},
      {"fragment_id": "f1", "atom_ids": ["a35", "a90"]}
    ],
    "axes": [{
      "torsion_id": "t0", "bond_id": "b1",
      "parent_fragment": "f0", "child_fragment": "f1",
      "parent_atom": "a20", "child_atom": "a35"
    }]
  },
  "reported_torsdof": 1,
  "extensions": {}
}
```

All atom, bond, fragment and source references in this example resolve within
the instance. The tree has one active axis; its moving subtree is `a35,a90`.
`a35` lies on the axis and remains fixed under its own torsion, while `a90`
moves. The `C_P` assertion for `a35` follows its bonded chlorine under the
specified reference rule. The instance intentionally does not assign a value
to effective reporting torsions.

The JSON does not prescribe public Rust types. Proposed internal boundaries are
`ParsedPdbqtDocument -> MappedPreparedGraph -> TypedPreparedMolecule`, with
construction possible only through validators. Names are draft designs, not
existing APIs. Keep raw diagnostics and preparation properties available even
if a later GPU structure omits unused fields.

## 5. Whole-file PDBQT parsing: ligand state machine

The proposed first ligand profile accepts one ligand, one `ROOT/ENDROOT` pair,
zero or more properly nested branches, and one final `TORSDOF`. Retain blank
lines and approved `REMARK` records as provenance. Other structural records must
have an explicit rule; do not silently ignore them in a full importer.

| State | Input | Action / next state |
| --- | --- | --- |
| Any state | Blank or approved `REMARK` | Preserve location/text; remain |
| Before root | `ROOT` | Open unique root; enter root atoms |
| Root atoms | `ATOM` / `HETATM` | Parse record; add to root fragment and global identity table |
| Root atoms | `ENDROOT` | Require nonempty root; enter root children |
| Root children or branch children | `BRANCH p c` | Validate known parent, new child declaration; push frame and enter branch atoms |
| Branch atoms | `ATOM` / `HETATM` | Add atom to this frame's direct rigid fragment |
| Branch atoms | Nested `BRANCH p c` | Finish direct atom section; push child frame |
| Branch atoms/children | `ENDBRANCH p c` | Require exact top-frame endpoints and complete child fragment; pop |
| Root children, empty stack | `TORSDOF n` | Parse nonnegative integer; enter finished state |
| Finished | Blank or `REMARK` | Preserve; no further molecular records allowed |
| Any state | Unexpected/unmatched structural record | Location-bearing parse error |

This is a pushdown parser, not a finite list of flat branches. Each frame stores
its opening line, ordered endpoint serials, direct atoms, child frames, and
whether its direct atom section has closed. In this initial canonical profile,
new parent-fragment atoms cannot appear after a nested branch begins. Sibling
branches are allowed after closing a child. EOF requires a closed root, empty
stack, one `TORSDOF`, and at least one scored heavy atom.

### Required structural and graph invariants

- Atom serials are unique within this ligand; arbitrary gaps are valid. Resolve
  endpoints through the serial map and retain encounter order separately.
- A branch parent already exists in the immediate parent rigid fragment. Its
  child endpoint occurs exactly once in that branch's direct fragment, not only
  in a descendant. Forward reference to the branch child is permitted until the
  branch closes; unresolved references then fail.
- `ENDBRANCH p c` matches both ordered endpoint serials on the top stack frame.
  No extra `ROOT`, unmatched `ENDROOT`, orphan `ENDBRANCH`, or duplicate axis is
  accepted. Root and branch syntax do not supply missing covalent bonds.
- The authoritative graph contains the branch-axis bond. An initial active
  axis is a nondegenerate heavy-heavy, permitted single bond with declared
  rotatable mobility. Neither endpoint may be a pseudoatom or missing atom.
  Require a one-to-one match between `mobility: "rotatable"` bonds and validated
  branch axes in this initial profile; unused rotatable bonds or axes declared
  on rigid bonds are inconsistent input, not silently inactive degrees of freedom.
- Remove declared active-axis bonds from the molecular graph. The remaining
  connected components must match the declared rigid fragments; their quotient
  graph must be a rooted tree. Its root reaches every ligand atom exactly once.
  A ligand must be one connected covalent component in this initial profile.
- **Chemical graph cycles are allowed inside rigid fragments**, including
  ordinary rigid rings. The fragment/axis tree is acyclic. An axis that breaks
  a chemical ring but leaves a second cross-fragment path requires an unsupported
  closure constraint and must fail explicitly.
- Derive a torsion's moving set from its child subtree; do not accept unchecked
  user-supplied moving indices. The axis child is included in that set, although
  rotation leaves points on the axis stationary. No graph edge may bypass the
  declared fragment tree.
- If the only potentially moving atoms beyond an axis child are hydrogens,
  report `UnsupportedHydrogenOnlyTorsion` under the proposed initial profile.
  Do not silently delete that branch or decrement the input's `TORSDOF`. A later
  profile can preserve or explicitly normalize such axes with its own mapping
  and energy/geometry tests. A leaf branch containing an off-axis heavy atom is
  valid. Coincidence on the axis in one starting geometry alone does not prove
  that a covalent torsion is absent.
  If there are no atoms beyond the axis child at all, report `InactiveTorsion`
  instead; it is a structurally empty variable, not a hydrogen-state assumption.
- `TORSDOF`, active axis count, and effective Vina reporting torsions are
  distinct. Parse the input integer and record all three fields separately;
  `TORSDOF != number_of_BRANCH_records` is not automatically a parse error.

Reject pathological sizes/depth before recursive allocation. Recommended first
limits are explicit configurable counts for atoms, bonds, branch depth and file
bytes, chosen during FD-001.02 and tested at their boundaries. Do not invent a
scientific chemistry limit from the current numerical BFGS dimension cap.

## 6. Rigid receptor mode and support matrix

A receptor reader is a separate parser mode, not a ligand whose branches were
ignored. The initial mode accepts prepared atom records with provenance remarks
and requires the sidecar's selected components and complete typing context.
Reject ligand `ROOT/BRANCH/TORSDOF` and flexible-residue `BEGIN_RES/END_RES`
records. A receptor can have multiple explicitly selected rigid components;
do not require all protein chains to be one covalently connected graph.

| Feature | Current inspection/registry | Recommended initial full importer | Later requirement |
| --- | --- | --- | --- |
| Ordinary prepared AD labels / explicit XS registry | Implemented subset | Validate contextual assignment | Additional profiles require fixtures |
| Single ligand root with nested acyclic fragment tree | Not validated | Support with authoritative graph | More global search is separate |
| Ordinary rigid rings | Atom records only | Support inside rigid fragments | No ring-opening or closure constraints implied |
| Macrocycle glue labels / covalent docking | Rejected label or not interpreted | Explicitly unsupported | Constraint/model-specific design |
| Several ligand components / salts | No complete molecule semantics | Reject; preparation must select a component explicitly | Multi-component pose semantics |
| Multiple `MODEL` / `ENDMDL` blocks | Inspection rejects | Reject; model must be selected externally | Model-selection manifest and atom maps |
| Alternate locations | Not resolved by atom inspection | Require externally selected conformer; reject unresolved alternates | Explicit selection policy and occupancy provenance |
| Flexible receptor residues | Not validated | Reject | Separate coupled geometry/objective |
| Water | Ordinary atom label alone may parse; pseudoatom `W` does not | Excluded by default only by external preparation, never silently dropped by importer; reject undeclared retained water | Named retained rigid-water profile and fixtures |
| `Mg/Mn/Zn/Ca/Fe` | Raw labels and generic `Met_D` parameters exist | Disabled in initial ordinary-organic molecular profile unless a separately declared generic-metal fixture profile is selected | Coordination-specific scientific validation |
| Additional metals, `Se` alias, special pseudoatoms | Rejected | Reject | Explicit registry, chemistry and scoring changes |
| `Si/At` | Registered explicit parameters | Require declared prepared context and profile fixtures; registry recognition alone is insufficient | Benchmark coverage before broad support claims |
| SDF/PDB/mmCIF direct import | Not implemented | External preparation/sidecar adapter only | Format-specific parser and preparation policies |

PDBQT is not a reliable container for every original altloc/model/occupancy or
residue-selection decision. The authoritative preparation manifest must retain
those selections even if the output records no longer contain them. An importer
must distinguish “known selected upstream” from “information not available.”

## 7. Typing, validation phases and diagnostic contract

Use the contextual assignment table in
[chemistry-and-scoring.md, section 4](chemistry-and-scoring.md#4-atom-type-is-not-element-identity).
The existing AD22/XS19 registries supply labels and parameters; a future resolver
must require complete adjacency and hydrogen state. An `expected_xs_type` field
in a fixture is checked against the computed assignment. It must not bypass
`NeedsConnectivity` or permit `SA` to become an XS sulfur acceptor.

Recommended validation phases, each with a typed failure boundary:

1. Envelope/version/role/units and input content identity.
2. Record syntax, numbers, raw labels, line/column positions.
3. Atom correspondence and preparation-property completeness.
4. Graph integrity, chemistry-state consistency and supported profile.
5. Torsion structure, mobility and derived fragment ownership.
6. Contextual scorer typing and expected-value assertions.
7. Dense storage maps and downstream-ready invariants.

Validate explicit input facts and known profile rules; do not build a new
general chemistry toolkit. A valence or preparation disagreement should identify
the property/source needing correction, not trigger an undocumented repair.

Every proposed diagnostic carries `code`, `phase`, `artifact_id`, and a source
location where applicable, plus related atom/serial IDs and a concise remedy.
For text use 1-based line/column spans; for sidecars use JSON Pointer. Cross-source
conflicts include both locations. A bounded diagnostic list may collect several
independent errors, but a molecule with any fatal error must not enter scoring.

| Proposed code family | Example | Location / useful explanation |
| --- | --- | --- |
| `SchemaVersion`, `UnknownField`, `UnitsMismatch` | Unsupported schema or unit | JSON Pointer; supported version/profile |
| `SourceDigestMismatch`, `AtomMapMismatch` | Sidecar points to different preparation | Artifact and both mapped atom references |
| `DuplicateSerial`, `DuplicateAtomId`, `UnmappedAtom` | Identity ambiguous or incomplete | First and duplicate record locations |
| `MissingCharge`, `NonFiniteNumber`, `UnsupportedAdType` | Blank charge or raw `CG0` | Exact record field and full token |
| `NeedsAuthoritativeTopology`, `NeedsHydrogenState` | Incomplete graph or unknown donor H | Molecule/property source; no default substituted |
| `InvalidBond`, `ConflictingBondOrder` | Self/duplicate/missing-endpoint bond | Bond ID and referenced atom IDs |
| `UnmatchedBranch`, `UnresolvedAxis`, `UnexpectedRecord` | Broken nested grammar | Opening and closing lines or bad record |
| `FragmentMismatch`, `ClosureConstraintRequired` | Declared fragments disagree with graph | Relevant bond/axis IDs |
| `UnsupportedHydrogenOnlyTorsion`, `InactiveTorsion`, `DegenerateAxis` | Unsupported, empty, or zero-length axis | Axis endpoints and branch location |
| `TypingMismatch`, `UnsupportedChemistryProfile` | Expected XS type contradicts context | Atom ID, raw label, expected and computed type |
| `ResourceLimit` | File or branch nesting exceeds configured limit | Actual limit and offending location |

These are proposed molecule-level diagnostics. Existing `fd_chem::ParseError`
is a narrower atom-record API and must not be advertised as already providing
this complete taxonomy.

## 8. Golden fixture manifest and FD-001 completion

Author small fixtures with expected **intermediate** representations. Do not
download copyrighted structural datasets just to populate examples. A fixture
manifest should name its schema/profile, source digests, input artifact IDs,
preparation provenance, expected atom maps/types/fragments, and either a precise
success result or a diagnostic code/location.

Recommended fixture IDs for the first authored suite:

| Fixture ID | Purpose | Expected evidence |
| --- | --- | --- |
| `rigid-organic-001` | One root, no active axes | Stable atom map; active count zero; nonzero raw TORSDOF allowed if explicitly authored |
| `one-rotor-001` | The coherent example above | Four atom records; one axis; moving set and contextual carbon types |
| `nested-rotors-001` | Two nested branches plus a sibling | Stack/parent ownership; disjoint direct fragments; correct overlapping descendant moving sets |
| `rigid-ring-001` | Aromatic ring within one fragment | Chemical cycle accepted; no invented independent ring torsion |
| `hydrogen-policy-001` | Explicit `HD`, retained `H`, and separately authored merged-H provenance | Donor typing before XS hydrogen exclusion; preserved maps/charges |
| `nitrogen-oxygen-context-001` | N/NA/O/OA with and without bonded HD | All expected polar/donor/acceptor combinations |
| `sulfur-halogen-001` | S/SA and ordinary halogens | `S_P` nonacceptor; correct registry families |
| `bad-map-001` | Noncontiguous serials followed by a deliberate duplicate | Gaps accepted; duplicate reports both locations |
| `bad-branch-001` | Wrong closing endpoint or unresolved child | Exact structural diagnostic, no partial molecule |
| `bad-closure-001` | Active axis inside a chemical cycle | Closure constraint rejection, not rejection of every ring |
| `unknown-state-001` | Unknown hydrogen state/blank partial charge | Property-specific failure; no carbon/zero-charge repair |
| `unsupported-profile-001` | Macrocycle token, multi-model, or flex-receptor record | Explicit feature/profile rejection |

Example of a **proposed** small manifest entry, to be implemented with actual
fixture artifacts and their computed hashes later:

```json
{
  "fixture_id": "one-rotor-001",
  "profile": "strict-prepared-v1",
  "prepared_molecule_path": "one-rotor.prepared.json",
  "input_artifact_ids": ["pdbqt-input"],
  "expected": {
    "result": "prepared",
    "serials_in_source_order": [10, 20, 35, 90],
    "xs_by_atom_id": {"a10": "C_H", "a20": "C_H", "a35": "C_P", "a90": "Cl_H"},
    "active_torsion_count": 1,
    "reported_torsdof": 1,
    "moving_atom_ids_by_torsion": {"t0": ["a35", "a90"]}
  }
}
```

Completion evidence must cover schema/map validation (FD-001.01), separate
ligand/receptor file parsing (.02), graph/hydrogen-state checks (.03), contextual
typing (.04), torsion/mobility contracts (.05), and provenance/fixtures (.06).
The authoritative milestone IDs and current status are in the
[implementation backlog](implementation-backlog.md). A JSON example parsing
successfully as JSON is only documentation verification; it is not an importer,
chemical-preparation validation, or evidence of docking capability.
