# WS29-F [P1] — Integrated native preparation and conformer cache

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
or AutoDock labels. The CLI rejects AD4, FerrumScore, grid and CUDA requests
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
  states; `Vinardo`, `Ad4` and `FerrumS0` requests, non-3D or non-SDF states,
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
`ChargeProvenance`, `stereo_atom_ids`, coordinate-free `chemical_graph_id()`
and `source_state_id()`, so a store need not re-prepare or lose those histories.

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
  source-row digest), `molecule_id` (`source_state_id()`) the source state ID,
  `chemical_graph_id()` the coordinate-independent `fd-native-chemical-graph-v1`
  explicit-H graph digest, and `schema_version` is `native-smiles-graph-v1`
  (`EMBEDDED_SMILES_SCHEMA`), distinct from the SDF `native-sdf-graph-v1`;
  `preparation_options` records
  `reader=smiles-dg profile=fd-dg-v1 member_id=… member_seed=… graph=native-smiles-graph-v1 … hydrogen_geometry=fd-dg-v1 …`
  (generated H reuse the distance-geometry embedding; `native-local-h-v1` stays the 3D SDF policy).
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
  without renumbering. Any CLI/library conformer store and persistent cache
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
AD4/FerrumScore refuse its artifacts.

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
