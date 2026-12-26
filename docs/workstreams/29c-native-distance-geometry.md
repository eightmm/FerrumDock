# WS29-C [P1] — Native SMILES/2D graph embedding

> Historical only (2026-12-18): raw preparation has moved outside FerrumDock. The current CLI consumes `fdmol-v1` and PDBQT pairs.

Parent design [#60](https://github.com/eightmm/FerrumDock/pull/60), baseline `1b5f07a9`. A owns graph/state/typing; B owns isolated geometry
FF/optimization and diversity. Existing tools/prepare_input.py and
tools/generate_ensemble.py pinned RDKit ETKDGv3/MMFF94 are references.
Do not create a second graph or broad cheminformatics suite.

## Native library implementation

`fd_chem::native_embedding::parse_smiles` and `parse_sdf_2d` admit one
connected, carbon-containing ligand using WS29-A's native topology. The
supported closed-shell elements are H, C, N, O, F, S, Cl, Br and I. Supported
formal charges are neutral atoms, N(+1) and O(−1). SMILES bracket H counts
must agree with the shared valence calculation. Supported aromatic circuits
use the same normalized order for Kekulé and aromatic encodings. Ligands
requiring unsupported valence, radical, axial, relative or unresolved stereo
return errors before coordinate generation.

`Graph::source()` exposes the ordered declarations and input digest. SMILES
retains the original text and a coordinate-free `ChemicalState<()>`. The
SDF state retains the declared 2D positions and original CTfile bond orders.
`Graph::perception()` gives the shared native bond annotations in source
order. The geometry view appends generated H atoms in parent order. For a 2D
wedge, an explicit H keeps its source index in the parity frame.

`Graph::chemical_graph_id()` is a coordinate-free `sha256:` identity of the
finalized explicit-H graph, encoded with `fd_core::result_schema::CanonicalEncoder`
under `fd-native-chemical-graph-v1`. It covers ordered atoms (element, isotope,
formal charge, aromaticity), undirected bond orders, tetrahedral centers and
keyed double-bond references. Tetrahedral neighbors are sorted with parity
flipped for an odd permutation; double bonds use sorted endpoints. Source
bytes, paths, `Origin`, the SDF/SMILES declaration, member IDs and coordinates
are excluded, so two geometries of one ordered chemistry share it while
`state_id` and conformer identities are unchanged. Atom order is significant;
there is no isomorphism, tautomer/protomer equivalence or pH policy, and
E/Z, cis/trans and reference choices are never converted into one another.

`embed` uses the bounded `fd-dg-v1` host geometry profile with at most 256
explicit atoms (`MAX_DG_ATOMS`) and 64 candidate attempts (`MAX_DG_CANDIDATES`).
Each retained member carries its source state ID. `Conformer::prepare(&graph, profile)`
verifies this identity, atom count, distances, planarity and specified stereo
against the current coordinates. It preserves the supplied rows for generated H
and applies WS29-A's charges, profile-specific H retention and typing,
exclusions and native rotor selection. AD4 scoring sites require the supported
Gasteiger charge model.

`Ensemble::prepare(&graph, profile)` and `embed_and_prepare(&graph, options, profile)`
extend this in-memory preparation across a bounded embedded ensemble by reusing
`embed` and `Conformer::prepare` without PDBQT serialization or fixed-column
coordinate quantization. Each retained `PreparedMember` preserves the exact
`source_state_id()`, coordinate-free `chemical_graph_id()`, ascending logical
`member_id`, `member_seed`, full explicit-H coordinates, refinement step count
and typed `NativeConformerPreparation` receipt without renumbering surviving
members. For SMILES-sourced `NativeProfile::Vina` conformers,
`Conformer::prepared_molecule` and `PreparedMember::prepared_molecule` adapt
single and non-first retained members directly into `EmbeddedPreparedMember`
(`PreparedMolecule<NativeAtom>`, `EMBEDDED_SMILES_SCHEMA`) carrying
`chemical_graph_id()`, `source_state_id()`, full H/charge/stereo ledgers,
unrounded FP64 coordinates and ordered `member_id` / `member_seed` lineage.
`rederive_member` reconstructs an authoritative `EmbeddedPreparedMember` from an
admitted SMILES `Graph` and persisted explicit-atom coordinates through
`Conformer::prepared_molecule` without re-embedding; `derive_member_seed(seed, member_id)`
checks the deterministic `(seed, member_id)` seed relation, whereas copied
`(member_id, member_seed)` labels do not prove that a historical `embed` attempt
was rerun.
Per-member preparation failures are recorded separately in
`PreparedEnsemble::preparation_failures` (`MemberPreparationFailure`) alongside
unchanged distance-geometry `Rejections` (`metric`, `geometry`, `duplicate`) and
explicit `shortfall` accounting (`accounted_attempts() == attempted`). Zero
surviving prepared members fails closed with `Error::NoPreparedConformers`, and
cross-state, empty, over-budget or non-ascending `Ensemble` inputs fail closed
with `Error::Input`. The single-conformer `prepare-ligand-native` CLI default is
unchanged.

The integration tests exercise nitrile and alkyne rotors and AD4 sites,
benzene encodings, source identity, isotope parity, rejection of unresolved
stereo-dependent centers, deterministic multi-member `PreparedEnsemble`
retention across profiles (`Vina`, `Vinardo`, `Ad4`, `FerrumS0`), separate
per-member preparation failure accounting without renumbering, shortfall and
boundary invariants, and typed SMILES Vina adaptation and coordinate-based
re-derivation across single and non-first conformers. Physical force-field relaxation, energy windows, strain,
independent conformer-quality comparison and symmetry-aware ensemble retention
remain separate WS29-B and C03/C04 gates.
[Native ligand policies](29a-native-ligand-preparation.md) ·
[WS29-F I2b adapter](29f-native-preparation-pipeline.md#i2b-embedded-smiles-conformer-adapter) ·
Distance-geometry integration tests (historical `crates/fd-chem/tests/ws29c_distance_geometry.rs`)

## C01: Evaluate Rust dependency before adoption
sci-form (https://github.com/jigonzalez930209/sci-form) advertises pure
Rust ETKDG-inspired embedding, SMILES, UFF/MMFF and charges. Treat these
as upstream claims, not FerrumDock validation or ETKDGv3 equivalence.
Pin actual source/crate revision and inspect API, root Rust 1.100.1 MSRV,
dependency size/features, code/parameter/data licenses, no hidden C++/
Python/GPU/download dependency, deterministic seed behavior and bounded
error handling. Isolate trial in host-only adapter, compare small
self-contained implementation vs vetted reuse; do not vendor arbitrary
code or adopt unrelated quantum/materials/ML functionality. Provision
locked offline CI consistent with #56. Reject if incompatible unless
reviewed alternate; no silent toolchain upgrade. RDKit binding is a
reference comparison option, not final pure Rust production dependency.

## C02: Source graph and embedding
Support restricted, documented standard SMILES and 2D SDF using A's
authoritative ordered graph, valence/aromaticity/stereo/state policy.
SMILES branch/ring closures, bracket charge/isotope/H/stereo, E/Z and
aromatic bonds tested; reject unsupported grammar (query/reaction,
mixtures, enhanced/axial/ambiguous stereo, unusual valence/metals)
rather than partial parsing. Stable atom identity through parser,
H addition and conformer return; validate external crate graph vs
FerrumDock state, never accept coordinates by element sequence alone.
No protonation/tautomer enumeration or pH assumption. Generated H state
and graph retained with explicit mapping.

Distance geometry design: construct graph/parameter-based pair lower/
upper bounds for bonds, angles, ring and nonbonded constraints; checked
triangle smoothing and inconsistent bound detection; seeded metric
embedding (eigendecomposition or justified alternative) with positive
dimension handling; optimize bound violations, chirality, planarity,
torsion preferences, ring closure and clashes using B objective where
applicable. Distinguish ETKDG-like vs exact ETKDG variant/version; no
parity assertion based on naming. Sample ring puckers and rigid-fragment
geometry that docking torsion chart cannot reach. Explicit unsupported
macrocycle docking even if embedding succeeds. Bounded matrix size and
checked O(N²) memory / embedding time; no unbounded attempts, no
automatic fallback. Record candidate failures, generator/params/seed
and actual effort. Independent seed streams based on logical member ID.

## C03: Selection and policy
Retain diverse validated conformers by symmetry-aware aligned RMSD
and comparable isolated energy, stable ties and explicit shortfall.
Multiple geometries share state/topology, not different protonation.
Version internal candidate/retention budgets by molecular shape and
flexibility, compare to existing 3D input baseline; do not count
rotatable-bond duplication as ring coverage. Single generated valid
conformer for ordinary 2D input is acceptable initial path, optional
ensemble intent with bounded automatic counts. Persist actual generated
geometry and provenance (#55). No hard-coded target reference
coordinates or docking outcome used in generation.

## C04: Acceptance
Parsing graph/stereo mapping oracle with pinned RDKit, malformed and
unsupported strings/2D SDF, charged aromatic/stereo/ring and H cases.
Distance bound consistency, deterministic seed, valid chirality/E-Z,
ring closure, finite coords, FF validity and parameter coverage;
bounded matrix/attempt/timeout/cancel behavior, no fake success on
zero conformers. Compare RDKit ETKDGv3 at matched CPU count and
attempts/time: accepted yield/coverage, best aligned symmetry-aware
RMSD to independently held reference, diversity, strain and downstream
top-k dock recovery. Separate exact graph equality from generator
quality; no exact-coordinate equivalence required across stochastic
algorithms. Report failures and denominators, independent reference
and fixed budget, no training or fitting. G owns cutover.
