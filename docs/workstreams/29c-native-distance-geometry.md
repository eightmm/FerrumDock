# WS29-C [P1] — Native SMILES/2D graph embedding

Parent [#60](https://github.com/eightmm/FerrumDock/pull/60); design-only.
Baseline 1b5f07a9. A owns graph/state/typing; B owns isolated geometry
FF/optimization and diversity. Existing tools/prepare_input.py and
tools/generate_ensemble.py pinned RDKit ETKDGv3/MMFF94 are references.
Do not create a second graph or broad cheminformatics suite.

## C01: Evaluate Rust dependency before adoption
sci-form (https://github.com/jigonzalez930209/sci-form) advertises pure
Rust ETKDG-inspired embedding, SMILES, UFF/MMFF and charges. Treat these
as upstream claims, not FerrumDock validation or ETKDGv3 equivalence.
Pin actual source/crate revision and inspect API, Rust 1.85.1 MSRV,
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
