# WS29-B [P0/P1] — 3D conformer sampling and molecular geometry force field

Parent [#60](https://github.com/eightmm/FerrumDock/pull/60). Design-only.
Baseline 1b5f07a9. Depends on A where native raw graph needed; first accept
existing validated prepared ligand plus authoritative all-atom data for
models requiring it. Reuse fd-core pose/kinematics, fd-optim sampling,
local solvers, RMSD and stereo/roundtrip. #38 owns docking initialization
policy; #44 owns ensemble pairing; #28/#48 own FerrumScore semantics.

## B01: Torsion-space baseline (P0)
Generate deterministic bounded candidates from valid supplied 3D reference.
Use existing independent acyclic torsion chart, no translation/orientation
search for isolated conformer; random or scrambled low-discrepancy angles
and validated torsion priors. Include original reference if valid, track
candidate seed/index independent of worker order; preserve actual graph,
charge, H, stereo, ring geometry, atom order. Reuse existing local optimization
where objective/chart matches; reject unsupported chemistry. Do not claim
torsion sampling explores puckering/rigid fragments. Torsion candidates
provide start coverage; compare against existing docking torsion exploration
at equal total budget, avoid redundant conformers. Use symmetry-aware
aligned RMSD for isolated conformers (proper rotations only, no reflection);
receptor-frame docking RMSD remains unchanged. Cluster after validity,
filter by same-state energy when comparable; stable tie, no duplicate
filling. Prioritize diverse high-barrier/ring geometries when available.

## B02: Force-field boundary
Add one validated isolated geometry objective returning term energies
and Cartesian gradient, units kcal/mol and angstrom, with explicit
atom type/parameter/charge/exclusion/1–4 scaling model and unsupported
errors. Existing docking SE(3)+torsion gradients are not Cartesian.
Reuse fd-optim generic numerical solvers only after defining 3*N chart,
translation/rotation null modes or gauge, constraints, finite checks,
stereo and geometry validation. Establish independent CPU FP64 oracle.
Model must include compatible bonded stretch, angle, torsion, improper/
out-of-plane/planarity, vdW, electrostatic terms as required; MMFF also
stretch-bend and its specific functional forms. Existing FerrumScore S0/S1
soft-core nonbonded terms do not supply a complete FF. Share mathematical
primitives only when parameters/functional form/exclusions match; separate
docking energy from conformer strain. No universal UFF/MMFF fallback or
invented charges. Explicit all-atom requirement; united-atom prepared
graph alone insufficient for all-atom FF, require authoritative H mapping.

## B03: Reuse vs implement
Evaluate narrowly scoped pure Rust implementation (including sci-form
candidate in C) or verified parameter tables. Pin code/data versions and
audit redistribution rights for torsion/FF tables independently of code
license. Compare energies and gradients term by term against independently
pinned UFF/MMFF implementation, not self-consistency alone. Use actual
parameterized FF names only when validated. If incomplete, label limited
geometry restraint objective and do not claim MMFF/UFF parity. No fitted
FerrumScore calibration (#40 deferred). Native FF terms may support future
receptor relaxation only if protein-specific parameters separately validated;
small-molecule MMFF is not a protein FF.

## B04: Cartesian sampling and retention (P1)
Allow constrained Cartesian refinement and ring/rigid-fragment perturbation
only when complete applicable objective and geometric checks pass. Maintain
chirality, E-Z, ring closure, bond/angle bounds and sterics; reject invalid
minima, record convergence vs budget truncation. Do not silently repair
source state or optimize away fixed atoms. For comparable same-state
conformers, report absolute isolated model energy and relative reference
separately from docking score; store seed/model/params/termination and
coordinate association in #55. Budget max attempts/evals/retained/memory
separate from hardware; preserve deterministic result independent of
arrival, explicit shortfall/failure. Optimize counts internally via G,
not user performance flags. Input conformer valid member retained.

## B05: Tests
Torsion kinematics/preserved ring and stereo/atom mapping, symmetries
and proper aligned RMSD, same-seed/changed arrival, rigid/flexible/
high-barrier cases and bounded retention. Finite-difference every FF
term and aggregate (including exclusions, charge model, 1–4 and near
singular geometries); independent reference values/minima, nonfinite,
unsupported elements/parameter missing, Cartesian gradient shape and
constraints. Test ring-rich conformer diversity, no native-label leakage,
valid geometry yield, aligned RMSD and downstream pose recovery at matched
total work vs random starts and pinned ETKDG/MMFF. No CUDA port until G
measures actual bottleneck and reference passes. No default promotion here.
