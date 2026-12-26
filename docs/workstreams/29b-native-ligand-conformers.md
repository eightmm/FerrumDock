# WS29-B [P0/P1] — 3D conformer sampling and molecular geometry force field

> Historical only (2026-12-18): raw preparation has moved outside FerrumDock. The current CLI consumes `fdmol-v1` and PDBQT pairs.

Parent [#60](https://github.com/eightmm/FerrumDock/pull/60). Status: the B01
torsion-sampling foundation, the B02/B03 isolated geometry-restraint objective
and the B05 tests are implemented in `crates/fd-optim/src/conformer.rs` (Wave
O29, see [implementation status](#implementation-status)); embedding from a
raw graph, Cartesian ring/fragment sampling (B04), a named force field and any
CUDA port are not. Baseline 1b5f07a9. Depends on A where native raw graph needed; first accept
existing validated prepared ligand plus authoritative all-atom data for
models requiring it. Reuse fd-core pose/kinematics, fd-optim sampling,
local solvers, RMSD and stereo/roundtrip. #38 owns docking initialization
policy; #44 owns ensemble pairing; #28/#48 owned the retired FerrumScore semantics.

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
stretch-bend and its specific functional forms. Existing docking
nonbonded terms do not supply a complete FF. Share mathematical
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
calibration (#40 deferred). Native FF terms may support future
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
## Implementation status

Library only, CPU FP64, zero new dependencies, `#![forbid(unsafe_code)]`;
`crates/fd-optim/src/conformer.rs` and `crates/fd-optim/tests/ws29b_conformers.rs`.
No CLI, docking or default behavior changed.

| Item | State |
| --- | --- |
| B01 deterministic torsion sampler | Candidate `k` is a pure function of `(seed, k)` (scrambled Halton angle per torsion over `fd_core::MolecularKinematics`); candidate 0 is the unchanged input conformer; no translation or orientation search. Torsion rotation preserves bond lengths, angles, ring geometry, stereocenters and atom order (tested on a fixture with a stereocenter, a five-membered ring and three nested torsions). It does not sample puckering or rigid-fragment motion, and torsion priors are not implemented (uniform scrambled coverage only). |
| B01 retention | `retain_diverse` processes candidates by ascending index, so the retained set is identical for any arrival order (tested with reversed and shuffled input and a duplicate-index error). Validity (finite, no clash between atoms three or more bonds apart), an optional same-model energy window and greedy diversity by symmetry-aware aligned RMSD; every candidate has exactly one recorded fate (including `skipped_after_target` for valid candidates left unprocessed once the target is reached; `ConformerReport::accounted() == attempted`) and a shortfall is reported, never filled. Incoming candidate energies are never trusted: they are recomputed by the model or discarded, and an energy window needs a model. Inputs are validated before any early exit: symmetry permutations (bijections of the right length), unique in-range `rmsd_atoms`, the model's bond graph equal to the sampling topology, and `validate_joints` (each torsion joint is an existing acyclic bridge whose moving set is exactly one side of the graph, so ring bonds and incomplete moving sets are rejected). If the input conformer is invalid it is not kept. |
| Isolated same-model reference (B01) | `ConformerSet::reference` retains the stable candidate `index` and absolute kcal/mol energy of the lowest `GeometryModel::evaluate_terms` total among valid, successfully evaluated candidates of one `retain_diverse`/`sample_conformers` call; an exact tie goes to the lowest index. It is the same minimum that already sets the optional energy window, may name a candidate that was not retained, and is `None` without a model or when no candidate evaluation succeeded (caller-stamped energies are ignored). `ConformerSet::relative_energy(index)` returns the retained candidate's energy minus the reference, `None` for a non-retained index, no reference or a non-finite difference. It is a sample-relative value under the caller-parameterized geometry-restraint model (`MODEL_ID`): distinct from Vina intra and the final score, no physical force-field parity, and not a global optimum. Sampling, ordering, window, per-fate counters and defaults are unchanged. Tests: minimum/tie/arrival-order and forged energies, reference outside the retained set with positive distortion, no model, all invalid and a singular model failure. |
| B01 RMSD | `kabsch_align`, `aligned_rmsd`, `symmetry_aligned_rmsd`: Horn quaternion superposition, so the rotation is always proper (`det = +1`). A mirror image of a chiral set is not superposed onto it; a planar set is, because its mirror image is a rotation. Isolated-conformer RMSD only; the receptor-frame docking RMSD is unchanged. Automorphisms are supplied by the caller (for example from `rmsd::AutomorphismGroup`). |
| B02/B03 geometry objective | `GeometryModel` (`fd-internal-geometry-restraint-v1`): harmonic bond and angle, periodic torsion, out-of-plane planarity, 12-6 Lennard-Jones and Coulomb with 1-2/1-3 excluded, 1-4 scaled and a constant dielectric. Every parameter is the caller's; every bond and angle of the graph must have a term (`MissingParameter` otherwise); torsions and planarity are an explicit list and are never inferred. `restraints_from_reference` derives bonded minima from a reference geometry. It is **not** UFF or MMFF and makes no parity claim: there is no pinned external oracle, no parameter table and no atom typing. |
| Cartesian gradient and gauge | Exact analytic `dE/dx` per term over `3 * N` coordinates, checked against central finite differences for every term separately and the aggregate (worst error 3.8e-8 over four displaced geometries, bound 1e-6), plus closed-form checks of the non-bonded forms and a dihedral sign convention. Net force and torque vanish (`gauge_residual`); the existing L-BFGS reference stays in the internal-coordinate subspace (`minimize_geometry` reports centroid drift). Coincident atoms, a linear angle, a collinear dihedral axis, a degenerate plane and non-finite input are `EvalError`s, not clamps. |
| Shared bonded analytics (I4a) | `fd_scoring::bonded::{bond_stretch, angle_bend, dihedral, dihedral_with_gradient, periodic_torsion, plane_height}` hold the FP64 harmonic bond-stretch, harmonic angle-bend, checked IUPAC dihedral, periodic proper torsion and harmonic out-of-plane height energy and Cartesian `dE/dx`, factored out of `GeometryModel` and `conformer::dihedral`, which now call them with unchanged term accumulation (`periodic_torsion` combines `n * phi` and `phase` via trigonometric subtraction identities so large finite phases preserve angular sensitivity and `+-pi` seam continuity). These are generic, caller-parameter-supplied analytics: `r0`, `theta0`, `periodicity` (`1..=12`), `phase`, `v`, `k` and units are explicit and validated (`r0 > 0`, `theta0` in `(0, pi)`, `k > 0`, finite `phase` and `v`); coincident atoms, linear angles, collinear dihedral atoms, degenerate planes and overflowed arithmetic return `EvalError` (`SingularGeometry` or `NonFinite`). They are **not** UFF or MMFF, carry no typing or parameter table and make no parity claim. Non-bonded terms stay in `fd-optim`. Tests: analytic values, central finite differences, `+-pi` periodic seam continuity (including large finite phases), rigid-motion invariance, zero net force and torque, and singular/overflow/malformed rejection cases. |
| Fixed-atom Cartesian BFGS (I4a) | `minimize_geometry_fixed` runs the existing `opt00` BFGS+Armijo over the free atoms' xyz of the full `GeometryModel`: fixed atoms keep every coupling term but only their gradient components are dropped, and their coordinates are returned bit-identical. `fixed` must be unique, in range and leave 1..=85 free atoms (`MAX_BFGS_DIMENSION` 256); violations are `Invalid` with zero work. Reports solver `objective_calls` (including rejected trials and failed callbacks), `failed_calls`, a separately counted final term replay, the projected gradient norm and the real `Termination`; a failure returns `FixedMinimizeFailure` with the work done, including any attempted replay. A `SingularGeometry` error on a trial (not the initial point) is mapped to the recoverable `OutOfDomain` at the projection boundary so the shared Armijo backtracking can reject the step; the initial singular error stays explicit. Tests: bit-exact fixed atoms, free-gradient convergence with nonzero fixed-atom force, central finite differences of the full energy, non-increasing accepted energy over iteration budgets, evaluation/iteration exhaustion, invalid input, a singular start and the dimension limit. No new term or solver; the default `minimize_geometry` L-BFGS path is unchanged. CLI integration and strain qualification are not part of this step. |
| Reference oracle, UFF/MMFF, stretch-bend | open |
| B02 atom typing, charges, all-atom H authority from prepared chemistry | open: the objective takes caller-supplied parameters and has no `fd-chem` coupling |
| B04 Cartesian refinement, ring/fragment perturbation, convergence-vs-truncation retention policy | open |
| Embedding from a raw graph (distance geometry), ETKDG/MMFF comparison, docking-recovery benchmark | open |
| CUDA port | not started; gated on measuring a bottleneck and passing the reference |
| #55 persistence of seed, model, parameters and termination | open |
