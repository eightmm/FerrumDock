# FerrumScore — first EFF-Dock-derived physical reference

This implementation increment follows [WS09 #28](https://github.com/eightmm/FerrumDock/pull/28).
The default Vina/Vinardo and AD4 paths are unchanged. FerrumScore is an
experimental pose objective, not a calibrated binding-affinity predictor.

## Pinned source

Independently implement formulas and scientific constants from EFF-Dock
[bc77b3c1](https://github.com/eightmm/EFF-Dock/tree/bc77b3c126b1d383263bf5e5037ab99e0a3dbf87):
[EFF-FF 2.2.0 parameter data](https://github.com/eightmm/EFF-Dock/blob/bc77b3c126b1d383263bf5e5037ab99e0a3dbf87/src/effdock/guidance/parameters/effff_v2.json),
[physical formulas](https://github.com/eightmm/EFF-Dock/blob/bc77b3c126b1d383263bf5e5037ab99e0a3dbf87/src/effdock/guidance/physical.py),
[interaction 1.6.0 parameter data](https://github.com/eightmm/EFF-Dock/blob/bc77b3c126b1d383263bf5e5037ab99e0a3dbf87/src/effdock/guidance/parameters/interaction_v1.json).
EFF-Dock is Apache-2.0; this is an independent Rust implementation of the
published formulas/constants, not a copy of the Python implementation.
UFF reference: Rappe et al., JACS 1992, DOI 10.1021/ja00051a040.
Radius provenance: Bondi/Mantina/RDKit as frozen by EFF-FF.
FerrumDock's own license decision remains separate (D-015).

## S0: CPU direct score-complex route

- Heavy-atom soft-core UFF-style LJ: rho=sqrt(r^2+0.75^2);
  x_ij=sqrt(x_i*x_j), D_ij=sqrt(D_i*D_j), q=(x_ij/rho)^6.
  E_rep=D_ij*q^2, E_att=-2*D_ij*q, times the existing quintic
  switching function over 6–8 A. All terms have analytic Cartesian gradients.
- Intermolecular steric barrier: s=0.8*(R_i+R_j); p=0.1*softplus((s-r)/0.1).
  E=10*p^2*S(r;s,s+0.5). No barrier is added to intraligand pairs.
- Intraligand pair membership comes from authoritative prepared graph and
  torsion topology: exclude 1-2/1-3 and fixed-distance pairs; variable 1-4
  scale 0.5, other variable pairs scale 1.0. This is a pose-dependent
  objective, not the full EFF-FF bonded/strain energy. No hidden crystal target.
- Supported ordinary heavy elements only. Metals, unknown elements and
  exact coincident evaluated centers fail closed. The current fd-chem
  importer still validates its existing fdmol-v1 format and Vina typing
  contract; the new score uses element identities, not XS radii or categories.
- The returned physical terms and ligand gradients are in supplied heavy
  atom order; PreparedFerrum keeps the inverse prepared-atom index mapping.
  The score is lower-is-better, in source energy units (kcal/mol), not free
  energy, and is not passed through Vina's score reporting/rotor correction.

Status at this revision: the library and chemistry APIs (`fd_chem::ferrum`,
`fd_scoring::ferrum`, `fd_scoring::ferrum_interactions`) and the CPU direct
CLI route `score-complex --scoring ferrum-s0` (`crates/fd-cli/src/ferrum_cmd.rs`,
covered by `crates/fd-cli/tests/ferrum_score.rs`) are implemented. The route is
direct-only and rejects `--mode grid`, `--spacing`, `--center` and `--size`
with exit code 2. `dock`, `screen` and CUDA do not accept it.

Usage:
```sh
ferrumdock score-complex --receptor fixtures/pdb_complexes/1stp/receptor.fdmol \
  --ligand fixtures/pdb_complexes/1stp/ligand.fdmol --scoring ferrum-s0
```
Grid/box options are rejected for this profile; dock, screen and CUDA do not
yet accept it. The 3ptb prepared receptor retains calcium and is outside
this initial subset.

## S1 (partial): fixed-parameter evaluator and CPU direct route

`fd_scoring::ferrum::evaluate_s1` (profile `ferrum-s1-eff-ff-2.2-int-1.6-partial-v1`)
is S0 plus three EFF-Interaction terms with analytic ligand gradients; S0 and
the Vina/Vinardo/AD4 paths are unchanged. Constants are the 1.6.0 defaults.
Feature membership is always supplied by the caller; nothing is inferred from
elements or XS labels.

- Hydrophobic: ligand-site soft-OR saturation (0.25, 3.5–4.5 A, delta=1e-7).
- Screened formal charge: group centers (332.06371/78.5, kappa=0.127,
  softcore 0.75, squared-distance switch 8–10 A), signs supplied as +/-1; not
  partial-charge electrostatics.
- Hydrogen bond (heavy-atom cones, no hydrogens): per donor/acceptor pair
  `w = exp(-0.5((r-2.9)/0.35)^2) * Q5((4.1-r)/0.6) * gate_D * gate_A * q_D * q_A`
  with the C2 cone gate around the idealized target cosine (donor half-width
  60 deg, acceptor 45 deg) and axis quality `Q5((|sum q_k u_k| - 0.1)/0.3) *
  prod q_k` (bond quality `Q5((len-0.1)/0.4)`). Energy is
  `-1.0 * sum_rows softOR(w)`: ligand donors saturate over receptor acceptors
  and receptor donors over ligand acceptors, as in the pinned reference. The
  gradient flows through the site atom and every neighbor that defines its axis.
  The cone window is unwrapped past the poles (`target_cosine` near +-1) rather
  than clamped, so the gate stays C2 and equals 1 at the target; windows inside
  `[0, pi]` are unchanged. Sites need at least one distinct heavy neighbor; a site without a canonical
  direction must be omitted by the feature producer.

Verification at this revision: central finite differences of the hydrophobic +
H-bond + charge energy over every ligand coordinate, including cone-defining
neighbors, on eight jittered poses with two partners per saturation row and
every component non-zero, give a worst error of 1.5e-9 (S1 total including S0:
1.1e-8; test bound 1e-6). This is
internal analytic-versus-numeric consistency. **Numerical parity with the EFF
Python reference is not verified**: no EFF fixture values were available, so
claims are limited to "FD-verified gradients".

CLI: `score-complex --scoring ferrum-s1 --ferrum-features PATH` (direct only; grid
or box options and a missing features file are exit 2; the flag is rejected for
other scorings). It prints the S0 physical terms, the three interaction terms,
`ferrum_interaction_score`, `ferrum_s1_score`, the file SHA-256 and the list of
terms that are not included. The `fd-ferrum-features-v1` file declares, per
side, `hydrophobes` (serials), `charge_groups` (`charge` -1/1 and weighted
`members`), `hbond_donors` and `hbond_acceptors` (`serial`, `neighbors`,
`target_cosine`), by PDBQT serial of heavy atoms. Every list must be present;
an empty list asserts absence, a missing key is an error. Hydrogens, unknown
serials, unknown keys and invalid sites are exit 2.

Why the features are declared, not perceived: the pinned EFF typing uses RDKit
SMARTS (ligand donors, acceptors, hydrophobes, delocalized charge groups,
aromatic rings) and canonical residue/atom-name tables (receptor). FerrumDock
does not perceive bonds orders, aromaticity or protonation, so a faithful
producer is a separate, validated increment. `dock`, `screen` and CUDA do not
accept S1.

Not in S1: aromatic pi stacking, cation-pi, halogen bonds, metal coordination,
torsion strain, and the data-driven fitting (#40).

## Pose-dependent evaluation and the feature plan

`fd_scoring::ferrum_pose::FerrumPoseEvaluator` evaluates S0 or S1 at a `Pose`
and returns the score, the separate box penalty and projected gradients. It
adds no formula: it reuses `PreparedPhysical` (S0) and `PreparedInteractions`
(S1), which `evaluate_s0`/`evaluate_s1` now delegate to, and the existing
`MolecularKinematics::{apply_pose, project_gradient}`.

- Prepared once: rigid receptor, element-pair mixing (`x_i x_j`, `sqrt(D_i D_j)`,
  barrier window) per element pair, checked and de-duplicated intra-pair
  membership with its 1-4 scale, receptor hydrophobes, charge-group centers and
  H-bond site frames, and ligand feature membership. Per pose only coordinates
  enter: every ligand cone axis, bond quality, group center and neighbor vector
  is recomputed from that pose, never cached from the reference conformer.
- Per call: `apply_pose`, gather of heavy-atom rows, S0 (+ S1) energy and
  `dE/dx`, scatter into prepared atom order (hydrogens are exactly zero), and
  `project_gradient`. Gradients are `dE/dx` (not forces); the pose layout is
  `[translation, world rotation, torsions]`, and `evaluate_chart` applies the
  exact SO(3) left Jacobian away from a `LocalChart` origin.
- The box penalty (`SearchBox`, heavy-atom centers) is reported as
  `box_penalty` and differentiated separately; `energy()` is the score,
  `search_objective()` adds the penalty, and `objective_gradient()` is the
  projection of both. The score never contains it.
- Fail-closed: heavy-atom map of wrong length, repeated or out-of-range atom,
  or a map that disagrees with the kinematics reference conformer (1e-6 A);
  invalid features; wrong torsion count; non-finite pose or coordinates;
  a ligand heavy atom exactly on a receptor atom (`SingularGeometry`).
- `evaluate_s0`/`evaluate_s1` outputs are unchanged: on 20 random 12x24-atom
  complexes (with H-bond rows, charge groups and intra pairs) the energies and
  every gradient component compare bit-for-bit with the pre-change build.
- H-bond row evaluation still allocates small per-row vectors; the evaluator is
  a CPU reference, not an allocation-free hot path.

`fd_chem::ferrum::FerrumFeaturePlan` is the immutable feature declaration tied
to a `PreparedFerrum` heavy-atom map. Each category (`hydrophobes`,
`charge_groups`, `hbond_donors`, `hbond_acceptors`, per side) is
`FeatureSet::Unknown` or `Confirmed(list)`; an empty confirmed list asserts
absence, and S1 refuses an `Unknown` category instead of reading it as empty.
Construction canonicalizes (sorted rows, members and neighbors), bounds counts
(65 536 per category, 16 group members, 4 cone neighbors), checks row ranges,
requires each cone neighbor to be covalently bonded to its site and charge-group
every pair of charge-group members to lie within 3 bonds on the authoritative graph, and runs
the scorer's own membership/weight/target validation once. A receptor without an
authoritative graph is range-checked only and reports
`receptor_graph_verified() == false`. `id()` is a SHA-256 over the canonical
declaration, the heavy-atom binding, the interaction parameter id and that flag.
`PreparedFerrum` keeps a digest of the complete prepared receptor and ligand
(provenance, atoms with charges/types/coordinates, bonds with order and
rotatability, torsion branches, exclusions); the plan constructor and
`pose_evaluator_s0`/`pose_evaluator_s1` reject any molecule or plan that does not
match it, so a frozen-torsion or altered-charge preparation of the same atoms
is not accepted, and the plan `id()` binds to that digest. This is a
contract and validator, **not** a feature producer: the SMARTS/residue-template
perception of the pinned reference remains item 1 below. The CLI's
`fd-ferrum-features-v1` file is unchanged and maps onto an all-`Confirmed`
`SideFeatures` via `SideFeatures::confirmed`.

Verification: central finite differences of the S0 and S1 energy over every
pose-tangent component (translation, rotation, three torsions with two nested)
and every heavy-atom Cartesian coordinate on eight poses give a worst absolute
error of 3.5e-8 (bound 1e-6, no tolerance loosened); the `LocalChart` gradient
with a rotation coordinate of norm about 1.0 agrees to 1e-8. Rigid motion of the
receptor and reference conformer leaves S0/S1 invariant and rotates gradients.
Numerical parity with the EFF Python reference remains unverified.

## Remaining implementation sequence

1. A validated feature producer for the pinned EFF typing (donor/acceptor
   cone targets, charge groups, rings), replacing the declared feature file.
2. Ring centers/normals, fused-site pi stacking and cation-pi saturation,
   then halogen sigma-hole directionality. Metal/water and special receptor
   obstacles require explicit supported chemistry; do not infer attraction.
3. Periodic torsion strain with graph-context parameters, no crystal leakage.
   Fixed bond/angle constraints are already preserved by the torsion chart.
4. Validated feature export and immutable atom mapping; independent EFF
   fixtures for per-term values and gradients (including full Cartesian and
   projected SE(3)/torsion derivatives). Compare fixed pose pools first.
5. Integrate direct local minimization and search through WS03, then measured
   CUDA Rust port. Saturating/group terms are not naive additive scalar grids.
   Calibrate MC temperature, box penalties and relative term weights before
   docking; compare matched-quality/time on held-out complexes and ablations.

Tests added: analytical UFF minimum, cutoff/steric behavior, finite difference,
rigid transformation, intra 1-4 scaling, rejection cases, hydrophobic
saturation, screened charge signs/gradient and a real prepared CLI fixture.
They require execution on Rust CI; no GPU or docking-quality claim.
