# FerrumScore — first EFF-Dock-derived physical reference

> Historical archive, retired 2026-12-14. Only the FerrumScore-specific claims, CLI and future work in this document are retired. The unrelated geometric contact fingerprint section (#228) remains live.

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
FerrumDock adopted Apache-2.0 for its own code on 2026-12-07. [D-015](open-decisions.md#d-015--q-019-resolution)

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

## Declared S2 CPU reference

`ferrum-s2-declared-v1` adds J10 stacking, J11 cation–π and J12 halogen
bonding to the implemented partial S1 baseline. J05 torsion strain, metals
and water bridges remain outside this profile. The fixed pose and opt00
objectives use the same evaluated energy and analytic ligand gradient.

### Feature input

The strict JSON document uses `schema: "fd-ferrum-features-v2"`, a nonempty
`source` describing the feature producer and required `receptor` and
`ligand` objects. Each side requires its prepared PDBQT `input_sha256`
and `prepared_sha256`, followed by all four S1 categories in their existing v1
syntax. Obtain `prepared_sha256` with `ferrumdock inspect-prepared PATH --ferrum-identity`
for each side using the scoring build. This identity covers the prepared covalent
graph, charges, atom mapping and torsion state and is build-local. The evaluator
uses the canonical feature order from the validated S1 plan. Add two arrays.

| Key | Values in prepared PDBQT serials |
| --- | --- |
| `ring_systems` | Array of systems, each an array of cycles. A cycle lists its distinct heavy-atom serials once, in bonded order, with implicit closure. All edges must be authoritative, aromatic and fixed. Rings sharing an edge form a single connected system. Repeated cycles, disconnected systems and fused edges split across systems reject. |
| `halogen_donors` | Array of objects with `carbon` and `halogen` serials. Each X is a unique Cl, Br or I with exactly one single bond to its carbon and no declared formal charge other than zero. Free halides reject even when omitted. Covalent C–F is outside the donor subset. J12 accepts only declared N/O/S acceptors without a positive formal charge with S1 covalently verified heavy-neighbor geometry. |

Empty arrays explicitly select zero sites in that category. The producer is
responsible for the identities and completeness of the selected feature model.
Missing keys, unknown keys, mismatched input hash and missing authoritative
graph reject. Feature sites are resolved against the actual heavy-atom map.
When all member formal charges are present their sum must agree with the declared group. The CLI reads bounded UTF-8 JSON and records the exact file digest. The CPU sparse
reference admits at most 1,048,576 work units: sum the squared cycle sizes and
squared cycles per system on both sides, then the cross-side member-count products for
ring–ring, cation–ring and donor–acceptor categories in their respective directions.
Counts use two members per C–X and the acceptor atom plus its neighbors.
An over-limit declaration rejects before evaluation. Distant contacts are skipped
before allocating their derivative maps.

### Fixed parameter input and rights

Every file requires `schema: "fd-ferrum-s2-parameters-v1"`, nonempty
`source` (identify the version, origin and units) and `rights` (describe
the right to use the values). Preserve the file alongside its output hash.
The following are the exact numerical keys and checks.

| Key | Required content |
| --- | --- |
| `parallel`, `edge`, `cation` | Each object contains `preferred_angstrom`, `half_width_angstrom` and `offset_limit_angstrom`. The half-width is positive and at most the preferred distance, and the offset limit is positive. |
| `pi_depth_kcal_mol`, `cation_depth_kcal_mol` | Positive favorable depths; the two alternative stacking geometries share one capacity and depth. |
| `ring_full_double_area_angstrom2`, `donor_full_length_angstrom` | Positive widths over which the validity gate rises from zero to one for a ring normal and halogen donor bond. |
| `ring_plane_rms_limit_angstrom` | Positive RMS deviation from the mean ring plane at which a cycle no longer contributes. |
| `Cl`, `Br`, `I` | Each row contains `preferred_angstrom`, `half_width_angstrom`, `depth_kcal_mol`, `donor_half_width_deg` and `acceptor_half_width_deg`. Same radial and depth checks. Both angular half-widths must be in (0, 180] degrees with `1−cos(half_width) ≥ f64::EPSILON` so the FP64 cone gate resolves its pole. |

These numerical parameters all come from the supplied file. No S2 weight,
target distance, width or threshold is bundled for production. The pinned
EFF-Dock reference above and PLIP interaction classifications in WS09 describe
the geometric motivation. Their classifications alone do not define these
smooth energies. This repository has no admitted complete parameter mapping,
independent numerical oracle or distribution-rights review for those S2 values.
A caller's source/rights declaration records provenance and does not independently
establish licensing or calibration. The [test parameter file](https://github.com/eightmm/FerrumDock/blob/acd814a656ee1d2f961a9d985ac10661b946b30c/crates/fd-cli/tests/data/ferrum_s2_synthetic_parameters.json)
contains arbitrary synthetic numerical inputs for software tests only.

### Analytic definition

Let Q(x) be the clamped quintic smoothstep on [0,1]. Use the radial
occupancy R(d) = Q(1 − |d − preferred| / half_width). Ring centers are
arithmetic means. The normal is the normalized sum of cross products of
successive centered cycle positions, with a validity factor
Q(double_area / full_double_area). Multiply by 1 − Q(mean squared perpendicular distance from the centroid plane / ring_plane_rms_limit²) to suppress distorted cycles. The face factor for displacement Δ and
unit normal n is F = 1 − Q(|Δ × n| / offset_limit). A collapsed frame
has zero occupancy and zero first derivative. Both normal signs and cycle
origins describe the same geometry.

- J10 uses u = (n₁·n₂)². The parallel contribution is u R_parallel F₁F₂.
  The edge contribution is (1−u) R_edge [F₁(1−F₂)+F₂(1−F₁)], using the
  separate edge offset limit. Multiply their sum by both ring validity factors.
  Accumulate occupancies within each pair of fused systems using the bounded
  union q₁ + (1−q₁)q₂, then multiply by minus the stacking depth.
- J11 takes each declared positive unit charge group's S1 weighted center and an
  opposite-side ring. Its occupancy is R_cation F × ring validity, unioned per
  cation and opposite fused system, in both directions. Skip a ring with any
  declared charged member (J09 precedence), and skip a pair when both the group
  and the ring have a declared hydrophobe (J06 precedence). These membership
  rules preserve the exact underlying S1 terms.
- J12 multiplies R_element by the donor and acceptor cone gates and both frame
  validities. The donor axis points from C toward X, with ideal X-to-acceptor
  cosine +1 and validity Q(bond length / full_length). The acceptor uses its
  declared S1 cone target, heavy-neighbor axis and the existing S1 frame
  validity constants. X-to-acceptor and acceptor-to-X are opposite vectors.
  Sum the directed C–X···A pairs from both sides with negative element depth.

All geometry is evaluated at the current pose. The sparse first-order chain
rule differentiates ring centers, normals, directions, overlap/saturation
and all contributing ligand atoms. The existing pose/chart projector then
maps the Cartesian derivative into translation, rotation and torsions. Tests
cover both geometries and both cation/halogen directions, finite differences
at ordinary and boundary coordinates, nonzero chart rotation and torsion,
and exact S1-plus-S2 additivity.

## Bounded heavy-atom geometric contact fingerprint

`fd_scoring::interaction_fingerprint` computes a deterministic CPU FP64
receptor–ligand heavy-atom geometric contact fingerprint from finite Cartesian
coordinates already placed in one declared receptor frame (angstroms). It
evaluates Euclidean proximity only: it performs no hydrogen-bond, hydrophobic,
charge, aromatic or other contact-chemistry inference, introduces no scoring
term or profile/default change, and adds no file parser, result-schema table or
CLI flag.

- **Single API and geometric domain:** `contact_fingerprint(receptor, ligand,
  cutoff_angstrom, budget)` accepts `&[HeavyAtomSite]` slices carrying
  caller-supplied stable `atom_id` values (such as prepared heavy-atom serials
  or 0-based indices) and `fd_core::Vec3` positions in angstroms. Duplicate
  `atom_id` values within `receptor` or within `ligand` reject with
  `EvalError::InvalidInput`. Non-finite coordinates or any cross-side
  separation `(receptor - ligand).norm()` that overflows `f64::MAX` reject
  explicitly with `EvalError::NonFinite`.
- **Inclusive cutoff and canonical ordering:** `cutoff_angstrom` must be finite
  (`EvalError::NonFinite`) and strictly positive (`EvalError::InvalidInput`),
  and is evaluated via one exact FP64 traversal using `distance_angstrom <=
  cutoff_angstrom` on `fd_core::Vec3::norm()` (canonicalizing `0.0` to `+0.0`).
  Retained `HeavyAtomContact` records are ordered strictly ascending by
  `(receptor_atom_id, ligand_atom_id)`, making output and error precedence
  invariant to input slice permutation.
- **Explicit empty and fail-closed budget caps:** `ContactBudget` requires
  caller-supplied `max_sites_per_side` (`receptor.len()` and `ligand.len()`,
  checked before coordinate validation or canonicalization heap allocation even
  when the opposite side is empty), `max_candidate_pairs`
  (`receptor.len() * ligand.len()`, checked before pair traversal) and
  `max_retained_contacts` (enforced lazily without pre-allocating the cap or
  silently truncating contacts). Exceeding any cap fails closed with
  `EvalError::InvalidInput`. Within-cap empty receptor or ligand slices still
  run preflight coordinate and unique-ID validation on the non-empty side and
  return an empty `ContactFingerprint` (`is_empty() == true`,
  `candidate_pairs() == 0`), distinct from non-empty inputs with zero contacts
  within cutoff (`is_empty() == true`, `candidate_pairs() == R * L`).
