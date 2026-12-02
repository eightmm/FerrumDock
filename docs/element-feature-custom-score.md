# Experimental element/feature-based FerrumDock scoring

Status: proposed implementation contract; no runtime capability claimed.
Base: [41b69f27](https://github.com/eightmm/FerrumDock/commit/41b69f272a26853ae452dd8e6d15c1fbda39a93a).
Work within FD-014.04 and existing molecular preparation/validation tasks.

## 1. Scope and non-goals

Maintain **two independent scoring lanes**:
- Reference lane: Vina, Vinardo, and AD4 use the original scorer-specific
  atom typing, parameter tables, topology/exclusions, cutoff/interpolation
  and reporting conventions as closely as possible. Differences from pinned
  upstream implementations must be named and measured, not redefined.
- Research lane: FerrumDock's own experimental empirical score uses ordinary
  atomic numbers, element parameters and optional graph-derived features.
  Do not invent a new universal atom-type alphabet or require users to label
  C_H, N_DA, or new FerrumDock types for this lane.

Do not replace Vina/AD4 typing, rewrite the prepared molecule IR or change the
default docking score to implement the research lane. Preserve legacy
CustomProfile APIs and XS/AD4-based custom terms; their semantics must not
silently change. No learned scoring, general inference runtime, parameter
training pipeline or automatic arbitrary formula compiler in this increment.

## 2. Current code and reuse

`crates/fd-scoring/src/custom.rs` has CustomTerm, CustomSite and
CustomProfile, with seven composable CPU pair terms and analytic derivatives.
Its surface terms currently require ScorerSiteType (XS), and LJ/desolvation
require AD4 type parameters. This is a useful legacy composition reference,
not an element-based custom scorer. Extend its existing boundary with one
explicit element/feature profile rather than make a parallel docking engine.

`fd-chem/src/molecule.rs::PreparedMolecule` has atom identities, elements,
bonds and a torsion tree. Its PreparedAtom includes a raw PDBQT record and XS
type. Reuse these facts for custom scoring; no need to change that record
layout solely for this experiment. `tools/prepare_input.py` already uses
RDKit/Meeko and emits preparation provenance. Extend that optional bridge
only as needed to preserve validated feature metadata and source mapping.
Do not require Python to load and evaluate already prepared custom features.

## 3. Minimal inputs, without new atom notation

| Feature group | Source and policy |
| --- | --- |
| Basic | Atomic number, position, stable atom ID. Element radius from one pinned table (e.g. RDKit periodic table GetRvdw with exact version/table hash). This is a chosen parameter convention, not a universal optimal docking radius. |
| Graph context | Bond order, aromaticity, formal charge, explicit/implicit H and local adjacency, only as needed for validated chemistry features. |
| Optional | Donor/acceptor and hydrophobic participation flags/weights from a pinned RDKit feature/rule definition; partial charge only from a named charge method when a later charge term needs it. |
| Provenance | Atom-map identity, chemistry state, source/feature-rule hash, element table and score parameter version. Unknown features are not false flags. |

Use RDKit's [feature definitions](https://www.rdkit.org/docs/RDKit_Book.html#the-feature-definition-file-format)
or a small documented graph-rule subset for this experimental profile. These
are custom research features, not a substitute for the upstream XS/AD4
oracle. Record the precise rules and handle overlapping features explicitly.
Validate exported feature rows against atom identity; no position-only or
element-only matching across different structures.

Element-only input can support an explicit steric/radial-contact score on
coordinates. It cannot determine amide versus amine N, pyridine versus
pyrrole N, protonation, H-bond direction, charge or torsion topology.
Flexible docking still requires a validated prepared graph and geometry;
do not infer bonds or hydrogen/charge state silently. For feature-dependent
terms, reject missing facts before execution, even if a pair happens to be
outside the cutoff. The atom representation is ordinary chemistry, not a
new categorical notation. Private packed parameter IDs for efficient device
dispatch are permitted, but not a public chemical taxonomy.

## 4. Only two custom profiles in the first wave

**F0: element-only radial reference.** For pair distance r and selected
element radii R_i,R_j, let d = r - R_i - R_j. Start with an analytic steric
term plus one radial contact term:

    U0 = k_rep * min(d,0)^2 - k_att * exp(-((d-d0)/sigma)^2)
    U  = S(r) * U0

Weights and lengths are explicitly versioned experimental parameters;
k_rep >= 0, k_att >= 0, sigma > 0. No claim these are calibrated kcal/mol
or a binding affinity. Declare the energy-like score units, scales and
direction. If used as a search objective, choose explicit consistent MC
temperature and penalty scale; do not inherit Vina kcal/mol settings by
accident. At r=0, reject or define a separately tested regularization;
do not silently change singularity handling. Respect existing topology
and exclusion rules only where they are justified for this custom profile.

For this **custom lane only**, test a compact quintic switching function:
S=1 below r_on; S=1-10u^3+15u^4-6u^5 for u=(r-r_on)/(r_off-r_on)
inside the transition; S=0 at/above r_off. Example 7–8 A is a starting
candidate, not a fixed scientific optimum. Require r_off > r_on >= 0.
Differentiate the same objective:

    dU/dr = S' * U0 + S * dU0/dr

The switch has continuous first and second derivatives at its endpoints;
the squared overlap itself is only C1 at d=0. Do not claim global C2
smoothness. Keep analytic unswitched and/or direct reference for testing.

**F1: element + chemical features.** Add only a hydrophobic contact term
and a donor–acceptor radial term to F0, using validated RDKit-derived
per-atom features. Define symmetric pair eligibility and continuous radial
potentials, explicit feature counting and weights. Do not add a new
hand-assigned atom label for every feature combination. H-bond directionality
needs explicit donor H/acceptor geometry and a separate differentiable
angular contract; postpone. Electrostatics, desolvation, torsional strain,
aromatic/metal/water terms and fitted weights are subsequent experiments
only if these initial profiles demonstrate a concrete weakness.

Do not test arbitrary combinations of all terms. Compare F0 and F1 using
one fixed search/optimizer chosen under FD-007/009; Vina is the external
scientific control. No raw energy comparison across different profiles.

## 5. Execution and integration

1. CPU: reuse CustomProfile validation and pair accounting; introduce the
   smallest necessary feature-site input or explicit variant, with
   independent finite-difference and analytic derivative tests. Keep old
   custom pair APIs source-compatible where practical.
2. Molecular: use existing prepared graph, rigid receptor, torsion chart,
   pose evaluator, intra-pair handling, feasibility and final output.
   Define inter/intra contribution and excluded pairs before claiming a
   docking-capable score. No extra optimization engine.
3. Device: materialize checked immutable radius/feature/parameter arrays
   during preparation. Select a compiled cuda-oxide kernel outside the
   hot loop; reuse existing pose geometry, batch ownership and workspace.
   No RDKit callbacks or SMARTS interpretation on GPU. Preserve independent
   FP64 oracle and test FP32 derivatives/statuses. Start direct evaluation;
   for radial factorable terms, examine additive grid channels or observed
   feature combinations only after measuring. Do not allocate an unbounded
   per-feature Cartesian-product grid or use a radial grid for a directional
   term without a correct representation.
4. Integration: explicit experimental profile ID, versioned parameter
   configuration, atom/feature hash, cache identity, precision and
   implementation artifact provenance. Distinct from Vina/Vinardo/AD4
   in CLI, output score names and manifests. Unsupported features/backends
   fail clearly. No default change. Preserve empirical ranking and report
   custom ranking separately when rescoring.

## 6. Acceptance and evidence

- Same legacy input, types, scores, gradients, CLI and output within existing
  tolerance, with new profile unselected.
- Atom-order permutations with validated inverse maps; elements and feature
  requirements, unknown/unsupported input, mixed H states, aromatic/amide
  examples and ambiguous chemistry rejection; independent RDKit feature
  fixtures where used. No invented atom labels.
- Finite differences away from singularities, cutoff endpoints, overlap
  kink, rotation/translation and torsion projection; energy and gradient
  come from the identical potential. Distinguish exact vs approximate
  numeric modes and record errors.
- First four prepared smoke fixtures, then frozen development and held-out
  set; top-1/top-k symmetry-aware RMSD, feasibility, severe clashes,
  score ranking, screening enrichment where appropriate, actual evaluation
  counts, matched wall time and complete failure accounting.
- Compare F0/F1 on the same poses first, then the same local optimizer and
  search budget. Record parameter/rule choices before holdout; no tuning
  on the confirmation set. A smoother score or lower self-energy is not
  proof of improved docking.

This is a research path, not a prerequisite for the supported classical
release. No implementation, GPU run or benchmark has been performed for
this proposal.
