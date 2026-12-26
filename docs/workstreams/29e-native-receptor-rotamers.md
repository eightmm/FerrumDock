# WS29-E [P1] — Receptor pocket conformer generation

> Historical only (2026-12-18): raw preparation has moved outside FerrumDock. The current CLI consumes `fdmol-v1` and PDBQT pairs.

Parent [#60](https://github.com/eightmm/FerrumDock/pull/60); design-only.
Baseline 1b5f07a9. Implements native provider for WS20 E20-04 (#44),
not another ensemble docking engine. Can start from verified prepared
protein; D supplies native raw receptor prep. #49/#53 own GPU execution,
#38 start policy, #55 conformer lineage. Existing receptor to_kinematics
rejects ligand chart; do not pass receptor into it unchanged.

## E01: Rotamer data and flexible atom definition
Review pinned Dunbrack backbone-dependent tables or supplied library;
candidate Rust crate dunbrack (https://docs.rs/dunbrack/) exposes
backbone-conditioned probabilities/chi statistics. Validate actual
data/version/license/attribution and redistribution terms, interpolation
and circular angles, root Rust 1.100.1 and build/binary footprint. No dependency
adoption before evidence; allow validated user-supplied table, no auto
download. Determine flexible residues by explicit pocket/box and proximity
policy independent of holo ligand. Bound count (pilot 4–16 residues),
exclude unsupported missing atoms/unknown backbone angles, disulfide and
cyclic proline where chart not valid, covalent/metal special contexts.
Backbone and nonmobile atoms fixed. Verify residue graph, anchored chi
axis, moving subtree including H, no cross-residue or fixed atom motion.

## E02: Sampling and packing
Generate per-residue candidates from backbone phi/psi and chi priors with
wrapped angles, input rotamer retained. Use bounded coupled Monte Carlo
packing or equivalent discrete optimization instead of full Cartesian
product; deterministic logical seeds and proposal budget. Score candidate
clashes and validated receptor internal/packing objective; include
mobile-fixed and mobile-mobile interactions and correct exclusions,
avoid artificial overlap, not ligand-conditioned native knowledge.
Rotamer probability-derived prior is labeled statistical penalty,
not physical free energy; explicit scale if combined. Do not add
incompatible MMFF/Vina/rotamer terms as comparable energy. Continuous
chi relaxation only with checked moving sets and independent gradient
oracle under supported protein-specific objective; preserve backbone,
state, chirality, disulfide and bond geometry. No joint receptor-ligand
continuous refinement here (#44 separate gate).

## E03: Ensemble selection
Keep valid original member; generate bounded raw candidates (pilot
128–512) and retain diverse pocket states (pilot 4/8/16/32). Rank with
declared same-state objective and diversity in chi/pocket shape/
interaction-field difference, preserve plausible alternatives, not
only near-identical lowest internal energy. Reject malformed states,
record effort, failure and shortfall, do not fill by duplication.
Stable mapping/coordinates and actual member ID; preserve fixed atom
positions exactly within declared format tolerance; in-memory native
avoids PDBQT rounding. Record generator/rotamer/FF hashes, phi/psi/chi,
seed, mobile set, frame/box and selection, energy model/availability
in #55. Pass through existing fdensemble-v1 validation/typed
equivalent and #44 rigid-member docking; each member distinct grid
identity, no unproven grid reuse. No claim of thermodynamic population.

## E04: Acceptance
Rotamer query parity vs pinned table (periodic boundaries, normalization,
missing/unsupported residue), chi transforms and fixed atoms, graph/
stereo/H/charge and clashes, coupled packing on synthetic and real pockets,
finite-difference chi relaxation if enabled; deterministic bounded
sampling and cache invalidation by pocket/frame/state/policy. Independent
apo/holo paired benchmark: no holo rotamer or ligand leakage in generation;
compare singleton, supplied ensemble and generated at matched total
generation+dock work and wall, native ligand RMSD/top-k, pocket geometry,
validity and side-chain recovery reference-only. Report sampling quality
and ranking gap separately, failure denominators and grid/memory cost.
No GPU job or default ensemble promotion without G evidence.
