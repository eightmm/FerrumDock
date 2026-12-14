# WS09 [P1] — Develop FerrumScore using EFF-Dock physical and PLIP-inspired interactions

> Historical archive, retired 2026-12-14. The CLI, implementation claims and future instructions in this document no longer apply.

Status: Draft implementation plan; no implementation or new test execution. Baseline: [209ee5d6](https://github.com/eightmm/FerrumDock/commit/209ee5d68b2d9070f3c08c3178e1e1556114f59d), inspected 2026-12-02. Scope: J01–J14. Dependencies: 01; 03 common molecular evaluator; 11 feature/topology export; 04 search/ledger; 02 and 05 before device port; 08 shared computation; 12 scoring evaluation.

## Historical baseline at 209ee5d6 and reference

The inventory in this section is historical. The dated follow-up below records
the 2026-12-03 main/#39 audit and prospective nucleic-acid/solvation scope.

FerrumDock custom.rs already implements ElementRadialProfile (F0, vdW overlap/attraction/quintic switch), ElementFeatureProfile (F1, radial hydrophobic and donor/acceptor booleans) and legacy XS/AD4-based CustomProfile. Retain all as reference and regression; no molecular/GPU custom scoring yet. Do not redo radial primitives or replace upstream Vina/Vinardo/AD4 atom types. No learned scoring or weight-fitting framework by default.

EFF-Dock main pinned at [bc77b3c1](https://github.com/eightmm/EFF-Dock/tree/bc77b3c126b1d383263bf5e5037ab99e0a3dbf87). Its diagnostic guidance separates physical, interaction and chemical constraints, includes element parameters and smooth compact switching, heavy-atom directional H-bond cones, site/fused-ring saturation, screened formal-charge groups, pi stacking, cation-pi, halogen and gated metal interactions. Polar-unsatisfied proxy is trace-only. These are design precedents, not a validated affinity potential or an instruction to copy EFF-Dock numerical parameters, formulas or implementation verbatim. Check reuse rights and provenance before copying. Use existing code for independent oracle fixtures if licensed; PLIP geometric classification is not itself a differentiable energy.

References at pinned SHA:
- [effff_v2.json](https://github.com/eightmm/EFF-Dock/blob/bc77b3c126b1d383263bf5e5037ab99e0a3dbf87/src/effdock/guidance/parameters/effff_v2.json), [physical.py](https://github.com/eightmm/EFF-Dock/blob/bc77b3c126b1d383263bf5e5037ab99e0a3dbf87/src/effdock/guidance/physical.py)
- [interaction_v1.json](https://github.com/eightmm/EFF-Dock/blob/bc77b3c126b1d383263bf5e5037ab99e0a3dbf87/src/effdock/guidance/parameters/interaction_v1.json), [interaction.py](https://github.com/eightmm/EFF-Dock/blob/bc77b3c126b1d383263bf5e5037ab99e0a3dbf87/src/effdock/guidance/interaction.py), [system.py](https://github.com/eightmm/EFF-Dock/blob/bc77b3c126b1d383263bf5e5037ab99e0a3dbf87/src/effdock/guidance/system.py)
- Existing tests/test_physical_energy.py, tests/test_interaction_energy.py and tests/test_interaction_extended.py are useful conceptual test cases.

## Minimal chemical representation

WS11 owns prepared graph/feature export; agree immutable atom ID, atomic number, bond graph/order, aromaticity, charge state, H policy, source map and feature provenance. Derive donor/acceptor, hydrophobe, ring membership, delocalized charge groups and C-X parent from RDKit SMARTS/FDef or validated explicit protein graph rules once during preparation. Unknown != false. Stable group/site IDs, no new universal atom-type alphabet or reinterpreted XS IDs; internal packed indices allowed. Receptor centers/normals/neighbor geometry cached; ligand geometry recomputed/differentiated from current coordinates. Bind feature and graph digest to score parameters and cache. No Python in prepared/native hot path.

## Term plan and staged profiles

| Task | Planned contribution (new FerrumScore only) |
| --- | --- |
| J01 | Pinned element radius/LJ parameter table by atomic number with documented source, units, support and hash. Reuse existing F0 element table where justified; unknown unsupported. |
| J02 | Smooth finite soft-core vdW repulsion/dispersion with declared mixing rule and analytic derivative; compare bounded contact potential alternatives only if needed. |
| J03 | Steric barrier for severe overlap, smooth compact support and gradient; declare its relative weight and audit overlap with vdW repulsion. |
| J04 | Variable-distance intraligand nonbonded energy with explicit graph exclusions/1-4 and reference convention, separate inter/intra contribution. |
| J05 | Periodic torsional strain from justified graph/bond context; not hidden reference crystal torsion. Fixed bond lengths/angles normally preserved by FerrumDock chart, so do not import EFF-Dock fragment cut-interface restraints wholesale. |
| J06 | Hydrophobic contact using validated chemical features and smooth distance; explicit site counting. |
| J07 | Directional H-bond radial contact times smooth donor/acceptor alignment from explicit H geometry or declared idealized heavy-neighbor cones. Distinguish modes; degeneracy quality suppresses invalid axes; no angle from atom label alone. Differentiate neighbor-dependent direction into all participating ligand atoms. |
| J08 | Site saturation (e.g. Q=1-prod(1-q_ij), stable log1p/expm1 or equivalent, bounded q, analytic derivatives) to reduce overcounting; choose donor/acceptor capacity/overlap policy explicitly, finite at q near 1. |
| J09 | Screened formal-charge group centers and signed charge, smooth range/soft core, attraction and repulsion; distinguish from partial-charge electrostatics/desolvation. Group membership normalization and gradient distribution; do not count delocalized atoms multiple times. |
| J10 | Ring center/normal, parallel and edge-to-face pi interactions, face offset and geometry validity; n and -n invariant, fused ring system saturation. |
| J11 | Cation-pi both receptor/ligand directions, validated cation group and eligible ring, face distance/offset; avoid double count with charge and generic contact. |
| J12 | Halogen bond C-X-A sigma-hole direction, acceptor geometry, element/range policy; start supported Cl/Br/I subset, no free halide/unsupported geometry attraction. |
| J13 | Conditional metal-specific profile only after chemistry support: explicit identity/oxidation/complete retained shell and resolved coordination vacancy; donor-specific distance/angle, overcoordination/slot occupancy, bounded repulsion, fail closed for unknown. Do not infer generic attraction from element. |
| J14 | Conditional water bridge with explicitly retained, validated waters and donor/acceptor network/geometry. No invented waters, no desolvation/free-energy claim. Buried-unsatisfied polarity stays diagnostic until solvent model justified. |

First compare existing F0/F1 as reference, then one cumulative S0 (J01–05 physical), S1 (S0 + J06–09), S2 (S1 + J10–12); keep at most three new cumulative profiles, add J13/14 as separately supported special chemistry follow-ups. No per-term Cartesian-product sweep. Separate constraint/feasibility and empirical ranking; declare research score units, MC temperature, penalty and strain reference explicitly; not kcal/mol binding affinity unless justified. Record per-term diagnostics and active terms. Steric, LJ, hydrophobic, charge and H-bond overlaps require ablation; no assumption physically independent.

### 2026-12-07 CPU reference update

The cumulative `ferrum-s2-declared-v1` evaluator implements J10–J12 on top
of the existing partial S1 score. The CPU direct score/minimize commands
require caller-supplied feature and parameter files. The independent J05
torsion strain term, calibrated parameters and CUDA S2 remain open. The
[profile contract and numerical tests](../ferrumscore-effdock.md#declared-s2-cpu-reference)
define the two stacking geometries, fused saturation, overlap rules and graph checks.
The six CPU numerical tests passed under Rust 1.85.1. The CLI fixture test
scored and minimized 10GS, 1HSG and 1STP with source-declared aromatic
subsets and test-only parameters. Both commands rejected calcium-containing
3PTB. Ligand biotin in 1STP has no declared aromatic ring in this test,
so the new terms are zero there. These are execution checks on four fixtures,
not evidence for ranking accuracy or parameter transferability.

## Execution

CPU FP64 first: extend fd-scoring/src/custom.rs or a small dedicated custom molecular module, reuse existing objective/pose projection and stable graph; independent derivative and component fixtures. Fixed pose pool ranking first, local minimization second, global docking third. No new optimizer/geometry engine. WS03 integrates only supported profile capabilities; WS11 supplies atom/ring/group geometry and source identity. CPU direct/sparse reference before GPU. Port validated radial pair-additive terms to element/channel scalar grid when exact; direct sparse neighbor evaluation for directional/group/saturated terms. Saturation is nonadditive, so do not naively sum its energy in scalar grid; if factorable, precompute appropriate occupancy components and differentiate actual field. Fused CUDA Rust evaluation after 02/05 with checked ragged site indices, derivative propagation through normals/centers and immutable receptor features, shared search/workspace and artifact provenance. Compare each GPU term to FP64 reference. Keep new profile opt-in and separate cache identity. 08 owns generic scoring acceleration.

## Acceptance

- F0/F1 and traditional score regression unchanged when unselected. Per-term analytic/finite-difference gradients (all ligand atoms, projected SE(3)/torsions), rigid transform invariance/equivariance, permutation and valid mapping, group normalization, fused/duplicate contacts, cutoff and singular/degenerate geometry, unknown charge/H state, ring normal sign and halogen angle. Verify exact energy-gradient relation and finite values; no fake unsupported zero.
- Saturation, angular misalignment, charge signs, clashes and steric/torsion validity tested independently. Metal/water unsupported or explicit special status until fixtures; do not count trace-only as score.
- Real RDKit/prepared feature fixtures, independently confirmed atom/ring/group IDs, no crystal leakage; documented parameter/source hash and score units. Use fixed, versioned source parameters; development-set fitting remains deferred with #40, and no test-set tuning is permitted. Compare fixed pose pool ranking, local improvement and held-out docking under same search/optimizer and effort; top-k, validity, clash/interaction recovery, strain, enrichment where appropriate, uncertainty and all failures. PLIP-like diagnostics assess geometry, not proof of binding energy.
- Actual authorized GPU comparison and measured end-to-end speed/quality before advertising device capability. No Python runtime dependency, no neural framework, no default change or guarantee of superiority.

## Review rule

Use existing FD/CR identifiers, recheck current main and active PRs before coding; no merge or default change is authorized by this design. Tests above are planned, not executed. This document-only PR changes only its own file. See [WS01 coordination #20](https://github.com/eightmm/FerrumDock/pull/20) and [WS03 common runtime #22](https://github.com/eightmm/FerrumDock/pull/22) for shared file ownership.

<!-- ferrumdock-na-solvation-contract-v1 -->
## Follow-up contract: RNA/DNA receptors and solvation — 2026-12-03

**Status: prospective design only.** This extension reserves a reviewable
implementation path within WS09/FD-014; it does not activate a scorer, change
defaults, or establish nucleic acid docking accuracy. Kernel/search/runtime
priorities in [#20](https://github.com/eightmm/FerrumDock/pull/20) remain in force.
Use fixed published/versioned parameters and small existing or synthetic
fixtures. Data acquisition, bulk decoys and fitting in #40 remain deferred.

### Actual baseline and first supported scope

Main was inspected at
[e0e35952](https://github.com/eightmm/FerrumDock/commit/e0e359527fc83a95e00cde09428135e596ae837d).
The existing PreparedMolecule/Bond graph is reusable, but the
[raw receptor helper](https://github.com/eightmm/FerrumDock/blob/e0e359527fc83a95e00cde09428135e596ae837d/tools/prepare_input.py)
accepts selected standard protein residues. The current prepared import still
uses its AD/XS preparation policy; an element-based scorer does not make that
loader or raw preparation scorer-neutral. mmCIF atom-site inspection is not
authoritative polymer preparation.

[#39](https://github.com/eightmm/FerrumDock/pull/39) at bd4d0ed2 supplies a
heavy-atom S0 CPU score-complex path and a partial S1 library reference.
Its signed-unit formal-charge groups and fixed screening constants are not
partial-charge solvent electrostatics. Metal, water, RNA/DNA and solvent
capabilities are not established by that implementation.

The first prospective extension is a **rigid protein, RNA, DNA or mixed
receptor with the existing flexible small-molecule ligand**. Protein/RNA/DNA
composition is preparation metadata, separate from receptor/ligand role.
One atom graph, feature representation, pose chart and evaluator remain.
J07–J11 consume validated nucleotide donor/acceptor geometry, base/fused-ring
sites and phosphate charge groups through the same feature interface.
Element identity alone does not determine charge, radii or chemical features;
preparation selects the appropriate parameter context before the hot path.

Flexible RNA/DNA ligands, sugar-pucker/backbone motion, flexible receptors,
covalent docking, changing protonation, and water/ion exchange are separate
future capabilities. A rigid polymer receptor does not require their
implementation. Unsupported modifications or missing chemistry fail
preflight even when the affected atoms lie outside a local contact cutoff.
[WS11/#30](https://github.com/eightmm/FerrumDock/pull/30) owns authoritative
polymer topology, atom maps, H/charge states and parameter coverage.

### One explicit solvent-aware profile

Keep the existing F0/F1/S0/S1/S2 definitions and traditional scores unchanged.
Add at most one initial opt-in solvent-aware reference profile, with a distinct
version/hash and declared supported subset; its identifier is not a new CLI
option until implemented. It must select a consistent Coulomb/polar/nonpolar
model and parameter bundle. Do not append a generic desolvation penalty to
S1 and call the result a solvent model.

| Contribution | Contract for the new profile |
| --- | --- |
| Direct electrostatics | Atom partial charges with named provenance and an internal dielectric consistent with the polar-solvation reference. Use the selected model's units, long-range treatment and pair exceptions. |
| Polar solvation | Molecular reaction-field/self-energy model for complex and isolated partners; include both self and pair contributions and geometry-dependent effective radii. Screened formal-charge attraction alone cannot supply this. |
| Nonpolar solvation | A named SASA/surface-based approximation with probe, radii, coefficients, units and exact formula. Declare any constant or volume/dispersion term and its subtraction convention; do not count a per-molecule offset accidentally. |
| Conformational strain | Same ligand reference state across starts/seeds, using the declared intraligand mechanical model plus its solvent contribution. Fixed bond/angle terms may be constant within the existing pose chart; unsupported variable terms cannot silently disappear. |
| Directional/special corrections | Explicitly listed residual corrections only, with overlap analysis and derivative evidence; diagnostic features are not energy terms. |

The initial solvent-aware baseline disables J09's empirical screened
formal-charge term and J06's empirical hydrophobic reward: Coulomb plus polar
solvation and the selected nonpolar model own those contributions. J07/J08,
cation-pi and other interaction corrections are not automatically inherited
from S1/S2; a profile must justify each correction relative to its charge/LJ
model. Buried-unsatisfied polarity stays diagnostic until its incremental
meaning is established. Avoid counting Coulomb attraction, directional H-bond,
lost hydration and unsatisfied-polar penalties multiple times. Reusing the
existing soft-core LJ implementation does not prove that its parameter bundle
is compatible with a chosen solvent/charge model.

### Thermodynamic bookkeeping and comparable scores

Let R contain the fixed receptor and any explicitly retained, supported
waters/site ions; let L(q) be the current ligand conformation. In a single
fixed chemical state and environment, define S(X) = Gpol(X) + Gnp(X):

$$
\Delta S_{\mathrm{bind}}(q)=
S(R\cup L(q))-S(R)-S(L(q)).
$$

All three evaluations use the same atom parameters, H convention, environment,
boundary and model. Isolated R and L retain their complex coordinates for this
subtraction; they are not independently minimized at every evaluation.
Aqueous ligand strain is separately

$$
\Delta E_{\mathrm{conf},L}^{\mathrm{aq}}(q)=
[U_L(q)+S(L(q))]-[U_L(q_{\mathrm{ref}})+S(L(q_{\mathrm{ref}}))].
$$

The reference conformer/state and its energy are specific to each ligand
chemical identity and microstate, frozen and hashed before a run, and shared
across that ligand's starts, seeds and compared poses. They are not each seed's
best sampled intraligand energy. A frozen or locally minimized reference is
not assumed to be the global aqueous minimum: report signed relative
conformational energy, without clamping negative values to zero.
One consistent pose objective is

$$
E_{\mathrm{pose}}=
E_{\mathrm{inter}}^{\mathrm{vdW}}+
E_{\mathrm{inter}}^{\mathrm{Coul}}+
\Delta S_{\mathrm{bind}}+
\Delta E_{\mathrm{conf},L}^{\mathrm{aq}}+
E_{\mathrm{declared\ corrections}}.
$$

This is a bookkeeping contract, not a completed force field or an absolute
binding-free-energy estimator. Excluded entropy, receptor reorganization and
state-population effects remain explicit. If a narrower score omits strain,
name that convention separately; do not compare the two as one score.
The current-conformer S(L(q)) cancels algebraically when binding solvation and
aqueous strain are summed. Test that identity and never add it a second time.
Across distinct protonation, tautomer, water or ion states, raw scores are not
commensurate without the missing state/reference free-energy terms.

Report direct electrostatics, complex/R/L polar and nonpolar terms, their
binding deltas, aqueous strain, corrections, and final objective separately.
The execution objective, final rescore and optional affinity estimate retain
different identities. A finite energy in physical units is not calibrated
affinity. Any intraligand correction must use the same reference-subtraction
convention; interfacial residual corrections must not silently redefine U_L.
[WS03/#22](https://github.com/eightmm/FerrumDock/pull/22) and
[WS17/#36](https://github.com/eightmm/FerrumDock/pull/36) own result/reference
identity and comparable finalization.

### Polar/nonpolar reference and fast-path boundary

Start with a direct CPU FP64 generalized-Born reference, compared against an
independent pinned implementation and selected Poisson–Boltzmann calculations.
Before coding, freeze one functional form, radii/descreening/neck parameters,
charge family, hydrogen convention, exclusion rules and supported elements.
The published nucleic-acid extension of GB-neck2 is a candidate for a
protein/NA-aware parameter bundle. OBC2 is a numerical oracle only for matching
OBC2 equations, parameters and conventions; selecting GB-neck2 requires an
independent matching GB-neck2 implementation. OBC2/GB-neck2 and GB/PB
comparisons measure model differences, not implementation parity. Generic
protein parameters do not establish RNA/DNA coverage.
A model-specific radius is distinct from a LJ radius or Vina XS radius.
Use published parameters without running a new fitting project. Import/reuse
rights and exact implementation/table provenance remain required.

GB polar self terms and solvent-mediated pair terms do not automatically use
the gas-phase 1–2/1–3 exclusions or 1–4 scaling. Pin the chosen model's separate
rules and test them. For example, deleting all bonded-pair contributions from
a full GB sum because the mechanical evaluator excludes those pairs changes
the solvent model.

R is rigid, but its effective Born radii and exposed area in R+L change when
the ligand moves or buries receptor atoms. Include that response and its
derivatives; caching the isolated receptor term is valid, freezing all
complex-state receptor radii is an explicit approximation. Recompute
pose-dependent burial for both partners and the isolated flexible ligand.
GB/SA is generally many-body and not representable by one additive receptor
scalar grid.

For the first reference, prefer the full selected receptor/assembly and a
declared nonperiodic boundary. A pocket crop alters electrostatic fields and
solvent exposure: any later crop/embedding or long-range truncation requires
its own boundary model, convergence test and cache identity. Cutoffs, switching,
soft cores and radius floors must be part of the scalar and its derivative,
not unrelated numerical patches. Severe clashes remain invalid even when
softening yields finite values.

A differentiable burial/occupancy surrogate or frozen-radius grid may follow
only as a separately identified approximation, tested for component, gradient
and ranking error against the reference. PB is an independent continuum
comparison, not experimental ground truth or automatically the hot-loop
implementation. Optional external tools generate pinned oracle fixtures;
native prepared evaluation stays Python-free. [WS08/#27](https://github.com/eightmm/FerrumDock/pull/27)
owns computation-only acceleration after the objective is frozen.

### Salt, retained water and metal policy

| State | Initial contract and boundary |
| --- | --- |
| Bulk electrolyte | Declare solvent model, solute/solvent dielectric, temperature in K, ionic-strength/concentration units and supported salt convention. A supported salt correction must match the chosen GB/PB model. Do not reinterpret the old hardcoded screening coefficient as measured salt conditions or silently support multivalent electrolytes with a monovalent approximation. |
| Protonation | Declare the prepared microstate and, when supplied, preparation pH and method. pH is not an independent energy correction; coupled protonation/state populations require a later model. |
| Retained water | Explicit IDs, O/H or supported orientation convention, radii/charges and fixed membership in R and R+L. Define how these waters participate in the low-dielectric cavity, solvent-excluded volume and pair exclusions, consistently with the reference. An observed O position alone does not establish directional H-bond geometry. |
| Water bridges/displacement | J14 is a conditional interaction diagnostic/correction, not a water chemical potential. Initial support fixes membership; removing or adding waters and comparing raw scores requires a separate hydration/state model and remains deferred. |
| Site ions / Mg | Explicit identity, charge model, radii/LJ, supported hydration/coordination state and retained shell, distinct from bulk salt and the covalent graph. Mg2+ cannot enter the existing signed-unit ChargeGroup or generic MetD attraction. Inner-sphere binding and dehydration require a validated special model; otherwise Unsupported. |
| Ion exchange | Fixed retained ions have the same membership in isolated R and complex. Counterion release, ion-count changes and binding populations are outside this first profile; no arbitrary neutralization or silent deletion. |

Salt screening cannot replace site-specific coordination or ion dehydration.
Continuum agreement alone does not establish multivalent-ion accuracy.
Any optional explicit solvent/ion treatment must document how it combines
with continuum polarization; it is not automatically valid to add atom
contacts on top of a bulk-solvent score.

### Gradients, provenance and implementation gates

The gradient belongs to the exact reported scalar. Differentiate effective
radii, burial/SASA, switches, group geometry and any reconstructed H geometry
into every affected ligand atom before the existing SE(3)/torsion projection.
Frozen receptor coordinates do not remove the ligand derivative of receptor
burial. Non-smooth surfaces or a model with only energy support remain
score-only until a justified differentiable version passes minimization gates.
Neighbor-list rebuilds must preserve continuity and conservatively include
all contributors to the chosen model.

Cache immutable topology/parameters, the isolated rigid receptor energy and
safe geometry-independent factors. Per-pose radii, surfaces and reference-
dependent energies cannot be reused as if they were receptor constants.
Scientific identity includes graph/polymer links, source map, selected receptor-
coordinate and reference-ligand-coordinate digests, charge/radius family and
versions, H/protonation/tautomer state, feature rules, retained
water/ion state, solvent/salt/temperature/dielectrics, full receptor or crop
boundary, model coefficients/cutoffs, ligand reference state, precision and
implementation/artifact hashes.

| Increment | Owner and completion gate |
| --- | --- |
| Prepared chemical contract | #30: authoritative protein/RNA/DNA/mixed graphs and complete selected charge/radius/H coverage; unsupported inputs rejected. No runtime capability from document approval alone. |
| CPU solvent reference | #28/#39 follow-up: direct components, fixed-state subtraction, independent oracle and analytic/finite-difference gradients on small fixtures. Keep the current #39 S0 increment narrow. |
| Score-only integration | #22: explicit profile, environment and reference identity; component trace, preflight and cache invalidation. No implicit fallback to existing S1. |
| Minimize and search | #22/#29/#23/#36: complete Cartesian/projected derivatives, shared reference across seeds, valid finalization and actual work accounting. A score-only oracle cannot masquerade as search support. |
| Acceleration/device | #27/#21/#24: exact first, bounded approximations separately named; CPU/device components and derivatives plus measured quality/time. No GPU claim from a CPU reference. |
| Scientific support | #31: chemistry-specific evidence and limitations for each advertised protein/RNA/DNA/mixed subset; numerical correctness alone is insufficient. |

### Primary references and their intended use

- [APBS binding-energy cycle](https://apbs.readthedocs.io/en/latest/using/examples/binding-energies.html):
  consistent complex-minus-partners solvation and matching Coulomb dielectric.
- [OpenMM GBSAOBCForce theory](https://docs.openmm.org/latest/userguide/theory/02_standard_forces.html#gbsaobcforce):
  explicit self/pair GB and surface approximation as an independently checkable
  formula reference; pin the actual version used for future oracle artifacts.
- [Nguyen et al., 2015, doi:10.1021/acs.jctc.5b00271](https://pmc.ncbi.nlm.nih.gov/articles/PMC4805114/):
  nucleic-acid/protein GB-neck2 parameter compatibility and limits. Published
  results do not establish FerrumDock ligand-docking accuracy.
- [Sun and Chen, 2019, doi:10.1016/j.bpj.2018.12.006](https://pmc.ncbi.nlm.nih.gov/articles/PMC6350036/):
  ion hydration/dehydration and site-specific versus diffuse ion effects;
  motivation for explicit Mg gates, not an instruction to implement that model.

This update changes this plan only. All fixtures, parameter selection,
numerical comparisons, runtime integration and scientific gates above are
future work; no code/test/benchmark result is claimed.
