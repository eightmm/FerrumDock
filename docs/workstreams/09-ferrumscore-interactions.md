# WS09 [P1] — Develop FerrumScore using EFF-Dock physical and PLIP-inspired interactions

Status: Draft implementation plan; no implementation or new test execution. Baseline: [209ee5d6](https://github.com/eightmm/FerrumDock/commit/209ee5d68b2d9070f3c08c3178e1e1556114f59d), inspected 2026-12-02. Scope: J01–J14. Dependencies: 01; 03 common molecular evaluator; 11 feature/topology export; 04 search/ledger; 02 and 05 before device port; 08 shared computation; 12 scoring evaluation.

## Current baseline and reference

FerrumDock custom.rs already implements ElementRadialProfile (F0, vdW overlap/attraction/quintic switch), ElementFeatureProfile (F1, radial hydrophobic and donor/acceptor booleans) and legacy XS/AD4-based CustomProfile. Retain all as reference and regression; no molecular/GPU custom scoring yet. Do not redo radial primitives or replace upstream Vina/Vinardo/AD4 atom types. No learned scoring or weight-fitting framework by default.

EFF-Dock main pinned at [bc77b3c1](https://github.com/eightmm/EFF-Dock/tree/bc77b3c126b1d383263bf5e5037ab99e0a3dbf87). Its diagnostic guidance separates physical, interaction and chemical constraints, includes element parameters and smooth compact switching, heavy-atom directional H-bond cones, site/fused-ring saturation, screened formal-charge groups, pi stacking, cation-pi, halogen and gated metal interactions. Polar-unsatisfied proxy is trace-only. These are design precedents, not a validated affinity potential or an instruction to copy EFF-Dock numerical parameters, formulas or implementation verbatim. Check reuse rights and provenance before copying. Use existing code for independent oracle fixtures if licensed; PLIP geometric classification is not itself a differentiable energy.

References at pinned SHA:
- [effff_v2.json](https://github.com/eightmm/EFF-Dock/blob/bc77b3c126b1d383263bf5e5037ab99e0a3dbf87/src/effdock/guidance/parameters/effff_v2.json), [physical.py](https://github.com/eightmm/EFF-Dock/blob/bc77b3c126b1d383263bf5e5037ab99e0a3dbf87/src/effdock/guidance/physical.py)
- [interaction_v1.json](https://github.com/eightmm/EFF-Dock/blob/bc77b3c126b1d383263bf5e5037ab99e0a3dbf87/src/effdock/guidance/parameters/interaction_v1.json), [interaction.py](https://github.com/eightmm/EFF-Dock/blob/bc77b3c126b1d383263bf5e5037ab99e0a3dbf87/src/effdock/guidance/interaction.py), [system.py](https://github.com/eightmm/EFF-Dock/blob/bc77b3c126b1d383263bf5e5037ab99e0a3dbf87/src/effdock/guidance/system.py)
- Existing tests/test_physical_energy.py, tests/test_interaction_energy.py and tests/test_interaction_extended.py are useful conceptual test cases.

## Minimal chemical representation

WS11 owns prepared graph/feature export; agree immutable atom ID, atomic number, bond graph/order, aromaticity, charge state, H policy, source map and feature provenance. Derive donor/acceptor, hydrophobe, ring membership, delocalized charge groups and C-X parent from RDKit SMARTS/FDef or validated explicit protein graph rules once during preparation. Unknown != false. Stable group/site IDs, no new universal atom-type alphabet or reinterpreted XS IDs; internal packed indices allowed. Receptor centers/normals/neighbor geometry cached; ligand geometry recomputed/differentiated from current coordinates. Bind feature and graph digest to score parameters and cache. No Python in prepared/native hot path.

## Term plan and staged profiles

| Task | Implemented concept (new FerrumScore only) |
| --- | --- |
| J01 | Pinned element radius/LJ parameter table by atomic number with documented source, units, support and hash. Reuse existing F0 element table where justified; unknown unsupported. |
| J02 | Smooth finite soft-core vdW repulsion/dispersion with declared mixing rule and analytic derivative; compare bounded contact potential alternatives only if needed. |
| J03 | Steric barrier for severe overlap, smooth compact support and gradient; calibrate relative to vdW repulsion to avoid double counting. |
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

First compare existing F0/F1 as reference, then one cumulative S0 (J01–05 physical), S1 (S0 + J06–09), S2 (S1 + J10–12); keep at most three new cumulative profiles, add J13/14 as separately supported special chemistry follow-ups. No per-term Cartesian-product sweep. Separate constraint/feasibility and empirical ranking; calibrate research score units, MC temperature, penalty and strain reference explicitly; not kcal/mol binding affinity unless justified. Record per-term diagnostics and active terms. Steric, LJ, hydrophobic, charge and H-bond overlaps require ablation; no assumption physically independent.

## Execution

CPU FP64 first: extend fd-scoring/src/custom.rs or a small dedicated custom molecular module, reuse existing objective/pose projection and stable graph; independent derivative and component fixtures. Fixed pose pool ranking first, local minimization second, global docking third. No new optimizer/geometry engine. WS03 integrates only supported profile capabilities; WS11 supplies atom/ring/group geometry and source identity. CPU direct/sparse reference before GPU. Port validated radial pair-additive terms to element/channel scalar grid when exact; direct sparse neighbor evaluation for directional/group/saturated terms. Saturation is nonadditive, so do not naively sum its energy in scalar grid; if factorable, precompute appropriate occupancy components and differentiate actual field. Fused CUDA Rust evaluation after 02/05 with checked ragged site indices, derivative propagation through normals/centers and immutable receptor features, shared search/workspace and artifact provenance. Compare each GPU term to FP64 reference. Keep new profile opt-in and separate cache identity. 08 owns generic scoring acceleration.

## Acceptance

- F0/F1 and traditional score regression unchanged when unselected. Per-term analytic/finite-difference gradients (all ligand atoms, projected SE(3)/torsions), rigid transform invariance/equivariance, permutation and valid mapping, group normalization, fused/duplicate contacts, cutoff and singular/degenerate geometry, unknown charge/H state, ring normal sign and halogen angle. Verify exact energy-gradient relation and finite values; no fake unsupported zero.
- Saturation, angular misalignment, charge signs, clashes and steric/torsion validity tested independently. Metal/water unsupported or explicit special status until fixtures; do not count trace-only as score.
- Real RDKit/prepared feature fixtures, independently confirmed atom/ring/group IDs, no crystal leakage; documented parameter/source hash and score units. Select and freeze weights on development set, no test-set tuning. Compare fixed pose pool ranking, local improvement and held-out docking under same search/optimizer and effort; top-k, validity, clash/interaction recovery, strain, enrichment where appropriate, uncertainty and all failures. PLIP-like diagnostics assess geometry, not proof of binding energy.
- Actual authorized GPU comparison and measured end-to-end speed/quality before advertising device capability. No Python runtime dependency, no neural framework, no default change or guarantee of superiority.

## Review rule

Use existing FD/CR identifiers, recheck current main and active PRs before coding; no merge or default change is authorized by this design. Tests above are planned, not executed. This document-only PR changes only its own file. See [WS01 coordination #20](https://github.com/eightmm/FerrumDock/pull/20) and [WS03 common runtime #22](https://github.com/eightmm/FerrumDock/pull/22) for shared file ownership.
