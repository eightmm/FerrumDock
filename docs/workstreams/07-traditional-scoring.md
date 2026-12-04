# WS07 [P1] — Complete traditional Vina/Vinardo and AD4 molecular scoring parity

Status: Draft implementation plan; no implementation or new test execution. Baseline: [209ee5d6](https://github.com/eightmm/FerrumDock/commit/209ee5d68b2d9070f3c08c3178e1e1556114f59d), inspected 2026-12-02. Scope: H01–H12. Dependencies: 01 baseline; 03 common scorer dispatch; 11 prepared graph/type/charge evidence; 02 validated device math before GPU; 08 computation-only optimization afterward; 12 comparator evidence.

## Current state and scope

Vina/Vinardo analytic FP64 direct and CPU grid + CUDA grid/local optimization already work; FD-003.04 has four crystal-pose comparisons, Vinardo convergence and cutoff quantization evidence, but lacks full upstream per-term/gradient/exclusion parity and upstream spline-table mode. fd-scoring/src/oracle.rs exists; extend it instead of creating a second reference framework. The historical comparison against PyPI Vina 1.2.7 is limited to four complexes. AD4 pair evaluator, CPU FP64 Ad4ReceptorGrid and strict AutoGrid map importer (ad4_map.rs) are already implemented; ad4.rs is a radial reference with angular factor 1 and documented omissions. Do not redo pair/grid/map parsing; verify actual upstream semantics and wire the molecular objective.

Preserve two lanes: traditional Vina/Vinardo/AD4 with their pinned type labels/parameters/typing/energy convention, and independent FerrumScore (WS09). Do not replace AD/XS with RDKit feature approximation in traditional modes. RDKit/Meeko preparation remains optional and may supply explicitly validated upstream-compatible types.

## Vina/Vinardo increments

| Task | Increment |
| --- | --- |
| H01 | Pin upstream executable/source commit and actual prep/typing policy. Export independent expected labels, radii, donor/acceptor/hydrophobe flags, H/graph mapping, and unsupported states. Test atoms including amide/amine/aromatic N, polar H, halogens and supported metals. No silent type substitution. |
| H02 | Instrument/pin reference per-term pair and complex energies (Gaussian, repulsion, hydrophobic, H-bond, cutoff/curl handling where applicable). Compare exact input and parameters; distinguish analytic vs table semantics. |
| H03 | Differential intra-pair membership and exclusions (bond distance, mobility/rigid groups, topology) including nested torsions. Report missing/extra pairs, not only total residual. |
| H04 | Compare Cartesian gradients and projected fixed-chart derivatives to independent expected data and finite differences away from kinks, with boundary status and precision policy. |
| H05 | If upstream-compatible table/spline evaluation is necessary, implement as a versioned numerical mode with the exact reference construction/interpolation/cutoff and consistent derivatives; preserve analytic mode and defaults. Do not conflate arbitrary LUT approximation (08) with upstream parity. |
| H06 | Reconcile search objective vs reported binding score, intra reference, torsional correction, direct/grid and final refinement. Use score-complex and docking fixtures with the same reporting settings. |

## AD4 increments

| Task | Increment |
| --- | --- |
| H07 | Pin AutoDock 4.2.6, AutoGrid and AutoDock-GPU versions, parameter file hash, preparation/charge method, map geometry and supported type set. Real independent AutoGrid maps + exact map node/interpolation/gradient, electrostatic q and desolvation abs(q) factors, header/digest/order/mismatch checks. Existing map reader does not establish physical correctness. |
| H08 | Build AD4 molecular objective on existing PreparedMolecule/pose chart with upstream inter/intra pair membership, smoothing, angular convention, term-specific range, 1-4/exclusions, ligand torsions, unbound/reference-state definition. Separate physical component scores from search penalties and final reporting. Imported maps first; use CPU reference for local solve and scoring. Reject absent charges/types/maps or unsupported chemistry. |
| H09 | After CPU parity, explicit AD4-specific device map/charge/pair ABI with cuda-oxide, checked type->channel mapping, energy and gradient projection, separate profile capability and cache key. Reuse shared geometry/local solver. Do not reinterpret XS IDs. Validate CPU/device on matched inputs. |
| H10 | Native GPU map generator only after imported-map path works; reproduce pinned AutoGrid construction, smoothing and directional rules rather than extrapolate radial pair reference. Compare per node/term; 08 may optimize construction independently. |
| H11 | Integrate AD4 CPU then CUDA dock/screen using WS03; start with MC and validated BFGS/L-BFGS. Profile-specific score units, temperature, penalty and optimizer config; do not silently reuse Vina weights or defaults. |
| H12 | With WS04 LGA and validated AD4, compare LGA+selected solver against LGA+AD4-specific ADADELTA with the same scorer/budget, then pinned AutoDock-GPU as external comparator. No claim FerrumDock LGA exactly reproduces it. No full cross-product or raw Vina/AD4 energy comparison. |

### Ownership and references

Primary fd-chem/src/typing.rs and preparation policy fixtures with WS11; fd-scoring/src/{profiles,oracle,ad4,ad4_grid,ad4_map,molecular,reporting}.rs; fd-scoring/tests/{profile_oracle,scoring_differential_oracle,ad4_grid,ad4_custom_rescore,custom_and_ad4_map}.rs; existing docs/ad4-scoring-parity.md, chemistry-and-scoring.md and compatibility-and-validation.md. 03 owns shared runtime interface/manifest first; 02 and 05 own device parity and layout first; agree distinct AD4 kernel/module changes with 08/09/10. WS07 owns scientific semantics, not performance tuning. Preserve reference source licensing and provenance; do not copy code blindly.

## Acceptance

- Independent pinned upstream fixtures exist for supported input subset and per-atom/per-pair/per-term, map and derivative comparisons; documented differences with numerical tolerance justification. Same traditional profiles and output/status with new modes unselected.
- AD4 imported maps cannot be used with mismatched type, charge convention, geometry or receptor; malformed maps fail before launch. Test cutoff/interpolation faces, signs, unbound/reference, torsion counts, rigid and nested-torsion ligands, unsupported chemistry.
- CPU end-to-end AD4 score/minimize/dock regression before GPU integration; actual supported GPU tests, source/PTX/ABI and status parity before GPU capability advertised. No unimplemented direct refinement or silent fallback.
- Representative held-out redocking/screening: symmetry-aware top-k, validity, ranking/enrichment where relevant, actual effort and full wall time including preparation/map generation; report all failures, unsupported cases, distinct score/report conventions and exact comparator flags. No default change before reviewed evidence. Native AD4 grid generation is not prerequisite for an imported-map supported subset.

## Review rule

Use existing FD/CR identifiers, recheck current main and active PRs before coding; no merge or default change is authorized by this design. Tests above are planned, not executed. This document-only PR changes only its own file. See [WS01 coordination #20](https://github.com/eightmm/FerrumDock/pull/20) and [WS03 common runtime #22](https://github.com/eightmm/FerrumDock/pull/22) for shared file ownership.
