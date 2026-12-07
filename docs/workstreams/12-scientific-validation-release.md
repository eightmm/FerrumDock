# WS12 [P2] — Build representative scientific benchmark and reproducible supported release

Status: Draft implementation plan; no implementation or new test execution. Baseline: [209ee5d6](https://github.com/eightmm/FerrumDock/commit/209ee5d68b2d9070f3c08c3178e1e1556114f59d), inspected 2026-12-02. Scope: O01–O08 / P01–P10. Dependencies: 01 baseline; reusable benchmark protocol now, measured gates depend on each implemented capability in 02–11; owner decisions for defaults and release.

## Existing evidence

benchmarks/fd008_upstream_comparison.md: 86 runs on four prepared complexes incl PyPI vina 1.2.7. fd009_optimizer_report.md: four complexes, three seeds, retained-graph symmetry RMSD/history sweep; no optimizer promotion. fd010_screening_report.md: 12-task workload and cache data. cr08_rust_vs_cpp_report.md: 48 paired host-MC configurations and supplementary unmatched resident timings, parity not yet closed. Wave N 5-task resident screen timing is single seed. compare_engines.py already orchestrates prepared latency runs; pareto_protocol.py summarizes recorded paired comparisons, does not execute engines. Actual broad GNINA/Uni-Dock/AutoDock-GPU/Vina-GPU comparisons and physical multi-GPU scaling remain open. At the 2026-12-02 baseline, no project LICENSE had been committed, D-015/Q-019 was outstanding, and `publish = false`. FerrumDock adopted Apache-2.0 for its own code on 2026-12-07. [D-015](../open-decisions.md#d-015--q-019-resolution) Do not repeat four-case runs as a new independent result or claim benchmark plans are measured.

## O — Benchmark implementation

| Task | Increment |
| --- | --- |
| O01 | Extend Vina pinned comparison to representative prepared and end-to-end redocking, using exact score/profile, inputs, box, seeds, CPU threads, grid/refinement and actual work where available. Do not assume identical exhaustiveness semantics. |
| O02 | Execute pinned GNINA classical-only comparison (disable CNN explicitly, record exact command and settings, distinguish CPU/GPU paths). |
| O03 | Uni-Dock same-receptor many-ligand and paired-receptor batch comparisons, warm/cold cache and actual end-to-end throughput, all preparation/output included. |
| O04 | AutoDock-GPU with actual AD4 maps and LGA/local-search configuration after WS07/04; compare scientifically compatible preparation and reporting; disclose distinct search work semantics. |
| O05 | Vina-GPU comparison with pinned implementation/device/toolchain and supported scoring/search settings, disclose algorithm and prep differences. |
| O06 | FerrumScore F0/F1/S0/S1/S2 fixed pose-pool ranking, local minimize and independent full docking, separately assess sampling, scoring/ranking, validity, interaction recovery and virtual screening. No parameter tuning on holdout. |
| O07 | CR-08 paired Rust/C++ comparison at identical starts/grid/precision/actual work, then comparable quality/time and runtime settings; resident MC archive/RNG/launch changes are separate experiments. |
| O08 | Actual 1/2/4 physical GPU scaling, fixed workload and scaled work, per-device tasks/bytes/idle/cache, preparation and I/O bottlenecks, quality and failures. If hardware unavailable mark blocked, not simulated success. |

Use existing benchmarks/compare_engines.py and pareto_protocol.py, FD-009/CR-08 examples and versioned manifests; add executable workload adapters only for missing modes. Preserve old reports. Proposed representative sequence: 4 existing smoke complexes; frozen 12–24 development subset across ligand size/torsions/receptor complexity; independent 48–64 confirmation complexes and 5 paired seeds initially, then wider Astex/PoseBusters/PLINDER as appropriate. These sizes are reviewable design choices, not statistically guaranteed adequacy. Use licensed/available datasets; record selection and exclusions before outcomes. CASF for scoring/ranking/docking/screening as applicable; DUD-E and LIT-PCBA for virtual screening only with justified protocol, active/decoy biases and target coverage. Do not download data without explicit workflow/config. Keep development/test split and protein/ligand family leakage controls; no native ligand coordinates leaked into search (disclosed holo box definition may use reference). Preserve exact vs capped symmetry provenance and fixed receptor-frame heavy RMSD; independent chemical validity/PoseBusters checks.

### Scientific protocol

Compare (1) fixed actual evaluation budget when comparable, (2) fixed wall-time quality and (3) matched-quality runtime, using predeclared paired task/seed/repeat units. Distinguish joint/energy-only/gradient and unknown work per WS04; externally unmatched counts remain unknown. Both-engine-success runtime ratios are conditional; report candidate-only/baseline-only/neither successes and failed/timeouts in denominator. Record top-1/top-k <=2 A, score and best-of-K separately, feasibility/validity, coverage/diversity, confidence intervals via paired target-level resampling or equivalent, per-target distributions and severe regressions. For screening use target-level enrichment/ranking metrics, not raw energies across different profiles. All runs, failures, unsupported cases, manifests and logs retained. Report warm-up and synchronization, exact source/build/driver/device/kernel artifact/weights/config hashes, prep/box, actual stage wall and kernel times, memory, throughput/latency and resource counts. Do not equate kernel time with end-to-end speed. Predeclare practical/noninferiority thresholds before confirmation; do not treat inconclusive small sample as equivalence.

## P — Release and maintenance

| Task | Increment |
| --- | --- |
| P01 | FerrumDock adopted Apache-2.0 for its own code on 2026-12-07. Complete the remaining FD-013 release gates and preserve `publish = false` until approved. [D-015](../open-decisions.md#d-015--q-019-resolution) · [Release checklist](../release-checklist.md) |
| P02 | Reproducible Rust PTX build: pinned isolated toolchain/source/dependencies and flags, generated artifact hashes, checked ABI, exact loaded module identity, clean build instructions. Root offline CPU build independent; no hand-edited PTX or unverifiable kernel. Keep C++ fallback explicit until CR-08 approval. |
| P03 | Supported GPU/driver/PTX ISA/platform matrix from actual tested configurations, capability/version checks and explicit unsupported errors. Avoid implicit driver upgrade; distinguish recorded Blackwell hardware from wider unverified support. |
| P04 | Reproducible Linux CLI binary/archive, checksums, source/notice and clean install/smoke on CPU-only and supported GPU environments without CUDA toolkit when using bundled PTX; no implicit dependency install. |
| P05 | Optional container with separate pinned preparation environment and GPU runtime instructions; verify clean run, permissions and artifact provenance. Do not require container/Python for prepared-only core. |
| P06 | Consolidated config/CLI defaults and versioned capability docs using WS03; explicit resolved request provenance, profile/search/backend/optimizer combinations and validation. No duplicate configuration engine. |
| P07 | Schema version/read compatibility for prepared inputs, manifests, scores, journal/checkpoints and cache; migrations and unknown versions explicit, verified artifacts and safe failure. Coordinate WS03/04/11; no unsupported resume claim. |
| P08 | Actionable user-facing diagnostics for invalid chemistry/config, unavailable device, OOM, failed/partial/local budget, interrupted or incompatible artifacts; preserve exit semantics and complete task accounting. |
| P09 | Examples and docs reflect actual supported CLI/API paths; reproducible preparation/score/dock/screen workflows and limitations, benchmark reproduction, troubleshooting. WS01 owns shared documentation reconciliation. |
| P10 | Separate supported-release review: required correctness, actual CPU/GPU evidence for advertised paths, license/packaging, clean install, versioned artifacts, rollback and supported scope. Do not block a narrow classical release on optional FerrumScore/AD4-native/AI/extra GPU research; do not advertise unfinished paths. |

Ownership: benchmarks/, existing example harnesses and benchmark-policy workflow, release/build packaging and notices; WS01 owns shared CI/docs integration and status evidence, WS02 default cutover gate, WS03/04/11 effective config/ledger/schema. Do not change scientific algorithms in benchmark-only PR. Coordinate fixture/data use and owner permission.

## Acceptance

- Comparator policy tests validate missing/malformed/mismatched units, duplicate IDs, unsupported profiles, exact source digest, symmetry approximation and all failure denominators. Run actual pinned engines before citing results; executable and version/argv logs included, no success from stub adapter.
- Paired frozen workload and complete raw artifacts plus summary; representative quality/time Pareto results and uncertainty, independent validity and exact hardware/precision/effort provenance. No claimed external or multi-GPU superiority from historical four-complex/one-device data.
- CPU full CI and actual device validation for every advertised supported combination, reproducible artifact hashes and clean installation. Applicable notices and source redistribution verified, no automatic publication or default change. Blocked requirements explicitly reported; optional research remains labeled experimental/deferred.

## Review rule

Use existing FD/CR identifiers, recheck current main and active PRs before coding; no merge or default change is authorized by this design. Tests above are planned, not executed. This document-only PR changes only its own file. See [WS01 coordination #20](https://github.com/eightmm/FerrumDock/pull/20) and [WS03 common runtime #22](https://github.com/eightmm/FerrumDock/pull/22) for shared file ownership.

## Wave O follow-up and additional experimental controls

Main 25590a9f adds multi-seed CLI and homogeneous batching; benchmark these existing capabilities before more optimization. Record per-seed single vs packed equivalence, actual launch count, shared grid/preparation, per-seed results and group wall/peak memory; separately report fixed per-seed work versus fixed total ensemble effort. A per-seed Vina-form reported score subtracts that run's best intra energy, so use common declared score/reference for pooled ranking (#32), not best reported score across independently referenced runs without qualification. Do not mistake attributed group timing share for individual latency. Include strict final pose validity and post-refinement clustering (#36), exact vs bounded archive coverage (#34), CPU fast-path/fragment-tree equivalence and profiling (#33/#35). Optional anchored/constraint and staged-search profiles (#37/#38) use a separate declared benchmark with no hidden crystal guidance and complete failed/filtered counts. Preserve same five-arm primary search experiment, add only measured isolated ablations and frozen confirmation; no new Cartesian-product sweep. Latest CI at 25590a9f was in progress when inspected; no updated pass count or GPU result is established by this document.

<!-- ferrumdock-na-solvation-contract-v1 -->
## Follow-up evidence gates: RNA/DNA and solvation — 2026-12-03

These are prospective acceptance criteria for
[WS09/#28](https://github.com/eightmm/FerrumDock/pull/28)'s solvent-aware profile
and [WS11/#30](https://github.com/eightmm/FerrumDock/pull/30)'s preparation
extension. They do not establish support from atom notation alone. Start with
small existing/synthetic fixtures; do not activate dataset acquisition,
bulk decoys, fitting, MD campaigns or #40. The wider benchmark designs above
remain subject to #20's current priority and data-work deferral.

Use main
[e0e35952](https://github.com/eightmm/FerrumDock/commit/e0e359527fc83a95e00cde09428135e596ae837d)
as this audit anchor and refresh it before implementation. Record raw inputs,
authoritative topology/map, protonation/H state, partial charges, solvent radii/
descreening parameters, LJ parameters, profile and implementation hashes,
environment/boundary, retained waters/ions and common ligand reference.

### Small independent correctness fixtures

| Fixture | Required evidence |
| --- | --- |
| RNA/DNA nucleotide pair and A/C/G/U/T bases | Independently correct links, 2-prime OH distinction, H/charge state, donor/acceptor and fused-ring features; stable source/output atom map. |
| Phosphodiester, alternative 3-prime/5-prime termini, chain break | Declared total charge and normalized groups, no resonance double counting or invented links; correct unknown/unsupported handling. |
| Rigid protein, RNA, DNA and mixed receptor | One graph/evaluator with complete selected parameter coverage; same-role composition metadata and all retained components preserved. |
| Charged sphere/Born limit | Correct single-ion self energy, q-squared scaling, dielectric sign and unit conversion for the declared model, independently computed. |
| Equal dielectric, zero salt | Vanishing polar reaction-field energy under the selected reference convention. Do not extend that assertion to unsupported finite-salt variants. |
| Increasing partner separation | Interaction and binding-solvation deltas approach zero; fixed-reference ligand conformational strain may remain. Component subtraction must be stable enough to resolve the small residual. |
| Neutral cavity burying a charge | Polar desolvation response including changed receptor effective radii; compare with the specified independent model. |
| Nonpolar surface burial | Declared surface/probe/radius convention and sign, no mistaken per-molecule constant, no duplicated hydrophobic reward. |
| Flexible ligand/reference identity | Binding-solvation plus aqueous-strain algebra recombines exactly; one frozen reference per ligand identity/microstate across seeds, signed relative conformational energy without zero clamping, no extra isolated-ligand term. |
| Retained water/site-ion state | Identical membership and boundary conventions in R and R+L; supplied orientation/shell provenance, explicit refusal of unsupported occupancy/coordination. |
| Invalid chemistry/parameters | Unknown H/charge/radius, unsupported modifications, Na/NA confusion or generic Mg attraction fail before scoring; no silent atom dropping or zero contribution. |
| Cartesian/SE(3)/torsion differences | Full derivative through Born radii, surface/burial and geometry, including receptor response to ligand motion; step-size sweep near contacts, cutoffs and supported regularization. |
| Rigid transform/permutation | Scalar invariance and gradient equivariance, stable mapping and chemically equivalent charge-group representations. |
| Environment/cache changes | Salt, temperature, dielectric, charge/radius family, H/water/ion state, boundary and reference changes invalidate dependent artifacts. |
| Existing profiles | Unselected solvent extension leaves F0/F1/S0/S1 and traditional score/default behavior unchanged. |

Separate **implementation parity** from **model adequacy**. A pinned independent
GB implementation must use the same functional form, parameter values,
exceptions, units, boundary and H treatment; compare component values and
gradients with declared tolerances. GB versus PB differences are model error,
not bitwise parity. PB reference calculations need documented surface/radii,
dielectric/salt assumptions, domain/boundary and grid/focusing convergence;
matched complex/partner/reference discretization must control cancellation
of large self energies.

Use selected salt scans only after the chosen model supports those conditions.
Compare to the defined continuum reference and record signs/components;
there is no blanket requirement that every total docking score vary
monotonically with salt. A PB match does not validate Mg dehydration,
specific ion coordination, counterion release or variable-water populations.

### Promotion by operation and biological subset

1. Validate preparation and parameter completeness independently of importer
   acceptance. Modified bases, terminal states and ions are explicit subsets.
2. Validate direct CPU energy/components and Cartesian gradients, then projected
   derivatives and local minimization under the same scalar.
3. Validate search/finalization and comparable multi-seed reference state
   through #22/#23/#32/#36; distinguish sampling, pose ranking and validity.
4. Validate exact acceleration and actual GPU components/gradients with artifact
   provenance. Any surrogate needs separately reported component, gradient,
   ranking and quality/time error against the direct reference.
5. Before a biological support claim, add separately scoped representative
   protein-, RNA-, DNA- and mixed-receptor evidence as applicable. Tiny
   synthetic tests establish contracts, not general docking quality.

Later scientific validation should cover charged/phosphate-rich versus
less-charged pockets, exposed versus buried polar contacts, base stacking and
groove/other binding modes as relevant, and the declared water/ion subset.
Report unsupported/failed cases in the denominator, top-1/top-k and validity,
reference/profile identity, strain/components, per-target uncertainty and
fixed-effort then matched-quality/time comparisons. Do not infer new support
from four existing protein smoke cases or a GB literature benchmark.
Receptor flexibility, absolute affinity and water/ion exchange remain outside
the initial claim.

### Primary reference methods

- [APBS solvation examples](https://apbs.readthedocs.io/en/stable/using/examples/solvation-energies.html)
  provide Born-limit and electrostatic reference/convergence guidance.
- [APBS binding cycle](https://apbs.readthedocs.io/en/latest/using/examples/binding-energies.html)
  defines the solvent and Coulomb subtraction convention.
- [APBS protein–RNA salt-linkage example](https://apbs.readthedocs.io/en/latest/using/examples/salt-linkage.html)
  motivates scoped salt validation and mean-field limits.
- [NA/protein GB-neck2 study](https://pmc.ncbi.nlm.nih.gov/articles/PMC4805114/)
  motivates parameter coverage and model-specific validation, not a FerrumDock
  accuracy claim.

This change specifies future checks only. No new test run, parameter
validation, preparation result, PB/GB calculation, dataset or GPU evidence is
claimed.

<!-- ferrumdock-three-policy-comparison-v1 -->
## Internal MC/LGA/CSA comparison acceptance — 2026-12-03

This is the internal FD-007/009 companion to O01–O08, to be implemented through
the existing FD-009/comparator infrastructure. It depends on
[WS04/#23](https://github.com/eightmm/FerrumDock/pull/23)'s common dispatch,
immutable initial-pose cohort and exact work ledger, and
[WS10/#29](https://github.com/eightmm/FerrumDock/pull/29)'s one selected L*.
WS12 owns the executable adapter, artifact validator and paired report;
WS04 owns algorithm execution. Do not create a second runner or reimplement
search in the reporting tool.

One versioned configuration must declare MC, LGA and CSA using that same L*
and produce complete records in the existing manifest/report system.
Include, at minimum:

- Experiment/arm/task/seed/repeat identity, actual strategy ID/version and
  full resolved policy configuration; exact source/build/kernel provenance.
- Prepared-input/box/frame identity and common ordered start-cohort digest;
  scorer, grid, precision/backend, local method/history/scaling/cap and
  final archive/ranking/refinement identity.
- Requested caps and measured energy-only/joint/gradient work by stage;
  reservation, conservative charge, unknown work, unused budget and every
  initialization/failed attempt separately.
- Terminal status, actual candidate/pose artifacts and source mapping,
  symmetry/validity/top-1/top-k/diversity measurements, and timing boundaries
  including setup, bank/archive work, transfers and output.

Validation must reject missing or duplicate planned rows, strategy fallback,
mismatched invariant scientific settings/cohorts and fabricated results.
Retain explicitly recorded unsupported/failed/no-pose rows in denominators;
they do not count as a successfully executed policy. Unknown-work rows
cannot support an exact matched-work claim, but remain visible in status
and separately qualified timing/quality summaries. Equal requested caps
must not be reported as equal actual consumption without checking counters.

Completion requires a documented executable invocation, real molecular CPU
smoke records for all three policies, validation tests for malformed/missing/
mismatched artifacts, and the raw records plus a paired summary. CUDA claims
require the corresponding actual device records. Smoke completion establishes
runnability, not representative superiority or a default change.

Preserve the five-arm limit and S3 selection order: compare all three global
policies during development, then only MC and the selected new challenger
on untouched confirmation data. The local L* selection, shared cohort and
first LGA all-offspring rate are frozen before this comparison. Larger
benchmark/data acquisition remains separately scoped; no new dataset, fitting
or measurement is claimed by this documentation update.
