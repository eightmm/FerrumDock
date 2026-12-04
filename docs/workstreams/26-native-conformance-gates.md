# WS26 — Cross-operation scientific conformance and fail-closed CUDA qualification

Baseline: [6d4ee052](https://github.com/eightmm/FerrumDock/commit/6d4ee0527a40e3cee54745dfa48d3e7897ee0dfd), 2026-12-04.
Status: Draft implementation and acceptance specification. No tests executed in this PR.
Purpose: prevent independently implemented scoring, minimization, search, refinement and screen paths from silently disagreeing. This is a cross-workstream test/evidence consumer, not a second executor, scorer or capability resolver.

## Existing evidence and gaps

- O18 release checklist records 660 CPU release tests, 52 ignored, and real one-device Blackwell tests (118 CUDA, 9 real-PDB dock, 4 screen, 1 ensemble). The 2-device test was skipped. Main reference CI has a successful run; broader post-Rust-cutover numerical and hardware gates are still open.
- main.rs advertises CPU AD4 direct/grid score and partial S0/S1 direct score, while dock/screen only accept Vina/Vinardo; CUDA final direct refinement currently runs on CPU. README and older plans lag actual CLI/source. Do not infer support from a module name, parser flag, library-only kernel or skipped test.
- #21 numerical parity and #42/#25 lifetime safety, #22/#46 common capability/API, #23/#49 accounting, #26/#47 AD4, #28/#48 FerrumScore, #36 finalization, #44 ensemble and #31 representative science each own implementation. WS26 owns executable cross-operation acceptance rows and release eligibility records, not their internals.

## C26-01 — Machine-readable conformance cases

Define a versioned case manifest in existing fixtures/benchmarks test infrastructure, with a stable case id, operation, exact profile/formula/parameter/environment digest, prepared inputs and atom mapping, pose/start cohort, score/reference/precision, optimizer/search/mode, expected support state, tolerance policy id and required execution lane. Use existing test harnesses and capability resolver; do not build an alternative config engine.

Record actual binary SHA, source SHA, PTX digest and device identity/driver, requested vs observed backend/mapping/precision, component energies, Cartesian/projected gradient references when applicable, attempted E/G and terminal statuses, coordinate/atom-map identities, artifact hashes and independent validity. Test-only synthetic and existing authorized fixture input. Expected support states: supported, experimental, unsupported, pending hardware. Unsupported rows assert error before work; pending hardware is not pass.

A result matrix is keyed by source/artifact/case identity, never inferred from test count. Distinguish exact within-backend determinism and cross-precision tolerance; declare scale/units and near-zero absolute floor, NaN rejection, score-reference identity and cutoff-boundary behavior. Set justified per-term tolerances from independent reference fixtures before confirmation; don't widen after a failure without recorded rationale and rerun. No equality claim across different objectives.

## C26-02 — Operation invariants

Implement representative positive and negative cases across the same resolved request and prepared molecule:

| Gate | Required proof |
| --- | --- |
| Score-only | CPU FP64 direct/grid and supported CUDA direct/grid agree within declared model/precision tolerance with independent reference; all reported terms and penalties have explicit meaning; no optimizer work hidden in score call. |
| Minimize | Starting score equals score-only under identical objective; finite analytic/projected gradients, valid step/chart, observed evaluation cap; final pose re-evaluation matches returned score; nonconverged/failed states are explicit, no fabricated success. |
| Dock | Explicit starts and seed IDs; same evaluator/reference as minimize; all initialization/proposal/failed calls accounted; correct candidate identity, symmetry and rank; no hidden backend fallback. |
| Finalize | Re-evaluate every retained refined pose under common score/reference; post-refinement validity and clustering, no stale rank or duplicate ID; preserve before/after score identities; count refinement separately. |
| Screen | Singleton vs batch/packed/split same logical task work and result within promised invariance; different ligand/receptor/grid identities not conflated; deterministic manifest order and terminal status for every planned task. |
| Ensemble | 1x1 matches singleton; 2x2 pair identity and common ranking match independent pair outcomes; conformer/receptor permutations and chunk splits preserve logical seeds; failed/partial pair work retained; only supported modes run. |
| Research API | Same typed request/operation, scientific result and explicit unsupported failure as CLI, no CLI-specific duplicate evaluation semantics. |

Coverage is risk-based: Vina/opt00 CPU and CUDA as first end-to-end row; Vinardo, opt01, native direct and grid operations, host vs resident MC; add AD4, S0, complete S1 and solvent profiles only as their implementation lands. Add LGA/CSA resident after #49. Test profile-specific interactions independently (incl saturating/nonadditive terms, intraligand exclusions, AD4 maps, cutoff and solvation reference) rather than assume Vina tolerances apply. Preserve opt02/03 explicit support tests. Do not create a combinatorial benchmark.

## C26-03 — Safety and lane semantics

- CPU CI runs capability resolution, independent references, negative cases, fixture/schema/digest checks and mock fault injection. GPU-required lane uses actual device, verifies loaded bundled Rust PTX and observed GPU compute, synchronized event completion and nonzero device work. Explicit CUDA must not call CPU scoring/minimization paths except clearly declared CPU reference comparison or explicit host validation outside scientific operation.
- Add deterministic faults at allocation, H2D, launch, event, D2H, writer publication and interruption; check resource lease/quarantine (#25/#42) and exact-or-unknown work semantics (#49), no false success, partial artifact overwrite or credit leak. Unknown completion cannot pass matched-work parity.
- An opt-in live run must fail the required capability qualification if hardware is unavailable, a required case is ignored/skipped, artifact digest mismatches, or only a mock backend ran. Standard CPU-only CI may report GPU lane not-run; never relabel it green GPU qualification.
- Use actual supported fixtures/driver and existing test binaries/examples; extend .github/workflows/ci.yml or dedicated gated workflow only with #20/#31 approval of shared changes. No jobs automatically launched on unassigned hardware. Keep artifacts small or content-addressed; validate manifest completeness and hashes.

## C26-04 — Single source of advertised support

Generate a checked capability report from #46 resolver plus conformance evidence. Include operation/profile/mode/backend/search/optimizer, support tier, required flags, known limitations and evidence pointer. Status/help/README/release checklist should not overstate support (including post-#45 removed command and no external AI). A parser feature can be experimental even when tests pass; support promotion requires #31 evidence and owner approval. A planned row cannot claim implementation.

## Acceptance

- Representative cases above are actual executable tests, not only assertions in docs; deliberate mismatched scores, gradients, case IDs, skipped GPU-required rows, wrong PTX and silent CPU fallback are detected.
- Complete CPU report and single-device real report for the declared subset, plus required 2/4-GPU rows delegated to #25 and deployment qualification; missing hardware explicitly reported.
- Independent component/oracle and end-to-end reports tie to exact code/artifact hashes. Existing baseline behavior remains; no broad numerical parity or speed claim from isolated smoke tests.
- Each code PR adds its own tests; WS26 composes them into cross-operation promotion gates. No runtime reimplementation, external neural adapter, data fitting (#40) or new dataset acquisition. Coordinate #20/#31.
