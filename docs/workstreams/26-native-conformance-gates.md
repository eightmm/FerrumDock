# WS26 — Cross-operation scientific conformance and fail-closed CUDA qualification

The original specification used [6d4ee052](https://github.com/eightmm/FerrumDock/commit/6d4ee0527a40e3cee54745dfa48d3e7897ee0dfd). Wave O25 implements the subset below against `bdf0db6` (2026-12-05, including WS21 native CUDA `score-complex`/`minimize` and [capability resolver](../../crates/fd-cli/src/capability.rs)). WS26 checks agreement between operations and consumes their evidence.

## Wave O25 implementation and qualification

Eight required CPU rows and three live single-GPU CUDA rows passed `--run --require-gpu` on `NVIDIA RTX PRO 6000 Blackwell Max-Q` (driver `13000`, CC `12.0`), achieving **live_gpu_qualified** on one device (cpu CI hosts without GPUs run the explicit `--allow-gpu-not-run` lane -> **cpu_only_not_gpu_qualified**). The C26 sections below describe the full acceptance target.

| Gate | Executable coverage in this increment |
| --- | --- |
| C26-01 | Eleven stable IDs bind an operation, profile, mode, backend, optimizer, lane and absolute tolerance. The gate hashes the release executable and the bundled PTX independently, checks the PTX manifest, then checks each row against that provenance. |
| C26-02 | Four `3ptb` CPU identity-pose rows cross Vina/Vinardo with direct/grid. They compare `score-complex` terms with the prepared fixed-chart objective used in local optimization, exercise a nonzero box penalty, and check the atom order, analytic gradients and the one-evaluation BFGS starting state. The rigid 1×1 case replays the ensemble's derived seed through singleton `dock` with the same effort. It checks candidate identity, original grid report and matched direct rank energy. The screen case checks two task IDs in manifest order, exact scores and evaluation counts at widths 1 and 2, with the wider CPU run using the prefetch and output workers. |
| C26-03 | Invalid CUDA ordinal (exit 1), unsupported CUDA docking combinations at the O25 baseline (exit 2), partial screen failure (exit 1) and no-clobber retry (exit 2) run in CPU CI. Successful task manifests are checked against the prepared-input and published artifact hashes. Live tests require bundled PTX provenance and positive device work for dock, packed screen and resident ensemble search. |
| C26-04 | Public status and dispatch checks cover build capability, the unprobed hardware state, the multi-device qualification gap, the removed external rescore command and unsupported scorer/backend combinations. The JSON and Markdown reports describe this tested subset. |

### Running the gate

Run from the repository root with the pinned Rust toolchain. The collector uses fresh temporary evidence files, captures a row only after its scientific assertions pass, and hashes the executable exercised by the Rust integration test. These commands write the reports to a caller-owned directory.

```sh
export PYTHONDONTWRITEBYTECODE=1
reports=$(mktemp -d)
python3 benchmarks/conformance_gate.py --run --allow-gpu-not-run --out "$reports/cpu.json"
python3 benchmarks/conformance_gate.py --input "$reports/cpu.json" --allow-gpu-not-run --out "$reports/cpu.md"
# On an assigned device, include every required CPU and live GPU row.
python3 benchmarks/conformance_gate.py --run --require-gpu --out "$reports/device.json"
```

The default validation lane requires live GPU evidence. The JSON input uses `schema_version: "fd-ws26-conformance-v1"`, `hardware_available` (true, false, or null for unprobed), and a `rows` array. Each row contains `row_id`, `operation`, `profile`, `objective_mode`, `backend`, `search_or_optimizer`, `status`, `expected_gate`, `artifact_digest`, `ptx_sha256`, `tolerances`, `observed_error` and `device_evaluated`. CPU rows use null PTX. A CPU-only CUDA placeholder records the expected bundle digest, `status: "not_run"`, null error and false device execution. A case missing from an imported matrix fails validation. Supplemental IDs prefixed with `optional-` may carry the optional gate. Required IDs and their policies are fixed in the validator.

`--input` revalidates supplied observations against the local executable (override with `--artifact PATH`) and the checked-in PTX. Use evidence from a trusted run. `--run` executes the Rust assertions and preserves the test process exit code. A failed suite, duplicate ID, missing case, digest mismatch, nonfinite or excessive error, or absent required device work rejects qualification. The JSON report retains individual errors and, on a successful live dock, the runtime's device and timing record. [Rust matrix](../../crates/fd-cli/tests/ws26_conformance.rs), [report generator](../../benchmarks/conformance_gate.py), [gate policy tests](../../benchmarks/tests/test_conformance_gate.py), [PTX manifest](../../kernels/rust-ptx/manifest.json)

### C26-02 CPU minimize and component evidence

The CPU matrix has 20 required rows. Seven minimize rows exercise Vina and Vinardo in direct and grid modes, plus analytic AD4, FerrumScore S0 and partial FerrumScore S1 in direct mode. Four component rows cover analytic AD4, FerrumScore S0 and S1, and imported AD4 maps. One fixed-chart gradient row covers partial S1. Older reports lack these required rows and need a fresh run. The existing three CUDA rows retain their lane policy.

The separate capability report tests verify S2 admission and CPU-only doctor
output. The CLI admits S2 only for CPU direct score and opt00 minimize with
declared features and parameters. The three CUDA gate rows exercise Vina and
are recorded as `not_run` in the CPU-only lane. [Capability report tests](../../crates/fd-cli/tests/ws26_capability_report.rs),
[S2 fixture and derivative evidence](23-native-ferrumscore-cuda.md#implementation-status)

Each minimize case uses CPU FP64 opt00 with a 16-call solver budget. The start is the prepared identity in a box with a nonzero penalty. The Rust test compares the initial score to a separate `score-complex` invocation and evaluates both poses with the original test-selected objective, box and scoring reference. The replay reconstructs the full-precision manifest pose by subtracting the prepared pivot from the stored world translation and applying the stored quaternion and torsions. The test checks the reported score, objective and term values to an absolute tolerance of `1e-9` kcal/mol, projected gradient finiteness, box feasibility, PDBQT atom order, coordinate rounding for PDBQT and SDF, and both structure artifact hashes.

The seven cases terminate at `maximum-evaluations` after one accepted iteration. The Vina and Vinardo cases record seven molecular joint evaluations in the local solver and one separate joint evaluation for the initial report. The other nine solver trials are rejected at the chart boundary before scoring. Native AD4 and FerrumScore S0/S1 record 16 joint evaluations including their initial call. The gate checks the fixture-specific termination and counts again when validating the JSON. Vina and Vinardo report the same-pose intramolecular reference and rotor divisor, AD4 reports weighted inter plus the separately accounted torsional penalty, S0 reports the five physical terms, and S1 reports the physical and interaction terms. Their search objectives use their respective energy totals plus the box penalty. The S1 replay requires more than `0.001` Å of displacement for at least one atom. The JSON `minimum` object retains the measured and replayed terms, score-only report, work accounting and SHA-256 of the minimized manifest and structures. The Rust runner verifies those hashes against the published files. Imported evidence assumes a trusted runner.

The component oracles use the prepared [one-torsion ligand](../../fixtures/one_torsion_ligand.fdmol) and a synthetic receptor with a carbon at `(-2.5, 0, 0)`, nitrogen at `(6, 1.43, 0)` and its donor hydrogen at `(5, 1.43, 0)`, with charges `+0.20`, `−0.30` and `+0.15` e. The fixed reference values were calculated by scalar substitution independently of FerrumDock.

- AD4 sums 15 pairs with the analytic 12–6 van der Waals or donor–acceptor 12–10 term, distance-dependent electrostatic term, and charge-dependent Gaussian desolvation term. It applies weights 0.1662, 0.1209, 0.1406 and 0.1322, respectively. The one reported torsion adds 0.2983 kcal/mol to the inter report. [AD4 contract](22-native-ad4-cuda.md#a05--acceptance)
- FerrumScore S0 sums eight heavy-atom inter pairs using the documented C, N and O parameters, softened LJ split, cutoff switch and short-range barrier. The C1–O1 pair contributes the two intra terms at half weight for its three-bond separation. All five components are individually nonzero. [FerrumScore formula](../ferrumscore-effdock.md)
- Partial S1 uses the same ligand and adds a carbon at `(7.4, 1.43, 0)` bonded to the receptor nitrogen to define its donor cone. The scalar reference sums twelve heavy-atom inter pairs and the same intraligand pair. Each declared interaction has one partner: a hydrophobe pair at 4.03 Å within the switch, an oppositely charged pair at 2.53 Å, and a directional donor–acceptor pair at 2.53 Å with target cosines 0.9 and fully weighted cone axes. Each of the three interactions is nonzero. The values follow direct substitution into the documented formulas, including the single-partner soft-OR factor `1 − 1e-7`. The three S1 rows bind the exact declared feature bytes and the versioned partial profile identifier and its SHA-256. The executable hash binds the profile implementation used during collection. [S1 formula and feature contract](../ferrumscore-effdock.md#s1-partial-fixed-parameter-evaluator-and-cpu-direct-route)
- Synthetic AutoGrid files isolate type affinity, signed-charge and absolute-charge channels and then combine them. The type maps have intercepts 1, 2 and 4 for C, OA and HD and a common slope of 0.25 along x. The expected affinity is `3 + 2 + 4 + 0.25 × 10.83 = 11.7075` kcal/mol. Constant electrostatic and desolvation maps give `3 × 0.05 = 0.15` and `5 × 0.83 = 4.15` kcal/mol. The test checks the reported map digests against the generated files.

Each component row publishes the named observed values in `components`. The Python gate compares every value with its fixed reference under the same absolute tolerance and rejects term swaps even when the sum is unchanged. These fixtures establish scoped CPU conformance to the stated formulas. Independent upstream parity, broader chemistry coverage and GPU qualification require their own evidence. The dock manifest exposes candidate identities and scores, and the coordinate files are rounded. Full-precision replay of `dock --refine-direct minimize` remains pending a published full-precision refined pose.

On base `2f0ff59` with these checks, the Rust 1.85.1 release CPU collection passed 20 rows and recorded three CUDA rows as `not_run`. Partial S1's maximum component and minimize replay errors were `4.53e-13` and `5.33e-15` kcal/mol. The gradient error was at most `1.31e-7` kcal/mol per Å or radian. The largest atom displacement was 2.873 Å and the penalty fell from 110.45 to 0 kcal/mol after one accepted iteration with 16 joint evaluations.

### Experimental CUDA AD4 grid minimization row

`cuda-ad4-grid-minimize` uses the synthetic AD4 component receptor and
prepared one-torsion ligand in a native analytic grid at 0.5 Å spacing.
A one-call opt00 budget must retain the original full-precision pose.
The gate checks two separately counted device value-only calls, the
native map source, the PTX digest, artifact identity, and the initial
and final score against independent execution of the CPU FP64 grid
reference at the same pose. The prospective absolute tolerance is
`1e-3` kcal/mol for this fixture, including for the separated
intermolecular, intramolecular, box and torsional values. The CPU-only
lane records this row as `not_run`. The current WS26 lane has 20 CPU
cases and four required live CUDA cases. The original O25 count above is
historical. [Expanded release evidence](../release-checklist.md#release-capability-evidence) The imported maps and independent
AutoDock scorer evidence remain distinct.

### Numerical scope and outstanding work

- Identity-pose rows use the prepared `3ptb` inputs with a 4 Å box and 0.5 Å grid spacing. The absolute energy bound is `1e-10` kcal/mol for the CLI's 12-decimal output. The fixed-chart analytic gradients agree within `1e-10` and are independently checked by central differences at `±1e-6` in each chart coordinate, with an absolute bound of `1e-5` kcal/mol per Å or radian.
- The partial S1 gradient row uses an off-origin chart point on the synthetic fixture where all three interactions and the box penalty contribute. Central differences at `±1e-6` in each translation, rotation and torsion coordinate check the S1 interaction gradient separately from the full objective gradient. The absolute bound is `1e-6` kcal/mol per Å or radian. The row records both analytic and finite-difference vectors.
- The rigid ensemble row checks one retained candidate. Its `1e-6` kcal/mol bound covers six-decimal singleton output. Ensemble ranking uses raw direct inter + intra energy. The original grid report is checked separately. Screen identity and score comparisons within each backend are exact.
- Live `3ptb` docking re-evaluates the returned, three-decimal PDBQT pose on the CPU FP64 grid under the same box, spacing and profile. The prospective absolute bound is 0.02 kcal/mol for FP32 grid and coordinate serialization differences. It applies only to this fixture and score. Dock and screen inspect kernel time, executed batches, evaluation counts and PTX SHA-256. Ensemble checks resident search, device ordinal, observed evaluations and the PTX in the grid identity. The ensemble's matched final direct rank is a separate CPU evaluation. [Existing numerical and cutoff evidence](../compatibility-and-validation.md#93-gpu-grid-8-a-cutoff-residual-root-cause)
- Single-GPU live runs of these three CUDA rows pass on Blackwell via `--run --require-gpu`. Additional conformance rows for WS21 native CUDA `score-complex`/`minimize`, allocation/transfer/event fault injection, 2/4-device qualification, broader independent profile oracles, and AD4/Ferrum CUDA profile rows remain open for their owning workstreams and follow-up increments. The controls below retain those acceptance criteria.

## Existing evidence and gaps

- O18 release checklist records 660 CPU release tests, 52 ignored, and real one-device Blackwell tests (118 CUDA, 9 real-PDB dock, 4 screen, 1 ensemble). The 2-device test was skipped. Main reference CI has a successful run; broader post-Rust-cutover numerical and hardware gates are still open.
- The CLI advertises CPU AD4 direct/grid scoring and CPU direct FerrumScore S0, partial S1 and declared S2 scoring and minimization. Prepared grid docking and screening accept Vina and Vinardo. Single-seed host MC docking also admits experimental direct CUDA FerrumScore S0 with opt00. Final direct refinement after CUDA search runs on CPU. Use the resolver and operation tests to verify current admission.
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
