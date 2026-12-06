# WS25 — Versioned execution presets and evidence-gated policy selection

Baseline: [6d4ee052](https://github.com/eightmm/FerrumDock/commit/6d4ee0527a40e3cee54745dfa48d3e7897ee0dfd), 2026-12-04.
Status: Initial S25-01 CLI integration for `screen`. Shared resolution, replay, and benchmark qualification remain open.
Owner goal: expose a small number of scientifically useful execution configurations rather than force users to choose the Cartesian product of profile, search policy, optimizer, backend, budget, grid and refinement.
This is the policy/product layer above #22/#46, not a new runtime or search family.

## Evidence and boundaries

- Main currently supports Vina/Vinardo dock/screen, host-controlled MC/LGA/CSA, opt00–03, explicit resident MC for opt00/01, DOF-scaled auto budgets and CPU direct refinement. The CLI already exposes many independent flags.
- 432-run CPU pilot (benchmarks/search_policy_cpu_report.md) favors LGA top-1 in four prepared complexes at its experimental local-search rate 1.0; this is not the normal LGA policy or GPU evidence. Keep MC/opt00 and existing defaults unchanged.
- #46 owns the capability resolver and native score/minimize API; #47/#48 own AD4/FerrumScore profile definitions and native compute; #49 owns resident/ragged execution; #29 and #38 own isolated optimizer/initialization studies; #31 owns scientific confirmation. Consume their outputs; do not duplicate.
- No external AI rescoring, C++ CUDA fallback, calibration/fitting (#40), learned router, hidden scoring change or new data acquisition.

## S25-01 — Resolve a versioned preset into an immutable request

Introduce a small policy module at the resolved configuration boundary from #22/#46 (suggest fd-cli library or the extracted runtime crate, not parallel parsers). Suggested logical types:

```text
PresetId { name, version }
PresetDefinition { operation, allowed_profile/backend, search_policy,
                   optimizer, start_policy, scientific_budget,
                   refinement, validity_and_ranking, required_capabilities }
ResolvedExecution { preset_identity?, explicit_overrides, scientific_config,
                    operational_config, profile_identity, capability_evidence_id }
```

- Presets are transparent deterministic recipes; CPU/explicit CUDA selection remains explicit. Preset availability is checked before preparation/allocation. No fallback from resident to host or GPU to CPU, no changing profile/effort to fit VRAM.
- Initially expose only a legacy-equivalent recipe. Candidate names fast/balanced/thorough are provisional, not advertised supported modes or arbitrary defaults. Score-only/minimize are separate operations and do not inherit global-search knobs. Profile is explicit and not chosen based on incomparable energy scales.
- Document precedence: CLI explicit override > selected preset > legacy defaults, with source of each resolved field. Reject contradictory flags, unsupported capability combinations and unrecognized preset versions. No silent ignore. No preset flag retains byte-equivalent scientific behavior; timing and additive versioned manifest changes may differ.
- A run records complete resolved parameters, digest of preset definition, backend/kernel identity, explicit overrides and scientific vs operational work. Replaying a manifest requires the same version and semantics or an explicit migration; no mutable alias for historical runs.
- Keep operational autotuning (batch width, grid affinity, device placement) separate from scientific settings (starts, proposals, evaluation cap, precision, search, ranking). Only the former may vary without changing the scientific request.

### Initial screen integration

Use `ferrumdock screen --manifest PATH --out-dir DIR --preset legacy@1` to select
the frozen screen scientific defaults. The screen resolver accepts the full
versioned ID and rejects unsupported IDs before reading the manifest. Existing
task fields take precedence over inherited CLI settings, and explicit CLI
settings take precedence over the recipe. With no preset, the resolver currently
selects the same definition through the implicit default policy. Explicit CUDA
and resident MC requests still use the existing validation, and operational
tuning such as CPU thread count and CUDA mapping keeps its normal selection
rules.

An explicit selection adds `configuration.preset` to `batch_manifest.json`.
Per-task run IDs, configuration digests and seed derivation use the same
scientific settings in either invocation. CPU CLI tests compare retained pose
and score files byte for byte, check task identity and resolved work, and
exercise override precedence and pre-I/O rejection. The CPU golden test pins
Vina scoring, 0.375 Å grid spacing, host MC with `opt00`, direct RMSD, seed
zero, eight chains, nine requested modes, DOF-scaled budgets and no direct
refinement on a prepared `3ptb` ligand.

The definition fixes the screen request defaults, including the choice of
DOF-scaled automatic budgets. The runtime still resolves those budgets and
the optimizer for each ligand using the existing policies. Replay validation,
a preset definition digest, per-field provenance, shared resolution with
`dock` and the research API, and live CUDA preset equivalence remain open.

## S25-02 — Select candidate recipes without a factorial explosion

Use the existing benchmark engine and frozen protocol in #31. First select local solver L* at equal actual work and time (#29); compare MC/LGA/CSA with shared starts and that solver (#23/#43/#49); then at most one initialization/staged-effort ablation (#38). Only after native CPU/CUDA score and minimization closure test scorer-specific recipes with fixed declared parameters. Do not sweep every combination or treat S0/S1/AD4/Vina objective values as comparable.

- Candidate workloads: latency-sensitive single ligand, mixed-library throughput, high-DOF difficult ligand, externally prepared ensemble. Keep fixed work and fixed wall time analyses separate; include setup, refinement, I/O and failure rates. For each workload document candidate definitions and comparison invariants before execution.
- Use existing authorized prepared fixtures first; broader independent confirmation follows #31 only if data use is authorized. Record all planned task/seed outcomes, independent symmetry RMSD and pose validity, top-1/top-K, measured E/G calls, wall time, memory, failures and uncertainty. Never use reference RMSD as an inference feature.
- Use nondominated quality/time/validity/coverage frontiers within a declared workload/profile/backend. Predeclare practical quality noninferiority and speed/throughput criteria before confirmation; if small sample or confidence interval is inconclusive keep baseline. Do not tune scientific thresholds on confirmation results.
- If evidence warrants, recommend at most one fast and one thorough alternative alongside legacy/balanced per supported operation. Do not promote a new default without owner decision and release evidence. Unvalidated combinations remain explicit experimental or unsupported, not automatically selected.

## S25-03 — CLI/API and inspectability

Proposed interface, only after resolver integration: preset list/inspect via existing status/plan facilities; optional --preset NAME@VERSION on dock/screen; structured resolved-request output consumable by research API. No duplicate CLI dispatch layer. Screen task manifests inherit shared policy through one resolver; per-task overrides and identical settings must resolve identically. A documented manual explicit configuration remains available for research and reproducibility.

## Full workstream acceptance

- Golden tests prove no-preset and legacy recipe equality of resolved science and retained output; fixed starts/chunks/seed identity, defaults and old manifests preserved.
- Parser/typed tests cover precedence, version mismatch, unsupported resident opt02/03, unsupported profile/mode, conflicting flags, operation-specific knobs, and explicit CUDA unavailable. Rejection precedes launch or artifact publication. No CPU fallback.
- Same resolved identity through CLI, screen and research API; packed/split operations preserve configured work and logical results where supported. Explicit overrides reflected in artifact digest. No hidden adaptive reduction of scientific work.
- Publish actual paired quality/time report and supported recipe capability matrix; list candidate failures and nonpromotions. Historical four-complex CPU results are pilot only.
- Coordinate with #20 on shared-file ownership. #31 owns evidence, #46 capabilities, #29/#38 scientific optimization, and WS25 preset resolution and recommendation.
