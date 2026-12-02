# WS11 [P2] — Connect chemistry preparation, streaming, recovery and research workflows

Status: Draft implementation plan; no implementation or new test execution. Baseline: [209ee5d6](https://github.com/eightmm/FerrumDock/commit/209ee5d68b2d9070f3c08c3178e1e1556114f59d), inspected 2026-12-02. Scope: L01–L11 / M01–M10 / N01–N09. Dependencies: 01; 03 shared runtime, 04 ledger/metric, 06 actual resource/event scheduling, 07 traditional chemistry and 09 custom features coordinated early; 12 evidence.

## Current code inventory

fd-chem has fdmol-v1/PDBQT import, gateway inspection, prep_adapter, stereo and roundtrip verification. tools/prepare_input.py uses pinned RDKit 2026.9.3/Meeko 0.8.0 for selected PDB and SDF/SMILES, but standalone CLI differs from external adapter protocol; actual pinned live preparation coverage remains open. SDF writer preserves formal charges/isotopes and retained serial map; complete source/H/stereo round trip remains unproven. mmCIF/XYZ inspection is not preparation. screen.rs loads a bounded complete JSON manifest (64 MiB/1M task cap); screen_intake.rs has JSONL/multi-record SDF preflight and backpressure primitives, not runtime wiring. fd-optim/src/cache.rs, checkpoint.rs, telemetry.rs, slurm_shard.rs and decoy_dataset.rs exist; checkpoint.rs explicitly serializes state but does not restore a search. research_api.rs has CPU-only typed docking and rejects CUDA. Do not recreate these modules. Implement three independently reviewable sublanes under WS11 (chemistry first where needed by 04/07/09; streaming and research consumers after 03/06).

## L — Chemistry and preparation

| Task | Increment |
| --- | --- |
| L01 | Run exact pinned RDKit/Meeko preparation in isolated environment and independently validate real ligand/receptor fixtures; lock versions and dependencies, record all errors, no auto-install by adapter. |
| L02 | Adapt standalone preparation helper to current validated prepare-input subprocess contract, sharing one implementation with fixture generation; preserve file-backed stdio, timeout, descriptor containment, no-clobber publication and checksums. No shell or network by default. |
| L03 | Opt-in raw dock workflow using preparation -> validated PreparedTask; expose explicit role/format/chemical policy, selected record/chain/box, errors. Prepared-only core remains Python-free/offline. Do not treat raw files as valid prepared graphs without validation. |
| L04 | Authoritative source/backend/prepared/output atom IDs including generated/merged hydrogens, charge transfer, retained parents, isotope, coordinate frame and explicit removed atoms. Mapping by identity/validated bijection, not ambiguous coordinate nearest neighbor. |
| L05 | Extend versioned prepared metadata compatibly for tetrahedral/E-Z and graph/H/protonation provenance using existing stereo.rs; unknown remains unknown. Migrate schema only when required; old fdmol-v1 fixtures still load with explicit limitations. |
| L06 | Wire roundtrip.rs into actual prepare/write workflow plus independent RDKit validation of SDF/PDBQT/SDF, all retained/source mapping, bond order/aromaticity, charge/isotope, declared stereo and coordinate tolerance. Report legitimate H transformations separately, never invent missing stereo. |
| L07 | Versioned custom chemical-feature export (WS09): atomic number/graph, donor/acceptor/hydrophobe, ring and fused membership, local directional neighbors, charge-group weights/IDs, halogen parent; optional explicit H/partial charge as required. Validate rules/version/hash, map to canonical atoms; fail on unknown required facts. Traditional AD/XS path preserved exactly for WS07. |
| L08 | Receptor state policy: select model/altloc/chain explicitly, template and disulfide validation, termini, gaps, missing atoms and nonstandard residues. Reject ambiguous chemistry or require explicit preparation/repair option with provenance. No silent HETATM removal. |
| L09 | Ligand state options: supplied SDF/SMILES state default, explicit protonation/tautomer enumeration only under named policy; ETKDG seed, conformer ID and exact map. Distinct states are distinct tasks/results. |
| L10 | Special chemistry only for validated profiles: cofactor, metal, structural water; do not reinterpret unsupported cofactor as free ion, invent water or use unsupported coordination. Required by special WS09 terms only, not ordinary release. |
| L11 | Widen format matrix incrementally: mmCIF actual receptor preparation and V3000 output/read where needed; MOL2 optional; XYZ without graph remains inspection-only or explicit element-only score, not flexible docking. |

Files: fd-chem/src/{gateway,molecule,manifest,prep_adapter,stereo,roundtrip,typing}.rs, tools/prepare_input.py and shared fixtures, fd-cli/src/{prepare_input,writer}.rs; common request integration after WS03. WS11 owns prepared schema/feature export, WS07 owns traditional scorer-specific typing oracle, WS09 owns feature semantics and energy. Keep these boundaries explicit.

## M — Streaming, cache, restart and telemetry

| Task | Increment |
| --- | --- |
| M01 | Wire existing JsonlTasks/BoundedIntake to screen using validated preflight/digest or explicitly declared single-pass mode; enforce line/record/byte/ID limits, duplicate case-insensitive output IDs, source change checks and tail flush. Preserve current JSON manifest support. |
| M02 | Wire SdfRecords to bounded per-record preparation with stable ligand/record IDs; do not load full library into memory; report malformed record policy and every attempted record. |
| M03 | Long-lived bounded preparation worker pool: framed/versioned request/response, task/attempt IDs, exact per-request state reset, timeout/kill/drain, bounded files/stdio/bytes and cache validation; preserve optional Python-free prepared path. Coordinate actual concurrency with WS06, no second scheduler. |
| M04 | Use existing DiskCache/CacheKeyBuilder for raw->prepared->typed/grid artifacts with parent-chained hashes incl source, graph/charge/stereo/features, prep tool/options, profile/parameters/box/spacing, numerical mode and artifact version. Atomic publish, validated read, corruption distinguished from miss, byte/eviction policy and concurrent writer isolation. Never persist raw VRAM/context handles. |
| M05 | Add append/checkpointed task completion journal and terminal artifact digest verification keyed by run/task/attempt identity. Crash-safe no-clobber publication and exact row reconciliation; terminal success only after validated artifacts commit. |
| M06 | Task-level resume first: skip only verified complete artifacts for exact matching effective request; explicitly retry failed/incomplete under attempt policy; never overwrite/reuse stale or incompatible run. Rebuild grid/workspace safely. |
| M07 | Real search checkpoint restore only after exporting all logical RNG, chain/bank/population, current/best/archive, iteration/step and ledger state; existing container is not sufficient. Define exact or tolerance reproducibility (quaternion decode may renormalize), schema/strategy/backend/artifact compatibility; WS05 owns resident snapshot at safe chunk. |
| M08 | SIGINT/SIGTERM -> safe cancellation token, drain outstanding GPU events, writer/producer and adapter subprocesses, publish terminal/partial journal; no unsafe deallocation or fake success. |
| M09 | Retry policy distinguishes prelaunch OOM, local failure, device fatal, cancellation, corrupted input and unknown actual work; bounded attempts and cumulative spent/reserved ledger; no scientific-budget reduction or silent backend fallback. |
| M10 | Wire existing telemetry aggregator into actual runtime: stage nanoseconds, queue spans, p50/p95, actual evaluation/work and cache/resource bytes; throughput uses true wall span, not summed overlapping tasks. Preserve per-task provenance and final reconciliation. |

Files: fd-cli/src/{screen_intake,screen,manifest}.rs after 03/06; fd-optim/src/{cache,checkpoint,telemetry,scheduler,streaming}.rs; existing tests/cache_and_checkpoint.rs, tests/screen_intake.rs and screen_cli.rs. WS04 owns scientific accounting, WS06 resource/copy/worker lifetimes, WS11 task journal and persisted restart. State restoration is a later milestone, not a blocker for task-level resume.

## N — Research API and decoy workflows

| Task | Increment |
| --- | --- |
| N01 | Use WS03 common runtime to expose actual CUDA research API on explicit owning context, CPU and CUDA support/capability/errors identical to CLI; no API-only evaluator duplication or fallback. |
| N02 | Typed in-memory score request for validated receptor/ligand poses, direct/grid selection and named components/units/status; no implicit search or file roundtrip. |
| N03 | Typed minimize from supplied starts with explicit local method/budget; return same atom order, termination and work. Distinguish objective vs final score. |
| N04 | Sample/dock APIs over existing MC/CSA/LGA and accepted prepared/feature profile; stable logical IDs and candidate archives, no arbitrary Python callback in device hot loop. |
| N05 | Connect decoy_dataset.rs to actual generated candidates plus separately supplied label reference. Export SDF, JSONL and manifest via existing verified writer, exact provenance; no reference pose leakage into search/ranking. |
| N06 | RMSD/energy bins, diversity and bin shortfalls using verified stereo-aware receptor-frame metric; do not duplicate or synthesize missing bins. Record selection policy/seed and failures. |
| N07 | Optional diagnostics: named score components, physical strain, interaction site inventory/geometry and validity with actual profile capabilities; distinguish EFF-Dock-inspired geometry metrics from predicted affinity. |
| N08 | Wire existing Slurm sharding/merge to CLI or standalone orchestration script, deterministic manifest digest, exact index partition, all terminal rows and safe resume. Respect assigned visible GPUs; no cluster manager. |
| N09 | Optional thin Python bindings only after Rust API stabilizes and actual need; keep separate optional package/build and explicit memory/context lifetime. No mandatory Python dependency or AI inference in classical runtime. |

Files: fd-cli/src/research_api.rs consumers of WS03; fd-optim/src/{decoy_dataset,slurm_shard}.rs, writer/manifest after shared boundary. Use same engine for research and CLI, not copy its scoring or solver. WS12 owns benchmark protocol; research datasets and labels must have separate scientific provenance.

## Acceptance

- Real pinned preparation fixture tests, declared format/chemistry support matrix and exact graph/atom/charge/H/stereo mapping; independent toolkit round trip, valid rigid/nested torsions, unknown chemistry refusal. Prepared-only CLI still builds/runs without Python. Existing filesystem and subprocess security/rollback tests pass.
- Bounded intake tests: huge line/record, empty/tail, duplicate IDs, source mutation, slow worker/writer, malformed entries, cancellation/EOF. Actual peak RSS/pinned/VRAM with WS06, no full SDF load or lost terminal rows. Cache hit/miss/corrupt, parameter/feature/kernel invalidation, races and atomic publish. Task-level resume crash/restart reproduces complete results with no duplicate/overwriting or incompatible reuse.
- If search resume is implemented, test interrupted vs uninterrupted exact logical work/IDs/RNG and declared pose tolerance, malformed/incompatible checkpoint and cancellation; otherwise explicitly unsupported, not merely serialized.
- API and CLI same resolved inputs/seed/status/score/work, actual CUDA test for advertised GPU API. Score/minimize/sample retain source mapping, no disk side effects when in-memory. Decoy bins/shortfalls, independent reference labels, artifacts and digest verified; Slurm missing/duplicate/wrong-digest shards fail. Optional Python binding tested separately if actually pursued.
- Preserve old CLI/defaults/schema readers where safe; no broad chemistry or AI support claims. All implementation sublanes can be split further by file ownership; no mega-refactor.

## Review rule

Use existing FD/CR identifiers, recheck current main and active PRs before coding; no merge or default change is authorized by this design. Tests above are planned, not executed. This document-only PR changes only its own file. See [WS01 coordination #20](https://github.com/eightmm/FerrumDock/pull/20) and [WS03 common runtime #22](https://github.com/eightmm/FerrumDock/pull/22) for shared file ownership.
