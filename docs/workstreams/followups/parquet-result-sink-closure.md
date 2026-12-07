# Execution handoff: canonical result dataset (P0)

Baseline c10ec36; WS28-A/B/C and #99 export hardening provide existing contracts/code. #107 deliberately rejects --refine-scoring together with --parquet-dir because the dataset records a single scoring profile. Do not remove that guard alone. WS28-D/E govern commit/recovery and cutover.

## O1: fix scientific identity first
- Inspect fd-chem/src/result_identity{.rs,/terms.rs}, fd-cli/src/result_dataset{.rs,/schema.rs,/reader.rs,/export.rs,/publication.rs}, dock/ferrum_refine.rs and existing result_dataset tests.
- Version schema only if necessary; preserve reader of v1. Represent original search objective, refined pose (parent ID), per-profile score evaluation and rank comparison group distinctly. Bind feature/parameter/profile/geometry/precision digests, separate box penalties and work from search and refine. No ranking incomparable scores. Do not overwrite initial pose/score with refined values.
- Store FP64 pose/chart or equivalent sufficient geometry for independent score replay; preserve graph/atom mapping and validated term registry, explicit null/unsupported semantics including S2. Use actual finalized result in one sink. Add a migration test for prior single-profile datasets; reject unrepresentable legacy data, no fabricated precision.
- Re-enable FerrumScore refine + Parquet only after round-trip, before/after ranking and no-clobber checks pass. Update SDF/PDBQT export and status/help with profile selection and provenance without adding arbitrary runtime knobs.

## O2: extend sink and recovery
- Adapt screen, multi-seed, multi-pocket and double-ensemble finalization, minimize/score and opt-in research persistence through the same typed sink. One canonical root owner, staged immutable chunk/group, bounded writer credits until durable ack, terminal rows for failures/cancellation/no valid poses. Preserve work and stable identity across attempts; no concurrent mutable Parquet append.
- Reuse checkpoint/cache/scheduler/output worker, publication primitives and WS28-D journal contract; test fault/restart, partial publication, digest mismatch, duplicate attempts and deterministic shard merge without recomputation or claiming checkpoint equals result. Multi-device merge logic can be tested locally without live multiple GPUs.
- Use shadow export of the same final results for compatibility (not redocking). Switch default only after WS28-E consumer inventory, integrity, CPU/live-GPU required rows and owner review. Retain explicit SDF/PDBQT export.

## Acceptance
Existing fd-cli result_dataset/ws28c tests plus mixed-profile refinements S0/S1/S2, failure rows, multi-seed/pocket/ensemble, valid and malformed schemas, cross-reader exact FP64 comparison, output identity and ranking, writer interruption and bounded resources. Measure storage-only and E2E costs separately; compare at identical scientific result. No default/output compatibility break in initial implementation. Run locked offline workspace tests, Python consumer checks and live required GPU cases where allocated.
