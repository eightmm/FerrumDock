# WS27 — Four-GPU screening deployment, recovery and sustained qualification

Baseline: [6d4ee052](https://github.com/eightmm/FerrumDock/commit/6d4ee0527a40e3cee54745dfa48d3e7897ee0dfd), 2026-12-04.
Status: Draft deployment/qualification contract; no cluster access, jobs submitted, new benchmark or release claim.
Scope: provide an executable operator-facing qualification and reproducibility runbook for an authorized single-node NVIDIA 1/2/4-GPU workload, with bounded resources and safe restart. #25 owns driver/scheduling/memory; #30 owns durable task journal/cache/recovery; #31 owns broad scientific and packaging evidence; #49 owns ragged/ensemble device execution. Do not implement competing scheduler, journal or benchmark framework.

## Evidence and limits

Existing screen supports static thread-owned per-device sessions (--devices), compatible homogeneous batching, prepared-input prefetch/output worker and grid cache. O18 tests on one Blackwell device passed, with two-device case skipped; no actual 2/4-device scaling or dynamic scheduling proof. Library ragged BFGS does not establish full distinct-ligand global screening. Previous homogeneous throughput is not a representative compound library rate.

## O27-01 — Reproducible launch and preflight

Build a small documented shell/Python orchestration harness only outside the Rust compute core, reusing existing Slurm and comparator helpers where applicable. No AI scoring, no CUDA C++ backend, no runtime Python requirement for prepared-only docking. Use pinned Rust 1.85.1, locked offline release build, bundled Rust PTX identity and explicit binary path. Validate checksums, CLI capabilities, prepared input identities, output filesystem space, CPU affinity/thread budget and actual visible devices before work.

- Supply an example Slurm script with configurable account/partition/time/cpus/memory/gres, requiring user-specified settings; do not assume cluster account names, privileged access, or submit jobs automatically. One node, one allocation, one process with visible local ordinals 0..N-1 for built-in multi-device screen. Respect CUDA_VISIBLE_DEVICES; record physical GPU UUID mapping, no hardcoded physical ordinal. Separate multi-process/shard comparator is explicit; no accidental oversubscription. Node-spanning distributed execution is not required.
- Operator run directory includes binary/source/PTX digests, driver, exact argv/env allowlist, resource allocation, input manifest hashes, output schema, timestamps and per-device telemetry. No secrets or raw environment dump. Immutable input list and stable task IDs. Existing output no-clobber/overwrite policies respected.
- Document independent CPU preparation, prepared-only run, smoke validation, restart from verified journal, artifact verification, failure troubleshooting and supported matrix. No implicit download/install or external model.

## O27-02 — Physical 1/2/4-GPU qualification workload

Use existing prepared complexes and deterministic replicated mixed topology/receptor/ligand tasks (distinct ligand graphs and conformers as available; label replicated/synthetic workload clearly). Include small/large/variable torsion ligands, multiple receptor grids, multi-seed and supported double ensemble separately. Do not acquire new datasets or fit parameters (#40 stays deferred); scientific confirmation beyond smoke is #31.

- Verify singleton/packed vs same logical 1-device workload; run strong scaling (identical tasks at 1/2/4 GPUs) and weak scaling (constant tasks per GPU), cold/warm grids and slow preparation/output conditions. Fixed scientific budget, profile, seeds, precision, selection and validity across arms. Run actual distinct-ligand path when #49 supports it; otherwise mark that row blocked.
- Measure synchronized full wall including I/O/preparation as applicable, tasks/s, p50/p95 actual task completion (not prorated kernel share), per-device load imbalance, GPU memory allocated/high-water/free, host RSS/pinned staging, queue depths, cache churn, H2D/D2H and device compute. Record startup/warmup separately; at least three repeated trials if authorized, report variability and background load. Scaling efficiency and throughput use completed tasks, all planned tasks and failures remain visible.
- Include sustained bounded run (proposed configurable 15–30 min or N repeated waves on assigned resources) and small-tail/empty-queue behavior. Track memory/credit high-water over time and detect monotonic leaks, resource starvation and duplicate/missing IDs. No unapproved large compute reservation or automatic retry loops.
- Compare static sharding against dynamic grid-aware routing only after #25 implements it, keeping science invariant. Operational batch-size shrink cannot lower requested evaluations or precision. Device-local caches and context ownership remain isolated.

## O27-03 — Restart/fault operational acceptance

Reuse #30 journal and #25 worker failure contract. Separate prepared input failure, OOM before work, partial/unknown device work, failed publication, interruption and fully verified success. Restart must validate exact input/config/binary/kernel/attempt identity and completed artifacts, refuse inconsistent or corrupted records, and preserve spent/unknown work; do not silently rerun scientific budget or overwrite validated success. Checkpoint resume only for a capability with tested RNG/chain/bank/archive state; otherwise explicit fresh attempt with provenance.

- Test controlled process interruption and restart in isolated disposable output directories, invalid artifact hash, truncated journal tail, slow/full output, device unavailable and mocked worker fatal error. Live fault tests must not reset shared GPUs or disrupt other jobs; use safe fault injection. A terminated worker cannot claim completion or migrate live raw context handles; unstarted tasks may be reassigned if supported. Document retry limits, terminal states and nonzero exit semantics.
- After recovery, independent validator counts exactly one final terminal record per logical task and full attempt lineage; complete successful artifacts match uninterrupted fixed-work results where promised, failures remain visible. Detect leaked allocations/leases and partial publications. Record known vs unknown effort distinctly.

## O27-04 — Release/operator handoff

Produce a compact qualification report with actual hardware/driver/visibility, source and loaded PTX hashes, command, workload and scientific identity, 1/2/4 scaling tables, sustained memory chart, restart/failure results, unsupported cases and blockers. CPU CI checks script argument validation and artifact/report schema without pretending it is live GPU evidence. Live hardware lane is explicit, user-authorized and must not pass if required devices unavailable. Preserve ordinary CPU-only workflow.

#31 decides supported release scope/license and packaging (D-015 unresolved; no license or publication decision here). WS26 consumes hardware evidence for capability gates. WS27 owns deployment/qualification glue and runbook, not scientific policy or compute implementation. No default change before measured evidence.

## Acceptance

- Reproducible smoke launch and report on a real assigned single GPU; actual 2/4-device validation for advertised multi-GPU claims (if not available, mark blocked).
- Compare identical task/seed identities, scientific accounting and independent validity across devices; no silent fallback, missing rows or unbounded memory. Report real throughput and efficiency with uncertainty; no speedup target claimed without measurements.
- Tested fault/recovery workflow with bounded logs/resources and validated outputs; operator can reproduce from documented commands and exact artifacts. No job submission, resource allocation, release, new dataset or benchmark run is performed by this documentation PR.
