# Observed screening timing and qualification bridge

Baseline: b64559ef8835d40b3d7cf5ae7fe0234901d08c04. Child of #189 G2/G3 and WS27; coordinate with #235 and #278. Preserve #281 integration order. This is the instrumentation/measurement increment, not a new scheduler or a replacement for benchmarks/ops_qualification.py.

## Concrete source findings

- crates/fd-cli/src/screen.rs:3291–3458 sums per-task total_ms then calculates pipeline_overhead_ms as max(wall - summed work, 0). Concurrent work and shared batches make the residual neither measured idle nor reliable overhead. Bucket tasks_per_sec and evaluations_per_sec use sums of task/search time, not an observed elapsed bucket span.
- screen.rs:4155–4199 captures total_ms before journal commits and final summary/batch publication. Reused terminal tasks must not inflate current-invocation throughput. Distinguish run-internal and operator-observed wall time; neither is interchangeable with sums of device event durations.
- fd-optim/src/telemetry.rs already has a stage recorder and caller-provided bucket wall-span semantics. Reuse it where appropriate; avoid duplicating counters.
- docs/workstreams/27-operational-qualification.md:130–135 states that fd-screen-scaling-v1 lacks the WS27 fields and needs normalization. Existing verifier checks inputs/artifact hashes and externally supplied measurements; it does not collect them.

## T1 — Measure instead of infer

Record monotonic host timestamps relative to a run clock at accepted request, prepared-ready, dispatch, device completion, finalizer completion, successful publication or terminal failure. A resumed task has prior immutable scientific receipt and separate reuse observation; no fictitious current latency or repeated effort. Record per-device CUDA event intervals for H2D/D2H/compute/grid, synchronize only at existing safe completion; no new synchronization in measured hot path. Preserve ticket identity across packing, splitting and worker handoff. Bound event memory by in-flight tickets and stream terminal observations. Record first/last timestamps for each observed bucket; throughput is completed/observed span, not divided by summed phase durations. Label per-task amortized batch duration distinctly from actual observed latency; null when unavailable. Keep failed/cancelled tasks in latency and planned denominators.

T1 tests: fake monotonic clock with two overlapping 10 ms tasks in 12 ms wall; a gap, overlapping transfers, two-device clocks (no cross-device event subtraction), zero-task drain, failure before launch, partial tail, reused row, repeated split, missing/invalid timestamp. Assert exact terminal accounting and no fabricated elapsed measurements. Existing journal and legacy batch format tests remain green.

## T2 — Versioned receipt and external bridge

Keep existing fd-screen-batch-v1 fields for compatibility and document their legacy interpretations. Add a versioned observed timing sidecar or explicit optional versioned object after review of current canonical publication contract. Include run/attempt ID, configuration digest, source/binary/PTX hash, clock boundary definitions, measured vs unavailable fields, planned/completed/failed/cancelled, reused vs new work, stage totals (overlap permitted), actual latency per terminal ID, bucket span, device mapping, queue-wait distributions, bounded host RSS and VRAM samples with sample interval and scope, final publication and return boundary. Do not self-hash mutable data or claim publication elapsed time from a timestamp before publication; use external collector for process wall and final file hash. No fabricated zero for missing metrics. Check schema migration and exact artifact hashes.

Extend existing benchmarks/screen_scaling.py and ops_qualification.py with an explicit collector/normalization path, not a replacement verifier. Join observed task IDs to verified request and terminal artifact identities, distinguish current invocation from logical run. Generate only the existing WS27 evidence schema when all mandatory fields are measured; otherwise report blocked with field names. Verify external process wall and RSS (wait4 or documented equivalent), device UUID→CUDA-local ordinal mapping, selected GPU-only telemetry, actual task latency, completed throughput, and exact work signatures. Never prorate kernel times into per-task latency.

T2 tests: reordered or duplicate IDs, forged/missing hash, partial collector, unknown device, missing timestamp, reused task, no live device, CPU-only, actual overlapping task spans. Reuse Python stdlib tests and pinned Rust reference checks; no driver in CPU tests.

## T3 — Controlled optimization after measurement

Use the same prepared task manifest/seeds and work counters with cold/warm arms: one receptor many ligands; many receptor/box pairs; low/high torsion and small/saturated batches; static vs work queue; 1/2/4 assigned GPUs (unavailable is blocked). Report actual first result, p50/p95/p99 terminal latency, wall, completed/s, work/s, per-device utilization and observed memory, grid cache churn, queue waits, output bytes/time and failure ledgers. Fixed-work and weak scaling are separate. Run one bottleneck ablation at a time: compatible ragged packing (#235), workspace reuse, measured precompute, exact energy-only rejected Armijo trials, scheduling/overlap, canonical Parquet output; no precision or scientific-budget change. Compare NFS and local scratch with actual publication boundaries and verified equivalent terminal rows. Retain default if no reliable gain. No benchmark run or claimed speedup in this handoff.

## Acceptance

One code/test PR per increment. Exact source/binary and assigned hardware receipts. No auto-merge, no second telemetry framework or scheduler, no change of existing CLI defaults, no full PB2 benchmark. Keep #189 as the owner of CR-06 and GPU admission; #278 owns canonical cutover. If a dependent PR already implements part of T1/T2, consume that implementation and narrow the diff.
