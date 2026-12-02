# WS06 [P1] — Connect measured GPU resources, asynchronous transfers and multi-device scheduling

Status: Draft implementation plan; no implementation or new test execution. Baseline: [209ee5d6](https://github.com/eightmm/FerrumDock/commit/209ee5d68b2d9070f3c08c3178e1e1556114f59d), inspected 2026-12-02. Scope: G01–G09. Dependencies: 01; 03 common runtime, 04 accounting; 05 actual heterogeneous executor; driver/resource interfaces agreed early; 11 input and task journal; 12 scaling protocol.

## What is already implemented

screen has optional prepared prefetch/output worker, static thread-affine CUDA shards, device-local grid cache, nominal byte/item budgets, per-task output acknowledgements. resource_mgr.rs supplies nominal VRAM/pinned byte leases, async_exec.rs describes dependent stages and completion, multi_gpu.rs supplies executor/pool abstraction, one-live-GPU and simulated 2/4-device coverage. At this SHA driver.rs does not expose a complete free-memory/pinned async-copy execution path; existing grid/local optimizer uses synchronous transfers. Host worker overlap is not evidence of device copy/compute overlap. Reuse existing scheduler/pool/contracts, not a second orchestration layer.

## Incremental plan

| Task | Increment and validation |
| --- | --- |
| G01 | Add safe driver free/total VRAM query (cuMemGetInfo equivalent), on owning current context, reserve margin for other processes/context. Budget is a conservative admission estimate, not guaranteed allocation. Observe actual memory and cap configured bytes. |
| G02 | Per-device reusable typed workspace/staging pool keyed by capacity/layout/kernel; immutable grid leases; explicit high-water bytes incl grids, staging, scratch, archive, pending writes. Avoid per-ligand repeated allocation. Reuse only after last actual consumer event. |
| G03 | Safe bounded pinned-host allocation with alignment, sizes, fallible allocation and RAII. Pin only staging needed for actual overlap; no unbounded pinning or fake async via pageable memory. |
| G04 | Extend driver with explicit stream/event APIs and checked asynchronous H2D/D2H; build real StageExecutor using copy-in/compute/copy-out streams and event dependencies. No unsafe Send/Sync bypass, no context handle crossing worker. |
| G05 | ResourceLease lifetime covers host/device buffers and grid through final dependent completion and writer acknowledgement where relevant. On launch/transfer failure drain issued work before release; failed dependents skip, no readout until event success. |
| G06 | Double-buffered staged execution behind opt-in policy; bound queue counts/bytes, preparation and output credits, timeout/tail flush. Record timelines, actual overlap, queue delay and idle. Compare synchronous mode unchanged. |
| G07 | Allocation failure/OOM handling: shrink operational batch width or evict unused compatible cache objects and retry before work starts; after partial execution record spent/unknown work and use explicit attempt policy, never reduce scientific chains/evals/precision to fit. Device fatal error retires worker, remaining tasks get terminal records or explicit safe retries. |
| G08 | Dynamic routing as measured follow-up to static shard: choose ready tasks by grid affinity, estimated complexity and free credits, with bounded fairness and stable task identity. No cross-context sharing of raw grids. Work stealing only for unstarted tasks or explicit recoverable checkpoints. Keep static option. |
| G09 | Live authorized 1/2/4 GPU experiment, identical workload and scaled work, per-device failures, unequal speeds, cache churn, full wall time including prepare/write. Report actual hardware/visibility and efficiency, not simulated scaling. |

### Ownership

fd-cuda/src/{driver,resource_mgr,async_exec,multi_gpu,grid,local_opt}.rs and scheduler/streaming, screen integration after WS03/05. Driver unsafe stays scoped to existing reviewed FFI boundary with checked arithmetic, lifetimes and error paths; 02 math/ABI and 05 kernel packing separate. 11 owns raw input and persistent task journal/cache, not second memory manager. Shared screen.rs changes after common request extraction; 06 owns runtime scheduling, not CLI format semantics. No external service, cluster manager or neural dependencies.

### Acceptance

- CPU unit/mock tests for leases exactly once, refused admission, checked sizes, dependency cycle/invalid plan rejection, issued-stage drain on error, cancellation/slow output, full tail and no-progress handling. Verify no reuse while event incomplete; test partial readout and fatal worker isolation.
- Live GPU tests prove pinned allocation, actual async transfer correctness, cross-stream event ordering, kernel status propagation and safe resource lifetime; compare same inputs with synchronous path. Compute sanitizer where applicable; no GPU claims from mocks.
- Track free VRAM before/after, actual allocated/reserved/peak, pinned/RSS and per-device cache occupancy/evictions. Resource failure leaves no duplicate outputs; user-specified limits are respected or fail closed. No scientific budget silently changed.
- Profile measured overlap and throughput under mixed ligand/receptor sizes, cold/warm cache, slow producer/consumer. Throughput is completed tasks divided by actual wall span; overlapping stage durations are not summed as wall time. Use existing telemetry module (11) and report p50/p95 and memory.
- Real 2/4-device validation only on assigned hardware; if unavailable, record blocker, retain existing static/single-device support and no claim. Promote dynamic/async default only on measured benefit at comparable validity/quality.

## Review rule

Use existing FD/CR identifiers, recheck current main and active PRs before coding; no merge or default change is authorized by this design. Tests above are planned, not executed. This document-only PR changes only its own file. See [WS01 coordination #20](https://github.com/eightmm/FerrumDock/pull/20) and [WS03 common runtime #22](https://github.com/eightmm/FerrumDock/pull/22) for shared file ownership.

## Wave O integration update: group accounting and resource high-water

Main 25590a9f now groups compatible identical ligands under screen --max-inflight, chunks by a workspace budget and propagates failure timing/work. Do not duplicate grouped execution. Inspect screen.rs grouped and solo call sites (around 1658 and 1737) where workspace budget subtracts the active task's grid bytes; actual admission must include all resident cached grids, all in-flight/leased staging and workspaces, deferred output and driver/context margin. Existing pipeline credit reservation may already account for part of this; verify complete allocation ledger and add a multi-grid + grouped workspace stress case rather than assert a reproduced oversubscription. Eviction cannot free a leased grid before event completion. Compare actual peak memory with nominal planning and reject/shrink only operational width, not scientific work. The group search path attributes wall/kernel timing fractions to tasks (dock.rs wall_ms / chunk.len); distinguish attributed share from actual task end-to-end latency and measured group wall, especially failures/tail. No p95 claim from allocated shares. Reuse existing telemetry and #32 ensemble accounting; real async driver/executor and all-byte lease ownership remain the focus. Test cached multiple receptors, group/solo equivalent budget, small tail and allocation/launch failure, preserve already implemented failure counters.
