# Streaming CPU–GPU docking pipeline

Status: proposed runtime design, not implemented or benchmarked. This refines existing FD-010.01–.04 and FD-011.01–.04 in [implementation-backlog.md](implementation-backlog.md), plus raw preparation FD-015.06/.07 proposed in [PR #3](https://github.com/eightmm/FerrumDock/pull/3). Companion raw preparation/typing designs: [PR #4](https://github.com/eightmm/FerrumDock/pull/4), [PR #5](https://github.com/eightmm/FerrumDock/pull/5). No new competing scheduler milestone; the baseline FD-001–005 remains unchanged. Implement a prepared-input stream first after FD-008, then enable the optional raw preparation producer. A bounded mock scheduler can be tested independently before CUDA is available.

## 1. Goal and invariants

Do not prepare the entire dataset before docking, and do not wait for the entire docking batch before writing all completed outputs. Stream validated independent tasks through a single Rust runtime with bounded asynchronous stages. Each ready task may dock as soon as its receptor/scorer resources are available and its microbatch is dispatched. Preparation, packing, device execution, result validation and output must overlap where measured useful. Every requested task has exactly one terminal ledger row, even if preparation fails or no pose survives; attempts are separate records. Scheduling may change physical execution order, not requested scientific budgets or chemical state.

```mermaid
flowchart LR
  I[Manifest / indexed inputs] --> P[Bounded CPU prep workers]
  P --> V[Validation + scorer typing]
  V --> Q[Bounded ready queues]
  Q --> S[Resource-aware microbatch scheduler]
  R[Receptor prepare + grid cache] --> S
  S --> G0[GPU worker 0]
  S --> G1[GPU worker 1..N]
  G0 --> O[Bounded result / output workers]
  G1 --> O
  O --> L[Durable task ledger + pose files]
  L -. completion credits .-> I
```

Backpressure propagates upstream from output and GPU resource limits. Receptor preparations are deduplicated by scientific key, not by display name. A ligand is never scheduled against a grid with a mismatched receptor, box, typing scheme, parameters, precision, or version. No per-step host/Python callbacks in native docking. CPU preparation and CUDA worker failure cannot be hidden by reporting a successful batch.

## 2. Task admission and scheduling identity

Use the existing [CLI/artifact lifecycle](cli-and-artifacts.md), prepared schema and scorer contracts. Distinguish requested task identity (receptor, ligand, chosen preparation state/conformer, replicate and scientific config) from attempt ID, transient batch ID, GPU ordinal and slot. Derive logical RNG keys from stable task/chain identities and a versioned seed policy, not arrival order, batch position or device ID. Do not promise bitwise equivalence across GPU/compiler/precision or changed reduction layouts.

For a finite manifest, perform lightweight identity/selection preflight before execution; reject duplicate task IDs as required by the existing contract. This is not a preparation barrier: scan only manifest/index metadata and source record boundaries, not chemistry or coordinates of all records. Use a bounded on-disk index/ledger when the input list does not fit memory. For raw files, define the record enumeration/identity policy before admitting tasks; malformed container enumeration must not silently omit records. True unbounded stdin admission is deferred until an explicit duplicate/error/accounting contract is adopted; it cannot silently bypass preflight. Stable IDs and deterministic mapping for enumerated child states/conformers are allocated before those child tasks enter ready queues; keep parent preparation outcome and child results distinguishable.

Proposed internal messages (illustrative Rust design, not an existing API):
```rust
struct ReadyTask {
    id: TaskId,
    receptor: ReceptorKey,
    profile: ProfileKey,
    shape: ShapeClass,
    budget: ScientificBudget,
    cost: WorkEstimate,
    prepared: PreparedLease,
}
struct WorkEstimate {
    host_bytes: u64,
    input_device_bytes: u64,
    workspace_bytes: u64,
    output_bytes: u64,
    estimated_work_units: u64,
}
struct BatchTicket {
    batch_id: BatchId,
    device: DeviceId,
    tasks: Vec<TaskId>,
    resources: ResourceLease,
}
```
Names are proposals; reuse existing domain types where possible. ScientificBudget includes chains, search steps/evaluation quotas, optimizer bounds and retained candidate limits. WorkEstimate is a scheduler hint, not permission to change those fields. Compute peak device bytes from actual checked shapes, alignment, padding and selected kernel workspace. Use checked arithmetic and reject impossible allocations. Keep heuristic work estimate and hard memory capacity accounting separate.

## 3. CPU-side pipeline and bounded execution

Begin with one scheduler, a bounded reader/admission stage, a fixed CPU preparation pool, validated ready queues, one owner worker per GPU and a bounded output writer pool. Rust bounded channels (or equivalent) connect stages; choose concrete channel/executor crates only when needed. Prefer a simple blocking worker model and event notifications for CPU-heavy tasks over forcing chemistry through an async I/O executor. Never hold a global registry lock or a GPU resource mutex while waiting for a downstream queue or a toolkit process.

- Parse/index source once when possible. Reuse immutable prepared receptor and ligand states across tasks; cache by source hash, record/state, policy, versions and parameters. Cache hit still goes through validation of identity and profile requirements.
- Optional RDKit/Meeko adapter uses a fixed number of long-lived isolated worker processes with versioned bounded request/result protocol (start with one request per worker; microbatch adapter requests only if beneficial). Load tools/templates once per worker, not once per ligand or pose. No shell interpolation or implicit runtime package installation. Tool crashes/timeouts yield explicit task/attempt results; recycle failed processes after releasing their leases. Use worker-local toolkit state, no shared mutable RDKit objects across concurrent requests. Start workers without inheriting an initialized CUDA context (e.g. spawn); do not let forked processes own GPU resources.
- Use native Rust parallelism for independent parsing, validation, typing and packing only where implementation/profile supports it; keep chemistry backend selection explicit. Avoid nested oversubscription: constrain toolkit/OpenMP/BLAS and Rust worker counts against CPU affinity/cgroup or scheduler allocation (Slurm), not the machine-wide CPU count. Reserve capacity for GPU dispatch and output. Worker threads and child-process memory are part of host budgets.
- Receptor preparation is a separate dependency; prepare a shared receptor once, start preparing ligand records immediately and build/upload the grid as soon as receptor typing and box are validated. Jobs waiting on receptor readiness are parked in bounded dependency queues, not allowed to occupy all CPU workers. Failed receptor work marks its dependent tasks failed without poisoning unrelated receptors. Do not block scheduling for other ready receptor keys.
- Avoid per-ligand temporary file churn on supported in-memory paths; external tools may initially require files, in which case use isolated bounded staging and record I/O. Reuse a single validated immutable prepared artifact rather than re-running chemistry for each scorer/replicate unless the preparation requirements differ.
- Output is independent of submission order. Use stable task IDs in filenames/manifest and deterministic final ordering via indexed merge if requested. Do not hold unbounded out-of-order results to satisfy output ordering. Write per-task artifacts atomically, record successful durable publication in the ledger, and reconcile/recover a crash between file publication and ledger update; temporary files are not completed outputs.

### Bounded credits (not just channel lengths)

Bound admission by both items and bytes: raw/input buffers, live prepared graphs and coordinates, process workspaces, waiting dependencies, ready payloads, pinned host staging, device allocation, output buffers and writer backlog. Include cache and concurrent in-flight work. A single giant molecule may exceed a byte limit even when the queue is empty. Oversized unsupported tasks fail explicitly; if a supported task needs exclusive resources, schedule it alone only under its validated capacity limit.

Reserve lifecycle resources in a fixed order or use an atomic multi-resource reservation before GPU submission (including output capacity for the maximum declared candidate payload). A lease remains held until all downstream consumers are finished; transition/release stage ownership explicitly, including error and cancellation paths. Never create a cycle in which CPU prep holds the last output credit while GPU completion waits for that credit. Reserve result capacity before launch, so device completion can publish to the result stage without waiting for upstream capacity. Bound output staging independently of queue metadata; if writers stall, stop admission and new launches while allowing outstanding work to drain. A failed writer must propagate an error, release/quarantine artifacts and preserve task accounting. No unbounded channel or spawning one OS thread/process per ligand.

## 4. Microbatch dispatch: enough work OR bounded wait

Do not use only a fixed ligand-count threshold. A ligand with 3 torsions and a ligand with 25 torsions may require very different local optimizer workspace and search effort. Bucket by compatible profile/kernel/precision, receptor/grid key for initial one-receptor batches, and coarse atom/torsion/chain shape class. Buckets are scheduling hints, not scientific input limits. Start with one receptor per microbatch; heterogeneous GPU batches are a separate measured extension (FD-011). Estimate work from selected kernel and declared budget, e.g. weighted heavy atom count, variable internal pair count, torsions, chain count and expected evaluation count calibrated from profiles. Keep estimated work monotonic/nonnegative; unknown costs get a conservative estimate, never infinite waiting.

A scheduler dispatches an eligible nonempty compatible group when it can reserve memory and one of the following is true:
- It reaches a target work-unit or batch-count threshold.
- The oldest eligible task reaches a configured maximum queue wait.
- Input/producer EOF is known and no more tasks for the group are expected (flush tail; after all producers finish, flush all remaining eligible queues).
- A GPU is idle and its predicted wait to form a larger batch exceeds an observed benefit, or a latency-oriented request requires a small batch.

The idle rule is an optional adaptive policy; initially use a deterministic threshold plus max-wait and producer-close flush. Never wait for a full batch indefinitely. A deadline means eligible for dispatch, not permission to exceed VRAM or pretend actual queue wait is bounded under overload. Recompute eligibility when resources are freed, new tasks arrive, producers close or the oldest-ready deadline expires. If every device rejects a task as impossible, terminate it with a capability/capacity error; do not requeue forever. Select oldest-ready/aged groups fairly, with bounded preference for warm receptor grids and fill efficiency. Avoid head-of-line blocking by an incompatible or very large group. Under sustained load, use an aging rule or bounded number of consecutive preferred-bucket launches; test rare buckets and late arrivals.

Illustrative decision procedure (not executable):
```text
on ready arrival, completion, resource release, close or deadline:
  for each compatible nonempty queue in fairness order:
    form a candidate up to hard count/byte/workspace limits
    if no supported device can ever fit one task: fail it explicitly
    if not currently enough resources: park queue and try other queues
    if threshold reached OR age >= max_wait OR producer closed OR idle policy:
       atomically reserve device, staging, cache and result credits
       move task ownership to one device worker and submit
  if no dispatch possible: wait for next event/deadline (no busy spin)
```

Count target and work target are tunables, not hardware-independent defaults. Initial experiments sweep target batch width, max-wait and CPU worker counts separately. Small workload: prioritize first-result latency; high-throughput workload: allow larger compatible batches. Adaptive target uses measured completed-batch time, achieved throughput, free memory and queue age with hysteresis and bounded changes; it never modifies per-task chain count, local iterations, candidate limit, precision or scoring. Test static policy first before enabling tuning. Do not infer that all 96 GB-class cards or devices have the same available memory.

## 5. GPU worker and asynchronous slots

One owner worker per visible CUDA device, with explicit context, device-local immutable grid cache, checked device-memory budget and bounded reusable staging slots. Do not oversubscribe one GPU with many independent process contexts by default. Respect CUDA_VISIBLE_DEVICES/Slurm allocations and local-to-physical identity mapping; no device outside the granted set. Begin with one in-flight slot and one non-default stream; correctness before overlap. Once validated, compare two slots/streams or a measured copy/compute design. Each slot can have ordered H2D → compute → D2H with events, while other slots use disjoint mutable state and share only immutable grids. On hardware that supports it, pinned host buffers, independent non-default streams and correct events may allow transfer/compute overlap. Pinning is bounded and pooled; excessive page locking is counterproductive. Do not assume copy engines, concurrent kernels or overlap are available; inspect device properties and profile. See [NVIDIA CUDA Best Practices, asynchronous transfers](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/#asynchronous-and-overlapping-transfers-with-computation).

```text
slot A: H2D(A) -> compute(A) -> D2H(A) -> completion(A)
slot B:          H2D(B)       -> compute(B) -> D2H(B)
CPU:    prepare/pack next batch while device runs; write completed earlier batch
```
The timeline is a possible overlap, not a guarantee. Inter-stream grid-build completion requires an event dependency; grid leases remain valid until every consumer finishes. Host staging is immutable during H2D, device and host output buffers cannot be read or reused before the proper event, and slot recycling must wait for all device consumers. Never equate a returned enqueue or a timed-out host call with device completion. Avoid global device synchronization in the normal hot path; use slot/job events and safe shutdown synchronization as appropriate. Use CPU fallback only when explicitly requested and supported, not after a CUDA error by default.

Cache key includes prepared receptor/state hash, profile/parameter hash, grid box/spacing/boundary/precision/algorithm and device context. Build deduplicated pending entries; failed entries propagate to waiters, with explicit bounded retry. Evict only entries with zero outstanding lease references after relevant events. Receptor affinity is useful but cannot starve cold tasks. Heterogeneous workloads: dispatch to a device with warm cache and capacity when possible, else balance estimated remaining work and cache/upload cost. Keep cache per device; no assumption that peer access is enabled. Multi-GPU worker failure isolates affected attempts, preserves other workers and never changes the granted device set.

## 6. Lifecycle, cancellation, retries, and shutdown

Suggested internal states: indexed → admitted → preparing / waiting-receptor → typed-ready → reserved → enqueued → device-complete → validating/writing → completed. Terminal alternatives are failed or cancelled; partial run status follows the existing CLI contract. A task cannot be reserved by two workers. Batch ticket binds each task and attempt to the device/slot; device completion and output publication are different events. On failed prep/typing, skip CUDA entirely and produce a terminal diagnostic. On pre-launch OOM, shrink concurrent batch width without changing task budget; if a single task cannot fit, fail it. After device work begins, retry only under declared whole-task restart policy, record prior consumed compute and distinct attempt; do not merge incomplete attempt candidates silently. Preserve RNG identities and avoid duplicate terminal success. Coordinates alone are not a resume checkpoint.

On user cancellation: stop new admission, cancel or drain preparation at safe boundaries, mark queued unstarted tasks cancelled, stop device work at validated chunk checkpoints or allow in-flight work to finish, and drain/quarantine output according to policy. Never release an in-flight buffer or cache lease merely because cancellation was requested. A cancelled run remains cancelled even if some results are usable. End-of-input and cancellation are different messages. On normal EOF, all admitted tasks must eventually reach terminal state, all partial batches must flush and all accepted writes must be committed; final manifest reconciles input IDs/child tasks, failures, attempts and outputs. Shutdown closes producers, drains consumers, joins process/thread workers and waits for outstanding GPU work or safely handles a failed context. No final success while outstanding results are unaccounted for.

## 7. CLI/config proposals (not implemented)

Reconcile exact flag spellings with [CLI and artifacts](cli-and-artifacts.md). Keep operational controls separate from scientific docking arguments.

| Proposed control | Purpose |
| --- | --- |
| --prep-workers | Bounded optional preparation pool size |
| --io-workers | Bounded read/write concurrency |
| --devices | Selected visible device ordinals |
| --batch-target / --batch-max-wait-ms | Throughput target and small/rare batch dispatch rule |
| --max-ready-items / --max-ready-bytes | Prepared queue limits |
| --host-memory-budget / --pinned-memory-budget / --device-memory-budget | Separate checked resource budgets |
| --inflight-per-device | Bounded GPU slots |
| --on-error / --output-order | Explicit continuation and stable output policy |
| --pipeline-profile | Sequential reference or streaming static; adaptive only after measurement |

Defaults are not frozen: choose conservative initial operational values from available CPU affinity, memory and actual workload. Log resolved values and units in run manifests. Never silently downgrade requested scoring/optimizer or shrink scientific budget when operational resource flags are tight. The prepared-only path has no Python requirement; raw adapters are selected explicitly or via named auto policy.

## 8. Metrics, throughput model and experiments

For steady independent tasks with sufficient work and ideal overlap, throughput is limited by the slowest effective stage: min(preparation records/s, device completed tasks/s, output committed tasks/s), with task units matched to the same workload. Actual wall time also includes pipeline fill/drain, grid setup, transfer, queueing, retries and contention. A speedup from overlap is not guaranteed; a GPU-bound case may gain little. Monitor per-stage service time/queue wait, queue occupancy in bytes/items, CPU utilization, prep cache and grid cache hit/miss/build time, worker crashes, GPU utilization/idle reasons, H2D/compute/D2H/event timing, achieved concurrency, writer lag, total tasks/attempts/failed statuses, peak RAM/pinned/VRAM and time to first *committed* result. Use profiler/Nsight timelines and device events, not summed overlapping event durations as wall time. Separate warm/cold cache runs; include failed/rejected records and preparation time in throughput accounting.

Compare sequential (all prepare then execute then write), streaming with one GPU slot, bounded double buffer, then optional adaptive batching/multi-GPU. Same input bytes, preparation profile, fixed scientific budget and seeds, same precision/algorithm and result validation. Sweep CPU workers, queue limits, batch target/wait and slots independently; do not change multiple knobs and attribute all speedup to one. Workloads: one ligand/latency; one receptor many varied ligands; many paired receptors with grid turnover; skewed long torsion cases; raw/fully prepared/mixed failure and slow output. On target hardware compare 1/2/4 visible devices where allocated, and report fixed-work scaling plus CPU/I/O limits. Keep upstream Uni-Dock paired_batch comparator where applicable; no novelty or performance claim before measurement.

## 9. Implementation and regression gates

Use one scheduler implementation with pluggable producers/device worker interfaces so mock CPU tests exercise orchestration independently of CUDA. Do not add a second competing runtime or duplicate scientific search implementation. Add code in the existing crate/module responsible for runtime scheduling; extract a new crate only with a concrete need. The following are acceptance refinements of existing work IDs, not a new independent numbered backlog.

| Work | Deliverable and evidence |
| --- | --- |
| FD-010.01 | Stable identity, bounded byte/item credits, scheduler event loop and compatible microbatch assembly; prepared producer and mock GPU/writer; finite manifest preflight |
| FD-010.02 | Static threshold/age/EOF/fairness and shape bucketing; hard memory checks; benchmark width and wait |
| FD-010.03 | Streaming prepared pipeline, independent output, event-owned staging leases; one-slot reference then measured overlap; raw adapter hooks |
| FD-010.04 | Ledger, retry/cancel/drain and exact accounting; no duplicate/lost tasks, bounded memory and no deadlocks under failure |
| FD-015.06/.07 (PR #3) | Optional bounded long-lived raw prep workers and cache integrated as a producer; real generated artifacts validated by strict importer, no all-prepared barrier |
| FD-011.01/.02 | Receptor-ready dependencies, cache leases, turnover and heterogeneous paired tasks; compare relevant upstream mode |
| FD-011.03/.04 | Per-device owners and capacity-aware dispatch, failure isolation, actual 1/2/4-device measurements where available |

Required deterministic scheduler tests use fake clock/events (not wall-clock sleeps):
- Below target before deadline: hold; at target: dispatch; at max wait: dispatch nonempty tail; EOF: flush all remaining valid work even if groups differ.
- First ready work starts while another preparation task remains blocked; independent receptor group progresses when another receptor fails/loads.
- Rare/small bucket ages into service amid continuous hot bucket; large group cannot block all smaller tasks; impossible single-task capacity terminates.
- Incompatible scorer/grid/type/precision never share an ordinary batch; exact allocation includes padding and multiple in-flight slots; overflow and oversize reject.
- Slow GPU / slow writer: upstream backpressure, bounded bytes, all in-flight results have reserved capacity; release after consumer completion, not launch return.
- Out-of-order completions, duplicate input IDs, stale attempt completions, partial OOM split, toolkit crash, invalid chemistry, device error and writer failure yield explicit terminal accounting; stale results cannot overwrite committed task output.
- Cancel before admission, during prep, while queued, while device active and during write; no use-after-free, lost task rows or false success. Close/flush with all tasks invalid and empty input (declared policy) also tested.
- Same per-task scientific config and logical RNG keys regardless of scheduling/batch split/device assignment; compare results within declared reproducibility scope. Cache changes invalidate expected keys and busy entries cannot evict.

Real GPU gates: event/stream lifetime tests with sanitizer or equivalent, numerical/pose validity and per-task outputs against serialized baseline, device and host memory peaks, no leaked leases on error, useful end-to-end throughput/latency vs sequential and single-slot baseline. Do not require GPU tests from mock-only CI or claim speedup from the diagram. No runtime, numerical or throughput implementation is added by this specification.
