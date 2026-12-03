# CUDA backend specification

Status after owner-authorized Wave O17. Rust-authored bundled PTX is the sole
CUDA kernel implementation and provenance (`rust-bundled`). `fd-cuda` implements driver loading, device discovery,
pair and grid evaluation, device grid construction and batched local
optimization. `ferrumdock status` reports build support. Explicit CUDA
execution probes the driver and device at runtime.

O17 removed the former seven-file CUDA C++ source/PTX implementation and the
`--cuda-kernels` selector. The historical CR-08 comparison retains the measured
Rust-vs-C++ evidence and unresolved parity gap; the owner decision selected the
backend without claiming the broader promotion gates passed. Compute Sanitizer
was unavailable on the O17 host, and wider CUDA validation remains open.
`--cuda-mapping` and opt-in `--resident-mc` remain separate controls.
`fd-cuda::heterogeneous` host packing is kernel-language-neutral.
[CUDA Rust migration](cuda-rust-migration.md),
[Device search increment](device-resident-search-next.md),
[Recorded validation](release-checklist.md)

See [architecture.md](architecture.md) for scope, [chemistry-and-scoring.md](chemistry-and-scoring.md) for the numerical objective, [compatibility-and-validation.md](compatibility-and-validation.md) for correctness gates, and [implementation-backlog.md](implementation-backlog.md) for canonical task IDs.

## 1. First useful backend

The CUDA baseline includes batched energy and gradient evaluation for
validated, prepared molecular inputs, with one receptor and one GPU per
evaluation batch. Host Rust owns validation, scheduling, resource lifetime
and diagnostics. Rust-authored bundled PTX implements the numerical kernels.

The backend must meet these requirements.

- Accept normalized typed data, not parse chemistry or PDBQT on the device.
- Keep CPU-only build/test paths usable without a CUDA toolkit or GPU.
- Report build support, runtime/driver availability, device availability, and workload support separately.
- Reject a requested unavailable or unsupported GPU path without silently running a CPU demo.
- Evaluate the same declared objective and derivative as the CPU reference.
- Return per-pose outcomes and actual completion information.
- Measure useful batch sizes and complete transfer/setup cost before claiming acceleration.

## 2. Optional build and version record

Ordinary builds embed the Rust-authored bundled PTX. The Rust driver loads the CUDA Driver
API dynamically for explicit CUDA execution. The isolated Rust PTX generator
produces artifacts separately; the default build must avoid invoking that
generator, probing a GPU, downloading a toolkit or
linking CUDA libraries. [Kernel build and provenance](../kernels/README.md)

The CUDA build must pin and record:

| Item | Required record |
| --- | --- |
| FerrumDock source | Commit, dirty-state flag, enabled features, kernel/source hashes |
| Rust side | Rust compiler, target, build profile, FFI dependency versions if introduced |
| Native side | Rust device compiler/toolchain used to produce the checked-in PTX artifact |
| Device code | Target architecture list, native binary versus PTX/JIT path, compilation flags |
| Numerical policy | Scalar/accumulator precision, fused-operation and relaxed-math flags |
| Runtime | Driver/runtime versions, device identifiers, actual capability/properties used |
| Scientific reference | Scorer/typing/grid versions and pinned upstream revision |

Do not hardcode a developer's GPU model into the only build path. Fail with a specific diagnostic when a selected architecture or runtime capability is unsupported. Toolkit compatibility and packaging policy must be decided from an actual supported build matrix; this document does not invent a minimum CUDA version.

## 3. Validated host data and device layout

Keep a canonical host representation as the source of truth. Conversion to a device layout is explicit, versioned, and testable. A structure-of-arrays layout is an initial candidate, not an accepted performance conclusion.

| Device data group | Proposed contents | Validation before upload |
| --- | --- | --- |
| Atom arrays | Coordinates, XS type IDs, optional scorer-specific charges | Equal lengths, finite values, supported IDs and precision |
| Ragged molecule data | Atom/ligand/receptor offsets and original atom maps | Monotonic offsets, correct sentinel, checked ranges, reversible identity |
| Geometry | Rigid-fragment membership, torsion axes, subtree indices | Valid topology, valid indices, no unsupported closure constraints |
| Interaction lists | Internal pair indices, exclusions, receptor associations | No self/duplicate pairs, correct scorer-specific membership |
| Grid data | Typed channels, origins, spacings, extents, cache identity | Positive spacing, checked shape/products, matching objective and receptor |
| Pose data | Translation, orientation, torsions, trajectory identity | Valid quaternion policy, dimension/offset consistency |
| Workspace | Gradients, optimizer state, random state, status/counters | Capacity for the declared batch and algorithm |

Check all size additions, products, and integer conversions before allocating. Validate the largest referenced index against the actual allocation, not only the declared molecule count. A compact `u32` device index is acceptable only after verifying that all counts/offsets fit it; otherwise select a supported wider layout or reject the workload. Padding bytes and inactive lanes must never be interpreted as additional atoms.

Preserve host identifiers even when sorting/bucketing changes device order. Keep an explicit permutation and inverse map. Conversion should not retype atoms, remove hydrogens, change charges, or rebuild pair exclusions.

## 4. Rust PTX launch boundary

The current Rust PTX entrypoints are loaded through Rust launch wrappers in
`fd-cuda`'s driver. The following design rules apply when extending that
boundary with new descriptors and execution modes.
[Rust PTX manifest](../kernels/rust-ptx/manifest.json), [Driver](../crates/fd-cuda/src/driver.rs)

| Boundary field | Proposed representation | Required rule |
| --- | --- | --- |
| ABI layout | Fixed-width version and structure-size fields | Reject incompatible versions/sizes; reserve fields explicitly |
| Runtime/context | Opaque handle owned by the Rust wrapper | Created/destroyed through the same implementation |
| Buffer view | Pointer/handle, element count, dtype, layout/stride | State host/device location, mutability, alignment, and byte extent |
| Batch descriptor | Counts and pointers to fixed-layout arrays | Checked offsets; no hidden per-object heap ownership |
| Execution context | Device identity and explicit stream handle | Same context/device as buffers; declared borrowing lifetime |
| Completion | Opaque event/job handle | Query/wait establishes when outputs and release are valid |
| Errors | Fixed code plus retrievable diagnostic and per-pose status | Launch, asynchronous, numerical, and input failures remain distinct |

Do not pass a Rust `Vec`, `String`, reference-counted object, trait object, or compiler-layout enum directly across this ABI. Use fixed-layout representations and explicit lengths, with ownership documented on every call. Native exceptions and Rust panics must not unwind across the boundary. Keep unsafe code in the smallest wrapper whose invariants can be reviewed; existing CPU numerical crates remain safe Rust.

Use fixed layouts and test size, alignment, and field offsets against the device entrypoint contract. Do not use packed layout to conceal an alignment mismatch. Define enum discriminants and reserved-field values explicitly. A Rust handle is not automatically safe to share across threads; document context/thread ownership and establish the conditions for any `Send`/`Sync` implementation.

A submission borrowing input buffers must keep them alive and immutable until the returned completion condition is reached. A caller cannot mutate or free those buffers simply because the enqueue call returned. An output allocation cannot be read by the host before completion. The API must specify whether it owns a stream or borrows one and whether a call synchronizes.

## 5. Streams, allocations, and lifetime

CUDA operations in one stream are ordered, while cross-stream dependencies require explicit coordination. Enqueueing work is not evidence that it has completed. Use events or appropriate synchronization at ownership and result boundaries; see NVIDIA's [asynchronous execution guide](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/asynchronous-execution.html).

The proposed resource hierarchy is runtime/context → stream/job → buffer leases and completion events. Keep buffers retained while any job can access them. An allocation cache may reuse a buffer only after all recorded consumers complete. Errors and cancellation must follow the same rule.

Start with a simple explicit allocation strategy that is easy to validate. A stream-ordered pool is a later implementation choice. If using asynchronous allocation/free, ensure ordering across **every** stream that uses an allocation; allocation in one stream does not automatically make unordered access in another safe. NVIDIA documents those requirements in its [stream-ordered allocator guide](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/stream-ordered-memory-allocation.html).

Release policy must be defined for normal completion, early return, native errors, and dropped Rust handles. Defer release to an established completion event or use an explicit synchronization policy. Do not rely on “Drop happened on the host” as proof that the device stopped using memory. Context teardown and unrecoverable device errors require a distinct terminal state that blocks reuse of invalid resources.

## 6. Kernel development order

| Stage | Device work | Gate |
| --- | --- | --- |
| K1 | Read-only batch evaluation for simple typed fixtures | Bounds/error handling and CPU energy agreement |
| K2 | Rigid/torsion coordinate transforms | Distance/subtree invariants and matching coordinate conventions |
| K3 | Direct energy and Cartesian gradient | Term-level agreement and analytic derivative checks |
| K4 | Grid lookup and parameter-gradient projection | Same interpolation derivative; correct `J^T g_X` |
| K5 | Local optimizer direction, trials, and state update | Matched starting-pose experiments with explicit budgets |
| K6 | MC mutation, minimization, acceptance, and candidate retention | Reproducible trajectory identity and real pose validation |

K1–K4 describe the FD-004 prototype scope. The current CUDA baseline also
implements device local optimization (K5). Device-resident MC (K6) is the
next search stage and retains its own validation gate.

Grid energy and gradient must come from the same interpolation formula. Direct-pair derivatives and grid-interpolated derivatives are different references. A gradient sign error, invalid torsion axis, or lost atom permutation can appear to be an optimizer failure; test these below the optimizer layer first.

### Device validation and status protocol

Host validation establishes legal dimensions and ownership, but kernels must still guard padded lanes and any derived range/index that can exceed the batch layout. Check range arithmetic before narrowing integer types. Validate finite intermediate values at meaningful boundaries, especially geometry, accumulated energy/gradient, and accepted optimizer state.

Use a per-pose status/error record plus a batch completion status. Define an error code and offending operation/index where practical. Do not use zero energy, a very favorable sentinel score, or an uninitialized output as the error channel. Invalid lanes must obey the same synchronization participation rules as other lanes; a guard must not strand peers at a collective/barrier. Reductions should exclude invalid contributions explicitly while ensuring the pose is marked failed.

An invalid **trial evaluation** is not automatically a failed trajectory. A local optimizer can count and reject a nonfinite trial, then backtrack while retaining its valid accepted state. Evaluation statuses must be scoped/reset per request so that a rejected trial does not permanently poison the next evaluation. A nonfinite initial/accepted state, exhausted recovery policy, or runtime error has a separate solve/job failure path.

After completion, the host checks both runtime completion and numerical statuses before consuming results. A successful launch status alone does not validate an asynchronous kernel or its numerical outputs.

## 7. Parallel mapping and precision

Compare thread-per-pose, warp-cooperative, and block-cooperative variants on representative atom/torsion counts. Record occupancy-relevant resource use, reductions, memory access, and batch-size sensitivity. Split work by ligand/trajectory/atom only when the mapping avoids excessive duplicated data or synchronization.

The CUDA baseline uses FP32 for pose scoring and local optimization. The
receptor-grid builder accumulates in FP64 and stores FP32 values. Use the
FP64 CPU reference to validate changes to precision or math flags. Record
accumulator type and reduction order, and check errors in pair evaluation,
reductions, grid interpolation, geometry and optimizer history. Compare both
individual pair terms and their accumulated molecular energies.

Kernel fusion, CUDA Graphs, persistent kernels, texture access, and specialized size buckets are optional optimizations. A larger fused kernel can increase per-thread state and reduce useful parallel work. Select a design from measured runtime and memory behavior, not the number of kernel launches alone.

## 8. Per-trajectory state and work accounting

When MC search moves onto the device, every trajectory needs a stable identity, current/best state, energy/gradient, optimizer state, termination code, random state, and consumed work counters. The identity must survive bucketing and compaction.

Randomness should be associated with the declared seed, stable task identity (including preparation variant and replicate), trajectory identity, and versioned generation scheme, not whichever lane happens to execute a pose. Reordering work must not accidentally reseed chains or duplicate their random streams. This design goal does not promise bitwise results across compilers or reduction layouts.

Finished or failed trajectories become inactive through explicit masks/statuses. A compaction step must move every associated state consistently, including optimizer history and counters. Outputs retain original IDs and termination reasons. A failed trajectory must not contribute an uninitialized energy to top-k selection.

Evaluation budgets count work actually consumed, including failed finite trials and line-search evaluations. A larger number of shorter chains is a changed search policy and must be disclosed. Never reduce a trajectory's scientific budget invisibly to fit a launch or time limit.

## 9. Capacity, failures, and cancellation

Estimate peak allocation before submission: immutable receptor/grids, typed molecular arrays, all live pose buffers, pair lists, optimizer history, temporary reductions, output staging, and overlap/double-buffer storage. Include padding and concurrent in-flight batches. Use checked arithmetic and configured capacity limits.

The current CPU full-BFGS reference caps dimension at 256; one full `256 × 256` FP64 inverse Hessian occupies 512 KiB. That is a CPU guard and a storage calculation, **not a GPU dimension limit, VRAM budget, or selected storage policy**. GPU capacity depends on actual active trajectories, matrix representation, precision, and all other state. Shared memory/register usage must be measured separately from global allocation.

| Failure | Required behavior |
| --- | --- |
| Invalid input/layout/type | Reject before launch with location and reason |
| Insufficient capacity/OOM | Return required/available context where known; optionally retry a declared smaller batch preserving the same work |
| Launch/configuration failure | Mark job failed; do not report numerical success |
| Asynchronous device failure | Surface on query/wait; invalidate unsafe results/resources |
| Nonfinite trial evaluation | Mark the trial invalid, count its work, and let the declared optimizer reject/backtrack without overwriting accepted state |
| Nonfinite initial/accepted state or unrecoverable numerical failure | Mark the solve failed; retain only independently known valid state if available |
| Evaluation/iteration limit | Return a distinct budget termination, not convergence |
| Cancellation/deadline | Stop at defined safe checkpoints and mark incomplete outputs explicitly |

Reducing batch size may be an operational retry. Silently reducing chains, local iterations, retained candidates, or the precision contract is not. Record retries in the manifest. For partial completion, return completed IDs plus explicit incomplete/failed IDs and a non-success completion state. Do not mix partial and complete throughput claims.

Distinguish a pre-submission allocation retry from a retry after work started. The latter needs a recorded attempt identity and actual consumed-work accounting. Restarting a task may repeat its declared seed/budget, but must not count earlier incomplete candidates twice or omit retry time. Resume requires a validated full-state checkpoint; coordinates alone are not sufficient. Until resume is implemented, mark the incomplete attempt explicitly and either restart the whole task under the declared policy or fail it.

Device evaluation, local-solve termination, and run status are separate layers. Finishing a declared search budget can complete a run even when individual local solves hit their limits. Map outcomes to the proposed lifecycle in [cli-and-artifacts.md](cli-and-artifacts.md): user cancellation remains `cancelled` even if usable partial poses are saved, and mixed-task continuation yields `partial` only under an explicit policy. An event signaling completion does not itself mean that the run succeeded scientifically or operationally.

Device-wide immediate preemption is not an assumed cancellation mechanism. Prefer bounded work chunks/checkpoints that permit cooperative stopping without invalidating memory lifetimes. A host timeout alone does not prove that device work has stopped.

## 10. Profiling and promotion evidence

Collect a correctness report before optimizing. Then measure device compute with correctly scoped events and complete wall time with synchronization at the declared endpoint. For multiple streams, include all dependencies of the timed batch; one stream's event interval does not automatically cover independent work elsewhere. Report cold initialization/JIT/setup and warm steady state separately.

Use the FD-005 measurements when profiling follow-up changes. Record whether
time is spent in preparation, upload, grid build, transforms, energy/gradient,
reductions, optimizer/line search, output or scheduling. Record distributions
by molecule size, torsion count and batch size. Evaluate molecular docking on
representative complexes. [FD-005 report](../benchmarks/fd005_blackwell_report.md)

Same-grid heterogeneous launches, paired heterogeneous receptors and physical
multi-GPU execution have separate validation gates. Multi-GPU scheduling must
preserve deterministic task identities and manifest records. Include host
preparation and output when measuring end-to-end scaling.

## 11. Mapping to implementation tasks

Canonical status and ownership live in [implementation-backlog.md](implementation-backlog.md); this specification adds detail without creating a second completion ledger.

| Canonical area | Evidence required by this specification |
| --- | --- |
| FD-004.01 | Optional build, explicit availability, reviewed ABI/layout contract |
| FD-004.02 | Device ownership, stream/event lifetime, checked capacity and release behavior |
| FD-004.03 | Batched geometry/energy/gradient kernels against normalized inputs |
| FD-004.04 | CPU/CUDA errors, invalid inputs, asynchronous failure and finite-value gates |
| FD-004.05 | Mapping/profile comparison with recorded build/device/numerical settings |
| FD-005 | Reproducible prototype report and proceed/revise/pause decision |
| FD-006–007 | Bounded local/search state, stable RNG identity, candidate/termination integrity |
| FD-010–011 | Batching, heterogeneous receptors, and multi-GPU evidence after the baseline |

Unresolved choices for future execution modes include the minimum supported
CUDA environment, index widths for heterogeneous layouts, persistent versus
chunked search, and allocator policy. Resolve them with small measurements
and explicit decision records.
