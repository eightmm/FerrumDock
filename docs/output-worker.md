# Bounded screen output worker

Single-device CUDA screening can move completed search results and their
prepared molecules to a bounded CPU writer while the next search runs.
Automatic overlap requires multiple tasks and at least two in-flight slots.
The available CPU cores and the configured thread budget must cover the
CUDA owner, the writer, and any explicit prefetch producer. Other runs use
inline output by default. Older benchmark commands can request the writer
explicitly with `--output-worker`. The shard owner's CUDA context, grid
and device workspaces stay on its thread. The writer receives a copy of the
grid dimensions. The owner may continue preparing and searching while output
is produced. Output credits and host admission count remain held until the
matching write acknowledgement. The batch manifest requires acknowledgement
of all writes. A slow writer can block admission or submission through normal
scheduler backpressure.
Fatal worker failures withhold the batch completion marker and join workers.

The job channel has one waiting slot plus one active writer; acknowledgement
count is bounded by admitted tasks. Each active device shard has its own
optional writer. Unsharded screening uses one writer when enabled. Shared I/O
pooling, asynchronous CUDA transfer and cross-ligand kernel integration are
outside the CPU writer's scope. Compare wall time and output fidelity for
sequential execution and for prefetch with the writer enabled. Speedup and
GPU validation of this overlap remain unverified.
[Prepared prefetch](prepared-prefetch.md), [Multi-device runtime](multi-device-runtime.md)
