# Bounded screen output workers

Single-device CUDA screening can move completed search results and their
prepared molecules to a bounded CPU output queue while the next search runs.
Automatic overlap requires multiple tasks and at least two in-flight slots.
The available CPU cores and configured thread budget must cover the CUDA
owner, one writer, and any explicit prefetch producer. Other runs use inline
output by default. The `--output-worker` flag explicitly enables a writer.
Each active device shard can use its own single writer when enabled. The
owner keeps its CUDA context, grid and device workspaces on its thread. The
writers receive owned CPU data, including a copy of the grid dimensions.

## Two-writer eligibility

On Linux, a non-journaled single-device CUDA screen uses two writers when
output workers are enabled, at least two tasks are pending, and
`--max-inflight` is at least two. The smaller of the available core count and
configured CPU thread budget must be at least three. The run must disable
overwrite, prepared-input prefetch and direct refinement. It must also
successfully create the `tasks/` directory while holding the output-root
lock. An existing task root or a failed creation keeps the existing
inline or single-writer policy. The batch manifest reports
`output_worker_count: 2` when the two-writer policy is selected.

Each writer must exclusively create its `tasks/<task_id>/` directory before
writing any artifacts. A failed claim is recorded as a task write failure.
For example, a task folder created by another process after the initial
output checks is left untouched. After a successful claim, each task uses
the existing per-file atomic rename sequence and artifact hashing.

The queue has one waiting slot and up to two active jobs, one per writer.
With just one writer, the queue has one waiting slot and one active job.
The scheduler's in-flight count and host budget still cap admission. Output
and host credits stay reserved until the owner processes the matching task
and attempt acknowledgement. A full queue can block submission. The owner
drains all writes before publishing the batch manifest. Fatal worker failures
withhold that completion marker and cause the owner to join the workers.

Runs using `--resume`, including journaled shards, retain the inline or
single-writer policy per device. The owner commits journal state when it
processes the write acknowledgement. Resume restores verified terminal
records and schedules unfinished tasks. If the journal is already finalized,
resume verifies the recorded batch artifacts and can recover their
publication without rerunning tasks.

## Matched NFS measurements

In job 2733, one RTX 5070 Ti and three host cores ran 257 identical tasks
with a 64 MiB scheduler host budget and 286,263 evaluations per run.
The two counterbalanced pairs matched task receipts, scientific effort and
every scientific artifact hash (`poses.pdbqt`, `poses.sdf`, and
`scores.tsv`). Peak process RSS ranged from 327.2 to 327.5 MiB.

| Matched NFS pair | One writer, wall time (s) | Two writers, wall time (s) |
| --- | ---: | ---: |
| 1 | 22.289 | 22.100 |
| 2 | 23.270 | 20.931 |

The baseline syscall profile in job 2730 measured 16.050 s for artifact
publication and hashing on NFS4 and 0.087 s on node-local tmpfs, excluding
run manifests. The wall-time improvements varied across the two pairs on
this NFS-bound workload. Concurrent publication-stage timings sum worker
time, so they can exceed elapsed wall time.

The baseline journal arm on NFS returned `EINVAL` when publishing the
journal header with `renameat2(RENAME_NOREPLACE)`. On node-local storage,
job 2735 verified that resuming a finalized journal preserved its original
batch manifest and single-writer policy and verified all 68 per-task
artifact hashes across 17 tasks.

[Prepared prefetch](prepared-prefetch.md) · [Multi-device runtime](multi-device-runtime.md)
