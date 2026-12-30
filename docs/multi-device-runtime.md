# Experimental device-local multi-GPU screen runtime (FD-011)

`screen --devices` selects CUDA ordinals. With two or
more selected ordinals, each nonempty shard runs the single-device screening
loop on a Rust thread that constructs and owns its CUDA session, receptor grid
cache and local optimizer workspaces. CUDA handles stay on their creating
threads. The CLI checks that all selected ordinals are visible before
invalidating output. The default `--device-schedule static` assigns tasks deterministically by
estimated effort, then processes them in manifest order within each shard.
`--device-schedule dynamic` lets a healthy worker claim another window after
it finishes its current one. Each window contains consecutive manifest entries,
up to the smaller of `--max-inflight` and the task count divided by the device
count (rounded down, with a minimum width of one). A worker retains its grid allocations between windows.
An ordinal that fails initialization leaves unclaimed windows to its peers.
Without `--resume`, a static shard whose worker cannot initialize, or a
dynamic window left without any healthy worker, gets failed device rows.
With `--resume`, either condition instead stops batch publication with an
execution error. Unstarted tasks remain pending; already committed results
are reusable on retry with the same request. A healthy dynamic worker can
still claim the remaining windows. Normal task failures remain isolated.
Global output preserves manifest order and records device assignment;
fatal worker or invariant failures prevent publication of the completion manifest.

```bash
ferrumdock screen --backend cuda --devices 0,1,2,3 --manifest jobs.json \
  --out-dir results --device-schedule dynamic --prep-prefetch --max-inflight 4 --device-budget-mib 24000
```

The runtime divides nominal host byte credit by the selected device count.
Inflight count and device budget are per worker. The paired benchmark
measured peak child RSS and sampled device-wide memory usage. Those
measurements are separate from the nominal credits and do not isolate process
VRAM, cache or allocator overhead. Workers may rebuild the same grid on
different devices. Compatible tasks use the ordinary
screen packing and stream paths within each window. The dynamic screen queue
assigns unprepared windows without considering resident receptor grids or
measured free memory.

The two-device CLI integration test exercises static and dynamic scheduling.
It is ignored by default and requires two assigned visible devices. It passed
on one Linux node with 2× RTX 5070 Ti and one with 2× RTX 4070 Ti SUPER. On
each node, the prepared Vina resident-MC benchmark matched 32 tasks per arm
in each of two repeats. With static scheduling, the median one-device to
two-device wall-time ratio was 1.74× on the RTX 5070 Ti node and 1.72× on
the RTX 4070 Ti SUPER node.

Four-device scaling, dynamic-schedule throughput, and this paired workload
on other GPU types remain unverified. The single-device CR-06 cooperative
optimizer test failed on the RTX 4070 Ti SUPER and reproduced on the same
device. Its absolute thread-versus-warp mean-energy gap was 0.234, above
the required threshold of 0.2. The warp path had lower mean energy.
[2026-12-10 hardware report](../benchmarks/results/multigpu_validation_2026-12-10/RESULTS.md)

## Fixed-work qualification

Before promoting this runtime, verify the single-device gates, device
initialization failures, seeded task outputs, four-device scaling,
dynamic-schedule throughput, memory and output accounting for the target
configuration.

On an allocated Linux GPU host, build the release CLI and run
`python3 benchmarks/screen_scaling.py --gpus 4 --out /path/to/new-run`.
The default runs three fresh processes per condition on four distinct
prepared complexes and repeated seeds. Widths are 1, 2 and 4 devices, up to
`--gpus`. Width 1 runs the static schedule only, and wider runs use static and
dynamic. With `N` tasks per GPU (`--tasks-per-gpu`, default 16), strong scaling
runs the same `N` × `--gpus` tasks at every width. Weak scaling runs the first
`N` × width tasks of that list. Tasks cycle through the four complexes, and the
seed starts at 100 and increases by one after each cycle. Every trial uses
resident MC with exhaustiveness 8, 16 MC steps and 128 local evaluations.

Each trial records the command, full-process elapsed time and the child's own
resource usage:

- `host_peak_rss_bytes` is the child's peak RSS from `wait4`. Earlier children
  do not count, but on Linux the launcher's own peak RSS can set a floor, so
  treat the value as an upper bound. It is null when unavailable, including on
  other platforms.
- `user_cpu_seconds` and `system_cpu_seconds` are the child's CPU times from
  the same `wait4` record.
- `cpu_affinity` lists the CPUs allowed to the child, read just after it
  starts, or is null when unavailable.

The audit checks physical PCI devices, ordinal use, exact task IDs, evaluation
counts, configuration and pose/score files against the single-device baseline.
Every run must also report the `search_execution` that its command requested
and integer values for all native effort counters. A run that claims another
mode, such as `resident-lga` with null counters, fails. The runner stops at the
first failed trial, keeps it in the report, and reports medians and ranges only
after all trials pass. A single-device run uses `--gpus 1`. If CUDA exposes
fewer devices than requested, the run fails before any trial starts. This
runner measures offline throughput. It does not sample live GPU occupancy or
task-completion latency.
