# Experimental device-local multi-GPU screen runtime (FD-011)

`screen --devices` and `--device-ordinals` select CUDA ordinals. With two or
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
If no worker can initialize, every unclaimed task gets a failed row. Global
output uses original manifest order and records device assignment. Device
initialization failures produce explicit failed rows. Normal task failures
remain isolated, and fatal worker or invariant failures prevent publication of
the global completion manifest.

```bash
ferrumdock screen --backend cuda --devices 0,1,2,3 --manifest jobs.json \
  --out-dir results --device-schedule dynamic --prep-prefetch --max-inflight 4 --device-budget-mib 24000
```

Host nominal byte credit is divided by selected device count; inflight count
and device budget are per worker. Extra producer payloads and actual RSS,
free VRAM and cache/allocator overhead still require measurement. Workers may rebuild the same grid on different devices. Compatible tasks use
the ordinary screen packing and stream paths within each window. Physical multi-GPU execution and speedup remain unverified. The
two-GPU integration test is ignored by default and requires two assigned visible
devices. Verify single-device tests, device initialization failures, seeded
task outputs, 1/2/4-device throughput, memory and output accounting before
promotion. The dynamic screen queue assigns unprepared windows. It does not currently
choose workers by resident receptor grid or measured free memory.

## Fixed-work qualification

On an allocated Linux GPU host, build the release CLI and run
`python3 benchmarks/screen_scaling.py --gpus 4 --out /path/to/new-run`.
The default runs three fresh processes per condition on four distinct
prepared complexes and repeated seeds. Strong scaling holds all tasks fixed.
Weak scaling uses 16 tasks per selected device. Each trial records the
command and full-process elapsed time. The audit checks physical PCI devices,
ordinal use, exact task IDs, evaluation counts, configuration and pose/score
files against the single-device baseline. The report retains failed trials
and reports medians and ranges after all trials pass. A single-device run
uses `--gpus 1`. This runner measures offline throughput. It does not sample
live GPU occupancy or task-completion latency.
