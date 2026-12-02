# Experimental device-local multi-GPU screen runtime (FD-011)

`screen --devices` and `--device-ordinals` select CUDA ordinals. With two or
more selected ordinals, each nonempty shard runs the single-device screening
loop on a Rust thread that constructs and owns its CUDA session, receptor grid
cache and local optimizer workspaces. CUDA handles stay on their creating
threads. The CLI checks that all selected ordinals are visible before
invalidating output. Tasks are assigned deterministically by estimated
requested effort, then processed in original order within each shard. Global
output uses original manifest order and records device assignment. Device
initialization failures produce explicit failed rows. Normal task failures
remain isolated, and fatal worker or invariant failures prevent publication of
the global completion manifest.

```bash
ferrumdock screen --backend cuda --devices 0,1,2,3 --manifest jobs.json \
  --out-dir results --prep-prefetch --max-inflight 4 --device-budget-mib 24000
```

Host nominal byte credit is divided by selected device count; inflight count
and device budget are per worker. Extra producer payloads and actual RSS,
free VRAM and cache/allocator overhead still require measurement. Static shards
may rebuild the same grid on different devices. Ligands execute serially on
each device. Physical multi-GPU execution and speedup remain unverified. The
two-GPU integration test is ignored by default and requires two assigned visible
devices. Verify single-device tests, device initialization failures, seeded
task outputs, 1/2/4-device throughput, memory and output accounting before
promotion. Follow-up work includes dynamic event-driven `DevicePoolRouter`,
receptor-aware routing, shared preparation workers and cross-ligand kernels.
