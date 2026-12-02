# Experimental device-local multi-GPU screen runtime (FD-011)

Stacked on PR #7. One Rust thread constructs/owns each CUDA session,
receptor grid cache and local optimizer workspaces; no CUDA handle crosses
threads. Existing single-device drive is reused inside each shard. All
selected visible ordinals are checked before output invalidation. Tasks are
assigned deterministically by estimated requested effort, then processed in
original order within each shard. Global output uses original manifest order
and records device assignment. Device init failures produce explicit failed
rows, normal task failures remain isolated; fatal worker/invariant errors
prevent a global completion manifest rather than fabricate success.

```bash
ferrumdock screen --backend cuda --devices 0,1,2,3 --manifest jobs.json \
  --out-dir results --prep-prefetch --max-inflight 4 --device-budget-mib 24000
```

Host nominal byte credit is divided by selected device count; inflight count
and device budget are per worker. Extra producer payloads and actual RSS,
free VRAM, cache/allocator overhead still require measurement. The current
policy is static sharding, not dynamic balancing or receptor-aware live
routing; each device may rebuild a grid. Within one device ligands still
execute serially. No speedup or live multi-GPU support is claimed. The two-GPU
test is ignored until real devices are available. Verify single-device tests,
device init failures, seeded task outputs, 1/2/4-device throughput, memory and
output accounting before promotion. Follow up with dynamic event-driven
DevicePoolRouter, shared preparation workers and cross-ligand kernels.
