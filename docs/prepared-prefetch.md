# Incremental prepared-input prefetch (FD-010.03)

`screen --prep-prefetch` enables one CPU producer per active screen shard. An
unsharded CPU or single-device CUDA run uses one producer. The shard owner
keeps grid loading and search, and writes results inline unless the optional
CPU output worker is enabled. Prefetch preserves scientific search effort,
the GPU kernel ABI, CUDA context ownership and final task accounting.
A zero-capacity channel allows one producer-held prepared task. An admission
retry may retain one additional deferred payload. These are in addition to
the admitted `--max-inflight` payloads. All producer work is joined before the
command returns. The sequential path remains the default and control.

`--prep-prefetch` overlaps prepared `.fdmol` validation and system construction with
docking and output. It is not raw chemical preparation or cross-ligand kernel
batching. Manifest identity preflight remains unchanged. Each shard takes the
next ready task in manifest order, and existing work need not wait for a slow
producer.
`--host-budget-mib` and `--device-budget-mib` configure the existing nominal
scheduler credits (defaults 65536 and 4096 MiB), not actual RSS or free-device
memory. Staging/deferred preparation and raw file reads are not hard byte
bounded by those estimates. A later increment must reserve measured/bounded
preparation allocations before work, use device free-memory headroom, and
separately account cache/temporary storage. No speedup is claimed.

Compare sequential and prefetch output at fixed seeds, check the
resolved budget in batch metadata, and retain existing failure/cache tests.
Profile prep wait/first-result time/total wall time with prepared and later raw
inputs. The runtime supports independently owned output workers and static
CUDA shards. Further cancellation/drain tests, physical multi-GPU validation
and cross-ligand kernel integration remain follow-up work.
[Output worker](output-worker.md), [Multi-device runtime](multi-device-runtime.md)
