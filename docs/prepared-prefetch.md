# Incremental prepared-input prefetch (FD-010.03)

This change adds an opt-in CPU producer to the actual single-device screen CLI. It
does not change scientific search effort, GPU kernel ABI, CUDA context ownership,
or the final task ledger. The owner thread keeps grid loading, search and output.
A zero-capacity channel allows one producer-held prepared task; an admission
retry may retain one additional deferred payload. These are in addition to
the admitted --max-inflight payloads. All producer work is joined before the
command returns. The sequential path remains the default and control.

`--prep-prefetch` overlaps prepared .fdmol validation/system construction with
docking and output. It is not raw chemical preparation or cross-ligand kernel
batching. Manifest identity preflight remains unchanged. The next ready task
is taken in manifest order, and existing work need not wait for a slow producer.
`--host-budget-mib` and `--device-budget-mib` configure the existing nominal
scheduler credits (defaults 65536 and 4096 MiB), not actual RSS or free-device
memory. Staging/deferred preparation and raw file reads are not hard byte
bounded by those estimates. A later increment must reserve measured/bounded
preparation allocations before work, use device free-memory headroom, and
separately account cache/temporary storage. No speedup is claimed.

Regression: compare sequential and prefetch output at fixed seeds, check the
resolved budget in batch metadata, and retain existing failure/cache tests.
Profile prep wait/first-result time/total wall time with prepared and later raw
inputs. Add independently owned output workers, cancellation/drain tests,
actual multi-GPU runtime and cross-ligand kernels in subsequent increments.
