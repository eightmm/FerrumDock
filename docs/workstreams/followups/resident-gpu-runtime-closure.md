# Execution handoff: resident GPU and optimizer hot path (P0)

Baseline c10ec36. ragged_mc.rs already supports host MC and ragged resident routing; do not recreate it. Existing WS05/06/14/15/16/24/25/30 contracts and #95 mapping feasibility apply. Historical 579 fixed-start poses: 139.559 ms ragged vs 165.797 ms sequential, 238 registers/thread, theoretical 16.7% occupancy; actual occupancy unmeasured. This is not end-to-end mixed screening proof.

## G1: establish a reproducible bottleneck profile
- On one allocated Blackwell device, freeze PTX/binary, inputs, mixed task shapes/torsions, starts, seed and evaluation budget. Measure cold/warm grid, packing/H2D/D2H, kernel and selection, achieved occupancy, register/spill/local memory, memory traffic, SM active, warp divergence, tail efficiency and tasks/s. Use existing fd-cuda examples, screen_scaling.py and WS05 test; Nsight when available, otherwise record unmeasured fields. Compare thread/warp and homogeneous/concurrent/ragged under identical work and topology.
- Prove current single-task vs packed vs split/tail results and counts; retain failed and unknown-work receipts. Test deterministic candidate/archive identity and explicit starts (including zero hidden retry).

## G2: optimize measured bottlenecks
- Reuse checked fd-cuda/{resident_mc,coop_dispatch,local_opt,cross_ligand,resource_mgr,async_exec}. Shrink live temporaries and split phases or use warp cooperation only when end-to-end profile supports it; explore opt01 history bounded workspace, scratch reuse, fragment-tree projection and exact cell-list/active-type pruning. Do not lower optimizer budget or widen tolerances to improve throughput.
- Choose mappings internally from resource feasibility + observed cost per DOF/batch; version resolver, conservative fallback only to another supported GPU mapping, not CPU. Retain scientific effort and stable output on split/retry.
- Connect explicit start upload to device state and archive. Once search selection has evidence, port only selected population/replica controller via WS24 primitives (no cross-ligand mixing). Maintain exact joint/value-only accounting and immutable RNG/task IDs. Keep LGA/CSA controls; do not port all speculative algorithms up front.
- Extend batching across ensemble/pocket grid identities only with checked descriptor ownership and equivalent selection; no global score comparisons across incompatible receptor states. Reuse bounded workers/cache and safely drain CUDA leases. Multi-GPU optimization is deferred to owner hardware scheduling, not blocking single-GPU work.

## Acceptance
Real single-GPU full screen at 1/16/64/256 and variable-size/tail batches, equal scientific effort and pose validity with declared parity policy; fixed-start numerical tests and fault-injection for launch/transfer/event/writer; no fake GPU CI. Report performance distribution, source/PTX/driver/device and regressions by ligand class, not just best throughput. Use pinned Rust/PTX build and workspace tests; benchmark improvement must outweigh complexity and preserve quality. No new exposed low-level knobs.
