# WS08 [P1] — Accelerate scoring hot paths without changing the classical objective

Status: Draft implementation plan; no implementation or new test execution. Baseline: [209ee5d6](https://github.com/eightmm/FerrumDock/commit/209ee5d68b2d9070f3c08c3178e1e1556114f59d), inspected 2026-12-02. Scope: I01–I09. Dependencies: 01; 02 validated baseline kernels; 07 traditional per-profile reference; 05 layout/06 leases for device integration; 04 ledger and 10 line-search semantics; 12 benchmarking.

## Existing evidence

CPU ReceptorCellList is already integrated in fd-scoring/src/grid.rs and ad4_grid.rs. Do not implement CPU binning again. Current CUDA Rust and C++ grid builder tiles receptor atoms in shared memory but scans all sites per grid node and probe class. fd-cuda/src/grid.rs reads full grid back to host to reject nonfinite values. CUDA local optimization computes intraligand pairs and projected gradients repeatedly; cooperative warp path accumulates Cartesian gradients with atomics. FD-009 historical grid wall time is about 130–272 ms on one Blackwell Max-Q; no fresh profile establishes these as current bottlenecks. Read docs/scoring-hotpath-optimization.md (earlier #19, now main) and extend only unresolved device work.

## Incremental plan

| Task | Work and boundary |
| --- | --- |
| I01 | GPU spatial binning: reuse ReceptorCellList semantics and build a bounded checked cell-offset/index representation from receptor sites. Include all cells intersecting exact center-distance cutoff, even receptor atoms outside grid box. Preserve old distance/singularity/cutoff decisions, including FP32 input quantization; conservative squared check plus exact boundary fallback. Stable site IDs, deterministic summation policy or declared tolerance. Test empty, sparse, negative coords, overflow, cutoff boundaries against brute force. Include host build/upload cost. |
| I02 | Profile distance computation reuse across probe channels or node tiles while preserving per-type radii/flags and same FP64 accumulate/FP32 store convention; compare full build cost and register/shared memory pressure. |
| I03 | Generate required maps only where workload warrants, via checked explicit type->channel map and profile-specific key; missing required channel is unsupported rather than zero. Compare one-receptor/many-ligand reuse vs paired requests. |
| I04 | Precompute immutable per-pair radius sum, eligibility flags and constants; checked AoS/SoA packing with existing movable intra pairs; preserve exclusions and every status. Measure coalescing, bytes and local solver latency. |
| I05 | Intra energy invariant under exact rigid-body motion. Evaluate in ligand-local frame or cache only for identical torsion/graph/profile/precision; invalidate on torsion change. Correctly transform gradients and project into chart; explicitly account FP32 rounding. Incremental subtree updates only after proof and profiling. |
| I06 | Profile warp gradient atomic contention/reduction order; compare safe segmented/cooperative reductions with existing serial and warp reference. No races, no unstated deterministic guarantee; block mapping requires actual kernel evidence. |
| I07 | Device-side finite reduction/status with event-backed ownership, read small status instead of entire map. Preserve explicit export/read_values and invalid-map rejection; no reuse before validation or event completion. |
| I08 | Armijo trial objective-only path, gradient on accepted point, reuse accepted computations where correct. Same objective and validity/acceptance rules. Count energy-only, joint, gradient-only and failed/unknown actual work per WS04; include all speculative trials and reserved cap. Wolfe/CLS may require gradients; do not apply shortcut silently. |
| I09 | Conditional analytic vs one bounded LUT only if measured transcendental cost dominates. Define domain/kinks/endpoints/interpolation error and derivative of actual interpolated energy. Compare linear or cubic Hermite with consistent gradients; explicit numerical mode/version, no global fast-math or FP16 shortcut. WS07 owns true upstream table compatibility. |

## Scope and ordering

First profile fixed scorer/kernel/artifact/optimizer, warm/cold cache, small/large ligand, high/low torsions, single/saturated batches. Record stage timing, evaluation counts, grid memory/traffic, occupancy/spills/atomics and launch overhead (Nsight when authorized). Prioritize I01 and I07 grid cost, I04/I06 pair path; conditional items require measured bottleneck. Compare each isolated modification before combining. Reuse fd-cuda/src/{grid,local_opt,coop_dispatch,heterogeneous}.rs, fd-scoring/src/grid_binning.rs and existing device math. Device/fd-cuda-kernels/src/{abi,lib}.rs, Rust PTX/manifest and any C++ reference change require serial coordination with 02/05/07/09/10. 06 owns real async driver/copy/lease; use its interfaces, not duplicate them. 10 owns line-search algorithm, 08 owns equivalent energy-only evaluation optimization.

Do not change traditional atom labels, cutoff, weights or scoring definitions to speed up code. Smooth cutoff/interpolation that changes objective belongs to named research mode (09); exact optimizations should leave identity of scientific parameters unchanged while changing implementation artifact/cache version appropriately.

## Acceptance

- For each optimization, independent CPU oracle and previous verified device output agreement within predeclared justified tolerances; pair membership exact; grid nodes, sampled energy/gradient, clipping/status and finite-difference tests. Verify malformed spans/channels, singularity, nonfinite, boundaries and allocation failures.
- Live hardware test with source/PTX/driver provenance; no kernel launch if invalid. Record actual allocations and event dependencies, sanitizers or explicit missing capability.
- Actual matched work and matched pose-quality comparison, all errors included. Wall and device timing, warm/cold, stage p50/p95, memory, full preparation/grid/copy/output, search and convergence; no kernel-only speedup extrapolated. If a method is slower or inconclusive retain baseline. No factorial optimization sweep.
- Legacy profiles, result metadata, API and defaults remain unchanged when opt-in numerical mode absent. Document any numerical approximation as such; no loosening tolerances merely to pass.

## Review rule

Use existing FD/CR identifiers, recheck current main and active PRs before coding; no merge or default change is authorized by this design. Tests above are planned, not executed. This document-only PR changes only its own file. See [WS01 coordination #20](https://github.com/eightmm/FerrumDock/pull/20) and [WS03 common runtime #22](https://github.com/eightmm/FerrumDock/pull/22) for shared file ownership.
