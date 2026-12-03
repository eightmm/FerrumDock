# Scoring hot-path optimization — preserve classical semantics

Status: proposed FD-003/004/005/009 experiment plan, base 41b69f27.
Do not change the mathematical objective or traditional atom typing
as a side effect of performance work. Vina/Vinardo/AD4 compatibility
and own experimental scoring are separate workstreams.

## Current evidence

- `device/fd-cuda-kernels/src/lib.rs::fd_vina_build_grid_checked_f32` (plus
  `fd_vina_build_grid_f32`) tiles receptor sites in shared memory
  but scans all sites per grid node and probe class. The Rust kernel
  uses FP64 distance/sum and `exp_neg_f64`; stored maps are FP32.
- `fd-cuda/src/grid.rs::build_grid_on_device` validates grid outputs on device via a
  4-byte `nonfinite_flag` inside `fd_vina_build_grid_checked_f32` instead of
  copying the whole grid back to the host.
- `pair_eval_profile` in the CUDA Rust device crate computes distance,
  radius sum, interaction flags and exponentials for each movable
  intraligand pair. The cooperative local optimizer includes warp
  reductions and atomic Cartesian gradient accumulation.
- FD-009 historical grid wall time on one Blackwell Max-Q is around
  130–272 ms for four complexes and tested profiles; this is not a
  current Rust-kernel profile or a new speedup measurement.
  [Report](../benchmarks/fd009_optimizer_report.md).
- CPU direct final refinement exists. It loops over receptor sites
  in `fd-scoring/src/molecular.rs`. Use existing CPU references and
  grid identity rather than a second scoring system.

## P0. Profile before modifying

Pin artifact (bundled Rust PTX SHA-256), GPU/driver, fixed starts,
exact scorer and optimizer, same inputs/box and numerical conventions.
Collect stage wall/device times for grid build, receptor lookup,
intraligand pair evaluation, Cartesian/pose gradient, line-search
trials, preparation, memory transfers and output. Use representative
small/high-torsion ligands, small/saturated batch, warm/cold cache,
one-receptor/many-ligand and paired-complex workload. Include actual
evaluations and failed work. Use Nsight where available; if not, report
instrumented stage timing and limitations. Do not mix compiler changes
or optimizer changes in the first scoring comparison.

## P0-A. Spatial-binned grid construction

Build one bounded receptor cell list / spatial hash on the host or
device, keyed by receptor geometry and cutoff policy. Reuse the same
concept for CPU direct refinement if beneficial. Query all cells that
can contain an atom within the exact center-distance cutoff. Preserve
original site IDs; validate empty cells, negative coordinates, cutoff
boundaries, nonuniform boxes, near-equal FP32 quantization, duplicate
sites and overflow. Validate candidate membership against brute force.
An outside-box receptor atom can still contribute to a nearby grid
node. Preserve exact supported cutoff behavior and deterministic
summation policy or document reduction-order tolerance; do not cull
by pocket selection or approximate nearest-neighbor lists.

First preserve current FP64 accumulate/FP32 store path and existing
cutoff comparisons. Squared-distance prechecks may skip unnecessary
sqrt only if rounding-boundary cases are covered by a conservative
guard and exact old decision; test both sides of cutoff and singular
status. Explore reusing distances across probe types and allocating
only required maps only after correctness. If selective maps are used,
define a checked type-to-channel map and cache identity; never reuse an
incomplete map for an unsupported ligand. Compare spatial index
construction/upload plus build time, not just device inner loop.

## P0-B. Intraligand pair evaluation

Precompute radius sum, pair eligibility flags and profile-specific
constant coefficients where scientific semantics are unchanged.
Pack checked pair indices/parameters once; compare AoS/SoA and
coalescing based on profiling. Reuse existing cooperative reductions
and examine gradient atomics/warp contention. Compare with the
original arithmetic and all required statuses, including zero/near-zero
distance and nonfinite/invalid input. Keep topology exclusions and
variable-distance membership identical.

Intraligand energy is invariant to exact rigid translation/rotation.
Explore local-frame evaluation or cached intra energy only when
torsion state, graph, scorer parameters, precision and invalidation
are identical. Rigid transforms in FP32 may round differently; define
and test numerical tolerance. Transform Cartesian gradients correctly
and preserve torsion projection; no stale cache after torsion changes.
Incremental torsion-subtree recomputation is later if actually useful.
Do not assume one GPU optimization benefits every ligand complexity.

## P1-A. Device-side finite checks and data movement

Replace full-map readback used only for validation with a checked
device reduction/status (finite/nonfinite plus optional first invalid
index); read back the status after the correct event. Do not omit
validation, mark a failed map resident, reuse an unfinished buffer,
or change existing explicit map export functionality. Reuse workspace
and buffer lifetimes in the existing runtime, keep cache identity
scientific and record actual H2D/D2H and end-to-end memory behavior.

## P1-B. Energy-only Armijo trial path

For Armijo-only step selection, trial acceptance requires objective
value; an accepted point still needs a matching gradient. Split the
current joint evaluation only where appropriate. Retain the same
geometry, penalty, cutoff, finite/status rules and accepted-step
sequence within numerical tolerance. Account separately for
energy-only calls, joint energy/gradient calls, accepted-gradient
calls and all actual attempted evaluations. Reserve budget before
launch; no free rejected or speculative trials. For Wolfe/CLS
variants needing derivative information, use their actual requirements,
not this shortcut. Compare at same accepted starts/quality; if the
first trial usually succeeds, fused evaluation may remain superior.
Coordinate with #16 and FD-009 without changing the local optimizer
or global-search choice at the same time.

## Conditional P1-C. Pair lookup tables and precision

Only if profiling shows expensive transcendental evaluation is a
meaningful bottleneck, compare analytic baseline versus one bounded
linear or cubic Hermite LUT for the same potential. Derive gradient
from the actual interpolated energy (Hermite using consistent endpoint
values/slopes); no independent approximate gradient table. Define
domain, near-contact behavior, piecewise kinks, cutoff and out-of-range
policy. Track table resolution, error, memory/cache cost and parameter
identity. Upstream table parity requires its own reference fixtures.
Approximate arithmetic and LUT interpolation are new numerical modes,
not silently interchangeable exact scoring. Validate at both pair and
pose levels, including line-search convergence and end-to-end docking
success. No blanket fast-math, FP16, or changed cutoff.

## Keep numerical research separate

Trilinear grid energy is continuous but gradients can jump at cell
boundaries. Smooth cutoff, smooth ramp, tricubic/B-spline interpolation
and new interaction terms may change the evaluated landscape. Do not
modify Vina/Vinardo/AD4 silently to improve convergence. If an experiment
changes the scientific objective, use an explicitly distinct versioned
research profile, with independent quality and derivative validation.
Prioritize the element/feature custom score lane for such experiments.
AD4-specific computation must follow its validated reference contract.

## Acceptance

- Exact candidate/pair membership and scientific identity, preserved
  old defaults and unsupported/error handling.
- Component energies and gradients against independent CPU oracle and
  previous validated device kernel, existing tolerance, finite
  differences, boundary and pathological cases. Do not loosen a
  tolerance merely to pass an optimization.
- Matched actual work and matched pose-quality comparison; kernel and
  wall timing, cache behavior, memory, full preparation/grid and
  final output included. Report p50/p95, per-complex deltas, all failures,
  hardware/toolchain/source/PTX hashes and warmup. No kernel-only speedup
  presented as docking improvement.
- Benchmark on held-out representative workloads. Promote only measured
  improvements with no material scientific regression. Keep each
  optimization independently reviewable; no arbitrary grid x precision
  x LUT x optimizer Cartesian-product sweep.
- First implementation: profiling and spatial-bin grid builder, then
  the pair precompute experiment. Other tasks are conditional on measured
  bottlenecks. No AI or new scoring terms in this performance lane.

No implementation, test, GPU timing or performance gain claimed by
this document.
