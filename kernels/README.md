# CUDA scoring and local-optimization kernels

`fd-cuda` exposes explicit CUDA calls for analytic pair evaluation, device
receptor-grid construction, batched pose grid evaluation, and batched
`opt00`..`opt03` fixed-chart local optimization. `ferrumdock dock` and
`ferrumdock screen` expose experimental CUDA docking (`--backend cuda`) using
device grid building and batched local optimization (never falling back silently
to CPU; multi-GPU scaling remains unverified and device-resident MC is opt-in).

Rust-authored CUDA kernels with bundled PTX are the sole CUDA implementation.
The owner-authorized O17 cutover removed the former CUDA C++ sources and PTX.
Historical CR-08 evidence records parity differences; this cutover does not
imply broader CUDA validation. CUDA runs record `rust-bundled` provenance.
`fd-cuda::heterogeneous` host packing remains kernel-language-neutral.
[CUDA Rust migration RFC](../docs/cuda-rust-migration.md),
[Device search increment](../docs/device-resident-search-next.md)

The grid evaluator consumes an immutable receptor grid in `[type][z][y][x]`
order and prepared Cartesian coordinates in `[pose][atom]` order. Each pose
returns separate receptor, intramolecular, and search-box energies, their sum,
and the Cartesian derivative of that sum in the original atom order. Grid
coordinates are clamped per axis. The grid derivative is zero strictly outside
that axis domain and uses the adjacent cell slope at an endpoint. The search
box contributes `0.5 * k * excess²` on each exterior axis. Intramolecular pairs
use distinct in-range atom indices and each unordered pair is supplied once.
The final unsigned 32-bit grid-pose kernel argument selects the potential
(0 for Vina and 1 for Vinardo) and comes from the receptor grid.
A coincident pair contributes zero and sets the singular-pair status for its pose.

The grid kernels launch 128 threads per block. A thread, warp or full block
owns each pose depending on the selected mapping. The block uses four warps
to evaluate atom and pair spans and shared memory to combine their partial
sums. FP32 summation order can differ. Host-controlled BFGS and L-BFGS
support the same mappings. Ragged resident MC uses one warp per chain.

The population diversity kernel handles ordered CSA bank replacement and
LGA archive filtering with direct FP64 receptor-frame RMSD. It consumes a
bounded batch of offers and records each selection decision.

CPU builds embed the checked-in Rust-authored PTX and need no CUDA toolkit.
See the [Rust PTX manifest](rust-ptx/manifest.json) for artifact hashes,
exports, target and compiler provenance, and the [device ABI](../device/fd-cuda-kernels/src/abi.rs)
for Rust-side layout contracts. Historical compiler and C++ ABI details are
recorded in the [migration evidence](../docs/cuda-rust-migration.md#1-historical-baseline-and-sources).

The current artifact is built by the isolated Rust PTX generator described in
the [migration document](../docs/cuda-rust-migration.md). The former nvcc build
path was removed with the C++ kernels. The live test checks both mappings
against an FP64 reference on synthetic poses; its recorded result is historical
and does not establish wider O17 CUDA validation.

```sh
cargo test -p fd-cuda --locked --offline live_gpu_grid_mappings_match_fp64_reference -- --ignored --nocapture
```

The pair kernel takes `count` left sites, right sites and outputs, plus one
weights record, all device-resident and paired in original atom order. Grid
inputs contain `num_types * nx * ny * nz` samples, `num_atoms` templates,
`num_pairs` pairs (a dummy allocation when zero), and `num_poses * num_atoms`
coordinates and gradients; header and weights have one record, and outputs
have `num_poses` records. All records use FP32 and C layout. The caller owns
device allocations and must keep them alive through stream completion; kernel
launch is asynchronous and synchronization is required before host access.
Pair status 0 means success, 1 coincident centers, and 2 nonfinite arithmetic;
the latter two write zero energies and gradients. Grid status 1 reports a
singular intra pair. Host validation rejects nonfinite output. The bundled pair
The historical C++ pair PTX used `ex2.approx.f32` for exponentials; historical
nvcc math could contract FMA. Neither is strict IEEE transcendental arithmetic
or bitwise portable. Current Rust device math is described by its manifest and
device sources.

## Device grid builder

`fd_vina_build_grid_f32` fills `[19][nz][ny][nx]` FP32 values in device memory
for scoring profile `0` (Vina) or `1` (Vinardo). One thread owns one
`(node, probe type)` value; `gridDim.y` is the type count and blocks of 128
threads stage receptor sites through shared memory. Node `(i, j, k)` lies at
`origin + (i, j, k) * spacing`; each receptor site with center distance
`< cutoff` adds the profile pair energy, accumulated in FP64 and stored once as
FP32. A site exactly on a node contributes its finite `r = 0` energy, and zero
sites give an all-zero grid. `CudaSession::build_grid_on_device` validates the
header, the `2^26` value limit, finite site coordinates, positive radii, flag
bits `0..2` and the weights, then reads the values back once to reject
nonfinite output. Receptor radii and flags must come from the same profile
(`CudaScoringProfile::xs_site`). XS radii follow `fd-scoring`
(`XS_PROBE_PARAMETERS` and `ScorerProfile::radius_angstrom`), including
`Si = 2.2` and `At = 2.3` A for both profiles.

The CPU comparison is an FP64 test mirror of `ReceptorGrid::build` with the
same node, cutoff and pair equations for both profiles (`fd-cuda` has no
dependency on `fd-scoring`, and the CPU `ReceptorGrid::build` is Vina-only).
Pose grid evaluation (`evaluate_poses_grid_gpu`) still uses Vina intramolecular
terms and rejects Vinardo grids.

## Device local optimizers

The Rust PTX module holds four local-optimizer entry points with one ABI; the host selects one
with `CudaLocalOptimizerVariant` at the launch boundary:

| Variant | Entry point | Update | Line search |
| --- | --- | --- | --- |
| OPT-00 | `fd_vina_local_opt_bfgs_thread_f32` | dense inverse-Hessian BFGS | Armijo backtracking |
| OPT-01 | `fd_vina_local_opt_lbfgs_thread_f32` | L-BFGS, ring of `m <= 7` pairs, two-loop recursion | Armijo backtracking |
| OPT-02 | `fd_vina_local_opt_cautious_lbfgs_thread_f32` | L-BFGS, pair kept only if `s'y > cautious_eps ||g|| ||s||^2` | weak-Wolfe bracket; lowest-energy Armijo fallback |
| OPT-03 | `fd_vina_local_opt_adadelta_thread_f32` | ADADELTA, step norm capped | none; best valid state returned |

All variants minimize the same chart objective (receptor grid + profile
intramolecular pairs + box penalty) over `z = (delta_t, phi, eta)`, reject
trials with `|phi| >= max_chart_rotation_rad` without evaluating them, and use
the same budgets and summary statuses. OPT-01 admits a pair when
`s'y > 1e-7 ||s|| ||y||` (an FP32 floor; the FP64 `fd-optim` reference uses
`1e-12`). OPT-02 follows the `fd-optim` OPT-02 bracket (double up to
`max_step`, then bisect) and, when no trial satisfies both Armijo and the
curvature condition, accepts the lowest-energy Armijo trial with no curvature
guarantee. OPT-03 follows `fd-optim` OPT-03: updates continue from the current
iterate, the returned pose is the lowest-energy valid state, and status `5`
(`BestStateNotConverged`) means the last iterate met the gradient tolerance but
the returned best state did not. `line_search_steps` is zero for OPT-03.

`FdLocalOptConfigF32` is 80 bytes (asserted in the Rust device ABI and host
layout tests). Per pose the kernels use `8 * D` floats of vector workspace and
`FD_LOCAL_OPT_AUX_STRIDE(D) = max(D * D, 2 * 7 * (D + 1))` floats for the
dense Hessian or the L-BFGS ring; host allocation and launch checks use the
same rule. The profile comes from the grid: the workspace rejects ligand XS
radii or flags that differ from the grid profile, weights that differ from a
device-built grid's weights, and a grid whose profile differs from the one it
was created for. `minimize_batch` is unchanged and runs OPT-00.

## Live evidence

Run on an NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition (compute
capability 12.0, driver 580.178.04, CUDA driver API 13.0) with the bundled
NVRTC PTX, FP32 device arithmetic and an unoptimized test build:

```sh
cargo test -p fd-cuda --locked --offline -- --include-ignored --test-threads=1 --nocapture
```

Timing uses CUDA events around the kernel only (after host-to-device copies
and before the read-back); one warm-up launch precedes timed optimizer runs.

| Grid build (0.5 A spacing) | Sites | Values | max abs GPU - CPU FP64 | GPU kernel |
| --- | --- | --- | --- | --- |
| synthetic, both profiles | 59 | 294,975 | 9.5e-7 | 1.1-1.2 ms |
| 3PTB, Vina / Vinardo | 1,630 | 1,309,499 | 1.9e-6 / 1.9e-6 | 59 / 56 ms |
| 10GS, Vina / Vinardo | 3,262 | 1,341,438 | 1.9e-6 / 1.9e-6 | 101 / 97 ms |

The acceptance bound is `1e-4` kcal/mol; every observed error was within half
an FP32 unit of the node value, so it is the final store rounding.

`live_gpu_local_opt_variants_opt00_to_opt03_match_cpu_fp64` compares every
variant with an FP64 CPU mirror on the same FP32 grid values (synthetic bowl,
3PTB `D = 7` and 10GS `D = 22`, each with Vina and Vinardo). After 2-3
iterations the trajectories are still aligned: max |dE| was 1.9e-3 on the
synthetic bowl and at most 1.8e-4 on 3PTB and 4.2e-5 on 10GS (bounds 5e-3 and
1e-3). After 150 iterations FP32 and FP64 line searches can stop at different
kinks of the trilinear grid, so the per-pose bounds are 0.25 (3PTB) and 1.0
(10GS) for OPT-00/01/02, are not asserted on the synthetic bowl, and are
0.05/0.01/0.25 for OPT-03; the GPU batch mean may be at most 0.1 kcal/mol
above the CPU mean. Observed long-run maxima were 0.13 (3PTB) and 0.48 (10GS),
and the GPU mean was never more than 0.023 kcal/mol above the CPU mean. The
returned summary energy agrees with a CPU re-evaluation of the returned pose
within 1e-2 (observed 3.6e-3 for 10GS/Vina, where an FP32 distance can fall on
the other side of the 8 A cutoff and the Vina `gauss2` term jumps by about
3.1e-3). 10GS kernel times for 8 poses: OPT-00 790-855 ms, OPT-01 205-260 ms,
OPT-02 143-800 ms, OPT-03 33-34 ms. These are fixed-budget runs, not quality-
at-fixed-time or time-at-matched-quality comparisons; fewer iterations or
evaluations per variant is an algorithm difference, not a speedup of the same
search.

Limitations: CPU references are in-test FP64 mirrors, not `fd-scoring` or
`fd-optim` calls; no upstream AutoDock Vina binary parity is claimed; the
synthetic optimizer cases do not validate docking; results are from one GPU,
driver and compiler.
