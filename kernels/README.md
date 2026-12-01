# CUDA scoring prototypes

`fd-cuda` exposes explicit CUDA calls for analytic pair evaluation and batched
pose evaluation. The CLI still reports full CUDA docking as unavailable.

The grid evaluator consumes an immutable receptor grid in `[type][z][y][x]`
order and prepared Cartesian coordinates in `[pose][atom]` order. Each pose
returns separate receptor, intramolecular, and search-box energies, their sum,
and the Cartesian derivative of that sum in the original atom order. Grid
coordinates are clamped per axis. The grid derivative is zero strictly outside
that axis domain and uses the adjacent cell slope at an endpoint. The search
box contributes `0.5 * k * excess²` on each exterior axis. Intramolecular pairs
use distinct in-range atom indices and each unordered pair is supplied once.
A coincident pair contributes zero and sets the singular-pair status for its pose.

Both grid mappings launch 128 threads per block. The thread mapping assigns one
pose to each thread. The warp mapping assigns one pose to each warp and uses
warp shuffles for pose totals and atomics for shared atom gradients. FP32
summation order can differ between mappings.

CPU builds embed the checked-in PTX and need no CUDA toolkit. Grid execution
needs a CUDA driver that can JIT PTX 8.7 and a GPU supporting `sm_75` or newer.
CUDA 12.8.93 generated the grid PTX with default floating-point flags:

```sh
nvcc -arch=sm_75 -ptx kernels/vina_grid_eval.cu -o kernels/vina_grid_eval.ptx
FD_CUDA_COMPILE_NVCC=1 cargo test -p fd-cuda --locked --offline
cargo test -p fd-cuda --locked --offline live_gpu_grid_mappings_match_fp64_reference -- --ignored --nocapture
```

The live test checks both mappings against an FP64 reference on synthetic
poses. See the [benchmark protocol](../docs/benchmarks.md) for the performance
and docking-quality measurements planned for later milestones.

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
PTX uses `ex2.approx.f32` for exponentials; nvcc's default math may contract
FMA. Neither is strict IEEE transcendental arithmetic or bitwise portable.
