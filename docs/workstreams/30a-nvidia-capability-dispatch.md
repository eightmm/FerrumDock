# WS30-A [P0] — NVIDIA capabilities and portable dispatch

Parent [#68](https://github.com/eightmm/FerrumDock/pull/68), P30-01.
Original contract baseline 95e197fa. The A02 section records host selection
evidence for the increment based on 160d941. The owner scope is Linux
x86_64 CPU and NVIDIA CUDA. AMD/HIP, Apple Metal, Intel/OpenCL/Vulkan,
Windows/macOS release targets and alternative GPU vendors are explicitly
out of current scope; do not open implementation lanes for them.

## Source observations and ownership
`CudaDeviceInfo` reports ordinal, name, total memory, CC, SM count, driver
API version and launch limits. `devices()` probes without a context.
`CudaSession` creates an owner context and exposes the observed launch profile.
`resolve_cuda_local_opt_mapping` in `dock.rs` uses that profile with the
per-task shape and optimizer.
The per-task resolution intentionally preserves solo/packed parity; do not
replace it with arrival/chunk-dependent scientific selection. Existing
#25/#53 own runtime/worker resources, #22/#50 resolved requests/policies,
#21/#51 numerical qualification. Extend these implementations, not a
second driver loader or dispatch policy.

## A01: Device and artifact capability
Expose typed validated device capabilities through existing fd-cuda boundary:
CC, warp size, maximum threads/block, block/grid dimensions, shared memory
and relevant register/resource limits, SM count, total memory and context
free-memory snapshot. Distinguish static attributes, dynamic observations
and unavailable values. Use documented CUDA attribute IDs with checked
integer conversions, no unsupported default substituted as observed
hardware. Query only needed attributes; optional symbol/attribute absence
must not disable a qualified baseline requiring neither. Keep unsafe
within driver.rs and preserve CUDA_VISIBLE_DEVICES/Slurm ordinals,
thread-affine context ownership and leases.

Build a validated embedded-artifact descriptor from PTX manifest (current
sm_75/PTX 7.0, ABI, source/hash/exports). Check requested operation/scorer,
target CC/features and required symbol availability before scientific work.
Distinguish build support, device discovery, possible PTX compatibility,
actual successful module load and independently qualified operation.
Do not infer exact minimum driver from version alone; actual driver JIT
and manifest requirements govern. Explicit unsupported errors for older
CC, incompatible driver, missing symbols, invalid launch or capacity.
Unknown GPU models may be technically compatible but are not automatically
advertised as qualified. No GPU marketing-name conditionals.

## A02: Runtime adaptation
Feed observed capabilities into existing DeviceLaunchProfile/selection
functions, not another kernel family. Validate actual resource requirements
for thread/warp/block, resident MC, ragged tasks, optimizer and grid path.
Choose supported mappings from qualified policy before work, preserve
per-task deterministic identity and solo/packed semantics; changes in
floating-point reduction/algorithm are scientific policy choices, not
arbitrary memory adaptation. Shrink physical batch width on capacity
pressure without changing per-task seeds, evaluation budget, numerical
precision or retained modes. Record requested and resolved mapping,
kernel artifact digest, capability and reason under common result
(#55/#58). Maintain existing explicit replay options; no new ordinary
user kernel tuning flags. Heterogeneous device workers resolve per device;
route only eligible tasks, preserve work and failure accounting.

The host selector rejects a proposed shape if its grid exceeds the observed
X limit, its estimates exceed the per-block shared memory or register caps, or
its modeled SM resources cannot fit one block. It ranks the remaining shapes in
the existing Thread → Warp → Block tie order. When none fits it returns
`CudaError::LaunchLimit`. Driver discovery populates the profile from the
[CUDA device attributes](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__TYPES.html).
The selector estimates shared scratch and register use from the workload.
It rounds the register estimate up to eight registers per thread and 256
registers per warp for allocation checks.
[CUDA occupancy guidance](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#occupancy)

CUDA submission independently validates the actual dimensions and requested
dynamic shared memory against device limits. Loaded-function register
allocation and static shared memory remain subject to the CUDA driver.

The CLI auto policy uses the warp mapping for a block recommendation when the
optimizer supports warp and the warp candidate fits. If warp is unavailable,
it uses a feasible thread candidate. When neither permitted candidate fits,
the CLI reports a prelaunch failure with zero search evaluations.
Resolving against actual JIT function resources remains open.
`CudaContext::create` checks the bundled
sm_75 target before retaining a context. Host fixtures cover that typed
target check before context creation, exact resource boundaries and no-fit
selection. GPU qualification remains in WS30-E.

## A03: Acceptance
Mock capability fixtures for CC 7.5/8.x/9.0/10.x/12.x, lower target, absent
attributes, low resource limits, invalid values, invisible ordinal,
driver/symbol and JIT errors. Prove no launch before validation and no
implicit CPU fallback. Same logical task/config solo/packed/full/tail
with pinned mapping must preserve established parity; cross-device
numerical equivalence uses declared tolerance, not assumed bitwise parity.
Check lease safety/cancellation, failed launches and mixed visible devices
using #25/#53 tests. Live matrix in WS30-E; no support claim from mocks.
