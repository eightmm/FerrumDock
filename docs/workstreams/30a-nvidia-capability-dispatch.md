# WS30-A [P0] — NVIDIA capabilities and portable dispatch

Parent [#68](https://github.com/eightmm/FerrumDock/pull/68), P30-01. Baseline
95e197fa. Documentation-only implementation contract. Owner scope: Linux
x86_64 CPU and NVIDIA CUDA only. AMD/HIP, Apple Metal, Intel/OpenCL/Vulkan,
Windows/macOS release targets and alternative GPU vendors are explicitly
out of current scope; do not open implementation lanes for them.

## Source observations and ownership
driver.rs CudaDeviceInfo currently reports ordinal/name/total memory/CC/SM
count/driver API version. devices() probes without context, whereas session
creates an owner context. dock.rs resolve_cuda_local_opt_mapping uses
per-task shape, optimizer and SM count, with DeviceLaunchProfile defaults.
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

## A03: Acceptance
Mock capability fixtures for CC 7.5/8.x/9.0/10.x/12.x, lower target, absent
attributes, low resource limits, invalid values, invisible ordinal,
driver/symbol and JIT errors. Prove no launch before validation and no
implicit CPU fallback. Same logical task/config solo/packed/full/tail
with pinned mapping must preserve established parity; cross-device
numerical equivalence uses declared tolerance, not assumed bitwise parity.
Check lease safety/cancellation, failed launches and mixed visible devices
using #25/#53 tests. Live matrix in WS30-E; no support claim from mocks.
No kernel rewrite, dependency addition or actual tests in this document.
