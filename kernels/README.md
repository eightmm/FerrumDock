# CUDA implementation boundary

No CUDA kernels are implemented or built in the bootstrap. `fd-cuda` reports
that fact independently of the machine's hardware. A CPU reference demonstration
must never be presented as GPU execution.

The first GPU work item is a small energy/gradient prototype, after the input and
numerical contracts in [the implementation plan](../docs/implementation-plan.md)
are frozen. It should compare direct pair evaluation and grid interpolation
against the CPU fixtures before introducing Monte Carlo or molecular BFGS.

Keep CUDA C++ kernels here when that work starts. The Rust runtime will own
allocation, device selection, batching and launch dispatch. Define a versioned
C-compatible ABI with explicit pointer ownership, lengths, atom ordering,
precision, device ordinal, stream and error propagation. Do not pass Rust-owned
containers across that ABI. Validate all lengths before device access.

Measure thread/warp/block-per-chain choices rather than choosing one by name.
Kernel fusion is a candidate: retain staged kernels when fusion increases
register spilling or reduces occupancy. Dispatch scorer and optimizer variants
outside the inner GPU loop. Python callbacks and host trait calls do not belong
inside an active device kernel.

Real CUDA validation will require an NVIDIA development machine. CPU CI does
not demonstrate CUDA compilation, numerical agreement or performance.
