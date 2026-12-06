# WS30-C [P0] — CPU independence and doctor

Parent [#68](https://github.com/eightmm/FerrumDock/pull/68), P30-03/04.
Baseline 95e197fa, documentation-only. Linux x86_64 CPU and NVIDIA
CUDA only, no AMD/Apple/other accelerator work. Use existing
fd-cli main.rs status/--version, fd-cuda status()/probe_cuda_devices()
and driver error boundary; coordinate #22/#50/#51. No second loader.

## C01: CPU is a first-class path
Explicit CPU molecular operations, preparation, inspect/export/validate
(where implemented) and status/help/version must not invoke cuInit,
dlopen libcuda, CUDA context/JIT or device allocation. Use existing
thread-affine CPU runtime, affinity/cgroup/Slurm allocation-aware
thread budget, portable CPU target (no unconditional target-cpu=native,
AVX/AVX512 assumption). SIMD dispatch only if measured and tested with
runtime detection and scientific parity. Preserve CPU FP64 reference
and independently supported operation capability; do not claim GPU
features on CPU or lower chemistry/science correctness. Explicit CUDA
request must fail closed if unavailable, before dispatch where possible.
Keep existing defaults and cpu|cuda CLI. Optional future auto selection
requires separate #50 decision: only explicit auto intent before work,
qualified operation/profile and allocated devices, reported reason;
never recover failed/unknown-spent CUDA work by silently rerunning CPU.

## C02: Diagnostic command
Target ferrumdock doctor [--json] [--backend cpu|cuda] and explicit
bounded GPU smoke option (syntax subject to shared parser review).
Status stays build-only and never probes hardware. Doctor CPU selection
does not probe driver. Default doctor reports CPU and performs read-only
CUDA discovery if compiled, distinguishes absent/unavailable/unsupported/
compatible-unqualified/qualified/unknown. Report version/commit/target/
build identity, embedded artifact hash/ISA/CC/ABI and parameter data
availability, available CPU resources, observed driver API/device
ordinals/attributes (WS30-A), capability/operation matrix and actionable
reason. GPU name is display only. Driver API version not toolkit version.
Do not claim module load if not attempted; report not_probed. Avoid raw
environment dump, sensitive paths, network, installation, driver changes
or global GPU queries beyond visible allocation. No sudo or nvidia-smi
subprocess requirement; reuse driver API. If explicit smoke requested,
use bounded real context/module load and tiny already validated kernel
test on selected visible device, then drain/release; no reset or
benchmark of shared devices. Separate discovery/load/numerical smoke
from full scientific qualification.

## C03: Error contract
Reuse CLI 0/1/2 conventions. Default informational doctor may succeed
for a usable CPU with no GPU while reporting GPU unavailable; requested
CUDA diagnostic/smoke must fail nonzero if unusable. Invalid flags or
ordinals usage errors, driver/runtime failures nonzero. Stable versioned
machine-readable diagnostics distinguish missing library, symbol, init/
permission/driver error, no visible devices, target/ISA incompatible,
not qualified, JIT/launch failure, resource shortfall and missing
parameter/license capability. Preserve CUDA numeric error and stage;
provide remedy (driver compatibility, visible allocation, CPU option),
not auto-install. No misleading all-GPU availability status.

## C04: Acceptance
CI clean no-driver CPU run for real prepared fixture and eventually
native/Parquet paths, status/help/version no-probe test with injected
loader counter; explicit CUDA no-driver failure, mock driver and
capability error matrix, CPU-only doctor, JSON schema/exit codes,
invalid args, visible ordinal and no external process/network. Live
smoke only on authorized selected GPU and reported separately.
No root privileges, driver resets or GPU job submission. WS30-D
packaging and E qualification reuse these checks.

## CPU allocation and loader checks

The default CPU thread budget is the smallest observed positive limit from
Rust's available parallelism, the Linux calling thread's affinity, visible
cgroup v1/v2 CPU bandwidth limits, and positive `SLURM_CPUS_PER_TASK` and
`SLURM_CPUS_ON_NODE` counts. It is capped at the existing 1024-thread maximum
and falls back to one thread when no limit is available. Fractional CPU quotas
are rounded down to whole threads with a minimum of one. The cgroup lookup uses
the process membership, checks quotas through each matched mount root, and
continues past missing, malformed, or unlimited quota rows.
[Linux mount information](https://man7.org/linux/man-pages/man5/proc_pid_mountinfo.5.html),
[cgroup v1 bandwidth](https://docs.kernel.org/scheduler/sched-bwc.html),
[cgroup v2 bandwidth](https://docs.kernel.org/admin-guide/cgroup-v2.html#cpu-interface-files),
[Slurm allocation variables](https://slurm.schedmd.com/sbatch.html#SECTION_OUTPUT-ENVIRONMENT-VARIABLES).

`doctor` reports the limiting source alongside `cpu_threads` as
`cpu_threads_source` in JSON. CPU ensemble docking records the resolved
`cpu_thread_budget` with `threads` and `source` in the ensemble manifest.
Existing explicit CPU thread flags retain their precedence and are recorded as
`explicit` for CPU ensembles. The thread budget is operational provenance
outside the ensemble request identity.

`crates/fd-cli/tests/ws30c_cpu_no_cuda_probe.rs` covers `--help`, `--version`,
`status`, CPU `doctor`, `score-complex`, `minimize`, `dock`, and `screen`.
It also runs CPU `dock --parquet-dir` and verifies that the dataset contains
poses, then runs `inspect-results`, `validate-results`, and TSV and SDF
`export`. The probe covers `inspect-input`, `prepare-input` with a local
fixture adapter, and `conformers`. Each invocation must succeed and produce a
Linux/glibc `LD_DEBUG=libs` trace with no CUDA library lookup. The separate
`ctypes.CDLL("libcuda.so.1")` positive control demonstrates that the trace
exposes a lookup even when the driver library is absent.
