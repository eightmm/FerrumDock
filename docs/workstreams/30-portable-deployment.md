# WS30 [P0/P1] — Portable single-binary deployment and hardware-adaptive execution

Status: owner-requested product/engineering contract, documentation-only Draft.
Reviewed main [95e197fa](https://github.com/eightmm/FerrumDock/tree/95e197faa168d3ccbb6f1bcccb332cc2f66d0585)
on 2026-12-04. This is a refinement of FD-013 / #31 supported release,
#50 execution policy, #51 conformance and #52 operational qualification,
not a second distribution system or a claim of implemented support.

## 1. Product decision

Aim for a user-level deployment: download the platform binary, verify checksum,
unpack, run. The supported native workflow must not require Rust/Cargo,
CUDA Toolkit, nvcc, CMake, OpenCL SDK, Boost, Python/Conda, RDKit/Meeko,
a daemon, a container, root access, internet or per-GPU rebuilds. Ordinary
CPU execution must not require a GPU, NVIDIA driver or CUDA libraries.
GPU execution necessarily requires an installed compatible NVIDIA driver
and qualified hardware. OS ABI, CPU ISA, filesystem and resource limits
still apply. "Single binary" means a self-contained program plus required
legal/release metadata, not an assertion of zero system dependencies or
one executable for every operating system/CPU architecture.

Build, kernel-authoring and runtime dependencies are distinct. Keep the
normal host build pinned/locked/offline, with ordinary native linker;
kernel source regeneration is a maintainer workflow, never an install
step. The root workspace lockfile covers the host dependency resolution
across targets. The Linux x86_64 CLI build graph includes Arrow, Parquet and
Zstandard. The isolated device workspace has its own lockfile. Minimize
dependency features and transitive dependencies. Audit versions, minimum
supported Rust versions, licenses, security and maintenance. Bundle required
libraries where legally and technically possible to avoid extra runtime setup
and hidden downloads. Do not handwrite standard codecs or unsafe loaders
merely to achieve a zero-crate count. Scientific parameter/rotamer tables
must be licensed for redistribution, versioned and hashed, embedded when
reasonable; explicitly provided verified local data for unbundled features.
Never substitute fake parameters to preserve a one-file claim.

## 2. What already exists

- The pinned host is Rust 1.100.1, the only host compiler. The workspace
  builds offline after provisioning its
  locked dependencies. Host release builds use checked-in PTX. A normal CPU
  build requires no CUDA Toolkit. The ordinary host build compiles Rust and
  Zstandard sources on the CPU. It never invokes the device compiler or
  discovers a GPU during compilation.
- fd-cuda/src/lib.rs embeds Rust-authored PTX; driver.rs loads libcuda.so.1
  with dlopen on 64-bit Linux. CUDA Driver API JIT compiles the embedded
  module for the device, not via a user-installed compiler.
- kernels/rust-ptx/manifest.json records PTX ISA 7.0, target sm_75,
  36 distinct entry names, source/compiler/ABI/artifact identity and a
  separate pinned Rust 1.99.1 device generator. The bundled PTX contains
  the same 36 entry names. The manifest is the reference for the current
  inventory.
- NVIDIA documents generic PTX forward compatibility for equal or higher
  compute capability, subject to compatible driver/JIT and actual features:
  https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/cuda-platform.html
  (PTX compatibility and JIT sections). This is an architectural basis, not
  FerrumDock runtime or scientific qualification. Older-than-target GPUs
  are not covered by that guarantee; architecture-specific PTX targets have
  different compatibility constraints. Do not edit PTX directives to bypass
  driver rejection.
- Existing historical Blackwell device evidence is not full cross-generation
  qualification of the current integrated kernels. CPU build, mocked dispatch,
  PTX assembly and device discovery do not substitute for live operation tests.
  Inspect actual current release checklist, workflow and kernel manifest before
  support claims. Initial CUDA loader scope is Linux 64-bit; release matrix
  initially Linux x86_64. No AMD/Intel/Apple GPU backend is implied.

### Host toolchain pin

The host pin is Rust 1.100.1 for developer builds, internal staging, CI and
the release workflow. All six host crates inherit the workspace
`rust-version = "1.100.1"` and use edition 2021. No compatibility compiler is
checked. The device generator stays on Rust 1.99.1. Kernel sources, lockfiles
and bundled PTX are unchanged by this pin. Users of the packaged executable
need no compiler.

[Rust CI](../../.github/workflows/ci.yml) runs one host job with a 30-minute
limit. It installs Rust 1.100.1 into a job-unique Rustup home and runs
formatting, strict Clippy, locked offline tests, the FD-009 and search-policy
example tests, the release installer and notices checks (syntax validation and
`tools/release` test discovery), the internal release archive, its driver-free
smoke and the PyArrow cross-read. The package comparison stays manual or tag-only.

For an offline check, fetch the locked dependencies once, then run the
repository checks with `cargo +1.100.1`.
`tools/stage_linux.py` and `tools/release/package.py` require Rust 1.100.1.
Staging also requires a clean checkout.

Evidence still needed includes a hosted run of the single-compiler job, its
duration against the 30-minute limit, and clean-machine and reproducibility results for a
1.100.1 package. Results recorded with 1.85.1 keep their original scope and do
not qualify the 1.100.1 binary.

## 3. GPU architecture and runtime policy

### P30-01 [P0]: Portable baseline and capability resolution

Keep one generic, qualified PTX baseline compiled to the lowest deliberately
supported compute capability. Initial candidate is the existing sm_75/PTX 7.0
bundle, not an unconditional support announcement. Use one scientific kernel
source and checked shared ABI; avoid independent per-GPU algorithm forks.
Generic baseline must implement the same declared scorer/precision/work
contract. Retain Rust-only kernel authoring; do not add CUDA C++ or a vendor
runtime just for convenience. New PTX target/ISA requires reproducible compiler
generation, artifact hashes and independent verification.

Probe only on GPU/auto/diagnostic paths. Use actual device attributes:
compute capability, supported operations/symbols, warp/block/shared memory
limits, SMs, available VRAM and grid/launch constraints, driver/API, actual
module/function loading and required numerical capability. No GPU product
name allowlist or hard-coded Blackwell-only tile/memory assumption. Respect
CUDA_VISIBLE_DEVICES, MIG/virtual visible devices as explicitly qualified,
Slurm allocation and actual ordinals. Use device-local identities, not global
physical ordinal assumptions. Heterogeneous GPU workers select independently
under #25/#53; context and buffer ownership preserved.

Select valid thread/warp/block or ragged kernels, local solver/workspace
layout and microbatch width automatically under #50 and existing measured
policies; select by capability and workload, not by user tuning flags.
Resource pressure may reduce concurrency, not scientific search budget,
retained poses, precision or validity policy. Record resolved policy,
kernel target/hash, compute precision, backend and actual work separately
from scientific request. Explicit replay remains possible using existing
controlled benchmark/research knobs. No untested fast math, reduced
precision, Tensor Core dependency or silent approximation.

### P30-02 [P1]: Optional specialized kernels, no rebuild burden

Start with generic PTX JIT and existing runtime mapping. Measure first-run
JIT latency, driver-managed cache reuse and actual throughput across GPU
generations; driver cache is an optimization, not a correctness prerequisite.
Ensure cold/no-writable-cache environments either work or fail with actionable
diagnosis. Never require external compilation or network to load a kernel.

Only where measured benefit warrants it, bundle additional Rust-generated
PTX variants or native cubin artifacts produced from the same reviewed
source/ABI by qualified NVIDIA tools. Embed them in the same host release
binary; no separate user downloads. Manifest declares target/ISA/features,
ABI and artifact digests, availability/qualification and selection
priority. Generic baseline is retained for future supported architectures.
Prefer compatible qualified variant if scientific semantics and precision
match; if optimized artifact cannot load, select qualified compatible
baseline before launching work and record reason; if no compatible CUDA
artifact exists fail explicitly. No silently replacing explicit CUDA with
CPU or retrying unknown-spent work. Do not promote architecture-specific
instructions, optional features or cubin-only distribution as portable
default. Test fallback with corruption, unsupported PTX, missing symbol,
invalid launch/resource limit and real hardware. Avoid bundle size
explosion: specialization requires measured gain and maintained coverage.

Investigate older-than-sm_75 support only if real demand, compiler/driver
and kernel features allow it. Do not simply lower the target string.
Owner clarification: current scope is Linux x86_64 CPU and NVIDIA CUDA
only. AMD/HIP, Apple Metal, Intel/OpenCL/Vulkan and other accelerator
backends, and Windows/macOS package work, are explicitly excluded from
the current project workstream. Do not create implementation PRs for
these. Preserve backend-independent scientific core without adding a
speculative backend abstraction. No cross-vendor compatibility promise.

### P30-03 [P0]: CPU independence and explicit backend semantics

Keep CPU-only commands and supported CPU molecular operations runnable
from the same platform binary on a machine without libcuda.so.1, NVIDIA
device, toolkit or GPU environment variables. No CUDA discovery, dynamic
load, JIT or device allocation on explicit CPU execution. Use standard
portable CPU code and existing parallel CPU runtime, avoid target-cpu=native
for public baseline binary. Optional SIMD dispatch only after runtime ISA
detection and verified semantics; no unconditional AVX/AVX512 assumption.
Do not sacrifice CPU reference accuracy or require GPU for input generation,
Parquet export or validation.

Preserve current explicit --backend cpu|cuda behavior and defaults until
reviewed evidence. A future --backend auto is optional policy under #22/#50:
resolve before work, choose only qualified operation/scorer/backend for
allocated resources, allow CPU when no usable GPU only for explicit auto
intent, report selection/reason before dispatch and in result. No implicit
CUDA-to-CPU fallback under --backend cuda, after device failure or after
unknown work; no mixed-profile/precision switch hidden as auto. CPU remains
a supported mode, not a substitute for proving GPU capability. Device
count and model never change scientific identity unnoticed.

## 4. Installation, diagnostics and packaging

### P30-04 [P0]: Doctor and version/provenance

Keep status lightweight/no hardware probe. Add explicit diagnostic command
(target name ferrumdock doctor, not yet implemented), read-only/no install,
no network, no sudo and no modifications to driver or shared GPUs.
Report binary version/source commit/build target/ABI requirements, embedded
kernel hash/target/ISA/entrypoint inventory, optional dependency/data
availability, CPU capability, driver library/API/device visibility,
compute capability, actual selected kernel compatibility, resource and
operation/scorer capability. Distinguish not probed, unsupported, not
qualified, driver missing, driver/API too old, no visible devices,
unsupported target, module JIT/symbol failure, insufficient resources.
A probe is not a docking/numerical qualification. Explicit bounded
diagnostic GPU smoke mode may create a context and load/run a small
qualified self-test, only when requested; respect allocated device and
do not benchmark/reset others. Human and stable machine-readable output
where justified; meaningful exit codes and remedies, no secrets/raw env dump.
Reuse current driver and capability resolution, not a separate CUDA loader.

### P30-05 [P1]: Release artifact and clean-room install

Target one Linux x86_64 binary for CPU and supported NVIDIA GPU modes;
downloadable archive with binary, LICENSE/notices, SHA-256 and build/
kernel/dependency provenance, concise quickstart. No compiler on user
machine. Build from pinned reviewed CI on deliberate oldest supported
glibc/OS baseline (measure minimum required GLIBC symbols/NEEDED via
readelf/ldd; no invented glibc version). Evaluate static linking only
where compatible with dynamically loaded host NVIDIA driver; do not
promise fully-static musl CUDA without clean live validation. Avoid
bundling proprietary driver, installing toolkit, external dynamic runtime
libs, or forcing containers. Optional Apptainer/Docker release only if
useful for clusters, same verified binary and host driver passthrough,
not mandatory. D-015/Q-019 adopts Apache-2.0 for FerrumDock-owned code.
Staged artifacts are for authorized internal validation pending FD-013
qualification and third-party notice and asset-rights review.
[Decision record](../open-decisions.md#d-015--q-019-resolution)

Integrate existing #31 FD-013 build/release pipeline; don't create
competing CI release systems. Pin host/device artifacts and build
dependency provisioning, archive checksums, SBOM/third-party data
notices, version metadata, release notes, reproducible build identity
and supply-chain checks. Source builds require ordinary Rust/linker
and reviewed dependency cache/vendor workflow (#56), not GPU/toolkit.
Artifact generation (PTX/toolchain) and package build separated.
No implicit network installs, shell bootstrap scripts or auto-updater.
Test extracted binary in clean minimal supported Linux environment
without Rust/Cargo/Python/Conda/RDKit/Meeko/Toolkit/nvcc/CMake/Boost
and with no driver for CPU path; run CPU fixture, inspect/export/validate
where implemented. Test same artifact on GPU machine with driver only,
no Toolkit or kernel compiler. Verify actual dynamic dependencies,
archive content and file permissions. Native preparation and Parquet
must meet these gates as they land (#54–67); external adapters/reference
remain explicit during migration. Windows/macOS/ARM package builds and
non-NVIDIA GPU support are separate qualified future targets; never
market one Linux executable as cross-platform.

## 5. Qualification and work ownership

| Lane | Owner / integration | Acceptance |
| --- | --- | --- |
| P30-01 | #21/#25/#50/#51 and landed #53 driver/runtime | mock capability table, exact target and resource validation, live generic baseline kernels and scientific operation parity |
| P30-02 | existing Rust PTX generation and #31 evidence | same source/ABI, artifact verification and deterministic qualified dispatch, live benefit before specialization |
| P30-03 | #22/#46 common runtime, CPU reference, #50 | CPU without driver and CUDA explicit fail-closed, auto only after separate review |
| P30-04 | fd-cli status/doctor and fd-cuda probe | diagnostic classes and actionable messages, bounded explicit smoke, no side effects |
| P30-05 | #31 FD-013, #52, #56, #59, #67 | exact dependencies, clean-room binary, legal gate, reproducible artifacts |
| P30-06 | #51/#52 qualification | cross-architecture + driver matrix and release capability evidence |

Live matrix target (not validated support): Turing CC 7.5 (RTX 20xx/RTX
8000), Ampere 8.0/8.6 (A100/RTX A-series/RTX 30xx), Ada 8.9 (RTX 40xx),
Hopper 9.0 (H100), Blackwell relevant 10.x/12.x devices (B-series/
RTX PRO 6000/RTX 50xx). Record actual model/CC/driver/OS and exact loaded
PTX/binary hash, requested operation/profile and precision. Add only
observed supported rows, not entire families from one test. Unknown or
future generic-PTX-compatible hardware is not automatically qualified.
Use existing #51 operation conformance and #52 live 1/2/4-device test plan
including distinct-ligand heterogeneous workload, CPU fallback refusal,
old/incompatible driver, low VRAM, mixed device capability and fault
injection. Use safe tests on authorized hardware; no allocation/job
submission from this doc. Include score/gradients, candidate validity,
search effort and known tolerance; not bitwise CPU/GPU equivalence.
Measure kernel and end-to-end time, JIT cold/warm startup, CPU-only
performance, packaging size and dynamic deps. Explicit unavailable/not
run/blocked status for every untested row. Prioritize actual user
hardware but avoid architecture-specific defaults. No claim that
all devices have identical performance or that CUDA needs no driver.

Deliver staged increments on actual landed dependencies and keep
PROJECT.md/AGENTS.md/release checklist/support matrix accurate.
No public release, kernel rewrite, dependency change, platform support
or test pass is claimed by this documentation PR.

## 6. Implementation PR index (owner scope clarification)

Independent documentation packages based on main 95e197fa. Implement
against landed dependencies and existing runtime/release ownership.
No AMD/Apple/other GPU or non-Linux package work.

| PR | Scope | Dependencies |
| --- | --- | --- |
| [#69 WS30-A](https://github.com/eightmm/FerrumDock/pull/69) | Actual NVIDIA capability and adaptive dispatch (P30-01) | #22/#25/#50/#51/#53 |
| [#70 WS30-B](https://github.com/eightmm/FerrumDock/pull/70) | Generic PTX and conditional bundled specialization (P30-02) | A, #21/#51 |
| [#71 WS30-C](https://github.com/eightmm/FerrumDock/pull/71) | Driver-free CPU and doctor (P30-03/04) | A probe boundary, #22/#50 |
| [#72 WS30-D](https://github.com/eightmm/FerrumDock/pull/72) | Single binary, dependency and clean-room packaging (P30-05) | #31/#56/#59/#67 |
| [#73 WS30-E](https://github.com/eightmm/FerrumDock/pull/73) | NVIDIA conformance and release matrix (P30-06) | A–D, #31/#51/#52 |

A and C can proceed with existing common runtime contracts; B retains
the baseline unless measured specialization is justified. D can prepare
internal candidate packaging in parallel, public distribution remains
license-gated. E qualifies actual artifact/device/driver/operation rows
and keeps a single support matrix. Existing explicit backend defaults
unchanged; auto backend only under separate reviewed policy. These Draft
PRs contain implementation specifications, not completed code or tests.
