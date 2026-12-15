# WS30-B [P1] — Portable PTX artifact policy

Parent [#68](https://github.com/eightmm/FerrumDock/pull/68), P30-02.
Baseline 95e197fa, documentation-only. NVIDIA CUDA only; no AMD, Apple,
Intel or other GPU backend work. Depends on WS30-A capability boundary
and #21/#51 qualification. Reuse current isolated Rust device workspace
and tools/build-kernels/build_rust_ptx.sh; no alternate compiler pipeline.

## B01: One baseline artifact
Current fd-cuda embeds checked-in PTX and build.rs tracks those files.
The ordinary host build compiles Rust and Zstandard sources on the CPU.
It never invokes the device compiler or discovers a GPU during
compilation. Current manifest records sm_75, PTX 7.0, 36 distinct entry
names and the pinned cuda-rust commit/Rust 1.99.1 device generator. The
bundled PTX contains the same 36 entry names. The manifest is the
reference for the current inventory. Preserve this generic target as
initial qualification candidate.
Verify manifest/source/artifact hashes, ABI layouts and required symbols
in CI; use actual compiler output, never patch target/ISA strings to
force load. Maintainer-only artifact generation remains separate from
host Rust 1.100.1. Release binaries consume verified embedded artifacts,
and users need compatible driver, no nvcc/Toolkit or JIT compiler install.
Driver JIT is still runtime compilation, not a guarantee that all
architectures or drivers work. Generic PTX forward compatibility is
conditional on target, ISA, device features and driver.

## B02: Avoid premature specialization
Measure generic PTX JIT cold/warm, driver cache behavior and kernel
performance by representative operation and GPU generation. Test
read-only home/cache and restricted cluster environments without
changing global driver/cache configuration. Cache availability is not
a correctness prerequisite. Distinguish artifact startup from docking
time. Optimize common Rust source and automatic mapping first.
Additional PTX/cubin only if measured benefit warrants binary size,
maintenance and qualification cost. Use same reviewed Rust source
and checked ABI, reproducible maintainer tools, versioned artifact
manifest with target/features/ISA/exports/hash and measured support.
One host binary embeds baseline and only justified specializations,
no per-device download or local compilation. Native cubin is not
generic PTX and must be matched to documented compatible architecture.
No mandatory architecture-specific instructions/Tensor Cores.

## B03: Selection and fail-closed behavior
Artifact selection is capability-driven, not model name, before work.
Validate artifact integrity and required symbols. A qualified compatible
generic artifact may replace an unavailable optimized artifact before
scientific dispatch only with recorded reason, same declared precision,
scorer and scientific execution policy. Corruption of required baseline,
no compatible artifact or unsupported operation fails explicitly.
Never switch backend/precision/budget after work begins or retry unknown
work as zero. If mapping/artifact changes numerical policy, record
it as resolved scientific execution identity and apply #50/#51 gates.
Keep cache keys tied to loaded module/artifact and actual device context.
No CPU fallback for explicit CUDA.

## B04: Acceptance
Deterministic selection fixtures for only baseline, compatible/incompatible
specialization, wrong ABI/symbol/digest, JIT errors and old CC; test
separate owner-context loads/leases, no user toolchain/network. Compare
generic and optional optimized variants at identical declared work,
score/gradient/pose/validity tolerances and measured latency/throughput
on actual supported devices. Qualification in WS30-E, no automatic
promotion or GPU jobs from this PR. Do not add extra artifacts without
evidence; B may complete with only the generic baseline and improved
verification. No implementation claimed.
