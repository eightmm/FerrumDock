# WS30-D [P1] — Single Linux binary and dependency/installation gate

Parent [#68](https://github.com/eightmm/FerrumDock/pull/68), P30-05.
Baseline 95e197fa. Documentation-only. Initial scope Linux x86_64 CPU
and NVIDIA CUDA using same binary; no AMD/Apple/other GPU or other OS
package lanes. Extend FD-013/#31 release work, #56 Arrow/Parquet
dependency provisioning, #59 result cutover, #67 native preparation.
No competing release pipeline, publish action or license decision.

## D01: Separate dependency classes
The root Cargo.lock covers six internal crates and pinned external packages,
including Arrow, Parquet and Zstandard dependencies. The device workspace
has its own pinned compiler and dependencies. Maintain
inventory of host build, maintainer-only kernel generation, optional
reference/benchmark, embedded library/data and actual dynamic runtime
dependencies. New dependency requires specific benefit, pinned version/
MSRV, minimal features, transitive graph/size/maintenance/security and
license review; record SPDX/SBOM and distinct parameter/data licensing.
Keep locked offline build after trusted cache/vendor provisioning.
Parquet/Arrow/ZSTD allowed if approved and compiled/bundled as needed,
not a user-installed package. Native chemistry avoids mandatory
Python/RDKit/Meeko or external subprocess. Never claim zero dependency
from source lockfile alone; use readelf/ldd and actual clean runtime.
Do not reimplement standard codecs or unsafe library loading solely
to eliminate crate count. Embed validated redistributable parameter
tables when practical, otherwise explicit verified local-data requirement
for feature; no runtime download or invented params.

## D02: Internal artifact then supported release
One ferrumdock-linux-x86_64 archive with executable, license/notices,
checksums, provenance (source/lockfile/toolchain/target/build flags/
kernel manifest hashes/data identity), support matrix and quickstart.
No per-GPU builds, mandatory container, conda or install script.
Select deliberate oldest supported OS/glibc baseline from tested
matrix; measure needed GLIBC symbols, dynamic NEEDED and CPU ISA
requirements. Avoid target-cpu=native public builds. Do not promise
fully static musl + driver dlopen without actual validation; portable
glibc baseline is acceptable. Do not bundle NVIDIA proprietary
driver or require Toolkit. Optional cluster container only if useful,
reuse same binary, driver passthrough and legal notices; not default.
Pinned CI actions, least privileges, immutable artifacts and verified
checksum, reproducible build identity, no secrets in logs. Existing
CI CPU checks retained; staging/package test in existing #31 workflow
or reviewed extension. Public distribution requires owner authorization and
completion of FD-013 release gates. FerrumDock adopted Apache-2.0 for its own
code on 2026-12-07. [D-015](../open-decisions.md#d-015--q-019-resolution)

No automatic tag/release, install or deployment action in design PR.

## D03: Clean-room acceptance
Build on clean pinned Rust 1.100.1 + ordinary linker + C compiler to build
Zstandard, no GPU/Toolkit,
locked offline after provisioning; verify artifact identity and no
unapproved runtime linkage. Extract as non-root into writable user
directory on minimal supported Linux with no Rust/Cargo/Python/Conda/
RDKit/Meeko/CUDA/nvcc/CMake/Boost/driver; CPU smoke actual fixture,
doctor/status/help, all qualified native/Parquet/export operations
as landed. Run exact same archive bytes on actual NVIDIA GPU machine
with driver only, no Toolkit/developer compilers or external chemistry
environment. Record CPU/GPU/OS/driver/hash, startup, actual dependencies,
binary/archive size and install steps; clean home/read-only installation,
no network, output path/permissions and missing-driver diagnostics.
License and qualification gates prevent public release until satisfied.
Document remaining explicit inputs, driver and OS ABI requirements;
no all-platform or all-GPU promise. No packaging or tests executed
by this documentation-only PR.
