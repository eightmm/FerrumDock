# Install FerrumDock on Linux x86-64

FerrumDock's versioned Linux package is currently for internal validation.
Obtain the tarball and its SHA-256 from your authorized build or workflow
run. The workflow uploads artifacts only for a private repository.
Public repository runs perform the build and reproducibility checks and
skip upload. Public distribution awaits the remaining FD-013 qualification
gates. [Release checklist](release-checklist.md)

## Install from a local archive

Download the workflow artifact or build it from source as shown below.
Check the tarball and its provenance against a trusted copy of the
workflow's `SHA256SUMS`, then provide the archive's recorded SHA-256 to
the installer. Run from the source checkout containing the installer.

```sh
tools/release/install.sh --archive /path/to/ferrumdock-0.1.0-x86_64-linux-gnu.tar.gz \
  --sha256 ARCHIVE_SHA256
"$HOME/.local/bin/ferrumdock" --version
"$HOME/.local/bin/ferrumdock" doctor --backend cpu
```

The installer needs Bash, GNU tar, coreutils and `flock`. It verifies a
private copy of the archive, runs its executable's `status` check, and
places it in `~/.local/bin` with a managed `ferrumdock` link. Use
`--bin-dir /absolute/writable/path` to select a different location.
Repeat the command to install the same bytes or update a managed
installation. An existing unmanaged `ferrumdock` is preserved. If
`~/.local/bin` is on your `PATH`, you can run `ferrumdock` by name.

For an explicitly requested download, replace `--archive PATH` with
`--url HTTPS_URL` and keep `--sha256 ARCHIVE_SHA256`. This mode requires
`curl`. Remove the managed files with `tools/release/install.sh
--uninstall` and use the same `--bin-dir` if you installed in a custom
location. The verified archive can also be extracted and its
`ferrumdock` executable run directly.

## CPU and NVIDIA CUDA runtime requirements

The package targets the baseline x86-64 ISA and uses Linux GNU system
libraries. The highest GLIBC symbol version required by a particular
build is recorded as `minimum_glibc_symbol_version` in `provenance.json`.
This is an ABI lower bound. Supported OS and driver versions require
qualification of the exact binary. [Release checklist](release-checklist.md)

Explicit CPU operations work without an NVIDIA driver. CUDA execution
uses the same executable with a compatible NVIDIA driver and a device
that can load the bundled `sm_75` PTX. Use `ferrumdock doctor --backend
cuda --smoke` on an assigned device to check driver discovery, module
loading and one numerical test. The executable requires neither a local
CUDA Toolkit nor Python. Raw-input preparation and benchmark adapters
have separate optional dependencies. [Portable deployment contract](workstreams/30-portable-deployment.md)

## Install or package from source

With the repository's pinned Rust 1.100.1 toolchain, a native linker, a
C compiler to build Zstandard and the locked dependencies
provisioned, install directly from the source checkout with Cargo. This
developer build needs compilers. The packaged executable needs none.

```sh
cargo +1.100.1 install --locked --path crates/fd-cli
```

Add `--offline` if the locked dependencies are already cached and the
build must run without network access. Cargo installs the executable in
`$CARGO_HOME/bin` (default `~/.cargo/bin`) and manages its own
uninstallation.

For the stripped artifact, build with Python 3, GNU binutils and locked
dependencies already cached. The package includes the executable,
build provenance, kernel manifest and third-party notices. Its outer
`SHA256SUMS` verifies the tarball and the metadata alongside it. The
archive contains checksums for its extracted members.

```sh
tools/release/package.sh --target-dir target/pkg-build-a --out-dir target/pkg-a
tools/release/package.sh --target-dir target/pkg-build-b --out-dir target/pkg-b
(cd target/pkg-a && sha256sum -c SHA256SUMS)
(cd target/pkg-b && sha256sum -c SHA256SUMS)
cmp target/pkg-a/SHA256SUMS target/pkg-b/SHA256SUMS
```

Run both builds with the same source tree, toolchain, linker and build
environment. Use fresh Cargo target directories for an independent build
comparison. The packager defaults `SOURCE_DATE_EPOCH` to the commit's
Unix timestamp and records the revision and worktree dirty flag. For
release qualification, build from a clean checkout.
