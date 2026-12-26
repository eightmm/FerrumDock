# Contributing

Start with [PROJECT.md](PROJECT.md), [AGENTS.md](AGENTS.md), the
[documentation map](docs/README.md) and the relevant item in the
[implementation backlog](docs/implementation-backlog.md).
The first deliverable is empirical CUDA docking with reproducible numerical
behavior. Keep feature proposals tied to that scope.

## Development environment

The CPU build and the checks below use the pinned Rust 1.100.1 host
toolchain, rustfmt, Clippy, a
native linker, a C compiler and the dependencies resolved by `Cargo.lock`.
The Linux CLI build includes Arrow, Parquet and Zstandard dependencies, and
the C compiler builds the Zstandard C library. At runtime, the
CUDA backend loads the driver and bundled PTX.
[Verified environments](docs/release-checklist.md)

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --locked --offline -- -D warnings
cargo test --workspace --locked --offline
cargo test -p fd-cuda --example fd009_optimizer_bench --locked --offline
cargo test -p fd-cli --example search_policy_bench --locked --offline
cargo build --release --locked --offline -p fd-cli
cargo run -p fd-cli --locked --offline -- status
cargo run -p fd-cli --locked --offline -- --help
```

Run `cargo fetch --locked` after toolchain installation on a clean checkout
to provision dependencies for the offline checks. Update the committed
`Cargo.lock` when workspace dependencies change.

Reuse Cargo's default `target/` for routine checks. When a comparison needs
isolated builds, give each job a temporary `CARGO_TARGET_DIR` and remove that
job's cache after its last consumer exits. Keep evidence in `results/` rather
than in the build tree. Older `target/` directories can contain measurements
as well as binaries; check before cleaning the whole tree.

For changes to the optional Python tools, run the policy checks.

```bash
python3 -m py_compile tools/meeko_offline.py benchmarks/compare_engines.py
python3 -m unittest discover -s tools/tests -v
python3 -m unittest discover -s benchmarks/tests -v
```

On an authorized NVIDIA GPU, run the device tests separate from CPU CI.

```bash
cargo test -p fd-cuda --locked --offline -- --include-ignored --test-threads=1
cargo test -p fd-cli --test dock_real_pdb --test screen_cli --locked --offline -- \
  --ignored --test-threads=1 --skip live_two_device_screen_preserves_task_identity
```

The two-device test requires at least two visible CUDA ordinals. Record the
device, driver, toolchain, PTX, workload and observed results with the change.
[Live GPU commands and evidence](docs/release-checklist.md#4-cpu-vs-gpu-validation)

## Reviewable changes

State the concrete problem, supported input subset, what changed, and the
verification performed. Include a numerical fixture or measured result when
changing scoring, geometry, optimization or a GPU kernel. Use the existing
real-PDB fixtures and benchmark protocol for scientific checks. Ordinary unit
tests should use local inputs.

Unimplemented capabilities must fail explicitly. Synthetic fixtures, prepared
inputs and actual molecular predictions must be clearly labeled. Keep test
structures small and record their origin. Do not commit generated binaries,
large datasets, private structures or model weights.

Update the applicable task status with evidence. Update CLI
help and documentation whenever supported inputs or outputs change. Record new
research ideas as hypotheses rather than changing defaults without comparison.
Update the detailed backlog item and relevant component contract with each
implemented increment. [Implementation backlog](docs/implementation-backlog.md)

FerrumDock-owned code is licensed under Apache-2.0, and the workspace sets
`publish = false`. Record the source revision, review redistribution rights and
preserve applicable notices for any upstream source or parameter asset import.
[License](LICENSE) · [Decision record](docs/open-decisions.md#d-015--q-019-resolution)
