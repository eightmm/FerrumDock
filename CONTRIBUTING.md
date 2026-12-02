# Contributing

Start with [AGENTS.md](AGENTS.md), [PROJECT.md](PROJECT.md), the [documentation map](docs/README.md) and
the [implementation backlog](docs/implementation-backlog.md).
The first deliverable is empirical CUDA docking with reproducible numerical
behavior. Keep feature proposals tied to that scope.

## Development environment

Rust 1.85.1, rustfmt, Clippy and a native linker are sufficient for the current
workspace. `rust-toolchain.toml` pins the toolchain. There are no external Rust
dependencies. CPU builds do not require CUDA. The experimental device backend loads the CUDA driver and bundled PTX at runtime; see [release checklist](docs/release-checklist.md) for verified targets.

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --locked --offline -- -D warnings
cargo test --workspace --locked --offline
cargo build --release --locked --offline -p fd-cli
```

Cargo's offline flag applies after toolchain installation. The committed
`Cargo.lock` records workspace resolution. Update it when workspace dependencies
change.

## Reviewable changes

State the concrete problem, supported input subset, what changed, and the
verification performed. Include a numerical fixture or measured result when
changing scoring, geometry, optimization or a GPU kernel. Use the existing real-PDB fixtures and benchmark protocol for scientific checks; do not download datasets during ordinary unit tests.

Unimplemented capabilities must fail explicitly. Synthetic fixtures, prepared
inputs and actual molecular predictions must be clearly labeled. Keep test
structures small and record their origin. Do not commit generated binaries,
large datasets, private structures or model weights.

Update [the task status](docs/implementation-plan.md) with evidence. Update CLI
help and documentation whenever supported inputs or outputs change. Record new
research ideas as hypotheses rather than changing defaults without comparison.
Update the detailed backlog item and relevant component contract with each
implemented increment. A documentation draft alone does not complete a task.

The distribution license is undecided. This bootstrap contains independent
reference implementations; any upstream source import needs recorded
provenance, a compatible licensing decision and the original notices.
