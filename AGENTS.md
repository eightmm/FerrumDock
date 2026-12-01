# FerrumDock implementation instructions

## Mission and scope

Build a correct, measurable molecular docking engine with a Rust host and CUDA
C++ compute kernels. Empirical docking acceleration comes first. Preserve
scoring/optimizer boundaries for later extensions; do not start AI model
integration, neural-guided search, a UI, or a generic plugin platform without a
task that calls for them.

This repository currently contains numerical references and input-inspection
scaffolding, not a molecular docking application. Keep implemented, proposed and
unverified behavior explicit in code, CLI help and documentation.

## Begin each coding session

1. Read `README.md`, `docs/README.md`, `docs/cli-handoff.md`, and the current
   milestone/task in `docs/implementation-plan.md` and `docs/implementation-backlog.md`.
   Read the detailed component contract linked from the document index;
   chemistry/scoring changes also require `docs/chemistry-and-scoring.md`.
2. Check the branch, working tree, current source and task evidence. Preserve
   changes made by other people or agents.
3. Select the next eligible detailed task from the backlog dependency table.
   Implement one reviewable increment; update its status only with code and
   evidence. Draft defaults and unresolved choices are in `docs/open-decisions.md`;
   resolve routine choices within the task and record the reason.
4. Inspect the current CLI with `cargo run -p fd-cli -- status` and `--help`.
   A declared option or interface is not an implemented backend.

## Scientific and numerical contracts

- Coordinates are angstroms; angular changes are radians. Gradients are
  derivatives of the reported objective, not negative forces.
- Distinguish file atom labels, elements, AutoDock types, XS/Vina types and
  model-specific features. Do not infer chemical meaning from atom names.
- Keep stable atom IDs and input/output mappings. Never silently reorder atoms,
  add/remove hydrogens, change protonation, or fill missing charges/types.
- PDBQT records alone do not specify all bond orders or chemical preparation.
  Unknown types and unsupported chemistry must produce explicit errors.
- Keep pair energy, intramolecular energy, search penalties and final reported
  score separate. Raw affinity/model predictions cannot be blindly added to
  empirical energy.
- Pin upstream versions and preparation settings used for compatibility
  fixtures. Do not describe analytic pair agreement as full Vina/GNINA parity.
- Maintain a CPU numerical reference for the component being accelerated.
  A complete Rust CPU docking engine is not a gate for CUDA prototyping.
- GPU reductions need tolerance-based numerical validation. Do not promise
  bitwise trajectory equivalence across CPU/GPU or hardware/compiler versions.
- Treat L-BFGS, alternate line searches, ADADELTA, geometric preconditioning,
  parallel trials and hybrid minimization as separate experiments. Keep the
  baseline available and change one factor at a time.

## Architecture and implementation

- Rust owns validation, scheduling and explicit resource ownership. Native CUDA
  kernels own device inner loops. Select kernel/scorer/optimizer variants at
  launch boundaries; do not put host trait calls or Python callbacks in them.
- Keep CPU builds usable without CUDA. Do not silently emulate a requested GPU
  backend with a CPU demo. Backend availability and hardware presence differ.
- Avoid speculative empty crates. Extend current modules until actual code
  justifies a new crate. `fd-chem` is the prepared-input/typing boundary.
- A C ABI must specify lengths, layouts, atom order, precision, ownership,
  device and stream, completion and errors. Scope unsafe code to that boundary
  when it is implemented and explain its invariants.
- CPU numerical crates currently forbid unsafe code. Their interfaces are
  experimental, not a stable binary plugin ABI.
- Do not copy upstream implementation code without recording its source commit,
  applicable license and preserved notices. The repository has no selected
  distribution license yet.

## Checks and completion evidence

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --locked --offline -- -D warnings
cargo test --workspace --locked --offline
cargo run -p fd-cli -- status
```

Add focused tests for numerical gradients, parsing ambiguity, atom identity,
budget/termination semantics or real regressions. Synthetic optimizer tests do
not validate molecular docking. CPU CI does not validate CUDA execution.

GPU tasks must additionally record device, driver, CUDA/compiler, precision,
math flags, workload, warm-up, synchronization/timing boundaries and a profile.
Compare both quality at fixed time and time at matched quality. More short
trajectories or fewer evaluations is an algorithm change, not automatic evidence
of faster equivalent docking.

When finishing, report changed behavior, commands actually run, limitations and
the next eligible task. Update task evidence and relevant docs together. Follow
the user's current branch and publication instructions.
