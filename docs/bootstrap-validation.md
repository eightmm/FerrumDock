# Bootstrap validation record

Date: 2026-12-01. Scope: initial CPU numerical references, strict atom-record
inspection, CLI behavior, and implementation documentation. Toolchain: Rust
1.85.1 on x86_64 Linux. No CUDA implementation was built or executed.

## Executed checks

| Check | Result |
| --- | --- |
| `cargo fmt --all -- --check` | Pass |
| `cargo clippy --workspace --all-targets --locked --offline -- -D warnings` | Pass |
| `cargo test --workspace --locked --offline` | Pass: 26 tests |
| `cargo build --release --locked --offline -p fd-cli` | Pass |
| Release `status`, `plan`, `atom-types`, `inspect-pdbqt`, `score-pair`, `demo` | Pass |
| Local Markdown file links | Pass |

The test total comprises 6 chemistry/parser tests, 8 CLI integration tests,
8 optimizer tests and 4 pair-scoring tests. The suite covers finite-difference
gradients, type parameters, atom identity, unsupported/malformed input,
non-finite evaluations, negative curvature, failed line search, budget limits,
and explicit failure when molecular docking is requested. Tests are deterministic
and do not download scientific datasets.

The synthetic BFGS demonstration converged in 7 accepted iterations and
12 joint energy/gradient evaluations to gradient norm `1.259894600442e-8`.
These are numerical-fixture results, not docking convergence or performance.
The explicit `N_D`/`O_A` pair at 3.4 Å produced a single-pair contribution of
`-0.110167908472` kcal/mol; this is not a binding-affinity prediction.

The four-atom example retains noncontiguous serial IDs and the distinct `C`,
`N`, `HD`, and `Cl` labels. The inspector explicitly reports that non-atom
records and chemical topology were not validated.

## Review and limits

Independent code review checked BFGS/Armijo state updates and termination,
pair derivatives, pinned Vina type parameters, PDBQT field offsets, and the
boundary between atom records and molecular import. The implementation does
not copy upstream docking source.

No end-to-end molecular docking, complete AD-to-XS typing, Vina/GNINA parity,
CUDA execution, throughput, RMSD success rate, or multi-GPU scaling was tested.
Those capabilities are not present. The CI workflow repeats the CPU checks;
its name and results must not be presented as GPU validation.

FD-000 is complete as an initial reference scaffold. FD-001 has only its raw
record and explicit registry foundation; prepared topology, contextual typing,
torsion trees, complete atom maps and provenance remain the next implementation
work. See [the implementation plan](implementation-plan.md).

The paragraph above records the 2026-12-01 state. For the 2026-12-02 FD-001
changes, see the [FD-001 completion note](implementation-plan.md#fd-001-completion-note).
