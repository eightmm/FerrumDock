# Initial decisions

Updated 2026-12-01. These records summarize the project's founding conversation and distinguish accepted direction from experiments.

Implementation defaults and unresolved choices are tracked separately in
[open-decisions.md](open-decisions.md). Detailed proposed schemas and runtime
contracts do not automatically become accepted or implemented decisions.

| ID | Decision | State | Reason and consequence |
| --- | --- | --- | --- |
| D-001 | Use the project name FerrumDock | Accepted | Independent engine identity; no claim of official GNINA affiliation |
| D-002 | Prioritize empirical docking acceleration | Accepted | The immediate question is whether useful docking throughput/latency can improve |
| D-003 | Use Rust for the host and CUDA C++ for device computation | Accepted direction | Keep system interfaces manageable while using native CUDA optimization tools |
| D-004 | Build a small CUDA energy/gradient prototype before a complete engine rewrite | Accepted | Measure feasibility and bottlenecks early; a full Rust CPU docking engine is not a prerequisite |
| D-005 | Separate scoring, local optimization, and global search responsibilities | Accepted | Permit controlled experiments and later extensions without coupling every change |
| D-006 | Keep native hot loops on the device | Accepted direction | Avoid per-step host/Python callbacks; choose supported native variants before launch |
| D-007 | Start with a rigid receptor and a flexible single ligand | Initial scope | Make geometry, typing, and numerical contracts tractable; unsupported chemistry is explicit |
| D-008 | Start with full BFGS/Armijo as a reference and compare L-BFGS/line-search changes | Accepted experiment plan | A baseline is needed to attribute performance and quality changes |
| D-009 | Compare ADADELTA after the baseline | Candidate experiment | Relevant docking precedent exists; no Vina/CUDA superiority is assumed |
| D-010 | Keep CLS, geometric preconditioning, parallel trials, and hybrid budgets experimental | Deferred experiments | Their combined GPU benefit and scientific behavior are unverified |
| D-011 | Preserve a future external rescoring boundary | Accepted design constraint | Separate score metadata, atom identity, ownership, batching, and synchronization now |
| D-012 | Implement AI models and adapters later | Deferred | They are not required to validate docking acceleration |
| D-013 | Treat correctness and useful performance as joint release requirements | Accepted | Faster invalid or scientifically incomparable results do not meet the goal |
| D-014 | Delay heterogeneous receptors and multi-GPU scheduling until a useful single-GPU path exists | Initial order | Prevent early scheduling work from obscuring the primary compute question |
| D-015 | License FerrumDock-owned code under Apache-2.0 | Accepted 2026-12-07 ([resolution](open-decisions.md#d-015--q-019-resolution)) | Upstream code, dependencies and data retain their applicable terms. FD-013 release gates remain open |
| D-016 | Separate raw parsing, prepared topology, and scorer-specific typing | Accepted | PDBQT atom labels alone cannot resolve topology-dependent XS types; unknown chemistry must not be silently defaulted |
| D-017 | Start chemistry support with strict raw PDBQT records and explicit AD4/XS registries | Implemented subset | FD-001 adds `fdmol-v1` prepared import with declared graph, hydrogen/topology validation and AD4-to-XS assignment; chemical perception stays external |
| D-018 | Separate the search objective from reported affinity/reference corrections | Accepted | Vina's torsional normalization and internal reference are not additive raw pair terms; torsion counts have distinct meanings |

## What the conversation did not establish

No measured FerrumDock speedup, docking accuracy, superiority over Uni-Dock, four-GPU scaling efficiency, publication venue, or production optimizer has been established. Earlier numerical goals and qualitative rankings were discussion material, not accepted performance claims.

The repository is not committed to a full GNINA feature port, a general-purpose AI platform, or a broad collection of optimizers at the first release. Native module boundaries are useful even if only one scorer and optimizer are initially implemented.

## Temporary resident MC audit diagnostic

On 2026-12-09, the candidate-diversity audit added a hidden, unsupported
`dock` flag to observe which CUDA resident MC candidates reached and survived
the host selector. The flag is a temporary reproduction aid. Remove it once
follow-up evidence supersedes the audit conclusions, and preserve the audit
report and scalar evidence. The every-step observation flag inherits this
policy. It keeps the original archive admission schedule and adds a private
trace for the snapshot-coverage investigation. Remove it once follow-up
evidence supersedes those conclusions. [CLI audit entry](cli-and-artifacts.md#private-resident-mc-audit)

The final-snapshot bank experiment also uses a hidden diagnostic. It tests
whether the feasible current states observed in #156 improve recovery when
they enter the existing final selector. Ordinary runs retain their current
archive policy. Preserve the paired evidence and remove the flag once
follow-up results supersede it. [Final-snapshot bank experiment](../benchmarks/results/final_snapshot_bank_2026-12-09/RESULTS.md)

## Changing a decision

Record the triggering evidence, alternative considered, implementation impact, and validation implications. Keep superseded entries traceable. An optimizer or precision change needs benchmark evidence; an input-contract change needs migration/compatibility notes. Configuration names alone do not demonstrate support.
