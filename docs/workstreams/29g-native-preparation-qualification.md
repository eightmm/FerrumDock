# WS29-G [P0 release gate/P2] — Qualification and conditional device acceleration

> Historical only (2026-12-18): raw preparation has moved outside FerrumDock. The current CLI consumes `fdmol-v1` and PDBQT pairs.

Parent [#60](https://github.com/eightmm/FerrumDock/pull/60); design-only.
Baseline 1b5f07a9. Depends on relevant A–F lanes; integrate #31/#51/#52
benchmark/conformance and #50 evidence-gated policies. No actual GPU
job submission, dependency upgrade or default cutover in this document.
Do not revive #40 fitting, decoy campaigns or #45 external AI.

## G01: Compare fair preparation baselines
Pin exact RDKit 2026.9.3/Meeko 0.8.0 reference environment used by
existing tools; verify tool availability and record failures. Compare
(1) current file/subprocess path, (2) competent persistent parallel
RDKit/Meeko workflow with same CPU/memory and bounded workers,
(3) native in-memory Rust. Separate startup/intermediate serialization,
graph/state/H/charge/typing, embedding, FF optimization, queue/cache,
GPU docking/refinement and Parquet commit costs. No language-speed
claim without measurement. Match state/profile, requested coverage,
conformer attempts and work/retention or report real algorithmic
differences. Include isolated preparation and end-to-end wall, cold/
warm cache, 1/1k/100k ligands and representative 1M if practical,
variable size/rings/flexibility/charged/stereo/unsupported cases,
single/multiple receptors and side-chain ensembles. Report valid yield,
failures/unsupported all denominators, throughput, p50/p95 latency,
peak RSS/pinned/VRAM, CPU saturation, GPU idle, cache bytes, dependency
build/binary footprint. 1/2/4 GPUs only actual assigned resources.

## G02: Scientific gates
Required exact graph/state/map and preserved input heavy geometry
where specified; charge/atom types and score parity under same declared
profile/tolerance; independent stereo, geometry, ring closure and FF
energy/gradient reference. Native generator need not match stochastic
ETKDG coordinates; compare valid conformer yield, aligned symmetry-
aware coverage/diversity, strain and downstream receptor-frame pose
recovery/validity at matched total preparation+search work and matched
end-to-end wall. Report per-stratum failures and intervals; no target
holo ligand/rotamers in generation, no fitting to benchmark. Separate
rigid receptor, redock, apo/crossdock, ring-rich and chemistry support.
Independent held reference labels only for evaluation. Use existing
paired fixture and #31 evidence harness; no new broad datasets or
automatic downloads. Establish thresholds and unsupported matrix
before final runs; no weaker tolerance or cherry-picked accepted set.

## G03: Conditional CUDA conformer generation
Only after profiling proves repeated isolated minimization/sampling/
clash or diversity is meaningful bottleneck and B validated CPU
reference passes. Graph, aromaticity, templates, H/charge and distance
bounds CPU first. Do not port whole RDKit or introduce CUDA C++.
Candidate: batched ragged Cartesian FF energy/gradient/minimizer with
checked atom/bond/angle/torsion/pair offsets and independent conformer
ownership, shared immutable topology, bounded per-conformer workspace,
correct exclusions/1–4/units and constraint/stereo checks. Existing
SE(3)+torsion device local solver cannot be reused as Cartesian
objective unchanged. Reuse numerical primitives after explicit chart
contract and ABI validation, Rust-authored PTX and reproducible bundle
per #21/#53. Compare CPU FP64 oracle/finite differences, per-term and
full gradient/energy, convergence/validity/selection and exact work,
ragged shape, cancellation, overflow and device errors; no unsafe
context crossing or silent CPU fallback. Evaluate equal-quality
end-to-end throughput including H2D/D2H and competing docking GPU
work. Device scheduling must not starve docking or reduce budget.
Promotion conditional on net benefit; if CPU adequate, keep CPU.

## G04: Promotion and maintenance
All relevant A–F capability rows must pass hard scientific/integrity/
resource and reproducible locked offline Rust 1.100.1 build checks.
Pin versions and audit third-party code/data/FF parameter licenses
independently, update notices, dependency provisioning and CI. Review
performance and chemistry coverage target before enabling native
default; explicitly refuse unqualified cases, optional explicit
reference provider remains until supported coverage. Preserve prepared
path, historical benchmarks and external oracle tests. Update help,
status, support matrix, README/AGENTS/PROJECT and #50/#51/#52 only with
observed evidence; no unsupported state, macrocycle docking, receptor
repair, FF or GPU claims. Native code not automatically faster than
RDKit. Report actual commit/tests/hardware/work and unresolved blockers.
