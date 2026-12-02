# FerrumDock — project charter and execution roadmap

Snapshot: **2026-12-02**, main baseline
[`038d0936`](https://github.com/eightmm/FerrumDock/commit/038d0936aa544723ea5cedd49abc1479c87b8475).
Read [AGENTS.md](AGENTS.md) for implementation rules. This is the high-level
project source of truth, not a replacement for the detailed
[implementation plan](docs/implementation-plan.md),
[backlog](docs/implementation-backlog.md) or
[decision register](docs/open-decisions.md). Recheck code/PRs/CI before using
the snapshot; branch state may change.

## Mission

FerrumDock is a Rust-hosted, CUDA-native empirical molecular docking engine for
structure-based drug discovery. Deliver reproducible, high-throughput protein–
small-molecule docking for both one receptor/many ligands and many independent
receptor–ligand pairs. Make routine inputs easy to prepare and make additional
empirical scoring functions, optimizers, and eventually AI rescoring easy to
integrate without rewriting the search engine. The long-term ambition is a
unified native molecular docking and inference runtime; the first supported
product is classical docking, not a neural inference framework. Device source
is Rust-first subject to the gated cuda-oxide feasibility/migration in
[#15](https://github.com/eightmm/FerrumDock/pull/15); validated CUDA C++/PTX
remains the baseline until replacement is proven.

Correctness and speed are joint requirements. The research contribution should
be measured GPU execution and docking-quality improvement, not a Rust port
alone or a claim that existing tools lack batch functionality. GNINA, Vina,
Uni-Dock and relevant Vina-GPU/AutoDock-GPU modes are comparators, not assumed
inferior. No unmeasured numerical speedup or accuracy target is an achievement.

## Product scope

| Core now | Follow-up, gated | Deliberately deferred |
| --- | --- | --- |
| Rigid receptor, ordinary flexible small molecule, explicit box, prepared graph | Raw PDB/mmCIF and SDF/MOL/SMILES via optional verified preparation; named special chemistry profiles | General protein folding/pocket prediction, flexible receptor, covalent docking |
| Vina/Vinardo-form empirical scoring, independent search and local optimizer | Upstream typing/score parity, AD4 and custom empirical terms with separate validation | AI rescoring, neural gradients, learned search |
| CLI, reproducible files and manifests, single/multi-receptor screening | Multi-GPU, true GPU-resident search, cross-ligand execution, robust packaging | UI, web service, remote orchestration platform |

Support for a format is not support for all chemistry inside it. Metals,
cofactors, waters, macrocycles, peptides, modified residues, salts and ambiguous
state/stereo require explicit profile decisions and evidence. Initial raw
preparation may use RDKit/Meeko in a separately installed pinned environment;
prepared-only Rust/CUDA remains independent.

## Target architecture

```mermaid
flowchart TD
    A[Raw receptor and ligand records] --> B[Optional preparation workers]
    P[Validated prepared inputs] --> C[fd-chem canonical prepared graph]
    B --> C
    C --> D[Scorer-specific validated typed arrays]
    D --> E[Bounded ready queues and compatible microbatches]
    R[Immutable receptor grid cache] --> F[Device-local GPU workers]
    E --> F
    F --> G[GPU-resident MC and local optimizer target]
    G --> H[Candidate ranking and CPU output workers]
    H --> I[Pose files and task/attempt manifest]
    I --> J[Reproducible benchmark evidence]
```

This is a target architecture. On main the CPU still owns MC initialization,
mutation and acceptance, GPU local optimizers operate on one ligand at a time,
and the screen loop prepares/searches/writes synchronously in bounded groups.
Scoring, search, optimizer and execution policies must remain independent.
Use existing scheduler and canonical prepared-molecule contracts. See
[architecture](docs/architecture.md), [CUDA spec](docs/cuda-backend-spec.md) and
[scoring extensions](docs/scoring-extension-spec.md).

## Verified main snapshot

| Area | Main behavior and scope |
| --- | --- |
| FD-001/002 | Strict `fdmol-v1` + PDBQT graph import, AD/XS typing, pose and torsion kinematics, fixed chart and gradients |
| FD-003/014 | Analytic Vina/Vinardo direct/grid CPU scoring and CUDA profile support; not full upstream parity |
| FD-004/005/006 | CUDA grid evaluation/build and device local optimization; four optimizer variants, Blackwell evidence |
| FD-007/008 | Real `dock` CPU/CUDA, host-controlled MC, batched local solve, candidate clustering and pose/manifest output |
| FD-009 | Four complexes, three seeds; BFGS remains default, L-BFGS candidate |
| FD-010/011 | Bounded scheduler and device routing library; main `screen` uses one device, serial ligand execution and receptor grid cache |
| Raw input | `inspect-input` for PDB/PDBQT/SDF V2000 inspection, not chemical preparation; fixture generation is not production adapter |
| FD-013 | CPU CI and recorded GPU support matrix, packaging and license unresolved |
| FD-012 | AI adapter deferred |

Evidence: [main CPU CI](https://github.com/eightmm/FerrumDock/actions/runs/46817143697)
at the stated SHA: 249 tests passed, 0 failed, 13 hardware-dependent tests
ignored; formatting, strict Clippy, release build and smoke checks passed.
[Recorded GPU validation](docs/release-checklist.md) is on one RTX PRO 6000
Blackwell Max-Q (CC 12.0, driver 580.178.04), not a multi-device certification.
[FD-005](benchmarks/fd005_blackwell_report.md) compares CUDA mappings and
CPU/device energy/gradient accuracy; [FD-009](benchmarks/fd009_optimizer_report.md)
compares local optimizers and short docking runs.
[Compatibility results](docs/compatibility-and-validation.md) are narrow
prepared crystal-pose evidence, not proof of Vina/GNINA docking parity.

## Active development snapshot — separate from main

The following implementation and design workstreams are open Draft PRs, not
merged capabilities. The seven implementation heads #7–#13 had passing CPU
checks at the earlier 2026-12-02 snapshot; #8 and #10 also passed dependency-free
Python policy tests. The #15 migration is a design proposal, not a validated
CUDA Rust implementation. Recheck current heads/checks before acting. No newly
claimed live CUDA, pinned chemistry or external-engine result follows from these checks.

| PR | Head (snapshot) / base | Deliverable | Still required |
| --- | --- | --- | --- |
| [#7](https://github.com/eightmm/FerrumDock/pull/7) | `0fdb3322` / main | Prepared-input prefetch and configurable nominal resource budgets | Real overlap, memory and throughput measurements; hard accounting for producer/deferred payloads |
| [#9](https://github.com/eightmm/FerrumDock/pull/9) | `5b542dbe` / #7 | CUDA owner per device, static sharding and result aggregation | 2/4-device tests, cache affinity, dynamic load balancing and real free-memory limits |
| [#11](https://github.com/eightmm/FerrumDock/pull/11) | `42c82409` / #9 | Bounded CPU output worker, matched write acknowledgements | Slow/error writer and cancellation tests, actual pipeline timing |
| [#8](https://github.com/eightmm/FerrumDock/pull/8) | `106a5a3d` / main | Standalone selected PDB/SDF/SMILES preparation bridge | Exact RDKit/Meeko execution, stereo/H/atom mapping, shared helper and optional persistent worker integration |
| [#10](https://github.com/eightmm/FerrumDock/pull/10) | `393216f1` / main | Multi-seed prepared latency benchmark runner | Real pinned engine runs, verified symmetry-aware mapping, batch throughput comparator |
| [#12](https://github.com/eightmm/FerrumDock/pull/12) | `5bf148d0` / main | Checked heterogeneous host packing | Actual CUDA multi-ligand local solver, matching PTX and resident MC |
| [#13](https://github.com/eightmm/FerrumDock/pull/13) | `f8b41d58` / main | CPU geometric diagonal metric and scaled objective | Integration into molecular solve, controlled experiments and CUDA version |
| [#15](https://github.com/eightmm/FerrumDock/pull/15) | `cd19a87f` / main | Gated Rust-first CUDA kernel migration | Actual cuda-oxide compiler/ABI/driver PoC, three-way numerical comparisons and matched-work performance gates |

Runtime stack: **#7 → #9 → #11**. Review and update parent before child; retarget
children as appropriate after a permitted parent merge. #8/#10/#12/#13 are
independent workstreams on main. Recheck the heads and actual merge bases,
especially after other contributors push. Do not recreate closed design PRs
[#3](https://github.com/eightmm/FerrumDock/pull/3)–
[#6](https://github.com/eightmm/FerrumDock/pull/6) blindly: they were closed
without GitHub merges, and some of their intent is already implemented on main
or the newer branches. Extract only still-relevant contracts after checking
the current code. Their proposals FD-015/016/017 remain extension labels,
not evidence that the original proposed 82-item backlog was merged.

## Execution roadmap

The priorities below select among unfinished tasks in the existing backlog.
Work on independent lanes concurrently when owners and hardware permit,
without overlapping file ownership or changing the same scientific baseline.
Choose small independently verifiable increments. Promote only after tests,
review and documented evidence. No blanket authorization to merge or release.

| Priority / lane | Next implementation | Completion gate |
| --- | --- | --- |
| P0-R — CUDA Rust feasibility (#15) | Isolated pinned cuda-oxide toolchain, actual driver-loaded pair kernel PoC; port equivalent kernels in gated stages | CPU FP64/CUDA C++/CUDA Rust comparisons, supported driver and GPU execution, reproducible artifacts; retain C++ if blocked; no AI dependency |
| P0-A — FD-007/010 GPU throughput | #12 host ranges → same-grid multi-ligand CUDA local solve → bounded GPU MC chunks with stable per-chain RNG/state/archives | Checked offsets and memory; CPU/single-ligand vs batched parity on mixed sizes; actual PTX and GPU tests; correct effort and error accounting |
| P0-B — FD-010/011 runtime | #7/#9/#11 validation → bounded actual async preparation/dispatch/output, measured memory, device-local cache, fair dynamic routing | First ready task executes before all input is prepared; count/byte limits, slow producer/writer, EOF, cancellation, failure/attempt drain; 1/2/4-GPU real runs |
| P0-C — FD-015/016/017 proposals, FD-001/003 extensions | #8 live adapter and strict importer integration, atom maps, exact typing oracle; normal PDB/SDF first | Explicit state/profile, atom/charge/bond/H preservation, real backend tests, atom-by-atom type/radius/flag and energy-term comparison; ambiguous inputs fail |
| P0-D — FD-008/009/010 comparison | #10 actual GNINA/Uni-Dock/FerrumDock experiments, prepared-only and end-to-end, paired and screening modes | Pinned engines, inputs, seeds, all failures, independent RMSD and quality/time curves, full stage timing and hardware provenance |
| P1-A — FD-009 optimizer | Larger L-BFGS comparison, #13 geometry-aware solver, CLS/parallel trial/hybrid ablations | Same start, effort and quality controls; finite-difference/chart checks; no default promotion from 4-case exploratory result |
| P1-B — FD-011 capacity and overlap | Measured free-memory budgets and reusable workspace/staging pools, event-owned double buffering, optional CUDA graphs | No stale lease/unsafe context sharing, peak memory within chosen limits, real copy/compute overlap and throughput benefit |
| P1-C — FD-015/016/017 coverage | mmCIF, SDF V3000, SMILES/MOL2 and explicit support policies; robust source/output mapping | Tested supported matrix, no silent state/graph/coordinate changes, per-profile validation and preparation failure coverage |
| P2 — FD-014/013 | AD4/custom empirical profiles, supported distribution, license decision and reproducible packaging | Own typing/charges/terms/derivatives/reporting/CPU-device parity; clean installation, documented support matrix and notices |
| Later — FD-012 | Optional Python-free final rescoring after classical readiness and explicit prioritization; native Rust model ports only if warranted | Reference model parity, explicit ownership, IDs/units/direction, tested model integration; no host callback in native hot loop |

High-performance path: keep typed grids and search state on device, specialize
kernels at launch, batch across compatible ligands, retain logical chain
identity, overlap CPU preparation/transfer/compute/output with bounded queues,
and route independent work across assigned GPUs. Profile before optimizing:
the narrow current local kernel and sequential screen do not yet establish the
end-to-end bottleneck. Reuse receptor grids by scientific identity, not name.

## Staged product development — classical first, AI later

These stages describe priorities and dependencies, not completed capabilities.
Classical workstreams may proceed concurrently; a compiler feasibility blocker
must not stall the validated empirical C++ path.

| Phase | Scope and gate |
| --- | --- |
| 1 | CUDA Rust feasibility and equivalent kernel migration (#15), retaining the proven baseline until validated |
| 2 | GPU-resident global search, heterogeneous batching, bounded runtime and real multi-GPU execution (#7/#9/#11/#12) |
| 3 | Scoring/typing parity, direct/optimizer quality experiments, representative GNINA (empirical-only)/Uni-Dock quality-throughput comparison |
| 4 | Supported raw preparation, high-volume screening/recovery, packaging and empirical release readiness |
| 5 — deferred | FD-012.01/.02: first optional, Python-free **final** rescoring adapter for a concrete exportable model; an ONNX-compatible runtime is a candidate, not a chosen dependency |
| 6 — deferred | Native Rust model inference, only for selected validated models/operators with a measured portability, maintenance or performance benefit |
| 7 — deferred | Gradient-enabled refinement or AI-guided search (FD-012.03), with separate scientific objective and budget contracts |

The activation gate for phases 5–7 is explicit owner prioritization after a
supported classical baseline (representative scientific and end-to-end speed
evidence, stable task/pose identities, verified resource and failure accounting,
supported preparation and reproducible deployment). Unfinished AI work is
not a blocker for the classical release. Do not introduce ONNX Runtime,
TensorRT, Burn, Candle, PyTorch, model converters, neural kernels, model
weights or speculative inference crates in phases 1–4. Python may still be
used for optional chemistry preparation or later offline model export/training.

**Preserve four boundaries during ordinary classical work only:** canonical
chemical graph and reversible source/retained/output atom mappings; stable
task/attempt/pose identities, coordinates/frame and ragged batch spans;
separate empirical search, optimization and final-score semantics; scoped
device/context/stream ownership and event-backed buffer leases. These are
already required for correct empirical docking and screening. Do not freeze
a public tensor ABI, force zero-copy, manufacture model features, or build
an adapter stub before a concrete model justifies it. Keep current output and
CLI behavior truthful. See [scoring extension contracts](docs/scoring-extension-spec.md#4-deferred-external-adapter-boundary)
for the detailed later FD-012 gates.

## Acceptance metrics and promotion

Use existing [benchmark protocol](docs/benchmarks.md), [optimizer plan](docs/optimizers.md),
[prepared input](docs/prepared-input-spec.md), [search and pose](docs/search-and-pose-spec.md)
and [runtime/release](docs/runtime-and-release.md).

| Gate | Minimum evidence |
| --- | --- |
| Numerical correctness | Independent atom typing/parameter/energy components, derivative sweeps, profile-specific CPU/GPU tolerance reports and invalid-input/error checks |
| Scientific docking | Fixed receptor-frame RMSD (validated chemistry-aware symmetry where available), top-1/top-k success, score/pose validity and all attempted cases; multiple seeds |
| Speed | Wall time including required preparation, grids, transfers, search and output; first committed result; steady throughput; matched-effort and matched-quality/time curves |
| Scaling | Single GPU first, then 2/4 GPUs when authorized and available; CPU/I/O limits, per-stage queue/idle time, memory peaks and workload mix |
| Runtime correctness | Stable task/atom/attempt IDs, deterministic seed policy, bounded memory, exact failure/cancel/output accounting, no silent fallback |
| Release | Reproducible source/PTX/toolchain, CLI reflects actual support, CI + relevant GPU validation, license/packaging and documented unsupported cases |

Do not infer throughput from kernel-only timing or equate exhaustiveness flags
across engines. Fixed-budget comparisons must disclose actual evaluations.
Optimization default changes require a separately reviewed result across
representative ligands/complexes and adequate seeds, not one favorable average.
Project-wide completion is a supported empirical docking release with verified
scientific quality and end-to-end performance, not a count of closed PRs.

## Start a CLI coding session

Read [AGENTS.md](AGENTS.md) and [CLI handoff](docs/cli-handoff.md). On a fresh
checkout, run CPU checks and inspect `ferrumdock --help`. Select the next
eligible workstream above; if a branch or PR has moved, refresh the evidence.
At each increment record base/head, task ID, changed behavior, tests actually
run, quantitative results when available, limitations, and next work. Preserve
historical benchmark evidence at its original revision.
