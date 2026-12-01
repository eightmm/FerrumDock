# Open decisions and implementation risks

Status: implementation decision register, updated 2026-12-02. Accepted scope is
recorded in [decisions.md](decisions.md). The recommendations below are working
defaults for implementation, not claims that the options were benchmarked,
implemented or approved as permanent scientific behavior.

Resolve each decision before the milestone that depends on it, using the
smallest experiment or fixture that addresses the uncertainty. Ordinary design
choices can be made and documented within the task; this register does not
require a new permission request for every field or algorithm parameter.

## 1. Input, chemistry and geometry

| ID | Choice still to settle | Recommended starting point | Decide by / evidence |
| --- | --- | --- | --- |
| Q-001 | Exact prepared-molecule schema, strictness and source mapping | Adopt or revise the per-molecule draft in [prepared input](prepared-input-spec.md); prepared PDBQT plus authoritative topology sidecar; reject unknown fields outside an explicit extension map | FD-001.01: accepted schema examples, round-trip identity, missing/invalid/version cases |
| Q-002 | Whether and when to support bare PDBQT connectivity inference | Keep it a separately named, pinned compatibility profile; do not make it the strict profile's silent fallback | Before implementing that profile: upstream bond/type fixtures and documented limitations; not required for the first strict importer |
| Q-003 | Preparation adapter, protonation, hydrogens and charge provenance | Keep preparation external; record the actual producer/version/options and preserve unknown states; do not invent a default pH or repair missing chemistry in the importer | FD-001.03/.06: explicit/merged hydrogen and formal/partial charge fixtures; exact preparation tool selection remains open |
| Q-004 | First ordinary-atom compatibility profile and supported exceptions | Use the pinned Vina ordinary-atom reference with explicit unsupported pseudoatoms/chemistries; GNINA default settings must not be assumed identical | FD-001.04 and FD-003.04: label/type/parameter and complete-objective comparison reports |
| Q-005 | Pose anchor, rotation chart and quasi-Newton history | Fixed root-heavy-atom centroid, scalar-first Hamilton quaternion storage, world tangent increments and fixed local chart per solve; reset history when a chart changes | **Resolved for the CPU reference** ([record](#q-005-resolution)) |
| Q-006 | Molecular exclusions and reporting reference state | Derive pair mobility/exclusions from authoritative topology; distinguish raw TORSDOF, active torsions and effective Vina reporting torsions | FD-003.01/.02: independently expected pair lists and score-only versus docking-reference examples |
| Q-007 | Grid size/spacing, interpolation, cutoff, box penalty and final direct refinement | Exact derivative of the chosen interpolated energy; name any clamped-grid/soft-penalty policy; keep final hard feasibility separate | FD-003.03/.04: edges, nodes, cutoff cases, resolution errors and upstream differences; no generic Vina parity until those choices match |

An authoritative graph establishes input connectivity; it does not certify
that the molecule was prepared correctly. A fixed input graph also does not
provide missing stereochemical output annotations automatically. Preserve what
is supplied and reject an output capability whose required information is absent.

### Q-005 resolution

2026-12-02, task `fd-002-003-spec-align` (commit pending owner admission).

- **Anchor:** `c0` is the unweighted centroid of root-fragment heavy atoms.
  The earlier code averaged all root atoms, so retained root hydrogens moved
  the anchor, and an empty root list silently selected every atom. Both are
  fixed; invalid roots are errors. This changes the pose parameterization of
  ligands with root hydrogens; identity-pose coordinates are unchanged.
- **Chart:** scalar-first Hamilton quaternions, world-frame left increments and
  one fixed `LocalChart` per solve with `||phi|| < pi`. Out-of-chart trials are
  rejected by the line search. History stays within one chart, so no transport
  is needed. A restart at a new base is not implemented.
- **Alternative not taken:** optimizing tangent increments with retraction
  after every step, which needs a defined history transport.
- **Representation:** `Pose::translation` is `t - c0`; torsions wrap to
  `(-pi, pi]`. Revisit before serialized poses or a device layout depend on it.
- **Evidence:** [pose specification section 3.2](search-and-pose-spec.md#32-cpu-implementation-status).
  CUDA layouts have not adopted this chart.

## 2. Device execution and search

| ID | Choice still to settle | Recommended starting point | Decide by / evidence |
| --- | --- | --- | --- |
| Q-008 | Rust CUDA bindings, build/link arrangement and public device boundary | Keep a minimal versioned C ABI for native computation; select a maintained binding or small wrapper based on required APIs, lifetime guarantees and build complexity | FD-004.01/.02: optional build, ABI/layout checks and real runtime error handling; no dependency selected by this document |
| Q-009 | CUDA toolkit/driver, host compiler and first supported GPU architecture | Start with the actual available development hardware and a narrow recorded matrix; keep CPU-only checks usable | FD-004 and FD-013.01: observed compile/run/numerical evidence; do not infer support for untested combinations |
| Q-010 | FP32/FP64 use, reduction order and device capacities | FP64 CPU reference; assess an explicit FP32 device variant; checked capacity sizing and no relaxed math by default | FD-004.04/.05: term/gradient errors, downstream sensitivity, spills/occupancy and supported-limit tests |
| Q-011 | Thread/warp/block mapping and kernel fusion | Compare plausible layouts on representative atom/torsion/batch sizes; preserve correctness and explicit lifetimes across both split and fused variants | FD-004.05, then FD-006: complete evaluation and local-solve measurements; no persistent-kernel requirement |
| Q-012 | RNG algorithm, seed derivation and schedule reproducibility | Version logical chain/mutation keys; preserve identity through compaction; prefer explicit per-chain quotas when repeatability matters | FD-007.01/.05: replay under supported batching changes; disclose deadline/shared-budget nondeterminism |
| Q-013 | Initial-pose distribution, move sizes, temperature, quotas and diversity thresholds | Start with explicit versioned parameters for the documented MC state machine; never import an upstream default without checking its semantics | FD-007: distribution/unit tests, state-machine cases and seeded quality experiments; no numerical defaults are frozen here |
| Q-014 | Optimizer acceptance/promotion criteria | Keep full BFGS/Armijo as baseline; compare L-BFGS, line search and ADADELTA separately; use time/quality and failure behavior | FD-006/009: matched-start local tests followed by real docking comparisons; iteration count alone is insufficient |
| Q-015 | Grid caching, OOM retry, cancellation and partial batches | Cache by scientific identity; reduce concurrent batch width without reducing per-task effort; safe cancellation boundaries and complete task accounting | FD-008/010: failure/retry/cancel tests, resource lifetime checks and no lost/duplicate work |

The feasibility report may recommend proceeding, revising a layout/contract, or
pausing a costly implementation path. It must state which observation supports
the recommendation. A preliminary fast kernel does not settle the quality or
end-to-end search questions.

## 3. Interfaces, evidence and release

| ID | Choice still to settle | Recommended starting point | Decide by / evidence |
| --- | --- | --- | --- |
| Q-016 | Molecular command flags, config format and output schema | Use the responsibilities and precedence in [CLI/artifacts](cli-and-artifacts.md); version manifests; one explicit result row for every task | FD-008.01/.02: golden CLI/output examples and invalid/partial cases; proposed commands are not current syntax |
| Q-017 | Exact error codes and batch process exit policy | Preserve the current bootstrap codes until molecular behavior exists; distinguish unsupported input, execution failure, cancellation and usable partial results in artifacts | FD-008/010: scripting examples and mixed-success behavior; allocate any new exit code deliberately |
| Q-018 | Initial dataset, comparator builds, seed count and tolerances | Small justified fixtures first; pinned relevant upstream modes; select tolerances from precision/error sensitivity before evaluating the final comparison set | FD-003.04/005/008: provenance, per-case records, error distributions and uncertainty; provisional tolerance suggestions are not validated gates |
| Q-019 | Project license and distribution contents | Preserve independent implementation and upstream notices; record a deliberate owner license decision before a supported distribution | FD-013.03: selected license, dependencies/artifacts and matching source; does not block the present documentation work |
| Q-020 | Additional empirical scorer order and extension mechanism | Keep initial Vina profile narrow; add Vinardo, AD4 or custom terms only when prioritized with their own chemistry/parameter/reporting contract | FD-014: complete profile fixtures and CPU/device evidence; no assumption that changing a weight table adds a scorer |
| Q-021 | First external model/framework and in-memory interface | Defer model selection; preserve stable pose IDs, requirements, score semantics and ownership; start with no-gradient final rescoring | FD-012 when separately prioritized: end-to-end adapter/mapping tests; DLPack or zero-copy is conditional, not guaranteed |
| Q-022 | Checkpointing, flexible chemistry and other deferred features | Revisit only with a concrete workload and separate geometry/state contract | [Deferred backlog](implementation-backlog.md#5-deferred-topics-retained-without-making-them-release-gates): no first-release dependency created here |

## 4. Risks that must have an evidence owner

| Risk | Practical consequence | Work that exposes or controls it |
| --- | --- | --- |
| Wrong topology, hydrogen state or contextual type | Fast, numerically consistent evaluation of the wrong chemistry | FD-001 independent typing fixtures and source/atom-map provenance |
| Gradient differs from the evaluated objective | False optimizer convergence or systematic pose errors | FD-002/003 finite-difference sweeps, grid derivatives and explicit nonsmooth cases |
| CPU/device mismatch is hidden by averaging | A small ligand/type class fails despite acceptable global error | FD-004 per-term/per-case maxima, nonfinite/error counts and representative classes |
| CUDA microbenchmark is mistaken for docking acceleration | Claimed speedup disappears with local optimization, grids or transfers | FD-005 evaluation boundaries, FD-008 whole-docking evidence and FD-010 pipeline timing |
| Faster search uses different scientific effort | Improved throughput is purchased by silently reduced search quality | FD-007 budget accounting and FD-008/009 equal-time/matched-quality comparisons |
| Wrong cache or lost atom/task identity | Results attach to a different receptor, ligand or preparation state | FD-003 cache keys, FD-008 output round-trip and FD-010 mixed-batch fixtures |
| Async lifetime or size errors | Invalid memory access, stale results or a run reported complete too early | FD-004 ABI/stream/capacity checks and FD-010 cancellation/retry cases |
| Scheduling changes the intended RNG streams | Unexplained run differences or duplicate trajectories | FD-007 logical RNG identity and explicit reproducibility scope |
| Unsupported chemistry appears accepted | Plausible-looking poses outside the validated model | FD-001 support errors, FD-008 capability matrix and FD-013 release notes |
| Extension work obscures the core feasibility question | Time is spent on APIs/models before useful docking exists | FD-005 decision gate; FD-012/014 remain separately prioritized |

## 5. Closing or revising an entry

Record the chosen option, reason, alternatives considered, implementing commit,
supporting fixture/report, and affected schema/profile/CLI versions. Mark the
entry resolved or superseded with a link; do not erase the earlier assumption.
Update the owning detailed contract and backlog evidence together. Promote a
working default into [decisions.md](decisions.md) only when its scope is clear.
