# WS21 — Native CUDA operation closure

The original implementation contract used baseline
[6d4ee052](https://github.com/eightmm/FerrumDock/commit/6d4ee0527a40e3cee54745dfa48d3e7897ee0dfd).
Owner scope (2026-12-04): remove external AI rescoring (#45); finish native
empirical scoring, minimization, docking and screening through FerrumScore.
CPU FP64 is retained as a scientific reference and usable backend. CUDA
uses only Rust-authored bundled PTX (cuda-oxide); no C++ reintroduction,
neural dependencies, subprocess score adapter, fitted parameters (#40),
or implicit CPU fallback. Chemistry preparation, scheduling, file I/O and
explicitly reported host validation may remain host-side.

## Fixed-pose CUDA scoring update

The Vina and Vinardo direct scorer uses one 128-thread block per pose. It walks
the prepared receptor and the declared ligand intra-pair list, keeps the pose
unchanged, and reports intermolecular energy, intramolecular energy and box
penalty separately. Its workspace scales with the receptor, the ligand pair
list and the pose coordinates. The grid thread, warp and block entries now
accept the grid profile and evaluate Vinardo intra pairs with the same potential
as the local solver. Grid minimization measures its initial pose through the
fixed-pose energy interface for both profiles.

The new PTX is generated with the pinned cuda-oxide revision and Rust 1.99.1.
Hardware parity tests compare direct energies and flexible Vinardo grid results
to CPU references. Live execution of this artifact remains pending.

## Wave O23 implementation

Base revision `408272ec9a277dee351cc07e5d931424b7ef7e89`.

| Work | Implemented in O23 | Remaining |
| --- | --- | --- |
| N01 | Shared prepared operation, objective, backend and profile checks. CLI help and status derive the operation matrix from those checks. Unsupported combinations exit 2 before execution or output publication. | Additional profiles and execution modes require validated implementations. |
| N02 | `score-complex --backend cuda --mode grid` launches the fixed-coordinate pose-grid kernel for Vina and for Vinardo when the variable intra pair list is empty. The checked batch wrapper returns intermolecular, intramolecular, box and total energies in input order. CPU direct and grid scoring retain their FP64 paths and existing output. | The bundled pose-grid kernels implement Vina intra terms. Vinardo with variable intra pairs exits 2 before the CUDA session opens. Full support requires a profile-aware pose-grid kernel. Direct CUDA and separate gradient-free device computation await device work. |
| N03 | `minimize` uses the supplied pose, the same box and scoring inputs as `score-complex`, and the existing fixed-chart opt00–opt03 on CPU direct/grid or CUDA grid for Vina and Vinardo. The Rust research API adds `dock_grid` for CPU/CUDA grid MC. | CUDA direct finalization and native direct research runs. |
| N04/N05 | Legacy typed `dock` retains its CPU execution and CUDA availability diagnostics. Regression tests cover CPU operations and early rejection. | Live Blackwell qualification, wider typed request coverage, and later device options. |

The score-only CUDA interface downloads energy/status outputs and accounts for
one fixed-pose energy-output call per pose. The bundled kernels compute
Cartesian gradients in device scratch. The score-only interface launches no
optimizer and downloads no gradient buffers. The existing joint interface
continues to return gradients. All kernels and PTX provenance files are
unchanged.

`minimize` writes the prepared atom order to `poses.pdbqt` and `poses.sdf` and
publishes `manifest.json` last in an exclusively created run directory. The
`fd-minimize-v1` manifest records the initial/final score breakdown, world-frame
pose parameters, termination, actual local iterations and joint evaluations,
initial measurement work, and artifact digests. The initial measurement is
reported separately from `--local-evals`. For CUDA Vinardo with variable intra
pairs, the initial measurement uses the profiled solver's joint evaluation
with an explicit zero iteration cap and checks the observed work. For the
other CUDA cases it uses the same fixed-pose score path as `score-complex`.

The existing double-ensemble operation selects its grid-search backend and
retains its defined CPU direct ranking stage (recorded under `rank_policy.backend`
in the ensemble manifest), and `dock`/`screen --refine-direct rescore|minimize`
similarly preserves its explicitly declared CPU direct-sum post-refinement stage
after CPU or CUDA grid search (recording `evaluation_mode`, `direct_refine_evaluations`,
and `refine_direct_ms` separately in `manifest.json`). Help and status describe both
hybrid paths cleanly. Standalone `score-complex --backend cuda --mode direct` and
`minimize --backend cuda --mode direct` exit 2 while CUDA direct scoring is unavailable.
CPU direct scoring/minimization remain available.

[CLI flags and artifacts](../cli-and-artifacts.md#standalone-scoring-and-minimization)
[Capability table](../../crates/fd-cli/src/capability.rs)
[CUDA pose batch tests](../../crates/fd-cuda/tests/ws21_pose_grid.rs)
[CLI and research tests](../../crates/fd-cli/tests/ws21_operations.rs)

On Rust 1.85.1, the locked offline release workspace suite recorded 696 passed,
0 failed and 65 ignored. Formatting, strict all-target Clippy, release
status/help and the FD-009 optimizer example tests also passed. The relative
Markdown audit found 0 broken links or anchors.

### Live qualification

The worker sandbox exposes no NVIDIA device nodes and `nvidia-smi -L` cannot
communicate with the driver. On the assigned Blackwell host, run the usual
single-device CUDA matrix, including the new score-only and research API
smokes. Run the existing ensemble and screen two-device tests only when the
host has two assigned visible devices.

```sh
cargo test -p fd-cuda --locked --offline -- --include-ignored --test-threads=1
cargo test -p fd-cli --test ws21_operations --locked --offline -- --ignored --test-threads=1
cargo test -p fd-cli --test dock_real_pdb --test screen_cli --locked --offline -- \
  --ignored --test-threads=1 --skip live_two_device_screen_preserves_task_identity
```

## Original contract and follow-up gates

### Baseline gaps and ownership

- main: score-complex accepts direct/grid Vina/Vinardo, CPU AD4 and direct
  Ferrum S0/S1, but does not parse a backend. There is no independent
  molecular minimize command. dock.rs ScoringKind and fd-cuda/grid.rs
  CudaScoringProfile contain only Vina/Vinardo.
- GpuGridEvaluator (dock.rs) overrides batch evaluation and minimization;
  single-pose evaluate_pose explicitly rejects CPU-like use. Existing device
  grid/local solver and pair batch primitives are useful, not yet a complete
  component-reporting evaluator or independent direct molecular CUDA objective.
- dock/screen --refine-direct uses a CPU direct evaluator even after CUDA
  search. Ensemble final rescoring is also CPU. research_api.rs accepts CPU
  grid MC only; valid CUDA devices return BackendNotImplemented.
- Reuse #22 shared executor, #26/27 scoring, #29 solver, #33 geometry,
  #36 finalization, #37 restraints, #38 starts, #24/25 batching/resources.
  This increment owns the missing operation/capability integration, not
  independent versions of those algorithms. Retain the existing prepared
  CPU evaluator, manifests, device session and owned completion leases.
  Other new scorer-specific work uses the same typed boundary.

### N01 — Resolve an explicit capability before preparing or launching

Use one internal resolved request and capability table for score, minimize,
dock, screen, ensemble, and research API. Candidate structure (adapt names
to current types rather than add duplicate modules):

    NativeProfile { id, formula_version, parameter_digest, feature_digest,
                    environment_digest, precision, objective_reference }
    Operation = Score | Minimize | Dock | Screen
    ObjectiveMode = Direct | Grid | DeclaredHybrid
    Backend = Cpu | Cuda { ordinal, artifact_digest }
    PoseRequest { logical_id, prepared_state, pose, box_policy, profile, mode }
    PoseEvaluation { logical_id, terms, scalar, optional_gradient,
                     atom_map, execution, status, work }
    LocalResult { logical_id, pose, evaluation, stop_reason, actual_work }

Model the validated profile and objective separately from the launch mapping.
The table is queried by CLI help/status/plan and typed API; capabilities are
not claimed simply because an enum has a new variant. Version the numerical
contract, chemistry/parameter identity, execution variant and supported
operation. For CPU default compatibility keep existing flags and artifacts;
a new explicit CUDA request that is unsupported must fail before output
publication, not route to CPU. Do not silently change a scorer, objective,
precision, kernel mode or search effort in order to accept the request.
Preserve existing error exit codes and schema compatibility where possible.

### N02 — Exact score-only device evaluation, first Vina/Vinardo

Add a batch device entry for evaluating fixed poses with zero optimization
steps. Reuse shared geometry, validated site/pair layout and grid sampling.
Provide separate energy-only and joint value+gradient capabilities with
independent actual-call accounting. Do not simulate score-only by running
a local optimizer with an assumed one-evaluation cap: that may move the
pose, include unintended line search or use wrong accounting. Test that
coordinates, pose ID, atom order and torsions do not change.

For grid mode, build or upload the matching validated receptor grid once,
including profile-specific site typing, and evaluate inter, variable intra
and box terms. If an existing scalar grid cannot recover component sums,
extend versioned component outputs or label the precise total-only
capability; never fabricate the missing components as zero. For direct mode
evaluate exact declared receptor-ligand and variable intra terms on device
with same cutoff/exclusions, singular-geometry policy and derivatives as
the CPU reference. Start with a simple correct batched implementation and
bounded candidate/pair spans, then profile exact cell lists and fusion
under #27. Do not materialize unbounded receptor x ligand x pose pair lists
on host. Accumulate Cartesian derivatives and project through SE(3)+torsions
using the existing chart, pivot and fragment tree. Report raw terms and
profile-specific score/reference separately from feasibility penalty.

Wire score-complex --backend cpu|cuda [--device-ordinal N] with direct/grid
as supported; existing default CPU stays. Provide typed score-batch entry
reusing a device session. A requested CUDA score must actually use a
device evaluation entry and record PTX/source identity. Preparation,
serialization and independent validation may be CPU; do not call the CPU
scorer to generate or silently replace the GPU energy.

### N03 — Pose minimization and native finalization

Expose an operation to minimize supplied pose(s) without global search.
Proposed CLI: ferrumdock minimize --receptor ... --ligand ... --backend
cpu|cuda --scoring ... --mode direct|grid --optimizer opt00
--local-evals N --out-dir ... (settle exact spelling with #22; not available
at baseline). Allow optional bounds with explicit penalty policy. Seed is
not required for deterministic local minimization. Reuse the solver and
workspace, not a second BFGS implementation. Direct and grid objectives
are distinct: direct minimization must use derivatives of the same direct
scalar, not a grid gradient with a direct reported score. Preserve failed
or unchanged initial pose with explicit status and spent work; no fake
convergence. Include invalid starts and exhausted budgets.

Use the same native evaluation/minimize path for dock/screen
--refine-direct rescore|minimize and double-ensemble direct finalization.
When backend cuda is requested, execute the final score/minimize on CUDA
as supported; if unsupported, fail early or require a separately explicit
host-reference mode, with full provenance. Retain existing CPU refinement
for CPU execution and regression/reference. Record grid and direct
components, work and timing separately; select up to diverse top-K, verify
geometry after minimization, re-cluster final coordinates, and use common
reference across starts. A direct empirical rescore is NOT the removed
external AI command. No external scoring callbacks.

### N04 — Shared research interface and CPU-only option closure

Move only the reusable prepared/evaluator/solver/result interfaces from
fd-cli into the common runtime needed by typed callers. Extend DockRequest
and sibling operations with profile/operation/mode, native backend and
strategy/budget capability checks; no command-string subprocess, no
duplicate orchestration. Keep legacy CPU API behavior or version the change.
Use thread-owned device context; no Send/Sync raw buffer aliases. Include
batched caller-supplied starts and explicit output/artifact ownership.

Port compatible geometry diagonal preconditioning (opt00/opt01), exact
flat-bottom search restraints, and explicit random/Halton/conformer starts
to device solve and resident state under #29/#37/#38. Validate units,
gradient chain rule, rotation chart domain, feasibility and penalty
reporting. Precomputed Halton/start lists on host are legitimate, but
resident kernels must consume the exact supplied starts, not silently
regenerate or randomize them. Keep unsupported combinations rejected
until tested. Do not require all optimizer x scorer x mode combinations
to be product defaults; opt00 first, opt01 measured challenger, other
existing modes preserved for explicit supported use.

### N05 — Verification and promotion

1. CPU FP64 analytic and independent finite differences: component values,
   Cartesian and projected gradients, central/boundary cutoff cases,
   exact/near overlaps, fixed-distance exclusions and nested fragments.
2. Actual CUDA device with frozen starts, same profile/mode, explicit
   work: check each component, coordinates, gradients, acceptance/stop
   reason, repeated execution, zero-step evaluation and per-pose statuses.
   Compare grid vs direct only as different declared models. Freeze
   tolerances before confirmation; record precision and reductions.
3. End-to-end score/minimize/dock/screen/ensemble and research API parity
   on supported prepared fixtures; CPU-only build stays offline.
   Negative tests for invalid mode/profile/backend, missing feature,
   mismatched map/grid, cancellation, out-of-memory and no CUDA device.
4. Verify no hidden CPU evaluation after device request; collect separate
   H2D/kernel/D2H/refinement/selection wall times and actual value/joint
   calls (including failure) and artifact identity. Measure live GPU
   with the assigned lock, PTX manifest and device/driver.
5. Existing Vina/Vinardo default remains until independent quality/time
   evidence; update help, PROJECT, release matrix only for measured
   capabilities. No claim that all combinations or upstream parity are
   complete. Reuse #31 for broader confirmation and release.

Dependencies: #45 retirement policy (can implement reference work in
parallel); N01/02 unblock AD4 and Ferrum device profiles; N03/04 use the
same interfaces. Serialize edits to main.rs/dock.rs/device ABI with other
workstreams. Implement and measure incremental code PRs; the O23 host wrappers reuse the bundled kernels.
