# Focused global-search and local-optimizer experiments

Status: proposed implementation/experiment plan, not implemented or measured.
Inspected main: [41b69f27](https://github.com/eightmm/FerrumDock/commit/41b69f272a26853ae452dd8e6d15c1fbda39a93a)
(2026-12-02). No open PRs at inspection. #13 geometry metric and #15
CUDA Rust RFC have merged; use actual source and recorded GPU evidence rather
than stale roadmap status. Existing FD-007/009 own these experiments; labels
S0–S3 below are local work stages, not new canonical milestone IDs.

## Decision and scope

The initial research scope is **one established MC baseline, one promising
existing local optimizer, one geometry ablation, and two global-search
alternatives**. Do not implement an optimizer zoo or the Cartesian product of
all searches, optimizers and scoring functions.

| Role | Keep / test | Rationale |
| --- | --- | --- |
| Global reference | Existing MC (mutation + local relaxation + Metropolis) | Stable, independent logical chains; reuse host and verified resident path |
| Local reference | OPT-00 BFGS + Armijo | Current default and regression control |
| Local candidate | OPT-01 L-BFGS + Armijo | Best existing FD-009 candidate; less quadratic state and promising measured quality |
| Local ablation | Fixed-chart geometry scaling on the selected local method only | Reuse existing #13 metric and ScaledObjective; addresses mixed translation/rotation/torsion scales |
| Global candidate 1 | LGA-inspired population search | Established AutoDock-GPU precedent; straightforward population batching |
| Global candidate 2 | CSA-inspired bank search | Different mechanism to explore and retain distinct basins; independent trial local solves are batchable |

Keep OPT-02 cautious L-BFGS and OPT-03 ADADELTA available as existing
regression variants, but do not spend the first-wave budget on them. Defer
DE, PSO, CMA-ES, replica exchange, FIRE, Adam, CG, trust-region,
hybrid coarse/fine and AI. Adaptive MC is a small optional later ablation,
not a sixth first-wave arm. AD4 is a separately prioritized scoring profile,
not an extra cross-product of this Vina-only search experiment. CLS and parallel line-search trials
are independent conditional follow-ups only if profiling shows serial
step-selection/evaluation latency is limiting the selected optimizer. Do
not combine them with scaling or CSA before standalone evidence.

### Evidence and motivation

The current [FD-009 report](../benchmarks/fd009_optimizer_report.md) already
includes four complexes, three seeds, retained-graph automorphism-corrected
RMSD and GPU L-BFGS histories 3/5/7. In matched requested budget docking,
OPT-00 versus OPT-01 mean symmetry RMSD is 4.21 versus 2.96 A, and mean GPU
kernel time 1467 versus 1293 ms. FD-010 reports 12–18% screening throughput
improvement on its 12-task workload. The equal-GPU-time calibration is not
exact, local outcomes differ by ligand and no wider validation supports
changing defaults. Do not repeat the old history sweep as a new contribution.

[Geometry metric](geometry-aware-optimizer.md) provides the CPU numerical
reference, not proof of better molecular docking. The geometric metric is
not an energy Hessian.

CSA precedent: [LigDockCSA (2011)](https://pubmed.ncbi.nlm.nih.gov/21837636/)
and [CSAlign/CSAlign-Dock (2022), section 2.2.2](https://doi.org/10.1016/j.csbj.2022.11.047).
The former shows that a better search energy can produce less native-like
poses under an imperfect score; the latter uses a locally relaxed bank,
mutation/crossover and a shrinking distance threshold. These motivate a
controlled FerrumDock experiment, not a transfer of their accuracy, scoring
function, ring library or published performance. The proposed method is
named CSA-inspired until its specific algorithmic contract is documented;
do not claim a reproduction of either tool.

## S0. Establish a common evaluation harness

Before adding policies, inspect `fd-optim/src/mc_search.rs`:
`SearchConfig`, `PoseSearchEvaluator::optimize_batch`, `optimize_pose_local`,
`CandidatePose`, `SearchAccounting`, RMSD and RNG functions. The current
`dock.rs` uses the host MC controller with CPU or CUDA local optimization.
The newer `fd-cuda/src/resident_mc.rs`, heterogeneous layout, cooperative
optimizer and CUDA Rust tests exist; distinguish code, CLI wiring and live
validation. Reuse those boundaries, do not invent a second solver or scheduler.

- One search-level evaluation interface, exact per-trial status and work
  accounting, and one shared final candidate retention/ranking path.
  Preserve existing MC counters/manifest compatibility; new policies get
  versioned search-specific counters rather than fabricating MC acceptance.
- A strict global joint-evaluation quota must include initial minimizations,
  every trial, retry, line-search evaluation, failed work and any final
  refinement (report stages separately). Reserve a trial cap before launch,
  debit measured work, and never overshoot the task quota. Verify exact
  accounting of backend errors; if work is unknown, mark the run invalid
  for matched-work comparison rather than silently charging one evaluation.
- Stable task, ligand, trial and logical RNG identity independent of physical
  device/lane; bounded state, cancellation at safe batch boundaries, finite
  values, feasibility, original atom mapping, and reproducible configuration.
- Fix Vina, receptor, ligand state, grid/spacing, precision, backend, final
  refinement mode, output modes and final RMSD clustering for this wave.
  Do not mix a score change, compiler port or thread/warp mapping change
  into algorithm comparisons. Primary search-only experiment uses no direct
  refinement; report optional equal-policy refinement separately.
- Initially use host control and existing CUDA batched local solve (CPU
  FP64 for unit/reference tests). Compare on one verified GPU/backend.
  Port the winning global policy to a resident implementation only if
  supported and after its algorithmic evidence; never infer GPU residency
  from host state or an ignored test.
- Use existing FD-009 and `benchmarks/compare_engines.py` infrastructure and
  extend only the missing configuration/counter/report surface. Do not
  add a second benchmark runner solely for this plan.

## S1. Select the local optimizer (two + one configurations)

Run MC with OPT-00 and OPT-01 under identical starts, local cap, global
budget and score. Use OPT-01's existing default history of 7 as the initial
choice, keep the already measured histories 3 and 5 as diagnostics only;
no new history grid. Add a narrow local-evaluation sweep (64/128/256) only
on the development subset if the 128-eval result is budget-sensitive.
Keep 128 for the first global-search comparison. Preserve current defaults.

Pick at most one local method L* for the next experiment, using matched
quality/time evidence, not the lowest mean search energy alone. A tie or
inconclusive result retains OPT-00. Then test **only L*** with the existing
fixed-chart geometry metric enabled, not both optimizers with all scalings.

For the geometry ablation, freeze
`G = diag(J^T W J / sum W) + lambda I` and
`S = diag(G)^(-1/2)` at the local starting pose; evaluate the exact same
energy at `z = S*y` and transform the gradient by `S^T`. Reuse
`fd-core::geometry_metric` and `ScaledObjective`. Apply damping/floors in
the declared coordinate metric and validate against finite differences.
Preserve rotation chart limits in physical chart coordinates, actual
displacement and existing scientific convergence/status semantics;
transformed gradient stopping must not create artificial convergence.
No adaptive basis or unsafe quasi-Newton history reuse within a solve.
Start with CPU molecular adapter and matched-start tests; if beneficial,
make an equivalent explicit CUDA variant via the selected kernel language,
with validated ABI and numerical parity. Include metric construction cost.
Only promote the scaled version to L* if it improves the measured
quality/time frontier; otherwise drop it from subsequent arms.

## S2. Compare two alternative global policies with the SAME local method

The local method, history, scaling flag, scoring and local cap selected in
S1 are frozen. Use the same initial random pose list, total evaluation cap,
feasible-domain rules, max output modes and final selection in every arm.
For the first development run, use 16 logical starts/bank entries in all
global arms, bounded batches up to 16, and the same initialization budget.
These are experiment parameters, not changes to production defaults.
Charge initialization and failed attempts; disclose any incomplete bank.

### S2-A LGA-inspired population search (minimal viable variant)

Use the same 16 initial locally relaxed poses, score, local optimizer,
evaluation caps and final archive as the fixed MC and CSA arms. This is
a controlled memetic/Lamarckian search experiment, not a byte-compatible
AutoDock-GPU reproduction. [AutoDock-GPU reference paper](https://doi.org/10.1021/acs.jctc.0c01006).

Reuse the pose-aware mutation/crossover and generation snapshot machinery
from CSA: a coherent rigid-body transform, or an authoritative torsion
subtree, with normalized quaternions and wrapped angles. Do not copy
Cartesian atoms or change the molecular graph. Selection and replacement
are the policy difference. Maintain a per-ligand bounded population with
stable member IDs and a separate common final-output archive.

- Each logical generation retains the best feasible member (elitism).
  Select parents via seeded two-way tournament on search objective;
  break ties by stable identity. Sample distinct parents if available.
  Generate up to N-1 offspring, using the same fixed crossover probability
  and mutation amplitudes as the CSA arm. Apply the same local optimizer
  and local budget to every offspring in this first controlled experiment.
  This all-offspring choice isolates the search policy; it is not the
  AutoDock-GPU default selective local-search fraction.
- Successful eligible local minimization replaces the offspring genotype
  with the relaxed pose (Lamarckian inheritance). The next generation
  consists of the retained elite and eligible offspring, ordered by
  logical offspring ID. If an offspring is invalid or local solve fails,
  retain an eligible parent in its slot with explicit status and unique
  population slot identity; do not fabricate a new successful candidate.
  If a generation is partial due to budget/cancellation, commit only
  finished eligible work, keep untouched slots and preserve the elite.
- No Dcut-based replacement in LGA. Final-output RMSD clustering stays
  identical across arms; record population diversity rather than
  silently changing the search algorithm to CSA.
- Use deterministic generation snapshots and stable logical IDs to
  allow physical launch splitting without changing parent selection.
  Start host-controlled with the existing batched local solve.
  Count every initialized/attempted/evaluated candidate and local trial.
  Validate strict quotas, failed/cancelled generations, rigid ligands,
  nested torsions, elitism, inherited relaxed pose, stable parentage,
  and physical batch split invariance.

A later selective-relaxation or island LGA experiment is allowed only if
measured benefit justifies it; it needs separate budget/selection rules.
Do not infer a GPU-resident LGA implementation from host control.

### S2-B CSA-inspired conformational bank (minimal viable variant)

Use an independently prepared per-ligand bank of 16 feasible finite-energy
locally relaxed poses. Keep an immutable initial-bank snapshot and a bounded
evolving bank; also feed the common final-output archive (not the same
state as the evolving bank). No mixing of ligands, chemical states or
receptor coordinate frames. If initialization exhausts its quota, return a
documented partial/failed result rather than creating duplicate poses.

A round takes a stable-ID snapshot of current bank members, selects one
trial per seed in stable seeded order, and uses the existing random
mutation half of the time and valid pose-parameter crossover plus mutation
half of the time. Donor from current or initial bank with equal probability;
exclude self when possible. A crossover copies a rigid-body transform
(translation/orientation as a coherent unit) or a torsion subtree block
from a donor, using the authoritative torsion tree and valid normalized
quaternion/periodic angles. Never interpolate unrelated atom coordinates,
break rings or change chirality. A rigid ligand uses the rigid-body move.
Document all RNG purposes and chosen-parent/trial IDs. Generate from the
snapshot, batch local optimize, then commit results in stable trial-ID
order; physical launch order must not alter logical bank updates.

For each eligible trial with objective E and distance d to the closest
bank member, compare using receptor-frame heavy-atom RMSD. Reuse the
existing stereo-aware graph constraints where available; if the mapping
or symmetry enumeration is capped or incomplete, label the metric
accordingly. No independent ligand alignment. Choose one metric per
ligand/run; do not silently switch during annealing. For ties use stable
IDs. The current code's exact/capped/unknown distinction must be retained.

- If d <= Dcut, replace the nearest member only if trial E is strictly lower.
- If d > Dcut, replace the worst-energy member only if trial E is strictly lower.
- Handle an underfilled bank explicitly: add valid distinct members up to
  the cap within the same charged budget; near-duplicates replace only with
  lower energy. Never fill by fabricating candidates.
- Dcut starts at max(0.75 A, half the mean pairwise distance of the initial
  valid bank), then decreases linearly in consumed post-init evaluation
  quota fraction to 0.75 A; define the single-member case as 0.75 A.
  Freeze Dcut for a generation snapshot and record the actual value.
  These are provisional experimental constants, not published defaults.
- All failures, truncation, invalid candidates, duplicate IDs and budget
  exhaustion remain explicit. Only the same local termination/feasibility
  policy used by MC determines eligibility. Preserve the best eligible
  pose independently of bank replacement and final archive.

Tests: hand-constructed nearest/worst/equal-energy cases, distance threshold
boundary, symmetry-equivalent and chiral fixtures, no-valid/partial bank,
nonfinite/failed local solve, zero torsion, nested torsions, deterministic
parentage and commit order, exact budget and cancellation, physical
batch split invariance within the same logical round, atom/pose identity,
and CPU/GPU local-solve parity. Record bank distance distribution, number
of bank replacements, basin coverage, CPU bank overhead, and scoring time.
A faster or lower-energy search with worse native-like pose recovery
is not automatically a success.

## S3. Limit experiments to at most FIVE distinct algorithm combinations

| Arm | Global search | Local solver | When |
| --- | --- | --- | --- |
| A | MC fixed | OPT-00 | Required regression baseline |
| B | MC fixed | OPT-01 | Required leading candidate |
| C | MC fixed | Winner of A/B + geometry scaling | Single independent ablation; proceed only after CPU correctness |
| D | LGA-inspired | Final L* from A/B/C | One new global policy |
| E | CSA-inspired | Same final L* | One new global policy |

The unscaled or scaled MC arm that selected L* is reused as the global
control at identical settings (rerun if budget, revision, or hardware differs).
Do not combine LGA and CSA replacement policies or test every local variant. Do not cross
with Vinardo, alternate history, temperature schedules or launch mappings.
Run only the best new global candidate and its corresponding MC control
on the untouched confirmation set; if both are inconclusive, retain MC.
A new sixth algorithm combination requires a specific measured failure or
bottleneck and a separately prioritized follow-up, not an automatic sweep.

## Separate AD4 follow-up, not a factorial sweep

Complete and validate AD4 molecular/grid scoring under FD-014.03 before
using it in docking. Keep the primary five arms Vina-only. Once AD4 is
ready, compare the selected global policy with the same validated local
solver under AD4, using the corresponding Vina result as a reference
under identical chemistry where compatible. Compare pose success and
throughput, not raw energies across scoring profiles. An optional
AutoDock-GPU-style LGA + ADADELTA + AD4 arm may be tested only after
the validated AD4/LGA paths exist, with pinned AutoDock-GPU comparator
and explicit AD4-specific optimizer parameters. To isolate optimizer
effect, compare LGA + selected L* + AD4 against LGA + ADADELTA + AD4;
reuse the former if already measured, otherwise run it only when this
follow-up is explicitly prioritized. No blanket promotion, no all-score
cross-product. Keep AD4 parameterization and kernel-performance
changes independently reviewable.

### Deferred: adaptive MC (optional one-factor ablation)

Retain existing MC acceptance/temperature, mutation type probabilities,
initialization, archive and local solver. Add one bounded scalar multiplier
per logical chain to the existing translation, rotation and torsion step
amplitudes. Start at 1.0; clamp to [0.5, 2.0], preserve physical units,
normalize rotations, wrap torsions and cap angular amplitude at pi.
Use a deterministic window of 8 post-init proposal attempts; compute the
acceptance fraction from trials that reached the existing MC acceptance
decision, log numerical/infeasible/local-failed attempts separately.
If no trial reached a decision, leave scale unchanged. At each window
boundary in the first half of the declared proposal horizon update
`log(scale) += 0.5*(acceptance_fraction - 0.35)`, clamp and freeze afterward.
The constants are one predeclared heuristic; do not run a target-rate/temperature
sweep. If the quota ends first, stop normally; do not extend work to adapt.
No acceptance rule change, no extra energy evaluations, no shared chain
adaptation. This is a basin-search heuristic, not a claim of equilibrium
MCMC sampling or detailed balance.

Test exact baseline replay with adaptation disabled, scale bounds,
direction of the update, all-invalid window, short/cancelled runs,
logical RNG determinism, and finite state. Report acceptance by move type,
scale trajectory, basin diversity, invalid fraction and total effort.

### Deferred T09 staged budget allocation

T09 is a separate WS19 experiment on reallocating a declared search budget
across logical MC chains. The prototype uses energy, stagnation, and basin
novelty under the configured candidate RMSD metric. It remains test-only,
and the benchmark rejects `--arms mc_adaptive` during argument parsing.
The default benchmark continues to use the existing static MC arm. The
reporter can still read historical `mc-adaptive-v1` records. Those records
describe the pilot's allocation settings and direct-order novelty rule.

Before enabling T09, qualify and freeze one initialization policy with
isolated development and holdout evidence against random starts. The
[existing Halton checks](release-checklist.md) establish deterministic opt-in
behavior. The initialization comparison is still open. A staged comparison
must pin the initial exploration quota, reserve the follow-up quota, cap
work per chain, count failed and truncated evaluations, and report total
work. Verify bitwise static MC replay with adaptation disabled. T09 does
not change the separate D08 move-amplitude experiment above.

## Evidence plan and promotion

1. Smoke: existing four prepared complexes, 3 paired seeds, current FD-009
   settings as regression. Include synthetic tests for policy invariants.
2. Development: select and freeze 12–24 representative complexes spanning
   low/high torsions, small/large ligand, pocket complexity and easy/hard
   docking. Record IDs, preparation/provenance and inclusion policy before
   examining outcomes. Use 3 seeds initially and fixed actual evaluation
   budgets; freeze hyperparameters before confirmation. If the required
   fixtures are unavailable, record the blocker rather than silently
   substituting hand-picked successes.
3. Confirmation: a separate 48–64 complex set (or an explicitly justified
   available benchmark with comparable coverage), 5 paired seeds. Include
   no-pose, failed, invalid and unsupported cases in denominators. Use
   independent chemically valid receptor-frame RMSD; report exact vs
   approximate symmetry status, top-1/top-k <=2 A recovery, pose validity,
   score, diversity and per-complex paired deltas. Keep ranking and
   "best-of-K" quality separate. No reference pose in search inputs,
   stopping, tuning or ranking other than disclosed box definition.
4. Compare both equal actual joint-evaluation budget and equal wall/GPU
   time. Calibrate time budgets on development cases only; report achieved
   time distributions and calibration error. Count CPU preparation, bank/
   archive work, transfers, grid, local search and final output in wall time.
   Use warmed kernel measurements only as diagnostics. Record exact device,
   driver, kernel language/artifact SHA, scorer/profile, optimizer,
   precision, seeds, all actual work, peak memory and errors; repeat timing
   measurements and report variability. If GPU access is absent, do not
   claim device performance. Existing 1/2/4-GPU work stays independent.

Suggested decision rule for review (pre-register margins before confirmation):
first pass numerical correctness and no new systematic validity/failure
regressions. Then prefer a method only if it improves top-1/top-k recovery
at comparable wall time, or reduces time at comparable recovery. As a
provisional practical threshold, seek >=5 percentage points top-1 success
improvement at matched time or >=10% wall-time reduction at matched quality;
noninferiority margin for top-1 success 2 percentage points, explicitly
report uncertainty (paired complex-level bootstrap or equivalent) and
hard-case strata. Small or ambiguous samples are inconclusive, not proof
of equivalence. A lower energy or kernel-only speedup is insufficient.
Do not change defaults without separately reviewed representative evidence.

## Implementation handoff

- FD-009: first extend existing opt00/01 measurements and implement a
  minimal geometry-scaled molecular local adapter if needed. No new
  optimizer family/duplicate score equations.
- FD-007: introduce the minimum policy selection and validated search
  configuration needed for S2; preserve current CLI defaults. Reuse
  `PoseSearchEvaluator`, `CandidatePose`, prepared graph, metric and
  final candidate pipeline. Existing opt00–03 CLI names remain. Proposed
  `--search mc|lga|csa` (or equivalent validated config) is not
  currently advertised. Unsupported backend/policy combinations fail
  explicitly, never fall back silently. Keep search-specific metadata
  in run manifests and screen compatibility where actually supported.
- Device work: first host policy + batched existing local solver, then
  CUDA Rust resident adaptation or bank acceleration only for winners,
  consistent with the [migration gates](cuda-rust-migration.md) and
  existing heterogeneous and cooperative kernels. Do not couple language
  changes to algorithm promotion.
- Before any code change run existing CPU checks; run relevant actual
  GPU suites separately and record evidence. The first implementation PR
  should be S0/S1; S2-A and S2-B can be independently reviewed after that
  contract is stable. Keep new AI dependencies and model work out of scope.

This proposal contains no code, tests executed, new measured result or
default change. All numerical constants, benchmark sizes and promotion
thresholds are proposed reviewable experiment settings, not established
optimal values.
