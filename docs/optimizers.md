# Local optimization strategy

Status: experiment design with CPU references and CUDA `OPT-00`..`OPT-03` kernels; the FD-009 live Blackwell comparison ([findings](#7-fd-009-live-blackwell-cuda-opt-00opt-03-findings)) promotes no optimizer, so `OPT-00` remains the baseline. Updated 2026-12-02.

The `fd-optim` implementations are generic Euclidean numerical references. CPU BFGS can minimize the molecular search objective through the [fixed local chart](search-and-pose-spec.md#31-fixed-local-chart-for-the-first-molecular-bfgs) (`fd_scoring::FixedChartObjective`); this is not a validated molecular baseline or a verified reproduction of GNINA. The first molecular/GPU implementation must establish a baseline before changing optimizer families.

## 1. What should be optimized

For a rigid receptor and a flexible ligand, use three translation degrees of freedom, three tangent rotation degrees of freedom, and `T` independent torsions. Thus `D = 6 + T` under this scope.

Full BFGS maintains an inverse-Hessian approximation and typically requires quadratic state in `D`; L-BFGS retains a small history instead. However, docking has relatively few variables. An expensive energy/gradient evaluation, register spills, variable line-search counts, or low occupancy can dominate the matrix arithmetic. A smaller optimizer state is not proof of a faster docking engine.

A useful cost decomposition is:

`time ≈ energy evaluations × energy cost + gradient evaluations × gradient cost + direction/state work + launch/synchronization cost`.

Count joint energy/gradient calls separately from energy-only calls. Avoid charging a fused joint evaluation twice in reports. Measure both individual-pose latency and saturated-batch throughput.

## 2. First four experiments

| ID | Direction/state | Step selection | Purpose |
| --- | --- | --- | --- |
| OPT-00 | Full BFGS | Declared Armijo baseline | Establish CPU/CUDA reference behavior |
| OPT-01 | L-BFGS with fixed documented history | Same Armijo baseline | Isolate history/state reduction |
| OPT-02 | Cautious L-BFGS | Lewis–Overton conditions and declared stopping rule | Compare the relevant RILC-BFGS ideas after pinning their definition |
| OPT-03 | ADADELTA | Algorithm's adaptive updates plus explicit work/step safeguards | Compare a low-state first-order alternative |

Keep the objective, initial poses, preparation, precision policy, and search settings fixed within each local experiment. Report changes in evaluation budget and stopping rules explicitly. OPT-02 changes more than state storage; do not interpret its aggregate result as a pure L-BFGS effect.

RILC-BFGS combines limited-memory recursion, cautious updates, line-search changes, and stopping changes. Vina-GPU 2.1 also includes other pipeline improvements. Its published total speedup must not be attributed to an optimizer in isolation or presented as a FerrumDock prediction. Consult the implementation and publication together [R2–R3](references.md#r2--vina-gpu-21).

AutoDock-GPU provides relevant evidence that ADADELTA is a plausible docking local-search candidate. Its scoring/search context differs, so it does not establish superiority for a Vina objective or this kernel design [R4](references.md#r4--autodock-gpu).

## 3. Numerical safeguards

Each implementation must declare and test:

- Finite values/gradients, dimension checks, and valid configuration ranges.
- Maximum iterations and objective-evaluation budget, including line-search trials.
- Descent-direction verification and a defined fallback/reset policy.
- Curvature-update policy when `s^T y` is too small or nonpositive.
- Maximum step or molecular displacement where required by the algorithm.
- Quaternion/torsion update conventions and optimizer-history reset/transport.
- Convergence, evaluation-budget exhaustion, and failed line search as distinct terminations.

Nonfinite proposals should never be accepted as improvements. A failure should retain a known valid state and carry a reason, not fabricate convergence. Gradients and energies must represent the same declared objective, including its boundary and interpolation treatment.

### Implemented CPU reference behavior

OPT-00 through OPT-03 exist as FP64 CPU references (`minimize`,
`minimize_lbfgs`, `minimize_cautious_lbfgs`, `minimize_adadelta`). All four
are reachable on molecular objectives through `ferrumdock dock --backend cpu`
(a single-complex `3ptb` smoke run is recorded in
[compatibility-and-validation.md](compatibility-and-validation.md#10-phase-c-end-to-end-docking-observations-3ptb-and-10gs-2026-12-02));
that smoke run is not a controlled comparison. The CUDA FP32 kernels of the same
four variants are compared in section 7.

**Trial rejection.** A non-finite or `OutOfDomain` trial (for example a chart
rotation of `pi` or more) is rejected: line searches shorten the step, ADADELTA
stops with `LineSearchFailed`. At the initial point either is an error. Other
objective errors, including `SingularGeometry`, abort the solve.

**OPT-02 Armijo fallback.** The cautious L-BFGS search brackets for a step
meeting both Armijo and the weak-Wolfe curvature condition. If it ends without
one (line-search step count, evaluation budget, minimum/maximum step or an
exhausted bracket), it accepts the **lowest-energy Armijo-satisfying trial** it
saw. That step has no curvature guarantee. Its `(s, y)` pair is stored only if
it passes the cautious test `s'y > cautious_eps * ||g|| * ||s||^2`. With no
Armijo trial, the solve ends with `LineSearchFailed` or `MaximumEvaluations`.
OPT-02 is therefore not a pure weak-Wolfe method, and this fallback must be
part of any description of its results.

**OPT-03 best state.** ADADELTA has no line search, so energy can rise. The
update sequence continues from the current iterate, but the returned point,
energy, gradient and gradient norm are those of the lowest-energy valid state
(ties: smaller gradient norm). Iteration and evaluation counts cover the whole
trajectory. Convergence is tested on the current iterate; if that iterate meets
the tolerance but the returned state does not, termination is
`BestStateNotConverged`, never `GradientConverged`.

## 4. Later candidates

| Candidate | Why inspect it | Main unresolved question |
| --- | --- | --- |
| Nonlinear conjugate gradient | Linear state and inexpensive directions | Does extra line-search/evaluation work erase the saving? |
| FIRE | Low-state relaxation method | How should mixed translation/rotation/torsion scales and inertia be treated? |
| Adam or preconditioned GD | Simple batched updates | How many more evaluations are needed for comparable minima? |
| Barzilai–Borwein or diagonal quasi-Newton | Cheap scale adaptation | How stable is it on the actual piecewise/interpolated objective? |
| Curved line search (CLS) | Published docking line-search research | What is the exact compatible direction/path definition and GPU cost? |
| Parallel trial steps | May reduce an underfilled GPU's step latency | Does it waste evaluations when many poses already saturate the GPU? |
| Coarse/fine hybrid | May avoid over-refining weak proposals | Does early filtering remove poses that would reach useful basins? |

CLS is a real research direction [R5](references.md#r5--curved-line-search). A combination named “L-BFGS + parallel CLS + geometric preconditioning” is **not** an established FerrumDock method. Reproduce the actual line-search algorithm before treating the phrase as an implementation specification. A diagram of several step sizes is not sufficient to define CLS.

Translating force/velocity-style minimization to constrained docking coordinates needs care; treating angle and distance variables as interchangeable Cartesian components is unjustified. FIRE remains a later candidate, not a method validated by this bootstrap.

## 5. Geometric preconditioning: hypothesis

With Cartesian coordinates `X = f(q)` and Jacobian `J`, the parameter gradient is `J^T g_X`. A matrix based on `J^T J` measures the Cartesian displacement induced by a parameter change. It is **not** an energy Hessian and does not encode the receptor's local potential curvature.

A diagonal torsion term may use the sum of squared distances of moving atoms from the torsion axis. A rigid rotation block resembles a geometric inertia matrix. This suggests scaling poorly matched coordinate directions, but several decisions remain:

- Translation is measured in length and rotation/torsion in radians. A raw `λI` regularizer across unscaled variables has no uniform physical interpretation; nondimensionalize or use a declared coordinate metric and scale-aware floor.
- Degenerate axes, tiny rotating subtrees, and redundant motion require regularization.
- Geometry changes along a trajectory; decide how often to update and include that cost.
- A diagonal approximation neglects coupling. More accurate blocks may cost more than they save.
- Applying a preconditioner to L-BFGS, CG, FIRE, or adaptive first-order methods requires an algorithm-specific definition, not an unexplained matrix multiplication.

Treat this as a later ablation after OPT-00/01. Generic molecular preconditioning results [R6](references.md#r6--molecular-preconditioning) do not establish docking-specific novelty or performance for this geometric metric.

## 6. Evaluation and selection

First compare fixed starting poses using final energy/gradient distributions, valid convergence rates, and evaluation counts. Then compare complete docking at equal GPU time and at matched pose-quality targets. Retain results for difficult/high-torsion ligands rather than reporting only an aggregate mean.

In basin-hopping-style search, partial minimization or early candidate pruning changes global search behavior. Diversity preservation helps but does not restore the original algorithm. Evaluate these as algorithm changes with multiple seeds and actual pose-quality metrics.

Promote an optimizer only when it improves the relevant workload's time/quality tradeoff without hiding failures. Maintain a baseline mode for regression and reproducibility. No optimizer is currently designated the production fast mode; the [FD-009 Blackwell comparison](#7-fd-009-live-blackwell-cuda-opt-00opt-03-findings) kept `OPT-00` as the baseline.

## 7. FD-009 live Blackwell CUDA OPT-00..OPT-03 findings

Date: 2026-12-02. Full methods, tables, limitations and raw data:
[fd009_optimizer_report.md](../benchmarks/fd009_optimizer_report.md) and
[fd009_manifest.json](../benchmarks/fd009_manifest.json), produced by
`crates/fd-cuda/examples/fd009_optimizer_bench.rs` on an NVIDIA RTX PRO 6000
Blackwell Max-Q (CC 12.0, driver 580.178.04), bundled PTX (NVRTC 12.8.93,
`compute_75` JIT-compiled by the driver, default math), release build. One GPU
and one session only.

All four variants run as CUDA kernels on the same fixed chart, objective and
budgets (`fd_cuda::CudaLocalOptimizerVariant`; OPT-02 keeps the Armijo fallback
described in section 3; OPT-03 returns its best valid state).

**Matched-start local optimization** (64 seeded starts per complex, same starts
for every optimizer, `max_evaluations = 128`, Vina on `3ptb`, `1stp`, `1hsg`,
`10gs` and Vinardo on `3ptb`, `10gs`):

- No solve reached the gradient tolerance within 128 evaluations. Terminations
  were `maximum-evaluations` or `line-search-failed`; no `numerical-failure`.
- OPT-01 and OPT-02 take 1.1-1.7x less kernel time per batch than OPT-00 in
  every case, using more of the evaluation budget (mean 108-128 vs 101-112
  evaluations). Median final energy is better or similar on `1hsg`/`10gs`,
  worse on `1stp`, similar on `3ptb`.
- OPT-03 is 4-7x faster per batch but spends the whole budget on every pose and
  its median final energy is positive (35-192) where the line-search methods
  reach about -7 to +5. At the default ADADELTA parameters it is not a
  competitive local minimizer.

**End-to-end `ferrumdock dock --backend cuda`** (4 complexes; exhaustiveness 8,
`local_evals` 128; seeds 42/43/44 averaged over complexes):

- Matched budget (`mc_steps 16`): OPT-01 matches OPT-00 on reported score
  (-6.99 vs -6.96 kcal/mol) with lower heavy-atom RMSD to the crystal pose
  (top-1 3.1 vs 4.4 A) and about 12% less GPU kernel time; OPT-02 (-6.46, 5.3 A)
  and OPT-03 (-5.68, 7.0 A) are worse.
- Calibrated equal GPU time (`mc_steps` scaled from OPT-00's kernel time; OPT-03
  receives 44-53 steps instead of 16): OPT-01 -7.00 / 3.0 A, OPT-02 -6.56 /
  5.2 A, OPT-03 -6.20 / 6.4 A. Extra cheap ADADELTA steps do not make up the
  quality gap.

**Promotion status: none promoted.** OPT-00 stays the default and the
regression baseline. OPT-01 is the only candidate that looks like a frontier
improvement, but the evidence is 3 seeds x 4 complexes x 8 chains at one
evaluation budget with RMSD that is not symmetry-corrected; it needs more
seeds and complexes, a `local_evals`/history sweep and matched-quality timing
before promotion. OPT-02 and OPT-03 are not promoted at their current settings;
re-tuning ADADELTA is a separate one-factor experiment. These are analytic
Vina/Vinardo-form scores, not upstream Vina/GNINA parity. No Nsight profile was
captured, so the cause of the per-batch speed differences is unmeasured.
