# Local optimization strategy

Status: experiment design with CPU references; no fast optimizer is selected. Updated 2026-12-02.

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
`minimize_lbfgs`, `minimize_cautious_lbfgs`, `minimize_adadelta`). Only BFGS has
been run on molecular objectives. None of this is a comparison between them.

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

Promote an optimizer only when it improves the relevant workload's time/quality tradeoff without hiding failures. Maintain a baseline mode for regression and reproducibility. No optimizer is currently designated the production fast mode.
