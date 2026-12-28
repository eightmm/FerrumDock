# Molecular poses and docking search specification

Status: **proposed implementation contract; not executable docking support**. Updated 2026-12-02. Parts of sections 2 and 3 now have a CPU implementation; see [implementation status](#32-cpu-implementation-status).

This document makes the remaining geometry, local optimization, global search,
and candidate-output work concrete. It describes a proposed FerrumDock baseline,
not a reproduction of every GNINA or Vina search decision. Any change to the
rules below must identify its algorithm/profile version and validation evidence.

The current `fd_core::Objective` and `fd_optim` BFGS operate on ordinary Euclidean
vectors. They do not transform molecules, project Cartesian gradients, maintain
a torsion tree, or implement the search described here. The numerical reference
is useful scaffolding; a molecular objective adapter and its tests are still
required. See [chemistry-and-scoring.md](chemistry-and-scoring.md) for preparation
and energy accounting, [optimizers.md](optimizers.md) for controlled alternatives,
and [implementation-plan.md](implementation-plan.md) for the canonical task graph.

## 1. Initial supported molecular problem

The first complete docking profile is one prepared, flexible ligand against
one rigid receptor in a supplied binding-site box. The ligand's **independent
torsion/rigid-fragment graph must be a rooted acyclic tree**. Rigid aromatic and
other rigid rings may be contained inside a fragment; the molecule itself does
not have to be acyclic. No active torsion may require a ring-closure constraint.

The prepared-input gate must establish:

- One connected ligand, stable atom IDs, explicit bonds, a validated root
  fragment, and exactly one owner fragment per atom.
- Directed rotatable bonds, parent/child fragment relationships, and a moving
  atom subtree for each torsion. A bond order or a geometric distance alone does
  not decide rotatability.
- A declared hydrogen policy and enough retained connectivity for typing. The
  geometry atom set and the scorer's heavy-atom subset are distinct views of
  the same identity-preserving molecule.
- Consistent reference coordinates and a nonzero axis for every active torsion.
- A named scorer, its valid atom types, interaction lists, parameter version,
  boundary policy, and units.

Macrocycle closure, covalent receptor attachment, flexible receptor residues,
disconnected ligand fragments, and simultaneous ligand docking remain outside
this first profile. They require explicit constraints and fixtures before being
enabled. Recognizing their file tokens does not establish search support.

## 2. Coordinate conventions to implement

The following choices are a **draft baseline**, to be fixed in FD-002 fixtures
before code or a CUDA layout relies on them.

| Quantity | Proposed contract |
| --- | --- |
| Receptor frame | Fixed Cartesian input frame, in angstroms |
| Position vectors | Active rotations of column vectors |
| Quaternion storage | Scalar first, `(w, x, y, z)`, Hamilton multiplication |
| Rigid orientation | Unit quaternion `Q`; three independent rotational degrees of freedom |
| Rotation update | Left multiplication: `Q_new = Exp(delta_omega) * Q`; `delta_omega` is a world-frame tangent rotation in radians |
| Root translation `t` | Position of the fixed root anchor in the receptor frame |
| Torsion `theta_j` | Right-handed angular offset from the prepared reference conformation, about the directed parent-to-child bond |
| Stored torsion interval | `[-pi, pi)` for serialization; local optimizer coordinates remain unwrapped |
| Pose dimension | `D = 3 + 3 + T`, where `T` is the independent active torsion count |

Four quaternion storage components are not four independent optimization
variables. Likewise, active torsions, input `TORSDOF`, and Vina effective
reporting torsions are separate quantities.

### 2.1 A fixed root anchor

Define the root anchor once as the **unweighted centroid of the prepared heavy
atoms in the root rigid fragment**:

`c0 = sum(i in root_heavy, x_i_reference) / N_root_heavy`.

This is a **root-heavy-atom centroid**, not a center of mass. Require at least
one such atom and finite coordinates. Store the selected root heavy-atom IDs
and this anchor convention in the prepared geometry profile. Isotope data
remains part of chemistry and symmetry identity; it does not weight the anchor.
No mass table or inferred mass is required. The current atom registry does not
yet provide this preparation step.

Subtract `c0` from reference ligand coordinates to obtain root-frame coordinates.
The reference pose uses `t = c0`, `Q = identity`, and all torsion offsets zero.
The anchor is not recomputed after a torsion changes, and no implicit recentering
occurs during optimization. Recomputing the whole-ligand centroid would change the
coordinate map and its derivatives. Retained or merged hydrogens do not change
the specified heavy-atom anchor rule.

Root selection is part of preparation provenance. Changing the root changes
the parameterization and potentially search behavior, even when the same
Cartesian conformations can be represented.

### 2.2 Torsion transformation order

Store a deterministic parent-before-child traversal of the fragment tree. Each
joint records parent endpoint `u_j`, child endpoint `v_j`, and the exact moving
subtree `S_j`. That subtree includes the child fragment and all descendants; it
excludes the parent fragment. The child endpoint may belong to the moving set
but remains on the rotation axis.

To evaluate coordinates from an absolute pose:

1. Start from the immutable reference coordinates in the root frame.
2. Visit joints in parent-before-child order. Read the **current** endpoint
   coordinates after ancestor rotations, form unit axis
   `a_j = (y_vj - y_uj) / norm(y_vj - y_uj)`, and rotate every `i in S_j` by
   `y_i <- y_uj + Rot(a_j, theta_j) * (y_i - y_uj)`.
3. Apply the global rigid transform once:
   `x_i = t + R(Q) * y_i(theta)`.

Repeated forward evaluations start from the reference, not from a previously
mutated Cartesian buffer. This avoids accumulated transformation drift and
double application of absolute torsions. An optimized incremental implementation
may cache transforms only after proving equivalence to this reference and
invalidating every descendant affected by a parent change.

Reject zero-length axes and invalid subtrees. Do not invent an axis or silently
skip a torsion. Tiny-axis thresholds must use a documented length scale and be
tested near the threshold.

### 2.3 Retraction and quaternion normalization

For tangent vector `omega`, the quaternion exponential is

`Exp(omega) = (cos(norm(omega)/2), sinc(norm(omega)/2) * omega/2)`.

Here `sinc(u) = sin(u)/u`, with limit one at zero. Use a stable small-angle
evaluation. Normalize a finite nonzero quaternion to
control roundoff; reject a nonfinite or effectively zero quaternion. The
normalization threshold and precision belong to the geometry profile. `Q` and
`-Q` represent the same orientation. Canonicalizing their sign for output is a
serialization rule, not a physical step or an optimizer-history displacement.

An MC rotational proposal uses the left update above. A local line-search path
must use its declared molecular coordinate map at every trial, rather than
adding to four quaternion components and renormalizing without its derivative.

## 3. Cartesian-to-parameter derivatives

Let `g_i = dE_search/dx_i` be a Cartesian energy gradient, not a force. All terms
in the objective, including internal interactions and box penalties, contribute
before projection. With `X = f(q)`, the parameter gradient is `J(q)^T * g_X`.

For the conventions above:

| Parameter | Derivative |
| --- | --- |
| Translation | `g_t = sum_i g_i` |
| Infinitesimal world-frame rigid rotation | `g_omega = sum_i (x_i - t) cross g_i` |
| Torsion `j` | `g_theta_j = sum(i in S_j) g_i dot [a_j_world cross (x_i - c_j_world)]` |

Here `c_j_world` is the current parent endpoint position, and `a_j_world` is the
directed axis after ancestor and global rotations. Both must come from the same
forward evaluation as the gradients. Parent joints affect descendant atoms;
the torsion sum cannot be restricted to only the immediate child fragment.

Translation derivatives have units kcal/(mol angstrom). Rotation and torsion
derivatives have units kcal/(mol radian). A shared scalar step size does not
make these units interchangeable. Any scaling/preconditioning matrix must be
explicit and must not be inserted under an unchanged baseline name.

### 3.1 Fixed local chart for the first molecular BFGS

Use a fixed local chart per minimization call as the initial implementable
proposal. Its base is the incoming pose `(t0, Q0, theta0)` and its Euclidean
variables are `z = (delta_t, phi, eta)`:

`t = t0 + delta_t`, `Q = Exp(phi) * Q0`, `theta = theta0 + eta`.

The chart starts at `z = 0`. Local torsion variables are not wrapped while the
optimizer forms differences. Limit the rotation chart to a declared radius
strictly below `pi`; line-search trials outside it must backtrack. A restart at
a new chart base is permitted only through an explicit restart policy, retains
the evaluation budget, and resets all curvature history.

At `phi = 0`, the rotational chart gradient is the world-frame expression in
the table. At nonzero `phi`, it requires the derivative of the exponential map:

`g_phi = J_left(phi)^T * g_omega`.

With `K = skew(phi)`, defined by `K*v = phi cross v`, and `r = norm(phi)`, use

`J_left(phi) = I + ((1-cos(r))/r^2) K + ((r-sin(r))/r^3) K^2`,

with stable series limits near zero. Its left/world convention means

`R(phi + epsilon*d) = Exp_SO3(epsilon * J_left(phi)*d) * R(phi) + O(epsilon^2)`.

This fixes the sign and side of the differential independently of the name
"left Jacobian." The simple torque expression by itself is
not the derivative with respect to a finite fixed-chart rotation vector. This
is a specific finite-difference gate for the adapter.

Within an unchanged chart, BFGS/L-BFGS pairs are `s = z_new - z_old` and
`y = grad_z_new - grad_z_old`. Never build them from quaternion components or
from a subtraction of independently wrapped angles. Start a new local search
after an MC mutation with fresh optimizer history. A future optimizer that
retracts into a new tangent frame after each iteration must define vector
transport and curvature updates; that is a separate implementation from this
fixed-chart baseline.

The generic `Objective` does not supply any of these calculations itself; an
adapter may expose this chart through that numerical interface only with
value/gradient consistency tests.

### 3.2 CPU implementation status

- `MolecularKinematics` with `c0` from `PreparedMolecule::to_kinematics` follows
  section 2.1: unweighted root heavy-atom centroid. Empty, duplicated or moving
  root atoms and a root without heavy atoms are errors. The selected root IDs
  are derived from `root_atom_indices`; they are not stored in a separate
  geometry profile.
- `fd_core::LocalChart` implements section 3.1 with `||phi|| < pi`;
  `left_jacobian_so3` and `left_jacobian_transpose_mul` use Taylor series below
  `1e-2` rad. `fd_scoring::FixedChartObjective` exposes it as an `Objective`.
  Out-of-chart points are `EvalError::OutOfDomain`.
- One chart is used per solve. The restart-at-a-new-base policy is not
  implemented.
- Differences from the table in section 2: `Pose::translation` is the offset
  `t - c0` (so the reference pose has zero translation, and the chart's
  `delta_t` is unaffected), and stored torsions are wrapped to `(-pi, pi]`
  rather than `[-pi, pi)`.
- Tests: Jacobian against the exponential map, chart finite differences on a
  synthetic geometry, and at `||phi|| = 0.7` rad on `mini_receptor` (direct and
  grid) and 3PTB (direct) in `crates/fd-cli/tests/fixed_chart.rs`.
- Section 4's local-result fields (feasibility and energy-only counts) and all
  of sections 6 onward remain unimplemented.

## 4. Local minimization contract

Local minimization consumes a valid prepared molecule, an initial pose, a fixed
objective descriptor, and an explicit budget. The first comparison baseline is
full BFGS with the declared bounded Armijo policy. Its molecular adapter,
workspace, and device execution are still planned. Alternative optimizer
experiments remain defined in [optimizers.md](optimizers.md).

The result must include the last accepted finite pose and objective/gradient,
joint and energy-only evaluation counts, accepted-update count, termination
reason, and whether output feasibility holds. A rejected trial must never
replace this checkpoint. Reusing workspace across poses must reset history,
evaluation state, and any scorer cache keyed by coordinates.

Proposed search policy for local outcomes:

| Local outcome | Global-search action |
| --- | --- |
| Declared gradient convergence | Eligible evaluated proposal |
| Local iteration/evaluation cap, with a finite accepted checkpoint | Eligible but marked truncated; never relabeled a minimum or convergence |
| Failed line search or numerical/geometry failure | Reject this proposal, preserve the chain state, and record the reason |
| Job deadline or cancellation during local work | Stop at a safe checkpoint; discard the incomplete proposal and return already retained candidates |
| Invalid static input or scorer/geometry contract | Stop the affected job with an input/contract error |

Truncated local minimization changes basin-hopping behavior. Keep its budget
identical in baseline comparisons and report its frequency. If repeated local
failures trigger a restart or terminate a chain, the threshold and action must
be named configuration values, not hidden heuristics.

Scorer evaluation must be deterministic for a fixed pose and profile within its
declared numerical execution environment. A joint energy/gradient call counts
once as a joint call. Line-search failures, rejected evaluated proposals, and
initial local optimization consume budgets.

## 5. Search box, validity, and penalties

Separate the initialization region, the search objective's boundary treatment,
and the final output-feasibility rule. A pose may have finite coordinates and a
finite soft-penalty objective while still being outside the output box.

The proposed first profile samples the root anchor inside the supplied box.
This does not guarantee that every ligand atom lies inside it. No automatic box
expansion occurs during a run. Reject an impossible/invalid box at preparation
or report initialization failure after a bounded number of attempts.

A concrete **draft soft-box policy** for the CPU experiment is:

`E_box = lambda_box * sum(i in scored_heavy_atoms) norm(x_i - clamp_box(x_i))^2`.

`lambda_box` must be finite, positive, specified in kcal/(mol angstrom^2), and
recorded in the manifest. The value is not chosen by this document. For grid
evaluation outside the box, evaluate at clamped coordinates and differentiate
that same clamped expression: the normal grid derivative is zero outside,
while tangential components remain. Add the consistent quadratic-penalty
derivative. Exact boundary faces need a declared one-sided convention. This
policy is a FerrumDock experiment, not an upstream-equivalent Vina penalty.

A hard-rejection boundary policy is a separately named alternative. Do not
silently mix it with the soft policy across CPU/GPU or search/refinement. Do not
return zero interaction energy for out-of-grid coordinates without a declared
penalty, since that changes the search landscape unintentionally.

The final feasibility rule requires every scored ligand heavy atom to be in the
box within a declared numerical tolerance and every molecular constraint to
hold. Report the largest boundary violation. An infeasible low-penalty search
state cannot become a successful output pose merely because its energy is low.

## 6. Independent-chain empirical search

The first global algorithm is a proposed independent-chain, local-minimization
MC heuristic. It uses a native empirical objective throughout. It makes no
equilibrium-sampling or detailed-balance claim: local minimization and candidate
selection change the effective proposal process.

### 6.1 State that must stay separate

| State | Meaning |
| --- | --- |
| Input reference pose | Immutable prepared conformation and atom mapping |
| Current chain pose | Last pose accepted by the MC acceptance rule |
| Trial pose | Mutation and local-optimization workspace; isolated from current state |
| Best search pose | Lowest objective among eligible fully evaluated proposals and initialization checkpoints; may differ from current pose |
| Feasible candidate archive | Bounded, diverse output candidates passing the feasibility gate |

Keeping only a current pose loses a good result after an uphill move. Keeping
only the best pose changes the MC chain into greedy descent. Neither should be
substituted for the other. A good but out-of-box search state does not replace
the feasible archive.

### 6.2 Initialization and mutation

Each chain gets an explicit initialization mode. The proposed random mode draws
root translation from the box, orientation from the uniform rotation measure,
and active torsion offsets from `[-pi, pi)`, followed by local minimization.
Uniform independent Euler angles are not a uniform orientation sampler. A
prepared-pose initialization mode must be named separately.

Initialization retries are bounded and counted. Failed initialization must not
produce an identity pose that is labeled a successful search. A job with no
valid initialized chains reports that fact.

For each MC proposal, select one move family using configured probabilities:

- Translation: draw a vector from a declared bounded distribution, such as a
  uniform ball with radius in angstroms, and add it to `t`.
- Rotation: draw an axis uniformly on the sphere and an angle from a declared
  symmetric bounded distribution, then left-multiply the quaternion.
- Torsion: choose one active joint uniformly and add a symmetric bounded angle.

Record every distribution, probability, and scale. If no active torsions exist,
remove the torsion family and renormalize the other probabilities explicitly.
Multi-joint mutation, adaptive amplitudes, annealing, and many shorter chains
are later algorithm variants, not silent tuning of the baseline.

### 6.3 Proposal transaction and acceptance

One complete iteration is:

1. Copy or logically checkpoint the current chain pose; generate its mutation
   in independent trial state.
2. Locally optimize the trial with the configured per-proposal budget and
   fresh optimizer history.
3. Apply the local-outcome policy. A failed proposal leaves current state and
   its objective/cache intact.
4. For an eligible finite proposal, compare its `E_search` to the current
   chain's value under **the same objective and penalty profile**.
5. Accept downhill/equal proposals. For an uphill difference `Delta_E > 0`,
   accept with probability `exp(-Delta_E / temperature_energy)`.
6. Update current state only on acceptance. Independently update best-search
   bookkeeping and offer an eligible, feasible trial to the candidate archive.

Here `Delta_E = E_trial - E_current`; equality means equality of the finite
computed objective values, not a configurable approximate-equality band.
Equal-energy proposals are accepted, including in zero-temperature mode. A
valid no-motion proposal is a counted self-loop; archive diversity filtering
still prevents duplicate output modes. This global acceptance rule does not
override the local optimizer's progress or failure checks. Failed local calls
cannot contribute an intermediate trial to current state, best-search state,
or the archive merely because that trial happened to have finite energy.

`temperature_energy` is a positive energy scale in the objective's units, not
an unspecified temperature in kelvin. A declared value of zero selects greedy
acceptance; negative or nonfinite values are invalid. Use an open-interval
uniform variate and a log-space comparison for uphill acceptance. Nonfinite
differences or scores must not be accepted through NaN comparison behavior.

The proposed archive observes eligible, feasible minimized proposals regardless
of whether they become the current MC state. This policy preserves potentially
useful diverse poses; it is part of the algorithm profile. Initialization
checkpoints are eligible too. Final direct scoring/refinement, if enabled, is
a separate stage and cannot retroactively alter a chain's acceptance energies.

## 7. Randomness and reproducibility

FD-007.01 must fix a generator algorithm/version and the exact conversion from
random bits to uniform values before comparison runs are recorded. The logical
random stream must be identified by stable values such as:

`(master_seed, ligand_identity, chain_id, phase, proposal_index, retry_index, draw_index)`.

`phase` separates initialization, move selection, move values, and acceptance.
Use a documented counter-based or equivalently partitioned stream scheme.
Ligand identity comes from the prepared-input identity/hash, not a batch slot
or filename basename alone. Kernel thread index, completion order, wall time,
and GPU assignment must not silently choose random sequences.

Record per-chain seeds/keys and deterministic merge ordering. Evaluation-limited
runs are replayable only when the allocation of evaluated logical work is also
fixed. For the first reference replay mode, allocate fixed per-chain evaluation
quotas before launch; any redistribution occurs at explicit epochs in stable
chain order. A dynamic race for a shared global cap can stop different chains
at different points even with identical random streams, and must not promise
the same poses under reordered scheduling. Record that allocation mode.

Replay claims additionally require the same binary, precision, and execution
layout. Deadline-limited runs may finish different numbers of iterations and
must disclose that limitation. Different CPU/GPU reduction orders, math flags,
compiler versions, and hardware may change acceptance or convergence near a
threshold. Fixed RNG streams do not imply bitwise-identical docking trajectories
across those environments.

## 8. Budgets, stopping, and unsuccessful jobs

Declare budgets at both local-call and job scope. Include maximum initialized
chains/retries, MC proposals per chain, local accepted updates, line-search
attempts, joint objective calls, energy-only calls, retained candidates, and an
optional wall-clock deadline. A count of pair interactions is a profiling
quantity, not a substitute for the number of complete objective evaluations.

Initialization, retries, proposals, rejected evaluated trials, and final
refinement must charge their assigned stage budgets. Record any reserved final
refinement budget explicitly; it must not appear as unreported extra work.
Grid/preparation time is reported separately and included in end-to-end timing.

The implementation must define reservation/checkpoint semantics so many active
GPU chains cannot silently overshoot a claimed strict global evaluation cap.
Never start an objective call without its budget reservation. A deadline is
checked at defined safe execution boundaries; a running kernel is not promised
to stop at the exact host deadline. Report the timing boundary and any overrun.
Cancellation is checked at safe checkpoints without partial candidate writes
or recycling device buffers before completion.

| Job result | Required behavior |
| --- | --- |
| Completed planned search with feasible candidates | Return candidates and consumed budgets; completion is not a pose-accuracy guarantee |
| Budget/deadline/cancellation with feasible candidates | Return explicitly partial results with the stopping reason |
| No feasible candidates | Return an explicit no-feasible-pose outcome and diagnostics, not an empty success or a fabricated pose |
| All chains failed initialization/local work | Report failure counts and reasons; retain no unvalidated outputs |
| Invalid input, stale device handle, inconsistent objective | Stop affected work with the specific error; do not silently switch scorer/backend |

A proposal cap, gradient tolerance, energy tolerance, line-search failure,
budget exhaustion, and cancellation are distinct facts. They should not all
collapse to a boolean success flag. This distinction must survive device result
buffers, host aggregation, CLI exit/output policy, and benchmark reports.

### Steric cooperative v1

The experimental policy `steric-cooperative-v1` uses the counted
`run_steric_cooperative` CPU controller or its shared resident CUDA
controller `run_steric_cooperative_resident`. For each block of four slots the
intermolecular repulsion multipliers are 1.0, 0.8, 0.6 and 0.4. The weighted
repulsion grid supplies a correction to the original Vina grid energy and
gradient. The box penalty and intramolecular terms retain their original
weights. A walk compares energies only at its own multiplier.

The controller reserves 15% of the evaluation cap, rounded down, for local
minimization of soft candidates at multiplier 1.0. Slots share the remaining
quota evenly with the first slots receiving the integer remainder. After
two thirds of each slot quota rounded down, the checkpoint can spend up to
half the reserve. Unused reserve remains available for terminal promotion.
Failed solves consume their actual evaluation counts.

Eligible hard candidates must pass heavy-atom box feasibility and the
retained-atom geometry check used by the molecular reference benchmark.
The latter checks finite coordinates and pose parameters, bond lengths,
nonbonded distances and the box with a 0.001 Å margin. The 16-member
hard bank uses a 2 Å receptor-frame heavy-atom cutoff. At the checkpoint,
initialized slots with remaining work restart from fresh samples in slots
0 and 4 and from bank donors in slots 8 and 12 (zero-based). Missing donors
trigger fresh restarts. The twelve soft slots continue. Hard candidates
remain eligible for final clustering independently of bank replacement.
The output uses the original hard objective. No replica swap or equilibrium
interpretation applies. [CLI and accounting](cli-and-artifacts.md#experimental-cpu-and-cuda-cooperative-docking)

On CUDA, one device retains all 16 walkers and processes intervals of
at most 64 proposals per slot. The host reads compact local solve
records at interval boundaries. It performs the same queue and bank
decisions as the reference. Hard promotions use independent GPU solves
in ordered batches of up to 16, reserving each lane's full local limit
or the unreserved remainder. Returned credit becomes available at the
next batch. The host sends the suffix quotas and changed hard walkers
back at the checkpoint. Soft walkers keep their random streams and poses.
FP32 grid evaluation and distinct random streams can change individual
decisions. Compare budget and admission invariants across backends.

For offline analysis of losses during final selection, the private
diagnostic `--audit-steric-hard-poses` requires `--audit-steric-lineage`.
It adds a tab-separated `FD_STERIC_HARD_POSE` prefix and one JSON record
per eligible hard candidate on stderr. Version 1 records the seed, ligand
identity hash, candidate ID, ordered heavy-atom serials and corresponding
FP64 coordinates in the receptor frame (Å). This includes candidates
excluded during final clustering. Each coordinate row immediately follows
its lineage row. Version 1 requires a direct 2 Å clustering cutoff with
no energy window. Soft proposals are outside this trace.
The lineage switch alone keeps coordinates private.

Treat stderr with this diagnostic as structure data. Use one successful
command per trace, pair each row with its lineage by seed, ligand identity
hash and candidate ID, and check the count against `hard_archive_entries`.
An interrupted trace can be incomplete. Evaluate reference distances
offline after the run. The search and selection never use the distance
to the crystal pose.

For a fixed-cap CPU comparison, pass
`--arms factorial_h0,factorial_h1,factorial_s0,factorial_s1,steric-cooperative-v1`
to the `search_policy_bench` example. The four T08 controls keep their
existing schedules. A cooperative comparison requires S1 as its paired
control. Both start from the same poses and use the same evaluation cap.
S1 spends its promotion reserve at the end. Cooperative v1 can spend
up to half at the checkpoint, leaving the balance for terminal promotion.
The comparison measures this reallocation and its effect on subsequent
search. Actual call counts can differ.
`benchmarks/search_policy_comparison.py` checks the counts before the
checkpoint, the promotion reserve and the hard archive size. The promotion
timer covers each contiguous block separately, so the second exploration
epoch counts toward search time. The cooperative arm also pays for its
lineage observer. Interpret timings with that overhead in mind.

### Cooperative CSA crossover (CPU research, 2026-12-28)

`search_policy_bench --arms factorial_s1,steric-cooperative-v1,coop_re8,coop_csa_re8`
changes only the two fresh starts of the fixed RE/8 checkpoint. Freeze the two
lowest-energy geometry-qualified hard bank members after promotion. Slot 0
uses the first rigid frame with the second torsion vector; slot 4 takes the
reciprocal child. The shared CSA operator transfers no energy. Missing parents,
rigid ligands and identical torsion vectors preserve the original fresh starts.
Slots 8 and 12 still receive unchanged bank donors. Hard local optimization,
geometry checks and suffix quota charging are the same as for fresh starts.
`crossover_attempted`, `crossover_installed` and `crossover_evaluations` are
subsets of fresh-slot work, **not** extra calls or replica cross-evaluations.
This is one checkpoint, not repeated CSA generations or cutoff annealing.
No production preset, CUDA crossover or screening integration is implied.

Two CPU pilot runs (10gs, 1xjd, 1tlp, 1hsg; seeds 42–44; cap 32768, local
128) agreed on all non-timing run fields. Of 24 children, 16 were installed;
2,213 child evaluations were included in 393,216 total per arm. Common Top-1
and Top-9 were both 4/12 for both RE/8 arms. This is a replay and accounting
check, not a quality or throughput win.

### Fragment, restart and epoch controls (CPU research, 2026-12-28)

Append `,coop_fragment_re8,coop_restart_re8` to the four-arm list above.
Each variation requires the whole-vector `coop_csa_re8` control.

- `coop_fragment_re8` swaps a joint and **all** its descendant torsions,
  retaining the rigid frame and all other angles. Minimize `abs(n - 2*size)`
  over proper subtrees, breaking ties by prepared joint index. Decode the
  16-hex-digit mask with bit zero for joint zero. A zero/one-torsion ligand
  or identical selected angles keeps fresh draws. Reject an unavailable
  strict fragment tree or mismatched width before search. No new RNG calls.
- `coop_restart_re8` keeps the whole-vector operator but preserves checkpoint
  recipients with fewer than four consecutive proposals without an accepted
  best improvement. Accepted exchanges reset progress. Skips cost no calls;
  unused quota stays with the same slot for suffix MC. This is different from
  `coop_stalled_re8`, which gates exchange, not checkpoint restarts.
- Run hard-only MC separately with `--arms mc,mc_multi_epoch_e3_csa,mc_multi_epoch_e4_csa,mc_multi_epoch_e4_anneal`.
  The E4 comparator uses a fixed 2 Å bank. The annealed treatment selects from
  3, 2.5 and 2 Å banks at successive checkpoints. Each bank sees every prior
  eligible candidate until retired, so early wide-cutoff rejections can still
  enter later banks. Only the last crossed boundary fires per batch. These
  are bank restarts, **not** repeated steric exchanges or CSA crossover.

`python3 -B benchmarks/empirical_scoring/cooperative_panel.py SHARDS FIXTURES NEW.csv`
checks each dev `<id>.jsonl` via `search_policy_comparison.py` and verifies
six input hashes per target. Seeds 42–46, 82 targets, cap 32768, 16 starts,
local 128, no repeats. Report common retained-graph RMSD ≤2 Å, not PB2;
`joint1` uses only the harness geometry checks. Paired 95% intervals resample
whole targets 10,000 times (seed 20261226); no adjustment for multiple arms.
Search milliseconds under concurrent CPU load do not measure isolated speed.
Use `--split held_out` for the 39 remaining Panel v2 targets. To isolate
local depth, use the same E4 executable and `--arms mc,mc_multi_epoch_e4_csa`
with `--local-evals 64` or `192` instead of `128`, keeping the total cap.
Pass `--depth 64|192 --baseline128 EPOCH_ROOT` to the panel audit. Each root
must contain an identical `binary.sha256` (digest only) of `EPOCH_ROOT/bench`.
Check `differing_effort_pairs`; matching the cap is not matching actual calls.
The harness ties the local iteration ceiling to the local evaluation limit.

### Proposal and island experiments (2026-12-28)

Two separate CPU FP64 Vina `search_policy_bench` panels use the same 16
starts, OPT00, 32768 cap, local 128, seeds 42–46 and common retained-graph
RMSD as above. Run one `<id>.jsonl` per target, then `cooperative_panel.py`.
Keep `--split dev` and `--split held_out` separate. These are ablations,
not CLI docking presets. Do not pool the two panels: eligible archives differ.

```
--arms mc,mc_lever,mc_parent_pair,mc_stale_depth,mc_rigid_first
--arms factorial_s1,island_continue,island_donate,island_stalled,island_novel,island_early,island_early_novel
```

* CH11 `mc_lever`: scale each torsion step by `1/clamp(r,1,4)`, with `r`
  the RMS perpendicular distance (Å) to its axis among moving heavy atoms
  in the prepared reference geometry. Zero moving heavy atoms keep scale 1.
* CH12 `mc_parent_pair`: after the usual torsion draw, independently perturb
  its immediate enclosing joint if present. Only this proposal's RNG is used.
  A missing strict fragment tree fails admission. No bond graph changes.
* CH17 `mc_stale_depth`: after four consecutive attempts without improving
  a chain's best accepted objective, cap every other local solve at half the
  configured evaluations (round up). Initialization stays full; unused budget
  stays with the chain. This tests progress, not gradient convergence.
* CH18 `mc_rigid_first`: sample only translation and orientation until the
  first third of each chain quota is spent, including initialization. Local
  solves remain fully flexible. This is not a rigid ligand approximation.
* CH14–16: four hard and twelve softened walkers, no replica exchange. All
  soft candidates require hard promotion. At the checkpoint, continue all
  walkers, donate the two best hard bank poses to slots 8 and 12, or restrict
  these donations to recipients stalled for four attempts. Preserve donor
  ranks on skips; no fresh fallback or extra local solve. Without early
  promotion there is no soft-to-hard donation at this checkpoint.
* CH19–20: `island_novel` selects slot 12's donor by greatest receptor-frame
  RMSD to the best within the four lowest-energy hard bank members. Ties
  retain energy order. `island_early` allows v1's checkpoint promotion from
  the same 15% reserve, without fresh starts. `island_early_novel` combines
  the two. `island_second_rank` is one-based, zero for no second installation.
  This is one migration boundary, not repeated population evolution.

For CH13 `conformer_axes.py LOCAL NEW.csv` audits historical Q33 `pilot1`
plus `rest1`. First rerun `conf33.py coverage` on a separate copy and compare
coverage CSVs bytewise. The axis audit checks the pinned inputs, mapped AD
atom types, attached retained H counts, heavy bond records and rotatable
edges, not formal charge equality (the panel has sparse metadata), chiral
identity or the torsion zero point. Do not copy angle arrays between files.
The pooled GPU results are descriptive and are not new CPU proposal arms.

### Cooperative replica exchange (CPU research only)

`search_policy_bench` accepts `--arms factorial_s1,steric-cooperative-v1,coop_re8,coop_re16,coop_re32`.
Both no-exchange controls are required. There is no `dock` preset or CUDA
implementation of the RE arms. On each of four ladders, attempt exchanges
every N local MC sweeps in each phase. Alternate edges (0,1)+(2,3) and
(1,2); reset the sweep count but not edge parity at the restart checkpoint.
Skip uninitialized slots and slots with fewer than two evaluations left in
that phase. An interval longer than a phase can give zero exchanges.

At common positive temperature T use the existing replica log acceptance
`min(0, (Ei(x) + Ej(y) - Ei(y) - Ej(x)) / T)` with fresh destination
energies. Charge each started cross evaluation to the destination slot,
including invalid outcomes. A denial or cancellation cannot partially swap a
pair. Swap only poses, installing the corresponding new energies; quotas and
proposal indices stay with their slots. Cross evaluations alone never emit
candidates. A hard-slot local solve or explicit hard promotion is still
required. This is a basin-hopping heuristic, not equilibrium sampling.

The dedicated `SCREEx01` RNG domain uses ladder, round and edge. RE arms
record interval, attempts, accepts, invalid destinations and actual cross
calls under `factorial_bank`. Their timers omit v1 lineage tracking. The
comparison script validates these receipts and uses v1 as the paired
reference. The common retained-graph metric and limited geometry checks
are **not** PoseBusters validity or a timed end-to-end `dock` comparison.

#### Single-parameter RE comparisons

The following research arms each change **one** setting from `coop_re8`.
Include `factorial_s1,steric-cooperative-v1,coop_re8` as matched controls.
All four slots of a ladder use the same temperature energy for MC acceptance
and exchange. The temperature is in the search objective's energy units, not
Kelvin. The first slot, promotions and output always use λ = 1.

| Arm | Interval | λ ladder | Temperature energy |
| --- | ---: | --- | ---: |
| `coop_re8` | 8 | 1 / .8 / .6 / .4 | 1.2 |
| `coop_re2` | 2 | 1 / .8 / .6 / .4 | 1.2 |
| `coop_re4` | 4 | 1 / .8 / .6 / .4 | 1.2 |
| `coop_re8_weak` | 8 | 1 / .9 / .8 / .7 | 1.2 |
| `coop_re8_strong` | 8 | 1 / .7 / .4 / .2 | 1.2 |
| `coop_re8_nonlinear` | 8 | 1 / .9 / .65 / .3 | 1.2 |
| `coop_re8_cold` | 8 | 1 / .8 / .6 / .4 | .6 |
| `coop_re8_hot` | 8 | 1 / .8 / .6 / .4 | 2.4 |

The benchmark records `lambdas` and `temperature_energy` in each exchange
receipt. `benchmarks/search_policy_comparison.py` validates them against the
arm, requires them on all RE rows of a sweep and pairs each new arm with
fixed RE/8. Historical interval-only receipts remain readable outside sweeps.
A change in acceptance rate alone is not evidence of better docking.

#### Stagnation-gated RE/8

Add `coop_stalled_re8` alongside `factorial_s1,steric-cooperative-v1,coop_re8`
for a one-variable comparison against fixed RE/8. Keep the exchange schedule,
edge parity, RNG domain, energy functions, hard bank and promotion quota.
At each otherwise eligible edge, skip both cross calls unless the harder
(higher λ) slot has gone at least four attempted proposals without beating its
best accepted search objective by more than 1e-6. Count rejected and failed
proposals as no progress; do not reset on an accepted uphill step. Reset the
best and age to the current slot state at each phase start and to the two
new destination states after an accepted exchange. A skipped edge does not
consume objective evaluations or change round parity. It leaves quota for
normal moves. `factorial_bank.progress_skips` counts only those skips, not
budget or initialization exclusions. The rule never consults reference RMSD.

## 9. Candidate diversity and final pose output

### 9.1 RMSD in the fixed receptor frame

Cluster ligand **heavy-atom coordinates in the receptor frame** using stable
atom mapping. Do not Kabsch-align each ligand to another ligand before computing
pose RMSD: that would erase the binding location and orientation the docking
task is meant to compare. Any external receptor alignment for a benchmark is
a separate preprocessing operation with its own recorded transform.

For one prepared ligand graph `G`, a symmetry-aware metric may be defined as

`RMSD(A,B) = min(pi in Aut(G)) sqrt(sum_i norm(x_i_A - x_pi(i)_B)^2 / N_heavy)`.

Allowed mappings must preserve the chosen chemical graph, elements/isotopes,
formal-charge/aromaticity/stereochemistry constraints, and relevant typing.
Do not swap atoms merely because their elements match. Precompute permitted
automorphisms or an equivalent validated matching representation from the
prepared graph. If enumeration is capped, report that the metric is approximate
and identify the fallback; do not label it exact symmetry-aware RMSD.

Identity-mapped RMSD is a useful first reference mode and should have a separate
metric name. It is not interchangeable with a symmetry-corrected benchmark.

### 9.2 Bounded archive and stable selection

Each candidate records a stable candidate ID, chain/proposal origin, pose
parameters, atom mapping, feasibility, search objective/components, optimizer
termination, and accumulated work. Candidates with nonfinite fields are
rejected before sorting or clustering.

The proposed bounded archive policy merges a new eligible candidate with its
existing contents, sorts deterministically, and greedily retains diverse
representatives up to `archive_capacity`. Retain the lowest search objective
first, then admit a candidate only if its distance from every retained pose is
at least `archive_rmsd_threshold`. If an energy window is configured, apply it
relative to the best energy under this same scoring stage. Record capacity,
threshold, metric, and window; early archive pruning is an algorithmic choice.

For equal finite energies, use a stable tie-break tuple such as
`(chain_id, proposal_index, candidate_id)`. Do not use a fuzzy/nontransitive
comparison as a sorting relation. Define signed-zero normalization and preserve
the actual full-precision value in numerical records. CPU/GPU near-ties remain
subject to the documented numerical tolerances.

Merge chain archives in a deterministic order on the host or device. A global
archive recomputes diversity across chains; concatenating each chain's top K
does not establish global pose diversity.

### 9.3 Final refinement, ranking, and writing

If final direct refinement differs from grid search, run it on the declared
candidate set and charge its own budget. Reevaluate every surviving candidate
under the same final scoring/reporting profile, recheck feasibility, then sort
and cluster again because refinement can merge previously distinct poses.

Select at most the requested number of modes; do not duplicate poses to fill
the count. A run with fewer unique feasible modes reports the actual count.
Preserve named search and final scores separately, including the reporting
correction and reference-state rules in
[chemistry-and-scoring.md](chemistry-and-scoring.md). An energy window from one
score definition cannot be applied to another without being specified again.

Output coordinates must use the original atom identity mapping. Hydrogens,
bond orders, and preparation/export metadata follow the declared writer policy;
the writer must not infer missing chemistry from the final coordinates. A
candidate's lower empirical energy is not proof of a lower RMSD or a better
experimental binding mode.

## 10. Implementation increments and evidence

These are detailed gates for the existing task IDs, not a competing roadmap.
No row below is complete merely because this specification exists.

| Canonical subtask | Deliverable and minimum evidence |
| --- | --- |
| FD-002.01 | Define receptor/root frames, reference atom maps, root-heavy-atom centroid convention and selected atom IDs; reproduce reference coordinates at the identity pose |
| FD-002.02 | Implement scalar-first quaternion retraction and ordered torsion transforms; validate rigid distances, only-subtree motion, nested joints, `Q/-Q`, and near-zero rotations |
| FD-002.03 | Implement parameter gradients and fixed-chart/history policy; finite-difference translation, finite chart rotation, and each torsion, including an angular-wrap/restart case |
| FD-002.04 | Assemble small rigid, one-torsion, nested-torsion, and rigid-ring fixtures; reject malformed/closure-constrained trees and zero axes |
| FD-006.01 | Connect the validated molecular chart/objective to a CPU local baseline; record objective/gradient consistency and distinct terminations |
| FD-006.02 | Implement per-pose device workspace/history ownership without cross-pose state leakage; measure state cost and occupancy |
| FD-006.03 | Enforce descent/curvature safeguards, proposal caps, evaluation reservations and cancellation checkpoints; preserve accepted state on failed trials |
| FD-006.04 | Compare CPU/device local results, failures and evaluation accounting from matched molecular starting poses under declared tolerances |
| FD-007.01 | Pin RNG scheme and logical stream identity; replay under reordered scheduling within the supported execution contract |
| FD-007.02 | Implement bounded initialization and three explicit mutation families; preserve rigid geometry and use the correct orientation sampler |
| FD-007.03 | Implement transactional mutation/local/acceptance with separate current/best states; verify uphill/downhill/zero-temperature cases and rejection rollback |
| FD-007.04 | Implement bounded archives, receptor-frame atom-mapped/symmetry metrics, deterministic merge and post-refinement clustering; test displaced/rotated poses remain distinct |
| FD-007.05 | Implement job budgets, partial-result/no-pose outcomes and cancellation; account for every evaluated proposal and initialization/final-stage work |

Useful acceptance fixtures expose actual scientific risks: a terminal rotation
must not move its parent fragment; a parent rotation must move all descendants;
a ligand translated across the receptor must not acquire near-zero RMSD through
alignment; and an uphill accepted move must not erase the best retained pose.
Numerical tolerances must be tied to objective/geometry precision, not selected
after looking at which implementation passes.

Use the fixed-time and matched-quality protocol in [benchmarks.md](benchmarks.md)
before claiming speed or search improvements. Keep optimizer replacements,
mutation changes, pruning, precision changes, and kernel/layout acceleration
separate in experiments. AI scoring is not needed for any task in this document.
