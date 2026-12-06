# Replica-exchange basin hopping: focused post-pilot research decision

Status: **proposed design and gated experiment plan, not implemented or measured**.
2026-12-06. Extends the completed CPU search pilot and the existing FD-007/009,
WS04/WS12 search/optimizer work; not a new independent runtime or a change to
the default search. The earlier [focused experiment plan](focused-search-optimizer-experiments.md)
deferred replicas during its first wave; this is a bounded *post-pilot* follow-up.
Read [AGENTS.md](../AGENTS.md) and check current ancestry before implementation.
At review, open PR [#89](https://github.com/eightmm/FerrumDock/pull/89)
addresses CSA/LGA guard denial and failed-batch work accounting. Do not fork
that fix or merge/rebase another contributor's branch. Coordinate against
the landed accounting contract before implementing.

## 1. Decision: one controller, two hypotheses, no optimizer zoo

Keep the existing independent MC, LGA and CSA implementations unchanged as
controls. Nominate **replica-exchange basin hopping (RE-BH)** and its
steric-softened Hamiltonian variant (H-BH) as the only new first-line search
family. Share the existing mutation, pose chart, counted local optimization
and final ranking. Temperature-only exchange is the cheap first increment;
Hamiltonian exchange is the higher-upside docking-specific hypothesis, not a
guaranteed winner. Neither is a production default.

| Mechanism | Disposition | Falsifiable reason |
| --- | --- | --- |
| Independent MC | Required control / fallback | Low communication; likely competitive on easy targets and at high screening concurrency |
| LGA | Required strongest current Top-1 competitor | Actual CPU pilot supports retaining it; no claim of general superiority |
| CSA | Required diversity competitor | Different basin retention mechanism and favorable Top-9/1HSG behavior |
| Temperature exchange | Implement/evaluate first | Same objective; full state swap needs no extra scoring |
| Steric Hamiltonian exchange | Second increment, independent hypothesis | Reduces intermolecular clash barriers, potentially important in flexible ligands/apo pockets |
| Archive-guided restart | One conditional add-on | Only if persistent stagnation remains; test against identical random restarts |
| Evolutionary crossover | One conditional later add-on | Only if independent LGA advantage persists and a bounded recombination ablation beats the selected replica controller |
| Full MCTS/graph, population annealing, DE, PSO, extra optimizers | Defer | Distinct policies may have merit but duplicate exploration or impose extra synchronization; no present evidence to justify their cost |

Do not build an adaptive policy zoo, per-ligand controller learned on these
four fixtures, or full MC+LGA+CSA+MCTS hybrid. Do not mix local solver, grid,
scoring model or kernel mapping changes into the first experiment.

### Current evidence, not transferred performance

[CPU search pilot](../benchmarks/search_policy_cpu_report.md) (2026-12-03):
432 completed rows on four redocking fixtures, three seeds, same ordered 16
raw starts, CPU FP64 Vina-form grid, opt00 BFGS+Armijo, local cap 128.
LGA used local-search rate 1.0, unlike its normal 0.25 library default.
Independent target count = four, not 432.

| Cap | MC Top-1 / Top-9 | LGA Top-1 / Top-9 | CSA Top-1 / Top-9 |
| --- | --- | --- | --- |
| 8192 joint evals | 3/12 / 3/12 | 7/12 / 7/12 | 4/12 / 5/12 |
| 32768 joint evals | 6/12 / 7/12 | 8/12 / 8/12 | 6/12 / 8/12 |

At 32768 evaluations, mean search+selection time is 885 / 1049 / 859 ms
and mean Top-1 RMSD is 4.090 / 3.032 / 2.949 A for MC/LGA/CSA. LGA also
leads Top-1 under both CPU time allowances; CSA and LGA tie Top-9 at 2 s.
1HSG and 10GS have different policy rankings, so torsion count alone is not
a justified dispatch rule. This is a CPU pilot, not resident-GPU evidence.
The pilot observer retained eligible local outcomes independently of native
policy acceptance. Reuse its separation of search state and output retention.

Prior art: [Wales & Doye, basin hopping (1997)](https://doi.org/10.1021/jp970984n),
[Hukushima & Nemoto, exchange MC (1996)](https://doi.org/10.1143/jpsj.65.1604),
[soft-core ligand docking H-REMD (2014)](https://doi.org/10.1021/ci500296f),
[EDock (2020)](https://doi.org/10.1186/s13321-020-00440-9),
and [Liang & Wong, evolutionary MC (2000)](https://www2.stat.duke.edu/~scs/Courses/Stat376/Papers/LiangWong.2000.pdf).
EDock combines pocket prediction, templates and REMC; its performance
does not isolate exchange. H-REMD is explicit-solvent MD, not empirical
docking. EMC includes mutation, crossover and exchange, so adding them
is not itself a novelty claim. [LigDockCSA](https://pubmed.ncbi.nlm.nih.gov/21837636/)
illustrates that better objective values can produce worse native-pose
recovery. No literature performance numbers are assumed transferable.

## 2. Common replica controller

Search state is a valid typed pose x = (t, R, torsions) in the existing
SE(3) x torus representation. Slot i has immutable condition (T_i, lambda_i),
logical RNG stream and work quota. Walker state has current pose, cached
search objective at that slot's exact context, and optional walker ID for
diagnostics. Slot RNG/quota/temperature do not travel with a swapped walker.
Do not swap optimizer history, device buffers, ligand, receptor, chemistry,
box, task identity, or coordinates between different objective instances.
An ensemble receptor axis is out of this scope.

Use the current MC proposal distributions and counted local solver:

    y = minimize(E_i, mutate(x_i, slot_rng), reserved_local_budget)
    if eligible(y) and log(u) < min(0, -(E_i(y)-E_i(x_i))/T_i):
        x_i = y
    observe eligible reference outcomes independently of acceptance

T is an energy-scale in kcal/mol, not Kelvin; positive finite T for exchange.
Keep existing zero-T greedy semantics for the unchanged MC baseline only.
Use log-domain acceptance with open-interval uniform variates and finite
checked arithmetic; no exponent overflow. Local eligibility, box feasibility,
gradient/line-search termination and work receipts follow existing contracts.
Bounded BFGS can stop short of convergence; do not call every state a strict
local minimum. This is a stochastic optimization heuristic: local minimization,
output retention, and any restarts invalidate a claim of exact canonical
sampling or free-energy estimation.

### R1: temperature-only exchange

One ladder starts with four slots at energy temperatures [0.6, 1.2, 2.4, 4.8]
kcal/mol; all have identical reference objective. Use four independent ladders
(16 total starts) in the initial comparison; keep same slot allocation in the
no-swap control. These are frozen exploratory values, not optimized defaults.
First run the existing 1.2 single-temperature control. After every eight
logical proposal rounds, exchange nonoverlapping adjacent pairs with alternating
even/odd phase, within each same-task ladder only. Both states must be
initialized, finite and eligible; skip an exhausted/failed/cancelled slot,
record reason, never spend unreserved work. Do not run exchange on a partial
final round. Synchronous logical epochs, regardless of physical batch splitting.

    log_alpha = min(0, (1/T_i - 1/T_j)*(E_i(x_i)-E_j(x_j)))
    if log(u_exchange) < log_alpha:
        atomically swap walker poses and cached scalar energies

Here E_i=E_j so cross energies are exactly the already cached energies.
Use the same scored objective and cache context as local acceptance; do not use
reported Vina affinity or different final-refinement objective. Example:
T_i=0.6, T_j=2.4, E_i=-10, E_j=-6 gives log_alpha=-5
(acceptance about 0.00674); reversing energy ordering gives acceptance 1.
Equal temperatures always accept finite valid same-Hamiltonian exchanges.

A high exchange rate alone is not evidence of improved search. Report edge
attempts/accepts, walker round trips, unique reference basins, time to first
new best, stagnation and actual cost. No-swap control uses identical starts,
temperature assignments, proposals and accounting policy; keep exchange RNG
separate so enabling exchange does not shift slot mutation RNG draws.

### R2: Hamiltonian exchange (steric-only)

Use a common T=1.2 and four conditions lambda=[1.0,0.8,0.6,0.4] in each
ladder, not a temperature x Hamiltonian grid. Start with a supported Vina-form
scoring path; FerrumScore docking remains gated by its own implementation.
Do not claim experimental FerrumScore S0/S1 already support this path.

    E_lambda(x) = E_ref(x) + (lambda - 1)*E_inter_rep(x)
    grad(E_lambda) = grad(E_ref) + (lambda - 1)*grad(E_inter_rep)

Scale the existing nonnegative *intermolecular* repulsive contribution only.
Do not scale intraligand interactions, covalent/constraint/box penalties,
hydrogen-bond or attractive terms. Preserve topology, stereo, bounds and
reference output score. Reject non-finite/out-of-domain outcomes; soft steric
poses can have protein overlap and may not enter the final archive without
reference qualification. Lambda=1 must use exact baseline semantics and
preserve score/gradient agreement. No new docking scoring model is introduced.

For fixed x_i,x_j, evaluate cross scores at the exact same poses under
their destination Hamiltonians, before acceptance, without minimization:

    d = (E_i(x_j)-E_i(x_i))/T_i + (E_j(x_i)-E_j(x_j))/T_j
    log_alpha = min(0, -d)

Only commit both walkers atomically with correct destination energy caches.
A soft-minimized walker is not necessarily a minimum of the hard landscape;
it may become the hard slot's *scored* state, but it does not qualify as a
hard locally relaxed output solely because it swapped. Subsequent mutation
and local minimization uses the destination objective. Do not silently relax
before the exchange test or reuse stale source energy. If a separate
post-exchange hard-relax step is introduced, count it explicitly and treat
it as a separately versioned heuristic, not as the same swap formula.
No-swap H control uses exactly the same lambda allocation and promotion rule.
If cross-evaluation cannot be completed within the reserved work, skip
exchange, keep both original states and report any already consumed work.

Current PoseEnergy exposes intermolecular/intramolecular/penalty totals,
not an isolated repulsion cache. First implement a checked repulsion component
at the existing fd-scoring boundary, with direct FP64 reference, exact profile
identity, and a gradient consistent with the evaluated search objective. For
grid path use a validated additive repulsion grid plus reference grid or
separately built condition grids. Do not infer linearity across clipping,
nonlinear caps, interpolation or penalty stages; prove equivalence at lambda=1
and validate interpolated soft objective/gradient. Until then use explicit
counted cross-evaluations, not speculative component recombination.
Add a component cache optimization only after parity; cache keys include
grid fingerprint, profile, precision, lambda and objective semantics.
Cross-energy evaluations count as joint calls in the initial CPU comparison
(use existing guarded evaluator) even if only value is needed. A later
energy-only path records that work separately; don't equate its cost to a
joint gradient call without calibration. Track grid builds/memory/transfer.
A same-lambda unit test must recover the temperature exchange equation.

## 3. Reference output and optional diversity

Always compare and rank by one reference objective. For R1 and hard R2
local outcomes, feed the existing eligible output collector. Soft scores
are never comparable to hard scores; do not rank them globally or insert
them in a reference archive. For R2 retain a bounded queue (up to 2 per slot
per exchange epoch, ranked within that slot and deduplicated by pose
distance) of eligible soft local outcomes. In a separate common-budget
reference promotion stage use deterministic round-robin per slot, with
within-slot energy and stable candidate ID tie-break, reference score and
bounded reference local solve. Hard swapped states need the same qualification.
Only finite, reference-eligible, geometry-checked results enter reference
collector; retain the top-K using existing receptor-frame retained-graph
symmetry RMSD, no ligand alignment. Respect native geometry validation;
report its stereo/graph limitations, not full PoseBusters equivalence.
Soft-invalid candidates are reported, not silently counted as successful.

First reproduce the earlier no-refinement pilot for MC/LGA/CSA. In the new
matched all-arm protocol reserve 15% of each total budget up front for the
common final reference refinement/promotion stage; initial test setting,
not a production option. Allocate the same cap and local solver to every arm,
including no-swap controls; candidate selection uses deterministic per-slot
or native generation cohorts without access to crystal poses. Report actual
unused quota and search-only as well as end-to-end results. Do not claim equal
achieved effort merely from equal caps. Explicit common output-only observer
does not feed back into search for the first stage. R2's promotion rule is
identical for exchange/no-swap; record source slot/condition and promotion
cost so an advantage cannot be attributed silently to extra refinement.
Do not compare a soft-only native objective as a reference energy.

If the best replica controller stagnates, add **one** conditional restart
ablation. Reuse bounded existing RMSD-diverse archive (e.g. max 16, fixed
2 A cutoff); no changing Dcut or graph. Start with no new distinct eligible
basin or reference objective improvement for 4 epochs as a provisional
trigger. Restart only at an epoch boundary under remaining quota, replace
a single stagnant slot with a seeded reference-qualified archive pose plus
existing perturbation. Use destination scoring before assigning current
energy. Keep a random-restart matched trigger control and unchanged slot RNG
identity. Never restart from unqualified soft candidates. If no incremental
quality/time gain, remove the restart mechanism; output diversity alone
remains standard.

Only if LGA retains advantage on the larger development set, test one
crossover operator on the selected replica controller: copy a valid torsion
subtree from a distinct same-task donor while preserving recipient SE(3)
anchor, normalize/wrap angles, use existing topology and local solver, then
the ordinary recipient heuristic acceptance. Fixed 10% proposal probability
for the initial ablation, subtract from mutation rather than add extra
proposals. No new population, tournaments, graph or multi-parent policy.
Compare equal mutation/restart budget; if no gain, drop crossover.
No claim of exact EMC sampling or detailed balance with minimization.

## 4. Implementation sequence and boundaries

* R0: finish/reconcile the counted-work guard/failure fixes including #89;
  rerun the existing frozen benchmark smoke and byte-identical fixed-work
  MC regressions. Confirm actual current branch and APIs, not this RFC alone.
* R1: add an experimental versioned strategy to
  [fd-optim/search_strategy.rs](../crates/fd-optim/src/search_strategy.rs);
  reuse [mc_search.rs](../crates/fd-optim/src/mc_search.rs) pose/RNG/proposal
  logic, SearchConfig.initial_poses, PoseSearchEvaluator,
  optimize_batch_counted, CountedLocalOptResult/LocalOptWork and
  CountedMcSearchResult/CountedBatchSearchError semantics. Extract a shared
  internal round helper if needed with bitwise unchanged MC baseline; do
  not copy the full MC controller or introduce a second scheduler.
  Proposed private/internal types: ReplicaCondition, ReplicaSlot,
  WalkerState, ReplicaEpoch, ExchangeStats, ReplicaPolicyConfig. Use one
  strategy family 'replica-bh@1' with internal fixed condition ladder /
  exchange-enabled switch and validated no-swap diagnostic configuration.
  Legacy strategy IDs and manifest interpretation unchanged. Start with
  host controller CPU FP64; call existing batched GPU local solver only
  after exact work and device parity. Add independent versioned exchange
  RNG domain derived from task/ladder/epoch/pair, not physical lane.
* R2: implement fd-scoring component/direct+grid parity, objective context
  aware evaluation adapters and counted cross-score/promotion; extend R1
  controller rather than a second strategy. No cross-task or cross-receptor
  swaps; no scorer/optimizer combination not currently validated.
* R3: port **only** a measured winner to fd-cuda and bundled Rust PTX.
  Resident chunk boundaries with immutable grid(s), slot/worker state and
  alternating exchange phase; keep state on device, no CPU round-trip per
  proposal. Initially host exchange for correctness, then device exchange
  using disjoint pairs and stable logical IDs. Batch by compatible
  ligand/score/grid/precision/optimizer layout; reuse existing heterogeneous
  dispatch. No new dependency or public tuning flags. No new GPU backend.
  Maintain explicit CUDA failure (no silent CPU fallback).
  Distinguish host-controlled batched optimization from resident search.
* R4: optionally test restart/crossover one at a time after the primary
  ablations. Do not block existing MC, CSA, LGA, throughput, chemistry or
  portability workstreams. Keep kernel/internal policy choices inside the
  engine; expose versioned configuration only to benchmark/research API
  until promotion. Record resolved strategy, condition ladder, exchange
  interval, seed, solver, objective, score/grid/PTX identities, accounting
  and experimental status in manifests. No production default change.

Budget contract: reserve per task before dispatch (initialization,
minimization, retry, rejected/failing calls, cross-evaluation, promotions,
restart and final refinement). Settle actual receipts by kind; unknown work
is a lower bound with unresolved reservation and an incomplete run, never
a fabricated exact count. Respect per-slot quota and global cap; no partial
exchange commit on failure/cancellation/guard denial. A completed eligible
outcome can enter output after a budget-truncated solve only under existing
eligibility rules. Report stop reason, unused work, cap, denials, exactness,
failed launches and overshoot. Preserve deterministic commit order and
logical RNG through physical batch splitting; CPU fixed-work tests are the
oracle; compare FP32 with predeclared tolerances, not presumed bit identity.

## 5. Required tests before measuring

- Pure exchange algebra: equal-T, reversed energies, exact worked example,
  asymmetric four-energy H case, identical-H reduction, inverse move
  changes sign, extreme finite inputs, invalid T/lambda, invalid u, NaN and
  overflow rejection. No raw exp overflow or accidental acceptance.
- A swap moves both complete walker states and destination scalar cache but
  no slot RNG/quota/condition/optimizer history. Failed cross-score,
  cancellation, partial last epoch and guard denial leave both states
  unchanged; work receipts reflect completed/failed evaluations.
- Even/odd disjoint pair schedule, no cross-ladder/task mixing, failed
  initialization, zero/one feasible slot, partial budget, work caps and
  accounting on all failure branches. Exact same-condition no-swap trace
  vs existing MC when RNG, starts and quota policy are matched; keep the
  legacy MC public API/output unchanged in all cases.
- Replay explicit initial cohort, seed and exchange trace across identical
  runs and physical batch splitting; no RNG dependence on device/lane/order.
  Validate no-swap conditions, finite poses and box/chemistry invariants.
- Finite-difference soft gradients in fixed pose chart and direct/grid
  agreement under documented numerical tolerances at each lambda.
  Hard lambda=1 exact existing path; intramolecular/penalty invariance;
  prove repulsion cache identity or disable it; no soft-score final ranking.
- Bounded archive/promotion, symmetry RMSD in receptor frame, output-only
  collector cannot alter native search. Count reference promotion in cap.
  If restart/crossover tested, validate donor topology and periodic angles,
  no hidden extra evaluations, no unqualified soft parent reuse.
- CPU full workspace checks and relevant fixture tests per AGENTS.md.
  On actual NVIDIA hardware: same-cohort host/device results, matching
  budgets/receipt counts, exchange traces with injected randomness,
  precision envelopes, resident kernel/PTX provenance, memory limits,
  cancellation and heterogeneous batching. No unsupported CUDA claims
  based on compilation/ignored tests; report real hardware separately.

## 6. Frozen staged experiment and decision gates

Reuse [search_policy_bench.rs](../crates/fd-cli/examples/search_policy_bench.rs)
and [frozen protocol](../benchmarks/search_policy_protocol.md); do not add a
parallel harness. Extend observer and receipts, and preserve old reports.
All comparisons use same prepared ligand/receptor, ordered raw starts,
reference scorer, local optimizer and cap, output rule, RNG seed set,
precision and backend within each paired experiment. Crystal pose is for
evaluation only. Do not tune on test crystal outcomes.

| Arm | Policy | Question |
| --- | --- | --- |
| A | MC 16 chains, T=1.2 | Independent search baseline |
| B | Existing LGA, population 16, local rate 1 | Strongest pilot Top-1 control |
| C | Existing CSA, bank 16 | Diversity control |
| D | T ladder, no swap | Temperature allocation alone |
| E | D + adjacent swaps | Incremental exchange benefit |
| F | Lambda ladder, no swap, T=1.2 | Softening alone |
| G | F + adjacent swaps | Incremental Hamiltonian exchange benefit |
| H (conditional) | Selected base + random restart | Restart control |
| I (conditional) | H with archive-guided restart | Diversity-guided restart value |
| J (conditional) | Selected base + one crossover | Incremental recombination value |

Only 7 primary arms. First A/B/C/D/E CPU fixture smoke; F/G after scoring
parity and accounting; then all seven under paired conditions. Use the same
four fixtures, three seeds, caps 8192/32768 and 500/2000 ms allowances for
comparability (report protocol deviations including reference reserve).
Frozen test only after development selection on a separate, pinned
representative prepared subset: target at least 100 independent target
groups, with enough cases in low/high flexibility, holo redocking and
apo/cross-docking; exclude unavailable/unpreparable examples only by
predeclared rules, report failures and denominators. Use PLINDER or an
equivalent pinned dataset with target/family split, preparation hashes and
box protocol. No claim that any specific split is already available.
Use multiple paired seeds (>=3) and target-group bootstrap intervals;
timing repetitions are not independent targets. Blind docking is a later
separate scope. Report per-target results and stratification by torsion
count and receptor type; do not infer a production dispatch rule from
four fixtures. Freeze development choices before held-out evaluation.

Report fixed actual work (joint, energy-only, other, cross and final
stages separately), fixed search-time, and full wall-clock/steady-state
screen throughput (grid build, packing, transfer, synchronization, final
refine/output included). Include wall-time overshoot and missing/failed
runs. Metrics: Top-1 and best-of-Top-9 RMSD <=2 A under retained-graph
symmetry, independent oracle RMSD and geometry validity; best sampled
eligible RMSD before truncation, lowest **reference** objective, native vs
common output retention, distinct reference basins, success vs time/work
curves, GPU memory/occupancy and ligands/sec. Diagnose scoring failure
(oracle success but rank failure) separately from search failure.

Proposed preregistration gate, not evidence: on held-out paired target
groups, compare E against D and A, G against F and best validated cheap
baseline; always compare finalists against B and C as well. A candidate
only advances if it improves the measured quality/time Pareto frontier
relative to the simplest relevant control: e.g. >=5 percentage-point
Top-1 or sampling success improvement at fixed end-to-end time with
the paired 95% CI for the improvement excluding zero and the other
success metric non-inferior (lower CI > -2 points), OR >=15% lower
median matched-quality end-to-end time with non-inferior Top-1 and
sampling (same -2 pp margin and uncertainty reported). Require no
regression in geometry validity, failure/budget correctness or meaningful
screening throughput at matched quality. These numerical margins are
author-proposed decision criteria; freeze after development feasibility
and before held-out runs, not after seeing results. If intervals are too
wide, add independent targets rather than count seeds as targets.
If no-swap matches exchange, omit exchange. If softening beats exchange,
keep only softening if independently justified. If LGA or MC wins, retain
that simpler policy. H can advance even if T exchange fails; the barrier
mechanisms differ. Do not promote by lowest energy alone. Real GPU evidence
is mandatory before changing CUDA defaults. Do not change any current
production defaults in this design PR.

## 7. Expected deliverables (future work, not completed by this RFC)

- Small reviewable R1 implementation PR with counted CPU reference,
  deterministic traces, baseline parity and A-E smoke results.
- Conditional R2 scoring-component/replica PR with reference parity and
  F/G controls, explicit cross-work and reference promotion.
- Frozen representative benchmark artifacts and a decision memo recording
  keep/drop for each mechanism and failed hypotheses.
- Only if justified, one device integration PR and measured GPU qualification,
  then one optional ablation PR. No new public option matrix or unmeasured
  claims. Keep documentation and project evidence in the existing workstreams.
