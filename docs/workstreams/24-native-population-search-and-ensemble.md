# WS24 — Native CUDA population search and end-to-end batching

Status: implementation contract, baseline 6d4ee052. Owner wants all
classical native computational paths through FerrumScore on cuda-oxide.
Build on #23 WS04, #24 WS05, #25 WS06, #44 WS20, #29, #32, #34, #36,
#38 and existing main, not a second scheduler or search engine.
No C++ return, external AI adapter or CAL-01..08 data/fitting. Host
validation/scheduling is legitimate; explicit CUDA requests never hide
CPU energy/gradient/optimizer execution.

## Evidence and concrete gaps

- main has CLI dock/screen mc/lga/csa through run_strategy; CUDA LGA and
  CSA currently host controllers dispatch local optimizer batches and LGA
  energy-only offspring evaluation. LGA default local-search rate 0.25.
  --resident-mc supports only MC opt00/01. It rejects explicit starts;
  CUDA explicit-start ensemble uses host MC opt00, serial pair/start
  orchestration. CPU Halton/precondition/restraints are opt-in only.
- FD009 auto strategy report: historical 84-run Blackwell pilot, CSA
  host+GPU BFGS Top-1 9/12, Top-9 12/12, mean wall 7.69 s vs host MC
  8/12, 10/12, 14.36 s; nearly equal total evals 4.35M/4.38M.
  LGA 8/12, 10/12, 14.00 s but 1.90M evals, rate 0.25. Earlier
  432-run CPU shared-start comparison with rate 1.0 led Top-1 for LGA.
  Different starts, budgets, rates and mapping mean no universal winner.
  Prioritize CSA native residency feasibility; MC remains default,
  LGA remains supported comparison. No algorithm promotion from four
  fixtures alone.
- RaggedLocalOptWorkspace (cross_ligand.rs) supports one-launch mixed
  layouts, fixed-start thread BFGS. 579 poses matched bitwise and
  median 139.559ms vs sequential homogeneous 165.797ms on historical
  Blackwell run; not a full mixed global-search or screening measurement.
  screen currently packs identical topology and concurrent resident MC
  groups in separate streams, with static device sharding.
- The prior CPU time-budget experiment found accounting discrepancies
  in 214/216 cases using legacy failure charges. It counted actual calls
  independently. The counted CPU controllers now report this work through
  the G01 and G01-b receipts below.
- O18 external double ensembles validate two member sets and common
  frame/state, bounded pair/start ledger, per-receptor grid and direct
  CPU candidate ranking. 2x2 CPU/GPU equivalence test exists, not
  scientific improvement or multi-grid single-launch evidence.

## G01 — Exact ledger and common state (first blocker)

Adopt typed local outcome with actual value-only/joint/other work counters
even for failure, cancellation, invalid coordinates, line search and
partial device batch; an unknown device completion is explicitly unknown,
not zero or a guessed budget. Reserve before dispatch, charge actual
consumed work exactly once on terminal completion, retain in-flight
leases/credits, return unused credits only after verified completion.
Use request-wide and per-chain/start/member caps, actual init/proposal/
local/refinement counts and stop reasons; bound RNG/proposal generation
under declared logical IDs. Reconcile native controllers and benchmark
runner counters. Preserve known completed work after failure and
indeterminate work on unrecoverable device failure. Inject errors before
and after enqueue, partial/failed local solve and cancellation; no extra
retry or fallback. Reuse #23/#25 lease and quarantine implementation,
not a new ownership primitive. Preserve existing exact fixed-work
fixtures and stable MC seeded results.

### G01-b CPU evidence

CPU CSA and LGA settle the G01 per-start receipts against a shared
evaluation budget. Known work remains available on incomplete batches,
and unresolved reservations are withheld. Counted CPU LGA counts only
started value evaluations and records failed value-only offspring as
population rejections. Legacy LGA retains its batched evaluator interface
and conservative failure charge. Population controllers check cancellation
at dispatch boundaries. The local receipt exposes work even when a guard
denies a call in the final batch.

The shared CPU dock and screen path now propagates counted failures for
MC, CSA, and LGA. The mixed-receipt regression distinguishes exact counts
from lower bounds in task order and retains exact zero for a validation
failure before dispatch. Population tests use independent counters for
rejected trials, failed solves and value evaluations, and cancellation.

On Rust 1.85.1 against baseline `1768da4`, fixed-work CPU docking produced
byte-identical PDBQT, SDF and score TSV files with identical manifest
effort and geometry for all six cases. Cases used opt00, symmetry RMSD,
spacing 0.75 Å, exhaustiveness 2, 4 MC steps, a 64-call local limit and up
to 4 modes. Each run made 8 proposals.

| Fixture and settings | MC evaluations | CSA evaluations | LGA evaluations |
| --- | ---: | ---: | ---: |
| 3ptb, Vina, seed 42, one CPU thread | 527 | 678 | 140 |
| 1stp, Vinardo, seed 43, two CPU threads | 412 | 426 | 52 |

## G02 — Device-resident common population primitives and explicit starts

Reuse checked homogeneous/ragged pose descriptors and per-ligand geometry,
scoring data and optimizer workspace. Add explicit-start upload/validation
to resident state (pose/cohort hash and stable IDs, zero hidden retries).
Implement bounded device state/slots for population, current/best,
archive, RNG streams, exact counters and logical IDs. Avoid cross-ligand
genetic mixing. Reuse symmetry policy/coordinates; stable tie ordering,
validity and archive output semantics must agree with the CPU strategy
reference. Distinguish full archive vs bounded bank. Any approximate RMSD,
new distance representation or altered selection is an explicit new
policy, with recall and scientific validation. Keep memory bounds
independent of scientific budget; split batch without reducing effort.
CPU-only initialization generation is fine; pose state, score/gradient
and local solves use CUDA for GPU execution.

## G03 — Native CSA feasibility, first population strategy

Port exact frozen controller configuration and bank/initial-bank semantics:
parent selection, child perturbation/recombination, D-cut decay and
nearest/worst replacement, stable ties, seed/child count and actual budget.
Start with device-local child generation and batched local solve plus
device bank update; one or several bounded kernels per round/chunk,
global barriers only at documented dependencies. Do not force a
persistent single kernel if registers, spilling, inter-block synchronization
or divergent convergence reduce throughput. Prefer per-ligand independent
banks; exact RMSD across same-state candidates, use bounded early-exit
tests only with proven equivalence. Archive policy and feasible outcome
must be explicit. Compare host CSA and native CUDA CSA on identical
starts, RNG/proposal semantics, policy, budget and objective, including
round split invariance, bank underfill, ties, rejected proposals, errors,
cancellation and stable IDs. If numerical perturbations change branches,
record first divergence and matched-quality evidence, not bitwise
guarantee beyond stated contract.

## G04 — Native LGA and existing resident MC

Complete LGA device population selection, crossover/mutation (rotation
and periodic torsions handled correctly), energy-only vs local-search
rate and Lamarckian replacement, elitism/duplicate/diversity handling.
Reuse same local solver and state/ledger; port the current policy first,
not a new arbitrary implementation. Compare rate 1.0 shared-start
scientific experiment separately from 0.25 product configuration. No
unnecessary energy-only evaluation or duplicated local cost when already
known; cached evaluations must match exactly. Preserve MC's explicit
Metropolis and acceptance scale, per-chain RNG, chunk boundaries and
current/best/archive semantics. Test direct and grid profiles as
individually supported. CPU reference retained. Expose a common
search-execution selector only after capability validation; keep existing
CLI --resident-mc compatible or deliberately version/deprecate it.
No hidden fallback from resident to host if explicitly requested.
Port opt00 first, opt01 only where supported and measured; not every
optimizer/profile combination as a recommended default.

## G05 — Real heterogeneous docking and ensemble integration

Connect RaggedLocalOptWorkspace to the existing StreamingPipeline/
PreparedDock execution boundary, first same-grid mixed ligand topology
and fixed BFGS, then real resident global search with checked ragged
per-task topology/pose/scratch/state spans. Bucket by profile, map/grid
identity, optimizer, mode and complexity (atoms, intra pairs, torsions),
not by untrusted shape alone. Every pose uses its own pivot, parameter
and limits; no leading ligand descriptor reused on different ligand.
Compare one launch ragged vs concurrent homogeneous streams, warm/cold,
fair uploads/cache and actual quality/work. Admit a path only where
measured benefit; multi-grid mixing requires checked per-grid offsets,
memory/lease identity and demonstrated benefit.

Use O18 fdensemble-v1, state/map/frame, per-member grid and deterministic
pair/start IDs. Support explicit starts for resident MC/CSA/LGA under
versioned strategy budgets, share immutable receptor grid across its
ligands and plan bounded receptor groups, run several independent
pairs with same-grid batching, then multi-grid only if justified.
Keep per-conformer reference geometry, ring pucker, receptor side-chain
coordinates and matching receptor provenance. Use shared total budget
instead of multiplying uncontrolled pair effort. Preserve common-reference
ranking, optional direct native CUDA scoring/minimization under WS21,
symmetry/validity and final cluster; don't treat cross-receptor energy
as physical binding free energy, nor claim side-chain generation or
flexible receptor exists. Reuse existing checkpoint/work ledger and
failure recovery; no duplicate scheduler or automatic partial-search
resume until RNG/chain/bank/archive checkpoint semantics are tested.
Internal ETKDG/receptor sampling and flexible side-chain refinement
remain separate #44 increments, external ensembles supported first.

## G06 — End-to-end resource and performance verification

Reuse #25 per-device ownership, live free VRAM, pinned staging, leases,
bounded queues, async transfers and event timing. Include true pipeline
overlap and device capacity/admission; failed sync retains/quarantines
allocations and credits. Measure physical 1/2/4 GPU assigned hardware,
context isolation, cache affinity and dynamic load balance without
changing logical identities or effort. CPU work limited to prep, host
scheduling and explicit output/validation. Avoid giant buffers or
unbounded grid caches; separate value/joint/refine work from wall time.

Profile occupancy, registers/spills, launch count, H2D/D2H, real
overlap, peak bytes, p50/p95 latency and throughput. Compare matched
starts/actual work first, fixed time then matched quality; same
scorer/optimizer/reference/validity and stable pose output. Use small
existing prepared fixtures and mixed topology/ensemble cases; no bulk
data fitting. Test high-DOF, tiny/empty budgets, symmetry and infeasible
inputs. Benchmark CSA/LGA vs MC on CPU and GPU separately; final
independent confirmation in #31. Do not promise speedup or a default
change. Report exact revision/PTX/device/driver and all failures.
The existing 25 draft PRs may contain already-landed increments:
reconcile actual files and tests rather than merge stale plans wholesale.

Order G01 -> G02 -> G03 -> G04 -> G05 -> G06, while independent
profile/CPU oracle tests proceed. Coordinate device ABI with WS21/AD4/
FerrumScore; shared native scorer kernels must support declared profiles
without separate search algorithm copies. This RFC is not an implemented
resident CSA/LGA or measured ensemble acceleration.
