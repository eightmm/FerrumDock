# WS24 — Native CUDA population search and end-to-end batching

G03 introduced opt-in resident CSA. The G04 candidate adds opt-in resident
LGA for prepared-pair docking on 64-bit Linux. The evidence below describes
the tested builds and workloads. The original implementation contract started
at `6d4ee052`.
Build on #23 WS04, #24 WS05, #25 WS06, #44 WS20, #29, #32, #34, #36,
#38 and existing main, not a second scheduler or search engine.
No C++ return, external AI adapter or CAL-01..08 data/fitting. Host
validation/scheduling is legitimate; explicit CUDA requests never hide
CPU energy/gradient/optimizer execution.

## Evidence and concrete gaps

- `dock` and `screen` retain host-controlled MC, CSA and LGA paths. For
  prepared pairs, `dock --resident-csa` or `dock --resident-lga` selects native
  CUDA search with Vina or Vinardo grids, thread-per-pose `opt00`, direct RMSD
  and seeded Halton starts. Each seed has independent population state and
  shares the receptor grid. CUDA MC retains its existing `--resident-mc` path.
  [CLI options and artifacts](../cli-and-artifacts.md#population-diversity-on-cuda)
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
at dispatch boundaries. Counted CSA and LGA retain a local or value-evaluation
guard denial through the final round or solve; when cancellation is set, a
denial there reports `Cancelled`.

The shared CPU dock and screen path now propagates counted failures for
MC, CSA, and LGA. The mixed-receipt regression distinguishes exact counts
from lower bounds in task order and retains exact zero for a validation
failure before dispatch. If a threaded MC start worker panics, completed
starts retain their receipts and the interrupted start contributes its
observed calls as a lower bound. That task remains incomplete. Unstarted
starts retain zero work. Population tests use independent counters for
rejected trials, failed solves and value evaluations, and cancellation.

On Rust 1.85.1, fixed-work CPU docking against parent
`160d9411aac888a627524c87e920818aa81e8f51` and the candidate based on
`d1eaf62` produced byte-identical PDBQT, SDF and score TSV files, with
identical manifest effort and `pose_geometry` for all six cases. The baseline
and candidate executable SHA-256 values were
`9141598ee466ff7a32e58bdbfcca6687a1f3dd164a3f8e27b655c9a13d891503` and
`68f2a05597bdd69db4e7104fb1716e7c5427c631e038a72aa91526de9d93bd9b`,
respectively. The candidate source diff from `d1eaf62` had SHA-256
`ae611a2d4ac8fa640fb1adf74e614dc377e110818ce481cdb14e836ecbe358f1`, from
`git diff --binary d1eaf62 -- crates | sha256sum`.
Each run made 8 proposals. Four modes were requested. The exact fixed-work
commands were:

```sh
# Set FD to one preserved executable and RUN_ROOT to a fresh output directory.
for entry in '3ptb vina 42 1' '1stp vinardo 43 2'; do
  read -r complex scoring seed threads <<< "$entry"
  fixture="fixtures/pdb_complexes/$complex"
  for strategy in mc csa lga; do
    "$FD" dock --backend cpu \
      --receptor "$fixture/receptor.fdmol" --ligand "$fixture/ligand.fdmol" \
      --box-json "$fixture/box.json" --out-dir "$RUN_ROOT/$complex-$strategy" \
      --scoring "$scoring" --seed "$seed" --exhaustiveness 2 \
      --mc-steps 4 --local-evals 64 --num-modes 4 --spacing 0.75 \
      --optimizer opt00 --rmsd-metric symmetry --search-strategy "$strategy" \
      --cpu-threads "$threads"
  done
done
```

The parent source was archived and built with:

```sh
mkdir -p target/b8-baseline
git archive 160d9411aac888a627524c87e920818aa81e8f51 | tar -x -C target/b8-baseline
cargo +1.85.1 build --release --locked --offline -j2 \
  --manifest-path target/b8-baseline/Cargo.toml -p fd-cli \
  --target-dir target/b8-baseline-target
cp target/b8-baseline-target/release/ferrumdock target/b8-baseline-ferrumdock
```

The candidate was built from the assigned `d1eaf62` worktree after cleaning
only the local workspace crates' release artifacts to prevent Cargo reusing
parent-source fingerprints:

```sh
cargo +1.85.1 clean --release --target-dir target/b8-baseline-target \
  -p fd-cli -p fd-core -p fd-chem -p fd-scoring -p fd-optim -p fd-cuda
cargo +1.85.1 build --release --locked --offline -j2 -vv -p fd-cli \
  --target-dir target/b8-baseline-target
cp target/b8-baseline-target/release/ferrumdock target/b8-candidate-ferrumdock
```

Manifest evaluation totals were:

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

### G04 verification (2026-12-07)

The original 24-target G04 panel used the bundle and workloads recorded
below. A December 8 pilot measured the current bundle on four targets.
[Archive-update pilot](#g04-archive-update-pilot-2026-12-08)

- `dock --resident-lga` uses the 0.25 local-search rate and runs ordered
  cohort preparation, local or value-only evaluation, settlement, accepted
  pose replay and the population/archive update on the CUDA owner stream.
  It reserves a logical cohort before dispatch and records actual joint and
  value-only work separately. Failure records keep any verified work and
  identify incomplete totals as lower bounds. The manifest records
  `resident-lga`, the device PCG64 policy and thread-per-pose mapping. It emits
  `null` for unavailable convergence and truncation classifications.
  [CLI contract](../cli-and-artifacts.md#population-diversity-on-cuda)
- The pinned cuda-oxide build and `ptxas` accepted all six G04 entries in the
  historical PTX 7.0 bundle targeting `sm_75`. Its manifest recorded
  device-source SHA-256 `fa02c0ef44dcbf1d07aa3562d98c2d8d345b29aff8fb258c34f6e44ea3f72e79`
  and PTX SHA-256 `717a66754b7c617d25962e663eabe3de38ad04ef43abfdba732650a17f469995`.
  The generated PTX differs from the job 2624 bundle only by trailing blanks
  on 21 instruction lines. Both forms assemble to byte-identical cubins at
  `sm_75`, `sm_89` and `sm_120`.
  Jobs 2635 and 2636 passed five live and provenance tests each on the final
  bundle.
- Jobs 2625 and 2626 each passed 12 selected native and CUDA regression tests
  and four Vina CPU/native LGA fixture pairs on the RTX 5070 Ti (CC 12.0)
  and RTX 4070 Ti SUPER (CC 8.9) with driver 595.99.02. Both also completed driver occupancy queries and Nsight Systems
  traces. The mixed-work live test verifies ordered explicit starts,
  local and value-only budgets and chunk invariance. The job exit code 1
  comes from the legacy host CLI arms, which rejected Halton in that mode.
  Corrected random-start host CLI smoke jobs 2630 and 2631 passed all four
  fixtures each. [Live LGA test](../../crates/fd-cuda/tests/native_lga_live.rs)
- Jobs 2628 and 2629 completed the matched-start 1STP pilot at rate 0.25.
  CPU, host-controlled CUDA and native CUDA each completed two measured
  seeds at 32,768 actual joint-plus-value evaluations and one 2,048-evaluation
  warm-up per device. The measured runs shared cohort digests and reported
  exact effort. Median paired prepared search plus selection took about
  13× as long on native CUDA as on hosted CUDA on the 5070 Ti and about 5×
  as long on the 4070 Ti SUPER in this two-seed pilot.
- Full-panel jobs 2632 and 2633 lost access to the original fixture directory
  after loading 10GS. Jobs 2637 and 2638 reran missing cohorts against a
  snapshot with all 144 hashes matched to the frozen fixtures. Audit job
  2649 verified 24 targets and all 480 paired cohorts per arm and device.
  CPU used the exact 32,768-call cap in 479 cohorts. Host and native CUDA
  each reached the cap in 478. The remaining cohorts stopped with exact
  receipts after failing to initialize a feasible population. All planned
  cohorts counted toward quality. Within each arm, the two devices produced
  identical serialized candidate and quality records for all 480 cohorts.
  At direct receptor-frame RMSD ≤ 2 Å, top-1 and top-9 successes were 149 and
  177 for CPU, 148 and 177 for host CUDA, and 139 and 165 for native CUDA.
  The paired top-1 difference for native versus host CUDA
  was −1.88 percentage points (pointwise 95% CI [−4.79, +0.63]).
- Across 478 paired exact-work rows per device, the median ratio of native to
  host CUDA time was 3.24× on the RTX 4070 Ti SUPER and 7.48× on the RTX 5070 Ti.
  Relative to CPU, it was 9.70× and 30.16×, respectively. Timing covers warm
  prepared search and final candidate selection when present. Matched 1STP
  seed 42 traces (jobs 2651 and 2652) attributed 93.1% on the 5070 Ti and
  84.1% on the 4070 Ti SUPER to the population and archive update. The paired
  panel holds the logical evaluation cap and local-search rate fixed. The
  host CUDA and CPU value-evaluation routes compute derivatives internally.
  [Matched panel example](../../crates/fd-cli/examples/search_policy_bench.rs)
- On the historical combined candidate, pinned Rust 1.85.1 formatting and
  strict workspace Clippy passed. The workspace test command passed 957
  tests with 76 ignored across 87 suites. FD-009 example checks, CLI help/status and the 69 Python
  benchmark policy tests passed.

### G04 archive-update pilot (2026-12-08)

The archive update reuses pairwise RMSD comparisons established by a successful
prune within the same update. Jobs 2669 and 2670 compared patched and prior
native builds on the same `eb5ffea` base with frozen fixtures, 16 shared
starts, two allocated CPU cores per GPU, a 32,768-evaluation cap and
local-search rate 0.25. Each run used one warm-up per target and arm with a
2,048-evaluation cap.

The measured PTX 7.0 bundle targets `sm_75`. Its device-source SHA-256 is
`aa6647076dc0682498ab4a4926e60c9d901e4150358ae214472037bcca0d1efd` and its PTX
SHA-256 is `6fbc42f7956326d2ff1dbbc2b4cbdd1f14183ffcafb501c88d57189a9fa769eb`.
The manifest SHA-256 is
`6e507c709df76480e9f2d9e4b76e65ab24ce1c4ba3efe60b46de1f1749b085a7`.
The device build used pinned cuda-oxide with Rust 1.99.1 and passed offline
assembly for `sm_75` with CUDA Toolkit `ptxas` 13.1.115. The benchmark binaries
used host Rust 1.85.1. Both live jobs used NVIDIA driver 595.99.02 and
reported CUDA Driver API 13.2 (13020).
[Bundle manifest](../../kernels/rust-ptx/manifest.json)

| Job | GPU | Prior native / updated native time | Updated native / host CUDA time | Prior / updated archive-kernel time |
| --- | --- | ---: | ---: | ---: |
| 2669 | NVIDIA GeForce RTX 4070 Ti SUPER (CC 8.9) | 2.95× | 1.31× | 7.49× |
| 2670 | NVIDIA GeForce RTX 5070 Ti (CC 12.0) | 4.98× | 1.88× | 9.86× |

Each GPU audit included eight full-budget timing pairs and four counted
early-stop pairs across two timing trials. The medians use full-budget
pairs and cover warm prepared search plus final candidate selection,
excluding grid construction, packing, warm-up and quality evaluation.
Archive-kernel ratios come from separate 1STP seed 42 traces.

All six untimed pairs per GPU matched complete ordered archive and
best-candidate fingerprints between the native builds. The native timing
arms performed the same measured work. The host comparison shared starts,
cap and local-search rate and could follow a different search trajectory.
The four-target pilot measured timing and archive parity. Host-controlled
CUDA LGA remained faster over the measured search and selection interval
on both GPUs. Native LGA remains opt-in.

Local evidence is under `target/lga-archive-update/results/` in
`comparison.md`, `lga-archive-2669/report.json`, and
`lga-archive-2670/report.json`. Each job directory also contains its timed
rows and 1STP traces.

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
without separate search algorithm copies. The evidence above covers
resident prepared pairs. G05 and G06 retain the heterogeneous search,
ensemble and scaling qualification gates.
