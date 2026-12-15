# WS23 — FerrumScore native CUDA closure (EFF-derived fixed parameters)

> Historical archive, retired 2026-12-14. The CLI, implementation claims and future instructions in this document no longer apply.

## Direct CUDA S0

`score-complex --scoring ferrum-s0 --mode direct --backend cuda` evaluates the
five S0 physical terms and Cartesian derivatives for each ligand heavy atom.
The existing preparation determines element parameters, exclusions and 1–4
scales. The device uses FP32 with one block per ligand atom. The host sums
the returned component values in FP64. The live numerical test covers mixed
elements, the barrier and cutoff, both intra scales, all gradient components
and coincident-atom rejection. Job 2705 passed these checks on a physical
device.

Wave O22 implemented the F01–F03 CPU FP64 reference. The current routes
include CPU direct S0/S1/S2 scoring and opt00 minimization, CUDA direct S0
scoring, and single-seed CUDA S0 docking. This contract originated on main
6d4ee052 and extends #28 WS09, #39 and the existing FerrumScore work.
[Single-seed CUDA S0 docking](../cli-and-artifacts.md#direct-cuda-ferrumscore-s0-docking),
[Implementation status](#implementation-status),
[FerrumScore specification](../ferrumscore-effdock.md)

Empirical calibration, training corpora, bulk decoys, parameter fitting, neural
inference and external score adapters remain deferred under #40.
Pinned EFF-Dock bc77b3c1, EFF-FF 2.2.0 and interaction 1.6.0 are starting
reference definitions. Retain independently testable CPU FP64 math; all
admitted native CUDA operations compute their actual objective on GPU.
Do not promise a single parameter set adequate for all biomolecules.

## Implementation status

Wave O22 introduced the library reference. The table includes later CLI and
CUDA work. [FerrumScore pose evaluation and verification](../ferrumscore-effdock.md#pose-dependent-evaluation-and-the-feature-plan)

| Item | State |
| --- | --- |
| F01 prepared feature contract | `fd_chem::ferrum::FerrumFeaturePlan`: canonical, bounded, graph-checked, `Unknown` kept apart from confirmed absence, bound to the heavy-atom map, hashed. A validated SMARTS/receptor-template producer is not implemented. |
| F02 S0 pose evaluator | `fd_scoring::ferrum_pose::FerrumPoseEvaluator` with `PreparedPhysical`; heavy-atom scatter, projection through `MolecularKinematics`/`LocalChart`; separate box penalty. |
| F03 S1 pose evaluator | Hydrophobic, screened formal-charge and H-bond cone terms over actual pose coordinates (`PreparedInteractions`), with Cartesian, tangent and chart gradients finite-difference verified (worst 3.5e-8). Old partial-S1 identity is preserved: `evaluate_s0`/`evaluate_s1` are bit-identical on random complexes. |
| F02b S0 CUDA pose evaluation (#111 F1a, #131) | Direct five-term scoring and Cartesian gradients, plus batched pose values and projected gradients. Live component, cutoff, singularity and chart checks passed in job 2705. |
| F03b CUDA interaction terms | S1 and S2 CUDA scoring and gradients remain open. |
| F04 solvent profile, nucleic acids | open |
| F05 CPU minimization | CPU direct opt00 supports S0/S1/S2. |
| F05 CUDA S0 local optimization (#111 F1b, #134) | The device library implements direct opt00 for one prepared pose with separate output replay. Job 2719 passed the single-pose numerical and solver checks. Standalone CUDA S0 `minimize` CLI dispatch remains open. |
| F05 CUDA S0 cohorts and docking (#111 F1c) | The device library solves ordered same-system cohorts. The CUDA S0 `dock` route runs single-seed host Monte Carlo with up to 32 equal-budget opt00 starts per cohort and separately counted CUDA output replay. Job 2736 passed cohort, host controller and CLI checks. |
| F05 CUDA S0 resident search (#111 F1d) | The Rust library supports explicit-start native CSA and LGA with direct S0. Job 2751 checked the device controllers against CPU FP64 scores on emitted fixture poses. |
| F05 CUDA S0 resident Monte Carlo | Single-seed direct S0 docking accepts `--resident-mc` for device proposals, opt00, replay, acceptance and bank selection. Host-controlled MC remains the default. [Paired pilot](#resident-s0-monte-carlo-pilot) |
| Remaining F05 CUDA search integration | Multi-seed docking, S1/S2 CUDA, FerrumScore screening and multi-GPU execution remain open. |
| S2 J10–J12 | CPU FP64 direct score and opt00 minimize with declared features and parameters. CUDA, validated default parameters and the independent J05 torsion term remain open. [Equations and parameter provenance](../ferrumscore-effdock.md#declared-s2-cpu-reference) |
| Independent EFF reference values | open: no EFF fixture values exist, so parity is unverified. |
| #40 | deferred |

On 2026-12-07 the CPU S2 reference passed central finite differences on
ligand coordinates and a nonzero SE(3)/torsion chart, fused-ring saturation,
and directed cation–π/halogen symmetry checks. On four checked-in complexes,
three completed score and minimize with test parameters and one (3PTB)
rejected its retained calcium. This evidence covers CPU execution.

### Resident S0 Monte Carlo pilot

The paired pilot used 10GS and 1STP, seed 42, at 16 chains × 5 steps and
128 chains × 30 steps on two GPU models. Each solve had a cap of 128 joint
evaluations plus a separately counted replay. All eight host/resident pairs
matched on observed work counts, ranked pose files and scores. Compute
Sanitizer memcheck reported zero errors in the two device smoke runs
(jobs 3669 and 3670).

| GPU | Target | Warm host MC wall time (s), 128 × 30 | Warm resident MC wall time (s), 128 × 30 |
| --- | --- | ---: | ---: |
| RTX 5070 Ti | 10GS | 106.436 | 63.090 |
| RTX 5070 Ti | 1STP | 30.903 | 9.077 |
| RTX 4070 Ti SUPER | 10GS | 109.044 | 55.432 |
| RTX 4070 Ti SUPER | 1STP | 31.557 | 8.428 |

Timing spans command launch through exit. These measurements cover the
two prepared targets, the stated seed, and the specified devices.
[Pilot protocol and measurement boundaries](../../benchmarks/results/ferrumscore_s0_resident_2026-12-09/PILOT.md)

### S0 CUDA evidence

Each Slurm job below exited 0 on one NVIDIA GeForce RTX 5070 Ti (CC 12.0,
driver 595.99.02, CUDA Driver API 13.2). The hashes identify the aggregate
device source and bundled PTX tested by each job.

| Increment | Job and observed checks | Device source SHA-256 | PTX SHA-256 |
| --- | --- | --- | --- |
| F1a (#131) | 2705. Two live S0 tests checked terms, Cartesian gradients, intra scales, cutoffs, failure handling, and batched poses with box and chart gradients. | `9a1c809c1c8f939c9f91e63e4c4a2f51ae03d51f3db7c9d1b13d7abcc05aec35` | `4a877efab210f4ea84de1f8923fabb5bb4296168e56212b2b010a1d505af863c` |
| F1b (#134) | 2719. 206 CUDA and 18 CLI live passes. Eight Ferrum tests covered CPU FP64 chart comparison, accepted steps, solver receipts, rejected and singular trials, hydrogen mapping, large translations and unwrapped torsions. | `b4ad424a50e3fef9ea4b115cdc689d8add5d850fde47babdc67181f0f7dd2160` | `8c2e539903934ca71d70304830b0788f640b5b6f3834fc9608bb4f69c81e8a3b` |
| F1c | 2736. 209 CUDA and 20 CLI live passes. Tests compared cohorts with solo CUDA and CPU FP64, exercised independent anchors and singular lanes across two blocks, and checked emitted-pose FP64 replay and the CLI artifacts and work accounting. | `3035281007a807a168f8083a60f51a8368c8347867a9eb3be85201c9920d3c68` | `4fa829a214ba45857489efe74bb866fd0081a5d2945ed07a944b72a3c9c32728` |
| F1d | Job 2751 on an RTX 5070 Ti (driver 595.99.02). Direct S0 CSA and LGA, grid-controller regressions, S0 pose and solver checks, and nine value-receipt routes passed. The LGA fixture exercised local-search rates 0, 0.5 and 1 with ten admitted calls per run. [Job 2756 profiling evidence](#f1d-profiling-evidence) · [1STP pilot results](#matched-budget-1stp-pilot) | `886074fe18a301022bb650fbc85cf297515a7eaa9b86457adc4a0c7109712b62` | `0911ebb03597ca79548753e6e55bc8c75596efe453862a3afef436aff95bdc9b` |

The F1c CUDA-hidden probe exited with an initialization error and left the
output directory absent. The live comparisons cover fixed-pose and local
solver numerics and the tested docking outputs. End-to-end CPU search parity,
broader device qualification and matched-quality performance remain unmeasured.

Earlier F1d checks used driver 595.99.02 on both devices. On the
RTX 4070 Ti SUPER, job 2747 checked grid-free CSA bank and LGA archive selection
with S0 scores, and job 2748 checked per-row caps, skipped rows and failed
initial evaluations. On the RTX 5070 Ti, job 2749 ran the native CSA seed and
child loop under a three-call budget, and job 2750 checked S0 value-only
receipts before the integrated LGA test in job 2751.

### F1d profiling evidence

Job 2756 passed the `fd_cuda` and `screen_cli` regression suites on an
RTX 5070 Ti with driver 595.99.02. Its Nsight Systems trace records launches
of `fd_ferrum_s0_population_lga_value_f32` in the mixed-generation LGA test.
The local trace artifact is
`target/p111-f1d-release-regressions/results/2756/lga-value-profile.nsys-rep`.
Nsight Compute reported `ERR_NVGPUCTRPERM` because the job lacked GPU
performance-counter access. Achieved occupancy and memory throughput remain
unverified.

### Direct S0 population API

Call `fd_cuda::population::run_resident_s0_csa` or `run_resident_s0_lga`
with a CUDA session, an `S0Opt00BatchRequest` containing ordered explicit
starts, strategy options, and an optional cancellation flag. Set identical
OPT-00 options in the batch and strategy. Supply feasibility bounds in
receptor-frame angstroms and a device workspace limit in bytes. CSA runs a
capped local solve per admitted row. LGA routes each row to a local solve or
one value-only evaluation according to its seeded local-search policy.
[CSA implementation](../../crates/fd-cuda/src/population/resident_csa.rs) ·
[LGA implementation](../../crates/fd-cuda/src/population/lga.rs)

Add the returned FP64 `translation_origin` to each candidate's emitted FP32
offset to recover `Pose.translation`, the displacement of the kinematics
pivot from its reference position. Use the candidate's
`box_violation` for feasibility. The result's `search.work` records joint
and value-only objective attempts, remaining budget and unresolved work. An
admitted LGA value row whose geometry fails before scoring spends one attempt.
Accepted-pose replay reconstructs coordinates for feasibility and diversity without another score
call. Count any separate output rescoring independently. Failure results also
carry a work receipt. [CSA live fixture](../../crates/fd-cuda/tests/native_csa_live.rs) ·
[LGA live fixture](../../crates/fd-cuda/tests/native_lga_live.rs)

### Matched-budget 1STP pilot

Job 2753 compared host MC, resident CSA and resident LGA on one RTX 5070 Ti
with driver 595.99.02. Each seed used the same four starting poses across all
three controllers. All nine runs settled exactly 120 objective attempts, with
zero remaining or unresolved work. Counts below follow seed order 42, 43, 44.

| Controller | Joint attempts | Search value-only calls | Output replay calls | Top 1 ≤2 Å | Best of up to 9 ≤2 Å |
| --- | --- | --- | --- | --- | --- |
| Host MC | 80 each | 0 | 40 each | 0/3 | 0/3 |
| Resident CSA | 120 each | 0 | 0 | 0/3 | 0/3 |
| Resident LGA | 36, 32, 45 | 84, 88, 75 | 0 | 0/3 | 0/3 |

The quality columns use direct receptor-frame RMSD and include every seed.
Separate CPU FP64 checks passed for 15 CSA and 187 LGA candidate replays.
Controller timings began after shared fixture setup. Native-arm timings
excluded independent CPU replay and final selection. Host MC included its
own selection. The arms shared a CUDA context with no warm-up, and the first MC
run incurred cold PTX JIT compilation. Matched-quality end-to-end speedup
remains unmeasured. [Pilot test](https://github.com/eightmm/FerrumDock/blob/acd814a656ee1d2f961a9d985ac10661b946b30c/crates/fd-cli/src/dock/ferrum_search/matched_population.rs)

## F00 — Baseline and product identities

Main has fd-scoring/ferrum.rs evaluate_s0/evaluate_s1,
ferrum_interactions.rs, fd-chem/ferrum.rs PreparedFerrum, and CLI
ferrum_cmd/ferrum_features. S0 heavy-atom soft-core LJ, intermolecular
steric barrier and variable intra pair LJ/1-4 scaling; partial S1 adds
hydrophobic ligand-row saturation, screened formal charge groups and
directional heavy-neighbor H-bond cones. The CLI requires a declared feature
file for CPU direct S1 score and opt00 minimize. S1 search and CUDA remain open.
Analytic finite differences are not independent EFF Python parity.
Current element subset rejects metals; no silent feature omission or
XS fallback. Preserve old S0 and partial-S1 scientific identity and
published reference results; a completed S1/S2 or solvent profile
with different term coverage needs a distinct version/hash.

## F01 — Prepared immutable feature/topology contract

Reuse PreparedMolecule graph and inverse prepared/source atom mapping,
PreparedFerrum heavy map and existing fd-ferrum-features-v1 declarations.
Add a verified producer for pinned ligand SMARTS and receptor chemistry
rules (protein/nucleic acid templates where appropriate); explicit donor,
acceptor and cone-defining heavy neighbors, delocalized charge groups
and weights, hydrophobes, aromatic rings/fused sites, halogen sigma-hole
axis, torsion context, water/ion state. Preserve unknown separately from
confirmed absence, graph identity, protonation, stereochemistry and
partial/formal charge distinctions. No protein residue-specific kernel
branch or derived graph from coordinates alone. Initially use external
validated preparation if necessary; CPU chemistry preparation is not
external AI. Feature records must be canonical, bounded, and tied to
atom map/state/profile; validate on host once. Device gets compact
checked spans (atom indices, ring/member indices, weights, topology);
coordinate-dependent axes, centers, normals and quality are computed
from actual pose, not cached from initial ligand geometry.

## F02 — S0 CPU molecular evaluator, then S0 device implementation

Add explicit pose-dependent evaluate and analytic projected gradients
using existing SE(3)+torsion kinematics and heavy-index scatter into
full prepared gradient order. Keep box penalty distinct from physical
energy; use immutable variable-distance intra membership and 1-4 scale.
No per-pose graph rebuild; prepare element parameter mixing and checked
pair membership once. Validate CPU component values/gradients against
pinned EFF independent fixtures, finite differences across cutoffs,
softcore/near overlap (honor exact singular policy), rigid rotation,
translation and nested torsions. Preserve units/gradient direction.
Initial direct CUDA Rust entry: same S0 formula, bounded flat/offset
receptor and ligand arrays, separate inter LJ rep/att, barrier and
intra rep/att component accumulation. Use consistent precision and
derivative of switching functions; reduce Cartesian gradients and
project through existing chart, test against FP64 oracle. Energy-only
and value+gradient share scalar math. Cache fixed receptor/parameter
data in reusable workspace, no per-step host scoring.

Optimize exact cutoff cell lists and pair coefficients only after parity.
An optional element-channel radial grid may accelerate additive inter
terms only. It is a separately identified approximation with measured
direct-vs-grid value/gradient error; nonadditive terms never silently
forced into a scalar receptor grid. Start direct correctness first,
choose direct/split-grid from matched-quality/time evidence.

## F03 — Complete feature interactions and gradients

Port existing S1 three terms one at a time: hydrophobic soft-OR occupancy
per ligand site, screened signed charge-group centers, directional H-bond
with donor and acceptor cone quality and row saturation in both orientations.
Use stable log1p/expm1 or explicitly verified equivalent reductions;
compute derivative through every moving center/neighbor, saturation
product/quality and distance/switch. Do not use sum of pair rewards in
place of saturation. Preserve exact row identity and no duplicated edges.
Test multi-partner rows, zero/near-zero quality and degenerate direction,
pole windows, coincident/near overlap, cutoff, rigid equivariance and
all ligand Cartesian/projected gradients. Profile device reduction
strategies (one site/warp, segmented reduction, two-stage temporary
buffers), avoid uncontrolled atomics/non-deterministic sums if needed.

Complete fixed-parameter S2 separately: pinned ring centers/normals and
fused-site pi stacking geometry (parallel/T shape), cation-pi, directional
halogen sigma-hole, and appropriate saturation/double-count handling.
Derive stable analytic gradients through normals/axes/centers; explicitly
define degeneracy behavior and parameter provenance. Add graph-context
periodic torsion strain when validated (no crystal torsion reference or
leakage); rigid bond/angle geometry remains constrained. Receptor
water/metal coordination requires a defined supported state, parameter
set and geometry; reject unsupported chemistry, no invented attractive
term from an element or a silent removal. Each term receives independent
CPU numeric/analytic and CUDA value/gradient fixtures before joining
profile. Record profile component coverage and parameter version.
Do not promote partially implemented score under a full-feature label.

## F04 — Optional solvent-aware profile and nucleic acid extension

Preserve prior #28/#30 solvation contract. Add a separate physically
consistent fixed-parameter profile, not GB/SA plus unmodified S1 rewards.
Explicit charge/force-field/solvent radii and descreening parameters,
solute/solvent dielectric, ionic strength/temperature and state, compatible
LJ and polar/nonpolar term definitions. Choose a validated GB/SA model
(e.g. GB-neck2 candidate after parameter audit), pinned independent
same-formula implementation as numerical oracle; PB is an independent
model comparison, not equality oracle. Use one scalar objective:
direct interactions plus binding solvation difference
Gsolv(R+L(q))-Gsolv(R)-Gsolv(L(q)) and aqueous ligand conformational
reference contribution, without double counting ligand solvation.
Use same state/environment and fixed ligand reference across seed,
conformer and receptor ensemble; document what can/cannot rank across
receptor states. Avoid double counting screened charge, hydrophobe and
buried-unsatisfied/H-bond corrections. Do not interpret energy as fitted
binding free energy or affinity.

CPU FP64 first: Born radii and surface terms, full response of receptor
and ligand to complex coordinates; derivatives through radii/descreening,
surface exposure and charge energy. Receptor-alone constants can cache,
pose-dependent receptor exposure cannot. Validate Born analytic limits,
separation, burial, finite differences and projection. GPU Rust device
pipeline: compact exact neighbor lists where valid, per-site descreening,
Born radius/response, pair polar contribution and nonpolar surface,
reverse derivative accumulation then projection; retain intermediates
and all memory credits through event completion. Use chunked/fused
kernels based on measured register/memory cost, no unbounded dense
all-atom pairs or unjustified truncation. Approximate burial/grid surrogate
must have separate version and error/quality evidence; do not silently
omit gradient response or relabel screened formal charge as solvation.

Rigid RNA/DNA and protein/nucleic-acid mixed receptors with flexible
small molecule are first expansion, not flexible nucleic-acid folding.
Require checked polymer linkage, terminal phosphate and protonation,
RNA 2'-OH, base/ring donor/acceptor, partial charges/radii and supported
water/ion occupancy. Hold retained water/ions fixed initially; bulk salt
is different from site Mg2+ coordination/dehydration. Metal state without
validated parameterization remains unsupported. Record state and all
parameters; ligand and receptor membership/mapping immutable. Small
existing/approved fixtures and synthetic tests only now. No corpus
acquisition. Exact CPU vs CUDA solvation values/gradients plus validated
nucleic-acid pose and chemistry before claiming support.

## F05 — Integrate and optimize without changing the product definition

WS21 owns score/minimize/direct refinement dispatch; use it for Ferrum
S0 first, then completed fixed-parameter profiles and solvent mode.
Connect opt00, opt-in chosen opt01, MC host then selected CSA/LGA and
resident/native batch path under #23/24. Use one prepared geometry,
feature plan and capability registry; add scorer-specific device math,
not duplicated search/optimizer. Profile-specific scientific
configuration and acceptance scale are fixed/versioned, not fitted or
assumed transferable from Vina; compare narrow development arms.
Handle direct sparse feature terms and additive grid channels as an
explicit combined scalar and complete derivatives if hybrid is selected.
All admitted score, minimize, dock, screen, final direct and ensemble
operations share that definition; GPU request cannot fall back to CPU.
CPU FP64 scoring remains a reference.

## F06 — Acceptance and ownership

- Tests: pinned EFF per-component reference and analytic/numeric
  derivatives, shape/atom-map/feature rejection, invalid chemistry,
  fixed parameter and cache hash, exact work and reference identity.
  Independent CPU/Rust PTX per-component/Cartesian/projected gradients,
  fixed pose and solver trajectory within declared precision/branch
  tolerances; actual live hardware and reproducible PTX bundle. No
  ignored GPU test counted as measured result.
- Direct score/minimize must keep or improve its own scalar, track
  feasibility and failures. Measure grid/hybrid approximation vs direct,
  sampling ceiling vs ranking, top-1/top-k symmetry RMSD, validity,
  seed variance, memory and elapsed time on fixed prepared fixtures.
  Broader held-out confirmation via #31 only when explicitly available.
- Use #28 for formulas, #30 chemistry, #22/WS21 runtime, #27/#33
  kernel/geometry, #24/#25 dispatch and leases, #29 solver, #31
  verification. F01-F03 now have a CPU FP64 reference implementation with
  finite-difference verification (see implementation status); it has no
  parameter fitting and no independent EFF reference values. J10–J12 have
  a caller-parameterized CPU implementation. Broader S0 CUDA qualification,
  S1/S2 CUDA scoring, F04 and the remaining F05 integration are open.
  No external AI adapter; #40 remains deferred.
