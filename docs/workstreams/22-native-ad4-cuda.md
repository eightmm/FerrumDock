# WS22 — AD4 end-to-end CUDA support

A01 CPU evaluators, imported maps, CUDA direct scoring, and a first A02–A04
CUDA grid/opt00 slice are implemented. Experimental single-seed host MC grid
docking runs on CPU or CUDA. Multi-seed docking, resident AD4 search, screening
and broader qualification remain open.
Originally a proposed contract. Baseline 6d4ee052. Extend the
existing #26 / FD-014.03 and docs/ad4-scoring-parity.md, not a competing
force field. #45 retires external AI rescoring. Use the common native
operation contract in WS21. Keep Vina and Vinardo behavior unchanged.
Fixed upstream/reference parameters only; no data fitting.

## Implementation status

CPU FP64 prepared-pose evaluation includes imported AutoGrid maps through
`score-complex --ad4-maps PREFIX`. The CUDA CLI supports fixed-pose direct
and native analytic-grid scoring, plus native analytic-grid minimization.

`score-complex --mode grid --backend cuda --scoring ad4` reuses the typed
analytic grid and the CUDA value-only evaluator for the prepared pose.
Native grid construction uses FP64 receptor coordinates, lattice geometry
and pair distances, with FP32 radial terms and map storage. For a fixed pose
on a native grid, the lookup uses FP64 relative lattice coordinates and
cell arithmetic, then the shared FP32 trilinear interpolation and compensated
FP32 intermolecular summation. The fixed-pose CLI reports this mix in its
`precision` line and identifies FP64 grid geometry separately as
`grid_geometry_precision = fp64`. The optimizer's iterative lookup and
imported CUDA map evaluation use the existing FP32 lookup path.

The maps use the CPU analytic-grid convention and unsmoothed radial terms.
The reported score is intermolecular energy plus the torsional penalty.
Intramolecular energy and the box penalty are reported separately. Imported
AutoGrid maps remain available through the CPU CLI and the validated CUDA
library constructor.
[CLI command](../cli-and-artifacts.md#cuda-ad4-analytic-grid-scoring)

On 2026-12-15, Slurm jobs 4214 and 4215 passed the CLI grid score, AD4 grid
minimize and single-seed dock lanes on RTX 5070 Ti and RTX 4070 Ti SUPER.
Both devices passed the separate classical 1IEP imported-map comparison.
The timed 3PTB and 10GS fixtures agreed with CPU FP64 within 0.001 kcal/mol.
The RTX 4070 Ti SUPER CR-06 Vina control remains failing. The device traces
cover kernel and transfer time and transfer sizes. Hardware counter access
was denied on both devices.
[Exact results and reproducibility](../../benchmarks/results/ad4_cuda_2026-12-15/RESULTS.md)

| Item | State |
| --- | --- |
| Prepared AD4 chemistry | `fd_chem::ad4::PreparedAd4`: every atom (hydrogens included) becomes an `Ad4Site` from its declared AD4 type and finite partial charge, unknown types and non-finite charges or coordinates are errors, ligand intra pairs are the variable-distance pairs left by `is_excluded_intra_pair` (1-2, 1-3, 1-4, same rigid fragment and fixed-distance pairs excluded; AutoDock 4's `include_1_4_interactions` is off by default upstream, which has **not** been checked here), torsion count is `reported_torsdof` else the active count. Evaluators require the exact prepared ligand (digest of its complete state). |
| Direct pose evaluator | `fd_scoring::ad4_pose::Ad4DirectPoseEvaluator`: weighted vdW, H-bond, electrostatic and desolvation terms for receptor-ligand and intra pairs, Cartesian gradients projected through `MolecularKinematics` / `LocalChart` (exact SO(3) left Jacobian), box penalty on non-hydrogen atoms and torsional penalty reported apart from the raw energy. |
| Grid pose evaluator | `Ad4GridPoseEvaluator`: trilinear `Ad4ReceptorGrid` maps plus the same analytic intra pairs. The grid must have a map for every ligand type, carry the model's profile (`Ad4ReceptorGrid::profile`) and cover the search box; a site outside the lattice is `OutOfDomain`. Maps are pre-weighted sums, so no per-term inter split exists in this mode. |
| Verification | central finite differences over every Cartesian coordinate, every pose-tangent component (three torsions, two nested) and `LocalChart` coordinates with a rotation of norm about 1: worst absolute error 6.8e-9 (direct), 4.0e-9 (grid), bound 1e-6. Grid-vs-direct at 0.375, 0.25 and 0.1875 A: max inter-energy error 1.2e-2, 6.2e-3, 3.3e-3; RMS gradient error 5.1e-2, 1.7e-2, 1.7e-2 (first-order, so it can plateau between neighbors and reaches 6.3e-3 at 0.09375). Rigid motion, exclusion, singular-overlap, shape, type, charge, profile and box rejections are tested. |
| Imported AutoGrid maps | Affinity, electrostatic and desolvation maps with validated lattice geometry, trilinear gradients and channel digests. |
| A02/A03 CUDA | Separate AD4 ABI for direct scoring, typed grid scoring and scalar opt00. The fixed-coordinate CUDA API supports value-only and joint Cartesian evaluation. The optimizer projects gradients through the fixed pose chart and runs BFGS/Armijo on the device. |
| A04 native grid | CUDA generates unsmoothed radial affinity, signed-charge electrostatic and absolute-charge desolvation channels. Native samples use the CPU analytic-grid convention. Imported AutoGrid maps enter through a separate validated library constructor retaining raw channel digests. |
| Reference comparison | Classic AutoDock imported-map pose checks cover the mapped convention. The unsmoothed direct potential has a separate numerical contract. |

## P1 CUDA grid and opt00, 2026-12-08

Use `minimize --scoring ad4 --mode grid --backend cuda --optimizer opt00`
with the prepared receptor, ligand, search box, output directory and an
explicit evaluation budget. The manifest records map channels, grid spacing,
parameter weights, device, PTX identity and the separate initial and final
value-only evaluations. During a solve, the device keeps the maps, coordinates,
gradients, optimizer vectors and Hessian through the final stream completion.
The constructor reads the maps back for finite checks. Each subsequent API
operation uploads the validated maps again. Cross-operation reuse, AD4 docking
and AD4 screening remain open.

The native constructor uses the analytic radial model without AutoGrid smoothing
or directional hydrogen-bond processing. The flexible-ligand fixture checks
the neutral-affinity and two charge channels, variable intra pairs, Cartesian
gradients, base-chart gradient norm and the objective replayed at the emitted
pose against CPU FP64. A single carbon pair at 4 Å gives independent channel
anchors of −0.0252009111, +0.1570420672 and +0.0252927186, respectively.

The separate classical oracle checks a rigid 40-atom 1IEP ligand on the eight
pinned upstream maps. The independent AutoDock 4.2.6 `epdb` values concern
intermolecular energy. The CPU map evaluator supplies the gradient comparison.
Across the three offsets, 358 gradient components have smooth derivatives and
two normal components lie on cell faces. The latter accept either adjacent
one-sided slope, with the same absolute bound of 0.0001 kcal/(mol Å).
The map and ligand pins and source commands are in
[AD4 scoring parity](../ad4-scoring-parity.md).

| 1IEP translation (Å) | AutoDock 4.2.6 inter (kcal/mol) | CUDA FP32 inter (kcal/mol), job 2759 |
| --- | ---: | ---: |
| −0.571, +0.110, −0.307 | −11.7581 | −11.75808716 |
| 0, 0, 0 | −16.4600 | −16.46004295 |
| +0.311, −0.137, +0.479 | −14.0842 | −14.08419704 |

Slurm job 2759 passed on an RTX 5070 Ti (compute capability 12.0, driver
595.99.02). Its 20 checks covered native AD4 channels and a flexible solve,
closed decimal lattice faces and outside rejection, imported maps, CLI output,
WS26 dispatch, and the existing FerrumScore and Vina optimizers. The largest
absolute difference from the three classical inter energies was
4.30 × 10⁻⁵ kcal/mol. With CUDA devices hidden, an explicit CUDA request
exited 1 at driver initialization and created no output directory.

The bundled PTX 7.0 targets SM75. Regeneration was byte-identical and
`ptxas` assembled it for SM75 and SM120. The combined source SHA-256 is
`cbfd6e902e7d22d1e9c6c9447195e81c73b2c53446d2a34dd3910373b8fe37fd`
and the PTX SHA-256 is
`6848831bd0997ba315d9e66baedcc7e4654c9c6bf4d42a6e388c73d96d6f03f5`.
The job's Nsight Systems trace of the four-atom fixture recorded a 1.856 μs
analytic-grid launch for 2,187 FP32 samples (8,748 bytes) and a 109.153 μs
opt00 launch with a 20-evaluation cap. Grid, pose and opt00 kernels used
44, 90 and 210 registers per thread. These are individual kernel durations
on the fixture. End-to-end throughput, achieved occupancy and DRAM throughput
remain unmeasured.

## Current code and gap

fd-scoring/ad4.rs implements analytic pair components and gradients;
ad4_grid.rs builds a CPU FP64 separable receptor grid; ad4_map.rs reads
strict AutoGrid maps. CUDA scoring uses its own AD4 type and charge ABI.
AD4 docking supports a single seed with host MC and opt00. AD4 screening,
multi-seed docking and resident search remain open.
Do not reuse Vina XS types, radius tables, weights, torsion corrections
or the Vina device grid layout for AD4.

## A01 — Version and complete the native AD4 CPU molecular contract

Reuse PreparedMolecule authoritative graph, AD atom typing, partial
charges, retained hydrogen policy and variable-distance intraligand pairs.
Use a pinned AutoDock4/AutoGrid parameter version, explicit supported
ordinary atom types, coefficient and smoothing conventions. Distinguish
receptor-ligand vdW/H-bond, electrostatic and desolvation components;
intra exclusions and 1-4 convention; penalty, torsional/unbound reference,
and score direction. Record charge source and solvation parameters.
No zero substitution for missing chemistry. Include unsupported metal
and directional map cases; don't advertise full upstream parity from
existing analytic radial terms.

Map import first: validate the complete map set, node convention, spacing,
center, type channels, electrostatic/desolvation maps, finite samples,
compatible box and hashes. Match pinned upstream map values and
interpolation/gradient for each channel (including charge and absolute
charge factors if required by that exact map convention). Distinguish
analytic separable CPU-generated grids and imported upstream maps by
profile/identity; never assert they are equivalent until measured.
Freeze the CPU molecular value/gradient reference and same fixed starts.
Use shared pose chart, not new geometry/search implementation.

### A01 direct CPU pruning (2026-12-06)

The direct evaluator builds a receptor cell list once and reuses its
candidate buffer across ligand atoms and poses. It accumulates candidate
pairs in receptor input order and applies the original FP64 geometry checks
and hard cutoff. Bounds on coordinates, cutoff and bin indices protect
pruned queries from skipping pair-geometry errors or losing cutoff-edge
contacts to cell-index rounding. Inputs outside those bounds and failed
index construction or queries use the dense traversal.

The AD4 pose tests compare component and gradient bits against dense
evaluation across chart steps with contacts, without contacts and with an
unindexable probe. They also cover adjacent FP64 distances at the cutoff,
extreme valid cutoffs, overlap, and finite coordinates that overflow pair
geometry.

On the prepared `fixtures/pdb_complexes/3ptb` fixture (2,010 receptor atoms,
12 ligand atoms), compare the dense `160d941` build with the A01 change.
Both binaries used Rust 1.85.1 and
`cargo build --release --locked --offline -p fd-cli -j2`. The command ran
from the prepared pose on logical CPU 11 of a shared Ryzen 9 5900X host.

```sh
taskset -c 11 "$binary" minimize \
  --receptor fixtures/pdb_complexes/3ptb/receptor.fdmol \
  --ligand fixtures/pdb_complexes/3ptb/ligand.fdmol \
  --box-json fixtures/pdb_complexes/3ptb/box.json \
  --scoring ad4 --mode direct --backend cpu \
  --optimizer opt00 --local-evals 100 --out-dir "$fresh_dir"
```

After one warm-up per binary, 20 runs per binary alternated with fresh
processes and output directories. Child user plus system CPU time and
wall time include input loading, evaluation and output writes.

| Metric | Dense median (min–max) | Cell list median (min–max) |
| --- | ---: | ---: |
| CPU time | 194.6 ms (138.4–220.0) | 64.6 ms (41.2–70.7) |
| Wall time | 783.8 ms (318.3–993.1) | 212.5 ms (99.9–303.8) |

CPU time fell to one-third on this fixture. Shared-host wall time varied widely.
Every run reached the 100-joint-evaluation limit after 16 iterations.
The full manifest and both pose files were byte-identical across all runs,
including the final reported score of −4.578423319756361 kcal/mol.

## A02 — Typed device representation and fixed-pose kernels

Use a distinct repr(C) AD4 ABI with checked type IDs, coordinates/charge,
pair indices and term parameters, typed map channel spans and config.
Version host/device layouts, sizes/offsets and source/artifact digest.
Reject truncated or inconsistent maps before allocation. Allocate immutable
map and topology once per reusable device workspace; retain through DMA
and consumer events. No foreign CUDA backend or C++.

Implement batched direct AD4 per-term score+Cartesian gradient and map
interpolation+gradient, plus variable intra direct terms and explicit box
penalty. Use CPU FP64, independent upstream component and map fixtures,
finite differences and translation/rotation projection. Start correct
thread/warp evaluation with explicit resource bounds, then optimize
spatial bins, pair coefficient caching, SoA and reductions after parity.
Energy-only and joint eval entry points must evaluate identical scalar.
Report components that truly exist; if map is preweighted sum, record
that map component rather than falsely recover separate vdW and H-bond.
Keep reporting/unbound and rotatable-bond correction consistent with the
chosen scientific profile.

## A03 — Local and global execution integration

Use WS21's shared prepared evaluator, device optimizer, score/minimize
and final direct refinement, first opt00 with host MC. Ensure actual
direct or grid objective derivatives, reference identity and nonfinite
failure handling. Then supported host-controlled CSA/LGA and resident
execution as appropriate using the common search strategy interfaces;
only promote modes after real device tests. Support dock/screen, reusable
API and ensemble where admitted, not every combination at once. For
AD4 screen group by matching receptor/map/type/box/precision/artifact
identity; no cross-profile grid cache hit or use of Vina reporting.
Preserve explicit unsupported errors until each combination is complete.
GPU request never uses CPU scoring fallback.

## A04 — Native map generation and performance

Import/upload validated maps first; then add native Rust CUDA map
generation with correct charge, directional H-bond, smoothing,
desolvation and receptor parameter semantics for the selected subset.
Compare every channel/node to the exact CPU model and imported AutoGrid
reference. If differences are model differences, version the approximate
model and document. Compare cold map construction and warm cache timing,
device memory and end-to-end repeated screening. Do not claim a native
generation backend from map upload alone.

## A05 — Acceptance

- Analytical pair/intra exclusion tests, map units/layout, component
  values, Cartesian and SE(3)/torsion finite differences, interpolation
  corners/cutoffs, invalid types/charges/metadata and score reference.
- Real device fixed starts for score-only/minimize, CPU vs CUDA terms
  and gradients, no pose change during score, deterministic per-request
  identity, strict work budgets and failure/timeout paths. Tests for
  unsupported chemistry and no device; no implicit downgrade.
- Matched work/time on pinned small fixtures and later independent
  AutoDock-GPU/AutoGrid validation (#31). Success, top-K, validity,
  calibration of the comparison protocol and all attempted tasks;
  don't compare raw energies across different scoring definitions.
  Compare MC + BFGS first, LGA/CSA only after common paths are ready;
  AD4-specific ADADELTA is conditional evidence, not required default.
- End-to-end explicit backend/precision, map/parameter/source hash and
  output artifact identity, grid cache/resource accounting, live test
  on assigned Blackwell. No claims of GPU generation, docking or full
  upstream parity until corresponding test passes.
- Preserve #40 fitting hold and no external AI adapter. Keep release
  scope to supported profile/modes; CPU build offline.

Order: A01 can start immediately; A02 after shared operation and ABI
contract; A03 then A04/A05. Reconcile #26 and historical references to
removed C++ kernels. No new kernel code or benchmark in this RFC.
