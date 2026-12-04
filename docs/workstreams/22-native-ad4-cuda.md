# WS22 — AD4 end-to-end CUDA support

Status: proposed implementation contract. Baseline 6d4ee052. Extend the
existing #26 / FD-014.03 and docs/ad4-scoring-parity.md, not a competing
force field. #45 retires external AI rescoring. Use the common native
operation contract in WS21. Keep Vina and Vinardo behavior unchanged.
Fixed upstream/reference parameters only; no data fitting.

## Current code and gap

fd-scoring/ad4.rs implements analytic pair components and gradients;
ad4_grid.rs builds a CPU FP64 separable receptor grid; ad4_map.rs reads
strict AutoGrid maps. score-complex --scoring ad4 is CPU only.
dock.rs::ScoringKind and fd-cuda/grid.rs::CudaScoringProfile have only
Vina/Vinardo. AD4 in dock/screen and CUDA is explicitly unsupported.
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
