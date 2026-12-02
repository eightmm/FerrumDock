# Complete the traditional AD4 scoring path

Status: proposed FD-014.03 implementation plan (base 41b69f27).
Separate from the experimental element/feature-based FerrumDock score.
References: [AutoDock4](https://github.com/ccsb-scripps/AutoDock4),
[AutoGrid](https://github.com/ccsb-scripps/AutoGrid),
[AutoDock-GPU](https://github.com/ccsb-scripps/AutoDock-GPU),
[AD4 scoring publication](https://doi.org/10.1002/jcc.20634).

## 1. Scope and existing gaps

Keep traditional scoring faithful to its own upstream conventions. Use
the exact AD4 type registry and parameter file, partial-charge convention,
hydrogen/typing and torsion rules. RDKit/Meeko can prepare raw inputs under
a pinned compatibility policy; generic RDKit features or an element-only
classification must not replace AD4 types. Vina/Vinardo stay unchanged.

`fd-scoring/src/ad4.rs` is an analytic radial CPU pair reference. It has
typed partial charges, LJ, radial hydrogen bonding (angular factor 1),
electrostatics, desolvation and torsional reporting support. AutoGrid
smoothing, maps, full topology-dependent exclusions and unbound-state
corrections are explicitly outside its current contract. Its single hard
cutoff for all terms is a reference convention, not proof of upstream
AD4's exact cutoff behavior. Do not simply port this approximation and
call the result AutoDock-GPU compatible.

## 2. Freeze the upstream contract first

Pin exact AutoDock 4.2.6/AutoGrid and selected AutoDock-GPU revision,
parameter file hash, settings, preparation, charge assignment and map
geometry. Extract independent expected fixtures by running reference
executables or instrumented pinned upstream code, with license/provenance
recorded. Establish:
- Element -> AD4 label rules, donor/acceptor and hydrogen treatment,
  atom-pair LJ/H-bond parameters and angular treatment in each supported
  scoring path; no assumptions that every angular interaction is evaluated
  identically in all engines.
- Electrostatic/dielectric and desolvation formulas, charge factors,
  smoothing and term-specific ranges/cutoffs.
- Receptor affinity map(s), electrostatic and desolvation map
  normalization and ligand lookup/charge factors from actual upstream
  convention; grid coordinates, spacing, interpolation, boundaries.
- Intra-pair membership, bonded exclusions, 1-4 rules, torsional degrees,
  unbound/reference-state definition, internal vs reported binding score.
- Distinguish receptor-map generation, search objective, final reporting
  and any final refinement. Do not infer one from a total score alone.

Start with rigid standard receptors and ordinary supported flexible
ligands. State the actual support subset. Metal/pseudoatom/macrocycle,
ambiguous charge/protonation, water and covalent models require explicit
tested profile support or rejection. Do not silently fill missing charges.

## 3. Implementation increments

A4-1: CPU contract and reference maps. Keep the existing radial pair
reference available under an honest identity. Add independently validated
CPU AD4 map import and direct/intra reference where defined; parse complete
metadata and finite data with bounded sizes, exact shape/type/digest
validation. Prefer importing pinned AutoGrid maps as the first parity
milestone rather than simultaneously rewriting their generation. Validate
type/charge/mapping and map identity; explicit incompatible input errors.

A4-2: Molecular objective. Integrate with existing PreparedMolecule,
pose chart, scoring/profile dispatch, checked pair lists and derivative
projection; do not add a second geometry/search engine. Calculate and
report inter/intra/penalty/reference/torsion components distinctly. Gradient
must differentiate the exact evaluated interpolated/direct objective;
compare against finite differences and independent upstream fixtures.
Reject unsupported gradient operations instead of inventing derivatives.

A4-3: CUDA Rust evaluation. Reuse cuda-oxide grid/pose/batch/runtime
interfaces with an explicit AD4-specific map/parameter ABI. Do not
reinterpret XS probe IDs or reuse Vina weights. Implement map lookup,
charge-dependent contributions, intra evaluation, reduction and gradient
projection under the validated AD4 contract. Cache by profile, map digest,
charge/type policy, receptor, box/spacing, precision and kernel identity.
Keep independent CPU oracle and prior validated Vina/Vinardo behavior.
Run actual device tests, malformed input/bounds tests and source/PTX
provenance checks. No default change or fallback.

A4-4: Native AD4 grid generation. Extend the initial CPU FP64 separable `Ad4ReceptorGrid` (`crates/fd-scoring/src/ad4_grid.rs`, landed at `cccda79`) to an upstream-equivalent generator using pinned parameters and actual AutoGrid directional/smoothing conventions only after A4-1 map-based execution matches the reference. Compare per map/node and per atom against imported reference maps; measure build time and full workflow. Spatial binning/precision optimization is a separately measured change and may not alter interaction membership.

A4-5: Docking and screening evidence. Start with selected existing
BFGS/L-BFGS and fixed MC; compare to the selected Vina configuration
with the same inputs where scientifically compatible. Then, only after
the LGA path from #16 and AD4 gates pass, compare LGA + selected solver +
AD4 to LGA + AD4-specific ADADELTA. Tune ADADELTA only as a separate
documented experiment. Use actual AutoDock-GPU as a pinned external
comparison; FerrumDock's LGA-inspired policy is not assumed identical.
Do not compare raw energies across Vina/AD4 or equate differently named
search budgets. No factorial experiment.

## 4. Tests and promotion

Per atom: label, radius/parameters, charge, H/graph identity and
unsupported cases. Per pair: component values, smoothing, finite
derivatives and boundary cases. Per map: independent map identity,
charge factor, interpolation and derivative. Per complex: pair
membership, inter/intra/reference/torsion scores, coordinate frame,
actual local/global effort, failures and pose validity.
Run CPU, CUDA C++ (where an equivalent verified baseline exists) and
CUDA Rust comparisons; do not claim a missing C++ AD4 path exists.
Run representative held-out redocking and screening with pinned upstream
AutoDock-GPU and documented differences; compare top-1/top-k symmetry
RMSD, enrichment when applicable, validity, actual evaluations, full wall
time including map generation and preparation, memory and throughput.

No compatibility, speed or accuracy claim before the above evidence.
This work does not change traditional atom types or the Vina default,
nor does it define any FerrumDock-specific chemical atom notation.
