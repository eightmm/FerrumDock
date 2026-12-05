# Complete the traditional AD4 scoring path

## Imported AutoGrid receptor maps

`ferrumdock score-complex --ad4-maps /path/to/receptor --ligand ligand.fdmol`
loads `receptor.<AD-type>.map` for every prepared ligand atom type, plus
`receptor.e.map` and `receptor.d.map`. These maps supply the receptor
potential. The CLI verifies the six header declarations across channels,
checks coverage, hashes each consumed file and reports the recorded
macromolecule name. Input files carry the supplied map author's parameter
choices, including any smoothing. Header identity is supplied by the map author.

The CPU FP64 pose evaluator sums `affinity[type] + q * e + abs(q) * d`
at each ligand atom, including retained hydrogens. It evaluates variable
ligand pairs with the existing analytic AD4 model. Energy, box penalty and
intermolecular-plus-torsional reporting stay separate. The optional smaller
`--center` / `--size` box must lie within the map lattice. Any posed atom
outside that lattice yields an error. The library exposes Cartesian and
pose-chart derivatives through `Ad4ImportedMapPoseEvaluator`. Synthetic
trilinear fields verify interpolation, charge weighting and analytical gradients.

### Independent map interpolation check

Three fixed 1IEP ligand translations were scored with classic AutoDock 4.2.6
(Debian 4.2.6-9, executable SHA-256
`51b43b296217e958cfb59be0b3f2190a0ba25fe929e69d9391da18ef91493c3d`).
The ligand and eight maps came from AutoDock-Vina commit
`bb64e5e26b520569a86360d69248069b5e665b3f`,
`example/basic_docking/solution`. The test checks SHA-256 for all nine
upstream files. AutoDock used `epdb` at the input coordinates, ligand
types A, C, HD, N, NA and OA, the matching affinity maps, and the supplied
electrostatic and desolvation maps. The two translated inputs add the
listed offset to every atom and retain PDBQT precision.

| Offset in Å | FerrumDock intermolecular (kcal/mol) | AutoDock4 epdb (kcal/mol) |
| --- | ---: | ---: |
| −0.571, 0.110, −0.307 | −11.75809640 | −11.7581 |
| 0, 0, 0 | −16.46003986 | −16.4600 |
| 0.311, −0.137, 0.479 | −14.08419286 | −14.0842 |

With `FD_AD4_1IEP_SOLUTION` set to the local upstream fixture directory, run
`cargo test --locked --offline -p fd-chem --test imported_autogrid_reference -- --ignored`.
The comparison covers the raw intermolecular map sum. Vina 1.2.7's AD4
score-only implementation softens positive channel energies with a scale of
1000 kcal/mol. High-energy clashes can consequently produce a different
intermolecular value in that executable.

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
