# Scorer-specific atom typing and compatibility

Status: proposed contract, not implementation. Companion to [PR #3](https://github.com/eightmm/FerrumDock/pull/3) and [chemistry and scoring](chemistry-and-scoring.md), [scoring extensions](scoring-extension-spec.md), [prepared input](prepared-input-spec.md). FD-001.04 and FD-003.04 still own the initial Vina contextual typing and molecular reference. FD-017 expands that work to raw preparation and named cross-engine profiles; FD-014 owns complete new empirical scorers and kernels.

## 1. Correctness boundary

A chemical element, generic donor/acceptor annotation, AutoDock prepared atom label, Vina XS type, GNINA/Smina unified type and a neural channel index are different namespaces. One atom can have independent assignments for different scorers. Neither a common radius table nor a generic H-bond feature list can replace scorer-specific parameters. A correct chemical feature can differ from a historical scoring convention. Preserve both; do not "correct" upstream behavior invisibly.

Proposed host-level responsibilities (not an implemented ABI):
- Chemical graph: stable atom IDs, atomic number/isotope, formal charge if known, bond orders, aromaticity, stereochemistry, retained/merged H state, selected protonation and source maps.
- Prepared AD view: original AD label, partial charge and method, preparation and hydrogen transformations, adjacency/mobility provenance.
- Profile descriptor: scorer/version/reference revision, accepted preparation and topology policy, typing scheme/version and parameter digests, supported elements/pseudoatoms/chemical states, requirements for charge and H, radius convention, pair eligibility/exclusions, cutoff/grid/reporting conventions, gradient support and precision.
- Typed atom view: stable atom ID, type namespace plus compact per-profile integer ID, parameter lookup ID, eligibility and scorer-specific flags, optional charge (required for AD4); diagnostic reason or explicit excluded site. Do not drop H needed for type assignment or output mapping.
- Assignment trace: source atom ID and record, chemical context and AD label, matched rule/template IDs or reference predicate, precedence, selected result, parameter lookup, transformations and warnings.
- Validated typed molecule: exactly one assignment or declared exclusion per input site for the selected scheme; complete mapping to compact device arrays, graph/mobility and parameter-table hashes. Disallow arbitrary enum discriminant casts between schemes.

Use the existing fd-chem/fd-scoring contracts and add typed structures only as implementation justifies. Validate once before CUDA packing; kernels consume versioned compact numerical arrays with checked bounds and no chemistry interpretation. A fixed topology/chemical state keeps types constant during ordinary torsion search. Changing state, preparation or profile invalidates dependent grids/pair tables; do not reuse old typed buffers.

## 2. Vina: two distinct topology profiles

For pinned Vina revision bb64e5e26b520569a86360d69248069b5e665b3f, inspect model.cpp (bond assignment and contextual typing), atom_constants.h (names, radii, predicates), parse_pdbqt.cpp (raw fields), potentials.h, conf_independent.cpp and vina.cpp. Source links in [R8](references.md#r8--autodock-vina-pair-terms). Implement and test the documented ordinary subset rather than guessing at unknown types.

The initial mapping in chemistry-and-scoring.md is authoritative for the draft. In particular:
- C and A: XS carbon polar/hydrophobic depends on the pinned bonded heteroatom predicate; aromaticity alone does not decide.
- N/NA and O/OA: the prepared acceptor label and presence of bonded HD jointly determine P/D/A/DA. Do not infer donor from element alone or generic RDKit HBD count.
- S/SA both map to ordinary S_P; SA does not make XS sulfur an acceptor. H/HD are retained in the chemical/typing context but excluded from ordinary XS pair sites.
- Halogens, P, Si, At and supported generic metals use their exact profile-defined entries; case-sensitive labels matter (NA is not Na). Met_D is a potential convention, not proof of valid metal chemistry.
- Reject extended glue/hydration/alias/special chemistry outside the declared subset. A registry entry does not establish molecular support.

Keep strict-authoritative graph assignment (prepared PDBQT + graph) distinct from a separately named pinned Vina-inferred compatibility mode, since Vina can derive bonds from geometry/type and mobility rather than using the authoritative sidecar. Even identical PDBQT bytes may not establish identical adjacency and XS types if these policies differ. Implement the reference inference rule only after tracing the exact pinned logic, including bond mobility and excluded pairs; record inferred edges and disagreements. In authoritative mode, do not silently replace graph edges with inferred ones. In inferred mode, do not claim known bond orders or aromaticity from guessed adjacency. If an upstream mismatch is due to topology policy, surface that difference, not a generic score correction.

## 3. AD assignment and optional data-driven rules

Use the pinned chemistry backend's actual AD preparation as the first producer, not a new unvalidated SMARTS engine. Meeko uses SMARTS parameter rules on RDKit molecules and supports overrides; actual default rule order, target index semantics, merge types and parameter artifacts must be pinned and tested. Obtain the labels, graph and charge/torsion provenance from the same preparation run. Never assume two tools' acceptor logic is identical.

For an optional native/custom profile define a versioned rule manifest containing scheme/parameter version, toolkit and aromaticity/sanitization policy, explicit rule order or priority and tie behavior, SMARTS query, target query atom indices (explicit index base), assigned type, allowed role/state, required context and rule IDs. Match on the full prepared graph, not isolated element/atom name. Choose an explicit conflict policy (e.g. ordered override when reproducing a specific reference; otherwise reject conflicting equal-priority assignments). Detect unmatched required atoms, invalid SMARTS/target indices, unknown types, duplicate or ambiguous rules, unsupported property states. Trace all matching rules and winner. Rule/table change requires new profile digest and compatibility fixtures. Do not introduce user-provided executable Python or native code in parameter config. Full native SMARTS matching/aromaticity is optional, not required for Vina or CUDA feasibility.

## 4. Additional profile contracts

| Profile | What to pin and validate | Explicit exclusions |
| --- | --- | --- |
| Vina ordinary | AD preparation plus XS mapping, XS radii and flags, five pair terms, exclusions, interpolation/cutoff and conformational reporting | No explicit Coulomb term in default five pair terms; preserve charge provenance anyway |
| Vinardo | Separate published/reference parameters, radius table, active terms/weights, type predicates, reporting correction and grid semantics | Not "Vina with different weights"; do not assume identical atom radii |
| AD4 | AD namespace, per-type parameter library/version, charge method, H merge, electrostatics/desolvation/van der Waals and H-bond rules, internal exclusions, torsional/reporting and map format | No XS-radius substitution; AD4 score not inferred from Vina energy |
| GNINA/Smina empirical | Exact revision and selected scoring mode, unified atom types and typing rules, weights, radii, internal and reporting behavior | GNINA CNN is deferred; no claim all empirical modes or neural channels match Vina |
| Custom empirical | Named independently validated graph requirements, rules/params, objective/gradient and reporting; supported term composition or native kernel specialization | Custom parameters cannot keep an unchanged upstream-compatibility label |

A profile must support requested role (search/gradient/refinement/rescore), not just a known name. Full scorer support requires CPU and CUDA parity under its own parameters and objective, not typing alone. If a separate AD4 map path uses charge or type maps, cache identity must include exact maps and grid generation settings. No arbitrary score sum or cross-profile affinity equivalence. Support for Vina before optional profiles is the primary goal.

## 5. Differential oracle and golden fixtures

Separate preparation agreement from scorer agreement. Use identical raw inputs and pinned preparation policies to assess graph, atom label and state differences. For numerical parity, compare the exact same prepared coordinates, graph policy, scoring parameters and box. Pin upstream binaries/build hashes and source revisions; upstream executables may need a small diagnostic build/patch that emits internal type and pair data (record the patch; do not distribute unlicensed code). Treat an oracle generated by FerrumDock as a regression snapshot, not an independent reference.

Compare by stable atom map, not sorted type histograms:
1. Original chemical graph and retained atom map, charges, H state and AD labels.
2. Actual upstream inferred adjacency (if applicable), XS/unified type, radius/parameter ID, per-atom flags and exclusions; record unmatched/mismatched sites and reasons.
3. Inter/intra pair membership, effective torsion count, isolated unweighted and weighted terms at representative distances including nonsmooth boundaries.
4. Molecular direct objective, Cartesian/pose derivatives (finite differences away from kinks), grid interpolation and gradient, boundary policy, reported-score/reference correction in score-only versus docking modes.
5. CPU/device parity for identical typed arrays; only after that compare end-to-end docking quality and runtime at controlled budgets.

Golden chemistry categories: alcohol/ether, amide and sulfonamide, protonated and neutral amines, pyridine/pyrrole, imidazole/HIS tautomers, carboxylate, phenol, aromatic carbon bonded to heteroatom, halogens, S/SA, retained HD vs merged H, supported metals under explicitly chosen profile, rigid rings and torsion trees, malformed and unsupported pseudoatoms. Include ligand and receptor fixtures, deliberately shuffled atom order and unknown hydrogen/graph state. Expected type labels must come from the pinned reference or independently reviewed calculation; do not blindly encode intuitive HBA/HBD expectations. Use separate fixtures for graph and upstream inferred disagreements.

Discrete assignments, required properties, atom maps and parameter IDs require exact agreement within the declared compatibility subset; explicit incompatible cases are not averaged away. Numerical tolerances must be predeclared for each comparison precision and term, derived from reproducible reference/error-sensitivity analysis. Report count/denominator, rejected/unsupported cases, per-class failure and max/quantile error; never hide unsupported inputs to inflate agreement. A passing pair test is not proof of molecular score parity. Raw preparation coverage and scientific docking success are separate measures.

Proposed diagnostics (not current CLI): inspect-types --profile PROFILE, compare-types --reference RUN, score-components, validate-profile. Machine-readable output includes input/state/profile IDs, mapping, per-atom trace, expected/actual values, discrepancy class and tool hashes. Use existing CLI conventions and capability discovery. No implicit profile fallback.

## 6. Implementation sequence and completion

FD-017.01 typed view and diagnostics after FD-001.04; FD-017.02 pinned AD producer and optional rule contract after ligand adapter; FD-017.03 independent reference dumps and Vina connectivity parity after FD-003.04; FD-017.04 separate alternative profile parameterization with FD-014; FD-017.05 raw/prepared corpus; FD-017.06 compatibility report and diagnostics before raw dock integration; FD-017.07 custom/native packing/cache validation. Do not begin neural integration or full independent chemistry toolkit here. The PR adds no executable implementation or validation result.

References: pinned Vina and GNINA sources in [references.md](references.md), [Meeko SMARTS and H merge documentation](https://apidocmeeko.readthedocs.io/en/latest/lig_prep_advanced.html), [Vinardo publication](https://doi.org/10.1371/journal.pone.0155183), [AutoDock Vina scoring documentation](https://autodock-vina.readthedocs.io/en/latest/). Verify exact parameter tables and license/notice obligations before code/data import. No external source or tables are copied into this proposal.
