# Chemistry, atom typing, parsing, and scoring contract

Status: implementation specification with a deliberately small implemented subset. Updated 2026-12-02.

**A fast scorer is useful only when the parser and chemical representation supply the intended atoms, types, topology, and parameters.** This document defines that path explicitly. It is the detailed input/scoring companion to [architecture.md](architecture.md).

원자 좌표를 읽는 것, 화학적으로 올바른 분자를 준비하는 것, Vina atom type을 부여하는 것, 실제 도킹 에너지를 계산하는 것은 서로 다른 단계다. 현재 구현한 부분과 이후 구현해야 할 부분을 아래에서 구분한다.

The proposed complete-molecule schema, atom maps and structural parser state
machine are in [prepared-input-spec.md](prepared-input-spec.md). Molecular pose
derivatives are in [search-and-pose-spec.md](search-and-pose-spec.md); additional
scorer boundaries are in [scoring-extension-spec.md](scoring-extension-spec.md).

## 1. Implementation boundary

| Layer | Current behavior | Still required before molecular docking |
| --- | --- | --- |
| Raw record and document | Strict atom records; rigid-receptor and single-ligand tree parsing | Multi-model, flexible-receptor and macrocycle support (rejected today) |
| Type registry | Separate registries; section 4 table applied to a declared graph; synthetic golden fixtures | Compatibility comparison with the pinned upstream executable |
| Molecular graph | `fdmol-v1` authoritative graph, provenance, torsion tree checks, 1–2/1–3/1–4 sets, rigid fragments | Pose transforms; fixed-distance and receptor/ligand interaction lists |
| Pair calculation | Five analytic Vina-style pair terms and Cartesian derivatives | Molecular pair construction, grids, intramolecular terms, corrections |
| Search objective | No molecular docking objective | Intermolecular + intramolecular + boundary/constraint accounting |
| Reported score | Pair contribution only | Reference-state convention and conformational correction |
| GPU representation | Design only | Validated typed arrays, grid buffers, kernels, and synchronization |

A parsed `ATOM` line is not a `PreparedMolecule`. A valid pair score is not a binding affinity. A recognized atom label is not proof that the whole molecule is supported. The CLI must keep these distinctions visible.

`fd_chem::parse_atom_record(&str)` returns a `RawPdbqtAtom` containing record kind, serial, the original four-column atom name, Cartesian position, partial charge, raw AD4 token, parsed AD4 enum, and the original record text. The input is ASCII and the required numerical fields are finite. `XsAtomType` provides explicit radius/interaction metadata and conversion to an explicitly selected pair-scoring site; the caller selecting an XS type does not establish that chemical typing was performed. There is intentionally no atom-label-only AD4-to-XS resolver; `assign_xs_types` requires a declared graph and hydrogen policy.

The implemented prepared-label subset is `C`, `A`, `N`, `O`, `P`, `S`, `H`, `F`, `I`, `NA`, `OA`, `SA`, `HD`, `Mg`, `Mn`, `Zn`, `Ca`, `Fe`, `Cl`, `Br`, `Si`, and `At`. Macrocycle/water pseudoatoms and additional aliases or metals are rejected rather than approximated. The registry contains 19 XS categories.

The CLI exposes this limited scope directly:

```bash
cargo run -p fd-cli -- atom-types
cargo run -p fd-cli -- inspect-pdbqt path/to/prepared.pdbqt
cargo run -p fd-cli -- inspect-prepared path/to/molecule.fdmol
cargo run -p fd-cli -- score-pair --distance 3.4 --xs-a N_D --xs-b O_A
```

`inspect-pdbqt` inspects atom records and rejects duplicate serials and unsupported `MODEL/ENDMDL` containers. It does not validate a complete torsion tree or create a prepared molecular graph; `inspect-prepared` does, for the profile in section 3. `score-pair` with explicit XS types obtains the radii/flags from the registry; it does not infer types from an input molecule. Explicit XS selection and manual radius/feature flags are mutually exclusive.

## 2. Data flow and invariants

```mermaid
flowchart TD
    RAW["Raw structure records"] --> PARSED["Syntax and field validation"]
    PARSED --> PREP["Prepared topology and atom mapping"]
    POLICY["Preparation and typing policy"] --> PREP
    PREP --> TYPED["Normalized molecule and scorer types"]
    TYPED --> CPU["CPU objective and gradient reference"]
    TYPED --> GPU["GPU arrays and receptor grids"]
    CPU --> CHECK["Numerical compatibility checks"]
    GPU --> CHECK
    CHECK --> SEARCH["Search objective"]
    SEARCH --> REPORT["Poses and named reported scores"]
```

Each boundary retains the input atom identity and a reversible mapping to output records. An internal array index, PDBQT serial number, atom name, and residue identifier are different identifiers. Serial numbers need not be contiguous. An importer must detect duplicates where uniqueness is required; it must not silently use `serial - 1` as an array index.

The normalized representation should carry:

- Coordinates in angstroms; element identity; isotope if known; original record identity.
- Bond endpoints and bond-order/aromaticity information from a declared source.
- Formal charge and partial charge as separate quantities with separate provenance.
- Explicit/implicit hydrogen policy and the retained hydrogen-to-parent relationships.
- Prepared atom labels, normalized scorer-specific types, and typing-policy version.
- Rigid fragments, torsion axes, moving subtrees, and bond mobility.
- Scorer-specific interaction/exclusion lists and any preparation warnings.
- Input hash, preparation tool/version/options, and atom-index maps.

Unknown information stays unknown until an explicitly selected preparation procedure supplies it. Missing formal charge does not imply neutral formal charge. A missing partial charge does not imply zero. Coordinates cannot reliably determine protonation or aromaticity on their own.

## 3. Input format policy

| Input | What it can supply | Initial policy |
| --- | --- | --- |
| Prepared PDBQT | Coordinates, prepared AD4 atom labels, partial charge, and torsion-related records | First empirical compatibility path; parse strictly and preserve provenance |
| Prepared SDF/MOL | Explicit atom/bond records, bond orders, formal charges/isotopes where encoded | Planned graph-authoritative input; requires an explicit preparation/typing adapter |
| PDB/mmCIF receptor | Coordinates and structural identifiers; chemical detail depends on record/context | Planned externally prepared receptor path; define altloc, model, residue, water, and ion policies |
| Raw ligand PDB | Coordinates/identifiers with potentially incomplete connectivity/chemistry | Not an automatic chemically authoritative ligand input |

“Graph-authoritative” means that supplied bond records take precedence over geometric guesses; it does not mean an arbitrary SDF already has correct protonation, stereochemistry, or partial charges. Record and validate those decisions. Do not override declared connectivity merely because a distance-based heuristic disagrees without reporting the discrepancy.

For PDBQT, `ROOT`, `BRANCH`, and `TORSDOF` are essential preparation metadata but do not contain a complete bond-order graph. Reconstructing additional bonds by the pinned upstream distance/type procedure is a possible compatibility path, not an invisible universal chemistry algorithm. An alternative is to retain an authoritative prepared graph alongside PDBQT and verify the atom map. That choice must be declared in the input contract and benchmark manifest. Meeko's PDBQT output can preserve SMILES and index-mapping remarks for export; those remarks must not be discarded if the chosen preparation/export path depends on them [R9](references.md#r9--meeko-preparation-and-export).

Record-level acceptance is not PDBQT import support. `parse_receptor_pdbqt` and `parse_ligand_pdbqt` implement the whole-document profile below; `MODEL/ENDMDL` and flex-residue records are rejected.

### Implemented prepared-input profile (`fdmol-v1`)

A `PreparedMolecule` pairs one PDBQT with a strict line-based manifest. The grammar is documented in `crates/fd-chem/src/manifest.rs` and [fixtures/README.md](../fixtures/README.md). The manifest declares provenance (schema, molecule ID, role, units, preparation tool/version/options, typing policy, hydrogen policy, bond source), optional per-serial formal charge, isotope and retained hydrogen parent, and covalent bonds with order, aromaticity and rotatability. The SHA-256 of the raw PDBQT bytes is always stored and verified when declared.

- Receptor documents accept `ATOM`, `HETATM`, `TER`, `REMARK` and blank lines. Ligands accept one `ROOT`, nested `BRANCH` blocks, one `TORSDOF` after the tree (only `REMARK`/blank may follow), atoms and `REMARK`; `TER` is rejected. A branch parent must be an earlier atom directly in the enclosing block, and the child a direct atom of its own block. Remarks are retained verbatim but not interpreted.
- Atom order is the input order. Serials are mapped explicitly and need not be contiguous or increasing.
- Unknown bonds or an unknown hydrogen state may be declared, but no `PreparedMolecule` is produced: typing returns `NeedsConnectivity` or `NeedsHydrogenState`. `bond` lines with `bond_source unknown` are contradictory.
- Rotatable bonds and `BRANCH` edges correspond one to one. A rotatable bond must be a non-aromatic single bond; receptors may have none. Bond order `aromatic` requires `aromatic=true`.
- Removing a branch bond must separate the child from the parent, otherwise `UnsupportedCyclicTorsion`. The remaining child component must equal the declared PDBQT subtree. A ligand graph must be connected; receptors need not be.
- Every `H`/`HD` has exactly one bond, to a non-hydrogen atom. `united-nonpolar-polar-retained` rejects carbon-bound hydrogen. A declared retained parent must match the bond. Under `explicit-all`, completeness is the preparer's claim: valence, protonation and aromaticity are not checked.
- `reported_torsdof` is absent (not zero) for a receptor.
- Output includes 1–2/1–3/1–4 pairs by shortest bond path, and rigid-fragment IDs (components after removing rotatable bonds). **These are not the complete intramolecular exclusion list**: FD-003 must still derive fixed-distance pairs, including those involving torsion-axis atoms across fragments.

### PDBQT atom-record fields

Columns below are 1-based, inclusive, and follow the pinned AutoDock Vina parser [R8](references.md#r8--autodock-vina-pair-terms).

| Field | Columns | Interpretation |
| --- | --- | --- |
| Record kind | 1–6 | `ATOM` or `HETATM` |
| Atom serial | 7–11 | External record identity |
| Atom name | 13–16 | Label, not an unambiguous element |
| `x`, `y`, `z` | 31–38, 39–46, 47–54 | Cartesian coordinates in angstroms |
| Partial charge | 69–76 | Prepared partial charge in units of elementary charge |
| AD4 atom type | Starts at 78, through end of record | Prepared type token, distinct from the atom name |

Parsing uses fixed field positions, not an unrestricted whitespace split. A line must be long enough for the required fields. Numeric fields must parse completely and be finite. Recognized tokens are explicit and case-sensitive. Unknown/unsupported labels must name the offending token and input location instead of becoming carbon, a generic metal, or a zero-radius site.

Ordinary supported type tokens are one or two characters, but the trailing field must be read and validated in full. The pinned upstream helper extends the requested type field to the end of the line. Truncating it to two characters could turn an unsupported extended label into another accepted token. Longer labels and extra trailing tokens must be rejected explicitly under the bootstrap profile.

The initial strict charge policy intentionally differs from upstream Vina's parser: Vina permits a blank charge field and substitutes zero, whereas FerrumDock rejects missing charge in its prepared-record path. This avoids losing preparation information and must be disclosed in compatibility documentation. Requiring a charge field does not mean the five default Vina pair terms use it.

Atom name `CA` may identify a protein alpha carbon; it cannot safely be interpreted as calcium by name alone. AD4 `NA` denotes a prepared nitrogen acceptor type, not sodium. Keep raw token, normalized element, and scorer type separate.

### Errors and unsupported chemistry

Reject or explicitly defer unsupported atomic labels, malformed structural records, ambiguous atom maps, missing required chemistry, invalid bond indices, inconsistent torsion trees, nonfinite coordinates/charges, and cyclic constraints not covered by the current model. An importer should report multiple preparation diagnostics when possible, but must not partially score a molecule after silently dropping unsupported atoms.

Multiple models, alternate locations, ions/metals, waters, covalent attachment, macrocycles, and flexible receptor residues need explicit support policies. Macrocycle pseudoatom labels and specialized metal treatments cannot be enabled merely by extending an enum.

## 4. Atom type is not element identity

Keep four concepts distinct:

| Concept | Example | Purpose |
| --- | --- | --- |
| Element | Carbon, nitrogen, chlorine | Chemical identity and validation |
| Prepared AD4 label | `C`, `A`, `N`, `NA`, `OA`, `HD` | Preparation/scoring compatibility input |
| Vina/XS type | `C_H`, `C_P`, `N_D`, `N_A`, `N_DA` | Radius and interaction behavior in a Vina-style scorer |
| Future model feature | Element embedding, formal charge, graph features | Model-specific input schema, independently versioned |

The AD4-to-XS mapping is not always a lookup by label. In the pinned Vina implementation, it uses bonded-neighbor information [R8](references.md#r8--autodock-vina-pair-terms).

| Prepared class | Additional information | Vina/XS consequence |
| --- | --- | --- |
| `C` / `A` | Whether it is bonded to a heteroatom under the reference rule | `C_H` or `C_P`; aromatic carbon label alone does not decide hydrophobicity |
| Nitrogen / oxygen | Acceptor label plus whether a donor hydrogen `HD` is bonded | Polar, donor, acceptor, or donor-and-acceptor type |
| `NA` / `OA` | Acceptor state provided by preparation | Acceptor-capable XS type; donor capability still needs its separate rule |
| `S` / `SA` | Reference sulfur mapping | `S_P`; `SA` is not automatically a Vina XS acceptor |
| `H` / `HD` | Retained hydrogen connectivity and preparation policy | Needed for chemistry/typing; excluded from the ordinary XS pair-scoring atom set |
| `F`, `Cl`, `Br`, `I` | Valid element/type mapping | Corresponding hydrophobic halogen XS type |
| `Si`, `At` | Reference category parameters | Separate XS categories, not automatically hydrophobic |
| Supported metals | Explicit registered type and chosen model | Reference `Met_D` mapping where supported; this is not general metal-coordination chemistry |

For the initial ordinary-atom profile, implement the contextual assignment with
the following explicit table after validating the complete prepared adjacency
and retained hydrogen state. This table is a specification; the current
`fd_chem::assign_xs_types` implements it as profile `vina-xs-bb64e5e-v1`.
Here a heteroatom is any element other than C and H, including registered
metals. Agreement with the pinned upstream executable has not been tested.

| Raw AD label | Context condition | Assigned XS type |
| --- | --- | --- |
| `C`, `A` | At least one bonded heteroatom under the pinned reference predicate | `C_P` |
| `C`, `A` | No such bonded heteroatom | `C_H` |
| `N` | Bonded `HD` present / absent | `N_D` / `N_P` |
| `NA` | Bonded `HD` present / absent | `N_DA` / `N_A` |
| `O` | Bonded `HD` present / absent | `O_D` / `O_P` |
| `OA` | Bonded `HD` present / absent | `O_DA` / `O_A` |
| `S`, `SA` | Ordinary sulfur profile | `S_P` |
| `P` | Ordinary phosphorus profile | `P_P` |
| `F`, `Cl`, `Br`, `I` | Registered ordinary label | `F_H`, `Cl_H`, `Br_H`, `I_H`, respectively |
| `Si`, `At` | Registered ordinary label | `Si`, `At`, respectively |
| `Mg`, `Mn`, `Zn`, `Ca`, `Fe` | Registered generic metal profile | `Met_D` |
| `H`, `HD` | Preserve for typing and identity | No ordinary XS pair site |

If adjacency or the prepared hydrogen state is unknown, the typing API
returns an explicit `NeedsConnectivity`/`NeedsHydrogenState` error. An empty
unknown neighbor list must not be treated as a complete list with no donor or
heteroatom neighbors. Keep that failure separate from an unsupported raw label.
Use the pinned source's heteroatom predicate and golden fixtures; a new chemical
perception rule belongs to a separately named typing profile.

Do not drop hydrogens before donor typing or lose their mapping when excluding them from a scoring array. Prepared input may already use a united-atom convention for nonpolar hydrogens; document that convention rather than regenerating or deleting atoms silently. For example, Meeko's default merge policy merges type `H` into its parent, including charge handling, while retaining donor type `HD`; this does not mean “remove all element H atoms.” Pin the preparation options instead of depending on an undocumented default [R9](references.md#r9--meeko-preparation-and-export).

The reference XS radii are not AD4 Lennard-Jones parameters and are not universal van der Waals radii:

| XS element family | Radius (Å) |
| --- | ---: |
| C | 1.9 |
| N | 1.8 |
| O | 1.7 |
| S | 2.0 |
| P | 2.1 |
| F | 1.5 |
| Cl | 1.8 |
| Br | 2.0 |
| I | 2.2 |
| Si | 2.2 |
| At | 2.3 |
| Reference `Met_D` | 1.2 |

This is a reference parameter table, not a promise that every family can already be imported. The current registry and its rejected-label tests define the implemented subset. Adding a recognized label must also define typing, pair behavior, preparation expectations, and golden fixtures.

Donor/acceptor compatibility is symmetric between the two atoms: one must be donor-capable and the other acceptor-capable. A donor–donor pair is not automatically a hydrogen bond. The hydrophobic pair term requires both atoms to be hydrophobic under the declared typing rule.

## 5. Implemented pair calculation

Let `r = ||x_i - x_j||`, and let `d = r - R_i - R_j` be surface distance. The bootstrap computes these five terms using the default weights of the pinned Vina source [R8](references.md#r8--autodock-vina-pair-terms):

| Term | Unweighted definition | Weight |
| --- | --- | ---: |
| Gaussian 1 | `exp(-(d / 0.5)^2)` | -0.035579 |
| Gaussian 2 | `exp(-((d - 3) / 2)^2)` | -0.005156 |
| Repulsion | `d^2` for `d < 0`; otherwise `0` | 0.840245 |
| Hydrophobic | `1` for `d <= 0.5`; `1.5-d` for `0.5 < d < 1.5`; otherwise `0` | -0.035069 |
| Hydrogen bond | `1` for `d <= -0.7`; `-d/0.7` for `-0.7 < d < 0`; otherwise `0` | -0.587439 |

Hydrophobic and hydrogen-bond terms are enabled only for compatible types. The weighted sum is a pair energy contribution in kcal/mol. These default terms do not contain an explicit partial-charge Coulomb term; charges are still retained for provenance and future alternative scoring functions. An AD4 scorer requires its own typed parameters, electrostatic/desolvation terms, and validation; renaming the Vina scorer does not implement AD4.

### Derivatives and singularities

For a radial interaction away from its piecewise boundaries:

`gradient_i = (dE/dr) × (x_i - x_j) / r`, and `gradient_j = -gradient_i`.

These outputs are derivatives of energy, not forces. Forces have the opposite sign. Cartesian gradient units are kcal/(mol·Å). A zero center distance has no unique radial Cartesian direction and is rejected by the pair reference. If a future production objective regularizes this case, the energy and derivative must be changed together and the policy named.

The bootstrap uses a hard center-distance cutoff: `r >= 8 Å` gives zero energy and derivative. That cutoff is generally discontinuous; it is not a smooth switching function. At exact hydrophobic/hydrogen-bond kinks, the implementation chooses the adjacent plateau's zero derivative. Test branches and boundary values separately; do not claim finite-difference agreement at a point with no unique derivative.

Default weights, unit conventions, cutoff, and kink policies are part of a scorer version. Custom weights or a smoothed cutoff must be recorded rather than silently treated as unchanged Vina behavior.

## 6. From pair energies to a molecular objective

Construct explicit interaction lists from prepared chemistry and mobility. Intermolecular and intramolecular pairs need different membership rules. Avoid duplicate pairs and self-pairs; a ligand internal pair should be counted once.

For the pinned Vina reference, intramolecular exclusions include atoms separated by up to three bonds (the conventional 1–2, 1–3, and 1–4 pairs), along with pairs treated as fixed-distance by its mobility model [R8](references.md#r8--autodock-vina-pair-terms). Do not replace this with another force field's 1–4 scaling convention or derive exclusions from the torsion branch list alone. Branch/root structure and the chemical bond graph play different roles.

Use a conceptual search objective such as:

`E_search(q) = E_receptor–ligand(q) + E_ligand_internal(q) + E_box(q) + E_constraints(q)`.

This is an accounting decomposition, not an implemented formula or a universal upstream identity. The actual scorer must name every term, its pair set, and its derivative. Internal constant terms may be omitted from a search only when their effect on reporting and reference-state subtraction remains explicit.

The reported affinity-style quantity must be separately defined. In the pinned Vina reporting path, intermolecular and intramolecular contributions are combined with subtraction of an intramolecular reference before the conformation-independent transformation. Docking and score-only modes do not necessarily choose that reference identically. Therefore `sum(all pair energies)` must not be labeled `Vina affinity`.

For the pinned Vina scoring profile, the reporting form is:

`E_reported = (E_inter + E_intra - E_intra_reference) / (1 + w_rot × N_eff)`.

The default user-facing torsional weight is `w_rot = 0.05846`. `N_eff` is the reference implementation's topology/mobility-derived effective torsion quantity. It is not automatically the PDBQT `TORSDOF` field, the count of `BRANCH` records, the number of single bonds, or the pose dimension. The pinned implementation's `num_tors` derives from heavy-atom rotational-neighbor contributions. Reproduce its exact rule and test it, rather than substituting a count with a similar name [R8](references.md#r8--autodock-vina-pair-terms).

More precisely, `conf_independent_inputs` accumulates `0.5 × atom_rotors(i)` for each heavy atom `i`. `atom_rotors(i)` counts bonded neighbors `j` when that bond is marked rotatable, `j` is not hydrogen, and `j` has more than one bonded heavy atom. There is no additional “own heavy degree > 1” condition on `i` in that rule. Half contributions are therefore possible; replacing it with a single integer count of bonds whose two endpoints both have heavy degree greater than one changes the reference definition.

The docking reporting path uses an intramolecular reference from the selected best pose; score-only uses the current pose's intramolecular reference. Preserve this mode-specific choice when comparing scores. The Vina conformational correction is not the additive expression `E + 0.05846 × torsions`. AD4's separate torsional term and raw `TORSDOF` handling require a different profile.

Keep three fields distinct in prepared/run data: `active_torsion_count` for pose updates, `reported_torsdof` from the input, and `vina_effective_torsions` for this reporting profile. A full parser should validate `TORSDOF` syntax/range; a mismatch with the number of branches is not, by itself, proof of a malformed molecule.

`active_torsion_count`, `reported_torsdof` and `vina_effective_torsions` are computed during preparation. `fd_scoring::report_score` implements the transformation with score-only and docking references. Its score-only form has been compared with stored Vina 1.2.7 totals at four crystal poses only ([comparison](compatibility-and-validation.md#9-fd-00304-stored-vina-reference-comparison)); the docking reference has no upstream comparison.

For extension, keep at least these named outputs separable: intermolecular energy, intramolecular energy, intramolecular reference, boundary/constraint penalties, conformational correction, final reported score, and its ranking direction. AI affinity or pose probability will use additional named fields later; no arbitrary sum with empirical energy is implied.

## 7. Grid calculation and its derivative

For a rigid receptor, a Vina-style receptor grid can store the interaction energy for each supported probe XS type at each grid point. Grid cache identity must include receptor content, typing/preparation version, scorer/weights/cutoff, box, spacing, and precision. A cached grid from another scorer or receptor is invalid even if its shape matches.

For cell coordinates `u,v,w` in `[0,1]`, define `b_0(t)=1-t`, `b_1(t)=t`. Trilinear interpolation is:

`E(u,v,w) = Σ[a,b,c∈{0,1}] b_a(u) b_b(v) b_c(w) G[i+a,j+b,k+c]`.

Its Cartesian derivative must differentiate that same expression, with spacing factors:

`∂E/∂x = (1/h_x) Σ[a,b,c] b'_a(u) b_b(v) b_c(w) G[i+a,j+b,k+c]`.

The `y`/`z` expressions are analogous. Evaluate energy and derivative from the same corner values and index convention. Interpolating separately precomputed analytic gradient samples generally does not equal the exact derivative of the trilinearly interpolated energy; it is a distinct approximation requiring its own validation.

At cell faces and box boundaries, define cell ownership/clamping and one-sided behavior. An out-of-grid coordinate must follow a documented boundary penalty/rejection policy with a consistent derivative. Returning zero outside the grid would silently reward escape from the search region.

Keep direct analytic scoring as a reference. Grid-resolution error, interpolation nondifferentiability, FP32 roundoff, and optimizer convergence are different effects and should be measured separately. A grid refinement stage and a direct final refinement stage may optimize different approximations; record which produced each score.

## 8. Parameter gradients and GPU arrays

With pose parameters `q` and Cartesian mapping `X = f(q)`, use `g_q = J(q)^T g_X`. Translation components sum the relevant Cartesian gradients. Rotation and torsion components use the declared axes, centers, and moving atoms. Their units differ from Cartesian components: angle derivatives are kcal/(mol·rad), while translations remain kcal/(mol·Å).

Rigid orientation uses a unit quaternion for storage and a three-dimensional tangent increment; torsion angles are periodic. Finite differences must apply the same retraction/wrapping as the optimizer. A flat Cartesian gradient buffer cannot be passed directly to a pose-parameter optimizer.

Proposed device arrays should preserve a checked host-side schema: coordinates, compact element/type IDs, optional charges, original atom map, ligand offsets, rigid-fragment/torsion data, pair/exclusion lists, grid handles, and per-pose workspace. Scorer-specific arrays may omit unused fields for computation, but must not erase their host provenance. Store the type-registry/scorer version in the execution manifest.

Kernel launch validation should reject mismatched type-registry IDs, atom counts, offsets, devices, strides, precision, or grid keys. A future external model adapter derives its own feature schema from the normalized molecule; it must not reinterpret an XS type ID as an arbitrary element embedding index.

## 9. Golden fixtures and completion gates

Fixtures should be small, authored or redistributable, and include expected intermediate representations rather than only a final score.

| Fixture group | Required cases |
| --- | --- |
| Raw PDBQT records | Both record kinds; noncontiguous serials; negative/positive charge; exact fields; truncated/blank/nonfinite/unknown-token errors |
| Identity and graph | Reversible atom map; duplicate serial detection; explicit isotope/formal-charge preservation; bond-order/aromaticity policy |
| Typing | `C`/`A` with/without hetero neighbors; nitrogen/oxygen donor/acceptor combinations; sulfur distinction; hydrogen retention; supported halogen/metal limits |
| Torsion topology | Rigid ligand; one branch; nested branches; missing/duplicate endpoints; unmatched branch records; unsupported ring closure |
| Pair terms | Each term independently; compatible/incompatible flags; swapped atoms; cutoff and kink branches; analytic finite differences |
| Molecular pairs | Self/duplicate exclusion; 1–2/1–3/1–4 exclusions; fixed and movable pairs; separate receptor/ligand sets |
| Grid | Exact grid nodes; known linear fields; interior finite differences; boundary policy; changed scorer invalidates cache |
| Reported score | Identical objective with different internal reference; score-only versus docking reference; torsional correction fixtures |
| CPU/CUDA | Same normalized input and parameters; term-level errors; gradients; identity-preserving output |

Implementation order remains narrow:

1. **FD-001, implemented:** prepared topology, provenance, typing, identity maps and synthetic fixtures for the profile in section 3.
2. **FD-002:** implement pose transforms and gradient projection using those fixtures.
3. **FD-003:** build the molecular objective, interaction lists, reported-score transformation, and grid reference.
4. **FD-004:** upload only validated normalized data and compare CUDA energy/gradient calculations to the CPU reference.

Do not mark FD-001 complete because a PDBQT atom line parses. Do not mark FD-003 complete because the five pair terms agree. The intermediate gates are what make later CUDA speed measurements scientifically interpretable.
