# WS29-A [P0] — Native ligand chemistry and in-memory preparation

> Historical only (2026-12-18): raw preparation has moved outside FerrumDock. The current CLI consumes `fdmol-v1` and PDBQT pairs.

The explicit-state scoring prototype and the in-memory ligand library share
the WS29-A source validator. The prototype uses conservative explicit-state
admission. The ligand library also supports bounded 3D perception and optional
hydrogen completion for Vina, Vinardo and AD4.
Source admission (historical `crates/fd-chem/src/gateway/native_ligand.rs`) ·
In-memory preparation (historical `crates/fd-chem/src/native_ligand/mod.rs`)

Parent [#60 / WS29](https://github.com/eightmm/FerrumDock/pull/60).
Baseline 1b5f07a9; coordinate #30 L03–L07/L09/L11, #26/#47 AD/XS/AD4
parity, #28/#48 features of the retired FerrumScore, #22 shared prepared runtime, #55 schema.
Inspect actual landed code before writing. No second chemistry graph.

## A01: Separate native chemical state from file encoding
Extract or extend existing fd-chem graph/state and prepared structures:
SourceRecord -> ValidatedChemicalState -> ordered topology + conformer ->
profile parameterization -> validated PreparedMolecule/PreparedTask.
PreparedAtom currently holds RawPdbqtAtom; isolate raw template/record
as optional interop provenance instead of synthesizing PDBQT then parsing.
Reuse molecule.rs graph/exclusions/kinematics, gateway.rs SDF V2000/V3000
record parser, stereo.rs/roundtrip.rs and typing.rs. Preserve fdmol-v1 reader,
prepared-only CPU/GPU and external preparation behavior. Native output
must be usable without disk, fixed-column coordinate quantization or
Python. Schema #55 records source, topology, conformer, mapping and
optional template; source bytes required only where genuinely available.

## A02: Narrow authoritative 3D SDF lane
Start with ordinary connected drug-like graph, declared bond orders,
finite coordinates, known chemical state and supported elements/valences.
Preserve record identity, atom order, formal charge/isotope/radical,
aromatic representation, bond stereo and exact heavy geometry. Explicit
3D vs 2D distinction; reject malformed records, unresolved valence, unknown
required facts, query bonds, ambiguous stereo, unsupported salts/mixtures/
metals/radicals. No silent largest-fragment selection, neutralization,
tautomerization, protonation or stereoisomer enumeration. Extend SDF
parser only where tests prove semantics, not based on permissive sniffing.
SMILES parser and 2D embedding are C; share graph/state and validation.

### A01/A02 source admission

`fd_chem::gateway::ValidatedChemicalState::from_sdf` accepts source bytes, an
explicit V2000 or V3000 dialect, and a one-based record ordinal. It uses the
strict SDF reader to validate syntax throughout the input and checks chemistry
on the selected record. The wrapper exposes the existing `ChemicalState` by
shared reference. It retains the original source digest, reader, record,
atom IDs and order, exact parsed FP64 coordinates, bond order and orientation,
formal charges, isotope encodings and source atom/bond declarations. Declared
3D includes planar coordinates. The raw inspection and `fdmol-v1` import
surfaces remain available through their existing entry points.

Public explicit-state admission retains its original no-phosphorus envelope:
`P` is an unsupported element, including parity-zero oxo-P(V). Its terminal-only
stereo checks cannot certify a center bearing a double bond. Native 3D
preparation privately uses `Perceive3d` and its separate phosphorus validation;
the observed P(V) opt-in below does not widen this public constructor.

Both admission policies require a connected, radical-free graph with a heavy
atom and distinct positions at each bond's endpoints. Neutral H, F, Cl, Br
and I require bond-order sum 1, O and S require 2, N requires 3 and C
requires 4. N with charge +1 requires 4 and O with charge −1 requires 1.
The public `from_sdf` entry point checks those sums using explicit single,
double and triple bonds, including bonds to explicit H. A nonzero source valence must agree with the sum. The strict reader
rejects query bonds and the explicit-state policy rejects aromatic type 4. Aromaticity
of explicit single/double representations remains unknown. The isotope value
retains its source encoding, including an unspecified default or raw V2000
mass difference.

The explicit-state stereo gate rejects the chiral flag, nonzero atom parity, nonzero bond
stereo codes and cumulated double bonds. An all-single center with three or
more neighbors requires two identical terminal substituents. A double bond
requires an endpoint with no other covalent neighbor, as in a carbonyl oxygen,
or with two identical terminal substituents, as in a terminal CH₂. A singly
substituted neutral imine nitrogen can contribute E/Z stereochemistry because
of its lone pair. The equivalence check compares element, exact isotope
encoding, formal charge and incident bond order. This conservative test can
reject compounds whose equivalent substituents require broader graph
analysis. The in-memory preparation policy below validates a bounded subset of absolute
configurations.

The synthetic admission tests (historical `crates/fd-chem/tests/native_ligand.rs`)
check bitwise V2000/V3000 geometry preservation, record and atom identity,
charge and isotopes, and named rejection cases. The output is an in-memory
source state ahead of scorer parameterization and torsion generation.

## A03: Docking-specific chemistry
Implement graph-context valence and ring perception (cycle membership,
fused systems and bridge detection, not an arbitrary cycle basis used as
chemistry authority). Version aromaticity/kekulization rules; compare
canonical graph equivalence rather than arbitrary resonance drawing.
Handle amides/conjugation, charged heterocycles, aromatic heteroatoms and
known tetrahedral/E-Z stereo, explicitly reject unsupported axial/enhanced
stereo. Distinguish unknown from absence. Validate parity after atom
reordering; do not infer source absolute stereo from arbitrary coordinates.
Hydrogen addition/polar retention and nonpolar H merging only by declared
state/profile; preserve parent map and charge transfer, known isotope and
stereo. Existing heavy coordinates remain unchanged; if H geometry requires
generation use tested local geometry routine and preserve heavy geometry.
Record formal vs partial charge, total charge, units/model/version and
atom identity separately. Gasteiger-Marsili parity only where parameterized;
reject unsupported/nonconverged cases, no zero-filled charge or ad hoc
correction. AD4/Gasteiger and MMFF partial charges are not interchangeable.
Vina/XS typing and directional features use authoritative graph and
profile-owned rules (#26/#28/#47/#48), not one universal type mapping.
Validate exact raw AD/XS labels where claiming Meeko parity.

### Implemented 3D perception and preparation

`native_ligand::prepare_sdf_ligand` selects a second policy on
`ValidatedChemicalState`. It shares the element/charge table (with phosphorus
admitted only privately), valence checks, connected-component and ring
classification, and
rejections of radicals, coincident bond endpoints, nonzero bond stereo
and cumulated double bonds. This policy requires a carbon-containing
single record of at most 256 atoms, 512 bonds and 256 KiB. Source bond
lengths must be 0.5–3.0 Å. It handles supported Kekulé and type-4 aromatic
graphs by checking 5–7-member six-electron circuits and a bounded Kekulé
matching. It accepts a valence deficit on C, N, O or S only under
`CompleteValence` and only when local geometry can place the missing H.
`ExplicitOnly` requires valence to be satisfied by supplied atoms. Source
IDs, bond orders, formal charges, isotope encodings and heavy coordinates
are preserved. Generated H have a parent and ordinal. The artifact records
the local geometry and torsion policy versions, merged-H charge transfers
and the model, iteration count and full explicit-atom partial charges in e.
Preparation tests (historical `crates/fd-chem/tests/ws29a_native_ligand_prep.rs`)

For supported tetrahedral C and N⁺ centers, absolute atom parity and the
3D conformer must agree. The parity frame uses atom-block order for every
source neighbor, including explicit H. A generated H occupies the last
slot. V3000 also requires the incident bond order in the file to agree with
the atom-block reference order. This follows the explicit-neighbor convention
in the pinned RDKit implementation. For supported C=C bonds, projected
substituent geometry must resolve the configuration. Wedge/either codes,
unresolved substituent equivalence, enhanced stereo collections and the
detected ortho-substituted axial cases are rejected.

`prepare_sdf_ligand_with_stereo_policy` adds an API-only, opt-in
`NativeStereoPolicy::ObservedV2000CarbonParity3d`; `prepare_sdf_ligand` and
`NativeLigandOptions` stay strict. With the chiral flag clear, a V2000 neutral
carbon with distinct substituents and explicit parity 1/2 is admitted only if
the unmodified source atom-block coordinates reproduce that parity and are
robustly tetrahedral (the carbon lies inside its four neighbors, every three
unit directions span at least 0.25 against 0.77 ideal, at most one generated H).
N⁺, other elements, parity 0/3, tied substituents, planar or one-sided
geometry, mirror/inverted marks and all V3000 records keep the strict errors.
`stereo_provenance()` records the policy identifier
(`native-stereo-v2000-observed-carbon-parity-3d-v1` versus
`native-stereo-chiral-flag-v1`), the coordinate frame
(`source-atom-block-3d-angstrom-v1`: unmodified source rows, never
re-embedded; a permitted single implicit H is a locally derived fourth
neighbor, so such centers are three-plus-one geometry rather than four source
rows) and the atoms admitted only by observed parity; the source record is not rewritten and no flag is invented. The CLI opt-in is
described under "CLI opt-in: observed V2000 carbon parity" below.

For unmarked neutral tetrahedral ring carbons in 3D SDF preparation,
`certified_monocycle_equivalence` certifies bounded constitutional and
stereochemical equivalence across an isolated, chordless, neutral, saturated
simple monocycle of 3–8 atoms (`MAX_MONOCYCLE_RING_SIZE = 8`). Every ring bond
must be an unmarked non-aromatic single bond, and every ring vertex must have
exactly two ring bonds and be neutral unmarked tetrahedral `C` (degree 4) or
divalent `O`/`S` (degree 2). Equivalence holds either between the center's two
ring arms—when every non-center ring carbon carries two identical exocyclic
subtrees and the ring path is palindromic by element, isotope mass and raw
encoding, formal charge, hybridization, degree and balanced exocyclic tree
(leaving the center's own exocyclic substituents unrestricted, including a
neighboring declared stereocenter whose wedge originates at that neighbor)—or
between the center's two exocyclic branches when they are isomorphic subtrees.
Checked exocyclic subtrees are acyclic, unmarked, single-bonded, stereocenter-free
trees of at most 16 atoms (`MAX_EXOCYCLIC_SUBTREE_ATOMS = 16`) over neutral
monovalent `H`/`F`/`Cl`/`Br`/`I`, divalent `O`/`S` and tetrahedral `C`.
Declared parity or a center-originating wedge on such an achiral ring carbon
still fails closed; `ValidatedChemicalState::from_sdf` keeps its terminal-only
gate, `C=C`/`C=N` substituent checks keep exocyclic alkylidene rings closed,
and non-aromatic rings retain `ApproximateSigmaV1` charges (`Vina` and `Vinardo`
prepare scoring systems while AD4 sites remain withheld).
Remaining uncertainty and unsupported cases (all failing closed): rings larger
than 8 atoms, checked exocyclic subtrees above 16 atoms, fused/bridged/spiro
polycycles, ring `N`/`P`, charged or unsaturated ring atoms, `1,k`-disubstituted
cis/trans or meso/pseudoasymmetric ring stereochemistry, `R`/`S` or `E`/`Z`
1-WL false ties, mixed raw isotope encodings, acyclic centers bearing two
cyclic groups, and 2D/SMILES embedding ring-symmetry perception; empirical
corpus admission uplift and AD4 non-aromatic ring charge parity remain separate
unmeasured gates.
[RDKit 2026.09.3 atom parity](https://github.com/rdkit/rdkit/blob/Release_2026_09_3/Code/GraphMol/Chirality.cpp#L3351-L3409) ·
Native stereo checks (historical `crates/fd-chem/src/native_ligand/stereochemistry.rs`)

For a neutral unconjugated aliphatic amine, native AD typing uses `NA`,
consistent with the nitrogen default and its overrides in Meeko 0.8.0.
With a retained donor H, contextual Vina/Vinardo typing gives `N_DA`.
The methylamine fixture checks this case. Once aromatic circuits are
validated, preparation uses aromatic bond order on those edges. The
source record and source state retain their declared bond orders.
Pyridine-like ring N is an acceptor. A pyrrolic ring N with H and a neutral
amine N bonded directly to an aromatic atom both use AD `N` and XS `N_D`
when they carry a donor H. For the exocyclic amine, this local conjugation
also selects planar H geometry and the planar N charge parameters. These
are native model assignments. Independent comparisons across a broader
range of nitrogen environments remain an A05 gate.
[Meeko 0.8.0 AD4 typing rules](https://github.com/forlilab/Meeko/blob/v0.8.0/meeko/data/params/ad4_types.json#L7-L24) ·
[XS typing](../../crates/fd-chem/src/typing.rs)

### Partial-charge reference and AD4 scope

The native calculation uses the Gasteiger–Marsili orbital parameters in
RDKit 2026.09.3. It evaluates electronegativities from the preceding step,
scales charge transfer by the donor's positive-ion reference (20.02 for H),
and performs the twelve damped steps used by Meeko's default charge model.
Damping starts at 0.5 and halves at each step. Charge bounds and molecular
charge conservation are checked before AD4 site construction.
[RDKit orbital parameters](https://github.com/rdkit/rdkit/blob/Release_2026_09_3/Code/GraphMol/PartialCharges/GasteigerParams.cpp) ·
[RDKit charge iteration](https://github.com/rdkit/rdkit/blob/Release_2026_09_3/Code/GraphMol/PartialCharges/GasteigerCharges.cpp) ·
[Meeko 0.8.0 charge calculation](https://github.com/forlilab/Meeko/blob/v0.8.0/meeko/utils/rdkitutils.py)

`RdkitGasteiger12V1` covers admitted molecules with zero formal charge on
every atom and either (a) an acyclic graph with no perceived conjugated
single bonds or (b) aromatic C/N heavy atoms, optionally bearing primary
amines on aromatic carbon. Other environments receive `ApproximateSigmaV1`.
For example, native carboxylate seeding handles one resonance family,
whereas RDKit also shares charges across other conjugated same-element
centers. The native graph also assigns a different hybridization to the
single-bonded ester oxygen. For approximate charges the AD4 type can be
inspected with `ad4_atom_type`. The library withholds charge-bearing sites
and rejects AD4 model and evaluator construction.

For the reference vectors, use the `tools/prepare_input.py` package pins.
Construct `mol = Chem.AddHs(Chem.MolFromSmiles(smiles))` and call
`meeko.utils.rdkitutils.compute_gasteiger_charges(mol)`. The two-heavy-atom
fixtures are `CO`, `C=O`, `CF`, `CCl`, `CBr`, `CI`, `CS`, `C=S`, `CN`,
`C#N` and `C#C`. For retained AD4 charges, embed with
`AllChem.EmbedMolecule(mol, randomSeed=42)` and take `atom.charge`
in input index order for every atom with `is_ignore == False` in
`meeko.MoleculePreparation().prepare(mol)[0].atoms`. Methanol and the
aromatic fixtures `n1cnccc1`, `n1cncnc1`, `c12c(ncnc1)[nH]cn2` and
`n1c(cccc1)N` exercise charge transfer and retention. The tests compare
stored FP64 references rounded to 15 decimal places at absolute tolerance
1e-12 e. Broader charge, typing and docking parity remains an A05 gate.
Preparation tests (historical `crates/fd-chem/tests/ws29a_native_ligand_prep.rs`)

## A04: Torsion tree
Choose chemically allowed acyclic rotatable bonds with versioned policy;
explicitly distinguish active torsion count, TORSDOF, effective reporting
torsions. Rigid fragments preserve ring, double/amide, stereochemical and
restricted bond constraints. Deterministic root/branch selection from atom
IDs, checked moving sets, no cycles, complete coverage, correct pair
exclusions and variable/fixed geometry. Reuse existing kinematics and
prepared validator; compare energies/gradients for identical geometry.
Conformer sampling must not change graph/state/charge/profile namespace.
Macrocycle closure and arbitrary graph repair unsupported initially.

### Implemented A04 geometry slice

`fd_chem::gateway::NativeTorsions::from_state` builds the in-memory
`fd-native-torsions-v1` artifact from an admitted state. It selects declared
single heavy-atom bonds that are bridges in the covalent graph and have
at least one other heavy neighbor at each endpoint. The admission-time
ring classification keeps every cycle edge rigid. The policy also freezes
a single bond if either endpoint has an incident declared triple bond, which
prevents duplicate coaxial joints adjacent to an alkyne. A single C–N link is
also frozen when that carbon has a declared double bond to O or S. It
conservatively freezes a single bridge when both endpoints also have an
incident declared double or triple bond. Terminal C–OH, C–SH and C–NH2
groups with explicit hydrogens remain rigid because the terminal heteroatom
has no other heavy neighbor. The v1 policy therefore freezes rotation of those
polar hydrogens. The rules require declared bond orders. Aromaticity, other
resonance patterns and other restricted-bond families remain A03 work.

The root is the rigid fragment containing the smallest heavy `AtomId`.
Depth-first traversal visits neighbors in ascending atom ID and emits
parent joints before their children. Each moving set is the component on
the child side of its cut bond, including that child and its explicit
hydrogens. The root pivot uses the existing unweighted heavy-atom centroid
convention. The artifact binds the source state ID and retains atom IDs,
order and exact FP64 reference coordinates. Construction accepts up to
4,096 atoms, 64 active joints and 65,536 total moving-atom entries before
allocating moving lists. The core kinematics validator checks axis length
and moving-set nesting.

The artifact reports active geometric joints. PDBQT `TORSDOF` and
scorer-effective torsions are unavailable. The
geometry tests (historical `crates/fd-chem/tests/native_torsions.rs`) exercise
terminal and charged groups, declared amides/thioamides, bridges flanked
by multiple bonds, admitted hex-3-yne with its alkyne-adjacent bonds frozen,
unrelated internal rotors, explicit terminal polar-hydrogen freezes, an admitted
ring, root and nesting invariants, and the stereo admission boundary for selected
fused, bridged and spiro rings.
The separate in-memory preparation artifact uses
`native-acyclic-heavy-rotors-v1`. It selects acyclic single bonds whose
endpoints each have another heavy neighbor. It shares the A04 triple-bond
exclusion and freezes amides and all recognized conjugated singles, including biphenyl links and bridges between
a π system and an eligible heteroatom lone pair. This conservative rule can
exclude physically accessible rotations. The largest rigid fragment by
heavy-atom count is the root, with ties resolved by the lowest atom ID.
The artifact reports active joints, native assigned TORSDOF and effective
Vina torsions. It uses the shared prepared-molecule fragment, graph-distance
exclusion and effective-torsion routines. Independent comparison against
prepared ligands remains an A05 gate. The propionitrile fixture checks zero
active, reported and effective torsions. The oct-4-yne fixture checks both
frozen bonds adjacent to the alkyne and retained outer rotors. Joint
endpoints are compared across the two preparation policies on shared fixtures.
Shared A04 geometry tests (historical `crates/fd-chem/tests/native_torsions.rs`)

## A05: Acceptance
Independent pinned RDKit/Meeko reference (tools/prepare_input.py) with
representative public fixtures: neutral/charged, aromatic fused rings,
amide, heterocycles, halogens, stereocenters/E-Z, isotopes and explicit/
implicit H; exact atom/graph/state/mapping, charge model tolerance agreed
before comparisons, independent scorer type/feature and torsion graph
checks. Unsupported negative fixtures incl salts, malformed valence,
ambiguous stereo, radicals/metals, bad bonds/coords, duplicate IDs and
oversized records. Verify no heavy movement during preparation, equivalent
kinematics, finite-difference score gradients, fixed-pose score parity and
downstream docking validity. Verify in-memory path without original files
or synthetic PDBQT, native export roundtrip where supported, existing
prepared-only regression. Test with/without external tool installed,
no automatic invocation on unsupported input. Report coverage by stratum,
not just accuracy on accepted easy molecules. Native default gated by G.

## CLI opt-in: observed V2000 carbon parity

`prepare-ligand-native` and `prepare-complex-native` accept
`--observed-v2000-carbon-stereo` (3D V2000 `--sdf` only; SMILES, `--2d` and
V3000 fail with a usage error). It selects
`NativeStereoPolicy::ObservedV2000CarbonParity3d`; the default stays strict.
The option is independent of the receptor retention switch, is appended to the
cache option text only when set (default option text, IDs and report bytes are
unchanged), and adds `stereo_policy`, `stereo_coordinates` and
`observed_parity_source_atoms` (1-based source atom numbers; `[]` when the
chiral flag was set) to `preparation.json`.

Cache identity: the observed-parity option text additionally carries
`validation=monocycle-proof-v1`, so entries cached before the isolated-monocycle
equivalence proof above (and its stereochemical validation) are never replayed
for this opt-in. Strict default reported option text and report bytes are
unchanged; all 3D SDF cache keys additionally carry the current cache-only
`admission=trivalent-p-closed-v2` version described below. The proof is consulted
inside
`distinct_substituents` (`native_ligand/stereochemistry.rs`) only for a tetrahedral
center whose two equally labelled neighbours no terminal rule already certified, a
case that formerly ended as "unresolved stereogenic substituent equivalence". It
therefore cannot change any previously accepted preparation (strict or opt-in): the
earlier certifications return before it, and a center without equal labels never
reaches it. It can only admit, under the strict default too, an unmarked
(`stereo_parity == 0`) achiral center of a proven monocycle that was formerly
rejected; parity-marked centers still fail closed. Failed preparations are never
cached (`native_prep_cache::resolve` stores only successful bundles). The
monocycle proof itself needs no additional strict-key version; the phosphorus
admission rule below independently versions every 3D SDF cache key.
This is read from source, not measured on a corpus.

## Observed neutral oxo-P(V) parity (additive API)

`prepare_sdf_ligand_with_observed_phosphorus(bytes, version, options,
carbon_policy)` is a separate library entry point; `NativeStereoPolicy`,
`StereoProvenance`, `prepare_sdf_ligand` and
`prepare_sdf_ligand_with_stereo_policy` are unchanged, and `carbon_policy` is
applied independently exactly as there. It privately reuses the same source
admission, geometry and stereo path and returns a `NativePhosphorusPreparation`
(the ordinary `NativeLigandPreparation` plus `observed_phosphorus_centers()` and
`policy_identifier()`:
`native-stereo-v2000-observed-neutral-oxo-pv-parity-3d-v1`, or
`native-stereo-v2000-observed-carbon-and-neutral-oxo-pv-parity-3d-v1` when the
carbon policy is also set).

The identifier and full receipt are stored once, on the wrapped
`NativeLigandPreparation`, so they survive `preparation()` and
`into_preparation()`: its `phosphorus_policy_identifier()` and
`observed_phosphorus_centers()` return `None` for every ordinary entry point
(option absent) and `Some` once the option is requested, with `Some(&[])` when
no center was admitted (option present, zero centers). The two axes are
independent fields: `stereo_provenance()` records only the carbon policy
(`Strict` or the observed-carbon option) and its observed carbon centers, and
never carries the phosphorus identifier.

Scope (everything else keeps the historical "stereogenic phosphorus center is
unsupported" or parity error): V2000 3D only, Vina/Vinardo,
`HydrogenAddition::ExplicitOnly`, chiral flag clear; an exact neutral
nonisotopic P(V) with four neutral nonisotopic oxygen neighbors: one terminal
`P=O`, one terminal single-bond `P-OH` with an explicit source hydrogen, and two
singly bonded bridging oxygens (`P-O-C` or `P-O-P` to a phosphate P) whose
substituents are constitutionally distinct. The explicit atom parity must be 1
or 2, agree with the unmodified source geometry and form a robust tetrahedron
(same 0.25 sub-volume rule as carbon). Missing/0/3/conflicting parity, charge,
isotopes, alternative attachments, unobserved H, resonance and other profiles
fail closed; no stereoisomer or resonance form is inferred. Approximate charge
provenance is unchanged (`ApproximateSigmaV1`). Each receipt
(`ObservedPhosphorusCenter`) carries the 1-based source P, ordered O neighbors,
oxo/hydroxyl/bridging roles, raw and validated parity, and verified indices of
the P and its four O neighbors in `prepared().atoms()`. Legacy `StereoMetadata`
is not projected onto prepared atoms. Evidence is fixture-level (CCD-style
motif, reorder/rotation, composition, negatives); no corpus recovery is
measured.

This API admits only the P(V) motif above. A neutral three-single-bond P(III)
(a possible lone-pair stereocenter) is not part of it. Distinct or unresolved
substituents are rejected on every 3D SDF preparation route; positively symmetric
unmarked trimethylphosphine remains accepted privately. Public explicit-state
admission rejects all P. See "CLI opt-in: observed V2000 phosphorus parity" below.

## CLI opt-in: observed V2000 phosphorus parity

`prepare-ligand-native` and `prepare-complex-native` also accept
`--observed-v2000-phosphorus-stereo`, independent of the carbon option and of
every receptor switch (`--retain-edo-gol/-sulfate/-dms`, `--model-gol-oh`,
`--retain-peg`, `--allow-fixed-*`). It requires 3D V2000 `--sdf`,
`--hydrogens keep` and vina/vinardo; anything else is a usage error (exit 2).
When the phosphorus flag is set, preparation uses the single library entry
`prepare_sdf_ligand_with_observed_phosphorus`; the carbon flag is passed as its
`carbon_policy` argument. Carbon-only runs retain their existing entry point;
all share the private `Perceive3d` validation. `prepare-complex-native` resolves the receptor job from its own
switch table, and `prepare-complex-native --help` lists every receptor and
ligand switch.

`preparation.json` adds `phosphorus_stereo_policy` and
`observed_phosphorus_centers`: one receipt per center with the explicit 1-based
source atom indices, the prepared atom indices and the parity (`[]` when
requested but absent). Default and carbon-only reports and option text are
unchanged.

Cache identity: the option text carries `phosphorus-stereo=<policy>`; the carbon
`validation=monocycle-proof-v1` token and the reported option text of every
route are unchanged. The native 3D SDF cache admission version
`admission=trivalent-p-closed-v2` is appended to the cache key only, on every
3D SDF route (strict, carbon, P, both); it is separate from the report options
and never appears in `preparation.json`. Unversioned and v1 entries are
unreachable, including stale v1 acceptance from the unsafe P(III) equality
case with opposite marked carbon substituents. Accepted inputs retain their
reported options, source digest and molecule/artifact identity. SMILES and 2D
keys are unchanged.

Boundary rules (`native_ligand/stereochemistry.rs`, with the public guard in
`gateway/native_ligand.rs`):

- P(III) rejection, all routes (no opt-in, carbon-only, P-only, both): a neutral
  three-single-bond phosphorus whose substituents are distinct or not certified
  equal is a possible lone-pair stereocenter and fails with
  `stereogenic phosphorus center is unsupported`, with or without source
  parity. A nonzero source parity on any trivalent P is refused as well.
  Positively symmetric trimethylphosphine still prepares on every route. No
  phosphine stereo model is added. Constitutionally equal branches with opposite
  carbon parity are never certified equal; the prior two opposite carbon
  configurations remain regression controls.
- Public `ValidatedChemicalState::from_sdf` rejects all P before valence
  admission. The complete explicit-H methyl/ethyl oxophosphate regression has
  neutral terminal `P=O`, distinct oxygen bridges, clear chiral flag and raw P
  parity zero: it was accepted before this guard and is rejected specifically
  as unsupported P in V2000 and V3000. On the same graph and coordinates, adding
  the agreeing P parity still succeeds through the private observed-P route
  with exact source coordinates and its phosphorus receipt.
- Symmetric alkene rule (strict default): both sides of a double bond are
  classified before any rejection. If either side is positively resolved
  symmetric (for example `=CH2`), the bond has no E/Z and is skipped even when
  the other side (such as a monosubstituted ring) is an unresolved equivalence,
  regardless of endpoint order. A configurational bond with an unresolved side
  (for example fluoromethylenecyclohexane) and unsupported coordination still
  fail closed. Both methylenecyclohexane endpoint orders failed on #261
  (8ec2a38), whose loop rejected the first unresolved side; #268 accepts them
  explicitly under this contract. The stereo-inert branch requirement belongs
  to the P(III) test only: an alkene side keeps the plain terminal rule, so
  geminal equal terminal groups such as `=C(C#N)2` or `=C(CHO)2` stay accepted
  without E/Z, as on #261. Only formerly rejected inputs become accepted and
  failed preparations are never cached, so no stale entry can be replayed and
  no cache key changes.

This is read from source; no corpus measurement is claimed.
