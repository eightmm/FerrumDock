# WS29-A [P0] — Native ligand chemistry and in-memory preparation

Parent [#60 / WS29](https://github.com/eightmm/FerrumDock/pull/60). Design-only.
Baseline 1b5f07a9; coordinate #30 L03–L07/L09/L11, #26/#47 AD/XS/AD4
parity, #28/#48 Ferrum features, #22 shared prepared runtime, #55 schema.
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
Vina/XS/Ferrum typing and directional features use authoritative graph and
profile-owned rules (#26/#28/#47/#48), not one universal type mapping.
Validate exact raw AD/XS labels where claiming Meeko parity.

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
