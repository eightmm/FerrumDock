# WS29-D [P0/P1] — Native receptor preparation

Parent [#60](https://github.com/eightmm/FerrumDock/pull/60); design-only.
Baseline 1b5f07a9. Extends #30 L04–L08/L11, not a second receptor schema.
Existing gateway inspects structures, tools/prepare_input.py uses Meeko
Polymer and residue templates. Reuse graph/state/atom-map validator
with A and existing prepared input; #26/#47/#48 own scorer-specific
parameterization. E owns pocket side-chain sampling, not chemical repair.

## D01: Supported standard protein domain
Start complete ordinary amino-acid heavy atoms, explicit model, chain,
altloc selection and residue insertion/auth identity. Parse PDB and
qualified mmCIF via existing gateway; inspection alone not preparation.
Validate atom names/elements/occupancy/model, exact source heavy
coordinates and chain mapping; avoid distance-based atom identity.
Build authoritative residue and polymer graph using versioned templates,
explicit peptide links, TER/gaps/termini/caps and disulfides. A residue
number adjacency or atom proximity alone is insufficient to create a
bond. Reject missing heavy atoms, ambiguous altloc, noncanonical residues,
uncertain covalent links and unsupported metals/cofactors instead of
silent reconstruction/drop. Explicit HETATM/solvent/ion selection policy;
do not remove required cofactors or change state. No automatic backbone
repair or pH state guessing. Nucleic acids and special chemistry follow
#30 capability rows, not blanket protein template support.

## D02: H/state and parameterization
Explicit standard residue templates including terminal states and
histidine tautomer, cysteine/disulfide, acid/base charge and declared
protonation. User/source selected state fixed; unknown/ambiguous
requires explicit preparation policy or rejection. Add H via tested
local geometry without heavy atom movement, handle polar H orientation
as declared and retain parent/source mapping. Separate all-atom and
united nonpolar H policies with charge transfer ledger; preserve known
isotopes and stereo. Use scorer-specific donor/acceptor/aromatic/hydrophobe,
directional/charge groups and raw AD/XS types; validate context
and residue templates, not residue names alone. Partial charge model
and total charge verified with independently pinned reference; reject
unparameterized atoms rather than zeroing. Protein-specific energy
model needed for receptor relaxation; do not substitute ligand MMFF.
Keep preparation and rotamer state identities distinct.

## D03: In-memory receptor object
Produce immutable validated graph + conformer + profile params in
common prepared runtime, no PDBQT intermediary or invented raw records.
Keep source frame, chain/residue/atom mapping and exact heavy geometry;
preserve fixed atom identity for E, actual prepared IDs for grid key and
Parquet #55. Existing fdmol-v1 importer remains; optional export
requires authoritative template/graph and roundtrip. Cache keyed by
exact coordinate/state/selection/template/profile and policy digests,
not protein filename. Reuse #30/#25 bounded cache and workers.

## D04: Acceptance
Pinned Meeko receptor preparation oracle on complete standard proteins,
multiple chains/insertions/termini/disulfide/histidine/charge states,
explicit H and retained-parent map; exact heavy geometry preservation,
graph/charge/type/feature parity under same declared state, fixed-pose
energy and gradient checks. Negative fixtures missing atoms,
ambiguous altloc/model, noncanonical/cofactor/metal/gaps and malformed
labels, no hidden chain/ligand removal. Explicit supported subset,
fail-closed unknown state, no silent fallback. Receptor input from
apo/holo separately; no use of target ligand/holo side chain to repair
apo for evaluation. Verify prepared-only regression, source-independent
export where supported and #55 atom mapping. G owns native promotion.

## D05: Severe undeclared heavy-atom contact check
`native_receptor::geometry::find_severe_undeclared_contact` (and the error
form `validate_no_severe_undeclared_contact`) is an explicit, read-only
library check on an existing receptor-role `PreparedMolecule`. Preparation,
`fdmol`/PDBQT bytes, options, cache keys, CLI and report schemas are
unchanged; nothing calls it implicitly. Native exact PB2 7WKL had a standard
Lys NZ and Asp OD2 at 1.3815 A with no declared bond and still prepared.

Scope: protein `ATOM` records whose element is `C`/`N`/`O`/`S`. A pair is
reported when `distance <= r(a) + r(b) + 0.20 A` (inclusive; Cordero 2008
single-bond radii, DOI 10.1039/B801115J, with the existing receptor bond
tolerance) and `b` is not within three bonds of `a`. Bond distance is derived
here by a bounded breadth-first search over `PreparedMolecule::bonds` across
all physical atoms, so `HETATM` atoms can be path intermediates; the cached
`bonded_exclusions` is neither trusted nor repaired, and no bond is inferred.
No by-residue or by-name exception exists. `HETATM` records, explicit
metals/cofactors/solvent and hydrogens are never distance candidates, and
coordinates are never written.

Decision conditions: a non-receptor role; a bond that is out of range,
self-referential or a duplicate undirected pair; more than
`MAX_SEVERE_CONTACT_BONDS` bonds or `MAX_RECEPTOR_ATOMS` atoms; a non-finite or
`|coordinate| > 1e6 A` position on any atom; or an aggregate of more than 16
million candidate-pair visits plus graph-node expansions fail with the existing
`NativeReceptorError` (`Policy`, `Chemistry`, `Geometry`, `Limit`) instead of
clearing. Candidates are binned on a hash grid whose cell width is the largest
cutoff plus 1e-6 A, absorbing FP64 rounding at cell boundaries while the actual
cutoff stays unchanged, so no O(N^2) pair list is built. With several
violations the one with the lowest `(atom_a, atom_b)` prepared index is
returned with serials, distance and limit.

`Ok(None)` or `Ok(())` only states that this severe geometry subset was not
observed. It is not a clashscore, strength estimate, evidence of true covalency
or full all-atom validation (distinct: DOI 10.1002/pro.3330), and no data from
either publication is imported.
