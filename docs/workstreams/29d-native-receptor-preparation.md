# WS29-D [P0/P1] — Native receptor preparation

Parent [#60](https://github.com/eightmm/FerrumDock/pull/60); design-only contract below, extended 2026-12-09 with initial library implementation in [native_receptor](../../crates/fd-chem/src/native_receptor/mod.rs) and [ws29d_native_receptor_prep](../../crates/fd-chem/tests/ws29d_native_receptor_prep.rs) (`<= 2.60 Å` undeclared free-CYS SG–SG close contacts rejected alongside declared `1.70–2.35 Å` disulfides; full CLI/screening wiring remains in follow-up [#115](https://github.com/eightmm/FerrumDock/pull/115) work).
Baseline 1b5f07a9. Extends #30 L04–L08/L11, not a second receptor schema.
Existing gateway inspects structures, tools/prepare_input.py uses Meeko
Polymer and residue templates. Reuse graph/state/atom-map validator
with A and existing prepared input; #26/#47/#48 own scorer-specific
parameterization. E owns pocket side-chain sampling, not chemical repair.

## Embedded residue template provenance

Commit `369beac6e23f8266c61fff4c02d4a1f8a87919a3` attributes
`ff14sb.txt` to AmberTools 22.5. The import records neither the original
package build nor the extraction script. An independent comparison used
the Linux conda-forge build `ambertools-22.5-py310hd182041_0.conda`.
Its `info/paths.json` lists the following SHA-256 digests. They also match
the bytes at Amber-MD/AmberClassic revision
`80c3e3c02506ea9a3fb6c53572b1f81e11fe2526`.
[AmberTools 22.5 package metadata](https://api.anaconda.org/release/conda-forge/ambertools/22.5) ·
[Pinned Amber source files](https://github.com/Amber-MD/AmberClassic/tree/80c3e3c02506ea9a3fb6c53572b1f81e11fe2526/dat/leap)

| AmberTools path | Use in ff14SB | SHA-256 of source bytes |
| --- | --- | --- |
| `dat/leap/cmd/leaprc.protein.ff14SB` | Selects the three OFF libraries below | `e96bd5b9d5fba9c027050e33efd3414e4d26ff616566b08730abedc554fac98c` |
| `dat/leap/lib/amino12.lib` | Internal residues, 419 atom rows | `dcd92afbb7ee4c8a737f1ad47eb714618b6c186759c902cd5c06c22a5378df77` |
| `dat/leap/lib/aminont12.lib` | N-terminal residues, 415 atom rows | `a7a267adbe63c3559283204ffd135b37e14dac0f33a7eae76f94cba80a56b58c` |
| `dat/leap/lib/aminoct12.lib` | C-terminal residues, 392 atom rows | `4f45d160211ae20450ee59632012cba3ada60a5129de410da1bfbfd7f9a9a5f7` |

For each of the 72 embedded residue names, join OFF `unit.atoms` and
`unit.positions` in file order, translate atomic numbers to element symbols
and expand both ends of each one-based `unit.connectivity` pair to neighbor
names in file order. This reproduces all 1,226 atom rows exactly, including
charge and coordinate text. The derived table's SHA-256 is
`0ea3b28a791f5b7258ee2267022e1d05e524a2d2257f9216b1633823d040dcd1`.
Excluding the two comment lines gives
`304fd64af5adb718f6fa4d7f23cc2c05d5c803a7136fe261a5e73b30c992badf`.
The receptor cache key includes the whole table, so the revised attribution
comment changes the key. [Embedded table](../../crates/fd-chem/src/native_receptor/ff14sb.txt)

**license review PENDING (D-015/FD-013).** The AmberTools authors describe
Amber force fields generally as public domain. The owner must determine the
terms covering these three residue libraries, including their coordinates
and connectivity, and record whether FerrumDock may distribute the derived
table in source and binaries and which attributions and notices must accompany
it. The reference build's manifest identifies its root `LICENSE` by SHA-256
`0b6851083326f7a65b52050b7ef4359ce3a06bb220eeb3ec0eb61810dffa5f34`.
[AmberTools authors' account](https://doi.org/10.1021/acs.jcim.3c01153) ·
[Third-party notices](../../THIRD_PARTY_NOTICES)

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
