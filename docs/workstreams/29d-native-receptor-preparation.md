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

## D05: Opt-in fixed divalent PDB ions (#214)
Default native receptor preparation rejects every `HETATM` unless
`--drop-hetero` is requested. `prepare-receptor-native` and
`prepare-complex-native` expose two mutually exclusive PDB-only opt-in policies:
`--allow-fixed-zinc` (`FixedIonPolicy::ZincPdbHetatm`, `zn-pdb-hetatm-v1`, `Zn`
only) and `--allow-fixed-divalent-ions` (`FixedIonPolicy::DivalentPdbHetatm`,
`divalent-pdb-hetatm-v1`, `Zn`/`Mg`/`Ca`/`Mn`), both incompatible with
`--drop-hetero`, `--mmcif`, AD4 and FerrumScore.

Each admitted site must be a monatomic PDB `HETATM` with exact columns 77–78
element (`Zn`, `Mg`, `Ca`, `Mn`), matching residue and atom names (`ZN`, `MG`,
`CA`, `MN`), explicit `2+` formal charge in columns 79–80, occupancy `1.00`, no
alternate location, a unique residue key in the selected model, no exact 8.3
PDBQT coordinate co-location with another retained ion or emitted receptor atom
(including `-0.000`/`0.000`, with no inferred coordination or real-distance
clash tolerance and no change to ordinary receptor geometry behavior), and no
`CONECT`, `LINK` or `SLTBRG` involvement (clipped/unreadable `LINK`/`SLTBRG`
records and altloc-tagged unsupported `HETATM` records in selected chains also
fail closed). Retained sites stay bond-free at `+2.000 e` without perturbing
polymer Gasteiger-Marsili charges, map through existing AD labels
(`Zn`/`Mg`/`Ca`/`Mn`) to generic Vina/Vinardo `Met_D` without claiming
idealized coordination chemistry, record exact upstream source identity
(`FixedIonSite` and `preparation.json`), and emit the distinct
`native-gasteiger12-fixed-formal-ion-v1` charge domain (`fixed-ions=...`
provenance token) that `fd_chem::ad4::validate_prepared_charge_domain` rejects
on handoff. Native charge-domain protection requires explicitly sourced native
metadata (`REMARK FerrumDock charge-domain ...` or `ferrumdock-native`
provenance options), leaving ion-free inputs and unannotated external prepared
receptors unaffected.
