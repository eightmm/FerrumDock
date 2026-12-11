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

## D05: Bounded isolated spectator-ion cleanup (experimental, opt-in)

`fd_chem::native_receptor::cleanup::clean_isolated_spectator_ions` returns
cleaned PDB bytes plus an audit receipt. It is a separate explicit step: it is
not wired into `prepare_pdb_receptor`, the CLI, FDmol or benchmarks, and a
cleaned receptor must not be used for official PB2 or claimed equivalent until
the explicit CPU FP64 scope (`CLEANUP_SCOPE_ID`,
`fd-pdb-spectator-ion-cleanup-v1`) is enforced at every runtime score site.

- Domain and exclusions: valid only for CPU FP64 evaluation where scored atom
  coordinates are enclosed by the declared `SearchBox` and Vina-family
  (`Vina` / `Vinardo`) finite-cutoff grids evaluate only nodes within one cell
  diagonal of that box. CUDA paths (including FP32 grid quantization) and
  unrestricted direct scoring outside the search box (unclamped atom excursions
  without a runtime box-enclosure guard) are excluded. Scope binds the exact
  validated `SearchBox` (center, full size and penalty stiffness), largest
  downstream grid spacing, and supplied Vina-family profiles (maximum finite
  cutoff via `profile_for`). A HETATM is removed only if its Euclidean distance
  to the box is strictly greater than `cutoff + sqrt(3) * spacing` plus a
  roundoff slack (`1e-9 + 64 eps * max coordinate or padded cutoff extent`). At
  or inside that bound it stays. Overflow in the derived bound or evaluated
  distance returns an error.
- Candidates: only monatomic `CL`/`NA`/`K` HETATM with residue name and atom
  name equal, declared element `Cl`/`Na`/`K`, formal charge blank or Cl -1 /
  Na, K +1, occupancy exactly 1.0, no altloc, globally unique serial, sole atom
  of its (chain, resSeq, iCode) residue. Transition metals, waters, cofactors
  and everything else are kept byte-for-byte.
- Protection is indexed once from the gateway records. CONECT and
  ANISOU/SIGATM/SIGUIJ protect atom serials. LINK/SSBOND/MODRES/CISPEP/SEQADV/
  SITE/HET protect fixed-column residue sites (chain, sequence and insertion
  code). HETNAM/HETSYN/FORMUL and SEQRES protect declared component/residue
  names, retaining matching ion identities. If a reference identity cannot be
  parsed, or a HYDBND/SLTBRG/DBREF/DBREF1/DBREF2/HELIX/SHEET record is present,
  all candidates are retained. `TER` protection crosses intervening metadata
  comments and blank lines to protect the logical preceding atom's residue
  site, protects any explicit fixed-column residue site on a `TER` record, and
  retains all candidates when a `TER` line is ambiguous. MASTER protects all
  candidates because its counts would go stale. MODEL records, parse failures,
  an invalid scope or a failed derived-source verification return an error,
  with no partial output.
- Output: unchanged line bytes, endings and order for every kept line; with no
  removal the bytes and SHA-256 equal the source. Receipt: `CLEANUP_SCOPE_ID`,
  original and derived SHA-256, removed ions (serial, source line,
  chain/residue, atom name, box distance), retained candidates with reason, the
  exact validated search box and profiles, cutoff, largest spacing and required
  clearance. The derived source is reparsed with `parse_pdb_raw_records` and
  must preserve retained atom fields (including formal charge), exact `CONECT`
  records, shifted `TER`/`END` line numbers, and all other non-atom records.

The `spectator_ion_cleanup` tests cover a fixed-column compact `LINK` with
adjacent atom name, altloc and residue name, malformed annotations, `SEQRES`
ion retention and malformed hold, `TER` protection across blank/metadata lines
and explicit `TER` residue sites, finite clearance and overflow bounds, and
byte-for-byte CRLF/LF preservation. The private `7P1M_4IU` archive replay
matched the raw and cleaned SHA-256 values in the case-normalized preparation
diagnostic. With 1.0 Å largest grid spacing, its original box gave 10.480 Å
clearance and only chloride serial 2387 (line 2390) was removed. Moving the box
center along z to the chloride coordinate kept the original bytes. Scoring and
docking effects remain unmeasured. Runtime use requires enforcing the explicit
CPU FP64 enclosure scope at all score sites.
