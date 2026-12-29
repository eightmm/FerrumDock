# fdprep — optional offline preparation (experimental)

## Run from a source checkout

`tools/fdprep` is an optional Linux Python CLI, not a dependency of
`ferrumdock`. Put the native executable on PATH or add `--binary PATH`.
Use the separately provisioned Python 3.12 chemistry environment (RDKit
2026.9.3, Meeko 0.8.0, Gemmi 0.7.5, NumPy 2.5.5 and SciPy 1.18.1). Optional
repair uses a separate Python with PDBFixer 1.12.0, OpenMM 8.6.0, NumPy
1.26.4 and SciPy 1.15.2. These are tested environment versions, not a
redistributable binary bundle. No automatic downloads or cache population.

```sh
tools/fdprep receptor protein.pdb -o rec --preset standard
tools/fdprep receptor input.pdb -o repaired --repair-sidechains --repair-python /path/to/repair/bin/python
tools/fdprep receptor protein.pdb -o pocket-rec --preset biological --pocket-box box.json --pocket-margin 10.0
tools/fdprep ligand ligand.sdf -o lig
tools/fdprep library inputs.smi --embed -o library
tools/fdprep state-library parents.smi -o state-lib --enumerate-stereo --tautomers --conformers 4 --receptor rec/receptor.fdmol --box-json box.json
ferrumdock screen --manifest state-lib/screen-manifest.json --ligand-library state-lib --out-dir screen-out
tools/fdprep aggregate state-lib --screen-dir screen-out -o aggregated
ferrumdock inspect-prepared rec/receptor.fdmol
ferrumdock prepared-library verify library
```

Output must be a **new directory**. Single molecules include role-named
PDBQT and fdmol-v1 files and `receipt.json`. Libraries use the native
packed format and `library-receipt.json` mapping source records to zero-based
rows. Fail the entire build on an invalid record; no silent skipping. SMI
requires one untitled SMILES per line and `--embed`; embedding replaces
coordinates (ETKDGv3, default seed 42). Select a zero-based `--record` for
one molecule from a multi-record SDF. Rigid macrocycles; an active internal
alkyne triple axis is moved to the eligible adjacent single bond on the
lower-index carbon, recorded in the receipt. This is not identical motion
for non-collinear coordinates. Salts and ambiguous stereo require review.

### Recovery 20 — plan

Audit all 18 unresolved PB2 receptors against the original inputs and pinned
headers. Review five structural, five linkage/glycan and eight metal/cofactor
cases independently with agy. Separate a repair of one site from full receptor
success. Test any bounded fix on original inputs, checking retained identities,
geometry, exported graph, and native inspection. Record independent blockers;
no automatic chemistry changes, score-driven selection or pose substitutes.

20a plan: test an explicit **boric-acid-free** 7Q27 hypothesis only.
Preserve both source records; alias the two coincident ASN A109 H sites
only in the model. Require the pinned ASN–NAG LINK and reciprocal CONECT,
complete B/O graphs, no external bonds or metal contacts, and explicitly
report the 2.079 Å O···O contact between fractional BO3 A711 and SER A219.
Do not change the generic removal guard. Verify modeled H position and
parent, all glycan edges, zinc and donors, heavy accounting and negative
controls; not boron scoring support or a crystal-preserving model.

20a measured: `tools/fdprep receptor SOURCE --preset biological --n-glycans
--linked-components --ccd CCD_DIR --binary FD --pb2-q27-no-boric-acid HEADER
-o NEW_DIR` on pinned 7Q27. This is not `crystal` or the default policy.
HD21 and HD22 are 0.05867 Å apart; the model exports one HD at the exact
HD21 coordinates, records the alias and saves the original source unchanged.
Five free boric acid sites (20 heavy atoms) are excluded in this experimental
buffer hypothesis. A711 O3 and SER A219 OG have occupancies 0.62/0.55;
no inference that partial occupancy proves mutual exclusion. HETNAM and
REMARK 280 describe boric acid and MIB; checked internal CONECT including
all supplied H, no external bonds or metal contacts. Standard biological
selection also excludes three EDO and one 1PE. 4,852 selected heavy atoms,
zero modeled heavy atoms or omitted residues. Independent native inspection,
all coordinate fields, all 76 retained heavy CONECT pairs and five intersite
glycan bonds passed. Zinc–donor distances 2.041/2.002/1.978 Å; this is not
metal scoring validation. Of 47 annotated charge differences, 26 ARG and
one IMD keep a positive charge on another atom; 20 singly protonated HIS
model neutral HID/HIE (9/11). Not charge-identical, not pH prediction.
Experimental receptor union 291/308, not a change to the 275 baseline or
docking rates. The strict input remains rejected. No new docking trials.

Recovery20 strict replay of the 18 previously unresolved receptors (not a
new 308 run): all 18 still refused without special models. Rechecked the
18 input and header hashes. After the separate 7Q27 result, 17 lack any
verified preparation: eight metal/cofactor, five structural, three linkage,
one glycan. Repeated 7Q27 preparation after the diagnostic change: identical
PDBQT, fdmol, source and parsed receipt; JSON object key order can vary.
Wrong header, --keep BO3 and unmodified strict controls refused without
publication. Tools: 217 passed, five skipped. The new parse-failure hints
were verified separately on 7WKL (NZ–OD2 1.382 Å) and 7Q5I (SG–S2 2.251 Å,
HG occupancy 0, HS2 occupancy 1). They describe parser input only, and do
not create bonds or alter the Meeko template decision.

7ZTL diagnostic only: the amide model (not strict source charge) gives a
0.983 Å generated LYS B85 HZ–GLN A335 HE21 clash. No change to the
strict crosslink adapter and no adoption of the diagnostic receptor.

20b plan: independently test the 7O1T missing tail identified in the
structural review. Pin source + REMARK 465/470 + SEQRES + DBREF, add GLU346
C/O and THR347/VAL348 backbone (including terminal OXT) with explicit
trans extended and helical hypotheses, no docking labels. Keep CYS401
separate. Run ordinary side-chain fitting including PRO334 and validate
new bonds, stereochemistry, nonbonded contacts and preservation before
considering integration. CPS, SF4 and iron sites remain independent gates.

20b 7O1T isolated results: extended (−120,130), helix (−63,−42) and
PPII (−75,145) backbone hypotheses all restored the standard ATOM inventory
357→359, 12 flagged sites→0. Removing 11 added backbone/terminal atoms
and 42 fitted side-chain atoms (including PRO334 CB) recovered the source
bytewise. In the tail/PRO334 check, maximum bond error 0.0245 Å, minimum
checked nonbonded heavy distance 2.749 Å. However THR347 N–CA–CB angles
were 114.44°, 127.88°, 114.08° vs 108.47–112.83° in 20 observed THR.
Do not adopt the helix; the others also warrant review. All three subsequent
Meeko attempts failed at **CYS A401 and CPS A408**. No native success and
no inference of a peptide between VAL348 and the iron-associated CYS401.

20b independent coordinate checks (`recovery20/structure.py`): 7M31
has **two** GLU defects, C520/C893 OE1–CD–OE2 angles 76.22°/81.49°
(O···O 1.544/1.617 Å). 7A9H signed HA volume using (N−CA)×(C−CA)·(HA−CA)
is +1.748 Å³ at B63 versus −1.773/−1.762 at A63/B64. 8BTI A287 N to
CYS285 O is 2.169 Å; planar bisector CD estimate at 1.47 Å from N gives
3.613 Å to CB. 7WUX planar CD–NE–HE bisector trial (C–N 1.33 Å, NH
angles 120°) places an A190 NH 1.680 Å from half-occupied ASP A130 OD1;
D180 also clashes, 1.838 Å to **fully occupied** VAL D97 CG2. These are
trial failures, not uniqueness proofs. No omission based on box proximity.

20c plan: distinguish isolated ion02 residues from embedded cofactor metals
before extraction. Keep unresolved metal graphs blocked with explicit site
identity. Check both LINK endpoints including right-trimmed records. Test
mixed free K/B12 Co and unrelated LINK controls. Independently test the
7TOM MET A606 Fe-bound amine geometry before considering a cluster model.

20c measured: `_ions` now checks monatomic residue identity and cardinality
before splitting, rejects embedded metals with site and serial, and checks
both ends of `LINK  ` against the actual ion sites. On 308 hash-checked
raw inputs 41 contained 126 extracted ions; 7XRL alone refused splitting
(B12 B301/E301 Co 13344/13443, not free Co). This is an extraction audit,
not a preparation run. Inventory now reports `unexpected_heavy` separately;
`standard-heavy-v2` rejects unexpected standard residue heavy names before
or after repair, excluding oxygen OXT. No unexpected sites on all 308;
original incomplete counts unchanged. Tools: 219 passed, five skipped.
7Q27 experimental model re-prepared, native passed and PDBQT identical;
receipt and fdmol options version changed.

7TOM offline check (`recovery20/metal.py`): 36 SF4 CCD pairs have reciprocal
source CONECT, separate from 18 header coordination LINKs. Fe4–N–CA
110.222°; a neutral tetrahedral MET606 NH2 hypothesis places both H
2.813 Å from Fe4 vs the previous 1.79 Å clash. Closest external heavy
contact is GLY145 O, 1.925 Å, N–H···O 157.2°. Not a native model: Fe
oxidation states are unspecified in SF4 CCD (`?`), sulfur charges, donor
protonation, LPP identity and graph mapping still require verification.

### Recovery 21 — 7TOM implementation plan

Test an explicit, pinned, Vina-only coordination hypothesis on the two
sterically eligible LPP completions. Use the measured MET606 amine frame,
carboxylate, thiolate CYS and unprotonated His ND1 donor states. Require
exact SF4 identities, CCD sulfur charges and graph; never infer site-specific
Fe oxidation states. Check every declared link independently, including SCN.
Keep provenance for any unresolved charge, distinguish coordination from
covalent bonds, and withhold publication if the native contract cannot
represent the model. Validate both branches from raw input, negative cases
and strict rejection before adding a target. No scoring or pose selection.

21 measured: `tools/fdprep receptor SOURCE --binary FD --preset biological
--ccd CCD_DIR --pb2-tom-model HEADER 060-300 -o OUT` and separately
`300-180`. Requires the pinned MET, SCN, SF4 and LPP definitions (local
`gap09/resources`), source, 7TOM header and a guard-aware binary. Both
branches start from raw bytes and pass native inspection. 4,082 original
heavy atoms unchanged per branch plus C43/C44, 122/122 explicit CONECT
pairs, 18 coordination LINKs recorded separately, 0 omitted residues.
12 CYS thiolates, HIE36/83, MET606 NH2 and carboxylate, SCN −1, LPP
phosphate −2 per lipid (P1=O3), unknown SF4 Fe formal charges (absent
metadata, NOT zero), all 12 SF4 sulfurs −2. Five newly generated OH
hydrogens rotated to avoid short H–H contacts (minimum 1.605 Å); minimum
MET N–H hydrogen to Fe4 distance 2.813 Å. Differences from annotated
charges: 19 ARG sites and 12 HIS sites, in receipt. All SF4 PDBQT partial
charges are zero placeholders. **Use only for experimental Vina**, with
a binary enforcing `sf4-unassigned-v1`; no electrostatics qualification.
Direct CPU fixture-load smoke succeeded, AD4 refused both. No docking,
redox assignment or accuracy validation. Live regression (three tests)
includes swapped Fe label, sulfur charge, thiolate H, phosphate order and
strict control. Frozen ZIP `recovery21/native1/7TOM-models.zip` SHA-256
`9e7a4cf715fb5c3beb4c54f3c2a60b8efff56da3c067341ac2bdd148edb923ee`.
Historical experimental receptor union 292/308; 16 unresolved. No change
to any single-policy benchmark. Recovery21 verification on `ea330151` plus
working changes: fmt, strict workspace Clippy, Rust workspace 1,211 passed
and 102 ignored, examples 27 passed. Python tools with live 7TOM 222 passed
and five skipped; benchmark tests 509 passed and two skipped. No new GPU
or docking validation.

21b uses `inspect-prepared` on the staged artifact to confirm AD4 rejection
instead of invoking `status` (no CUDA discovery for this check). The old
unguarded binary failed without publishing. Rebuilt both branches from raw
input; source, modeled PDB, PDBQT and fdmol matched native1 bytewise. Both
AD4 negative and Vina load controls passed. `recovery21/native2/7TOM-models.zip`
SHA-256 `a8f0fc2370ff46a1e8cb11b9dd7eb770877d328613d402264abbd48a5a8967fb`
supersedes native1 for inspection output and binary provenance. Workspace
replay: 1,211 passed, 102 ignored; three focused Python tests passed.

21c review plan: after agy static review, lock observed ARG/HIS charge
redistribution and donor H counts, prove CYS selection equals the LINK set,
verify tail adjacency/geometry, reject incompatible options and test
synthetic negative cases. Confirm unchanged exported receptor pairs.

21c measured: all 19 ARG keep +1 on NH1, all 12 HIS use neutral HIE
(NE2 protonated, ND1 free), and the LINK list matches 12 thiolates and two
His donors. Three noncoordinating CYS retain SG hydrogens. Both branches
reproduced 21b source, modeled PDB, PDBQT and fdmol bytewise; AD4 refused
both. Five focused tests passed, full tools 224 passed and five skipped.
`recovery21/native3/7TOM-models.zip` SHA-256
`06a2d7b5bb0a37b64cb4b81ef0a8bc3fddce97fc0c0954d58820ccd45c108c5c`.
The charge states are hypotheses, not measured protonation.

### Recovery 22 — Rust cofactor guards and pinned PB2 CLI models

Rust `fd-chem` and CLI follow-ups (re `7TOM`, bonded `Co`/`Ni`/`Mo`, and `Se`):
- `tools/fdprep_tom.py` now checks chain `'A'` explicitly on CYS SG thiolate
  validation; `tools/tests/test_fdprep_tom.py` adds offline unit coverage for
  `_check_donor_sites`, `_amine`, `_tail`, `resolve_hydroxyls` and `validate`;
  `crates/fd-cli/tests/cli.rs` verifies `inspect-prepared` and
  `score-complex --scoring ad4` enforce `sf4-unassigned-v1`,
  `cofactor-unassigned-v1`, `vina-se-v1`, and `experimental-mo-metd-v1` while
  allowing Vina scoring.
- `crates/fd-chem/src/{lib,typing,molecule,ad4,ensemble,descriptors}.rs` add:
  - `cofactor-unassigned-v1` for bonded receptor `HETATM` `Co` and `Ni`
    (`Met_D`, zero placeholder partial charge, formal charge `None` or
    `+1..+3`, dual PDBQT remark + `preparation_options` token). Isolated `Co2+`
    remains strictly on `pb2-308-ion02`; disconnected `Ni` is always rejected.
  - `vina-se-v1` for neutral receptor `Se` (`S_P` matching Vina 1.2.7 without
    element aliasing, finite partial charge, formal charge `None` or `0`, dual
    provenance).
  - `experimental-mo-metd-v1` for bonded receptor `HETATM` `Mo` (opt-in
    Vina-only spherical `Met_D` approximation — NOT in upstream Vina 1.2.7, no
    Mo coordination or electrostatics model, zero placeholder partial charge,
    formal charge `None` or `0..+6`, dual provenance).
  - AD4 unconditionally rejects all three domains on either marker and has no
    `Co`, `Ni`, `Se`, or `Mo` parameters.

Tier-A linkage/glycan CLI integration (opt-in pinned PB2 models, mutually
exclusive with each other and with prior pinned PB2 models; raw `source.pdb`
preserved untouched; default strict behavior unchanged):
- **7ZTL_BCN** (`--pb2-ztl-model HEADER` with `--preset biological --ccd
  --ion02 --linked-components --repair-sidechains`): explicit neutral amide on
  `LYS B85 NZ—JWG B101 C1`, rigid 180° `GLN A335` flip about `CG—CD`
  (resolving the 0.983 Å `HZ···HE21` clash to a 2.038 Å `HZ···OE1` contact),
  `HIS A306=HID`, 4 generated OH rotations (`min polar H–H = 1.6802 Å`).
  Measured via `fdprep receptor`: 2,310 retained + 50 repaired heavy atoms,
  0 omitted, 27 charge differences logged, `receptor.pdbqt` SHA-256 prefix
  `d36da606ae53` (byte-identical to standalone verification), `inspect-prepared`
  and Vina direct smoke passed, AD4 refused (`Na`).
- **7PRI_7TI** (`--pb2-pri-model HEADER` with `--preset biological --ccd
  --n-glycans --repair-sidechains`): keeps global `fdprep_glycan.LINK_RANGE_A`
  `(1.20, 1.65)` unchanged and preserves all 4,566 observed heavy coordinates
  at 0.000 Å drift (+2 repaired `THR A/B75 CG2`), validates all 5 `_struct_conn`
  glycans including 2.184 Å `ASN B203 ND2—NAG B405 C1` and beta-D-GlcNAc
  C1..C5 chiral volumes, restores `ASN B203—NAG B405` via peptide-capped Meeko
  `G01` parameterization (max Gasteiger diff vs `G01 A74` `0.000981 e`, local
  `min H–H = 2.3027 Å`), and validates 2 disulfides + 6 unprotonated Zn-HIS
  donors. Measured via `fdprep receptor`: 4,566 retained + 2 repaired, 0
  omitted, 48 charge differences logged, `receptor.pdbqt` SHA-256 prefix
  `1e2fdc572e18` (byte-identical to standalone verification), `inspect-prepared`
  and Vina direct smoke passed.
- **7Q5I_I0F** (`--pb2-q5i-model HEADER disulfide|thiol` with unmodified
  `--preset biological --ccd`): explicit two-branch model for ambiguous
  2.251 Å `CYS A783 SG—BME A905 S2` (absent header `_struct_conn` and raw
  CONECT; `HG occ=0.00`, `HS2 occ=1.00`), plus `LLP A680` and `CO3 A902–904`
  CCD verification, `HIS A459=HIE`, and 7 zero-occupancy-only OH rotations
  (`min non-geminal H–H = 1.8225 Å`). Measured via `fdprep receptor`:
  6,603/6,603 observed heavy atoms (0 modeled, 0 omitted), 81 charge
  differences logged, distinct `receptor.pdbqt` SHA-256 prefixes
  `11931da946ca` (`disulfide`) and `a8879ac81247` (`thiol`, byte-identical to
  standalone verification), `inspect-prepared` and Vina direct smoke passed.

Tier-B structural/coordinate-defect CLI integration (opt-in pinned PB2 models,
mutually exclusive across all pinned PB2 flags; raw `source.pdb` preserved
untouched; default strict behavior unchanged; no ligand coordinates used):
- **7WKL_CAQ** (`--pb2-wkl-model HEADER B|C|D` with `--preset biological
  --ccd`): internal-coordinate transfer of `LYS A109 CG/CD/CE/NZ` from
  homologous donor chain `B`, `C`, or `D` (residues 108–114 backbone Kabsch
  RMS 0.044–0.049 Å), preserving 11,040/11,044 heavy atoms (including `ASP
  A113`) untouched and resolving `LYS A109 NZ···ASP A113 OD2` from 1.382 Å to
  3.715–4.052 Å. Measured via `fdprep receptor` (donor `B`): 11,044 heavy
  atoms, 1,364 residues, 0 incomplete, `receptor.pdbqt` SHA-256 prefix
  `78d4ad69a2cd` (byte-identical to standalone verification), `inspect-prepared`
  and Vina direct smoke passed.
- **7A9H_TPP** (`--pb2-a9h-model HEADER BRANCH`, e.g. `psi-150`, `psi+030`,
  8/12 clash-free cells, with `--preset biological --repair-sidechains`):
  keeps all 8,164 observed heavy atoms untouched, repositions inverted `ALA
  B63 HA` (+1.748 Å³ → −1.77 Å³) before canonical L-`CB` repair, adds planar
  `GLY B222 CA` and explicit `psi`-branch `GLY B222 N` with zero loop bridging
  across unobserved `B205–B221`. Measured via `fdprep receptor` (`psi-150`):
  8,170 heavy atoms, 1,093 residues, 0 incomplete, `receptor.pdbqt` SHA-256
  prefix `8413fc5074a6` (byte-identical to standalone verification),
  `inspect-prepared` and Vina direct smoke passed.
- **7WUX_6OI** (`--pb2-wux-model HEADER rot1|rot2` with `--preset biological
  --ccd --drop-orphan-h --ligand-name 6OI --repair-sidechains`): clash-free
  `ARG A190/D180/D80` rotamer completion adjusting only 1 observed heavy atom
  (`ARG A190 NE`) across the entire receptor while keeping half-occupied `ASP
  A130` at full steric weight (≥3.3 Å heavy clearance). Measured via `fdprep
  receptor` (`rot1`): 8,246 heavy atoms, 1,060 residues, 0 incomplete,
  `receptor.pdbqt` SHA-256 prefix `ff42ca1afd7f` (byte-identical to standalone
  verification), `inspect-prepared` and Vina direct smoke passed.
- **8BTI_RFO** (`--pb2-bti-model HEADER` with `--preset biological --ccd
  --n-glycans --repair-sidechains`): canonical-L-PRO-seeded restrained local
  refit of unanchored high-B stub `CYS A285–ALA A286` + `PRO A287 N/CB/CG/CD`
  (fixing `CYS A285 O···PRO A287 N` 2.169 → 4.557 Å and `PRO phi` +72.6° →
  −61.7°, zero fake loop bridging across `278–284`), preserving `ASN A96—NAG
  A501`. Measured via `fdprep receptor`: 2,850 heavy atoms, 356 residues, 0
  incomplete, `receptor.pdbqt` SHA-256 prefix `e3a675e729b4` (byte-identical
  to standalone verification), `inspect-prepared` and Vina direct smoke passed.
- **7M31_TDR** (formally blocked, `recovery22/struct/7m31_audit.{py,json}`):
  `NAP D1106` (40/48 heavy) collides with fully occupied `ASP D342 CB`
  (0.6147 Å across all glycosidic torsions; ≥2.072 Å RMSD displacement of 9
  observed ribose heavy atoms required), plus `GLN D156 NE2—SF4 D1104 FE1`
  (1.037 Å amide-H clash), 16 `SF4` clusters, 49 `ND1 1+` HIS sites, and 17
  zero-occupancy standard residues. Kept strictly blocked.

Metal/cofactor CLI integration (opt-in pinned Vina-only PB2 models, mutually
exclusive across all 14 pinned PB2 flags; raw `source.pdb` preserved
untouched; default strict behavior unchanged; `fdprep_cli.py` checks `'Ni'` in
`heavy_atom_map` and verifies `inspect-prepared` AD4 rejection on every
charge-guarded model):
- **7XRL_FWK** (`--pb2-xrl-model HEADER` with unmodified `--preset biological
  --ccd`): Kabsch transfer from chain B for `ALA E223 O` + `LEU E224` (10
  added heavy atoms, anchor RMSD 0.0072 Å) and `LYS E135 CB..NZ` (5 refitted
  atoms, RMSD 0.0970 Å, clearing 1.302 → 2.984 Å clash with `B12 E301 O5`,
  dropping only spurious `11554–13512` CONECT), 2× `B12` (`91/91` heavy,
  `101/101` CCD bonds, bonded `Co2+` `+0.000` placeholder under
  `cofactor-unassigned-v1`), and 2× isolated `K+` (`pb2-308-ion02`). Measured
  via `fdprep receptor`: 13,543 heavy atoms (13,533 retained + 10 added),
  1,746 residues, 0 omitted, 122 charge differences, `receptor.pdbqt` SHA-256
  prefix `af3506e493dd`, `inspect-prepared` + Vina grid smoke passed, AD4
  rejected (`cofactor-unassigned-v1`).
- **7O1T_5X8** (`--pb2-o1t-model HEADER extended|ppii` with `--preset
  biological --ccd --repair-sidechains --free-thiol`): excludes incomplete
  23/42 CHAPS detergent `CPS A408` (>20 Å from Fe/SF4, recorded in `removed`),
  models 11 `GLU A346–VAL A348` tail backbone atoms + 42 standard side-chain
  atoms, `CYS A401` (`XCF`, tetrahedral NH2 >2.57 Å from `FE2 A402`),
  `CYS A63/67/70` thiolates (`XCY`), `HIS A168=HID`, and `SF4 A409`
  (`Fe=None`, `S=-2`, `+0.000` placeholder under `sf4-unassigned-v1`);
  discloses `GLU A150 CD` occ=0.00. Measured via `fdprep receptor`: 2,904
  heavy atoms (2,851 retained + 53 modeled), 364 residues, 0 omitted, distinct
  `receptor.pdbqt` SHA-256 prefixes `8f034aa620c3` (`extended`) and
  `9e804131bf91` (`ppii`), `inspect-prepared` + Vina grid smoke passed, AD4
  rejected (`sf4-unassigned-v1`).
- **7SUC_COM** (`--pb2-suc-model HEADER` with `--preset biological --ccd`):
  biological preset excludes only `EDO a605` (4 heavy); retains 19,271 heavy
  atoms (0 modeled, 0 omitted), 2× `F43` (`62/62` heavy, `71/71` CCD bonds,
  bonded `Ni1+` `+0.000` placeholder under `cofactor-unassigned-v1` +
  `Element::Ni` as Vina `Met_D`), 6 internal MCR PTMs across 24 peptide bonds
  (scoped `GL3` `C=S` padders omitting only 2 erroneous upstream `HS`
  records), 2× `TP7`, 7× `MG2+`, and 2 zero-occ LYS disclosed. Measured via
  `fdprep receptor`: 19,271 heavy atoms, 2,483 residues, 0 omitted, 162 charge
  differences, `receptor.pdbqt` SHA-256 prefix `77eadb36c28d`,
  `inspect-prepared` + Vina grid smoke passed, AD4 rejected
  (`cofactor-unassigned-v1`).
- **7B2C_TP7** (`--pb2-b2c-no-xenon HEADER` with `--preset biological --ccd
  --repair-sidechains`): `REMARK 280`/`610`-confirmed exclusion of 14
  exogenous pressurized `XE` probes and incomplete precipitant fragment `UWT
  C301` (11/13 heavy; complete `UWT F1103` 13/13 retained), +2 repaired `VAL
  C153/F153 CG2`, 2× `USN` (`64/64` heavy, `73/73` CCD bonds, bonded `Ni1+`
  `+0.000` placeholder under `cofactor-unassigned-v1`), 2× `COM`, 7 internal
  MCR PTMs (26 peptide links), 17 `K+` + 5 `Na+` (`pb2-308-ion02`), 5 `Cl-`,
  1 `Mg2+`, 1 `TRS`. Measured via `fdprep receptor`: 20,714 heavy atoms
  (20,712 retained + 2 modeled), 2,680 residues, 0 omitted, `receptor.pdbqt`
  SHA-256 prefix `e2365757d248`, `inspect-prepared` + Vina grid smoke passed,
  AD4 rejected (`cofactor-unassigned-v1`).
- **7D6O_MTE** (`--pb2-d6o-model HEADER` with unmodified `--preset biological
  --ccd`): explicit opt-in Vina-only spherical `Met_D` approximation for
  `Element::Mo` (`experimental-mo-metd-v1`; not in upstream Vina 1.2.7; AD4
  unconditionally rejected), restoring 2× `MOS` (`MO` `Mo`/`+0.000`/`None`,
  `S` −1, `O1/O2` `OA` 0; `MO–S` single, `MO=O1/O2` double) and 4× `FES`
  (`[2Fe-2S]`, `Fe` `None`, `S` −2, `+0.000`), 16 `FES`-coordinating `CYS`
  thiolates (`XCY`), `FAD` (−2), `CO3` (−2), `CA` (+2), and `141` (0). All 28
  receptor coordination `LINK`s verified noncovalent; 4 external `MTE–MOS`
  `LINK`s (2.36–2.38 Å) explicitly disclosed (Vina `Met_D` has no `Mo–S`
  coordination attraction and gives steric repulsion at ~2.36 Å). Measured via
  `fdprep receptor`: 20,131 heavy atoms (0 modeled, 0 omitted), 2,586
  residues, 10 unassigned metal charges (2 `Mo` + 8 `Fe`), `receptor.pdbqt`
  SHA-256 prefix `c5d33f12bda3`, `inspect-prepared` + Vina grid smoke passed,
  AD4 rejected (`experimental-mo-metd-v1`).
- **7WY1_D0L** (`--pb2-wy1-model HEADER` with unmodified `--preset biological
  --ccd`): explicit opt-in `experimental-mo-metd-v1` model for 2× `MI9`
  oxomolybdenum mesoporphyrin IX (`44/44` heavy, view-only propionate
  `O12/O13` and `O35/O36` order alignment, restoring `MO` `Mo`/`+0.000`/`None`
  + oxo `O` `OA`/`+0.000`/`0` with `MO=O` double and 4 `MO–N` single; all 51
  heavy bonds + propionate resonances validated), 2 axial `CYS A/B 400`
  thiolates (`XCY`, noncovalent), `SYN`, and `SOR`. Measured via `fdprep
  receptor`: 7,444 heavy atoms (0 modeled, 0 omitted), 913 residues, 2
  unassigned metal charges (`Mo`), `receptor.pdbqt` SHA-256 prefix
  `8f3a7ea406d9`, `inspect-prepared` + Vina grid smoke passed, AD4 rejected
  (`experimental-mo-metd-v1`).
- **7RZL_NPO** (`--pb2-rzl-model HEADER od-rot|lys65-rot` with `--preset
  biological --ccd`): biological selection excludes `EDO A302/A305`; preserves
  true `Element::Se` (`vina-se-v1` → Vina `S_P`, no aliasing to sulfur, AD4
  unconditionally rejected) on all 15 internal `MSE` residues (`ALA A0–MSE A1`
  internal peptide bond), validates `CSX B177` (`CB–SG` single, `SG=OD`
  double, `SG–HG` single), explicitly discloses zero-occupancy `MSE B74`
  (8/8 heavy atoms `occ=0.00`), and offers two explicit local minimal
  remediation branches for the `REMARK 500` 1.3006 Å `LYS B65 NZ···CSX B177
  OD` clash (`od-rot`: +145° rotation of partial-occ `CSX B177 OD`;
  `lys65-rot`: `LYS B65` distal `CE/NZ` rotation leaving `CSX B177`
  untouched). Measured via `fdprep receptor`: 3,622 heavy atoms, 444
  residues, 0 omitted, distinct `receptor.pdbqt` SHA-256 prefixes
  `6c11f9ccc38e` (`od-rot`) and `6dc6aab03a00` (`lys65-rot`),
  `inspect-prepared` + Vina grid smoke passed, AD4 rejected (`vina-se-v1`).
- **Formally blocked metal/cofactor target (1/8)**
  (`recovery22/metal/audit_phase2_and_8f4j.json`): `8F4J_PHO` (485 missing
  heavy atoms across 62 structural lipids/pigments including disconnected
  fragments and missing sugar/carboxylate headgroups).

Recovery 22 accounting: 14 additional PB2 targets now have explicit opt-in
pinned CLI models (3 Tier-A, 4 Tier-B, 7 metal/cofactor; `fdprep_cli.py`
checks `'Ni'` and `'Mo'` in `heavy_atom_map` and enforces `inspect-prepared`
AD4 rejection across all 8 full-receptor charge-guarded models: `7TOM`, `7O1T`,
`7XRL`, `7SUC`, `7B2C`, `7D6O`, `7WY1`, `7RZL`), bringing the historical
experimental full-receptor union to **306/308** while keeping 2 full-receptor
targets formally blocked (`7M31_TDR`, `8F4J_PHO`) with reproducible audits.
Strict default receptor preparation (`275/308`) and docking benchmarks are
unchanged.

### Pocket-cropped receptor mode (`scope: pocket-cropped-v1`)

Opt-in, fail-closed pocket cropping (`tools/fdprep_pocket.py`) prepares a
pocket-local receptor representation explicitly separated from full-receptor
preparation (`scope: "pocket-cropped-v1"` in `receipt.json`, untouched
`source.pdb`, `REMARK FerrumDock pocket-crop ...` in PDBQT, and
`pocket-crop=<sha256>` in `fdmol` `preparation_options`):

- **General CLI** (`tools/fdprep receptor SOURCE -o OUT --pocket-box BOX_JSON
  [--pocket-margin A]`): default margin `10.0` Å, strictly rejecting
  `< 8.0` Å (full Vina interaction cutoff outside every box face). Retains
  whole residues plus covalent closure (`CONECT`/`SSBOND`/non-metal `LINK`),
  bridges short `<= 2`-residue polymer gaps to prevent cap collisions, and caps
  artificial polymer cuts with exact observed crystal coordinates (`ACE` from
  dropped `i-1` `CA/C/O`, `NME` from dropped `i+1` `N/CA`; zero invented heavy
  coordinates, zero fake zwitterionic terminal charges). Mutually exclusive
  with all pinned PB2 models; `--pocket-margin` fails closed without a pocket
  flag.
- **Mathematical equivalence control** (measured via `tools/fdprep receptor` on
  `6YQW_82I`, `--preset protein-only --pocket-box --pocket-margin 10.0`):
  90 kept residues, 4 boundary caps; Vina `--mode direct` and `--mode grid`
  both yield `|E_full - E_cropped| = 0.000e+00`.
- **7M31_TDR pocket** (`--pb2-m31-pocket HEADER BOX_JSON [--pocket-margin A]`
  with `--preset biological --ccd`): excludes distant full-tetramer defects
  (`NAP D1106` 55.8 Å, `GLU C520/C893` 48.8–56.7 Å, `GLN D156`/`SF4 D1104`
  36.6–38.3 Å, all 32 distant incomplete residues), keeps `FMN D1108` (`31/31`)
  and `SF4 C1103` (`8/8`, 4 `XCY` thiolates `C963/986/989/992`, `HIS D673=HIE`,
  `Fe=None`, `S=-2`, `+0.000` placeholders under `sf4-unassigned-v1`), and
  explicitly discloses zero-occupancy `D676/D677`. Measured via `fdprep
  receptor`: `391` kept residues, `33` caps, `2,992` heavy atoms (`2,992`
  retained, `0` modeled), `4` unassigned `Fe`, `receptor.pdbqt` SHA-256 prefix
  `7641e85c1fca` (byte-identical to standalone verification),
  `inspect-prepared` + Vina direct/grid + CPU `dock` smoke passed, AD4
  unconditionally rejected (`sf4-unassigned-v1`). Full `7M31_TDR` remains
  formally blocked.
- **8F4J_PHO pocket** (`--pb2-f4j-pocket HEADER BOX_JSON [--pocket-margin A]`
  with `--preset biological --ccd`): excludes distant `OEY`/`FME`/`HEC`/`HEM`
  and incomplete standard residues, retains all `12` complete `CLA`, `2` `PL9`,
  `4` `LHG`, `BCR`, `BCT`, `STE`, `FE2`, completes `5` tail-only incomplete
  lipids (`LMG D407`, `DGD C517`, `DGD H102`, `SQD A615`, `DGD C516`: `18`
  terminal alkane carbons from CCD geometry, `>= 2.50` Å clearance), explicitly
  excludes and discloses only `3` disconnected boundary lipids (`LMG:B:621`,
  `LMG:D:409`, `SQD:F:102`, 0 links, `>= 13.59` Å from `PHO`), sets metal-donor
  `HIS` unprotonated, and restores all `12` `CLA Mg` to `formal=None`, `+0.000`
  placeholders under `cofactor-unassigned-v1`. Measured via `fdprep receptor`:
  `475` kept residues, `64` caps, `5,179` heavy atoms (`5,161` retained + `18`
  modeled), `12` unassigned `Mg`, `receptor.pdbqt` SHA-256 prefix
  `f03d0d962f61` (byte-identical to standalone verification),
  `inspect-prepared` + Vina direct/grid + CPU `dock` smoke passed, AD4
  unconditionally rejected (`cofactor-unassigned-v1`). Full `8F4J_PHO` remains
  formally blocked.
- **Combined PB2 accounting**: **306 full-receptor + 2 pocket-cropped
  (`scope: pocket-cropped-v1`) = 308/308** experimental PB2 receptor models
  (`fdprep_cli.py` enforces 19-flag PB2 mutual exclusivity and `inspect-prepared`
  AD4 rejection across all 10 charge-guarded models); full-receptor union
  remains `306/308` and strict default baseline (`275/308`) is unchanged.

### Round 23 — original PDB audit and explicit replay branches

[Acceptance ledger](quality-round-23.md). `raw_heavy_delta` for pinned PB2 and
pocket routes compares original PDB to export, independently of the legacy
`retained_heavy_atoms` intermediate. `common_element_xyz` counts equal element
and coordinate tuples with multiplicity. Named displacements can also be
permutations of equivalent atoms. `conect_unmapped` distinguishes unmatched
endpoints from `conect_absent_from_bonds` among mapped atoms. Neither is
permission to disconnect a residue; this audit does not infer bond order,
classify metal coordination, or verify every header LINK.

`--pb2-xrl-model` now also requires `--xrl-nonbonded-hypothesis`: the branch
intentionally does not retain the deposited 11554–13512 LINK/CONECT and is
**not** strict original-connectivity preparation. The discrepancy is checked
against both source and exported graph and explicitly marked in fdmol.

Additional opt-in routes (`--preset biological`, matching pinned inputs and
`--ccd`, see `benchmarks/posebusters_v2/replay_receptors23.py` for full flags):

- `--pb2-rni-free-ace HEADER`: two unlinked C2H4O hypotheses, not peptide caps.
- `--pb2-w06-mse HEADER`: six internal MSE and 11 peptide links, native Se,
  Vina-only `vina-se-v1` with AD4 rejection.
- `--pb2-completion MODEL HEADER` with `--repair-sidechains`: `ser00` models
  both 7AFX SER263 stubs (+10; no inference of absent 264–266 or terminal
  chemistry), `nad130` places the missing 7XPO NAD B401 ring (+8, cis amide,
  130°), `olc-forward` completes 6XBO OLC/2PE (+187, ascending site order).
  These are fixed, underdetermined experimental branches, not observations.
  The original file is never replaced. All five independently regenerated
  PDBQTs matched the corresponding historical model bytewise.

### Multi-ligand state-library and screen aggregation

`tools/fdprep state-library SOURCE -o OUT_DIR [--enumerate-stereo]
[--tautomers] [--conformers N] [--conformer-rmsd A] [--conformer-relax none|mmff94s]
[--conformer-pool N|auto] [--seed N]
[--receptor REC.fdmol --box-json BOX.json [--screen-seed N]]` expands a
multi-record `.smi` (`SMILES` or `SMILES ID`) or `.sdf` into a single native
verified `prepared-library` (`prepared-library.{manifest,pack}`) plus full
parent/state/conformer lineage in `state-library-receipt.json`
(`fdprep-state-library-v1`) and, when `--receptor` and `--box-json` are
supplied, a ready-to-run `screen-manifest.json` (`fd-screen-manifest-v1`)
referencing zero-based `ligand_row` indices for simultaneous shared-grid
`ferrumdock screen` execution.

- **Chemistry bounds**: expands only unassigned tetrahedral R/S and
  double-bond E/Z centers (preserving all specified stereocenters) and
  same-charge tautomers (`fdprep_states` primitives). Generates ETKDGv3 3D
  conformers (`1..16` per chemical state) and deduplicates redundant heavy-atom
  conformers within each `(parent_id, chemical_state)` via proper-rotation
  Horn/Kabsch symmetry-aware RMSD (`--conformer-rmsd`, default `0.5` Å; `0`
  disables). Symmetry matching uses chirality, retaining stereo-defining H in
  the graph and projecting permutations to dense heavy coordinate indices.
  Discard matches that exchange atoms with different total hydrogen counts,
  formal charges, isotopes, radical counts or aromaticity. In particular a
  plain aromatic `n` is not interchangeable with `[nH]` (Q38).
  When deduplication is needed, more than 512 graph matches now fail closed
  rather than silently using an incomplete permutation set. Set the threshold
  to zero to explicitly keep all attempts instead.
- **Optional conformer relaxation**: `--conformer-relax mmff94s` minimizes each
  all-atom ETKDGv3 SDF conformer before heavy RMSD deduplication. Default
  `none` leaves the embedded coordinates unchanged. Missing MMFF parameters,
  nonconvergence in 1,000 iterations, nonfinite or increased energy, disconnected
  inputs and changed connectivity, charge or 3D stereochemistry are rejected;
  there is no UFF fallback. Each attempt has a relaxation report, including
  before/after energies in kcal/mol when available, in the opt-in receipt.
  A parent without surviving conformers blocks publication. These energies
  are not binding scores or cross-state relative populations. Without pooling,
  keep first accepted representatives, not necessarily the lowest-energy
  member. [Q33 diagnostics](conformer-33.md) separately study energy-sorted banks.
- **Optional diverse starts**: `--conformer-relax mmff94s --conformer-pool auto
  --conformers 8` tries 16, 64 or 128 structures per state based on RDKit
  flexibility, then exports **up to** eight without repeating structures.
  Alternatively specify an integer pool at least as large as the output limit.
  Requires positive RMSD threshold. Total attempts across all states must not
  exceed 128 per parent. [Selection and receipt details](ensemble-64.md#opt-in-library-selection-2026-12-29).
  Attempt IDs may exceed 99 and have gaps. Use `row` for prepared-library order.
- **Limits and validation**:
  The parent input is bounded at 64 MiB and 10,000 parents; this is not
  constant-memory streaming. Deterministic task IDs (`<parent_id>__s<state:03d>_c<conf:02d>`),
  fail-closed verification via `ferrumdock inspect-prepared` and
  `prepared-library verify`, and atomic publication.
- **Aggregation**: `tools/fdprep aggregate STATE_LIB_OR_RECEIPT --screen-dir
  SCREEN_DIR -o OUT_DIR [--binary PATH] [--allow-failed]` runs in pure Python
  without requiring the chemistry environment (and without requiring `ferrumdock`
  on PATH). It joins `state-library-receipt.json` with completed `ferrumdock
  screen` outputs in both standard `tasks/<task_id>/scores.tsv` (`tasks-tsv`)
  and single-file `--result-db` (`results.parquet` via `pyarrow`, `ferrumdock
  export` when `--binary` is available, or `batch_summary.tsv` fallback with
  explicit `result_source_layout` provenance). A `dof-v1` screen requires
  all three digest-checked tables and native `--binary` export. Compact
  exports omit box penalty and feasibility, represented as null, not zero
  or false. Full export requires temporary disk space and is not a streaming
  reader. The command publishes `aggregated.json`,
  `aggregated.tsv`, and a normalized, indexed SQLite database
  `aggregated.sqlite` (`metadata`, `parents`, `chemical_states`, `conformers`,
  `screen_tasks`, verified with `PRAGMA foreign_key_check` and `PRAGMA
  integrity_check`). Missing or unexpected task IDs, score mismatches, and
  failed tasks fail closed (use `--allow-failed` only for explicit partial
  audits; failed tasks remain in every denominator).
- **Scientific scope**: exploratory enumeration and aggregation only. Docking
  scores alone do **not** establish stereoisomer or tautomer thermodynamic
  populations, relative internal tautomer free energies ($\Delta G_{\text{taut}}$),
  or pKa/pH protonation states.
- **Measured CLI end-to-end check** (`tools/fdprep state-library` →
  `ferrumdock screen` CPU against `fixtures/mini_receptor.fdmol` → bare system
  `python3 tools/fdprep aggregate`): 3 parent SMILES (`CC(O)F`, `CC=CC`,
  `C[C@H](O)F`) with `--enumerate-stereo --tautomers --conformers 2` expanded
  to 5 chemical states / 10 attempts, deduplicated 5 redundant conformers at
  0.5 Å, packed 5 verified rows + `screen-manifest.json`, completed 5/5 tasks
  under both standard `tasks/` and `--result-db`, and aggregated identically
  across `tasks-tsv`, `result-db-ferrumdock-export`, and
  `result-db-batch-summary` (`parents=3, states=5, confs=5, tasks=5` in
  `aggregated.sqlite`).

### Residue completeness 19 — plan

Inventory all 308 original PDBs for missing standard-residue heavy atoms,
zero occupancy, numbering gaps and broken peptide geometry. Distinguish
missing coordinates, whole unobserved residues and preparation omissions;
a numbering gap alone does not establish sequence identity. Compare the
selected, repaired and exported receptor, not just Meeko's omission list.
Test opt-in same-structure chain transfer for incomplete glycine backbone
at observed chain boundaries. Require local sequence and geometry agreement,
proper rotations, source retention, no gap bridging, collision checks,
explicit added-atom provenance and a fresh native readback. Keep unsupported
cases visible. Never substitute a pose-generation result for preparation.

`tools/fdprep residues receptor.pdb -o new-audit` writes `residues.json`
without CUDA or a preparation binary. For the 20 standard ATOM residue
types, it inventories absent backbone and side-chain heavy names, zero
occupancy separately, and flags numbering jumps and absent or atypical
C–N distances across successive standard records. It does not infer missing
residue identities. `TER`, other residue classes and chain changes break
that adjacency check. OXT is excluded; a present atom is not necessarily
well placed. `receptor --require-complete-residues` checks residue keys,
order and required names after repairs, prior to the existing export and
native verification. This is not a full-sequence or loop completion test.

`receptor --repair-gly-start A:344 B` explicitly requests an experimental
chain-start GLY N reconstruction, not an inferred peptide to a missing
preceding residue. Require five matching contiguous standard residue names,
intact local peptide geometry, proper-rotation alignment of 11 anchors
(RMS <0.15 Å, max <0.30 Å), donor azimuth, canonical N–CA length/angle,
contact checks and exactly one exported heavy neighbor (CA). The standard
residue check is mandatory in this mode. On 7PJQ, fresh biological native
preparation with the existing side-chain and component options retained
2,605 heavy atoms and modeled 54 including the N. The 329 represented
standard residues had 18 incomplete sites before and zero after, no
omissions. `inspect-prepared` passed. This integrates an earlier experimental
method, not a new target. Analogous 11-or-fewer-anchor fits on 7A9H and
8F8E gave RMS 1.020 and 1.156 Å; no transfer there.

19b plan: integrate the opt-in 8F8E GLY1390 C/O/OXT hypotheses only
with pinned DBREF, SEQRES, REMARK 470 and source evidence. Reproduce all
72 grid decisions and run every feasible branch through native preparation.
Require both terminal graphs, charge and O/OXT identity after Meeko; reorder
only the template input view. Do not select a branch from scores or RMSD.

`receptor --repair-gly-end HEADER az090-pl030` is an explicit 8F8E
example, not a preferred state. `python tools/fdprep_gly_end.py --source
SOURCE --header HEADER --out-dir NEW_DIR` lists the grid and writes only
hypotheses; pass the original SOURCE, not an augmented file, to `receptor`.
The biological pilot retained 4,633 heavy atoms and added 96 (including
two OXT); 29 of 593 standard residues flagged before, zero after. Both
VAL–GLY peptide links and the OXT −1 carboxylate graphs passed. This
is an imposed terminal state, not a pKa estimate. Tools regression with
the pinned 8F8E fixture: 213 passed, five skipped, including negative
controls for swapped oxygen identity, charge and lost peptide connectivity
among the passes.

19b result: 16/72 grid cells rejected for clearance, 56/56 remaining
branches independently prepared and passed `inspect-prepared` and exported
terminal graph readback. All had the pilot atom and residue counts, no
omissions and distinct PDBQT hashes. Production Python files matched the
run snapshot. Archive CRC and all 112 receptor hashes rechecked; ZIP SHA-256
`1490782489945e15411fbb5fda72db2a37899f4918b137961bc3b420742fa2a2`.
One previously modeled target, not 56 independent successes or a new dock.

`residues19/panel.py` checked all 308 input receptor hashes. Of 192,487
standard ATOM residues, 2,243 in 152 targets lacked expected names (8,208
side-chain and 22 backbone names); 15 structures also had 378 zero-occupancy
standard heavy sites. Of the 22 backbone flags in 15 residues across 13
targets, two GLY N flags are **not** missing atoms. Fresh 7P1F readback
confirmed SNN N1 serials 835 and 3792 shared with B129 and A129. Require
`fdprep_snn.validate` before accounting for those names, never add another
N. The checked 7P1F PDBQT matched the earlier biological PDBQT bytewise.
338 peptide warnings in 139 structures include 335 numbering jumps; these
are not counts of missing loops.

`residues19/native.py` read back 278 native receptor outputs (275 presets13,
two prep18 v3 and 7PJQ chain1). Original inputs had 1,857 flagged residues
in 131 targets. The worker's `selected.pdb` already includes backbone
repairs, so its 1,854 flags are not the raw baseline. Reconciled each
original missing name to a unique non-source exported serial (6,895 atoms:
6,889 side-chain and six backbone) or the two validated SNN shared N1 sites.
No unresolved standard heavy names or omitted residues among the 158,277
represented standard residues. 308 peptide warnings remain in 126 structures.
The other 30 targets are outside this panel; 21 have 386 flagged residues.
This is neither whole-sequence completeness nor geometric validation.

The separate `residues19/headers.py` inventory covers only 41 locally pinned
headers: 38 PDB REMARK 465 and three mmCIF author-chain lists (empty trailing
`loop_` marker stripped only in memory after digest verification). 39 list
2,146 unresolved polymer residues, including 37 on 7PJQ. This counts header
records, not additional confirmed gaps in the prepared subset. The other
267 have unknown full-sequence coverage, not zero missing residues.

### Receptor preparation 18 — native inputs only

Do not count coordinate placement as a preparation fix. Reproduce failures
from original inputs. Investigate an explicit, separate source-annotation
hypothesis for complete generic histidines with charged ring N. Require
independent site-by-site input and output checks, preserve observed H and
heavy atom identity, reject conflicts, record template choices, and inspect
the actual published receptor with the native executable. A literal charge
hypothesis is neither a pH assignment nor validation of the annotation.
A literal all-HIP hypothesis is rejected before preparation: it would
place protons against four Zn coordination sites in 7Q25; A388 HD1 also
approaches A365 HD1 to 1.172 Å. Test a separate opt-in model on the two
pinned source files only, retaining original PDB and every source charge
alongside the model. Require unchanged observed ring hydrogens, check
new H against neighbors and verify Zn donors. For unobserved sites label
6YSP A80 as an N-terminal charged hypothesis and 7Q25 A388 as a neutral
HE2-only hypothesis (HD1 clash). Neither is a pKa prediction or a strict
charge-preserving result. No change to default preparation. The 7ZTL amide conflict stays blocked;
do not erase an explicit charge to make the template fit.

`prep18/v1` (initial model snapshot) produced native receptor PDBQT and
fdmol for both targets; independent `inspect-prepared` passed. 6YSP retained
7,296 observed heavy atoms, added 78 and preserved 11 observed ring H;
7Q25 retained 10,148, added no heavy atoms and preserved 37 ring H. No
residue omissions. Independent readback found 70/104 explicit charge-site
differences: 58/66 ARG NH2→NH1 (same residue charge), 11/38 HIS ND1
neutral in the model, and 6YSP LYS C343 unexpectedly assigned LYN despite
NZ 1+. This snapshot is diagnostic only. Follow-up: verify the added-H
clash and Zn contacts, request protonated LYS for the source-marked C343
and verify NZ charge and three attached H before publication.

`prep18/checked/v2` passed the independent native readback with the same
PDBQT hashes. For 7Q25 the alternate A388 HD1 was estimated at 1.189 Å
from A365 HD1; the tested model adds HE2 only. The four A/B 361/365 NE2
sites retained no attached proton, with observed NE2–Zn distances of
2.110, 1.918, 1.980 and 1.973 Å. This does not qualify coordination
energies. The C343 fix is not part of this snapshot.

`prep18/lys/v3` supersedes both probes. Use `--pb2-his-model ENTRY HEADER`
with the pinned 6YSP or 7Q25 source/header, `--preset biological`, the
usual repair/CCD options, and neither `--his-ph` nor `--histidine`.
6YSP C343 now exports LYS NZ +1 (serial 8525) with three polar H
(8526–8528). Both receptors passed `inspect-prepared` again; no residue
omissions. 7Q25 PDBQT and fdmol hashes are unchanged from v2. Differences
at explicitly charged source sites now comprise 58/66 ARG NH2→NH1 and
11/38 HIS ND1→neutral respectively. The v3 ZIP includes original source,
receipt, native prepared inputs and the per-atom differences. Only these
two exact inputs are supported under this opt-in hypothesis; 18 of the
20 historical receptor exclusions remain unresolved.

### Observed-coordinate placement 17 — preregistered exploratory panel

Run the 20 disjoint recovery16 exclusions, seeds 42–46, up to nine rigid
placements per seed. This is a separate CPU geometric baseline, not Vina,
not the native `geometry` command, and not chemical recovery. Use the
unaltered starting conformer with proper rotations only. Read the crystal
ligand solely in an independent box-building step. No receptor atom typing,
repair, pH inference, link edits, or reference-guided branch selection.
Retain every source record; distinguish zero-occupancy sites as unobserved
and report their contacts separately. Include positive partial occupancies
at full weight. Use element radii, ligand surface contact and overlap only;
no energies. Require in-box heavy coordinates, contact with at least three
receptor heavy atoms, minimum heavy distance ≥0.75 of summed vdW radii,
all explicit H pairs involving H ≥0.60 of summed radii, and ≥2 Å direct
heavy RMSD between outputs within a seed. Independently recheck exported
SDF, original graph, stereo, all distances and input hashes. Report missing
modes and failures, including cases in which an actual coordination bond
may be excluded by the distance rule. Do not add to native or official SR.

Rigid v1 verified 18/20 targets, 89/100 seeds and 643 poses.
PoseBusters 0.6.5 redock evaluated all 643: 637 valid, with protein volume
overlap failures for 7TOM (3), 7B2C (2) and 6YSP (1). All 89 nonempty
runs had a valid pose. A same-pose validity and ≤2 Å symmetry RMSD hit
occurred in 31/100 planned runs across 7 targets. Search
required ≥3 distinct positive-occupancy receptor heavy sites within 4.49 Å;
all 643 exported poses also had ≥3 ATOM-record heavy contacts within 4.5 Å.
Four had a zero-occupancy heavy contact within 4.5 Å. Seven had some
zero-occupancy atom overlap including H. Direct diversity does not guarantee
symmetry diversity: 34 poses had an earlier same-seed pose within 2 Å by
chirality-aware receptor-frame symmetry RMSD and 383 had one in earlier
seeds. These are counts of poses, not pairs or independent clusters.
Rechecked the 20 IDs as the complement of 283 + 5 and the source reference
hashes, 5 Å face padding and 20 Å minimum extent. Two targets
(7D6O, 8F4J) had no rigid placements; 7Q27 had four successful seeds.
Follow-up 17b: separately test the three incomplete targets at all five
seeds, using rigid rotation/translation plus acyclic single-bond torsions
from the original ligand. Keep box, contacts, H, heavy overlap and diversity
gates unchanged. Do not fit to reference coordinates or relax metal limits.
Check intraligand contacts, covalent geometry, stereochemistry and PB
separately; no state selection based on RMSD. Do not pool ranks with v1.

17b produced 43/45 for 7D6O, 45/45 for 7Q27 and 0 for 8F4J across
640 starts for the latter. PoseBusters 0.6.5 redock evaluated all 88
outputs: 28/43 valid for 7D6O and 45/45 for 7Q27. The 15 failures were
protein volume overlap. All ten nonempty seeds had a valid pose, but none
passed both validity and ≤2 Å symmetry RMSD (best valid 2.39445 and
3.32553 Å respectively). The shortest 7D6O Mo–S distance was 3.032 Å;
the two-S coordination was not reproduced. 17c: for 8F4J only, first position the ring
system, then grow the long ester side chain by bounded torsion branching
and jointly refine all coordinates via rigid-body and torsional degrees of
freedom. Fragment masking is for initialization only. Verify the complete
ligand against the unchanged 17b criteria. No ligand reference coordinates
in initialization, branch ordering, optimization or selection.

17c placed 9/4/4/3/5 complete 8F4J ligands at seeds 42–46 after 384
core starts per seed and bounded side-chain growth. Exported-geometry
verification passed for 25/25. Best per-seed symmetry RMSD was 1.90544,
2.06492, 1.74891, 1.75036 and 2.00357 Å; three seeds had a ≤2 Å hit.
All poses had ≥3 positive-occupancy ATOM-record contacts within 4.5 Å.
One pose had a symmetry-equivalent neighbor within 2 Å in the same seed.
Post-hoc PoseBusters 0.6.5 reported 25/25 valid and three joint seeds,
with `Cannot assign bond directions!` warnings. These are ligand-placement
diagnostics, **not** a prepared receptor. The 8F4J native input still fails
on linked FME and HEC templates. Six FME–GLU peptide links and four
CYS–HEC thioether links occur in the source header; supporting these alone
would not validate the remaining pigment and metal complexes.

Across 17a/b/c, 20/20 targets and 100/100 distinct target-seed combinations
had output. 104 of 120 protocol runs were nonempty (756 exported poses,
not 756 distinct clusters). Archive `placement17/all20/all20.zip` SHA-256
`12a8ef56e9b434720bfbf1871781e7c273ffd3c67a2c621bb5c42d6c8eaf024e`.
The disjoint union 283 + 5 + 20 = 308 means only **some coordinates exist**;
no native chemical-preparation coverage, accuracy or engine changes.

### Receptor recovery 16 — plan

Use Antigravity for independent review of the 20 remaining PB2 targets.
Prioritize 6YSP A80 and 7Q25 A388: audit deposited charge annotations,
explicit ring H and cross-links before trying an explicitly labeled
protonated hypothesis. Do not neutralize recorded charges, choose a state
by docking outcome, or equate one pH with a unique microstate. Review
backbone, glycan, adduct and cofactor blocks separately. Use fresh source
hashes, heavy-atom/charge reconciliation and seeds 42–46. Keep exploratory
output independent of the frozen primary benchmark.

The explicit `--histidine` and `--his-ph` tie paths now check original
ring charge annotations before accepting a neutral assignment. For HIP,
require both observed ring nitrogens, at most one annotated `1+`, a +1
ring in the exported formal-charge graph at the annotated N if specified,
and one retained polar hydrogen per N with its own parent (0.8–1.2 Å,
exclusive). PDBQT partial charges are not formal charges. This guard does
not cover automatic template matches at other sites: the research panel
requires a separate all-HIS audit. Meeko 0.8.0 HIP places the formal charge
on NE2; RDKit can represent the alternative ND1 resonance form, but this
alone is not evidence for a doubly protonated ring.

`recovery16` stock-template diagnostic (snapshot before the guard): both
manual HIP preparations completed, with no automatic pH decisions. The
6YSP and 7Q25 exports retained 7,296 and 10,148 observed heavy atoms and
added 78 and zero respectively. At both queried sites, readback found one
polar H per ring nitrogen but formal +1 on NE2 instead of ND1. The other
48 sites (11 HIE in 6YSP, 23 HID and 14 HIE in 7Q25) exported neutral
rings despite ND1 `1+` annotations. Thus 0/50 site charge locations matched;
this is a source-template conflict, not evidence that all 50 sites should
be doubly protonated. Neither export was promoted for docking.

`recovery16/v2` isolated RDKit resonance probe: NHIP_ND1 at terminal
6YSP A80 and HIP_ND1 at internal 7Q25 A388 each yielded ND1 +1, NE2 0
and one polar hydrogen attached to each N. The 6YSP probe also changed
the terminal amine template, so it is not a resonance-only comparison.
No automatic pH decision was made. The other 11 and 37 annotated sites
still exported neutral; only 2/50 matched source charge placement. The
probe does not justify forcing all histidines to HIP. No docking promotion.

### Ligand-state experiments — plan

1. Run the five PB2 identity exclusions separately with unchanged start SDFs,
   fresh biological receptors and seeds 42–46. Crystal coordinates define
   the box only. Validate pose counts, input hashes and atom correspondence;
   keep these runs out of primary RMSD, PB and fully matched coverage.
2. Separate same-state ETKDG conformers from unspecified stereoisomer
   enumeration. Preserve assigned stereochemistry and formal charge; never
   invert a specified center to match the reference. Bound counts, record
   failures, and verify stereochemistry from exported 3D coordinates.
3. Audit tautomer enumeration separately, without treating a tautomer score
   as pKa or a population at pH 7.4. Only use explicit, independently
   validated protonation hypotheses if a qualified pH model is unavailable.

`tools/fdprep states ligand.smi -o states --enumerate-stereo --tautomers
--conformers 4 --seed 42` is an exploratory, single-molecule alternative to
`ligand`. A single SDF also works. It regenerates coordinates, so keep the
unmodified input as a separate baseline. Only unspecified sites may branch
(up to four; no sampling a larger set); assigned configurations must survive.
Tautomer enumeration is opt-in, formula/charge preserving, capped at 32
products and 256 transformations. Incomplete enumerations contribute no
alternatives. Products changing stereo or requiring new stereo, and cases
where `RemoveHs` retains explicit H, go to review rather than silent edits.

ETKDGv3 uses 1–16 seeded attempts per state (128 attempts total maximum).
Attempts need not yield distinct conformers. Re-perceive stereo in 3D,
check the SDF round trip and PDBQT-rounded retained coordinates, and run
native `inspect-prepared`. The receipt separates failed attempts, review
notes and accepted directories. No reference pose is read. No pH weighting
or automatic charge change: receptor `--his-ph 7.4` cannot assign ligand
protonation. A protonation hypothesis requires a separately justified input.

The five identity exclusions all had assigned stereo. Four seeds per
molecule yielded 20 native-validated conformer inputs, **zero** alternative
stereoisomers or approved tautomers. These are not new targets or an
identity repair. The two explicit-H imines were protected from tautomer
editing; other candidate changes failed conservative state checks.
After explicit-H enumeration was added, all 20 SDF and PDBQT hashes
reproduced. In pinned RDKit, `CC=N` was flagged before and after `AddHs`,
but the H-free enumerator did not resolve it. Explicit-H enumeration gave
two distinct imine states and two native-validated conformers of each.
`N=C(N)N` changed its potential stereo set after hydrogen expansion and
was deferred. A reflected 3D control with unchanged tags was rejected.
These checks apply to `states`; the original single-input path is separate.

**PB2-308-v1 states15, separate start-only experiment.** For 5SAK_ZRY,
6XHT_V2V, 7B94_ANP, 8D5D_5DK and 8G0V_YHT, freshly prepare the supplied
start SDF without embedding or state changes, and biological receptor
(identical PDBQT to presets13). Only the box uses reference coordinates.
Speed52 CUDA ordered MC, 1,024 chains × 15 proposals, local 128, seeds
42–46: 25/25 runs, 50,919,247 evaluations and 225 poses. All 75 artifact
hashes checked. Reassigning stereo from mapped PDBQT coordinates on the
start graph, and independently reading the native SDF, matched the start
identity 225/225. Maximum SDF vs PDBQT coordinate difference 0.00050 Å.

These five remain excluded from reference-matched evaluation. The 283
prior multi-policy targets and five disjoint exploratory targets give
288/308 with some pose output, **not** 288 matched or correct predictions.
No change to prep12's 273 or its accuracy denominators. The 20 new ETKDG
conformer inputs were not used for these runs.

### Element inventory and experimental CPU geometry

`tools/fdprep elements receptor.pdb -o inventory` writes `elements.json`.
It reads explicit PDB element columns 77–78, **not** atom names, and
records atomic number, atomic weight, covalent and van der Waals radii as
reported by the pinned RDKit periodic table, units, per-element atom and
residue counts, raw atom lines and a source digest. The table spans Z=1–118;
reported radii may be generic placeholders. It is not a registry of 118
supported scoring types. Inputs with unresolved altlocs, D/T, unknown
symbols, ambiguous identities or multiple models require prior review.
No native binary is required for the inventory.

PB2-308-v1: all 308 receptor hashes matched; the inventory agreed with an
independent fixed-column count of 1,810,667 ATOM/HETATM records across
25 elements. B (5), Ni (4), Se (21), Mo (4) and Xe (14) total 48 atoms in
seven distinct targets, including both Ni and Xe in 7B2C. These are counts
of observed atoms, not parameter or docking coverage.

**Qualification plan**

Keep ordinary Vina preparation and scoring unchanged. Inventory elements by
atomic number from the pinned external chemistry toolkit (not by atom name).
For explicitly selected, intact, separate components only, investigate a
receptor-only steric field in addition to the typed protein. Keep original
records, formal charges, connections and source identity. Never infer a
metal's charge, substitute another element or claim metal coordination
accuracy. Parameter availability is not qualification: start with a narrow
reviewed radius table, reject unsupported or ambiguous selections and test
repulsion, gradients, native search and provenance independently. Label the
result an experimental pose-generation objective, not a Vina affinity.

First implementation target: a paired CPU-only `geometry` experiment using
existing fixed-point lower-distance windows, not a modified Vina grid.
Require explicit component names, full heavy-atom pair coverage, existing
connectivity and proximity gates, and `--require-restraints` after direct
minimization. Keep the typed subset temporary to prevent accidental use as
a complete receptor. Inspect every final window with native FP64 checks.
GPU and analog chemistry require separate qualification.

```sh
tools/fdprep geometry receptor.pdb --obstacle XE --ligand-sdf ligand.sdf \
  --geometry-header "$ENTRY" "$SHA256" header.pdb \
  --box-json box.json --binary /path/to/ferrumdock -o geometry-run
```

`geometry` runs **one paired CPU docking job**, not an ordinary preparation
or a screen. Repeat `--obstacle RESNAME` to include every occurrence of the
named HETATM component in the geometric model instead of the typed receptor.
Use only for reviewed non-polymeric sites. Cross-residue links, likely
contacts, unknown elements and ambiguous partitions block the run. For
**all** obstacles provide `--geometry-header ENTRY SHA256 PDB_HEADER` with
independently verified entry and digest. The coordinate-free PDB header
(≤2,000,000 bytes) must have matching HET identifiers/counts and no LINK
or REMARK 610 missing-atom record at these sites. Heavy obstacle occupancy
must be positive and ≤1. These checks cannot establish CCD completeness or
exclude unannotated coordination. The recovery16 header replay rejected
7XPO NAD B401 (REMARK 610) and 7D6O MOS (LINK); 7RNI ACE passed header
validation only. Older geometry pilots used less restrictive header checks. Do not use for metal-binding hypotheses.
Provide
a separate receptor PDB, a single ligand SDF and a native box JSON. The
remaining receptor uses `biological` by default; `custom` is also available.
No automatic downgrade of a failed native type. Do not use a partial complex
or missing atoms as evidence for an intact cofactor. Original PDB bytes,
including hydrogens, charges and connectivity, are copied to `source.pdb`.
Only supplied obstacle heavy atoms contribute exclusion points. No obstacle
repair, charge inference, donor assignment or covalent/coordination model.

Experimental rule: for each obstacle heavy site and retained ligand heavy
site, set a minimum separation of 0.75 times the sum of pinned RDKit
`GetRvdw` radii (Å), with flat-bottom force constant 10 kcal/mol/Å² and
upper bound 1e6 Å. The scale and stiffness are hypotheses, not calibrated
chemistry or a PoseBusters pass criterion. Every pair must fit the native
4,096-window, 1 MiB limits. The CPU Vina grid search includes the penalties;
direct minimization releases them, then native `--require-restraints`
checks all distances before output rounding. `poses/` scores **exclude**
obstacles. Do not interpret them as affinities or compare them as full
receptor scores. `receipt.json` records the site split, atom serials,
radii, hashes and pair count; `restraints.json` and `box.json` capture the
actual windows and box. The wrapper also recomputes the minimum margin
for every exported PDBQT model against every lower bound, accounting only
for 0.001 Å coordinate rounding. A failed job publishes no partial receptor.

**Eight-case pilot, seed 42** (8 chains, 15 proposals, local 128, CPU):
initially 4 models for 7D6O, 4 for 7XPO and 9 for 7RNI. Reject the 7D6O
run: the archived PDB header links MTE sulfur to MOS molybdenum at
2.36–2.38 Å, incompatible with the experiment's 2.925 Å minimum. The
supplied protein PDB alone did not expose these links. The other two are
observed-site controls only: an incomplete NAD and remote ACE sites do not
demonstrate a chemically correct binding environment. 6XBO exceeded the
pair cap; 7SUC, 7WY1, 7B2C and 7Q27 failed contact checks. No primary
benchmark coverage gain is claimed.

With the header guard enabled, a fresh run on the same eight cases rejected
7D6O before docking and reproduced the other five blocks. 7XPO (2,880
windows) and 7RNI (186) reproduced all 13 poses byte-for-byte in PDBQT.
Minimum exported distance minus lower bound was +1.164 and +13.354 Å,
respectively. The latter control is far from contact. Both remain CPU-only
controls and neither is a new target.

### Receptor selection

Single-model, fixed-column protein PDB with explicit elements. Reject altlocs.
Provide a receptor, not a complex with an unidentified bound ligand.

| `--preset` | Selection from the supplied receptor PDB |
| --- | --- |
| `protein-only` | Keep conventional amino acids and supported His aliases. Exclude qualified free ions, solvents, additives and listed free organic components. |
| `protein-ions` | As above, but retain recognized monatomic ions and sulfate/phosphate. This does not add new native scoring types. |
| `biological` | Retain ions, cofactors and unclassified components. Consider listed solvents and additives for removal, protecting close contacts. This is not a biological-function classifier. |
| `crystal-dry` | Exclude HOH and WAT only. Block unsafe removal rather than detach a coordinated water. |
| `crystal` | Keep every supplied site. No orphan-H removal, symmetry expansion or fetching missing waters. |
| `custom` | Start with all sites, then apply explicit exclusions or water selection. |

```sh
tools/fdprep receptor protein.pdb -o protein --preset protein-only
tools/fdprep receptor protein.pdb -o ions --preset protein-ions --ion02
tools/fdprep receptor protein.pdb -o bio --preset biological --keep GOL --ion02
tools/fdprep receptor protein.pdb -o dry --preset crystal-dry
tools/fdprep receptor protein.pdb -o full --preset crystal
tools/fdprep receptor protein.pdb -o chosen --preset custom --remove GOL \
  --water pocket --water-center 10 12 15 --water-radius 6
```

Use `--water all|none|pocket` with `biological` or `custom`. The supplied
sphere includes whole water sites whose oxygen lies **at or within** the
specified radius in Å; no ligand coordinates are read. `WAT` uses Meeko's
HOH template. Hydrogens may be assigned by preparation. No mobile-water
model is implied. Do not combine explicit water modes with water name
overrides. `--remove` is repeatable for `custom` and `biological` only;
name matching is case-sensitive and applies to **every** matching site.
`--keep` can protect a name in `biological`; use `custom` rather than
changing the meaning of a strict preset. Unknown requests or contradictory
overrides fail. `--ion02` remains an explicit chemistry opt-in.

Strict presets are intentionally partial. They reject unclassified sites,
metal complexes such as heme, suspect contacts and cross-boundary bonds
rather than equating HETATM with disposable material. See `selection` in
`receipt.json` for the versioned lists, options and policy hash. Review
`removed`, `retained_heavy_serial_map` (original selected serial → PDBQT
serial), `modeled_heavy_atoms` and `heavy_serial_map` (post-repair serial
→ PDBQT serial). The CLI checks element and coordinate identity and runs
native `inspect-prepared` before publication. A selected structure may
still fail typing. Selection, native validation, docking and pose validity
are separate results. No preset changes the scoring function or search.
`protected_contacts` records a nearest blocking contact for automatically
retained candidates. New presets bind the selected bytes, ligand-name hint,
His overrides, used CCD identities and ion02 setting via `evidence=`.

**PB2-308-v1 selection only**, original receptor PDBs, no overrides or
orphan-H cleanup: protein-only 111, protein-ions 179, biological 301,
crystal-dry 301, crystal 301, custom 301. The last four all blocked the
same seven hydrogen-only heterogens. No HOH/WAT was supplied; matching
crystal and dry counts say nothing about water effects. Protein-only
blocked 87 unqualified heterogens, 74 contact cases, 32 nonstandard ATOM
cases, two hydrogen-only sites and two cross-site CONECT cases (first error
per input). Do not interpret these selection counts as dockable targets.

With `--drop-orphan-h --ligand-name <target CCD ID>`, selection reached
308/308 for biological, crystal-dry and custom, 113 for protein-only and
181 for protein-ions. Crystal forbids this cleanup. The biological run
removed 42 H records at 12 hydrogen-only sites across eight targets: seven
previously blocked plus two ATOM sites on 7C8Q_DSG. The other 300 selected
byte hashes were unchanged. All 1,848 no-option rows matched the first run.
This is not evidence for 308 successful native conversions or predictions.

**Native receptor preparation** (`presets13/native.csv`, frozen before
contact logging and the extra evidence hash): fresh `biological` + orphan-H
cleanup and named ligand, ion02, local CCD, linked components, N-glycans,
alpha/carbonyl/side-chain repair, free-thiol, pH 7.4 His review, scoped SNN
and KDO evidence. Integrated Speed52 `inspect-prepared` accepted **275/308**:
1,225,457 observed heavy atoms and 6,763 modeled heavy atoms in total, 128
receptors with additions, no omitted residues. First failures: 15 Meeko,
8 His, 4 backbone, 3 geometry, 2 glycan, 1 crosslink. Five passes are
receptor-only for known ligand-identity blocks; 270 overlap prep12's 273.
This does not use prep12's separate 7PJQ transfer, 7RNI ACE or 7W06 Se
extensions. Not a new ligand or docking count.

Among those 33 blocks, 16 had a different selection under at least one
of protein-only, protein-ions and crystal-dry. The 20 additional conversions
passed twice on **one** target, 7XPO_UPG. Both outputs have identical
PDBQT bytes and omit two NAD and four GOL sites. This is a cofactor-free
control, not a repair of biological NAD. Report 275 biological receptors
and one additional alternate-only receptor, never 277 or a ligand result.

A separate real-source test with the default `standard` selection and two
workers verified all 12 HID/HIE branches on 7NUT, 7PIH, 7QPP, 7UJ5 and
7ZCC (no omitted residues). The first parallel run failed because the test
loaded an unregistered module; normal import plus a worker serialization
regression fixed it. All 21 ensemble tests passed, as did the nine separate
repair-environment tests. These five targets were blocked in the biological
run. Across this validation round only, 275 + 1 + 5 = 281 unique receptors
with at least one validated state; 27 remain unresolved here. Branches
used temporary directories. This is neither a single preset nor a count
of persisted structures, matched ligands or new docking predictions.

**Site inclusion control** (`presets13/control1`, Speed52 binary): add one
synthetic HOH or Na+ at (0,17,16) Å to the 6YQW receptor, use the unrelated
3PTB fixture ligand at identity, and compare exclusion vs retention with
`score-complex --scoring vina`. Both changed receptor XS sites 821 → 822.
Intermolecular deltas in kcal/mol (CPU direct / CPU grid / CUDA grid):
HOH +1.435827 / +1.484501 / +1.484505; Na+ with `--ion02` +0.232535 /
+0.261816 / +0.261818. CPU and CUDA grid energies differed by <0.000025
in all four cases. This is a controlled inclusion check, not crystallographic
water recovery, metal coordination accuracy, pose search or affinity evidence.

**Legacy options:** `standard` remains the default.

`preserve` disables residue filtering; it does not freeze hydrogen placement
or partial charges. `standard` considers only HOH, WAT, GOL, EDO, DMS, PEG,
PGE, 1PE and PG4 for removal. `protein-metal` additionally considers free
organic HETATM residues and halides; this is **not** a detector of biological
importance. Review the receipt. Use repeatable `--keep RESNAME` to protect
components. Neither mode guarantees biological suitability. CONECT/LINK
boundary conflicts block removal. Nearby heavy atoms (2.2 Å) or possible
metal contacts (3.5 Å) protect candidates in standard mode or block the
stricter selection. These are screening thresholds, not bond assignments.
Distances cover only atoms present in the supplied coordinates; no symmetry
mates or biological assemblies are generated. A missing LINK/CONECT record
does not prove a component is free. Filtered PDBs are preparation intermediates,
not deposition-ready PDBs: descriptive headers and MASTER counts are not
regenerated. `inspect-prepared` validates the exported fdmol/PDBQT pair, not
raw PDB headers, site biology or the choice of exclusions.

The optional `--ccd DIR` reads `DIR/ccd.json` entries keyed by component
(`name`, `sha256`) and `DIR/ccd/NAME.cif`. Use trusted curated resources.
No automatic MSE conversion or arbitrary cofactor cleavage.

The main prepared-input registry now accepts the experimental `--ion02`
path without a separate binary. `Na` is sodium; `NA` remains nitrogen.
Require receptor-only HETATM, disconnected graph, `pb2-308-ion02 ` provenance
prefix and exact formal and partial charges (+1 Na/K, +2 Co/Cu/Cd). These
are generic Vina XS Met_D sites, not a coordination/oxidation model. AD4
parameters are unchanged. Entry-specific reconstruction and selenium remain
separate experiments.

On the frozen prep12 inputs, `inspect-prepared` stdout matched the experimental
binary for 273 ligands and 272 receptors, including 38 receptors with 101
ions (59 Na, 30 K, 9 Co, 2 Cd, 1 Cu). The selenium receptor 7W06 remained
unsupported. Fresh `tools/fdprep` preparation of 6T88_MWQ reproduced its
receptor PDBQT byte-for-byte. Parsing fixed-width coordinates once per atom
in `_ions` preserved the split bytes, order and rejection reason on all 308
original inputs (one rejection). Two ABBA cycles over those inputs gave
median `_ions` times of 1.044 s before and 0.477 s after (2.19×, four
passes per version, inputs already in memory). This measures only ion
separation, not full preparation or docking.

`--repair-sidechains` uses the CPU OpenMM platform, seed 42, freezes the
observed PDB records, inserts only eligible standard side-chain heavy atoms
(excludes Cys and Gly) and refits just those atoms against PDBFixer templates.
Check convergence, bond errors ≤0.10 Å, plane offsets ≤0.20 Å, chirality and
inter-residue contacts >2.5 Å. This is not all-atom force-field relaxation.
No missing residue addition or pKa prediction. Meeko assigns receptor
hydrogens and partial charges, and chosen templates are in the receipt.
Use `--histidine A:80=HIE` only with independent state evidence; conflicting
observed ring hydrogens or duplicate choices fail. No default tie breaker.

### Source review and naming policy

Design references, not imported source or redistributed parameter tables:

- [tmol canonical ordering](https://github.com/uw-ipd/tmol/blob/f66f81b0926f0f2859b9d5696f05e687132566ab/tmol/io/_canonical_ordering.py), [chemical definitions](https://github.com/uw-ipd/tmol/blob/f66f81b0926f0f2859b9d5696f05e687132566ab/tmol/database/default/chemical/chemical.yaml) and [His resolution](https://github.com/uw-ipd/tmol/blob/f66f81b0926f0f2859b9d5696f05e687132566ab/tmol/io/details/compiled/resolve_his_taut.impl.hh): separate residue identity, display aliases, terminal variants and protonation. Do **not** adopt its MSE→MET approximation, which changes the element.
- [OpenMM PDB names](https://github.com/openmm/openmm/blob/efdc5bd8e9ea2dc465f424c9a79ef93458ac11ec/wrappers/python/openmm/app/data/pdbNames.xml) and [Modeller](https://github.com/openmm/openmm/blob/efdc5bd8e9ea2dc465f424c9a79ef93458ac11ec/wrappers/python/openmm/app/modeller.py): scoped OT1/OT2, OCT1/OCT2, OC1/OC2, backbone HN outside His, Ile CD→CD1. Verify parent geometry, element and name uniqueness. HSD/HSE/HSP preserve HID/HIE/HIP state through explicit Meeko templates. Do not collapse ASH/GLH/CYX into generic residues. PB2 raw ATOM records had 14 O1/O2 occurrences, all in noncanonical residues; none are rewritten.
- [Gemmi residue classes](https://github.com/project-gemmi/gemmi/blob/f58e2878e417ad8d75e1cb367350e01b7894ddcf/src/resinfo.cpp) help guard potential modified residues, sugars and nucleic acids. [PDBFixer](https://github.com/openmm/pdbfixer/blob/745734a668ac91d062ab028e375f45c56684810b/pdbfixer/pdbfixer.py) missing-atom placement is separate from its nonstandard substitution routine; the latter is not used.

## Implementation plan

Keep the Rust prepared-only executable independent. Implement `tools/fdprep`
with `receptor`, `ligand` and `library` commands. Reuse the pinned Meeko
adapter, verified fdmol-v1 graph/parents and native inspection, atomically
publish a new directory with a receipt. No implicit network or guessing
missing chemistry. Preserve mode does not delete residues. Standard selects
only documented free solvents/additives for removal. Protein-metal is an
explicit sensitivity policy: exclude other free heterogens but fail closed
on probable links, coordination, modified amino acids, ambiguous elements,
altlocs and known essential cofactor families. Keep raw source identities,
retained coordinates, added atoms, omission reasons and hashes separate.
Use opt-in PDBFixer/OpenMM repair of incomplete standard side chains only.
Do not silently choose protonation/tautomer states. Defer pH prediction,
backbone completion and arbitrary cofactor chemistry pending verification.

## Residue catalog

```sh
python tools/residue_catalog.py receptor.pdb --ccd /path/to/resources -o catalog.csv
```

The optional read-only report accepts multiple single-model PDBs. On 308
freshly hash-verified PB2 sources it identified 201 residue names, 168 with
verified local CCD files. Gemmi alone marked 97 names unknown; 96 of those
had a CCD type. Eight unknown names had CCD linking types (4OG, DYA, FBP,
I2M, KDO, MGN, NGY, UDP). This is a component class, not evidence of a
specific bond in a structure. Of 25 CCD parent annotations, 21 had a
one-letter code. Preserve raw letters including Gemmi lowercase modification
markers separately from the CCD field. No new scoring type is implied.

Expose residue classification and one-letter codes separately from chemical
identity. Cross-check Gemmi with hash-verified CCD type, parent, formula
charge and one-letter fields. A parent code is a sequence annotation only,
not authorization to mutate chemistry. Inventory the clean PB2 snapshot;
report unknowns and missing resources, do not use statistics to choose poses.

## Prep04 plan — select by chemical component, not record prefix

Audit hypothetical removal of HETATM on the original 308 inputs without
publishing those structures. Compare with a conservative filter; preserve
metal-containing compounds intact. Add an explicit, audited option for
orphan hydrogen-only heterogens (not individual H in intact residues),
limited missing carbonyl oxygen repair and a separately selected OpenMM
histidine tie resolver. Validate original coordinates, charge and connectivity;
refuse ambiguous backbone, disulfide, covalent, alternate or metal states.
Use a fresh output tree. A residue name or CCD parent alone never establishes
atom types. Do not invent a second scoring field or assign unsupported atoms
zero contributions. Keep native Vina grid creation downstream of typed atoms.

### Raw receptor ablation (no repair or docking)

On 308 observed PDBs, standard selection + orphan-H filtering with explicit
ion separation before Meeko converted 138; retaining only ATOM/TER/END
converted 149. Shared pass 138, shared review 159, ATOM-only pass 11,
standard-only pass zero. The diagnostic drops CONECT too and does not
reinsert ions, validate native inputs or evaluate poses. Of those 11,
eight would lose metals and six have explicit ATOM–HETATM CONECT edges
(ten unique structures across the two risk flags). 7Q5I_I0F has neither
flag but Meeko suspects linked BME. Do not pool with repaired cohorts.

### Histidine and orphan controls

`--his-ph 7.4` is an explicit option for otherwise tied HIS templates, not
whole-protein protonation. The worker uses the selected `--repair-python`
(OpenMM 8.6.0 CPU). Require agreement between the returned variant, tied
Meeko candidates and local evidence. For neutral HIS, require unambiguous
geometry with a protein carbonyl/carboxyl oxygen (not backbone amide N),
reject fallback-only HID and close metal or nonstandard environments.
Discard the OpenMM coordinates. This is a heuristic, not a pKa calculation.

Isolated native receptor checks recovered 7NR8_UOE (removed UOE H serial
2866) and 8EX2_Q2Q (removed Q2Q H serial 4347; 14 modeled atoms). In the
third control, 6WTN_RXT, the new TYR A868 CE2 serial 2299 was only 1.9513 Å
from observed VAL A879 CG2 serial 277. Reject rather than relaxing the
2.5 Å threshold. These checks are not cohort docking counts.

### Carbonyl validation protocol

`--repair-carbonyl`: one missing internal backbone O only. Require explicitly
observed standard CA/C and next peptide N with local bond and trans geometry
checks. Use the negative bisector of the two unit vectors at C, length
1.231 Å; require no clashes and mark new occupancy/B as zero. Reject terminal
or multiply incomplete sites. Diagnostic only: remove the middle observed
standard-residue O in file order once per receptor, without choosing a new
site on failure. Report accepted, rejected, receptor-frame deviations among
accepted, and verify byte recovery after removing the inserted line. Keep
all synthetic deletions out of the actual preparation and docking trees.

`audit/oxygen04.csv`: 265/308 placements accepted (86.04%), median direct
position error 0.04036 Å, nearest-rank P95 0.09166 Å, maximum 0.13355 Å
among accepted placements. The 43 refusals were 14 record/chain breaks,
ten other missing heavy-atom cases, seven multiple missing O, six clashes,
four terminal oxygens, one nonconsecutive/nonstandard next residue and one
non-trans site. This masked-site check does not establish accuracy on true
missing sites, whole-backbone repair or docking quality.

Two real missing-O controls: 7FB7_8NF passed native receptor inspection
with modeled ARG B247 O. 6Z4N_Q7B passed O construction but Meeko could
not generate a linked PLP template. The source has explicit CONECT edges
PLP 401 C4A–LYS 41 NZ in A (1.350 Å) and B (1.312 Å). Do not separate or
delete PLP; a supported linked template must preserve both connections.

### Evidence and scope

`audit/heterogen04.csv` counts hypothetical losses without altering inputs:
274 of 308 sources contain 23,520 HETATM records (2,210 residue sites).
147 structures contain 623 heterogen metal atoms, including 220 within
multi-atom components in 24 structures. There are 41 explicit ATOM–HETATM
CONECT pairs across 17 structures (not necessarily covalent); ATOM records
alone still contain nonstandard residues in 32 structures. These are source
counts, **not** a recommended cleanup policy. Filtering only ATOM records
is not equivalent to keeping proteins and metals.

`--drop-orphan-h` (not with `preserve`) targets only whole neutral H-only
heterogens without explicit CONECT or LINK, close contacts or protected
names. Seven original targets have ten H-only sites. The flag does not
remove polar H from intact residues. The filtering report gives source line,
serial, element and atom name per excluded atom, policy digest and scope.
`heavy_serial_map` connects the actual observed or modeled serial to the
PDBQT serial. Replaying this check against the **prior** 244 prep03
controls accounted for 1,075,064 heavy atoms. The 37 Fe atoms lacking input
charge are reported, not validated. This is a retrospective check only.

`ReceptorGrid` (`crates/fd-scoring/src/grid.rs`) already holds a separate
interaction field per populated ligand XS type. The coordinates and chemical
types of receptor atoms must be valid *before* computing it. A single scalar
field from element symbols alone would discard donor/acceptor and other
context distinctions. No scoring or grid kernel changes in this experiment.

### Prep04 preparation result

Manifest `ad4c508588eeaf21624d40d2c2fdd28646db6383efaca2be556b68544abefe55`:
248 prepared, 55 receptor blocks and five identity blocks. No lost prep03
controls; all 244 shared receptor PDBQT, ligand PDBQT and box digests match.
Recovered 7FB7_8NF (carbonyl), 7NR8_UOE and 8EX2_Q2Q (orphan H; the latter
also required side-chain repair), and 7QPP_VDX (HID A377, ND1-side evidence
on a **modeled** five-atom ring). Six other histidine ties lacked sufficient
acceptor evidence.

Prep04 GPU run: 1,240 completed, 300 blocked, 11,160 poses. All 1,220
shared prep03 trials had matching PDBQT/SDF/TSV digests; maximum SDF vs
PDBQT coordinate component difference 0.00050 Å. Ledger SHA-256
`0ba6a84483cf2e4cb2c6c546d72a11cde2cd192c64c1a34072a68962f6daba1f`;
ZIP `6db148dc240d9807e17b0eace2a5d7a1db80b1b20d5f6864f4898c4d9f38e5e1`.
These are coverage and serialization checks, not docking accuracy.

## Prep05 plan

Audit all remaining 58 IDs and underlying secondary blockers against the
clean source. Do not pool prior trials. Freeze a new policy for the entire
roster with linked PLP, validated side-chain alternatives, backbone repairs,
contextual hydrogen-state evidence and explicit connectivity/template fixes
where supported. Investigate the five mismatches by source stereo elements,
not crystal fitting or erasing stereo. No silent omission, guess of backbone
or use of crystal ligand coordinates for preparation. First exercise changed
paths on targeted IDs; then regenerate all 308 from original sources, inspect,
score, validate graph, and redock all passing IDs. Separate any sensitivity
experiments from the main run. Preserve the reasons and receipts of failures.

### Prep05 controls and scope

`audit/residual58.csv` names 58 **investigation** IDs by subtracting two
successful linked-PLP controls from the 60 prep04 blocks. It is not a new
cohort result. Of these, 18 initially reported linked-template errors, 13
residue matching, eight backbone, six His ties, five identity, four fit,
three component parser and one RDKit error. Source-level overlaps: 11
backbone-incomplete structures, 37 with partial side chains, 15 with explicit
inter-residue CONECT, seven with elements outside the experimental executable
registry (B, Ni, Xe, Mo or Se). Do not alias these to supported elements.

The frozen `prep05-code` snapshot is a first independent pass. It adds
opt-in `--linked-components` (linked PLP; selected Cys/SGM, Cys/FFQ,
Tyr/LAC adducts, GLC–FRU, protonated FMT with explicit source H and free
Gly/Ala zwitterions), `--free-thiol` (isolated Cys SG only), named-ligand
orphan H control, carbonyl followed by side-chain repair, explicit H clash
checks and alternate fit initializations. No silent fallback if previous
controls fail: inspect all 308 and require no lost prep04 controls before
docking. These are experimental microstates, not established biochemical
assignments. The pilot does not include pending backbone/glycan extensions.

### Prep05 regression decision — diagnostic only

The no-loss gate failed before GPU launch. `prep05` is **not promoted**:
259 prepared (247 shared, 12 gains, one loss), 44 receptor and five identity
blocks. All shared ligand PDBQT and box hashes match. Four receptor PDBQTs
changed (7N4N, 7TH4, 7YZU, 8B8H); previous models included same-residue
heavy-to-H separations of 0.57–0.91 Å. On 7QPP, modeled HIS A377 CG moved
from 1.24/1.27 Å to 1.79/1.80 Å from observed HB3/HB2. The new ring no
longer supports the previous HID evidence. Keep this case blocked rather
than restore a clash. For a **separate diagnostic** run only, use the exact
frozen 259/308 manifest `c90fa8c2e88466f1e067be0405bf0b5c459caaf6cc704d933a8ebd7fde1e12af`;
require this exact loss and the same full roster. No identity, preparation,
geometry, or docking checks are relaxed. Keep the failed promotion check.

Diagnostic CUDA run completed: 259/308 targets, 1,295 docked, 245 blocked,
11,655 poses. All 308 × 5 keys verified. All 1,215 shared trials with
unchanged receptor PDBQT matched the prior PDBQT/SDF/score digests. Among
20 trials with changed receptors, 15 differed and five matched. Maximum
SDF/PDBQT coordinate component difference 0.00050 Å. Shared ZIP CRC passed.
Ledger SHA-256 `4c5268600ef61115a09d869ad74144d51a97fc140ff583ac1ec8ab345b58275a`;
`diagnostic-only.zip` SHA-256 `aa78c01ee126d2b507bf28caf52352b41e0e5e5b6bb7d4bc12dc9a77c48130e6`.
Not a quality comparison, and not evidence for later prep06 changes.

### Ligand identity investigation (read-only)

`benchmarks/posebusters_v2/stereo_audit.py SOURCE` checks the clean manifest
and both SDF digests, compares assigned labels on the original graphs and
enumerates diagnostic heavy mappings preserving element, attached H count,
charge, isotope and bond order. The proposed worker patch was not adopted:
11 live tests errored and the source layout was incorrect. Comparing raw
atom counts would also reject explicit vs implicit H before stereo diagnosis.
The replacement passed two live test groups. The five source pairs agree on
these graph checks. In both possible mappings of 5SAK and 8D5D an H-defined
C=N is E in the start and unspecified in the reference. RDKit phosphorus
labels are opposite for 6XHT (two centers), 7B94 and 8G0V (one each),
consistent across 1, 2 and 1 mappings respectively. These are label differences
in the supplied representations, not experimental phosphate stereochemistry.
No report entry relaxes the independent identity gate or supplies coordinates.

### Prep06 full-cohort plan

The alpha receptor probe passed 7N6F and 7P2I. 7XPO reached a separate
block: NAD A401 has all 44 CCD heavy atoms; NAD B401 has 36, missing C2N,
C3N, C4N, C5N, C6N, C7N, N7N and O7N. Do not copy the other chain's
nicotinamide coordinates or delete this cofactor. Freeze the experimental
alpha fit, hydrogen-guided starts, component ordering and N-glycan code.
Rebuild all 308 from the original source. Before a separate diagnostic
GPU run, require retention of all 259 prep05 inputs, identical shared
ligand and box hashes, and no preparation validation errors. Keep the
prior 7QPP warning and report any receptor changes; no promotion implied.

**Prep06 invalidated before docking.** The CLI unconditionally required a
linked glycan when the adapter was enabled. 289 non-glycan records reached
that check and failed; only two targets passed preparation. The retention
check stopped the GPU launch. Keep manifest `4c0ec95641f037cf3d8eb366db8eb77c59936b137bd9bbbde810a3cf60af8170`
for diagnosis, not coverage. For `prep06b` change only optional dispatch
and its CLI call in the frozen code, not TYS, geometry, or promotion gates.
The 308-raw-file dispatch test returned 301 byte-identical inputs, five
assemblies and two expected strict rejections (7PRI, 7Q27). Thirteen linked
component tests passed. The runner preflight also found benchmark imports
prepending live `tools/` ahead of the snapshot. Prep06b explicitly loads
and verifies the paths of lazy preparation modules after benchmark imports.
Do not assume earlier snapshots prove all lazy imports were isolated.
Regenerate all inputs and check against prep05.

### Prep06b diagnostic results

265/308 prepared (86.04%), 38 receptor and five identity blocks. Six gains:
6ZAE, 7N6F, 7P2I, 7QTA, 7R6J and 7TB0. No losses vs prep05, no shared
receptor/ligand PDBQT or box changes. All 1,540 target/seed keys verified:
1,325 docked with nine modes each (11,925 poses), 215 blocked. All 1,295
shared trials matched prep05 SDF, PDBQT and TSV hashes. ZIP CRC passed;
max coordinate component serialization difference 0.00050 Å. These are
coverage checks, not redocking success rates. 6YQV remains separate.

- Manifest `9efbfb54a0f6bbcc00d0966c548fd7f93ee57cd6982eb3194f68bb51d3955ef3`
- Ledger `67988170aeb2570a01e17c2755635b53b95e7324990d1914e6467db6563c0222`
- ZIP `3fb4b99c66ef56844983aabb85bb431f2889a6729e00e2610383efed83365556`

### Experimental N-glycan adapter (post-prep05)

`fdprep receptor ... --n-glycans --ccd DIR` uses explicit CONECT trees
rooted at an internal ASN ND2–NAG C1, up to nine NAG/BMA/FUC units per
root. The combined residue exists only in the Meeko view. Receipts record
original atom identities, CCD digests, parent sites and link lengths. Check
exported heavy graph, peptide links, charge, isotope and polar-H parents.
Do not use `allow_bad_res` or remove excess hydrogens to rescue a case.

Seven source structures contain these sugars, all blocked in prep05.
Raw assembly alone passed 6YQV (1 root/22 heavy atoms including ASN),
7Q25 (6/222), 7QTA (4/88), 7R6J (1/36) and 8BTI (1/22); 8BTI also
has a PRO fit failure. 7PRI B203 ND2 to B405 C1 measures 2.184 Å;
7Q27 A109 ND2 has both HD21 and HD22 despite the NAG bond. Both rejected.
Five adapter tests passed with pinned chemistry. Raw assembly is not a
prepared receptor, a validated microstate or a docking result.

Strict receptor probe: 7QTA (four roots) and 7R6J (one root, two sugars)
passed without omissions. 7PRI and 7Q27 remained blocked. New downstream
blocks: 7Q25 HIS A388 has neither ring proton; 6YQV TYS I526 has a sulfate
and explicit HO3. For a separate post-prep06 probe, match only complete
internal TYS against pinned CCD, retain the explicit O3–H, and verify
exported bonds and parents. Never substitute TYR. Do not infer HIP from
ND1 `1+` alone: 7Q25 has that annotation on all 38 histidines, including
37 with only one explicit ring proton. No manual tautomer assignment.

Separate `tys07` receptor probe: 6YQV passed with 63 side-chain additions,
2,380 heavy atoms and no omissions. Readback verified 38 original heavy
coordinates and 38 internal bonds across TYS I526 and ASN H60G–NAG H307,
including the glycosidic linkage. O3 retained one polar H (output parent
2869, child 2870). This is an explicit-source protonation model, not a
physiological sulfate charge determination. See `tys07/6YQV-bonds.csv`.
The independent CUDA pilot regenerated identical receptor PDBQT and fdmol
bytes from source. All five seeds completed with nine modes each (45 poses).
All 15 output digests, SDF counts and ZIP CRC passed. `tys07/6YQV-pilot.zip`
SHA-256 `072ccf383351d985ed9683f286146281915ed2f4f338d040b442f544d0a79aa4`.
Do not count this pilot in prep06b or prep07. Ledger task paths are relative
to the experiment root; the prep07 readback check resolves them accordingly.

### Sugar and formate controls

Both separate probes passed and are already in prep05. In 7X9K the final
fdmol preserves 23 sugar heavy atoms and the GLC C1–FRU O2 single bond
(output 1272–1273). In 7C8Q all five FMT sites retain their three heavy
atoms. A406, B405 and B407 have explicit source HO2 (zero occupancy) and
are modeled neutral; A407 and B406 use the offline Meeko CCD path, each
with net formal charge −1. These are preparation assumptions, not measured
protonation states. Two isolated DSG H-only sites were removed. No residue
omissions were reported in either receipt. See `prep05/component-audit.csv`.

### Linked-component controls

Six of seven receptor probes passed: 6M73, 6Z4N, 7FT9, 7KB1 (free PLP),
7NXO and 7QHL. 7TB0 failed the exported bond-order check. Its FFQ CCD
specifies O3=P1 while the raw partner order has O2 before O3. Test whether
presenting the temporary partner in template order prevents a permutation;
keep all original serials and coordinates and reject any exported mismatch.
The fresh ffq06 probe passed 7TB0 and retained both 6M73 and 7QHL.
Independent readback of 7TB0 confirmed all four CYS–FFQ sites (56 heavy
coordinates unchanged), SG–C1 lengths 1.7990–1.8353 Å, P1=O3, P1–O2
and P1–O4, with O2/O4 assigned −1 each in the experimental model.
`prep06/7TB0-ffq-bonds.csv` lists the 16 checks. This verifies the exported
representation, not physical localization of charge or the historical
failure mechanism. A synthetic oxygen swap is rejected even with identical
edge sets. No count is added to prep05.

### Side-chain seed experiment (next isolated policy)

`fit05` passed 6WTN, 7QFM, 7TYP, 7UY4, 8AAU. 7W06 progressed to MSE;
6ZAE, 7QE4, 7WUX and 8BTI failed fit checks. A subsequent experimental
fallback uses the remaining direction of a carbon with three observed
neighbors including explicit H. Try this only after ordinary fits fail;
apply the same geometry and contact gates. The synthetic Lys test forces
ordinary solver nonconvergence and checks the actual fallback against a
packaged template, not a guarantee that ordinary starts recover that
rotamer. The unrestricted first fit in this synthetic case missed NZ by
0.381 Å. In the guided06 receptor probe, 6ZAE passed with 40 additions
and no omissions. Only LYS A176 used the guided seed. CE–NZ was 1.476 Å,
NZ–HE2/HE3 2.035/1.979 Å. These are model distances, not positional errors.
6WTN passed without the new seed. 7A9H, 7QE4, 7WUX and 8BTI still failed
geometry; 7QPP remained blocked by the HIS evidence rule. A subsequent
diagnostic adds failing atom names, contact class, partner coordinates and
distance without changing the acceptance conditions or frozen prep06.

### Clash07 follow-up plan

7QE4 GLU A228 CG conflicted with HB3 and a point at (46.642, 12.550,
146.920) absent from the observed heavy atoms. Test a last retry that
defers repulsion only against not-yet-fitted added atoms. Continue checking
all observed heavy atoms, explicit local H and already fitted additions;
keep global final contact, bond and chirality gates. 7A9H ALA B63 has a
conflicting HA direction; 7WUX ARG A190 faces observed ARG C271; 8BTI
PRO A287 CD is two bonds from the preceding carbonyl C, but even a planar
N-based trial is only 1.74 Å from CYS A285 C. Do not relax the cutoffs.

### Prep07 integration plan

`pending07` passed 7QE4 alone among the four probes. GLU A228 deferred
seven not-yet-fitted added atoms. Independent readback confirmed removal
of the 57 added records reproduces the selected source hash and the minimum
cross-residue heavy contact over all 57 additions is 2.77822 Å (GLU A228
OE2 to GLN A244 CG). `prep07/7QE4-probe-contacts.csv` is receptor-only.
7A9H, 7WUX and 8BTI remain rejected. Freeze this retry and the TYS handler
as the only module changes vs prep06b. Regenerate all 308; require the 265
previous inputs unchanged, both 6YQV and 7QE4 fully validated, and all
shared trial artifact digests checked before sharing new predictions.

### Prep07 results and next audit

267/308 prepared (86.69%); 36 receptor blocks and five identity blocks.
6YQV and 7QE4 passed. All 265 prep06b controls retained unchanged inputs.
The 1,540 ledger rows comprise 1,335 docked (12,015 poses), 205 blocked;
all 1,325 common trials matched SDF, PDBQT and TSV hashes. ZIP CRC passed,
maximum coordinate component serialization difference 0.00050 Å. Coverage
only; not an accuracy claim. A historical prep04-only 7QPP result is excluded.

- Manifest `46d02094930608731e68d2b4b75f486db7cab1ad381270bcd1d5a3e4be7159e2`
- Ledger `68705afb2e9b3ec4fdc05b7b99da2e5b5d37c3396ef30188ef7da1c12def4cfd`
- ZIP `9a07c49f5ec1a5bf137a2319ffb0323c95474820fa6cb29af6ceaa94f8e1a59a`

`prep07/blocked41.csv` records first failures. `identity08` tested all five
identity-blocked receptors independently using frozen prep07 modules. All
five passed native receptor inspection, source and output digests and heavy
mapping checks with zero residue omissions. Side-chain additions: 5SAK 0,
6XHT 212, 7B94 7, 8D5D 0, 8G0V 290. This rules out an additional receptor
preparation block under this policy, not later paired-input validation
failures. All five ligand identity blocks remain; no docking or eligibility
change. See `prep07/identity08-receptors.csv`. Check competing explanations
for parser errors against original coordinates and connectivity before any
additional template changes.

### Prep09 coordinated recovery plan

Start from the 41 prep07 blocks; assign independent implementation lanes for
ambiguous histidine evidence, linked components, incomplete terminal backbone,
and ligand stereo diagnostics. No replacement of original coordinates, no
blanket omission, no fabricated links across TER, no relaxation of identity.
Explicitly identify conflicting authority, unsupported chemistry and uncertain
models separately. Integrate only reviewed changes, test negative controls,
freeze source and rebuild all 308. Compare 267 prior inputs, all 1,335 shared
trials and the full 1,540-key ledger before one consolidated report. SNN08
remains a separate sensitivity arm unless independently supported.

For ambiguous covalent assignments, independently inspect public wwPDB
**header-only** LINK/struct_conn annotations in a separate research cache.
Do not request atom-coordinate files, feed unrelated ligand metadata into
preparation, alter the official source, or infer a bond from proximity alone.
Pin ID and digest, require matching atom names, chains and residue numbers,
and reject symmetry mates, conflicting lengths or missing corroboration.
No network calls in fdprep, docking or tests. Inspect 8CSD Cys–KDO and
7P1F SNN first. Any newly qualified policy must explicitly name this input.

All 41 blocked entries now have a hash-indexed coordinate-free header
(`research09/header_inventory.csv`): 38 PDB and three mmCIF (7A9H, 7PRI,
7Q5I returned PDB HTTP 404). Preserve original bytes; for Gemmi only, strip
the exact dangling empty `loop_` marker at the end of those three headers.
7PRI `_struct_conn` independently reports the 2.184 Å ASN–NAG distance;
7M31 REMARK 500 lists −47.1° OE1–CD–OE2 angle deviation; 7WKL REMARK 500
reports the 1.38 Å NZ–OD2 contact. Metadata corroborates anomalies; do not
accept distorted geometry or infer covalency from contact warnings.

`--snn-links ENTRY SHA256 HEADER` now requires a locally supplied, pinned
coordinate-free wwPDB header plus `--ccd`. The 7P1F header from
`https://files.rcsb.org/header/7P1F.pdb` (SHA-256
`944d855b98d29bbc12e724245c059e52d8b21265fa6fcf558f1a7bfe915c0d10`)
explicitly lists ASP127 C–SNN128 N and SNN128 N1–GLY129 CA on **both**
chains. The former uses CCD canonical N = alternate N3. Match identity
symmetry, chain/site/atom names and reported distances within 0.01 Å,
reject missing, duplicate and conflicting SNN links. This independent
metadata was not used for the earlier snn08 pilot. The special Meeko
padders are scoped to SNN labels and do not replace standard templates.
The independent `link09` probe passed native receptor inspection with
5,920 heavy atoms, two corroborated composite sites and no omissions. Its
PDBQT digest matched snn08. No previous pose or prepared input was imported.

`--linked-components --ccd DIR --kdo-links FILE` is a distinct opt-in
**model assignment**, not a LINK claim. JSON requires policy
`reviewed-cys-kdo-v1`, original PDB `source_sha256`, nonempty `basis`, and
`sg_c2` pairs of original CYS SG and KDO C2 serials. A supplied assertion
is not independently verified simply by hashing it. In 8CSD, header
`https://files.rcsb.org/header/8CSD.pdb` SHA-256
`d91b0931d4769c403ceaac53567a0355e3aa5e626977c32fa53e7c30285397b4`
names the D232C KDO adduct; both mutations are annotated, both SG–C2
contacts appear in REMARK 500 (a contact warning, **not** LINK). Both
sites lack leaving O2 and SG hydrogen and match the remaining CCD topology
and signed sugar stereochemistry. The research assignment models a single
SG–C2 bond and a carboxylate at O1B; CSO retains its supplied OD hydrogen.
This is not an inferred rule for other structures. Report results separately
from those requiring only explicit linkage evidence. Associated paper:
https://doi.org/10.1038/s41467-022-33988-1.

`check09` passed the full preparation path on seven inputs. Independent
readback verified the manifest, code and prepared hashes, no omissions,
identical ligand/receptor PDBQTs and boxes on all five controls and matching
probe receptor PDBQTs for 7P1F and 8CSD. The combined log also contained
RDKit kekulization errors. Capture per-target stderr on replay and in the
full runner; a successful final graph check does not explain a warning.
`trace09` reproduced the errors only for controls 7QTA and 7TB0 in this
seven-target probe. They originate in `run_external_panel.py` symmetry
reconstruction, not receptor conversion. That path drops charges and H,
catches sanitization exceptions and still returns `rdkit_chiral_substruct`.
Before reporting benchmark RMSD, audit the actual permutation sets against
sanitized reference SDF automorphisms under the verified serial map. Keep
this check separate from pose generation and do not change frozen inputs.
Independent `symmetry09.py prep07` replay (RDKit 2026.9.3) compared the
**sets**, not only their sizes: 267/267 matched sanitized reference SDF
self-matches (`useChirality=True`, checked 4,096 cap), including 175 with
nonidentity permutations; maximum 864. 7QTA and 7TB0 each had identity
only. CSV SHA-256 `3ca3ea4337c3fa950172079e6103195b825fbad1703fc389cb3620db32fc76b0`.
This does not validate silent fallback on arbitrary inputs or measure SR.

Backbone follow-up: the proposed OXT-anchored and internal CA/CB-anchored
worker addresses none of the six real cases, so do not merge it. Probe
whether the receptor itself has independent same-sequence chain support for
missing terminal torsions (7PJQ, 8F8E, 7XRL). Measure local backbone fit
before any modeling; do not copy coordinates or infer a new terminus from
TER. Keep unsupported or discordant sites blocked.

`mask09` used the first eligible chain partner per candidate and the middle
candidate per receptor/rule, hiding the outer segment as well as the test
atom. With three-site backbone fit RMS <0.15 Å, maximum residual <0.30 Å
and five matching residues, GLY N accepted 112/152 (107 within 0.25 Å;
median/P95/max 0.090/0.246/0.547 Å). ALA O accepted 143/153 with
0.051/0.192/2.147 Å; keep the 7CUO and 7LMO >1 Å errors and do not
promote the O rule. These controls are not true unresolved chain ends.
7PJQ GLY A344 missing N: experimental single-site transfer of B344 azimuth
only, recipient frame, 1.458 Å and 111.2°, occupancy zero. Fit RMS 0.126 Å,
nearest external heavy 3.478 Å. Both chains use GLY (not new termini).
The separate `gly09` end-to-end preparation probe passed native validation,
reference graph and symmetry checks with 2,659 heavy atoms and 54 additions
(one N plus 53 side-chain atoms). Its preselection model and receptor PDBQT
matched the prior probe; the graph map still points to the original receptor.
7XRL O pilot exposed two B12-bound Co2+ sites, not isolated ions; 8F8E
fails the fit. Full prep09 is an experimental policy, with retention of all
267 controls and exactly four prospective gains required before docking:
7P1F, 8C3N, 7PJQ and 8CSD. No fallback for unsupported heterogens or metals.

The isolated KDO receptor probe retained 6,308 heavy atoms, two KDO
adducts and two CSO sites without omission. Wrong-chain, incomplete and
wrong-endpoint KDO assignments failed controls. The worker's read-only
component audit was kept in `gap09` and corrected for bare TER, isolated
OXT sites and element mismatches. Its initial 649-site review over the
41 structures had 77 sites missing a local CCD pin; this is **not** 77
unsupported receptor sites. Use a separate diagnostic CCD cache for those
12 additional names. No change to the preparation cache or roster.
The second audit verified CCD hashes for **649/649 sites, 106 names**;
14 standard amino acids flagged in the loader inventory were not selected
site rows. There were 470 complete heavy-name sets, 26 potential leaving
groups and 153 unclassified name gaps (59 OXT-only, six H-only and 88
other sites). This is not a count of missing experimental atoms. Beyond
the first error, 7M31 NAP D1106 has 40/48 CCD heavy names, 7O1T CPS A408
23/42 and 8F4J has 62 non-OXT unclassified sites. Record per-target counts
separately from eligibility; CCD membership cannot establish connectivity.

Two-point crosslinks: `--linked-components` now uses checked, separate
monomer templates with scoped Meeko padders and post-export checks. In
8C3N, RF6 C and C7 link CYS B2055 and B1234 SG respectively (CONECT and
independent LINK). The proposed JWG amide for 7ZTL conflicts with an
explicit LYS B85 NZ `1+` in the input; a neutral test template is **not**
permission to change that charge. `assemble_checked` rejects it before
conversion. The two-point dispatcher returned byte-identical inputs and
empty decisions on all 306 other verified original receptors.
`linker09` full native/graph probe: 8C3N passed with 1,883 heavy atoms.
Independent readback matched every RF6 and partner heavy coordinate,
B2055 N-terminal N +1 and two nonrotatable singles (2065–2328, 1.839127 Å;
2224–2319, 1.757387 Å). 7ZTL failed on NZ `1+` as required. The pinned
chem-venv tool suite ran 127 tests, four skipped, no failures.

### prep09 integrated result (experimental, partial)

Regenerated 308 from original sources. 271 prepared (87.99%), 32 receptor
blocks and five ligand identity blocks. Added 7P1F and 8C3N with explicit
linkage evidence, 7PJQ with experimental modeled N, and 8CSD with reviewed
adduct hypothesis. Zero losses and identical ligand/receptor PDBQT and
box hashes on 267 controls. CUDA: 1,355 actual runs, 12,195 poses, 185
blocked seed slots. All 1,335 common trials matched three artifact digests;
1,540 unique keys. GPU lock wait 0.003 s, dock runner 369.175 s, not
kernel time. ZIP CRC, serial and element maps checked, max coordinate
serialization gap 0.00050 Å. 56 target logs contained kekulization messages;
independent reference-SDF symmetry sets matched 271/271 prepared targets.
No benchmark accuracy claim. `prep09` manifest SHA-256
`15d89de4c6910a08a71a4021419cb48c42bed4106266c9534388fa81f602243f`,
ledger `bbeb702dd712c8edb1f13da9d15bd0a58a082238b524acf0b0ecc517b644a68c`,
ZIP `e980f41c8e522d9c9781b71063a375479d10d5932dbbc954d998d1862d75e60f`.

### Full-coverage follow-up (prep10, in progress)

The deliverable is 308 actual predicted pose sets × five seeds, not a
308-row preparation audit. Prep09 is an intermediate run capped at 271.
Work on the other 37 concurrently. Prioritize real recovery paths: neutral
HIS alternative models with no score-driven state selection, add-only
backbone and clash repairs, CCD-linked component templates and validated
atom typing. Investigate ligand representation differences without altering
supplied stereochemistry or bypassing the benchmark identity gate. Record
model-dependent alternatives separately; never substitute missing poses.
Do not change the frozen prep09 run or count diagnostic branches as targets.

`tools/fdprep_his_ensemble.py INPUT -o NEW_DIR -- [receptor options]`
enumerates neutral alternatives for up to four Meeko ties; do not pass
`--his-ph` or `--histidine`. This helper makes no state selection. The
isolated implementation passed 18 tests including all five live cases.
After integration, additionally reject charged nitrogens, absent expected
ring H and digest/count mismatches. The stricter verifier passed all 12
real branch receipts plus 19 synthetic tests (one live rerun skipped in
the default environment). This utility does not dock or score.

`his10` regenerated five new targets from the original sources. All 12
neutral HID/HIE alternatives were prepared independently; no preferred
branch. The first launch stopped before GPU on branch-specific box ID.
`his10b` checked each exact ID separately and matched every other box
field, modeled PDB digest, heavy coordinates and ligand PDBQT across states.
60/60 CUDA trials, 540 poses, 180 shared ZIP artifacts rehashed against
local files and ledger, CRC passed. ZIP SHA-256
`430c3b4d8330c930a5c3f309ced9fd869ebd3f10a74211e53c0300b35036f395`.
`his10/coverage-by-policy.csv` separates 271 prep09, five alternative-only
and 32 not yet docked. Thus 276 distinct inputs have poses across policies,
not a 276-target single protocol or an accuracy estimate.

`csd10` isolated follow-up: CSD CCD atom-level stereo specifies CA but
not SG. The latter is pyramidal with the opposite sign to ideal geometry;
retain the observed positions, explicit OD2–HD2 and SG=OD1/SG–OD2 graph,
not a CYS alias or an oxygen exchange. Validate both peptide endpoints,
polar hydrogen coordinates, charge and original heavy mapping before
trying both neutral 7CTM A0 hypotheses; no preferred assignment.
Both branches passed preparation with 3,939 heavy atoms and no omissions.
10/10 CUDA runs, 90 poses; all 30 archived artifacts verified against disk
and ledger. ZIP `e645d1e67512638ef7233936e9ae387eb1f85277bcb190d2f850fda5abb52cd0`.
`csd10/coverage-by-policy.csv` now has 271 prep09, five his10-only, one
csd10-only, 31 not docked. The CLI integration additionally refuses TER
between CSD and either peptide anchor. An OXT test originally appended
OXT after the next peptide and therefore failed on order before reaching
the intended terminal check. Move OXT inside the test residue. Rerun:
159 tests, five skipped, no failures; live HID and HIE PDBQT byte-identical
to the isolated pilot.

`nad10` secondary ensemble plan: do **not** infer a unique 7XPO NAD
orientation. Generate every contact-clear hypothesis in the frozen 5° ×
two-amide scan directly from the observed B401 anchors and pinned CCD (no
chain A copying). Keep 14 distinct branches and all five seeds per branch,
check the eight additions, final geometry/contacts, connectivity, charge,
source atom identity and invariant ligand/box. No docking-based state
selection or pooled metrics. An ambiguous ensemble does not qualify the
primary protocol. All 14 branches passed native and graph checks with 44
NAD heavy atoms/48 bonds per site; Meeko assigned O2A −1 on both chains,
O2N −1 and N1N +1 preserved. Added atoms' minimum external distances after
preparation were 2.543 Å heavy and 1.928 Å polar H. 70 CUDA trials,
630 poses, 210 archived artifacts verified; ZIP SHA-256
`462c94e73c69422b9e4145dbb958e589dc9297074966c06ba1c6b38155914b30`.
280 distinct targets across policies, 28 undocked. No pooled ranking.

`gly11` plan: 8F8E DBREF and SEQRES both confirm A/B GLY1390 ends,
REMARK 470 lists missing A1390 C and O. Independently sample terminal
carboxylate as an experimental unblocked-end hypothesis (both chains),
not the failed cross-chain fit. Add A C/O/OXT via a 30° azimuth grid about
N–CA and 30° carboxyl-plane grid modulo 180°, B OXT by planar completion.
Check all contacts after rounding; retain all feasible branches, do not
select by score. No copying chain B atoms to A, no primary eligibility.

The `gly11` first pass accepted 56/72 by clearance. Export inspection
found O/OXT names exchanged even though the coordinates were preserved.
No docking on that pass. `gly11b` orders only the Meeko view with OXT first.
All 56 regenerated models passed named atom mapping, exact terminal bonds,
peptide endpoint, OXT −1, geometry and shared box/ligand checks. Minimum
post-preparation external distances 2.514 Å heavy, 2.335 Å polar H.
`gly11b`: 280/280 CUDA trials, 2,520 poses, 840 artifact files verified
against ledger and ZIP, SHA-256
`652d742fade3bf2bc8afdf8641230b6e728ed0c806cf00f122fced9875febfe6`.
This adds one distinct target, not 56. Across policies: 281/308 targets,
1,405 unique target-seed pairs; 22 receptor and five identity blocks remain.
The primary `prep09` result is unchanged at 271.

`arg11` plan: isolate and test alternative seed fitting and refreshed
neighborhood retry for 7WUX; keep numerical acceptance gates unchanged.
Reject fake angle provenance for sampling indices. Separately investigate
8BTI PRO CD–N–previous C: this is a peptide 1–3 pair, not independent
nonbonded atoms. Require verified peptide connectivity and independent
observed PRO angle controls before considering topology-aware treatment.
8BTI: 18 complete PRO controls, two with previous C–CD ≤2.5 Å, but
A287 has a separate ring closure problem. For a planar nitrogen estimate
(1.475 Å N–CD, CA–N–CD 111.5°, opposite previous C), predicted CD–CB is
3.560 Å vs 2.352–2.538 Å in controls (observed 2.368–2.434 Å). This
exceeds even two fully extended nominal C–C bonds. REMARK 500 also flags
A287. Not a proof against all geometries; no distance exemption adopted.

`arg11` rejected, not merged: five isolated tests passed, but Meeko
failed at ARG A190. The geometrically accepted fit put nonbonded CD–CZ
at 1.925 Å. An alternative planar NE completion from observed CD and HE
places CZ 2.161 Å from ASP A130 OD1 (occupancy 0.50); scanning the two
terminal N atoms about that axis at 1° intervals gives at best 1.740 Å
minimum external heavy clearance. Do not remove the fractional-occupancy
site, override perception, or treat the local bond gate as sufficient.

`ser11` plan: 7AFX SER263 A/B retain only N. REMARK 465 confirms missing
264–266 on both chains, so no free terminus assignment. Use observed ARG262
CA/C/O and SER263 N plus trans peptide geometry to place CA. Probe a fixed
four-state backbone grid (φ,ψ −60/−45, −120/130, −75/145, 60/40), three
χ1 states (−60, 60, 180) and their full two-chain product. Screen for
chirality, clearance and peptide geometry without looking at ligand or
scores. Model only the partial SER sites, not the absent downstream tail;
record the implicit continuation as an experimental truncation assumption.
`ser11`: 11 states per chain passed, full product 121 distinct receptors.
The verified ARG C–SER N–SER CA peptide 1–3 distance was tested separately
from nonbonded contacts. Minimum external nonbonded distances were 2.773 Å
heavy and 4.687 Å polar H. Both SER templates, all ten inserted atoms and
both peptide links verified. 605 CUDA trials, 5,445 poses, 1,815 artifact
files checked against ledger and ZIP SHA-256
`2ee6fbdc891257e9c213752943612d8ad40e0ce520b0abf8677cd55af3a256c1`.
Across policies 282/308 distinct targets, 1,410 distinct target-seed pairs,
2,390 actual runs and 21,510 poses including alternatives. 21 receptor
and five identity blocks remain; the primary result is still 271.

`lip11` plan: 7TOM independent LPP A609 tail hypotheses for C43/C44
only. Derive lengths and angles from pinned CCD, sample trans/gauche±
for both consecutive torsions; retain all states passing same-site and
external nonbonded gates, plus final native graph checks. Preserve 0.88
occupancy observations and label additions occupancy zero. Free MET A606,
metal coordination, SF4 graph and SCN require separate verification before
any docking. No lipid truncation or coordination deletion. Two of nine
LPP states passed. Both now fail only at MET A606. The independent audit
looked in the primary cache, but a pinned `gap09/resources/ccd/MET.cif`
exists. Test its literal neutral NH2/COOH graph (H11, matching header
FORMUL) as a hypothesis only. Verify added H and Fe clearance; map header
coordination separately from covalent edges. Inspect actual SF4 charge and
atom labels before any decision. Missing source charges do not prove a
neutral cluster or an oxidation state.

`lip11c` rejected before GPU. Literal MET graph passed both preparation
calls but P1=O shifted from source-mapped O3 to O2 at LPP A608. The
separate mapping audit found SF4 A602 FE4/FE3 name exchange, formal +1
on sulfurs instead of CCD −2, and Fe4–new MET H2 at 1.79 Å. All 12
Fe-coordinating cysteines were assigned CYS, not thiolate. The 18 LINKs
and 36 within-cluster CONECT pairs alone are not sufficient evidence of
correct coordination chemistry. Neither lipid branch counts toward coverage.

`jwg11` evidence: direct recount found **13/13** LYS NZ marked +1 in
7ZTL, including B85. Both LINKs have reciprocal CONECT pairs. NZ–C1
1.324 Å, C1–O1 1.193 Å. The source O1 charge field is blank (not an
explicit negative charge). Preserve the CCD carbonyl and do not force a
charge-separated representation or erase NZ +1. Still blocked.

`coverage11` plan: provide a single cross-policy download without
combining scores. Re-read every archived artifact, verify all digests,
state/seed ownership and 308 roster entries, preserve parent ledgers and
mark the 26 missing targets explicitly. No new scientific result implied.
Published `coverage11/partial-282.zip` (29,613,110 bytes, SHA-256
`095fd6a48741a800d56c60f10248ac98260796a340d0708652cf0a087893f9fc`).
All 7,170 artifacts matched disk and parent ledger; combined ZIP CRC and
artifact digests rechecked. Contains all eight policies separately.

`view11`: Show the actual seed 42 rank-one coordinates and reference in
the same receptor frame without ligand superposition. Provide all five
rank-one scores by state, unpooled, with the missing roster included.
This descriptive view is not a PoseBusters validity or RMSD assessment.

`rmsd11`: measure direct and chiral symmetry-corrected heavy-atom RMSD
from native PDBQT in receptor frame (no fitting), rank 1 and minimum of
ranks 1–9 separately for each seed/state. Report primary policy separately
with all 1,540 slots retained, no post-hoc choice between alternative states.
RMSD only, not joint validity. `rmsd11` measured all 21,510 poses across
478 states, 2,390 runs. Primary prep09: ≤2 Å hits 722/969/1,103 at
Top 1/3/9 of 1,540 planned slots (185 blocked); medians 1.821/1.193/1.121 Å
on 1,355 actual runs. Direct Top 1 median 1.956 Å, 690 hits. Alternative
states are individually reported only; no best-state selection.

### Ordered continuation after rmsd11

1. `recover12`: recheck the remaining 26 against independent evidence.
   Start with 7RZL (ALA0 preceding MSE1, CSX, occupancy), 6XBO additive
   provenance, and unresolved ligand stereochemistry. No automatic charge,
   element, occupancy or stereochemistry changes, or component deletion.
2. Freeze and regenerate the common preparation from all 308 sources;
   compare shared artifacts against prep09. Keep experimental strata separate.
3. Measure same-pose RMSD and PB validity on the fixed 1,540-slot ledger.
4. Compare FD, Uni-Dock balance/detail and Vina under identical inputs.
5. Investigate ranking with held-out checks; do not tune to reported tests.
6. Benchmark throughput at matched effort and quality, no silent shortcuts.
7. Streamline CLI and code behind regression checks.
8. Rehearse Linux v0.9 packaging; no publication with outstanding rights,
   clean-host or reproducibility gates. Explicitly label partial evidence when
   a prerequisite is blocked; never replace input failures with predictions.

`olc12` hypothesis: 6XBO retain all 13 OLC lipids and both 2PE, no
PEG exemption. Pin original protein and CCD. Place missing O19 by ester
planarity, O23 by the R glycerol center. Grow missing tails using CCD
lengths/angles, trans/gauche torsions, explicit 9Z and clash-filtered beam
search. Test forward and reverse site order without ligand/score access;
require exact observed bytes, chirality, all heavy graphs, unique mappings
and final nonbonded gates. Diagnostic states only, not observed conformers.
7B2C has two Ni and 14 Xe in the original; removing UWT would not cure it.
`olc12` retained all 15 components, 187 modeled lipid/PEG atoms plus
42 protein additions per branch. All 30 exported component graphs checked;
minimum external heavy 2.694 Å and polar H 2.499 Å after preparation.
10 CUDA trials, 90 poses, ZIP `15dfa1a10b65366258bb553a24d30f725126eabe63e298f252a0e948c8936ead`.
All ten rank-one poses were ≤2 Å and PB-valid against the original
receptor (0.715–1.220 Å); this does not validate the modeled lipid tails.
`coverage12a` 283 distinct targets, 25 missing, 2,400 runs, 21,600 poses,
7,200 files checked, ZIP SHA-256 `29d6b95f1dd019262500b89dfd02d5d7af247e3ed69b0aa18ddb9a90ebf90433`.

`glycan12`: read-back of reciprocal source CONECT and fixed-column
coordinates confirms five intersite glycan links each. 7PRI B203 ND2 to
B405 C1 is 2.18429 Å, no symmetry correction indicated. 7Q27 A109 HD21
and HD22 are 0.05867 Å apart; five B sites also remain unsupported. No
hydrogen was dropped or glycosidic length range widened.

`rzl12`: the pinned header actually has ALA A0–MSE A1 LINK, so A1 is
not N-terminal. All eight MSE B74 coordinates have zero occupancy, not
only Se. Both Se–C distances across 15 sites range 1.902–2.014 Å, but
independent pinned MSE/CSX template preparation failed at B65 and B177.
REMARK 500 records a 1.30 Å LYS NZ–CSX OD contact without a corresponding
LINK. No inference of a bond, deletion, charge change or GPU submission.

`prep12` integration candidate: isolated single binary and source-hash
scoped free ACE (7RNI) and MSE (7W06) policies, no selecting ensemble
branches. Require exact shared PDBQT, box and reference hashes, then
all three archived artifacts per run against prep09 and both pilots.
`prep12` fresh preparation 421 s: 273 passed (271 retained, 7RNI and
7W06 added), 30 receptor and five identity blocks. All 273 ligand and
receptor PDBQT, box and crystal heavy reference hashes match their
respective parent inputs. Manifest SHA-256
`3f9e5c19cfb15a96b2c6e61607b2aeb2b9263bed9e7866366c3234a020879888`.
127 targets have 6,330 modeled atoms in total; 15 contain 38 Fe sites
with unassigned source charges (exported 0, not oxidation-state evidence).
Preparation is not docking. Separate warm-up 5SB2 seed 42: Uni-Dock
balance/detail and Vina each emitted seven modes; their rank-one RMSDs
0.44299/0.44299/0.46097 Å and PB-valid. Not a panel comparison.

`pb12b` uses PB 0.6.5 redock on original receptors; keep evaluation
errors distinct. Initial control resume incorrectly compared `docked`
to `evaluated`; corrected in a new report directory and test replay.
The prep09 control completed 1,355 evaluations (185 blocked slots),
then failed a final comparison of five-decimal serialized RMSD with full
precision at 1e-6. `finalize_pb12b.py` rechecked every raw result and pose
hash against the fixed ledger: exact equality after rounding each independent
RMSD to five decimals, maximum pre-rounding discrepancy 4.996e-6 Å, zero
threshold changes. `report_pb12.py` also recomputed joint endpoints from
full precision and pose-specific PB checks. No missing checks or evaluation
errors. Top 1 PB-valid 1,277/1,355; same-pose joint 706/951/1,075 at
Top 1/3/9 (45.84/61.75/69.81% of all 1,540 planned slots). Of 78 invalid
first poses, 56 failed organic-cofactor minimum distance (checks overlap).
This is the prep09 control, not a result for prep12 or the 283-target union.

`prep12` verified 1,365 runs and 4,095 parent artifact digests exactly;
175 blocked slots (35 targets). ZIP SHA-256
`5a1f34d9276f8fcc7fcbce574146aa41c0f297de95a59ad6687cf832c039243c`.
Of 1,365 evaluated, Top 1/3/9 symmetry RMSD medians 1.821/1.199/1.132 Å,
≤2 Å hits 727/974/1,108, rank-one PB-valid 1,287, same-pose joint
711/956/1,080, no missing PB checks or evaluation errors. Joint rates
on all 1,540 scheduled slots: 46.17/62.08/70.13%.

`additive12` diagnostic: direct PB atom pair readback for the 56 prep09
Top 1 organic distance failures found 385 clashing pairs, all involving
removed additives (30 EDO, 13 DMS, 11 GOL, 2 PEG trials). Re-evaluate all
five seeds on those 13 targets with identical prep12 poses and original
receptor minus only receipt-listed free additives. Keep modeled residues
out of this comparison. This selected diagnostic cannot replace the full
original-receptor results or estimate a prospective gain.

`additive12` completed, 65 identical trials rescored for validity only.
Organic distance failures 56→0; Top 1 PB-valid 8→58; same-pose joint
Top 1 4→10 and Top 9 35→47. Geometry-only hits unchanged at 14 and 47.
Four rank-one protein distance and three internal steric failures remain.
The six Top 1 joint gains are confined to 8CNH (5) and 6YMS (1). No
change to official metrics; this is not a redocking result.

`keep12` paired redocking diagnostic: 13/13 passed preserve-mode
preparation. Ligand PDBQT, box and crystal heavy hashes match prep12.
No omissions. Require exact additive coordinate readback, record changes
to shared receptor coordinates/types, and keep the three targets with
changed modeled coordinates separate from the matched-heavy group. Use
identical FD flags/seeds and the original PB receptor, never pick the best
protocol per target.

`keep12` completed 65/65 CUDA trials, 585 poses, 195 artifact hashes and
ZIP CRC verified (`0e12f0a7e8ff392bc5ef90a6da744f8de244848e8bc1719f5b2985f3e6d16d3d`).
A = standard docking/original evaluation, B = same poses/filtered evaluation,
C = preserve redocking/original evaluation. Top 1 median symmetry RMSD
4.569/4.569/1.783 Å; ≤2 Å 14/14/35, PB-valid 8/58/64, joint 4/10/34,
Top 9 joint 35/47/50. Organic minimum-distance failures 56/0/0. C's one
rank-one failure was protein distance (8EYE). On 10 matched-heavy targets
Top 1 joint was 4/5/29 of 50, Top 9 joint 33/40/39. On 3 changed receptors
Top 1 joint was 0/5/5 of 15 and median RMSD worsened 4.551→6.953 Å (A→C).
This selected diagnostic does not revise prep12 or justify global retention.
See `keep12/{paired.csv,comparison.csv,comparison.png}` for seed/target data.

`panel12` CUDA scheduling note: to prioritize Speed41/42/42b, the first
runner was deliberately stopped at exclusive directory creation before
balance 8BOM_QU6 seed 43 (FileExistsError on an empty reserved directory).
2,503 completed measurements (1,251 balance, 1,252 detail) passed output
hash readback. The reservation is not an engine failure. Resume under the
same lock with the unchanged runner after checking the reservation, receipts
and output hashes; 227 prepared trials remain. Exclude the interruption
from per-process timing, and do not treat the resumed runner wall as the
whole panel's elapsed time.

GPU comparison completed: verified the 2,503 prior outputs, resumed the
remaining 227, and rechecked all 2,730 pose hashes. Each arm evaluated
1,365 trials (273 targets × five seeds), with 175 blocked. Results in
`/mnt/data/PB2-308-v1/compare12-gpu-prep12/` exclude CPU Vina.

| Arm | Top-1 / best-9 median symmetry RMSD (Å) | Top-1 / Top-9 joint hits |
| --- | --- | --- |
| FD | 1.821 / 1.132 | 711 / 1,080 |
| Uni-Dock balance | 1.866 / 1.011 | 693 / 990 |
| Uni-Dock detail | 1.846 / 0.985 | 704 / 1,011 |

Joint means one pose passes both ≤2 Å and PB validity. Across all 1,540
slots FD Top-9 joint gains were +5.84 pp vs balance (95% CI 3.64–8.25)
and +4.48 vs detail (2.21–6.82), 10,000 paired target resamples. Both
Top-1 joint intervals include zero. Uni-Dock had lower best-9 medians.
These are accuracy results, not a matched-work throughput comparison.

Final four-arm results (`/mnt/data/PB2-308-v1/compare12-prep12/`): Vina
1.2.7 had 1,306 evaluated (pose hashes rechecked), 59 timeouts at 180 s,
175 blocked, no other failures. Counting all 1,540 slots, joint Top-1/9
hits were FD 711/1,080, balance 693/990, detail 704/1,011 and Vina
692/1,008. FD minus Vina: +1.23 pp (95% CI −1.23 to 3.64) and +4.68 pp
(2.40 to 7.08), respectively. No Top-1 interval excluded zero.

Descriptive sensitivity analysis on the 1,306 common evaluated pairs
(`matched1306.csv`; not the primary denominator): median Top-1/best-9
symmetry RMSD in Å and joint Top-1/9 hits were FD 1.652/1.098, 704/1,066;
balance 1.763/0.976, 685/975; detail 1.708/0.954, 697/995; Vina 1.721/1.114,
692/1,008. The Top-9 difference therefore persists among completed pairs.
The primary bootstrap intervals do not apply to this selected subset.

`panel12` preregistration: five seeds 42–46, nine modes maximum, Vina
1.2.7 via one CPU thread/exhaustiveness 8 per job, Uni-Dock balance/detail
via `--gpu_batch` with a single ligand per distinct box and seed. 180 s
per external process including startup and output, fixed before running.
Keep blocked, timeout, failed, and unscorable rows. Alternate Uni-Dock
arm order by target/seed and separate warm-ups. Do not compare throughput
of one-seed external processes directly with batched five-seed FD wall time.

`ace10` plan: 7Q5I has explicit HG and HS2 and an unlinked 2.251 Å
S···S contact. Keep blocked. For 7RNI the deposited FORMUL explicitly
states 2(C2 H4 O), the HET records and complete heavy graph match, and the
pinned CCD declares C–H for free ACE. Test the **literal deposited formula**
as a separate experimental model, not a claim about the crystallization
solution (which contains sodium acetate). Require no external links, exact
methyl H topology, geometry, clearance and exact exported graph. Model the
fourth nonpolar H only, not a new heavy O, charge or a renamed residue.
Do not generalize to other ACE entries or count this as confirmed chemistry.
`ace10` passed on 7RNI: 5,880 heavy atoms, no omissions, both neutral
XAC template sites verified as C=O and C–CH3 with minimum external heavy
contacts 2.838 and 2.949 Å. Five CUDA trials, 45 poses, all 15 artifacts
verified, ZIP `33c0b47d36e5a4df301a6c394dbf565acbc71aaed2150f7915c4fe3ac9000de5`.
278 distinct targets across policies, 30 still undocked.

`mse10` plan: test a separate Vina-only receptor build, never rename MSE
or replace Se in the graph. Vina 1.2.7 `atom_constants.h` explicitly lists
case-sensitive `Se` as scoring-equivalent to `S`; `model.cpp` uses XS S_P.
Preserve distinct element Z=34 and raw `Se`. Check two carbon neighbors,
neutral charge, CCD identity and geometry, PDBQT and native readback,
negative controls and an independent Vina typing comparison. No change to
stock/AD4 or full-cohort binaries. Reject incomplete/zero-occupancy sites.
The installed Vina 1.2.7 oracle returned identical Se/S score vectors on
15 synthetic pairs (three ligand types × five distances); the C negative
control differed on 13. This verifies the oracle's scoring convention at
reported precision, not selenium-specific physical accuracy.
`mse10-view2` exported 1,601 heavy atoms (22 side-chain additions), no
omissions. All 48 MSE heavy names, site identities and coordinates matched
7W06 source, including six mixed-case `Se` labels. Meeko returned −0.165
partial charges for the six atoms; do not use the worker's proposed zero
placeholder. Vina 1.2.7 accepted the actual receptor. 7RZL remains separate:
B74 Se occupancy zero, other fractional sites, N-terminal MSE and CSX B177.
The isolated `mse10` release binary (SHA-256
`a7808153033ff2a72bfc1ab8b3635b32292ba8f6f9a2013e19652984fd4d2feb`,
unchanged bundled PTX) passed a positive and eight negative input controls,
including a non-single bond. Native inspection read six Se/S_P sites.
7W06 completed five GPU trials, 45 poses; all 15 files matched disk, ledger
and ZIP, SHA-256 `441c1457f66cd24dc993138076a217412dd359ee9704c22d6366da06ee55e77d`.
279 distinct targets across policies, 29 undocked. This is not a general
Se release qualification or native Vina pose parity claim.

The proposed `identity10` worker was not adopted: actual RDKit tests with
the pinned source had three failures and five errors including an undefined
`heavy_key`. Independent inspection found precisely one P=O (zero H) and
one P–OH at each discordant center (6XHT P32/P33, 7B94 P4 and 8G0V P25,
zero-based). Exchanging them is not an automorphism of the supplied
protonated graph. The two equivalent OH on 7B94 P0 do not resolve P4.
5SAK and 8D5D retain explicit H-defined imine orientation only in the start.
No identity gate changes. Model-dependent state hypotheses are not proof of
an equivalent ligand.

`nad09` diagnostic replay used the verified 7XPO source and pinned NAD
CCD. B401 has 36/44 heavy atoms. Only N1N anchors the missing group;
C1D–N1N and C3N–C7N remain ambiguous. At 5° spacing, 7/72 angles for
each of two amide orientations cleared the diagnostic 2.50 Å heavy and
1.65 Å H thresholds, with up to 6.5904 Å displacement among those 14
placements. This is a sampled ambiguity check, not an energy ranking or
proof of a unique conformation. Independent chem-venv replay passed all
nine cofactor tests without skips: three complete controls rejected full
nicotinamide removal but recovered masked C4N/C5N, and the real B401 case
remained ambiguous. No NAD completion path enabled.

The isolated `hisevidence09` same-structure resolver passed 21 tests,
including the actual eight modeled receptors. Independent replay recorded
model hashes and zero qualifying votes for all eight. Two targets have
charge-annotated rings; the six others have modeled rings. Homologs are
absent (7CTM/7QPP), aligned to PHE (7PIH), charge annotated or missing a
ring H. Keep this as a diagnostic rather than a new production resolver.

The first `his09` diagnostic rejected all 12 requests **before** modeling:
manual template validation looked for ND1/NE2 on the incomplete source.
These are missing ring atoms, not observed atoms of zero occupancy. Move
manual validation after hash-checked repair; retain the two-N requirement,
reject conflicting hydrogens, duplicate requests and neutral overrides of
explicitly charged ring nitrogens. The frozen `his09b` retry tests receptor
conversion only. Neither a successful conversion nor an energy is evidence
of which state to choose.

`his09b` readback confirmed both requested templates without omissions for
7NUT, 7PIH, 7QPP and 7UJ5. All four HID/HIE pairs produced distinct PDBQT
hashes; none is selected. Both 7ZCC A273 branches exposed a second C273
tie. `his09c` passed receptor-only inspection for all four neutral A/C
combinations (10,527 heavy atoms, identical heavy coordinate multisets,
four distinct PDBQT digests). `hisevidence09/neutral-branches.csv` captures
all 16 probes including four first-pass refusals. Do not choose or rank
states by conversion success. Both 7CTM A0 branches
exposed CSD A181. The source has explicit HD2; using ordered vectors from
SG to OD1/OD2/CB gives opposite signed volumes (+4.115 vs CCD ideal −3.408
Å³), while CA to N/C/CB agrees (+2.485 vs +2.608 Å³). This is not by
itself a stereochemical assignment. Do not exchange oxygen labels, drop
HD2, or treat CSD as CYS to make a template match.

A separate diagnostic probes both manual neutral states only for ties with
no explicit ring charge or ring proton, to reveal later parsing failures.
These branches are not main-cohort inputs; passing either or both does not
identify the protonation state. Never select a branch by docking score or
by the reference ligand. Exclude the two ND1+ cases from that experiment.

### Prep08 isolated succinimide feasibility

7P1F contains two sequential SNN–GLY pairs. CCD SNN alternate labels
C2/C3/N3/O2 correspond to C/CA/N/O. The nominally missing GLY N may
already be the preceding imide N1. Test a narrowly scoped internal composite
only when complete CCD connectivity, sequence, distances, valence and
stereochemistry support that interpretation. Require exact exported peptide
neighbors and retained H parents. No new N, no deletion or parent substitution.
This is a hypothesis, not an accepted template or a counted recovery.

Both 7P1F copies have a bare TER before SNN and no explicit CONECT
supporting the flank bonds. The isolated `snn08/tools` adapter requires
both sites and records the geometry-only inference. Do not integrate that
TER interpretation into ordinary peptide assembly. Six tests passed in
the pinned chemistry environment. The standalone diagnostic uses distinct
SNN padder labels, not replacements for the stock peptide padders. Test
native inspection, scoring and five seeds separately; no contribution to
the prep07 ledger. The helper and its structure-derived fixtures stay local.

`snn08` passed native inspection, scoring and graph checks; 5/5 CUDA runs,
45 predictions. Verified all 15 artifact hashes, SDF counts, ZIP CRC and
six exported single bonds. The ASP127.C–SNN128.N3 distances across TER
are 1.43066 Å (A) and 1.49624 Å (B); geometry and successful docking do
not establish those links. Keep the case blocked in the integrated policy
pending independent connectivity evidence. `snn08/7P1F-experimental.zip`
SHA-256 `baed22fdf101a7415494f19fa4c397029ea8f5f2046d3b8c1b8dc19f94b943c3`.

### Alpha carbon experiment (next isolated policy)

The initial synthetic-only CA/N solver proposal requires CB for a missing
CA and a consecutive predecessor for a missing N. None of the four intended
real cases satisfies its conditions: 7N6F, 7P2I and 7XPO retain N/C/O only;
7PJQ lacks residue 343 before Gly 344. Do not ship that solver. For internal
N/C/O-only sites, fit CA to neighboring peptide planes with SciPy; require
local trans geometry, convergence and length/angle/clash gates. Side chain
must subsequently pass separate chirality and geometry checks. Reject chain
breaks. Mask CA and all side-chain atoms at the middle internal candidate
in each original receptor, no retry selection. Check errors against held-out
CA coordinates, never use these controls as actual cohort inputs.

The first file-middle mask tested 308 structures: 211 accepted (68.51%),
median/P95/max CA errors 0.03192/0.08396/0.15534 Å. All 81 chain-break
rejections straddled chain IDs; the file-middle rule inadvertently selected
many chain ends. Another 13 failed geometry and three had ambiguous context.
The separate internal-only control preselected same-chain consecutive
neighbors before choosing the middle site, one attempt per original target.
All 308 IDs had candidates: 283 accepted (91.88%), 22 rejected for geometry
and three for ambiguous context. Accepted median/P95/max CA errors were
0.03425/0.09125/0.22468 Å (nearest-rank P95); 276/283 were within 0.10 Å.
The maximum was 7PUV TRP C4 and is retained. `prep06/alpha06_internal.csv`
SHA-256 `88def25d1771f392331bea97ae93256f36d38431353df273fce74008e5c04396`.
This changed site selection, not the solver. Neither control measures the
unknown coordinates of the three genuinely incomplete sites or docking quality.

## Linked PLP pilot (separate from prep04)

Test only explicit internal LYS–PLP Schiff bases. Require both raw sites,
complete heavy atoms, sole external PLP CONECT to Lys NZ, the full PLP
connectivity and missing leaving O4A, an explicit NZ +1 and the matching
CCD LLP C4′=NZ double bond. Do not use free PLP as a bonded template.
Model protonated iminium (NZ+), neutral pyridine/phenol and dianionic
phosphate as a declared experimental microstate, not a measured protonation
assignment. No alignment to ligand coordinates. Use a temporary composite
residue for Meeko; preserve original source labels in provenance, verify
all heavy coordinates/elements, bonds and charge after export and run native
inspection/score validation. Reject ambiguous inputs, including unknown
metals and unsupported links. Check 6Z4N and 7NXO plus free PLP 7KB1 as
negative control. No changes to the frozen prep04 cohort.

Isolated `linked05/test1/pilot.json` SHA-256
`623e986cb47d23a96a7319993ca9ec5d49d0c0f4f909f180346b3f750d986031`:
6Z4N_Q7B and 7NXO_UU8 passed preparation, native inspection, complex
scoring and reference graph/symmetry checks. All four exported NZ=C4A
bonds were double and nonrotatable, with NZ formal +1. All 96 heavy
coordinates across the four sites matched source PDB coordinates at
PDBQT precision. 7KB1_WBJ was correctly refused by this **linked** path,
not a rejection by standard preparation. This uses an isolated Meeko
adapter, not a shipping `fdprep` option. Separate CUDA pilot: both IDs completed five seeds × nine modes (90 poses),
30 artifact digests and ZIP CRC verified. ZIP SHA-256
`eb74a26506410f9d202b6d02b277a9e1f3df68c8d5fe13379eddd1c30e77fced`.
These are not prep04 or prep05 predictions.

## PB2 prep03

Use only the dedicated clean source snapshot and its pinned CCD resources.
No reuse of earlier prepared files, poses, models or ranking. First audit the
three filter policies on all 308. Then exercise the real preparation code,
keeping blocked targets and identity mismatches explicit. Do not call input
conversion docking success. Keep previous cohorts and outputs immutable.

### Prep03 preparation evidence

`9feb5569c7743be72d633a16945d3d47b1113206b88b068799d3bb5f9b3b4135`
(standard manifest): 244 passed, 59 receptor and five identity blocks.
Gemmi-filter audit only: 308 preserve, 308 standard, 187 protein-metal
(121 review; supersedes pre-Gemmi 224). 111 accepted targets had 681
removed additives. Against ion02, 241 shared IDs had identical ligand
PDBQT and boxes but 146 receptor PDBQT differences. Gained 7KB1_WBJ,
7PGX_FMN and 7TM6_GPJ; lost 6WTN_RXT (geometry), 7NR8_UOE and 8EX2_Q2Q
(single remaining ligand-residue H in each receptor). No union of results.
Of 316 metal records checked by coordinates and type, 279 explicit formal
charges matched, and 37 Fe without input charge exported formal zero. This
is not oxidation-state validation. Independent prep03 GPU run with the frozen ion02 executable: 244 × five
seeds (42–46) completed, 320 trials blocked before launch. Nine modes per
run, 10,980 poses. Verified artifact hashes, SDF/PDBQT atom map, elements,
maximum coordinate-component difference 0.00050 Å and archive CRC.
Ledger `ad977dd6ec585019d9049da6a47e4fc1e009ad5ade2b66805f0c507052a2a5c4`;
ZIP `62f679b7cea26cf9e5ed295ac5339d321771a96ae2580a5859701339db4d1d7e`.
No gain in total coverage and no claim of physical validity or accuracy.
