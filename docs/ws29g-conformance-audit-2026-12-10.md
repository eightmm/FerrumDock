# WS29-G Live Chemistry & Preparation Conformance Audit (2026-12-10)

- **Audit date:** `2026-12-10`
- **Audited baseline:** `main` at `588aed1` (includes `#162` WS29-A 3D SDF, `#167` WS29-C SMILES/2D embedding, `#169` WS29-B conformers, `#180` WS29-F `prepare-ligand-native` CLI, `#184` WS29-E pocket rotamers)
- **Compared pipelines:**
  - **Native:** `ferrumdock prepare-ligand-native` (`--scoring vina` / `--scoring ad4`) + `inspect-prepared` + `score-complex` (zero Python/RDKit/Meeko)
  - **External reference:** `tools/prepare_input.py` pinned to `RDKit 2026.9.3` + `Meeko 0.8.0` (`--seed 42`)

---

## 1. Live 11-Molecule Conformance Matrix

Every SMILES case used `--seed 42` for coordinate embedding in both pipelines. `01_butanol_3d_sdf` reused the pinned 3D crystal/test geometry `crates/fd-chem/tests/fixtures/native_score/butanol.sdf`.

| # | Molecule / Fixture | Native Accepted | Meeko Accepted | Native Charge Model | `--scoring ad4` Native | Atoms (Nat / Mk) | Bonds (Nat / Mk) | AD4 & XS Types Parity | `max \|Δq\|` (e) | Active Torsions / `TORSDOF` (Nat vs Mk) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | `butanol.sdf` (3D SDF) | Yes | Yes | `RdkitGasteiger12V1` | `ok` | 6 / 6 | 5 / 5 | Exact (`3×C/C_H, C/C_P, OA/O_DA, HD/none`) | `0.000` | `2 / 2` (`eff 2.0`) vs `3 / 3` (`eff 2.5`) |
| 2 | `OCCOCCO` (diethylene glycol) | Yes | Yes | `RdkitGasteiger12V1` | `ok` | 9 / 9 | 8 / 8 | Exact (`4×C/C_P, 2×OA/O_DA, OA/O_A, 2×HD/none`) | `0.000` | `4 / 4` (`eff 4.0`) vs `6 / 6` (`eff 5.0`) |
| 3 | `OCCc1ccccc1C(N)=O` (amide + OH) | Yes | Yes | `ApproximateSigmaV1` | Rejected (`approx-sigma-v1` blocked for AD4) | 15 / 15 | 15 / 15 | Exact (`6×A/C_H, C/C_H, 2×C/C_P, N/N_D, OA/O_A, OA/O_DA, 3×HD`) | `0.000` | `2 / 2` (`eff 2.0`) vs `4 / 4` (`eff 3.5`) |
| 4 | `CC(=O)NC` (N-methylacetamide) | Yes | Yes | `ApproximateSigmaV1` | Rejected (`approx-sigma-v1` blocked for AD4) | 6 / 6 | 5 / 5 | Exact (`C/C_H, 2×C/C_P, N/N_D, OA/O_A, HD`) | `0.000` | `0 / 0` (`eff 0.0`) vs `0 / 0` (`eff 0.0`) |
| 5 | `OCCCl` (2-chloroethanol) | Yes | Yes | `RdkitGasteiger12V1` | `ok` | 5 / 5 | 4 / 4 | Exact (`2×C/C_P, Cl/Cl_H, OA/O_DA, HD`) | `0.000` | `1 / 1` (`eff 1.0`) vs `2 / 2` (`eff 1.5`) |
| 6 | `Cc1ccc(Cl)cc1` (4-chlorotoluene) | Yes | Yes | `ApproximateSigmaV1` | Rejected (`approx-sigma-v1` blocked for AD4) | 8 / 8 | 8 / 8 | Exact (`5×A/C_H, A/C_P, C/C_H, Cl/Cl_H`) | `0.000` | `0 / 0` (`eff 0.0`) vs `0 / 0` (`eff 0.0`) |
| 7 | `c1ccncc1` (pyridine) | Yes | Yes | `RdkitGasteiger12V1` | `ok` | 6 / 6 | 6 / 6 | Exact (`3×A/C_H, 2×A/C_P, NA/N_A`) | `0.000` | `0 / 0` (`eff 0.0`) vs `0 / 0` (`eff 0.0`) |
| 8 | `CS(=O)(=O)N` (methanesulfonamide) | **No** | Yes | — | Rejected (`unsupported cumulated or exocyclic aromatic multiple bond`) | — / 7 | — / 6 | Meeko only (`C/C_P, S/S_P, 2×OA/O_A, NA/N_DA, 2×HD`) | — | — vs `1 / 1` (`eff 0.5`) |
| 9a | `CC(=O)[O-]` (acetate anion) | Yes | Yes | `ApproximateSigmaV1` | Rejected (`approx-sigma-v1` blocked for AD4) | 4 / 4 | 3 / 3 | Exact (`C/C_H, C/C_P, 2×OA/O_A`) | `0.000` | `0 / 0` (`eff 0.0`) vs `0 / 0` (`eff 0.0`) |
| 9b | `C[N+](C)(C)C` (tetramethylammonium) | Yes | Yes | `ApproximateSigmaV1` | Rejected (`approx-sigma-v1` blocked for AD4) | 5 / 5 | 4 / 4 | Exact (`4×C/C_P, N/N_P`) | `0.000` | `0 / 0` (`eff 0.0`) vs `0 / 0` (`eff 0.0`) |
| 10 | `NC(=N)c1ccccc1` (benzamidine, unspecified `C=N`) | **No** | **No** | — | Both fail closed (Native: `internal heteroatom double-bond stereo unsupported`; Meeko: `unassigned potential stereochemistry`) | — | — | Fail-closed parity | — | — |

---

## 2. Shared-Geometry Single-Point Energy Comparison (`butanol.sdf` vs `fixtures/pdb_complexes/3ptb/receptor.fdmol`)

On the shared 3D geometry of `butanol.sdf`:

- **Vina (`score-complex --scoring vina`):**
  - `intermolecular`: **`1.860419505215 kcal/mol`** (Native) vs **`1.860419505215 kcal/mol`** (Meeko) — **exact match**
  - `intramolecular`: **`-0.002616052848 kcal/mol`** (Native) vs **`-0.002616052848 kcal/mol`** (Meeko) — **exact match**
  - `reported_score`: `1.665669434888` (Native, `vina_effective_torsions = 2.0`, `conformational_divisor = 1.11692`) vs `1.623190250155` (Meeko, `vina_effective_torsions = 2.5`, `conformational_divisor = 1.14615`)
- **AD4 (`score-complex --scoring ad4`):**
  - `intermolecular_ad4_kcal_mol`: **`4.431001859263 kcal/mol`** (Native) vs **`4.431001859263 kcal/mol`** (Meeko) — **exact match**

---

## 3. Summary of Parity Findings & Open Gaps

1. **Atom typing, H merging, and charges (`9/9` shared accepted ligands):**
   - Native (`prepare-ligand-native`) matches `tools/prepare_input.py` (`RDKit 2026.9.3` + `Meeko 0.8.0`) on heavy+polar-H atom count, united-atom nonpolar H merging, AD4 atom labels (`A`, `C`, `Cl`, `HD`, `N`, `NA`, `OA`), Vina XS types (`C_H`, `C_P`, `Cl_H`, `N_A`, `N_D`, `N_P`, `O_A`, `O_DA`), and sorted PDBQT partial charges (`max |Δq| = 0.000 e` across all 9 shared ligands).
2. **AD4 charge-domain fail-closed boundary:**
   - `--scoring ad4` natively accepts `RdkitGasteiger12V1` molecules (`butanol`, `OCCOCCO`, `OCCCl`, `c1ccncc1`) and intentionally rejects `ApproximateSigmaV1` ligands (`OCCc1ccccc1C(N)=O`, `CC(=O)NC`, `Cc1ccc(Cl)cc1`, `CC(=O)[O-]`, `C[N+](C)(C)C`).
3. **Intentional policy divergence — terminal polar-H torsions:**
   - Native freezes terminal `-OH` and `-NH2` hydrogen-only rotors, whereas Meeko 0.8.0 rotates them (`+1` per terminal `-OH` / `-NH2`). On shared 3D geometry this leaves intermolecular/intramolecular terms identical while shifting Vina's `conformational_divisor`.
4. **Remaining functional-group / scope gaps:**
   - **Hypervalent sulfonyl (`CS(=O)(=O)N`):** rejected natively (`unsupported cumulated or exocyclic aromatic multiple bond`), accepted by Meeko (`S/S_P`).
   - **Macrocycles & unassigned imine E/Z:** Fail closed intentionally; unspecified `NC(=N)c1ccccc1` fails closed in both pipelines.

---

## 4. Native Receptor Parity vs Meeko 0.8.0 (`WS29-D`, `prepare-receptor-native`)

Compared `ferrumdock prepare-receptor-native --termini neutral-n --drop-hetero` (`GasteigerMarsili12V1`, self-contained Apache-2.0 templates, zero AmberTools/`ff14sb`) against `tools/prepare_input.py` (`RDKit 2026.9.3` + `Meeko 0.8.0`) on four pinned panel PDB structures (`data/local/panel_v1/raw/{3PTB,10GS,1HSG,1STP}.pdb`), scoring each complex against its pinned `fixtures/pdb_complexes/<id>/ligand.fdmol`:

| PDB (Chains) | Atoms (Nat / Mk) | Only Nat / Mk | AD4 Type Mismatches | Max `\|Δq\|` (e) | Internal Non-terminal Max `\|Δq\|` (e) | Vina `intermolecular` (Nat vs Mk, kcal/mol) | AD4 `intermolecular_ad4_kcal_mol` (Nat vs Mk) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `3PTB` (`A`, 6 S-S) | `2009` / `2009` | `0` / `0` | `0` | `0.0200` (N-term `ILE16 N`) | `0.0040` (`HIS91 C`) | `-6.145862639771` vs `-6.145862639771` | `-4.523956` vs `-4.513811` |
| `10GS` (`AB`) | `3972` / `3972` | `0` / `0` | `0` | `0.0210` (N-term `PRO2 N`) | `<= 0.004` | `-12.330716355712` vs `-12.330716355712` | `-7.962915` vs `+476.114072` (`SER A 65 HG` H-angle clash at `0.742 A` in Mk) |
| `1HSG` (`AB`) | `1842` / `1842` | `0` / `0` | `0` | `0.0210` (N-term `PRO1 N`) | `<= 0.004` | `-19.281465318939` vs `-19.281465318939` | `-11.953528` vs `-11.968869` |
| `1STP` (`A`) | `1112` / `1112` | `0` / `0` | `0` | `0.0200` (C-term `VAL133 C`) | `0.0030` (`LEU124 N`) | `-8.697871836916` vs `-8.697871836916` | `-5.930312` vs `-4.647653` |

### Key receptor parity conclusions
1. **Zero missing/extra atoms and zero AD4/XS typing mismatches** across all `8,935` receptor atoms in the four multi-chain / disulfide-containing proteins (`only_nat = 0`, `only_mk = 0`, `ad_type_mismatches = 0`).
2. **Exact Vina single-point energy parity** to 12 decimal places on all four crystal complexes (`score-complex --scoring vina`).
3. **Sub-0.005 e internal partial-charge parity** across canonical amino acids (including symmetric carboxylate `-0.5/-0.5`, 3-nitrogen guanidinium `+1/3` seeding, and planar conjugated phenolic `TYR OH`); residual `0.020–0.021 e` differences are confined to polymer termini due to intentional explicit C-terminal carboxylate vs uncapped truncation policy.
4. **AD4 close-contact note:** Fixed-geometry polar-H (`-OH`, `-SH`) placement angle without crystallographic H-bond optimization can differ near tight pocket contacts (e.g. `10GS` `SER A 65 HG`, `1STP`), shifting static AD4 pair energies while leaving Vina heavy-atom scoring unaffected.
