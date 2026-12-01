# RCSB PDB benchmark complexes

Four protein–ligand crystal structures prepared as `fdmol-v1` inputs, with the
crystal box, crystal ligand heavy-atom coordinates and an AutoDock Vina 1.2.7
reference. They are **inputs and an upstream reference**, not evidence that
FerrumDock docks them or agrees with Vina. No comparison between FerrumDock
scores and these references has been made.

[`manifest.json`](manifest.json) records source URLs, download times, raw PDB and
CCD SHA-256, chain selection, stripped-record counts, residue templates,
stereocenter checks, ligand contacts, tool versions and per-file SHA-256.
[`prepare.py`](prepare.py) regenerates everything (command in its docstring; it
needs network access). A re-run on the same day reproduced every per-complex
file byte for byte; `manifest.json` changes in its download timestamps.
Pins cover rdkit, meeko, scipy, gemmi and vina; numpy and other transitive
packages are not pinned (numpy 2.5.5 was resolved).

## Contents

| ID | Ligand | Receptor | Receptor / ligand atoms | Active torsions | Vina `score()` total | `optimize()` total |
| --- | --- | --- | --- | --- | --- | --- |
| `10gs` | `VWW` A 210 | chains A+B | 3972 / 39 | 16 | -6.672 | -7.207 |
| `3ptb` | `BEN` A 1 | chain A + structural `CA` A 480 | 2010 / 12 | 1 | -5.806 | -5.839 |
| `1stp` | `BTN` A 300 | chain A + its BIOMT 3 mate as chain B | 2224 / 19 | 6 | -7.372 | -7.767 |
| `1hsg` | `MK1` B 902 | chains A+B | 1842 / 49 | 14 | -10.950 | -11.385 |

Energies are kcal/mol. Both arrays have eight slots, labelled from the
`Vina.score` / `Vina.optimize` docstrings (Vina/Vinardo columns): `total,
lig_inter, flex_inter, other_inter, flex_intra, lig_intra, torsions,
lig_intra_best_pose`. `optimize()` ran in a separate object from the crystal
pose; its coordinates are not stored. No separate grid-score API was captured.
Both calls follow `compute_vina_maps` with default spacing and `no_refine=False`.

## Selection

- All waters are removed, including any that bridge ligand and protein. Both
  `MES` buffer molecules of 10GS and its second `VWW` (chain B site) are removed.
  No selected entry has alternate-location records.
- 10GS: chain B has four residues within 8 Å of the chain A ligand, so the
  homodimer is kept. 1HSG: the site is at the A+B interface.
- **1STP:** the deposited file has one chain, but the author-declared biological
  unit is a tetramer. The `REMARK 350` BIOMT 3 image puts a neighboring
  subunit's TRP 120 3.70 Å from biotin. That whole image is added as chain B, with
  the deposited matrix. The other two images have no atom within 8 Å of the
  ligand and are omitted.
- 3PTB: the calcium ion is retained (AD type `Ca`, charge +2 from the Meeko
  template). It has no covalent bond; its coordination is not modeled.

## Chemistry and its limits

- Receptor graph, bond orders, protonation and charges come from Meeko 0.8.0
  default residue templates, including disulfides (six in 3PTB). All histidines
  are the `HIE` default. No pKa prediction, hydrogen-bond network optimization,
  side-chain flip or minimization was done.
- **Chain ends are not physiological.** N-termini carry no `NH3+`: Meeko leaves
  them as the neutral internal-residue form (an N-terminal proline has no N–H;
  other N-termini have one). A deposited `OXT` selects a carboxylate template
  (10GS, 3PTB). Without one (1STP, 1HSG) the C-terminal carbonyl is left with an
  open, uncapped link. The graph does not represent the missing valence. 1STP is
  also truncated to residues 13–133 and 10GS lacks residue 1 (`REMARK 465`).
- Meeko may swap the equivalent C-terminal `O`/`OXT` names (10GS, 3PTB) and
  re-aligns the `CA` ion name. Receptor PDBQT serials are new, `1..N`.
  Preparation fails unless the receptor heavy atoms otherwise equal the
  selected deposited atoms and coordinates.
- Ligand heavy-atom bonds, formal charges and hydrogen counts are those of the
  RCSB Chemical Component Dictionary entry, matched to PDB atom names. **All
  four ligands are therefore in the neutral CCD form** (neutral benzamidine and
  neutral carboxylic acids), not a physiological pH state, while the receptor
  side chains are charged by template. Tetrahedral `R`/`S` centers computed from
  the crystal coordinates match the CCD.
- Added hydrogen positions are RDKit geometric placements. Ligand charges are
  Meeko's default (Gasteiger); nonpolar hydrogens are merged into carbon. Ligand
  torsions are Meeko defaults. Ligand PDBQT residue labels are Meeko's
  placeholders (`UNL`); use `crystal_ligand_heavy.json` to map serials to
  deposited atom names.
- `box.json`: center of the ligand heavy-atom bounding box; each side is
  `max(span + 8.0, 20.0)` Å.

## Source and attribution

Structures are from the [RCSB Protein Data Bank](https://www.rcsb.org): entries
10GS, 3PTB, 1STP and 1HSG, plus Chemical Component Dictionary entries VWW, BEN,
BTN and MK1. PDB archive data are available under CC0 1.0. Raw downloads are not
committed. This does not select a distribution license for the repository.

The directory is about 1.5 MB (`du -sh`).
