# FerrumDock Benchmark Panel v1 (`fd-benchmark-panel-v1`)

FerrumDock Benchmark Panel v1 is a blind, stratified **35-target** re-docking panel (`24` `dev`, `11` `held_out`) built from **270** pre-registered public RCSB PDB entries (`Astex Diverse`, `CASF-2016`, target-series entries, and the 4 FerrumDock anchor complexes `10gs`, `3ptb`, `1stp`, and `1hsg`) without consulting any docking result. **No docking runs have been performed yet**; only preparation validation (`ferrumdock inspect-prepared`) and crystal-pose scoring (`ferrumdock score-complex`) ran during panel construction.

See [docs/benchmark-panel.md](../../docs/benchmark-panel.md) for the panel design contract and [benchmarks/search_policy_protocol.md](../search_policy_protocol.md) for the search evaluation, symmetry, and geometry-check protocol.

## 1. Strata and split summary

### Torsion strata and frozen split

| Torsion stratum | Observed torsion range | Total | `dev` (anchors) | `held_out` |
| --- | --- | ---: | ---: | ---: |
| `0-2` | 1 (`0-1` rigid) | 5 | 3 (1) | 2 |
| `3-6` | 4–6 | 10 | 7 (1) | 3 |
| `7-12` | 7–11 | 10 | 7 (0) | 3 |
| `13+` | 14–22 | 10 | 7 (2) | 3 |
| **Total** | **1–22** | **35** | **24 (4)** | **11** |

- **`dev` (24 targets):** Includes all 4 FerrumDock anchors (`10gs`, `3ptb`, `1stp`, `1hsg`). Hyperparameters and search-policy adjustments may **only** be tuned on `dev`.
- **`held_out` (11 targets):** Contains 0 anchors; frozen for out-of-sample evaluation.

### Pocket types

| Pocket type | Definition (`prepare_panel.py`) | Count |
| --- | --- | ---: |
| `buried` | Single pocket chain within `5.0 A`, `>= 80%` of ligand heavy atoms with `>= 15` receptor heavy-atom neighbors within `6.0 A` | 21 |
| `open` | Single pocket chain within `5.0 A`, burial fraction `< 80%` | 9 |
| `interface` | `>= 2` kept receptor chains within `5.0 A` of ligand heavy atoms | 5 |
| **Total** | | **35** |

### Chemical and structural diversity

| Property | Count | Selected targets |
| --- | ---: | --- |
| Rigid ligands (`0-1` active torsions) | 5 | `1e3g`, `1t5z`, `1xow`, `1xoz`, `3ptb` |
| Charged ligands (`formal_charge = +1`) | 5 | `1elb`, `1elc`, `1epr`, `1etr`, `4er1` |
| Multi-chain receptors (`chain_count = 2`) | 6 | `10gs`, `1hpx`, `1hsg`, `1jla`, `1odx`, `1stp` |
| Metal-adjacent active sites (`ZN` within `5.0 A`) | 4 | `1if7`, `1tlp`, `1uml`, `2ada` |
| Retained-ion targets | 5 | `1if7` (`ZN`), `1tlp` (`ZN`), `1uml` (`ZN`), `2ada` (`ZN`), `3ptb` (`CA`) |

## 2. Full target table (35 targets)

All values below are taken directly from [`manifest.json`](manifest.json). Crystal-pose scores are `reported_score` values from `ferrumdock score-complex` on the deposited heavy-atom coordinates after preparation (`vina` and `vinardo`). Note that the two protonated (`+1`) 14-torsion elastase peptidomimetics `1elc` (`-2.589` Vina / `-0.451` Vinardo) and `1elb` (`-4.406` Vina / `-2.649` Vinardo) have weak/out-of-range crystal `reported_score` values under unweighted torsions and Gasteiger/CCD typing. `1stp` (`2.60 A`) is retained via the explicit anchor exception (which also applies `REMARK 350` BIOMT operator 3 to generate symmetry mate chain `B` from chain `A`, recorded in `receptor.symmetry_mates`); the other 31 non-anchor targets satisfy `resolution <= 2.50 A` without anchor gate bypasses.

| Target ID | PDB ID | Res. (A) | Source set | Ligand (`resname`) | Active torsions (stratum) | Charge | Kept chains | Pocket type | Retained ions | Split | Crystal Vina | Crystal Vinardo |
| --- | --- | ---: | --- | --- | --- | ---: | --- | --- | --- | --- | ---: | ---: |
| `10gs` *(anchor)* | `10GS` | 2.20 | anchor | `VWW` | 16 (`13+`) | 0 | 2 (`A,B`) | `interface` | — | `dev` | -6.674 | -5.962 |
| `1az8` | `1AZ8` | 1.80 | trypsin | `IN4` | 9 (`7-12`) | 0 | 1 (`A`) | `buried` | — | `dev` | -7.384 | -6.496 |
| `1c83` | `1C83` | 1.80 | CASF-2016 / PTP1B | `OAI` | 5 (`3-6`) | 0 | 1 (`A`) | `buried` | — | `dev` | -7.235 | -5.555 |
| `1c86` | `1C86` | 2.30 | CASF-2016 / PTP1B | `OPA` | 5 (`3-6`) | 0 | 1 (`A`) | `buried` | — | `dev` | -6.459 | -5.516 |
| `1drj` | `1DRJ` | 2.50 | DHFR | `RIP` | 4 (`3-6`) | 0 | 1 (`A`) | `buried` | — | `held_out` | -6.862 | -5.922 |
| `1e3g` | `1E3G` | 2.40 | CASF-2016 / androgen receptor | `R18` | 1 (`0-2`) | 0 | 1 (`A`) | `buried` | — | `held_out` | -11.123 | -9.412 |
| `1elb` | `1ELB` | 2.10 | elastase | `0Z4` | 14 (`13+`) | +1 | 1 (`A`) | `open` | — | `dev` | -4.406 | -2.649 |
| `1elc` | `1ELC` | 1.75 | elastase | `0Z3` | 14 (`13+`) | +1 | 1 (`A`) | `buried` | — | `held_out` | -2.589 | -0.451 |
| `1epr` | `1EPR` | 2.30 | CASF-2016 / endothiapepsin | `0QS` | 21 (`13+`) | +1 | 1 (`E`) | `open` | — | `dev` | -8.066 | -5.643 |
| `1etr` | `1ETR` | 2.20 | CASF-2016 / thrombin | `MIT` | 11 (`7-12`) | +1 | 1 (`H`) | `open` | — | `dev` | -8.371 | -6.685 |
| `1ets` | `1ETS` | 2.30 | CASF-2016 / thrombin | `MID` | 9 (`7-12`) | 0 | 1 (`H`) | `buried` | — | `held_out` | -9.949 | -7.798 |
| `1f0s` | `1F0S` | 2.10 | Factor Xa | `PR2` | 5 (`3-6`) | 0 | 1 (`A`) | `open` | — | `held_out` | -8.068 | -5.750 |
| `1h1p` | `1H1P` | 2.10 | CDK2 | `CMG` | 4 (`3-6`) | 0 | 1 (`A`) | `buried` | — | `dev` | -7.199 | -5.017 |
| `1h1q` | `1H1Q` | 2.50 | CDK2 | `2A6` | 5 (`3-6`) | 0 | 1 (`A`) | `buried` | — | `dev` | -6.214 | -3.472 |
| `1hpx` | `1HPX` | 2.00 | CASF-2016 / HIV-1 protease | `KNI` | 16 (`13+`) | 0 | 2 (`A,B`) | `interface` | — | `dev` | -8.288 | -5.502 |
| `1hsg` *(anchor)* | `1HSG` | 2.00 | anchor | `MK1` | 14 (`13+`) | 0 | 2 (`A,B`) | `interface` | — | `dev` | -10.956 | -8.033 |
| `1if7` | `1IF7` | 1.98 | CASF-2016 / carbonic anhydrase II | `SBR` | 7 (`7-12`) | 0 | 1 (`A`) | `open` | `ZN` | `dev` | -6.065 | -4.611 |
| `1jla` | `1JLA` | 2.50 | Astex Diverse | `TNK` | 7 (`7-12`) | 0 | 2 (`A,B`) | `buried` | — | `dev` | -10.846 | -9.462 |
| `1k1i` | `1K1I` | 2.20 | trypsin | `FD1` | 10 (`7-12`) | 0 | 1 (`A`) | `open` | — | `dev` | -7.329 | -5.973 |
| `1odx` | `1ODX` | 2.00 | HIV-1 protease | `0E8` | 18 (`13+`) | 0 | 2 (`A,B`) | `interface` | — | `held_out` | -7.292 | -5.278 |
| `1ppc` | `1PPC` | 1.80 | trypsin | `MID` | 9 (`7-12`) | 0 | 1 (`E`) | `open` | — | `dev` | -8.289 | -6.668 |
| `1ppm` | `1PPM` | 1.70 | penicillopepsin | `0P1` | 18 (`13+`) | 0 | 1 (`E`) | `buried` | — | `held_out` | -8.451 | -7.133 |
| `1stp` *(anchor)* | `1STP` | 2.60 | anchor | `BTN` | 6 (`3-6`) | 0 | 2 (`A,B`) | `interface` | — | `dev` | -7.377 | -5.922 |
| `1t5z` | `1T5Z` | 2.30 | androgen receptor | `DHT` | 1 (`0-2`) | 0 | 1 (`A`) | `buried` | — | `dev` | -11.089 | -9.255 |
| `1tlp` | `1TLP` | 2.30 | thermolysin | `RDF` | 16 (`13+`) | 0 | 1 (`E`) | `open` | `ZN` | `dev` | -5.677 | -3.416 |
| `1uml` | `1UML` | 2.50 | Astex Diverse | `FR4` | 11 (`7-12`) | 0 | 1 (`A`) | `buried` | `ZN` | `held_out` | -8.941 | -6.672 |
| `1v0p` | `1V0P` | 2.00 | Astex Diverse | `PVB` | 10 (`7-12`) | 0 | 1 (`A`) | `buried` | — | `dev` | -7.835 | -5.292 |
| `1vcj` | `1VCJ` | 2.40 | Astex Diverse | `IBA` | 11 (`7-12`) | 0 | 1 (`A`) | `buried` | — | `held_out` | -6.677 | -5.223 |
| `1x7j` | `1X7J` | 2.30 | ER | `GEN` | 4 (`3-6`) | 0 | 1 (`A`) | `buried` | — | `dev` | -9.202 | -7.343 |
| `1xow` | `1XOW` | 1.80 | androgen receptor | `R18` | 1 (`0-2`) | 0 | 1 (`A`) | `buried` | — | `dev` | -11.360 | -9.758 |
| `1xoz` | `1XOZ` | 1.37 | Astex Diverse | `CIA` | 1 (`0-2`) | 0 | 1 (`A`) | `buried` | — | `held_out` | -12.403 | -9.291 |
| `2ada` | `2ADA` | 2.40 | CASF-2016 / ADA | `HPR` | 6 (`3-6`) | 0 | 1 (`A`) | `buried` | `ZN` | `held_out` | -8.152 | -5.935 |
| `2p16` | `2P16` | 2.30 | CASF-2016 / Factor Xa | `GG2` | 5 (`3-6`) | 0 | 1 (`A`) | `buried` | — | `dev` | -10.054 | -7.880 |
| `3ptb` *(anchor)* | `3PTB` | 1.70 | anchor | `BEN` | 1 (`0-2`) | 0 | 1 (`A`) | `buried` | `CA` | `dev` | -5.806 | -5.508 |
| `4er1` | `4ER1` | 2.00 | CASF-2016 / endothiapepsin | `0ZP` | 22 (`13+`) | +1 | 1 (`E`) | `open` | — | `dev` | -9.214 | -6.951 |

## 3. Blind selection and exclusion summary

### Written structural and chemical gates

Each of the 270 pre-registered RCSB entries is filtered sequentially by [`prepare_panel.py`](prepare_panel.py) without running docking:

1. **Structure filter:** `resolution <= 2.50 A` (except the 4 explicit anchors; `1stp` is `2.60 A`), zero `MODEL` records, and zero `altloc` records across kept receptor chains, the selected ligand, and pocket HETATMs within `8.0 A`.
2. **Ligand selection:** Exactly one distinct non-cofactor organic HETATM residue with `>= 6` heavy atoms (and no second ligand copy within `10.0 A`), excluding crystal additives and modified polymer residues.
3. **Covalent / clash gate:** No `LINK` record from the ligand to a non-metal partner, and minimum ligand–protein heavy-atom distance `>= 2.0 A`.
4. **Pocket completeness and additives:** No `REMARK 465`/`470` missing residues within `+/- 2` sequence positions of any `8.0 A` contact residue, no missing heavy atoms in pocket residues, and no crystallization additives within `4.0 A` of ligand heavy atoms.
5. **Preparation and chemistry verification:** Receptor preparation via Meeko `Polymer.from_pdb_string` with heavy-atom conservation (no silent stripping of cofactors or supported metals `CA`/`ZN`/`MG`/`MN`/`FE`), ligand preparation from the RCSB CCD graph via RDKit + Meeko (rejecting auxiliary/pseudoatom indices, PDB/CCD heavy-atom mismatches, and CCD-vs-crystal CIP stereocenter mismatches), plus `ferrumdock inspect-prepared` and `ferrumdock score-complex` (`vina` and `vinardo`) checks.

### Seeded ranking and quota selection

Of the **270** candidates, **75** passed all structural, chemical, and CLI verification gates (`195` rejected). Within each torsion stratum (`0-2`, `3-6`, `7-12`, `13+`), anchors are kept first, and remaining admissible targets are ordered deterministically by:

```text
SHA-256("ferrumdock-panel-v1-2026-12-07:" + PDB_ID)
```

Selection enforces a per-stratum cap of **10** and a total cap of **36** (producing **35** targets because `0-2` had 5 admissible targets and the remaining three strata filled their 10-target caps). From the ordered non-anchor list in each stratum, `round(N / 3)` targets (`2`, `3`, `3`, `3` = **11**) are assigned to `held_out` and the remainder (plus all anchors) to `dev` (**24**).

### Exclusion breakdown (235 excluded candidates)

| Stage | Reason | Count |
| --- | --- | ---: |
| `structure_filter` | `altloc` records present in kept chains, ligand, or pocket HETATMs | 52 |
| `structure_filter` | Non-anchor resolution `> 2.50 A` (or missing) | 9 |
| `ligand_select` | Multiple distinct organic ligands | 23 |
| `ligand_select` | No non-cofactor organic ligand `>= 6` heavy atoms | 19 |
| `ligand_select` | Second ligand copy within `10.0 A` | 3 |
| `covalent_check` | Covalent `LINK` to non-metal partner or `< 2.0 A` protein contact | 1 |
| `pocket_check` | `REMARK 465` missing residue near pocket (`+/- 2` seq of `8.0 A` contact) | 34 |
| `pocket_check` | Missing heavy atoms in pocket residue | 4 |
| `pocket_check` | Crystallization additive within `4.0 A` of ligand | 14 |
| `prep_receptor` | Meeko `Polymer.from_pdb_string` data-structure failure | 19 |
| `prep_receptor` | Meeko `Polymer.from_pdb_string` interrupted residue (`A:432`) | 1 |
| `prep_ligand` | Meeko emitted auxiliary/pseudoatom indices (e.g. flexible ring closure) | 11 |
| `prep_ligand` | CIP stereocenter mismatch between CCD and crystal 3D | 3 |
| `prep_ligand` | PDB/CCD heavy-atom name mismatch | 2 |
| `selection_quota` | Admissible, excluded by `stratum_quota_full_after_seeded_rank` | 40 |
| **Total excluded** | (`195` rejected + `40` quota-excluded) | **235** |

## 4. Source, attribution, redistribution, and regeneration

### Source, attribution, and redistribution

- **Attribution:** All 270 pre-registered candidate structures and Chemical Component Dictionary (CCD) ligand definitions are downloaded directly from the [RCSB Protein Data Bank](https://www.rcsb.org) (`files.rcsb.org`). PDB archive data are available under the [CC0 1.0 Public Domain Dedication](https://www.rcsb.org/pages/usage-policy).
- **Redistribution decision:** Following [`fixtures/pdb_complexes/README.md`](../../fixtures/pdb_complexes/README.md), raw RCSB downloads (`data/local/panel_v1/raw/`) and locally prepared target inputs (`data/local/panel_v1/targets/`) stay untracked locally and are **not redistributed** in git (`data/local/` is gitignored). Only [`manifest.json`](manifest.json), [`prepare_panel.py`](prepare_panel.py), [`run_matrix.py`](run_matrix.py), and this [`README.md`](README.md) are committed. This attribution does not select a distribution license for the FerrumDock repository (`D-015`/`Q-019` remain open).
- **Pre-registered source-set versions:** `anchor` (the 4 check-in [`fixtures/pdb_complexes`](../../fixtures/pdb_complexes/README.md) entries `10GS`, `3PTB`, `1STP`, `1HSG`), `Astex Diverse` (Hartshorn et al., *J. Med. Chem.* 2007, 50, 726–741, 85-complex public PDB list), `CASF-2016` (Su et al., *J. Chem. Inf. Model.* 2019, 59, 895–913, PDBbind v2016 core 285-complex public PDB list), and named public wwPDB entries from the matching target series; coordinates are fetched directly from `files.rcsb.org` without redistributing third-party prepared packages.

Generated prepared targets in `data/local/panel_v1/targets/` occupy `13.30 MiB` (`13,950,924` bytes) across 35 targets (`box.json`, `crystal_ligand_heavy.json`, `ligand.fdmol`, `ligand.pdbqt`, `receptor.fdmol`, `receptor.pdbqt`), and cached RCSB downloads in `data/local/panel_v1/raw/` occupy `99.90 MiB` (`104,754,949` bytes). Because these bulk raw and generated inputs remain untracked locally in `data/local/panel_v1/`, they are regenerated and verified against the committed hashes below rather than checked into git.

### Regenerating or dry-checking in an isolated Python 3.12 environment

`manifest.json` records `python 3.12.16` and pinned package versions (`rdkit==2026.9.3`, `meeko==0.8.0`, `scipy==1.18.1`, `gemmi==0.7.5`, `vina==1.2.7`, `numpy==2.5.5`):

```sh
uv venv --python 3.12 /tmp/fd-panel-v1-venv
uv pip install --python /tmp/fd-panel-v1-venv/bin/python \
  rdkit==2026.9.3 meeko==0.8.0 scipy==1.18.1 gemmi==0.7.5 vina==1.2.7

cargo build --release --locked --offline -p fd-cli
# Non-destructive check against committed manifest (refuses to overwrite existing manifest.json):
/tmp/fd-panel-v1-venv/bin/python -I benchmarks/panel_v1/prepare_panel.py \
  --data-dir data/local/panel_v1 \
  --manifest benchmarks/panel_v1/manifest.json \
  --expected-manifest benchmarks/panel_v1/manifest.json \
  --dry-run \
  --ferrumdock target/release/ferrumdock
```

`prepare_panel.py` verifies downloaded and cached PDB/CCD files against expected `raw_pdb_sha256` / `ccd_sha256` digests, refuses to overwrite an existing frozen manifest without an explicit new `--manifest` path (using exclusive creation), leaves existing `targets/` directories untouched on re-run unless `--prune` is explicitly passed, and records per-target `dropped_hetatms` (`water_atoms`, non-water `by_resname_chain`, and `dropped_protein_chains`).

### Verifying checksums and manifest integrity

```sh
(cd data/local/panel_v1 && sha256sum -c SHA256SUMS)
python3 benchmarks/panel_v1/prepare_panel.py --verify-only \
  --data-dir data/local/panel_v1 \
  --manifest benchmarks/panel_v1/manifest.json
```

### Generating a deterministic execution matrix

```sh
python3 benchmarks/panel_v1/run_matrix.py \
  --manifest benchmarks/panel_v1/manifest.json \
  --data-dir data/local/panel_v1 \
  --split dev \
  --arms mc,lga,csa \
  --seeds 42,43,44,45,46 \
  --cpu-threads 8 \
  --out /tmp/panel_v1_dev_matrix.json
```

`run_matrix.py` defaults to the three implemented search arms (`mc`, `lga`, `csa`; proposed/unimplemented `rebh_swap` and `rebh_noswap` slots are rejected unless `--allow-custom-arms` is passed explicitly), enforces `>= 5` distinct seeds, requires `--cpu-threads` in `1..12` (whereas strict pilot timing equivalence pins single-CPU affinity `--cpu-threads 1` and `grid_threads=1`, recorded in `pilot_frozen_settings`), default budgets (`eval_caps = 8192,32768`; `time_caps_ms = 500,2000`), requires `--confirm-held-out` when `--split` is `held_out` or `all` (emitting `includes_held_out` and `held_out_confirmation`), arm-order rotation across units, and exclusive output creation.

## 5. Known limits

- **Holo self-redocking with native-pocket box only:** Every Panel v1 target is a self-redocking crystal complex evaluated inside its native crystal-ligand bounding box (`box.json`); no apo/holo cross-docking or blind multi-pocket search is included in Panel v1.
- **Rigid receptors only:** Receptors are prepared as rigid `fdmol-v1`/`pdbqt` structures without sidechain or backbone flexibility.
- **Anchor gate bypass:** The four check-in anchors (`10gs`, `3ptb`, `1stp`, `1hsg`) reuse fixed `ANCHOR_SPECS` matching [`fixtures/pdb_complexes/prepare.py`](../../fixtures/pdb_complexes/prepare.py) and bypass non-anchor resolution (`1stp` `2.60 A`, truncated to residues 13–133), auto-ligand-selection, altloc, `< 2.0 A` contact, and `REMARK 465`/`470` completeness gates (`10gs` lacks residue 1); `1stp` includes `REMARK 350` BIOMT 3 mate chain `B` (`receptor.symmetry_mates`).
- **Weak/out-of-range crystal scores (`1elc`, `1elb`):** The two `+1` 14-torsion elastase complexes yield weak crystal `reported_score` values (`1elc` `-2.589` Vina / `-0.451` Vinardo; `1elb` `-4.406` Vina / `-2.649` Vinardo) under unweighted `TORSDOF` / CCD state assignment.
- **Excluded structural classes:** Covalent ligands (`LINK` to non-metal partners or `< 2.0 A` protein contact), multi-model ensembles, structures with `altloc` records in kept chains/ligand/pocket HETATMs, and non-anchor structures with missing pocket residues or heavy atoms are excluded.
- **`fdmol-v1` retained-graph symmetry limits:** As documented in [benchmarks/search_policy_protocol.md](../search_policy_protocol.md), `fdmol-v1` does not encode full stereochemical metadata; symmetry-aware RMSD uses retained-graph automorphisms rather than proving full stereochemical equivalence, and geometry checks (`bond-length drift <= 1e-4 A`, `nonbonded separation >= 0.5 A`, `box tolerance 1e-3 A`) are limited sanity checks rather than PoseBusters validation.
- **Cofactor-adjacent structures:** Cofactor-adjacent targets are excluded unless Meeko polymer templates handle the cofactor cleanly without silent stripping (`1t40` with `NAP` passed all structural/chemical preparation gates and was admissible, then excluded by the seeded `7-12` torsion-stratum cap).
