# Prepared-molecule golden fixtures

All files here are **synthetic, written by hand for FerrumDock's internal
tests**. No external structure, database record or upstream tool output was
copied, so they carry no third-party license or redistribution restriction.
This does not select a distribution license for the repository. They are **not
benchmarks**, not experimentally prepared molecules and not docking inputs.
Coordinates and charges are illustrative; geometry and charge sums are not
validated. `preparation_tool hand-authored-synthetic` is literal: neither Meeko
nor another preparation tool was run, and `REMARK SMILES` lines only exercise
verbatim retention (their index map is not parsed or verified).

| Pair (`.pdbqt` + `.fdmol`) | Content | XS types (by serial) | Torsions: active / TORSDOF / effective |
| --- | --- | --- | --- |
| `rigid_ligand` | Noncontiguous serials, explicit-all hydrogens, isotope 13 on 10, explicit formal charge 0 on 15 | 10 `C_H`; 12, 27 `C_P`; 15 `O_A`; 18 `N_DA`; 24 `S_P`; 29 `Cl_H`; `H`/`HD` none | 0 / 0 / 0.0 |
| `one_torsion_ligand` | United-atom propanol-like chain, one branch moving 8, 11, 12 | 2, 5 `C_H`; 8 `C_P`; 11 `O_DA` | 1 / 1 / 1.0 |
| `two_torsion_ligand` | Same chain with two nested branches and non-monotonic serials; TORSDOF deliberately differs | 40, 7 `C_H`; 19 `C_P`; 3 `O_DA` | 2 / 1 / 1.5 |
| `mini_receptor` | Serine-like fragment, a truncated aromatic piece (not a full histidine ring), unbonded Zn, `TER`; `" CA "` is carbon | 101 `N_D`; 103, 104, 106, 121 `C_P`; 105 `O_A`; 107 `O_DA`; 120 `C_H`; 122 `N_A`; 200 `Met_D` | 0 / not applicable / 0.0 |

The 1.5 value: for bond 7–19, both carbons have more than one heavy neighbor,
giving two halves. For bond 19–3, carbon 19 does not count the terminal oxygen,
while oxygen 3 counts carbon 19, giving one half.

## `fdmol-v1` manifest

A strict, ASCII, line-based format. The complete grammar is in the module
documentation of [`manifest.rs`](../crates/fd-chem/src/manifest.rs).

- The first significant line is `schema_version fdmol-v1`. Blank lines and lines
  beginning with `#` are ignored; trailing comments are not supported.
- Required keys: `molecule_id`, `role`, `coordinate_unit angstrom`,
  `charge_unit elementary_charge`, `preparation_tool`, `preparation_version`,
  `preparation_options` (value may be empty), `typing_policy
  vina-xs-bb64e5e-v1`, `hydrogen_policy`, `bond_source`.
- `pdbqt` is relative to the manifest directory; absolute paths and `..` are
  rejected (a lexical check; symbolic links are followed). It is required when
  loading from a file and ignored by in-memory preparation.
- `input_sha256` is optional. The SHA-256 of the raw PDBQT bytes is always
  computed and stored, and a declared value must match. `.gitattributes` keeps
  fixture bytes free of line-ending conversion.
- `atom SERIAL [formal_charge=N] [isotope=N] [retained_parent=SERIAL]`: omitted
  values stay unknown.
- `bond A B single|double|triple|aromatic aromatic=BOOL rotatable=BOOL`: all
  fields are explicit, and both atoms are PDBQT serials.

Inspect a fixture:

```bash
cargo run -p fd-cli -- inspect-prepared fixtures/two_torsion_ligand.fdmol
```

After editing a `.pdbqt`, update its manifest's `input_sha256` with `sha256sum`.
