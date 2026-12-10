# FerrumDock Benchmark Panel v2 (`fd-benchmark-panel-v2`)

Expanded protein–ligand self-redocking panel (`121` total public RCSB/wwPDB complexes: `82 dev`, `39 held_out`), combining:
- `panel_v1` (`35` targets: `24 dev`, `11 held_out`)
- `panel_v1_quota` (`40` targets: `26 dev`, `14 held_out`, all remaining admissible candidates from `panel_v1`)
- `panel_v2_expansion` (`46` targets: `32 dev`, `14 held_out` public RCSB wwPDB structures)

## Rights and Storage Policy

- All raw PDB structures and Chemical Component Dictionary (CCD) definitions are downloaded from `files.rcsb.org` under the **RCSB PDB / wwPDB CC0 1.0 Public Domain Dedication** (<https://www.rcsb.org/pages/usage-policy>).
- Downloaded raw files (`data/local/panel_v2/raw/`) and prepared receptor/ligand inputs (`data/local/panel_v2/targets/`) live under gitignored `data/local/` and are never committed to the git repository.
- Only [manifest.json](manifest.json), [prepare_panel_v2.py](prepare_panel_v2.py), and this README are tracked in git.

## Materialize and Verify Locally

Requires the pinned chemistry environment (`rdkit==2026.9.3`, `meeko==0.8.0`, `scipy==1.18.1`, `gemmi==0.7.5`, `vina==1.2.7`, `numpy==2.5.5`) and a built `ferrumdock` binary:

```sh
/path/to/chem-venv/bin/python -I benchmarks/panel_v2/prepare_panel_v2.py \
  --data-dir data/local/panel_v2 \
  --manifest benchmarks/panel_v2/manifest.json \
  --ferrumdock target/release/ferrumdock \
  --seed-raw-dir data/local/panel_v1/raw
```

Verify prepared files and raw structure SHA-256 digests against the manifest and `SHA256SUMS`:

```sh
python3 benchmarks/panel_v2/prepare_panel_v2.py \
  --data-dir data/local/panel_v2 \
  --manifest benchmarks/panel_v2/manifest.json \
  --verify-only
```
