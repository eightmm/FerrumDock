# Optional raw-input preparation bridge

> Historical only (2026-12-18): raw preparation has moved outside FerrumDock. The current CLI consumes `fdmol-v1` and PDBQT pairs.

The standalone prototype supports the FD-001 prepared-input work on atom
mapping (FD-001.01), charge and hydrogen state (FD-001.03), and fixture
provenance (FD-001.06). It reuses the real-PDB fixture preparation logic and
the strict Rust `fdmol-v1` importer.
[Implementation backlog](implementation-backlog.md#fd-001--prepared-molecular-input)

Install the exact fixture-tested RDKit/Meeko versions and their
dependencies yourself in an isolated environment (see fixtures/pdb_complexes/prepare.py);
the bridge checks RDKit 2026.9.3 and Meeko 0.8.0. No package installation or
network access by the adapter. Its full dependency lock and live adapter test
remain open. The core binary still has no Python dependency.

```bash
cargo build --release -p fd-cli
python tools/prepare_input.py ligand --input ligand.sdf --format sdf \
    --out prepared-ligand --ferrumdock target/release/ferrumdock
python tools/prepare_input.py receptor --input selected-protein.pdb --format pdb \
    --chains A --out prepared-receptor --ferrumdock target/release/ferrumdock
ferrumdock dock --receptor prepared-receptor/receptor.fdmol \
    --ligand prepared-ligand/ligand.fdmol --box-json box.json \
    --backend cuda --out-dir docked
```

Single selected SDF record or one SMILES; SMILES needs explicit --embed for
ETKDGv3. Preserve supplied chemical state, refuse unspecified stereo or
disconnected molecules. No default pH, tautomer enumeration or heavy-coordinate
relaxation. Receptor: selected standard residue ATOM records, no ambiguous
alternate locations or multiple models. HETATM requires explicit --drop-hetero;
this is destructive and may invalidate a binding site, so no default. Reject
unsupported graph/types or template failures. This narrow bridge is not a
solution for cofactors/metals/waters, missing atoms, macrocycles, nucleic acids,
mmCIF or flexible/covalent docking. PDB handling is intentionally conservative.

Store PDBQT, fdmol-v1 and preparation.json with source digest, exact versions,
chemical state and atom mapping. Publish a new directory only after the actual
Rust inspect-prepared command succeeds. Mapping follows the fixture code's
strict coordinate uniqueness checks; it rejects ambiguous matches. Receptor
source mapping covers retained heavy atoms, not complete H/charge
transformations. Formal charge metadata is separate from PDBQT partial charge;
the adapter records merge policy but does not provide a full charge-transfer
audit or original-SDF output round trip. Reuse shared helper functions with
fixture regeneration after parity testing instead of growing two variants.

Run dependency-free policy tests with
`python3 -m unittest discover -s tools/tests`.
Before promoting, run pinned-backend tests on actual SDF/SMILES/PDB fixtures,
validate source atom IDs, charge/stereo, H merges, XS and energy against
reference, and add a long-lived bounded worker protocol and cache. No
throughput, scientific parity or runtime support claims from this prototype.
`tools/prepare_input.py` directory publication requires Linux `libc.renameat2`
(`RENAME_NOREPLACE`) and rejects unsupported non-Linux hosts cleanly.
