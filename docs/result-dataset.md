# Single-seed Parquet result preview

The optional `dock --parquet-dir NEW_DIR` writer takes the finalized poses
from a single-seed docking run, including CPU direct refinement when requested.
It stores a completed or no-valid-pose task alongside the ordinary docking
outputs. Use two separate output directories. Both native and PyArrow readers
can read the four Parquet files. The published schema identifier is
`fd-single-dock-parquet-preview-1`.

```sh
fd=./target/release/ferrumdock
fixture=fixtures/pdb_complexes/3ptb
"$fd" dock --receptor "$fixture/receptor.fdmol" --ligand "$fixture/ligand.fdmol" \
    --box-json "$fixture/box.json" --out-dir dock-run --parquet-dir dataset \
    --seed 42 --exhaustiveness 2 --mc-steps 2 --local-evals 48 --spacing 1
"$fd" inspect-results dataset
"$fd" validate-results dataset
"$fd" export dataset --out first.sdf --top-k 1
"$fd" export dataset --out poses.pdbqt
"$fd" export dataset --out scores.tsv
```

`inspect-results` checks file lengths, SHA-256 digests, footer row counts,
schema fingerprint, units and run/chunk metadata. `validate-results` additionally
decodes the four tables, reconstructs the prepared molecules from the embedded
bytes, checks their typed catalogs and paired conformers, and checks pose
identity, ranks, coordinate counts and finite score fields. Treat input
directories as immutable during reads. The manifest checksums detect file
corruption. Authenticating the origin of a dataset requires a trusted manifest.

| Table | Contents |
| --- | --- |
| `molecules` | Receptor and ligand, source-atom order and serial, typed atoms and bonds, hydrogen/graph authority, preparation and typing labels |
| `conformers` | Initial geometry, frame and prepared IDs, exact fdmol and PDBQT bytes plus hashes |
| `tasks` | One terminal task, seed, profile, search/refinement settings, realized effort and timing. The legacy run manifest is retained for migration comparisons. |
| `poses` | Retained rank, candidate/chain/proposal, paired inputs, full Cartesian coordinates, component and reported scores, evaluation mode and box feasibility |

Coordinates are interleaved xyz in angstroms and stored as native-result values
widened to Float64. Integer serials map rows to source atoms. Formal charge and
isotope can be null. Pose rank is one-based in the task's final ranking scope.
The run ID is random. A pose ID hashes the run, attempt, logical candidate and
refinement stage. Prepared artifact IDs hash the exact fdmol/PDBQT inputs.
Changing preparation file text can change this preview's IDs even when the
molecules are chemically equivalent.

Export uses suffix selection and create-new publication outside the dataset.
TSV retains source pose IDs and original ranks with round-trip precision for the
exported score fields. SDF uses the prepared graph within V2000 limits. PDBQT
preserves the prepared torsion tree and uses FerrumDock score and RMSD remarks.
Structure-coordinate precision is 0.0001 Å in SDF and 0.001 Å in PDBQT. PDBQT
and SDF preserve the pose ID and ranking scope. Missing retained structures
produce a header-only TSV and a diagnostic on molecular export.

Each dataset contains one chunk, `chunks/000000`. The writer reads back every
closed Parquet table before writing the final manifest. On Linux the writer
completes the primary docking manifest first. It then syncs a private Parquet staging
tree and atomically renames it into place with
no-replace semantics and syncs its parent. An ordinary write error cleans the
staging tree. A process kill can leave a hidden staging directory beside the
destination. Readers open the named dataset and ignore staging directories. Output capacity is
checked before the grid/search using 16 MiB combined source data, 100,000
catalog atoms and 262,144 requested pose atoms. Data pages use Zstandard
level 3. The implementation caps file length at 64 MiB and each individual
row group at 1,024 rows. Readers verify the compact-Thrift footer and each page
header before materializing Arrow arrays. Page and column byte ranges, counts,
codec, decompression size and a 128 MiB decoded-table cap are checked against
the verified immutable file bytes. Each input permits up to two million
derived bonded exclusions and torsion subtree memberships.

The preview currently covers single-seed dock, including no-valid-pose.
Canonical cutover, screen/multi-seed/ensemble/score/minimize/failed-preparation
adapters, a normalized topology identity, cross-chunk journal/recovery and
large-run memory and throughput qualification remain open. CPU reference tests
exercise this writer and reader. CUDA numerical/hardware qualification remains
a separate workstream.

## Build and interoperability checks

The native codec uses Apache Arrow/Parquet 59.3.3 (Apache-2.0), selected from
the Rust 1.85-compatible line. The reader checks compact-Thrift page headers
through the bounded protocol in `parquet-format-safe` 0.2.4. Linux publication
uses `rustix` 1.1.6 for atomic no-replace rename. Only the Arrow bridge and Zstandard features
are enabled on the Parquet crate. The lockfile pins the transitive dependencies.
The Zstandard build uses a C compiler. Python is optional for cross-reader
testing. On Linux x86_64 use the following provisioning and verification steps.

```sh
cargo fetch --locked --target x86_64-unknown-linux-gnu
cargo tree --locked --offline --target x86_64-unknown-linux-gnu -p fd-cli
cargo test --locked --offline -p fd-cli --test result_dataset
python3 -m venv /tmp/fd-parquet-test
/tmp/fd-parquet-test/bin/pip install pyarrow==19.0.1
/tmp/fd-parquet-test/bin/python tools/check_result_dataset.py ./target/debug/ferrumdock
```

For disconnected builds provision the same locked Cargo cache first, or use
`cargo vendor --locked` with its generated source-replacement configuration.
Project release licensing and dependency notice review remain separate gates.
