# Single-seed Parquet result preview

The optional `dock --parquet-dir NEW_DIR` writer takes the finalized poses
from a single-seed docking run. It stores a completed or no-valid-pose task
alongside the ordinary docking outputs. Use two separate output directories.
Single-profile runs, including classical direct refinement, write the four
Parquet files of `fd-single-dock-parquet-preview-1`. Both native and PyArrow
readers can read these files.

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
decodes the tables, reconstructs the prepared molecules from the embedded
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

## Mixed-profile CPU rescore preview

Single-seed CPU Vina or Vinardo grid search followed by
`--refine-direct rescore --refine-scoring ferrum-s0` writes
`fd-single-dock-parquet-preview-2`. This mode requires the full retained
search archive and accepts neither `--refine-top-k` nor `--restraints-json`.
Ferrum minimization, S1/S2, and CUDA search with Ferrum refinement are outside
this preview. Existing single-profile runs continue to write preview-1.

Preview-2 retains the four preview-1 table layouts and adds
`scientific.parquet` under the same chunk. All five files declare preview-2
and carry logical schema fingerprints bound to that version. The task profile
identifies the grid search, and the retained pose profile identifies Ferrum S0.
Each scientific row joins the final pose by candidate ID and records the source
search pose ID, search rank, prepared-atom-order Float64 Cartesian search
coordinates, separate search and final geometry IDs, and their comparison
groups. The preview verifies that rescoring preserved geometry within
`1e-10` Å per atom. Profile IDs identify frozen scorer implementations.
Parameter IDs hash the classical weights, shapes, cutoff, radii and rotor
weight or the S0 element table. S0's fixed mixing and scaling conventions
follow its versioned implementation. Both CPU stages declare FP64. The
S0 feature hash is null because it has no declared features.

Search ranks use the grid objective. Final ranks use feasibility followed by
the S0 reported score, which excludes the box penalty. The task accounts for
search and rescore evaluations separately. Storage-side replay is additional
validation work. Native validation rebuilds the S0 evaluator from the embedded
prepared pair and evaluates the persisted Cartesian coordinates independently.
It checks the five physical terms at exact Float64 bits, aggregate scores at
`1e-12 × max(1, |expected|)`, and the box penalty, feasibility, rank and
torsion accounting. The historical grid values are producer receipts.
Validation checks their objective decomposition, Cartesian box penalty and
reported-score projection using the rank-1 grid intramolecular reference.
It does not rebuild the classical receptor grid or rerun the search. Exact
term replay was exercised across debug and release builds of the pinned
Linux Rust toolchain. Other platforms and compiler versions remain unqualified.

The combined limit on search and final geometry is 262,144 pose atoms. The
preview also bounds the conservative ligand pair upper bound to one million
and total replay pair visits to 32 million using full prepared atom counts.
The task is checked before dispatch, and native validation repeats the bounds
before constructing the S0 evaluator. Publication validates staged data before
no-replace rename. Inspect, validate and export also accept preview-1. Those
legacy datasets lack complete search geometry and per-evaluation precision
and cannot be upgraded to mixed-profile replay by assigning inferred values.

## Build and interoperability checks

The native codec uses Apache Arrow/Parquet 59.3.3 (Apache-2.0), selected from
the Rust 1.85-compatible line. The reader checks compact-Thrift page headers
through the bounded protocol in `parquet-format-safe` 0.2.4. Linux publication
uses `rustix` 1.1.6 for atomic no-replace rename. Only the Arrow bridge and Zstandard features
are enabled on the Parquet crate. The lockfile pins the transitive dependencies.
The Zstandard build uses a C compiler. The optional PyArrow check below
covers preview-1. PyArrow interoperability for preview-2, including
`scientific.parquet`, is unverified. On Linux x86_64 use the following
provisioning and verification steps.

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
