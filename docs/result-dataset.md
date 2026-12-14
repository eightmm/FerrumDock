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

Single-seed dock includes no-valid-pose runs. Multi-task CPU screen has its own
preview described below. At the Wave 1 snapshot, canonical cutover, multi-seed dock, ensemble, score
and minimize adapters, normalized topology identity, cross-chunk recovery and
large-run memory and throughput qualification remained open. Wave 2 added
CPU independent MC multi-seed dock (#221) and unsharded CPU Vina or Vinardo
screen (#240), and left the other items open. CUDA
numerical and hardware qualification remains a separate workstream.

## Canonical `fd-result-v1` for dock (`--result-schema v1`)

`dock --parquet-dir NEW_DIR --result-schema v1` publishes canonical
`fd-result-v1` instead of the preview. It supports the Vina/Vinardo profile with
`--refine-direct none` or `rescore`; minimize and Ferrum refinement are
rejected before work. `validate-results` and `inspect-results` read it.
Canonical `dock` request digests for single-seed and multi-seed runs (#240) now
bind the actual starting receptor and ligand conformer identities and the
verified prepared-file digests (`fdmol` and `pdbqt`) under the unchanged
`fd-result-v1` version, so existing older `v1` requests may hash differently.

**Multi-seed (CPU, independent MC only).** Strict scope: `--backend cpu`,
`--search-strategy mc` with the Vina/Vinardo profile, `--refine-direct none` or
`rescore`, and none of `--refine-top-k`, `--restraints-json` or
`--precondition` (the shared request digest does not carry a refinement
selection). LGA/CSA, CUDA, minimize and Ferrum refinement are rejected before
work. With `--seeds` or `--num-seeds` (two or more seeds)
the same flags publish one dataset with exactly one terminal task per requested
seed, in the original seed order. The rows come from the in-memory finalized
run records; no legacy file is parsed and nothing is rescored. The legacy
per-seed directories, `multi_seed_summary.tsv`, `multi_seed_manifest.json` and
the pooled ensemble are written as before and are not part of the dataset.

- Task ids are `task-<ordinal>-seed-<seed>`; attempts are `<task>#attempt-0`;
  pose ids derive from run, task, attempt, candidate and stage, so they are
  unique across seeds. The resolved request digest binds the seed, actual
  starting receptor and ligand conformer identities, verified prepared input
  digests (`fdmol` + `pdbqt`) and resolved policy; the execution identity
  records the observed CPU execution.
- Ranks are per task (`<task>/final`, primary scope). Poses of different seeds
  are never ranked against each other; pooled ranks stay in the legacy
  ensemble output.
- Terminal statuses: `completed`, `no_valid_pose` (no pose rows, effort from
  the run record) and `execution_failed` (`error_code = seed_execution_failed`,
  a bounded `error_message`, one failed attempt, no poses). Failed-seed effort
  is the evaluations spent when the run reports it complete, otherwise unknown
  (null), never inferred as zero. A failed seed has no observed execution, so
  its task and attempt carry no execution identity. Its request digest is built
  from the common resolved request inputs plus its seed. Finalized seeds use
  that same path, so the digest of a seed does not depend on its scientific
  outcome and equals that of a single-seed run with the same seed and
  configuration; a finalized run record that disagrees with the resolved
  request is a publication invariant error. A shared failure that leaves no
  finalized record still publishes one `execution_failed` task per seed.
  A completed seed without a captured run record is a publication invariant
  error, not a scientific failure.
- The receptor and ligand molecule/conformer rows are shared by all tasks.
- The dataset manifest status `completed` means the dataset publication
  finished. Scientific outcomes live in the task rows, so a run with failed or
  empty seeds still publishes once (the command exits non-zero as before).
- A shared CPU grid-build failure after request and chemistry admission
  publishes one zero-work `execution_failed` task per seed in seed order.
  Other setup failures (input parsing, chemistry preparation, output-directory
  checks) happen before any task exists and publish no dataset.
- Admission uses checked arithmetic and finishes before search. The 4096-seed
  cap is checked during argument parsing, before `--num-seeds` or `--seeds`
  expands into a list. The 32768-pose cap (`seeds x --num-modes`) is checked
  after expansion and before the molecules are loaded. The 262144 retained pose
  atom bound needs the ligand atom count, so it is checked after chemistry
  preparation and before grid construction.
- With `--overwrite`, a canonical multi-seed request rejected by setup,
  chemistry preparation or these caps leaves previous outputs in place and
  creates no dataset. Previous outputs are removed after the atom bound passes,
  so a later grid-build or search failure does not restore them.
- Pose eligibility depends on `--refine-direct`. The writer treats a pose not
  marked feasible as a publication error. With `none`, rows come from grid
  search candidates and no final geometry check runs. With `rescore`, a pose
  must also pass box feasibility and `validate_geometry` on its final
  coordinates. Neither mode qualifies bond lengths, valence or protein-ligand
  contacts, so publication does not establish physical validity.
- CUDA multi-seed with `--result-schema v1`, and preview multi-seed, are
  rejected.

## Canonical `fd-result-v1` for fresh CPU screens (`screen --result-schema v1`)

`screen --parquet-dir NEW_DIR --result-schema v1` publishes one canonical
chunk for a fresh CPU independent-MC screen (Vina or Vinardo) with
`--refine-direct rescore` only: final coordinates come from the strict
hard-reference finalizer shared with `dock` (finite, clash-checked). Grid-only
`none` and `minimize` are not qualified for screen yet. It reuses the screen's output capture and the
shared canonical dock row builder; no legacy pose or JSON file is read back.
Without the option, or with `--result-schema preview`, the preview dataset is
unchanged.

- Rows leave in manifest order whatever order tasks finish. Each task's
  `task_id` is the manifest label and `operation` is `screen`. Ranks are per
  task (`<task>/final`); exact post-finalization coordinates and attempts come
  from the finalized run record.
- Every parsed task gets one terminal row: `completed`, `no_valid_pose` (no
  poses), `rejected` (preparation or admission failure with no execution
  identity, zero attempt rows on an initial rejection, and a final `failed`
  attempt row after interrupted attempts only when final spent effort is unknown
  or positive), `execution_failed` (grid/search/write failure, one
  failed attempt) or `cancelled`. Effort is known only when the run reported it
  complete, otherwise unknown. Observed execution is recorded only for tasks
  that ran. `error_message` is a fixed category per failure kind ("an input
  could not be prepared", ...); legacy batch diagnostics, which may quote local
  paths, stay only in the legacy outputs. A shared receptor-grid failure
  settles before any search, so its single failed attempt has known zero effort
  and no execution identity.
- Molecule and conformer rows are deduplicated by content identity across tasks
  and come only from tasks that produced a run record; duplicate inputs publish
  one pair, while distinct starting geometries or PDBQT snapshots sharing a
  checksum-free `fdmol` manifest keep distinct conformers and distinct resolved
  `request_digest` values. A failed input never receives a molecule identity.
- A task without a run record has no molecule identity, so its `request_digest`
  uses the separate domain `fd-screen/unresolved-request-v3`. It binds the task
  label, the seed, the digest of each input's prepared files verified at
  preflight, the requested box (explicit values, or the values of a bounded
  <=64 KiB box file verified at preflight) and the effective requested policy
  (scoring, optimizer, search strategy, budgets, spacing, modes). Evidence that
  preflight could not load is `unavailable`. These are requested/preflight
  fingerprints, not observed execution: a later failure never replaces them
  or implies an input changed, so one failed request ID with distinct verified
  boxes keeps distinct digests. It never hashes a path and never equals a
  resolved request digest.
- The existing preview preflight admits the batch (at most 1024 tasks, 16384
  requested poses, 262144 retained pose atoms, 16 MiB inputs) before any work;
  each finalized task is then rechecked all-or-nothing against the same
  capacity using the sources and poses that actually finished (a changed
  snapshot becomes that task's write failure), and the canonical writer checks
  the single chunk's row caps.
- Rejected at argument parsing: `--result-schema` without `--parquet-dir`,
  CUDA, shards, a preview `--resume`, `--refine-direct none|minimize`
  (including the default), `--refine-top-k`, `--refine-scoring` (mixed profile)
  and non-MC search strategies.

### Canonical screen with `--resume`

`screen --resume --result-schema v1 --parquet-dir NEW_DIR` routes the same CPU
Vina/Vinardo Independent MC direct-rescore results through the existing screen
journal (no second runtime or database):

- The journal header gains `"result_schema":"fd-result-v1"` and the journal
  header `request_sha256` binds that schema together with the build digest,
  execution options, task policies and verified input digests. Legacy flat
  journals and canonical journals stay mutually incompatible, and any changed
  policy, input or build is rejected on resume. Legacy headers and batches stay
  unchanged byte for byte. Each task row keeps its own scientific
  `request_digest`, and both digests omit `--out-dir` and `--parquet-dir`.
- The dataset `run_id` is the journal's `run_id`, so it survives the process.
- Each terminal task first writes one single-task `fd-result-v1` dataset
  (`tasks/<id>/canonical/manifest.json` and
  `canonical/chunks/000000/{molecules,conformers,tasks,poses}.parquet`) into its
  private attempt stage through the existing canonical writer. Completed and
  `no_valid_pose` tasks carry their final typed coordinates and pose/work
  identities, and every other terminal (rejected, failed, cancelled) carries its
  unresolved-request row with unknown work unless the run reported counters
  complete. Before the journal writes a task seal or commit event, `read_task`
  strictly reads back the staged single-task dataset and checks its task
  identity, ordinal, status, error code, pose count, attempt rows, spent effort,
  execution identity, pose ownership and measured input sizes against the
  pending journal terminal. The journal then seals those five fixed names by
  SHA-256 together with the legacy files, renames the stage into `tasks/<id>`,
  and commits the terminal together with the sealed input sizes. Any partial
  legacy files from a failed attempt stay excluded and are removed from the
  stage before sealing.
- Resume skips committed terminals and avoids reparsing loose PDBQT, SDF, TSV
  or JSON files. It re-verifies each sealed digest, rejects any linked
  directory, runs the same strict `read_task` check against the committed
  terminal and preflight input measurements, and composes the final chunk in
  manifest order within the shared byte and row caps. Memory holds one task
  chunk at a time plus the final chunk, which the screen preflight caps at 1024
  tasks and 16384 poses.
- Finalization stages the final dataset in a private sibling of `NEW_DIR`,
  writes its `manifest.json` SHA-256 into the `finalized` journal event, renames
  it without replacement, and only then publishes the batch files. An existing
  destination is adopted only when its manifest digest equals that durable
  commitment and it validates. Any uncommitted or mismatched destination is
  refused and left untouched. If the destination is gone but the stage is
  proven to be this run's complete stage with a manifest digest different from
  the commitment, recovery fails with a commitment mismatch error, leaves the
  stage byte-identical, publishes nothing and does not rebuild. A stage that
  fails the proof is refused untouched with its cause, and an I/O error while
  reading a proven stage's manifest is returned unchanged; neither rebuilds.
  Only when both the destination
  and the staged copy are gone is the dataset rebuilt from the sealed tasks and
  accepted only if its digest equals the commitment.
- The private stage is `.fd-stage-<run_id>` in the parent of `NEW_DIR`. Its
  name proves nothing: the run id is validated before any filesystem
  operation, and an existing stage is replaced, adopted or removed only after
  it is proven to be this run's complete stage (a real directory holding
  exactly `manifest.json` and the four `chunks/000000` tables, each of the five
  a regular file with a single hard link and not a symbolic link, whose strict
  read names this run and whose rows pass canonical validation). Replacing such
  an abandoned stage removes only
  those proven names, without recursion. A stage that this process just created
  or proved is removed recursively if its publication fails or a rebuilt
  digest mismatches. An unrelated, linked, partial, invalid or otherwise unexpected
  entry under that name is refused and left untouched. A stage interrupted before its
  `manifest.json` was written cannot be attributed to any run, so resume stops
  until it is inspected and removed manually. Partial stages are left for that
  inspection. A read error after a stage persists can leave a valid stage for
  recovery on resume, which adopts it only when its manifest matches the
  commitment and the ownership proof passes. Deliberate concurrent replacement of
  a stage is not supported.
- In canonical mode, an output root that has only `.screen-journal` and no
  `journal.jsonl` (an interrupted header publication) starts a new journal, so
  an existing `NEW_DIR` is refused before any header, task directory or other
  file is created.
- Attempt history retains every prior interrupted attempt in order as a
  `failed` row (`<task>#attempt-<n>` starting from `0`). Each prior attempt
  records known spent effort when the journal observed both search and
  refinement counters complete, and unknown effort otherwise. Task
  `work_evaluations` is the checked sum when every recorded attempt has known
  effort, and stays unknown when any attempt is unknown. Retained poses belong
  to the final attempt. Completed and `no_valid_pose` tasks end with a
  `succeeded` attempt, grid or search or write failures end with `failed`, and
  cancellations end with `cancelled`. Preparation and admission rejections
  follow `rejection_attempt` in both writer and reader. An initial rejection
  with zero prior interrupted attempts writes zero attempt rows and keeps spent
  effort on the task row. After prior interrupted attempts, a rejection appends
  a final `failed` attempt row without an execution identity only if its spent
  effort is unknown or positive, and omits that final row if its spent effort
  is proven zero.
- Recovery and destination checks have explicit boundaries. Crash recovery
  tests inject process exits only at named `FD_TEST_SCREEN_JOURNAL_CRASH`
  journal checkpoints (`after_observed`, `before_seal`, `after_seal`,
  `after_task_publication`, `before_finalized`, `after_finalized`,
  `after_dataset`, `after_manifest` and journal header or intent checkpoints),
  leaving arbitrary-instruction kills, mid-syscall termination and storage
  faults untested. Because `--parquet-dir` lies outside both the scientific
  task `request_digest` and the journal header `request_sha256`, destination
  safety relies on `check_destination` before finalization and on the committed
  `manifest.json` SHA-256 during recovery. Resuming an unfinalized journal with
  a different unused `--parquet-dir` publishes to the newly supplied path, and
  resuming a finalized journal when `--parquet-dir` is absent rebuilds the
  committed dataset at that path once its manifest digest matches the journal
  commitment. When the new `--parquet-dir` has a different parent, staging and
  any rebuild happen beside the new path. A stage left in the previous parent
  is never inspected, reused or removed and remains there until removed
  manually. The destination parent is not locked, so a concurrent process that
  replaces a stage between its ownership check and removal is not excluded.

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

## Multi-task CPU screen preview

On Linux, use `screen --parquet-dir NEW_DIR` with a manifest of prepared
Vina or Vinardo tasks. The dataset destination must be new and separate
from `--out-dir`. The normal per-task and batch artifacts are written first.
After the batch ledger is complete, the validated dataset is published atomically
with Linux no-replace semantics, including when individual tasks fail.

```sh
"$fd" screen --manifest tasks.json --out-dir screen-run --parquet-dir screen-results
"$fd" inspect-results screen-results
"$fd" validate-results screen-results
"$fd" export screen-results --out best-per-task.sdf --top-k 1
"$fd" export screen-results --out screen-poses.pdbqt
"$fd" export screen-results --out screen-scores.tsv
```

Single-profile screen writes `fd-screen-parquet-preview-1`. For
`fd-screen-parquet-preview-2`, add
`--refine-direct rescore --refine-scoring ferrum-s0` and retain the full
archive. The mixed preview joins scientific rows by `task_id` and
`candidate_id` and uses the same independent S0 replay as single-seed dock.
The preview rejects CUDA, resume, shards and shard merging. Mixed-preview
refinement accepts S0 rescoring and the full archive.

The `tasks` table has one row per manifest entry with its original
`task_id` and zero-based `logical_ordinal`. Each task has its own final
ranking scope. A no-valid-pose row keeps its input catalog and docking
receipt. Failed and cancelled rows store the failure kind, message and known
effort, with a flag for incomplete evaluation accounting. They omit conformer
references and docking receipts. Each of these terminal outcomes has zero
pose rows. The screen command returns its usual exit code 1 when any
task fails or has no valid pose. The dataset can still be inspected and
validated after that exit. An all-failed batch can have empty catalog and
pose tables.

The catalog deduplicates exact prepared artifacts and frame-qualified
conformers. Exports iterate in manifest order with `--top-k` applied to
each task's original final ranks. A task with zero retained poses contributes
no structures or score rows to pose exports. TSV is header-only if the
entire dataset has no poses.

Before any grid or search, the writer checks the aggregate requested capacity
for usable input pairs. A single chunk supports up to 1,024 tasks, 16,384
requested poses, 16 MiB of embedded sources and 100,000 catalog conformer
atoms. The 262,144 pose-atom bound includes both search and final coordinates
in mixed preview-2. The 32-million FP64 replay pair-visit bound also applies
across the batch. Catalog bond and derived graph budgets, a 32 MiB task receipt
budget and the common file and page limits bound the collected output.
Screen preparation failures remain terminal task records. Dataset restart,
merging, multi-chunk streaming, large-run qualification and PyArrow
interoperability for screen preview remain open.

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
cargo test --locked --offline -p fd-cli --test result_dataset --test screen_parquet
python3 -m venv /tmp/fd-parquet-test
/tmp/fd-parquet-test/bin/pip install pyarrow==19.0.1
/tmp/fd-parquet-test/bin/python tools/check_result_dataset.py ./target/debug/ferrumdock
```

For disconnected builds provision the same locked Cargo cache first, or use
`cargo vendor --locked` with its generated source-replacement configuration.
Project release licensing and dependency notice review remain separate gates.

## Search evaluation budget

`--search-evaluation-budget` (CPU Independent MC counted search cap, see
[WS04](workstreams/04-search-effort-accounting.md)) is rejected together with
`--parquet-dir`: neither the preview nor the `fd-result-v1` writer yet records
or identifies the requested budget. Do not combine them until the schema
carries it.
