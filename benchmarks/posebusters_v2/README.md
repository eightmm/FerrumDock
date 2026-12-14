# PoseBusters v2 — canonical FerrumDock pose-recovery benchmark

**Decision:** use only the final published 308-complex PoseBusters v2 cohort for
the next representative search evaluation. Keep existing panel_v1/v2 for
development/regression; do not add another new dataset now. The Python tooling
imports frozen sources, prepares inputs and records docking/evaluation attempts.
Its implementation is not evidence of benchmark results or scientific qualification.

## Source and freeze

Buttenschoen, Morris & Deane, Chemical Science 15, 3130–3139 (2024),
[doi:10.1039/D3SC04185A](https://doi.org/10.1039/D3SC04185A).
[Zenodo record 8278563](https://zenodo.org/records/8278563), data CC BY 4.0.
Archive contains the 428 preprint structures and Astex data. Only the
[authors' final 308 PDB_CCD identifiers](https://github.com/maabuu/posebusters/files/14516485/posebusters_pdb_ccd_ids.txt)
are eligible; the authors removed crystal-contact cases during peer review
([clarification](https://github.com/maabuu/posebusters/issues/26)).
Do not rebuild or silently replace the list. Preserve upstream attribution.
Raw data and generated files remain in ignored data/local, not in git.

```sh
mkdir -p data/local/posebusters_v2
curl -fL 'https://zenodo.org/records/8278563/files/posebusters_paper_data.zip' \
  -o data/local/posebusters_v2/posebusters_paper_data.zip
curl -fL 'https://github.com/maabuu/posebusters/files/14516485/posebusters_pdb_ccd_ids.txt' \
  -o data/local/posebusters_v2/posebusters_pdb_ccd_ids.txt
python3 benchmarks/posebusters_v2/freeze_sources.py \
  --archive data/local/posebusters_v2/posebusters_paper_data.zip \
  --roster data/local/posebusters_v2/posebusters_pdb_ccd_ids.txt \
  --out data/local/posebusters_v2/source_manifest.json
python3 -m unittest discover -s benchmarks/tests -p test_posebusters_v2.py -v
```

Importer checks archive MD5, records SHA-256 of archive, roster and members,
requires 308 unique IDs, marks exact PDB overlap with current panel_v2 and
keeps every planned row. It assumes upstream per-ID protein, ligand, ligands
and start_conf filenames, and fails visibly on ambiguous or missing inputs.
Author roster attachment and archive bytes were not fetched or inspected
during authoring; operator must verify roster authenticity and member layout,
then freeze the generated digest and review missing entries before execution.
No synthetic roster or invented overlap counts.

## Preparation contract

Reuse existing FerrumDock pinned preparation and metric helpers rather than
a new chemistry engine. Use supplied protein PDB (preserve relevant cofactors
and ions; reject unsupported chemistry explicitly) and ligand_start_conf.sdf
as the independent starting conformer. Verify ligand graph, charge, stereo
and atom mapping against references; do not initialize from crystal coordinates
or optimize the box around predictions. Use the same prepared graph and
fixed receptor-frame box for every arm. Define box from reference heavy-atom
bounding box plus 5 Å padding on each face (minimum full width 20 Å per axis),
record dimensions and label as known-pocket holo redocking, not blind docking.
If a source is missing or preparation fails, retain its planned terminal row.
Do not modify the source to make a difficult case pass. Keep native chemistry
qualification separate; benchmark-only RDKit/Meeko and PoseBusters are allowed.
Pin actual package versions, input and prepared SHA-256, reference map, CLI
revision and PTX hash before running.

## Frozen evaluation (defer execution until search is implemented)

- Two initial arms only: current standard MC/opt00 and selected
  steric-cooperative-v1 (#194), same scorer (Vina), geometry and seeds
  42–46. Compare the same backend; CPU reference first if needed, CUDA vs
  CUDA once the resident implementation exists. No hidden CPU fallback.
- Fixed total counted objective/gradient budget including all promotion,
  restart and refinement work; compare equal-work and separately measured
  equal-wall-time endpoints. Do not equate chains/proposals with evaluations.
  Freeze exact cap and policy before evaluation; no tuning on PB outcomes.
- Primary endpoint: Top-1 receptor-frame symmetry-corrected heavy-atom
  RMSD <= 2 Å AND PB-valid on that same pose. Secondary: Top-1 RMSD-only,
  Top-1 PB-valid, Top-9 joint success (same pose passes both), direct RMSD,
  per-check failure, time and evaluation counts. Use independent
  PoseBusters redock configuration with original conditioning receptor and
  reference ligand; record version, exact checks and per-pose output.
  Use validated graph/stereo-aware symmetry RMSD without ligand alignment.
  Evaluate native output ranks; no RMSD oracle reranking.
- Keep all 308 targets × five planned seeds per arm in official denominator,
  including preparation failures, unsupported molecules, missing results,
  and timeouts. Report completed/scorable counts separately. Also report
  predeclared exact-PDB-nonoverlap subset, and audit protein family and
  ligand scaffold exposure before calling it independent confirmation.
  Do not claim absence of related targets from exact-PDB exclusion alone.
- Bootstrap paired differences at target (or family-cluster) level, not
  individual seeds. Report torsion strata 0–2, 3–6, 7–12, 13+, and per-target
  receipts, first-result/total time and resource evidence. No promotion
  of experimental default until criteria are frozen and tested.

Scope: one benchmark, no additional cohort, no benchmark runs or large
data commits in this PR. Existing search policy handoff #190 remains
responsible for algorithm implementation.

## Runner receipts and offline checks

`run_posebusters_v2.py` defaults to full-cohort scope: exactly the frozen author
roster's 308 distinct target IDs, seeds 42–46 in order, nine requested modes and
PB evaluation. Supply `--expected-roster` with the reviewed author roster file;
the runner checks exact membership, not just count or identifier grammar, and
records its SHA-256. The operator still owns roster authenticity. Failed
preparation and missing-source rows must remain in the prepared manifest.
Roster and prepared-manifest receipts hash the same byte snapshots that are
parsed and validated. `exact_roster_checked` describes the selected target set;
a smoke subset can pass `roster_membership_checked` without being the full roster.

Use `--smoke` for diagnostic runs, including partial manifests, alternate seeds,
fewer requested modes or `--skip-pb`. A positive `--max-targets N` implies smoke scope,
even if N does not truncate the manifest. The retained `--require-full-cohort`
flag explicitly requires full scope and conflicts with either smoke option.
Existing budget, backend, scorer, optimizer and `--no-resident-mc` flags retain
their names. Zero budget overrides leave the engine default in effect; no
budget or seed is silently reduced. Resident MC is omitted for CPU and AD4,
with requested/resolved policy and reason recorded. This runner uses the legacy
`dock` CLI and its JSON manifests; it does not request canonical dataset output.

For example, after separate source/preparation validation:

```sh
data/local/chem-venv/bin/python benchmarks/posebusters_v2/run_posebusters_v2.py \
  --manifest data/local/posebusters_v2/prepared_manifest.json \
  --expected-roster data/local/posebusters_v2/posebusters_pdb_ccd_ids.txt \
  --ferrumdock target/release/ferrumdock \
  --pb-python data/local/pb-venv/bin/python \
  --out-dir data/local/posebusters_v2/run_receipts
```

Here `data/local/chem-venv/bin/python` denotes the pinned chemistry interpreter
with RDKit 2026.9.3 (the preparation environment also pins Meeko 0.8.0); adapt
the relative environment location to the reviewed installation. The outer
interpreter computes symmetry RMSD, while `--pb-python` independently selects
the PoseBusters environment and reconstructs predicted SDFs there. Full runs
require a successful outer RDKit import and symmetry-capability probe before
creating output or starting helpers/docking. A healthy PB helper alone is
insufficient. `--smoke` permits direct-only evaluation if outer RDKit is absent;
its symmetry/joint endpoints remain unavailable. Per-target unavailable
symmetry remains distinct from a missing run-wide evaluation environment.

Each selected target × seed must have exactly one terminal record. Prepared
artifact or digest failures are `input_failed`; docking failures, timeouts and
result/manifest/PB evaluation failures are `dock_failed`, `timeout` and
`eval_failed`. Every terminal remains in the overall, nonoverlap and stratum
denominators to which its target belongs. `prepared_only` uses preparation
status, so it includes every failure after successful preparation. A terminal
identity check detects missing, duplicate, substituted or nonterminal records.

The summary keeps schema `fd-posebusters-v2-summary-v1` and declares endpoint
semantics as `fd-posebusters-v2-metrics-v2`. It records scope, requested options,
resolved resident policy, PB version, plan coverage, executable/prepared-manifest
hashes, roster receipt and the compressed records' hash. The `ferrumdock`
executable is hashed once before any run, has no expected digest and is not
rechecked. For each prepared target, the runner verifies `receptor.pdbqt`,
`receptor.fdmol`, `ligand.pdbqt`, `ligand.fdmol` and `box.json` against the
digests in `prepared_sha256`. A row's `prepared_sha256` field copies those
declared digests, which are verified only when input validation passes. The
computed values are in `input_sha256`. The runner also hashes
`ligand_graph_map.json`, `crystal_ligand_heavy.json` and the `ref_sdf` and
`rec_pdb` files named by the graph map. These four have no expected digest for
comparison. Input hashes are taken once before the target's seeds run, and later
reads are not rechecked. Rows that fail input validation may hold only some of
these hashes. An attempt that reaches result evaluation hashes its poses and
engine manifest before scratch cleanup when those files can be read. These two
hashes are records with no expected value. `wall_seconds`, `wall_median_s` and
`wall_p90_s` include any wait for the `--gpu-lock` file and do not support a
per-device throughput claim. Receipts contain basenames and digests, with no absolute
machine paths or raw subprocess/exception messages; failure details remain in
the hashed prepared manifest where applicable.

A `dock_failed` row from a nonzero exit or missing poses keeps its status and
planned denominator and adds the engine's own receipt: `engine_receipt`
(`valid`, `absent` or `invalid`), `engine_status`, `engine_exit_code`,
`run_manifest_sha256` and the same stored metrics as completed rows
(`search_seconds`, `total_evaluations`, ...). Digest, parse and metrics derive from one read of the
manifest bytes (the same extraction `_read_manifest_metrics` uses); a non-string
or unknown status makes the receipt `invalid`. Without a valid manifest they are `null`
(unknown), never zero. `engine_inconsistency` lists a declared status/exit-code
mismatch, a declared exit code that differs from the process return code, or a
`completed` manifest on a failed row. Subprocess stdout/stderr is not stored.

Engine metric dispatch accepts only `fd-dock-run-v1` and `fd-ad4-dock-v1`.
Their search timings, execution labels, precision and evaluation counters have
different locations and meanings. Missing quantities stay JSON null, including
Vina search precision and AD4 total evaluations; joint and energy-only counts
are separate. Invalid manifests become evaluation errors. An unavailable
symmetry method leaves symmetry/joint endpoints null and cannot count as a hit;
the available direct RMSD and PB-only endpoints remain separate. Aggregate
unavailable/timing counts accompany planned denominators.

Required PB binary columns come from the installed redock configuration.
Missing, NaN and nonbinary values fail closed. PB RMSD is separate from
geometry validity. Per-pose check maps and failed/missing check names are
retained; unique contiguous PB positions and exact returned-pose cardinality
preserve rank. Top-9 joint success requires the same pose to satisfy both tests.

Use fresh output locations. Existing receipts, including dangling symlinks,
are rejected before work. Completed files are staged privately under the output
directory, then published with atomic no-replace hard links: compressed records
first, `summary.json` last as the completion marker, bound to those records by
SHA-256. No partial or empty summary is exposed. Competing outputs and unrelated
files are preserved. Exceptions and interruptions remove only private staging;
a failure between the two links may leave complete records without a summary.
Such a run is incomplete and requires a fresh output location. Final paths are
never deleted for rollback because they may have been replaced by another writer.

### Opt-in durable resume

By default nothing changes: no journal is written and existing receipts are never
overwritten. `--journal` (new run) or `--resume` (reopen) adds a private
append-only `.runs.journal` (mode 0600) beside the receipts. It is not a result
artifact and the summary/records schemas are unchanged. `--journal` refuses an
existing journal; `--resume` refuses a missing one and any committed
`summary.json`. A run without either flag refuses a directory that holds a journal.

- Each frame is `sha256 body` on one line with sequence number and previous
  checksum, fsynced before the runner makes progress. The header binds the
  normalized policy digest: manifest, roster, binary, backend, scorer, optimizer,
  seeds, modes, budgets, timeout, scope, PB version, RDKit version, plan and the
  runner/journal source digests. Any difference is `identity_mismatch`.
- A dock attempt journals `start` before launch and its exact terminal row
  (including failed-work receipts) after it. Reopening accepts only an exact,
  in-order prefix of the planned target x seed identities; replayed rows are
  never re-docked or re-evaluated, and prepared inputs of a partly finished
  target must still match their journaled hashes.
- Typed refusals (`run_journal.JournalError.reason`) replace guessing: `locked`
  (one exclusive `flock` writer), `corrupt`, `duplicate_row`, `foreign_row`,
  `non_prefix_row`, `unresolved_attempt` (a started attempt without a terminal
  row, whose work is unknown), `identity_mismatch`, `committed_summary`,
  `journal_exists`, `journal_missing`, `unproven_publication`, `too_large`, `io_error`.
  Frames are capped at 1 MiB and the journal at 3 x planned rows + 3 frames
  (256 MiB), checked by writer and reader before any decode; non-finite or
  over-nested JSON and mistyped fields are `corrupt`/`foreign_row`.
  Only an unterminated, syntactically plausible final frame is a torn write; it
  is truncated, and any other damage fails closed. A hard crash during an
  attempt therefore leaves an `unresolved_attempt`; use a fresh output directory.
- A `final` frame (row count, rows digest, summary digest, timestamp, helper
  restarts) is made durable before the records/summary links. After a crash
  between the links, `--resume` rebuilds the summary from journaled rows and
  publishes only if the digests, and any existing `runs.jsonl.xz` content, match
  exactly; otherwise it fails closed. Existing records are checked by bounded streaming xz decode. Files are fsynced
  before linking and the directory is fsynced before the `summary.json` marker
  link and after it. A complete journal resumes with zero
  replay and starts no PoseBusters helper.

The helper interpreter keeps its lexical venv path rather than resolving its
executable symlink. Helper responses have a timeout and 4 MiB limit; cleanup
waits ten seconds for EOF, then kills and waits at most five seconds. Transport
faults (including write/flush failures) kill and reap the helper and clear its
response buffer before attempt cleanup. The affected row is `eval_failed`;
before another prepared attempt the runner permits one helper restart per run,
recorded as `posebusters_helper_restarts`. It never repeats a docked seed.
Unavailable recovery or a second fault requiring recovery aborts without a
summary. A helper-reported evaluation error stays a per-row failure without
restarting a healthy helper. Interruptions propagate after helper cleanup.
Attempt scratch is removed after each terminal, and dock stdout/stderr are
discarded to avoid accumulating captured logs.

```sh
git diff --check
python3 -m unittest discover -s benchmarks/tests -v
```

These offline synthetic checks establish Python accounting and receipt
contracts only. No real cohort, helper-environment qualification, matched-budget
cooperative-policy comparison or docking performance was measured here.
