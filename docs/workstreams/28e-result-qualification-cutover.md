# WS28-E [P0 release gate] — Conformance, migration and default cutover

Work packages O28-05/06 for [#54](https://github.com/eightmm/FerrumDock/pull/54).
Design-only baseline main 6d4ee052. Depends on A–D for relevant supported
operations; #20 baseline CI, #31 benchmark/release, #45 external AI removal,
#50 internal presets, #51 conformance and #52 operational qualification.
Do not duplicate their harnesses, claim GPU evidence or promote unsupported
operations. This lane owns result consumer migration and promotion criteria.

## E01: Inventory consumers and migration

Current compare_engines.py (around 260,267) expects dock/poses.pdbqt or
poses.pdbqt; old manifest formats include fd-dock-run-v1, multi-seed,
fd-screen-batch-v1 and fd-dock-ensemble-v1. Locate all hard-coded file
paths and manifest/TSV fields in CLI tests, benchmarks, examples,
research_api consumers, README, docs, workflows and scripts. Maintain
machine-readable consumer/field mapping and test fixture coverage.
Historical benchmark artifacts immutable; never rewrite measurements.
Benchmark adapter consumes validated Parquet directly for FerrumDock
scores/geometry where practical, or explicit PDBQT export for pinned
external comparator. Time export separately, include it in end-to-end
only when comparison requires same output; do not give new sink an unfair
boundary. Preserve unit, reference, rank and work identity. Do not revive
external AI rescore (#45). Prepared fdmol/PDBQT input path unchanged.

Provide versioned legacy import/migration only for formats with sufficient
authoritative data; preserve provenance of source artifact digests, schema,
rounded coordinates and missing fields. Never invent missing chemical graph,
unrounded coordinates, scores, effort or rankings. If a legacy result cannot
satisfy canonical required fields, explicitly reject or provide read-only
legacy inspection/export; no misleading full migration. No permanent dual
writer or multiple canonical formats. Temporary shadow writer compares
identical finalized results, never recomputes search. Include schema and
export in status/help only when implemented. Update release notes and
schema policy, examples and troubleshooting.

### R3a: shared direct-finalization selection (#214 I1)

`finalization::select_ranked_poses` is the single ranking/pool/recluster
step used by `finalize_candidates` and by dock `--refine-direct`. It borrows
coordinates through clustering and clones none when not reclustering. Ranking
is eligible first, then score (`-0.0 == 0.0`), then (chain, proposal,
candidate). Legacy `rescore` only reorders (infeasible poses kept, after
feasible, no recluster, no truncation); legacy `minimize` reclusters feasible
poses (all poses when none is feasible) on post-minimization heavy
coordinates with the configured RMSD metric.

Strict canonical eligibility (`StrictFeasible`) applies to the direct rescore
path, `--result-schema v1` with `--refine-direct rescore`. A pose is eligible
only if its final heavy atoms satisfy box feasibility and its final all-atom
coordinates pass the shared `validate_geometry`. That call rejects non-finite
coordinates and ligand atom pairs without a direct bond that sit closer than
0.5 Å. Invalid geometry inputs, such as an out-of-range bond index, remain
hard errors. Ineligible poses are never selected and there is no all-invalid
fallback. Per-pose evaluations stay counted. With zero eligible poses the dock
caller publishes the existing `no_valid_pose` manifest with zero poses and
returns the `no_valid_pose` error, so no `Completed` manifest or fabricated
pose exists.

The plain v1 path (`--refine-direct none`) builds its pose records from the
grid search candidates and does not run this final geometry check.

Scope: no new schema, no multi-seed (R3b), no screen/research API wiring, no
physics/default change.

Evidence: unit tests in `finalization.rs` cover pool policies (including
strict), tie/-0.0 order and recluster; `dock.rs`
`strict_canonical_rescore_excludes_rejected_poses_and_never_fabricates`
covers mixed, all-rejected and legacy replay on 3ptb through the real
`refine_candidates_direct`; `dock_real_pdb` exercises the CPU modes.
`dock.rs` `strict_canonical_no_valid_pose_keeps_search_effort_and_direct_work`
covers the all-rejected caller publication through
`finish_nodes_with_refinement_spend`. It checks the `no_valid_pose` manifest
with no ranked pose, the absent `poses.pdbqt`, the `tasks.parquet` status with
zero retained poses, and counted work equal to the search evaluations plus the
direct evaluations. The test drives the real Rust caller with constructed
search results.

This evidence has limits. It includes no new end-to-end CLI run and no live
GPU result. Both `dock.rs` tests reject poses through a box exit. The
no-valid-pose candidate is flagged feasible by search while its final direct
coordinates leave the box. Clash rejection at this caller has no test here,
and `ws17_finalization.rs` covers the clash rule of `validate_geometry`.
Strict geometry has no bond-length, valence or intermolecular (protein–ligand)
qualification. `--result-schema v1` still rejects `minimize` and Ferrum
refinement, so strict reclustering is unit-tested only. Search-time and final
geometry stay separate. Selection is not bit-compared with pre-R3a output.

## E02: Scientific and integrity acceptance matrix

Integrate #51 cross-operation conformance with result checks; rows carry
operation, scorer/profile/version, backend, precision, fixture, exact request,
expected status, ranks/pose IDs, coordinates/score tolerances, work and
publication evidence. Mark unsupported/not-run/blocked explicitly. Required
live GPU row fails qualification when unavailable; CPU tests cannot substitute.
Preserve current scientific checks and declared tolerances; no loosening to
force parity. Use same finalized result for codec exactness; independently
compare scientific backend results only at existing validated tolerance.
Require:
- A schema cross-reader/golden IDs, all field and null semantics, local FK
  closure and cross-group duplicate content equivalence.
- B storage finite/FP64 exact, projection, bounded resource and corrupt input
  rejection; Rust 1.85.1 locked/offline clean build, strict Clippy/test.
- C SDF/PDBQT/TSV correct supported chemistry and all representable scores,
  paired receptor and top-k semantics, source-independent export, explicit
  unsupported, no-clobber.
- D status/work/attempt, group commit/ack, fault recovery and merge; no false
  completion, silent retry, missing failures or unbounded state.
- Operation parity: singleton dock, multi-seed, screen, double-ensemble,
  score-only and minimize as supported; failure and zero valid poses; CPU
  and actual CUDA on advertised capabilities only. No silent CPU fallback.
- Verify actual commands in CI/release and Python/PyArrow/DuckDB interoperability
  tests isolated from normal Rust runtime.

## E03: Measure output performance honestly

Two complementary experiments:
1. Storage-only replay of identical finalized typed results (legacy text
   vs Parquet vs explicit export cost). Record exact fixture generation,
   schema, counts, coordinate/score equality and failure statuses; no
   scientific search in this timing. Include one task, 1k/100k tasks and
   1M when practical; variable atom counts, 1/10 modes, multiple receptor
   members, failed tasks, repeated vs distinct ligands. Use real prepared
   fixture data or clearly synthetic stress records; no fabricated science.
2. End-to-end fixed scientific workloads with matched request/seed/budget/
   retention/validity. CPU, actual 1 GPU and 2/4 GPU where authorized by #52,
   distinct-ligand ragged path as qualified; cold/warm FS, slow writer,
   full disk injection only in disposable directories. Do not consume shared
   GPU resources or submit jobs automatically.

Measure bytes on disk (including duplicated topology/receptor payload,
journal and metadata), file count, write/close/hash/fsync time, wall including
final manifest, p50/p95 task/queue/ack latency, peak RSS and queue bytes,
CPU time, actual GPU utilization/idle, score-only projection and full decode/
SDF export throughput, verification and recovery time. Record compression
ratio, row groups/chunk sizes, platform/FS type, compiler/crate versions,
kernel and configuration digest. Distinguish shared overhead from individual
task measured latency. Report small-run startup/build overhead; compare
against same validation and durability policy. Tune only internal versioned
parameters (ZSTD level, row-group, chunk thresholds, writer count), not user
flags. Record confidence/repeats and limits; no universal speed claim from
homogeneous or synthetic microbench. If repeated receptor overhead dominates,
measure and propose separately gated immutable catalog optimization; keep v1
local closure until warranted.

Set release thresholds **before** the final comparison using agreed workload
and baseline (no fabricated numeric target here). Hard gates: exact
canonical coordinate/score/ID round trip, all terminal rows/integrity,
bounded memory/no credit deadlock, no scientific changes, clean reproducible
build, functional exporter. Soft performance gates require review of
singleton latency, throughput, disk use, GPU idle and recovery tradeoff;
document non-inferiority target or approved exception before promotion.
No default promotion based solely on reduced file count. #52 live GPU
qualification separate from CPU acceptance; do not claim scaling if unavailable.

## E04: Cutover checklist

- Baseline #20 CI stable; implementation dependencies landed and reviewed.
- All currently supported molecular operation result paths share common
  typed schema. If operation cannot meet gate, keep release cutover blocked
  or explicitly withdraw unsupported capability via reviewed decision;
  do not silently retain two defaults. Score/minimize new capabilities
  only enter supported matrix when separately qualified.
- Migration smoke run in disposable dirs; docs/CLI/benchmarks/tests updated.
  Preserve existing stdout human summaries and exit semantics where reasonable.
- Remove default PDBQT/SDF/TSV duplicate writes and temporary shadow/profile
  switch; explicit native export remains. Existing input and historical
  readers unaffected. Publish version/schema migration note and rollback
  instructions via reviewed release revision, not a permanent mode matrix.
- Update #51/#52 acceptance evidence and #50 policy references, docs index
  and PROJECT.md only with measured results. No broad schema, GPU, recovery,
  performance or chemistry support claims not tested.
- Report actual commit, test results, benchmarks, known blockers, unsupported
  cases and dependencies. A doc-only PR is not implementation completion.

This lane intentionally does not change main, create benchmark data, run GPU
jobs or activate deferred FerrumScore fitting/bulk data generation.

## R3b: single-profile CPU multi-seed canonical dock (scope)

`dock --result-schema v1 --parquet-dir NEW_DIR --seeds A,B,…` (CPU, Vina or
Vinardo, `--refine-direct none|rescore`) publishes one `fd-result-v1` dataset
with one task and one attempt per declared seed in input order, built from the
in-memory run records. The writer treats a pose not marked feasible as a
publication error. Only `rescore` adds the final box and geometry check of R3a,
so `none` rows have no final geometry qualification. `no_valid_pose` and `execution_failed` seeds carry no
pose rows. Failed-seed effort is
exact when the failed run reports it complete, otherwise unknown, and no
execution identity is recorded for it. Every seed's request digest comes from
the same resolved request inputs (including actual starting receptor/ligand
conformer identities and verified prepared input digests) plus its seed,
independent of outcome, and equals the single-seed digest. Single-seed and preview defaults are unchanged.
Admission runs in this order, all before search. The 4096-seed cap applies
during parsing, before `--num-seeds` or `--seeds` expands. The scope check
(`--search-strategy mc` without `--refine-top-k`, `--restraints-json` or
`--precondition`, because the shared request digest does not carry a refinement
selection) also runs during parsing. The pose cap applies after expansion. The
retained pose atom bound applies after chemistry preparation. A request rejected
by any of these steps leaves previous `--overwrite` outputs in place and creates
no dataset. A shared CPU grid-build failure after admission publishes zero-work
`execution_failed` tasks in seed order. Other setup failures (parse, chemistry
preparation, output checks) occur before any task exists and publish no dataset,
so not every setup failure is captured.
Not covered: CUDA multi-seed, LGA/CSA or other searches, minimize, Ferrum
refinement, screen, and any schema change. Qualification of large seed counts
and hardware remains open.

CPU evidence for R3b on Rust 1.85.1 comes from `ws28c_canonical_dock_cli.rs`,
the `canonical_dock.rs` unit tests, the `strict_canonical` tests and
`ws28c_canonical_tsv_export.rs`. The CLI tests check per-task `final` scopes and
rank restart, zero work and absent execution identity after a grid-build
failure, preserved outputs after atom-bound and box rejection, and stale
artifact removal after an accepted overwrite. No GPU run is part of this
evidence.

## R3c: fresh CPU screen canonical rows (scope)

`screen --result-schema v1 --parquet-dir NEW_DIR` (CPU, Vina or Vinardo,
independent MC, `--refine-direct rescore` only, so the strict hard-reference
finalizer owns final geometry) captures each finalized task's run
record through the existing screen output hook (`write_canonical_dock` inside
the task scope) and builds rows with the shared `canonical_dock` per-task path
(`Operation::Screen`). The collector deduplicates molecule and conformer rows by
content identity, keeps manifest order and publishes one canonical chunk after
the batch, within the preview preflight caps and the canonical row caps. Every
parsed task has a terminal row; tasks that never produced a run record use the
documented `fd-screen/unresolved-request-v3` request digest (binding the requested box
values, never paths; failure text is a fixed category) instead of an
invented molecule identity (see `docs/result-dataset.md`). Shards, CUDA,
`none`/minimize/top-k, mixed and non-MC searches are rejected at parsing. #214 R4:
`--resume --result-schema v1` seals one single-task canonical dataset per terminal
in the existing journal (nested fixed names, SHA-256 sealed before the terminal
commit), binds the schema in the plan, composes the final dataset in manifest
order from those sealed records and commits its manifest digest in the
`finalized` event before the no-replace rename and before the batch completion
marker (see `docs/result-dataset.md`). The legacy flat journal and preview resume
rejection are unchanged. Interruption evidence comes from
`screen::tests::canonical_resume_*` (injected process exit at the named
`after_observed`, `before_seal`, `after_seal`, `after_task_publication`,
`before_finalized`, `after_finalized`, `after_dataset` and `after_manifest`
journal checkpoints, non-history cells equal to the uninterrupted run after
excluding run-id-derived and attempt-history columns, attempt rows matched to
the journal, and precommit staged-dataset rejection before any journal seal or
commit), `screen_cli` `canonical_resume_*` (real CLI fresh/idempotent,
exact-commitment adoption, rebuild, foreign/tampered/linked refusal, incompatible
requests) and `journal::tests::canonical_journal_*`. Shards, CUDA, arbitrary-instruction
process kills, mid-syscall termination and storage faults remain outside this
coverage. Canonical test evidence covers `screen_cli`, `ws28c_canonical_dock_cli`, `canonical_dock` and `canonical_screen` canonical tests (mixed completed,
no_valid_pose, failed preparation and duplicate inputs on 3ptb, determinism,
coordinate parity with the legacy pose file, task/pose and loaded 16 MiB input-byte caps with rollback, checksum-free same-manifest conformer retention and distinct starting-conformer/provenance request digests, box-bound failed-task digests and early rejection). Unit tests in `canonical_screen` and `screen` also cover cancelled-task effort accounting and confirm that legacy preview preflight skips JSON box reads.

## R4 attempt history and input evidence (review repair)

A resumed canonical screen retains prior interrupted attempts in order with IDs
`<task>#attempt-<n>` starting from 0. Prior attempts are `failed` because each
stopped before a terminal commit. Each prior attempt records known spent effort
when the journal observed both search and refinement counters complete, and
otherwise records unknown effort. Task `work_evaluations` is the checked sum
when every recorded attempt has known effort, and otherwise stays unknown.
Retained poses belong to the final attempt. Preparation and admission rejections
follow `rejection_attempt` in both writer and reader. An initial rejection with
zero prior interrupted attempts writes zero attempt rows and records its known
or unknown spent effort directly on the task row. After prior interrupted
attempts, a rejection includes the last `failed` attempt row at the next retry
ordinal with no execution identity under task status `rejected` only if final
spent effort is unknown or positive, and omits that last row when final spent
effort is proven zero. Before writing a journal `sealed` or `committed` event or
renaming the private attempt stage, `seal_canonical` runs strict `read_task`
readback against the pending journal terminal so any mismatch fails closed prior
to durable commit (`screen::tests::canonical_resume_rejects_inconsistent_staged_terminal_before_journal_commit`).
Resume assembly and lost-stage rebuild run `read_task` again on each committed
task. Validation rejects any mismatch in task ID, ordinal, status, error code,
retained pose count, attempt order, attempt IDs, spent effort, execution
identity, pose ownership or measured input sizes. Terminal status and final
attempt come from the journal terminal record. Completed and no-valid-pose tasks
end with a `succeeded` attempt, preparation and admission rejections follow
`rejection_attempt`, search or grid or write failures end with `failed`, and
cancellation ends with `cancelled`. Unknown effort stays distinct from zero on
every attempt and on task totals.

Input evidence is measured, not estimated. `parquet_preflight` already loads
every prepared input and verifies it against the plan digest; it now keeps the
resulting `InputSize` metadata (digest, frame, exact manifest plus PDBQT bytes,
atom, bond, exclusion and subtree counts; no input bodies) per unique path.
Every run, including `--resume`, therefore holds the exact measured raw file
sizes of the files it verified. They are used three times, by role
(receptor first, ligand second): (1) at seal, the inputs a finalized task loaded
must equal the preflight measurement of its receptor and ligand paths; (2) when
a sealed task is read for staging or for rebuilding a lost staged dataset, the
sealed `canonical_inputs` must equal the same measurement field by field, so a
forged digest, frame, byte count or graph count is refused and a byte or dedup
discount cannot be claimed; (3) the rows of the sealed dataset must agree with
the role: atom count, bond count, subtree members (checked sum of torsion
moving atoms) and the role's own single conformer atom count. Captured rows
come from the prepared lane, so they must carry `bond_source`
`authoritative-graph`, a bond list of the measured count and a torsion list
(exactly empty when the measured subtree total is zero). Every torsion is a
prepared branch: its moving subtree is nonempty, strictly ascending, contains
the child atom and excludes the parent atom, so a zero-member torsion cannot
hide beside a real one. Equal-size different graphs are valid; swapped roles
are not. A task that did not run to a result (rejected, failed, cancelled)
carries no task or attempt execution identity; one present is rejected. Exclusion counts and bytes
exist only in the measurement, so they are bound by it alone. A completed or
no-valid-pose task has catalog rows and requires both inputs measured; absent
preflight is never accepted, and the former 32 bytes-per-atom count floor was
removed as subsumed. Tasks without catalog rows (rejected, failed, cancelled)
carry no sizes and need no measurement. `InputSize.frame` is the prepared
input's frame identity, a different namespace from the canonical pose frame
and is never compared with it. The rebuild path of a lost staged dataset takes
the measurement from the collector of the resumed process and refuses a
measurement that does not cover every manifest task; it is no longer replaced
by an empty default. An existing stage is adopted only when its manifest matches
the exact journal commitment, its files are regular files owned by this run and
its decoded rows are valid. Adoption does not re-measure prepared sizes, but a
rebuild requires those measurements. A journal record that predates `canonical_inputs` fails closed with its own
message. Tests: `canonical_screen::tests::sealed_sizes_*`,
`unknown_graphs_and_equal_sized_graphs_*`, `captured_tasks_need_both_*`,
`finalized_inputs_must_be_*` and the real-CLI `canonical_resume_*` rebuild.

Remaining limits stay explicit. Preflight reads each prepared input fully before
work within the existing input caps, attempt depth follows the journal log size,
and finalization assembles all sealed tasks in memory within the canonical row
and byte caps. Interruption tests exit only at named `FD_TEST_SCREEN_JOURNAL_CRASH`
and `FAIL_AT` journal checkpoints and establish no broad crash guarantee for
arbitrary-instruction kills, mid-syscall termination or storage faults. Each
task row's scientific `request_digest` and the journal header `request_sha256`
both omit `--out-dir` and `--parquet-dir`. Destination safety relies on
`check_destination` before finalization and on the committed `manifest.json`
SHA-256 during recovery, so resuming an unfinalized journal with a different
unused `--parquet-dir` publishes to the new path and resuming a finalized
journal when `--parquet-dir` is absent rebuilds the committed dataset there once
its manifest digest matches the commitment.

Full R4 qualification and publication remain owned by Main.
