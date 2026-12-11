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

Strict canonical (`--result-schema v1`, `StrictFeasible`): a pose is eligible
only if its final box feasibility holds and its final all-atom coordinates
pass the shared `validate_geometry` (finite, no steric clash). Ineligible
poses are never selected and there is no all-invalid fallback. Per-pose
evaluations stay counted. With zero eligible poses the dock caller publishes
the existing `no_valid_pose` manifest with zero poses and returns the
`no_valid_pose` error, so no `Completed` manifest or fabricated pose exists.

Scope: no new schema, no multi-seed (R3b), no screen/research API wiring, no
physics/default change.

Evidence: unit tests in `finalization.rs` cover pool policies (including
strict), tie/-0.0 order and recluster; `dock.rs`
`strict_canonical_rescore_excludes_rejected_poses_and_never_fabricates`
covers mixed, all-rejected and legacy replay on 3ptb through the real
`refine_candidates_direct`; `dock_real_pdb` exercises the CPU modes.
Limits: no hardware (GPU) run; the all-rejected caller publication reuses the
existing no-valid-pose path but is not exercised end to end; strict geometry
checks only finite/clash, not bond-length, valence or protein–ligand
criteria, and `--result-schema v1` still rejects `minimize`/Ferrum
refinement, so strict reclustering is unit-tested only; search-time and final
geometry stay separate; selection is not bit-compared with pre-R3a output.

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
in-memory run records. Success rows carry hard-refined valid coordinates;
`no_valid_pose` and `execution_failed` seeds carry none. Failed-seed effort is
exact when the failed run reports it complete, otherwise unknown, and no
execution identity is recorded for it. Every seed's request digest comes from
the same resolved request inputs (including actual starting receptor/ligand
conformer identities and verified prepared input digests) plus its seed,
independent of outcome, and equals the single-seed digest. Single-seed and preview defaults are unchanged.
Boundaries are enforced at argument parsing, before any allocation or work:
the 4096-seed cap applies to `--num-seeds` and `--seeds` before expansion, and
the scope requires `--search-strategy mc` without `--refine-top-k`,
`--restraints-json` or `--precondition`, because the shared request digest does
not carry a refinement selection. A shared CPU grid-build failure after request
and chemistry admission publishes zero-work `execution_failed` tasks in seed
order; other setup failures (parse, chemistry preparation, output checks) occur
before any task exists and publish no dataset, so not every setup failure is
captured.
Not covered: CUDA multi-seed, LGA/CSA or other searches, minimize, Ferrum
refinement, screen, and any schema change. Qualification of large seed counts
and hardware remains open.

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
rejection are unchanged. Interruption evidence: `screen::tests::canonical_resume_*`
(process exit at `after_observed`, `before_seal`, `after_seal`,
`after_task_publication`, `before_finalized`, `after_finalized`, `after_dataset`,
`after_manifest`, dataset equal to the uninterrupted run after excluding run-id
derived columns), `screen_cli` `canonical_resume_*` (real CLI fresh/idempotent,
exact-commitment adoption, rebuild, foreign/tampered/linked refusal, incompatible
requests) and `journal::tests::canonical_journal_*`. Not covered: shards,
CUDA, multi-attempt rows, kill of a live process at an arbitrary instruction. Evidence: `screen_cli`, `ws28c_canonical_dock_cli`, `canonical_dock` and `canonical_screen` canonical tests (mixed completed,
no_valid_pose, failed preparation and duplicate inputs on 3ptb, determinism,
coordinate parity with the legacy pose file, task/pose and loaded 16 MiB input-byte caps with rollback, checksum-free same-manifest conformer retention and distinct starting-conformer/provenance request digests, box-bound failed-task digests and early rejection).

## R4 attempt history and input evidence (review repair)

A resumed canonical screen records every journal attempt of a task, in
order, with IDs `<task>#attempt-<n>` from 0. Earlier attempts are `failed`
(interrupted before a terminal commit); their effort is known only when the
journal saw both the search and refinement counters complete, otherwise it is
unknown. Task `work_evaluations` is the checked sum or unknown. Poses belong
to the final attempt. A preparation or admission rejection after an interrupted attempt is spent
work too: with no earlier attempt it stays task-level only; with earlier
attempts a proven-zero rejection is omitted, while unknown or positive effort
keeps a `failed` attempt (next journal ordinal, no execution identity) under
task status `rejected`. The writer and reader share `rejection_attempt`. Reading a sealed task rejects attempts, IDs, effort
or pose ownership that disagree with the journal. The terminal status and
final attempt come from the journal's terminal record, never from the sealed
row: completed and no-valid-pose are `succeeded`, a preparation or admission
rejection has a final attempt only per that rule, search/grid/write failures are `failed`, and
cancellation is `cancelled`. Every attempt's effort must equal the journal's
exactly (unknown is never accepted as, or replaced by, a known value, zero
included). With no sealed attempt (a rejection that has none), the task
total must equal the rejecting journal attempt's own effort exactly: known zero
only for known zero, unknown only for unknown. Otherwise it must equal the
checked sum of the sealed attempts.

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
by an empty default. A staged dataset that still exists is adopted on its exact
journal commitment alone, because that digest already commits to every row. A
journal record that predates `canonical_inputs` fails closed with its own
message. Tests: `canonical_screen::tests::sealed_sizes_*`,
`unknown_graphs_and_equal_sized_graphs_*`, `captured_tasks_need_both_*`,
`finalized_inputs_must_be_*` and the real-CLI `canonical_resume_*` rebuild.

Limits that remain: preflight still reads each prepared input fully before any
work, so source memory is bounded only by the existing input caps; a task's
attempt depth is bounded by the journal, not by a new cap; and finalization
still assembles all sealed tasks in memory (bounded by the canonical row and
byte caps) rather than streaming them. These are not addressed here.

Pending: this section does not claim full R4; the independent R4 gate and
publication belong to Main.
