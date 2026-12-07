# WS28-D [P1] — Result sink, recovery and multi-device/Slurm merge

Work package O28-04 for [#54](https://github.com/eightmm/FerrumDock/pull/54).
Design-only baseline main 6d4ee052; #53 automatic runtime/worker selection is
open. Depends on A/B; #22/#46 common typed execution, #25/#53 scheduling,
#30 M05/M06 journal/resume, #32/#44 ensemble, #36 finalization, #52 operation.
Do not fork worker scheduler, journal, cache or checkpoint. C uses this
committed-file reader. Canonical result is not a full search checkpoint.

## D01: Integration

Inventory single dock, screen, multi-seed and double-ensemble finalization,
score-complex and minimize (when #46 supports it), in-memory API. Adapt each
to one typed result sink after the final scientific selection/validation, not
a duplicate scientific runtime. Input/prepared cache remains separate.
Score-only evaluated input is a pose record with no invented ranking/effort.
Pure research API does not write unless explicitly persisted. Temporary
migration sink can compare legacy and new output from identical finalized
results; do not run search twice. Default legacy stays until E gate.

Keep stable task/attempt/pose identity, exact work ledger, timing boundaries
and every terminal row including prep failure, no valid pose and cancellations.
For multi-seed, logical task includes all planned starts/seeds and final scope;
do not commit subsets as independent complete tasks. Ensemble member and
actual receptor references local to group. Do not silently change scientific
selection to make chunks fit. Retention top modes unchanged; deferred bulk
decoy work remains deferred.

## D02: Commit/ack and flow control

Integrate #30's durable journal with B sealed chunks. One root owner and
coordinator assign chunk sequence, task identities and attempt state. Writers
own private staging groups only; no shared mutable Parquet file or concurrent
append into one root. Reserve bytes/credits before dispatch; copy/own finalized
results after safe device completion and keep admission credits until durable
commit acknowledgement. Use existing scheduler resource and safe CUDA lease
drain. A slow writer backpressures admission without deadlock; flush under
low credit/window, EOF/cancel/drain, not minimum fill. Bound pending groups,
staged files, catalog data and writer threads with existing budgets. No GPU
context pointers on writer threads. Dedup catalogs locally and account
repetition. Writer failure propagates precise task outcomes and spent work.

State transitions:
1. run header with immutable request/build/input/schema identity and run ID;
   exact logical task plan, ordinals and allowed attempts. Journal append by
   coordinator only, monotonic sequence, versioned event kinds, length-framed
   canonical event digest/chain or equivalent robust prefix verification.
2. Reserve attempt and persist dispatch evidence before scientific work.
   Completion ledger records observed work; a missing terminal observation
   means unknown, not zero. Retry follows declared budget and attempt policy.
3. B returns sealed validated group; publish immutable unique group files,
   sync as supported, append/sync one complete commit record naming group,
   file checksums/counts and task/attempt evidence. Only valid durable commit
   permits task success/ack. Duplicate ack idempotent by group/attempt identity,
   not duplicate result. Group containing failed terminal rows is valid.
4. Reconcile exact logical plan and committed groups, append terminal run
   state, publish manifest last with journal committed length/hash, counts
   and run status. No success marker before reconciliation. Reader uses
   journal and validated manifest only; orphan/staging files are not results.

**Resolve retry ambiguity in #54:** one immutable final task row per run.
Retry nonterminal attempts only before final task commit and within explicit
policy; journal stores attempts and actual/unknown effort, final task row
contains reconciled attempt history. Once any terminal row (including failure)
is committed, do not replace or append a second terminal task row in that run.
Operator retry of committed failed tasks uses an explicit child/new run
with parent run/task/attempt provenance; verified successful tasks not
recomputed. Recovery of interrupted nonterminal attempts may create a new
attempt, preserve prior work and require exact request/build/kernel/input
compatibility; never pretend that starting over is exact RNG checkpoint
resume. Finalized run is read-only. Resume is not default implicit retry.

If a writer crashes after group publication but before journal commit,
uncommitted group is ignored/quarantined until verified reconciliation; never
infer success from file existence. Crash after durable commit but before ack
replays idempotently without rerunning search. Incomplete trailing journal
line is not commit; committed prefix corruption fails closed. A valid
terminal manifest binds exact prefix and forbids extra conflicting commits.
Handle disk full during journal/manifest, failed sync, cancellation and
unknown device work. Explicit partial/recovery access reports limits,
not completed run. Existing exit codes 0/1/2 preserved pending separate decision.
Record precise filesystem sync guarantees (local POSIX vs unqualified NFS);
no same-UID adversarial or power-loss claim without testing.

## D03: Merge and reconciliation

Reuse fd-optim/src/slurm_shard.rs logical partition/merge semantics (it
currently uses manifest ordinal modulo shard count, manifest digest, duplicate
ID checks and ordered results). Extend bounded streaming reconciliation for
large workloads, not a second in-memory all-task map. One root per independent
process/Slurm shard. Validate parent plan digest, exact expected partition,
unique original ordinals, request/scorer/kernel/schema identity, statuses and
group digests. Multi-device workers in one root are not independent shards;
same coordinator. Explicit offline merge writes new root without modifying
inputs; preserve origin run/task/attempt/pose IDs as lineage, new physical
chunk IDs and destination root identity with deterministic mapping, no
renumbering scientific rank or reusing unverified rows. Define logical
task identity across shards separately from physical run instance, avoid
pose ID collisions. Dedup only verified identical content; check cross-group
catalog content IDs with bounded external sort/spill. Missing/duplicate/
wrong-digest shard fails closed or explicitly partial under declared policy,
not silently dropped. Group-local FK closure preserved. No concurrent shared
global catalog, database service or multi-node scheduler.

## D04: Tests and ownership

- Existing fixed-request CPU and live GPU where supported: legacy and
  canonical sink same final identities/coords/scores/effort; CLI/API parity;
  1/2/4 devices only when authorized and available. No new performance claim.
- Every crash boundary: before dispatch, after dispatch, after compute,
  during file/verify, after publish before journal, after journal before
  ack, before/after manifest. ENOSPC/short write, writer fatal, queue full,
  cancel/drain. Check exactly one final row, idempotent ack, no fake success
  or lost effort, no leaked leases or deadlock, valid prefix behavior.
- Resume exact compatibility, incomplete attempt unknown, committed failed
  task cannot be overwritten; explicit child-run retry lineage. No actual
  search checkpoint restoration claim.
- Independent shard merge with reordering, missing/duplicate/wrong partition,
  corrupted hashes, cross-group catalog mismatch, memory cap and deterministic
  logical order. Preserve actual receptor member and final rank scope.

WS28-D coordinates #25/#30/#53 and does not replace them. No default output
cutover until E acceptance; implementation PRs should stack on landed
dependencies. No GPU job submission or production filesystem tests here.


## Evidence on the screening task journal

The task/chunk slice uses the existing screen scheduler and legacy task artifacts.
Opt-in `screen --resume` binds the effective request, executable, kernel and
prepared input digests. One root coordinator records a hash-chained intent and
observed effort per attempt, seals the terminal row and immutable artifact
digests, publishes without replacement, and syncs the commit before output
acknowledgement. A verified committed terminal record is never run again in
the same root. Explicit recovery of interrupted work creates a fresh attempt
and preserves known observations and unknown effort.

The Linux CPU regression lane exercises subprocess termination before and after
intent, search observation, staging, seal, task publication and commit, and
around batch finalization and publication. It verifies one terminal row per
task, recovery of prior commits, an incomplete trailing record, mismatched
requests, corrupt artifacts and no-clobber behavior. Independent modulo
shards use `fd_optim::slurm_shard`; offline reconciliation checks scoped task
coverage and produces one original-order ledger with origin run lineage.
The CLI tests compare reconciled task scores and pose bytes with a single CPU run.

Remaining gates include canonical Parquet sink integration and credit accounting
for its staged groups, bounded reconciliation for million-task and larger
workloads, production filesystem and live GPU/Slurm recovery qualification.
Task restart saves no mid-search state.
[Screen recovery and shard merge](../cli-and-artifacts.md#resumable-screening-and-independent-slurm-shards)
