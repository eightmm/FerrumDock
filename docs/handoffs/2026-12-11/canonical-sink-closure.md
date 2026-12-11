# Finish canonical result and finalization runtime
Baseline b64559e. Parent #188. #198 provides canonical codec/validator,
#200 adds finalization module and wires research API/ensemble geometry,
#206 writes canonical v1 for single-seed Vina/Vinardo dock without
minimize/Ferrum refine. Do not reimplement those or replace legacy readers.

## R3a shared finalization
Extract one common finalization boundary from existing PreparedDock and
fd-cli/finalization.rs; inspect dock.rs refine_candidates_direct and
research_api.rs before changes. Use actual search candidate identity and
source seed/pocket/member; retain raw search objective, final direct objective,
stage/disposition and failure work; strict eligibility and no-valid-pose task.
Count every refinement/replay, handle missing data as failure, no silent
fallback. Recluster actual post-minimized coordinates with the selected metric
and stable rank scope. Keep unchanged explicit legacy policy as replay mode.
Use same data contract for dock, screen, ensemble, research API. Add tests
with duplicate basins, failed minimization, preserved valid original pose
only under explicit fallback, mixed profiles, and pooled-seed ordering.

## R3b canonical common row adapter
Generalize result_dataset/canonical_dock.rs rather than parallel codec.
Eliminate fixed singleton task IDs from multi-task path; use actual stable
task/attempt and conformer IDs and per-seed/pocket/member lineage. Request
identity includes input conformer coordinates, all resolved policy fields
and scorer parameter hash; observed execution stores actual kernel/device,
binary build identity and actual work separately. No score across different
profiles or member-normalized references. Retain explicit search/direct/
refinement/final score stages with original ranks and final rank scope.
Support direct minimize, Vina/Vinardo → Ferrum S0/S1/S2 CPU finalization
and mixed CPU/CUDA routes only where capability supports. No silent
legacy preview substitution. Validate row/coordinate/score/FK invariants.

## R3c bounded screen and ensemble writer
Integrate canonical sink into existing screen output publication hook
(result_dataset/screen.rs, writer.rs, screen.rs) and ensemble output.
Do not build a second scheduler or reconstruct canonical science from
legacy SDF/PDBQT text. Buffer bounded chunks with per-chunk dictionary/
foreign-key resolution and deterministic ID dedup. Define cross-chunk FK
scope and reader compatibility before publishing; enforce codec row caps.
Preserve all task rows incl prep failure/no-valid-pose/timeout/cancel;
no pose rows for failed tasks. Multi-seed and multi-pocket source labels,
separate ranks; single seed remains byte/scientific compatible where defined.
Add screen --result-schema v1 opt-in, then ensemble canonical opt-in.
Validate mixed-width CUDA fresh screen and CPU with partial failures;
preserve preview option and export.

## R4 recovery and cutover
Use existing screen journal and shard merge. Bind canonical chunk digest to
terminal commit; failed publish rolls back, crash before/after publication
is replayable, retries record new attempt identities without duplicate
terminal rows. Check manifest-ordered merge, schema fingerprints,
immutable artifact checksums and export in separate reader (PyArrow).
No-clobber, interrupted writes, invalid FK, mixed-score provenance,
memory limits and tail tests. Measure only small smoke in this increment;
large benchmark deferred. Once all operations are covered, review explicit
default transition to canonical-only output and SDF/PDBQT/TSV on demand.
No delete of old readers or artifacts before migration test.

Required sequence: R3a→R3b→R3c→R4 (small reviewable PRs). Keep #188 as
parent tracking; do not overlap central dock.rs edits with the cooperative
search controller without coordination. No runtime change in this handoff.
