# Canonical resident CUDA screen and verified shard merge

Parent #188/#213 R3c/R4 and #189 G3. Snapshot b64559ef. #266 canonical CPU screen/resume verified on its branch; CUDA and shards are explicitly excluded there. Draft handoff; no live CUDA claims.

## Dependencies
- #217/#221/#240/#266 CPU reference, #211 opt-in screen preset/replay identity, #235 partial compatible ragged packing, #215 CR-06 diagnostic, #189 affected-device numerical gate. Use existing screen.rs, screen_journal.rs, journal.rs, result_dataset/canonical_screen.rs and publication.rs; do not build new scheduler or second journal.
- Sequence: (A) CPU canonical independent shards and merge, (B) fresh single-device CUDA canonical Vina/Vinardo resident MC, (C) canonical CUDA resume and multi-device shard execution; no default/cutover until each gate. If device unavailable mark blocked.

## Implement
1. Shards bind immutable source manifest, declared shard assignment, request/policy/seed/profile, expected ordinal coverage and actual per-shard execution digests. Each seal verifies terminal identities/work/coordinate replay via #266; merge checks schema/parameter compatibility, complete nonoverlapping planned task coverage and FK dedup; identical molecule IDs share only equal canonical payload. Merge in input order, no double counting or implicit retries. Atomic no-replace publish and explicit failed/no-valid-pose.
2. Route resident CUDA results through the same adapter and CPU FP64 hard finalization policy, retaining actual kernel/profile/precision/device mapping/driver/binary identity and counted proposal/evaluation work. Preserve per-ticket identity across compatibility packing, device-budget splits, OOM/cancel/failure, final tails and output staging. Do not infer success from launch or reconstruct rows from legacy SDF; respect event/lease completion. Record actual search and final direct terms separately.
3. Bound host decoded/packed/output bytes and device tickets; reserve result capacity before launch, release only on safe publication. Ensure incompatible tasks cannot block compatible subsets, no unbounded backlog or silent scientific effort change. Reuse resident path and existing device owners; multi-device is an explicit later qualification.
4. Resume validates exact schema/task/request/execution compatibility and each terminal seal; partial publication/adoption/rebuild use existing journal protocol. Independent shard merge rejects stale, duplicate, missing, corrupt or incompatible seals. Preserve attempt history or explicitly reject retries that schema cannot represent.

## Acceptance
- CPU synthetic split/merge: duplicate, missing, reordered, wrong digest, stale policy, failed/prep/no-valid-pose tasks; crash injection before/after seal and publication; unsharded parity on semantic rows.
- Assigned NVIDIA device: tiny mixed-width prepared Vina/Vinardo batch plus partial final batch; CPU FP64 result replay, exact planned/terminal IDs, measured actual work, output queue/VRAM/RSS, cancellation and budget splits. No tolerance relaxation or mapping fallback to mask CR-06.
- Two-device replay only if allocated; record exact hardware/driver/kernel hash and CI vs live distinction. Pinned workspace tests + PyArrow export. Do not run a full PB2 cohort or claim four-GPU throughput in this increment.

## Agent delivery
Read AGENTS.md and PROJECT.md, the parent handoff and exact dependency diffs/checks. Implement in small code/test commits on an appropriate reviewed integration base, coordinate conflicting runtime files, and link this PR. Do not mark ready or merge this document-only draft as a completed feature. Record validation on exact code and remaining blocked cases.
