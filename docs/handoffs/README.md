# Handoff documents

[Historical integration snapshots and release notes](integration-history.md) preserve the dated evidence formerly in the project charter and README.

**specification, not implemented**

The quoted historic specifications assert no current capability, approval or activation, and the archived notes grant no approval. That statement applies only to those specifications. It does not contradict the owner decision on #214 recorded in this index. See [PROJECT.md](../../PROJECT.md) for verified state.

PR #214 is the coordination document. On 2026-12-13 at 12:25 UTC the owner confirmed that #214 supersedes #186–#192 after all seven original handoffs and every follow-up are preserved and verified on merged main. This index claims no closure or merge. The [coordination follow-ups](2026-12-13/coordination-follow-ups.md) archive, dated 2026-12-13, holds the follow-up texts. Its status is **specification, not implemented**.

## 2026-12-10

- PR #186 [01-product-scope-pruning](2026-12-10/01-product-scope-pruning.md)
- PR #187 [02-native-chemistry](2026-12-10/02-native-chemistry.md)
- PR #188 [03-canonical-results](2026-12-10/03-canonical-results.md)
- PR #189 [04-gpu-runtime](2026-12-10/04-gpu-runtime.md)
- PR #190 [05-search-selection](2026-12-10/05-search-selection.md)
- PR #191 [06-scoring](2026-12-10/06-scoring.md)
- PR #192 [07-ensemble-flex](2026-12-10/07-ensemble-flex.md)

## 2026-12-11

- PR #212 [steric-resident-implementation](2026-12-11/steric-resident-implementation.md)
- PR #213 [canonical-sink-closure](2026-12-11/canonical-sink-closure.md)
- PR #214 (coordination document) [full-native-engine-agent-spec](2026-12-11/full-native-engine-agent-spec.md)

## 2026-12-12

- PR #274 [native-raw-dock-vertical-slice](2026-12-12/native-raw-dock-vertical-slice.md)
- PR #275 [strict-physical-pose-admission](2026-12-12/strict-physical-pose-admission.md)
- PR #276 [prepared-library-screen-intake](2026-12-12/prepared-library-screen-intake.md)
- PR #277 [canonical-ensemble-mixed-refine](2026-12-12/canonical-ensemble-mixed-refine.md)
- PR #278 [canonical-cuda-screen-shard-cutover](2026-12-12/canonical-cuda-screen-shard-cutover.md)
- PR #279 [conformer-energy-docking-provenance](2026-12-12/conformer-energy-docking-provenance.md)

## 2026-12-13

Each entry below is a proposal with status **specification, not implemented**. Author dates come from the source commits.

- PR #282 [screen-observed-timing](2026-12-13/screen-observed-timing.md), authored 2026-12-13
- PR #283 [native-coverage-next](2026-12-13/native-coverage-next.md), authored 2026-12-13
- PR #284 [classical-score-optimizer-gates](2026-12-13/classical-score-optimizer-gates.md), authored 2026-12-13
- PR #285 [shared-runtime-boundaries](2026-12-13/shared-runtime-boundaries.md), authored 2026-12-13
- Wave 0 record [integration-queue-drain](2026-12-13/integration-queue-drain.md), dated 2026-12-13. It holds the historical queue snapshot and the later main evidence.

The [Wave 1 results](2026-12-13/integration-queue-drain.md#wave-1-main-evidence-2026-12-13) in the same record report merged main. The proposal status above does not describe them.

[PR #281](https://github.com/eightmm/FerrumDock/pull/281) is a separate PR that mixes documents and tooling. It merged to main on 2026-12-13 and gives context for the queue snapshot. Its files stay outside this consolidation.

The stage counts quoted in #283 are historical PR observations taken on different revisions. None of them is a verified result of an integrated tree.

Both #282 (T3) and #284 mention an ablation of exact energy-only rejected Armijo trials. Treat it as one shared measurement concern. This index asks for no run and adds no biological or performance recommendation.

## Historical PR conversations and supplementary decisions

This index is historical. It is no evidence of implementation or benchmark certification. Conversation links are given as of 2026-12-13. The date on each row is the date of the handoff, and each row links its source file.

- 2026-12-10 [source](2026-12-10/01-product-scope-pruning.md), [#186 conversation](https://github.com/eightmm/FerrumDock/pull/186). Keep configuration provenance and frozen defaults. Pruning requires reachability and compatibility.
- 2026-12-10 [source](2026-12-10/02-native-chemistry.md), [#187 conversation](https://github.com/eightmm/FerrumDock/pull/187). Keep cache identity, the exact graph and explicit unsupported cases. Integration stays bounded. See the evidence in #283.
- 2026-12-10 [source](2026-12-10/03-canonical-results.md), [#188 conversation](https://github.com/eightmm/FerrumDock/pull/188). Keep canonical coverage and recovery on the existing codec.
- 2026-12-10 [source](2026-12-10/04-gpu-runtime.md), [#189 conversation](https://github.com/eightmm/FerrumDock/pull/189). CR-06 on the RTX 4070 Ti SUPER is still outstanding. Keep the work bounded and on a single device. See the timing proposal in #282.
- 2026-12-10 [source](2026-12-10/05-search-selection.md), [#190 conversation](https://github.com/eightmm/FerrumDock/pull/190). Covered together with [#194](https://github.com/eightmm/FerrumDock/pull/194) and #212 for scope and replay. No default changes.
- 2026-12-10 [source](2026-12-10/06-scoring.md), [#191 conversation](https://github.com/eightmm/FerrumDock/pull/191). Read together with [#202](https://github.com/eightmm/FerrumDock/pull/202), which covers host MC only. See the evidence gates in #284. No fitting.
- 2026-12-10 [source](2026-12-10/07-ensemble-flex.md), [#192 conversation](https://github.com/eightmm/FerrumDock/pull/192). Keep side-chain validation opt-in and bounded, with canonical lineage. Rigid stays the default.
- 2026-12-11 [source](2026-12-11/steric-resident-implementation.md), [#212 conversation](https://github.com/eightmm/FerrumDock/pull/212). Covered by the #190 entry above.
- 2026-12-11 [source](2026-12-11/canonical-sink-closure.md), [#213 conversation](https://github.com/eightmm/FerrumDock/pull/213)
- 2026-12-11 [source](2026-12-11/full-native-engine-agent-spec.md), [#214 conversation](https://github.com/eightmm/FerrumDock/pull/214). Coordination document. Two discussion comments on #214 ([first](https://github.com/eightmm/FerrumDock/pull/214#issuecomment-7650945581), [second](https://github.com/eightmm/FerrumDock/pull/214#issuecomment-7669251647)) link #274 to #279 as future work and #281 to #285 as supplements. The source file holds none of these links.
- 2026-12-12 [source](2026-12-12/native-raw-dock-vertical-slice.md), [#274 conversation](https://github.com/eightmm/FerrumDock/pull/274)
- 2026-12-12 [source](2026-12-12/strict-physical-pose-admission.md), [#275 conversation](https://github.com/eightmm/FerrumDock/pull/275)
- 2026-12-12 [source](2026-12-12/prepared-library-screen-intake.md), [#276 conversation](https://github.com/eightmm/FerrumDock/pull/276)
- 2026-12-12 [source](2026-12-12/canonical-ensemble-mixed-refine.md), [#277 conversation](https://github.com/eightmm/FerrumDock/pull/277)
- 2026-12-12 [source](2026-12-12/canonical-cuda-screen-shard-cutover.md), [#278 conversation](https://github.com/eightmm/FerrumDock/pull/278)
- 2026-12-12 [source](2026-12-12/conformer-energy-docking-provenance.md), [#279 conversation](https://github.com/eightmm/FerrumDock/pull/279)
