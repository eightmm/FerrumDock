# Coordination follow-ups for PRs 186–192 and 214

This historical archive is a specification, not implemented. All discussion quoted below is historical.

On 2026-12-13 at 12:25 UTC the owner confirmed that coordination PR #214 supersedes #186–192 after all seven original handoffs and every follow-up are preserved and verified on merged main. This archive claims no closure or merge. Older tracking and direction in the archived text remain historical.

Each PR section holds the original description followed by its issue comments in date order. Text inside the fenced blocks keeps the source wording, including links and paths written at the time. Times are in ISO 8601 UTC. Each original head SHA comes from a snapshot taken before refresh.

The [handoff index](../README.md) is the entry point for these records.

## PR 186 · [P0] Consolidate product modes, shared execution policy and evidence-gated pruning (WS03/04/19/25/26)

[PR #186 source](https://github.com/eightmm/FerrumDock/pull/186) · original head SHA `d94fefe6af87f19c0156e9afac17144f1b7652f8`

### PR 186 original description

```text
## Scope
Implementation handoff against `9d717d3` based on the December 10 audit. See [execution specification](docs/handoffs/2026-12-10/01-product-scope-pruning.md) in this PR. This is a focused remaining-work delta to existing workstreams, not a new parallel architecture.

## Review / acceptance
- [ ] Read AGENTS.md, current source and prior workstream evidence; rebase before implementation.
- [ ] Implement increments in dependency order; use existing modules and preserve compatibility.
- [ ] Run focused tests, CPU baseline and assigned live GPU gates as applicable; attach raw benchmark evidence and record blocked/unrun cases.
- [ ] Review scientific/default changes and any deprecation/removal independently.

This draft contains specification only; no runtime change or test execution is claimed. Do not merge as a completed implementation milestone. No main changes.
```

### PR 186 comment of 2026-12-11T03:09:59Z

[Issue comment 7608419257 source](https://github.com/eightmm/FerrumDock/pull/186#issuecomment-7608419257)

```text
2026-12-11 closure audit (main b64559e): S1 scientific config/registry #195 and initial S2 dock preset #205 landed. #211 adds opt-in screen resident-wide. Remaining: (1) share origin/digest construction rather than marking caller-resolved defaults explicit; include full resolved scientific fields and actual execution in receipts, including task overrides; (2) ensemble preset only after singleton parity; (3) freeze default MC/opt00 and inventory CLI flags, benchmark-only paths and exports. Preserve historical replay and reference CPU FP64. Mark research-only RE swap, checkpoint-only restart, adaptive MC, resident LGA/CSA as frozen; no deletion or default switch until reachability/compatibility tests and owner review. No new search engine.
```

## PR 187 · [P0] Close native receptor and raw-to-dock chemistry with verified conformer preparation (WS29)

[PR #187 source](https://github.com/eightmm/FerrumDock/pull/187) · original head SHA `87108d1c73cb19d75c64587a99df03cc2fdf33cc`

### PR 187 original description

```text
## Scope
Implementation handoff against `9d717d3` based on the December 10 audit. See [execution specification](docs/handoffs/2026-12-10/02-native-chemistry.md) in this PR. This is a focused remaining-work delta to existing workstreams, not a new parallel architecture.

## Review / acceptance
- [ ] Read AGENTS.md, current source and prior workstream evidence; rebase before implementation.
- [ ] Implement increments in dependency order; use existing modules and preserve compatibility.
- [ ] Run focused tests, CPU baseline and assigned live GPU gates as applicable; attach raw benchmark evidence and record blocked/unrun cases.
- [ ] Review scientific/default changes and any deprecation/removal independently.

This draft contains specification only; no runtime change or test execution is claimed. Do not merge as a completed implementation milestone. No main changes.
```

### PR 187 comment of 2026-12-11T03:10:01Z

[Issue comment 7608419781 source](https://github.com/eightmm/FerrumDock/pull/187#issuecomment-7608419781)

```text
2026-12-11 closure audit: #193 receptor prep, #196 ligand chemistry, #201 native complex/cache landed. #207/#208 existing open chemistry extensions; #210 cache v2 fix. Remaining C3/C4: verify cache identity after integration, expose native prep via existing bounded screen producer only if raw inputs requested (no new scheduler), preserve exact graph/state/atom map, no hidden cofactor/metal removal, test polar-H placement and AD4 score discrepancies, torsion-policy differences and rejected cases. Run small representative conformance fixtures, not full PoseBusters. Document supported domain and unsupported charged/metal states.
```

### PR 187 comment of 2026-12-13T08:50:30Z

[Issue comment 7669252368 source](https://github.com/eightmm/FerrumDock/pull/187#issuecomment-7669252368)

```text
Follow-up #283 uses the existing #236/#264/#269 audit and #271 evidence to select the next chemistry rule after integrated preparation replay. No blanket receptor repair or removal; #274 still owns the vertical slice. See #281 dependency queue.
```

## PR 188 · [P0] Wire fd-result-v1 to all result sinks and unify candidate finalization (WS13/15/17/28)

[PR #188 source](https://github.com/eightmm/FerrumDock/pull/188) · original head SHA `db5c8d2a4654a1cfd478775340c6cbc279878b69`

### PR 188 original description

```text
## Scope
Implementation handoff against `9d717d3` based on the December 10 audit. See [execution specification](docs/handoffs/2026-12-10/03-canonical-results.md) in this PR. This is a focused remaining-work delta to existing workstreams, not a new parallel architecture.

## Review / acceptance
- [ ] Read AGENTS.md, current source and prior workstream evidence; rebase before implementation.
- [ ] Implement increments in dependency order; use existing modules and preserve compatibility.
- [ ] Run focused tests, CPU baseline and assigned live GPU gates as applicable; attach raw benchmark evidence and record blocked/unrun cases.
- [ ] Review scientific/default changes and any deprecation/removal independently.

This draft contains specification only; no runtime change or test execution is claimed. Do not merge as a completed implementation milestone. No main changes.
```

### PR 188 comment of 2026-12-11T03:10:07Z

[Issue comment 7608421399 source](https://github.com/eightmm/FerrumDock/pull/188#issuecomment-7608421399)

```text
2026-12-11: #198 codec, #200 partial shared finalization and #206 canonical dock adapter landed. #213 specifies remaining R3a/R3b/R3c/R4 including mixed scores, minimize, multi-seed/multi-pocket/ensemble/screen, shared finalization and recovery. Do not build a second writer/codec; preserve preview migration/replay. Keep this draft as parent tracking.
```

## PR 189 · [P0/P1] Resolve CUDA numerical regression and qualify sustained paired-batch runtime (WS02/05/06/08/14/16/27/30)

[PR #189 source](https://github.com/eightmm/FerrumDock/pull/189) · original head SHA `b455f7f61d5ce83981000811b1a9072381f3f0ec`

### PR 189 original description

```text
## Scope
Implementation handoff against `9d717d3` based on the December 10 audit. See [execution specification](docs/handoffs/2026-12-10/04-gpu-runtime.md) in this PR. This is a focused remaining-work delta to existing workstreams, not a new parallel architecture.

## Review / acceptance
- [ ] Read AGENTS.md, current source and prior workstream evidence; rebase before implementation.
- [ ] Implement increments in dependency order; use existing modules and preserve compatibility.
- [ ] Run focused tests, CPU baseline and assigned live GPU gates as applicable; attach raw benchmark evidence and record blocked/unrun cases.
- [ ] Review scientific/default changes and any deprecation/removal independently.

This draft contains specification only; no runtime change or test execution is claimed. Do not merge as a completed implementation milestone. No main changes.
```

### PR 189 comment of 2026-12-11T03:10:03Z

[Issue comment 7608420272 source](https://github.com/eightmm/FerrumDock/pull/189#issuecomment-7608420272)

```text
2026-12-11 closure audit: #199 Blackwell CR-06 234/234 evidence does not fix RTX 4070 Ti SUPER failure. Next code task: reproduce 1HSG opt00 batch16 on assigned 4070, trace first differing Armijo trial and accumulation order, fix numerical contract without loosening tolerance or changing objective. Recheck Blackwell/5070 with source+PTX hash. Profile selected resident MC hot path and memory after #212; preserve same actual work, no blind changes. Large sustained/multi-GPU benchmark and 4-device scaling deferred until owner requests (focus on single-device). FD-013 release requires independent packaging/driver-only host evidence and notices.
```

### PR 189 comment of 2026-12-13T08:50:28Z

[Issue comment 7669252052 source](https://github.com/eightmm/FerrumDock/pull/189#issuecomment-7669252052)

```text
Follow-up #282 defines the missing observed-timing and WS27 normalization increment (actual terminal timestamps, bucket span, invocation vs replay, operator process wall). It does not replace this PR's CR-06, scheduling, or hardware qualification ownership. #281 provides the integration queue.
```

## PR 190 · [P1] Narrow resident MC research to soft-core and cooperative high-torsion search (WS04/10/15/19/25)

[PR #190 source](https://github.com/eightmm/FerrumDock/pull/190) · original head SHA `916d70b305fd987fce635f9da13a589a0cc07183`

### PR 190 original description

```text
## Scope
Implementation handoff against `9d717d3` based on the December 10 audit. See [execution specification](docs/handoffs/2026-12-10/05-search-selection.md) in this PR. This is a focused remaining-work delta to existing workstreams, not a new parallel architecture.

## Review / acceptance
- [ ] Read AGENTS.md, current source and prior workstream evidence; rebase before implementation.
- [ ] Implement increments in dependency order; use existing modules and preserve compatibility.
- [ ] Run focused tests, CPU baseline and assigned live GPU gates as applicable; attach raw benchmark evidence and record blocked/unrun cases.
- [ ] Review scientific/default changes and any deprecation/removal independently.

This draft contains specification only; no runtime change or test execution is claimed. Do not merge as a completed implementation milestone. No main changes.
```

### PR 190 comment of 2026-12-11T03:10:05Z

[Issue comment 7608420894 source](https://github.com/eightmm/FerrumDock/pull/190#issuecomment-7608420894)

```text
2026-12-11: #194 fixed steric-cooperative CPU reference CI green, still draft. #212 narrows actual implementation to CPU CLI → repulsion CUDA grid → resident checkpoint/hard bank → runner. #209 addresses PB validity receipts. Do not add further strategies, adaptive lambda or replica swap; no large docking benchmark until explicit owner instruction. Preserve all old research arms for replay.
```

## PR 191 · [P1] Complete classical AD4 and qualify FerrumScore interaction profiles (WS07/09/10/21–23)

[PR #191 source](https://github.com/eightmm/FerrumDock/pull/191) · original head SHA `9867d6449d7cd310e4df391dfb3f143302ca8df1`

### PR 191 original description

```text
## Scope
Implementation handoff against `9d717d3` based on the December 10 audit. See [execution specification](docs/handoffs/2026-12-10/06-scoring.md) in this PR. This is a focused remaining-work delta to existing workstreams, not a new parallel architecture.

## Review / acceptance
- [ ] Read AGENTS.md, current source and prior workstream evidence; rebase before implementation.
- [ ] Implement increments in dependency order; use existing modules and preserve compatibility.
- [ ] Run focused tests, CPU baseline and assigned live GPU gates as applicable; attach raw benchmark evidence and record blocked/unrun cases.
- [ ] Review scientific/default changes and any deprecation/removal independently.

This draft contains specification only; no runtime change or test execution is claimed. Do not merge as a completed implementation milestone. No main changes.
```

### PR 191 comment of 2026-12-11T03:10:09Z

[Issue comment 7608421909 source](https://github.com/eightmm/FerrumDock/pull/191#issuecomment-7608421909)

```text
2026-12-11: #202 AD4 CPU/CUDA single-seed host-MC dock landed, not screen or resident AD4. Next: reuse shared prepared task and local solver for opt-in AD4 screen, exact charge admission, no fallback, canonical typed result provenance and small CPU/GPU parity. Separately qualify FerrumScore S1/S2 per-term CPU physical definitions, directional gradients/charge domain and explicit fixed parameters before CUDA port; no unsupported score mixing or default promotion. Do not fit parameters or add external neural rescoring. No large comparative benchmark in current sprint.
```

### PR 191 comment of 2026-12-13T08:50:31Z

[Issue comment 7669252695 source](https://github.com/eightmm/FerrumDock/pull/191#issuecomment-7669252695)

```text
Follow-up #284 supplies narrower scorer parity, AD4 resident/screen, fixed-parameter S0/S1/S2 and Cartesian nonbonded/optimizer acceptance increments. Do not duplicate #202 or #216/#229/#231/#250; no default change or data fitting without evidence.
```

## PR 192 · [P1] Qualify pocket/conformer ensembles, joint side-chain refinement and explicit restraints (WS13/18/20/24/29E)

[PR #192 source](https://github.com/eightmm/FerrumDock/pull/192) · original head SHA `7197f5232af4775854c49a8636b9b86b789b4e13`

### PR 192 original description

```text
## Scope
Implementation handoff against `9d717d3` based on the December 10 audit. See [execution specification](docs/handoffs/2026-12-10/07-ensemble-flex.md) in this PR. Extend existing workstreams; no new parallel architecture.

## Acceptance
- [ ] Rebase and inspect existing source and prior evidence.
- [ ] Implement increments with focused tests and CPU/assigned GPU qualification.
- [ ] Attach matched-budget apo/holo and cross-docking evidence, raw receipts and failure ledgers.
- [ ] Review scientific changes and compatibility separately.

Specification only: no runtime change or test execution claimed. Do not merge as a completed implementation milestone.
```

### PR 192 comment of 2026-12-11T03:10:11Z

[Issue comment 7608422576 source](https://github.com/eightmm/FerrumDock/pull/192#issuecomment-7608422576)

```text
2026-12-11: #204 opt-in CPU one mobile single-chi SER/CYS/THR/VAL refinement writes sidecar, does not alter rigid output. Next: extend existing JointSidechainOracle/Chart to multiple validated mobile residues and chi DOFs, include mobile–mobile cross terms with exclusions, preserve fixed backbone and stereo, finite-difference tests and bounded work, shared finalization/canonical pre/post rank lineage (#213). Keep rigid default; CUDA joint optimizer only after reference correctness. Multi-pocket allocation remains explicit; no blind predictor or additional search engine. Apo/cross-docking benchmark deferred.
```

## PR 214 · [P0/P1] Full native docking engine — coordinated implementation and agent execution spec

[PR #214 source](https://github.com/eightmm/FerrumDock/pull/214) · original head SHA `b1d4d274f4231353d21f4cd4bf96b6e01c22bece`

### PR 214 original description

```text
## Owner direction
Complete FerrumDock as a native preprocessing → docking → optimization/refinement → physical validation → canonical-results engine. This document coordinates the remaining work; it does not introduce a second runtime or replace existing parent PRs.

[Full execution spec](https://github.com/eightmm/FerrumDock/blob/plan/full-native-engine-agent-spec-2026-12-11/docs/handoffs/2026-12-11/full-native-engine-agent-spec.md)

## Implementation order
- I0: #207/#208/#210 native chemistry/cache, #211 CI, #189 CR-06, #209 harness correctness.
- I1: #188/#213 shared finalization + canonical sink (R3a–R4).
- I2: #187 raw-to-result CPU slice, CUDA and bounded raw screen using the same runtime.
- I3: #194/#212 selected steric cooperative CPU/CUDA integration; no new search families.
- I4: Cartesian bonded FF oracle, conformer ensemble/strain, explicit chemical-state policy.
- I5: opt-in geometry-only pocket proposals routed into existing multi-pocket runtime.
- I6: #192 joint refinement actual final coordinates, multi-residue extension and shared complex optimization.
- I7: #191 scoring and optimization closure; evidence-gated pruning and portable deployment.

## Agent acceptance
Each increment is a separate reviewable code/test PR, based on current main or declared dependency. Preserve existing owners, no duplicate implementations, no default change without evidence, no large PoseBusters run, no automatic merge. Full spec records dependencies, exact scientific contracts, tests, scope gates and delivery checklist.

Docs only; no Rust/GPU test execution or new capability claimed. Existing detailed handoffs remain authoritative for their lanes. Snapshot b64559e (2026-12-11).
```

### PR 214 comment of 2026-12-12T11:43:06Z

[Issue comment 7650945581 source](https://github.com/eightmm/FerrumDock/pull/214#issuecomment-7650945581)

```text
## 2026-12-12 integration dispatch (main `b64559ef`)
Follow-up drafts now exist for the specific remaining increments; keep #214 as the coordinator, not another runtime implementation.

- Independent review/CI: #272 geometry numeric/reference hardening, #273 post-coordinate geometry receipt (stacked on #217), #280 historical capability evidence wording. Resolve CI provisioning using existing #254/#219; do not duplicate.
- I1: #275 strict physical admission (integrate #265/#267/#272/#273), #277 canonical mixed/refined/ensemble (after #217/#221/#240/#266 and #263), #278 canonical CPU shards then CUDA screen/recovery (after #235, #211 and numerical qualification).
- I2: #274 raw PDB/SDF CPU vertical slice (typed preparation dependencies, #270 enclosure gate); #276 verified typed library screen intake after #262/#266. Coordinate single screen.rs owner with #278.
- I4/I6: #279 same-model conformer energy lineage after #250/#247/#262, actual joint positions #263. Keep ranking unchanged.
- Existing #194/#212 remain the selected cooperative-MC implementation lane; #191 scoring closure, #189 GPU numerical/operational qualification, #186 evidence-gated pruning. Do not reopen duplicates or change defaults.

#274–#279 are explicitly implementation handoff drafts, not landed features; replace/extend them with code and tests on reviewed dependency bases before ready. #272/#273/#280 contain code changes, tests not run locally; verify exact CI. No automated merge, no full PB2 run. Read actual base/head ancestry and coordinate central files before edits.
```

### PR 214 comment of 2026-12-13T08:50:26Z

[Issue comment 7669251647 source](https://github.com/eightmm/FerrumDock/pull/214#issuecomment-7669251647)

```text
2026-12-13 audit follow-up: #281 adds read-only stack inspection, exact 82-PR snapshot and admission queue; #282 adds observed wall/latency/WS27 telemetry contract; #283 adds independent-blocker-driven chemistry coverage; #284 adds classical scorer/optimizer/Cartesian gates; #285 corrects architecture drift and stages post-integration shared runtime extraction. These are focused increments/supplements, not alternative owners. Keep #274–279 and existing child PRs authoritative. Start with one CI fix (#219 or #254) and independent #207/#208 review, then shared finalization (#217/#273) and typed chemistry; no blind bulk merge or broad PB2 run. #281 local Python tests 6/6 and uploaded blob SHAs verified; Rust/GPU checks unrun in this session.
```
