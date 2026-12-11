# WS05 [P0] — Complete resident MC archive and true mixed-ligand GPU execution

Status: Draft implementation plan; no implementation or new test execution. Baseline: [209ee5d6](https://github.com/eightmm/FerrumDock/commit/209ee5d68b2d9070f3c08c3178e1e1556114f59d), inspected 2026-12-02. Scope: E01–E06 / F01–F07. Dependencies: 01; 02 validated device math/ABI; 03 common task/result; 04 ledger and metric; 06 resource contract coordinated; 12 matched-quality tests.

## Current state

Waves M/N expose dock/screen --resident-mc (Rust PTX, opt00/01). mc.rs has GpuMcWorkspace and device chunk kernel, resident_mc.rs host state/transition contracts; dock.rs collects chunk best/current snapshots, not the full bounded candidate archive of host MC. The recorded 5-task single-seed throughput rose 1.309 to 3.426 tasks/s, but equal docking quality is unproven and RNG/launch mapping/archiving differ. heterogenous layouts and hetero_dispatch already exist; cross_ligand packs compatible identical-ligand requests. No distinct-ligand single launch or production dynamic cooperative dispatch. Reuse these exact contracts rather than redo packing or the CR-07 kernel.

## Resident MC work

| Task | Increment |
| --- | --- |
| E01 | Paired host/resident comparisons with injected starts/random draws where possible, same objective/grid bits and effort. Separate mapping, RNG and archive changes from language effect. Compare valid best, diversity, top-k and statuses, then independent multi-seed quality frontier. |
| E02 | Bounded per-chain eligible proposal archive, including locally valid candidates rejected by MC if the host policy retains them. Preserve pose/energy/termination/proposal IDs; best and current are distinct. A deterministic bounded retention policy may differ from full host history only under an explicitly versioned archive policy; validate loss of diverse modes, not just lowest energy. |
| E03 | Use WS04 ledger: initialization retries, exact caps/actual evaluations, failure/truncation, rejected proposals, feasibility and cancellation. Per-chain/device u32 limits checked before launch; stable logical IDs and RNG state across chunks. Preserve known valid state after invalid trial. |
| E04 | Benchmark bounded chunk sizes and archive capacity; no blind long persistent kernel. Keep host cancellation/event polling at safe boundaries; tail flush; measure transfers, launch overhead, archive memory and quality. |
| E05 | Define safe snapshot/export/restore at chunk boundary, with full RNG/chain/candidate/ledger state and artifact identity; WS11 owns persisted checkpoint format and task-level recovery. Do not claim resume from current/best alone. |
| E06 | Only port a selected CSA/LGA policy after host comparisons (04/10); distinct population bank and bounded generation work, not a MC counter alias. This is conditional, not a release prerequisite. |

## Mixed ligand execution

| Task | Increment |
| --- | --- |
| F01 | Extend existing heterogeneous.rs checked atom/joint/pair/moving/chain spans to device ABI. Global offsets plus local indices must be validated, overflow-safe and nonaliasing. Per-ligand pivot, dimensions, topology, profile/grid, chain identity and explicit strides. |
| F02 | First actual shared-grid kernel launch over distinct ligand layouts; one ligand's atom count never indexes another. Compare every logical result to single-ligand launch with same inputs, precision and seeds. |
| F03 | Variable per-chain workspace plan: coordinates, gradients, z, Hessian/history, temporary pairs and archive; exact byte allocation/lease and limits, including alignment and empty/rigid ligand. |
| F04 | Use coop_dispatch planning for supported thread/warp variants; block mapping remains candidate until real kernel/profiling. Complexity bucket and batch width chosen from measured latency/spills/occupancy, not hardcoded speed claims. |
| F05 | After F02 parity, extend resident MC to same-grid mixed ligands with independent RNG/quota/pose/archive; batch split/compaction must preserve logical identity and all terminal states. |
| F06 | Only after same-grid correctness, consider multiple grid descriptors per launch with explicit device ownership, lookup and bounds. If separate-grid batches win, retain them; no requirement to mix arbitrary scorer/layouts. |
| F07 | Integrate ready microbatch planning with scheduler and WS06 resource credits, dispatch full/timeout/EOF tail; no head-of-line blocking or scientific effort reduction to fit batch. |

Proposed device interface should reuse existing ChainOwner/LigandRange and GpuLocalOptWorkspace/GpuMcWorkspace where possible. One compatible profile/grid/math/optimizer group per first launch. Distinguish capacity estimate from actual allocation. All CPU/device boundaries preserve independent FP64 oracle, safe C ABI, source/PTX regeneration and context ownership.

## Files and sequencing

fd-cuda/src/{heterogeneous,hetero_dispatch,cross_ligand,coop_dispatch,local_opt,mc,resident_mc}.rs; device/fd-cuda-kernels/src/{abi,lib}.rs; kernels/rust-ptx/manifest.json and generated PTX, existing tests/coop_and_resident_mc.rs and cuda_rust_cr06/07. 02 owns math fixes first; 05 owns resident/mixed kernel after that, 06 driver/lease and async boundary agreed before allocating. 03/04 own common config and accounting; integrate in dock/screen only after their extraction. 08/07/09 change scorer math in distinct subsequent increments.

## Acceptance

- Device injected transitions and chunk split invariance: accepted/rejected/infeasible/nonfinite/start failure, exact quotas, stable candidate IDs, no unsafe reuse or incorrect current pose provenance; archive coverage and bounded memory measured against host.
- Actual heterogeneous launch on authorized GPU with at least two nonidentical ligands, atom/torsion/pair counts, different pivots, rigid and nested-torsion cases. Validate each result, bounds, status and work against individual launches/CPU reference; no hidden per-ligand launch advertised as heterogeneous. Malformed spans fail before launch, compute sanitizer checks or explicit blocker.
- Preserve source and loaded PTX digest, numerical tolerances, device/driver and actual allocation. Mixed-size batches, underfilled tail, cancellation/OOM, no peer corruption, no duplicate/missing task output. Requeue only with defined accounting.
- Record actual kernel launches, H2D/D2H, wall time, peak memory, p50/p95, all failures and matched-quality top-1/top-k. Demonstrate benefit on same-grid heterogeneous and separate paired-complex workloads; no promotion solely on kernel timing. Keep existing opt-in resident path and C++ default until separate gates pass.

## Review rule

Use existing FD/CR identifiers, recheck current main and active PRs before coding; no merge or default change is authorized by this design. Tests above are planned, not executed. This document-only PR changes only its own file. See [WS01 coordination #20](https://github.com/eightmm/FerrumDock/pull/20) and [WS03 common runtime #22](https://github.com/eightmm/FerrumDock/pull/22) for shared file ownership.

## Wave O integration update

At main 25590a9f, multi-seed dock and screen already use exact-parity homogeneous GPU packing; host and resident paths split groups by finite workspace budget and report per-task failure work/timings. Treat them as the baseline, not a feature to implement again. Distinct-ligand single launch is still a separate capability: same grid/score/optimizer but different atom/torsion/pair layout and pivot. Preserve current homogeneous per-seed results when extending to ragged layout; first verify shared input identity (#32) and common ledger (#23), then actual mixed-ligand launch with independent IDs. Reuse existing grouped search and ChainInitSpec, not another executor. Profile real launch counters (not logical task count), per-pose cap buckets and tail chunks. For future mixed-batch budget handling, do not pad unequal scientific work or switch all tasks to a larger budget. If a checked per-pose cap ABI is useful, compare it with current by-budget groups, preserve exact per-pose stop, include all known/unknown work; align ABI with #21 and #25. #33 geometry optimization may reduce moving-list scratch only after parity; #34 defines explicit output retention policy. Record homogeneous vs heterogeneous and host vs resident separately.

## Mixed compatible subset in automatic host ragged packing

When the whole ticket cannot pack (an ineligible task, or the summed estimate
exceeds the existing dispatch reservation or the u32 offset ceiling),
`cuda_batch_groups` keeps one input-order subset of eligible tasks that fits
both caps as a single ragged launch. It is used only if the planned launch
count (subset plus remaining homogeneous groups) is lower than the legacy
homogeneous grouping; otherwise the legacy groups are unchanged. No credit,
task ID, budget or mapping policy changes. Explicit ragged/resident and
multi-GPU routes are untouched. Verified by deterministic CPU-only fixture
tests (mixed, tight, zero cap, tail, no-reduction); no live GPU claim.
