# Integration queue drain, Wave 0 preflight

Dated 2026-12-13. Status is **specification, not implemented**. The sections from
Snapshot through How the TSV fields were derived form an immutable historical
snapshot taken at 08:23:47 UTC. Later facts appear under Follow-up outside the
snapshot, the Wave 0 to Wave 4 main evidence sections and the
[post-Wave 4 main evidence](#post-wave-4-main-evidence-2026-12-14) through #298. The operative order holds #237 until #209
lands. Recheck live base, CI, ancestry and gates before any action. The full
per-PR record is in
[integration-queue.tsv](integration-queue.tsv).

## Snapshot

Main was `b64559ef8835d40b3d7cf5ae7fe0234901d08c04` at 2026-12-13 08:23:47 UTC,
before any queue action. As of that time this drain had made no merges,
retargets, closures or remote rebases.

- 82 PRs were open. 66 were non-plan PRs, including two CI PRs. 16 were plan documents.
- 28 non-plan PR heads were leaf tips. They include the two CI alternatives,
  #219 and #254.
- Only #207 and #208 were non-draft.
- GitHub head CI aggregates showed 79 SUCCESS and 3 FAILURE.

## Owner-approved policy recorded at snapshot

- A reviewed and verified PR may move to ready. A non-draft PR may merge after
  its live base, CI, dependency graph and gates are rechecked. For CI
  eligibility the required gates must pass as well as be rechecked. Nothing may
  merge with a failing parent or an unresolved applicable gate.
- Land a parent before its child, then retarget the child. Run one wave at a time.
- Do not force push or merge drafts. Keep existing defaults and semantics.
- Stop on a failing or draft parent, a defect beyond a merge conflict, ambiguous
  supersession, a scientific or API conflict, or a CR-06 assertion.
- Repeat the exact required gates. Passing counts must never decrease. Add no
  ignored tests. Keep every check and tolerance at least as strong. Keep tests
  from both sides of a conflict.
- Update verified state in PROJECT.md, README.md, status output and the ledger
  after each wave.
- Start no plan-only branch, and stack no feature on unmerged work, until fewer
  than five implementation PRs remain.
- #214 is the existing target for documentation-only consolidation.
- Close none of #186 to #192 without express confirmation of supersession.

## Waves and order

TSV rows follow this order. The 16 handoff rows come last in ascending PR number.

| Wave | PR order |
| --- | --- |
| 0, alternatives | #219, #254 |
| 1 | #280, #272, #215, #267, #228, #239, #235, #218, #237 |
| 2 | #217, #273, #221, #240, #266, #211 |
| 3 | #216, #229, #231, #250, #258, #224, #263, #220, #225, #209, #238, #242, #194 |
| 4 | #210, #208, #241, #207, #227, #251, #232, #244, #248, #245, #252, #249, #256, #255, #257, #259, #260, #261, #268, #271, #236, #264, #269, #234, #265, #270 |
| 5 | #223, #226, #222, #233, #247, #243, #246, #253, #262, #230 |
| D, handoff | #186, #187, #188, #189, #190, #191, #192, #212, #213, #214, #274, #275, #276, #277, #278, #279 |

#230 is a held candidate duplicate of #243 and adds no merge to wave 5.

## Multiple-ancestor joins

Each listed parent is a nearest ancestor among the 82 PR heads.

| PR | Nearest ancestor PRs |
| --- | --- |
| #255 | #249, #251, #252 |
| #257 | #255, #256 |
| #262 | #247, #253 |
| #263 | #224, #258 |
| #264 | #236, #257 |
| #268 | #260, #261 |

## Queue dependencies separate from ancestry

- Prefer #254. Hold #219 as the alternative. Never land both.
- #194 replay belongs to wave 0 preflight. Its merge eligibility is in wave 3.
  It was 3 commits ahead of main and 25 behind.
- #210 goes before the native stack.
- #211 goes after the canonical and seal work. Preserve its explicit override and
  replay identity.
- Hold #230 until the surviving PR is verified.
- Spectator cleanup stays disabled.

## Order after the queue

1. Run CR-06 only after an RTX 4070 Ti SUPER is assigned.
2. Take #275, #277, #274, #276, #278, #212 and #279 in that order.
3. Continue with AD4 screen and multiseed, FerrumScore S1 and S2 CUDA with S0
   screen, then FD-013.

## CPU baseline on main `b64559ef`

These results were supplied by the coordinating session. The author of this
record did not rerun them. Rust was exactly 1.85.1.

| Command | Result |
| --- | --- |
| `cargo fmt --all -- --check` | Passed |
| `cargo clippy --workspace --all-targets --locked --offline -- -D warnings` | Passed |
| `cargo test --workspace --locked --offline` | 1238 passed, 0 failed, 104 ignored |
| `cargo test -p fd-cuda --example fd009_optimizer_bench --locked --offline` | 3 passed |
| `cargo build --release --locked --offline -p fd-cli` | Passed |
| `cargo run -p fd-cli --locked --offline -- status` | Passed |
| `cargo run -p fd-cli --locked --offline -- --help` | Passed |
| `python3 -m py_compile tools/prepare_input.py benchmarks/compare_engines.py` | Passed |
| `python3 -m unittest discover -s tools/tests -v` | 39 passed |
| `python3 -m unittest discover -s benchmarks/tests -v` | 126 discovered, 122 passed, 0 failed, 4 skipped |

No device was qualified. CUDA was BLOCKED because no device was assigned at the
snapshot. Recheck that status later.

A diagnostic run on Rust 1.100.1 gave the same workspace test counts. Formatting,
the CLI commands and the release build succeeded. Strict Clippy stopped at the
first `fd-core` failure. A separate non-strict workspace all-targets Clippy
inventory collected 10 warnings on 9 paths. This snapshot changes no Rust pin.

## CI and overlap notes

- #217 has an unresolved aggregate. It includes a cancelled push of #273 at
  `48969589594` on the same SHA. The push and PR jobs of #217 passed.
- #275 and #279 failed from a cargo-clippy install conflict in runs
  `48969969868` and `48970064705`.
- The latest push and PR runs of #211 passed after a `screen.rs` rustfmt fix.
  Earlier run `48703828854` failed Formatting.
- #219 and #254 were green drafts with no discussion.
- #230 and #243 have different whole patch IDs. Their intake and test blobs are
  identical. They share 19 added documentation lines with SHA-256
  `486eb53d986c076505e68501fff6b3fe56f9cf33bcf27e858f7159babdbc6acb`. An
  additional snapshot section sits at the same insertion point.
- The coordinating session found no equal full stable patch IDs among 95
  distinct non-merge commits. Partial overlap remains possible.

## How the TSV fields were derived

PR number, wave, branch, head, base PR, `base_at_pr`, draft state and CI come from
the supplied GitHub metadata. `base_at_pr` keeps the recorded value even when it
is old. `live_base` is main or the current head of the base PR. `merge_base`,
`patch_id` and `paths` compare `live_base` with the PR head. `ahead` and `behind`
compare the PR head with main. `parents` was recomputed from Git ancestry and
matched the supplied list in every row. The TSV holds 382 path entries.

## Follow-up outside the snapshot

The sections above and the TSV record the 08:23:47 UTC snapshot. The coordinating
session reported the later facts below.

- 2026-12-13 08:28 UTC. The four skipped Python tests passed in a separate run on
  `b64559ef` in an existing environment with NumPy. That run added no cases.
- 2026-12-13 08:30:24 UTC. The sole queue change was that #254 became Ready. This
  followed independent CI review and full Rust 1.85.1 CPU checks with the same
  counts on exact head `3344073685ad9e520255c4d0a5a7688f337746f4`. The GitHub
  push and pull request jobs both passed. There was no merge or GPU result at
  that time.
- 2026-12-13, before merge. Checks ran on `b64559ef` and on PR head `33440736` with Rust 1.85.1. Format, strict workspace all-target Clippy, locked offline workspace tests (1238 passed, 0 failed, 104 ignored), FD-009 tests (3 passed), the release build, `status` and help all passed.
- 2026-12-13, before merge. The single-device AGENTS lane on an assigned Blackwell GPU passed `fd-cuda` 238 and CLI 20 with zero failures, CR-06 included. These results make no cross-device claim. Reproduction on the RTX 4070 Ti SUPER and two-device validation are BLOCKED. #254 changed no Python.
- 2026-12-13 09:17:50 UTC. #254 (`ci/isolated-pinned-rustup-home`) was merged by merge commit `8bdd79ea569b8bca6c643aa72db2476083443eca`. Its exact parents are `b64559ef8835d40b3d7cf5ae7fe0234901d08c04` and `3344073685ad9e520255c4d0a5a7688f337746f4`. The candidate tree and the merged tree are both `bf19ec5b75aa706ce748ba1fdd52a81249c2aa59`. Both original reference jobs passed. Independent review passed.
- 2026-12-13 09:18 UTC. Post-merge check results were pending at that time. The Wave 0 main evidence section holds the later results.
- 2026-12-13 09:18 UTC. #219 was still a draft, pending its retirement as the redundant CI alternative.
- 2026-12-13 09:18 UTC. 86 PRs were open, including #281 and #282 to #285. #281 is a mixed audit. Its offline CLI audit matched the 82 retained rows and 87 pre-merge live rows. Its dedicated suite passed 6 tests and the full tools suite passed 45.
- 2026-12-13 10:48 UTC. The Python checks on the #254 head `33440736` were verified. This recheck ran after the #254 merge.
- 2026-12-13 12:25 UTC. The owner confirmed that #214 supersedes #186–#192 after all seven original handoffs and every follow-up are preserved and verified on merged main. This record claims no closure or merge. The snapshot rule that required express confirmation is the policy as dated at 08:23:47 UTC. The follow-up texts are in [coordination-follow-ups.md](coordination-follow-ups.md), dated 2026-12-13, with status **specification, not implemented**.
- 2026-12-13. The supplemental table in #281 omits #234 and #245. When reading it, keep in view that #264 depends on #257, #269 on #264 and #233 on #222.
- 2026-12-13. The #281 tooling handles only unique and fully identified PR heads with no conflicting root-as-head.

## Wave 0 main evidence, 2026-12-13

This section is anchored at [#281](https://github.com/eightmm/FerrumDock/pull/281)
and records checks of merged and candidate revisions. The status label at the top
applies to the queue plan. The coordinating session supplied the cargo, Python,
GPU, CI and PR count results. This record checked the merge parents, the #281
file list, its 6 test definitions and the unchanged `kernels/` tree in Git.

### Merges and CI

- 09:17:50 UTC. #254 merged as `8bdd79ea`. GitHub main reference run `49091826581`
  passed in 15m29s with 17 steps.
- 09:35:36 UTC. #219 was closed as the unselected competing CI implementation.
  [Closing comment](https://github.com/eightmm/FerrumDock/pull/219#issuecomment-7669850378)
- 09:52:36 UTC. #281 merged as `29facd4cd3a818722835790811acce2294b0beb7`. Its
  head `26e7e11e7d26180f1eaad50f7b14874e2f9f1b4c` came from merging current main
  into the PR branch without force. It adds the queue audit tool, 6 tests and
  historical coordination documents. Main reference run `49095069124` passed in
  9m26s with 17 steps. Policy run `49095069255` passed.
- After #281, 84 PRs were open, made up of 64 implementation PRs and 20
  specification PRs. Three remote heads were retired and their GitHub PR refs
  remain. Bundled PTX stayed untouched.

### CPU commands

Rust was 1.85.1. The coordinating session verified five revisions on
2026-12-13. In revision order, which records no test timing, they were original main `b64559ef`, the #254 head
`33440736`, #254 merged main `8bdd79ea`, the #281 head `26e7e11e` and #281
merged main `29facd4`. All five passed every command below. No passing count
dropped. The Python verification of the #254 head was a later recheck at
10:48 UTC, after the merge.

| Command | Status | Result on all five revisions |
| --- | --- | --- |
| `cargo fmt --all -- --check` | PASS | |
| `cargo clippy --workspace --all-targets --locked --offline -- -D warnings` | PASS | |
| `cargo test --workspace --locked --offline` | PASS | 1238 passed, 0 failed, 104 ignored |
| `cargo test -p fd-cuda --example fd009_optimizer_bench --locked --offline` | PASS | 3 passed |
| `cargo build --release --locked --offline -p fd-cli` | PASS | |
| `cargo run -p fd-cli --locked --offline -- status` | PASS | |
| `cargo run -p fd-cli --locked --offline -- --help` | PASS | |
| `python3 -m py_compile tools/prepare_input.py benchmarks/compare_engines.py` | PASS | |
| `python3 -m unittest discover -s tools/tests -v` | PASS | 39, 39, 39, 45 and 45 passed in revision order |
| `python3 -m unittest discover -s benchmarks/tests -v` | PASS | 126 discovered, 122 passed, 4 optional cases skipped |

The same 4 optional benchmark cases passed in a separate NumPy environment for
each of the five revisions. These reruns did not share one time. The 08:28 UTC
recheck was on `b64559ef`.

### GPU commands

All five revisions passed both single-device AGENTS commands on assigned GPU 0
(Blackwell) with CR-06 included and zero failures. These results make no
cross-device claim.

| Command or lane | Status | Result |
| --- | --- | --- |
| `cargo test -p fd-cuda --locked --offline -- --include-ignored --test-threads=1` | PASS | 238 passed on each revision |
| `cargo test -p fd-cli --test dock_real_pdb --test screen_cli --locked --offline -- --ignored --test-threads=1 --skip live_two_device_screen_preserves_task_identity` | PASS | 20 passed on each revision |
| CR-06 on RTX 4070 Ti SUPER | BLOCKED | Unresolved |
| `cargo test -p fd-cli --test screen_cli --locked --offline -- live_two_device_screen_preserves_task_identity --ignored --test-threads=1` | BLOCKED | No new multi-device run |

Earlier two-GPU static-shard evidence keeps its own source revision and scope.
[2026-12-10 report](../../../benchmarks/results/multigpu_validation_2026-12-10/RESULTS.md)

### Integration order and limits

The operative order is to HOLD #237 until #209 has landed as its producer. This
rule overrides the historical wave table, which keeps #237 in wave 1 and #209 in
wave 3.

Wave 0 published no software release and makes no speed claim. It did merge
GitHub PRs, including #254 and #281. Specification PRs earn
no implementation credit.

## Wave 1 main evidence, 2026-12-13

The coordinating session supplied these records. Eight PRs merged and none was
closed as superseded. Current main was merged into each PR branch without force,
which preserved ancestry and rewrote no PR branch history. No branch was rebased.
Each PR had an independent review and fully green results at acceptance. Every
candidate tree matched its merged tree.

### Merged revisions

Times are UTC on 2026-12-13.

| PR | Branch | Original tip | Checked head | Merged main | Merged at |
| --- | --- | --- | --- | --- | --- |
| #280 | `fix/status-capability-evidence-drift` | `a09ae99e03` | `3e16d1b58d` | `76159d80c5` | 10:46:10 |
| #272 | `fix/pose-geometry-reference-validation` | `345d333122` | `143345db9d` | `81e9debf79` | 11:03:28 |
| #215 | `test/cr06-cooperative-gate-diagnostics` | `41f42b6afc` | `3e536b8f06` | `913dd977d8` | 11:21:35 |
| #267 | `feat/bounded-receptor-ligand-contact` | `eb4c767616` | `770dc233aa` | `e452939999` | 11:39:01 |
| #228 | `feat/heavy-atom-contact-fingerprint` | `a19f65d746` | `933599f929` | `4e34219fd1` | 11:56:33 |
| #239 | `feat/cpu-mc-search-evaluation-budget` | `b05b790619` | `1459c77ec2` | `d6f15188d9` | 12:14:10 |
| #235 | `feat/partial-auto-ragged-screen` | `916fc4833e` | `6e36206868` | `d6b427c947` | 12:37:50 |
| #218 | `feat/canonical-single-dock-tsv` | `ce52a1243c` | `4c37a840bb` | `1c72538086` | 13:10:08 |

### Counts and CI runs

Counts read before → after. Single-device counts are `fd-cuda` + `fd-cli`.

| PR | Workspace passed | Single-device passed | Main CI run | PR CI run |
| --- | --- | --- | --- | --- |
| #280 | 1238 → 1239 | 238 + 20 → 238 + 20 | 49100033761 | 49097917536 |
| #272 | 1239 → 1243 | 238 + 20 → 238 + 20 | 49101603975 | 49100108051 |
| #215 | 1243 → 1244 | 238 + 20 → 239 + 20 | 49103306711 | 49101663192 |
| #267 | 1244 → 1250 | 239 + 20 → 239 + 20 | 49104922784 | 49103369463 |
| #228 | 1250 → 1255 | 239 + 20 → 239 + 20 | 49106533585 | 49104979570 |
| #239 | 1255 → 1258 | 239 + 20 → 239 + 20 | 49108187657 | 49106595682 |
| #235 | 1258 → 1259 | 239 + 20 → 239 + 20 | 49110465269 | 49108253137 |
| #218 | 1259 → 1273 | 239 + 20 → 239 + 20 | 49113625937 | 49112003511 |

### Checks

All eight candidates and all eight merged revisions passed every pinned Rust
1.85.1 command in the [Wave 0 CPU commands](#cpu-commands), including help, and
both single-device commands in the [Wave 0 GPU commands](#gpu-commands). There
were zero failures. Workspace ignored tests stayed at 104 and the FD-009 example
had 3 passed separately. Python `py_compile` passed and the tools suite had 45
passed. The benchmark suite discovered 126 with 122 passed and 4 optional skips,
and each rerun of those 4 passed with NumPy. Every main reference run passed 17
steps.

The GPU was assigned GPU 0 (Blackwell). CR-06 passed on this device only. CR-06
on RTX 4070 Ti SUPER and a new multi-GPU run remain BLOCKED. The status output
also records an earlier failed CR-06 check on that device as unresolved. No PTX
or kernel changed.

### Scoped run evidence

These results apply to the named inputs only.

- #239. Prepared 3ptb CPU debug and release runs without a budget matched the
  #228 baseline on identity, 2041 evaluations and the TSV, SDF and PDBQT bytes.
  Release runs with an absent quota and quotas of 4, 40 and 1000 spent 2041, 4,
  36 and 986 evaluations. The quota 40 case also spent 4 direct rescore
  evaluations, counted separately.
  [WS04](../../workstreams/04-search-effort-accounting.md)
- #235. The measured packing example is in
  [WS05](../../workstreams/05-resident-heterogeneous-gpu.md#scoped-integration-check-on-gpu-0).
- #218. A release fixture exported two ranks and a `--top-k 1` file, rejected an
  overwrite and rejected the unsupported `.sdf` output.

No broad benchmark or hardware claim follows.

### Capabilities and limits

The merges add the status evidence correction (#280), finite geometry reference
validation (#272) and CR-06 diagnostics (#215). Bounded contact (#267) and the
heavy-atom contact fingerprint (#228) are library capabilities. The merges also
add TSV export of validated one-chunk `dock` datasets (#218). At this snapshot,
the CLI producer was single-seed, `top-k` applied per task, and there was no
screen, SDF or PDBQT export of canonical datasets.

`--search-evaluation-budget` (#239) applies to single-pair, single-seed CPU
Vina/Vinardo MC `dock` only. The quota limits search work, direct work is counted
separately and the flag rejects `--parquet-dir`.

Partial automatic ragged packing (#235) applies to single-device CUDA `screen`
with host-controlled MC and the default local solver. It packs an eligible mixed
subset only when the planned group count drops.

No scoring or search default changed. There is no overall throughput, physical
validation, Rust upgrade or release claim.

### Open items at this snapshot

- #237 is explicitly held until its producer #209 lands.
- At 13:10:08 UTC, after #218, 76 PRs were open, made up of 56 implementation PRs
  and 20 documentation PRs.
- #217 is held because the #273 child branch cancelled a push on the same commit,
  although the push and PR jobs of #217 passed. A test ownership issue for
  temporary files also remains.
- The earlier formatting failure of #211 is fixed on `fac43ba8`. Policy and
  conflict work were pending.
- Main later verified that all eight integrated Wave 1 remote branch heads were
  retired by 13:21:36 UTC on 2026-12-13.
- The #214 consolidation changes documents only. This record claims no #214 merge
  and no closure of #186–#192.

The full gate and scope rules recorded above stay in force.

## Wave 2 main evidence, 2026-12-13

### End-of-wave main evidence at 19:50:46 UTC

This is the historical end-of-Wave-2 record. Times are UTC on 2026-12-13. The counts describe
the state at this point and are not the current tip.

**Scope.** Wave 2 had merged six PRs at 19:50:46 UTC, in the order #217, #273, #221, #240, #266
and #211. None was closed as superseded in this wave. 50 implementation PRs were open after #211.
#237 stayed held until its producer #209 lands.

**#211 merge.**

| PR | Branch | Original tip | Checked head | Merged main | Merged at |
| --- | --- | --- | --- | --- | --- |
| #211 | `feat/screen-resident-wide-preset` | `fac43ba8d7` | `56f372506b` | `c2ff54cbf4` | 19:31:27 |

The branch was reconciled with `eb1022badb` by an ordinary ancestry-preserving merge. The merge
commit `c2ff54cbf4` has parents `eb1022badb` and `56f372506b`. Its tree and the checked head tree
are both `14b5ba2637`. No rebase or force push was used.

**Counts and CI runs.** Historical counts, read before → after. Workspace counts exclude the 3
FD-009 example tests. Single-device counts are `fd-cuda` + `fd-cli`.

| PR | Workspace passed | Single-device passed | Main CI run | PR CI run |
| --- | --- | --- | --- | --- |
| #211 | 1338 → 1342 | 239 + 20 → 239 + 20 | 49153744986 | 49151016488 |

Push runs `49151012659` and `49151012682` also passed. Main run `49153744986` passed at
19:50:46 UTC.

**Checks.** The pinned Rust 1.85.1 [CPU commands](#cpu-commands), the Python gates and both
single-device [GPU commands](#gpu-commands) passed for the candidate and the merged main, with zero
failures.

| Lane | Status | Result |
| --- | --- | --- |
| Workspace tests | PASS | 1342 passed, 104 ignored |
| FD-009 example | PASS | 3 tests passed |
| Python tools suite | PASS | 45 passed |
| Benchmark suite | PASS | 122 passed, 4 optional skips. Those 4 passed separately with NumPy |
| `fd-cuda` and `fd-cli` on assigned GPU 0 (Blackwell) | PASS | 239 and 20 passed, CR-06 included |
| CR-06 on RTX 4070 Ti SUPER | BLOCKED | Unresolved |
| Multi-GPU rerun | BLOCKED | Not run |

**Scope and limits.**

- `screen --policy-preset resident-wide@1` requires `--backend cuda`, independent MC and Vina or
  Vinardo. It uses 256 implicit chains. Explicit flags override the preset, and the preset is part
  of the replay identity.
- `opt00` stays pinned up to 256 ligand DOF. A larger ligand needs an explicit `--optimizer opt01`.
- No default changed. Canonical `fd-result-v1` stays opt-in with `--result-schema v1`, and preview
  stays the default.
- This record adds no new targeted fixture runs. The 18:31 observations on `cfbbe58a` keep their
  limits and claim no runtime parity or speedup.
- No claim about release, throughput, qualification of a Rust upgrade, general GPU support or PB2.

The sections below record the 18:31 UTC snapshot. They are kept as history.

The coordinating session supplied these records. The snapshot was taken at 2026-12-13 18:31 UTC,
after the #266 post-merge run, with 51 implementation PRs open. Five PRs
merged in the order #217, #273, #221, #240 and #266, and none was closed as superseded. Current
main was merged into each PR branch. PR heads advanced by normal forward commits, with no force
push or rebase. The #266 candidate passed all gates, including GitHub checks and independent
review, and its tree `e4340c21` equals the merged tree. Its post-merge CPU, Python and GPU
results matched the candidate.

### Merged revisions

Times are UTC on 2026-12-13.

| PR | Branch | Original tip | Checked head | Merged main | Merged at |
| --- | --- | --- | --- | --- | --- |
| #217 | `fix/shared-direct-finalization` | `37cd5fd482` | `c6ad25c679` | `7962e7fb00` | 14:41:00 |
| #273 | `fix/finalizer-post-geometry-contract` | `84eef3838c` | `882d837639` | `4ee60c1a9b` | 15:14:23 |
| #221 | `feat/canonical-cpu-multiseed` | `42102d2f05` | `0c8223684f` | `936fb4cb20` | 16:14:22 |
| #240 | `feat/canonical-cpu-screen-v1` | `0e6c3e75ac` | `7b89ba567b` | `6fc83f5f4a` | 16:51:50 |
| #266 | `feat/canonical-screen-seal-replay` | `75674a718d` | `8c44ead5bd` | `eb1022badb` | 18:17:26 |

### Counts and CI runs

Counts read before → after. Workspace counts exclude the 3 FD-009 example tests. Single-device
counts are `fd-cuda` + `fd-cli`. The #266 after values come from its candidate, and
its post-merge results matched them.

| PR | Workspace passed | Single-device passed | Main CI run | PR CI run |
| --- | --- | --- | --- | --- |
| #217 | 1273 → 1280 | 239 + 20 → 239 + 20 | 49122937080 | 49121115862 |
| #273 | 1280 → 1281 | 239 + 20 → 239 + 20 | 49126416270 | 49123189975 |
| #221 | 1281 → 1292 | 239 + 20 → 239 + 20 | 49132743129 | 49128278727 |
| #240 | 1292 → 1311 | 239 + 20 → 239 + 20 | 49136745827 | 49134570415 |
| #266 | 1311 → 1338 | 239 + 20 → 239 + 20 | 49145850817 | 49143133613 |

The #266 post-merge main CI run `49145850817` succeeded at 18:31:24 UTC.

### Checks

The candidate and merged revisions of #217, #273, #221, #240 and #266 passed
the pinned Rust 1.85.1 [Wave 0 CPU commands](#cpu-commands), including `status` and `--help`,
and both single-device [Wave 0 GPU commands](#gpu-commands). The #266 post-merge CPU, Python and
GPU results matched its candidate, including the separate run of 4 NumPy tests.

| Lane | Status | Result |
| --- | --- | --- |
| Workspace tests | PASS | Counts above, 104 ignored throughout |
| FD-009 example | PASS | 3 tests passed |
| Python tools suite | PASS | 45 passed |
| Benchmark suite | PASS | 126 discovered, 122 passed, 4 optional skips. Those 4 passed separately with NumPy |
| `fd-cuda` and `fd-cli` on assigned GPU 0 (Blackwell) | PASS | 239 and 20 passed, CR-06 included |
| CR-06 on RTX 4070 Ti SUPER | BLOCKED | Unresolved |
| Multi-GPU rerun | BLOCKED | Not run |

There were zero failures and no kernel or PTX changes.

### Scoped run evidence

These results apply to the named inputs only.

- #217 and #273 share direct finalization. The geometry check runs only after a performed
  refinement. `dock --refine-direct none` has no final geometry check, as `status` and
  [result-dataset.md](../../result-dataset.md) state.
- #221 adds CPU independent MC multi-seed `dock` with canonical results. It uses
  `--result-schema v1` with `--seeds` or `--num-seeds`, and `--refine-direct none`
  or `rescore`. Ranks stay per task.
- #240 adds an unsharded CPU Vina or Vinardo independent MC `screen` with canonical
  results. It requires an explicit `--refine-direct rescore`, and it rejects
  `--refine-scoring` and `--refine-top-k`.
- #266 adds sealed canonical screen journal resume with `--resume --result-schema v1`.
  Crash tests use named `FD_TEST_SCREEN_JOURNAL_CRASH` checkpoints. They do not cover
  arbitrary-instruction kills, mid-syscall termination or storage faults.

### #211 included candidate, not merged

At the 2026-12-13 18:31 UTC snapshot, #211 was the included candidate. This record claims no merge, promotion or new
performance data. Its earlier CI failed formatting, fixed on `fac43ba8`. Merging current main kept
both the automatic budget policy and `canonical_results`, and no default changes.

- Scope. #211 adds the preset to `screen`, as `dock` already accepted it. `screen --policy-preset
  resident-wide@1` requires `--backend cuda`, independent MC and
  Vina or Vinardo. It uses 256 implicit chains. Explicit flags override the preset, and the
  preset is part of the replay identity.
- Optimizer. `opt00` stays pinned up to 256 ligand DOF. A ligand above that needs an explicit
  `--optimizer opt01`.
- Pre-merge observations from a local regression on `cfbbe58a`, which is not a GitHub commit. With Rust 1.85.1 the
  workspace had 1342 tests passed and 104 ignored, and the FD-009 example passed 3 tests. `fmt`,
  Clippy, the release build, `status`, `--help` and 45 Python tools tests passed. The benchmark
  suite discovered 126 tests, with 122 passed and 4 skipped.
- Pre-merge observations from a targeted check on assigned GPU 0, separate from the per-merge
  lanes, on `cfbbe58a`. It used
  fixed prepared fixtures `3ptb` (seed 42) and `1stp` (seed 43), CUDA Vina `opt00`,
  `resident-wide@1`, five modes and spacing 0.5.
  - A single `3ptb` `dock` and a one-task `screen` at width 1 gave the same top-five candidate IDs,
    chain and proposal IDs, reported score text and effort. Resume verified that finalized
    one-task journal with its four artifacts unchanged.
  - A mixed two-task `screen` at `--max-inflight 1` and `2` changed packed tasks from 0 to 2 in one
    packed launch. Top-five candidate and reported score columns and effort matched across widths.
  - The mixed width 2 run also matched one with `--resident-mc --optimizer opt00
    --exhaustiveness 256 --mc-steps 30 --local-evals 128`.
  - For `3ptb` and `1stp`, 252 of 256 chains initialized and 7560 of 7680 proposals ran for each,
    with 980675 and 980865 total evaluations respectively.
- Limits. The record does not claim that all chains completed or converged. It claims no runtime
  parity or speedup outside these fixtures and no GPU canonical result.

### Capabilities and limits

- Canonical `fd-result-v1` is opt-in on Linux with `--result-schema v1`, which requires
  `--parquet-dir`. Preview remains the default.
- Wave 2 added CPU independent MC multi-seed `dock` (#221), unsharded CPU Vina or Vinardo
  `screen` with explicit rescore (#240) and sealed screen resume (#266). CUDA, LGA, CSA and
  non-MC search remain outside canonical multi-seed `dock` and `screen`, as do screen shards.
  Minimize and Ferrum refinement are outside v1.
- `inspect-results` and `validate-results` read canonical `dock` and `screen` datasets. Canonical
  screen datasets cannot be exported, and canonical `dock` export stays one-chunk TSV (#218).
- This record supports no claim about scientific validation, throughput, a Rust upgrade, broad
  GPU support, release readiness or PB2.

### Open items at this snapshot

- 51 implementation PRs were open after #266.
- #237 stayed held until its producer #209 lands.
- #211 was the included candidate at this snapshot and was not merged.
- #214, a documentation-only merge (`a2c8b6a0d3`), preserved all handoffs and follow-ups. Docs-only
  PRs #186–192, #212–213, #274–279 and #282–285 (19 PRs) were closed.

## Wave 3 main evidence, 2026-12-14

This is a dated checkpoint. It is complete through main `59d571c6c45c385bae814391a60e2260df4f22ad`
(tree `634f03a7d5`) and ends at 2026-12-14T02:37:13Z. All times are UTC. The counts describe the
state at this checkpoint.

**Scope.** The coordinating session supplied these records. Wave 3 merged 13 PRs on top of the #211
baseline `c2ff54cbf4`, which had 1342 workspace tests passed. None was closed as superseded. Each
head was brought up to date by merging current main into it, with ancestry preserved. No force push
or history rewrite was used.

- #194 started behind main and was reconciled in the same way. Its reconciled head `2ba9bf5b70`
  carries exactly the delta of its original tip `338fcb7329`.
- #237, held since Wave 1, merged after its producer #209.
- 37 PRs were open at the checkpoint.

**Merged revisions and counts.** Workspace counts exclude the 3 FD-009 example tests. The benchmark
column is the total including 4 optional skips, so 126 means 122 passed and 4 skipped. Merge times
are the supplied GitHub merge times.

| PR | Branch | Original tip | Verified head | Merged main | Workspace passed | Benchmark tests incl. 4 skips | Main CI run | Merged at |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| #216 | `refactor/shared-fp64-bonded-analytics` | `08e3210eec` | `addc274850` | `526a86f851` | 1348 | 126 | 49156437938 | 2026-12-13T19:57:10Z |
| #229 | `refactor/shared-fp64-torsion-planarity` | `7cea7be782` | `933de339cc` | `a002220a8e` | 1354 | 126 | 49159143544 | 2026-12-13T20:22:18Z |
| #231 | `feat/cartesian-fixed-atom-opt00` | `a6f28739b0` | `0cafe9415a` | `c415b61af7` | 1360 | 126 | 49161991153 | 2026-12-13T20:48:58Z |
| #250 | `feat/native-conformer-relative-geometry-energy` | `3f9f8ca529` | `3a314e3910` | `06eecd1209` | 1363 | 126 | 49164631935 | 2026-12-13T21:13:34Z |
| #258 | `feat/joint-fp64-two-sidechains` | `fff10e0fe1` | `1669562489` | `8b4ff4d947` | 1367 | 126 | 49167372527 | 2026-12-13T21:39:03Z |
| #224 | `fix/joint-refinement-rejected-work` | `230fe102c1` | `a3ed04f09c` | `616cc7190e` | 1368 | 126 | 49169967032 | 2026-12-13T22:03:46Z |
| #220 | `feat/bounded-receptor-cavities` | `f88b93b5a0` | `384b009329` | `c709137da9` | 1379 | 126 | 49172409182 | 2026-12-13T22:26:24Z |
| #225 | `feat/auto-pocket-cpu-routing` | `bd2f3eb7a9` | `fa869c12e3` | `d31553a045` | 1385 | 126 | 49175982253 | 2026-12-13T23:00:38Z |
| #209 | `fix/pb-v2-validity-and-provenance` | `96c93a3bf9` | `b00448da8c` | `cdb79274a3` | 1385 | 168 | 49178857420 | 2026-12-13T23:27:50Z |
| #237 | `feat/pb2-paired-receipt-analysis` | `8fab9a4440` | `5a10b7b5ec` | `e7d4bc596c` | 1385 | 193 | 49181491175 | 2026-12-13T23:53:47Z |
| #238 | `feat/pb2-failure-engine-effort` | `17fd26a322` | `82246c11d3` | `6aa3c09086` | 1385 | 204 | 49187429638 | 2026-12-14T00:48:10Z |
| #242 | `feat/pb2-durable-journal-resume` | `1ba7a46986` | `fc3c0608ed` | `2d6f496846` | 1385 | 262 | 49192494535 | 2026-12-14T01:33:31Z |
| #194 | `feat/steric-cooperative-v1` | `338fcb7329` | `2ba9bf5b70` | `59d571c6c4` | 1387 | 262 | 49197048843 | 2026-12-14T02:14:25Z |

Local git at the checkpoint shows each merged main with the previous main and the verified head as
its parents, the original tip as an ancestor of the verified head, and the merge tree equal to the
verified head tree.

**Checks.** The coordinating session reported that each updated head and its identical merge tree
passed the gates below with zero failures. GitHub pre-PR, push and main checks passed.

| Lane | Status | Result |
| --- | --- | --- |
| `cargo fmt` and Clippy | PASS | [CPU command list](#cpu-commands) |
| Workspace tests | PASS | Counts above, 104 ignored throughout |
| FD-009 example | PASS | 3 tests passed, run separately |
| Release build, `status` and `--help` | PASS | Passed |
| `py_compile` and Python tools suite | PASS | 45 passed |
| Benchmark suite | PASS | Counts above include 4 optional skips. Those 4 passed separately with NumPy |
| Single-device `fd-cuda` and `fd-cli` | PASS | 239 and 20 passed, CR-06 regression included |
| CR-06 reproduction on RTX 4070 Ti SUPER | BLOCKED | Unresolved |
| Multi-device run | BLOCKED | Blocked |

**Capabilities and limits.**

- FP64 shared bonded, torsion and planarity analytics (#216, #229), fixed-atom `opt00` (#231), the
  conformer-relative `GeometryModel` (#250) and the FP64 two-sidechain joint oracle (#258) are
  library code. The one-sidechain CLI records rejected work (#224).
- CPU Vina automatic pockets are explicit (#225). `steric-cooperative-v1` is a CPU library
  reference only (#194). `opt00` stays the default.
- PB2 validity and provenance (#209), paired receipt analysis (#237), failure and engine effort
  (#238) and opt-in durable journal resume (#242) landed. The journal failure boundaries
  are in the [PB2 runner README](../../../benchmarks/posebusters_v2/README.md#opt-in-durable-resume).
- No default changed. This record makes no claim about performance, GPU portability, all PB2
  targets, real corpus validation, a Rust upgrade or release.

**Open items at this checkpoint.**

- 37 PRs were open.
- #263 is held as a draft for unchecked indexing and stale WS20 text. This record claims no
  two-group CLI capability from it.
- CR-06 reproduction on RTX 4070 Ti SUPER and the multi-device run remain BLOCKED.

## Wave 4 main evidence, 2026-12-14

This is a dated checkpoint. It is complete through accepted main `acd814a6` (#270), merged at
2026-12-14T13:24:32Z, with all checks finished by 2026-12-14T13:33:35Z. All times are UTC. The
coordinating session verified the counts below on main. The Wave 3 record above stays as history.

**Scope.** Wave 4 merged 26 PRs on top of the Wave 3 main `59d571c6c4`. Each prepared head was
reconciled with current main by an ordinary merge where needed. #286 needed none, so its original
tip and prepared head are the same. No force push or rebase was used.
[#234](https://github.com/eightmm/FerrumDock/pull/234) was closed as superseded by
[#245](https://github.com/eightmm/FerrumDock/pull/245) and
[#269](https://github.com/eightmm/FerrumDock/pull/269). Its original 25 tests are retained among 67
and it is not counted as merged. A later candidate update to the CLI `status` and `--help` text is
the next pending step and is not part of #270.

**Merged revisions and counts.** Original tip, prepared head and merged main are separate columns.
Workspace counts are passed tests with Rust 1.85.1 locked offline, with 104 ignored at every merge.
They exclude the 3 FD-009 optimizer example tests, which passed separately at every merge. Benchmark
totals include 4 environment skips. The GPU column is the single-device test count. PR check runs
list every pre-merge run.

| PR | Branch | Original tip | Prepared head | Merged main | Workspace passed | Benchmark tests incl. 4 skips | Single-device GPU | PR check runs | Main check run | Merged at |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| #210 | `fix/native-prep-cache-build-identity` | `7094ffe6` | `6003c7a7` | `3351033f` | 1387 → 1394 | 262 → 263 | 259 | 49207167567, 49207167596 | 49209882938 | 2026-12-14T04:06:06Z |
| #208 | `feat/ws29-native-ligand-sdf-p-cn` | `eecb342d` | `b3961be5` | `0598e209` | 1394 → 1400 | 263 → 263 | 259 | 49210310786 | 49217613717 | 2026-12-14T05:12:09Z |
| #286 | `ci/reduce-test-runtime-and-duplicate-runs` | `0e999eb9` | `0e999eb9` | `827712c7` | 1400 → 1400 | 263 → 263 | 259 | 49219801450, 49219801470, 49219801482 | 49221526952 | 2026-12-14T05:43:09Z |
| #241 | `feat/native-v2000-observed-carbon-stereo` | `6699d45b` | `4c4f6bea` | `ac9ed31c` | 1400 → 1406 | 263 → 263 | 259 | 49221679599 | 49223462916 | 2026-12-14T05:58:50Z |
| #207 | `feat/ws29-native-receptor-disulfides-and-distant-box` | `f9253afd` | `0d6070c9` | `7c0aecd5` | 1406 → 1409 | 263 → 263 | 259 | 49223987666 | 49225678337 | 2026-12-14T06:16:16Z |
| #227 | `feat/native-receptor-fixed-divalent-ions` | `d3a0c3a1` | `dd1f9b09` | `6fbdbfcf` | 1409 → 1417 | 263 → 263 | 259 | 49226175279 | 49227993107 | 2026-12-14T06:33:43Z |
| #251 | `fix/native-simple-ring-stereo-equivalence` | `c4e32fd1` | `e2be40a4` | `8e803162` | 1417 → 1421 | 263 → 263 | 259 | 49228225596 | 49231269698 | 2026-12-14T06:58:10Z |
| #232 | `feat/typed-native-pdb-receptor` | `babdff15` | `301b6c33` | `99555bdc` | 1421 → 1429 | 263 → 263 | 259 | 49231605360 | 49233412977 | 2026-12-14T07:13:34Z |
| #244 | `feat/native-fixed-edo-gol-receptor` | `4a57f414` | `c4014b66` | `895075e5` | 1429 → 1446 | 263 → 263 | 259 | 49233692545 | 49235896772 | 2026-12-14T07:31:07Z |
| #248 | `feat/native-observed-solvent-hydrogens` | `f5b8ad5a` | `1f9cb2e2` | `af1df8d9` | 1446 → 1456 | 263 → 263 | 259 | 49236203417 | 49238361294 | 2026-12-14T07:48:22Z |
| #245 | `feat/native-prep-observed-stereo-retained-solvent` | `fecd2aee` | `50c3e0fa` | `b6e4869a` | 1456 → 1459 | 263 → 293 | 259 | 49239912269, 49239912114 | 49243858033 | 2026-12-14T08:24:40Z |
| #252 | `feat/native-fixed-sulfate-receptor` | `a891e49c` | `7344e955` | `d0a94476` | 1459 → 1466 | 293 → 293 | 259 | 49245339410 | 49253214743 | 2026-12-14T09:21:02Z |
| #249 | `feat/pb2-native-receptor-omission-receipts` | `081041c4` | `1dee5cf0` | `0e516c90` | 1466 → 1466 | 293 → 298 | 259 | 49253450259, 49253450184 | 49255937541 | 2026-12-14T09:36:16Z |
| #256 | `feat/native-fixed-dmso-receptor` | `efd2d2d8` | `15569586` | `781c8062` | 1466 → 1475 | 298 → 298 | 259 | 49256373011 | 49258615556 | 2026-12-14T09:51:13Z |
| #255 | `feat/pb2-strict-native-sulfate-preparation` | `2bbb99b0` | `482ccbed` | `b17a9cc8` | 1475 → 1479 | 298 → 309 | 259 | 49259274072, 49259274039 | 49261584951 | 2026-12-14T10:07:40Z |
| #257 | `feat/pb2-native-fixed-dms-preparation` | `6cecdda7` | `094ab68a` | `16939363` | 1479 → 1482 | 309 → 316 | 259 | 49262024731, 49262024698 | 49264333459 | 2026-12-14T10:23:03Z |
| #259 | `feat/native-fixed-gol-hydroxyl` | `ee0ce669` | `453fdff6` | `81de2443` | 1482 → 1491 | 316 → 316 | 259 | 49264879130 | 49266922633 | 2026-12-14T10:37:39Z |
| #260 | `feat/native-fixed-peg-receptor` | `e1a1adf1` | `44cc775d` | `2e3d2566` | 1491 → 1499 | 316 → 316 | 259 | 49267197591 | 49269501320 | 2026-12-14T10:52:25Z |
| #261 | `feat/native-observed-phosphorus-stereo` | `8ec2a389` | `5773b6ea` | `716c8334` | 1499 → 1503 | 316 → 316 | 259 | 49270144279 | 49272185183 | 2026-12-14T11:07:50Z |
| #268 | `feat/native-composed-cofactor-phosphorus` | `70d725c6` | `de38f6b8` | `2510e85a` | 1503 → 1520 | 316 → 316 | 259 | 49274185042 | 49276501182 | 2026-12-14T11:32:17Z |
| #271 | `feat/native-terminal-nitro-stereo` | `91077902` | `657c554b` | `15b0aab0` | 1520 → 1522 | 316 → 316 | 259 | 49276625927 | 49279197346 | 2026-12-14T11:48:09Z |
| #236 | `feat/pb2-prep-stage-audit` | `d04795a3` | `81624bdd` | `281ca115` | 1522 → 1522 | 316 → 341 | 259 | 49280106774, 49280106174 | 49282383764 | 2026-12-14T12:06:46Z |
| #264 | `feat/pb2-independent-preparation-evidence` | `3944856a` | `0960d707` | `b82cbf96` | 1522 → 1522 | 341 → 358 | 259 | 49283893675, 49283893890 | 49286711672 | 2026-12-14T12:30:51Z |
| #269 | `feat/pb2-native-composed-receipts` | `2323a421` | `5d078bcd` | `7ceeac7b` | 1522 → 1522 | 358 → 376 | 259 | 49287134715, 49287134687 | 49289514399 | 2026-12-14T12:46:36Z |
| #265 | `feat/check-prepared-receptor-geometry` | `53fdc470` | `ed89c195` | `29e6145f` | 1522 → 1531 | 376 → 376 | 259 | 49290959508 | 49293463510 | 2026-12-14T13:08:08Z |
| #270 | `feat/audit-distant-pdb-spectator-cleanup` | `30eea23d` | `333aa626` | `acd814a6` | 1531 → 1541 | 376 → 376 | 259 | 49294128198 | 49296577167 | 2026-12-14T13:24:32Z |

Local git at `acd814a6` shows each merged main with the previous main as first parent and the
prepared head as second parent. Each original tip is an ancestor of its prepared head, and each
merge tree equals its prepared head tree.

**Checks.** Every merge ran the exact [CPU commands](#cpu-commands) and
[GPU commands](#gpu-commands) recorded in Wave 0, on the prepared head before merge and on merged
main after merge.

| Lane | Pre-merge | Post-merge | Result |
| --- | --- | --- | --- |
| `cargo fmt` and Clippy `-D warnings` on all targets | PASS | PASS | Zero failures |
| Workspace tests | PASS | PASS | 1387 → 1541 passed, 104 ignored throughout |
| FD-009 optimizer example | PASS | PASS | 3 passed at every merge |
| Release `fd-cli` build, `status` and `--help` | PASS | PASS | Passed |
| `py_compile` and Python tools suite | PASS | PASS | 45 passed |
| Benchmark suite | PASS | PASS | 262 → 376 including 4 environment skips. Those 4 were rerun individually in a NumPy environment and passed |
| Both single-device lanes, CUDA ignored tests included | PASS | PASS | 259 passed at every merge |
| Hosted GitHub CI | PASS | PASS | PR and main runs in the table above |
| CR-06 reproduction on RTX 4070 Ti SUPER | BLOCKED | BLOCKED | Not counted |
| Two-device integration test | BLOCKED | BLOCKED | Not run and not counted |

- The #245 CR-07 timing issue appeared under contention and passed on an isolated rerun.
- CPU CI alone is insufficient for GPU claims. The GPU counts come from the single-device lanes.
- #286 is an interim CI improvement. Its timing evidence stays limited to the pre-change hosted
  observations and the single local CPU comparison in the
  [CI matrix](../../../PROJECT.md#ci-and-verification-matrix). It makes no post-change hosted timing
  claim.

**PB2 preparation on #270.** This is raw PB2 preparation only, run on CPU at `acd814a6` over 308
IDs. It is not docking success.

| Mode | Identity | Ligand | Receptor | All stages | Accepted rows with ions | Ions |
| --- | --- | --- | --- | --- | --- | --- |
| Strict | 303 | 276 | 49 | 44/308 | 10 | 27 |
| Opt-in selected omission | 303 | 276 | 56 | 51/308 | 12 | 30 |

Five aggregate ion metadata fields are missing in each of those 22 rows, although the actual
preparation retained them. A follow-up is pending.

**Capabilities and limits.**

- No default changed except the approved PB2 `--native-prep` change. It now rejects hetero records
  by default and accepts them only through explicit bounded policies.
- Spectator cleanup remains disabled. The public P rejection stays. Typed `Reject` comes before
  altloc handling. Bidirectional CONECT applies only when omitting with records. Explicit
  preservation is unchanged.
- This record makes no claim of AD4 compatibility, metal qualification, docking success,
  performance, GPU portability, real corpus validation, a Rust upgrade or release.

**Open items at this checkpoint.**

- 10 implementation drafts were open as of this snapshot. They are #222, #223, #226, #233, #243,
  #246, #247, #253, #262 and #263.
- #263 is blocked by an unchecked index panic in `single_chi_groups`. The other 9 are deferred to
  Wave 5. This record makes no update for their unmerged Rust changes.
- The candidate CLI `status` and `--help` update is pending and is not credited to #270.
- CR-06 reproduction on RTX 4070 Ti SUPER and the two-device integration test remain BLOCKED.

## Post-Wave 4 main evidence, 2026-12-14

This is a dated checkpoint. It is complete through main
`fb1cb16de8199baf860ae51494c740e492c58052` (#298), merged at 2026-12-14T21:54:08Z. Its reference
run was updated at 2026-12-14T22:00:27Z. All times are UTC. The Wave 4 record above stays as
history.

**Scope.** After the Wave 4 checkpoint `acd814a6` (#270), main took the 21 merges below in this
order. They are not all implementation features. #287 is the Wave 4 documentation and status
follow-up. #288, #292, #294, #295, #297 and #298 change test work, test fixtures or host test
settings, and #296 shares host SHA-256 code. #289 retires FerrumScore, #290 moves the host pin, #291 refreshes host checks and the CLI status text,
and #293 repairs PB2 aggregate metadata. The nine Wave 5 features #223, #226, #222, #233, #247,
#243, #246, #253 and #262 landed in that sequence. #243 includes the early checked five-argument
member rederivation. Prepared heads were reconciled with main by ordinary merges where needed. No
force push or history rewrite was used.

**Merged revisions and counts.** Rust counts are locked offline workspace tests passed, before and
after each merge, with the ignored count after the merge. They exclude the 3 FD-009 optimizer
example tests, which passed separately at every merge. Benchmark totals include 4 environment
skips. The GPU column is the combined count of the two standard single-device lanes. Run lists
hold the hosted reference run and any path-filtered policy run. Merge times are GitHub merge
times. Host Rust was 1.85.1 through #289 and 1.100.1 from #290.

| PR | Branch | Original head | Final head | Merged main | Rust passed | Ignored | Benchmark tests incl. 4 skips | Single-device GPU | PR runs | Main runs | Merged at |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| #287 | `fix/wave4-capability-evidence` | `7892c333` | `7892c333` | `4722f1fe` | 1541 → 1541 | 104 | 376 → 376 | 259 → 259 | 49305644834 | 49308469317 | 2026-12-14T14:24:37Z |
| #288 | `perf/reuse-identical-test-work` | `cbe93e35` | `cbe93e35` | `ee610316` | 1541 → 1541 | 104 | 376 → 377 | 259 → 259 | 49311408652, 49311409080 | 49313604139, 49313604095 | 2026-12-14T14:49:07Z |
| #223 | `feat/prepared-native-conformer-ensemble` | `473b9ae1` | `aaccc94e` | `93e83493` | 1541 → 1544 | 104 | 377 → 377 | 259 → 259 | 49313922799 | 49316976425 | 2026-12-14T15:05:00Z |
| #226 | `feat/native-chemical-graph-identity` | `6afeb21b` | `5a1f6eae` | `23061c92` | 1544 → 1546 | 104 | 377 → 377 | 259 → 259 | 49317165279 | 49320083287 | 2026-12-14T15:19:12Z |
| #222 | `feat/typed-native-sdf-docking-graph` | `b00eb267` | `f8c42be2` | `33e41ce0` | 1546 → 1550 | 104 | 377 → 377 | 259 → 259 | 49320343498 | 49323134272 | 2026-12-14T15:33:11Z |
| #233 | `feat/typed-native-smiles-embedding` | `bdcb3c38` | `3325816c` | `2287c60c` | 1550 → 1552 | 104 | 377 → 377 | 259 → 259 | 49323648533 | 49326332991 | 2026-12-14T15:47:46Z |
| #247 | `feat/native-typed-conformer-ensemble` | `c5288418` | `4854f43e` | `f885ad51` | 1552 → 1557 | 104 | 377 → 377 | 259 → 259 | 49327048497 | 49329926267 | 2026-12-14T16:04:22Z |
| #243 | `feat/prepared-smiles-library-snapshot` | `f6896149` | `03f9bc69` | `b8fcca9b` | 1557 → 1589 | 104 | 377 → 377 | 259 → 259 | 49331460957 | 49333706186 | 2026-12-14T16:21:39Z |
| #246 | `refactor/prepared-library-checked-row-walk` | `d938ddb0` | `ef687103` | `d1b14e40` | 1589 → 1590 | 104 | 377 → 377 | 259 → 259 | 49333908263 | 49336778801 | 2026-12-14T16:35:41Z |
| #253 | `feat/bounded-parallel-smiles-library-preparation` | `04e7babe` | `d44d6803` | `d6e59bea` | 1590 → 1593 | 104 | 377 → 377 | 259 → 259 | 49337813849 | 49340120488 | 2026-12-14T16:51:00Z |
| #262 | `feat/typed-sharded-library-compatibility` | `747f045a` | `8a1653b6` | `8e974ef0` | 1593 → 1593 | 104 | 377 → 377 | 259 → 259 | 49340870227 | 49343437667 | 2026-12-14T17:06:35Z |
| #289 | `refactor/remove-ferrumscore` | `4d3078cb` | `4d3078cb` | `4989d167` | 1593 → 1518 | 86 | 377 → 374 | 259 → 222 | 49350133414, 49350133192 | 49352759454, 49352759488 | 2026-12-14T17:50:38Z |
| #290 | `chore/host-rust-1-100-1` | `5880b910` | `5880b910` | `b61a84ae` | 1518 → 1518 | 86 | 374 → 374 | 222 → 222 | 49356605585 | 49358259688 | 2026-12-14T18:17:07Z |
| #291 | `fix/host-checks-and-library-status` | `f16148d9` | `f16148d9` | `1fdf7b16` | 1518 → 1518 | 86 | 374 → 374 | 222 → 222 | 49361266243 | 49363405137 | 2026-12-14T18:42:04Z |
| #292 | `perf/reuse-test-fixtures-and-grid-tables` | `16a018ff` | `16a018ff` | `07ef8457` | 1518 → 1518 | 86 | 374 → 374 | 222 → 222 | 49366763757 | 49368344909 | 2026-12-14T19:06:09Z |
| #293 | `fix/pb2-validate-native-report-metadata` | `fea19888` | `fea19888` | `00b77a88` | 1518 → 1518 | 86 | 374 → 395 | 222 → 222 | 49371359734, 49371359747 | 49373467681, 49373467726 | 2026-12-14T19:30:51Z |
| #294 | `test/shared-cli-fixture-ownership` | `22107054` | `22107054` | `da129bc4` | 1518 → 1520 | 86 | 395 → 395 | 222 → 222 | 49377001895 | 49378762249 | 2026-12-14T19:57:01Z |
| #295 | `test/simplify-replay-and-scratch-fixtures` | `4f966eed` | `4f966eed` | `a0a26886` | 1520 → 1520 | 86 | 395 → 395 | 222 → 222 | 49382408837, 49382408802 | 49384198059, 49384197946 | 2026-12-14T20:23:34Z |
| #296 | `perf/share-host-sha256` | `3ddf5b9f` | `3ddf5b9f` | `da4aa4de` | 1520 → 1521 | 86 | 395 → 395 | 222 → 222 | 49388602228 | 49390063568 | 2026-12-14T20:52:41Z |
| #297 | `test/share-cli-process-assertions` | `359a6ca1` | `359a6ca1` | `4a930d71` | 1521 → 1521 | 86 | 395 → 395 | 222 → 222 | 49392641112 | 49394096604 | 2026-12-14T21:12:45Z |
| #298 | `perf/host-regression-test-profile` | `64e7b15f` | `64e7b15f` | `fb1cb16d` | 1521 → 1521 | 86 | 395 → 395 | 222 → 222 | 49400677864 | 49402344227 | 2026-12-14T21:54:08Z |

Local git at `fb1cb16d` shows each merged main with the previous main as first parent and the final
head as second parent. Each original head is an ancestor of its final head.

- The drop at #289 is the owner-directed full retirement of FerrumScore S0, S1 and S2 code across
  CPU, CUDA, CLI and kernels, together with its retired tests. Workspace tests went from 1593 to
  1518 passed and ignored tests from 104 to 86. The counts fell only for deleted behavior. The PR
  removed a net 20,445 Rust and Python lines, other file types excluded. 12 obsolete CLI
  selections across four commands are rejected, as rechecked on Rust 1.100.1. Historical records
  and attribution remain. Archived evidence supports no runtime claim.
- #294 added 2 Rust tests and #296 added 1, giving the current 1521. No ignored test was added and
  no coverage was cut.

**Checks.** Every merge ran the standard CPU gates from the [CPU commands](#cpu-commands) and the
two standard single-device commands from the [GPU commands](#gpu-commands) on the final head before
merge and on merged main after merge. The CR-06 and two-device checks listed there stay BLOCKED.
Counts are per revision and duplicate runs are not summed.

| Lane | Pre-merge | Post-merge | Result |
| --- | --- | --- | --- |
| `cargo fmt` and locked offline all-target Clippy `-D warnings` | PASS | PASS | Zero failures |
| Locked offline workspace tests | PASS | PASS | 1541 → 1521 passed, 0 failed. Ignored 104 through #262 and 86 from #289 |
| FD-009 optimizer example | PASS | PASS | 3 passed at every merge |
| `search_policy_bench` example at #298 | PASS | PASS | 14 passed, outside the workspace count |
| Release `fd-cli` build, `status` and `--help` | PASS | PASS | Passed |
| Python tools suite | PASS | PASS | 45 passed |
| Benchmark suite | PASS | PASS | 376 → 395 including 4 environment skips. Those 4 were rerun individually and passed |
| Both standard single-device lanes | PASS | PASS | 259 through #288 and the Wave 5 merges, 222 from #289 |
| 14 extra affected single-device tests at #294 | PASS | PASS | Outside the lane counts |
| Hosted GitHub CI | PASS | PASS | PR and main runs in the table above |
| CR-06 reproduction on RTX 4070 Ti SUPER | BLOCKED | BLOCKED | Not counted |
| Two-device integration test | BLOCKED | BLOCKED | Not run and not counted |

Unassigned device cases are not combined into these counts. CPU CI alone is insufficient for GPU
claims. Hosted job durations and local test-suite timings are recorded in the
[CI matrix](../../../PROJECT.md#ci-and-verification-matrix). They make no causal speedup claim.

**Host compiler and replay.** The pinned host Rust was 1.85.1 through #289 and is 1.100.1 from
#290, hosted Rust CI included. The device build stays isolated. A separate controlled observation
on the same source `6fbdbfc` ran 1stp with seed 42 twice per compiler. The two repeats matched
for each compiler, time excluded. Rust 1.85.1 gave 420627 evaluations and top candidate 3802.
Rust 1.100.1 gave 418209 evaluations and top candidate 3406. 49 of the first 80 matched cube-root
inputs differed by one or two ULP in output. No sole cause was established. Replay requires
matched compilers. This makes no claim of portable numerical or replay equivalence. No default
changed in this sequence.

**PB2 aggregate repair in #293.** A CPU preparation comparison over 308 inputs kept the same
identity, ligand, receptor and all-stage counts. Strict mode stayed at 303/276/49/44 and explicit
selected omission stayed at 303/276/56/51. The five ion metadata fields were restored for 10 rows
with 27 ions and 12 rows with 30 ions respectively. All 475 previous artifact hashes were
unchanged. This measures preparation only. It is not docking success and does not qualify metals.
No chemistry policy changed and no automatic cleanup or removal was added. This closes the
follow-up that the Wave 4 record lists as pending. The Wave 4 pending items and draft counts are
historical.

**Test and host code reductions.** #292 saved a net 121 lines across three files. #294 and #295
are test-only at net -488 and -318 lines. #296 shares five duplicated host SHA-256
implementations with no new dependency, at -267 implementation and +98 test lines, with byte and
short-read checks. #297 removed 242 test lines by sharing six launchers and 59 exit checks and
kept an identical 479-invocation trace. #294 to #297 total net -1217 lines on 52 paths, with test
source at -950 including tests embedded in source. #298 reduced package override declarations by
a net 4 lines and set only the test-profile `opt-level = 1` for `fd-cuda`, its small host build
script included. Debug assertions and overflow checks stay enabled. The `dev` and release profiles
and CUDA kernels are unchanged. The root manifest bytes and source digest update the native
preparation build ID as expected.

**Capabilities and limits.**

- Documentation adds no runtime path. #291 refreshed the CLI status text, which lists the open
  gaps.
- `prepared-library build|inspect|verify` is experimental. `build` uses bounded
  `--prepare-workers N` CPU threads, one by default, and writes rows in source order. Plain
  `inspect` opens the directory and manifest, `inspect --row` checks one shard and `verify` checks
  all shards. It has no resume or screen intake.
- These records make no claim of all PB2 targets, AD4 screening, CR-06 reproduction on RTX 4070
  Ti SUPER, dual-device coverage, GPU speedup, cross-compiler equivalence, deployment or release.

**Counts and open items at this checkpoint.**

- From the Wave 0 snapshot main `b64559ef` through `fb1cb16d`, main took 77 merges, documentation
  and CI work included. 21 of them follow #270 and are listed above.
- 22 PRs were closed without merge. 19 were documentation-only, #186 to #192 among them, with
  their sources preserved through the #214 handoff, which holds specifications only. #230 was
  superseded by #243 and #234 by #245 and #269. #219 was the alternative CI implementation to
  #254.
- Draft #263 on `feat/joint-two-sidechain-refinement` at `260cf29b` stays open as the only
  unmerged draft. It is blocked by unchecked public `single_chi_groups` indexing and stale WS20
  text. This record claims no two-group CLI capability from it.
- Local branches were main only. The remote held main and the retained #263 branch. Open issues
  were 0 at the snapshot.
- Current counts are 1521 passed, 0 failed and 86 ignored workspace tests, 395 benchmark tests
  including 4 environment skips, 45 Python tools tests and 222 tests in the combined standard
  single-device lanes.
- CR-06 reproduction on RTX 4070 Ti SUPER and the two-device integration test remain BLOCKED.
  FD-013 release gates remain open.
