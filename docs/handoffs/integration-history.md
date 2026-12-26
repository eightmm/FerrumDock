# Historical integration snapshots, December 2026

These are dated records, not the current support matrix. Later checkpoints supersede earlier ones.
[Project charter](../../PROJECT.md) · [Command reference](../cli-and-artifacts.md) · [Integration ledger](2026-12-13/integration-queue-drain.md)

## Verified state — 2026-12-14, through #298

- After the Wave 4 checkpoint, main took 21 merges from #287 to #298, ending at `fb1cb16d` (#298,
  merged 2026-12-14T21:54:08Z). They include the nine Wave 5 features #223, #226, #222, #233,
  #247, #243, #246, #253 and #262, in that order. The others include the #289 FerrumScore
  retirement, the #296 shared host SHA-256 refactor, and documentation, status, test, CI, host
  toolchain and PB2 metadata work. Prepared heads were reconciled with main by ordinary merges
  where needed, with no force push or history rewrite.
- At #298 the locked offline workspace tests gave 1521 passed, 0 failed and 86 ignored. The FD-009
  optimizer example passed 3 and the `search_policy_bench` example passed 14, outside that count.
  Python tools passed 45 tests and benchmark totals were 395, with 4 environment skips that passed
  when rerun individually. The two standard single-device lanes passed 222 tests in total.
  Pre-merge and post-merge CPU, GPU and hosted CI checks passed at every merge. CPU CI alone is
  insufficient for GPU claims.
- #289 retired FerrumScore S0, S1 and S2 code across CPU, CUDA, CLI and kernels at the owner's
  direction. Counts fell only for that deleted behavior, from 1593 to 1518 passed workspace tests,
  104 to 86 ignored and 259 to 222 single-device tests. Historical records and attribution remain.
- The pinned host Rust is 1.100.1 from #290, hosted Rust CI included, and was 1.85.1 through #289.
  The device build stays isolated. A same-source replay on 1stp produced different evaluation
  counts and top candidates under the two compilers. Use matched compilers for replay. No default
  changed in this sequence.
- #293 restored the five missing PB2 aggregate ion metadata fields with unchanged stage counts and
  artifact hashes. This measures preparation only.
- `prepared-library build|inspect|verify` is experimental. `build` uses bounded
  `--prepare-workers N` CPU threads, one by default, and writes rows in source order. Plain
  `inspect` opens the directory and manifest, `inspect --row` checks one shard and `verify` checks
  all shards. It has no resume or screen intake.
- Draft #263 at `260cf29b` is the only unmerged draft, blocked by unchecked public
  `single_chi_groups` indexing and stale WS20 text. CR-06 reproduction on RTX 4070 Ti SUPER and the
  two-device integration test remain BLOCKED. These records make no claim of all PB2 targets, AD4
  screening, dual-device coverage or release.
  [Ledger through #298 at `fb1cb16d`](../../docs/handoffs/2026-12-13/integration-queue-drain.md#post-wave-4-main-evidence-2026-12-14)

## Verified state — 2026-12-14, Wave 4

This Wave 4 record is historical. The checkpoint through #298 above supersedes its counts and open
items.

- Wave 4 merged 26 PRs on top of the Wave 3 main, ending at accepted main `acd814a6` (#270, merged
  2026-12-14T13:24:32Z). All checks finished by 2026-12-14T13:33:35Z. Prepared heads were
  reconciled with main by ordinary merges where needed, with no force push or rebase.
- Across the 26 merges the workspace tests, run at each merge with Rust 1.85.1 locked offline, went
  from 1387 to 1541 passed, with 104 ignored throughout and 3 FD-009 optimizer example tests passed
  separately. Python tools passed 45 tests. Benchmark totals went from 262 to 376, and the 4
  environment skips passed when rerun individually with NumPy. Both single-device lanes passed 259
  tests in total at each merge, CUDA ignored tests included. CPU CI alone is insufficient for GPU claims.
- Pre-merge and post-merge CPU, GPU and hosted CI checks all PASS. The #245 CR-07 timing issue under
  contention passed on an isolated rerun. CR-06 reproduction on RTX 4070 Ti SUPER and the two-device
  integration test remain BLOCKED and are not counted. #286 is an interim CI improvement and its
  timing below stays scoped as written.
- No default changed except the approved PB2 `--native-prep` change, which now rejects hetero records
  by default with explicit bounded policies only. Spectator cleanup remains disabled. The public P
  rejection stays, typed `Reject` comes before altloc, bidirectional CONECT applies only when
  omitting with records, and explicit preservation is unchanged. This record claims no AD4
  compatibility or metal qualification.
- Raw PB2 preparation on CPU at #270 over 308 IDs gave strict stage counts of 303 identity, 276
  ligand, 49 receptor and 44/308 for all stages. Opt-in selected omission gave 303, 276, 56 and
  51/308. This is not docking success. Strict has 10 accepted rows with 27 ions and opt-in has 12
  with 30 ions. Five aggregate ion metadata fields are missing in each of those 22 rows, although the
  actual preparation retained them. A follow-up was pending at this checkpoint and landed in #293.
- [#234](https://github.com/eightmm/FerrumDock/pull/234) was closed as superseded by
  [#245](https://github.com/eightmm/FerrumDock/pull/245) and
  [#269](https://github.com/eightmm/FerrumDock/pull/269), with its original 25 tests retained
  among 67. It is not counted as merged.
- 10 implementation drafts were open as of the snapshot. #263 is blocked by an unchecked index panic
  in `single_chi_groups`. #222, #223, #226, #233, #243, #246, #247, #253 and #262 are deferred to
  Wave 5, with no update for their unmerged Rust changes. The candidate CLI `status` and `--help`
  update is the next pending step and is not part of #270.
  [Wave 4 ledger](../../docs/handoffs/2026-12-13/integration-queue-drain.md#wave-4-main-evidence-2026-12-14)

After the Wave 4 checkpoint, FerrumScore was retired on 2026-12-14 and its code, including S0, S1
and S2, was removed. Reading a preview-2 dataset now fails closed. Preview-1 and `fd-result-v1`
datasets are retained, and the default search is unchanged. Earlier records that mention
FerrumScore or S0 are historical.

## Verified state — 2026-12-14, Wave 3

This Wave 3 record is historical. The Wave 4 checkpoint above supersedes its counts.

- At the checkpoint ending 2026-12-14T02:37:13Z, Wave 3 had merged 13 PRs on top of the #211
  baseline, ending at `59d571c6c4` (#194). Workspace tests went from 1342 to 1387 passed, with 104
  ignored throughout. None was closed as superseded. 37 PRs were open at the checkpoint.
- Each head was updated by merging current main into it, with ancestry preserved and no force push
  or history rewrite. #194 was reconciled in the same way and kept the exact delta of its original
  tip. #237, held since Wave 1, merged after #209.
- The coordinating session reported that each updated head and its identical merge tree passed
  `fmt`, Clippy, the workspace tests, the separate FD-009 example (3 tests), the release build,
  `status`, `--help`, `py_compile` and 45 Python tools tests. The benchmark totals include 4
  optional skips that passed separately with NumPy. The single-device GPU lane passed 239 `fd-cuda`
  and 20 `fd-cli` tests, CR-06 regression included. GitHub pre-PR, push and main checks passed.
- FP64 shared bonded, torsion and planarity analytics, fixed-atom `opt00`, the conformer-relative
  `GeometryModel` and the FP64 two-sidechain joint oracle are library code. The one-sidechain CLI
  records rejected work. CPU Vina automatic pockets are explicit. `steric-cooperative-v1` is a CPU
  library reference only and `opt00` stays the default.
- PB2 validity, paired receipt analysis, failure and engine effort, and opt-in durable journal
  resume landed. #263 is held as a draft for unchecked indexing and stale WS20 text.
- CR-06 reproduction on RTX 4070 Ti SUPER and the multi-device run remain BLOCKED. No default
  changed. These records make no claim about performance, GPU portability, all PB2 targets, real
  corpus validation, a Rust upgrade or release.
  [Wave 3 ledger](../../docs/handoffs/2026-12-13/integration-queue-drain.md#wave-3-main-evidence-2026-12-14)

## Verified state — 2026-12-13, end of Wave 2

This end-of-Wave-2 record is historical. The Wave 3 checkpoint above supersedes its counts.

- At 19:50:46 UTC on 2026-12-13, after main CI run `49153744986` passed, Wave 2 had merged six
  PRs, ending at `c2ff54cbf4`. They were #217, #273, #221, #240, #266 and #211, and none was
  closed as superseded. These counts are historical. 50 implementation PRs were open after #211.
  #237 stayed held until #209 lands.
- #211 adds the opt-in `screen --policy-preset resident-wide@1` CUDA preset. Its original tip
  `fac43ba8d7` was reconciled with `eb1022badb` by an ordinary ancestry-preserving merge. The
  checked head `56f372506b` merged to `c2ff54cbf4` at 19:31:27 UTC. The merge tree and checked
  tree are both `14b5ba2637`. No rebase or force push was used.
- For the candidate and merged main, the pinned Rust 1.85.1 CPU commands, the Python gates and the
  assigned GPU 0 lanes passed with zero failures. Workspace tests went from 1338 to 1342 passed,
  with 104 ignored. The single-device GPU counts were 239 `fd-cuda` and 20 `fd-cli` tests, CR-06
  included. Python tools passed 45 tests. The benchmark suite passed 122 tests with 4 optional
  skips, and those 4 passed separately with NumPy.
- GitHub CI passed for the pre-merge PR run `49151016488`, the push runs `49151012659` and
  `49151012682`, and main run `49153744986`.
- The opt-in behavior and the `opt00` and `opt01` limits are unchanged. No default changed.
- CR-06 on RTX 4070 Ti SUPER and the multi-GPU rerun remained BLOCKED. These checks support no
  claim about release, throughput, qualification of a Rust upgrade, general GPU support or PB2.
- [End-of-wave ledger](../../docs/handoffs/2026-12-13/integration-queue-drain.md#end-of-wave-main-evidence-at-195046-utc)

## Verified state — 2026-12-13, Wave 2

The bullets below are the historical snapshot at 18:31 UTC, before #211 merged. Their counts are
superseded by the end-of-Wave-2 state above.

- This snapshot was taken at 2026-12-13 18:31 UTC, after the #266 post-merge run, with 51
  implementation PRs open. The merged baseline was `eb1022badb`, through
  [#266](https://github.com/eightmm/FerrumDock/pull/266). Wave 2 merged #217, #273, #221, #240
  and #266 in that order. #237 stayed held pending #209.
- #217 and #273 shared direct finalization. The geometry check ran only after a
  performed refinement, so `dock --refine-direct none` had no final geometry check, as `status`
  and [Result dataset](../../docs/result-dataset.md) state.
- #221 added canonical CPU independent MC multi-seed `dock`. #240 added canonical unsharded CPU
  Vina or Vinardo independent MC `screen` with an explicit `--refine-direct rescore`. #266 added
  resume from sealed canonical screen journals, tested at named checkpoints.
- Canonical `fd-result-v1` stayed opt-in on Linux with `--result-schema v1`, and preview stayed
  the default. No scoring or search default, kernel or PTX changed.
- Pinned Rust 1.85.1 CPU checks and both single-device GPU commands passed with zero failures for
  #217, #273, #221, #240 and #266 before and after merge. The #266 post-merge results matched
  its candidate. The #266
  candidate had 1338 workspace tests passed and 104 ignored. The GPU lane on assigned GPU 0
  (Blackwell) passed 239 `fd-cuda` and 20 `fd-cli` tests, CR-06 included. CR-06 on RTX 4070 Ti
  SUPER and a multi-GPU rerun were BLOCKED.
- For the same revisions, 45 Python tools tests passed. The benchmark suite discovered 126 tests,
  with 122 passed and 4 optional skips, and those 4 passed separately with NumPy.
- The #266 post-merge main CI run `49145850817` succeeded at 18:31:24 UTC.
- #211 adds an opt-in `screen --policy-preset resident-wide@1` CUDA preset, which `dock` already
  accepted. Its pre-merge local regression and limited GPU check are observations on
  `cfbbe58a`, recorded separately in the ledger.
- #214, a documentation-only merge (`a2c8b6a0d3`), preserved all handoffs and follow-ups. Docs-only
  PRs #186–192, #212–213, #274–279 and #282–285 (19 PRs) were closed.
- These checks supported no claim about scientific validation, throughput, a Rust upgrade, broad
  GPU support, release readiness or PB2.
  [Wave 2 ledger](../../docs/handoffs/2026-12-13/integration-queue-drain.md#wave-2-main-evidence-2026-12-13)

## Verified state — 2026-12-13, Wave 1

This is the historical Wave 1 snapshot. The later Wave 2 records above supersede it as the baseline.

- The production snapshot was `1c72538086231f7fcb578c78b5a7268ddd699ac2`, merged through
  [#218](https://github.com/eightmm/FerrumDock/pull/218). Wave 1 merged eight PRs. #237 is held
  until its producer #209 lands.
- #280 corrects the capability evidence in help and status. #272 validates that pose geometry
  references are finite and match in atom count. #215 adds CR-06 diagnostics.
- #267 (bounded receptor–ligand contact check) and #228 (heavy-atom contact fingerprint) are
  library capabilities. This snapshot claims no CLI workflow for them.
- #239 adds `--search-evaluation-budget` for single-pair, single-seed CPU Vina/Vinardo MC `dock`
  only. The quota limits search work, direct work is counted separately and the flag rejects
  `--parquet-dir`. [WS04](../../docs/workstreams/04-search-effort-accounting.md)
- #235 adds partial automatic ragged packing for single-device CUDA `screen` with
  host-controlled MC and the default local solver. It packs an eligible mixed subset only when
  the planned group count drops.
  [WS05](../../docs/workstreams/05-resident-heterogeneous-gpu.md#mixed-compatible-subset-in-automatic-host-ragged-packing)
- #218 exports TSV from validated one-chunk `dock` datasets, with `--top-k` applied per task.
  At the Wave 1 snapshot, the CLI producer was single-seed and canonical datasets had no screen,
  SDF or PDBQT export.
- The coordinating session reported 1273 workspace tests passed with 104 ignored on the final
  merged revision, and 239 `fd-cuda` plus 20 `fd-cli` tests on assigned GPU 0 (Blackwell). CR-06
  passed on this device only. CR-06 on RTX 4070 Ti SUPER and a new multi-GPU run are BLOCKED.
  The status output also records an earlier failed check on RTX 4070 Ti SUPER as unresolved.
- No scoring or search default, PTX or kernel changed. This snapshot makes no overall
  throughput, physical validation, Rust upgrade or release claim.
- After #218, 76 PRs were open (56 implementation, 20 documentation).
  [Wave 1 ledger](../../docs/handoffs/2026-12-13/integration-queue-drain.md#wave-1-main-evidence-2026-12-13)

## Verified state — 2026-12-13

This is the earlier Wave 0 snapshot.

- Wave 0 is anchored at [#281](https://github.com/eightmm/FerrumDock/pull/281), merged as
  `29facd4`. It adds a queue audit tool, 6 tests and historical coordination documents.
  [#254](https://github.com/eightmm/FerrumDock/pull/254) merged earlier as `8bdd79ea` and
  isolates the pinned CI toolchain. Bundled PTX stayed untouched.
- The coordinating session verified five revisions on 2026-12-13. In revision order, which
  records no test timing, they are `b64559ef`, the
  #254 head `33440736`, #254 merged main `8bdd79ea`, the #281 head `26e7e11e` and #281 merged
  main `29facd4`. All five passed every listed CPU command on Rust 1.85.1. The workspace run
  had 1238 passed, 0 failed and 104 ignored, and the separate FD-009 example had 3 passed.
  Main CI and policy runs passed.
- Python `py_compile` passed on all five. The tools suite passed 39, 39, 39, 45 and 45 tests
  in that order. The benchmark suite discovered 126, with 122 passing and 4 optional skips,
  and those 4 passed in a separate NumPy environment for each of the five revisions. The
  08:28 UTC recheck was on `b64559ef`. The #254 head Python verification was
  a later recheck at 10:48 UTC, after the merge.
- All five passed both single-device AGENTS commands on assigned GPU 0 (Blackwell) with 238
  `fd-cuda` and 20 `fd-cli` tests and zero failures, CR-06 included. CR-06 remains BLOCKED on
  RTX 4070 Ti SUPER and a new multi-device run is BLOCKED. Only the earlier two-GPU
  static-shard evidence applies to multiple devices, within its own scope.
- After #281, 84 PRs were open (64 implementation, 20 specification). Specification PRs
  earn no implementation credit.
  [Wave 0 ledger](../../docs/handoffs/2026-12-13/integration-queue-drain.md#wave-0-main-evidence-2026-12-13)

## Verified state — 2026-12-10

- **Native ligand preparation (`#162`, `#167`, `#169`, `#180`, `#184`) and WS29-G conformance audit:**
  Pure-Rust 3D SDF preparation (`fd_chem::native_ligand`), SMILES/2D distance-geometry embedding
  (`fd_chem::native_embedding`), native conformer sampling (`fd_optim::conformer`), fixed-backbone
  pocket rotamers (`fd_chem::native_rotamers`), and the compiler-free `ferrumdock prepare-ligand-native`
  CLI workflow landed on `main` (`#![forbid(unsafe_code)]`). In a live 11-molecule audit against
  pinned `RDKit 2026.9.3` + `Meeko 0.8.0` (`tools/prepare_input.py`, `--seed 42`), all nine jointly
  accepted ligands matched exactly on retained atom counts, united-atom nonpolar-H merging, AD4/XS
  labels, and sorted PDBQT partial charges (`max |Δq| = 0.000 e`); shared 3D `butanol.sdf` single-point
  energies vs `3ptb` matched to 12 decimal places (`intermolecular = 1.860419505215 kcal/mol` Vina,
  `4.431001859263 kcal/mol` AD4). Known differences: terminal `-OH`/`-NH2` polar-H torsions stay frozen
  natively, hypervalent sulfonyl (`CS(=O)(=O)N`) is rejected natively, `--scoring ad4` restricts to
  `RdkitGasteiger12V1`, and unspecified `C=N` imine stereo (`NC(=N)c1ccccc1`) fails closed in both pipelines.
  [WS29-G live audit](../../docs/ws29g-conformance-audit-2026-12-10.md)
- **Native receptor preparation (`WS29-D`, `fd_chem::native_receptor` + `prepare-receptor-native`):**
  Pure-Rust Gasteiger-Marsili standard-protein receptor preparation (20 canonical amino acids,
  `HID`/`HIE`/`HIP`, `CYX` disulfides via `SSBOND`, `ASH`/`GLH`/`LYN`/`ARN`, charged or `neutral-n` termini,
  united-atom nonpolar H merging, AD4 + XS typing, `#![forbid(unsafe_code)]`, zero AmberTools/`ff14sb` data).
  Live parity check against `RDKit 2026.9.3` + `Meeko 0.8.0` across `3PTB`, `10GS`, `1HSG`, `1STP` (`8,935` atoms)
  matched `100%` on atom counts and AD4/XS types (`0` mismatches), matched internal residue charges within
  `<= 0.004 e` (`<= 0.021 e` at termini), and reproduced `score-complex --scoring vina` to 12 decimal places.
- **T15 wide CUDA resident-MC policy (`#181`, `#182`) and multi-GPU scaling (`#177`):**
  Single-GPU qualification on NVIDIA RTX PRO 6000 Blackwell passed (`fd-cuda` `122`, `dock_real_pdb` `11/11`,
  `screen_cli` `9/9`, `fd009_optimizer_bench` `3/3`). T03 CPU 360-run study (`393,216` evaluation cap) showed
  `Steric RE-BH no swap` improved Top-K <=2 Å Graph by `+10.0 pp` (`74.2%` vs `64.2%`) over hard MC.
  Suite 1 (`panel_v1`, 875 runs) established Resident MC superiority over Resident CSA (`56.6%` / `67.4%` in
  `0.981 s` vs `51.4%` / `64.6%` in `2.843 s`) and `opt00` BFGS over `opt01` L-BFGS (`56.6%`/`67.4%` vs
  `54.9%`/`61.1%`). Suite 2 (`panel_v2` 24× `13+` targets, 600 runs) selected `256` chains × `60` steps for
  `13+` (`33.3%` Top-1 Sym, `61.7%` Top-9 Sym in `1.742 s`). `#182` adopted `cuda-resident-wide-v1`
  (`exhaustiveness=256`, `mc_steps=30` for `<=12` torsions / `60` for `>12`, `local_evals=128`, `opt00`),
  verified on 105 live `panel_v1` default runs (`59.0%` Top-1 Sym, `70.5%` Top-9 Sym, `0.944 s` median wall).
  Two-GPU `screen_cli` passed live on 2× RTX 5070 Ti and 2× RTX 4070 Ti SUPER (`1.74×` and `1.72×` speedups).
  [Policy study](../../benchmarks/results/t03_t04_t11_policy_2026-12-10/RESULTS.md) ·
  [Multi-GPU report](../../benchmarks/results/multigpu_validation_2026-12-10/RESULTS.md)
- **External comparators (`#178`), canonical schema (`#183`), FD-013 notices (`#179`), and branch hygiene:**
  `panel_v2` (121 targets) and T02/T05 comparator runs against Vina 1.2.7, Uni-Dock v1.2.0, and GNINA v1.3.3
  (`--cnn_scoring none`), FD-013 third-party notice / PTX SHA-256 / Top8000 CC BY 4.0 checks (`test_release_notices.py`),
  and WS28-A canonical Parquet result schema / FK invariants (`crates/fd-core/src/result_schema.rs`) are merged.
  PR `#161` (WS29-D native receptor templates) was closed without merging pending AmberTools 22.5 `ff14sb.txt`
  redistribution licensing/provenance resolution and `SideFeatures::confirmed` fixes; historical draft PRs
  (`#90`, `#98`, `#110`–`#117`, `#126`–`#129`, `#132`) were closed so `main` remains the single active branch.

## Verified state — 2026-12-09

- OPT02 uses an SM-count-based small-cohort block geometry. Paired CLI tests
  reported exact output parity and 1.71–1.86× and 1.82–1.83× speedups on the
  two measured devices. Compatible mixed-ligand resident MC gained live
  parity and width-profile checks. The four-target LGA archive-update pilot
  improved native search and selection on both measured devices while
  host-controlled CUDA LGA remained faster.
  [OPT02 evidence](https://github.com/eightmm/FerrumDock/pull/124) ·
  [Resident mixed-ligand checks](https://github.com/eightmm/FerrumDock/pull/130) ·
  [LGA archive update](../../docs/workstreams/24-native-population-search-and-ensemble.md#g04-archive-update-pilot-2026-12-08)
- Screening admission now charges measured retained ticket bytes against an
  operational host budget. Process RSS is measured separately. Eligible fresh
  single-device Linux CUDA screens can overlap two artifact writers.
  Single-seed CPU Vina/Vinardo grid search with full-archive S0 rescoring
  writes Parquet preview-2, with separate rankings and independent CPU FP64
  S0 replay.
  [Measured-byte admission](https://github.com/eightmm/FerrumDock/pull/133) ·
  [Output workers](../../docs/output-worker.md) · [Result dataset](../../docs/result-dataset.md#mixed-profile-cpu-rescore-preview)
- FerrumScore S0 CUDA supports direct values and Cartesian gradients,
  opt00 local solves through Rust APIs, and single-seed `dock --backend cuda --scoring ferrum-s0`
  with host Monte Carlo and device opt00 cohorts. Explicit-start S0 CSA and
  LGA are opt-in library APIs with CPU FP64 output replay. AD4 CUDA supports
  native analytic grids and opt00 grid minimization. The separate imported-map
  intermolecular comparison was within 4.30 × 10⁻⁵ kcal/mol of AutoDock 4.2.6
  on three pinned poses. AD4 docking and screening remain open.
  [FerrumScore CUDA](../../docs/workstreams/23-native-ferrumscore-cuda.md) ·
  [AD4 CUDA](../../docs/workstreams/22-native-ad4-cuda.md)
- The `score-complex --native` prototype covers CPU direct Vina/Vinardo
  on restricted 3D SDF and explicit-H single-residue glycine PDB inputs.
  For 1STP seed 45, the pocket audit recovered a hit by reallocating
  starts to the primary pocket. The panel-wide contribution remains unmeasured.
  [Native preparation](../../docs/workstreams/29f-native-preparation-pipeline.md#c1-cpu-direct-prototype) ·
  [Merged pocket audit](https://github.com/eightmm/FerrumDock/pull/141)
- Multi-pocket CPU docking defaults to equal starts. The opt-in
  `--pocket-start-allocation primary-weighted:ID` prioritizes a named pocket
  within the same reserved budget. Across all 20 replay seeds on 1STP,
  weighting recovered 12/20 top-1 hits within 2 Å versus 10/20 for equal
  allocation. One target with a crystal-derived primary pocket and unequal
  realized work makes this inconclusive for a default change.
  [Pocket allocation contract](../../docs/cli-and-artifacts.md#multi-pocket-dock-on-prepared-inputs) ·
  [Paired replay](../../benchmarks/results/pocket_start_allocation_2026-12-09/README.md)
- The release capability matrix for candidate `d92e7c3` merged with 147 rows.
  It records 19 passed,
  one passed with the `mc_steps_per_chain` manifest defect, 64 blocked,
  58 unrun and five unsupported. FD-013 qualification remains open.
  [Release matrix](../../benchmarks/results/release-capability-evidence-d92e7c3.md) ·
  [Release checklist](../../docs/release-checklist.md#release-capability-evidence) ·
  [Consolidated results](../../docs/results-summary-2026-12-08.md)
- The dock manifest now records requested MC steps per chain. A separate
  Linux test fix synchronizes child-spawning and journal-lock tests to avoid
  pre-exec descriptor inheritance. The synchronization is confined to
  tests and production journal behavior is unchanged.
  [Manifest fix and smoke](../../docs/release-checklist.md#release-capability-evidence) ·
  [Journal test fix](https://github.com/eightmm/FerrumDock/pull/145)
- The pinned Rust 1.85.1 build at `8969cd7` ran `status` and command help.
  The capability rows list CUDA AD4 grid minimization and direct S0 docking.
  The trailing `status` gaps text still lists both implementations as open.
  [CLI capability output](../../crates/fd-cli/src/main.rs)
- For prepared inputs, `dock --pocket-set` accepts explicit boxes with common
  reference ranking (MP-1), and `receptor-sidechains` generates fixed-backbone
  side-chain members (SC-0). `screen --resume` starts or recovers a matching
  Linux task journal. `doctor` reports device and binary diagnostics.
  `--backend` selects CPU or CUDA, `--device-ordinal` selects a single device,
  and `screen --devices` accepts a device list. [CLI help and dispatch](../../crates/fd-cli/src/main.rs) ·
  [Pocket ranking](../../crates/fd-cli/src/dock/pockets.rs) ·
  Side-chain generation (historical `crates/fd-cli/src/receptor_sidechains.rs`) ·
  [Screen journal](../../crates/fd-cli/src/screen_journal.rs)
- Experimental CPU direct FerrumScore S2 adds π stacking, cation–π and
  halogen bonding with declared features and explicit parameters. Prepared
  single-complex `dock --refine-scoring` selects S0, S1 or S2 for CPU FP64
  direct rescoring or minimization after Vina/Vinardo search.
  [S2 contract](../../docs/ferrumscore-effdock.md#declared-s2-cpu-reference) ·
  [Refinement](https://github.com/eightmm/FerrumDock/blob/acd814a656ee1d2f961a9d985ac10661b946b30c/crates/fd-cli/src/dock/ferrum_refine.rs)
- Host-controlled MC remains the ordinary default. RE-BH R2 adds steric
  Hamiltonian exchange arms to the benchmark and library. Native CUDA
  `dock --resident-csa` and `--resident-lga` are opt-in for prepared Vina/Vinardo
  pairs on 64-bit Linux with `opt00`, seeded Halton starts and direct RMSD.
  The recorded G04 workload ran slower with resident LGA than with
  host-controlled CUDA LGA. [RE-BH benchmark protocol](../../benchmarks/search_policy_protocol.md) ·
  [Native population search and evidence](../../docs/workstreams/24-native-population-search-and-ensemble.md)
- The merged panel report measures the earlier `fd7fed5` runtime. Panel v2
  used 82 development and 39 held-out targets for CPU equal-evaluation search.
  The CUDA comparison covers the 82 development targets. Resident MC recorded
  indicative 10.79× batch and 29.86× search timing ratios under concurrent node
  load with four host CPUs per GPU job versus one CPU per baseline task.
  Actual affinity and the impact of shared-node contention were unrecorded.
  Direct Top-1 was 2.97 percentage points lower in the matched-evaluation arm.
  The panel compares FerrumDock search arms. Representative external-engine
  comparisons remain a qualification gate. Historical upstream Vina fixture
  checks retain their original scope.
  [Panel report and limitations](../../benchmarks/results/search_policy_rebh_2026-12-07/RESULTS_SUMMARY.md) ·
  [Historical Vina comparison](../../benchmarks/fd008_upstream_comparison.md)
- Separate comparator stages measured Vina 1.2.7, FerrumDock CPU/CUDA and
  AutoDock-GPU 1.6 on the same 24 development targets and ten seeds.
  AutoDock-GPU reused the earlier arms and used covering AD4 grids with
  separate map preparation timing. The different budgets leave matched-effort
  speedup against Vina or AutoDock-GPU unestablished. GNINA and Uni-Dock
  were not installed in the benchmark environment and were not compared.
  [Vina and FerrumDock results](../../benchmarks/results/external_comparator_2026-12-08/RESULTS.md) ·
  [AutoDock-GPU results](../../benchmarks/results/autodock_gpu_comparator_2026-12-08/RESULTS.md)

- Finer snapshots exposed near-natives in 21 of 73 misses with no
  previously observed near-native. The other 52 had no observed hit at the
  finer cadence. Of the 21, nine exposed a near-native current state at the
  existing final boundary,
  supporting an opt-in admission experiment with no extra kernel launch.
  Top-1 benefit remains unmeasured. At the historical 22.774 s Vina e8
  deadline, top-1/top-9 were 116/149 for CUDA 256 × 15, 125/151 for 64 × 60,
  120/147 for 128 × 30 and 84/86 for one-CPU Vina, each over 240 planned
  attempts. Full-run Vina had 124/160 hits. Paired intervals against
  128 × 30 include zero for both metrics. The deadline comparison leaves
  matched-effort speedup unestablished.
  [Snapshot coverage and deadline control](../../benchmarks/results/snapshot_coverage_fixed_time_2026-12-09/RESULTS.md)

# Historical README release notes

## Results through #298, 2026-12-14

After Wave 4, main took 21 merges through `fb1cb16d` (#298, merged at 2026-12-14T21:54:08Z),
including the nine Wave 5 features. At #298 the workspace tests gave 1521 passed, 0 failed and 86
ignored on the pinned host Rust 1.100.1. Python tools passed 45 tests, benchmark totals were 395
including 4 environment skips that passed when rerun individually, and the two standard
single-device lanes passed 222 tests. Pre-merge and post-merge CPU, GPU and hosted CI checks passed.

- FerrumScore S0, S1 and S2 code was retired in #289, and the counts fell only for that deleted
  behavior. #293 restored the missing PB2 aggregate ion metadata without changing preparation
  results. No default changed.
- `prepared-library build|inspect|verify` is experimental. `build` runs bounded
  `--prepare-workers N` CPU threads, one by default, and writes rows in source order. Plain
  `inspect` opens the directory and manifest, `inspect --row` checks one shard and `verify` checks
  all shards. It has no resume or screen intake.
- A same-source replay observation gave different results under Rust 1.85.1 and 1.100.1. Use matched
  compilers for replay.
- These results make no claim of all PB2 targets, AD4 screening, dual-device coverage, GPU speedup
  or release. CR-06 reproduction on RTX 4070 Ti SUPER and the two-device integration test remain
  BLOCKED. Draft #263 is blocked by unchecked indexing.

[Ledger through #298 at `fb1cb16d`](../../docs/handoffs/2026-12-13/integration-queue-drain.md#post-wave-4-main-evidence-2026-12-14)

## Wave 4 results, 2026-12-14

This Wave 4 record is historical. The results through #298 above supersede its counts and open
items.

Wave 4 merged 26 PRs, ending at accepted main `acd814a6` (#270, merged at 2026-12-14T13:24:32Z),
with all checks finished by 2026-12-14T13:33:35Z. Across the 26 merges the workspace tests went
from 1387 to 1541 passed with 104 ignored, and the 3 FD-009 optimizer example tests passed
separately at each merge. Python tools passed 45 tests. Benchmark totals went from 262 to 376,
including 4 environment skips that passed when rerun individually with NumPy. Both single-device
lanes passed 259 tests in total at each merge. Pre-merge and post-merge CPU, GPU and hosted CI
checks passed. CPU CI alone is insufficient for GPU claims.

- No default changed except the approved PB2 `--native-prep` change, which now rejects hetero
  records by default with explicit bounded policies only. Spectator cleanup remains disabled.
- Raw PB2 preparation on CPU at #270 over 308 IDs passed all stages for 44/308 in strict mode and
  51/308 with opt-in selected omission. This is not docking success.
- These results make no claim of AD4 compatibility, metal qualification, performance, GPU
  portability or release. CR-06 reproduction on RTX 4070 Ti SUPER and the two-device integration
  test remain BLOCKED. #263 is blocked and 9 other drafts are deferred to Wave 5. The candidate CLI
  `status` and `--help` update is pending and is not part of #270.

[Wave 4 ledger](../../docs/handoffs/2026-12-13/integration-queue-drain.md#wave-4-main-evidence-2026-12-14)

## Wave 3 results, 2026-12-14

This Wave 3 record is historical. The Wave 4 results above supersede its counts.

At the checkpoint ending 2026-12-14T02:37:13Z, Wave 3 had merged 13 PRs on top of the #211
baseline, ending at `59d571c6c4` (#194, merged at 2026-12-14T02:14:25Z). Workspace tests went from
1342 to 1387 passed, and 37 PRs were open. The coordinating session reported that each updated head
and its identical merge tree passed the pinned CPU, Python and single-device GPU gates with zero
failures.

- FP64 shared bonded, torsion and planarity analytics, fixed-atom `opt00`, the conformer-relative
  `GeometryModel` and the FP64 two-sidechain joint oracle are library code. The one-sidechain CLI
  records rejected work.
- CPU Vina automatic pockets are explicit. `steric-cooperative-v1` is a CPU library reference only.
  `opt00` stays the default and no default changed.
- PB2 validity, paired receipt analysis, failure and engine effort, and opt-in durable journal
  resume landed. [PB2 runner](../../benchmarks/posebusters_v2/README.md#opt-in-durable-resume)
- CR-06 reproduction on RTX 4070 Ti SUPER and the multi-device run remain BLOCKED. These results
  make no claim about performance, GPU portability, all PB2 targets, real corpus validation, a Rust
  upgrade or release.

[Wave 3 ledger](../../docs/handoffs/2026-12-13/integration-queue-drain.md#wave-3-main-evidence-2026-12-14)

## Wave 0 checks, 2026-12-13

The coordinating session reported that five revisions from `b64559ef` through
#281 merged main `29facd4` passed the pinned Rust 1.85.1 CPU commands, the
Python checks and both single-device commands on an assigned Blackwell GPU.
CR-06 on RTX 4070 Ti SUPER and a new multi-device run are BLOCKED. The ledger
lists the revisions, counts and the timing of the Python recheck.
[Wave 0 ledger](../../docs/handoffs/2026-12-13/integration-queue-drain.md#wave-0-main-evidence-2026-12-13)

## Wave 1 results, 2026-12-13

Eight PRs merged, ending at `1c72538` (#218). The coordinating session reported that each
candidate and merged revision passed the Wave 0 command list, with CR-06 run on the assigned
Blackwell GPU only.

- Status and help evidence is corrected (#280), pose geometry references are validated (#272)
  and CR-06 has more diagnostics (#215).
- A bounded contact check (#267) and a heavy-atom contact fingerprint (#228) are available as
  library code.
- At this checkpoint, `--search-evaluation-budget` applied only to single-pair, single-seed
  CPU Vina/Vinardo MC `dock`. It limited search work, counted direct work separately and
  rejected `--parquet-dir` (#239,
  [WS04](../../docs/workstreams/04-search-effort-accounting.md)).
- Partial automatic ragged packing applies to single-device CUDA `screen` with host-controlled MC
  and the default local solver. It packs an eligible mixed subset only when the planned group
  count drops (#235,
  [WS05](../../docs/workstreams/05-resident-heterogeneous-gpu.md#mixed-compatible-subset-in-automatic-host-ragged-packing)).
- Canonical one-chunk `dock` datasets export to TSV (#218).

At the Wave 1 snapshot, the canonical producer was single-seed `dock` only, canonical datasets
had no screen, SDF or PDBQT export, and the search quota excluded direct refinement work. Wave 2
later added multi-seed `dock` and `screen` producers. CR-06 on RTX 4070 Ti SUPER and a new
multi-GPU run were BLOCKED. The ledger recorded holds on #237 until #209 landed, on #217 and on
#211. No throughput, physical validation or release claim followed from these checks.
[Wave 1 ledger](../../docs/handoffs/2026-12-13/integration-queue-drain.md#wave-1-main-evidence-2026-12-13)

## Wave 2 results, 2026-12-13

At the end of Wave 2, 19:50:46 UTC, after main CI run `49153744986` passed, six PRs had merged,
ending at `c2ff54cbf4` (#211). The counts here are historical. 50 implementation PRs were open
after #211. #211 adds the opt-in `screen --policy-preset resident-wide@1` CUDA preset and changes
no default. The pinned CPU, Python and assigned GPU 0 gates passed for the candidate and the merged
main with zero failures. CR-06 on RTX 4070 Ti SUPER and the multi-GPU rerun remain BLOCKED.
[End-of-wave ledger](../../docs/handoffs/2026-12-13/integration-queue-drain.md#end-of-wave-main-evidence-at-195046-utc)

Earlier, at the 2026-12-13 18:31 UTC snapshot, after the #266 post-merge run, 51 implementation PRs were
open. Wave 2 had merged #217, #273, #221, #240 and #266, ending at `eb1022badb`.
[Wave 2 ledger](../../docs/handoffs/2026-12-13/integration-queue-drain.md#wave-2-main-evidence-2026-12-13)

- `--result-schema v1` requires `--parquet-dir` and is opt-in on Linux. Preview stays the default.
  v1 rejects minimize.
- `dock --result-schema v1` covers single-seed runs and CPU independent MC multi-seed runs
  (`--seeds` or `--num-seeds`) with Vina or Vinardo and `--refine-direct none` or `rescore`
  (#221). Multi-seed runs exclude `--refine-top-k`, `--restraints-json` and `--precondition`.
- `screen --result-schema v1` covers unsharded CPU Vina or Vinardo independent MC with an explicit
  `--refine-direct rescore` (#240). It rejects `--refine-top-k`.
- `screen --resume --result-schema v1 --parquet-dir NEW_DIR` resumes from a sealed canonical
  journal (#266). Crash tests cover named checkpoints only.
- Direct finalization is shared (#217, #273). The geometry check runs only after a performed
  refinement, so `dock --refine-direct none` has no final geometry check, as `status` and
  [Result dataset](../../docs/result-dataset.md) state.
- `screen --backend cuda --policy-preset resident-wide@1` uses 256 implicit chains and explicit
  flags override it (#211, merged at 19:31:27 UTC). `dock` already accepted this preset. `opt00` stays pinned up to 256 ligand DOF, and a larger ligand needs an
  explicit `--optimizer opt01`. No default changes.

The ledger records the Rust 1.85.1 CPU, Python and single-device GPU results and their limits.
The #266 post-merge results matched its candidate, including the 4 separate NumPy tests, and main
CI run `49145850817` succeeded at 18:31:24 UTC.
CR-06 on RTX 4070 Ti SUPER and a multi-GPU rerun were BLOCKED.
