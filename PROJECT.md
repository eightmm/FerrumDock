# FerrumDock project charter and execution roadmap

Updated 2026-12-14 UTC against accepted `main` at `fb1cb16d` (the PR `#298` merge, 2026-12-14T21:54:08Z), with its reference run updated at 2026-12-14T22:00:27Z.
The Wave 4 checkpoint was `acd814a6` (the PR `#270` merge, 2026-12-14T13:24:32Z), with all checks finished by 2026-12-14T13:33:35Z.
The Wave 3 checkpoint was `59d571c6c4` (the PR `#194` merge, 2026-12-14T02:14:25Z), ending at 2026-12-14T02:37:13Z.
The end of Wave 2 on 2026-12-13 was `c2ff54cbf4` (the PR `#211` merge, 19:31:27 UTC). The Wave 2 snapshot at 18:31 UTC used `eb1022badb` (PR `#266`). The Wave 1
snapshot is `1c72538` (PR `#218`), and the earlier December 13 Wave 0 snapshot is `29facd4` (PR `#281`). The December 10 snapshot covers
`1b3a029` and PRs `#162`–`#184`. FerrumDock remains
experimental for prepared-input CPU and NVIDIA CUDA docking and screening.
The December 3 CPU/CUDA verification below describes the earlier `53b663e`
baseline. Wave O17 made Rust-authored bundled PTX the sole kernel backend, and
Wave O21 integrated compatible mixed-ligand CUDA MC, block-parallel local
solvers and bounded ensemble workers.
[CUDA migration](docs/cuda-rust-migration.md) ·
[Runtime details](docs/implementation-backlog.md#parallel-execution-update-2026-12-04)

Read the repository rules and check the current revision before using this
snapshot. [AGENTS.md](AGENTS.md), [Implementation plan](docs/implementation-plan.md),
[Detailed backlog](docs/implementation-backlog.md), [Decision register](docs/open-decisions.md)

## CPU cooperative search evidence — 2026-12-15

The experimental [v1 preset](docs/search-and-pose-spec.md#steric-cooperative-v1)
connects the library controller to single-seed CPU docking of one prepared
Vina pair. In the [paired development run](benchmarks/results/steric_cooperative_cpu_2026-12-15/RESULTS.md),
cooperative search achieved 284 Top-1 hits against 268 for independent MC
over 820 matched attempts. The paired interval includes zero, and median
process time increased. Keep independent MC as the default. The report
identifies its development build. Held-out qualification remains open.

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
  [Ledger through #298 at `fb1cb16d`](docs/handoffs/2026-12-13/integration-queue-drain.md#post-wave-4-main-evidence-2026-12-14)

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
  [Wave 4 ledger](docs/handoffs/2026-12-13/integration-queue-drain.md#wave-4-main-evidence-2026-12-14)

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
  [Wave 3 ledger](docs/handoffs/2026-12-13/integration-queue-drain.md#wave-3-main-evidence-2026-12-14)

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
- [End-of-wave ledger](docs/handoffs/2026-12-13/integration-queue-drain.md#end-of-wave-main-evidence-at-195046-utc)

## Verified state — 2026-12-13, Wave 2

The bullets below are the historical snapshot at 18:31 UTC, before #211 merged. Their counts are
superseded by the end-of-Wave-2 state above.

- This snapshot was taken at 2026-12-13 18:31 UTC, after the #266 post-merge run, with 51
  implementation PRs open. The merged baseline was `eb1022badb`, through
  [#266](https://github.com/eightmm/FerrumDock/pull/266). Wave 2 merged #217, #273, #221, #240
  and #266 in that order. #237 stayed held pending #209.
- #217 and #273 shared direct finalization. The geometry check ran only after a
  performed refinement, so `dock --refine-direct none` had no final geometry check, as `status`
  and [Result dataset](docs/result-dataset.md) state.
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
  [Wave 2 ledger](docs/handoffs/2026-12-13/integration-queue-drain.md#wave-2-main-evidence-2026-12-13)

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
  `--parquet-dir`. [WS04](docs/workstreams/04-search-effort-accounting.md)
- #235 adds partial automatic ragged packing for single-device CUDA `screen` with
  host-controlled MC and the default local solver. It packs an eligible mixed subset only when
  the planned group count drops.
  [WS05](docs/workstreams/05-resident-heterogeneous-gpu.md#mixed-compatible-subset-in-automatic-host-ragged-packing)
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
  [Wave 1 ledger](docs/handoffs/2026-12-13/integration-queue-drain.md#wave-1-main-evidence-2026-12-13)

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
  [Wave 0 ledger](docs/handoffs/2026-12-13/integration-queue-drain.md#wave-0-main-evidence-2026-12-13)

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
  [WS29-G live audit](docs/ws29g-conformance-audit-2026-12-10.md)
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
  [Policy study](benchmarks/results/t03_t04_t11_policy_2026-12-10/RESULTS.md) ·
  [Multi-GPU report](benchmarks/results/multigpu_validation_2026-12-10/RESULTS.md)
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
  [LGA archive update](docs/workstreams/24-native-population-search-and-ensemble.md#g04-archive-update-pilot-2026-12-08)
- Screening admission now charges measured retained ticket bytes against an
  operational host budget. Process RSS is measured separately. Eligible fresh
  single-device Linux CUDA screens can overlap two artifact writers.
  Single-seed CPU Vina/Vinardo grid search with full-archive S0 rescoring
  writes Parquet preview-2, with separate rankings and independent CPU FP64
  S0 replay.
  [Measured-byte admission](https://github.com/eightmm/FerrumDock/pull/133) ·
  [Output workers](docs/output-worker.md) · [Result dataset](docs/result-dataset.md#mixed-profile-cpu-rescore-preview)
- FerrumScore S0 CUDA supports direct values and Cartesian gradients,
  opt00 local solves through Rust APIs, and single-seed `dock --backend cuda --scoring ferrum-s0`
  with host Monte Carlo and device opt00 cohorts. Explicit-start S0 CSA and
  LGA are opt-in library APIs with CPU FP64 output replay. AD4 CUDA supports
  native analytic grids and opt00 grid minimization. The separate imported-map
  intermolecular comparison was within 4.30 × 10⁻⁵ kcal/mol of AutoDock 4.2.6
  on three pinned poses. AD4 docking and screening remain open.
  [FerrumScore CUDA](docs/workstreams/23-native-ferrumscore-cuda.md) ·
  [AD4 CUDA](docs/workstreams/22-native-ad4-cuda.md)
- The `score-complex --native` prototype covers CPU direct Vina/Vinardo
  on restricted 3D SDF and explicit-H single-residue glycine PDB inputs.
  For 1STP seed 45, the pocket audit recovered a hit by reallocating
  starts to the primary pocket. The panel-wide contribution remains unmeasured.
  [Native preparation](docs/workstreams/29f-native-preparation-pipeline.md#c1-cpu-direct-prototype) ·
  [Merged pocket audit](https://github.com/eightmm/FerrumDock/pull/141)
- Multi-pocket CPU docking defaults to equal starts. The opt-in
  `--pocket-start-allocation primary-weighted:ID` prioritizes a named pocket
  within the same reserved budget. Across all 20 replay seeds on 1STP,
  weighting recovered 12/20 top-1 hits within 2 Å versus 10/20 for equal
  allocation. One target with a crystal-derived primary pocket and unequal
  realized work makes this inconclusive for a default change.
  [Pocket allocation contract](docs/cli-and-artifacts.md#multi-pocket-dock-on-prepared-inputs) ·
  [Paired replay](benchmarks/results/pocket_start_allocation_2026-12-09/README.md)
- The release capability matrix for candidate `d92e7c3` merged with 147 rows.
  It records 19 passed,
  one passed with the `mc_steps_per_chain` manifest defect, 64 blocked,
  58 unrun and five unsupported. FD-013 qualification remains open.
  [Release matrix](benchmarks/results/release-capability-evidence-d92e7c3.md) ·
  [Release checklist](docs/release-checklist.md#release-capability-evidence) ·
  [Consolidated results](docs/results-summary-2026-12-08.md)
- The dock manifest now records requested MC steps per chain. A separate
  Linux test fix synchronizes child-spawning and journal-lock tests to avoid
  pre-exec descriptor inheritance. The synchronization is confined to
  tests and production journal behavior is unchanged.
  [Manifest fix and smoke](docs/release-checklist.md#release-capability-evidence) ·
  [Journal test fix](https://github.com/eightmm/FerrumDock/pull/145)
- The pinned Rust 1.85.1 build at `8969cd7` ran `status` and command help.
  The capability rows list CUDA AD4 grid minimization and direct S0 docking.
  The trailing `status` gaps text still lists both implementations as open.
  [CLI capability output](crates/fd-cli/src/main.rs)
- For prepared inputs, `dock --pocket-set` accepts explicit boxes with common
  reference ranking (MP-1), and `receptor-sidechains` generates fixed-backbone
  side-chain members (SC-0). `screen --resume` starts or recovers a matching
  Linux task journal. `doctor` reports device and binary diagnostics.
  `--backend` selects CPU or CUDA, `--device-ordinal` selects a single device,
  and `screen --devices` accepts a device list. [CLI help and dispatch](crates/fd-cli/src/main.rs) ·
  [Pocket ranking](crates/fd-cli/src/dock/pockets.rs) ·
  [Side-chain generation](crates/fd-cli/src/receptor_sidechains.rs) ·
  [Screen journal](crates/fd-cli/src/screen_journal.rs)
- Experimental CPU direct FerrumScore S2 adds π stacking, cation–π and
  halogen bonding with declared features and explicit parameters. Prepared
  single-complex `dock --refine-scoring` selects S0, S1 or S2 for CPU FP64
  direct rescoring or minimization after Vina/Vinardo search.
  [S2 contract](docs/ferrumscore-effdock.md#declared-s2-cpu-reference) ·
  [Refinement](https://github.com/eightmm/FerrumDock/blob/acd814a656ee1d2f961a9d985ac10661b946b30c/crates/fd-cli/src/dock/ferrum_refine.rs)
- Host-controlled MC remains the ordinary default. RE-BH R2 adds steric
  Hamiltonian exchange arms to the benchmark and library. Native CUDA
  `dock --resident-csa` and `--resident-lga` are opt-in for prepared Vina/Vinardo
  pairs on 64-bit Linux with `opt00`, seeded Halton starts and direct RMSD.
  The recorded G04 workload ran slower with resident LGA than with
  host-controlled CUDA LGA. [RE-BH benchmark protocol](benchmarks/search_policy_protocol.md) ·
  [Native population search and evidence](docs/workstreams/24-native-population-search-and-ensemble.md)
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
  [Panel report and limitations](benchmarks/results/search_policy_rebh_2026-12-07/RESULTS_SUMMARY.md) ·
  [Historical Vina comparison](benchmarks/fd008_upstream_comparison.md)
- Separate comparator stages measured Vina 1.2.7, FerrumDock CPU/CUDA and
  AutoDock-GPU 1.6 on the same 24 development targets and ten seeds.
  AutoDock-GPU reused the earlier arms and used covering AD4 grids with
  separate map preparation timing. The different budgets leave matched-effort
  speedup against Vina or AutoDock-GPU unestablished. GNINA and Uni-Dock
  were not installed in the benchmark environment and were not compared.
  [Vina and FerrumDock results](benchmarks/results/external_comparator_2026-12-08/RESULTS.md) ·
  [AutoDock-GPU results](benchmarks/results/autodock_gpu_comparator_2026-12-08/RESULTS.md)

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
  [Snapshot coverage and deadline control](benchmarks/results/snapshot_coverage_fixed_time_2026-12-09/RESULTS.md)

## Mission

FerrumDock is a Rust-hosted, CUDA-native empirical molecular docking engine for
structure-based drug discovery. Deliver reproducible, high-throughput protein–
small-molecule docking for both one receptor/many ligands and many independent
receptor–ligand pairs. Make routine inputs easy to prepare and make additional
empirical scoring functions and optimizers easy to
integrate without rewriting the search engine.

Correctness and speed are joint requirements. Measure GPU execution and
docking quality against pinned GNINA, Vina, Uni-Dock and relevant Vina-GPU
or AutoDock-GPU modes using their applicable workloads.

## Product requirements: minimal installation and portable execution

Owner direction (2026-12-04; proposed requirements, not a support claim).
The default product should be one downloadable native executable per supported
OS/CPU target, usable without a local source or CUDA kernel build. Prioritize
Linux x86_64 and the same binary for CPU and supported NVIDIA GPUs. No mandatory
CUDA Toolkit, nvcc, Python/Conda, RDKit/Meeko, external docking executable, or
container for qualified native operations. A supported GPU mode still requires
the compatible installed NVIDIA driver; CPU mode must work without any GPU or
driver. No silent fallback from explicitly requested CUDA to CPU.

Minimize external dependencies and maintain one Rust workspace. Keep core
chemistry, conformer generation, scoring, search, runtime and device kernels
native; reuse audited general-purpose dependencies only for justified needs
(e.g. Arrow/Parquet and compression). Distinguish build-only dependencies
from user-installed runtime dependencies. Pin and audit versions, licenses,
data and toolchain compatibility; embed validated kernels and distributable
parameter data. Preserve locked offline builds after provisioning. The
separate CUDA Rust compiler/toolchain is maintainer-only for PTX regeneration.

Reduce GPU-model dependence by retaining a generic forward-compatible PTX
baseline (currently sm_75, PTX ISA 7.0) and selecting compatible kernel
mapping, solver and batch/workspace layout internally using actual device
capabilities and resources, not GPU marketing names or manual compile flags.
Specialized kernels may be bundled only when measured and qualified against
the same scientific contract; generic fallback within CUDA must be explicit
in provenance. Do not change search budget, numerical semantics or retained
results merely to fit a device. CPU uses the same scientific core; preserve
independent FP64 references and portable CPU baseline. Future auto backend
selection is evidence-gated and resolved before work; existing explicit
backend behavior remains unchanged.

Release gates: clean-machine CPU execution with no driver or compilers;
GPU execution from the same packaged binary with driver only; reproducible
build identity and checksums, measured OS/CPU/driver/compute-capability
support matrix, clear installation guidance and qualified `doctor` diagnostics,
license and dependency notices. Current historical hardware evidence does
not qualify every GPU generation. Current release scope is Linux x86_64 CPU and NVIDIA CUDA only. AMD/HIP,
Apple Metal, Intel/OpenCL/Vulkan and other GPU backends, as well as other
OS release targets, are explicitly out of scope; do not create parallel
implementation workstreams for them. Older-than-target NVIDIA devices
require separate justification and live tests.
No universal GPU/driver compatibility or fully static binary claim.

Implementation contract: [WS30 — portable single-binary deployment](docs/workstreams/30-portable-deployment.md).
Coordinate existing FD-013 / #31 release, #50 policy, #51 conformance, #52
operational qualification, #54–59 canonical Parquet and #60–67 native chemistry
work through the existing runtime and release infrastructure. The Linux x86_64
package and user-level installer are implemented. The packaging workflow
checks reproducibility and limits internal artifact upload to private
repository runs.
[Release workflow](.github/workflows/release.yml) · [Installer](tools/release/install.sh)

D-015 resolved project licensing on 2026-12-07 in PR #108. FerrumDock-owned
code uses Apache-2.0, third-party terms apply to their respective material,
and the workspace sets `publish = false`. Public distribution still requires
FD-013 clean-machine and reproducibility evidence, final bundled PTX and
cuda-oxide notices, confirmation of banner redistribution rights, and verification
that archives carry the applicable CC BY 4.0 Richardson Top8000 attribution,
license, upstream README and input checksums.
[License](LICENSE) · [D-015 decision](docs/open-decisions.md#d-015--q-019-resolution) ·
[Third-party notices](THIRD_PARTY_NOTICES) ·
[Release checklist](docs/release-checklist.md#5-license-provenance-and-dependency-notices)

## Product scope

| Experimental baseline | Follow-up gates | Deferred |
| --- | --- | --- |
| Rigid protein receptor, ordinary flexible small molecule, explicit box and declared prepared graph | Validate selected raw preparation workflows, source mapping and chemistry profiles with pinned tools | Flexible receptor, covalent docking, generalized protein or pocket prediction |
| CPU/CUDA Vina/Vinardo-form scoring, host MC and independent local optimizers, AD4 direct and grid references, CUDA AD4 grid opt00 | Upstream per-term and derivative comparisons, AD4 docking and screening, measured optimizer and geometry-scaling experiments | Neural gradients and learned search |
| Prepared single-complex docking, one/many-receptor screening, optional prefetch and output workers, measured-byte admission, mixed-ligand CUDA MC and static CUDA sharding | Broader multi-GPU, heterogeneous resident MC and pipeline qualification, supported packaging | UI, web service and cluster orchestration |
| External preparation, restricted native raw scoring and native empirical final refinement, standalone Python preparation and comparison tools | Live chemistry bridge and engine comparator runs, versioned support and reproducible latency/throughput | Trained ML weights and model integration as separate work |

Formats describe the records the parser accepts. Chemistry profiles determine
which molecules can be prepared, scored and docked. Metals, cofactors, waters,
macrocycles, peptides, modified residues, salts and ambiguous state or stereo
require explicit preparation policies and evidence.

## Target architecture

```mermaid
flowchart TD
    A[Raw receptor and ligand records] --> B[Optional preparation workers]
    P[Validated prepared inputs] --> C[fd-chem canonical prepared graph]
    B --> C
    C --> D[Scorer-specific validated typed arrays]
    D --> E[Bounded ready queues and compatible microbatches]
    R[Immutable receptor grid cache] --> F[Device-local GPU workers]
    E --> F
    F --> G[GPU-resident MC and local optimizer target]
    G --> H[Candidate ranking and CPU output workers]
    H --> I[Pose files and task/attempt manifest]
    I --> J[Reproducible benchmark evidence]
```

Random-start MC defaults to host control for initialization, mutation and
acceptance. CUDA supports grid construction and batched local solves per ligand.
CUDA Monte Carlo with Halton starts automatically selects the resident
controller. Resident search keeps its state and supported search steps on the
device.
`screen` supports optional prepared-input prefetch and bounded CPU output
writers. With a multi-ordinal list, it uses deterministic static shards and
each nonempty shard owns its CUDA session, grid cache and workspaces on its
worker thread. Preserve the independent scoring, search, optimization and
execution contracts as the device path evolves.
Rust-authored bundled PTX is the sole current CUDA kernel backend and provenance
(`rust-bundled`); the seven-file CUDA C++ implementation and its PTX were removed
by the authorized O17 cutover. Historical CR-08 parity/performance evidence remains
in its report and does not establish wider validation. O17 does not claim
Compute Sanitizer or broader CUDA validation. The CLI also supports explicit
`--resident-mc` selection. [CUDA Rust migration](docs/cuda-rust-migration.md)
[Architecture](docs/architecture.md), [CUDA contract](docs/cuda-backend-spec.md),
[Scoring extensions](docs/scoring-extension-spec.md)

## Workspace and implementation evidence

The six workspace crates include a CLI with locked Arrow, Parquet and compression dependencies for result datasets. Fetch the locked dependencies before building offline. `rust-toolchain.toml`
pins the host to Rust **1.100.1**, the only host compiler. All six crates
inherit the workspace `rust-version = "1.100.1"` and use edition 2021. The CUDA device
generator keeps its separate Rust 1.99.1 pin. All five CPU crates use `#![forbid(unsafe_code)]`.
`fd-cuda` uses `#![deny(unsafe_code)]` with its sole allowance on
`crates/fd-cuda/src/driver.rs`. CPU builds need no CUDA toolkit. CUDA
execution loads the driver and JITs bundled PTX.
[Workspace](Cargo.toml), [Lockfile](Cargo.lock), [Toolchain](rust-toolchain.toml),
[CUDA crate](crates/fd-cuda/src/lib.rs), [Driver](crates/fd-cuda/src/driver.rs)

The table records the earlier December integration evidence and historical performance figures.
The verified state above records later adoption.

| Component | Integration evidence |
| --- | --- |
| `fd-core` | Pose, torsion kinematics and fixed chart; `apply_pose`/`project_gradient` use a stack-only fragment-tree pass (`apply_pose_reference`/`project_gradient_reference` remain the oracle and the fallback for non-finite intermediates or more than 64 torsions). PR #13 adds `geometry_metric` and a scaled-objective CPU reference. Molecular and CUDA optimizer integration remain open. [Geometry experiment](docs/geometry-aware-optimizer.md) |
| `fd-chem` | Strict `fdmol-v1` + PDBQT import, contextual typing, provenance and `prep_adapter`. The inspection gateway accepts PDB, PDBQT, SDF V2000/V3000, mmCIF `_atom_site` and single-frame XYZ. XYZ reports `inspected-only`. [Input contract](docs/prepared-input-spec.md), [Adapter runner](crates/fd-chem/src/prep_adapter.rs) |
| `fd-scoring` | Analytic Vina/Vinardo energy and derivatives, `grid_binning` `ReceptorCellList` accelerated, parallel/ligand-type-masked FP64 receptor grids (`grid`, `build_for_ligand_types`, `ad4_grid`), CPU AD4.2 pair scoring, CPU FP64 AD4.2 trilinear grid (`ad4_grid`, FD-014.03) and strict AutoGrid `.map` parser/evaluator (`ad4_map`, Wave M), composable CPU terms plus element radial (`ElementRadialProfile`) and feature (`ElementFeatureProfile`) profiles (`custom`), and fixed-parameter empirical scoring extensions. FD-003.04 records four crystal poses, Vinardo grid convergence and GPU 8 Å cutoff evidence. Opt-in distance `restraints` (`evaluate_*_restrained`, prepared-evaluator `with_restraints`) and `PreparedGridEvaluator`/`PreparedDirectEvaluator` with `GridEvalScratch`. Per-term and gradient parity, AD4 docking and upstream Vina splines remain open. [Validation](docs/compatibility-and-validation.md#92-vinardo-127-crystal-pose-comparison), [Cutoff evidence](docs/compatibility-and-validation.md#93-gpu-grid-8-a-cutoff-residual-root-cause) |
| `fd-optim` | CPU optimizer reference, host-controlled MC (`run_mc_search` and exact-parity batched `run_mc_search_batch`), experimental library `csa` and Wave N `lga` (`LgaConfig`, `run_lga_search`, `StrategyConfig::Lga`), candidate diversity, scheduling and streaming. FD-009 covers four complexes, seeds 42–44 and L-BFGS histories 3/5/7. BFGS+Armijo (`opt00`) remains the default. Opt-in library additions not wired into the CLI: `stratified_init` (Halton start poses), `geom_precond` (`minimize_preconditioned_bfgs`/`_lbfgs`, zero-allocation scaled objective) and an early-exit symmetry RMSD in `cluster_top_k` (`automorphism_rmsd_below`, identical greedy result). [Optimizer comparison](benchmarks/fd009_optimizer_report.md) |
| `fd-cuda` and `kernels/` | Rust PTX CUDA driver, device grid build, `opt00`–`opt03` local solvers, shared-grid `cross_ligand` solver with identical-ligand packing, and `multi_gpu` library coverage with one live GPU and simulated 2/4-device tests. PR #12 `heterogeneous` adds checked host ranges for different ligands. Waves H–N+ add `coop_dispatch`, `resident_mc`, `mc` (`GpuMcWorkspace::init_chains_with_specs` + `ChainInitSpec` and `estimate_workspace_device_bytes`), `GridKey` kernel/PTX SHA-256 provenance (`grid_ptx_sha256`), host-only `hetero_dispatch` planning, `resource_mgr`, `async_exec`, and the historical 48-run CR-08 comparison ([report](benchmarks/cr08_rust_vs_cpp_report.md)); Wave O21 adds compatible same-grid launches spanning distinct ligand layouts. [Kernel notes](kernels/README.md), [Device search increment](docs/device-resident-search-next.md) |
| `fd-cli` | Includes multi-threaded CPU/CUDA `dock` (default `dof-scaled-v1` `--mc-steps auto` / `--local-evals auto`, `--cpu-threads`, `--seeds`/`--num-seeds` with `fd-dock-multiseed-v1` and homogeneous GPU packing) and `screen` (compatible homogeneous and mixed-ligand GPU packing), `dock`/`screen --refine-direct` / `--refine-top-k`, prepared CPU evaluators in `dock`/`screen` (byte-identical outputs; whole-process CPU `dock` 3.5–15.7× faster on the four pinned complexes, [addendum](benchmarks/unidock_comparison_report.md)), manifest `pose_geometry`, multi-seed `ensemble_poses`, CUDA with sole Rust PTX and `rust-bundled` provenance, internal solver/kernel selection, equal and adaptive ensemble search with bounded CPU and multi-device CUDA workers, and automatic resident MC for CUDA Halton docking, explicit manifest provenance (`cuda_kernels`, `search_execution`, `rng_policy`), `prepare-input` and `score-pair --ad4`. PRs #7/#9/#11 introduced `--prep-prefetch`, scheduler memory budgets, `--devices` and `--output-worker`. FD-008.04 records 86 CUDA and PyPI `vina 1.2.7` runs. FD-010 measurements cover the single-device per-ligand path. [CLI inventory](docs/cli-and-artifacts.md#1-current-command-surface), [Docking comparison](benchmarks/fd008_upstream_comparison.md), [Screening report](benchmarks/fd010_screening_report.md) |
| Optional Python tools | PR #8 `tools/prepare_input.py` uses pinned RDKit/Meeko for selected PDB, SDF and SMILES. Its standalone CLI differs from the Rust adapter protocol. PR #10 `benchmarks/compare_engines.py` records prepared single-complex latency against local FerrumDock and optional GNINA/Uni-Dock binaries. Policy tests run without external packages. Live pinned bridge and representative external comparator qualification remain pending. [Preparation bridge](docs/raw-preparation-bridge.md), [Benchmark runner](docs/external-benchmark-runner.md) |

Wave H–N also integrate tested library and tool components at this revision;
their presence does not add CLI subcommands or imply end-to-end validation:

- `fd-cuda`: [Rust PTX and manifest](kernels/rust-ptx/manifest.json),
  `coop_dispatch`, `resident_mc`, host-only `hetero_dispatch` planning,
  `resource_mgr` and `async_exec`. CR-07 supplies bounded device MC chunks
  (exposed in CLI via opt-in `dock --resident-mc` and `screen --resident-mc` in
  Waves M–N); default CLI search remains host-controlled with Rust PTX.
- `fd-scoring`: `oracle`, `grid_binning` (used by `grid` and `ad4_grid`),
  `plugin_registry` and `ad4_map`; `fd-chem`: `stereo` and `roundtrip`.
- `fd-optim`: symmetry-aware `rmsd`, `cache`, `checkpoint`, `csa`, `lga`,
  `search_strategy`, `geom_precond`, `telemetry`, `slurm_shard` and
  `decoy_dataset`; `fd-cli` library: `screen_intake` and `research_api`.
- [Pareto protocol](benchmarks/pareto_protocol.py) is a standalone benchmark
  tool. These modules have unit or integration coverage, not evidence of a
  supported CLI workflow or a benchmarked speedup.

A separate controlled CPU search pilot (2026-12-03, runtime source `105f29b`)
adds shared explicit initial poses and an instrumented example comparing MC,
LGA and CSA on four prepared fixtures. All 432 fixed-evaluation/fixed-search-time
runs were completed and audited. LGA led Top-1 recovery in this small pilot;
CSA showed different per-complex and Top-9 behavior. Native interrupted-local
evaluation accounting remains approximate, and no search/local-optimizer
default or GPU capability is promoted. The production integration and broader
validation gates remain open.
[CPU comparison report](benchmarks/search_policy_cpu_report.md),
[frozen protocol](benchmarks/search_policy_protocol.md).

`screen` resolves argument, manifest-content and output-conflict checks
(exit 2) before probing a multi-device list. Missing/unreadable manifest
files and CUDA discovery or invisible ordinals are execution errors (exit 1).
One ordinal selects single-device execution. Two or more visible ordinals
select static sharding by default, with batch rows in manifest order. On
2026-12-10, source `3ff0aa7` passed the live task-identity test for static and
dynamic screen routing on two RTX 5070 Ti GPUs and on two RTX 4070 Ti SUPER GPUs.
For static resident Vina MC on the 32-task prepared workload, the two-device
arm was 1.74× as fast as the one-device arm on RTX 5070 Ti and 1.72× as fast on
RTX 4070 Ti SUPER, by median paired wall-time ratio. Each hardware pair ran on
one node with two paired repeats and matching realized work and artifact
hashes within each pair. Four-device scaling, dynamic-schedule throughput and
this workload on other GPU types remain unverified. The RTX 4070 Ti SUPER
single-device CR-06 cooperative optimizer check failed.
[Multi-device runtime](docs/multi-device-runtime.md), [CLI tests](crates/fd-cli/tests/screen_cli.rs),
[Two-device validation](benchmarks/results/multigpu_validation_2026-12-10/RESULTS.md)

## Filesystem and subprocess contracts

- On Linux, preparation output opens use
  `O_NOFOLLOW | O_NONBLOCK` and require regular files. Preparation validates
  opened files under the captured output root with `/proc/self/fd` checks.
- Adapter scratch directories use `0o700` and private input/log files use
  `0o600` on Unix. The Rust runners invoke the selected executable directly.
  Preparation uses file-backed stdout/stderr, polls child status and enforces
  limits. It kills and reaps a still-running child on timeout or live output
  overflow; post-exit log checks can also return OutputTooLarge. Executables
  run with the caller's permissions.
- Under `#![forbid(unsafe_code)]`, `prepare-input` records directory
  identities as `(dev, ino)`, stages each output as a `create_new` (`0o600`)
  temp file that is written and synced, then publishes the PDBQT followed by
  `molecule.fdmol` with an atomic no-clobber `std::fs::hard_link`, so a partial
  file is never visible at the destination. The staged descriptor stays open
  until the guard drops, and the staged inode is checked before linking. Each
  published file's `(dev, ino)` is recorded for rollback immediately. On Linux
  `publish()` reopens `dest` with `O_NOFOLLOW | O_NONBLOCK`, verifying
  `(dev, ino)` and `/proc/self/fd` containment under the output root, before
  bounded byte-for-byte comparison against `prepare_molecule`'s output. Then
  `confirm_published()` performs a separate `O_NOFOLLOW | O_NONBLOCK` reopen
  confirming the verified `(dev, ino)`, exact `/proc/self/fd` equality
  (`<canonical output dir>/<relative path>`), and unchanged parent directories
  before committing rollback. Safe `std::fs` exposes path-based
  `create_dir`/`create_new`/`hard_link`/`remove_file`, not raw
  `openat`/`linkat`/`unlinkat` FFI, so per-file link visibility at the
  destination is atomic and no-clobber (`hard_link`). Parent directories are
  not fsynced, and a crash between publishing the PDBQT link and
  `molecule.fdmol` can leave an orphaned PDBQT that makes retries reject
  `AlreadyExists` rather than overwrite. Protection against a concurrent
  same-UID process mutating `--out-dir` or staged temp paths (including a
  narrow check-then-unlink race in rollback) is best-effort.
  [Preparation CLI](crates/fd-cli/src/prepare_input.rs)

[CLI and artifact checks](docs/cli-and-artifacts.md#5-failure-cancellation-and-output-integrity),
[Preparation adapter tests](crates/fd-chem/tests/prep_adapter_tests.rs),
[CLI tests](crates/fd-cli/tests/cli.rs)

## CI and verification matrix

| Lane | Checks and boundary |
| --- | --- |
| [Rust CI](.github/workflows/ci.yml) | One Ubuntu CPU job with a 30-minute limit. Pinned host Rust 1.100.1, the only host compiler, fetches locked dependencies and runs formatting, strict Clippy, locked offline workspace tests, the FD-009 and search-policy example tests, the release installer and notices checks (`py_compile` of `tools/release/notices.py` and `tools/release/package.py`, `bash -n` of `install.sh` and `package.sh`, and `unittest` discovery in `tools/release`), the internal release archive, its driver-free smoke, the PyArrow cross-read and CLI smoke checks. The package comparison stays manual or tag-only. The toolchain is installed into a job-unique `RUSTUP_HOME` under `RUNNER_TEMP` so image-preinstalled toolchains are never modified |
| [Preparation policy](.github/workflows/preparation-policy.yml) | Path-filtered Python syntax and unittest checks. Live RDKit/Meeko execution has a separate gate |
| [Benchmark policy](.github/workflows/benchmark-policy.yml) | Path-filtered Python syntax and metric unit checks. Live pinned GNINA/Uni-Dock execution has a separate gate |
| [Explicit live GPU lane](docs/release-checklist.md#4-cpu-vs-gpu-validation) | Recorded one RTX PRO 6000 Blackwell Max-Q (CC 12.0), driver 580.178.04, CUDA Driver API 13000 (13.0). Runs ignored device tests on assigned hardware outside CPU CI. Current counts and revision-specific results are in the [release checklist](docs/release-checklist.md#3-recorded-verification-2026-12-02) |

CI trigger scope on 2026-12-14 covers the three workflows above. Each keeps its original
`pull_request` events and applicable path filters, so pull requests still test the PR
merge result. Pushes to `main` and all tag pushes still start these workflows. Pushes to
other branches do not start them, including when a pull request is open for that branch.
The release workflow is unchanged. The `reference` job keeps its 30 minute timeout and
each Python policy job keeps its 5 minute timeout. The pre-change GitHub `reference` job
duration is 1113 s in push run 49210305363 on head `b3961be5` and 1106 s in
`pull_request` run 49210310786 on the PR merge result for that head. These hosted
durations are pre-change observations and make no claim about hosted timing after the
change.

The workspace `Cargo.toml` adds test-profile overrides only. Since #298 they are
`debug = 0`, `opt-level` 2 for `fd-core` and `fd-scoring`, and 1 for `fd-optim`
and `fd-cuda`, the small `fd-cuda` host build script included. Debug
assertions, overflow checks, the release and `dev` profiles, CUDA kernels,
scientific defaults and budgets keep their existing behavior. One local cold comparison on
2026-12-14 at `b3961be5` with Rust 1.85.1, 3 build jobs, 3 test threads and a
fresh target directory per run timed `cargo test --workspace --locked --offline`
at 547.811 s with default settings and 223.425 s with the overrides then in place. Both runs
reported 1400 passed and 104 ignored with matching test identities. This single
local CPU test-suite measurement makes no docking, GPU or hosted CI performance
claim.

**Test timing after Wave 4, 2026-12-14.** #288 shrank repeated test setup and
uses a focused build identity probe. Later PRs shared fixtures and host code, and
#298 added the `fd-cuda` test override. The observed GitHub `reference` job on
main took the durations below. Host Rust was 1.85.1 for #287 and #288 and 1.100.1
for the rest. Runner variability and several overlapping changes allow no causal
speedup claim.

| Main merge | Run | Job | CPU step |
| --- | --- | --- | --- |
| #287 | 49308469317 | 687 s | 427 s |
| #288 | 49313604139 | 498 s | 283 s |
| #294 | 49378762249 | 406 s | 215 s |
| #297 | 49394096604 | 480 s | 246 s |
| #298 | 49402344227 | 374 s | 193 s |

For #298 a local CPU-only `fd-cuda --lib` trial gave 89 passed and 21 ignored
with an identical inventory in both settings. Warm runs took 9.68 and 9.69 s with
the previous profile and 3.39 and 3.37 s with the `fd-cuda` override given on the
command line. From an empty target, the cold `cargo test` wall time, compilation and
execution included, was 21.90 s with the previous profile, 16.81 s with the override and
16.49 s for the candidate itself. Compilation alone took 12.22, 13.43 and 13.11 s in the same
order, so compile time rose slightly with the override and the candidate.

A local equal CPU comparison on one host used Rust 1.100.1, locked offline, 3
build jobs and 3 test threads. Each timed run covered `cargo test --workspace`
and the 395 Python `benchmarks/tests` cases with the usual 4 environment skips.
Other local builds were paused, and each tree had its own empty target and two
warm totals. All baseline test names and outcomes were retained. #297 and #298
each have three more passing Rust cases than #293, and leftover temporary directories went from 12 to
zero.

| Main merge | Cold total | Warm totals | Warm mean |
| --- | --- | --- | --- |
| #293 | 178.66 s | 124.99 s, 125.34 s | 125.165 s |
| #297 | 171.45 s | 118.32 s, 118.13 s | 118.225 s |
| #298 | 172.68 s | 111.53 s, 112.16 s | 111.845 s |

An earlier #293 and #297 comparison overlapped other integration builds. Its warm
means were 128.65 and 130.315 s, so #297 was 1.29% slower there, with Rust user
CPU at 255.215 and 241.80 s. Its single empty-target comparison under load took
178.78 and 198.39 s. These local timings support no docking, GPU, hosted CI or
deployment performance claim.

**Release installer and notices checks, 2026-12-15 UTC.** The `reference` job lists a syntax and `tools/release` test discovery step. Locally on `af6e61a5` with Python 3.12.3, `python3 -B -m unittest discover -s tools/release -v` ran 24 tests that passed in 0.471 s, and the syntax checks plus that test invocation took 0.724 s together. This is a local measurement only. It makes no hosted timing claim, no claim about earlier runs of the new step, and no installation or FD-013 qualification claim.

**CI incremental state, 2026-12-15 KST.** The `reference` job now sets
`CARGO_INCREMENTAL=0` to avoid generating incremental intermediate files in its
ephemeral runs. Developer local defaults are unchanged. A controlled local comparison
at `92d87c7d` used Rust 1.100.1 on a Linux x86_64 CPU, 3 build jobs, 3 test threads
and a fresh private target and isolated ext4 tmp for each run of
`cargo +1.100.1 test --workspace --locked --offline`. Runs alternated in the order
default, disabled, disabled, default and took 143.30, 138.03, 133.51 and 156.94 s.
The default mean was 150.12 s and the disabled mean was 135.77 s. With no other tasks
in the target, `du -sb` put the target directory at about 2.53 decimal GB by default
and 1.08 decimal GB when disabled. All runs reported identical named results with
1521 passed and 86 ignored. This measures only the workspace test command and
makes no hosted speedup, warm-build, release or causal claim.

On clean `main` baseline `53b663e` with Rust 1.85.1, the release workspace run
passed **499 passed, 0 failed, 33 ignored**, the separate `fd009_optimizer_bench`
example passed **3/3**, Python policy suites passed **19** (`tools/tests`) and
**18** (`benchmarks/tests`), and the single-GPU RTX PRO 6000 Blackwell suite
passed **83/83** (`fd-cuda`), **7/7** (`dock_real_pdb`), and **3/3**
(`screen_cli`, skipping `live_two_device_screen_preserves_task_identity` on the
one-GPU host). Live pinned chemistry and external-engine runs are tracked
separately.
[Recorded verification](docs/release-checklist.md#3-recorded-verification-2026-12-02)

Separate validation gates remain for trained ML weights, upstream Vina spline
tables, broader multi-GPU scaling, and representative mixed-ligand and
matched-quality resident search. [Open decisions](docs/open-decisions.md) ·
[Release checklist](docs/release-checklist.md)

## Execution roadmap

Choose a reviewable increment within an assigned workstream. Reuse the
existing scheduler, graph and numerical references. Record evidence in the
detailed backlog and preserve revision-specific benchmark reports.

| Lane | Next increment | Completion gate |
| --- | --- | --- |
| FD-007/010 GPU throughput | Qualify mixed-ligand CUDA dispatch, block-parallel solvers and resident MC on live devices | Matching CUDA source and PTX, mixed-size per-ligand parity, stable RNG and effort accounting, live device tests |
| FD-010/011 runtime | Validate the integrated prefetch, sharding and output stack. Measure capacity/latency and evaluate dynamic routing | Slow producer/writer and drain tests, bounded actual memory, per-task ledgers, 1/2/4-GPU workload evidence |
| FD-001/003 and preparation proposals | Validate the standalone bridge with pinned backends and widen the typing oracle | Exact graph, charge/H and atom-map checks, explicit rejection of ambiguous inputs, independent per-term comparison |
| FD-008/009/010 comparison | Extend the development baselines with matched-quality external comparisons, then add real screening and paired-batch workloads | All seeds and failures, validated RMSD, matched quality/time curves and end-to-end stage timing |
| CR-08 CUDA Rust cutover (with FD-004/006/007/009/010/011/013) | Owner-authorized O17 selected Rust PTX as the sole backend despite unresolved historical Rust-vs-C++ trajectory and quality differences in the Wave L 48-run [CR-08 report](benchmarks/cr08_rust_vs_cpp_report.md). This is a backend cutover decision, not evidence that the broader parity gates passed. | Historical gate evidence and current scope in [CUDA Rust migration](docs/cuda-rust-migration.md); `rust-bundled` is the sole provenance. Compute Sanitizer is unavailable on the O17 host; broader CUDA validation remains open. |
| FD-009 optimizer | Expand the L-BFGS budget study and integrate the geometry metric into the CPU molecular reference for an isolated ablation | Fixed-chart derivatives and budgets, matched-start and matched-quality comparisons before default changes |
| FD-014/013 | Validate additional scorer/device combinations, package an approved subset and complete native empirical profiles | Profile-specific typing and derivatives, reproducible installation, license and notices, validated score IDs/units/direction; CUDA support matrix |

Documentation drafts track the following gates against the merged baseline.

| Draft | Next gate |
| --- | --- |
| [#110](https://github.com/eightmm/FerrumDock/pull/110) | Complete the matched R2 exchange ablation with charged cross-objective evaluations and held-out evidence before search-policy promotion. |
| [#111](https://github.com/eightmm/FerrumDock/pull/111) | Retired with FerrumScore on 2026-12-14. |
| [#112](https://github.com/eightmm/FerrumDock/pull/112) | Extend AD4 CUDA from analytic-grid opt00 minimization to docking and broaden pinned classical scorer parity. |
| [#113](https://github.com/eightmm/FerrumDock/pull/113) | Profile registers, occupancy and data movement under matched work, then qualify resident mixed-ligand dispatch and bounded completion. |
| [#114](https://github.com/eightmm/FerrumDock/pull/114) | Retired with FerrumScore on 2026-12-14. |
| [#115](https://github.com/eightmm/FerrumDock/pull/115) | Broaden the restricted raw scoring prototype and qualify native conformer generation and docking with preserved atom identity. |
| [#116](https://github.com/eightmm/FerrumDock/pull/116) | Qualify pocket allocation beyond the single-target replay and benchmark bounded ensemble allocation with common-reference ranking before joint side-chain refinement. |
| [#117](https://github.com/eightmm/FerrumDock/pull/117) | Qualify representative docking, pinned external comparisons, capability evidence and clean-machine portable release gates. |

## Acceptance metrics and promotion

Use the component contracts for the measured workload.
[Benchmark protocol](docs/benchmarks.md), [Optimizer plan](docs/optimizers.md),
[Prepared input](docs/prepared-input-spec.md), [Search and pose](docs/search-and-pose-spec.md),
[Runtime and release](docs/runtime-and-release.md)

| Gate | Minimum evidence |
| --- | --- |
| Numerical correctness | Independent atom typing/parameter/energy components, derivative sweeps, profile-specific CPU/GPU tolerance reports and invalid-input/error checks |
| Scientific docking | Fixed receptor-frame RMSD (validated chemistry-aware symmetry where available), top-1/top-k success, score/pose validity and all attempted cases; multiple seeds |
| Speed | Wall time including required preparation, grids, transfers, search and output; first committed result; steady throughput; matched-effort and matched-quality/time curves |
| Scaling | Single GPU first, then 2/4 GPUs when authorized and available; CPU/I/O limits, per-stage queue/idle time, memory peaks and workload mix |
| Runtime correctness | Stable task/atom/attempt IDs, deterministic seed policy, bounded memory, exact failure/cancel/output accounting, no silent fallback |
| Release | Reproducible source/PTX/toolchain, CLI reflects actual support, CI + relevant GPU validation, license/packaging and documented unsupported cases |

Record actual evaluations when external engines expose them. Compare scientific
budget and quality explicitly when engine flags differ. Promote optimizer
defaults only after representative, separately reviewed experiments.

## Start a CLI coding session

Check the branch, revision, working tree and relevant PR/CI evidence. Read
the task, component contract and CLI handoff, then run the applicable checks.
Record the base, work item, commands and results, limitations and next
eligible increment. [AGENTS.md](AGENTS.md), [CLI handoff](docs/cli-handoff.md)
