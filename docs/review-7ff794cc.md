# Qualification from 7ff794cc

Review baseline `7ff794ccc510cf2cc28653fdc925c55c84d1c12f`, distinct from older [validation waves](validation-waves.md). Preserve the analytic Vina / independent MC / opt00 defaults. Separate reference parity, diagnostic trajectories and operational changes. Allow a larger stable working set only for measured throughput at unchanged effort, within device visibility and budget. No package publication.

Private evidence root `data/local/review-7ff794cc-20261227T040253Z` (R); `base` and `target-base` are detached source and separate target. The clean `Drain1` build is the same SHA; require a binary comparison. Earlier runs have different source and are not acceptance evidence here. Record failures and create new run directories for retries. Device identifiers stay private.

1. Freeze SHA, check timer availability and failed attempts, rerun host/fixture regressions and single GPU checks. Initial remote HEAD equals local; 2 hosted checks passed, not GPU qualification. PRs 317, 319, 374 open against main.
2. Trace CUDA and strict Vina divergences separately. Inventory profiles, memory and independent data.
3. Measure controlled one-axis changes, 1k paired then 10k/100k. Preserve ordered 1024 × 15 × 128, calculate 9 and store 3. Admit only after verified work/output, CI lower bound above zero and no scale regression.
4. Separate 1h/6h, same-shape repeats, recovery, and multi-device qualification. Do not treat scheduler drain as driver teardown.
5. Freeze G1 and distinguish coverage, selection, identity and optimizer limits. No default promotion on development data.
6. Consolidate shared policies, rerun integrated checks, package on independent hosts when authorized, and document remaining blockers and rollback.

## Follow-up verification (2026-12-27)

- P0-05 **PASS for serialized outputs on the frozen panel**: detached `335a1aea`,
  `R/full139-qualified1`, `R/maps139-qualified1`. `strict_progress.py RUN`
  re-read input, wheel and stdout hashes and recomputed rank differences. All
  139 targets, 1,250 emitted ranks and mode counts matched; 89 native outputs
  unchanged, 50 corrected. 1,251 modes before suppression, 25,415,880 proposals,
  1,237,801,853 search calls, 57,850 refinement calls. 139 matching atom types
  and pair sets at the complex level, zero differences among 150,573,593 active
  map values. Workspace tests 1,316 passed, 104 ignored. Not trajectory or
  cross-platform equivalence. `strict_progress.py` exit 0 alone means no
  **loss**; require `after.all_match == 139` for the panel pass.
- P0-05 serial replay (2027-01-01): `serial139-jan1` completed 139 native
  runs with zero exits, but the runner exited 3: the parallel-only parser
  required `cpu_workers=8` on every serial output. Retained those failures.
  `serial139-proof1` independently verified inputs, timing lines and exact
  serial stdout against archived `full139-qualified1` minus only the worker
  line. Rechecking the actual parallel stdout against the pinned wheel gave
  139/139 targets, 1,250 ranks, 1,237,801,853 search calls, 25,415,880
  proposals and 57,850 refinement calls. The serial diagnostic was built at
  `5365cb21` with unrelated CLI grid edits; strict reference sources and
  lockfile matched the revision. Old parallel binary unavailable. This is
  output and aggregate effort agreement, not complete trajectory parity.
- P0-05 `trace139-jan1` (2027-01-01): seed 42, eight chains per target,
  full search schedules, serial Rust diagnostic vs instrumented C++.
  Independent replay `trace139-proof1` matched final search call counts
  on 1,112/1,112 chains (1,237,801,853 per engine), all 50,093 events
  observed through proposal 16 (exact stages, counts and energies;
  equivalent-pose max delta 1.43e-14 or less vs tolerance 1e-12), and
  serialized C++ scores vs the local wheel on 139/139 targets. Rust stdout
  matched archived parallel output except for the worker line, 1,250 ranks.
  `trace139-current1` repeated those checks with stricter dock-only trace
  parsing. `serial-mode-final1` verified the separate native serial outputs
  with `compare_files(..., serial=True)`; parallel remains the default.
  The initial parser failure stands. Not an every-step trajectory comparison,
  independent accuracy measurement or GPU qualification.
- P0-05 audit hardening (2027-01-01): recheck full outputs and input
  digests **before** choosing four controls, including targets outside the
  trace subset. Validate the entire Rust prefix with the C++ stage, call
  delta and torsion rules, even after divergence. Reject malformed build
  digests, truncated timing receipts and nonfinite values. The 22 malformed
  cases and three digest cases accepted before the fix were rejected.
  Historical `trace54-1` retained 378 divergent chains out of 432;
  `trace139-jan1` separately passed the new prefix checks on 1,112 chains
  and 50,093 events. Digest syntax does not authenticate a retired binary.
- P0-05 sparse checkpoint pilot (2027-01-01): `trace139-coverage2` replayed
  the previous prefix receipts and quantified actual coverage: 17,792 of
  25,415,880 proposals (0.0700%) and 2,174,181 of 1,237,801,853 search calls
  (0.1756%). New private C++/Rust observers retain the first 16 proposals,
  emitting Hunt only at zero-based steps 16, 32, 64, … and the final step.
  `strict_checkpoints.py` checks the observed prefix, mark count and order,
  bounded call progression and both engines' **per-chain** totals (a
  compensating cross-chain error is not parity). The pinned observer order
  assigns the step numbers; the trace lines alone do not prove them.
  `mark139-probe-proof1` independently matched eight chains, 347 prefix
  events, 88 suffix marks and 3,112,542 calls per engine on one target.
  Both serialized outputs were unchanged. This does not compare substeps
  between marks or change the CPU reference search. The offline
  `strict_checkpoint_instrument.py` generator accepts the pinned local Vina
  1.2.7 source and a SHA-pinned Rust source, creates only caller-named
  observer files, and reproduced both pilot observer sources byte for byte.
  It does not build or run either engine. No upstream source or binary is
  published.
- P0-05 expanded sparse check: `mark139-all1`, independently replayed as
  `mark139-all-proof2`, completed all 139 targets, 1,112 serial chains,
  50,093 prefix events and 13,240 Hunt checkpoints, with zero observed
  mismatches. Both engines reported 1,237,801,853 search evaluations;
  per-chain totals and both archived serialized outputs matched, and the
  Rust footer sums equaled the normal engine work counters. Largest
  equivalent-pose delta across observed events was 1.4211e-14 (the existing
  1e-12 criterion). Counted once per proposal, the prefix and suffix marks
  observe 31,032 of 25,415,880 proposals (0.1221%); only the prefix also
  checks Trial and conditional Save. No claim about unobserved proposals,
  line-search substeps, default CUDA or blind accuracy. A separate dense
  pilot (`dense139-probe-proof2`) compared all outer events for the
  shortest-schedule case of the preselected subset (12 atoms, one active
  torsion): 110,880 proposals, 222,062 events, 3,227,945 evaluations per
  engine and maximum equivalent-pose delta 1.78e-15.
  Both archived serialized outputs still matched. The full, preselected
  14-target subset then matched all **5,855,877** outer events across 112
  chains and 2,920,680 proposals (`dense139-subset-proof1`), with 161,938,489
  search evaluations per engine and maximum equivalent-pose delta
  3.5527e-15. The roster spanned atom-count quartiles crossed with active
  torsion bands plus the two extrema (up to 66 atoms or 29 active torsions).
  The replay checked serialized outputs, per-chain call counts, and the
  engine work counters. Trial logs carry the incumbent energy, not the
  new trial's post-solve energy; the Hunt/Save logs check solve endpoints.
  The 125-target complement later completed and passed independent replay
  (`dense139-rest-proof2`). The first complement attempt had an affinity
  of six CPUs while its Rust grid setting required eight: all 125 C++ arms
  completed, all 125 Rust arms refused before search. The logs were retained;
  the Rust-only rerun used a ten-CPU affinity with unchanged search and grid
  flags. The verified union (`dense139-full-proof1`) covered **139 targets,
  1,112 chains, 25,415,880 proposals and 51,233,962 outer events**. It matched
  both archived serialized outputs and 1,237,801,853 evaluations per
  engine, with maximum equivalent-pose delta 1.4211e-14. The 60 targets
  with eight or more active torsions accounted for 27,371,263 events.
  This is not an audit of each local-search evaluation or gradient, blind
  accuracy, or CUDA parity.
- P0-02 `R/p9-live1`: all 91 attempts completed, no missing cells. Cold only;
  10GS CPU/CUDA G0-off deltas +54.26%/+5.50% exceed the 1% overhead limit.
  Passing the harness is not passing that performance gate.
- P1-07 `data/local/qual-ce142677-20261227T1703/live-recovery`: 256 CUDA tasks,
  126 verified reuses, 18 retries, nine rejected probes, EFBIG recovery and
  idempotent finalized resume. Per-ID signatures and manifest order matched;
  physical order did not. The same checkout passed 248 fd-cuda and 23 CLI
  single-device tests. This does not qualify multiple GPUs.
- P1-06: `R/integrated-recovery1` exposed a telemetry defect: a live sample
  reported 258 ready tasks with two host credits. `23e34bea` counts only
  admitted tasks in Ready state, not the cumulative ordering ticket. Earlier
  `ready` samples (including `314c38f1`) are invalid queue depths; do not
  certify per-wave bounds using them. The regression reproduced 515 vs 0
  before the fix and passed after it.

## First evidence

- P0-01: `main` tracked `origin/main`, 16 untracked entries preserved. `R/environment.private`, `main.status`, `main.diff`; detached `Drain1` CLI SHA-256 `9a6f7603966afe87e63b54e4087d66d4edb786fba08478058f275938ebce695d`. The two hosted checks are not device tests or PTX regeneration.
- P0-02: `R/timer-red.log` two errors and one failure. A missing/unsupported timer could bypass the summary; a four-byte PAR1 prefix passed the old nonempty-file test. P9 now checks GNU identity and exercises `-v -o` before engine launch, validates framing and the batch DB digest, and reports failed attempts and missing cells. `--time-bin` overrides `FD_GNU_TIME` then PATH. `--cpu-only` explicitly omits GPU rows. `R/negative-{missing,invalid}-2`: empty PATH → no engine launch, null return code; missing binary with explicit GNU time → 127. `R/p9-real-cases`: actual 1STP CPU success, missing ligand exit 1, signal termination 143 and deadline kill −9. `R/p9-cpu-path` 38/38 preflight and CPU launches, same binary on both sides with concurrent work: functional smoke only. `R/runner-regression2.log` 47 tests passed (includes stubbed timer, OOM, fallback, and warmup controls; not physical GPU evidence). Digest/framing checks do not replace Parquet readback.
- P0-04: repeating the historical audit in a detached tree first failed to locate private inputs (`historical-controls.rc` 1). Added `repeat_controls.py --targets-dir` to forward the existing verifier option. With the correct panel, `R/historical-controls2` replayed all 960 attempts. `paired.csv` and `repeats.json` match the prior audit byte-for-byte; exit **3** remains FAIL. No ordered probe promotion.
- P0-05: `R/frozen139/plan.json` binds all 139 prepared input digests and the historical native and wheel outputs to their recorded hashes. All 139 per-target counts and flags agree with the original pairs CSV. 89/139 complete matches, 801 ranks; every one of the other 50 differs at output rank 1. That is not evidence of the first internal divergence. 7KZ9_XN7 and 8FAV_4Y5 finalized nine but explicitly suppressed rank 9 outside the energy range. Fresh runs use `python3 -B benchmarks/empirical_scoring/strict_panel.py MANIFEST OLD_NATIVE_DIR WHEEL_DIR NEW_DIR --binary REF`; omit `--binary` to verify historical data only. Exit 1 means incomplete, 3 means complete but mismatched.
- P1-07: `data/local/wave-20261226T142448Z/Drain1-cpu1`, **7ff794cc**: CPU 256 tasks, 768 poses, 1,078,042 evaluations. Clean / SIGKILL resume / EFBIG recovery each had one scheduler snapshot, all six residuals zero, 256 / 249 / 255 fresh attempts and max waits 226.256 / 209.698 / 250.963 ms. Seven interrupted intents retried. All three exports matched the previous SDF byte-for-byte. Physical row order differed. This does not qualify ENOSPC, CUDA OOM or teardown.

## Executed controls and limits

- P0-01/02/03: detached 7ff794cc and ab4410d2 produced byte-identical release CLI and reference binaries; reference SHA-256 `dd5265fd60bf6ca96d9dc8e7d2c9eb156dc2a57ef555f677778247c0949c5acf`. Each `cargo test --workspace --locked` with offline mode passed 1,311, ignored 104. System Python tools on each: 240 passed / 83 skipped. Benchmarks: 586 passed / 51 skipped on baseline and 591 / 51 on ab4410d2. Production fixture checks 8/8 and strict CPU component checks 36/36 on 7ff794cc (`R/vina.json`, `R/strict.log`). Both hosted checks passed on ab4410d2; not live CUDA qualification.
- P0-05 **FAIL**: `R/full139-1` seed 42, 8 chains, full schedule, CPU workers 8, 1,237,813,398 search calls. 139/139 successful executions and byte equality to prior native outputs. No regression among 89 controls; still only 89/139 targets and 801 ranks match the archived wheel at serialized precision. Exit 3. `strict_traces.py FULL REF PRIVATE_CPP_DRIVER NEW` runs separate full schedules with serial Rust tracing off/on and a separately instrumented C++ driver. Only the first 16 proposals per chain are observable. `trace_audit.py FULL TRACES NEW` checks trace neutrality and identifies first *observed* differences, not necessarily their cause. No upstream source or binary is distributed.

### Strict search localization (not a parity pass)

**2027-01-01 audit hardening.** `trace_audit.py` previously accepted a zero exit even when the trace runner recorded a post-run error. It now rejects failed receipts, incomplete rosters and command/input drift, replays the C++ schedule and per-chain call checks from the ligand and stderr, and compares recorded counters when present. Older receipts without either counter require the same replay. Rust work and rank agreement for audited targets are recomputed from parallel stdout, ligand and archived wheel, not trusted from the ledger. Commands bind path consistency, not the bytes of a retired executable. An internally valid divergent trajectory is still reportable, not a validation failure. Rechecking `R/full139-1` with `R/trace54-1` retained 378 observed prefix differences across 432 chains. This is a pre-fix control, not new full-trajectory evidence.

`R/trace54-1` and `R/trace54-audit2`: all 50 misses plus four exact controls, eight chains each, full-length serial searches. All 54 traced and untraced Rust outputs matched the parallel output after removing the worker-count line. All 54 local C++ score lists matched the archived wheel within serialized precision. Summed C++ chain calls matched Rust on the four controls and 7TBU_S3P only. At exact calls/energy and 1e-12 equivalent-pose tolerance the first observed mismatch was hunt on 353 chains and save on 25. The other 54 had no observed prefix difference. All 32 control chains were in that last group. At raw numeric equality, 227 first differed at initialization (including 14 control chains), 5 at trial, 176 at hunt and 11 at save; 13 were equal. The observer subtracts and restores the pivot, so raw ULP differences alone do not establish RNG drift. 7TBU_S3P needs later-stage comparison despite equal calls.

`R/maps139-1`: `strict_inputs.py FULL REF PAIR_DRIVER MAP_DRIVER NEW` with the diagnostic build from the changes in `c3e694e3`. All 139 scoring-atom serial→XS tables agreed. Compare unordered source-serial pair membership, not iteration order. 5SB2_1K2 lacked (14,16) and (14,18); 7VBU_6I4 lacked (1,17) and (5,17) relative to the private C++ parser. Both contain three-membered rings. Separately, 1,713 of 150,573,593 active FP64 nodes differed (maximum absolute 0.111886) across 7DKT_GLF, 7LZD_YHY, 7OPG_06N, 7SZA_DUI, 8D19_GSH and 8DHG_T78. All 89 controls and the other 42 misses agreed on both checks. Equal nodes do not test interpolation, span arithmetic, gradients or optimizer trajectory. The local drivers are diagnostics, not the wheel itself. No production graph, exclusion, kernel or score change.
- P1-01: profile-only fresh/rebind, idle retention and clear telemetry added. Not a pool policy change or a measured speedup. Compare measured constructor time and idle retention before changing grid eviction or increasing workspace limits.
- P1-07: `enospc_wave.py FD READER CONTROL NEW` with `Drain1-cpu1` as CONTROL. Linux bubblewrap, read-only host, 768 KiB free in private tmpfs. `R/enospc1` failed twice: an 8 MiB filesystem was insufficient even after removing the ballast. `R/enospc2` and `R/enospc4` used a 32 MiB filesystem with the same initial free bytes. Real OS error 28, zero available bytes, then remove only ballast. Both reused 25 commits, dispatched 231 attempts, verified zero residuals and finalized resume. 256 task signatures, 1,078,042 evaluations and 768-pose SDF bytes match clean. This tests exhausted filesystem capacity, not power loss. `R/enospc3` at 2,304 KiB free reused 78. `R/requests1` ran `recovery_wave.py FD SPEED22 READER NEW --multi-overlap --negative-probes --require-drain` on the baseline CPU binary: 256 tasks, 4 reused, 7 retries, 9 rejection checks including changed seed and task order on private interrupted copies. Re-opening the finalized result preserved journal, Parquet, TSV and manifest hashes. Clean, SIGKILL resume and EFBIG recovery SDF matched the ENOSPC control byte-for-byte.
- P2-02/03: `pool_loss.py PB2_ROOT/quality24 NEW`, historical frozen Q24 only. `R/loss1` and `R/loss2` are identical. 1,540 rows: 851 G1 rank-one hits, 472 selection misses, 192 without a hit in 20 and 25 unresolved. All 472 selected/first-hit ID pairs agree with Q25. Compared to **input rank one** in this pool, G1 gains 78 and loses 29 (802 → 851, +3.18 pp, target-bootstrap 95% [0.58,5.97], 10,000 draws seed 20261226). Symmetry only, not joint validity. First-hit minus selected median core gap 0.444 (dimensionless); Vina inter +0.379 and intra +0.00079 kcal/mol, not causal effects. Candidate IDs, feature arrays and RMSD labels are nested across 20/32/50: 34 of the 192 first appear at 21–32 and 13 at 33–50. The other 145 cannot be localized to generation versus filtering. 130 of 192 have ≥8 active torsions. Solver counts in size and flexibility strata overlap; never sum both breakdowns. No new weights or default change.

Rollback: revert the relevant instrumentation or harness commit on a new branch and keep archived evidence with its original runner. Never substitute a historical log for a missing current run.
