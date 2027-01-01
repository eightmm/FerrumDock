# Ensemble64: fixed-state conformer sampling (2026-12-28)

Research extension of [Q33](conformer-33.md), not a production default. The
experimental unit is a Panel v2 target, not an individual conformer or seed.
The existing held split is not blind. No CASF fitting or changes to native
search, scoring or preparation defaults. No copying of torsion arrays between
independently prepared graphs. This experiment uses independent resident MC,
not CSA or replica exchange.

## Opt-in library selection (2026-12-29)

```sh
tools/fdprep state-library parents.smi -o library --binary /path/to/ferrumdock \
  --conformer-relax mmff94s --conformer-pool auto --conformers 8
```

Use the pinned preparation environment. Without `--conformer-pool` the old
attempt count, seeds, first-accepted deduplication and receipt are unchanged.
With it, `--conformers` is the **maximum number exported per chemical state**
(1–16), not the number of attempts. Give a fixed pool from that limit to 128,
or `auto`: 16/64/128 attempts for 0–2/3–5/≥6 strict RDKit rotatable bonds.
This is not the prepared docking torsion count. The **sum** across states of
one parent must still fit 128; lower the explicit pool if necessary. No
implicit reduction, UFF fallback, cross-state energy comparison or padding.

`hybrid-maxmin-v1` cycles ETKDGv3 and srETKDGv3, each distance then random
initialization. Validate and minimize every generated conformer. Within 10
kcal/mol of the lowest converged MMFF94s energy, select the lowest energy
first. Next maximize the minimum distance to already exported conformers;
break ties by lower energy then attempt index. Require a positive symmetry
RMSD threshold (default 0.5 Å); failed exports never become centers. Distance
is 0.5 f(heavy symmetry RMSD) + 0.25 chain TFD + 0.125 ring TFD + 0.125 f(polar
distance change), where f(x)=x/(1+x) in Å, TFD is RDKit unweighted capped at
one, missing components contribute zero, and the final input is the mean
absolute change of sorted pair distances among N/O/S/charged heavy atoms.
These proxies do not classify ring families or perceive pharmacophores.

`conformer_index` and task ID identify the original attempt (possibly ≥100),
not row or `selection_rank`. Per-parent `attempts_per_state` records resolved
budgets. The receipt accounts for prepared, rejected, deduplicated and
`unselected` attempts; the latter includes RMSD exclusions and the selection
limit as well as out-of-window candidates. Aggregate counts and screening use
only prepared rows. Each is still an independent task; this option does not
freeze torsions during MC or activate a cooperative search.

## Selection-only comparison on Ensemble64

Compare on the *same* already deduplicated pools below, not freshly generated
CLI inputs. Across 86/121 targets with eight eligible structures, median
within-target mean chain TFD was 0.300 (energy8), 0.330 (diverse8), 0.345
(hybrid8); median minimum pair RMSD 0.743/1.543/1.381 Å; median mean relative
energy 1.83/4.61/4.83 kcal/mol. Shape separation and energy therefore do not
uniformly improve. Two replays produced identical target and summary CSVs.
The geometry-only table does not measure docking success.

A separate RTX PRO 6000 Blackwell Max-Q run compared these two selections
with the same requested independent MC schedule as below. Repeated indices
fill eight streams for the benchmark only. Exact shared stream jobs ran once.
5,045 dev + 2,420 held jobs completed, excluding warm-ups. Both trial and
summary CSVs replayed bytewise, and all 605 diverse8 control records agreed
with the earlier experiment. The first held replay was requested before its
seal was available and rejected; only the sealed replay is reported.

| Split | Top-1/3/9/pool diverse8 → hybrid8 | Actual evaluations | Pairs with different effort |
|---|---|---|---:|
| Dev |235/280/323/392 → 241/286/331/387|1,616,080,563 → 1,615,824,309|315/410|
| Held |126/151/162/181 → 128/146/160/179|765,460,113 → 765,325,241|160/195|

Held Top-1 +1.03 pp [−2.56,5.64], Top-3 −2.56 [−5.13,−0.51], Top-9
−1.03 [−5.13,2.56]. These exploratory target-bootstrap intervals are not
adjusted for multiple comparisons. The selection changes ligand files and
therefore may also change RNG streams. No promotion or matched-cost claim.
This does **not** evaluate the new auto pool budgets or a new MC initializer.

```sh
# L=data/local, K contains expand1 and expand-held1, P=pinned Python
B=benchmarks/empirical_scoring
"$P" -B "$B/start_diversity.py" "$K" "$K/selection"
# Authorized GPU; run separately for each split. Replay does not launch CUDA.
"$P" -B "$B/hybrid_dock.py" "$L" "$K" "$K/selection" "$K/h-dev" --split dev
"$P" -B "$B/hybrid_dock.py" "$L" "$K" "$K/selection" "$K/h-replay" --split dev --replay "$K/h-dev"
```

## Energy–diversity tradeoff and generation depth (2026-12-29)

Research only. `pareto8` starts at the lowest-energy eligible conformer in
the same deduplicated Ensemble64 library as `diverse8`. At each step compute
each candidate's nearest symmetry RMSD to the selected set. Among candidates
at ≥90% of the largest such distance take the lowest MMFF94s energy (tie:
larger distance then lower index). The constraint is **local to this step**,
not a guarantee about the final minimum distance or a global Pareto optimum.
As before, cycle if fewer than eight qualify. No docking labels enter selection.

Across the 86 full-width libraries the median within-target mean energy above
the minimum fell from 4.606 to 3.591 kcal/mol (74 lower, 10 equal, 2 higher;
median paired change −0.793). Median minimum RMSD fell from 1.543 to 1.413 Å,
mean pair RMSD from 2.251 to 2.227 Å. These are isolated-molecule energies,
not binding scores. The selector is not the `fdprep` default or `hybrid8`.

| GPU split | Top-1/3/9/pool diverse8 → pareto8 | Actual evaluations | Unequal pairs |
|---|---|---|---:|
| Dev |235/280/323/392 → 234/283/323/389|1,616,080,563 → 1,615,978,504|330/410|
| Held |126/151/162/181 → 131/151/165/182|765,460,113 → 765,786,936|160/195|

5,115 + 2,355 unique ordered CUDA jobs, separate warm-ups, no task failures.
Four underfilled cases per split per arm; failed local solves (dev 592,600 vs
592,556; held 306,775 vs 306,606) are not failed tasks. Sealed summaries and
trial tables replayed exactly; all 605 historical control records reproduced.
Held Top-1 +2.56 pp [0,5.64], Top-9 +1.54 [−4.62,7.18]; dev −0.24 [−3.17,1.95]
and 0 [−2.20,2.44]. Same requested budget, not matched realized work or wall
time. Changing prepared input can change RNG streams. No consistent gain.

**Generation depth pilot.** Take the first two dev IDs alphabetically in each
prepared torsion band 0–2, 3–5, 6–8, ≥9. Generate 512 attempts per target
(seeds 3330–3841, interleaved four embedding modes, explicit-H MMFF94s). At
each prefix apply `hybrid-maxmin-v1` to converged attempts using that prefix's
own floor and at most eight centers. No native export, scoring or docking.
Two independent runs reproduced every raw hash (4,096 attempts each, zero
failures). At depths 8/16/32/64/128/256/512 the total selected counts were
40/41/42/43/43/43/43. Only four of eight targets supplied eight conformers at
512. The two ≥9-torsion targets improved their minimum energy from 64 to 512
by 3.41 and 1.58 kcal/mol; changes on the other six were <0.000001 kcal/mol.
The fraction of the final within-window samples within 1 Å of a center, averaged
over targets, was 68.21% at 64 and 66.94% at 512. This descriptive proxy counts
repeated samples and includes the discovery set; it is **not** independent
coverage of minima, a stopping rule, or pose recovery. The CLI cap stays 128.

```sh
# Same L/K/P/B as above; regenerate the selection table with pareto8 included.
"$P" -B "$B/pool_depth.py" "$K" "$K/new-depth"
"$P" -B "$B/start_diversity.py" "$K" "$K/new-selection"
"$P" -B "$B/hybrid_dock.py" "$L" "$K" "$K/new-selection" "$K/new-gpu" --split dev --policy pareto8
"$P" -B "$B/hybrid_dock.py" "$L" "$K" "$K/new-selection" "$K/new-report" --split dev --policy pareto8 --replay "$K/new-gpu"
```

See the [separate CPU comparison](cooperative-ensemble.md#conformer-and-frame-controls-2026-12-29).

## Adaptive prefix pilot (2026-12-29)

`adaptive_depth.py` validates the original `depth512-1` seal, runner, module
hashes, seeds, convergence and dev roster. Starting with 32 attempts, double
up to 512. Stop after two consecutive intervals with cumulative minimum-energy
improvement ≤0.01 kcal/mol and no new eligible sample farther than 1 Å from
all prior eligible samples (proper symmetry RMSD). Both sets use the current
prefix floor +10 kcal/mol. Empty eligible batches reset stability. This test
uses the **whole prior sample bank** to assess novelty; the final selection
still uses at most eight hybrid centers. No suffix is used to stop.

```sh
"$P" -B "$B/adaptive_depth.py" "$K" "$K/new-stop-replay"
"$P" -B "$B/adaptive_depth.py" "$K" "$K/new-stop-live" --generate
```

The second command actually stops embedding and minimizing at the decision,
then verifies every generated attempt and selected center against the sealed
prefix. Four targets stopped at 128, one at 256, three ran to 512: **2,304 vs
4,096 attempts** (−43.75%). Zero rejected attempts; 43 selected in either
case, maximum missed energy improvement 1.81e−8 kcal/mol. The initial live
check compared in-memory point tuples with JSON lists; after normalizing
only container types, both trial CSVs matched without a tolerance. On the
five early stops, 1,746/1,746 eligible unused samples fell within 1 Å of a
selected center. Repeats count; the other three have no suffix. This is not
independent ligand coverage, a wall-time gain or a docking result. The rule
was studied on only eight already inspected targets; it is not enabled in
`fdprep` and does not change the 128-attempt parent guard.

## Adaptive generation and suffix audit (CH34–35, 2026-12-29)

The pilot rule above now runs against pinned Panel v2 source plans, including
retained stereo-H supplements. Generate only through the stopping point,
seal the results, replay stopping and selection, then separately regenerate
all 512 attempts for the 47 early stops. Require exact prefix identity before
measuring the omitted samples. All split reports replayed byte-for-byte.

|split|stops at 128 / 256 / 512|attempts / cap|failed|selected / full bank selection|eligible suffix covered within 1 Å|
|---|---:|---:|---:|---:|---:|
|dev 82|30 / 3 / 49|29,696 / 41,984|115|556 / 556|11,307 / 11,643|
|exposed held 39|12 / 2 / 25|14,848 / 19,968|22|272 / 274|4,661 / 4,662|

No target failed entirely. 17,408 fewer attempts than a fixed 512 per ligand
(28.10%); this excludes audit work, not a measured wall-time saving. No
suffix failures. Maximum energy-floor gap 0.892 kcal/mol dev and <1e-7 held.
Two held ligands lost one representative each. By the original prepared panel
strata, 49/50 targets with ≥8 active torsions used all 512 attempts, and the
one early stop in this group covered just 145/256 eligible omitted samples.
All 50 reached eight representatives, so width alone misses this limitation.
In contrast all nine 0–2 torsion ligands stopped at 128. Full-512 selection covered
11,297 and 4,662 eligible suffix samples respectively. Repeated samples count;
this is not coverage of unique minima, proof of docking accuracy or a change
to `fdprep` limits. On both splits, using pinned Python, fresh directories and
retaining the printed seal hashes separately:

```sh
B=benchmarks/empirical_scoring
S=dev # repeat with held_out
seal=$("$P" -B "$B/adaptive_panel.py" generate "$K" "$OUT" --split "$S" --workers 8)
"$P" -B "$B/adaptive_panel.py" replay "$K" "$OUT-replay" "$OUT" --split "$S" --seal "$seal" --workers 8
suffix=$("$P" -B "$B/adaptive_suffix.py" "$K" "$OUT" "$OUT-full" --split "$S" --digest "$seal" --workers 8)
"$P" -B "$B/adaptive_suffix.py" "$K" "$OUT" "$OUT-check" --split "$S" --digest "$seal" --replay "$OUT-full" --seal "$suffix" --workers 8
```

## Generation

Use the existing Q33 external environment (RDKit 2026.09.3, Meeko 0.8.0)
and the pinned `panel-ms3/fd` binary with SHA-256
`0b92342bb1a7a201a3ecc7ae7957b4795bdebb1dc33f5492d9ac35c6aaf15518`.
Start from each prepared ligand's indexed isomeric SMILES. No crystal
coordinates enter embedding, minimization, filtering or selection. Use four
successive blocks of 16 attempts (seeds 3330–3393): ETKDGv3 and srETKDGv3,
each with distance and random-coordinate initialization. Minimize explicit-H
molecules with MMFF94s and the existing Q33 convergence and stereo checks.
Keep the first accepted structure within each 0.5 Å exclusion neighborhood
using proper-rotation, state-preserving symmetry RMSD. Earlier blocks have
priority, so per-block yields do not establish sampler superiority.

The separate supplement retains explicit stereo-defining H on the graph
through embedding, 3D stereo verification, preparation and export. Check
source stereo from the mapped input PDBQT; project chiral graph permutations
to dense heavy indices only for distances. No change of E/Z state or charge.
Check every exported conformer's mapped heavy bonds, types, retained H counts
and undirected axes against the input. The 10GS pilot and sharded generation
agreed on all 63 retained conformers excluding absolute paths.

| Split | Targets | Attempts | Prepared | Within 10 kcal/mol | At least eight within window |
|---|---:|---:|---:|---:|---:|
| Dev |72|4608|2294|1462|50|
| Dev stereo H |10|640|509|326|9|
| Held |36|2304|1094|675|24|
| Held stereo H |3|192|134|95|3|
| Total |121|7744|4031|2558|86|

3,692 duplicate attempts, 10 embedding failures and 11 unconverged solves.
104 targets had ≥4 within the window and 10 had only one. These are library
counts, **not** docking hits. A missing or changed graph fails validation.

## CUDA comparison

Freeze the minimum-energy conformer first. Compare single, energy-ordered
4/8, and greedy farthest-first 2/4/8 (maximize the minimum aligned RMSD to
already chosen structures; break ties by energy then seed). All arms restrict
selection to ≤10 kcal/mol above this ligand's lowest observed MMFF94s energy.
Reuse the available set cyclically when fewer structures qualify. No forced
high-strain fill. Use eight 128-chain streams per seed, seeds 42–46 plus
1000 × stream index, 30 proposals and local cap 128, ordered Vina OPT00.
Reuse only identical target/seed/stream/conformer jobs across policies. These
are logical streams, not a guarantee of concurrent kernel launches. Realized
evaluations and completed chains can differ. Do not interpret shared execution
wall time as per-arm performance.

Pool up to 20 feasible candidates per stream; apply the same empirical-core-v1
ordering and direct 2 Å greedy clustering, returning up to nine poses. Only
then evaluate chiral symmetry-aware receptor-frame RMSD ≤2 Å. Report Top-1,
Top-3, Top-9 and pooled coverage separately. This is not PoseBusters validity.
Target bootstrap: 10,000 draws, seed 20261226, exploratory contrasts without
multiplicity adjustment. Replay rejects incomplete target/seed/arm blocks or
mixed PTX, rather than dropping errors. Keep failed job logs for diagnosis.

## Initial development run and replay

The dev primary CUDA batch completed 8,980 unique jobs in 385.249 s (five
warm-up jobs excluded). Initial evaluation failed: the earlier Q33 reader
required exactly 20 poses. Nine `1t5z` jobs emitted 16–19 feasible candidates.
The new opt-in reader accepts a nonempty underfilled pool only with the same
20-candidate policy, five recorded empirical evaluations per admitted pose,
unique IDs, feasible unpolished poses and verified native ranking. No padding,
new search, dropped target or change to the default Q33 width check. All six
arms have 57,582 candidates each, with underfill in the same four cases.

Primary dev only (72 × 5, **not** the combined panel): single Top-1/9/pool
201/283/338; energy4 203/286/344; energy8 202/292/347; diverse2 203/289/344;
diverse4 204/286/346; diverse8 199/281/347. Both eight-conformer policies
find hits in 347 pools but differ by eleven Top-9 hits. More diversity alone
is not a demonstrated ranking improvement. No default change.

## Combined replay (2026-12-28)

15,395 unique CUDA tasks excluding warm-up (8,980 + 1,365 dev; 4,610 +
440 held), all completed and verified. The held primary evaluator initially
failed the same fixed-width assumption (eight jobs with 16–19 candidates).
Both primary batches were replayed from sealed outputs, not re-docked.
All policies underfilled on four cases per split. PTX SHA-256
`4d26f6155d362eef8596b2852e1d666e58888b4dc565ae2eec45d196618d3af9`.

| Policy | Dev Top-1/3/9/pool of 410 | Held Top-1/3/9/pool of 195 |
|---|---:|---:|
| single |236/277/326/384|114/135/151/164|
| energy4 |235/281/329/387|122/139/155/173|
| energy8 |238/285/334/391|125/143/159/178|
| diverse2 |239/278/330/392|130/143/156/172|
| diverse4 |238/282/328/391|127/145/160/181|
| diverse8 |235/280/323/392|126/151/162/181|

Versus single, diverse2 Top-1 +0.73 pp [−1.95,3.90] dev, +8.21
[0.51,17.95] held. Energy8 Top-9 +1.95 [−1.95,6.10] dev, +4.10
[1.03,8.21] held. Diverse8 Top-9 −0.73 [−4.39,2.93] dev, +5.64
[−1.03,13.85] held. Single comparisons are exploratory; no multiplicity
adjustment. Actual evaluation totals differed from single in 370/410 and
185/195 cases. No speed or matched-evaluation claim. The existing production
policy remains unchanged; independent validation and integration into a
cooperative controller are outstanding.

## CH23 flexibility replay (2026-12-29)

`replay` also reports a post-hoc policy using only prepared active torsions:
0–4 → diverse2, 5–7 → diverse4, ≥8 → diverse8. Reuse the corresponding
sealed results, without choosing by score or success. All original ten summary
rows per split reproduced. No new GPU docking or lower-cost execution claim.

Dev Top-1/3/9/pool: 236/280/325/393 of 410. Held: 126/148/161/183 of 195.
Compared with single, held pool coverage rose by 9.74 pp [2.05,19.49], but
Top-1 and Top-9 intervals included zero. Against fixed diverse8, held Top-1
was unchanged and Top-9 lost one net hit. Do not promote. This policy is
separate from [CPU frame migration](cooperative-ensemble.md).

## CH57: measured diversity and prepared-input GPU cost (2026-12-29)

`diversity_audit.py audit LOCAL COOP_ROOT NEW` reconstructs the four sealed
Ensemble64 GPU pools (including stereo-H supplements). Count greedy centers
in stable G1 order with **no** nine-pose ceiling. A pose within <2 Å of an
existing center is redundant under the allowed heavy-atom symmetries in the
receptor frame. Also measure the best 20 before suppression and the actual
legacy output after its direct-only suppression. These counts are order
sensitive, not exhaustive conformational coverage or PB validity.

|split, single → diverse2|mean pool centers|mean centers in first 20|mean centers in final output|Top-1/9/pool hits|
|---|---:|---:|---:|---|
|dev, 410|43.89 → 45.95|5.05 → 5.35|7.97 → 8.00|236/326/384 → 239/330/392|
|exposed held, 195|41.98 → 44.91|4.97 → 5.52|7.96 → 7.81|114/151/164 → 130/156/172|

Mean pool gains +2.06 [1.15,3.11] and +2.92 [1.56,4.49] centers. Top-9
intervals include zero on both splits (−1.71 to +4.39 and −6.15 to +11.79
pp). Target bootstrap, all five seeds together, 10k draws seed 20261226,
no multiplicity adjustment. Requested work fixed, actual evaluation counts
differ in 370/410 and 185/195 pairs. Changing conformer identity can change
RNG streams. The extra pool diversity did not reliably survive selection.

**Separate time pilot:** `diversity_timing.py COOP_ROOT BINARY RAW` followed
by `diversity_audit.py report LOCAL COOP_ROOT NEW RAW BINARY --digest SHA`
using the printed attempts SHA. First eight sorted primary dev targets,
seed 42, eight streams each, 128 chains × 30 proposals, OPT00 cap 128.
Five alternating ABBA/BAAB blocks, A single, B diverse2. Each process-wall
sample includes 64 screen tasks and output; five-task warm-up runs in a
separate process and is excluded. No conformer generation, offline pooling
or symmetry selection in these times. GPU RTX PRO 6000 Blackwell Max-Q,
driver 580.196.07, stock ordered PTX `4d26f615…`, binary `00ca6ae7…`.

Median adjacent-pair overhead **+0.39%** [−6.81,+3.33%] (resample five
whole blocks 10k times). Separate marginal medians 3.704 and 3.598 s are
not a paired estimator. Each A/B run actually completed 8,076/8,065 chains,
31,612,157/31,570,999 calls; 11,292/11,175 failed local solves included.
No within-arm pool hash or trial-summary drift across ten runs each.
Not a 5% guarantee for other workloads, an equal-actual-work speedup,
production CSA timing or clearance of prior CUDA reproducibility failures.
Private evidence `ch57-1798541160/{run1,report1,audit1}`. Both reports
replayed byte-identically. Historical accuracy and new wall times are not
joint observations on the same panel or binary.

## CH58: symmetry-aware fill on the same retained candidates

`diversity_fill.py LOCAL COOP_ROOT NEW` keeps the G1 leader and stable
score order. After each winner, suppress candidates whose minimum heavy
RMSD over state-preserving atom permutations is strictly below 2 Å. Continue
until nine are selected or the bank runs out. Never pad. The reference is
used only to label hits. Compare the selected identities with a full
pairwise matrix; the timed implementation computes distances one winner
at a time in blocks of up to 32 permutations. No new search or scoring.

|split and arm|changed lists|mean unique before → after|Top-9 before → after|gains/losses|
|---|---:|---:|---:|---:|
|dev single|175/410|7.97 → 9|326 → 333|11/4|
|dev diverse2|178/410|8.00 → 9|330 → 335|7/2|
|held single|75/195|7.96 → 9|151 → 153|3/1|
|held diverse2|88/195|7.81 → 9|156 → 160|5/1|

All 1,210 lists filled; Top-1 unchanged within arm. Identical non-timing
trials on two replays. Held diverse2 median selection time 417 → 211 µs
(first replay; second 433 → 219 µs). CPU microbenchmark only: two adjacent
pairs per trial, automorphisms and pools already available. This compares
vectorized SciPy with the original Python loop, not Rust or GPU throughput.
Post hoc combined single/direct → diverse2/symmetric Top-9 difference
+2.20 pp [−1.46,6.34] dev and +4.62 [−2.05,12.82] exposed held. No blind
accuracy claim, no production change. Keep the original direct mode until
prepared serial/stereo mapping and timing are qualified end to end.

## CH59–61: high-throughput admission with diverse2 (2026-12-29)

2027-01-01 replay check: validate the five-task warm-up and measured
batch separately. Both must show all six zero scheduler drain counters,
released credits, no failed grid build, one attempt per completed task
and no workspace split, workspace retry or grid retry. Absent optional
retry counters mean zero. The archived `pack1`, `pack2`, `run1` and
`scale1` passed this batch check (62 warm-ups, 310 warm task rows and
9,088 measured task rows, including repeats). This is an offline check,
not a new throughput or accuracy result.

The original `--max-inflight 5` cuts through each eight-stream group.
`diversity_screen.py` now drives the existing resident CUDA path with a
choice of 5 or 32 credits. No change to the production preset. Keep eight
streams per target-seed, alternate the same two input conformers, retain
128 chains × 30 proposals × local 128 per stream, ordered gradients, G1
pool 20 and nine reported modes. A target-seed is **one** docking trial,
not eight independent ligands. Each stream uses its own prepared tree.
`ranked.csv` indexes the actual selected coordinates by stream task ID and
candidate ID after CH58 symmetry suppression. It does not copy torsions,
assign an affinity, or replace the per-task result files. `trials.csv`
retains the original direct-selector diagnostic for historical comparison.

The comparisons below use the CH57 executable and GPU, not the old 100k
screen. Process wall includes stream artifacts. Exclude packing, five-task
warm-up in another process, independent CPU readback and final index
creation. Check all task IDs, poses, effort counters, empirical-pool bytes,
PDBQT/SDF/TSV checksums, final selected IDs and scheduler drain. Five
ABBA/BAAB blocks give ten adjacent pairs, 95% percentile intervals over
10,000 block resamples. These intervals describe run noise on the small
fixed cohort, not variation across targets.

* **CH59:** first eight primary dev targets, seed 42, loose files. Width
  5→32 with unchanged 16-stream limit reduced batches 16→8 (maximum actual
  tasks 5→8). Median time 3.694→2.769 s for eight trials, paired wall
  change −21.87% [−24.48,−19.82]. Median wait-snapshot interval
  1,826→670 ms, grid build 1,045→1,038 ms. These are stage counters,
  not additive critical-path times. All 20 runs matched, 31,570,999 calls.
* **CH60:** different cohort, first four targets × seeds 42/43, eight
  packed ligand rows reused for 64 tasks. Both arms use `--resume`,
  width/streams 32 and individual files. Adding `--verify-overlap 16
  --verify-overlap-receptors 4` changed median wall 5.527→5.175 s,
  paired −4.28% [−6.10,−3.30]. All runs matched, 31,587,643 calls.
  Writer commit acknowledgement still accounted for a median 2,888 ms
  of recorded intervals with overlap. Preserve durability; this is not
  Result DB group commit. The CH60 binary rejected `--dump-empirical-pool`
  with `--result-db`; dropping the pools would change the selection problem.
* **CH61:** same eight targets as CH59 × five seeds. Initial 320-task
  check reduced dispatches 104→16 with eight grid misses in either arm;
  158,025,851 calls and identical 360-entry ranked index. The subsequent
  ten pairs reproduced these counts and all per-task checks across 6,400
  stream tasks. Median wall per 40 trials 12.389→6.801 s, paired change
  −45.51% [−46.26,−43.50]. Dividing 400 trials by summed wall per arm
  gives 3.219→5.808 trials/s (311→172 ms amortized, not latency). This
  reuses eight grids across seeds; it is **not** 400 distinct ligands.
  Three separate fresh-process wide replays of the initial data, including
  imports, receipt checks, reference diagnostics and selection, took
  0.71/0.71/0.75 s per 40 trials, outside the screen timing. The paired
  report reproduced byte-for-byte. No inference about 100k throughput.

```sh
# B=benchmarks/empirical_scoring, P=pinned chemistry Python,
# K=absolute coop-csa-20261228, L=absolute data/local, FD=release binary.
# Run GPU commands only inside the assigned device reservation.
$P -B $B/diversity_screen.py "$L" "$K" "$FD" NARROW --width 5
$P -B $B/diversity_screen.py "$L" "$K" "$FD" WIDE --width 32 --against NARROW
# Add --replay RAW --digest SHA for offline screen replay to a new output.
$P -B $B/diversity_batch.py "$K" "$FD" RAW59
$P -B $B/diversity_packed.py "$K" "$FD" RAW60
$P -B $B/diversity_batch_report.py "$L" "$K" "$FD" RAW59 REPORT59 --mode width --digest SHA59
$P -B $B/diversity_batch_report.py "$L" "$K" "$FD" RAW60 REPORT60 --mode packed --digest SHA60
$P -B $B/diversity_scale.py "$L" "$K" "$FD" RAW61
$P -B $B/diversity_scale.py "$L" "$K" "$FD" REPORT61 --raw RAW61 --digest SHA61
```

Private raw `coop-speed-59/{run1,pack1,pack2,screen5,screen32,scale1}`.
Use each printed seal separately. These scripts are for the pinned panel,
not arbitrary input libraries. No generic production speed guarantee.

## CH62: different ligands at one receptor (2026-12-29)

`diversity_shared.py ROOT BINARY RAW [--pilot]` uses the pinned primary
dev generation plan, sorted by target ID, with two distinct diverse2 centers
and unique source SMILES strings. Use the same prepared 10GS receptor and
box throughout. This is a throughput stress test, **not redocking accuracy**;
no native labels are transferred. `diversity_shared_report.py ROOT BINARY
RAW NEW --digest SHA [--pilot]` checks the external seal, per-stream identities,
ordered execution, accounting, one grid miss, and full per-task artifacts,
empirical pools, work and selected index. CPU pooling/selection is outside
process wall. RTX PRO 6000 Blackwell Max-Q, 580.196.07, CH57 executable,
1,024 chains per ligand, 30 proposals, OPT00 cap 128. No journal in this arm.

* 16 distinct inputs repeated ten times per width in five crossover blocks:
  1.36→3.39 ligands/s, median paired wall −58.92% [−61.43,−57.93].
  Per run 63,310,343 evaluations, 22,951 failed local solves included,
  144 selected poses. This is 16 distinct ligands, not 160.
* `--pilot` uses all 64 eligible distinct strings once per width. 35.176→
  13.638 s, 1.82→4.69 ligands/s. 212→76 batches, maximum actual width
  5→8, 253,413,392 evaluations, 87,833 failed local solves included,
  576 selected poses. This single pair is not a repeatability gate.

No comparison drift on either cohort. Two offline replays matched. Neither
arm reached 10 ligands/s. Prepared inputs, no claim about untested chemistry,
100k scale, durable output cost or scoring accuracy. Private evidence:
`coop-speed-62/run{16,64}`, `report{16,64}-{1,2}`.

## CH63: preserving full empirical pools in the text Result DB

The opt-in `text-empirical-pool-v1` format adds a fifth diagnostic to the
existing bounded Zstd writer, checkpoint and export path. Ordinary text DB
and DOF schemas do not gain columns. See [storage](cli-and-artifacts.md#compressed-screen-results).
This stores per-stream candidate pools; the final cross-conformer selector
is still an offline research tool, not a native DB ranking query.

CPU packed smoke on 16 stream tasks (two source ligands, 10GS receptor,
4 chains, 4 proposals, local 32, 3 modes, pool 12): 4,500 evaluations in
either run. PyArrow 27 read back matching per-ID poses, counters, inputs
and payload hashes. CLI extraction reproduced 64/64 SDF/PDBQT/TSV/pool
files byte-for-byte. Per-task files 1,079,434 bytes vs `results.parquet`
246,129 bytes; excludes journal and batch metadata, not a speed measurement.
Both finalized journals verified. `db_process_recovery` also interrupts
after commit, flips a byte of the fifth field, rejects the checkpoint,
restores it, resumes and exports both pools. A separate no-pose test checks
that diagnostic exports do not invent candidates.

GPU comparison procedure (not established by CPU tests):
`diversity_database.py ROOT BINARY RAW [--smoke]`, then in the pinned PyArrow
environment `diversity_db_report.py RAW NEW --digest SHA [--smoke]`.
Held constant: 16 shared-receptor ligands, 128 total stream tasks, ordered
resident-wide, width/streams 32, packed rows, resume and verification overlap
16. Check all five fields, work, grid and device provenance before comparing.
File and DB manifests can differ in timing and publication paths. Private
CPU evidence `coop-speed-62/cpu1`. A reservation timeout is not a failed
scientific run or evidence for a GPU speedup.

CH63 live GPU comparison (2026-12-29): `coop-speed-62/dbfull1`, seal
`f53e74f4dd8af9c0973fcacaa7d1728ff0dd8ccf99c91b17ed0ab65bf8e4b8d9`.
Ten file/DB pairs (16 ligands × 8 streams per run), 63,310,343 calls per run,
zero drift, two identical PyArrow reports. Effective rate 1.241 → 3.385
ligands/s, paired wall change −60.66% [−65.46, −58.90] by block bootstrap.
Median payload 19,385,090.5 → 3,922,730 bytes, median writer commit ack
7,484 → 370 ms. Both routes include recovery. Not a comparison to CH62's
non-resumable file path or a change to search speed.

A stricter offline replay compared each full task manifest except `timing_ms`
and the six CUDA timing counters. It also checked empty failure fields and
rank-1 score agreement at manifest precision (six decimals), not full-precision
score equality. The ten pairs retained zero drift and byte-identical `runs.csv`
and `summary.csv`. The historical seal does not independently hash `all.json`
or `warm.json`. Replay instead reconstructs both from the sealed plan and
first-seen ligand row order, requiring byte equality before comparing results.
These are checks on the archived input files, not proof of runtime file access.

## CH64: use the simple Vina route first

For screening start with **one prepared row per ligand**, independent ordered
analytic MC and OPT00. This is not `vina127_reference --cpp-search` (strict
Vina 1.2.7 CPU). For a file manifest with one task per ligand:

```sh
ferrumdock screen --manifest tasks.json --out-dir run --backend cuda \
  --device-ordinal 0 --policy-preset resident-wide@1 --scoring vina \
  --optimizer opt00 --ordered-pair-gradients --exhaustiveness 1024 \
  --mc-steps 30 --local-evals 128 --num-modes 9 --max-inflight 32 \
  --device-budget-mib 8192 --profile-stages
```

On a shared RTX PRO 6000 Blackwell Max-Q, 64 distinct eligible dev SMILES,
seed 42, fixed 10GS receptor for throughput (four runs), then **different**
experiment using each ligand's native receptor for pose recovery (two runs):

| GPU policy | Shared ligands/s | Native Top1/9 counts of 64 | Shared first run calls |
|---|---:|---:|---:|
| plain 1024 × 30 | 16.02 | 36 / 52 | 253,453,119 |
| plain 1024 × 15 | 27.03 | 36 / 50 | 131,232,789 |
| two G1 streams 2 × 512 × 30 | 10.85 | 35 / 50 | 253,415,403 |
| eight G1 streams 8 × 128 × 30 | 5.70 | 35 / 49 | 253,413,392 |

All runs completed; no within-policy repeat differences in task work, PTX,
pose artifacts or optional pool hashes. Same requested chains does not mean
same seeds, completed chains, pool depth, ranking, or actual calls. Changing
the stream count is **not** a lossless optimization. G1 streams alternate
two conformers; the reported modes use offline CH58 fill. Shared rate is
completed ligand runs / total screen wall including file outputs, excluding
preparation, separate warmup, readback and offline selection. Rates are not
single-request latency. Hit counts use the first run only, heavy symmetry
RMSD ≤2 Å, no fit, coordinates rounded to PDBQT precision. No PB-valid gate,
blind test or noninferiority claim. Do not replace 30 with 15 for free.

On the first 16 of these ligands, strict native Rust CPU full search (8 workers,
8 chains, fresh process and maps per ligand) took 117.518 s on the shared
receptor vs 5.064 s for **four** plain GPU 16-ligand batches. With each native
receptor, CPU took 113.513 s and both strict and plain scored 7/16 Top1,
10/16 Top9. This is not CPU batching, matched work, proof of equivalent
quality, or exact GPU Vina parity. CPU and GPU pilots ran concurrently.

Separate `scale_wave.py` 1,000 unique ChEMBL35 connectivity keys, 3PTB,
1024 × 15, local 128, nine requested / three stored, packed input, resume,
overlap 16, 32 streams, DB: 55.856 s (17.90/s), first journal commit 1.470 s,
999 grid hits, one miss. `verify_scale.py` PyArrow 27 checked 3,000 poses,
2,041,956,052 evaluations and 1,013,100/1,024,000 completed chains. One run,
not exclusive hardware or a comparison to historical four-receptor results.

Private evidence `coop-speed-64/{cpu,gpu,large}-{shared,native}`, `screen1k`.
Run `vina_routes.py ROOT FD RAW [--native] [--large | --reference REF]`, then
`vina_route_report.py LOCAL ROOT FD RAW NEW --digest SHA [--reference REF]`
with absolute input paths and pinned chemistry Python, assertions enabled.
`ROOT` is `coop-csa-20261228`. `--large` runs the table policies; default
16 includes extra controls. Pilot launcher hash pinned before adding `--large`.
Binary `d4a104c05961f118cfa3a236b57558174ee20986f4cb116b322663580d87bbf0`,
reference `c94871b769c99446fee088b781ccf28635c22546862511a7053a02911a29f2c9`.

## CH65–67: host selection, route check and ordered mixed-ligand execution

2026-12-29, RTX PRO 6000 Blackwell Max-Q, nonexclusive. CH65 changes only
host selection. Validate all rows, then apply the inclusive minimum-plus-window
cutoff **before** the stable energy/tie sort. If a just-admitted feasible best
and current have bit-identical FP32 translation, quaternion and torsions,
reuse that snapshot's geometry only. Keep separate candidate IDs, proposal
indices, energies, feasibility decisions, and counters. Do not skip admissions
or assume equivalent torsions across different prepared molecules.

Four receptors, 128 distinct ChEMBL connectivity keys per launch, 1024 × 15,
local 128, ordered, 32 streams, overlap 16/4, resume, nine modes requested,
three stored. Five ABBA blocks, ten adjacent pairs. 261,952,127 evaluations
and 384 stored poses per launch. Reader, PyArrow, effort and task signatures
matched across all 20 launches. Median host selection 629.09 → 447.56 ms,
paired median −23.77% [−33.88, −17.03]. Snapshot waits 5.074 → 5.375 s.
Total wall change **+1.16% [−0.80, +4.48]**, 3/10 wins, aggregate rates
13.44 → 13.23 tasks/s. These are separate overlapping stage counters and a
paired bootstrap (10,000 draws, seed 20261226), **not** an end-to-end speedup.
Median peak process VRAM 866 MiB in both arms. The final ordered-ragged-capable
release also passed a separate 128-task normal ordered parity check.

CH66 switches back to native receptors. All 39 previously exposed held targets
× seeds 42–46, two executables per arm, 1,170 target-seed runs. Two targets
reuse their sole conformer. Two builds produced identical per-task work, PTX,
pose files and optional full pool hashes in all 585 paired trials. Report each
target-seed once, not twice. Same receptor-frame hit convention as CH64:

| Route | Top1 /195 | Top9 /195 | Top1 /70 (8+ torsions) | Top9 /70 (8+) | Calls per build |
| --- | ---: | ---: | ---: | ---: | ---: |
| plain 1024 × 30 | 116 | 147 | 36 | 47 | 765,441,095 |
| plain 1024 × 15 | 113 | 147 | 33 | 48 | 396,597,238 |
| two G1 2 × 512 × 30 | 130 | 154 | 35 | 45 | 765,611,588 |

Two G1 vs plain 30: Top1 +7.18 pp [−0.51, +16.92], Top9 +3.59 pp
[−3.08, +12.31]. Whole-target bootstrap, five seeds kept together, 10,000
resamples, seed 20261226, no multiplicity correction. The observed gains are
confined to less flexible ligands and do not replicate the CH64 dev direction.
`vina_flex_report.py ROOT TRIALS NEW` replays the pinned `held1-replay/trials.csv`
with prepared conformer receipts from `ROOT/expand-held1`. Two G1 vs plain 30
on 0–7 torsions (25 targets) gave Top1 +12.00 pp [0.00,24.00], Top9 +7.20
[−3.20,20.00]. On 8+ (14 targets), Top1 −1.43 [−4.29,0.00], Top9 −2.86
[−7.14,0.00]. All 195 pairs differed in actual calls and 173 in completed
proposals. This contrast changes conformer assignment, stream seeds and ranking
together, so it does not isolate the effect of conformers.
Not blind, not PB-valid, not evidence to promote either a torsion gate or G1.
Native screen-only rates on the CH65 build were 2.23, 2.76 and 2.15 trials/s
respectively; these 39 separate receptors are not a fixed-receptor benchmark.

**CH93 tail-spacing control (offline, 2026-12-31).** Run
`vina_flex_fill.py LOCAL RAW TRIALS NEW [--dev]` with the same sealed inputs
as below. Preserve the first three symmetric G1 centers, then continue in
stable score order without revisiting earlier candidates; reduce the minimum
symmetry-aware spacing from 2 to 1.5 Å for ranks 4–9. Only evaluate against
references after selection. The full distance matrix must reproduce the
original 2 Å selection. No new docking or search work.

| Exposed subset | Top9 at 2 Å → tail 1.5 Å | Gain / loss | 2 Å distinct centers before → after |
| --- | ---: | ---: | ---: |
| Dev, seed 42 | 50 → 51 /64 | 1 / 0 | 576 → 502 |
| Dev, 8+ torsions | 19 → 19 /28 | 0 / 0 | 252 → 216 |
| Held, five seeds | 154 → 154 /195 | 3 / 3 | 1,751 → 1,575 |
| Held, 8+ torsions | 45 → 48 /70 | 3 / 0 | 630 → 570 |

The exposed 8+ improvement (+4.29 pp, target-bootstrap 95% interval
[0, 12.86], 14 targets, 10,000 draws, seed 20261226, no multiplicity
correction) did not repeat on dev. All three held losses were in 0–7.
**Reject as a default**: no overall held gain, poorer diversity, and no way
to recover a pose absent from the retained pool. Absence here does not prove
that the MC walk never generated a hit.

`vina_pool_gaps.py LOCAL RAW TRIALS NEW` replays the first build's five
sealed `two_g1` launches (held1 seal `2486f401ee1c0a9c39b0a6b20bdf0bc5fd7f52dffa9cb1a3eb1c866758fbaab9`).
It checks the frozen trial table and scores the reference only after selection.
Of 195 trials, 154 hit Top9, 18 more hit only in the retained 40-candidate
pool and 23 had no retained hit. On 8+ torsions these counts were 45, 11 and
14 of 70. Four of 14 flexible targets accounted for all 14 absent trials;
two missed in all five seeds. No absent trial hit the plain Top9. The three
flexible plain Top9 hits lost by two G1 were all still in the retained pool.
Among the 11 flexible pool-only misses, three had a hit visited but
suppressed during greedy fill. In the other eight, **all** hits were below
the last visited G1 rank when the ninth diverse pose was selected. Merely
relaxing the diversity radius cannot bring these eight forward in score order.
Compared with taking the first nine G1 scores on that same pool, symmetric
fill gained one hit and lost three on 8+ (gained six and lost zero on 0–7).
These are exposed-panel diagnostics, not an independent selector comparison.
A retained-pool miss cannot distinguish generation failure from earlier pruning.

For CH64 use `--dev` with `large-native` and `large-native-check5/trials.csv`.
Count only the first repeat at seed 42. On 64 dev targets the same diagnostic
gave 50 Top9, nine pool-only and five absent. On 28 targets with 8+ torsions:
19 Top9 vs 24 plain, five pool-only (one suppressed, four beyond cutoff) and
four absent. Symmetric fill gained one and lost zero relative to the score-only
nine on those 28. Both exposed panels point to low retained hit ranks, but
neither supports defaulting to two G1 or dropping symmetry checks.

CH67: an unordered live check reproduced `mixed-16/task-029` −3.639087 vs
−3.630971 on the third invocation (the source tree was being rebuilt between
invocations, so this is not a same-binary frequency estimate). The existing
PTX supports an in-loop ordered pair fold. Explicitly request `--ragged-mc
--resident-mc --ordered-pair-gradients --optimizer opt00` in CUDA `screen`.
This has its own mapping and journal identity and does not allocate a pair
stage. `live_gpu_screen_ordered` passed four processes, each testing 257 tasks
in solo, 16, 64, 256 and reversed 128 MiB split configurations, plus distinct
and homogeneous comparisons. The mixed tests compare effort, scores and all
pose artifacts against ordered solo. No PTX changes. This is a tested alternative,
not a fix for the atomic path or proof of steric/RE8 determinism.

The final single-device lane still failed the unmodified atomic controls:
CR07 split 4+4 vs 8 chain 5; 10GS seed 44 chain 0 sequential/concurrent
current energy −4.5940986 vs −4.5972805 after one proposal, same aggregate
953 evaluations/256 iterations; mixed-64 task-143 `scores.tsv`. These are
observed checkpoints, not the first divergent instruction. The CUDA suite
stopped at CR07; live dock 11 passed, screen 13 passed / 1 failed. The new
`live_ordered_cr07_split_preserves_every_chain` separately passed three
processes (32 chains each on 3PTB/1STP; in-loop and staged, 8 vs 4+4 vs 8).
The first reservation timed out before launch. No atomic check was relaxed.

Additional release check `ragged-real2`: first 64 CH64 3PTB ChEMBL rows,
1024 × 15, local 128, nine requested modes, width 32, files, one ABBA block.
All task identities, inputs, work, modes and artifacts matched, 130,815,224
calls and 64,875 completed chains per run. Ordinary staged ordered averaged
17.20/s vs in-loop ragged ordered 13.36/s. Keep ragged explicit, not a speed
recommendation. `ragged-real1` at 32 chains also matched solo vs widths 32/15.

Private evidence `coop-speed-65`: `ab1`, `check1`, `check2`, `final1`,
`stock{1,2,3}.log`, `ordered{1,2,3}.log`, `release-test1.log`, `held1`,
`held1-check`, `held1-replay`. Base `d4a104c0…`, CH65 `850f8f46…`, final
`ca8ffd0c…`. Reproduce ABBA using `scale_wave.py --multi --multi-overlap`,
`verify_scale.py`, and `compare_reuse.py ROOT BASE CH65 READER OUT 128
--abba --selection-stages`. Run `vina_held_routes.py LOCAL BASE CH65 RAW`,
then repeat with `--report NEW --digest SHA` in chemistry Python. Held seal
`2486f401ee1c0a9c39b0a6b20bdf0bc5fd7f52dffa9cb1a3eb1c866758fbaab9`.

## Reproduction

From repository root with the pinned private inputs, `P` the chemistry
Python and `L` the absolute local input directory, use a fresh `D` for each
split `S=dev` or `S=held_out`. Restrict GPU commands to an authorized device
and serialize via the existing benchmark lock. Every output must be new.

```sh
B=benchmarks/empirical_scoring/ensemble64.py
mkdir "$D"
for i in 0 1 2 3 4 5 6 7; do
  "$P" -B "$B" generate "$L" "$D" "$D/part$i" --split "$S" --part "$i"
done
"$P" -B "$B" generate "$L" "$D" "$D/h1" --split "$S" --supplement
N=gpu1; if test "$S" = dev; then N=gpu2; fi
flock /tmp/fd-gpu-bench.lock "$P" -B "$B" "$S" "$L" "$D" "$D/$N"
flock /tmp/fd-gpu-bench.lock "$P" -B "$B" "$S" "$L" "$D" "$D/hgpu1" --supplement
"$P" -B "$B" replay "$L" "$D" "$D/replay" --split "$S"
```
