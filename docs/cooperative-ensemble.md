# Cooperative conformer experiments — 2026-12-29

Research only. These experiments implement two different pieces. The first
combines independent per-conformer **CPU** CSA/RE8 searches at final selection.
The second tests the **CUDA** checkpoint with reciprocal children on one
ligand. The subsequent CPU migration study below passes rigid frames between
search stages. This is not a screening preset or an end-to-end GPU ensemble.

## CPU panel

Reuse the sealed [Ensemble64](ensemble-64.md) plans, including the separate
stereo-H supplement. No conformer is generated from a docking result. Use the
actual prepared ligand for each search, rather than copying torsion angles
across trees. Map heavy serials to the source graph before comparing poses.
Only the evaluation reference has its atom serials changed; keep coordinates
unchanged and check the mapping on replay. Steric S1, cooperative v1, RE8 and
reciprocal CSA+RE8 use the same 16 starts within a search, CPU FP64 analytic
Vina grid, OPT00 local cap 128, seeds 42–46. No native default change.

| Policy | First stream | Second stream |
|---|---|---|
| full | lowest energy, 32768 | none |
| split | lowest energy, 16384 | same input, 16384 |
| energy2 | as split | next lowest within window, 16384 |
| diverse2 | as split | farthest within window, 16384 |

If no alternative qualifies, the second stream uses the first conformer with
its own seed. Each second stream uses seed +1000. The ligand hash also seeds
the RNG; conformer replacement does **not** isolate internal geometry from
random-stream changes. Reuse only identical target, slot, conformer, cap,
arm and seed jobs. Split gives 32 starts and two checkpoints rather than 16
starts and one. Compare against split to isolate the input replacement policy.
Within a stream a crossover keeps the rigid frame of one parent and uses the
other parent's complete torsion vector. There is no interaction between the
streams during optimization. Crossover solves debit the receiving suffix.

Pool geometry-valid hard outcomes before truncation. Rank by the unnormalized
hard **direct objective** (including intra), then stream and candidate ID.
This post-search replay is not the grid objective, published affinity or G1.
Report direct calls separately, not within the nominal 32768 search cap.
Cluster by greedy receptor-frame heavy RMSD using state-preserving chiral
automorphisms, suppressing distances strictly below 2 Å. Evaluate ≤2 Å hits
at 1/3/9 and before clustering. Failed paired searches count as misses, not
as a surviving single-stream search. Missing receipts block the report.
Report evaluation mismatch counts. Bootstrap targets with all seeds together,
10,000 draws, seed 20261226. The split is previously explored; contrasts are
exploratory and unadjusted. Concurrent timings are not speed evidence.

### Preserve the prepared conformation

By default `search_policy_bench` samples **every** active torsion uniformly.
Thus a different starting molecule can preserve different fixed geometries
but does not necessarily retain its minimized torsional state. The optional
`--prepared-ladders 2|4` draws the original cohort, then resets the first 8
or 16 starts' torsion offsets to zero. Each complete four-slot ladder covers
all steric levels. Rigid frames and unselected slots are unchanged. Local
solves and proposals remain flexible. Restricted to fixed-cap CPU bank capture;
not a production `dock` flag. Replay checks frames against the corresponding
uniform cohort for each conformer; prepared arms need `--against`.

### Reproduce

Build `cargo build --release --locked --offline -p fd-cli --example search_policy_bench`.
Use the pinned chemistry Python `P`, local dataset root `L`, matching
Ensemble64 run directory `D` and a fresh output prefix `O`. For `pilot` use
the dev root (10GS, 1K1N, 3PTB; seed 42). For `dev` or `held_out` use the
corresponding `D`. Keep raw inputs, structures and per-target rows private.

```sh
B=benchmarks/empirical_scoring/cooperative_ensemble.py
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
"$P" -B "$B" "$S" "$L" "$D" "$O"
"$P" -B "$B" replay "$L" "$D" "$O-report" --raw "$O"
for N in 2 4; do
  "$P" -B "$B" "$S" "$L" "$D" "$O-l$N" --ladders "$N"
  "$P" -B "$B" replay "$L" "$D" "$O-l$N-report" --raw "$O-l$N" --against "$O"
done
```

The pilot passed all three initialization policies (13 commands × four arms
per policy). Each policy and arm used 98,304 total search calls over three
cases. This is a wiring check, not a quality result.

## Uniform torsion observations

The two main splits produced 386 + 188 successful commands (11,480
individual arm runs; shared streams counted once). On dev, all 410 cases
per method replayed with no failed or empty CSA+RE8 result:

| CSA+RE8 | Top-1/3/9/pool | Search calls | Post-search direct calls |
|---|---|---:|---:|
| full |147/196/213/237|13,433,149|52,684|
| split |152/199/221/242|13,434,019|67,253|
| energy2 |136/185/211/231|13,434,019|66,924|
| diverse2 |141/185/211/232|13,433,152|66,809|

Against split, energy2 lost 16 net Top-1 hits (−3.90 pp, 95% interval
[−7.32,−0.49]) with matched search calls in every pair. Diverse2 lost
11 (−2.68 pp [−6.59,1.22]), with one effort mismatch. Split versus full
Top-9 +1.95 pp [−2.44,6.59] also used more direct calls. RE8 without
crossover reached 158/222 Top-1/9 on split. These are not grounds to enable
multi-conformer initialization or crossover by default.

On the previously used held split, CSA+RE8 results reversed part of the
development trend. No failed or empty combinations in 195 cases per method:

| CSA+RE8 | Held Top-1/3/9/pool | Search calls | Post-search direct calls |
|---|---|---:|---:|
| full |58/79/85/95|6,389,760|25,865|
| split |75/92/105/113|6,388,898|32,857|
| energy2 |80/95/107/113|6,389,760|32,940|
| diverse2 |75/91/102/109|6,388,895|32,775|

Split versus full gained 8.72 pp Top-1 [2.56,15.38] and 10.26 pp Top-9
[4.62,16.41]. The additional change from split to energy2 was +2.56 pp
Top-1 [−4.10,9.23] and +1.03 pp Top-9 [−4.62,6.67]. Thus most of the
observed improvement over full was already present with the same conformer.
Changing to diverse2 yielded no net Top-1 gain over split. Without crossover,
RE8 split had 73/100 Top-1/9 and RE8 energy2 had 80/108. No consistent
crossover benefit. These results use much less search than the earlier GPU
Ensemble64 and a different selector; the percentages are not interchangeable.

## Prepared starts and frame migration (2026-12-29)

CH24 uses two separate CPU conformer searches. For diverse2 CSA+RE8, retaining
0/8/16 of the starting torsion vectors gave Top-1/9 of 141/211, 148/214 and
135/210 on dev (410 cases); 75/102, 81/110 and 87/109 on held (195). All
three use random rigid frames. Retaining all torsions did not reproduce the
held Top-1 increase on dev. Use eight prepared starts for the following
research control, not as a new default.

Paired replay of the saved CH24 CSA+RE8 diverse2 trials (target bootstrap,
95% intervals in percentage points; no multiplicity adjustment):

| Split / prepared starts | Top-1 vs uniform diverse2 | Top-9 vs uniform diverse2 | Top-1 vs same-depth split | Unequal search calls vs uniform / split |
|---|---:|---:|---:|---:|
| dev / 8 | +1.71 [−1.95,5.37] | +0.73 [−3.17,4.63] | −0.98 [−3.90,2.20] | 2 / 1 |
| dev / 16 | −1.46 [−5.37,2.44] | −0.24 [−5.12,4.39] | −2.20 [−5.85,1.46] | 3 / 2 |
| held / 8 | +3.08 [−2.05,7.69] | +4.10 [−0.51,8.72] | +3.59 [−1.54,9.74] | 0 / 2 |
| held / 16 | +6.15 [−0.51,13.33] | +3.59 [−2.56,10.26] | +5.64 [−1.54,13.33] | 2 / 1 |

Even for held / 8 versus uniform, where all 195 search-call counts matched,
post-search direct calls differed (32,909 versus 32,775). These are fixed-cap
comparisons, not equal-time or equal-total-work results.

CH25 changes **only** the second search's hard slots 0 and 4. Cluster the
first search's geometry-valid hard outcomes by direct objective and 2 Å
state-preserving symmetry RMSD. Take the two best cluster representatives.
Map both conformers to the same dense heavy-atom order, then fit a proper
Kabsch rotation using that fixed correspondence (not a minimum over symmetry
mappings). Apply it to the receiver's original world coordinates, root anchor
and orientation, never the donor's torsion array, charges, energy or gradient.
Keep a start unchanged for a missing donor, collinear fit or out-of-box
anchor. Score the new start in the receiver's own system. The fit does not
guarantee clash-free initialization. Check all transferred atom coordinates
within 1e−9 Å and unassigned raw starts exactly. No crystal coordinates enter
selection, fit or search. Seeds differ by 1000 between consecutive stages.

`search_policy_bench --elite-frames FILE` is restricted to one CPU bank fixture
with prepared ladders. The first line is the receiver FDMOL SHA-256; each seed
needs exactly one row per hard slot 0 and 4, `seed slot keep` or
`seed slot x y z qw qx qy qz` (absolute anchor Å, unit quaternion). Protocol
and cohort bind the frame file digest. Only the Python replay checks the
whole paired experiment including PDBQT, unmoved slots, reconstructed frames,
reference identities and post-search work. The harness runs four arms per
command with one shared cohort. **Only CSA+RE8 supplies donors and contributes
to the comparison.** Other arms consume the same frames, so their runs are
not independent evidence for migration. The seven pilot receiver streams
without overrides reproduced prior non-time records except the source digest.

| Split | Top-1/3/9/pool control → transfer | Total search calls per arm | Direct calls control → transfer |
|---|---|---:|---:|
| Dev |148/187/214/242 → 151/191/220/249|13,434,880|66,778 → 67,496|
| Held |81/97/110/115 → 83/97/110/116|6,388,895|32,909 → 33,220|

820/390 frame transfers; every paired search used equal measured calls.
All 605 no-transfer outcomes reproduced the prior two-ladder diverse2 trials.
No empty combinations. One failed initialization slot in each held arm; no
missing cohort starts. Target-bootstrap Top-1 changes +0.73 pp [−1.22,2.68]
and +1.03 [−1.54,3.59]; Top-9 +1.46 [−0.24,3.17] and 0 [−2.05,2.05].
No qualification. Where diverse2 repeats a single available conformer, this
is within-conformer migration (40 dev and 10 held cases).

The exploratory ≥8-active-torsion stratum had dev Top-9 49→56/180
(+3.89 pp [1.67,6.67]) but held 24→24/70 (0 pp [−4.29,4.29]). No
flexibility-specific promotion. Lower-flexibility Top-9 was 165→164/230 and
86→86/125 respectively.

CH26 repeats the same policy over four stages A→B→A→B. At each boundary,
reselect the best two representatives from the accumulated earlier hard pools,
using stage and candidate ID to break ties. The control uses the same seed
schedule and conformer assignments without transfer. Each stage receives
16,384 search calls; contrast **only** against the 65,536 control, not CH25.
These are sequential fixed-budget restarts, not continuous device-resident
chains. The CPU controller does not retain optimizer or RNG state across stages.

Both four-stage reports and private trial tables replayed byte-for-byte.

| Split | Top-1/3/9/pool control → transfer | Search calls control → transfer | Direct calls control → transfer |
|---|---|---|---|
| Dev |179/223/257/294 → 179/231/264/307|26,868,032 both|133,273 → 136,305|
| Held |98/114/130/139 → 102/117/128/140|12,777,789 → 12,778,655|65,926 → 66,850|

2,460/1,170 transferred starts; no failed or empty combined outcomes. Dev
had two failed initialization slots per arm. Held had two versus one. The
only unequal search effort pair (64,670 vs 65,536) hit Top-1 in both arms.
Dev pool coverage gained 3.17 pp [0.24,6.10] but held gained just 0.51 pp
[−1.03,2.56]. Held Top-1 +2.05 pp [−1.54,6.15], Top-9 −1.03 pp
[−3.59,1.54]. Do not infer sustained improvement or a speed benefit.

Use the two-prepared-ladder run `R` above, with its original absolute paths.
`M`, `G` and replay destinations must be new. Preserve the same binary for
all stages. Each replay regenerates schedules and checks raw receipts.

```sh
E=benchmarks/empirical_scoring/elite_migration.py
"$P" -B "$E" "$L" "$D" "$R" "$M"
"$P" -B "$E" "$L" "$D" "$R" "$M-replay" --replay "$M"
"$P" -B "$E" "$L" "$D" "$R" "$G" --prefix "$M"
"$P" -B "$E" "$L" "$D" "$R" "$G-replay" --prefix "$M" --replay "$G"
```

## Conformer and frame controls (2026-12-29)

Two separate comparisons against `diverse2` with two prepared ladders per
stream. Both retain eight prepared torsion starts and eight uniform starts
per 16,384-call search. No torsions frozen during MC. No elite donation between
streams. The common first stream and any identical second streams are reused;
only CSA+RE8 is evaluated here. Trial tables and summaries replayed bytewise.
Historical controls matched by target, seed, hits, calls and children.

* `pareto_csa.py` replaces **only** the second conformer with the second pick
  of [pareto8](ensemble-64.md#energydiversity-tradeoff-and-generation-depth-2026-12-29).
  The choice changes for 42/82 dev and 19/39 held targets. Use the original
  two-ladder binary for new streams. This also changes ligand-bound RNG.
* `elite_migration.py --spread` keeps the ligands. For hard slots 0 and 4
  of the second stream, generate 64 paired world-space frames using uniform
  anchors in the box and Haar rotations seeded by the ligand digest prefix
  and stream seed. Include the original pair first. Maximize the smallest
  receptor-frame heavy RMSD over pairs involving either changed slot among
  the eight prepared starts, with fixed atom correspondence. No crystal,
  receptor energy or search outcomes used. Replay verifies the anchor/rotation
  transform of every atom and all other starts unchanged. Root inside the box
  does not imply the whole ligand fits or avoids clashes. Frame generation is
  additional host work. This is not device-resident initialization.

| Split | Arm | Top-1/3/9/pool | Search / post calls |
|---|---|---|---|
| Dev | diverse2 |148/187/214/242|13,434,880 / 66,778|
| Dev | pareto2 |138/186/212/241|13,434,880 / 66,700|
| Dev | spread |147/188/217/243|13,434,880 / 66,506|
| Held | diverse2 |81/97/110/115|6,388,895 / 32,909|
| Held | pareto2 |81/98/110/116|6,389,760 / 32,883|
| Held | spread |80/98/111/116|6,388,895 / 32,803|

No failed or empty combinations. One held initialization failure for control
and spread, none for pareto2. Only one unequal search-effort pair (held pareto2).
Spread replaced 806/382 starts; median affected-pair gap rose 7.71→12.56 Å
and 7.51→12.28 Å. Held Top-9 +0.51 pp [−1.03,2.05]; pareto2 held Top-9
0 pp [−3.59,3.59]. No promotion. Spatial separation alone need not improve
pocket occupancy. Use the existing `L`, `D`, `R`, `P` inputs and new paths:

```sh
B=benchmarks/empirical_scoring
"$P" -B "$B/pareto_csa.py" "$L" "$D" "$R" "$C"
"$P" -B "$B/pareto_csa.py" "$L" "$D" "$R" "$C-replay" --replay "$C"
"$P" -B "$B/elite_migration.py" "$L" "$D" "$R" "$S" --spread
"$P" -B "$B/elite_migration.py" "$L" "$D" "$R" "$S-replay" --spread --replay "$S"
```

## Pocket and contact controls (2026-12-29)

Three two-stream CPU CSA+RE8 experiments, changing **only** the frame policy
for receiver slots 0 and 4. The eight prepared starts keep zero torsion offsets;
all later solves remain flexible. Reuse the checked two-ladder inputs. Raw and
replayed trial tables, probe counters and summaries matched. The common
unmodified stream comparison matched the previous control for every trial.

* `pocket` ranks the same 65 pairs as `spread` by a receptor proximity proxy,
  breaking ties by spread. Per ligand heavy atom count +1 at 2.5–4.5 Å from
  its nearest receptor heavy atom, −4 below 2 Å, −2 if outside the box. This
  is not an exclusion rule, a physical force or a Vina term.
* `novel` keeps the energy leader and chooses a second donor among the next
  three symmetry-clustered hard representatives by minimum positive typed
  contact Jaccard similarity to the leader. Empty fingerprints are not evidence
  of novelty; fall back to energy order. Ties retain energy order. This is a
  bounded one-boundary archive, not a continuous interaction history.
* `contact` perturbs each transferred rigid frame eight times with Gaussian
  rotation-vector components (σ=0.12 rad) and uniform shifts ±0.75 Å per axis.
  Compare in-box anchors and the original by proximity plus twice the number
  of shared donor contacts, then by Jaccard. Keep the fit without donor contacts.
  This changes initialization, not the MC acceptance law or mutation kernels.
  Both contact controls use `contacts25` residue proxies, excluding short and
  ionic features. They are neither PLIP nor evidence of protonation state.

| Split | Start policy | Top-1/3/9/pool | Post-search direct calls | Additional geometry / fingerprint probes |
|---|---|---|---:|---:|
| Dev | spread |147/188/217/243|66,506|0 / 0|
| Dev | pocket |150/186/215/241|66,609|53,300 / 0|
| Dev | migrate |151/191/220/249|67,496|0 / 0|
| Dev | novel |153/193/220/252|67,498|0 / 1,640|
| Dev | contact |156/195/218/249|67,625|7,378 / 8,198|
| Held | spread |80/98/111/116|32,803|0 / 0|
| Held | pocket |80/98/108/115|32,879|25,350 / 0|
| Held | migrate |83/97/110/116|33,220|0 / 0|
| Held | novel |84/99/113/117|33,258|0 / 780|
| Held | contact |82/97/110/115|33,328|3,510 / 3,900|

Equal measured search calls per pair (13,434,880 dev and 6,388,895 held per
arm); no failed/empty combinations. One failed initialization slot per held
arm. Additional work above excludes ordinary Kabsch, spread and clustering.
`changed` counts changed pair choices for pocket, changed second donor ranks
for novel, and changed individual frames for contact. Held novel Top-9 +1.54
pp [0,3.59], three gains and no losses, but dev zero net change. No promotion.
The same exposed splits and multiple unadjusted contrasts preclude a blind
quality claim. No comparison here establishes equal runtime.

Use `K` as the historical experiment root and the earlier `spread1-{split}`
and `migrate-{split}-1` replays. For both splits, set `D` to `expand1` or
`expand-held1`, `R` to `ce-l2-{split}-1` and `split` to dev or held_out.

```sh
for m in pocket novel contact; do
  x="$K/cf-$m-1-$split"
  "$P" -B "$B/elite_migration.py" "$L" "$D" "$R" "$x" --policy "$m"
  "$P" -B "$B/elite_migration.py" "$L" "$D" "$R" "$x-replay" --policy "$m" --replay "$x"
done
# Once both splits and the earlier controls are present:
"$P" -B "$B/pocket_pairs.py" "$K" "$K/new-pairs.csv"
```

## Resident checkpoint

`run_resident_crossover_re8` uses the existing exchange-capable resident
explorer and shared checkpoint. No lineage observer, new device ABI or PTX.
The host constructs child proposals and the CUDA hard evaluator solves them.
Only validated minima go into the existing one-shot suffix. A rigid replay
exactly matched ordinary RE8 after removing the empty crossover diagnostic.
The production CLI cannot opt into this path; the test-only integration
bypasses publication and the production receipt still rejects research work.

```sh
cargo test --locked --offline -p fd-cli --bin ferrumdock \
  live_resident_re8_crossover -- --ignored --nocapture --test-threads=1
```

10GS, seed 42, OPT00 local 48, RTX PRO 6000 Blackwell Max-Q CC 12.0,
driver 580.196.07, unchanged bundled PTX `4d26f615…`. Three separate processes
ran ordinary RE8 then crossover. Both used 32,768 calls, 16 exchange attempts,
32 cross evaluations and nine modes in every run. Fresh work 33 vs 96 calls;
two of two children installed in each crossover run. Child work is a **subset**
of fresh work. Counters were repeatable here; no bitwise pose equivalence,
multi-device qualification, speedup or accuracy improvement is claimed.

## Resident population restarts and repeatability (2026-12-29)

Test-only four-population crossover+RE8 on the same GPU model and bundled
PTX, local cap 48, per-population cap 16,384, seeds 42/1042/2042/3042. Each
population gets a fresh explorer and one suffix; the paired receptor grids
persist. All arms round-trip starts through the same world-coordinate path
and disable initialization retries. `none` uses independent populations,
`elite` transfers the first two feasible modes and `novel` retains the first
and minimizes heavy-atom contact Jaccard among the next three (4.5 Å XS-active
atom pairs, not CPU typed residue contacts). Selection is host-side. Slots 0
and 4 receive **poses only** on the same prepared ligand, not gradients or
energies. Explicit observed hard initialization calls are included, not added
twice. There is no continuous device bank, cross-ligand migration, pooled final
ranking, new production flag, or kernel change.

**Accounting PASS, deterministic repeatability FAIL.** Three untraced runs
of the instrumented fixture each completed 24 populations. Six transfers per
carry arm per ligand cost 288 hard initialization calls. 10GS used 60,459 joint
calls per arm, 1HSG used 54,546/55,403/55,403. Unused quotas and failed solves
are not rerouted. In run three the 10GS novel population at seed 2042 had a
different heavy-coordinate digest and 0 rather than 1 failed solve. The next
partner rank changed from 3 to 4 even though the last coordinate digest matched.

Nine additional traced processes recorded 6,588 local observation rows each.
Of 192 population comparisons to the first process, 183 matched, eight had
matching start hashes but changed observations, and one started differently
following a changed donor population. Six differed at the population summary.
One divergence was already visible at 10GS novel seed 3042, hard slot 8,
initialization attempt 0 (repeat 8): identical start hash and total 10.128722,
but gradient norm 56.237713 vs 56.23773 and different pose digest. This bounds
the first *observed* difference to a local solve, not a particular instruction.
The untraced and traced runs are distinct experiments. Do not interpret this
as proving atomic reduction order, a fix, or universal device behavior.

```sh
# Run serially under the assigned GPU lock, new file per process.
FD_TEST_POPULATION_TRACE=1 cargo test --locked --offline -p fd-cli --bin ferrumdock \
  live_resident_re8_four -- --ignored --nocapture --test-threads=1 > trace1.log 2>&1
python3 -B benchmarks/empirical_scoring/population_traces.py new.csv trace1.log trace2.log
# Exit 3 for any observed difference, nonzero for invalid evidence.
```

## Ordering probe and continuation (CH33/36, 2026-12-29)

At `8caccc7d` on RTX PRO 6000 Blackwell Max-Q, compare stock to a private
build forcing the existing ordered pair-gradient path for non-block steric MC
(`!BLOCK && (C::STERIC || flag30)`). PTX SHA-256 respectively
`4d26f6155d362eef8596b2852e1d666e58888b4dc565ae2eec45d196618d3af9` and
`9c7f8c4e1bfd885a5c48d2162925a2ed45f5f1dd7a90350bb6c76a4322cc826a`.
One warm-up each, five ABBA blocks of separate debug test processes with
tracing, same fixtures as above. Within each build 216/216 comparisons to its
first measured process matched. But comparing the nine earlier stock traces
to the new stock reference still finds eight observation differences and one
changed start. **Repeatability remains unresolved.** Between builds, 12/24
populations first differed at observations and 12 at starts. Per process,
6,588→6,592 observations, 346,729→346,780 evaluations, 130→142 failed solves.
Median traced process wall 9.880→4.475 s includes I/O and setup, not a matched
work production speedup. No kernel or default change. This does not isolate
the first divergent instruction or qualify grouped/concurrent execution.

A separate live `fd-cuda` test extended a drained suffix twice without a new
epoch. With one evaluation per proposal, 15 live slots and one failed slot,
all chain snapshots matched a continuous suffix; one subsequent slot-8
replacement preserved proposal indices, RNG, best poses and device counters.
Each extension charged 15 calls. Test-only; no general multi-boundary RE8,
lineage or device archive, no mid-solve continuation. `begin_suffix` remains
one-shot. Private logs: `coop-main-20261229/{repeat1,across.csv,persistent.log}`.

## Repeated archive and adaptive quota (CH37–39, 2026-12-29)

`benchmarks/empirical_scoring/shared_archive.py LOCAL K OUT --split dev`
(also `held_out`; add `--replay RAW` with a fresh OUT) takes the four-stage
A/B/A/B migration study above. At each boundary retain the best and choose
the least overlapping typed-contact partner among the next three eligible
representatives. Fingerprint using the originating prepared ligand; only
rigid frames transfer. Rebuild from accumulated hard outcomes on CPU, not a
persistent GPU bank. Replaying both splits reproduced trials, archive counts
and summaries. Compare energy-only → contact selection:

|split|Top-1|Top-3|Top-9|pool|search calls each|post calls|
|---|---:|---:|---:|---:|---:|---:|
|dev 410|179→184|231→233|264→268|307→309|26,868,032|136,305→136,153|
|exposed held 195|102→98|117→116|128→131|140→140|12,778,655|66,850→66,704|

4,920/2,340 additional contact probes; 839/415 changed partner ranks.
No missing outcomes, two/one failed initial slots per policy. Held Top-9
+1.54 pp [0,4.10] but Top-1 −2.05 [−4.10,−0.51] (paired target bootstrap,
10,000 draws, unadjusted). By original panel ligand active torsions, all
three net held Top-9 gains came from the 0–7 stratum. In the ≥8 stratum
contact donors had 22 Top-1, 11 more at ranks 2–9, five pool-only and 32
absent from the captured pool (70 total). Pool absence need not mean absence
from the full trajectory. Do not promote.

Separate `search_policy_bench` panel: `--arms factorial_s1,island_continue,island_donate,island_adaptive`
with 16 starts, seeds 42–46, 32,768 cap, local 128, one grid thread and repeat.
At the checkpoint rank hard slots by best accepted energy (then slot); pair
worst stalled with best recently improving, once each. Transfer floor(half)
of the stale suffix. Require four proposals, a live slot and positive suffix;
no fresh starts, bank restarts, soft transfers or reserve changes. The
`hard_suffix` receipt records slots 0/4/8/12. This is not `mc_adaptive`.

Redistribution occurred in 150/410 dev and 77/195 held runs. Against continue,
Top-1/9 stayed 156/217 dev, 86/110→87/111 held; ≥8 torsions unchanged at
46/60 and 17/30. All pairs matched measured calls (13,433,151 and 6,389,760
per arm); no incomplete runs. No speed inference from concurrent CPU jobs.
All 1,815 shared control run records reproduced the earlier `island2` panels
excluding timings and execution order. Only 8/410 and 6/195 adaptive common
output records changed from continue. Adaptive local terminations: 273,643
maximum evaluations, 25 gradient convergence, 30 line-search failures. The
cap includes truncated local budgets; these counts do not show that deeper
solves or earlier stops would improve quality. No default change. Private
`coop-main-20261229/{novel4,quota}-{dev,held_out}`.

## Heavy-balanced fragment crossover (CH40, 2026-12-29)

With the same CPU budget and roster as the quota panel run
`--arms factorial_s1,steric-cooperative-v1,coop_re8,coop_csa_re8,coop_fragment_re8,coop_heavy_fragment_re8`.
The new control chooses a proper subtree minimizing `abs(Nheavy - 2*moving_heavy)`
using membership in the prepared joint's moving list, not geometric displacement.
Ties retain the first joint. Descendants, fresh fallback, receiving hard solves
and accounting are unchanged. The panel CSV compares to the joint-balanced
fragment arm, not whole-vector crossover. Masks changed in 220/410 dev and
80/195 exposed held runs. Matched measured calls for every pair, no incomplete
runs; both summary replays exact. Top-1/9 dev 168/227→164/225, held
84/111→85/112. At ≥8 torsions dev 53/66→49/64, held 17/28→17/29. Dev
Top-1 −0.98 pp [−1.95,−0.24]; held +0.51 [0,1.54]. Do not promote.
Two repeats at 10GS and 1XJD, seeds 42/43, passed repeat validation.
Private `coop-main-20261229/frag-{dev,held_out}`. The single-device lane
also passed 248 fd-cuda and 23 CLI tests; neither those nor the CPU panel
qualifies deterministic cooperative GPU docking.

## Local depth and hard refinement (CH41–42, 2026-12-29)

**CH41.** Keep the CH40 CPU fixtures, binary, starts, seeds, 32,768 joint-call
cap and 15% promotion reserve. Vary OPT00 local evaluation and iteration caps
together for S1, v1, RE8 and CSA+RE8. This affects promotion and crossover
solves too. The sealed 128 control includes two additional fragment arms;
execution order differs. 4,840 new arm runs, no incomplete results. Below:
CSA+RE8 Top-1/9, not the separate two-stream or ordered GPU protocol.

|split|64|128|192|proposals at 64 / 128 / 192|
|---|---:|---:|---:|---:|
|dev 410|184/241|168/226|136/193|290,655 / 159,862 / 125,296|
|exposed held 195|85/110|83/111|80/99|139,301 / 76,536 / 59,797|

Dev actual evaluations 13,434,880 / 13,433,151 / 13,431,428 (one unequal
pair for each comparison to 128); held 6,389,760 each, every pair matched.
64 vs 128 Top-9 dev +3.66 pp [−1.22,8.78], held −0.51 [−7.18,6.15].
On ≥8 torsions, 64 vs 128 Top-9 unchanged at 65/180 and 27/70. 192 vs 128
dev −8.05 pp [−12.44,−3.66], held −6.15 [−12.82,0.51]. Keep 128.
Neither equal wall time nor independent validation; target bootstrap as above.

**CH42.** Use the *different*, sealed CE diverse2 prepared-ladders=2
CSA+RE8 hard pools (two 16,384-call streams). Reproduce each prior trial
before comparison. Keep direct ranking and the symmetry-aware 2 Å hit
criterion fixed. Vary only receptor-frame symmetry suppression radius:

|radius Å|0|1|1.5|2|2.5|3|
|---|---:|---:|---:|---:|---:|---:|
|dev Top-9|183|218|215|214|210|207|
|exposed held Top-9|99|109|109|110|107|105|

No suppression permits redundant poses. Top-1 remains 148/81. At fixed
2 Å suppression separately minimize the nine selected poses on the hard
analytic CPU Vina direct objective, using their own prepared systems. Verify
initial objective exactly and all retained coordinates within 1e−9 Å.
Replace only with a strictly lower objective passing the harness geometry
checks; recluster the entire resulting pool. This is not PoseBusters or a
change to the search promotion reserve. Two independent launches gave
identical raw replies and summaries on both splits.

|split|lower objective / attempts|extra direct calls|Top-1/3/9/pool before → after|
|---|---:|---:|---|
|dev|3,643/3,690|116,362|148/187/214/242 → 148/188/214/241|
|exposed held|1,735/1,755|55,334|81/97/110/115 → 80/97/109/115|

Zero solve errors. Extra calls include one replay plus up to 32 OPT00 calls
per pose, **outside** search and existing post-search scoring. Lower objective
was not a reliable indication of improved RMSD. No policy promoted.

```sh
B=benchmarks/empirical_scoring
L=$PWD/data/local; K=$L/coop-csa-20261228; W=$L/coop-main-20261229
P=$L/chem-venv/bin/python
S=dev # repeat with held_out, fresh output paths
D=64  # repeat with 192
A=(python3 -B "$B/cooperative_depth.py" "$W/frag-$S" "$L/panel_v2/targets" "$OUT" --split "$S" --depth "$D")
seal=$("${A[@]}" --workers 10)
"${A[@]}" --replay "$seal" --output "$OUT.csv"
cargo build --release --locked --offline -p fd-cli --example cooperative_refine
"$P" -B "$B/cooperative_clusters.py" "$L" "$K" "$OUT-cluster" --split "$S"
"$P" -B "$B/cooperative_clusters.py" "$L" "$K" "$OUT-refine" --split "$S" --binary target/release/examples/cooperative_refine
```

Private evidence: `coop-main-20261229/ch41-{64,192}-{dev,held_out}`,
`cluster41-{dev,held_out}-{3,4}`, `direct42-{dev,held_out}-{1,2}`. Direct
example SHA-256 `9e253f0b648b57bbb2d8cbf479be640912807bd084f672d302a4fdb0ac47a7f2`.

## Cooperative follow-up (2026-12-29)

Research only, based on `db51e87c` plus the experimental diff. No changes to
production defaults or bundled PTX. Private evidence under
`data/local/coop-next-20261229/`. Panels use the same 82 dev and 39 exposed
held targets, seeds 42–46, 32,768 search calls **cap**, local 128. The rows
below are separate paired comparisons, not a ranking across controllers.
Intervals resample targets with all seeds, 10,000 draws, seed 20261226;
no correction for multiple comparisons. Parallel CPU timings do not
establish a speedup.

### CH45, CH50/54, CH53: CPU controller comparisons

|treatment vs control|dev Top-1/9 control → treatment|exposed held Top-1/9|
|---|---|---|
|adaptive BFGS vs MC|149/216 → 140/200|76/100 → 69/89|
|partial restart vs fragment RE8|168/227 → 168/228|84/111 → 83/110|
|feedback vs RE8|163/224 → 161/225|84/111 → 87/113|

Zero unequal measured-call pairs in these contrasts. CH45 leaves init full,
then halves the next proposal cap after anything other than gradient
convergence (including errors); 275,429/132,341 shortened solves. This
aggressive rule does not distinguish a promising truncated solve from a
failed one. CH50/54 uses the prepared joint-balanced proper subtree, but
injects the slot's fresh torsions into a bank parent instead of borrowing
from another parent. It is a decomposition control, not independent fragment
docking. CH53 adjusts the next gap only: at least four attempts with ≤25%
acceptance → 16, ≥75% → 4, otherwise 8. Sweeps after gaps 4/8/16:
274/1175/4 dev, 140/539/4 held. Held Top-9 difference CI −1.03 to +3.08 pp.
Use `cooperative_wave.py` then `cooperative_panel.py --by-flexibility`;
`adapt-*`, `partial2-*`, `re-*` contain commands, exits, binary and seals.
First partial launcher left an empty directory; fresh run `partial2` passed.

### CH46–49, CH51–52, CH55–56: conformers and migration

`conformer_width.py` follows the hybrid trajectory of the sealed CH34
prefixes to at most 32. Stop on exhaustion or ≥95% coverage, complete
coverage within 3 kcal/mol of the floor and next novelty ≤0.25. No suffix
or crystal information in decisions. Fixed 8/16/32 vs adaptive selected
556/1013/1783/1657 centers dev and 272/477/827/772 held. Mean per-target
prefix coverage held 61.59/72.98/82.80/82.80%; dev 59.73/74.45/86.33/86.33%.
Coverage of sampled geometries is not docking recall or a new pharmacophore
model. The general preparation caps are unchanged.

Two-stage CSA+RE8, hard direct ranking and symmetry-aware 2 Å suppression:

|policy vs reference|dev Top-1/9/pool|held Top-1/9/pool|
|---|---|---|
|surface vs spread|147/217/243 → 148/213/241|80/111/116 → 81/111/116|
|0.75 Å prefix vs 0.375 Å|151/220/249 → 149/208/238|83/110/116 → 82/109/114|
|adaptive radius vs migration|151/220/249 → 152/220/251|83/110/116 → 83/111/116|
|balanced vs migration|151/220/249 → 153/220/251|83/110/116 → 83/113/117|

`cooperative_donors.py` surface keeps ≥90% of maximum frame separation then
maximizes the worse proximity score. Radius tries 3/2/1 Å to admit a
second donor within 2 kcal/mol of the leader. Balanced keeps the leader,
considers ranks 2–4 within 2 kcal/mol of rank 2 and maximizes contact
Jaccard distance plus d/(d+2) for symmetry RMSD d. Held Top-9 CI [0,3.59]
pp, dev [−0.98,0.98]. `coarse_prefix.py` keeps the second grid fine and
rechecks the original fine-prefix pool. One held effort mismatch, total
6,388,895 → 6,388,029. Other table rows match search calls, not post-search
calls. `contact_budget.py` retains first-half fingerprints and routes the
second half to a different conformer only below structure/contact diversity
thresholds. 33,406/16,551 contact probes, **zero** diverse routes across
605 trials; no evidence of adaptive benefit. This CPU replay is not a
persistent device archive. Replays matched trials and summary CSVs.

### CH43: PB2 fixed prepared CPU diagnostic

`cooperative_pb.py prepare LOCAL FIXTURES`, then `launch FIXTURES BINARY RAW
--digest INPUT_SHA`, `report FIXTURES RAW CSV --digest RUN_SHA` (digests
printed on preparation/launch). Q23 native holo box, one prepared start
structure per target, 16 randomized starts per seed. Map start heavy atom
serials to reference with the existing chiral identity gate. The five known
mismatches remain 25 misses per arm. 303 × 5 × 5 runs complete; no run
failures. 49,641,783 measured calls per arm. Binary SHA-256
`8f4360383a518260da0d38bf94bfdb404045ffe6da14162fa56ff0bc5479ae04`.

|arm|Top-1/9 out of 1,540 (1,515 mapped)|≥8 torsions, 680 mapped|
|---|---|---|
|factorial S1|584/845|203/278|
|steric v1|585/850|208/280|
|RE8|577/846|207/284|
|CSA+RE8|581/859|207/288|
|feedback|573/844|203/283|

CSA+RE8 vs RE8, identity subset: Top-9 +0.86 pp [−0.07,1.85], 29 gains
and 16 losses, no effort differences. Flexible subset +0.59 [−0.74,1.91].
These are **direct retained-graph** common-output hits, not chiral symmetry
RMSD, PB-valid, Joint, or an independent quality qualification. Do not
compare with the GPU G1 results. Full CH43 and production CH44 remain open.

### CH33: initialization probe and screen failure

`FD_TEST_PREFIX_PROBE=1 FD_TEST_PREFIX_NO_CARRY=1` with the ignored
four-population test replays 10GS seed 3042 slot 8 initialization over caps
1–48, 32 fresh workspaces each. `initial_prefix.py` compares float bits.
Removing earlier donations to 0/4 gives identical uploads across stock and
private ordered builds. Three processes per build: first returned pose
change at cap 8 (component 21, one ULP), inter/intra also differ; total and
gradient norm at 15, box violation at 16, work at 32 (288 vs 287). Not the
first differing instruction, not a reproduction of historical same-build
drift. A separate live stock screen test failed exact ledger agreement on
`mixed-256-device-split/task-129`, −3.630882 vs −3.630971 (`cli.log`).
The test also reverses task order and changes device budget; cause unknown.
Three isolated repeats passed, as did two resident RE8 tests. Keep the
original failure and exact comparison; no promotion.
