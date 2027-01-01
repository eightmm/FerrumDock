# Resident GPU screening: measurement and optimization plan

Scope: Linux NVIDIA, native FP32 Vina, ordered resident independent MC, OPT00 dense BFGS/Armijo. Not the FP64 Vina reference. No change to scoring, chains, iteration caps, accepted step order, seeds, clustering, ranking or output precision. Do not promote the experimental ordered path to the default. Scale ceiling: 100,000 unique ligands.

## Ordered OPT00 kernel probes (2027-01-01)

Four-fixture CUDA intervals, private builds, ten adjacent pairs against
stock PTX `d0a2dd3a3ddd` on the RTX PRO 6000 Blackwell Max-Q. Each probe
retained the checked fixture signatures and won 10/10 pairs. The intervals
are block-bootstrap estimates for paired time changes, not for screening
throughput; these are **compound** variants, not incremental savings.

| Run | PTX prefix | Stock → probe ms | Paired change [95% interval] |
| --- | --- | ---: | ---: |
| `dexp2-live1` | `72fbbaa55591` | 497.37 → 447.52 | −9.99% [−10.13, −9.83] |
| `rankstep1-live1` | `b9ae0f0c7afd` | 496.99 → 444.19 | −10.69% [−10.73, −10.53] |
| `cold1-live1` | `22e6a54be185` | 496.78 → 443.45 | −10.70% [−10.76, −10.65] |

The first combines pre-pair rejection with deferred radial gradients,
explicit rounding on replay and a guarded nonzero check. The later probes
also change dense BFGS scratch/layout and index stepping; the last changes
identity reset. None reaches the 15% kernel-time gate. Fixture agreement
does not prove general FP32 equivalence, sustained speed or atomic-path
determinism. No bundled kernel or default change.

`factor-live1` isolated two parts of the earlier radial compound, keeping
stock `3 * num_pairs` staging pitch. Each variant was compared to stock
on the four-fixture single-stream protocol, ten paired wins each. Median
paired kernel time changes (five-block bootstrap, unadjusted):

| Variant | Median summed time, ms | Paired change [95% interval] |
| --- | ---: | ---: |
| `layout_only` | 497.22 → 485.00 | −2.39% [−2.55, −2.30] |
| `radius_only` | 497.07 → 491.18 | −1.20% [−1.31, −1.18] |
| `layout_radius` | 497.52 → 475.59 | −4.35% [−4.69, −4.27] |

Layout includes BFGS scratch reuse, norm and dot changes. Radius includes
explicitly rounded replay, not just a storage change. Full-state hashes
matched; neither the separate effects nor their sum predict screen wall.
The combined change ranged from −2.51% on 1hsg to −9.84% on 3ptb.

`pair-host1` checked the extracted `full_exp` pair code against stock on
3,600,000 CPU cases: default Vina weights, replay guard edges and synthetic
finite weights (not necessarily CLI-admissible). Both used the radius FMA
order seen in emitted PTX and host `exp2` in place of `ex2.approx`. Status,
energy bits and validity agreed, including 300,000 singular cases and 6,276
nonfinite outputs. Among valid pairs, nonzero decisions agreed, 2,102,439
nonzero replays matched component bits, and 3,293,654 finite pair floors
had no violations. Replacing the stock radius with unfused host arithmetic
changed energy bits in 38,657 cases: a sensitivity control, **not** a GPU
mismatch. This does not test warp sums, device exponentials or JIT output.

`pair-guards1` separately checked the support predicates and emulated lane
stride and XOR reduction on the host. Negative repulsion, unsupported
profile and nonfinite lower bounds disabled pruning. All 3,888 synthetic
ramp/FMA and 972 fast-path edge checks passed. Five deliberately broken
variants were rejected (repulsion, profile, overflow, rounding toward
negative infinity and derivative magnitude). These are private diagnostic
tests, not coverage of a production pruning path.

`dexp2-scale1` tested `full_exp` end to end with four receptors, depth 8,
workspace reuse on and staged-only workspace off. After 32-task AB warmup
and 64-task ABBA, five crossover blocks of 1,000 tasks gave 45.50 → 50.82
tasks/s (21.98 → 19.68 ms/task amortized). Paired gain +11.80% [11.62,
12.02], 10/10 wins; snapshot wait −20.42%, selection +0.01%. All 20,320
rows matched reference effort, pose and artifact signatures; each 1,000
had 2,044,349,731 evaluations and 3,000 stored poses. SM clocks were
higher for the candidate in all ten pairs. This is a same-roster repeat,
not 20,320 distinct ligands or a clock-controlled sustained result.

`re10-widebase1` tested `wide_base` in 10k ABBA: 47.54, 54.25, 52.69,
45.81 tasks/s. Pooled A → B was 46.66 → 53.46 tasks/s (+14.56%), or
21.43 → 18.71 amortized ms/task. Both pairs favored B (+14.10%, +15.02%);
both also had higher median SM clocks on B. All 40,064 rows including the
warm pair matched the reference signatures, with 20,447,882,825 evaluations
per measured run. No 100k measurement for this variant. Neither a
head-to-head comparison with `full_exp` nor a 55 tasks/s qualification.

`re10-tcold1` tested `bound_cold` in 10k ABBA: 45.22, 50.06, 53.35,
40.39 tasks/s. Pooled A → B was 42.67 → 51.65 tasks/s (23.44 → 19.36
amortized ms/task). Both pairs favored B (+10.71%, +32.08%) but the
controls varied substantially. `owner10-1` found 4, 2, 0 and 18 of the
39 live owner intervals per launch below 40 tasks/s. No interval was
removed. All 40,064 rows including the warm pair matched the references;
20,447,882,825 evaluations per measured run. The +21.05% pooled gain
from just two pairs does not qualify a sustained 20% improvement.

`re10-dexp2` extended `full_exp` to 10k ABBA after separate 32-task
pilots. Rates were 48.16, 54.09, 54.09, 47.93 tasks/s; median 48.04 →
54.09/s (20.81 → 18.49 ms/task amortized), paired +12.58% (+12.30%,
+12.86%; two pairs, no confidence interval). Snapshot wait fell 18.85%;
selection rose 1.33%. All 40,064 rows matched reference signatures. Each
10k run completed 20,447,882,825 evaluations with 30,000 stored poses and
zero failures. Intent sync averaged 5.08–5.15 ms/call, but median SM clocks
were 1,987, 2,025, 2,032, 1,995 MHz. Not a sustained-speed qualification.

`rankstep1-scale1` used the same protocol against stock. Reference
signatures matched across 20,320 rows. At 1,000 tasks: 45.44 → 51.00
tasks/s (22.01 → 19.61 ms/task amortized), paired +11.80% [11.55, 12.34],
10/10 wins; snapshot wait −21.78%, selection +0.11%. Again the candidate
had higher SM clocks in every pair. Separate comparisons against stock do
not establish a gain from index stepping over `full_exp`.

`cold1-scale1` (`cold_diag`) gave 45.42 → 50.95 tasks/s, 22.02 → 19.63
ms/task, paired +11.72% [11.01, 12.56], 10/10 wins. `ordered-panel1`
recomputed these three 1k comparisons. Candidate SM clocks were higher in
30/30 pairs (paired medians +1.79%, +2.17%, +2.44% respectively). The
three samples use the same 1,000-task roster, not independent panels.

`interval-strata1` linked the same 60 finalized manifests by task ID,
atom/torsion counts and evaluations to `stop-live1` and `tight-live1`.
The 262 tasks with ≥8 active torsions accounted for 30.4–30.5% of summed
stock CUDA kernel intervals (arm medians). For those tasks the paired
change in mean interval was −12.69%, −13.04% and −13.25% respectively
for `full_exp`, `rankstep` and `cold_diag`; for the other 738 it was
−12.69%, −13.06% and −13.33%. These concurrent event intervals are not
wall time or the isolated four-fixture kernel gate. No evidence here for
limiting the probes to high-torsion ligands.

The high final gradient norm (>100,000× tolerance) share among cap stops
was higher for ≥8 torsions even within the 161–320 pair band (22.32% vs
16.46%, 96 vs 294 tasks) and the 321–640 band (35.83% vs 26.45%, 120 vs
113 tasks). Overall line-search failure shares were similar (5.95% vs
6.05% of solves). The residual norm is neither a pose-quality measurement
nor proof of a particular failure mechanism; no budget change.

Additional compound probes, four-fixture CUDA intervals only: `tcold1-live1`
496.93 → 441.26 ms (−11.25%), `widebase1-live1` 497.18 → 440.88 ms
(−11.31%), `violgrid1-live1` 497.22 → 455.71 ms (−8.37%), `quarter1-live1`
497.18 → 441.84 ms (−11.05%). Each won ten paired intervals vs stock;
none cleared the 15% gate. No single-change attribution.

`tcold1-scale1` extended `bound_cold` to 1k × 20 with the same ordered
reuse configuration. All 20,320 task rows including pilot and check runs
matched the reference. Median 45.98 → 51.96 tasks/s (21.75 → 19.25 ms/task
amortized); paired +12.97% [12.12, 13.64], 10/10 wins. Snapshot wait fell
17.14%, selection fell 1.76% and concurrent CUDA kernel intervals fell
11.80%. SM clocks were higher on B in all ten pairs. This is a separate
comparison to stock, not evidence that it beats the other compounds.

`widebase1-scale1` followed the same protocol and matched all 20,320
records. Median 46.13 → 51.96 tasks/s (21.68 → 19.25 ms/task amortized),
paired +12.80% [12.20, 13.23], 10/10 wins. Snapshot wait −19.06%,
selection +0.80%, mean concurrent kernel intervals −13.28%. The candidate
again had higher SM clocks in all pairs. The matching rounded rate for
`bound_cold` does not establish equivalence. Separately, `triple1-live1`
(`wide_both`) reduced four-fixture kernel time 496.58 → 436.39 ms, paired
−12.16% [−12.25, −11.93], 10/10 wins. Still short of 15%.

`peer-report1` (offline only) compared two endpoint folds against
`wide_both`. Replicating the remaining peer mask on all valid lanes kept
sm_120 static MATCH/VOTE/VOTEU/SHFL/WARPSYNC counts at 4/37/0/184/136;
subgroup shuffles changed them to 6/28/2/184/132. The resource checker
now counts MATCH, VOTE and uniform VOTEU separately. All prior opcode
counts matched on sm_75/89/120. `vote-archive1` failed on missing SASS
metadata; `vote-archive2` checked 690 digest-bound listings and separately
re-disassembled 42 legacy cubins byte-for-byte (330 distinct listings total,
110 per architecture). The latter do not establish historical provenance.
A CPU model matched 608,256 finite
endpoint cases including signed zero; the two changed PTX sites used the
peer mask for all three shuffles and retained full-warp final barriers.
Neither result proves convergence or a speedup. Given earlier standalone
[peer-mask regressions](../benchmarks/results/vina127_reference/PAIR_SCREEN.md#isolated-pair-experiments)
and no reduction in static shuffle count, defer live trials. No kernel change.

`owner100-1` independently checked the finalized manifests and scheduler
receipts of both radial orders and the first joint-guard pair (six 100k
processes). Divide each owner's 390 live intervals into ten successive
39-interval blocks; exclude the final partial drain from blocks only. The
joint-guard candidate exceeded 50 tasks/s in all ten blocks, radial in
10/10 AB and 6/10 BA, stock in none. Joint-guard live interval rates had
nearest-rank p05/median/p95 51.41/53.82/56.08 tasks/s; wall rate 53.55/s.
These are correlated completion intervals, not task latencies, independent
replicates or a sustained qualification. The radial BA worker overlap
remains included.

`triple1-scale1` extended `wide_both` to 1k ordered screens. All 20,320
rows including warm and pilot matched their respective reference signatures.
Throughput pooled over 10 measured pairs was 39.71 → 44.28 tasks/s
(25.18 → 22.58 amortized ms/task). The median paired change was +12.73%
(five-block bootstrap interval +4.71% to +18.74%), but the range was
−14.44% to +40.87%. Nine pairs favored B; only one B run reached 50/s.
Median paired CUDA kernel interval change was −12.79%, with all ten lower.
The four-fixture kernel gain did not establish a 50/s screening result.

`align1-live1` (`radalign` on top of `wide_both`, unchanged host allocation)
reduced the same four-fixture kernel time from 496.79 to 435.92 ms, paired
−12.24% [−12.40, −12.17], 10/10 wins. The control was stock, not `wide_both`;
this does not establish an incremental alignment gain or a throughput result.

`inline-jan-live1` / `inline-jan-proof1` compared an explicit output worker
and 20-thread budget with inline publication and a two-thread budget. Both
used the same `83914918` binary, affinity, ordered depth 8 and separate DB
roots. This changes two settings. At 1k × 20, 45.87 → 46.35 tasks/s
(21.80 → 21.58 ms/task amortized), paired +0.90% [0.46, 1.76], 9/10 wins.
Median journal commit and checkpoint sync counts fell from 250 to 130.5;
observe count remained 130.5. Writer acknowledgement time fell 50.10%
and DB append time 90.46%, but snapshot wait rose 11.06%. Stored results
and effort matched across 20,832 task records (22 separate 32-task warmups,
two 64-task pilots and 20 measured runs). The large differences in overlapping
stages were not wall savings of the same magnitude. No change to automatic
worker selection.

`db-lock-live1`, separate diagnostic build, timed acquisition of the result
DB mutex without changing its scope. All three 1k runs matched the reference
(2,044,349,731 evaluations and 3,000 stored poses per run). Append lock
acquisition accounted for 88.52–89.79% of append time, median 2.88% of wall
on the writer thread. Seal lock acquisition totaled 0.07–6.31 ms per run.
These timings overlap other work. They do not justify unlocking around
checkpoint synchronization or delaying ready commits.

`recovery-timing2` linked the 60 measured `full_exp`, `rankstep` and
`cold_diag` runs to finalized batch manifest digests. Across the six arm medians, intent sync took 5.06–5.22
ms/task on the verification worker, but the owner's verification wait was
only 0.024–0.037 ms/task. This does not bound contention elsewhere.
Writer commit acknowledgement took 2.62–2.72 ms/task with 3.96–4.01 tasks
per journal commit sync. These are overlapping or nested stage timings,
not available wall savings. An isolated ready-permit grouping prototype
was rejected: writing several durable intents before checking the first
input can leave later unstarted attempts open on verification failure.
Keep the worker's first-error boundary and per-attempt durability.

`norm-ptx1` checked the stock, `joint_guard`, `full_exp` and `cold_diag`
OPT00 MC entry images. Each had three self-accumulating square FMAs fed by
`div.rn.f32` and consumed by `sqrt.rn.f32`, and six other self-accumulating
products including matrix work. The candidates shuffled operands at seven
of those nine sites. All 36 isolated `fma.rn` → `fma.rz` mutations failed
the static check. Both source norm helpers return the absolute-value
expression at the first nonfinite input. This is not proof of matching
runtime operands, NaN payloads, JIT code or iteration histories.

## Stock repeatability diagnostic (2027-01-01)

`many-first1` used stock PTX, Warp4, 1STP and 10GS, seeds 42/44, eight
initialization/proposal/local-cap settings, widths 32 and 1,024, and 12
fresh initializations per cell on reused workspaces. Compare each repeat
with the first within the same cell and accumulation path. At width 1,024
atomic differed in 11/352 comparisons, **all against one first launch**:
10GS, seed 42, four initialization attempts allowed, four proposals,
local cap 180, budget 900 per chain. Only chain 1,023 changed snapshot
hash. Aggregate evaluations were 844,161 first vs 844,189 thereafter;
iterations 266,103 vs 266,062; best feasible chain remained 102. This
is one outlying launch, not 11 independent failures. Atomic width 32
and both ordered paths at both widths had 0/352 differences each. This
does not locate the first divergent operation or prove determinism.

`tail-jan1` moved that 10GS logical chain 1,023 with its initial pose and
budget among slots 0, 511 and min(width − 1, 1,023) at widths 1,023–1,025.
Width 1,023 omits logical chain 1,022; width 1,025 adds chain 1,024. At
each fresh prefix (0–4 proposals), all 108 observations (nine placements
× 12 repeats) agreed within each of atomic, in-loop ordered and staged
ordered. At four proposals all 108 atomic hashes matched the subsequent
`many-first1` launches, none the first. Changing placement did not reproduce
the outlier; this does not resolve it or establish cross-path equality.

`history-jan1` ran four five-launch sequences 24 times, with fresh
workspaces per sequence. For logical chain 1,023 the 240 atomic snapshots
matched the subsequent atomic runs and 240 in-loop ordered snapshots
matched the ordered baseline. One atomic cell nevertheless had two
batch effort classes; the sampled chain cannot certify the whole batch.

`clone-jan1` reproduced **atomic variation before any MC proposal**.
Stock PTX, Warp4, 10GS seed 42, logical chain 1,023 copied to every slot,
widths 1/3/4/5/32/33/1,024, 0–4 proposal prefixes, 12 repeats each.
Chains were initialized afresh; workspaces were reused per width, shared
by atomic and in-loop ordered, separate for staged ordered.
Atomic: 207/66,120 slot snapshots differed from the within-cell mode
(which always matched width one). At width 1,024 after initialization
alone, 14/12,288 differed across three mixed launches. All 14 differed
in current energy, gradient norm and best energy bits; ten differed in
evaluations. Iterations, RNG state and proposal count did not differ.
Both ordered paths had zero nonmodal slots and matched each other and
their width-one control at all 66,120 slots. These are diagnostic clones, not independent ligand trials.
The initialization includes local optimization, not just evaluation one.
This does not identify the first divergent instruction or reproduce the
specific earlier `many-first1` outlier.

`init-clone1` swept the local initialization cap (1, 2, 3, 4, 8, 16,
32, 64, 96, 114, 180) at width 1,024 with the same logical clone,
zero proposals and 12 fresh initializations per cap. All 135,168 slots
per mapping matched their respective within-cap mode. `fresh-clone1`
allocated a new workspace object per launch, limited initialization to
one attempt and added width one. All 135,300 slots per mapping matched
their respective first width-one snapshot at the same cap. At cap one
all initialized with exactly one evaluation. These are separate launches,
not trajectory checkpoints. Neither sweep reproduced the earlier variation;
this does not attribute it to workspace reuse or rule out atomic variation.

`sessions-jan1` stopped mid-probe at the 20-second timeout. With a
100-second per-process limit, `sessions-jan2` completed all six orders
of the three existing binaries (18 processes). `session-proof2` found
zero differences in 2,019,528 slots per mapping versus each mapping's
original reference (width one or the homogeneous width-1,024 cap control).
These are repeated clones, not independent samples. The earlier 207 atomic
differences remain unexplained.

`shared-cross1` exported the actual per-warp shared coordinates and atom
gradients with diagnostic PTX `d07caf52e5bf`, not the unused global scratch.
Four fixtures, seeds 32–63, 32 chains, 12 repeats, first evaluation only.
Against stock, chart gradients, RNG, energy fields and norm matched in
49,152 comparisons per path. Within each path 0/45,056 repeats differed.
Between atomic and in-loop ordered, coordinates, energies and RNG matched,
but 32,736/49,152 atom gradients, 28,824 chart gradients and 5,064 norms
differed bitwise. Counts include repeats. Mapping differences do not
explain the isolated within-path disagreement above.

`stock-prefix1` tested 1STP and 10GS with stock PTX, the two seeds and
widths above, one initialization attempt and **no proposals**. Across 12
local evaluation caps, 0/557,568 repeat comparisons differed per path.
This includes failed starts (42,216 atomic, 43,884 ordered including first
runs), with unavailable vector fields left absent. Not every cap was reached.

`atomic-cycle1` and `atomic-large-live1` took per-evaluation digests of
coordinates and atom gradients after the ordinary warp fold, with no
instrumentation inside the pair loop. The off-tree host overlays used
checked separate buffers, preserved the stock control and verified the
live record count against final chain counters. Ordered controls matched
stock; separate low-bit perturbations localized to the expected first
fold. In the natural atomic arms, 1STP 32 chains × 64 paired launches
per image (after a 3PTB predecessor) and 10GS 1,024 chains × 8 pairs per
shape and image did not reproduce an outlier. The latter used distinct
four-proposal trajectories and clones of logical chain 1023 with no
proposals; only physical lanes 992–1023 were traced and all 1,024 final
states checked. The instrumentation can change timing. This does not
clear CR07 or attribute earlier failures to CAS order. Evidence:
`atomic-controls-proof1`, `atomic-cycle-proof1`, `atomic-large-proof1`.

`atomic-cas-live1` added an off-tree conservation check for the same 10GS
protocol. For checked warps, sum initial gradient word bits, add the
bitwise increment around each successful CAS, subtract final gradient
word bits, all modulo 2³². A bit flip after the fold produced the expected
nonzero residue and gradient digest difference. The ordinary ordered
controls matched; the natural atomic repeats differed in 1/16 stock and
3/16 instrumented pairs (one final chain per pair, unchanged call counts).
Those instrumented divergences were at physical chains 606/516/944,
**outside** the observed 992–1023 window. Non-mutated checked rows produced
no nonzero residue, so this verifies the diagnostic and repeats the
nondeterminism but cannot attribute those four differences to CAS order
or rule out update loss at the differing chains.

`atomic-cas-all-live1` extended tracing to all 1,024 physical chains and
17,700,390 checked atomic evaluations; no natural difference in 16 pairs
per image. The same binaries with reverse image order and 48 pairs per
image (`atomic-cas-all-live2`) found one natural traced pair with different
intermediate gradient digests in two chains, at zero-based rows 217/218.
Coordinates and total energy matched at those rows, the modulo residue
was zero and both final chain snapshots and work agreed. All 49,167,750
reported instrumented atomic evaluations reached the conservation check;
no natural nonzero residue was observed, and the deliberate bit flip was
caught. No stock difference in that run. This supports—but does not
establish—rounding from different addition orders, as unchanged CAS
operands were not independently observed. It does not explain the earlier
stock-only differences or establish deterministic CUDA execution. No
product kernel change.

The next diagnostic (`atomic-operands-proof2`) added separate digests for
initial grid gradients and pair operands. The deliberate post-fold bit
flip changed the gradient digest without changing either operand digest,
and the conservation check caught it. One of 48 stock pairs diverged in
its final snapshot; none of the 48 instrumented pairs did. The latter
checked 49,167,750 reported evaluations, with no natural nonzero residue.
The stock divergence has no operand trace, so this run does not identify
its cause. The first offline check stopped on an undefined constant; the
reported result is the corrected replay of identical raw captures, not a
new device run.

## Recovery and isolated controls (2027-01-01)

Live result-DB commits no longer retain a second copy of their raw JSON
payload after validation. The on-disk event, sync boundary and replay
payload are unchanged; reopened journals still retain the exact bytes.
In `journal-live-memory3`, a CPU-only same-binary probe applied identical
300,002 frames from a sealed 100k journal in ten crossover pairs (plus
warmup). Retained raw bytes fell from 91,239,639 to zero; median GNU time
peak RSS fell from 146.80 to 58.18 MiB in the isolated state loop. Median
state-loop time fell from 2,031.31 to 1,965.77 ms; it excludes real journal
writes and syncs. This is not measured screening RSS, restart RSS, or an
end-to-end speedup.
`db-elide-recovery1` exercised ordered CUDA clean/SIGKILL/EFBIG paths,
768 tasks, 2,304 poses and 1,570,290,558 evaluations per arm. All logical
outputs matched each other and the prior CUDA control, with an independent
journal-prefix, attempt/credit and result audit. The first cross-check
selected the CPU baseline and failed; the corrected replay used the same
raw GPU runs. No physical OOM, ENOSPC or power-loss claim.

`db-elide-soak1` then repeated the fixed ordered 100k × 24-proposal lane
with `d65ff1e4` plus the journal elision (`11ce140e` production code)
against `57464d0f`, with the same bundled PTX. The intervening revisions before
the elision did not change host/device crate sources or lockfiles. All 100,000 per-ID
logical signatures matched the earlier 24-proposal soak, with 300,000 poses
and 318,736,783,048 evaluations per build. GNU time peak RSS was
620.46 → 530.48 MiB (−14.50%), and last-decile median RSS was
514.61 → 428.77 MiB. The candidate was slower in this single nonalternating
pair: 3,804.488 → 4,304.549 s, **26.285 → 23.231 tasks/s** (−11.62%).
Device and CPU were shared, and summed overlapping kernel event time
also increased 4.81% despite byte-identical PTX. The RSS reduction was
observed; runtime causality and a speed non-regression are not established.
Neither case is part of the 15-proposal throughput gate. The follow-up
`db-elide-times-live1` at 1k, still 24 proposals, verified identical
3,186,786,011 evaluations and 3,000 poses per arm. Pooled throughput was
17.920 → 18.125 tasks/s (55.803 → 55.172 amortized ms/task); paired median
+0.49% [−1.20%, +5.56%], five wins of ten across five crossover blocks.
Other compute contexts remained present. This does not reproduce a large
constant loss at 1k or establish non-regression at 100k. Keep the observed
100k timing in the record; repeat on an exclusive device before attributing it.
At the first owner sample above 90k terminal tasks to exit, the two runs
observed 26.97 → 16.72 tasks/s. The last *input-order* decile of matched
rows had +66.65% summed kernel-event time. These are different windows;
concurrent event sums are not wall, and neither isolates the slowdown's
cause (`db-elide-soak-tail1`).

The `portable-enospc-union1-proof` replay independently checked actual
Linux error 28 in private 32 MiB tmpfs mounts with the exact internal
package executable. CPU and ordered CUDA each recovered all 256 tasks,
768 stored poses and clean-vs-restored per-ID equality within that backend.
The CPU/CUDA runs reused 25/24 committed tasks, retried 5/32 open intents,
and recorded 1,078,042/523,877,619 evaluations. Each preserved the durable
journal byte prefix and validated an idempotent finalized resume. This
is not shared-disk exhaustion, GPU OOM, power loss or CPU/CUDA equivalence.

`text-top-live1` checked private borrowed-key rejection during ranked
text-DB export from a 347 MiB, 100k-row archive. Top-100 and Top-2,000
(one pose/task) matched an independent sorted-SDF byte oracle. The rank
stage shortened about 20%, but end-to-end medians were 364.57 → 364.92 ms
and 1,568.65 → 1,568.87 ms (ten pairs each), with full digest verification
and durable output retained. Do not adopt this micro-optimization as an
export speedup.

`grid-idle-live2` injected an allocation code 2 before the third regular
receptor-grid allocation. The exact retry kept the held load reservation,
released one unrequested private idle grid, and later loaded it again
(four allocation calls with no injection, six including the failed call
with injection). All 64 tasks completed in both arms with one attempt each,
192 stored poses and 131,062,826 evaluations per arm. Stored outputs and
effort signatures matched. This exercised the CUDA path with a synthetic
error; it did not exhaust GPU memory. The first verifier stopped because
it assumed the zero-valued optional retry counter was present. Its raw
control is retained.

`wave-sim-live2` **failed exact equivalence**. In a 96-task atomic ABBA
check both simulated failures reclaimed 15 reserved suffix workspaces and
retried once. All arms completed with 96 attempts and 288 stored poses.
The second injected run differed on one task: +123 evaluations (196,198,799
vs 196,198,676), +2 truncated and −2 failed local solves, +3 feasible
candidates observed. Only candidate IDs changed in the three pose metadata
records, but all three artifact digests changed. `wave-diff1` retained the
failure. Not physical memory exhaustion or evidence that retry caused it.

`wave-ordered-live1` **failed the harness assertion before injection**.
The ordered non-ragged resident CLI routes through continuous dispatch,
not the instrumented wave allocator. `wave-route1` checked the successful
control: 96 single-task launches, 96 completed rows, 288 poses, 196,240,974
evaluations, zero wave allocator hits. Ordered suffix injection: **not run**.
This does not clear the atomic discrepancy or test the continuous retry.

`grid-green-live2` (private host allocation injection, `grid-green-proof3`)
checked four receptors and 64 tasks, depth 8. A single injected CUDA
allocation error 2 on the second regular grid load triggered one retry.
Both control and retry matched 131,062,826 evaluations and 192 stored poses.
Failing the retry too left 16 failures on that receptor, 48 successful tasks
and 98,179,276 evaluations. All three runs had 64 journal attempts. No
physical exhaustion or active-stream drain is inferred from this check.

`grid-active-live1` used four contiguous receptor groups and depth 20.
The first checker failed by assuming each scheduler visit retired a ticket.
`grid-active-proof2` replayed the unchanged logs, checking the exact active
and ticket sequences 4,4,4,3,1,0 and observed queue 4,4,4,5,7,0 for both
injections. The retry used the same representative and byte count, with no
intervening load. Journal, DB, failures and per-task results matched the
corresponding depth-8 expectations. Injection is still not physical OOM.

`recovery-jan-cpu1`, clean `01ec7f71` (CLI `65ad644b…`), ran
`recovery_wave.py` with `--backend cpu --count 768 --multi-overlap
--negative-probes --require-drain --require-wave-history`. Clean, SIGKILL
restart and EFBIG recovery each completed 768 tasks, 2,304 stored poses,
3,222,051 evaluations. Restart reused four commits and retried seven open
intents; EFBIG recovery reused one and retried eight. Each arm recorded two
live samples and a clean exit drain. Nine negative checks rejected changed
requests/inputs, corruption, duplicate IDs or a blocked path. Reopening the
finalized result changed none of the four checked hashes. Independent
readback and all 2,304 Parquet rows matched by task for stored payloads,
manifest effort, poses and artifact metadata (logical digest `b3c42d6a…`);
physical order differed. This tests neither power loss nor ENOSPC.

`recovery-jan-refill1`, same clean revision and four-receptor recovery
harness, CUDA ordered reuse with depth 8 and refill enabled. The three
DBs each passed independent readback (768 tasks, 2,304 stored poses,
1,570,290,558 evaluations, logical digest `08efeea4…`), despite different
physical ordering. SIGKILL recovery reused 219 commits and retried 26
open intents; EFBIG recovery reused none and retried 32. Each arm had two
live samples and an exit drain. This does not count discarded computation
as completed work. Separately, `lane-01ec7f71-1` passed the CUDA smoke and
30 ignored library tests; this is not the complete integration suite.

`sim-oom-live1` used a private host overlay for the continuous path, not
the wave reservation fix. Before Hessian allocation, return CUDA allocation
error 2 on fresh call 3, or calls 3 and 4. The first case retried exactly
once; the second also deferred once. Both and the uninjected GPU control
completed 64 tasks with 64 logical attempts, 192 stored poses and
131,062,826 evaluations, logical signature `fd8eab91…`. The error was
injected, not physical device exhaustion.

`rec1-live1`, experimental reuse of host candidate buffers against `ff2fd164`,
kept 20,256 task records equivalent (64 ABBA and 1k × 20, depth 8).
Selection fell from 4.614 to 4.388 ms/task (paired median −7.95%), but
throughput was 45.21 vs 45.25/s (paired −0.18%, block interval −1.81 to
+2.58%, 5/10 wins). RSS rose from 220.09 to 260.65 MiB and the retained
buffers were not charged to the host budget. Rejected.

`longdim-live1` checked stock, `joint_guard`, `full_exp` and `cold_diag`
on synthetic geometry with 63–256 dimensions and 0/33/1023/1024/1025 pairs.
Explicit staged Warp4 ordered launches, ordinary and compact workspace,
five chains and four reinitialized cases (one repeat): 2,560 rows including
controls, zero effort or per-chain hash differences (28 state fields and
both poses) against matching stock. This is neither a physical-ligand
benchmark nor evidence that every optimizer branch ran.

`split64-jan1` checked the isolated ordered launch with stock, radial replay
and radial plus the pre-pair guard, in ABCCBA order. Four fixtures × 64 seeds
× 65 chains gave 16,640 distinct fixture/seed/chain cases (16,383 initialized).
For each image and repetition, compare 15 proposals to compact 4+4+7 using
state and current/best pose bit digests. The 6,144 groups (399,360 chain
observations including repetitions and both schedules) agreed. This is not a
proof of atomic reproducibility, of the numerical bound for arbitrary inputs,
or of end-to-end speed. No bundled PTX change.

**Correction (2027-01-01):** discard the `atom-first1` coordinate and
atom-gradient comparison and its corresponding artifact columns. All four
fixtures have ≤64 atoms (12/19/39/49). `fd_vina_mc_chunk_warp_f32` selects
per-warp shared coordinates and gradients for these sizes. The host probe
read unused global scratch, not a copy of those shared arrays; even a
nonzero buffer is not evidence. The separate `grad-first1` read chart
gradients from `work_vecs`, energy fields and RNG at **one** evaluation,
zero proposals. For each of atomic and ordered, four fixtures × seeds
32–63 × 32 chains × 11 comparisons against the first of 12 runs gave
45,056 matches. This does not locate the first later divergence or clear
CR07. Require explicit device export and positive write checks for atom data.

## Pair-distance rounding check (2027-01-01)

`radius-jan2` checked a specific contraction risk in the private ordered
OPT00 experiments. The stock PTX at the pair square root (line 86536,
`eval_opt00_bounded`) uses `mul.f32` on y, then RN FMAs for x and z:
`sqrt.rn(fma(z,z,fma(x,x,y*y)))`. The two sites (forward and replay) in
each of `radial1_both`, `joint_guard`, `full_exp`, `cold_diag`,
`replay_viol` and `quarters` have the same operand order. The last four
explicitly round the multiply to nearest. Tracing through the subtracts
checked offsets 0/4/8 on the same two base registers per site. An outer
FMA rounding mutation was rejected. The first checker missed the longer
`replay_viol` gap; the repeat checked all 13 sites. This addresses the
emitted PTX expression only, not equality of values reaching each site,
JIT code, pruning safety or performance. No kernel promotion.

## Early rejection experiments (2027-01-01)

`jg1-scale1`, private radial replay plus pre-pair rejection versus stock,
ordered Warp4 depth 8 with reuse, 32 AB warm-up, 64 ABBA, 1k × 20. All
20,320 task records matched for recorded effort and stored results. Median
throughput 45.24 to 50.06/s (22.105 to 19.978 ms/task equivalent), paired
+10.54% (five-block bootstrap +9.88 to +11.16%, 10/10). The separate
four-fixture kernel time fell 8.50% (`jg1-live1`). Not sustained performance
or an approved change to the bundled PTX.

`re10-guard1` kept that reuse-on configuration. Separate 32-task warm-up
per arm, then 10k ABBA: 47.69, 52.54, 52.68, 47.65 tasks/s. Median rates
47.67 → 52.61/s (20.98 → 19.01 ms/task equivalent), paired +10.38%
(+10.19%, +10.56%; two pairs, no confidence interval). Snapshot wait fell
19.50% while candidate selection rose 1.81%. All 40,064 records matched
reference signatures, with 20,447,882,825 evaluations and 30,000 stored
poses per 10k run. Median sampled SM clocks were 1,987, 2,032, 2,025,
1,980 MHz respectively. This compares a compound kernel against stock,
not the incremental contribution of the bound or a sustained-speed test.

`jg100-live1` (2027-01-01) extended this configuration to one 100k A/B
pair, host `ff2fd164`, stock `d0a2dd3a…` then private `73116441…` PTX,
separate 32-task pilots. Screen wall including DB publication fell from
2,158.037 to 1,867.512 s, **46.34 → 53.55 tasks/s** (+15.56%), 21.58 →
18.68 ms/task amortized. `jg100-proof1` verified both 344-group DBs:
zero failures, 204,467,451,175 evaluations and 300,000 stored poses each;
per-task effort, stored poses and artifact metadata matched the depth-8
reference. It did not compare the six unstored modes. Neither timed arm
intersected the flagged worker window in `rad100ba-live1`.

`jg-regime1` checked paired timer and telemetry exports. Mean CUDA kernel
event intervals fell 146.60 → 134.57 ms (−8.21%, lower in all ten 10k
manifest slices); D2H intervals rose 17.09 → 20.99 ms. Median SM clocks
were 2,017 → 2,025 MHz. Intent sync fell 8.52 → 5.18 ms/call and mean
observe, checkpoint and commit sync times also fell 38–40% per call.
The two earlier radial comparisons also had faster syncs in the candidate
arm, including in reverse order. These are overlapping timers, not costs
to subtract from wall. Do not attribute the 290.53 s difference solely to
the kernel or treat slices as independent repetitions. No default change.

`dex100-live1` tested `full_exp` in one separate 100k AB pair. Stock
2,066.664 s → candidate 1,922.348 s, **48.39 → 52.02 tasks/s** (+7.51%),
20.67 → 19.22 amortized ms/task. Both arms: 344 row groups, 300,000 stored
poses, zero failed tasks, 204,467,451,175 evaluations and the reference
signature. Mean CUDA kernel intervals fell 9.11% (nine of ten manifest
deciles lower); ≥8 torsions −9.60%, others −8.89%. Median SM clocks were
1,987 → 2,040 MHz and intent sync per call rose 14.40%. Nine of ten live
blocks crossed 50 tasks/s on B, but the full run missed 55. One pair,
no reverse-order control, not a direct comparison against `joint_guard`.
`scale-dex3` cross-checked per-variant binary and PTX hashes across sizes.
Worker overlap not independently audited is unknown, not zero; GPU
exclusivity was not established. No change to the bundled PTX.

`jg100ba-live1` repeated the same 100k `joint_guard` comparison in reverse order.
`joint_guard` ran first (1,863.564 s, **53.66 tasks/s**), then stock
(2,067.855 s, **48.36 tasks/s**), a 10.96% throughput gain. `jg100ba-proof1`
verified the same per-task signature, 344 groups, 300,000 stored poses,
204,467,451,175 evaluations and zero failures for each arm. Across AB and
BA, pooled throughput was **47.33 → 53.60 tasks/s** (+13.26%), or 21.13 →
18.66 ms/task amortized. Both candidate runs exceeded 50; neither reached
55. The mean candidate wall would have to fall another 47.36 s to reach 55.

`jg-regime2` / `scale-bands2`: BA mean kernel event intervals fell 151.33 →
134.73 ms (−10.97%), lower in all ten manifest slices. The 26,386 tasks
with ≥8 torsions showed −8.66% in AB and −11.16% in BA, versus −8.01%
and −10.88% for the other tasks. Unlike AB, BA intent sync was 2.81%
slower per call and D2H intervals fell 16.03%. Median SM clocks in BA
were 1,987 MHz stock and 2,025 MHz candidate. These are two pairs on a
repeated roster, not independent panels or a kernel-only speedup. Worker
overlap was not established for BA. Keep the default kernel unchanged.

`finite-pose1` / `finite-real1`: retain the exact CPU tree's separate
finite-coordinate check. Compared fused checks, a fused branch-free check
and a branch-free separate fold on 30 synthetic trees and the first 1,000
prepared trees × 64 generated poses. All XYZ bits matched. Across two
10-pair passes on the prepared trees, fused elapsed changes were −0.18%
and −0.86% overall but +0.79% and +0.53% for ≥8 torsions. The branch-free
fusion changed overall time by −0.08% and −0.22%; the separate fold by
+0.34% and +0.52%. Same-code control: +0.85% and −0.04%. No compelling
win. Timings exclude pose allocation and screening.

In the opt-in final-current admission path, skip geometry reconstruction
when the device violation already fails the tolerance check. Keep the host
feasibility check for survivors. Ordinary extraction still consumes IDs
for infeasible snapshots and is unchanged. No wall-time claim for this
shortcut.

`half-live1` / `half-proof1`: **reject the additional midpoint check**.
After the `tight-live1` pre-pair test, check at half the tiles (rounded up)
for 97–1024 pairs. The 1k diagnostic matched the reference and counted
58,748,978 additional rejects in 1,276,983,391 nominal eligible trials
across 835 tasks. The implied 260,344,735 saved suffix tiles are 1.56% of
all nominal visits or 2.10% of remaining visits. This misses both pilot
criteria (at least 5% of all tiles, at most 15 checks per reject; observed
21.74). No pair work was actually skipped; this is not a timed speedup or
a proof about nonfinite inputs. The 64-task check is a prefix, not a holdout.

`tight-live1` evaluated a **different**, default-coefficient-only bound
without skipping any pair calculation. On 1k tasks, 490,687,510 of
2,044,349,731 evaluations predicted rejection before pairs (24.00%, up
from 23.44%); 27.72% for ≥8 active torsions. No observed false rejection
in the instrumented checks. This fraction is not a time saving or proof for
all inputs. The candidate depends on the exponential implementation, the
combined repulsion/H-bond floor, and identical FP32 reduction order.

## 100k verification depth 8 with reuse (2027-01-01)

`jan100-depth8-1`, clean `83914918d942bcad943c430f1bcee4d3a7cbe200`,
CLI `7a0e8f2c…`, PTX `d0a2dd3a…`, single RTX PRO 6000 Blackwell Max-Q.
Use the depth-8 configuration below: four receptors, 32 streams/inflight,
ordered Warp4 Vina OPT00, reuse on, staged off, 1,024 × 15 × 128, nine
requested modes, three stored. Separate warm-up of 32 tasks (1.632 s).
Prepared inputs to journaled result DB, excluding preparation and offline
replay: **100,000 unique completions in 2,159.460 s (46.308/s)**, equivalent
21.595 ms/task, not individual request latency. One run, not a paired gain,
a multi-hour soak or a default change. The 50/s target needs another
159.46 s off that wall time at unchanged outputs and effort.

- No failed tasks, retries or OOM splits. Peak open intents 32, pending
  chunks 24. 59 fresh workspaces, 99,941 rebinds; 4 grid misses, no evictions.
  GNU time peak RSS 541.61 MiB; sampled process GPU peak 1,170 MiB
  (17,965 samples). These are not allocation bounds.
- Stream synchronization 1,243.74 s, candidate selection 394.41 s,
  intent sync 532.97 s and snapshot decode 24.26 s. These clocks overlap;
  they cannot be added or interpreted as achievable wall-time savings.
- Independent replay `jan100-proof1` checked the warm and measured rosters,
  journal, native readback and 344 measured Parquet groups. DB SHA-256
  `c6e77ec5c3e829c55988f7173ad0f691df1a436a8e1d31532573200ccc246227`.
  Every task matched **both** historical signature maps below, including
  incomplete chains and actual effort. No claim about unstored modes.
- Workload breakdown (`jan100-event-strata1`): all 100,000 atom counts,
  active torsion counts and evaluation totals matched the stored manifests.
  56,070 tasks had 4–7 torsions and accounted for 54.41% of summed kernel
  event intervals. 26,386 had ≥8 torsions (31.04% of intervals). Only 545
  had ≥16 torsions. Separately, 40,891 had 25–32 atoms and 28,008 had
  33–48 atoms; no task exceeded 64 atoms. These are overlapping dimensions.
  For each task, divide kernel interval per evaluation by the median of
  that quantity in its 1,000-commit block. The median ratio was 0.977 for
  4–7 torsions and 1.150 for 8–11. This descriptive normalization does not
  isolate ligand effects from stream contention or turn events into wall time.

## Ordinary resident MC readback checks (2027-01-01)

A terminal readback must be nonempty, with consistent initialization,
best/feasibility flags, proposal index, solve classification, iteration
charges and budget status. The CLI also checks the original task width,
per-chain quota (including the remainder), and the proposal round reached
by active chains. On an execution error an earlier validated chunk may
represent a shorter prefix. It still contributes known evaluations, but
unobserved launched work makes the total incomplete and proposals unknown.
A malformed readback does not supply a trustworthy prefix: report zero
known evaluations, incomplete accounting and unknown proposals.

For ordinary fixed local caps only, let `J = min(iteration cap, evaluation
cap − 1)` and `E` count eligible solves including initialization. Each
fully funded truncation needs at least `J` trials. Allow for one possibly
short final truncation if quota ran out. With `F` the remaining count,
require at least `E + max(iterations, F × J)` evaluations. These are
necessary checks, not a reconstruction of individual solve histories.
Do not apply the fixed-cap bound to arbitrary device chunks or steric
restarts with refreshed quotas. No new device counters or PTX changes.

`integrated-charge-live1` on RTX PRO 6000 Blackwell Max-Q passed nine
screen, two docking and one explicit cohort test. The seven-task early
refill/recovery fixture passed three times (4 baseline observe groups,
4/4/5 refill; peak host charge 299,854 vs 443,496 bytes). This checks
readback and recovery, not a minimum refill rate. Separately, the offline
1STP start test confirmed that replacing only the torsions preserved rigid
draws at seeds 42, 43 and 99 and retained four initialization attempts.
Explicit full poses have one attempt.

A later mock-driver regression simulated `cuStreamSynchronize` error 700
followed by successful `cuCtxSynchronize`. That fallback can retire leases,
but no longer turns the failed stream wait into a successful recovery for
workspace reuse. This is not a live driver error injection.

## Historical 100k effort reconciliation (2027-01-01)

Replayed both `ce142677` four-receptor databases (`scale1-100000`, inline
and overlap), including journal, reader, input roster and prepared library.
The retired fixture paths were mapped only after checking all eight original
receptor/box digests. The sorted task-ID map of per-task SHA-256 digests of
JSON `[effort, poses, artifacts]` matched across both arms:
`0394d085ff0ee540d77e182eb58f6a9a761e79977ef23e61120c070a0468255f`.
This covers 300,000 stored poses, not all nine modes or trajectories. These
are the same 100,000 tasks twice, not a fresh timing or quality measurement.

`scale_effort.decompose_effort` (15 proposals, four initialization attempts
maximum, 128 evaluations per solve) reconciled 204,467,451,175 evaluations.
Of 102,400,000 requested chains, 1,156,404 never initialized, accounting for
17,346,060 unattempted proposals. The 99,643,063 failed local solves split
into 37,539,278 initialization and 62,103,785 proposal failures. Manifests
classify all 1,557,793,751 remaining solves as truncated, not converged.
Do not equate task completion with convergence or full proposal execution.

| Active torsions | Tasks | Missing chains (%) | Missing per task, p95 of 1,024 |
| --- | ---: | ---: | ---: |
| 0–7 | 73,614 | 1.1313 | 22 |
| ≥8 | 26,386 | 1.1238 | 22 |

The similar rates here do not explain the separate flexible-ligand
redocking deficit. Receptors were assigned by index, not matched per
ligand. No crystal-pose recovery was evaluated on this workload.

## Verification depth at fixed workspace reuse (2026-12-31)

`speed-width2`, clean `83914918`, bundled `d0a2dd3a…`, RTX PRO 6000
Blackwell Max-Q, 580.196.07. For the four-receptor packed DB throughput
trial keep `--reuse-workspaces --resident-streams 32 --max-inflight 32
--verify-overlap-receptors 4 --device-budget-mib 8192` and compare only
`--verify-overlap 16` (A) vs `--verify-overlap 8` (B). The latter allows
more concurrent searches, **not** fewer input checks. Peak pending chunks
(median) rose from 16 to 24. This is a throughput candidate, not a new CLI
default or a kernel speedup. First launcher failed before docking: it passed
the manifest rather than its directory to `--ligand-library`.

Ordered Vina OPT00 Warp4, seed 42, 1,024 × 15, local cap 128, nine modes
requested / three stored. Separate 32-task warm processes, 64-task pilot,
then 20 screen processes on the same 1,000 tasks, `ABBABAABABBABAABABBA`.
Measured screen wall through DB publication excludes later verification.
Per-task effort, stored poses and artifact signatures matched on replay;
input prefixes and receptor assignments checked against the original roster.
All 20 timed runs: 3,000 stored poses, 2,044,349,731 evaluations, 1,012,358
completed chains, 15,185,370 proposals, 998,750 failed local solves. No OOM
recovery. Matched shortfalls, not full-chain success or all-nine parity.

| Median | A | B | Paired median change |
|---|---:|---:|---:|
| Tasks/s | 41.64 | 45.79 | +10.08% |
| Amortized ms/task, not latency | 24.02 | 21.84 | −9.15% |
| Sampled process VRAM peak, MiB | 984 | 1,025 | +4.18% |
| Peak RSS, MiB | 208.88 | 222.17 | +6.34% |
| Snapshot wait, s | 15.11 | 12.91 | −15.51% |
| Candidate selection, s | 3.13 | 3.18 | +3.28% |

B faster in all ten pairs (+6.52 to +20.55%). Five-block bootstrap 95%
percentiles +9.35 to +10.47% (10,000 resamples, seed 20261226) describe
these repeats only. **Not stationary**: first six pairs 42.26 → 46.24/s,
seventh 36.31 → 43.77/s across the slowdown, last three 35.96 → 38.88/s.
All included. Shared device, 49,610 MiB already in use; lease-wide temperature
55–89°C. No attribution to thermal or host effects, no guarantee of sustained
40/s. No independent latency or accuracy measurement. Stages overlap.
`resident_no_pending` requires a full drain followed by new work. Six B
profiles lacked that event. Report its paired result as null with missing
counts, never as a zero or by excluding those runs.

### 10k direction check (2027-01-01 KST)

`width10-live1`, same clean `83914918` binary, GPU and controls. Single AB,
not a confidence interval: depth 16 → 8, **43.58 → 48.21 tasks/s** (+10.64%),
229.49 → 207.42 s wall (22.95 → 20.74 ms/task amortized). Peak pending 16 →
24, sampled process VRAM 998 → 1,208 MiB, RSS 243.66 → 258.88 MiB. Snapshot
wait 149.32 → 127.34 s; selection 32.29 → 32.56 s. Original inputs, journal,
drain, readback, clean build, zero OOM retries/splits and per-task signatures
rechecked including both separate 32-task warmups. Each measured arm had
10,000 distinct completed tasks, 30,000 stored poses, 20,447,882,825 evaluations,
10,124,891/10,240,000 completed chains, 151,873,365/153,600,000 proposals
and 9,961,689 failed local solves. Same shortfalls, not complete chain effort.
The first 1,000 tasks overlap the depth pilot. No 100k inference. A subsequent
8/4/2 depth sweep missed its start cutoff and did not launch.

On 2027-01-01 the separate `depth248-jan1` pilot ran on the same clean
`83914918` build. The 1k ABCCBA sequence gave 30.24, 32.81, 42.13,
45.84, 46.39 and 42.20 tasks/s at depths 8/4/2/2/4/8, respectively.
Peak pending was 24/28/30, not 32. All 18 DBs (32-task warmups, 64-task
ABC and 1k runs) replayed against source, independent reader and per-task
signatures. Each 1k run had 2,044,349,731 evaluations and 3,000 stored
poses. Two observations per depth and the large control drift cannot
establish an improvement; these are screening rates, not latencies.

`jan84-live1` subsequently isolated depth 8 → 4 with five crossover blocks
and ten adjacent pairs. Median 1k throughput 44.71 → 45.68 tasks/s
(22.37 → 21.89 ms/task equivalent); median paired +1.60%, descriptive
whole-block bootstrap 95% [+1.23%, +5.11%], 9/10 wins. Retained the
+19.62% outlier and −0.83% loss. Sampled process VRAM medians 982 →
1,023 MiB, RSS 219.24 → 224.31 MiB. Peak pending varied 23–24 vs 26–28.
All 44 DBs including pilot and warmups (20,832 rows) replayed against
source and matched the same stored outputs and actual evaluation counts.
No extrapolation to 100k or change to defaults.

The 10k direction check `jan84-10k1` **reversed** this gain: one AB pair
42.36 → 40.95 tasks/s (23.61 → 24.42 ms/task equivalent, −3.32%).
Four databases including warmups replayed against source (20,064 rows).
Both timed runs stored 30,000 poses and charged 20,447,882,825 evaluations.
Snapshot wait fell 85.36 → 36.84 s, but verification wait rose 6.68 →
41.39 s, candidate selection 33.87 → 39.25 s and journal intent sync
116.41 → 126.76 s. These overlapping stages cannot be added or used to
infer causality. Keep depth 8 as a performance control, not a new default.

For offline CUPTI diagnosis, use
`python3 benchmarks/empirical_scoring/mc_copy_intervals.py trace.tsv out.json --expected-chunks N --inventory shapes.json`.
Derive `N` and the JSON array of `[chains, torsions, include_current]`
triples from the workload and launch policy, not from the trace. Add
`--copies-per-chunk 3 4 5 7` for mixed best-only and full snapshots. Check
successful flush and no dropped records separately. Matching the multiset
of shapes cannot assign streams to tasks or detect every substitution.
Without the inventory, even a truncated snapshot can match another shape.

Replaying the [historical cupti3 trace](validation-waves.md) with the
256-task roster and three full snapshots per task matched 768 launches
and 5,376 DtoH copies (182,255,616 bytes). Summed from each kernel end
to the last copy end: 380.847 ms before the first copy (97.55%), 7.277 ms
in recorded copies and 2.270 ms between them. The intervals overlap across
streams; they do not measure wall time or identify the waiting resource.
This historical profile is not the four-receptor inflight experiment.

`trace40-live1` profiled the four-receptor cap-32/40 comparison (64 AB,
1k ABBA, unchanged experimental binary, full/full/best-only). All 4,128
records matched the reference; each 1k trace accounted for 3,000 launches.
At cap 32 the sum of kernel-end to first-copy gaps was 22.83 and 26.81 s;
at 40 it was 45.34 and 50.15 s. Recorded transfers summed to just 26.24–
27.25 **ms** per 1k run. `mc_timeline_by_context` measures the intersection
of each gap with the union of MC kernel intervals on the same device and
context, counting coincident kernels only once per gap. In these four
traces ≥99.998% of summed gaps coincided with another MC kernel interval.
The union covered 98.39–98.66% of the first-start to last-end span. This
is not occupancy, proof of blocking, or a whole-screen idle-time estimate.

`census-live1`, an isolated `ff2fd164` staged ordered OPT00 diagnostic,
matched the reference effort, stored poses and artifact signatures for 64
and 1,000 tasks (64 is a prefix). The 1k run charged 2,044,349,731 calls:
16,572,880 initial local evaluations and 2,027,776,851 line-search trials.
665,687,345 trials returned `Some` (32.83% of trials); 1,362,089,506
returned `None` (66.63% of all calls). This is a bounded evaluator outcome,
not an MC rejection rate or evidence that all failures were energy rejects.
First-iteration trials accounted for only 3.65% of all calls. These counters
require a matching diagnostic host and PTX with extended scratch storage;
never pair the instrumented kernel with a stock host. No timing inference.

`stop-live1` repeated the per-task census with a matched 32-word diagnostic
host/kernel. All counters, stored results and effort matched. Of 16,572,880
local solves on 1k tasks, 15,574,130 (93.97%) exhausted exactly 128 evaluations,
998,750 failed line search and none reached the iteration limit or converged.
All truncated gradient norms were finite and above 10× the configured `1e-4`
tolerance. Only 45 were at most 100× tolerance. Above 100,000× tolerance:
1,305,819/4,082,766 (31.98%) truncated solves for ≥8 active torsions versus
1,691,678/11,491,364 (14.72%) below eight. These are termination reasons,
not evidence of a gradient bug, independent quality results or justification
to change the tolerance or budget. The 64-task prefix is not an extra sample.

`finite-live1` separately counted the `total > upper` branch with both
values finite. All previous counters matched by task, as did stored output
and effort. In this 1k sample **all 1,362,089,506** trial `None` results
came from that branch (also all 87,350,896 on the 64-task prefix). They
accounted for 66.31% of all evaluations below eight active torsions and
67.51% at eight or more. The branch follows the complete pair loop. This
does not show that any of that work can be skipped safely, or that other
inputs cannot fail earlier or later in the evaluator.

`move32-live1` (host `20269804` plus the coordinate ownership patch,
stock PTX `d0a2dd3a…`) transfers each ordinary grid candidate's atom
buffer into its output record instead of cloning it. It still scores and
computes RMSD for every mode before storage filtering. Empirical, polish,
DOF output and direct refinement keep their prior ownership paths. A
unit test checks pointer and capacity retention as well as record and
error equivalence. On one RTX PRO 6000 Blackwell Max-Q, the 32-task
ordered control matched the stock `jg100` prefix by task ID, stored
artifact bytes, pose metadata and effort (96 stored modes, 65,522,739
evaluations, zero failed tasks). `move32-proof1` is a correctness check,
not a timing result or a comparison of all nine requested modes.
`moveperf-live1` then compared clean source builds `20269804` and
`34113a43` with the same stock PTX, 32-task AB warmup, 64-task ABBA
pilot and five 1k crossover blocks (10 paired comparisons). All 26 DBs
matched the sealed reference's stored modes and effort (20,320 task
rows). On the 1k arm, marginal median 44.48 → 43.14 tasks/s and median
paired −0.36% (descriptive block bootstrap 95% −2.69% to +1.33%, 4/10
wins). The pointer-transfer regression still proves copies were removed;
this does not establish an end-to-end gain or justify scaling to 100k.

`shortwait-live1` kept the same PTX and selection/effort checks but chose
an estimated shorter pending chunk when otherwise blocking, outside
queue drain; the first round includes its configured init cap. Ready
polling and existing dynamic-slot behavior were unchanged. Across 26 DBs,
20,320 stored-task signatures matched. The 1k median paired gain was
+7.83% (6/10 wins, descriptive block interval −0.08% to +16.82%); pairs
ranged −22.20% to +20.09%. Candidate SM clock was higher in 9/10 pairs,
with whole-device per-run median VRAM spanning 39,587–75,228 MiB. That
usage is not this process's allocation or proof of another kernel's
execution. The new selection marker fired in every B arm. Timing is
inconclusive under these conditions; retain FIFO as the default.

`lpt-live2` ran the same `34113a43` binary, PTX and task set in both
arms, changing only order inside each 32-task window. It preserved every
receptor position, the first use of each receptor, input and seed; B
orders eligible positions by torsion count and then atom count. The
first replay rejected B's intentional physical order change; the corrected
replay checks each arm's own manifest order and compares payload/effort by
ID. All 26 DBs matched (20,320 rows); per-task grid cache hit/miss status
was unchanged across the 20 measured 1k runs. Median 42.59 → 43.00/s;
paired +0.77% [−1.83%, +11.84%], 6/10 wins. The `resident_tail` stage
median fell 376 → 283 ms per 1k screen, but `resident_wait_snapshot`
was unchanged at about 14.30 s. These clocks overlap and GPU use was
shared. No demonstrated throughput gain or production reordering.

`refilljg-live1` isolated `--refill-before-observe` on the same
`34113a43` host executable with private `joint_guard` PTX and depth 8.
The 26 databases (20,320 task rows) matched stored outputs and effort.
The 1k marginal medians were 50.45 → 50.70 tasks/s; paired +0.54%
[−10.06%, +0.75%], 6/10 wins. The snapshot wait stage medians fell
10.62 → 9.41 s per 1k, but this is neither a disjoint wall-time saving
nor evidence that a particular refill fired. Peak pending medians stayed
24 and device use was shared. Keep refill opt-in; no scaling claim.

`invh2-live1` (host `883807d1`, RTX PRO 6000 Blackwell Max-Q) moved
only the gradient scale reciprocal into the OPT00 evaluator's atom-loop
preheader. All three coordinate divisions stayed rounded divisions. The
private PTX `b4ce69eb…` matched stock `d0a2dd3a…` outside that evaluator;
ptxas 13.2 reported no resource increases on sm_75/89/120. The earlier
shared-helper probe changed unrelated entry bodies and was not timed.
On four fixtures, single-stream staged ordered OPT00 (1024 × 15 × 128,
seed 40 warm, 42/44 timed), all 20 state/effort signatures matched.
Summed kernel medians 498.00 → 500.04 ms; paired cost **+0.475%**
(five-block bootstrap 95% [+0.325%, +0.555%]), slower in all ten pairs.
Init-through-finish cost +0.470%. Rejected; not a screen throughput test.
Evidence: `invh2-proof1`. No bundled PTX change.

`hshuffle1` and `hshuffle2` tested Hessian-update operand shuffles for
up to 32 dimensions against the isolated `joint_guard` PTX (73116441…).
CUDA 13.2 ptxas reported increased entry stack and spill stores/loads for
all three variants on sm_75, sm_89 and sm_120. On sm_120 the baseline
456/404/1088 bytes became 464/412/1104 (`hshuffle`), 464/412/1096
(`h32`) and 472/412/1096 (`hstep`), all at 128 registers. These are
compiler reports, not measured traffic. None passed the no-increase gate;
no device timing or product change. Evidence: `hshuffle-audit1` and
`hshuffle-audit2`.

The pair metadata probes cache two contact predicates and both atom-radius
bit patterns per pair and per chunk in the two unused `joint_guard`
staging planes, retaining the stock three-plane allocation. `pairmeta`
and `metafuse` increased spills on sm_75/89; `metadisc` interleaves the
metadata words and passed the static resource comparison on sm_75/89/120.
Host bit-packing and chain span checks passed. On Blackwell, the
`metadisc-live1` edge and fixture suites matched state and effort; the
summed single-stream kernel time for the four fixtures was
965.59 → 1013.13 ms, median paired **+6.03%** (3/10 faster; descriptive
block interval −19.78% to +7.55%). Whole-device median VRAM use was about
74,750 MiB during these runs; this is not a dedicated-device timing.
No throughput speedup shown against `joint_guard`. `metadisc-proof1`;
no bundled PTX change.

`warpgeo-live1` held the `joint_guard` PTX and the host executable fixed
and varied only the launch block size for the private ordered entry.
Independent edge checks (including partial blocks) and four-fixture
snapshot/effort signatures matched for 2/4/8 warps. Versus 4 warps,
2 warps took +5.04% median paired CUDA event time (3/10 wins), and
8 warps −3.69% (8/10 wins). Two large slowdowns in the 8-warp series
coincided with a change from about 78,490 MiB whole-device allocation to
under 1 GiB; both remain in the analysis (block interval −5.04% to
+87.38%). Whole-device allocation is not a per-process or utilization
measurement. `warpgeo-scale1` replayed 26 matching result databases at
stock work. At 1k, median 50.76 → 51.08 tasks/s, paired +0.64%, 8/10 wins
(descriptive block interval +0.02% to +7.21%). The explicit launch marker,
not the private binary's legacy `warp4` label, identifies the tested shape.
This does not qualify a default or license a compounded speedup claim.
`warpgeo-10k1` reversed the 1k direction: paired throughput changes
−4.01% and −0.21%, all 40,064 measured plus warm task rows matching. Both
late arms were far slower than the earlier pair. No 100k expansion.

`pair-enqueue-live1` compared two unchanged stock one-step launches with
separate synchronization against the same CUDA stream DAG with separate
pinned snapshots, one config upload and one terminal synchronization.
Both full snapshots and effort matched for four fixtures at 33 and 1,024
chains, including warmups. Median paired host elapsed changes at 1,024
chains were −0.05% to −0.49% across fixtures. This private driver probe
did not run intermediate archive selection or exercise an application-level
failure between chunks, and does not measure screen throughput. The first
reporter rejected its own mistyped ABBA roster; the corrected offline
replay (`pair-enqueue-proof1`) verified the frozen logs. No runtime change.

`directcmp-live1` and `occmp-live1` used a digest-matched `joint_guard`
control from host `34113a43`, with four fixtures and ten adjacent pairs per
candidate. Median paired kernel time fell by 1.53% for `full_exp`,
3.17% for `wide_base`, and 7.71% for `bounds3` (10/10 pairs each), with
exact probe state and evaluation counts. Sampled arm-median SM clock was
2,317 MHz in each comparison. For the dedicated OPT00 entry, `bounds3`
changes only PTX launch directives to `(128,3)` (actual block width stays
128); offline sm_120 register count rises from 128 to 168 and spill
load/store reports fall from 1,088/404 to 428/164 bytes. These are separate
private kernel comparisons, not screening throughput or additive gains.
The four fixtures and synthetic boundary cases do not establish numerical
or launch compatibility on untested devices.

In the subsequent `direct-scale1` depth-8 library test (1k, ten adjacent
pairs per candidate), both candidates matched all 20,320 result/effort
rows per comparison, including warmups. `bounds3` fell from pooled-median
42.26 to 39.91 tasks/s, paired −17.57% (3/10 faster); the average recorded
per-task kernel interval was also longer. `wide_base` went from 41.83 to
51.15 tasks/s, paired +22.11% (10/10 faster). A separate device log records
about 71–72 GiB whole-device use for both candidates and controls during
this shared-device run. Clock, other workload, and admission effects are
not isolated by this result. In the earlier single-stream comparisons,
`wide_base`'s control median was ~4% higher than the same binary in the
other arm blocks, so those blocks do not rank the candidate bodies.
Neither candidate is promoted; single-stream gains do not qualify launch
bounds for concurrent screening.

`occupancy-wave-live1` checked `bounds3` again without the screen scheduler:
fixed sets of 16 tasks at widths 1/2/4/8/16, ten crossovers, all chain states
and effort equal across widths and arms. Paired median host wave time changes
were −7.80/−7.95/−34.94/−22.70/−3.85%; individual width-16 pairs ranged
from −51.62% to +101.66%. Width is the number of independently enqueued
streams, not achieved occupancy. This probe excludes queueing, archive and
result publication, includes enqueue, transfers and decode, and ran on the
same shared device. It does not explain the screening regression or establish
an occupancy cliff. The companion synthetic matrix matched 3,200 rows across
five private builds at dimensions 63–256 and 0–1,025 pairs. The original
job's final ZIP command incorrectly treated one ZIP path as a member name;
separate CRC checks passed for both archives.

`writer-profile-live1` measured full-queue fallback on the unchanged
one-slot writer channel with the opt-in stage profiler. In one stock-kernel
1k run at depth 8, the owner spent 305.25 ms in successful full-queue send
fallbacks out of 306.40 ms submitting and 22.55 s through final publication
(1.35% of wall). All 1,000 results, 3,000 stored modes and 2,044,349,731
reported evaluations matched the reference. This is not an estimate of a
queue-widening speedup; the fallback can return immediately and the writer
runs concurrently. No queue size, acknowledgement or durability change.

`screen-mixed-live1` interleaved the same three private PTX bodies in 12
triples (each of the six permutations twice). All 36,000 task rows matched
stored outputs and effort. Median throughput was 50.75 (`joint_guard`),
51.95 (`wide_base`), and 51.55 (`full_exp`) tasks/s. Within triples, paired
median gains versus `joint_guard` were +2.47% and +1.55%, both higher in
12/12; `wide_base` versus `full_exp` was +0.79%, higher in 10/12. Sampled
arm-median SM clocks were 2,025/2,025/2,032 MHz; whole-device memory ranged
from ~39 to 73 GiB, with no tenant isolation. This is far smaller than the
prior +22.11% pilot and does not establish a gain at scale or a default.
`retier10-wide1` followed up with 10k ABBA/BAAB: 80,064 rows including
warmups matched exactly. Across four measured arms per image, summed wall
was 848.31 → 826.07 s for 40k tasks each (47.15 → 48.42 tasks/s,
21.21 → 20.65 ms/task, pooled +2.69%). Paired gains +11.14%, +2.52%,
−6.75%, +4.77%; median +3.65%. Both images ran below the prior 100k
`joint_guard` throughput here. The shared device used ~72–73 GiB and arm
median clocks varied by run. This is a small mostly positive comparison,
not a sustained ≥55/s, a replication interval, or a release gate pass.
All four B runs recorded some owner intervals ≥55/s, but only 15/156 live
intervals across that arm met the threshold; 21 were <40/s. These are
contiguous owner-clock intervals, not independent replicates or wall rates.

`nine-live2` separately checked the full stored top nine at 256 tasks
balanced across the four receptors (128 hard ligands with 9–16 active
rotors). Two runs each of `joint_guard`, `wide_base`, and `full_exp` agreed
in all 1,536 task occurrences, 13,824 stored poses, bitwise FP64 best
scores, and per-task effort (522,916,733 reported evaluations per run).
The top three struct records and byte prefixes also matched historical
stock on the selected IDs. The independent native reader matched the
legacy reader on 1k top-three rows, then rejected four malformed Parquet
payload/count controls. The mode count is an explicit helper opt-in; the
archival scale CLI still expects top three. This is not a comparison of
pre-clustering pools, independent docking accuracy, recovery under nine
stored modes, or large-scale all-nine timing. A subsequent
`nine-recovery-live1` does qualify a scoped process restart on private
`wide_base`: 768 tasks and 6,912 stored poses each in clean, SIGKILL/resume,
and RLIMIT_FSIZE/EFBIG/resume runs, 1,570,290,558 reported evaluations each
with identical logical output. SIGKILL preserved 220 committed rows and
retried 26 open intents; EFBIG preserved zero and retried 32. Changing the
storage cap to three rejected without changing the interrupted journal.
The journal chain, prefix, final artifacts, and drain were checked.
This is not a power-loss, physical ENOSPC or device OOM test.

An output-only `summary_stash` probe kept 128 registers and reduced entry
spill-store/load bytes on sm_120 (388/1,004 → 340/996 from `wide_base`)
but increased evaluator stores (4 → 20 bytes) and sm_75 entry spill-loads
(756 → 760 bytes). It failed the all-architecture resource gate; no GPU run.
The isolated `curv_gate` changes when two side-effect-free norms run, only
skipping them when curvature is already invalid. Static resources were
unchanged from `joint_guard` on sm_75/89/120. Host predicate tests compared
32,856 cases and rejected two intentional errors. `curv-gate-live1` then
matched edge and timed chain/pose states and effort on the device. Paired
single-stream kernel time fell by 0.41% (9/10 pairs), below the pilot
expansion threshold. No screen run or runtime change.
`pairlook` (scalar next-tile pair-index load) and `pair64` (alignment-checked
wide same-pair load) kept Blackwell resources flat but increased spill
cost on sm_75 and sm_89, so neither ran on the GPU. The first `pair64` form
also hit a cuda-oxide MIR field-address lowering error; its revised form
compiled. Static comparison, not measured speed.

`carveout-live1` used the same private host executable and `wide_base` PTX,
changing only the dedicated OPT00 driver's preferred shared-memory hint in
fresh processes. Invalid input was rejected; valid arms matched all 16,128
stored task signatures and effort (32-task pilots plus 16 × 1k). The median
unset result was 50.56 tasks/s. Paired changes were **−55.85%** for 0%
(22.67/s, 0/4 faster), **+0.12%** for 50% (51.41/s, 2/4), and **−5.36%**
for 100% (48.36/s, 0/4). The same GPU accepted the hints. This does not
measure its actual cache partition or residency, and shared-device load
was not isolated. A separate no-launch driver occupancy query reported
1 versus 4 possible blocks/SM at 49 and 64 atoms for the 0% versus unset
hint; 25% offered 3 and 2 respectively, while 50/75/100% offered 4.
These are capacity estimates, not achieved occupancy. No production
override or default change.
Separating the OPT00 BFGS body into an out-of-line function also failed the
combined resource gate: on sm_120 the entry report went from 448 to 520 B
of stack; the entry's smaller spill figures omit the newly outlined body
and the increased evaluator spills. No GPU run.

`candidate-phase-live1` (private profiling only, stock PTX) matched all
1k stored rows and reported work. Owner-side candidate timing was 4.154 s
within 20.70 s wall: 3.208 s chunk ingress, including geometry and feasibility,
0.891 s archive pruning, and 0.055 s terminal selection. The stage sums agree,
but these CPU intervals overlap device execution and are not an estimate of
recoverable wall time. Prioritize ingress before tuning final selection.

`batch-d2h-live1`: same private `wide_base` binary and PTX, usual pinned
copies versus one `cuMemcpyBatchAsync_v2` submission per eligible snapshot.
The CUDA 13.2 header ABI and mocked lease/error tests passed, and the
runtime logged an actual batch submission. Invalid opt-in was rejected.
Twenty 1k runs plus two 32-task warmups matched stored output and effort.
Median throughput went 51.15 → 51.48 tasks/s, paired +0.52% (7/10 faster);
the recorded snapshot event interval did not decrease (+0.60% paired median).
This interval includes scheduling, not just copy service. The first offline
reporter used a stale four-arm roster; a corrected replay verified the frozen
runs. No 10k expansion, product dependency on CUDA 13, or default change.

The private GNU/Linux x86_64 `quat-valid-live1` probe fast-accepted only a
strict squared-norm interior, retaining the existing `hypot` chain on all
other inputs and leaving the unit-norm tolerance unchanged. The standalone
validation test was 35.17 → 1.41 ns on normalized inputs; 20,064 live task
rows matched. Chunk ingress time fell −8.11% paired, but throughput was
50.95 → 51.15 tasks/s, paired +0.63% [0.18, 1.57] (9/10 faster), with
owner snapshot wait +3.53%. The scalar timing is not coordinate or docking
speed; the CPU interval overlaps execution. No default change.

Two same-binary `wide_base` scheduling pilots did not improve throughput.
`locality-live1` grouped receptors inside each fixed 32-job input segment,
preserving all task identities, receptor assignments, seeds and per-ID
outputs/work (20,064 rows). Input grid-key switches fell 999 → 127 at 1k;
owner wait fell −10.25%, but wall throughput went 50.45 → 50.02 tasks/s
(paired −0.97%; 2/10 faster). This changes external manifest order, not the
product scheduler. `affinity-live1` interleaved the full allowed CPU mask,
four distinct P cores and four distinct E cores at the same explicit four
CPU threads, matching 36,000 rows. Throughput medians were 50.44/50.29/49.68
and paired changes versus the full mask were −0.36%/−2.22%. Neither
justifies changing order or affinity defaults.

`wide-grid-live1` compared deferred grid gradients against `wide_base`
directly. It kept 128 registers without increasing spills on sm_75/89/120,
matched 1,280 synthetic boundary rows plus the four-fixture chain/effort
checks, but increased paired single-stream kernel time by 2.27% (0/10
faster). The interior-box shortcut and pair nonzero-predicate simplification
both increased spills on the static gate and did not run. Source-extracted
host oracles checked 210,912 non-cubic, multi-channel grid cases and
203,375 pair cases, with intentional offset, face, nonfinite-energy and
subnormal-predicate errors rejected. They do not establish GPU/JIT arithmetic.

On prepared PB2 inputs outside the four-receptor speed roster, the three
private kernels matched all 2,934 task occurrences and 26,406 published
modes (163 audited strict/full identity-resolved targets × three seeds ×
two repeats × three images). Per run, 489/489 completed with nine modes
and 993,900,611 reported evaluations, including 252 cases with active
rotors ≥8 and nine with more than 64 atoms. A separate `pb2-stock-bridge1`
ordered run using the bundled PTX and the same Rust host revision matched
this result signature for all 489 IDs. These are byte/record/effort checks
on an exposed panel, not crystal scoring, a blind accuracy claim, or
bitwise parity with the default atomic mapping. On `f97cb126`, the separate
product single-device CUDA lane counted 299 tests passed with no failures;
two-device checks were excluded and prior atomic nondeterminism remains open.

`typed-pair-live1` lowered only the dedicated OPT00 forward pair coordinate
loads to shared vector loads when ≤64 atoms; larger inputs retained generic
loads. All other PTX functions were unchanged. Registers, stack and both
spill metrics were unchanged on sm_75/89/120; sm_120 disassembly contained
two `LDS.128`. The four-fixture chain/effort
checks and 1,280 boundary rows matched. Paired kernel time was −1.46%
[−3.55%, +7.72%], 6/10 faster, with marginal medians of 736.49/766.56 ms
and 82,153–82,730 MiB of whole-device usage on a shared GPU. This is
inconclusive and not a throughput improvement; no bundle change. Hoisting
shared-address conversion outside the pair loop increased sm_120 entry
stack/spill stores/spill loads by 8/8/32 B versus `wide_base`; it was not run.

`dyn256` kept `wide_base`'s original global buffers and scalar pitch but
appended `16 * num_pairs` dynamic shared bytes only at Warp4, 1–64 atoms
and 1–256 pairs. The private PTX checks the actual shared-byte count and
falls back when missing; no change to the bundled image or CLI. Register,
stack and spill metrics matched on sm_75/89/120. Across 1,536 synthetic
case occurrences, CUPTI verified dispatch bytes, and the separate sentinel
run observed zero global-stage writes in all 192 eligible B cases. Control
and above-limit cases changed their expected scalar spans; all case
signatures and effort matched. The first sentinel probe was rejected as
not idle; the harness waited for the existing synchronous initialization
before its retry. An invalid host opt-in failed and the 32-task A/B output
matched. All screen directories were fresh; never resume across these
private A/B settings with a shared binary identity.

`dyn256-scale1` matched stored modes, output bytes and effort across 20,064
rows (two short warm-ups and ten 1k pairs); every measured 1k run retained
2,044,349,731 reported evaluations and 3,000 saved modes. 603/1,000 shapes
were eligible. Marginal medians were 31.65/31.54 tasks/s; pooled rates
32.71/30.80 tasks/s (30.57/32.46 amortized ms/task). Paired wall-throughput
change was −3.57% [−10.85%, +1.07%], 4/10 faster. Eligible and fallback
concurrent kernel intervals changed +2.02% and +5.24% respectively (not
isolated event cost). The GPU was shared at ~82.5–84.1k MiB whole-device
use and a separate CPU reference job ran throughout. This is not an
isolated regression magnitude, but gives no reason to expand or adopt it.

`nosync-exact1` removed only two warp fences in a private `wide_base`
opt-in experiment: after the rigid transform (same-lane next consumer,
retaining the cross-lane post-grid publication fence), and after the Hessian
update (same-lane conditional reset; final copy fence retained). Only the
dedicated entry and its evaluator changed. No architecture's register or
spill counts increased; sm_120 disassembly had two fewer `WARPSYNC` sites.
1,280 long-dimension boundary rows and separate edge checks matched. This
is not a race-freedom proof. The follow-up four-fixture `nosync-cost-live1`
paired kernel result was −0.015% [−0.087%, +0.067%], not a usable gain.
Retain both fences in the product. Two fixed-count ordered folds with a
portable max shuffle increased stack/spill metrics and did not run.

`native-fold-live1` tried the same ordered per-peer additions with a
native integer reduction (`redux.sync.max.u32`, sm_80 minimum), at the
first endpoint or both endpoints. Compare to `wide_base` rebuilt for
sm_80; its PTX differed from the sm_75 control only in the target line.
The variants changed only the dedicated evaluator, retained resource
limits on sm_89/120 and matched checked edge/full-chain/effort signatures.
In twelve balanced three-way blocks on Blackwell, paired single-stream
kernel time increased **3.36%** [3.14%, 3.58%] and **1.72%** [1.57%, 1.94%],
respectively: no faster pair, even with equal 2,317 MHz arm-median SM
clocks. No sm_89 live coverage, throughput improvement or bundle change.

`grid-cache-live2` kept the same explicit global pointer conversion and
inline-assembly memory clobber across three corner-load policies (CA / NC /
CG). No cache reservation or context policy change. Uploaded analytic
and device-built grids alternated A/B with fresh and rebound workspaces;
32 states per image, coordinates/gradient norm/effort equal. The first
analytic test used the unscaled mathematical norm rather than OPT00's
ordered scaled FP32 norm (one ULP on key B); the exact oracle was fixed,
not relaxed. No allocator-address reuse was proven. Twelve matched Blackwell
trios showed −0.69% [−0.83%, −0.53%] NC and −4.23% [−4.31%, −4.07%] CG
single-stream kernel time versus CA, each faster 12/12. That isolates the
load policy with the matched wrapper, not the effect of replacing the
original Rust raw load in an end-to-end screen. `cg-screen-live1`
then compared `wide_base` raw loads directly to CG, same host build/exact
configuration. 20,320 rows (32-task warm pair, 64-task ABBA and 20×1k)
matched stored output and effort. At 1k, medians fell 50.93 → 49.34 tasks/s
(19.64 → 20.27 amortized ms/task); paired −3.38% [−3.93%, −2.34%],
1/10 faster. Snapshot wait was +5.12%. SM clock medians were 2,055 and
1,991 MHz on a shared GPU, unlike the isolated-kernel comparison. This is
not clock-controlled attribution, but shows no end-to-end improvement in
this workload, so do not expand or adopt it. No bundle change.

`stage-slim-live1` tested a different cache site: the aligned global
scalar pair-derivative scratch, comparing the private `wide_base` raw
path with explicit WB-store/CA-load and CG-store/CG-load wrappers. The
matched wrappers preserve coherent reads and writes, stage pitch and
allocation, warp fences and arithmetic. Static sm_75/89/120 build gates
passed; checked edge cases and the full-chain snapshot/effort signature
matched across the 432 fixture/seed rows. In twelve balanced Blackwell
trios, median paired single-stream kernel time was **+0.42%**
[+0.21%, +0.62%] and **+0.68%** [+0.62%, +0.76%], respectively, neither
faster in any trio. This does not measure screen wall or justify larger
runs. The earlier branch-guarded form failed the portable static gate
and was not run. No bundle change.

`pair-cutoff-live2` isolates deferring radius/flag loads until the existing
cutoff test and then additionally skipping square root for finite squared
radius ≥64 at exactly the default 8 Å cutoff. A CPU oracle checked
2,082,030 branch classifications and caught a one-ULP threshold mutant.
Both variants passed the sm_75/89/120 static resource and Blackwell
snapshot/effort checks. Against private `wide_base`, their paired kernel
times were −0.35% [−0.55%, −0.11%] (10/12) and +0.06%
[−0.07%, +0.35%] (5/12); neither host timing interval excluded zero.
These are single-stream probes, not end-to-end improvements. Do not
expand or change the bundle. The first live invocation was refused by
the reservation tool before CUDA because its visibility mask was empty.

`rigid-projection-live1` kept the FP32 reduction order and compared omission
of six lane-zero rebroadcasts against a dual-half-warp translation/torque
projection. A 200,000-pair CPU model matched, including signed zeros; swapped
lane inputs and reversed reduction order were detected, and NaNs were
compared by class. Evaluator PTX shuffles fell from 73 to 67 and 52,
respectively, without increasing the measured sm_75/89/120 static resource
counters. Blackwell snapshot and effort checks matched. In 12 balanced
trios, single-stream kernel deltas versus private `wide_base` were −0.63%
[−0.76%, −0.52%] and −0.26% [−0.48%, −0.12%], each faster 12/12, but below
the 1.5% follow-up threshold. No end-to-end gain or PTX promotion claimed.

The 1k `trace40-envelope1` offline replay counts 3,000 ordered MC launch
intervals in each of four archived runs. Given the prior same-device
static ceiling of 752 simultaneous CTAs, the time-weighted *upper bound*
inside the observed MC span is 97.01–97.92% of that ceiling, and the launch
envelopes cannot cover it for 2.75–4.54% of the span. A live kernel interval
can include pending or already-finished CTAs. These figures neither measure
achieved occupancy nor bound the speedup from changing host refill. The
`activity_report.py --mc-cta-capacity` option exposes this separately from
the existing disjoint kernel/copy unions; they are not additive.

`trace-anchor-depth8-live1` measured the same private `joint_guard`
binary with and without an anchored CUPTI collector (1k ABBA, overlap 8,
32 credits and reuse). All four verified 3,000 poses and 2,044,349,731
search evaluations; each traced arm had 3,000 MC launches and clock
anchor offset drift under 0.11 ms. The two traced MC spans had CTA
upper bounds of 66.61% and 76.38% of static capacity. These include
approximately 6.52 s and 3.63 s with no MC kernel, respectively, and do
not explain why the gaps occurred. The traced arm median wall was 4.84%
higher with two other compute contexts present before and after; this
fails the 2% perturbation target, not a causal collector-cost estimate.
Do not turn these shared-device traces into a host-vs-kernel tuning verdict.
The first offline report passed a string to a path-only hash helper; the
corrected report used the original device captures.

The fixed 100k topology census, `torsion-bin-census2`, found that a private
ready-joint packer could shorten forward torsion rounds on 6,856 ligands
without worsening the count on this roster. Evaluation-weighted structural
round counts fell 2.35% overall and 4.62% on the 26,386 ligands with at least
eight active torsions. Backward projection and ragged MC are not accelerated
by this schedule. `torsion-mask-live3` used the same private host binary and
stock PTX; 32 Top-3 and 256 Top-9 cases matched stored artifacts and work.
The 256 roster deliberately enriched cases with fewer rounds (192/256)
and both B runs applied exactly 192 substitutions. Pooled rates were
18.11 → 18.69 tasks/s in two pairs; not a representative throughput result.
The earlier Top-9 control completed, but the original Top-3-only reader
rejected it; the rerun used the checked nine-mode reader.
`torsion-snapshot-live1` then compared 1,920 chain records across four fresh
processes with eight synthetic shapes, 1/9 chains and init/1/3-proposal
checkpoints. Current/best pose and chain-state digests and work matched,
including packed and serial fallback shapes. This is not a full numerical
trajectory or performance qualification. No production schedule change.

The `ordered_pull_model` checks the `(tile, A then B, lane)` FP32 fold
order, signed zeros, masked tails and the >1,024-pair fallback. A CPU
census used the exact checked fixture pair tables. Pull steps fell well
below estimated stock peer rounds on 10GS and 1HSG but with about
4.6–5.3× the modeled 128-byte address-line touches with all pairs active;
the smallest fixture also regressed. Half-active masks were synthetic.
These are address estimates, not traffic or kernel times. Do not implement
a GPU path based on this layout. Evidence: `pull-fixture-census1`.

`pre1-live1` tested a standalone early pair rejection probe on four fixtures.
Kernel median 497.14 → 476.11 ms, paired −4.20% [−4.33, −4.17], 10/10
faster. Snapshots, effort and edge checks passed, but the offline resource
gate failed (including increased sm_120 evaluator spill loads). Not a screen
speedup or approved PTX.

`shadow-live1` computed a static pair-energy lower bound in a diagnostic
build and checked it **after** evaluating every pair. For finite trial
bounds other than `f32::MAX`, the prediction was `(inter + lower) + box >
upper`, using the same lane accumulation and warp reduction order. No
stamp failures from a violated lower bound or false reject at this check.
All 1k counters from the first census and stored signatures matched. It
predicted 479,148,364 rejections (23.44% of evaluations; 22.18% below
eight torsions, 26.98% at eight or more). Weighting calls by each task's
pair count gives 25.48% of nominal pair visits, not elapsed time. Nothing
was skipped. This observation does not prove safety outside the sample.

`late1-live1` delayed only the maximum box violation reduction until after
this branch. Four-fixture isolated state and effort checks passed. Across
ten pairs, summed kernel time was 1,059.76 → 1,076.23 ms (+1.38% paired
[−0.49%, +1.63%], only 2/10 faster), wall +1.35%. Reject the change.

`rsc16-live1` tested the radial1_both staged kernel against the clean
`ff2fd164` staged control with reuse off, depth 16. The 64 ABBA pilot
was −13.92%; 1k (ten pairs) 32.35 → 32.53/s (30.93 → 30.75 ms/task),
paired +6.37% [−5.61%, +14.19%], 7/10 wins, range −29.50% to +14.99%.
All 20,256 stored task signatures matched. There was no dedicated warmup.
The isolated four-fixture kernel win did not establish a screening gain.

`rsc8-live1` repeated that isolated staged comparison at depth 8 (reuse
still off). The 64 ABBA pilot was +2.23%. At 1k, 41.26 → 43.50/s
(24.24 → 22.99 ms/task), paired +5.32% [+4.07%, +5.93%], 10/10 wins,
range +0.47% to +9.15%. Snapshot wait fell 14.61% paired. All 20,256
records matched on actual effort, stored poses and artifact hashes. No
dedicated warmup. This clears the 1k comparison for a larger experiment,
not for promotion. Neither staged comparison is against the reuse-on
100k control; do not add these gains or extrapolate its throughput.

A different control, `reuse-rsc1`, used workspace reuse **on**, staged flag
**off**, depth 8, ordered Warp4, 32 streams and 32 inflight. Stock versus
isolated `radial1_both` with 32-task AB warmup and 64-task ABBA check:
1k medians 45.45 → 47.84 tasks/s (22.00 → 20.90 ms/task equivalent),
paired +6.22% [4.90, 7.22] across five crossover blocks, 10/10 positive.
All 20,320 measured, check and warmup rows matched the corresponding
reference signatures; 2,044,349,731 evaluations and 3,000 stored poses per
1k run. No default change.

`re10-radial1` retained this reuse-on configuration for separate 32-task
AB warmup and 10k ABBA (47.68, 49.17, 50.45, 47.53 tasks/s). Median rates
47.61 → 49.81/s, equivalent task costs 21.01 → 20.08 ms. Paired +4.64%
(+3.12%, +6.15%); only two pairs, no interval. Snapshot wait fell 16.25%
paired, while selection rose 5.37%. All 40,064 records matched reference
signatures; each measured run had zero failed tasks, 20,447,882,825
evaluations and 30,000 stored poses. The one run above 50/s is not a
sustained result. Keep the separate staged-only reversal below visible.

`rad100-live2` (2027-01-01) extended **reuse on**, depth 8, to one
100k A/B pair on the RTX PRO 6000 Blackwell Max-Q. Same `ff2fd164` host,
stock embedded PTX then private `radial1_both`, separate 32-task pilots.
The candidate combines radial replay and changed pair scratch indexing
with BFGS layout, scratch reuse, norm and dot changes. This comparison
does not isolate the effect of radial staging.
Screen wall including DB publication: 2,116.812 → 1,973.621 s, **47.24 →
50.67 tasks/s** (+7.26%, saving 143.19 s), 21.17 → 19.74 ms/task
amortized. Excludes input preparation and independent replay. Both arms
completed 100,000 tasks once, 300,000 stored poses, 204,467,451,175
evaluations each. `rad100-proof1` independently reread both databases
(344 row groups each), checked stored payload hashes, scores, preparation,
build, execution policy, journal and drain; per-task effort, stored poses
and artifact metadata matched the prior depth-8 reference. Nine modes
requested; only three stored. Peak pending 24, open intents 32, process
RSS 627 → 613 MiB. Whole-device memory is not process VRAM.

Mean concurrent kernel event intervals fell 149.85 → 140.06 ms and were
lower in each corresponding 10k manifest slice. These are overlapping
intervals, not isolated kernel costs or independent repetitions. Median
sampled SM clocks were 1,987 → 2,017 MHz, temperature 87 °C both. This
single fixed-order comparison crosses 50/s but cannot separate order and
clock effects, qualify sustained speed, or justify a default change.

`rad100ba-live1` reversed the order on a separate lease. B then A took
2,026.367 and 2,166.625 s; in control → candidate order **46.15 → 49.35 tasks/s**
(+6.92%, saving 140.26 s), 21.67 → 20.26 ms/task amortized.
Both runners reported 344 DB groups, 300,000 poses, 204,467,451,175
evaluations, zero failures and the same task signature as the first pair.
`radial-lease2` matched both binary hashes, roster, flags and logs across
orders. For the repeated roster, summed walls A 4,283.437 s vs B 3,999.989 s
correspond to 46.69 vs 50.00 tasks/s. The candidate cleared the combined
4,000 s threshold by only **11 ms**, and one of two runs missed 50/s.
This is neither a sustained pass nor 200,000 unique inputs per arm.

The reverse candidate includes 153 seconds (06:14:33–06:17:06 KST) when
a worker may have used the GPU: two ignored live tests failed; actual
concurrent use is unknown. No exclusion or correction. Median whole-device
SM clocks were 2,032 / 2,025 / 2,017 MHz in equal preceding, flagged and
following windows. Full-run medians were 2,032 MHz B vs 2,025 MHz A. The
telemetry cannot establish isolation or attribute the change to that worker.

`rsc10-live1`: **direction reversed** at 10k, still depth 8 staged,
reuse off. Separate 32-task AB warmup, then ABBA (40.11, 35.50, 30.73,
38.20 tasks/s). Median of rates 39.15 → 33.12/s, median of task costs
25.56 → 30.35 ms; paired −15.52% (−11.50%, −19.54%). All four runs
matched 20,447,882,825 evaluations and 30,000 stored poses each, with
matching per-task signatures. Snapshot wait rose 66.01% paired. Mean
kernel intervals across consecutive 1k manifest slices ranged from 122
to 271 ms in the first B run; the last A also started with slow slices.
Device-wide median SM clocks in run order: 2,160/2,130/2,062/2,085 MHz.
These event intervals include contention; cause unresolved. No exclusions,
no promotion and no inference of sustained improvement from the 1k result.

`torsion-jan-audit1`: compile-only staged probes failed the cross-target
resource gate. Outlining the serial fallback reduced evaluator spill loads
56 → 52 B on sm_120 but increased entry spill loads/stores on sm_75/89.
Delaying `1 − cos` raised evaluator spill loads to 60 B on sm_120; the
combination raised entry stack 624 → 632 B. These are ptxas reports, not
measured traffic. No live timing, adoption or bundled PTX change.

`alloc-live1` replayed fresh and preallocated candidate construction on
identical GPU snapshots (64 tasks twice, 3 chunks, opposite order on the
second pass). All 543,804 replayed outputs matched, including repeats.
Construction totals 410.00 → 341.29 ms (−16.76%, −16.69% fresh first and
−16.83% reuse first). The separate 37.96 ms to drop fresh inner vectors
is excluded. Scratch creation, pre-touch and disposal are outside the reuse
timer. Both replays precede actual extraction. This measures neither a
bounded production pool nor a wall-time speedup.

`elide-live1` compared `ff2fd164` with an isolated candidate that skipped
cloning a feasible Current identical to its just-inserted Best (same step,
pose and energy bits) only after exceeding archive capacity, with positive
direct RMSD cutoff and auditing off. Candidate IDs still advanced. Ordered
depth 8, reuse on, 64 ABBA then 1k × ten pairs: all 20,256 task records
matched on effort, three stored poses and artifacts. Candidate selection
fell 4.600 → 4.076 ms/task (paired −13.29% [−15.84%, −11.10%], 10/10).
Screening throughput was 38.63 → 38.78/s (25.89 → 25.82 ms/task), paired
+1.07% [−0.11%, +7.65%], 6/10. The stage saving did not establish an
end-to-end improvement; no production change or full archive parity claim.

`phase-live1` compared clean `ff2fd164` with an isolated two-phase FIFO
relaunch before CPU candidate extraction (32 streams and inflight, depth
8, reuse on). The 64 ABBA pilot and 1k ten-pair run matched all 20,256
stored task signatures and passed journal and native readback. Marginal
medians were 31.82 vs 31.93/s (31.51 vs 31.31 ms/task), but the median
within-pair change was −1.91% [−3.99%, +1.05%], only 4/10 wins. The
number of simultaneously ready slots was not measured. No promotion.

`inflight40-live1`, isolated `ff2fd164` with only the admission ceiling
raised, used the same experimental executable for both arms. Hold streams
at 32 and depth at 8; compare 32 vs 40 inflight. The pilot (64 ABBA) and
1k runs (ten pairs, no separate warmup) matched all 20,256 stored task
signatures against the reference and passed journal and native readback.
The experimental verifier allowed 40 open intents only in B; the product
limit remains 32. Pending work peaked at 24 vs 32, but throughput was
25.12 vs 24.62/s (39.81 vs 40.70 ms/task), paired −1.17% [−8.74%, +2.53%],
5/10 wins. Median per-run mean search time rose from 731 to 1,047 ms.
The median per-run mean DtoH event interval increased from 55.7 to
93.5 ms. This measures device time from the kernel end event to snapshot
ready, including scheduling waits and gaps, not just copy service. The
shared device showed about 76,000 MiB in use versus 1,046/1,154 MiB
sampled process peaks (medians). Control throughput ranged 20.63–39.57/s;
these rates are not comparable to the separate 100k run. No promotion.

`jan86-live1`, depth 8 → 6, had lower absolute rates than the other
sessions: 29.42 → 28.46/s (34.00 → 35.17 ms/task). Median paired change
−0.47%, whole-block bootstrap 95% [−16.62%, +10.51%] across ten 1k pairs.
Median verification wait rose from 87 to 337 ms per 1k. All 44 databases
(20,832 rows) replayed with matching effort and stored output. No evidence
for switching to depth 6; do not pool the absolute rates across sessions.

`jan82-live1`, depth 8 → 2, independently replayed 44 databases (20,832
rows). Median 1k throughput 44.67 → 45.09/s (22.40 → 22.19 ms/task),
paired +0.92%, five-block descriptive 95% [−5.04%, +7.13%]. Both arms
matched the same per-task effort and stored pose/artifact signatures.
The depth-2 setting did not establish a gain. Shared hardware; no isolated
GPU or identical all-nine-mode claim for either experiment.

### Earlier refill while awaiting durable observe (experimental)

`refill-live2`, `ea84dd7d` vs a dirty scheduler overlay, same ordered DB
workload and workspace reuse. A completed search can still hold a pipeline
slot, grid and host credit while waiting for a grouped observe. B admits
replacement work into unused staging slots in that interval; no early credit
release. Peak pending chunks stayed 16 at depth 16 and 24 at depth 8.
All 24 DBs matched reference per-task effort, stored poses and artifacts.
Separate cohorts, no dedicated warmup, ABBA pilot then ABBABAAB at 1k:

| Tasks | Depth | A → B tasks/s | Paired change | Wins |
|---:|---:|---:|---:|---:|
| 64 | 16 | 25.68 → 27.03 | +5.28% | 2/2 |
| 64 | 8 | 27.92 → 27.63 | −1.07% | 0/2 |
| 1,000 | 16 | 40.06 → 45.76 | +13.38% | 4/4 |
| 1,000 | 8 | 45.82 → 46.16 | +0.78% | 4/4 |

Do **not** add the depth and refill gains. The measured overlay did not
reserve a verification credit against writer backlog. A separate cap for
extra admissions accounting for queued writes passed 17,522,688 host
arithmetic cases, not live qualification. No runtime promotion.

The hidden `--refill-before-observe` experiment implements the writer-aware
cap, not the overlay above. It requires ordered non-staged OPT00 Vina
resident MC, workspace reuse, fixed slots, resume DB and packed overlap.
For wave width `W = max_inflight - verify_overlap`, require depth ≥2 and
`2 ≤ W < resident_streams`. At both admission and wait decisions, permit
at most `min(settled, slots - W, depth - 1 - queued_writes)` extra live
items (saturate at zero). The original permit/credit check remains in force;
a settled ticket retains its leases until observe and its output credit
through commit. The active GPU limit is unchanged. The opt-in has its own
journal identity; do not use existing single-switch scale receipts to
qualify it.

`janrefill-live1` (2027-01-01): same clean `ff2fd164` binary, depth 16,
32 streams/inflight, reuse, flag off → on. The 64-task ABBA pilot and
five 1k crossover blocks each warmed up on 32 tasks before each launch.
All 48 databases (21,024 rows) replayed against source. Each timed 1k run
stored 3,000 poses and charged 2,044,349,731 evaluations; matching per-task
signatures, no failed tasks, peak pending 16 in both arms. Median 39.31 →
42.21 tasks/s (25.44 → 23.80 ms/task equivalent), paired +9.63%, 7/10 wins,
descriptive whole-block 95% [−0.013%, +19.64%]. Median process VRAM 990 →
1,051 MiB, RSS 207.38 → 216.30 MiB. Sampled SM clocks differed (2,159.5 →
2,013.5 MHz). The interval includes zero. Not evidence of a gain over the
depth-8 control; no change to defaults.

In the `charge-gpu1` isolated recovery test, three GPU replays each passed
baseline/refill science and DB equality, no-work completed replay and
interruption after commit followed by resume. The seven-task fixture had
4 baseline observe groups and 4, 4, 5 refill groups. Group sizes and peak
bytes depend on scheduling. Check the admission limit, durable journal
prefix, open intents and per-attempt observe/commit identities, not a fixed
number of reused tasks or an assumed improvement in group size.

## Archive ordering only: synthetic CPU experiment (2027-01-01)

`cargo run --release --locked --offline -p fd-optim --example archive_compaction -- --order`
compares full stable sorting, doubling sorted prefixes and heap extraction.
The prefix is rows consumed, **not** the number of representatives. Validate
full order against zero-cutoff clustering and every timed prefix by input
identity, including ties and signed zeros. CPU 6, two runs, three warmups
then 21 balanced rounds of 20 iterations per arm. At 1,024 and 2,048 rows
with scrambled distinct, eight-level or signed-zero energies, median paired
prefix-selection/full-sort time ratios ranged 0.21–0.27 at 64 rows read,
0.61–0.82 at 256, 0.85–1.30 at 512 and 1.15–1.84 at 1,024. Consuming all
rows cost 3.54–6.47× with duplicate keys and 10.71–14.87× when presorted.
The experiment excludes geometry, validation, energy windows and RMSD.
`prefix-live2` subsequently counted rows consumed after sorting on the
ordered depth-8 control, comparing effort and three stored modes to the
reference. The 1k run had 3,000 unsorted cap-64 inputs: 1,149,797 of
3,867,357 sorted rows consumed (29.73%), median 342.5 of 1,292.5 rows
(separate medians). All 1,000 cap-9 inputs were already sorted and read
9 of 64 rows. The 64-task pilot overlaps the 1k roster. This is not a
speed measurement. Keep the production stable sort until the whole
extraction path improves.

`order-packed-jan1` (isolated example, same CPU and round protocol):
sort the top 48 bits of each monotonic finite energy key with a 16-bit
input index, then stable-sort collision groups by the complete original
comparator. All synthetic full orders matched by identity. At 1,293 rows,
packed/stable paired time ratios over two runs were 0.53–0.55 for distinct
energies and 0.53–0.64 for 500 energy levels, but 1.23–1.26 for eight
levels and 1.36–1.46 when presorted. The distinct case saved about 13 µs
per sort, not enough to justify a new path without evidence in extraction.

## Exact axis reuse in candidate geometry: test only (2026-12-31)

The FP64 tree transform can reuse the reference origin and normalized axis
only when **both** endpoint frames still return reference coordinates exactly.
This includes inherited identity after zero torsions. If either endpoint has
moved, recompute the transformed axis as before. This is not the approximate
`apply_pose_fast` path. A regression compares every coordinate bit with cache
reuse compiled out; an unconditional-reuse mutation failed that test.

CPU pilot against `ea84dd7d`: first 1,000 prepared library rows, 64 synthetic
poses each, every XYZ bit matched before timing. Rust 1.100.1 optimized,
CPU 6, two repetitions of the same cases, ten pairs each, alternating
ABBA/BAAB blocks. Median time per isolated transform was 503 → 445 and
504 → 444 ns (paired −11.55% and −11.88%). On the 262 rows with at least
eight active torsions the corresponding paired changes were −8.74% and
−8.64%. Preallocated outputs, no candidate allocation, clustering, GPU or
publication. These are not end-to-end docking speedups.

`axis-1k-02` measured clean `ea84dd7d` vs `4e355856` at fixed verification
depth 16 with reuse, same four-receptor timing protocol and stored-output
signature as the depth trial. Selection fell 4.98% paired, but snapshot wait
rose 6.20% and throughput fell 4.46% [−5.47, −1.10] paired, only two wins
in ten. Separate medians 37.01 vs 31.71/s. Shared GPU variability was large
(−24.23 to +34.97% per pair); this does not establish that exact axis reuse
caused the slowdown. **Not retained in runtime dispatch**: test the cached
variant against the recomputed production path until a wall gain is shown.

## Bounded retirement and actual work (2026-12-31)

Same four-receptor ordered 1k workload as below. Each comparison used five
ABBA blocks, ten pairs, no reuse. Shared RTX PRO 6000 Blackwell Max-Q.
Values are marginal medians; paired deltas and 95% whole-block bootstrap
intervals use the individual pairs (10,000 resamples, seed 20261226).

| Comparison | Tasks/s | Paired throughput delta | Sampled process VRAM peak (MiB) | RSS peak (MiB) |
|---|---:|---:|---:|---:|
| `21f0ac80` → `f5e487df` | 39.31 → 40.30 | +0.13% [−20.31, +3.50] | 3232 → 3232 | 308 → 308 |
| `5d6fcfbc` → `c14ff2aa` | 40.27 → 38.43 | −3.58% [−17.17, −1.36] | 3232 → 811 | 308 → 206 |

The first comparison does not establish a screen speedup. In the second,
retirement now flushes at the active-slot bound on every eviction path;
a synthetic 16-slot reproduction previously retained 429 workspaces. All
ten candidate launches peaked at 16 retired workspaces and flushed 63 times;
`resident_ws_drop` rose from 354 to 3007 ms. This is a memory/speed tradeoff,
not proof that the entire wall delta is due to freeing buffers. The second
comparison also includes the host admission change. No slow arms excluded.
Use `compare_reuse.py ... --reuse-workspace-trial` to isolate idle reuse on
one clean binary, not to simultaneously switch the staged layout.

With that single switch on `c14ff2aa` (same five-block design), median
throughput was 36.35 → 38.42 tasks/s (27.51 → 26.03 ms/task amortized).
Reuse won 8/10 pairs but the paired +4.37% interval [−32.03, +5.93] includes
zero. Pairs 7 and 8 both regressed by over 32% and are retained. Median
`resident_ws_drop` fell from 2418 to 2.59 ms, while sampled process VRAM
rose from 806 to 970 MiB and RSS from 204 to 207 MiB. All 20 databases
matched the earlier bounded runs in task outputs and work. No default change.
This trial predates `83914918`, which counts the just-returned idle workspace
when deciding whether to flush retired buffers. With 5 MB active, 5 MB
returned and 2 MB retired, the mock now retains all at 12,000,000 bytes and
flushes the retired buffers at 11,999,999 bytes, with profiling on or off.

Replayed all 60 databases from these and the staged comparison below. Every
launch had identical per-task effort, ranked poses and artifact hashes. These
are repeated runs of 1,000 tasks, not 60,000 independent ligands. **All 1,000
tasks wrote results and all had some chain shortfall.** 11,642 chains did not
initialize (1–57 per task), hence 174,630 missing proposals. Of 998,750 failed
solves, 375,152 were initialization failures and 623,598 proposal failures.
For ≥8 torsions the shortfall was 3,068/268,288 (1.1435%, 262 tasks),
versus 8,574/755,712 (1.1346%, 738 tasks) for <8. These similar rates do
not explain the flexible-ligand pose coverage gap on separate panels. This
is not an accuracy panel or a diagnosis of individual solver terminations.

`verify_scale.py` checks the ordinary unbudgeted random-start MC accounting:
initialization attempts = total solves minus completed proposals; subtract
initialized chains to get failed initialization solves. Every initialized
chain must attempt every step. The four-attempt limit gives aggregate bounds
only; a receipt cannot prove each chain's retry history. Do not apply these
identities to cooperative, energy-only, budgeted or explicit-start runs.
The verifier cross-checks `inputs.ligand.active_torsion_count` against each
batch task and emits `effort_by_active_torsions` for nonempty bands 0–3,
4–7, 8–11 and 12+, plus `all` and the overlapping `8+` subtotal. These
counts matched the original table on all 40 staged/reuse replay databases.
If the journal observer misses a first commit, the paired report retains
all launches and marks that metric unavailable with per-arm missing counts.

`jlock-live2` used a separate instrumented build based on `3aa31c38`.
The original report stopped on the third 1k repeat: 251 journal commit
syncs versus 247 checkpoint syncs. `lock-summary1` rechecked all five
completed runs (32 warm, 64 check, three 1k repeats), including stored
signatures, effort, journal spans and DB digests. `seal_group` syncs the
whole dirty checkpoint under the DB mutex. A later group can refer to
already synced spans; these counts need not match. The records do not
identify the four groups. Prior-attempt lock acquisition took a median
257 ms per 1k run (0.93% of wall). This includes uncontended calls and
cannot be subtracted from wall time. No lock or sync was removed here.

The checkpoint span regression now exercises the boundary explicitly:
append A and B, seal them separately with one sync, append C and require
a second sync. It checks the recorded digests, pending spans and actual
checkpoint bytes with and without empirical pool output.

`final-recovery1-cpu` replayed the 768-task CPU protocol with the
`f6bdb55c` release executable and the stricter recovery checks. Clean,
SIGKILL restart and file-limit recovery each completed 768 tasks, stored
2,304 poses and reported 3,222,051 evaluations. Restart reused four
commits and retried seven open intents; file-limit recovery reused one
and retried eight. Nine negative probes passed. Selected task fields,
logical DB signatures and effort matched `01ec7f71` in all three arms;
the clean and resumed physical row order differed. This is not a GPU
retry or power-loss test.

`payload100-1` independently decoded the ten measured 100k databases
(radial AB/BA, joint guard AB/BA and full exponential AB). All ten used
the same roster, not a million unique ligands. Each SDF, PDBQT and TSV
field was rehashed against its artifact metadata; 21,292,948,020 bytes
were checked across one million rows. Per-ID hashes of those fields,
best-score FP64 bits, evaluation counts and canonical effort and pose
records matched across runs. The combined logical digest was
`e6da52b04d0cc807375cba1aaf435292dba513f5336949825cb1f69254e8a2fc`.
This covers **three stored modes** per row, not the six unstored modes,
full search trajectories or independent redocking accuracy.

The same payload checks passed within each smaller scale: 120 measured
1k DBs and 20 measured 10k DBs (`payload1000-jan1`, `payload10000-jan1`).
Together the three checks cover 150 DBs and 1,320,000 rows across 75
pairs. Warmups and pilots are excluded.

`binding150-1` and `journal150-1` linked each pair and arm to the timed
command, intent, output directory, build and PTX, complete journal chain,
finalized manifest and DB hash. Every journal header timestamp fell within
its command window (0.129–1.774 s after start). The 150 windows were
mutually disjoint; unrelated workloads were not excluded. All common
IDs between the 1k, 10k and 100k rosters matched on effort, poses and
artifact metadata. `session-seals1` also rechecked the 18 process logs
and three reference logs against the original receipts and aggregates.

`formats100-1` parsed the three stored poses for every task in the stock
`dex100` 100k DB. Rank, IDs and score fields agreed at the respective
output precision. Using the SDF index-to-PDBQT serial map, the maximum
per-axis coordinate difference over 8,635,779 atom records was 0.0005 Å
(four versus three decimals). All serial maps were identity here. This
checks consistency, not chemical validity or independent rescoring.

`verify_scale.validate` now rejects duplicate score headers, ragged
rows, boolean pose IDs and nonfinite scores even below rank one. It
compares the TSV and manifest energy components, RMSD, maximum box
violation and feasibility where present. Legacy omissions are accepted
only when absent on both sides. The regression recalculates the artifact
digest so that the content check, not a stale checksum, catches the error.
`modes150-1` replayed all 1,320,000 rows (3,960,000 stored modes) through
the amended validator. `format-controls2` separately rejected 11 altered
text records and accepted three controls, including serial relabeling
paired with a changed map. The original negative-control driver stopped
on a duplicate serial lookup (`KeyError` rather than `AssertionError`);
the replay explicitly checked that error and case. No DB was rewritten.

For the ordered scale workload only, `fd-dock-run-v1` manifests must
also declare `code_build.evaluation_mode=grid`. Every stored TSV rank
must report `grid` and `opt00`, consistent with the build, configuration
and any per-pose declarations. Direct refinement is not part of this
control. Legacy summaries without the schema marker or `code_build` may
omit policy columns, but any declared policy is still checked. This
checks record consistency, not which instructions ran on the device.
`policy150-1` replayed the same 150 measured databases (1,320,000 rows)
through these checks offline. Warmups were not included in this replay.

Separately, the scale verifier CLI binds a retained warm batch manifest's
result digest to the warm record in `verified.jsonl`. When the warm DB is
present, the report's `warm_db_sha256` contains its independently checked
digest. A null value means no DB was hashed, even if `warm_batch_verified`
is true. Ordinary legacy archives without `warm/` remain supported.
The 20 `Overlap1-ABBA1` warm DBs matched both digests offline. This does
not validate warm rows or change `compare_overlap` / `soak_report`.

The scale verifier CLI also checks a declared execution override against
both warm and measured batch configurations. It uses the runner's axis
and unit definitions without reconstructing old defaults. Archived depth
experiments that explicitly combine a numeric override with workspace reuse
bind both settings. Ordinary stripped controls may still omit inactive
switch receipts. The `override-replay1` offline inventory accepted 168
archived plans, 168 warm manifests and 174 measured manifests. The first
stricter replay rejected two legitimate depth-plus-reuse plans; the test
now covers that combination and rejects an unrecorded switch change.

### Fresh screens versus recovery evidence

`verify_scale.py` rejects nonzero workspace split, workspace exact-retry
or grid exact-retry counts by default, including warm batches. Use
`--allow-oom-recovery` only to examine an intentional recovery run; this
does not qualify it as fresh throughput. The general throughput runner
records all three counters and totals only the measured repetitions.
New proofs hash the plan and records as read, the warm manifest when
present and each measured batch manifest. Paired overlap and soak reports
recheck the inputs rather than relying on cached counters. Missing legacy
hashes are not retrospective evidence that the old files were unchanged.

`recovery_wave.py` checks clean, SIGKILL and file-limit runs against the
same ordered tasks, including CPU completion and positive effort. For one
interruption, preserve complete journal events through the last newline,
reuse prior commits and retry exactly the uncommitted intents. Verify
attempts per task, a single commit per ID and one terminal finalization.
This checks logical recovery, not physical Parquet row order, power loss,
ENOSPC or real GPU exhaustion.

## Torsion-bank selection (opt-in CPU stage, 2026-12-31)

Against `f5e487df`, compare the original and candidate Rust selection functions
on 4,096 synthetic rows, retaining 1,024 with a 0.6 rad cutoff. CPU 8, `rustc -O`,
two series each with one warm pair and ten alternating AB/BA pairs, comparing
all selected vectors every time. A branch after every angle **regressed** the
4/8/12/16-angle cases by 63/74/34/10%. Instead, compare the first six squared
terms against the exact rounded RMS threshold, continuing the same sum only
when necessary. Nonfinite or mixed-width inputs retain full evaluation.
Paired median cost at 8 angles fell 27.08% and 26.77%, at 16 angles 58.10%
and 58.08%, and at 32 angles 62.50% and 62.55%. These figures exclude generating
and scoring the bank; they are not default MC or docking speedups.

## Halton initialization and ordered workspace probes (2026-12-31)

`42b3667f` removes a temporary unit-point allocation per Halton pose. CPU 8,
`rustc -O`, old `f5e487df` vs new sampler, indices 1–1,024, plain and scrambled
(seed 42), 0/1/4/8/12/16/24/32/58 angles, two series of ten AB/BA pairs after
warmup. Every generated cohort matched. At eight angles, plain generation
fell from 138.16 to 105.54 µs per cohort (paired −23.46%; repeat −23.15%);
scrambled fell from 130.43 to 106.36 µs (−18.17%; repeat −18.90%). The
standard independent RNG initializer does not use this sampler.

For the isolated four-warp ordered OPT00 experiment with a 256-pair shared
prefix, compared eight vector/Hessian layouts. Keeping the existing auxiliary
stride and aligning the five-vector stride to eight floats (`P`) reduced
sm_120 static stack/spill-store/spill-load to 488/404/1,056 bytes, versus
512/412/1,144 for F1 and 520/420/1,168 for G1. The bundled baseline is
624/528/1,280 bytes. `P` requires 4,096 more shared bytes per block than the
bundled path. The 384-pair version uses 6,144 additional bytes. The 256-pair
model on the 100k roster at 1,024 chains averages 2,385,380 requested device
bytes with the existing buckets. This is **not** process VRAM or a timing.
A repeat generation reproduced the P256 PTX byte-for-byte. No change to
bundled PTX. Live CUDA numerical, effort, launch and throughput gates remain.

## Live functional checks (2026-12-31, RTX PRO 6000 Blackwell Max-Q)

A first reservation expired after 10,800 seconds without starting a test.
New leases obtained on CC 12.0, driver 580.196.07. `f5e487df` passed 15
focused invocations, including three concurrent-stream comparisons in each
of the library and CLI lanes and a four-replay CR07 prefix receipt (408
launch groups, 804 comparisons). This does **not** invalidate earlier atomic
counterexamples or establish the first divergent instruction.

A subsequent `83914918` suite on that GPU passed 21/22 invocations, **failed
CR07** (exit 101). With the same `d0a2dd3a…` PTX, four warps per block and
four fresh prefix repeats, ordinary atomic gradients differed twice in 268
fixture comparisons. Both were 1STP, seed 42, original chunks. At eight
requested proposals, both runs used 28,800 evaluations but 9,585 vs 9,528
iterations; chain 27 had proposal index 6 vs 5. A fresh four-proposal prefix
(init cap 4, replay 4) used 26,064 vs 26,041 evaluations and 8,783 vs 8,769
iterations; chain 22 differed in RNG state. Best chain 31 in all four outputs
did not imply equal trajectories. These are distinct executions, not a
bisection of one launch. No discrepancies were logged in the 268 in-loop
ordered or 268 staged ordered comparisons. Counts include related prefixes,
not independent trials. Neither ordered result overrides the failed receipt.

`contrast-live1` follow-up on 1STP seed 42, same PTX, 32 chains, 60 local
iterations, four warps. Fresh same-seed pairs matched in 224/224 ordinary
and 224/224 in-loop ordered comparisons. Per mode: 32 repeats at each
(proposals, local evaluation cap, initialization attempts) of (0,1,1),
(0,2,1), (0,180,1), (0,180,4), (1,180,4), (4,180,4) and (8,180,4).
Shortened diagnostics did not reproduce the failure; no fix inferred.

Three ABBA comparisons: `21f0ac80` vs `f5e487df` ordinary ordered and staged
ordered, plus ordinary vs staged at `f5e487df`. Four fixtures × three seeds,
17 chains × five proposals, local cap 64, five modes. Every launch had 12
completed tasks and 60 modes. Effort, poses and all three artifact hashes
matched per task within each cohort, including cross-comparison replay.
**Full-chain gate failed** for seeds 42/44/46: 3PTB seed 46 initialized only
16/17 chains and attempted 80/85 proposals across both builds and mappings.
Per launch: 203/204 chains, 1,015/1,020 proposals, 77,868 evaluations. Additional
seeds 47/48/49 gave 204/204, 1,020/1,020 and 79,302, not a replacement for
the original cohort. No change to retry count or scientific budget.

Isolated F1 and G1 (prefixes 256 and 384, `21f0ac80` host) passed separate
ABBA comparisons against the original PTX. Each launch checked 480 rows
(60 synthetic shapes × eight cases, five chains each). Both G1 capacities
also passed ABBA on nine rebind layouts with two budgets. This covers
these test shapes, not long-run numerical equivalence, speed, or a release.
No P-family results are implied by the F1/G1 tests.

A separate 64-distinct-ligand, four-receptor, ordered 1,024×15×128 DB trial
at `f5e487df` matched 131,062,826 evaluations and output signatures. Ordinary
vs staged workspace: 27.389 vs 27.316 tasks/s (36.51 vs 36.61 ms/task
equivalent); sampled process VRAM 1,036 vs 978 MiB. One pair only, not a
throughput improvement. This uses the bundled PTX, not F1/G1/P.

### Failed initialization, 3PTB seed 46

An isolated dirty `ddbc8f7c` diagnostic read only the failed chains' final
trial summaries after stream completion. On a single task, replaying retry
caps 1/2/3/4 isolates each successive failure of zero-based chain 7. Both
ordered workspace mappings agreed bitwise on each trace, including RNG
state. All three chunk snapshots preserved the same terminal failure for
each cap. With the original cap of four, task effort, poses and three
artifacts matched the prior 12-task run. Earlier caps are diagnostics only.

| Attempt | Status | Evaluations | Iterations | Line-search steps |
|---:|---|---:|---:|---:|
| 1 | LineSearchFailed | 19 | 15 | 185 |
| 2 | LineSearchFailed | 18 | 12 | 180 |
| 3 | LineSearchFailed | 17 | 14 | 252 |
| 4 | LineSearchFailed | 40 | 24 | 414 |

No exhausted budget, 94 evaluations, 65 iterations and no MC proposals.
A line-search step is not necessarily an energy evaluation. These data do
not distinguish chart rejection, unchanged trials and Armijo failures, and
do not explain every failed solve in a large screen. No policy change.

### Isolated CUDA event timings: six negative results

Four fixtures, one stream, staged ordered warp-4 OPT00, 1,024 chains, one
15-proposal chunk, local caps 128 iterations and evaluations. Seed 40 warm
per fixture; sum seeds 42/44 per process. Five ABBA/BAAB blocks per variant.
Matched full snapshot hashes (including current and best poses, state,
RNG and actual effort) across 120 processes. Paired median **increases**
in event time, not screen wall, with whole-block bootstrap intervals (10k,
seed 20261226; six unadjusted comparisons):

| Family | 256-pair prefix | 384-pair prefix |
|---|---:|---:|
| F1 | +2.60% [2.49, 2.69] | +4.69% [4.60, 4.81] |
| G1 | +2.70% [2.57, 2.81] | +5.02% [4.83, 5.17] |
| P | +0.33% [0.25, 0.37] | +2.47% [2.35, 2.54] |

Replay used the recorded A/B arm per launch; the provisional reporter
incorrectly assumed every four-run block was ABBA. P also passed both
ABBA edge and rebind comparisons. Its isolated builds failed the stock
layout assertion (14,476 vs 23,656 bytes). A separate oracle checked the
intended delta across 2,200 capacity combinations per image, preserving
the stock assertion for unmodified code. None of the six is promoted.

### Chart and identity probes: isolated times only

Same staged ordered four-fixture event protocol. Relative paired median cost
and whole-block 95% intervals, without multiple-comparison adjustment. All
six variants matched the tested snapshots and effort. The chart job timed
out acquiring a subsequent lease **after** chart replay completed. No timings
from the timed-out follow-on were counted.

| Isolated variant | Kernel cost change (%) |
|---|---:|
| Shuffle trial rotation | +0.247 [+0.171, +0.323] |
| Guard trial rotation | −0.450 [−0.519, −0.387] |
| Cache trial rotation | −0.537 [−0.614, −0.447] |
| Lazy initial identity | +0.237 [+0.015, +0.332] |
| Lazy identity including resets | −0.001 [−0.026, +0.050] |
| Lazy identity including resets, column storage | −0.287 [−0.357, −0.255] |

Follow-on accepted-step updates (`cf2-fuse`): `commit_xy` −0.047%, `commit_y`
−0.261%, `exchange_xy` −1.077% [−1.314, −1.041], the last faster in all ten
pairs. Compact stage (`wc2-words`): one word −2.803% [−14.484, +8.080],
two words −1.870% [−4.004, −1.617]. Combined variants (`wc2-combo`):
`early_col` −1.815%, `swap_col` −2.678%, `swap_alias_col` **+52.837%**
[−18.814, +72.927]. Edge and timed state checks passed, but control medians
varied from 497 to 1,061 ms across experiments. Do not add the gains.
`strip-live1`: warp lanes load consecutive 32-element tiles of the norm
and/or dot inputs. Shuffle accumulation retains ascending index order, not a
tree sum. Edge and timed snapshot/effort comparisons passed. Paired kernel
changes: norm −1.495%, dot −0.174%, both −1.909% [−1.963, −1.805].
Both together: 497.15 → 487.91 ms, lower in 10/10 pairs on **each** fixture
(3PTB −5.03%, 10GS −1.51%, 1HSG −0.95%, 1STP −4.21%). Exploratory tests
on the same four fixtures are not independent replications or a proof that
all FP32 contractions and exceptional inputs agree across devices.
None establishes faster end-to-end screening. Bundled PTX unchanged.

### 64-task staged screen follow-up: pilot only

`pilot-three1` ran one ABBA block per isolated candidate at depth 16 with
reuse off and no dedicated warmup. Twelve DBs replayed: each 64 tasks, 192
stored poses, 131,062,826 evaluations, matching task signatures. The host
allocation experiment (`ea84dd7d`, paired buffers in one allocation) passed
24 focused GPU tests but gave 26.47 → 26.47 tasks/s (−0.004%). The PTX
experiments (`f06f1163`) gave 26.75 → 27.91/s for `radial1_col` (+4.31%)
and 27.03 → 27.61/s for `radial2_col` (+2.14%). Two pairs per comparison;
not the reuse-enabled 1k policy, not independent confirmation and not a
basis for replacing bundled PTX. Prioritize `radial1_col` for a larger test.

`radial-jan2` (2027-01-01) extended this comparison at depth 16, staged
ordered OPT00, reuse off. The first attempt combining reuse and staging
failed the sole-switch check and is not a timing. The separate 64-task
ABBA pilot gave +3.32%; at 1k, median throughput 38.48 → 39.30/s, paired
+2.69% [1.74%, 3.81%], 9/10 wins (range −4.62% to +17.00%). Stored
poses, artifacts and actual effort matched by task. Experimental dirty
image, no dedicated warmup, not a comparison to the reuse-on control.

`rsc-live2` combined radial changes with tiled BFGS loads. Isolated
single-stream, single-chunk staged ordered OPT00, four fixtures, seed 40
warm then 42/44 timed, 1024 chains × 15 proposals, 128 local limits.
All three candidates passed edge checks and matched state/effort across
five crossover blocks each. Paired changes in summed timed kernel ms:
`radial1_both` −4.51% [−4.58%, −4.36%] (497.10 → 475.05 ms medians),
`radial1_dot` −2.39% [−2.58%, −2.29%], `radial2_both` −3.60%
[−3.73%, −3.54%]. Each won 10/10 pairs. These descriptive whole-block
intervals are not independent hardware qualification or end-to-end gains.
No bundled image change.

### 1k staged workspace: no promotion

Same `f5e487df` binary (`16b2a2b6…`) and bundled PTX (`d0a2dd3a…`),
1,000 distinct prepared ligands × one of four receptors, 1,024×15×128,
9 requested modes, 3 stored, overlap, **no workspace reuse**. Five ABBA
blocks, warm-up separate. Every launch: 1,000 completed DB tasks, 3,000
poses, 2,044,349,731 evaluations, no recovery, clean drain, verified
PyArrow effort and task signatures. Not full initialization: 1,012,358 of
1,024,000 chains, 15,185,370 of 15,360,000 proposals, 998,750 local solve
failures including proposal failures. The 20 launches repeat the same roster.

| Metric (arm medians) | Ordinary ordered | Staged | Median paired change [block 95% CI] |
|---|---:|---:|---:|
| Tasks/s | 38.08 | 39.71 | +4.68% [−0.75, +12.62] |
| Wall seconds | 26.260 | 25.180 | −4.47% [−11.13, +0.76] |
| Peak estimated workspace bytes | 113,644,128 | 95,658,492 | −15.40% [−17.36, −13.02] |
| Sampled peak process VRAM MiB | 3,222 | 3,298 | +2.33% [+1.67, +2.64] |
| Peak RSS MiB | 305.56 | 333.82 | +8.38% [+6.50, +9.93] |

Bootstrap whole four-launch blocks (10,000 draws, seed 20261226), not
individual tasks. Shared device, 7/10 throughput wins; retain pair 8
(43.16 vs 26.51 s). Estimated savings did **not** reduce sampled device
memory. No claim about the allocator cause or a speedup. Ordinary median
snapshot wait 11.52 s and candidate selection 4.84 s are overlapping stage
diagnostics, not additive wall time. These runs predate `ddbc8f7c`.

### Screen admission (`db8774da`)

Move the four compatibility strings only when admission succeeds. On
backpressure the caller retains the unaligned original for retry. Two
series of ten paired CPU 8 release runs (100,000 prebuilt specs per arm,
16 per group, preparation failure to release leases outside measurement):
139.4→97.8 and 148.6→97.3 ns/spec. This is a synthetic admission-only
measurement, not a material screen speedup. Streaming tests 24 passed;
CLI screen unit filter 133 passed, one ignored.

## Continuous host scratch (2026-12-31)

`ddbc8f7c` retains at most one start cohort per continuous owner when
workspace reuse is enabled (at most 1,024 headers and 32 f32 angles each).
Explicit poses bypass it. A width change or failed setup can discard the
scratch; DMA reads separate pinned buffers. CPU 6, release, four fixtures,
seeds 42–105, 1,024 chains, two series of ten AB/BA pairs each against the
`f5e487df` function, checked start bits. Reused cohorts cost 16.18–21.75%
less, including avoided disposal. Fresh cohort creation **regressed**
0.70–2.75% (up to 2.8 µs per cohort), down from 3.91–9.07% in the first
prototype. These are not GPU or screen measurements. Polling also retains
pending queue storage in place; query order, error order and the separation
between polling and resubmission are tested with a wrapped FIFO.

## Host snapshot timing (CH74)

In a profiled pooled resident run, `resident_wait_snapshot` includes queue
selection, synchronization, event timing and host snapshot construction.
Two nested host durations in `stage_profile_ms` separate successful chunks:
`resident_stream_sync` measures the existing CUDA stream barrier, and
`resident_snapshot_decode` measures pinned-buffer access, chain materialization
and aggregation after completion. The latter does not include downstream
pose reconstruction or clustering. Neither duration measures GPU idleness.
Do not sum either into the enclosing wait, kernel events or wall time.
Failed chunks may contribute to the outer wait only. Older builds omit both
fields; missing counters are not zero-duration observations.

Use `compare_reuse.py ROOT BASE CANDIDATE READER OUT SIZE --abba
--selection-stages --snapshot-stages` on ten matched pairs. The snapshot
option requires both nested counters in all 20 launches and checks their sum
against the enclosing interval (0.000002 ms rounding allowance). If a baseline
counter is zero in any pair, the relative change and interval are null with a
reason; absolute medians remain available.

## CH76: Warp OPT00 reduction probes (compile only)

At `31a1d195`, generated a single experimental translation unit at a time for
non-steric Warp OPT00. Instead of lane 0 plus broadcast, each lane evaluated
the existing serial dot loop, norm loop, or both. No new reduction order was
requested. Baseline generation reproduced the entire checked-in manifest and
PTX `4d26f615…`. Rust 1.99.1, pinned cargo-oxide, sm_75 PTX, `ptxas` 13.2.78
`-arch=sm_120 -v`. Local evidence: `ch75-1798624010/warp1`.

| Variant | PTX prefix | MC stack B | Deferred BFGS spill store/load B | Standalone Warp BFGS registers |
| --- | --- | ---: | ---: | ---: |
| Control | `4d26f615` | 1528 | 540/1316 | 216 |
| Dot | `cc2ac1f6` | 1528 | 532/1300 | 214 |
| Norm | `a2fb0ac9` | 1520 | 536/1300 | 212 |
| Both | `5557c9dd` | 1528 | 532/1308 | 214 |

The MC Warp entry used 128 registers and reported 1180/1412 spill bytes in
all four builds. Function-specific compiler diagnostics are not additive or
measurements of dynamic traffic. No variant has passed live numerical,
synchronization or throughput gates. No bundled PTX or default change.

## Full-stack resident screening optimization (2026-12-30, `66605131..33d4f19f`)

Integrated nine commits on top of `66605131` with CLI defaults unchanged
(`--reuse-workspaces`, `--verify-overlap`, and `--ordered-pair-gradients`
remain opt-in). Baseline reference: `data/local/ch74-cfd2a429/profile`
(PTX `4d26f6155d362eef8596b2852e1d666e58888b4dc565ae2eec45d196618d3af9`).
Hardware: RTX PRO 6000 Blackwell Max-Q (`sm_120`), driver 580.196.07,
CUDA 13.0, serialized under `flock /tmp/fd-gpu-bench.lock`. Timed 1k ABBA
and 10k runs used a dedicated warm `CUDA_CACHE_PATH`
(`data/local/swarm-opt-20261230/cuda-cache`) to exclude one-time cold PTX
JIT on `3ptb` (~11–12 s; e.g. `11,075.6 ms` baseline, `12,301.0 ms` `K3a`
on first compile vs `121.9–139.3 ms` warm). Local evidence:
`data/local/swarm-opt-20261230/{ch75-abba-1000,final-0d7ccb2f,final-33d4f19f}`.

### Review and revalidation

These are **historical timings**, not qualification of the corrected build.
Replaying the CH75 20-launch archive reproduced both aggregate files byte for
byte. Each launch had 2,044,349,731 evaluations, 1,012,358 completed chains
and 3,000 stored poses. Faster host decoding did not establish a wall gain:
stream sync medians were 19.510 → 19.597 s, throughput 24.70 → 24.79 tasks/s
(paired −0.62%, CI95 [−7.94, +2.88]). The nested sync and decode timers are
not additive with the wait timer. The subsequent full-stack runs below
verify stored top-three poses, not all nine computed modes.

The `622e033d` geometry shortcut moved an exact 2 Å RMSD to
1.9999999999999996 Å on a two-atom regression. Reverting to the original
FP64 `apply_pose` **before** filtering and clustering preserves strict
boundary decisions; recomputing only selected coordinates was too late.
The reviewed K3a also initializes vector padding before whole-vector reads,
checks the staged Vina OPT00 launch contract, and rejects overflow in
initialization slots plus proposals before upload. Pinned regeneration
reproduced the original PTX and manifest, then independently reproduced
corrected PTX `d0a2dd3a…` (source `04b9ae6d…`). Offline sm_120 ptxas still
reports 128 registers, 624 B stack, 528/1280 B spill stores/loads. That is
not live numerical or throughput evidence for the corrected kernel.

**CPU clustering replay (2026-12-31).** `cargo run --release --locked --offline
-p fd-optim --example cluster_replay` measures a synthetic 64-pose, 32-atom
cohort with tied scores and 256 permutations. Compare the same example against
`ed24afd6`'s `fd-optim` and the revised borrowed permutation and compacted
reference buffers. Direct distance checks skip the unused first 16 centroid
bounds, including for archives larger than 16. IDs and distinct-chain supports
matched across both sets of 20 processes pinned to logical CPU 4. Each used
`ABBABAABABBABAABABBA`, 20 warm calls and 2,000 direct or 100 symmetric calls
per case. Direct 9-mode median paired time fell 37.14% and 37.83% (repeat:
3.346 → 2.101 µs, whole-block bootstrap change [−38.23, −37.45]%, seed
20261226, 10k draws); 18-mode fell 42.95% and 42.81%. With support, reductions
were 20–23%. Symmetric 9-mode without support fell 2.97% and 2.15%; no
consistent gain with support. This is neither docking throughput nor a
chemical benchmark. Boundary and naive-oracle release tests also passed.

**CH97 no-OOM qualification.** `verify_scale.py` rejects nonzero workspace
splits or exact-size retries by default, including on resumed runs. Use
`--allow-oom-recovery` only to verify an intentional recovery experiment;
the receipt records this policy separately from build provenance. Missing
exact retries mean zero for legacy and zero-omitting manifests. The split
counter is required. Fresh runs cross-check the verified record's counters
when present. A replay of 42 historical runs (51,000 tasks) passed the new
gate; it does not demonstrate live memory pressure recovery.

Fresh comparison and soak readers also reject recovery-enabled receipts
(including an opt-in on just the measured report), irrespective of whether
a retry was needed. Legacy absent policy flags are accepted; explicit flags
must be boolean false. Reported workspace splits, workspace retries and grid
retries must be integer zero. Recheck measured and available warm manifests
against the verified records rather than relying on a Parquet digest alone.

**CH97 provenance.** `verify_scale.py --source ... --expected-revision <full-sha>`
requires the exact embedded Git revision and a boolean clean flag on every
measured row, in addition to executable and PTX digests. Without the flag,
unknown provenance may be replayed but is not a certified build. A second
PyArrow pass over 40 paired 1k launches, one 1k smoke and one 10k confirmation
checked 51,000 task rows (repeated inputs), 153,000 stored modes and
104,266,221,796 evaluations. All 42 archives had null revision and dirty
fields. Their executable and PTX fingerprints matched, but **none** passes
the clean revision gate. This was not a new performance measurement.

The cold scale reader also verifies every original journal frame against
`journal.rs::frame` (including the final LF), not merely its parsed state
transitions. The finalized event must bind `batch_summary.tsv`,
`batch_manifest.json` and `results.parquet`. Readback checks hexadecimal
artifact digests and a finite FP64 rank-one score against the six-decimal
summary. These are offline integrity checks, not signatures of origin.
The fresh-run verifier still rejects retries and missing finalization; a
recoverable torn in-flight journal is not a finished benchmark. Replay of
the same 42 archives verified 153,084 frames. A separate historical
`ce142677` 100k overlap replay passed journal, DB and rank-one readback
(peak 32 open tasks, 300,000 stored poses, 204,467,451,175 evaluations).
No runtime or timing change.

**In-place snapshot decode (2026-12-31).** After synchronized readback,
update reused chain records and their torsion vectors in place, clearing all
current-pose fields for best-only payloads. CPU release test
`best_only_snapshot_clears_current_and_preserves_storage` with
`FD_BENCH_SNAPSHOT_REUSE=1`, 1024 chains × 8 torsions, 2000 iterations
per mode, CPU 4. Two independent process series, each one warmup per arm,
then 10 adjacent pairs (`ABBABAABABBABAABABBA`), four-run block bootstrap
10k seed 20261226. Best-only median 32.74 → 16.61 µs (paired −49.26%,
95% interval −51.72 to −47.50), full 39.11 → 20.13 µs (−49.18%, −49.86
to −47.49). Repeat −49.89% and −48.58%; all pairs faster. Host decoding
only; no CUDA transfer, stream wait or end-to-end speed claim.

**Host archive and torsion setup (2026-12-31).** The resident chunk archive
now moves selected poses to the front after the same checked greedy clustering,
retaining vector capacity but dropping discarded payloads. `cargo run --release
--locked --offline -p fd-optim --example archive_compaction` checks all retained
fields, excluding input construction. Two synthetic CPU series, ten paired
comparisons each, 40 atoms/32 heavy, eight torsions, 1,088 input candidates,
192 distinct, 64 kept: paired time −24.26% and −13.77%. With just 12 distinct
out of 192 inputs the two intervals included zero. The schedule builder now
tracks the latest dependent level by atom rather than building a set per joint
and testing all pairs. An isolated release replay of nested 60-atom, 18-joint
plans (603 moving indices) against `635ecd53` matched all words; 17.66→1.83
and 17.94→1.93 µs median. This is per plan, not per chain. Neither experiment
measures end-to-end screening or GPU performance.

**Workspace accounting.** Run `cargo run --locked --offline -p fd-cuda
--example mc_workspace_memory -- 1024 64 8 42 96` to inspect requests for
one workspace (chains, atoms, torsions, moving indices, intra pairs). The
same checked layout sizes constructor buffers and the diagnostic. The above
example requests 3,845,308 device / 257,212 pinned host bytes for ordinary
MC, 5,025,328 / 257,584 for ordered and 2,928,208 / 257,584 for experimental
staged-only OPT00. Neither class of bytes includes the receptor grid,
optional steric resources, pageable memory, allocation granularity or driver
overhead. This is not process RSS, occupied VRAM or a safe concurrency limit.

**Experimental K3a scratch capacity.** `GpuMcWorkspace::new_staged_opt00`
uses the existing Warp4Opt00 kernel, not a new ABI. At bucket capacities
1–64 atoms it allocates two distinct one-vector placeholders for the unused
global coordinate and gradient buffers. The entry uses per-warp dynamic
shared memory for these arrays. The driver still requires full global spans
for other entries and larger actual atom counts. Buckets over 64 always keep
full storage, even if their first ligand is smaller. Rebinding cannot enlarge
the bucket. `estimate_staged_opt00_bytes` reflects the requested payload:
1024 chains at capacity 64 save 2,097,120 bytes per workspace vs ordinary
staging. This is arithmetic, not observed free VRAM or a speed measurement.
CPU boundary and overflow tests passed. The CR07 full-chain comparison
includes compact initialization and rebind. The general constructor stays unchanged.

The experimental `screen --staged-opt00-workspace` route is for live
qualification only. It requires explicit `--backend cuda --resident-mc
--ordered-pair-gradients --optimizer opt00`, Vina MC, non-ragged continuous
execution and `FD_CUDA_MC_WARPS_PER_BLOCK` unset or `4`. It uses the same
storage policy for admission, prefill, bucket sizing and exact OOM retry.
Idle slots cannot cross storage policies. The batch records
`staged_opt00_workspace: true` and mapping
`ordered-pair-staged-opt00-warp4-per-chain`; a different resume identity
prevents mixing the two modes. The flag is absent by default. Run
`live_gpu_screen_staged_opt00_workspace_matches_ordered_parity` on an
assigned GPU before any performance comparison. Neither device parity nor
throughput is established by the host-side tests.

For a paired trial use the same clean binary twice with `scale_wave.py
--multi --multi-overlap`, adding `--staged-opt00-workspace` only under
`PAIR/candidate`. Keep the control under `PAIR/base`. Verify each with
`verify_scale.py --expected-revision SHA` and the source roster and fixtures;
only the candidate gets `--expect-staged-opt00-workspace`. Write proofs to
`PAIR/{base,candidate}.json`. Run `compare_reuse.py PAIR FD FD READER
PAIR/pair.json SIZE --staged-workspace-trial`. This mode requires identical
binary hashes, uninterrupted runs, no OOM recovery allowance and matching
per-task results. Ordinary build comparisons still require distinct binaries.
For ten alternating numbered pairs use the same switch with `--abba` and
the parent directory and a fresh report path. An off staging flag is **absent**,
not JSON false: the previous comparator rejected an archived ordinary run at
`wrong switch: staged_opt00_workspace`. After correction all ten archived
Overlap2-direct1 pairs matched (1,000 tasks and 2,044,349,731 evaluations per
launch). Those runs did not exercise the staging trial.

**Allocation replay (2026-12-31, host model only).** For each of 100,000
checked packed rows, construct the 3PTB Vina descriptor, validate it, and
query both layouts at 1,024 chains. Exact-size mean device requests were
5,498,066 → 4,554,840 B (−17.16%); current bucket means were 8,154,307 →
6,801,655 B (−16.59%). Pinned requests were unchanged between modes. The
bucketed pair stage alone averaged 4,779,430 B. Finer buckets (torsions by
4 and pairs by 128) would lower the staged fresh mean to 5,539,688 B but
increase distinct shapes from 18 to 66. In a separate FIFO sensitivity model
(24 active, 32 slots, compatible grids, no byte pressure, no deferred drops
counted in peak), fine vs current staged buckets caused 53 vs 43 fresh
requests, with mean bound payload 9,371,764 vs 9,310,599 B. At 32 active,
misses rose from 200 to 881. Do not adopt finer buckets based on fresh size
alone. These are model counts, not observed cache hits, peak VRAM or speed.
Local evidence: `data/local/six-e976c1c0/{allocation-roster1,retention.py}`.

The archived 100k packed roster (`27b0fb93…` library manifest) has
70,998 ligands with 1–32 atoms, 29,002 with 33–64 and none above 64
(maximum 60). Both per-row payload digests and manifest vs PDBQT atom counts
were checked. At 1024 chains, mean requested savings would be 943,225 B with
exact sizing or 1,352,652 B rounding each capacity to a multiple of 32.
These are alternative sizing models, not observed pool assignments. Do not
multiply by the entire library: only resident workspaces allocate scratch.

**Offline ordered kernel probes.** `benchmarks/empirical_scoring/ordered_kernel_resources.py`
compiles two PTX files with the same explicitly supplied `--ptxas` and
`--arch`, retaining PTX, cubins, attempts, logs and comparison in a new
directory. Example (maintainer only):

```sh
python3 -B benchmarks/empirical_scoring/ordered_kernel_resources.py "$NEW" \
  --ptxas "$PTXAS" --arch sm_120 --baseline kernels/rust-ptx/fd_cuda_kernels.ptx \
  --candidate "$EXPERIMENTAL_PTX"
```

Optionally pass `--cuobjdump "$CUOBJDUMP"` to count static SASS instruction
sites in each single-entry cubin. The comparison includes the embedded
evaluator and predicated sites. Each arm keeps disassembly, stderr, tool and
artifact digests, command and exit. The parser requires the observed two-word
instruction format; do not interpret missing or unsupported dumps as zero.
`entry.static_shared_bytes` counts only the ptxas `smem` field (zero when
omitted from a valid summary). The `increased` array includes increases in
this field and per-symbol frame and spill increases for **all** outlined
helpers, not only the evaluator. A new symbol is compared to zero; a rename
can therefore flag a review. Do not add frame sizes across unrelated calls.
Replaying 162 local comparison logs under this rule added two sm_120
spill-store flags on the serial torsion helper (`cold_serial`, `cold_omc`);
neither variant had passed the earlier cross-architecture gate. A successful
run means the report was produced, not that the array is empty. Add
launch-time dynamic shared memory separately.

On sm_120, ptxas 13.2.78, baseline `d0a2dd3a…` used 128 registers,
624 B stack and 528/1280 B spill stores/loads. Hoisting grid headers
raised these to 688 B and 596/1444 B. Skipping the last BFGS update
raised them to 632 B and 580/1420 B. Neither is a promotion candidate.
Pivot hoisting removed four static evaluator PTX loads but did not reduce
entry spill counts on sm_75, sm_89 or sm_120. Static instructions and
compiler reports are not dynamic memory transactions or evidence of
throughput. No bundled PTX or default changed from these probes.

**K3a follow-up on Blackwell (2026-12-31).** Seven isolated images passed
edge and full-state comparisons on the tested shapes. Four fixtures, seed 40
warmup then 42/44, single stream, ordered staged OPT00, 1024 × 15 × 128,
five crossover blocks per image. Paired median kernel time changes:
`reuse5_padded` −1.45%, `reuse5_padded_onlyhy` −0.31%, `column_all` −1.56%,
`radial1_col` −2.59% [−2.66, −2.46], `radial2_col` −5.71% [−13.92, −1.66],
`radial1_rn` −2.75% [−12.32, −2.26], `radial2_rn` −1.68%. Shared-device
variability was substantial; intervals are unadjusted for multiple variants.
These tests used the original host allocation, not compact buffers. No
screen speedup, production PTX change or memory reduction follows from them.

**K3a BFGS vector reuse (2026-12-31, offline analysis).** Against the same
`d0a2dd3a…` PTX, a probe (`89db019e…`) uses five instead of eight live
vectors per chain and a dense `d*d` Hessian stride. After acceptance,
`s`, `y`, `Hy` temporarily occupy `z`, `grad`, `direction`; no exit is
permitted before restoring `z` and `grad` from the trial arrays. This is
an address-layout experiment, not a change to the host allocation or bundle.
On sm_120 the entry stayed at 128 registers; stack went 624→544 B, spill
stores/loads 528/1280→436/1192 B and evaluator spills 68/56→64/48 B.
The corresponding entry/evaluator resource comparisons also found no
increase on sm_75 or sm_89. However, the sm_120 static disassembly trades
206/132→190/116 LDL/STL instructions for 837/396→865/410 LDG/STG.
Neither count measures executed traffic. A second variant that delays
identity initialization reduced the sm_120 entry to 536 B and 444/1144 B
but removed one WARPSYNC instruction; keep it separate pending a fence audit.
Require same-device bitwise state, pose, rebind and effort checks and
paired end-to-end timings before considering any kernel change.

**K3a column storage (offline analysis).** The `column_all` probe keeps
both host strides, uses the same three aliases, and addresses logical
`H[i,j]` as `j*d+i` for both products and the update. Do not assume bitwise
symmetry of H. Retain the original inner summation order and asymmetric
operand order. The CPU layout model matched 21,504 synthetic cases, not
CUDA trajectories. On sm_120 the combined entry used 128 registers, 528 B
stack, 420/1184 B spill stores/loads; static LDL/STL 189/114, LDG/STG
801/410, FFMA 1176 vs 1208. Column storage alone and with only `Hy` reuse
both increased spill loads to 1288 B. The combined probe passed the same
static resource comparison on sm_75/89/120. Local evidence:
`data/local/six-e976c1c0/column-static1.csv`. Signed-zero digest tests
and descriptor validation at dimensions 6–256 passed on the host. The
changed FFMA count, previous negative small-dimension column results and
missing live numerical and timing tests preclude promotion.

**Pair staging alternatives (2026-12-31, isolated compiler probes).**
Starting from `d0a2dd3a…`, retain the original gradient finite and nonzero
checks. `radial2` stores the radius and derivative; `radial1` stores only the
derivative and recomputes the radius from unchanged coordinates. Replay
uses `(x / r) * deriv`, never `x * (deriv / r)`. In the generated radial1
PTX both norm paths use `sqrt_rn(fma(z,z,fma(x,x,y*y)))`. A CPU model
matched 2,058,830 nonzero component-vector replays across the two layouts;
intentionally splitting the replay FMAs produced a bit mismatch. This is
not a CUDA equivalence test. The one-word layout would reduce the mean
bucketed staged allocation from 6.80 to 3.62 MB **if** the host allocation
were reduced. All probe hosts still allocate three words per pair.

| sm_120 variant | stack B | entry spill store/load B | static LDL/STL | WARPSYNC |
|---|---:|---:|---:|---:|
| baseline | 624 | 528/1280 | 206/132 | 128 |
| radial2 | 608 | 512/1244 | 199/128 | 128 |
| radial1 | 600 | 496/1236 | 195/123 | 128 |
| radial2 + column_all | 512 | 420/1152 | 181/110 | 128 |
| radial1 + column_all | 496 | 404/1080 | 171/107 | 128 |
| direct fold / skip empty tiles | 600 | 496/1236 | 195/123 | 126 / 127 |

All entries use 128 registers. No entry/evaluator resource regression was
reported by the offline comparison on sm_75, sm_89 or sm_120. The combined
one-word variant (`59d4041f…`) increases static STG 396→410. Direct folding
moves reductions before the Armijo bound even for rejected trials; fewer
static synchronization sites do not imply less dynamic work. Live checks
must cover rejected trials, reinitialization, repeated endpoints, partial
tiles, 1,023/1,024/1,025 pairs and both sides of 64 atoms. No change to
bundled PTX. Local probes: `data/local/six-e976c1c0/{radial1,radial_column1,direct1}`.

**Shared pair prefixes (offline experiments only, 2026-12-31).**
On top of the explicitly rounded one-word + column variant, cache the first
256 or 384 derivatives per warp in shared memory and index the remaining
global words at `chain * max(np - cap, 0) + k - cap` only when `k >= cap`.
Both packed probes at sm_120 used 128 registers, 512 B stack, 412/1144 B
spill stores/loads and 40/40 B evaluator spills. Both increased static shared
memory on all three architectures (4,096 / 6,144 B per block). With four warps
and 64 atoms, add 10,240 B dynamic for totals of 14,336 / 16,384 B per block,
before hardware rounding and reservations. The latter leaves no headroom for
four blocks in 64 KiB. This is arithmetic, not observed occupancy.

For 24,282,371 pairs in 100k rows the prefixes cover 76.543% / 90.389% of
pair indices, **not** measured cache hits. A separately right-sized bucketed
host would request mean global workspace 2.57 / 2.37 MB versus 3.62 MB
for one word and 6.80 MB for XYZ. Current allocation is unchanged. A fixed
four-warp cache needs a matching launch bound, static plus dynamic admission,
separate OPT00 global sizing with a non-null empty allocation and live checks.
The generic ordered route still needs three words. No speed or parity claim.

**Isolated host sizing replay (21f0ac80, 2026-12-31).** The F1 and G1
experiments bind each host prefix to a specific PTX digest before module
load. For each family four crossed/stock images were rejected before the
mock driver, two matched controls reached it. On the same 100k descriptors
at 1,024 chains the release host estimators gave these mean global workspace
requests in bytes. Each case checked pinned size and unchanged components
against the original row. These are not allocation traces or process VRAM.

| Staged OPT00 layout | Exact | Bucket | Bucket vs XYZ |
|---|---:|---:|---:|
| XYZ | 4,554,840 | 6,801,655 | — |
| F1 prefix 256 | 1,804,329 | 2,566,795 | −62.26% |
| F1 prefix 384 | 1,666,618 | 2,366,873 | −65.20% |
| G1 prefix 256 | 1,510,543 | 2,330,096 | −65.74% |
| G1 prefix 384 | 1,372,832 | 2,130,175 | −68.68% |

G1 additionally uses five vectors and a square Hessian without L-BFGS ring
padding. At sm_120 both G1 probes used 128 registers, 520 B stack, 420/1168 B
spill stores/loads and 52/48 B evaluator spills: **worse than F1** despite
smaller global requests. CPU layout checks (8,032 cases across dimensions
6–256) and synthetic capacity checks do not execute device indexing. Live
rebind across grids, reduced chain counts, budget exhaustion, numerical and
artifact parity, and throughput are still required. No shipped kernel change.
Local evidence: `data/local/six-e976c1c0/{guard-roster1,dense-roster1,shared-audit4,rebound-preflight2}`.

**Prelaunch memory recovery.** Continuous admission may reserve spare
capacity for a future ligand. If the fresh constructor reports only
`cuMemAlloc_v2` code 2 and there are retired/idle workspaces or a smaller
exact allocation, drop retired and idle allocations, then retry once at
exact ligand size. Do not touch active slots, chain count, steps, RNG or
precision. This occurs before initialization. If allocation still fails,
defer only if another workspace is active; otherwise report a single-task
failure. Keep the original executing ticket, grid and output credit. Block
new dispatch and grid prefill until a slot retires and the deferred ticket
is retried. A completed chunk on a still-active slot does not trigger a
retry. Each further deferral requires a strictly smaller active count.
`batches.workspace_oom_exact_retries` is emitted when nonzero and is separate
from splits and task attempts. Fresh profile counters include both calls.
CPU injected-constructor checks exercise retry, repeat failure, no savings
and unrelated errors. These are not live device memory-pressure results.

**Standard resident waves with reuse.** Wave planning removes matching
idle workspaces from the pool before any fresh allocation. If a fresh
constructor returns `cuMemAlloc_v2` code 2, release cached reservations
only for the unstarted suffix, then retry that constructor once at the
same size if any reservation was released. Count discarded reservations
in the workspace profile and the retry in `workspace_oom_exact_retries`.
A repeated allocation OOM still requires an initialized prefix to split;
never rerun that prefix or change the suffix order. This is not a split
of an individual homogeneous subchunk. Non-allocation errors and rebind
failures do not take this path. The injected CPU regression checks owner
lifetimes at retry, empty suffix caches, repeated and unrelated failures,
and profiling on/off. No physical device OOM claim.

**Snapshot traffic and retry contract.** `McChunkResult::include_current`
distinguishes actual current poses from placeholders. For `n` active chains
and `t` torsions per ligand, inferred snapshot D2H is `n*(184+8*t)` bytes
for full snapshots and `n*(152+4*t)` for best-only (5/3 copies for rigid,
7/4 for flexible). This is payload arithmetic, not measured bandwidth. A
rejected launch may still have pending asynchronous initialization uploads:
abort, reinitialization and ligand rebind must settle these before host reuse.
No extra barrier is needed between successful async initialization and launch.
The ignored `live_async_init_recovers_after_prelaunch_rejection` test requires
real hardware; a CPU build cannot qualify that recovery path.

### Historical commits

- `744c8a3b` CH75 host snapshot storage reuse (`finish_chunk_reusing`, `decode_snapshots`). 10-pair 1k ABBA `resident_snapshot_decode_ms` **−27.83%** (CI95 `[−36.61%, −0.39%]`, `162.00 → 120.41 ms`, zero drift across 20 runs).
- `7f2ae03c` Host CPU paths: flat/bounded `rmsd.rs` clustering & shared automorphism group, zero-alloc `writer.rs` buffers, `finalization.rs` pre-filter, `result_db.rs` checkpoint buffer/offset reuse and pre-sized Arrow builders, `pose.rs` (`apply_pose` exact restored + `apply_pose_fast` + `wrap_angle_pi` fast path), `mc_search.rs` (`SearchBoxBounds::max_violation` in-box fast path).
- `db08b267` Specialized `fd_vina_mc_chunk_warp_opt00_f32` (`K3a`, same ABI as `fd_vina_mc_chunk_warp_f32`; all 42 legacy entries retained). PTX `a7c479bc1ee530ebe5ff09ae6982b5ba825e6661fec7ed8cff1b9b4449c6f15b`, source `c28120e1aaf1403f62c9efd2be5a0f4f0a0a4ca90e4ef4b33a56ffb3453b90b4`, `sm_75` PTX ISA 7.0.
- `24b86a5f` `ContinuousResident` cross-wave refill, pinned async H2D setup, zero-sync `init_chains_with_specs_async`, bucketed cross-grid reusable workspace pool (`min_by_key` under slot pressure, `max_by_key` under byte pressure), deferred `pending_drop`, `ChunkEvents` recycling, P3b skip `cur_*` D2H on suffix chunks, dropped duplicate `.canonicalize()`.
- `03dfa597` `McChunkMode::Warp4Opt00` host dispatch hook (`ordered_pairs && !steric && !exchange && Opt00Bfgs && Vina`).
- `622e033d` Historically used `apply_pose_fast` during candidate selection and exact `apply_pose` for final stored modes (eliminates a 1-in-10,000 midpoint rounding flip observed on `CHEMBL5016184` rank 2 atom 0 `z`: `6.1622` vs `6.1623`). Current `resident_pose_geometry` uses exact `apply_pose` before feasibility and RMSD selection as well.
- `0d7ccb2f` Update `bundle_entries_match_the_bundle_manifest` expected entry count `42 → 43`.
- `b410a73b` Update `THIRD_PARTY_NOTICES` and `docs/third-party-notices.md` PTX SHA-256 `4d26f615… → a7c479bc…`.
- `33d4f19f` Detach `PendingMcChunk::end` weak handle before `drop(pending)` in `finish_chunk_reusing` to eliminate redundant `cuEventSynchronize` (`event_syncs: 1 → 0`).

### `K3a` `ptxas -v` diagnostics and rejected kernel probes

| Target | Entry | Regs (blks/SM) | Stack frame | Entry spill st / ld | Eval spill st / ld | `ptxas` ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `sm_75` | `warp_f32` (baseline `4d26f615`) | 128 (4) | 1256 B | 948 / 1036 B | 40 / 16 B | 5549 |
| `sm_75` | `warp_opt00_f32` (`K3a`, `a7c479bc`) | 128 (4) | **552 B (−56%)** | **488 / 1160 B (−49% st)** | **4 / 0 B** | **1329** |
| `sm_120` | `warp_f32` (baseline `4d26f615`) | 128 (4) | 1528 B | 1180 / 1412 B | 36 / 12 B | 1803 |
| `sm_120` | `warp_opt00_f32` (`K3a`, `a7c479bc`) | 128 (4) | **624 B (−59%)** | **528 / 1280 B (−55% st)** | 68 / 56 B | **534** |

Rejected on live `sm_120` GPU A/B (all 0/1,000 diff, not merged):
- `C1` (`fns.b32` + 2× unrolled `ordered_add` + `ld.global.nc.f32` + `r2 >= 64.0` early-out in `warp_f32`): **+11.6%** `cuda_kernel_ms_total` (`148.5 → 165.7 s`).
- `K3b` (dropped uniform pointer/weight hoisting in `eval_opt00_bounded`): **+10.0% to +12.5%** wall (`+11.3% to +19.5%` kernel) despite lower static spills.
- `K3c` (`K3a` + `launch_bounds(128, 5)`, 96 regs / 5 blks/SM): **−3.0%** (`ov8`, `45.81 vs 47.21/s`) and **−9.6%** (16 slots) from extra spills (`104/124 B`).
- `K4_typed` (`ptx_asm!` typed `LDS`/`STS` + SoA + `LDG.NC`, `LD.E/ST.E 274/56 → 23/0`): **−3.3%** (`ov8`, `46.41 vs 47.93/s`) and **−5.2%** (16 slots) due to `eval` spills rising `68/56 → 108/164 B`.

*(Untested follow-up noted: `K3a` with `launch_bounds(128, 3)`, 168 regs / 3 blks/SM.)*

### Measured end-to-end throughput and parity (`0d7ccb2f`, warm `CUDA_CACHE_PATH`)

| Run | Readback diff | `wall_ms` (A → B) | Tasks/s (A → B) | Paired delta (CI95) | Wins | Peak RSS (A → B) | Peak VRAM (A → B) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10-pair 1k ABBA — Stock flags | **0 / 20,000** | 29,438.3 → **24,136.5** | 33.97 → **41.43** | **+21.96%** `[+19.99%, +22.89%]` *(internal +22.21%)* | **10/10** | 190.8 → 305.1 MiB | 884 → 3,224 MiB |
| 10-pair 1k ABBA — `--reuse-workspaces --verify-overlap 8` | **0 / 20,000** | 29,551.9 → **21,810.6** | 33.84 → **45.85** | **+35.25%** `[+34.67%, +38.30%]` *(internal +35.58%)* | **10/10** | 190.1 → **212.8 MiB** | 884 → **1,029 MiB** |
| 10k confirmation — `--reuse-workspaces --verify-overlap 8` vs `ce142677` | **0 / 10,000** *(incl. `CHEMBL5016184`)* | 279,136.2 → **210,073.6** *(tot 209,862.1)* | 35.82 → **47.60** *(int 47.65)* | **+33.0%** *(single 10k pair)* | — | **245.0 MiB** | **1,168 MiB** |
| 1k SIGKILL recovery — `--reuse-workspaces --verify-overlap 8` | **0 / 1,000** vs clean | killed at 122 commits, resumed | — | `unique_commits=1000`, `max_dup=1`, `verified_tasks_reused=122`, drained | — | — | — |
| 1k smoke (`33d4f19f`) — `--reuse-workspaces --verify-overlap 8` | **0 / 1,000** | **21,378.2** *(tot 21,187.9)* | **46.78** *(int 47.20)* | — | — | — | — |

Stage deltas (10-pair 1k ABBA, `--reuse-workspaces --verify-overlap 8`):
`resident_tail` **−97.72%** (`15,197.6 → 345.4 ms`), `resident_stream_sync` **−99.98%** (`20,030.6 → 3.1 ms`), `resident_finalize` **−83.24%**, `resident_candidate_selection` **−37.38%** `[−43.12%, −33.45%]`, `resident_workspace` **−35.87%** (`247.5 → 171.8 ms`), `resident_setup` **−25.70%**, `artifact_format` **−18.74%**, `resident_snapshot_decode` **−14.45%** `[−22.07%, −8.43%]`, `cuda_kernel_ms_total` **−1.97%** `[−3.76%, −1.05%]` (at 24 slots; stock 16 slots **−12.94%** `[−14.75%, −10.43%]`). At 10k: `9,956 / 10,000` (**99.56%**) workspace reuses, `ws_drop = 2.3 ms`. Note: stock mode without `--reuse-workspaces` buffers up to 2 GiB (quarter of 8 GiB budget) of deferred `pending_drop` workspaces before flush, raising peak VRAM to 3,224 MiB vs 1,029 MiB with `--reuse-workspaces --verify-overlap 8`. This is a single-GPU qualification up to 10,000 tasks, not a 100,000-task or multi-GPU qualification.

### Verification summary (`0d7ccb2f` + `b410a73b` + `33d4f19f`)

- `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets --locked --offline -- -D warnings`, `cargo build --release --locked --offline -p fd-cli`, `status`, `--help`: **pass**
- `cargo test --workspace --locked --offline` (`0d7ccb2f`): **1,354 passed, 0 failed, 109 ignored**
- `fd009_optimizer_bench` and `search_policy_bench`: **pass**
- `tools/tests`: **338 passed, 0 failed, 85 skipped**
- `benchmarks/tests` (`33d4f19f`, after `b410a73b` notice update): **834 passed, 0 failed, 119 skipped** (`test_release_notices.py` 4/4)
- `fd-cli` live GPU (`dock_real_pdb`, `screen_cli`, `0d7ccb2f`): **25 passed, 0 failed** (`11/11 + 14/14`)
- `fd-cuda` live GPU (`--include-ignored --test-threads=1`, `33d4f19f` / `9b9b9f76` source): **157 passed, 0 failed** plus all **24** `fd-cuda` integration binaries passed

## Controlled execution sweeps (2026-12-27)

`benchmarks/empirical_scoring/scale_wave.py FD LOCAL READER NEW 256 --multi --multi-overlap`
keeps the 1024 × 15 × 128 ordered OPT00 workload, 9 modes computed and 3
stored. Compare `--device-budget-mib 4096|8192|16384`, `--streams 16|32`
or `--verify-overlap 4|8|16|24` one axis at a time against the default
**benchmark** control (8192 MiB, 32 explicit streams, 32 in-flight, overlap 16).
This is different from the CLI's default scheduling budget of 4096 MiB.
`--width-series --max-inflight 4|8|16|32` forms a separate control cohort:
no explicit stream count (default limit 16), fixed overlap 2. The stock
explicit 32-stream argument cannot be used at narrower widths. Compare only
to the width-series 32 control. The independent reader and source proof
remain mandatory. These cold probes are neither matched ABBA evidence nor
proof of warm-resident throughput. No production defaults change.

Historical six-hour validation: `58cd8dc2` CLI with `39d3e84c` runner,
`data/local/wave-20261226T142448Z/Overlap2-soak-6h1-report`, RTX PRO 6000
Blackwell Max-Q. 100k distinct tasks, four receptors, 1024 × **160** × 128,
23,381.971 s, 2,049,134,152,920 evaluations, 300k poses, 0 task failures,
559,545,061 failed local solves. 200k input checks; 4 grid misses, 0 evictions.
VRAM decile medians 854–856 MiB (sampled max 896 MiB); RSS medians 353.88,
392.28, 429.61, 466.00, 504.32, 535.20, 317.29, 204.92, 244.86, 301.82 MiB,
sampled peak 763.13 MiB. Device-wide median utilization 100% on shared
hardware is not process occupancy. The duration and result audit passed;
no per-wave lease evidence, no leak conclusion and no comparison to the
15-step throughput gate. Not a qualification of the current checkout.

Current-code one-hour lane, `soak-main-1h1` (`57464d0f`, clean tracked
build and stock bundled PTX): 100,000 distinct tasks, four receptors,
ordered OPT00 **1,024 × 24 × 128**, 3,804.488 s, **26.285 tasks/s**
(38.045 amortized ms/task), 318,736,783,048 reported evaluations and
300,000 published poses. No task failures, cancellations or reported OOM
recoveries; two input checks per task, four grid misses, 344 row groups,
and a verified final drain and DB. Only 101,243,596 of 102,400,000 requested
chains completed, with 131,214,043 failed local solves. Sampled per-process
VRAM decile medians 744–756 MiB and peak 860 MiB; RSS decile medians rose
350.93 → 514.61 MiB, with a sampled peak of 547.88 MiB and a GNU time
peak of 620.46 MiB at an unrecorded point in the run. Whole shared GPU
median 83,281 MiB is not process memory. This passes the duration and output audit
on one Blackwell; it is neither a 15-proposal rate, a leak-freedom claim,
a per-wave lease/wait qualification, physical OOM recovery, nor multi-GPU
coverage. Local receipt `soak-main-proof1` / `soak-main-report1`.
The 15-vs-24 proposal accounting replay (`soak-effort-bridge1`) ties both
Parquet digests to the identical roster and checks all 100,000 ids for the
same input records, seeds, and initialized chain counts. The 24-proposal run
records more evaluations on every task: 114,269,331,873 additional calls
(55.89%) and 911,192,364 additional proposals overall. This is not a
trajectory-prefix check or a matched-effort speed comparison.

The predeclared `aa10-jg-live2` 10k A/A check ran the same private
`joint_guard` binary with the same 15-proposal workload twice: **49.322 vs
48.551 tasks/s** (20.275 vs 20.597 amortized ms/task). Both verified the same
30,000 poses and 20,447,882,825 evaluations. The second run was 1.56% lower,
beyond the predeclared 1% gate; two other compute contexts were present
before and after. This single pair shows timing variation in this shared
setting, not a variance bound or performance regression. No 100k expansion
on the strength of this repeat. The preceding A/A launch failed before CUDA
because of a harness filename error; its failure record was retained.

## Measured controls, 2026-12-27

`data/local/qual-ce142677-20261227T1703/scale1-*`, detached `ce142677`,
four mixed receptors. All rows use the same per-ID effort and output controls
as the historical comparison; ABBA is only for 1k. Units are tasks/s.

| Tasks | Pairs | Inline | Overlap | Paired gain |
|---:|---:|---:|---:|---:|
| 1,000 | 10 | 27.01 | 33.86 | +25.06% [23.11,26.85] |
| 10,000 | 1 | 28.52 | 35.80 | +25.52% |
| 100,000 | 1 | 28.15 | 33.88 | +20.32% |

100k: 204,467,451,175 evaluations; 3,551.805 vs 2,951.933 s. Overlap
had 0 failed/cancelled tasks, peak process VRAM 896 MiB, RSS 607.71 MiB,
4 grid misses and 0 evictions. **Below both 36.05/s historical and 40/s
requested**, not a paired cross-revision regression estimate. Cumulative
profile: 100,000 fresh workspace attempts, 0 rebinds, 34.61 s fresh,
499.06 s candidate selection, 1,802.23 s waiting for snapshots. Stages can
overlap. `axes-ce1` passed 11 individual 512-task controls but none enabled
reuse. Use the separate `--reuse-workspaces` or `--dynamic-slots` switches
on `scale_wave.py`, not both. Compare to a same-binary stock run, never infer
a speedup from a single width or budget measurement.

`data/local/wave-20261226T142448Z/Journal1-soak-1h1-report` compared
`e55e98b9` to `58cd8dc2` on the 24-step workload: per-ID signatures equal,
4,377.016 s vs 4,064.968 s. GNU time peak RSS delta −207.94 MiB, last decile
median delta −193.26 MiB. One pair only; this is a live memory reduction,
not a throughput improvement, a leak test or constant memory proof.

## Follow-up (2026-12-28)

- Original `7ff794cc` mixed 100k rerun: 27.96 → 35.30 tasks/s, 3,576.275 →
  2,832.874 s, same 204,467,451,175 evaluations. One pair, below 40/s.
- `23e34bea` with `94735e76` harness, `switch-results1`: 256-task pilot then
  ten 1k pairs per switch. Reuse 34.70 → 35.06/s, +0.97% [0.72,1.13],
  median process VRAM 884 → 958 MiB. Dynamic slots 34.04 → 33.92/s,
  −0.40% [−1.62,+0.71]. `switch-scale1` reuse at 10k reversed direction:
  35.743 → 34.587/s, peak process VRAM 896 → 974 MiB. One pair, 30k poses,
  20,447,882,825 evaluations each; comparison passed but the nonpositive
  speed gate stopped the 100k arm (exit 3). Do not change defaults.
- `314c38f1` `qual-314c38f1-20261227/soak{1,6}h-2-report`: each 100k,
  0 failures/cancellations, pipeline drained and credits returned. 24 steps:
  4,349.382 s, 318,736,783,048 evaluations, 603.50 MiB peak RSS. 160 steps:
  23,233.558 s, 2,049,134,152,920 evaluations, 613.25 MiB peak RSS. Duration
  passes, lease/wait qualification false; this binary predates the ready-count fix.
- `23e34bea` `waves3-cpu` and `waves3-cuda`: 1,024 tasks each, clean,
  SIGKILL resume and EFBIG recovery, `--require-drain --require-wave-history`,
  3 live observations per run plus exit. 7/174 reused, 7/18 retries, nine
  rejection checks each, finalized resume idempotent, per-ID signatures and
  logical order equal. These snapshots are not independent long-soak proof.

## What is known

- [Speed27](implementation-backlog.md#speed27-isolate-recovery-cost): same 512 ChEMBL tasks, 3PTB box, seed 42, 1024 chains × 15 proposals, 128 local evaluations, 32 streams / 32 inflight, 8 GiB budget, 9 requested modes, Top-3 DB. Grouping search observations and checkpoint flushes raised journaled throughput 15.28 → 17.71/s. Search still took about 19.8 s of 28.9 s. Without a journal an earlier pair measured 23.78/s. Even **zero** non-search cost at that search time would yield only ~25.9/s. Reaching 60/s requires at least 2.32× faster search, plus host improvements. This is a bound for that sample, not a hardware limit.
- A 256-task no-journal pilot reordered each 32-row input window by decreasing atoms × (6 + torsions). FIFO/heavy/heavy/FIFO wall 28.018/28.469/29.156/27.553 s. All stored poses, scores and effort matched. No gain, and the device was slower than in the earlier experiments. Do not adopt sorting. Local `data/local/speed27/order.py`.
- `screen::drive_loop` admits bounded work; `PreparedDock::search_pooled_resident_groups` initializes a whole wave, then interleaves chunks, drains them, and finalizes before returning. Within-wave concurrency already exists. `--dynamic-slots` is not continuous cross-wave refill. Workspace initialization and ligand rebinding currently use synchronous uploads. A blocking API or a slow task does **not** prove device idle time.
- Ordered endpoint fan-in is a hypothesis: 512 packed rows, 4,268 tiles of up to 32 pairs, maximum repeated A index per tile median 15 vs B median 2 **before** zero-gradient masking (`data/local/speed27/tiles.rs`). Prior [standalone BFGS timing](../benchmarks/results/vina127_reference/DENSE_BFGS.md) is not a resident breakdown. The pre-Speed31 resident warp limit was 255 registers and two blocks/SM. Speed31 and the A4 candidate report 128 registers and a four-block ceiling on the tested device, not measured occupancy.

## Order of work and stop conditions

1. **Measure the host schedule before changing it.** Under `screen --profile-stages`, accumulate per-owner wall intervals: plan (metadata and wave layout), setup (workspace construction, initialization and uploads), submit (enqueue), wait/snapshot (readiness scan, finish, synchronization and host reconstruction), candidate work, finalize (merge/clustering and release). Track the interval after the last slot starts draining with no possible refill and the gap between successive waves. Treat tail and gap as diagnostic, not additive. Settle all live work even on errors. No diagnostic is part of request identity. Compare profile-on/off for perturbation.
2. **Remove avoidable driver work.** Reuse device metadata from the owning grid where identity is established. Trial a single completion barrier per chunk: preserve stream synchronization and allocation lease retirement, stale generation checks, event timing, abort, pending-drop guard and poisoned-state handling. Never remove both waits. Avoid recycling an event while an old weak handle can reference a new generation. Measure each change; do not infer GPU speedup from call counts.
3. **Measure real GPU gaps.** Capture a CUDA timeline on an authorized host with Nsight Systems when available: per-stream kernels, copies, event waits, CPU submissions, first/last kernel boundaries, utilization, SM clocks, power and temperature. Compute idle intervals as gaps in the union of device intervals for this process. Device-wide utilization can include other processes. `nvidia-smi` samples and summed CUDA events cannot establish that timeline. Do not claim measured GPU idle from host wait, pending count or the residual in `stage_timing_ms`.
4. **Asynchronous initialization experiment, isolated first.** Reuse workspace-owned pinned upload buffers only while idle; charge both counts and bytes. Enqueue state and pose uploads before the first kernel on the same stream. Keep host/device leases through completion, with explicit dependency on grid/descriptor readiness. If any producer remains on the legacy stream, do not flip global stream flags. Do not use nonblocking streams without an audited dependency graph. Benchmark setup alone before implementing continuous refill.
5. **Continuous refill only if stalls justify it.** Extend the existing owner-thread scheduler, not a second scheduler. Per slot: reserved → inputs ready → uploading → searching → snapshot ready → CPU selection → publication → released. At most one outstanding chunk per workspace; query ready slots once then wait on the oldest. Refill only settled slots from a bounded compatible queue. Never evict a live grid. Keep launch and output credits, fairness at EOF, task IDs, RNG, evaluation counters, retries and original summary order. Device OOM splitting only at the existing proven prelaunch boundary. No implicit CPU fallback. If tail gaps are small, stop here.
6. **Kernel branch.** In an isolated Rust PTX build, sample coordinate transforms, grid, pair evaluation, ordered endpoint accumulation and chart projection separately. Verify instrumentation perturbation. If endpoint accumulation is substantial, test warp-private shared XYZ (384 bytes per warp), preserving A then B and ascending contributing lane order including partial tiles. Check synchronization at every reuse, registers, local memory and active blocks. No speculative scoring, fast math, cap reductions or unreviewed PTX replacement. Reject regressions on flexible molecules.
7. **Independent host branch.** Only group ready DB commits after their checkpoint spans are synced. Flush the whole group before progress, credit return or acknowledgement. Retain durable intent before work. Verify valid-prefix/torn-tail recovery and fail closed on corruption. Do not change journal format or durability just to reach a throughput target.

## Speed28 first observations (not a throughput claim)

Implemented opt-in host stage timings in `dock.rs` and `screen.rs`, plus grid-owned device metadata instead of repeated CUDA enumeration. Keys and overlap rules: [CLI contract](cli-and-artifacts.md#resident-gpu-profiling). Each nonempty group and all its tasks must agree on device ordinal. The driver remains authoritative for runtime failure. No change to the scientific request or PTX.

The first frozen profile build `c9389af22dac198ba04c6257b3d2e63a47049df788298d1beb252b66182b4f45` used the first 256 ChEMBL rows with the Speed27 protocol. After 64 warm-up tasks, profile off/on/on/off external wall was 28.924/28.129/27.978/27.673 s. No clear profiling penalty in two pairs. All four and a separate journaled run matched the same normalized task-ID/artifact/effort digest and 523,194,362 evaluations. Host seconds, not CUDA kernel busy time:

| Run | Wall | Setup | Submit | Wait + snapshot | Candidates | Finalize | Between calls | Tail (overlapping) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| on1 | 28.129 | 5.693 | .022 | 19.618 | .996 | .049 | .610 | 13.468 |
| on2 | 27.978 | 5.495 | .020 | 19.786 | .988 | .047 | .544 | 13.446 |
| journal | 32.236 | 5.960 | .020 | 20.052 | .994 | .052 | 3.522 | 12.098 |

At 250 ms sampling, device-wide median utilization was 100%, median SM clocks 2220–2295 MHz and median temperature 78–87 °C across these processes. No Nsight Systems/Compute executable was available. Per-process GPU idle time and achieved occupancy remain unknown. Setup and tail warrant investigation; enqueue time is small. Do not compare this run directly to Speed27 under different system load. Scripts and local traces: `data/local/speed28/{test.py,report.py,probe-times,*.csv}`.

### Implemented barriers and remaining limits

- A settled workspace has no live DMA. The initialization trial borrows the existing seven pinned snapshot arrays (five for rigid ligands) for H2D on **that workspace's stream**. State, current pose and best pose use distinct source leases. One stream barrier releases them before the first D2H. No extra pinned allocation, no change to `cuStreamCreate` flags. An upload failure clears active chains, drains and poisons the workspace. Descriptor uploads on creation/rebind remain synchronous. This is batched asynchronous copy submission, **not** overlapping separate waves or concurrent CPU preparation.
- The normal chunk completion path waits on the owning stream once. The last recorded snapshot event is kept for polling and timing; the stream wait covers it and retires memory leases. Pending-handle drop, abort, stream-drain failure handling, workspace generation and owner thread remain authoritative. Tests count zero explicit event waits and one stream wait for a successful observed steric chunk. An initial regression check expected the previous event wait and was updated to assert the new count, not to skip accounting.
- The isolated completion change (`single`, SHA `57b14927ca379000018424060970c5b8444b486915d14e92e744f1c505f45b36`) had no established performance gain: probe/single/single/probe wall 28.764/28.735/28.779/16.485 s. The last control's setup dropped from 6.423 to 2.179 s and its device-wide utilization P10 from 99% to 33%. All four had identical artifact and effort digests. Keep all samples; do not infer causation from shared-device observations.
- `resident_no_pending` closes a gap only on a successful new submission, measuring the time between host-observed retirement of the last pending handle and the next enqueue start. It is a conservative gap for this loop's MC submissions, not an engine-wide or device-wide idle metric. Initialization and inter-call work can fall inside it. `resident_tail` starts at first permanent vacancy after staging is exhausted, **not** at zero occupancy.

### Async initialization result

`pinned` SHA `4a8f3e2230810de30b543a00af071cdff6452b60f972a86b1ee5a84c6c2210b6` vs `single` on 256 tasks without a journal. Pinned/single/single/pinned wall 10.784/10.737/11.108/10.903 s. Aggregate 23.43 → 23.61 tasks/s (+0.73%); opposite signs in the two comparisons, **no established speedup**. Keep the same-stream and pinned-lease boundaries as preparation for future overlap, not evidence of overlap. Wrapper tests counted five/seven asynchronous initialization copies and zero synchronous initialization copies with identical warp snapshots. All four runs had the same Top-3 artifacts and effort as the baseline. Five live MC and twelve single-GPU CLI screen tests passed. Workspace CPU suite: 1,144 passed, 100 ignored, fmt and strict Clippy clean. No multi-GPU claim.

### Setup split and host gaps

A later instrumented build (`detail` SHA `4392eb3687139dfc59a87e7b45f1af15bfa080c81d99fc8d42fee3db029faf3a`) ran the same 256 rows in a different load regime (median 2317 MHz). It includes the single wait and pinned initialization trial. No journal. The four runs produced identical artifact/effort digests. Compare **within this table**; the drop from 28 s to 11 s across experiments is not evidence for a code speedup.

| Workspace reuse | Wall s | Setup ms | Workspace ms | Init ms | No pending ms | Tail ms |
|---|---:|---:|---:|---:|---:|---:|
| off | 10.737 | 83.62 | 48.39 | 9.29 | 675 | 6441 |
| 202 hits | 10.687 | 55.65 | 14.92 | 10.45 | 617 | 6419 |
| 202 hits | 10.738 | 55.32 | 14.77 | 10.37 | 639 | 6444 |
| off | 10.842 | 98.65 | 59.87 | 11.23 | 780 | 6449 |

Reuse reduced workspace construction time but aggregate throughput changed by only +0.72%. Keep it optional. In the non-reuse rows, no-pending spans account for 6.3–7.2% of wall. The much larger tail still has outstanding work and may be saturated. Test existing bounded dynamic refills before attempting a cross-wave scheduler rewrite.

### Bounded slot refill (not continuous cross-wave scheduling)

`detail`, same 256 tasks and 32 streams, after a 64-row warm-up. Order FIFO32/FIFO64/dynamic64/dynamic64/FIFO64/FIFO32, then one journaled FIFO32. All seven runs matched the stored artifact and effort digest, 523,194,362 evaluations each. Rates use total tasks / total external wall per arm.

| Policy / inflight | Mean wall s | Tasks/s | No pending / wall | Peak estimated workspace MiB |
|---|---:|---:|---:|---:|
| FIFO 32 | 10.758 | 23.80 | 6.27% | 77.6 |
| FIFO 64 | 10.933 | 23.42 | 6.04% | 76.4 |
| Dynamic 64 | 10.707 | 23.91 | 5.73% | 153.5 |
| FIFO 32 + journal (one run) | 15.142 | 16.91 | 28.92% | 78.7 |

Dynamic refilled 122 slots per run. Mean overlapping tail fell from 6.52 to 4.38 s vs FIFO32, but throughput rose only 0.47% with nearly twice the estimated workspace. Keep dynamic opt-in. The single journal sample had 4.26 s between calls; do not generalize the plain DB gap to recovery-enabled workloads. Prioritize kernel profiling for plain DB and safe ready-commit grouping for journaled DB. Local `data/local/speed28/refill-times`.

### Final recovery check

The fd-cuda suite including ignored tests and 11 live `dock_real_pdb` tests passed. On the separate Speed21 recovery fixture the `detail` binary was killed after 128 durable tasks, reused those 128 and ran 384 more. All 512 finished with credits released, and finalized replay preserved the DB digest. The first checker invocation looked in the wrong directory; rerunning `data/local/speed21/check 3 ../speed27/detail-restart 512` on the unchanged output verified 512 unique IDs and exact Top-3 PDBQT, SDF, scores and effort against the uninterrupted reference. No additional docking was needed.

## Speed29: shared-memory gradient staging — rejected

The existing warp path already keeps coordinates and atom gradients in shared memory for up to 64 atoms. This experiment additionally staged each lane's pair gradient once in 96 floats per warp, then had each endpoint owner read contributions in ascending lane order, A before B, instead of using shuffles. Isolated PTX `4ad87f869ea0965f3ed1376bb8fc5c616183c5912bbfcb6589850ac957873685`; no product change. Launch-layout test and eight live CR07 tests passed.

Same 256 ChEMBL tasks, no journal, 32 streams, after an eight-task smoke run. Control/staged/staged/control wall 10.7349/11.6349/11.6347/10.7347 s, **23.85 → 22.00 tasks/s (−7.74%)**. Search grew from 9.63 to 10.51 s. Every run matched the Top-3 artifacts and full effort, 523,194,362 evaluations. For 28 atoms and four warps, dynamic shared bytes/block rose 4,480 → 6,016 and driver-reported local bytes/thread 1,320 → 1,408; 255 registers/thread and two theoretical blocks/SM were unchanged. These attributes do not establish the cause of the slowdown. Keep the existing shuffle path. Local `data/local/speed29/{shared-summary,check.sh,run.py,attr.py}`.

## Speed29: resident evaluator cycle breakdown

The first two isolated traces failed on eight-task smoke runs with CUDA error 700; root cause unresolved. A third trace used a per-chain eight-float prefix, synchronized readback of strided rows and `clock64` inside the ordered MC BFGS evaluator. This is **not** product PTX. SHA-256 `a4ddcd53cb3f23b339af12b7999121e18ebfdc9d8ce0729355edac88685f893f`. Same 256-row setup, eight-task smoke first. Control/trace/trace/control wall 10.7852/16.4092/16.3996/10.7362 s. Every run matched the baseline artifact and effort digest. Each trace covered all 523,194,362 evaluations in 768 chunk snapshots; 173,718,518 reached the end of gradient projection. This does not count accepted MC moves.

| Group, run 1 | Coordinates | Grid | Pair loop excluding accumulation | Ordered accumulation | Reduction | Projection |
|---|---:|---:|---:|---:|---:|---:|
| All | 23.99% | 8.70% | 29.64% | 29.02% | 1.66% | 6.98% |
| 0–64 pairs | 38.97% | 14.67% | 17.87% | 13.48% | 3.78% | 11.23% |
| 65–192 | 29.51% | 10.38% | 25.83% | 23.20% | 2.45% | 8.63% |
| 193+ | 21.60% | 7.89% | 31.38% | 31.53% | 1.32% | 6.28% |

These are sums of instrumented warp elapsed cycles **within the evaluator**, including stalls. Run 2 overall shares differed by at most 0.01 percentage point. Reproducibility does not eliminate bias: tracing increased wall by 52.45%, local bytes/thread from 1,320 to 1,432 and added synchronous readback after each chunk, distorting overlap. Do not infer wall savings or uninstrumented GPU utilization. Prioritize the pair loop on high-pair inputs, verify the frequency of entirely inactive tiles before proposing a uniform skip of both ordered endpoint passes, and time changes without counters against unchanged output and work. Local `data/local/speed29/{trace3-summary,analyze.py,tr1.cycles.csv,tr2.cycles.csv}`.

## Speed30: exact-zero tile skip — rejected

A separate diagnostic on the same 256 ChEMBL rows counted 523,194,362 evaluations, 128,029,706,429 pair visits and 4,248,528,233 tiles (including partial tiles). Only 162,257,922 tiles (3.8192%) had no nonzero gradient contribution, even though 39.465% of individual pair visits had zero contribution. Empty tile rates by pair count: 1–64: 0.1688%, 65–192: 2.0370%, 193+: 4.2914%. Diagnostic PTX `28ee7ded804de615e6bfa6b4f76c2bb24028208c30a37d8121e760c0fd35e465`. Do not use the instrumented wall for comparison.

The uninstrumented candidate added one uniform warp vote per tile, skipping only the two endpoint accumulations for all-sentinel tiles. It retained energy and error checks. Control/skip/skip/control wall 25.1239/25.3270/25.5319/25.4780 s, throughput 10.118 → 10.067/s (−0.51%); neither pair improved. All eight CR07 tests passed; all measured outputs and effort matched. PTX `7887722c2e14afbda4c6d74eeb2894b155fe6a6553c448db5fa3f74c3be14aac`. No production changes. Local evidence `data/local/speed30/{counts.counts.csv,skip-summary,report.py}`.

### Vina Gaussian range specialization — rejected

Removed the upper exponent clamp and NaN fallback only for the two nonpositive Gaussian arguments. Control/candidate/candidate/control wall 10.7356/10.7347/10.7372/10.7332 s; 23.849 → 23.845 tasks/s (−0.014%). The two pair differences had opposite signs. All eight CR07 tests and the stored artifact/effort comparisons passed. No measurable gain and no adoption. PTX `f94f968a7d825a2d67baa77da6a863c48dbd226dfe06d944636b6ab301ffe9d7`; local `data/local/speed30/math-summary`. Compare only to its own paired control, not the slower skip experiment.

### Rigid transform and grid loop fusion — not adopted

Each lane interpolated from its own transformed coordinate, retaining the store for subsequent pairs and the barrier before cross-lane reads. Control/fused/fused/control wall 10.7849/10.7329/10.7284/10.7798 s: 23.743 → 23.857 tasks/s (+0.48%). Both pairs favored fusion but mean search time fell by only 16 ms per 256 tasks. Resident local bytes/thread increased from 1,320 to 1,328; theoretical blocks/SM remained two. Eight CR07 tests passed. PTX `768178ed0ee979343fcab65451369953490e6ec7795227fc4da4549eab78e0b7`, local `data/local/speed30/fuse-summary`. The small result does not justify changing the production bundle. Across all three Speed30 experiments, 12 timed runs of the same 256 tasks each matched Top-3 artifacts and effort (523,194,362 evaluations per run), not 3,072 distinct compounds or a redocking accuracy study.

## Speed31: structural residency experiment

Goal: test hypotheses capable of at least 20% end-to-end throughput improvement at fixed work, not another sub-percent tuning sweep. At 128 threads/block, the current driver reports 2 blocks/SM. The earlier [CR08](../benchmarks/cr08_rust_vs_cpp_report.md) small launch lost speed with a 128-register cap; it could not exercise the extra residency of a multi-stream screen. Compare each variant to its own frozen control on the Speed30 cohort, warming both before ABBA. Check ordered tail/replay and CPU endpoints first. Preserve 32 streams, seeds, work and digest. Only expand to larger/flexible inputs and full GPU qualification for a substantial gain that survives both directions. Changes below are isolated in `data/local/speed31`, not a product ABI.

1. Test `(256,2)` launch bounds, with 128 actual threads/block. The driver reports 128 vs 255 registers/thread, 1,840 vs 1,320 local bytes/thread and a 4 vs 2 block ceiling. Neither realized occupancy nor spill traffic was measured. The first 32-task warm-up failed at output because the receipt parser rejected `.minnctapersm 2`; retain that failure and explicitly fingerprint this directive in the isolated host before retrying.
2. Isolate code size/dispatch effects with an ordered Vina OPT00-only Warp4 build. Restrict the warp entry to 128 threads and reject other warp requests in the host driver. Do not silently redirect OPT01, atomic or Vinardo work. Test an intermediate `(128,3)` bound to distinguish local-memory cost from potential parallelism. A production version would need a distinct validated entry while preserving the general one.
3. If residency gains do not translate to wall gains, stop pursuing register caps. Investigate access patterns or smaller solver state with an independent causal measurement before implementing a large kernel split. A changed optimizer or fewer evaluations is a separate scientific experiment.

### Speed31 initial result: launch bounds advance to validation

After the receipt fix, `(256,2)` passed the ordered endpoint/replay test. Separate 32-task warm-ups, then 256 tasks per timed run: control/bounds/bounds/control 11.1971/8.0830/7.9362/11.2213 s. Aggregate 22.84 → 31.96 tasks/s (+39.95%; individual pairs +38.53%, +41.39%). Mean search 9.680 → 6.731 s. All four runs matched the Speed30 digest, 523,194,362 evaluations/run. PTX `f6e459a2db1c19984e08a8ca28180faa7fcf72d6c7d516c8a7aad3701744cddf`, frozen executable `0abfbf48a75ed2b9b258a17c2a24df886fd8877db1398cf26c2bebb8d4698698`. Evidence: `data/local/speed31/bounds-summary`. Not yet a production change. Next: CR06/07, 44 flexible file inputs and 1,024 ChEMBL library rows with fresh paired controls. The general warp entry also serves other block sizes and optimizers: the ordered result does not qualify those paths.

The isolated Warp4-only specialization without minimum residency reached 168 registers/thread, 1,264 local bytes and a 3-block ceiling. Wall 11.0440/8.5140/8.2802/10.7872 s, 23.45 → 30.49/s (+29.99%); ordered endpoint/replay and all four workload digests matched. PTX `e8f71172df9bbd81f06f986bd93d7ae03410821ffecaf845216d8836364e6318`. Also test the combination `(128,4)` to see whether specialization helps at the same theoretical block ceiling as the general `(256,2)` entry. Do not add the independently measured gains.

The specialized `(128,3)` build had the same 168 registers, 1,264 local bytes and 3-block ceiling as specialization alone. ABBA 10.8390/8.2809/8.2320/10.8907 s, 23.56 → 31.01/s (+31.59% versus its own control). Ordered endpoint/replay and digest checks passed. PTX `07511ccc9a391e075f2e837a9278e7e01e431fcf04467d9670d6991f8cadeb54`. These separate comparisons do not establish an incremental benefit over specialization alone. The strict `.minnctapersm` fingerprint parser passed all four interface tests with both the existing bundle and the isolated `(256,2)` bundle after restoring missing fixture files in the isolated test copy.

Combined specialization and `(128,4)` yielded 128 registers, 1,416 local bytes/thread and a 4-block ceiling. ABBA 10.7928/7.8812/7.9314/10.7416 s, 23.78 → 32.38/s (+36.19%, both pairs positive); ordered endpoint/replay and all four digests matched. PTX `bf2fcb53e53e31661cfc6058b991d9253242f3e493bc07461ce0e7f08ac27ede`. Mean search 6.751 s versus 6.731 s for general bounds in a separate series. No demonstrated incremental benefit to justify another entry; prioritize general bounds for expansion. See `data/local/speed31/four-abba.json`.

### Speed31: general launch bounds, expanded validation

CR06 2/2 and CR07 8/8 passed. Separate 32-task warm-ups for each binary, followed by control/bounds/bounds/control. Same ordered Vina OPT00 policy, seed 42, 1,024 × 15, cap 128, 32 streams/window, Top-3 result DB without resume. Rates use total completed tasks divided by total external wall for each arm, not the arithmetic mean of rates.

| Inputs | Wall seconds in ABBA order | Control → bounds tasks/s | Change | Mean search seconds | Evaluations/run |
|---|---|---:|---:|---:|---:|
| Flexible 44 (Speed8 files) | 3.8217 / 3.0176 / 2.9678 / 3.8210 | 11.51 → 14.70 | +27.69% | 3.270 → 2.455 | 89,354,819 |
| ChEMBL 35 first 1,024 (Speed22 pack) | 42.4515 / 32.1411 / 32.4869 / 42.0047 | 24.25 → 31.69 | +30.68% | 39.137 → 29.337 | 2,090,955,893 |

All eight timed batches completed and drained, with matching task IDs, stored Top-3 SDF/PDBQT/TSV and effort within each cohort. ChEMBL pair gains +32.08% and +29.30%. This is a throughput comparison, not independent pose accuracy or evidence about other GPUs. Evidence `data/local/speed31/{expand-summary,flex-abba.json,chem-abba.json}`. Next: repeat on the first 10,000 ChEMBL rows; not the separate historical Speed19 10k cohort. No release change until broader regression checks.

### Speed31: first 10,000 ChEMBL 35 rows, paired confirmation

After separate warm-ups, four runs on the same 10,000 distinct rows completed (no resume). Baseline/bounded/bounded/baseline wall 402.8092 / 329.3655 / 309.4101 / 402.6670 s. **24.83 → 31.31 tasks/s (+26.10%)**; pair gains +22.30% and +30.14%. Mean external wall 402.738 → 319.388 s (−20.70%), mean search 378.953 → 294.798 s (−22.21%). Retained the slower candidate run. All four drained and released credits, with 20,423,123,657 evaluations each. Task IDs, best scores, seeds and stored mode counts matched the Speed22 reference. Normalized Top-3 SDF/PDBQT/TSV and effort digest `b8e73d0a45ac7cc3fbdd4d3791b6746451432fd5041fe44fa4119325288e4ec4` matched across runs. This is not an all-poses or trajectory comparison.

Device-wide 250 ms medians, in run order: SM MHz 2317/2047/2017/2317, power W 266.46/290.14/289.56/265.54, temperature °C 86/87/86/86, utilization 100% each. Neither clock nor external load was fixed. Local `data/local/speed31/{ten-summary,ten-abba.json,ten*.csv}`. This is not the older 10k file cohort or a full 100k measurement. Isolated regression with the strict fingerprint parser passed 231 fd-cuda tests (including ignored tests), 11 live dock and 12 live screen tests on one GPU (`data/local/speed31/receipt-regression.log`). The two-device test was explicitly excluded. Candidate source digest `c59feee02a87026cf268c22fd39c905642362f3bf5a6e85f24487d3938f713ec`, manifest SHA-256 `8cc2dbb868a74acadde6fe78f46f22378a58c96d1d108ffe0e8234225f06e052`.

A fresh regeneration matched the tested PTX and manifest byte-for-byte. Integrated the Rust launch bound, generated bundle and strict interface parser. Workspace fmt, Clippy with warnings denied, offline workspace and two example test suites (1,172 passed, 100 ignored combined), release build, `status` and `--help` succeeded. Frozen integrated executable SHA-256 `c5d2e68de4d618297ac3aa0d18c08393c91bcbc85520f380e972bac9bf6d64fe` (`data/local/speed31/integrated`). The 10k timings above used the isolated candidate, not this new executable. See Speed33 for the integrated 100k result.

## Speed32 plan: four follow-ups against the bounded kernel

Use the frozen Speed31 general `(256,2)` binary as the new control, not Speed28. No changes to the ongoing 10k run. Queue GPU work behind its lock. Hold the corpus, workload, order, scoring, evaluation cap, snapshots, result reporting and admission limits fixed. Require identical task-level effort and Top-3 digest before crediting any speed. Use the same warm-up and alternating pairs; do not sum improvements or infer achieved occupancy from launch bounds.

1. Test register ceilings near 96, 104 and 112. Use actual driver attributes, not nominal requests. For the 128-thread launch, 104 and 112 may give the same four-block ceiling as 128 while increasing local memory; prioritize a five-block configuration and record any unsupported/duplicate points.
2. Move only the eight dense BFGS vectors to warp-private shared scratch for a bounded dimension, leaving Hessian and fallback intact. Check dynamic launch geometry, alignment, per-warp isolation and synchronization. This is not another shared-Hessian test.
3. Assess separating MC control from local solves. First map dependencies and price the extra state traffic and launch barriers. A shorter MC chunk still invokes the same solver inside its kernel; do not report that as a kernel split. Require preserved RNG, budget, attempts, failure semantics and snapshot timing before any end-to-end claim.
4. Specialize by shape, starting with ≤32 retained atoms, keeping variable torsion and pair counts, tail-safe warp participation and a checked generic path for larger ligands. Compare on the same eligible rows and quantify population coverage before extrapolating.

### Speed32 isolated implementation notes

- `jit`: `CU_JIT_MAX_REGISTERS` 96/104/112/128 for the entire isolated module, removing the competing warp-entry launch bounds at Rust source level. This is a diagnostic, not a deployable per-kernel policy. Record the requested ceiling outside the receipt; the PTX hash alone does not specify the JIT option. Include 128 to control for module-wide effects and check the effective register count before timing.
- `vectors`: extra `warps × 8 × (6 + torsions) × 4` bytes through 16 torsions, separate from atom storage. Max 24,064 B at eight warps and 64 atoms. Attribute probes model 28 atoms and six torsions, not a measured allocation distribution.
- `split`: four Rust entry points reuse the existing state machine with compile-time phases. Keep initialization/retries together, then enqueue mutate → warp solve → accept for each proposal on the same owner stream, using the pre-existing trial arrays and chunk completion fence. No extra snapshot, no block-reduction substitution. For 1/1/13 steps this means 48 launches rather than three per task. Launch counts from the old host chunk counters would not reflect these device launches. Measure external wall and compare full effort; do not assume a speedup.

- `small`: warp MC selects the one-atom-per-lane reference, rigid transform and interpolation path at ≤32 atoms. Preserve the generic path for larger inputs and unchanged projection, torsion and pair order. Eligible rows in existing controls: 179/256 (365,906,038 of 523,194,362 evaluations), 717/1,024 and 8/44 flexible. Measure the original mixed batch, including the generic path; this is not a small-only speed estimate. All four experiments are isolated under `data/local/speed32/`.

### Speed32 split: small gain, not promoted

Control/split/split/control on 256 rows: 8.1830 / 7.9263 / 7.9749 / 8.1762 s. Pooled 31.30 → 32.20 tasks/s (+2.88%; pairs +3.24%, +2.52%). Mean search 7.059 → 6.837 s. Solver local bytes/thread fell from the combined kernel's 1,840 to 920, but both still used 128 registers/thread and had a four-block ceiling. Local size is not measured spill traffic. The measured gain does not justify maintaining four additional entry points and 48 rather than three launches per task. Interface tests 4/4 and ordered endpoint/replay passed. All four runs matched the Top-3 digest and 523,194,362 evaluations. PTX `a89f5d7939664cd19cbeffcfe2fc4936a0dd17121a374208fc5301dfab38d16f`; local `data/local/speed32/split-abba.json`.

### Speed32 shared BFGS vectors: rejected

Control/vectors/vectors/control on 256 rows: 8.1302 / 8.1786 / 8.3342 / 8.2334 s. Pooled 31.29 → 31.01 tasks/s (−0.90%; pairs −0.59%, −1.21%). Mean search 7.049 → 7.105 s. At 28 atoms and six torsions, dynamic shared storage grew from 4,480 to 6,016 bytes/block and local size from 1,840 to 1,880 bytes/thread. The 128 registers/thread and four-block ceiling did not change. Geometry tests 2/2 and ordered endpoint/replay passed. All four runs matched the stored Top-3 digest and 523,194,362 evaluations. PTX `61d4191203918c1fc4bce3318da694b97b43b72e3f6c31d729c3581596632229`; local `data/local/speed32/vectors-abba.json`. Keep global solver vectors.

### Speed32 small-ligand specialization: rejected for mixed screening

Control/small/small/control on 256 rows: 8.1308 / 8.7821 / 8.8366 / 8.2280 s. Pooled 31.30 → 29.06 tasks/s (−7.15%; pairs −7.42%, −6.89%). Mean search 7.055 → 7.686 s. The specialized path covered 179 rows; this result does not isolate the speed of those rows. Local size increased from 1,840 to 1,952 bytes/thread with unchanged 128 registers and four-block ceiling; causality not established. Ordered endpoint/replay passed and all four runs matched the Top-3 digest and 523,194,362 evaluations. PTX `aec1a0b256224e6f64a410861e6e85dc886b2a30f0c905d69e40024e8658e341`; local `data/local/speed32/small-abba.json`.

### Speed32 module-wide JIT caps: rejected

Each arm used its own Speed31 `(256,2)` control. The isolated JIT build removes the warp launch bounds and applies a module-wide ceiling, so this comparison does not isolate the MC kernel alone. The 128 arm also limits the standalone BFGS kernel, unlike the control. PTX `e6b3e9bf1b0f67e0043a85f07fb70cd38a34a78301e6c8b8be4184829d1b6c23`.

| Observed MC registers/thread | Local B/thread | Block ceiling | Control → JIT tasks/s | Paired changes | Pooled change |
|---:|---:|---:|---:|---:|---:|
| 96 | 1976 | 5 | 31.19 → 29.64 | −4.13%, −5.80% | −4.98% |
| 104 | 1944 | 4 | 31.49 → 30.82 | −2.97%, −1.27% | −2.12% |
| 112 | 1912 | 4 | 31.48 → 29.00 | −3.99%, −11.43% | −7.88% |
| 128 | 1840 | 4 | 30.65 → 30.35 | +1.33%, −3.25% | −0.98% |

All four ordered endpoint/replay tests passed. The extra theoretical block at 96 did not improve throughput. Keep the integrated Speed31 launch bounds without module-wide caps. Across all seven Speed32 comparisons, 28 timed runs on the same 256 rows matched the reference Top-3 artifacts and effort, 523,194,362 evaluations/run. This is not evidence of identical intermediate trajectories or a speed ranking across devices. Local evidence `data/local/speed32/{jit*-summary,jit*-abba.json,report.py}`.

## Speed33: integrated 100k confirmation plan

Use a fresh output directory with the frozen integrated Speed31 binary. Replay Speed22's original manifest, pack and complete scientific/operational argument list, including `--resume` from the first launch, without importing any previous task or changing the budget. Verify the input and binary hashes before timing. Serialize GPU access; report external wall excluding lock wait and post-run checks. Validate accounting, summary and database digest, read back all 100,000 task IDs and stored modes, compare scientific artifacts and effort by ID, and check three native exports. Keep Speed22 read-only. The old run predates host and journal changes; the comparison is historical, not an isolated kernel speedup.

### Main integration: host overhead controls

Measure repeated live-receptor loading on 3PTB and journal frame formatting
separately, with warm-up and ABBA repeats. Check both input digests on every
reuse, resolve relative companions in the current directory and retain no
strong molecule reference. Require byte-identical journal frames, unchanged
replay and error handling, and no change to write/sync barriers. These CPU
microbenchmarks cannot establish a GPU or end-to-end throughput gain.

Initial 3PTB release probe (`data/local/main-ion12/read.rs`): one untimed
load then 200 re-reads per process with a live `Arc`, checking pointer
identity and exact manifest bytes. Two ABBA cycles gave old/new median
260.35/197.91 ms per 200 loads; ranges 194.74–414.34/185.71–277.55 ms.
All eight runs reported 2,010 atoms, 118,276 manifest bytes and the same
PDBQT SHA-256. A repeat with the same frozen binaries pinned to logical
CPU 8, one separate warm-up each and eight ABBA cycles retained all 32
samples. Median time per 200 loads fell from 296.98 to 208.24 ms (−29.88%).
The new version was faster in 14/16 adjacent pairs and on aggregate in all
8 cycles. Ranges still overlapped (195.45–399.00 vs 141.47–418.64 ms).
Atom count, manifest length and PDBQT SHA-256 matched across all runs.

Journal formatting probe (`data/local/main-ion12/frame.rs`): 1,000 warm-up
frames, then 100,000 chained synthetic `intent` frames including a running
SHA-256 over the emitted bytes. Two ABBA cycles gave old/new medians of
315.99/213.83 ms. All eight streams hashed to
`1500170e9923547722222b6e49df3656f98d0733ec4cbd00b44fedc1d37f102e`.
One new sample took 417.35 ms and was retained. On logical CPU 10, eight
more ABBA cycles after separate warm-ups gave medians of 334.07/219.17 ms
(−34.39%), with 15/16 adjacent pairs faster and all 32 stream digests
matching the value above. Ranges were 216.39–865.94/131.37–299.76 ms;
no samples were dropped. This measures frame construction and hashing,
not JSON replay, disk writes, syncs, checkpoint restoration or full screening.

Integrated working tree based on `ea330151`, Rust 1.100.1: fmt and Clippy
passed, workspace 1,147 passed / 100 ignored, benchmark examples 10 + 17
passed. Release CLI SHA-256
`e17b310282f6647dae12ed3a97dd1b8f0e593f2126777fdd9afbd89547f4eeda`.
The example tests are not live CUDA qualification.

### Speed41: isolate recovery barriers

Use one frozen release build, journal enabled throughout. Smoke-test counters
on CPU with 32 packed rows (small search, not a throughput benchmark), then
compare disk and tmpfs output roots with the same 1,024 distinct rows and
Speed33 CUDA flags, full budget. Separate warm-up per filesystem, D/M/M/D
order, external wall excluding lock wait and readback. Retain all samples.
Compare exact IDs, evaluation counts, score bits, stored Top-3 artifacts and
normalized effort. Verify actual sync counts and observation group structure;
if scheduling differs, do not attribute wall differences to sync cost.
Use the disk-arm direct barrier spans as primary; tmpfs is a diagnostic,
not a durable deployment option. No changes to default barriers.

CPU smoke (`data/local/speed41/cpu/report.csv`, release SHA-256
`3344dc486b803c0b6163181f5aa54a9651789dbb26c7cd24b55960339e2c6d94`):
32 rows, 3 chains × 2 steps, local 48, two CPU threads. All four measured
runs completed with 4,913 evaluations, 92 stored poses and the same normalized
signature. Mean ext4 NVMe/tmpfs wall was 1.39139/0.74014 s. Timed syncs on
NVMe totaled 608.86 ms per run (19.03 ms/task): intent 158.31, observation
147.37, commit 166.88 and checkpoint 136.31 ms. The four runs had 30
observation syncs each but event ordering differed; checkpoint counts averaged
29 on NVMe vs 28 on tmpfs. Do not attribute the entire wall delta to barriers
or extrapolate CPU smoke rates to CUDA. Workspace 1,148 passed, 100 ignored;
fmt and Clippy passed. The profile on/off test also resumed the original
finalized output without rewriting it.

CUDA result (`data/local/speed41/cuda/report.csv`): warm-up 32 per arm,
1,024 tasks per measured run. D/M/M/D external wall 49.389/33.884/35.337/
48.567 s. Pooled throughput 20.91/s on NVMe vs 29.59/s on tmpfs. All four
completed 1,024/1,024 tasks and 2,090,955,893 evaluations with identical
3,072 stored poses and normalized digest `bafd0b11ade7a88323ce96861b438c8d45ab235996f39ed18020aa0a8d55fbea`.
Direct NVMe syncs averaged 12.086 s (24.68% of 48.978 s): 6.016 commit,
5.493 intent, 0.367 checkpoint, 0.210 observation. Input verification was
2.624 s. Between-call time averaged 17.824 vs 4.301 s; observation groups
32 vs 34 and checkpoint counts 64 vs 39/55. Scheduling and device conditions
changed: do not attribute all 14.368 s difference to sync or present tmpfs
as a deployable recovery speedup. A 40/s run requires 25.6 s total, less
than even the 34.61 s tmpfs mean. Further search improvements are needed.

### Speed42 plan: bounded result database group commit

Test only already-ready output replies, capped at 32. No waiting to fill a
batch, speculative intents or reordered rows. Each checkpoint must be synced
before its journal frame. Keep individual replayable `db_commit` frames,
then sync the journal once before any progress update or credit release.
This is not an atomic multi-row transaction: after an interruption, any
complete authenticated prefix can survive. Verify torn-tail recovery,
pre/post-sync faults, no early acknowledgements, and exact result parity.
Leave legacy output and canonical per-task publication paths unchanged.
Hold promotion for measured comparisons with Speed41 on the same storage.

Isolated Speed42 candidate `d643297cb0f27ec73fd1505edc6356d33696b628d095952573ca400af40fdfa0`,
CPU smoke only (`data/local/speed42/cpu/report.csv`): after one warm-up
per arm, NVMe A/B/B/A wall 1.51651/1.36630/1.46657/1.51645 s. Mean wall
1.51648 → 1.41644 s, internal total 1.42709 → 1.31462 s. Each run had
32 completed tasks, 4,913 evaluations, 92 stored poses and identical
normalized digest `08e01a4218585c4fec7ea69cf967254c362ac25c24fb0c74cf0a43b7761259c9`.
Commit barriers fell from 32 to 29, while observation and checkpoint barriers
remained 30 and 29. All measured syncs averaged 700.51 → 663.77 ms, a
smaller change than the wall delta. Two samples per arm and subprocess
wait granularity do not establish a general speedup. No CUDA inference.

Isolated CPU verification: 86 screen tests and 8 result DB integration tests
passed, including grouped prefix replay, pre-sync interruption and process
recovery. Two additional release-process SIGKILLs at 0.8 and 1.12 seconds
left 0 and 17 complete commits, respectively. Resume reused exactly 0 and
17 rows (64/47 total intent frames including retries). Each final DB had 32
unique completions and 92 poses matching uninterrupted score bits, stored
artifacts and final per-row effort. A second resume preserved both journals,
DBs, manifests and summaries byte-for-byte. This is not a power-loss test;
interrupted work is not included in the final-attempt effort comparison.

Speed42 CUDA ABBA (`data/local/speed42/cuda/report.csv`, NVMe, resume
from first launch): wall 48.357/42.703/43.709/50.009 s. Pooled throughput
20.82 → 23.70/s (+13.83%; pairs +13.24%, +14.41%). Commit barriers
1,024 → 64, mean commit sync 6.045 → 0.415 s. Mean total sync time
12.025 → 6.825 s. Observation groups stayed at 32; checkpoint syncs rose
from 64 to 94/93, motivating the single-lock correction below. Each run
completed 1,024 rows with the Speed41 digest and 2,090,955,893 evaluations.
The gain is end-to-end host scheduling, not a faster kernel. Do not promote
this initial version because of the worker-error prefix issue.

### Speed42b: review corrections before promotion

Keep Speed42 and its timed executable immutable. Its reply collection can
lose a valid pending prefix on a later worker error, and it releases the DB
lock between seals. In the isolated revision, finish the valid prefix before
surfacing worker or stale-reply errors. Seal all artifact spans under one DB
lock and sync dirty data only once. Derive crash-test reuse from complete
frames on disk, not a one-row assumption. Exercise real `drain` with injected
checkpoint and journal barrier failures, mixed outcomes, and 33 ready replies;
check progress, scheduler credits, restored spans and per-barrier counters.
Rerun the fixed-budget comparison with a new binary before any promotion.

Isolated binary `33c8db0bfd28d8be631ae2e2ad7a65f66c1f71f81a0b1a53367dd64ead7a72a6`:
87 screen unit tests, 8 Result DB CLI integration tests and Clippy passed.
Synthetic `drain` failures retained the
two valid replies before a worker error or stale ID. Pre-sync failures
released no credits or progress. With 33 prequeued mixed replies the test
observed two journal commit syncs and one checkpoint sync. A separate CPU
release SIGKILL left 30 committed rows. Zeroing an interior commit in the
interrupted test copy caused a hard error without repair or publication.
After restoring the original interrupted bytes, resume reused 30 rows,
finished 32/32 with 34 intents, and matched the uninterrupted 92 poses,
score bits and final-row effort. A finalized replay changed no output bytes.
These tests do not establish physical power-loss behavior.

Speed42b GPU (`data/local/speed42b/cuda/report.csv`): all four 1,024-task
runs matched the Speed41 effort and stored-artifact digest. A/B/B/A wall
95.625/56.729/44.438/51.970 s; search 76.319/42.290/29.545/29.462 s.
Both B runs reduced 1,024 commit barriers to 64 with 64 checkpoint and 32
observation barriers unchanged. Mean commit sync 6.630 → 0.485 s; total
sync 13.024 → 7.155 s. Search varied by 46.86 s within the controls alone;
do not attribute the pooled wall difference to grouping. Retain all runs.

Speed42c repeat: identical Speed41/42b binaries and disk protocol, separate
warm-ups, ABBA then BAAB, 1,024 tasks per sample. Retain all samples;
compare paired external wall, direct commit sync, between-call and search
spans separately. Reject kernel-speed interpretations and hold integration
on result drift or inconsistent host gains.

Speed42c confirmation (`data/local/speed42c/cuda/report.csv`), ABBA then
BAAB: 48.880/43.345/43.677/51.058/43.965/51.763/49.883/45.053 s. Pooled
20.32 → 23.27/s (+14.51%; paired +12.77/+16.90/+17.74/+10.72%). Search
29.643 → 29.628 s; between-call 18.979 → 12.793 s. Commit sync time
6.381 → 0.417 s (1,024 → 64 barriers); 32 observation and 64 checkpoint
barriers throughout. All eight runs matched the Speed41 digest and work.
Promoted Speed42b host grouping together with Speed43 runtime hashing;
`crates/`, Cargo manifests/lock and bundled PTX matched the Speed43 snapshot.
A combined-build measurement is required; do not multiply trial speedups.

### Speed43 plan: measured runtime digest cost

Isolate a runtime-only RustCrypto `sha2` 0.10.9 adapter on Speed42b. The
32-row CPU control spent about 80 ms on pre/post input checks alone. Use
runtime CPU feature detection, portable fallback and the identical SHA-256
algorithm; do not cache file contents, skip reads or change fingerprints,
journal encoding or durability. Keep the std-only build helper intact. Audit
new locked packages and compare streamed and one-shot digests. Benchmark
Speed42b vs candidate on the same NVMe protocol, including pre/post input
verification spans and external wall. This is an isolated dependency trial,
not adoption; no kernel, budget, precision or scoring changes.

CPU candidate `be4492de1019e13c8b380c821a95e912df9fcdfa35e1d8144b62a5f5c753188f`
passed streamed vs build-digest comparisons across 14 lengths and seven chunk
sizes. Offline trial added seven locked packages: `sha2` 0.10.9,
`block-buffer` 0.10.4, `cpufeatures` 0.2.17, `crypto-common` 0.1.7,
`digest` 0.10.7 and `typenum` 1.20.1 declare MIT OR Apache-2.0;
`generic-array` 0.14.7 declares MIT. No release-notice clearance implied.
NVMe 32-row CPU ABBA smoke: mean pre/post input checks 84.67 → 14.27 ms,
external wall 1.592 → 1.216 s. All measured runs had 29 commit syncs, 30
observation syncs, 29 checkpoint syncs, 4,913 evaluations and the Speed42
artifact digest. Total sync times also differed (740 → 683 ms); do not
attribute the entire wall delta to hashing. See `data/local/speed43/cpu/report.csv`.
After restoring the missing `examples/atom-records.pdbqt` fixture in the
isolated workspace, its focused test and the full offline workspace passed
(1,151 passed, 100 ignored). Clippy passed. The candidate executable SHA-256
was unchanged. These checks do not establish CUDA throughput.

Speed43 CUDA result (`data/local/speed43/cuda/report.csv`): Speed42b vs
Speed42b + runtime dispatch, ABBA 43.262/39.091/39.098/43.511 s, pooled
23.60 → 26.19/s (+10.98%). Pre/post identity checks 2.626 → 0.462 s,
between-call 12.223 → 8.039 s, search wall 29.653 → 29.830 s. Both arms
had 32 observation groups and 64 checkpoint and commit barriers. All four
matched the Speed41 artifact and effort digest. Runtime dispatch promoted
independently; these measurements include grouped commits and do not
predict the rate of a build without them. No PTX or device changes.

### Speed44 plan: overlap preparation with output and admission

Independently compare Speed42b with and without its existing one-item
`--prep-prefetch` rendezvous. Use the identical binary for both arms, NVMe,
1,024 rows, journal enabled, two separate warm-ups then ABBA. Do not change
queue capacity or add speculative journal intents. Record wave count, time
between calls, scores, stored modes and actual work per ID. Reject on any
scientific drift. Prefetch can change wave sizes, so differences are
end-to-end scheduling effects, not isolated kernel or filesystem speedups.

Speed44 measured (`data/local/speed44/cuda/report.csv`): off/on/on/off
43.374/41.256/40.970/42.914 s. Pooled 23.73 → 24.91/s (+4.94%), mean
between-call 12.288 → 8.525 s. Observation groups increased from 32 to
56/59, commit syncs from 64 to 95 on average, and mean search wall from
29.384 to 31.231 s. All four runs matched the Speed41 effort and artifact
digest; no extra search benefit implied. Keep prefetch opt-in.

### Speed45 plan: does prefetch still help after faster input checks?

Repeat Speed44 off/on/on/off with the same frozen Speed43 binary on both
arms. Preserve 1,024 distinct inputs, NVMe, durable journal, seed and full
scientific settings. Verify final row hashes, effort, barriers, between-call
and search spans; do not add the standalone improvements from different
baselines. No policy change based on a single device or small cohort.

Speed45 measured (`data/local/speed45/cuda/report.csv`): off/on/on/off
39.508/41.005/39.670/40.205 s. Pooled off/on 25.69/25.39 tasks/s
(−1.19%, opposite pair signs), with identical work and Speed41 digest,
32 observation groups, 64 commits and 64 checkpoint syncs per run. Mean
intent sync varied 6.295 → 7.605 s, exceeding the wall difference; no
established incremental benefit or regression. Keep prefetch off by default.

### Speed46 plan: integrated GPU confirmation

Compare frozen Speed41 with the main-tree release combining grouped commits
and runtime digests, prefetch off. Same NVMe, journaled 1,024 rows, warm-up
32 per binary, ABBA then BAAB. Validate actual effort and stored Top-3
hashes against Speed33 per ID. Report all samples, not just the fastest.
The main-tree `--release --locked --offline` build matched Speed43 byte for
byte (`be4492de1019e13c8b380c821a95e912df9fcdfa35e1d8144b62a5f5c753188f`).
Workspace 1,151 passed, 100 ignored, plus 17 search and 10 optimizer
example tests; fmt and Clippy passed.

Speed46 measured (`data/local/speed46/cuda/report.csv`): A/B/B/A/B/A/A/B
wall 49.367/38.647/39.052/49.509/39.024/48.978/48.359/39.625 s. Pooled
20.88 → 26.20 tasks/s (+25.50%; paired +27.74/+26.78/+25.51/+22.04%).
Mean wall 49.053 → 39.087 s (−20.32%), search 29.424 → 29.671 s,
between calls 17.936 → 8.219 s, commit sync 6.213 → 0.349 s, input checks
2.583 → 0.442 s. Intent sync still 5.638 s in B. All eight runs matched
Speed41's stored artifact digest and 2,090,955,893 evaluations; zero failures.
This is a journaled host-pipeline improvement, not a CUDA kernel acceleration.

Speed46k confirmation plan: identical binaries, fresh NVMe output roots,
32 warm-up tasks per arm, then first 10,000 unique Speed22 rows per run in
ABBA order. Same search settings, journal and readback. Verify effort and
stored artifact digest against Speed33 and keep all measured runs.

Speed46k measured (`data/local/speed46k/cuda/report.csv`): A/B/B/A
467.597/377.550/385.430/457.742 s. Pooled 21.61 → 26.21 tasks/s (+21.28%;
pairs +23.85/+18.76%). Mean wall 462.669 → 381.490 s (−17.55%), search
285.573 → 287.831 s, between calls 172.932 → 89.869 s. Commit sync
59.111 → 3.816 s (10,000 → 628/627 barriers); input checks 23.124 → 4.547 s.
Event ordering varied but each run had 10,000 intents, observations and
commits, 313 observation barriers, zero failures, 20,423,123,657 evaluations
and 30,000 stored poses. Normalized digest across all four runs:
`0b99c0f1a94d2021156099c57966acc2854ccaf91e78c0f6ecf15e573004d60c`.
Intent sync averaged 61.695 s in B. Reaching 30/s requires saving 48.156 s;
40/s requires search itself below 250 s, even ignoring all host overhead.

### Speed47–49: proposed next experiments after Speed46k

Use frozen Speed46 as control. 10k wall = 381.490 s, of which search
waves span 287.831 s and the arithmetic remainder is 93.659 s. Do not
sum overlapping stage timers. For 30/s save 48.157 s; even removing all
61.695 s of intent sync would give only 31.27/s if everything else stayed
fixed. For 40/s budget 30 s outside search and 220 s inside (−23.57%
search wall). These are targets, not predictions.

1. **Speed47 — recovery boundary first.** Trace admission, preparation,
   deferred retries, replay and output credits. The current inline intent
   precedes `prepare_next`, which precedes `pipeline.admit`; free slots
   alone cannot justify future intents. Reject blanket next-32 writes or
   moving the barrier after work. Prototype grouping only if actual bounded
   ownership and pre-work durability can both be demonstrated. Otherwise
   retain individual syncs and measure storage latency separately. Test
   preparation failure, budget rejection, backpressure, EOF, worker failure,
   sync faults, interrupted writes and repeated resume before timing.
   **Opus 5.6 review and decision gate (not implemented).** Independent
   readback of Speed46k `3-B`/`4-B` found 313 contiguous intent runs each:
   312×32 + 16 and 311×32 + 30 + 18. This is not proof of admission.
   For DB resume only, a proposed alternative is to collect successful
   admissions in `drive_loop` step A and flush individually replayable
   intent frames together before step B, without waiting. Handle terminal
   failures separately. This would change when attempts begin: a crash
   during inline CPU preparation could leave no attempt instead of one
   with unknown effort. Do not implement without explicit approval of that
   change. Keep the current pre-work barrier by default. If approved, check
   duplicate/wrong attempts, torn prefixes, zero launches on sync failure,
   and injected crashes on both sides of the barrier. The 30/s budget
   allows about 13.54 s for intent sync if all other times hold. A projected
   322–335 s is not a measurement and spans the 333.33 s target.
   Review decision: Sonnet's crash-during-preparation counterexample was
   accepted by Opus. Reject both post-admission grouping and the revised
   pre-preparation `write_all` with post-preparation `sync_all`. Neither
   guarantees a durable attempt before inline preparation. Process exit
   tests cannot establish durability after power loss. Retain per-attempt
   sync; the 313 contiguous runs are not measured admission pass counts.
   **Speed47io diagnostic only:** on the same ext4 NVMe replay 1,024
   Speed46k intent frames in ABC/CBA order (append+fsync, append+fdatasync,
   pre-zero+fdatasync). Include initial zero fill and fsync in C. Run a
   synthetic concurrent checkpoint writer with real payload lengths, one
   flush per 16 intents. Verify byte readback, report direct barrier time
   and total elapsed separately. Use the benchmark lock to avoid disk
   interference with GPU trials. Reject above 1.35 ms/intent for the 30/s
   target. A pass permits only further testing: zero tails can hide damaged
   acknowledged frames and are not a supported recovery format.
   **Speed47io result** (`data/local/speed47io/samples.jsonl`): 2,048
   observations per arm. Elapsed ms/intent A/B/C 6.994/7.096/1.733;
   direct sync mean 6.974/7.083/1.711 and P95 9.999/9.862/4.247 ms.
   B lost one of two pairs; C saved 75.23% of elapsed time including
   zero fill, but missed 1.35 ms and fails the recovery design gate.
   Stop this trial; keep per-intent `sync_all`. No docking throughput
   or crash-safety measurement is implied by these I/O results.
2. **Speed48 — GPU baseline in parallel.** Reprofile the current bounded
   kernel, not the pre-Speed31 timing shares. Measure endpoint multiplicity,
   shuffle rounds and tail lanes per ordered pair tile and the distribution
   of wave finish times. Separate instrumented diagnostics from release
   timings. Compare a single isolated static endpoint-mask variant against
   `match_any_sync` only if supported by the profile. Preserve tile and
   A/B order, ascending lane sums, full masks, padding and barriers. Include
   extra device bytes, workspace rebinding and PTX/ABI validation. Reject
   excess register pressure, occupancy loss without wall gain or any drift.
3. **Speed49 — confirmation.** Warm each arm, ABBA then BAAB for 1,024
   rows, ABBA for 10k and at most 100k distinct rows for final scale.
   Keep durable NVMe resume, 1,024 chains × 15 steps, local 128, nine modes,
   three stored. Check all trials, effort, scores and artifacts by ID,
   replay endpoints and all nine modes on a separate validation cohort.
   Do not change ranking to obtain a throughput win. Record paired and
   pooled rates, failures, GPU telemetry and host/search wall separately.

### Speed48a — ordered OPT00 vector norm pilot (planned)

Prioritize throughput over reducing VRAM. Leave the Speed47 recovery
boundary unchanged. Test a Claude Opus 5.6 isolated warp candidate against
Speed46: distribute norm work across lanes, retain ordered accumulation,
invalid-input handling and generic fallbacks. Regenerate matching PTX and
check ordered tail/replay and CPU endpoints first. On success, use locked
NVMe ABBA with 32 warm-up tasks per arm then 256 rows per sample. Compare
search wall, external wall, resources, effort and stored pose hashes. Stop
on drift. Only expand a promising result to 1,024 rows; no promotion from
a pilot. No changes to the scientific budget, journal or CLI defaults.

Speed48a pilot (`data/local/speed48a`): ordered endpoint test passed;
256-row measured ABBA wall 10.033/9.731/9.834/10.131 s (pooled
25.39 → 26.17/s, +3.06%). Search wall 6.910 → 6.769 s (−2.04%);
not all wall savings were search. Each arm matched 523,194,362 evaluations
and 768 stored poses per run. Ordered MC regs 128 unchanged, local bytes
1,840 → 1,856, theoretical blocks/SM four unchanged. Three shuffle-fed
square FMAs in the new warp BFGS path. Candidate PTX SHA-256
`c59a56e18f83d0b124b28d136b54c0c8d16e2c721e00b4c04d1d25dd309beb11`.
The 3PTB and 1HSG probes (including pair-prefix tests) matched all 144
records of `cur_grad_norm` bits, evaluation and iteration counts across
control and candidate. `validation/A.bits` and `validation2/B.bits` SHA-256:
`8afb070b6922f13abda4a7fae750ebf5dacc7331ad7ab0dca1a6d916078f7bfb`.
This does not establish equality of every intermediate gradient vector.
Speed48b (`data/local/speed48b/cuda/report.csv`): 1,024-row ABBA then
BAAB with the same binaries. Wall 38.786/38.686/37.337/38.498/37.641/
37.946/39.642/38.392 s. Pooled 26.45 → 26.94/s (+1.85%; paired +0.26,
+3.11, +0.81, +3.26%). Search wave wall 29.053 → 28.682 s (−1.28%,
three of four pairs faster); between calls 8.582 → 8.316 s. Each run
matched 2,090,955,893 evaluations and Speed41 stored digest. Do not
attribute the entire gain to the kernel. Retain for combined validation;
no production change yet.

Speed48c–f plan: evaluate ordered endpoint communication, BFGS pointer
swaps, conditional final snapshot transfers and delayed last-tile Armijo
accumulation independently against Speed46. Require the same pilot gates
as Speed48a; preserve current-pose consumers and transfer accounting. Only
combine candidates after individual verification and remeasure the combination.
Speed48c (ordered endpoint communication): the initial Opus review returned
no source change. No build or measurement; exclude it from combined results.
Speed48d: Opus swaps current/trial `z` and `grad` pointers on accepted
steps for all non-steric warp BFGS, not just the ordered path. Isolated
pilot submitted with the 144-record comparison before timing. Sonnet
cross-review requested. Require CR06 standalone cooperative tests and
CR07 unordered coverage before any promotion, including repeated solves
and odd/even accepted-step exits. No assumption of unchanged register use.
Speed48d measured (`data/local/speed48d/cuda/report.csv`): 256-row ABBA
10.1315/10.0832/9.9336/9.7344 s. Pooled 25.77 → 25.58/s (−0.75%; pairs
+0.48/−2.00%). Search 7.0229 → 7.0089 s and sync 1.907 → 1.957 s.
No consistent gain. Exclude from combined trials. Ordered endpoint passed,
144 norm/effort records identical, 523,194,362 evaluations and stored digest
matched per run. MC regs 128, local bytes 1,840 → 1,848; four-block ceiling
unchanged. Candidate PTX `b872a00bc9caf4e5795e760c45b6ccce00148fd50d36db60ba5fe8f36c9580a3`.
Speed48e (`data/local/speed48e/cuda/report.csv`): host-only last multi-step
best-only snapshot. CPU selection, live 7→4 copy test with continuation, and
solo/packed CLI replay passed. 256-row ABBA 9.8868/9.9870/10.4861/10.2315 s,
pooled 25.45 → 25.01/s (−1.73%; pairs −1.00/−2.43%). Search 7.200 → 7.267 s;
sync 1.594 → 1.671 s. All matched 523,194,362 evaluations and the Speed48a
stored digest. Less transfer did not demonstrate a wall gain; do not combine.

Speed48f (`data/local/speed48f/cuda/report.csv`): deferring the last pair
tile's ordered accumulation until the Armijo bound passed did not improve
search (7.0184 → 7.0266 s, opposite pair signs). ABBA 256-row wall
9.9840/10.1828/10.1923/9.8349 s; pooled 25.83 → 25.13/s (−2.73%; pairs
−1.95/−3.51%). Sync increased 1.850 → 2.009 s; do not attribute the wall
loss solely to the kernel. MC regs/local bytes/block ceiling unchanged
(128/1,840/4). Ordered endpoint and 144 norm/effort rows matched; each
run retained 523,194,362 evaluations and Speed48a stored digest. Exclude.
Candidate PTX `819b152f653aa322d8e0435e6ee0129d3e3daca0699c834f0958aef1d5d5e6b4`.

Speed48n hypothesis from Sonnet review: unlike 48f, defer all ordered
pair-gradient accumulation for bounded Armijo trials. Stage FP32 gradient
triples per chain and pair; replay only accepted tiles, ascending, A then B.
Opus to challenge memory traffic and capacity assumptions before a pilot.
Require checked allocations, rebind safety, zero/tail handling, identical
work and bits, no alias with live optimizer state. No product ABI change
without matched PTX, evidence and review.
Opus endorsed one isolated implementation, with Sonnet independently
reviewing the checked workspace tail. At 1,024 chains × 256 pairs × 32 slots
scratch is 96 MiB; this is capacity, not traffic. Writing 12 B per pair
can outweigh the skipped folds. Historical projection counts are not an
Armijo rejection rate. Require 128 MC registers, ≥4 theoretical blocks/SM,
≤1,856 local bytes, checked pair boundaries and large/small/large rebind,
144 matching records, unchanged effort and artifacts. Require positive
wall gains in both ABBA pairs and ≥3% lower mean search wall to expand.
Status: the Opus implementation attempt stopped before producing a patch.
No scratch-layout proof, PTX regeneration or measurement for Speed48n.
Keep it out of the benchmark queue until a checked implementation exists.
Sonnet's independent review also stopped early. `fits_ligand` checks the
pair count against the original topology capacity, but that check does not
establish extra per-chain scratch capacity. No current allocation bug was
identified; the additional storage is hypothetical.
The second Sonnet review proposed per-chain `[aux(d) | 3*np]` floats for
ordered MC only, avoiding a new active-chain count in the solver. This is
a design option, not approval of an implementation. Check sizing and byte
overflow across estimates, allocation, launch and rebinding. Test one-float
short buffers, partial batches, zero pairs, rejected then accepted steps,
and ordered→standard reuse. Record any changes to wave packing. At 2,000
pairs and 32 × 1,024 chains, extra capacity alone would be 750 MiB.
The retry (provider reported Opus 5) delivered a different isolated design:
`data/local/speed48n` uses a dedicated three-plane buffer per MC workspace
and a new trailing warp-entry pointer, not a Hessian tail. Only ordered
launches bind the buffer, but all MC workspace estimates and allocations
grow. Submitted matching PTX regeneration, provenance and host tests,
ordered endpoints, norm and chart comparisons, partial-chain rebind vs
fresh allocations and the resource gate before timing. Neither the new
ABI nor universal allocation is approved for production.
Speed48n pilot: 256-row ABBA 10.5864/9.6870/9.6865/10.1906 s, pooled
24.64 → 26.43/s (+7.24%; pairs +9.28/+5.20%). Search wall 7.238 → 6.614 s
(−8.62%). MC registers 128, local bytes 1,840 → 1,848, four-block ceiling.
Provenance, 25 device-crate host tests, 12 MC host tests, ordered endpoint,
partial-chain rebind, 144 norm/effort records, 1,683 initial chart components,
523,194,362 evaluations per run and stored digest passed. Candidate PTX
`e3258cf192539ecfa8b7c305062efb7be42b91d89562fd941820fcee4565eb69`.
Expand to CR06/07, MC live tests and 1,024 rows ABBA/BAAB against Speed46.
Retain separate acceptance gates for non-ordered allocation effects and ABI.
Speed48n-confirm: live MC 5/5, CR06 2/2 and CR07 8/8. Pooled 25.21 →
26.75/s (+6.12%; pairs +5.78/+6.17/+5.87/+6.66%). Search wall 29.210 →
27.081 s (−7.29%). Each run matched 2,090,955,893 evaluations and the
1,024-row digest. Speed48ln: compare combined staging and pointer hoisting
against frozen 48l alone. Apply aliases to both evaluation and replay. Repeat
48n numerical, resource and rebind gates before a 256-row ABBA pilot.
Speed48ln pilot vs 48l alone: 9.3840/9.0309/9.1341/9.6307 s, pooled
26.93 → 28.19/s (+4.68%; pairs +3.91/+5.44%). Search 6.337 → 5.864 s
(−7.46%). Matched 144 norm/effort rows, 1,683 initial chart components,
523,194,362 evaluations per run and stored digest. MC 128 registers,
1,424 local bytes and four-block ceiling. Combined PTX SHA-256
`01ad6d575c0d862c7749870bbea582d914c7e2f1d5e334e89be1d652b16b00f9`.
Next: live MC and CR06/07, then compare the combined binary directly to
Speed46 (not 48l) over 1,024 rows ABBA/BAAB under the durable protocol.
Speed48ln-confirm: live MC 5/5, CR06 2/2, CR07 8/8. Pooled 25.28 →
28.72/s (+13.59%; pairs +14.00/+12.91/+13.58/+13.88%). Mean wall
40.505 → 35.659 s (−11.96%), search wall 29.198 → 24.498 s (−16.10%).
All eight matched 2,090,955,893 evaluations and the 1,024-row stored digest.
Next: Speed48ln-10k with the same frozen binaries, unsegmented 10,000-row
ABBA with 32 warm-ups per arm, all samples retained, Speed46k per-ID and
effort gates. No production ABI or memory policy change yet.
Speed48ln-10k result: unsegmented durable ABBA 388.032/343.104/335.739/
388.494 s, pooled 25.76 → 29.46/s (+14.39%; pairs +13.09/+15.71%).
Mean wall 388.263 → 339.421 s (−12.58%); search-wave wall 283.853 →
238.917 s (−15.83%), between calls 101.403 → 97.271 s. Per run 10,000
successful, 0 failed, 20,423,123,657 evaluations, 30,000 stored poses and
Speed46k digest `0b99c0f1a94d2021156099c57966acc2854ccaf91e78c0f6ecf15e573004d60c`.
Evidence: `data/local/speed48ln-10k/cuda/report.csv`. Still 6.088 s above
333.333 s for 30/s. Stored Top3 parity is not a full nine-mode regression.

Speed49 plan (Sonnet-only, isolated): parallel work on (A) bounded CPU
preparation/durable intent overlap with GPU work, (B) complexity-aware
ordering inside already-admitted compatible work, and (C) attribution of
host vs device stalls and independent correctness/recovery review. The
10.04 s between calls is not measured idle GPU time. Require a timeline,
keep CUDA on the owner thread, and reject speculative intents or early
credit release. Cross-review each patch before GPU trials. Compare each
individually against frozen 48ln, not a different kernel: same NVMe resume,
32 warm-up, 256 ABBA then 1,024 ABBA/BAAB if warranted, paired work,
per-ID output, replay, queue bounds and failure checks. No default change.
Sonnet C challenge: blocking full waves retain 32 credits; admitting another
wave cannot be free. The host screen.rs and dock.rs match the 48ln snapshot.
Speed49-width diagnostic: run identical frozen 48ln, 32/32 versus 16/16
(max-inflight/resident-streams), 32 warm-ups then 1,024 ABBA/BAAB, all
other arguments unchanged. Measure the concurrency cost before attempting
split waves; this is not an overlap implementation. Separate search from
extra wave barriers. Treat mixed solo/packed gap counters and prefetch
before intent as review items, not verified defects of this packed run.
Speed49B review: 32/32 under the byte cap normally fits one wave and offers
no refill ordering choice. Do not increase admission to 64. Test the isolated
patch against 48ln with max-inflight 32 and dynamic 16 streams (staging
limit 32) for both FIFO and cost ordering. First check CPU tests, independent
review, then trace actual reordered calls before timing. Compare dynamic
FIFO to native 32/32 separately; a win over dynamic FIFO alone is insufficient.
Isolated Speed49B build on 48ln: 8/8 focused CPU tests passed, including
slot permutation, wave limits and resume identity. PTX and manifest unchanged;
release binary `97d65d441c3dd5258de259aed0adb5ddd9e9e223d3b71f1d813e1d6f2ca1d5c2`.
These tests exercise a cost model, not actual GPU scheduling or throughput.
Speed49-width on 48ln: 32/32 vs 16/16 pooled 30.13 → 28.24/s (−6.27%;
pairs −2.56/−9.93/−9.23/−3.04%). Mean wall 33.985 → 36.260 s; search
24.495 → 25.041 s (+2.23%), sync 7.049 → 8.291 s, commit barriers 64 →
128. All eight matched effort and stored digest. This is a 1,024-row result,
not a 10k milestone. Next isolate dynamic FIFO at 32/16 vs 32/32 on the
same unmodified 48ln binary and admission cap, before attributing a speed
change to the ordering patch.
Speed49-dynamic: 1,024 ABBA/BAAB with admission fixed at 32. Static 32
vs dynamic FIFO 16 pooled 29.45 → 29.29/s (−0.52%; pairs +1.46/−0.72/
+0.48/−3.20%). Search wall 24.711 → 24.668 s (−0.18%). Each dynamic
run had 512 refills, peak 16 pending, 32 observe barriers, no OOM split.
All eight matched effort and stored digest. No consistent speedup; retain
32 static as control. No concurrent CPU preparation in this comparison.
Speed49B independent source review cleared an isolated diagnostic only.
Oldest-pending waits may stall lighter work; modeled units ignore contention
and are not measured timings. Run screen tests before a 32-row FIFO/cost
warm-up. Keep the output worker on in both arms for comparability, prefetch
off. Require one reordered warm-up call, 16 peak pending, 16 refills, no
OOM split and matching per-ID output before 256 ABBA. Any split invalidates
the planned-order trace. No inference about production OOM from this test.
Speed49B result: 74 screen tests passed. At 32/16 dynamic, both cost arms
reordered 8/8 calls and reduced modeled units by 22.48%, but 256-row ABBA
pooled throughput fell 29.65 → 29.32/s (−1.12%, pairs −0.58/−1.65%).
Search wall rose 6.056 → 6.184 s (+2.11%); wait/snapshot 4.874 → 5.025 s
while tail fell 1.957 → 1.341 s. Tail is not idle time. This does not prove
the oldest-wait hypothesis. Same 523,194,362 evaluations and stored digest,
128 refills per run, no OOM splits. Stop cost-order expansion; keep FIFO.
Speed49A: isolated `--prep-overlap 16` candidate on 48ln, no 49B changes.
Run focused CPU tests and independent Sonnet review before GPU trials.
`largest_host_bytes` at refill is the largest past payload, not an upper
bound on future heterogeneous rows. Require a justified reservation or a
fail-closed scope restriction, plus review of fatal-prefix, cancellation,
writer backpressure and poisoned intent sync during active search. No
production adoption based on count-only credits or throughput.
Speed49A isolated release `e718265faf0816803e3f6168d1adf875fe1745368e278b8455430b63e8fc1f09`
retains 48ln PTX. Three focused CPU unit tests and one result DB test passed.
The latter compares seven tasks including one missing input, checks pending
intents ≤4 at each journal prefix, finalized replay and changed-policy refusal.
This does not test a 32-task GPU window, heterogeneous byte bounds, or a
sync failure in flight. Sonnet review conditionally cleared only a fixed-input
pilot. Compare inline and K=16 in the same binary with output worker, 32
credits and default 64 GiB nominal host budget. Check every journal prefix,
writer waits, wave counts and per-ID artifacts. Full lookahead can serialize
writer drain; small K may underfill. Cancellation/error propagation, poisoned
sync and heterogeneous byte reservations remain production blockers.
Second review: historical maximum (including zero after all failures) cannot
bound a future payload; receptor reads lack a size limit. A `stat` or prior
successful read is insufficient. Account staging headroom independently.
Speed49A2 design gate: scope to packed ligands and a checked single receptor,
reserve conservatively before permits with checked arithmetic, re-read and
verify on every task, reject growth before unbounded reads. No speculative
intent on fallback. Test small→large inputs, failed prefix and tight budgets.
Do not confuse nominal ledger coverage with a bound on process RSS.
Speed49A pilot (diagnostic only): 256 ABBA 8.934/7.230/7.278/9.028 s,
pooled 28.50 → 35.29/s (+23.80%; pairs +23.57/+24.04%). Between calls
2.201 → 0.530 s (−75.94%), search wall 5.887 → 5.958 s (+1.20%).
Input verification also changed 0.342 → 0.101 s; not all gain can be
attributed to overlap. All runs matched 523,194,362 evaluations and stored
Top3 digest. Peak outstanding journal tasks 32 is not proof of byte safety.
Before broader adoption require A2 reservation and error-path tests. Permit
only isolated fixed-input diagnostics; no default or deployment change.
Speed49A3 plan: reject separate K credits (would allow 32+K open attempts).
Test verification-only overlap within 32 total: K=16 holds a credit per
selected task, worker syncs its intent immediately before first verification,
returns index/status only. Owner prepares and re-verifies. Require a distinct
resume policy, bounded and charged worker buffers, single receptor and packed
rows, early refusal outside scope, stop before further permits on error.
Review bounded receptor reads separately. Retest parity, faults and recovery
before scaling. Do not transfer the 49A full-preparation speedup to A3.
Recovery harness baseline `data/local/speed49-recovery/replay.py` on 49A
CPU, packed 32 rows, cap 8/K=4: SIGKILL after 20 intents and 14 complete
commits. Reused 14, six open tasks retried, 38 total intents, 32 distinct
commits. Matched inline 4,913 evaluations and 92 poses; wrong-policy replay
refused and finalized replay unchanged. Process interruption only, not A3,
GPU, sync-fault injection or power-loss evidence.
Speed49A3 isolated fd-chem `PreparedFileReuse::load_pinned`: 7/7 focused
CPU tests and fd-chem all-target Clippy passed. Covers altered manifest and
companion, rejection before parsing, FIFO/nonregular files and weak reuse.
Read cap is pinned length + 1. No concurrent mutation test or CLI integration
claim; the caller must establish trusted lengths/digests at initial identity.
CLI pin plumbing staged separately under `data/local/speed49a3`, still gated
off. Before enabling, reject missing pins, check the manifest digest *before*
parsing a changed companion path during verification, bound initial PDBQT and
box capture, and recheck resume identity and per-task verification counts.
Pre-integration CLI pin tests passed 3/3 (identity, warm-cache mutation,
read bounds/invalid input). They exercise helper paths, not the combined
worker. The subsequent isolated merge enables pins for verify-overlap only,
requires complete pins, caps first companion/box reads at MAX_MANIFEST_BYTES,
and rejects a changed manifest before resolving its companion. Integrated
CPU and recovery checks are separate gates.
A3 combined CPU checks: the original missing-box parity fixture conflicted
with mandatory pins. Now assert rejection before output for missing input,
and retain terminal failure parity for a readable malformed box. 14/14
focused tests and fd-cli all-target Clippy passed. Frozen release SHA-256
`92c4d4154e2969db0f81a88336059f64ec399a65843b1f4d8c29007524a04a1b`:
CPU cap 8/K=4 SIGKILL at 20 intents/14 commits, reused 14, six retries,
32 distinct commits, 38 intents, matched inline 4,913 evaluations and 92
poses. Wrong-policy replay refused and finalized replay unchanged. Start
256 CUDA ABBA with this binary, inline vs verify-only K=16, cap 32 both.
Secondary error reporting remains under separate A4 review.
A3 CUDA pilot: 256-row ABBA 8.8904/7.3753/7.3239/9.0793 s. Pooled
28.49 → 34.83/s (+22.25%; pairs +20.54/+23.97%). Mean wall −18.20%,
between calls 2.312 → 0.814 s (−64.80%), search 5.737 → 5.778 s (+0.71%).
Matched 523,194,362 evaluations and Top3 digest; peak open tasks 32.
Not a paired comparison against 49A. Expand same frozen binary and policy
to 1,024 ABBA/BAAB, retaining all telemetry and per-ID checks.
A3 confirm: pooled 26.87 → 34.32/s (+27.73%, pairs +21.35/+14.27/
+40.46/+34.41%). Mean wall 38.111 → 29.837 s (−21.71%), between calls
12.618 → 4.186 s (−66.82%), search 24.234 → 24.654 s (+1.73%). Sync
sums ranged 6.19–17.28 s across runs; no fixed speedup claimed. All eight
matched 2,090,955,893 evaluations and stored digest. Next: frozen A3 10k
ABBA, same durable controls, Speed46k digest and effort gates.
A3 10k ABBA inline vs verify-overlap 16: 390.476/288.644/294.162/376.466 s,
pooled 26.08 → 34.32/s (+31.59%; pairs +35.28/+27.98%). Mean wall
383.47 → 291.40 s (−24.01%); between calls 141.98 → 43.09 s (−69.65%);
search wave wall 237.94 → 245.07 s (+2.99%). Sync sums 100–140 s overlap
search on B; not a kernel speedup or a direct comparison to Speed46.
Every run matched Speed46k digest, 20,423,123,657 evaluations, 10,000
completed, 30,000 stored poses. Evidence `data/local/speed49a3-10k/cuda/report.csv`.
A4 1,024 ABBA/BAAB: inline vs K=16 pooled 29.17 → 35.10/s (+20.32%;
pairs +21.82/+22.09/+17.97/+19.40%). Mean wall 35.101 → 29.173 s,
between calls 9.274 → 3.278 s (−64.65%), search 24.719 → 24.972 s
(+1.02%). All eight matched 2,090,955,893 evaluations and Top3 digest.
Next repeat unsegmented 10k ABBA on A4, retaining the Speed46k gates.
This is not an A3 vs A4 speed comparison.
A4 10k ABBA 337.594/282.123/279.101/341.389 s, pooled inline 29.46 →
K=16 35.64/s (+20.98%; pairs +19.66/+22.32%). Mean wall 339.492 →
280.612 s (−17.34%), between calls 96.211 → 32.093 s (−66.64%), search
239.976 → 245.558 s (+2.33%). All four matched 20,423,123,657 evaluations
and Speed46k stored digest. Next: single unsegmented 100k K=16 scale check
with 32 warm-up, all IDs vs Speed33, 204,230,590,901 evaluations and
300,000 stored poses. Not a paired speed comparison; no larger cohort.
A4 100k completed in 2,785.027 s (35.9063/s) excluding 32 warm-ups and
readback. 100,000 unique IDs, zero failures/cancellations, 300,000 stored
poses, 204,230,590,901 evaluations, every stored signature matched Speed33.
Independent journal audit: one intent → observed → db_commit per ID, peak
32 open, final zero. Result DB 358,041,863 bytes, SHA-256
`f832a2217d0ceab20d98abe787540dd16fe3c1845e393ae4c669b0988442b9ba`.
Search 2,429.779 s; between calls 329.947 s. 40/s requires 285.027 s less
wall. Evidence `data/local/speed49a4-100k/cuda/report.csv`. Isolated A4,
not the later memory-policy, writer or synchronization fixes.

Speed50 plan: while the 100k run is outstanding, audit the isolated 49A4
candidate for integration. Require per-ID 100k checks, regression coverage,
matching CUDA sources/ABI/PTX/manifest/notices and bounded overlap before
promotion. Keep opt-ins and preserve existing working-tree changes. In
parallel, Sonnet reviews writer overlap, current kernel profiling, BFGS
memory traffic, warp waits and independent correctness. No changes to the
running experiment. Cross-review proposals before pilots. Target 250 s/10k
vs A4 280.61 s; reducing host gaps alone would require nearly all 32.09 s.
Compare each new experiment to A4 with durable recovery and unchanged effort.
Speed50C pilot plan: for warp BFGS d≤32, try lane-held s and H·y operands
via four uniform shuffles per inverse-Hessian element. Keep arithmetic order,
full-mask tail participation and the block/d>32 fallback. Check register and
local costs, multi-step parity including resets, CR06/07 and all nine modes.
Require positive paired walls and ≥1.5% mean search reduction on 256 ABBA
before expansion. Clustered vector loads may already be cheap.
Speed50C cross-review: independent A4 manifest census, d=6+torsions:
256-row cohort d=7–20, 230 non-full final warp rounds; 10k d=6–22,
9,074 non-full final rounds. Neither exercises d=31/32/33. Require explicit
boundary cases, uniform shuffle participation and unchanged FMA dependencies
in emitted PTX. Do not repeat the suggested carry optimization (Speed48j).
Separate CPU-emulated tests from multi-iteration GPU evidence.
Speed50C build: device-crate host library 26/26, provenance passed.
PTX `1a0478fb9e1916ef0e997a5d92f753548877e0c3c397f32b75bed5c4a9c3ef04`
BB42/49: four full-mask indexed shuffles precede the live-lane Hessian
branch, 32-element uniform base increment, same multiply/FMA operand
structure and rounded division/subtraction. This checks PTX, not JIT SASS.
Speed50C live: CR06 2/2 and CR07 8/8 passed, norm/effort and initial
chart probes identical. 256/256 nine-mode artifacts matched A4 (2,304
poses, 523,194,362 evaluations). MC registers 128, local 1,424 → 1,432 B,
four-block ceiling. `data/local/speed50-boundary/`: standalone warp OPT00
on A4, axis and 50C, each twice. All 343 emitted rows per build matched
(SHA-256 `fe2d6ed848705c9b96b598c4564072b7f7ac90cd4432660734425ab6d095e5ab`).
Synthetic disjoint pairs, dimensions 6/7/12/16/31/32/33 × caps
0/1/2/4/8/32/128 × seven poses. At cap 128 all 49 accepted 18–128 steps;
22 reached 128. Tests cover returned bits and counters, not internal
Hessian resets, every intermediate state or resident MC. Diagnostic
256 A/A (runs 2–3) then ABBA (4–7) with K=16, retain controls separately.
Speed50C result: A/A wall 7.8281/7.6766 s (1.97% spread), search
6.0559/6.0780 s. ABBA wall 7.6265/7.5261/7.5286/7.5297 s; pooled
33.78 → 34.01/s (+0.67%; pairs +1.33/+0.014%). Mean search 6.097 →
6.047 s (−0.81%), below the predeclared 1.5% gate. All six matched
523,194,362 evaluations and stored digest. Stop expansion; keep A4's
scratch-based update. No gain established beyond run variability.
Speed50B diagnostic first: keep A4 PTX and 16 active slots, record bounded
per-chunk snapshot deltas and owner finish/extract/relaunch timestamps.
Check counter sums and actual block width before estimating imbalance.
Do not equate cumulative event time, elapsed host wait, or tail with GPU
execution/idle. Compare off/on against A/A noise (≤2% overhead target),
verify identical work and stored outputs. No Speed29 share extrapolation.
Speed50A: A4 10k owner commit/ack averaged 14.22 s. Reject waiting for a
whole wave to form a commit group; the contract allows only already-ready
successes, max 32, no added wait. Explore doing already-permitted useful
owner preparation before the next ready-only drain, not early release of
credits. Require error-prefix preservation, no new permits before credits,
no missed drain at EOF or on cancellation, and a measured wall benefit.
Writer-thread commit with a new durability gate is deferred pending review.
Cross-review: first reproduce a failed writer send masking queued successes
and the original writer failure in A4. On submit failure process only the
available valid prefix through the normal sync/credit path. Test stale and
disconnected channels and combined commit failure. No drain scheduling
change until this is resolved; any delayed-drain experiment must flush before
blocking verification, credit checks, admission backpressure and error exits.
Speed50A isolated review: returned test explicitly expected a simultaneous
fatal preparation cause to disappear on held commit failure. Reverse that
assertion, reproduce and preserve both diagnostics before considering a
pilot. Check the same pattern at finish_preparation/admit exits. Keep this
experiment separate from the failed-send correction and product candidate.
Reproduced (`speed50a/red.log`): only `interrupted at before_seal` was
returned. The isolated fix retains the held commit error/code and appends
the preparation or admission cause. The focused test now passes for both
fatal preparation and ordinary rejection with an injected seal failure,
zero commits, and the existing valid-prefix case. No timing claim.
Speed50base rehearsal: merge only A0's two failed-send deltas onto E1/E2
+ axis, without delayed drain. Extend to inline failure and test production
capacity-one channel; require healthy prefix durability, zero credit release
on failed sealing and preservation of writer errors. Then run GPU parity
and SIGKILL replay against the frozen executable.
Speed50base passed 115 screen tests (including both failed-send tests),
8 DB tests, strict CLI lint and 256 GPU nine-mode parity. SIGKILL: 112
reused, 32 retried, 112 unstarted; 256 single commits, 288 intents, peak
32 open. A4 signature matched, 523,194,362 final evaluations, zero failures.
Speed50rc rehearsal: combine that host with the six extra scratch barriers,
matching device sources, PTX, manifest and notices. Exclude delayed drain,
profilers and rejected optimizations. Run workspace, examples, release,
focused GPU checks and replay on this exact combination before promotion.
Speed50RC `6c6e0cef95b1faf21e8e805b6a781620af9317d6e618f2bb52b290cc692a3c67`:
workspace 1,189 passed/100 ignored, examples 10+17 and focused GPU 5+2+8+5
passed, fmt/Clippy/release/status/help clean. 256 full-nine signature matches
A4. SIGKILL after 136 intents: 112 reused, 24 retried, 120 unstarted;
280 intents, 256 single commits, peak 32 open, 523,194,362 final evaluations.
The separate strict standalone Block retry test is not part of this suite
and remains unresolved. Compare frozen A4 vs RC directly on 10k ABBA,
K16 in both arms; no delayed-drain optimization in either binary.
RC 10k ABBA (`speed50rc-10k/cuda/report.csv`): 279.471/279.301/279.938/
278.659 s, pooled A4 35.834 vs RC 35.763/s (−0.20%, pairs +0.06/−0.46%).
Mean search 244.119 → 245.025 s (+0.37%), between calls 31.964 → 31.591 s.
All four: 10,000 completed, zero failed, 20,423,123,657 evaluations, 30,000
stored poses, same Speed46k digest. No throughput gain established. RC needs
29.619 s less wall per 10k to reach 40/s. Keep separate from A4's 100k run.
Selective integration: copied the RC host, CUDA sources, generated PTX,
manifest and notices after checking the prior tree. The initial integrated
help exposed internal scheduling flags and failed the public-help contract.
Restore RC help and explicitly test that `--verify-overlap` stays hidden.
Only the minimum-budget diagnostic differs from RC executable sources. Rebuild
and verify separately; binary-bound journals must use their original binary.
No delayed drain, census, five-vote or geometry reuse experiment included.
Integrated main (2026-12-22), binary `a9c4db0c3e45761f22e70cbfe30048296de828b350484f8f09df9c9ad38d00e3`:
fmt, strict Clippy, workspace 1,189 passed/100 ignored, examples 10+17,
release/status/help and 20 focused live GPU tests passed. Full-nine signature
matched A4. SIGKILL at 144 intents/112 commits, 112 reused, 32 retried,
112 unstarted; 288 intents, 256 unique commits, 2,304 poses, 523,194,362
final evaluations, zero failures.

### Speed50 integrated main — 100,000 unique ChEMBL 35 tasks

`speed50-main-100k/cuda/1-B`, same binary as above, K16, durable ext4,
32 warmups and subsequent readback excluded. One uninterrupted fresh run:
2,779.129 s, **35.9825/s**, 100,000 completed, none reused, failed or
cancelled. All stored signatures matched the Speed33 per-ID oracle; 300,000
stored poses, 204,230,590,901 evaluations. Journal audit: exactly one
intent → observed → db_commit per ID, peak 32 open, final zero, credits
released. Parquet 358,034,641 bytes, SHA-256
`473579899a7fc8a46d3b4a6f268ec62e63ca21910856153959fceba64d023b95`.
6,250 packed launches, no OOM split. Host search-wave wall 2,433.215 s,
profiled gap 321.814 s, owner ack 136.500 s. Overlapping sync times are
not additive. Mean GPU telemetry 86.21%, 2,100 MHz, 286 W, 85.15 °C.
40/s requires 279.129 s less wall. This single scale run is not a paired
speedup over A4, nor a comparison of all nine modes on the whole cohort.
Standalone corrected Speed50A passed fmt, strict CLI lint, 110 screen and
8 result DB tests. Speed50A1: recheck grouping on the same E1/E2 + axis
+ failed-send baseline, including combined writer failures. Require CPU,
SIGKILL and work parity before performance comparison. Compare actual sync
counts and wall, not just the number of replies held.
A1: corrected the two-task backpressure fixture for E2's row-based scratch
and output partition. 24 focused tests + 8 DB tests passed. GPU SIGKILL
112 committed/144 started, 112 reused, 32 retried, 112 unstarted. Peak 32,
256 distinct commits, 2,304 poses and 523,194,362 final evaluations matched.
Compare base vs A1 on identical axis PTX, K16, 256 ABBA; neither includes
the subsequent scratch barriers. This is a host scheduling experiment.
A1 256 ABBA: 7.580/7.180/7.278/7.477 s, pooled 34.00 → 35.41/s
(+4.14%, pairs +5.57/+2.74%). Both journal commit and checkpoint sync
counts 32 → 17 per run, still 256 durable task commits; mean owner ack
0.382 → 0.192 s, between calls 0.795 → 0.545 s, search −0.37%.
All four runs matched 523,194,362 evaluations and the stored Top3 digest.
A1 1,024 ABBA/BAAB: pooled 35.269 → 36.319/s (+2.98%; pairs
+2.69/+2.45/+2.67/+4.11%). Mean wall 29.034 → 28.195 s; gap
3.081 → 2.242 s (−27.25%), owner ack 1.419 → 0.760 s (−46.47%).
Commit and checkpoint syncs each 128 → 65, 1,024 durable task commits.
Search +0.08%, all eight matched 2,090,955,893 evaluations and Top3
digest. Expand the same two frozen binaries to 10k ABBA at K16.
A1 10k ABBA (`speed50a1-10k/cuda/report.csv`): frozen base vs A1,
277.686/272.962/269.314/279.279 s. Pooled 35.909 → 36.882/s (+2.71%,
pairs +1.73/+3.70%). Mean search +0.56%; between calls 32.103 → 23.278 s;
owner ack 13.852 → 8.445 s; journal commit syncs 1,253 → 629. Total sync
time rose 71.44 → 82.12 s, including overlapped intents. Every run matched
20,423,123,657 evaluations, 30,000 stored poses and Speed46k digest.
Not a current main measurement. Rehearse the three-file change against
integrated main with scratch barriers; independent failure/credit review,
full-nine and replay checks before promotion. No additive gain assumptions.
A1 promotion veto: the scripted writer error leaves the sink open, whereas
`result_db::append` takes it before validating a row and `seal_group` refuses
a closed sink. Holding a ready reply across preparation extends the interval
in which a later append failure or interruption can force a retry. This is
not loss of an acknowledged commit, but violates the no-extra-delay gate.
Keep immediate ready-only drains on main. Isolated `speed50-poison` compares
immediate vs held schedules with an invalid artifact set in the actual append.
Reproduced in `speed50-poison/poison.log`: task 0 was ready, then task 1's
invalid artifacts closed the sink during preparation of task 2. Immediate
drain recorded one commit; held drain recorded zero and reported a secondary
closed-database seal failure. Both preserved exit 9 and the original cause.
Reject A1 despite the 10k improvement. This controlled test exercises the
actual DB append error path, not disk exhaustion or loss of a durable commit.
The isolated `speed50a-rc` rehearsal also passed 118 screen + 8 DB tests,
256 full-nine parity against integrated main and one SIGKILL replay (112
reused, 32 retried, 256 committed). These checks did not inject the later
append failure and do not override the veto. The integrated 100k run uses
immediate drains, not `speed50a-rc`.
Speed50D: prioritize a potential warp read/write hazard over vote reduction.
The moving list may include the child used to define a joint axis. A4
synchronizes only block mode after axis reads. Test a separate unconditional
group barrier before moving writes, preserving arithmetic. Check generated
PTX, live CR06/07, gradient probes and 256 nine-mode parity independently
of any vote optimization. No observed output corruption claimed. For the
A-only five-vote maximum hypothesis, keep all samples including slow ones;
pre-mask operation counts do not establish improvement.
Speed50-axis: isolated pre-write barrier PTX `cac13410eb08eba68f1462d95818ff6461e9205d0c3bd6f87d3ecd6291e9ca4c`.
MC 128 registers/1,424 local bytes/four-block ceiling unchanged. CR06 2/2,
CR07 8/8, 144 norm/effort records, 1,683 initial chart components and 256
nine-mode results (2,304 poses, 523,194,362 evaluations) matched A4.
This does not prove race freedom. Measure barrier cost separately in 256
ABBA vs A4 with K=16 in both arms; correctness is not conditional on speed.
Axis 256 ABBA: 7.638/8.117/7.593/7.678 s; pooled 33.43 → 32.59/s
(−2.51%; pairs −5.90/+1.12%). Mean search wall 6.042 → 6.076 s (+0.57%);
no consistent direction. Identical 523,194,362 evaluations and stored digest.
Axis 1,024 ABBA/BAAB: pooled 34.702 → 34.758/s (+0.16%; pairs
+1.665/−0.684/−0.672/+0.367%). Mean search 25.117 → 25.157 s (+0.16%).
All eight runs matched 2,090,955,893 evaluations and the Speed46 stored
artifact digest. No consistent throughput effect; retain the barrier in the
integration candidate as a correctness precaution, not a speed improvement.
Evidence: `data/local/speed50-axis-confirm/cuda/report.csv`.
Axis review: the parsed branch includes its child. A4 warp readers lack
explicit ordering against the child store; axis PTX lines 71945 and 86391
contain full-mask barriers. No observed corruption; do not assume signed
zero is bit-invariant. Audit the analogous L-BFGS and first-order scratch
read→overwrite sites separately: scalar shuffle is not a memory fence.
OPT00 reset already synchronizes. Speed50-sync isolated plan: add five
warp-only pre-overwrite barriers for L-BFGS and first-order, plus a group
barrier for both warp and block before rewriting the previous trial chart
(rejected rotation can skip evaluation). Rebuild PTX, check resource use,
CR06/07, norm/chart probes, 343 boundary rows and 256 full-nine outputs;
measure the hot per-trial cost separately.
Speed50-sync PTX `f1c702d045b05ab580608044db5d51f1198b10123e29471b4faab3ada96359d6`:
25 device-crate host tests, provenance, CR06/07 and comparisons passed;
144 norm/effort records, 1,683 chart components, 343 boundary rows and
256 nine-mode signatures identical (2,304 poses, 523,194,362 evaluations).
MC still 128 registers, 1,424 local bytes, four-block ceiling. These probes
do not establish race freedom or guarantee a rejected-chart retry. Compare
axis-only vs axis + scratch barriers at K16, 1,024 ABBA/BAAB.
`speed50-sync-cost`: pooled 34.158 → 33.930/s (−0.67%; paired
−1.83/+3.94/+0.29/−4.81%). Mean search 25.239 → 25.407 s (+0.67%).
All eight samples retained, 2,090,955,893 evaluations and identical stored
signatures each. No consistent direction; keep barriers for ordering, not
speed. Neither arm includes E1/E2 or A0; not a full RC timing.
Targeted retry gate (`data/local/speed50-retry/`): identical sync PTX,
3PTB and 1HSG × 16 starts × warp/block × BFGS/L-BFGS. At one iteration
and radius 0.01 rad, check `line_search_steps - (evaluations - 1)` against
CPU-predicted rejected steps and compare all returned FP32 bits, including
signed zeros, against a repeat and a control starting at the first in-chart
step. This exercises retries but cannot prove memory-race freedom.
First strict run FAILED: six mappings passed before 1HSG OPT00 block,
pose index 6, differed on repeat only in gradient norm (403.2734 vs
403.27338, one FP32 ULP); 16 line-search steps and two evaluations both.
Do not relax the test. Compare repeated tight and direct-control runs on
axis-only and sync PTX with full and disjoint pair lists; the standalone
kernel uses atomic gradient accumulation, unlike ordered resident MC.
Keep any synthetic pair ablation separate from the original fixture.
`speed50-retry-diag` 1HSG, 20 repeats against each mapping's own initial
batch, 16 poses × two optimizers × tight/non-rejecting steps. Full 786
pairs: block differences 290/1,280 axis-only and 249/1,280 sync, including
without retries; warp differences 0/1,280 each. Max norm difference two
ULP, not an upper bound on other fields. Synthetic 18 disjoint pairs:
0/1,280 each build/mapping. Consistent with atomic accumulation order, not
causal proof (pair count also changed). Strict test remains failed. Split
fields and measure full-list physical differences and counter changes next.
Full-list 1HSG follow-up (`fields.log` per build): 561/2,560 block repeat
comparisons differed in at least one field; translation 128, quaternion 113,
torsion 29, gradient norm 331 (overlapping counts). Maximum absolute component
deltas 5.82e−11 Å, 3.73e−9 (quaternion), 3.73e−9 rad respectively. Energy,
box violation, status and work counters unchanged. Warp 0/2,560 differed.
These are one-iteration comparisons only. Test default chart at 8/32/128
iterations, same 16 starts × 20 repeats per build/mapping/optimizer; measure
receptor-frame displacement vs first solve, not crystal-pose accuracy.
Long repeat gate FAILED for standalone Block. Among 7,680 comparisons,
3,840/3,840 Block results differed and 0/3,840 Warp results differed by
Rust value comparison. At cap 128 BFGS median/P95/max direct heavy RMSD
axis 0.158/1.541/2.106 Å, sync 0.144/1.620/2.060 Å. Max absolute total
energy deltas 4.356/4.176. All 13 ≥2 Å comparisons came from start index 4;
not 13 distinct molecules. Sync BFGS 118/320 termination and 319/320
evaluation-count differences. L-BFGS sync max RMSD 0.548 Å at 128. No
numerical-failure status. Do not claim block reproducibility. Next isolate
atomic ordering with the same 786 pairs and unchanged block energy reduction;
audit reachable product mappings before making a policy change. No silent
mapping fallback or default scientific change. `speed50-retry-diag/long.rs`.
Mapping scope: `resolve_cuda_local_opt_mapping` in `fd-cli/src/dock.rs`
restricts automatic host MC to warp/thread or an explicit error even when
`select_execution_mapping` favors block. Confirmed by rerunning
`automatic_cuda_mapping_requires_a_feasible_supported_shape`. The explicit
block request supports host-controlled opt00/opt01, not resident MC. Mapping
identity is not a guarantee of repeatable numerical results.
Speed51-block diagnostic: same 786 pairs, block of 128, uniform tail tiles,
three shared staging planes, barriers before and after lane 0 scatters in
ascending pair order. Retain the original atomic helper in this control.
The actual block evaluator (`eval_chart_pose_boundedKb1`, Speed50 PTX
95322–95323) emits `add.f32` without `.ftz` and a CAS loop, not native
floating-point atomic add. Host fold tests model order, not CUDA atomics.
Check shared bytes, strict chart control and long repeat deltas. Diagnostic
only: not a throughput candidate or a change to the default mapping.

Speed51 serial control (`84777487bfbc522107e60670de073a748d80a395ab6478a9e2c1b582c65103b1`):
1HSG Block differences vs first solve fell from 1,920/1,920 (sync) to
0/1,920; warp remained 0/1,920. At cap 128 maximum repeat RMSD fell from
2.059574 Å (BFGS) and 0.548427 Å (L-BFGS) to zero. All eight strict chart
retry cases and the cooperative CPU/thread comparison passed. Static shared
bytes 32 → 1,568. Strong evidence for scatter ordering, not proof against
other races; equality here uses Rust results plus energy bits, not every
scratch bit. These are repeated starts, not independent targets or crystal
accuracy. No main change. Next: compare parallel endpoint ownership against
this serial oracle, preserving per-atom pair order and global atomic arithmetic.
Require identical per-start outputs, counters, chart controls and unmodified
warp paths; measure end-to-end solve time separately from repeat testing.
The first proposed owner patch targeted `cooperative_grid_entry`, not the
local optimizer; discarded without applying. `speed51-owner` instead extends
the serial `eval_chart_pose_bounded` control with staged endpoint indices,
owner `atom % 128` and ascending interleaved A/B slots. Compare all 3,840
reported LONG rows against the serial control. Rows include scalar summaries
and within-build pose differences, not raw cross-build pose components.
Owner PTX `441410f40c05184deab39222cd350d4fa28a105c75b3603962926e1aa23eb898`:
all 3,840 rows matched serial; zero observed repeat changes for both mappings,
eight strict retry cases and the CPU/thread control passed. Static shared
2,592 bytes, BFGS/L-BFGS registers 212/194. Next compare serial vs owner
ABBA on 1HSG, 16 and 256 starts, both solvers, cap 128. Warm each shape;
compare raw pose and scalar bits, counters and termination outside timed calls.
Measure workspace solve wall and device events, not full docking throughput.

Speed51-pair release ABBA: 544 distinct (batch size, solver, start index)
keys, each with 16 identical output records across both implementations
(including warmups). Three timed calls per shape per arm visit. Serial →
owner mean solve seconds: 16 BFGS 4.646 → 3.588, L-BFGS 5.339 → 4.117;
256 BFGS 4.907 → 3.782, L-BFGS 6.029 → 4.687. All eight paired ratios
1.286–1.298×, with identical per-shape effort. Not a speedup over main.
Next compare the original unordered block kernel to owner on the same ABBA
harness. Record actual evaluations and wall because trajectories may differ;
check owner bits against the serial oracle, not against unordered output.

Original PTX vs owner ABBA (six timed calls per shape and arm):

| starts / solver | original → owner wall s | ratio | mean evaluations original → owner |
|---|---:|---:|---:|
| 16 BFGS | 0.2455 → 3.5893 | 14.62× | 10,796 → 12,111 |
| 16 L-BFGS | 0.2378 → 4.1160 | 17.31× | 9,015 → 8,255 |
| 256 BFGS | 0.3545 → 3.7819 | 10.67× | 171,833 → 199,846 |
| 256 L-BFGS | 0.3170 → 4.6857 | 14.78× | 129,561 → 165,990 |

Device event ratios follow wall ratios. Actual work differs, but even the
16-start L-BFGS case with fewer evaluations regresses severely. Reject the
full endpoint scan for production; retain the serial oracle. Next investigate
an immutable per-ligand endpoint index for standalone block solves, with
ascending incident pair order, checked workspace accounting and no changes
to resident MC. Compare against the oracle and original, not just the scan.

Speed51-index isolated experiment: only the two block local solver entries
receive a trailing read-only u32 pointer. Layout: `na+1` relative offsets,
then `2*np` ascending `(pair << 1) | side` entries. Check sizes, offsets,
launch mapping/name, capacity, context and lifetime. Stage XYZ per 128-pair
tile. A sole owner folds into registers with explicit FP32 adds (including
zero) and stores once per atom per tile. This is a separate variant from the
CAS oracle; require generated PTX inspection and bit comparison. Eager index
allocation is diagnostic only; avoid charging other mappings for promotion.
Host preflight (`speed51-index/host-pre.log`, `lint-pre.log`): 117 passed,
27 ignored, strict fd-cuda lib/test Clippy passed. Includes CSR order vs brute
force, index/overflow rejection, byte estimates and mock driver argument and
lease checks. This used the old PTX for host-only checks, not a compatible
GPU build. The shared estimator also feeds heterogeneous and resident bounds.
Combined diagnostic in `speed51-index`: reject a missing block index rather
than silently using unordered CAS. Up to 128 atoms, each owner carries its
cursor and gradient across tiles; above 128 it uses a lower bound per atom
and tile. All lanes participate in both tile barriers. Before timing, check
the regenerated launch interfaces against Speed50, provenance, host tests,
CPU/thread agreement, long serial comparisons and strict chart retries.

Speed51-index PTX `7bf1d1f3149194d2902a10d43041181ccc800225a71eca1d50d9224add01822c`:
42 interfaces checked, only the two intended block signatures changed.
117 host passes/27 ignored, cooperative comparison and eight strict retries
passed. All 3,840 long rows matched serial; both indexed runs matched the
serial oracle on 4,352 output records including warmups (544 shape/start keys).
Release ABBA 1HSG, mean workspace call ms excluding warmups, six calls/arm:

| starts / solver | original → indexed ms | ratio | mean evaluations original → indexed |
|---|---:|---:|---:|
| 16 BFGS | 228.00 → 62.80 | 3.63× | 10,714 → 12,111 |
| 16 L-BFGS | 267.03 → 91.99 | 2.90× | 8,706 → 8,255 |
| 256 BFGS | 324.64 → 72.98 | 4.45× | 171,782 → 199,846 |
| 256 L-BFGS | 341.90 → 118.12 | 2.89× | 133,041 → 165,990 |

Both pairs improved in each shape, but trajectories differ. Excludes setup,
index build/upload and full docking. Block static shared 1,568 bytes; 218/198
registers. **Not promoted**: non-block local bytes also rose (standalone warp
560 → 576; resident MC 1,424 → 1,440). This is not a traffic measurement.
Isolate the block pointer from non-block context layout and remove non-block
allocation/estimate changes. Test tile boundaries and >128 atoms on GPU.

Speed51 host isolation plan: preserve default constructor/byte estimates;
reserve the optional CSR before explicit Block CLI solves, including the
homogeneous chunk planner. For existing direct workspace users, allow a
checked first Block call to initialize the same immutable index once, before
any solve submission. Count setup in external wall, never report a failed
allocation as completed work. Check allocation/reuse and exact budget edges;
no implicit mapping change. Non-block users must not copy pairs back.

Device isolation: pass a zero-sized argument to non-block specializations
instead of adding a pointer to `OptCtx`. PTX `64ce3235b99e6dd408794f24993c20540a13747d87ed796b427ca1381529550d`
(manifest `92e15f95dcff9a2395318dc635fffa2c61267bcd4d23e47b4ae26cdd4dacbeed`)
passed the 42-entry signature check; only the two block entries gained
parameter 24. Driver attributes on the test GPU returned to 215 registers /
560 local bytes for warp BFGS and 128 / 1,424 for resident MC. Block BFGS
and L-BFGS use 216/196 registers, 560 local bytes and 1,568 static shared
bytes. Block bounded evaluator PTX now has zero CAS sites (was six), 41
`bar.sync` sites (was 39), no `.ftz.` modifier. Warp evaluator PTX text
still differs; matching attributes do not establish numerical or timing parity.

Boundary probe (`speed51-boundary`, serial vs initial indexed PTX `7bf1d1f3`):
1,728/1,728 records identical including FP32 output bits, termination and
counters. Both builds repeated each of the 108 groups with zero differences.
Each case: 16 starts, BFGS/L-BFGS, iteration caps 0/1/8, prefixes 0/1/127/
128/129/255/256/257 and full. 1HSG (49 atoms, 786 full pairs) had 864 FP64
energy checks per build. Synthetic 200 atoms (1,071 full pairs) had 864
records per build, with nonzero high-index contributions and a high/low
energy decomposition check, not a CPU reference. Prefixes are diagnostic,
not production chemistry. Device-only isolation (`64ce3235`, still eager
host allocation) matched both original indexed and serial outputs on all
1,728 records, with no repeat mismatches in 108 groups. Device-only CR07
8/8 and live MC lifecycle 5/5 passed, including ordered tail replay,
concurrent/solo comparisons and abort/drop. These tests do not establish
full screening parity or throughput. Repeat after host isolation and compare
all nine stored modes for 256 tasks against integrated Speed50.

Combined host/device isolation (`64ce3235`, lazy CSR): boundary records
1,728/1,728 matched serial with no repeat differences. In the separate
1HSG release ABBA, 4,352 candidate records including warmups matched the
serial FP32 outputs and counters. Six timed workspace calls per arm/shape:

| starts / solver | original → isolated ms | ratio | mean evaluations original → isolated |
|---|---:|---:|---:|
| 16 BFGS | 249.26 → 66.85 | 3.73× | 10,660 → 12,111 |
| 16 L-BFGS | 192.10 → 95.21 | 2.02× | 8,202 → 8,255 |
| 256 BFGS | 352.32 → 75.34 | 4.68× | 171,432 → 199,846 |
| 256 L-BFGS | 344.79 → 119.85 | 2.88× | 134,738 → 165,990 |

Both pairs improved per shape. First-use index setup occurs during warmup;
this does not measure cold starts, matched trajectories, docking accuracy
or resident screen throughput.

Combined candidate: 118 fd-cuda and 268 CLI host tests passed; live allocation
and reuse 2/2, cooperative CPU/thread comparison, eight chart retry cases,
3,840 long comparisons, CR07 8/8, MC lifecycle 5/5 and CLI GPU 5/5 passed.
The packed 256-task run matched all 2,304 Speed50 mode signatures and
523,194,362 evaluations. On 2026-12-23 selected host, device, generated PTX,
manifest and notices for the working tree with focused CR01 and CR06 tests;
excluded diagnostic dump harnesses. Integrated `4a45861359c7d2a3630bfa6c15ee2c52bd56b69720c5d5e22d43e1761e0269fd`
passed fmt, strict workspace Clippy, 1,195 workspace tests (102 ignored),
10+17 example tests, release/status/help and 23 focused GPU tests. The 256
nine-mode signatures matched Speed50, 523,194,362 final evaluations. SIGKILL
at 144 intents and 112 commits: 112 reused, 32 retried, 112 not started,
288 final intents, 256 unique commits, no failures, peak 32 open and final
zero. Next test for resident regression: integrated Speed50 vs Speed51,
32 warmups each then durable 10k ABBA, K16, all samples and work retained.
This tests a different path from the explicit Block speed comparison.

### Speed51 integrated resident comparison and Speed52 plan

`speed51-main-10k/cuda/report.csv`: 276.018 / 279.102 / 279.040 / 279.423 s
ABBA, pooled Speed50 36.0075 → Speed51 35.8332/s (−0.484%; pairs −1.105%
and +0.137%). Mean search-wave wall 242.769 → 244.052 s, profiled gap
32.013 → 32.159 s. All four fresh runs completed 10,000 tasks, 30,000
stored poses, 20,423,123,657 evaluations, same Speed46k digest, zero failures
or cancellations and all credits released. No consistent directional effect
across two pairs; not an equivalence test. At 40/s the 10k budget is 250 s,
29.071 s below Speed51. Do not extrapolate Block speedups to warp MC.

Speed52: independently assess ordered resident pair replay and dense BFGS
for work that can be removed without changing FP32 order, exact-zero masks,
trial count, durability or device ownership. Reject proposals that duplicate
prior negative experiments. Require numerical controls and a 256-task paired
pilot before expanding any new candidate.

Speed52A first review ended without a recommendation. Speed52A1 plan:
software-pipeline **only** the staged replay by reading the next valid
32-pair tile's XYZ before folding the current tile. No extra global storage,
no repeated or out-of-range loads. Keep dynamic zero masking, owner election,
full-warp collectives and A→B barriers unchanged. This tests load latency,
not fewer votes or shuffles. Inspect generated PTX for actual load placement
and check register/local costs; reject if not pipelined. Require unchanged
numerical probes, full-nine and effort, both 256 ABBA wall pairs positive
and mean search at least 1.5% shorter before expanding.

A1 PTX `8bd33dd3f36bd05cb7e3ee0eceada7379e535a250443105f21b1abc34af95dd5`:
three guarded +128-byte loads at 88454–56 precede the current fold at
88481, with carry at 88669–71 after both barriers. No local load/store
or call in that PTX loop; SASS scheduling not checked. MC resources remain
128 registers, 1,424 local bytes and four-block ceiling. 27 device host
tests, CR06 3/3, CR07 8/8, 144 norm records, 1,683 initial chart components,
343 standalone boundary rows and 256 full-nine signatures passed. The
standalone boundary test is a regression control, not staged replay coverage.
A1 256 ABBA (`speed52a1-pilot/cuda/report.csv`): wall 7.4282 / 7.4260 /
7.5873 / 7.6473 s, pooled 33.9625 → 34.1032/s (+0.414%; pairs +0.030%
and +0.790%). Mean search 5.99761 → 5.94761 s (−0.834%), below the 1.5%
threshold. All four runs matched 523,194,362 evaluations and the Top-3
digest. Do not expand or integrate. Use unmodified Speed51 for Speed52B.

Speed52B plan: CPU census on the first 256 and 10k packed rows using native
kinematics. Schedule each joint one level after its latest earlier conflict
(moving sets intersect or either moves an axis endpoint of the other).
Compare serial sum ceil(moving/32) with sum ceil(level items/32), weighted
by actual Speed51 evaluations. Require ≥25% reduction in both sets before
considering a GPU pilot. This structural bound assumes nonzero rotations;
it is not elapsed time. Prior standalone trials: see
[Hessian layout and fusion](../benchmarks/results/vina127_reference/DENSE_BFGS.md)
and [trigonometry and torque](../benchmarks/results/vina127_reference/TORSION_COST.md).
Native `speed52b` census (Speed51 per-ID weights) gives 47.52%/47.54%
fewer modeled rounds for 256/10k. A joint's own child can be in its write
set; do not split a joint across independent axis-read rounds. Packing whole
joints up to 32 items in stable level order and isolating oversized joints
still gives 47.45%/47.37%; grouping only adjacent joints gives 9.12%/8.82%.
Pilot whole-joint packing. An oversized joint must load its axis once before
any write. Preserve every atom operation including child and signed zero.
Only the staged ordered warp path may use the plan. Validate uniform votes,
rebind, byte bounds and output bits before measuring. No time inference
from these counts.

Speed52B1 host review: validated CUDA descriptors may have empty moving
sets. Dropping them unconditionally would skip serial angle and current-axis
validation. Require a zero-round marker on initial upload and rebind for
any such ligand and serial torsion application when marked. This preserves
the ordered pair path. Both sides now implement the marker in isolation;
a null plan under staged execution rejects the evaluation. The pilot needs
an additional `4*(1+nt+2*total_moving)` bytes per staged workspace, not per
chain. `screen_admission_adds_pair_staging_only_for_ordered_resident_mc`
expects pair-stage bytes alone in the baseline. Isolated CPU-only admission
test `speed52b-budget` passed on 1HSG (14 joints, 158 moving entries):
2,414,592 bytes pair staging plus 1,324 plan bytes at 256 chains; 4,829,184
plus the same 1,324 at 512. This verifies estimates, not allocation traces
or measured VRAM. Host 123 passed/28 ignored including 200 symbolic trees,
empty-joint marker and packing tests. No changes on main.

B1 PTX `9be1f6bb44c358c79e34c43d99c6d4905a886b61c6f7e0c9d4779a6b26b78ca2`
passed 28 device host tests, ABI/provenance and the live ordered endpoint
test. MC registers 128, local 1,424 → 1,528 bytes, four-block ceiling.
**Stop before timing:** the 90 zero-step norm records matched but 54/54
multi-step records differed in work counters (27 each 3PTB and 1HSG,
including split runs). First mismatch at row 10: 3PTB chain 0 four-step
1,234/201 evaluations/iterations → 1,074/276. Compare forced serial vs
scheduled torsions under the same B1 PTX, keeping pair staging enabled.
`speed52b-serial` result: forcing serial via the round-count marker produced
identical 144 records to scheduled mode; both differed from Speed51 on all
54 multi-step records. All 1,683 initial chart components matched in both
modes. Scheduling itself is not required to reproduce the discrepancy.
Next compare 0/1 proposals at iteration caps 0–8, 12, 16, 32, 64 and 128
on the same starts to localize first divergence; no timing.

Caps experiment: serial and rounds produced identical 504 records, 384
different from Speed51. At zero proposals, cap 0 matched; cap 1 changed
energy/norm and gradient on 2/9 3PTB and 1/9 1HSG despite identical output
pose, counters and RNG. Cap 2 already changed poses. PTX inspection found a
candidate in the bounded evaluator's quaternion product x: Speed51 rounds
`a.x*b.w` then fuses `a.w*b.x` (86659–60); B1 rounds `a.w*b.x` then fuses
`a.x*b.w` (86945–46). B2 diagnostic pins x to the Speed51 FMA chain in
staged mode only. Require all 504 cap records and earlier gates before timing.
B2 PTX `ca5851b319ad83d22e488e6cdbdbbe328fd58ebecae06ecd3c225664e7c35884`:
after stripping comments and blank lines, only the operands of `mul.f32` and
`fma.rn.f32` at 86945–46 changed vs B1. Initial harness stopped after the
provenance test because `probe/` did not exist. Create it before copying;
resume against the same hash-checked artifacts. Not a GPU test failure.
B2 resumed: all 504 cap rows, 144 norm/effort rows and 1,683 initial chart
components matched Speed51. However CR06 failed 1HSG OPT00 batch 16:
thread −16.014291 vs warp −15.861326, delta +0.152965 exceeds the +0.1
one-sided limit. No pilot. PTX showed the same commuted x product in the
separate nonstaged warp, steric and block specializations. B3 tests the
Speed51 order in every bounded evaluator, without changing test limits.
Recheck the serial Block oracle in addition to CR06/07 before timing.

B3 isolated PTX `4d26f6155d362eef8596b2852e1d666e58888b4dc565ae2eec45d196618d3af9`,
binary `7cac47d97463269cffb8545dfcbcc59d4173ef91b24565686198659a0e09ee64`.
Host device tests 28/28; CR06 3/3, CR07 8/8. 1HSG OPT00 batch 16
thread/warp means returned to −16.0143/−16.0466. Exact checks passed:
504 cap rows, 144 norm/work rows, 1,683 initial chart components, 343
standalone Warp rows, 1,728 standalone Block records vs serial oracle, and
256 full-nine tasks (2,304 poses, 523,194,362 evaluations) vs Speed51.
MC 128 registers, 1,528 local bytes (+104), four-block ceiling unchanged.
Proceed to a 256 ABBA pilot only. These checks do not establish arbitrary
post-torsion coordinate equality or cross-device reproducibility.

B3 256 ABBA pilot after separate warm-ups: 7.27637/7.12600/7.13358/7.37880 s.
Pooled Speed51 → B3 34.9365 → 35.9057 tasks/s (+2.77%; pairs +2.11%,
+3.44%). Mean search 5.76612 → 5.60230 s (−2.84%). Each run matched
523,194,362 evaluations and the Top3 digest. Aggregate sync also dropped
1.780 → 1.670 s; not a kernel-only gain. Pilot passes; next 1,024 ABBA/BAAB
with unchanged budgets, durable overlap and paired work/pose checks.
The first 1,024 attempt stopped on the first measured Speed51 arm: the
harness still expected the 256 evaluation count. Its manifest recorded the
correct 2,090,955,893. Preserve the incomplete attempt separately and rerun
the entire sequence in `speed52b3-confirm2` with size-indexed exact counts.
Independent Sonnet review was interrupted before findings; not a pass.

B3 1,024 ABBA/BAAB: all eight runs matched 2,090,955,893 evaluations,
3,072 poses and the Speed51 digest. Mean search 24.7414 → 23.9994 s
(−3.00%, faster in 4/4 pairs) but pooled 35.0086 → 35.0793 tasks/s
(+0.20%; pairs −0.97%, +1.78%, +1.97%, −1.80%). Mean aggregate sync
9.483 → 11.237 s, gap 3.546 → 4.146 s. Keep all rows; sync overlaps
search and cannot be subtracted from wall. No consistent end-to-end win.
Run 10k ABBA to resolve whether the consistent search change translates
to durable throughput; no promotion based on search alone.

B3 10k ABBA: 303.463/290.080/286.998/281.387 s; pooled 34.1968 →
34.6574 tasks/s (+1.35%, pairs +4.61%/−1.95%). Mean search 243.092 →
235.779 s (−3.01%, both pairs faster); gap 46.241 → 49.659 s. Aggregate
sync declined across the sequence (174.918/128.310/116.670/74.966 s),
not additive to wall. All four runs matched 20,423,123,657 evaluations and
30,000 stored poses by digest, failures zero. Hold promotion. One reverse
10k BAAB block to balance order; pool all eight runs, report each pair,
no sample rejection. Do not infer an end-to-end gain from search alone.

B3 reverse 10k BAAB: 271.004/279.466/279.230/272.208 s, pooled
35.7976 → 36.8181 tasks/s (+2.85%). Across **all eight** measured runs
(identical 10k IDs, not 80k unique), pooled 34.9789 → 35.7051 tasks/s
(+2.08%, pairs +4.61/−1.95/+3.12/+2.58%). Mean wall 285.887 → 280.072 s;
search 243.666 → 236.127 s (−3.09%, all four pairs improved). All eight
matched 20,423,123,657 evaluations and the stored Top3 digest per run.
Advance to pre-integration validation only. The pooled candidate still needs
30.072 s less wall per 10k (+12.03% throughput) for 40/s. Do not select
only the faster reverse block. Before integration check staged coordinate
boundaries, empty/oversized joints, rebind, ABI and deployment notices,
full regressions and recovery; independent review remains incomplete.

B3 preflight: CLI `only_the_ordered_trial_budgets_pair_staging` retained
its old pair-only expectation (257,956 vs 258,464 bytes). The difference
is exactly 4 × (1 + 6 + 2 × 60) = 508 bytes for one plan. Update only the
isolated test to check the fixed plan plus chain-dependent stage at 16 and
64 chains; keep exact standard/OPT01, overflow and split checks. This is
an estimator check, not measured device memory. B3 isolated rerun passed
fmt, fd-cli binary tests (268 passed, 1 ignored), strict fd-cuda/fd-cli
lib/bins/tests Clippy and five live MC lifecycle tests. Next compare staged
Speed51 and B3 on synthetic 49/64/65/80-atom lists, fresh and rebound,
empty/32/33/69-item joints and ±0 inputs. Read final coordinate scratch
only for >64 atoms; smaller cases use shared storage (energy/chart only).

B3 frozen binary GPU SIGKILL replay passed: at interruption 144 intents,
112 commits. Resume reused 112, retried 32 and started 112 for the first
time. Journal audit found 288 intents, 256 distinct single commits, peak
32 open and zero at completion, credits returned. Fresh and resumed runs
matched the full-nine oracle (2,304 poses, 523,194,362 evaluations for
completed results); interrupted work is not counted in that total. Changed
policy rejected, finalized replay files unchanged. Not a power-loss test.

`speed52b-edge` synthetic initial evaluations: 84/84 energy/chart records
matched Speed51, including 42/42 fresh vs control comparisons (first control
fresh, then five rebinds 80→64→64→65→49→80). Seven active chains in nine
slots, no intra pairs, identity global pose, ±0 and mixed angles. Global
scratch for 65/80 atoms matched all 9,450 XYZ components; no direct read of
49/64 shared scratch. Not a nonfinite-input or arbitrary geometry proof.
Selected B3 sources, bundled PTX, manifest and notices into the working tree;
CR01 now checks 26 pointers + four counts for baseline MC and two additional
pointers for Warp MC. `speed52-integration/original` preserves prior files.
Integrated Speed52 (2026-12-23), binary `c3cb0bf45bf5335565c93c27135a0075cfbf8200c1c0ad2897294d58294c242c`:
notices, fmt, strict workspace Clippy, workspace 1,200 passed / 102 ignored,
27 example tests, release/status/help and 23 focused GPU tests passed.
Full-nine 256 result signatures matched integrated Speed51 byte for byte.
SIGKILL replay passed with the same 112 reused, 32 retried, 112 first starts,
peak 32 and 256 unique commits. Post-run checks compared the eight selected
files against B3 and frozen binary against the release output. The binary
hash differs from isolated B3, so measure integrated 10k ABBA separately.

Integrated Speed51 → Speed52 10k ABBA, 276.140/271.153/272.995/279.022 s:
pooled 36.0255 → 36.7547 tasks/s (+2.02%, pairs +1.84/+2.21%). Mean
wall 277.581 → 272.074 s; search 242.717 → 236.863 s (−2.41%). Each
fresh run matched the 30,000-pose Top3 digest and 20,423,123,657 evaluations;
credits released. Still 22.074 s above 250 s (+8.83% throughput needed).
Integrated Speed52 100k (`speed52-main-100k/cuda/1-B`, 2026-12-23):
one fresh durable run after a separate 32-task warm-up, excluding readback,
2,694.482266 s (37.11288 tasks/s). Search 2,351.419 s, gap 320.238 s,
aggregate sync 664.706 s (overlapping), 6,250 packed launches, no OOM splits.
100,000 unique completions, no reuse/failures/cancellations, 204,230,590,901
evaluations and 300,000 stored poses matched the per-ID oracle. Journal
recheck: exactly one intent → observed → db_commit for each input ID,
peak 32 open, final zero, credits released. Parquet 358,017,695 bytes,
SHA-256 `07576441f4a25485fa2ea2e29f2fc853bff989c5e73085f5593d6a4a6f7575fb`.
This is not a paired comparison against Speed50. Reaching 40/s requires
194.482 s less wall (+7.78% throughput); profile current costs before
choosing another kernel or host change.

### Speed55 — reproducibility and bounded input ordering

RTX PRO 6000 Blackwell, driver 580.196.07. Two CR07 checks (same seed and concurrent vs solo) × eight counterbalanced repetitions each for stock, isolated Speed54T ordinary and its ordered diagnostic. `data/local/speed55/repeat2`: 8/8, 7/8 and 8/8 paired passes respectively. Candidate ordinary repetition 4: 1HSG concurrent 3,520 vs sequential 3,503 evaluations. First harness invocation accidentally selected a `.d` dependency file after one stock run; fixed executable filtering and restarted the full diagnostic. Ordinary atomic additions are a hypothesis, not an identified cause. Keep stock PTX. `repeat55.py` accepts explicit test binaries.

`speed55.py` A original vs B host input sorting (active branches, atoms) inside each 32-task window; 32 warm each then ABBA. Same sealed binary as Panel G1. Ordered 1024×15×128, 9 calculated / 3 stored, durable journal, 32 credits, verification overlap 16. Every task signature matched Speed33 including effort and stored poses, peak 32. External manifest generation/sort excluded, not a product scheduler change. `bucket1` 256: wall 8.133/7.819/7.431/8.267 s, B pooled wall −7.01%, search −2.51%. `scale1024` 1,024: 70.885/73.457/73.281/74.518 s, **wall +0.92%, search +2.46%**, only one wall pair improved. Different load/clock regime, observed GPU memory already 49,609 MiB and utilization ≥99% throughout both measured B samples at 1,024; no inference of isolated utilization. Stop before 10k. No promotion or new 100k claim. Graph capture, persistent scheduling, grid locality and on-device interaction ranking have no qualified implementation from this experiment; require profiling and stream/lifetime and numerical review, not an inference from these host timings.

### Speed54T — isolated projection gate

`data/local/speed54t` paired full-warp backward torsion projections in the staged ordered path only. Regenerated PTX `6b58462e7fa463b2e5cde499a9a263ac2d79a1b57725698b0aa967394c020ecc`, unchanged live bundle `4d26f6155d362eef8596b2852e1d666e58888b4dc565ae2eec45d196618d3af9`. The RTX PRO 6000 Blackwell Max-Q driver returned 128 registers/1,528 local bytes and a four-block occupancy ceiling (128 threads, 4,480 dynamic shared bytes) for both resident variants, 216 registers for both standalone Warp variants. Not measured occupancy or spill traffic. Matched 144 norm/work, 504 cap and 90 initial chart records. CR-06 passed 3 tests; CR-07 passed 6 and failed 2 (`live_blackwell_cr07_resident_mc_and_bench` chain 11, concurrent multistream vs solo 10GS chain 5). Both failing tests use ordinary workspace invocation, not the exercised staged ordered path. No change to assertions. The qualification chain stopped before the standalone boundary, full-nine and timing gates. No speedup claim or integration.

Follow-up controls: stock CR-07 passed 8/8 once. An isolated staged-ordered diagnostic of the two failing scenarios passed 2/2. A separate ABBA repeat of the original two tests on bundled/candidate PTX passed all eight test invocations. Those repeats do not erase the initial failure or identify its cause. This was a correctness control, not throughput timing. Retain the original `qual.log` and control logs.

### Speed54 discussion — separate default search from empirical ranking

No product/ABI/PTX change. Local `data/local/speed54-discussion/` holds
`probe.rs`, `chem.rs`, `projection.rs` and raw samples. To reach 40/s on
the same durable 100k workload would require 194.48 s less wall (7.22%,
or 8.27% of search with everything else fixed). Do not add overlapping
stage counters. The suggested 48 outstanding tasks violate the 32-credit
contract. Measure blocking drain before verification permits separately;
a 15 live + 15 lookahead + two writer credit split might instead hurt
packing and is not adopted.

The backward torsion projection at `eval_chart_pose_bounded` is distinct
from Speed52 forward scheduling. A hash-checked 100k host census yielded
607,440 joints, 553,064 with 1–16 moving atoms. Fixed adjacent pairs both
≤16: 235,645; greedy: 246,495 across 96,412 ligands. These are counts, not
warp times. Prefer investigating two independent full-warp projections
before changing reduction width. Keep the XOR order, zero signs, degeneracy
checks and full-mask collectives; no timing or resource gate passed yet.

An **empirical-only** CPU probe on 20 rigidly translated poses measured
rebuilding `PreparedDirectEvaluator` per pose vs once per pool, warmed
ABBA BAAB, ten pools/sample. Mean ms/pool: 10gs 6.554→2.618, 1stp
3.898→1.724, 3ptb 2.795→0.939, 1hsg 6.533→4.057. EnergyBreakdown field
equality, not actual flexible-pool bitwise parity. Separate build/drop of
the empirical receptor chemistry cache averaged 0.31–0.72 ms per fixture
per build. A reusable direct evaluator for arbitrary validated Cartesian
coordinates still needs implementation and integration tests. These probes
exclude search and I/O and cannot improve the default Speed52 benchmark.

### Speed53 — GPU vs host, pre-experiment decision

Two separate Sonnet analyses: argue for reducing resident device work per
evaluation vs reducing host time between search waves, then cross-check
against the actual call sites and prior negative results. Same 100k run:
194.482 s is 8.27% of search or 60.73% of the between-call interval if one
alone supplied the whole saving. These are requirements, not estimates of
recoverable time. Even removing 130.228 s of owner acknowledgement alone
would fall short. Candidate selection (385.358 s), snapshot wait (1,904.728 s)
and tail (1,529.796 s) can overlap; do not sum them. No changes to search,
credit limits, ready-only draining, journal sync or FP32 ordering. Choose
one falsifiable experiment after review, with paired work/pose checks and
predeclared performance gates before expanding beyond 256.

GPU proposal A: isolated staged Warp MC boundary samples using pinned
cuda-oxide `debug::globaltimer` and `thread::smid` (source and importer
present; emitted instructions, timing resolution and runtime not yet checked).
Bracket the chunk call rather than a final store to cover early returns.
Sample both SM IDs; flag migrations, missing or reversed timestamps and
reject incomplete data. Infer concurrent observed chain intervals, **not**
hardware occupancy or idle cycles: a CTA can retain slots after some warps
finish. Contrast whole-block envelopes with live chain intervals. Validate
PTX placement, numerical gates and 8-task smoke before 256 ABBA. Reject
attribution on >2% pooled overhead or changed work/results. No default-path
instrumentation or inference that observed vacancy equals recoverable wall.

Host proposal B: Speed52 100k journal joined by ID in durable intent order.
Index modulo 16 = 0: 6,250 preparations mean 6.922 ms, median 6.843,
6,223 over 2 ms. Other 93,750: mean 0.462 ms, median 0.414, eight over
2 ms. Mean difference × 6,250 = 40.376 s, not a measured saving. Suspect
expired weak receptor reuse between waves; falsify on CPU with a scoped
owner-only strong anchor for the one pinned common receptor. Reject global
strong reuse and any uncharged retained molecule. Keep both verifications,
manifest and companion re-reads and digest checks. Require first-slot median
near 1 ms, identical results and effort, and unchanged credit/durability
semantics. No change to commit scheduling. Host-only pilot judged by
preparation and wall, not a reduction in CUDA search.

B prototype tests 21/21. The 64 MiB fixed reserve above a 1 GiB pool
threshold can reduce admission and the estimator rescans on each task;
not eligible for integration as-is. CPU 32 warm-ups matched (4,913 evals,
92 poses). First 1,024 control ended with 1,023 completions and one
`CHEMBL4557289` no_valid_pose (81 evaluations) under the small CPU budget.
Keep this case. Fresh ABBA requires exactly this terminal failure, work
and reason in every arm, checks all successful signatures and aborts on
any new failure. Do not interpret the CPU probe as production docking.

A isolated instrument: only Warp MC grows to 33 parameters. PTX lines
60934/60938 and 63455/63458 read SM ID and timer around the chunk body.
MC 128 registers, 1,528 → 1,536 local bytes, four-block ceiling. Diagnostic
buffers per 1,024-chain workspace: 32 KiB device plus 64 KiB pinned, not
in production estimates. CR06/07 3+8 passed; 504 cap and 144 norm rows
matched. Eight-task smoke 72 poses, 16,293,822 evaluations, 24 chunks;
minimum observed clock increment 32 ticks. Full-nine 256 matched 2,304 poses,
523,194,362 evaluations. 768 unique chunks, 786,432 chain intervals, no
missing or nonpositive intervals or endpoint SM changes. No occupancy
inference before the ABBA perturbation check.

Speed53A 256 control/trace/trace/control: pooled wall overhead −0.014%
(search 5.64944 → 5.64969 s); identical Top3 digest and 523,194,362
evaluations per run. Across 188 SMs peak concurrent chain intervals was
16 on every SM, mean 14.179/14.202 during each SM's observed union. Of
four times each block envelope, 7.458/7.449% was outside chain intervals;
end skew was 16.405/16.393% for one-step chunks and 5.092/5.094% for
13-step chunks. **Do not convert this to a speedup.** A separate sweep
falsified the assumption of ≤4 overlapping envelopes: peaks 7/8, >4 for
2.324/2.327% of SM-union time. The occupancy API's four-block launch
estimate is not a measured envelope limit. No claim about resource release,
preemption or actual hardware occupancy. Of total end-skew interval mass,
0.75/0.73% coincided with 16 observed chains and 31.39/31.52% with ≥14.
Clipping skew by (16 − observed) leaves 6.53/6.54% of 16 × SM-union time;
this is interval accounting, not an acceleration bound.

B CPU ABBA (1,024, excluding warm-ups): each arm 1,023 successes plus the
same failed ID, 2,999 poses and 164,810 evaluations. Mean total preparation
1.0324 → 0.6274 s but pooled throughput −1.71%; first-slot medians excluding
cold start 2.920/0.506/2.068/7.615 ms. Second B run misses the ~1 ms
criterion. Do not promote B or infer cache hits from wall times. B1 diagnostic:
count actual Arc identity matches across all prepares, avoid estimating the
same retained molecule twice, and repeat the CPU test with identical
budgets. A fixed reservation changing admission still blocks product use.

A rebuttal test (existing intervals only): per SM order CTA first stamps,
exclude initial four, report starts with ≥4 prior envelopes still open,
compare the lag to the last observed chain-count crossing 13→12 with the
lag to the most recent complete envelope end, and count starts for which
that crossing was not a block end. Treat equal timestamps separately. This
is not proof of issue utilization, resource reclamation, or preemption.
Four times envelope length is a normalization for skew, not slot capacity.
`speed53a-tools/rebuttal.py`: after excluding the first four starts per SM
and ties with another block start or chain end, 30,806/171,694 and
30,761/173,209 starts had ≥4 older envelopes open; none had >12 observed
chains. Of 143,033/145,670 starts with both prior events and a fresh
threshold crossing, median lag to latest block end was 1,120 ticks vs
146,272/147,072 to the threshold. This is not one-to-one resource matching.
Neither an exclusive whole-block wait nor immediate refill at 12 chains is
supported. Defer regrouping and warp priority. No product trace changes.

B1 CPU ABBA: 1,023/1,023 post-first owner preparations in each B arm
shared the same receptor Arc. First-slot medians after cold start were
8.006/2.059/2.066/7.988 ms. Across slots B fell gradually from ~2.07 to
0.39 ms, so reuse alone does not explain the entire first-slot penalty.
Mean preparation 1.106 → 0.893 s (−19.26%), wall 27.950 → 27.311 s
(+2.34% pooled throughput, +3.62/+0.99%). Each arm matched 164,810
evaluations, 2,999 poses and the same low-budget CPU failure. Do not
attribute the entire wall delta to reuse. No promotion: both B medians
missed the ~1 ms target and the fixed reservation still tightens admission.
Sonnet counter-test: omit only `--output-worker` on CPU and repeat ABBA.
Check resolved inline mode, compare slot curves against threaded runs, not
wall (inline changes commit timing). A persistent curve would mean concurrent
writer execution is not necessary. No uncharged anchor between waves:
reject the proposed ledger exception even though Arc cloning is cheap.

Inline CPU ABBA confirmed `output_worker=false` and the same signatures,
effort and one expected failure in all four runs. B1 again hit 1,023/1,023
after the first call in both arms. First-slot medians excluding the initial
16 were 13.012/2.017/0.504/3.054 ms. The first inline B arm decayed from
2.02 to 0.40 ms across intent slots, like both threaded B runs. The second
was nearly flat; the following control was also faster. Concurrent output
is therefore not necessary for the slow pattern, not proven irrelevant.
Intent index modulo 16 is not a GPU wave identifier on CPU. No CPU frequency,
scheduling or cache attribution from this comparison. B1 remains isolated.

Next debate: identify a previously untested exact-work change inside the
staged resident evaluator. Require a control for any contraction or reduction
order change, and an early disproof before a production benchmark.

Speed53C1 (Sonnet proposal): copy scoring weights and profile ID beside
`pairs` in `eval_chart_pose_bounded`. Speed52 staged PTX 87494 and
87530–32 loads context offsets 144, 128, 136, 52 in the pair loop. Check
whether those four loads move out without changing arithmetic. Do not
pre-sum radii. Stop on residual loop reloads, new in-loop local accesses,
MC >128 registers, >1,528 local bytes or <4 blocks. Require identical ABI,
504 cap records, 144 norm/work records, initial charts, Warp boundaries,
CR06/07 and full-nine signatures before 256 ABBA. Both pairs must improve
and mean search must fall ≥1.5%. No mixing with trace or receptor work.

C1 PTX `b6432de953793bcfea324be1200a69d6d536cd969bddbd7938afce86f945f84f`
moved all four loads before torsion and grid work (86325–28). ABI unchanged,
but MC local 1,528 → 1,560 B and standalone Warp registers 216 → 224.
Reject before timing per resource gate; local bytes do not measure spill
traffic. C2 shortens the live range by copying only after the grid barrier,
using the copies only for staged evaluations. Same gates and no standalone
Warp register increase. If rejected, stop this hoisting line.

C2 PTX `47b20574e12481f7be3f1a47cedab05cd3282be39d17a7d5fb58c2b0407ea468`
retained all 42 signatures and standalone Warp 216 registers. MC 128 regs,
four-block ceiling, but 1,768 local bytes (+240). Four context loads appear
at 87520–23 and another set in the loop at 87573–75/87589 (static code,
not a dynamic count for staged execution). Reject before timing, close C.
Next GPU discussion: consider exact precomputed pair eligibility flags
without radius reassociation; require evidence of net savings after extra
memory traffic and no change to the generic scorer or default ABI.

D: reject pair tagging. The two raw u32 indices have no reserved bits;
other consumers use them directly. A bitmap would add its own upload,
load and addressing for a small unmeasured saving. Do not change this ABI.

E feasibility: Speed52 PTX 87660–66 and 87681–87 contains guards for the
float-to-int conversion in Gaussian exponent scaling. Sonnet suggested
unchecked conversion conditional on SASS evidence. ptxas/nvdisasm/cuobjdump
are not on PATH; do not proceed with unchecked conversion. Instead debate
safe exact exponent construction: after the existing clamp, is kf always
an integer in [−126,127]? If so the low bits of (kf + 12582912.0).to_bits()
encode that integer modulo 512. Require independent proof and exhaustive
binary32 input comparison of scale bits before any GPU experiment. Keep
both clamps, NaN behavior and FMA/remainder order. Not the earlier Speed30
clamp removal. PTX instruction counts are not SASS or performance evidence.

`speed53e-proof/scale.rs`, host Rust 1.100.1 with native CPU FMA: enumerated
all 4,294,967,296 binary32 bit patterns, covered 254 exponent integers and
found zero scale-bit mismatches. This tests the CPU scale expression, not
GPU exponential outputs. E1 isolated source prepared pending independent
review. Shared helper also reaches MC acceptance and nonresident pair scoring;
include CR01/02 as well as CR06/07 and the Speed53C resource and parity gates.

Sonnet review agreed: at B = 12,582,912 the float spacing is 1. Any
unclamped result came from a representable integer near B and subtracting B
was exact; clamps also give integers. Adding B back gives bits 0x4B400000
plus kf, so the shifted low nine bits after adding 127 give the same scale.
Negative control with 126 failed for +0 (0x3f800000 vs 0x3f000000).
E1 PTX `a6152fe8e463498777454a8fc06ca2d498ac20e7904243af42ff59c72c8fd8f6`:
42 signatures unchanged; device host tests 28/28. Vina pair scale sites
87250 and 87265 replace conversion and six guards with one FP32 add each;
MC 62587 likewise. Register/local bytes unchanged (MC 128/1,528, standalone
BFGS Warp 216/560), MC ceiling four blocks. No SASS or speed claim.
E1 isolated binary `8b441f79ca893f5b165b6528eacd0b2c85fc6a54e99969dd2cfc6eceebd68d70`:
CR01/02/06/07 18 passed. Exact controls matched for 504 cap records, 144
norm/work rows, 90 initial chart vectors (1,683 components), 343 standalone
Warp rows and the Speed52 full-nine 256-task oracle (2,304 poses,
523,194,362 evaluations). Warmed 256 ABBA vs integrated Speed52:
7.17691/7.17542/7.22880/7.23307 s. Pooled 35.53095 → 35.54514/s
(+0.040%, pairs +0.021/+0.059%). Mean search 5.66868 → 5.64867 s
(−0.353%, below 1.5%). All four matched the Top3 digest and work. Reject
E1 without expansion or integration. No measured benefit from fewer PTX
instructions sufficient to justify the change.

Speed53F discussion: re-examine the owner-side cost of constructing
Current/Best candidates, specifically whether lazy geometry can be proven
irrelevant before exact ordered diversity selection without changing failure
semantics. Require a bounded census and counterexamples before implementation;
do not repeat Speed50F's geometry reuse or change candidate counts.

F1 isolated census only: preserve the eager path. On 256 tasks measure
new valid candidates (including infeasible), count those after the last
retained canonical key **only when the archive filled** and separately
those outside the configured energy window. Count their union, excluding
best updates. Count misses where pruning never triggered or capacity was
not filled. Keep candidate IDs, order, metric and validation unchanged.
Measure whole candidate creation and clustering, report timing overhead;
never infer skipped wall time from summed stage costs. Gate: projected
≥25% candidate-time reduction before considering a lazy implementation,
plus proof for geometry rejection, feasible-count trigger and best semantics.
CPU-side pilot would require ≥1.5% paired wall improvement, not a claim
of less GPU search. No energy-only Top64 or previous-chunk cutoff.

Independent geometry review stopped without findings. Direct source check:
`apply_pose_tree` normalizes transformed axes and may fail even after pose
validation. `next_ids` counts only successfully built candidates, including
infeasible ones; final current IDs use that counter. A narrower hypothesis
avoids reorder: only after the live feasible pool already exceeds capacity,
ignore geometry for a non-best whose finite energy is strictly above the
current feasible minimum plus a finite configured window. The minimum can
only decrease before this prune. This still needs the same pose and axis
validation in insertion order. One possible proof for the last coordinate
loop only: if every reference component and every actual composed transform
coefficient and translation is bounded by 1e100, each three-term dot product
plus translation stays finite. Reuse existing transform code, otherwise
run eager including reference fallback; do not skip unvalidated axes, change
IDs or bypass audit. This is a proposal, not a measured saving or approval.

F1 corrected census uses the actual newly selected last key, not the prior
archive maximum. 256 full-nine matched (2,304 poses, 523,194,362 evaluations).
768/768 prunes filled 64; ≥85 feasible keys through the cutoff in each.
1,087,430 valid attempts, zero invalid, 140,702 infeasible. **Zero** online
window skips; reject that shortcut. 833,367 (76.64%) followed the actual
cut and were not best updates. Creation 835.003 ms, clustering 134.759 ms,
analysis 5.915 ms; recording included in creation. Per-chunk uniform-cost
optimistic model: 68.07% of creation + clustering, not measured savings.
The threshold to investigate is met, not a license to skip validation.

F2 isolated design: rank lightweight metadata for a bounded prefix including
all prior retained entries. Use the real cluster routine; require >cap
feasible, cap retained and a strict cutoff ahead of every omitted key.
Materialize every best update. Preserve ID increments by validating all raw
poses and transformed axes with the same shared implementation. Fallback to
eager before committing any state on uncertainty. No audit changes. Require
exact eager-vs-lazy IDs, best, feasibility and retained data, trigger edge
cases, full-nine and timing checks before adoption.

F2 core prototype shares tree composition rather than approximating axes.
It checks the 1e100 bound on reference and final transform components.
Sonnet noted `sin_cos` is not specified reproducible across all calls.
Conservatively decline transformed axes near the singularity threshold:
certificate minimum 1e−5, ordinary eager minimum still 1e−6. An uncertain
result must never reject a pose or consume an ID; rerun eager. Include a
2e−6 case where eager succeeds but the certificate declines. This guard
is not a proof of repeatability across platforms.

F2 isolated core verification: the first release run passed all 28 unit
tests but lacked `benchmarks/schema/ws28a_schema_v1.json` in the copy.
Copied the unchanged golden file from the working tree, verified byte
identity and reran: 28 unit + 19 integration passed, one ignored golden
regenerator. Strict all-target fd-core Clippy passed. These results cover
the core helper, not the CLI shortcut or its performance.

F2 CLI experiment: remove the agent's stub certificate and process-wide
cooldown. Only the pooled ordered trial opts in; ragged and audit runs
remain eager. Materialize all strict best updates, including infeasible
ones. The prefix counts device-feasible keys, then checks feasibility on
the host before clustering. A shadow control replays the eager path and
compares pools, bests, IDs, acceptance counters and best keys after every
chunk. Do not time shadow mode. A separate ABBA pilot must compare to the
frozen Speed52 binary, including failed prefix attempts and all extra
validation work. Scratch is experimental, not in the admission ledger.

F2 shadow (`babfc092…`): strict Clippy, 90 selected CLI tests passed (one
ignored). 768 task-chunk comparisons matched eager, with 639 prefix accepts
and 129 unproven prefixes recomputed eagerly. One-step: 480/512 accepted,
406,201 unmaterialized device-feasible keys; 13-step: 159/256 accepted,
73,358 such keys. The counters exclude separately materialized best updates
and device-infeasible keys. All 256 tasks, 2,304 poses and 523,194,362
evaluations matched the frozen full-nine oracle. Shadow uses the combined
binary's own eager control, not the pre-refactor executable for internal
states; no speed inference from this run.

**Reject F2.** Warmed durable 256 ABBA against integrated Speed52, shadow
off. Candidate selection 970.894 → 1,047.581 ms (+7.90%), search 5.606844 →
5.616565 s (+0.17%), wall 7.153472 → 7.179440 s (+0.36%), pooled 35.78682 →
35.65738/s (pairs +0.035/−0.752%). All four runs matched the 768-pose
Top3 digest and 523,194,362 evaluations. No expansion or integration.

F3 review only: assess whether a speculative raw-key partition could avoid
composing transforms twice for materialized keys and avoid redoing all work
on unproven prefixes. Require an explicit argument for invalid inputs, IDs,
feasibility, ties and best updates; do not infer time savings from counts.
If remaining costs leave insufficient headroom, close this approach.

The independent review did not finish. Direct diff: the CLI resolver is
unchanged (Auto still returns only warp/thread or error), both byte-budget
sites select the Block estimator only for explicit Block, and all three
workspace sites use the reservation helper. Added an isolated CR01 signature
check for both solvers × three mappings: 19 pointers, four u32 dimensions,
then one CSR pointer only for Block. Positive `64ce3235` passed; negative
serial PTX `84777487` failed as intended at 23 vs 24 BFGS arguments. This is
a build/test gate, not dynamic validation of device buffer contents.
Defer five-vote A until a measured
post-mask distribution of max owner `popcount(rest)` supports it (tie at
four extra contributors; sentinel owners excluded).
Speed50D census plan: isolated diagnostic on axis PTX source, count only
kept staged evaluations, after exact-zero masking, by max additional A
contributors R per tile (all-empty R=0). Use private bounded counters and
unchanged arithmetic; compare digest/effort against the uninstrumented
control. Report weighted sum of R+1 vs five votes, not a predicted speedup.
Do not mix diagnostic PTX with the integration candidate.
Speed50D live census: across 256 tasks, 523,194,362 evaluations, 173,718,518
replayed evaluations and 1,392,698,272 tile evaluations. Axis full-nine
signature identical, 16 packed launches. A-only R<4/4/>4 shares
18.61/5.31/76.08%. Mean R+1 9.4825; five votes would reduce A vote count
13,206,237,884 → 6,963,491,360 (−47.27%) but retain 35,440,618,836 XYZ
shuffles. No wall prediction. Speed50D1: isolated on sync, not census PTX;
change staged A only. Validate uniform participation and exact owner order,
zero/tail, host oracle, numerical probes, resource use and ABBA vs RC.
D1 implementation review: greedy `count >= (max | bit)` votes for
16/8/4/2/1 on the owner's remaining mask popcount. Only the staged A call
uses the counted specialization. Test probes must explicitly allocate and
launch staged ordered workspaces on RC. Inspect generated PTX before timing;
require both 256 wall pairs positive and ≥1.5% shorter mean search to expand.
D1 PTX `7aec9dba4597eeeb6c28eb2fd35fef2fb741988b62c02e9e704ca8ae67870401`
lines 87902–87960: five full-mask votes, uniform countdown, three full-mask
shuffles per round. MC unchanged at 128 registers, 1,424 local bytes,
four-block ceiling. 28 device-crate host tests and live checks passed;
144 norm/effort records, 1,683 initial chart components, 343 boundary
rows and 256 nine-mode signatures matched (2,304 poses, 523,194,362
evaluations). Only the staged ordered probes exercise the new fold.
D1 256 ABBA (`speed50d1-pilot/cuda/report.csv`): 7.579/7.828/7.678/7.778 s;
pooled 33.341 → 33.018/s (−0.97%; pairs −3.19/+1.30%). Mean search
6.090 → 6.115 s (+0.41%), aggregate sync time +15.60%. All four matched
523,194,362 evaluations and the stored digest. Neither gate met; do not
expand or integrate. The measured wall difference cannot be assigned to
the vote change alone.
Speed50B live (`data/local/speed50b/`): 256 K16 same binary off/on ABBA,
wall 7.553 → 7.503 s, search 5.9980 → 5.9994 s (+0.023%); A/A wall
7.839/7.683 s. No resolved slowdown above 2% in this sample. Both traces
768 chunks, 523,194,362 evaluations, 169,475,669 iterations, no drops or
regressions. Identical per-slot counts. 1/1/13 steps: final round 421,300,526
evaluations, 4.159/4.210 s host finish including waits; block count imbalance
3.33% evaluations, 9.53% iterations. Extraction across all rounds took
1.047/1.028 s of owner time, potentially overlapping kernels. Neither that
sum nor host wait is recoverable wall time or measured GPU idle. Speed50F:
inspect extraction work for exact redundant operations; no speculative
launch before fallible extraction, no alteration to candidate order or count.
Speed50F pilot: on RC, reuse only the same chain's just-pooled Best geometry
when Current has identical translation, orientation and torsion bits. Retain
independent energies, feasibility, IDs and order. Synthetic duplicate rates
are not workload measurements. Require CPU extraction tests and full-nine
GPU parity before 256 ABBA; evaluate end-to-end wall and candidate time.
Speed50F: 67 host tests passed (one ignored); 256 nine-mode signatures
matched RC. Pilot ABBA 7.629/7.778/7.680/7.679 s. Candidate selection
977.45 → 800.13 ms (−18.14%), but search +0.53% and pooled throughput
33.45 → 33.12/s (−0.97%, pairs −1.93/−0.002%). Both binaries rehashed;
all four runs matched 523,194,362 evaluations and the Top3 digest. No
end-to-end benefit demonstrated; do not expand or integrate. Owner CPU
time overlaps GPU execution and cannot be subtracted from wall.
Speed50E integration gate: A4 unnecessarily allocates and charges ordered
staging even for ordinary resident MC. Restore the prior default allocation
and estimate; check ordered capacity before launch and on pool reuse. Verify
warp ABI and default/legacy paths. The row caps already exist in
`prepared_library.rs:302–303`; staging is included in host usage in
`streaming.rs`, output has separate credits. Require explicit combined
accounting for overlap. A4 ordered CUDA inline/overlap nine-mode parity
already ran; do not infer default warp parity from ordered results.
A4 isolated preflight: the first copy omitted the schema golden and device
`.cargo/config.toml`; restoring original fixtures without changing checks
fixed both failures. PTX notice check, fmt, Clippy, workspace (1,179 passed,
100 ignored), optimizer/search examples (10/17 passed), status and help
passed. Release compared byte-for-byte equal to the A4 benchmark executable
`229073b81dfccfd7a86010f03df3245debae13c110452a30dc169fb0328ca548`.
This preflight predates E1/E2 and the axis barrier candidate.
E1 validation `data/local/speed50e1/`: isolated five-file host delta vs A4
with axis PTX. Default constructor omits the stage, legacy ordered calls
retain in-loop accumulation; explicit CLI ordered requires staged workspace
and a matching budget and pool mode. Extend CR07 with missing-stage refusal,
fresh vs rebound vs legacy for pair prefixes 0/1/31/32/33/63/64/65 (seven
active chains out of nine), and full four-step parity. Require CLI 256
nine-mode parity before considering integration; no real OOM claim.
E1 default estimator function text matches the working-tree baseline exactly.
Both Speed50B traces give identical pair counts. Applying max(4, 12 × chains
× pairs) to each active slot and summing within each of the 16 waves gives
36.61–53.72 MiB (mean 45.86 MiB) of staging per wave. This is a modeled
increment for this particular ordered workload, not measured VRAM or an
ordered-path saving. E1 avoids that charge for equivalent unstaged shapes.
E1 + axis: fmt, 12 host MC and 261 CLI tests passed (5+1 ignored), live
CR07 8/8 including extended staging/rebind coverage. CLI 256/256, 2,304
poses, 523,194,362 evaluations; full signature JSON byte-identical to A4.
Executable `16d79944a39866d82542cdff5e47828959907e84516eb052bc04422709906ab1`.
Additional single-GPU checks passed: MC lifecycle 5/5 (initialization retry
budgets, settled rebind, abort progress, warp snapshot bits, drop/stop) and
CLI 5/5 (concurrent vs sequential, cached grids, ordered solo/packed replay,
ragged tail and terminal ledger across widths). Separately, E1 GPU SIGKILL
at 149 intents/128 commits: 128 reused, 21 retried, 107 not yet started;
277 total intents, 256 distinct single commits, peak 32 open. All 2,304
poses and 523,194,362 final evaluations matched uninterrupted A4. Wrong
policy refused, finalized replay byte-stable. Interrupted work unknown;
not a power-loss, device-loss or OOM test. Evidence `data/local/speed50e1/gpu-replay/`.
E2 integration plan: isolate the five CLI deltas vs A4 on E1 + axis, not
on a mismatched host/PTX checkout. Packed ligand `member_limits` enforces
1,024 atoms. Worker verifies pinned bytes using the companion name from
planning, not another parse. Partition scratch (largest row + 1 MiB),
output (at least one worst-case task) and host including staging under
one estimated ledger. This is not a bound on RSS, owner parsing or caches.
E1/E2 + axis passed fmt, strict CLI lint, 113 screen tests (including tight
budgets and row caps) and 8 DB tests. GPU full-nine signature matched A4
byte-for-byte. SIGKILL at 144 intents/112 commits: 112 reused, 32 retried,
112 unstarted; 288 intents, 256 unique commits, peak 32 open, 0 failed.
Final 2,304 poses and 523,194,362 evaluations matched; interrupted effort
unknown. Binary `8971558d9628ea5b85da4882b1e5d6a80ffea90ef6df4df0933e775fe7ec4e51`.
This predates the failed-send and delayed-drain changes.
A4 diagnostics: reconstructed separately with 48ln CUDA sources and PTX.
Compared to A3 only journal.rs, screen.rs, screen_overlap.rs and
screen_overlap_tests.rs differ. Check error combination, worker panic and
poisoned journal handling with isolated CPU screen/journal and result DB
tests, Clippy and interrupted replay. Writer failures on unrelated owner
exits and real device failure remain unverified. Keep A3 timing separate.
A4 isolated fmt, Clippy, 105 screen/journal and 8 Result DB tests passed.
CPU K=4/cap 8 killed at 24 intents/16 commits; reused 16, retried eight,
40 intents, 32 unique commits, 4,913 evaluations and 92 poses identical,
finalized replay unchanged. Next: compare full retained modes (up to nine)
on 256 packed CUDA rows between frozen Speed46, A4 inline and A4 K=16,
per-ID scores, SDF/PDBQT, evaluations and effort. Not a timing comparison.
All three arms completed 256/256 with nine modes each (2,304 poses per
arm), 523,194,362 evaluations and identical per-ID signatures; digest
`a243897d67dc9e70f2aa095debdec904077982cc4a981e2ccccf7695af6e4913`.
This is stored-output parity, not crystal RMSD or an all-trajectory check.
Next: A4 CUDA process interruption with 256 packed rows, K=16, cap 32,
compare resumed artifacts to uninterrupted overlap and audit distinct
uncommitted task IDs, attempts, reused prefix and finalized replay.
A4 CUDA SIGKILL: before interruption 144 intents, 112 observed and 112
commits. Reused 112; retried all 32 open IDs and processed 112 not yet
started. Final 288 intents, 256 unique commits, 0 failures, peak 32 distinct
open IDs. Matched uninterrupted 2,304 poses and 523,194,362 final evaluations.
The 32 interrupted first attempts had no observation: their work is unknown,
not included in that final count. Wrong-policy replay refused; finalized
replay unchanged. Evidence `data/local/speed49a4-replay/gpu/`. Process
interruption only, not power-loss or device-failure validation.
Speed49A2 error-path candidate is separate from A3. Its worker checks a stop
flag before intent; one already past that check can still proceed. Retains
journal append/sync cause and checks queued failures before cancellation.
Run isolated failure tests and CPU interruption harness. Do not import A2's
unbounded prepared lookahead into A3; inspect equivalent failure handling
at integration. Non-preparation exits can still lose writer diagnostics.
A2 independent CPU check: 7 unit + 1 DB integration tests passed. Frozen
`2753f232e585ea94b78e04cb73c55392225e6914baf62b8a2bf589640902d3b0`
was killed after 16 intents/10 commits (cap 8, K=4). Reused 10, retried
six, 38 intents/32 unique commits at completion. Matched inline 4,913
evaluations and 92 poses, refused wrong-policy replay, finalized files
unchanged. No GPU or power-loss claim. A3 must repeat this independently.

Speed48g: Sonnet's isolated proposal replaces sorting with a stable minimum
only for `max_modes == 1`. This does not target the nine-mode final cluster;
Top-3 storage is downstream. Hold it out of the throughput candidate. Ask
Opus to challenge the multi-mode cost argument before a separate experiment.
Speed48m follows that review: `cpu_runtime.rs` sets archive capacity 64
for nine modes and no energy window. Test moving retained candidates rather
than cloning their coordinate and torsion buffers when replacing the archive.
Preserve greedy selection order, ties, validation and borrowed API behavior.
Speed46k B `resident_candidate_selection` totals 61.768/56.676 s include
geometry and clustering and can overlap device work. They do not measure
cloning or predict removable wall time.
Sonnet's isolated move-based pruning reported ~6 µs saved per synthetic
65–96-pose prune (30 heavy atoms). No screen result. For 15 proposals,
1,024 chains and 9 modes the normal schedule is 1/1/13, at most three
archive prunes per ligand. At that saving, 30,000 such prunes would save
~0.18 s of CPU work versus 381.49 s wall, not a measured speedup or bound
on larger pools. The patch creates indexed wrappers and optional slots
for all candidates, and shifts destruction into the selection timer.
Defer pending representative large-pool evidence; no new public API.

Speed48h: defer receptor fingerprint memoization. Sonnet reported ~31 µs
per CPU `cache_key` call on 3PTB (200 iterations, 1,630 sites). Even 10,000
such calls would total ~0.31 s at that rate. This is a single-fixture
estimate, not a screen measurement. No patch; preserve identity checks.

Speed48i: Sonnet proposed overlapping existing per-slot initialization uploads
without new pinned buffers. Speed46k 3-B/4-B `resident_init` was only
0.556/0.499 s (mean 0.138% of wall), including more than the final wait.
`resident_workspace` averaged 3.288 s; both are inside `resident_setup`
(5.694 s), not additive to it. Speed46 1,024-row controls with the integrated
binary likewise spent 0.140% on initialization. Defer the lease/state-machine
change. Even removing all 0.527 s at fixed other costs yields only 26.25/s.

Speed48j–l plan (Sonnet, search only): independently investigate Hessian
index division/remainder, ordered pair accumulation with static topology
and dynamic active masks, and torsion rotation/gradient projection. Use
unmodified Speed46 as control. Keep each patch isolated, regenerate PTX,
check endpoints and norm/effort bits before ABBA. Report search-wave and
end-to-end times separately. Do not infer current kernel shares from the
pre-Speed31 trace or combine changes before individual qualification.

Speed48j (`data/local/speed48j/cuda/report.csv`): Hessian carry indexing
passed 25 host tests including dimensions 1–256 at both strides, ordered
endpoint and all 144 norm/effort comparisons. Same 523,194,362 evaluations
and stored digest. ABBA 256-row wall 10.1330/10.3322/10.1823/10.1322 s;
pooled 25.26 → 24.96/s (−1.21%; pairs −1.93/−0.49%). Search wall also
rose in both pairs (mean 7.034 → 7.095 s); sync 2.016 → 2.186 s. MC
regs/local bytes/block ceiling unchanged at 128/1,840/4. Exclude; no
further indexing variants planned. Candidate PTX SHA-256
`a55ccb065d1d9a60dca708e6ee6e840d788579082d038b0ccd832b93ca48f888`.

Speed48l pilot: hoist seven context pointers in `eval_chart_pose_bounded`.
256-row ABBA 10.3574/9.5335/9.7320/9.9338 s; pooled 25.23 → 26.58/s
(+5.32%; paired +8.64/+2.07%). Search wave wall 7.185 → 6.421 s (−10.62%);
sync 1.826 → 2.146 s. Ordered endpoint, 144 norm/effort rows, 523,194,362
evaluations and stored digest matched. MC regs 128, local bytes 1,840 →
1,408, four-block ceiling; standalone warp regs 194 → 215, two-block
ceiling. These are not measured spill traffic. PTX SHA-256
`69c834e6993d9882dadd2743efb7124fda6dd6541eb566a6675c69ddc4e99d9e`.
Confirm frozen binaries on 1,024 rows ABBA then BAAB, plus CR06 and
CR07 live coverage because the evaluator is shared. No promotion yet.

Speed48l-confirm: CR06 2/2 and CR07 8/8 passed. 1,024-row ABBA/BAAB
wall 38.11/35.09/51.72/85.39/78.65/85.21/84.81/67.94 s. All eight matched
2,090,955,893 evaluations and Speed41 digest. Pooled 13.95 → 17.55/s,
paired +8.61/+65.11/+8.34/+24.83%. Control search ranged 28.56–76.42 s,
GPU utilization 70.87–99.76% and power 247–300 W. Retain all samples but
do not attribute the +25.76% pooled result to the kernel. Repeat frozen
binaries in reverse BAAB/ABBA order, original warm-ups and checks, before
combining or promoting. Evidence: `data/local/speed48l-confirm/cuda/report.csv`.

Speed48l-repeat: 1,024-row BAAB/ABBA wall 60.33/38.44/39.14/38.68/
83.96/35.78/35.13/37.78 s. Pooled 20.55 → 24.11/s (+17.31%), pairs
−36.28/+1.19/+134.68/+7.56%. Control search 29.33–75.32 s, so direction
favored B in seven of eight wall pairs across both series but effect size
remains confounded. All repeated runs matched work and digest. No promotion.
Speed48bits: frozen baseline PTX and the separate 48a and 48l PTX matched
all 90 initial chart gradients (3PTB 9 × 7, 1HSG including pair prefixes
81 × 20 = 1,683 FP32 components total per build). `data/local/speed48bits/`
chart SHA-256 `bef40696eed5647e2aa438824811248c2e831b8a2051c7d0d117db02b0671e31`.
Zero local iterations and zero proposals for these vector reads; not a check
of all intermediate gradients, the combined kernel or Cartesian scratch.

Speed48la: isolate the incremental effect of split norms atop pointer hoisting
using frozen 48l as A, combined as B, same 256-row pilot and parity gates.
ABBA 9.4297/9.4797/9.4293/9.4783 s, 27.078 vs 27.077/s (−0.005%;
pairs −0.53/+0.52%). Search 6.394 → 6.286 s (−1.69%) but between-call
2.196 → 2.281 s. Same 144 norm/effort rows, 523,194,362 evaluations and
stored digest. MC local bytes 1,408 → 1,424. No end-to-end benefit shown;
hold the combined candidate. PTX `fa30d82a294bd44700265b5b0ac9cf3006bc72fd88ae213939aff998ee9a3483`.
Speed48l-10k: compare only pointer hoisting against Speed46, 32 warm-up
per arm then 10,000 rows ABBA under the Speed46k durable protocol. Retain
all telemetry and samples, verify 20,423,123,657 evaluations and per-ID
artifacts before considering integration.
Speed48l-10k ABBA 380.49/517.00/359.79/389.06 s; pooled 25.99 → 22.81/s
(−12.23%, pairs −26.41/+8.14%). Search 283.99/431.41/257.15/284.02 s;
device-wide utilization 74.22/88.05/71.42/70.78%. No sample excluded;
load attribution unresolved. All four matched 20,423,123,657 evaluations
and Speed46k digest. Hold promotion. Speed48l-blocks diagnostic: alternate
AB and BA across ten contiguous disjoint blocks (9×992 and 1×1,072),
preserving 32-row wave boundaries. Compare all paired walls and search
spans and verify per-ID signatures, aggregate digest and effort. Repeated
startup and publication make this distinct from single-run 10k throughput.
Speed48l-blocks result: all ten pairs improved throughput (+6.56 to +11.69%)
and search wall. Pooled 25.36 → 27.37/s (+7.92%); summed wall 394.36 →
365.41 s, search 283.83 → 256.67 s (−9.57%), sync 62.52 → 60.96 s.
Mean device utilization 70.46/70.45%. Both arms reproduced the Speed46k
10k digest and 20,423,123,657 evaluations. Retain 48l as the comparator for
further candidates, not as a replacement for the unsegmented 10k result.
Evidence: `data/local/speed48l-blocks/cuda/report.csv`.

Speed48k1: Sonnet recommends against precomputed masks, which do not
reduce fold rounds. Speed27's median maximum endpoint multiplicities
before zero masking (A 15, B 2) motivate an A-only comparison: up to four
ordered rounds per vote, unchanged B. Test sparse/short groups and tails,
no extra additions, exact ordering, resource usage and ABBA. Opus to review
staggering x/y/z across lanes separately; theoretical shuffle savings are
not timings. A staggered trial must beat the simpler control.
Recalculated from `speed27/tiles.txt` (4,268 unweighted tiles before
zero masking): naive four-round A unrolling changes votes 64,101 → 20,781
but shuffles 179,499 → 198,156 due to short runs and rounding up. Check
component bits independently of the 144 norm probes. For any staggered
variant guard sentinel lanes, rank sparse contributors by active bits,
write only owned components and preserve the first signed-zero add.
Speed48k1 measured: 25 host tests, ordered endpoint and 144 norm/effort
records passed. Each run matched 523,194,362 evaluations and the stored
digest. 256-row ABBA 19.908/21.608/22.104/21.607 s, pooled 12.33 →
11.71/s (−5.03%; pairs −7.87/−2.25%), search 17.924 → 18.891 s.
Device-wide utilization 94.8–99.8%, MC 128 registers/1,840 local bytes/
four-block ceiling unchanged. Exclude unrolling. Candidate PTX SHA-256
`7b8268c556ab2379f0f37ac1171529ba6512acb628d0bc3a11954f5b36c2c437`.
Speed48k2: independent staggered A-only candidate against original Speed46,
not layered on k1. Require exact component and norm probes before promotion.
Speed48k2 result: 256-row ABBA wall 9.6813/11.9351/11.8826/9.6768 s,
pooled 26.45 → 21.50/s (−18.72%; pairs −18.88/−18.56%). Search wall
7.146 → 9.506 s (+33.02%) despite lower sync time. All 1,683 initial chart
components, 144 norm/effort records, 523,194,362 evaluations per run and
stored digest matched. MC regs/local bytes/block ceiling 128/1,848/4.
Reject staggered folding; static shuffle counts did not predict the gain.
Evidence `data/local/speed48k2/cuda/report.csv`, candidate PTX
`55a731a7d6a318c1c7e86f3e64c31b3dcf206152be7f2123c1e31167027ef4cc`.

### Speed33 measured: 100,000/100,000 completed, no reuse

External wall 4,755.350 s (1 h 19 min 15 s), **21.03 tasks/s** including journal and publication. Zero failed/cancelled, pipeline drained and credits released. Compared to the historical Speed22 run (8,003.262 s, 12.49/s), throughput rose 68.30% and wall fell 40.58% (54 min 8 s saved). This includes host/journal changes and different run conditions, not just Speed31. Peak RSS fell from 794.16 to 735.54 MiB. Search 3,065.949 s, preparation 205.340 s, write 16.544 s, pipeline residual 1,465.247 s (not measured journal time). No workspace OOM splits. Device-wide medians at 2 s sampling: 2,145 MHz, 225.11 W, 82 °C, 100% utilization, including any other processes.

Timing reconciliation (`data/local/speed33/out/batch_manifest.json`):
internal `total_ms` was 4,753.199 s, 2.151 s below external wall. The
1,465.247 s residual subtracts preparation, grid, search and worker write
from that internal time, even when worker activity overlaps. The measured
`resident_between_calls` was 1,664.588 s (35.0% of internal wall). Owner
`writer_commit_ack` totaled 561.748 s and `threaded_submit_call` 63.303 s;
these may include work outside the first/last inter-call boundaries. Neither
isolates filesystem sync cost. The 10,093.553 s of `writer_finish_to_ack`
sums overlapping waits, not additional elapsed time. Search measures host
wave wall, not exclusively device execution. Do not infer a GPU idle fraction.

Next measurement: split journal sync counts and elapsed time by intent,
observation and commit, separately time checkpoint sync and input verification,
and check wave composition and task-level effort/artifacts under matched
conditions. Do not change durability or infer sync cost from toggling resume.

The 358,058,294-byte result DB (SHA-256 `1d41d9eac9b3f7ebc8285a39e3f6a92deb00714c96c01c7a439beb8ee205a549`) passed Arrow readback across 343 groups, 300,000 stored poses and 204,230,590,901 evaluations. Three native sample exports succeeded. A full task-ID join against Speed22 found zero differences in best-score bits, mode counts, evaluation counts, stored SDF/PDBQT/TSV bytes (SHA-256) and normalized effort across all 100,000 tasks. The Parquet files themselves differ; this is not a comparison of unstored poses or intermediate trajectories. Local evidence `data/local/speed33/{screen.log,readback.log,gpu.csv,compare.py,comparison.json}`.

## Speed34: native CPU versus CUDA throughput

After Speed33 releases the GPU benchmark lock, use a frozen copy of the same integrated executable and the first 1,000 distinct rows of the same ChEMBL pack. Run separate warm-ups, then one complete GPU screen and one CPU screen sequentially; no overlap. Use 3PTB, seed 42, Vina OPT00 MC, 1,024 chains × 15 proposals, local cap 128, nine requested modes, Top-3 result DB, output worker, no recovery journal on either side. CPU FP64 uses the available 20 logical CPUs; CUDA FP32 uses ordered resident MC and 32 streams. Check task IDs and terminal accounting; include failures. Compare external wall including publication, actual evaluations, evaluations/s, CPU time/wall and score differences. A single paired run is a native backend throughput comparison, not identical trajectories, precision, equal pose quality or a kernel-only speedup.

### Speed34 results

Both runs completed 1,000/1,000 with no failures. After two warm-up rows per backend, the RTX PRO 6000 Blackwell Max-Q took 31.039 s (32.218 tasks/s), versus 1,287.815 s (0.777 tasks/s) for the i5-14600KF configured for 20 threads (15.90 CPU-seconds per wall second). **41.49× throughput** in this single comparison, excluding queue wait and warm-ups. GPU and CPU performed 2,041,956,052 and 1,594,173,959 evaluations respectively (+28.09% GPU); rates per external second were 65.79M and 1.24M (53.15×). Absolute best-score difference median 0.004806, nearest-rank P95 0.34232, maximum 1.270928; four differences exceeded 1. Scores do not establish pose agreement. No journal in this comparison. Local evidence `data/local/speed34/{run.py,comparison.csv,comparison.json}`.

## Speed35 plan: external throughput baselines

Use Speed34's exact 1,000 tasks, checking each raw ligand against the packed PDBQT digest. Keep receptor, box, Vina scoring, seed 42 and up to nine requested modes. Measure Uni-Dock 1.2.0 `--gpu_batch` balance and detail in one process per mode, and PyPI AutoDock Vina 1.2.7 CPU (exhaustiveness 8, 20 single-thread processes, one reusable receptor map set per process). Warm each arm on two rows, then measure fresh processes including initialization, docking and PDBQT writing. Serialize experiments via a private task-spooler queue and GPU lock. Report failures, total wall, completed throughput, and the different I/O contracts (Speed34 includes DB publication of Top-3; external tools write up to nine PDBQT modes). This is a same-input screening comparison, not equal work, equal accuracy or redocking: these compounds have no reference poses in 3PTB.

### Speed35 GPU results

All 1,000 ligand PDBQT hashes matched the Speed34 pack rows. Uni-Dock 1.2.0 balance: 48.164 s (20.76/s, 8,532 modes); detail: 59.830 s (16.71/s, 8,424 modes). Both completed all 1,000. Speed34 CUDA took 31.039 s (32.22/s), giving 1.55× and 1.93× throughput respectively. Single runs with different search and output policies; neither matched-quality speedup nor the 3× goal is established. Local evidence `data/local/speed35/{bench.py,unidock.log,report.py}`.

### Speed35 CPU results

PyPI Vina 1.2.7 completed 1,000/1,000 with 8,974 output poses in 6,047.562 s
(0.16536/s; separate two-row warm-up 19.162 s). Speed34 FerrumDock FP64 CPU
completed 1,000/1,000 in 1,287.815 s (0.77651/s), 4.696× the throughput.
Vina used 20 single-thread workers with map reuse and exhaustiveness 8;
FerrumDock used 20 logical threads and native OPT00 1024×15 cap 128. These
are different searches and output policies. Vina was not isolated from
concurrent postprocessing and preparation jobs; CPU seconds per wall second
were 12.82 vs 15.90 for FerrumDock. Single wall-time runs, not equal CPU
utilization or matched-quality evidence. Local log `data/local/speed35/vina.log`.

### Speed35 pose agreement, not redocking accuracy

On all 1,000 matched rows per pair, compare FerrumDock GPU with each other backend in the original receptor frame, no superposition. Use PDBQT serial/type checks, Meeko SMILES IDX heavy-atom mapping and chirality-aware RDKit self-matches (maximum observed 10,368, cap 20,000). Scores are as reported, not a common rescore. Rank by ascending best score then ID. Local `data/local/speed35/{poses.py,pose-comparison.csv}`.

| Other backend | Top-1 direct / symmetry median Å | Top-1 symmetry ≤2 Å | GPU #1 vs any other Top-3 ≤2 Å | Any pair across Top-3 ≤2 Å | Common Top-100 IDs |
|---|---:|---:|---:|---:|---:|
| FerrumDock CPU | 0.044 / 0.040 | 854 | 940 | 983 | 93 |
| Uni-Dock balance | 1.458 / 1.267 | 595 | 722 | 870 | 81 |
| Uni-Dock detail | 1.230 / 0.942 | 622 | 753 | 896 | 75 |
| AutoDock Vina 1.2.7 CPU | 0.690 / 0.352 | 751 | 890 | 976 | 85 |

For both FerrumDock CPU and Vina, 39 comparisons each had absolute score difference ≤0.1 but Top-1 symmetry RMSD >2 Å versus FerrumDock GPU. For Vina, median absolute score difference was 0.275 and Top-1 symmetry RMSD P90 was 7.136 Å. Of 249 Top-1 disagreements, 225 had a match somewhere across both Top-3 sets, not necessarily involving either winner. Agreement cannot determine which method is correct without experimental poses. Earlier low-priority postprocessing shared the host with the Vina CPU measurement.

## Speed36 plan: paired PoseBusters v2 redocking

Separate accuracy experiment, not a speed test. Freeze the same `meeko_pocket_v1` manifest and 308-target author roster as Speed19, independent prepared ligand starts, known holo box, seeds 42–46, up to nine ranked predictions. Compare integrated ordered GPU `screen` Vina OPT00 1024×15×128 (no stored-mode truncation), Uni-Dock 1.2.0 balance and detail with one receptor per call, and AutoDock Vina 1.2.7 CPU exhaustiveness 8. Keep preparation failures in the full denominator (1,540 target-seeds per arm); also report the fixed 139 prepared targets × 5. Check graph/reference and input digests, use receptor-frame direct and chiral symmetry RMSD ≤2 Å, PoseBusters 0.6.5 redock validity, and joint success on the same ranked pose. Report Top-1 and any Top-9 without score reranking. Count missing/failed outputs as misses and bootstrap paired differences by target, preserving all its seeds. Do not reuse Speed19 standalone docking predictions as the ordered-screen arm. GPU runs serialized; no timing claims during parallel evaluation.

### Speed36 results: frozen 139 × five seeds

The interrupted Uni-Dock detail evaluation resumed from a hash-verified
1,156-row prefix, evaluating 184 remaining predictions without redocking.
Same-pose symmetry RMSD ≤2 Å and PB-valid successes, all 695 prepared trials:

| Arm | Completed | Joint Top-1 | Joint Top-9 | Joint Top-1 / Top-9 on 641 shared completions |
|---|---:|---:|---:|---:|
| FD ordered | 695 | 359 | 545 | 343 / 518 |
| Uni-Dock balance | 695 | 357 | 508 | 348 / 493 |
| Uni-Dock detail | 695 | 363 | 514 | 354 / 496 |
| Vina CPU | 641 | 354 | 502 | 354 / 502 |

FD minus balance/detail, paired 10k target bootstrap (percentage points):
Top-1 +0.29 [−3.88,4.60] / −0.58 [−4.46,3.45]; Top-9 +5.32 [1.58,9.35]
/ +4.46 [0.86,8.49]. Top-1 equivalence is not established. Vina had 54
300-second timeouts counted as misses; shared completions are a selected
sensitivity subset, not an unbiased comparison. Full 308 × five includes 845
preparation misses per arm (FD 23.31% / 35.39%). Local evidence:
`data/local/speed38/{baseline-resume,baseline-report}`. No timing claims.

## Speed38 plan: recovery-arm redocking before v0.9

Preserve Speed36 unchanged. Freeze the 69 `template_fit_v1` and two
`alkyne_single_v1` targets independently; check disjoint IDs, original source
hashes, unchanged known-pocket boxes, native prepared hashes, reference graph
and observed PB receptor. Reuse Speed36 launches and evaluator with five seeds
42–46 and four engines. Smoke-test one of each arm before 1,420 predictions.
Keep all failures in each arm denominator. Report fitted targets separately
from frozen 139; show individual alkyne cases descriptively only. No ranking
by crystal agreement, no pooled accuracy claim. Track unsupported targets
in the full roster. Next gates: reproducible preparation, enrichment benchmark
protocol, release simplification and hardware qualification before tuning.

### Speed38 results (separate from the 139-target baseline)

On 69 fitted receptors × five seeds, joint Top-1 / Top-9 counts out of 345:
FD 179/274, balance 165/247, detail 167/253, Vina 175/245 (six timeouts
retained as misses). Paired target bootstrap FD Top-9 advantage over balance
+7.83 pp [3.19,13.04] and detail +6.09 pp [1.74,10.72]; all Top-1 intervals
include zero. Separate changed-axis cases: FD 7ZHP_IQY 5/5 Top-1 and 5/5
Top-9; 8A2D_KXY 2/5 and 3/5. All 355 FD outputs were already indexed in
Speed40. These are not additional IDs. Local `data/local/speed38/recovery-report/`.

### Session interruption recovery

Preserve the 1,156-row Speed36 detail prefix (511 evaluated); verify its
ordered IDs, seeds and pose hashes before evaluating only the missing 184
prepared poses plus 200 preparation-failure rows. Keep the original 54 Vina
timeouts in the denominator. No baseline docking reruns. Speed38 had no
outputs yet. Use a detached private spooler and separate report paths.

## Acceptance gate

Freeze both executables, hash them and the PTX; use the same prepared library, box and scientific flags. Serialize GPU runs under `/tmp/fd-gpu-bench.lock`, separate lock timeout from execution timeout. Warm each arm; interleave AB/BA with a common input order. Separate plain DB from journaled DB. Record wall time including publication, per-stage times, evaluated work, failures, clocks and memory. Repeat noisy runs without dropping slow samples. Start with 128/512 rows, flexible cases and 1,024 rows; confirm credible improvements on 10k before a 100k qualification. Never extrapolate a small run as a measured 100k result.

Compare by task ID: status, full effort, proposals, terminal counts, stored SDF/PDBQT/TSV hashes, drained pipeline and released credits. Require CPU checks, live CUDA snapshot/drop/abort/replay and single-device screen tests. Re-run SIGKILL recovery for changes to slot lifetime or journal publication. Numerical changes require separate endpoint and paired quality validation. Multi-device qualification requires actual assigned hardware. Keep instrumentation if useful even when a performance hypothesis is rejected.
