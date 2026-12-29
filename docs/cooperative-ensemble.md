# Cooperative conformer experiments — 2026-12-29

Research only. These experiments implement two different pieces. The first
combines independent per-conformer **CPU** CSA/RE8 searches at final selection.
The second tests the **CUDA** checkpoint with reciprocal children on one
ligand. Neither implements cross-conformer migration, repeated generations,
a screening preset, or an end-to-end GPU ensemble.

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
