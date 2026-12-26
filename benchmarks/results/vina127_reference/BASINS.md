# Fixed Vina-form objective: chain overlap and local BFGS diagnostics

Working tree based on ea330151. No changes to scoring, product defaults or kernels. Reused panel_v2, six per prepared BRANCH bin (0–3, 4–7, 8–12, ≥13), selected by `random.Random(2026).sample` sequentially within sorted bins. IDs in order: 1m2q 1xow 2p98 3nhl 4oez 1yp6; 5eu1 1zgy 2ada 1xur 1stp 4g8z; 3twd 3f8y 4iqk 3ckz 4rsy 1ydt; 1hpx 10gs 1ygc 1elb 1elc 1hxw. Small exploratory sample, not population estimates.

## GPU chain observations

Frozen speed8 `final`, RTX PRO 6000 Blackwell Max-Q. Single-case `dock --backend cuda --resident-mc --scoring vina --optimizer opt00 --search-strategy mc --exhaustiveness 128 --mc-steps 30 --local-evals 128 --num-modes 9 --seed 42 --audit-resident-mc-candidates --audit-resident-mc-every-step` plus case paths. These are the supported diagnostic settings, not ordered 1024×15. Strip `FD_RESIDENT_MC_AUDIT` and tab from matching stderr lines, gzip JSONL to `<root>/<id>/trace.gz` beside manifest.json. `python benchmarks/resident_basin_audit.py <root>` requires NumPy. Timing of synchronous observation is not a throughput comparison.

Carry forward the last observed feasible best per chain; sort by energy then chain ID and suppress direct heavy RMSD <2 Å against representatives. This measures structural overlap, not equivalence of energetic minima, future trajectories or actual archive membership. The final winner is the lowest observed best at step 30, not a crystal hit.

| Step | Observed | Suppressed | Later winner suppressed (targets / 24) | Median remaining best improvement |
|---:|---:|---:|---:|---:|
|0|2371|330|3|1.857|
|5|2888|814|9|0.392|
|10|2951|1091|9|0.128|
|15|2982|1270|5|0.01045|
|20|2995|1434|5|0.000009|
|30|3004|1629|0|0|

At step 15 the four torsion strata had 547/705, 382/754, 302/761 and 39/762 overlapping bests. At 1 Å overall overlap fell to 799/2982 and four later winners still fell inside a cluster. At 2 Å three of the five later winners improved the panel case best by <0.001, but 4rsy improved by 0.611. This is not a counterfactual rerun; no blanket chain deletion.

## Matched starts: CPU FP64 local grid solves

`cargo run --release --locked --offline -p fd-cli --example staged_search -- --audit-bfgs CASE_DIR` uses the existing ordinary and diagonal-preconditioned OPT00 paths on the same 64 scrambled Halton starts per target (seed 42), grid 0.375 Å. Independent restarts at caps 1/32/64/96/128, iteration limit 128. Initial objectives matched exactly. The 15,360 checkpoints include 1,536 starts. Optimizer trial limits include invalid chart trials that do not invoke the grid; reported calls count actual evaluator calls. Equal nominal limits are not equal work. Scaled gradient norms are not unscaled norms.

| Policy | Cap | Grid calls | Median final objective | Zero penalty |
|---|---:|---:|---:|---:|
|Plain|128|82,468|19.782|1,164|
|Diagonal|96|86,918|3.123|1,247|
|Diagonal|128|123,469|−2.078|1,250|

Diagonal 96 vs plain 128 improved 898/1,536 endpoints, median paired change −2.033; diagonal 128 improved 1,010, median change −5.678. All runs terminated at the evaluation limit. These independent starts are not MC mutations and objective reductions are not redocking hits.

Counterfactual early exit at 96 if zero penalty, gain from 64 ≤0.01 and direct movement <0.1 Å: triggered 14 plain and 36 diagonal starts. The remaining calls were only 81 and 708 respectively, and one start per arm still improved by >0.1. No early-exit policy adopted. These figures compare prefixes, not net savings from rerunning checkpoints.

## CPU redocking check

Same 24 targets × seeds 42 and 43, 96/96 completed. Frozen CLI, `dock --backend cpu --cpu-threads 4 --scoring vina --optimizer opt00 --search-strategy mc --exhaustiveness 16 --mc-steps 15 --local-evals 128 --num-modes 9 --precondition none|diagonal`, alternating order. Plain → diagonal: 1,263,185 → 1,453,466 calls, summed process wall 20.80 → 21.27 s, RDKit chiral symmetry RMSD ≤2 Å Top-1 21 → 16 of 48 and Top-9 27 → 24. Paired 95% target bootstrap differences −10.42 pp [−25.00,+2.08] and −6.25 pp [−22.92,+10.42]. No demonstrated quality or speed improvement. Keep plain BFGS as control; do not infer GPU performance from CPU results.
