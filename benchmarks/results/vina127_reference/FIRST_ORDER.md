# Standalone first-order CUDA and staged research search

Working tree based on `ea330151`, not a released preset. No changes to reference Vina, production ranking, resident MC solver selection or work defaults. Linux x86_64, RTX PRO 6000 Blackwell Max-Q CC 12.0, driver 580.178.04, shared host. Host Rust 1.100.1, device Rust 1.99.1, existing build script, sm_75 PTX, no additional math flags. Byte-identical fresh reproduction, 42 entries / 32 sources.

- Source digest `75cbb3c06c23edca0cfe180555eac164b3b7e2fc39823bbafcc03831358c44ac`
- PTX `fc0af36bc22180f5797886962c55a29cfcdcc88d3e234f1697189e3fa30999c1`
- Manifest `a159f35d4e1abf2a283e7560fffaedb06fbc6db06e93d26594c9ba1b6ddef70f`

## Matched-start diagnostic

```sh
cargo run --release --locked --offline -p fd-cuda --example fd009_optimizer_bench -- \
  --skip-dock --box-clamped --grid-repeats 1 --lbfgs-history 7 --first-order --json first.json
```

Part B only. Six fixture/profile sets × 64 starts per arm. FP32 warp kernels, one warm-up then three repeats. Wall sums the six mean synchronized batch durations including copies, not setup or full docking. Work and outcomes use the first timed repeat. Mean objectives and gradients are descriptive pooled diagnostics, not comparable binding affinities across profiles. Same maximum 128, **not equal actual work**.

|solver|mean objective|mean gradient norm|feasible /384|evals|updates|failed|wall ms|event ms|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|BFGS|18.271|29.699|367|40589|16797|109|141.817|141.603|
|L-BFGS m7|16.650|20.212|352|46254|27191|46|147.347|147.154|
|FIRE|14.826|15.865|360|48630|48246|21|144.445|144.235|
|FIRE RMS|12.709|10.848|356|48595|48211|25|141.872|141.678|
|BB1|44.969|27.189|329|49097|29463|5|141.930|141.753|
|BB1 RMS|27.730|17.613|326|48979|29084|9|141.292|141.127|

No gradient convergence. Failure includes line-search and numerical exits; FIRE accepts finite uphill trajectories and returns the best accepted state, so failure rates are not interchangeable. RMS FIRE improved the mean versus BFGS in only 3/6 sets. BB1 uses positive-curvature spectral steps and Armijo; neither BB arm beat BFGS on any set's mean. No demonstrated latency win.

First order uses 180 registers / 560 B local per thread, shortlist 36 / 0. At 128 threads/block the driver reports limits of 2 and 12 blocks/SM respectively (16.7% and 100% warp ceilings, not utilization; shortlist launches only one block). Existing MC warp 255 / 1328. The common Hessian allocation remains. CR07 checks independent FP64 atom displacement finite differences for the RMS metric, the first kick/step, budget and CPU endpoint energy on 3PTB and 1HSG. GPU shortlist checked against CPU sorted distinct cells including ties, tails, exhausted cells and 4096 inputs.

## Staged smoke, not a screening benchmark

```sh
cargo run --release --locked --offline -p fd-cli --example staged_search -- \
  --fixture 3ptb --seed 42 --solver fire --final-solver opt03
```

Four prepared fixtures (3ptb, 1stp, 10gs, 1hsg), seeds 42/43, 4096 scrambled Halton starts, GPU grid evaluation, host distance selection of up to 128 starts, GPU warp solve cap 128, up to 16 diverse FP64 direct refinements cap 64 plus explicit rescore, top 9. Direct heavy-atom order RMSD ≤2 Å without symmetry, no PoseBusters. Wall sums eight separate processes, one sample each, no warm-up subtraction. All 128 runs returned at least one valid mode. Different runs and binaries; not a speed ranking.

|GPU → FP64|Top-1/9 of 8|wall s|
|---|---:|---:|
|BFGS → BFGS|5/5|3.260|
|FIRE → BFGS|5/5|3.275|
|FIRE RMS → BFGS|3/4|3.290|
|BB1 → BFGS|4/5|3.264|
|BB1 RMS → BFGS|2/3|3.296|
|FIRE → AdaDelta|5/5|3.189|
|FIRE RMS → AdaDelta|3/4|3.232|
|BB1 → AdaDelta|3/4|3.185|
|BB1 RMS → AdaDelta|2/3|3.174|

`--selector gpu-cells` selects one seed per 1.5 Å cube, not a pairwise distance constraint. It stages energies/cell IDs via the host. With RMS FIRE and FP64 BFGS: cells alone 2/3 (3.246 s); adding `--global map`, `de`, `combined` respectively 2/3, 2/3, 2/4 (3.448, 3.470, 3.461 s). Combined with AdaDelta 2/3 (3.412 s). The CPU global stage uses up to 32 selected parents and 256 FP64 direct calls including initialization, archive capacity 64. Additional poses are separately grid scored and minimized, not substitutions within a fixed budget.

`--re8` adds a parallel seed source, **not BFGS-free**: 16 starts, three eight-step GPU steric intervals with OPT00 cap 48 and two exchange sweeps. Only hard-slot eligible observations are fed to the common GPU solver. Reported cumulative RE counts include both cross evaluations per attempted pair. Cells plus RE8 3/5 (6.794 s), plus both combined global and RE8 3/5 (6.994 s, includes feature reporting). Not the full cooperative controller. No evidence of a throughput advantage.

`--features` computes uncalibrated FerrumScore descriptors without ranking changes. The combined+RE8 runs yielded 18 feature rows for 1STP. 3PTB had unsupported metals; 10GS and 1HSG failed donor geometry. No atom deletion, inferred rings or inferred cations. Missing information is not a measured zero. No calibrated strain, solvation or affinity claim.

Local records: `data/local/speed6/{final.json,profile.log,run/,adadelta/,live.log,cpu.log}`. FD009 binary `c63a616a91c763e78cd00d3933af674a595693ccc33e62ff129117da5afb915f` predates extra JSON settings labels. Staged BFGS-final `52504accdaa01bd36223279ddc4ff689a180bddc4de4935d7d7bc70c8158fa27`; AdaDelta-final `b10cf2761dd123daf5e8b08d19e98d82cd3f13c549a25b498927a96d08368be0`. Next: equal-work and time-calibrated comparisons, larger symmetry-aware evaluation and independent validation before any promotion.
