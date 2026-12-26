# Representative-protected CUDA restarts

Experimental response to the [chain overlap audit](BASINS.md). No scoring change or production preset. Uses the existing ordered FP32 Vina grid/OPT00 CUDA kernel, not the earlier atomic audit's exact trajectory. Replay binary SHA-256 `cd2472ac20f5d8431b090658650a4176e2fb6bbf8626292494b7eb24e2b14b76` on the `ea330151` working tree. No changes to bundled PTX. The owner thread snapshots the GPU and decides which slots to restart. This does not implement device-side compaction, asynchronous load balancing or replica exchange.

```sh
cargo build --release --locked --offline -p fd-cli --example staged_search
flock -E 73 -w 1200 /tmp/fd-gpu-bench.lock timeout 1200 \
  data/local/chem-venv/bin/python benchmarks/redeploy_panel.py \
  --binary target/release/examples/staged_search --panel data/local/panel_v2/targets \
  --seeds 42 43 --out new-run
```

Each target/seed process uses one grid and workspace. Starting with 128 scrambled Halton poses, run 15 proposals and preserve a copy of every host-verified feasible chain best. Cluster these by grid objective then chain ID using greedy direct heavy-atom RMSD suppression strictly below 2 Å. The first phase is executed once. All four alternatives include its archive and its cost in their own logical accounting:

* **continue**: retain device state, 15 more proposals, cumulative counters.
* **warm**: reinitialize all chains from their individual bests, or original starts if missing. New phase-specific random streams; one initialization and 14 proposals.
* **protected**: as warm, but replace the worst half of suppressed bests (floor, at most 32) with new Halton poses at indices 129–256 corresponding to their slots. Never replace a cluster representative.
* **random**: same number as protected, choose slots uniformly by independent SplitMix64 keys among observed bests, without representative protection. Same slot-to-start mapping. The warm arm controls for changing streams and reinitializing all walkers.

Merge prefix and suffix banks and return up to nine diverse modes. Coordinates and raw objectives, not affinities, are emitted to the offline evaluator. Selection uses no crystal RMSD. The reused panel has prepared crystal starts, not independent conformers. Hits require receptor-frame heavy-atom RMSD ≤2 Å. Report RDKit chiral symmetry hits separately from direct hits. Empty banks are misses. Paired confidence intervals resample targets together with both seeds. Structural overlap is not proof of duplicated future work.

The nominal per-slot local solve count is 31 including initialization. Retry and failed initialization make actual work differ. `kernel_ms` includes prefix and respective suffix CUDA events only. `shared_wall` repeats across four rows; count once per target/seed. No per-arm wall speedup can be inferred. A no-replacement check requires all three reinitialized arms to emit identical modes. The example is an experiment and does not change the shipping archive or RNG scheme.

## Results

121 targets × seeds 42 and 43; all 968 policy rows returned modes. Total shared process wall 135.59 s. Each row below covers 242 cases. Times are summed logical CUDA events, not independent process times.

| Policy | Sym Top-1 / Top-9 | Direct Top-1 / Top-9 | Evaluations | Failed local solves | Kernel s |
|---|---:|---:|---:|---:|---:|
| continue |149 / 192|145 / 185|118,839,738|46,683|27.65|
| warm |150 / 189|143 / 187|120,053,216|47,944|27.90|
| protected |150 / 190|143 / 188|119,879,117|50,625|28.07|
| random |146 / 188|138 / 183|119,892,353|50,640|28.04|

Protected and random each replaced 5,399 slots. Nine cases required no replacement and passed the identical-bank check. Against continuation, protected gained/lost 8/7 Top-1 hits (+0.41 pp, 95% paired target bootstrap [−2.48,+3.31]) and 9/11 Top-9 hits (−0.83 pp [−4.96,+3.31]). Against warm, it gained/lost 1/1 and 2/1. Against random, it gained/lost 4/0 and 2/0. Exploratory intervals use 10,000 draws without multiple-comparison correction. There is no demonstrated benefit over continuing the same chains, so retain continuation and defer device-side relocation.
