# External engine and optimizer comparison harness

Run `benchmarks/compare_engines.py` against locally installed, pinned binaries.
It uses the existing four prepared reference complexes, preserves every seed
and run (including failure), records arguments, binary/input hashes, version
probes, process wall time, and PDBQT rank/score/RMSD. The graph symmetry
diagnostic preserves retained graph/AD labels and declared metadata but is
not stereo-aware; do not present it as chemically validated symmetry RMSD.
Direct receptor-frame heavy-atom RMSD is the primary metric until source
graph/stereo mapping is independently validated. Output serial/name/AD-type
mismatch is a failed evaluation, not reordered by a distance heuristic.

```bash
python benchmarks/compare_engines.py \
  --ferrumdock target/release/ferrumdock --gnina /path/to/gnina \
  --unidock /path/to/unidock --out runs/latency \
  --seeds 42 43 44 45 46 --optimizers opt00 opt01 opt02 opt03 --repeats 3
```

For a paired CPU comparison of independent MC and `steric-cooperative-v1`,
use the same FerrumDock executable for both arms.

```bash
python3 benchmarks/compare_engines.py \
  --ferrumdock target/release/ferrumdock --out runs/steric-pairs \
  --cases 3ptb 1stp --seeds 42 43 --fd-steric-comparison-cap 32768
```

The cap must be at least 37. The promotion reserve rounds 15% down,
leaving at least 32 search evaluations for exploration, two per walker.
The runner fixes CPU Vina, opt00, one thread and 16 walkers. It rejects external engines and manual step overrides, and
alternates which arm runs first across all case, seed and repeat pairs.
For completed runs and terminal `no_valid_pose` failures, the runner checks
the manifest against the requested search configuration and records its
digest, actual effort and stage times. Invalid receipts count as failures
without measured work. The CPU comparison skips GPU discovery.
The cooperative receipt includes both promotion phases and unused budget.
The latency adapter preserves search evaluation counts when present.
Grid construction and file output contribute to wall time outside that cap.
Equal caps alone do not establish equal realized work or matched time.

GNU/driver and CLI version compatibility must be checked by actual execution.
GNINA empirical baseline disables CNN and GPU and requests no added ligand H.
Uni-Dock uses --gpu_batch with a single ligand here and --search_mode balance
unless overridden. These are requested settings, not matched energy evaluations.
Run sweeps over FD chains/steps/local evals, GNINA exhaustiveness and Uni-Dock
search modes. Compare latency and success at matched quality/time, not raw
flag equality. Keep original reports, including all seeds and failed runs.
Do not rank affinity magnitudes across implementations as calibrated binding
free energy. The harness does not implement native batched comparators yet:
follow with one-receptor many-ligand and independent paired-batch (Uni-Dock
--paired_batch_size) workloads, measuring all input, grid and output overhead.
No results are claimed in this PR. See official GNINA README
https://github.com/gnina/gnina and Uni-Dock README
https://github.com/dptech-corp/Uni-Dock/blob/main/unidock/README.md.
