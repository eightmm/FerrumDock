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
