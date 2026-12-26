# External engine and optimizer comparison harness

## Same-receptor stream comparison

Use one assigned visible GPU. The screen comparison manifest has `receptor_fdmol`,
`receptor_pdbqt`, `box_json` and a `ligands` array of objects with `task_id`,
`ligand_fdmol` and `ligand_pdbqt`. Paths are relative to the manifest. Provide
matching prepared pairs, not crystal structures for unrelated ligands.

```bash
FD_CUDA_MC_WARPS_PER_BLOCK=4 python3 benchmarks/screen_batch_compare.py \
  --manifest library.json --seeds 42 --batch-max 64 \
  --arms fd_screen_rmc_1024x15 fd_screen_rmc_1024x15_stream16 unidock_gpu_balance_batch \
  --ferrumdock-bin target/release/ferrumdock --unidock-bin /path/to/unidock \
  --out-jsonl speed.jsonl --out-summary speed.json
```

The environment override selects the alternate four-warp kernel for both
native arms. Repeat with it unset for the auto kernel (now also alternate
four-warp on major 12 with 1024 active chains and 1–64 atoms). To compare
heterogeneous layouts use `fd_screen_rmc_1024x15_ragged16`, which adds
`--ragged-mc` to the `stream16` arm and uses the separate ragged kernel.
[Prepared-library trial](../benchmarks/results/vina127_reference/HETERO_SCREEN.md).
`stream16` adds only
`--max-inflight 16 --output-worker`. It does not imply 16 tasks per kernel
launch. For a 2×2 scheduling comparison add `fd_screen_rmc_1024x15_stream32`,
`fd_screen_rmc_1024x15_dynamic16` and `fd_screen_rmc_1024x15_dynamic32`.
The dynamic variants set `--dynamic-slots`; the new arms check the reported
window and slot policy. All four keep the same scientific flags. Compare
`fd_screen_rmc_1024x15_ordered16` against `fd_screen_rmc_1024x15_stream16`
to isolate the ordered gradient kernel on hardware where auto selects four
warps, or explicitly set the four-warp override. Unlike scheduling-only
controls, this changes FP32 summation order. Check native `poses_sha256`,
effort counters and failures by task
and seed. Sum subprocess wall once per batch; per-row wall is amortized.
`fd_screen_rmc_high_stream16` is a separate **lower-work** 128×30 schedule,
not an operational speedup of 1024×15. No RMSD is inferred here.

## Single-complex comparisons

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


## Matched proposal ceilings (`run_external_panel.py`)

Native FP32 `fd_cuda_rmc_128x120`, `fd_cuda_rmc_384x40`, `fd_cuda_rmc_512x30`
and `fd_cuda_rmc_1024x15` set `--exhaustiveness` × `--mc-steps` = 15,360,
with `--local-evals 128` and `opt00`. These are not Vina 1.2.7 CUDA probes
and do not match the actual number of evaluations of Uni-Dock balance.

## Uni-Dock same-receptor batch arms (`run_external_panel.py`)

`unidock_gpu_balance_batch` and `unidock_gpu_detail_batch` are opt-in arms; the
existing single-ligand `unidock_gpu_*` arms are unchanged. Targets that share
byte-identical `receptor.pdbqt` and the same box are packed into one
`unidock --gpu_batch` process, at most `--unidock-batch-max` (default 64)
ligands each. Ligands are staged as `<target_id>.pdbqt` so every output
`<target_id>_out.pdbqt` maps to exactly one task. Planning aborts before any
launch on unsafe or case-colliding target IDs or byte-identical ligand files
within a receptor/box group. Staged IDs allow ASCII alphanumerics followed
by alphanumerics, hyphens or underscores; no dots.
`--resume` requires complete batches with unchanged ordered membership; a
partial batch needs a fresh output, not a smaller launch with different RNG
assignment. Native rows capture available proposal, evaluation and local
solve counters from the per-task manifest, including on failed exits.

Every task keeps its own row, so failures stay in planned denominators: a
nonzero exit or timeout (`--timeout` x batch size) fails all tasks in the
batch; a missing or invalid output fails only that task. Unexpected extra
outputs are flagged as `batch_warning`. Rows carry `batch_id`, `batch_size`,
`batch_targets`, `batch_wall_seconds` and `batch_exit_code`; `wall_seconds` is
the batch wall divided evenly across tasks, so summed wall equals real batch
wall. This is amortized cost, not per-ligand latency. Batches of one are
valid but do not demonstrate batching. A Uni-Dock 1.2.0 GPU smoke test
ran two distinct ligands (3PTB, 1STP) against the 3PTB receptor/box in
both modes; both produced two parseable task outputs (not a quality test).
Mixed-receptor `--paired_batch_size` is not covered.
