# FD-010.02 Single-Device Screening Bucketing & Throughput Report

Status: measured on one live Blackwell GPU, 2026-12-02. Raw data: [`fd010_manifest.json`](fd010_manifest.json) (schema `fd010-screening-bench-v1`). Implementation: [`crates/fd-cli/src/screen.rs`](../crates/fd-cli/src/screen.rs), tests: [`crates/fd-cli/tests/screen_cli.rs`](../crates/fd-cli/tests/screen_cli.rs).

This report measures `ferrumdock screen --backend cuda` single-device streaming throughput, receptor-grid cache reuse, ligand-size/torsion bucket telemetry, and stage-timing breakdowns on the four prepared real-PDB complexes (`3ptb`, `1stp`, `1hsg`, `10gs`). Scientific effort per task is held strictly constant across cache modes and `--max-inflight` values.

## Environment and workload configuration

| Item | Value |
|---|---|
| GPU | NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition, compute capability 12.0 |
| Driver | NVIDIA 580.178.04 (CUDA driver API version integer 13000) |
| Device PTX | `bundled` |
| Host toolchain | rustc 1.85.1 (4eb161250 2025-03-15), `--release` (thin LTO), base commit `038d0936aa54` |
| Per-task scientific effort | `--backend cuda --exhaustiveness 8 --mc-steps 16 --local-evals 128 --num-modes 5 --spacing 0.375` |
| Warm-up | 1 untimed 16-task `3ptb` screen run before timed measurements |
| Workload 1 (heterogeneous) | 12 tasks: `3ptb`, `1stp`, `1hsg`, `10gs` x 3 seeds (`42, 43, 44`), interleaved so `--grid-cache-entries 1 --max-inflight 1` (`cold_cache`) misses on all 12 tasks (`11` evictions), while `--grid-cache-entries 4 --max-inflight 12` (`warm_cache`) hits 8/12 tasks (`4` misses, `0` evictions). Tested for `{vina, vinardo}` x `{opt00, opt01}`. |
| Workload 2 (homogeneous small ligand) | 16 tasks: `3ptb` x 16 seeds (`100..115`), warm cache (`--grid-cache-entries 4`), `--max-inflight` sweep `1, 4, 16` (`opt00`, `vina`) plus `16` (`opt01`, `vina`). |

### Ligand size / torsion bucket definitions

`ferrumdock screen` classifies each prepared task deterministically into `(atom_bucket)_(torsion_bucket)` in `batch_manifest.json` without changing `ShapeClass` dispatch or per-task effort:

| Complex | PDBQT atoms | Heavy atoms | Active torsions | Bucket label |
|---|---:|---:|---:|---|
| `3ptb` | 12 | 9 | 1 | `le16_t0-2` |
| `1stp` | 19 | 16 | 6 | `17-32_t3-7` |
| `1hsg` | 49 | 45 | 14 | `33-64_t8-15` |
| `10gs` | 39 | 33 | 16 | `33-64_t16+` |

## Workload 1: Cold cache vs warm receptor-grid reuse (`vina` & `vinardo`, `opt00` & `opt01`)

Every configuration completed `12/12` tasks with `pipeline_drained = true` and `credits_released = true`. Within each `(scoring, optimizer)` pair, `total_evaluations` is **bit-identical** between `cold_cache` and `warm_cache`.

| Run | Cache (hits / misses / evict) | Batches | Total ms | Wall ms | Prepare ms | Grid build ms | Search ms | Write ms | Overhead ms | CUDA kernel ms | Evals | Tasks/s | Evals/s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `vina / opt00` cold | 0 / 12 / 11 | 12 | 19804.9 | 19953.3 | 65.3 | 2019.7 | 17554.0 | 7.3 | 158.5 | 17526.5 | 206529 | 0.606 | 10428.2 |
| `vina / opt00` warm | 8 / 4 / 0 | 4 | 18482.9 | 18579.0 | 76.6 | 675.9 | 17549.9 | 4.3 | 176.2 | 17533.3 | 206529 | 0.649 | 11174.1 |
| `vina / opt01` cold | 0 / 12 / 11 | 12 | 17660.9 | 17748.8 | 62.3 | 2019.4 | 15423.8 | 19.6 | 135.9 | 15404.6 | 208042 | 0.679 | 11779.8 |
| `vina / opt01` warm | 8 / 4 / 0 | 4 | 16274.5 | 16391.5 | 48.9 | 672.9 | 15415.1 | 4.3 | 133.2 | 15401.1 | 208042 | 0.737 | 12783.3 |
| `vinardo / opt00` cold | 0 / 12 / 11 | 12 | 19167.8 | 19281.6 | 45.4 | 1906.0 | 17073.0 | 5.1 | 138.2 | 17057.7 | 206543 | 0.626 | 10775.5 |
| `vinardo / opt00` warm | 8 / 4 / 0 | 4 | 17995.5 | 18085.2 | 81.2 | 647.8 | 17079.5 | 5.4 | 181.5 | 17061.8 | 206543 | 0.667 | 11477.5 |
| `vinardo / opt01` cold | 0 / 12 / 11 | 12 | 16143.6 | 16235.3 | 45.5 | 1905.2 | 14051.5 | 5.1 | 136.3 | 14037.7 | 207946 | 0.743 | 12881.0 |
| `vinardo / opt01` warm | 8 / 4 / 0 | 4 | 14879.5 | 15015.0 | 49.0 | 640.8 | 14049.6 | 4.4 | 135.7 | 14036.9 | 207946 | 0.806 | 13975.3 |

### Per-bucket breakdown (`vina`, `opt00` & `opt01`, cold vs warm)

| Optimizer | Bucket | Cache | Grid build ms | Search ms | Mean task ms | p95/max task ms | Bucket tasks/s | Bucket evals/s (search) | Cold -> Warm task latency |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| `opt00` | `le16_t0-2` (`3ptb`) | cold (0/3) | 424.9 | 340.5 | 260.0 | 266.4 | 3.85 | 149587 | **-36.0%** |
| `opt00` | `le16_t0-2` (`3ptb`) | warm (2/1) | 145.1 | 339.5 | 166.5 | 267.7 | 6.00 | 150052 | |
| `opt00` | `17-32_t3-7` (`1stp`) | cold (0/3) | 443.9 | 1356.8 | 605.7 | 620.6 | 1.65 | 37694 | **-16.4%** |
| `opt00` | `17-32_t3-7` (`1stp`) | warm (2/1) | 148.0 | 1353.1 | 506.3 | 605.8 | 1.98 | 37798 | |
| `opt00` | `33-64_t16+` (`10gs`) | cold (0/3) | 716.7 | 5493.2 | 2078.8 | 2133.4 | 0.48 | 9518 | **-7.7%** |
| `opt00` | `33-64_t16+` (`10gs`) | warm (2/1) | 237.8 | 5483.5 | 1917.9 | 2067.2 | 0.52 | 9535 | |
| `opt00` | `33-64_t8-15` (`1hsg`) | cold (0/3) | 434.1 | 10363.4 | 3604.2 | 3734.7 | 0.28 | 5033 | **-2.6%** |
| `opt00` | `33-64_t8-15` (`1hsg`) | warm (2/1) | 145.0 | 10373.9 | 3511.5 | 3594.0 | 0.28 | 5028 | |
| `opt01` | `le16_t0-2` (`3ptb`) | cold (0/3) | 424.9 | 333.0 | 257.1 | 261.7 | 3.89 | 155482 | **-37.1%** |
| `opt01` | `le16_t0-2` (`3ptb`) | warm (2/1) | 142.2 | 332.7 | 161.6 | 261.9 | 6.19 | 155601 | |
| `opt01` | `17-32_t3-7` (`1stp`) | cold (0/3) | 444.7 | 1131.7 | 530.9 | 535.1 | 1.88 | 45737 | **-19.0%** |
| `opt01` | `17-32_t3-7` (`1stp`) | warm (2/1) | 148.0 | 1130.9 | 430.2 | 529.9 | 2.33 | 45767 | |
| `opt01` | `33-64_t16+` (`10gs`) | cold (0/3) | 715.9 | 5332.4 | 2028.7 | 2085.1 | 0.49 | 9804 | **-8.2%** |
| `opt01` | `33-64_t16+` (`10gs`) | warm (2/1) | 237.8 | 5326.5 | 1861.8 | 2084.0 | 0.54 | 9814 | |
| `opt01` | `33-64_t8-15` (`1hsg`) | cold (0/3) | 433.9 | 8626.8 | 3025.0 | 3149.1 | 0.33 | 6055 | **-3.2%** |
| `opt01` | `33-64_t8-15` (`1hsg`) | warm (2/1) | 145.0 | 8624.9 | 2926.9 | 3076.7 | 0.34 | 6056 | |

## Workload 2: Homogeneous `3ptb` (`le16_t0-2`) warm-cache `--max-inflight` sweep (16 tasks)

| Run | Cache (hits/misses) | Batches | Total ms | Wall ms | Grid build ms | Search ms | Write ms | Overhead ms | Mean task ms | p95/max task ms | Evals | Tasks/s | Evals/s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `opt00` inflight=1 | 15 / 1 | 16 | 2172.5 | 2265.2 | 142.2 | 1843.1 | 3.8 | 136.1 | 127.3 | 263.0 | 273812 | 7.365 | 126036 |
| `opt00` inflight=4 | 15 / 1 | 4 | 2168.1 | 2264.5 | 142.3 | 1842.6 | 3.1 | 130.8 | 127.3 | 263.1 | 273812 | 7.380 | 126291 |
| `opt00` inflight=16 | 15 / 1 | 1 | 2172.0 | 2278.0 | 142.1 | 1842.5 | 2.8 | 133.2 | 127.4 | 262.9 | 273812 | 7.367 | 126065 |
| `opt01` inflight=16 | 15 / 1 | 1 | 2153.9 | 2253.7 | 142.4 | 1825.3 | 2.8 | 132.0 | 126.4 | 256.1 | 275734 | 7.428 | 128014 |

## Key findings

1. **Receptor-grid caching delivers 3.0x grid-build reduction cleanly without changing scientific work:** Across all 4 `(scoring, optimizer)` configurations in Workload 1, warm caching (`--grid-cache-entries 4`) cut `grid_build_ms_total` from 1.91–2.02 s to 0.64–0.68 s while preserving exact per-task `total_evaluations`.
2. **Amdahl's Law across ligand buckets:** On small rigid ligands (`le16_t0-2`, `3ptb`), grid build is ~55% of cold task time, so receptor caching lowers mean task latency by **36–37%** (260 -> 166 ms in Workload 1, and **127.3 ms / 7.37–7.43 tasks/s** at 15/16 hits in Workload 2). On 14-torsion `33-64_t8-15` (`1hsg`), search dominates (~8.6–10.4 s across 3 tasks), so grid caching improves end-to-end latency by ~3%.
3. **Host stage costs are small; single-ligand kernel dispatch is the current throughput bottleneck:** Host `prepare_ms_total` is 45–81 ms for 12–16 tasks (~4–7 ms/task), `write_ms_total` is 3–20 ms (<2 ms/task), and `pipeline_overhead_ms` (dominated by CUDA context creation) is ~131–182 ms once per process. In Workload 2, increasing `--max-inflight` from 1 to 16 collapsed `batches_dispatched` from 16 to 1 with flat total runtime (2.17 s), confirming that `screen.rs` currently executes each task's 8-chain GPU kernel sequentially without cross-ligand kernel packing.
4. **Optimizer impact on screening throughput:** Switching `opt00 -> opt01` improved Workload 1 warm-cache throughput by **+13.6% on Vina** (`0.649 -> 0.737 tasks/s`) and **+20.8% on Vinardo** (`0.667 -> 0.806 tasks/s`), driven by lower per-kernel time in the larger `33-64_t8-15` bucket.

## Limitations

- Single GPU (`RTX PRO 6000 Blackwell Max-Q`), single-process `ferrumdock screen`, no cross-ligand GPU kernel batching or multi-GPU scaling.
- `Workload 1` uses 4 complexes repeated across 3 seeds (12 tasks total); larger chemical libraries with hundreds of distinct ligands sharing one receptor would show much higher cache hit rates (>99%) and expose host PDBQT/SDF writing or cross-ligand kernel packing as the next optimization targets.


## Qualifying the current automatic scheduler

Run the following on one visible GPU with a supported driver. The output
directory must be new. The default workload screens four prepared ligand
layouts against the same 3PTB receptor and box at three seeds. It uses the
ordinary eight-chain, ligand-scaled search effort. This is a scheduling
comparison. Only 3PTB is a native receptor–ligand pairing in this workload.

```sh
cargo build --release -p fd-cli --locked --offline
python3 benchmarks/screen_single_gpu.py --out results/single-auto
```

The runner alternates the default screen and a reference with one in-flight
task, three times each. It checks per-task identities, scientific configuration,
scores, poses and evaluation counts and records measured GPU identity, timings,
actual mixed-task fractions and median tasks per second. The rate includes
preparation, grids, docking and output. Exit 0 with status `passed` requires
observed mixed execution and matching outputs. Exit 2 with `not_exercised`
retains a valid zero-coverage measurement. Exit 1 records a failed run or
audit. Use `--manifest PATH` for a prepared library or `--plan-only` to
validate the input plan without hardware. Plan generation has no timings.

The current dispatch policy can predict zero eligible mixed tasks on this
workload. We evaluated its selection function on the host with the four
[FD-005 ligand shapes](fd005_blackwell_report.md), eight chains per task,
BFGS and a 188-SM launch profile. It selected warp for 3PTB and 1STP and
requested block for 1HSG and 10GS. The ordinary CLI maps the latter requests
to warp. All four therefore use a solo warp mapping, while automatic mixed
packing currently requires a solo thread mapping. The expected mixed fraction
for these 12 tasks under this profile is 0/12. This calculation has no GPU
timings. A lab manifest can reveal coverage for a different workload.

### Warp and block policy evidence

The existing FD-009 harness also supports a paired end-to-end run to inform
any future promotion of the block-per-pose solver. Both mappings are forced
only in this benchmark. It redocks each ligand into its native receptor at
8 chains, 16 MC steps and a cap of 128 evaluations per local solve, using
BFGS and L-BFGS and three seeds. Each pair uses the same inputs, search
settings and seed. The report retains successful runs, failures and skipped
trials, checks the observed mapping, and records actual evaluations, wall and
kernel time, score, and receptor-frame raw and symmetry-corrected RMSD.

```sh
cargo build --release -p fd-cli --bin ferrumdock --locked --offline
cargo build --release -p fd-cuda --example fd009_optimizer_bench --locked --offline
target/release/examples/fd009_optimizer_bench --compare-local-mappings \
  --ferrumdock-bin target/release/ferrumdock --max-seconds 3600 \
  --json results/single-auto/mappings.json
```

A complete report requires observations for every planned trial. Check paired
quality and wall times within ligand and optimizer before changing automatic
mapping. This revision supplies the experiment. The timing tables earlier in
this report describe the historical FD-010 binary.
