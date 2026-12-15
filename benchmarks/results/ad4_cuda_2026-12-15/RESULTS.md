# AD4 CUDA validation, 2026-12-15

## Increment 1 — Fixed-pose analytic grid scoring

`score-complex --backend cuda --mode grid --scoring ad4` evaluates the
prepared identity pose on the native analytic radial AD4 grid. The reported
score adds intermolecular energy and the modeled torsional entropy.
Intramolecular energy and the box penalty are separate. The CLI records one
value-only evaluation and zero optimization evaluations. Imported AutoGrid
files use the existing CPU CLI, and the CUDA library has a separate imported
map evaluator.

The tested source is `f30c3e3c91687a1a1908178350a4a39d979c82fe`.
The PTX SHA-256 is
`bbd56e18b4f32c31d7ebf1887c3335be696ed799e1aea9010c80f9bfa46daa2a`.
The combined kernel source SHA-256 is
`535bae848f3ef4ae8e99f943a8ebaf4c8224e74ed440e488ec05b09805902d60`.
Job 4211 rebuilt PTX and the manifest twice from independent directories
with the pinned cuda-oxide backend and Rust 1.99.1. Both copies matched
byte for byte. CUDA 13.1 `ptxas` assembled the artifact for SM75, SM89 and
SM120. The bundle targets SM75, PTX 7.0. The host uses Rust 1.100.1.

### Analytic grid comparisons

The timed commands used the checked-in wide fixture boxes at 0.5 Å. Wall
time covers one fresh invocation per case, including preparation reads,
grid construction, evaluation and process teardown. Prior GPU tests may
warm the job-local JIT cache. Each timed command used one pinned CPU.
These single observations establish fixture behavior with the same
parameters. Repeated throughput and docking quality are unmeasured.

| Slurm / GPU | Fixture | CPU FP64 inter (kcal/mol) | CUDA inter (kcal/mol) | Absolute difference | CPU / CUDA wall (s) |
| --- | --- | ---: | ---: | ---: | ---: |
| 4214 / RTX 5070 Ti | 3PTB | −2.205446957427 | −2.205447196960 | 0.000000240 | 3.0521 / 0.3977 |
| 4214 / RTX 5070 Ti | 10GS | 2167.739320013253 | 2167.739746093750 | 0.000426080 | 3.6642 / 0.5108 |
| 4215 / RTX 4070 Ti SUPER | 3PTB | −2.205446957427 | −2.205447196960 | 0.000000240 | 4.5272 / 0.3584 |
| 4215 / RTX 4070 Ti SUPER | 10GS | 2167.739320013253 | 2167.739746093750 | 0.000426080 | 5.4750 / 0.4561 |

Jobs 4214 and 4215 passed all four timed comparisons and both live compact-box regressions
at the same 0.001 kcal/mol threshold. Job 4216 independently checked the
wide and compact cases on the RTX 4070 Ti SUPER, including bit-identical
energy terms with and without derivatives, finite gradients in prepared
atom order, and closed faces and immediate outside rejection on a native
0.1 Å lattice. The compact 10GS absolute difference was 0.000046897
kcal/mol. The large positive wide-box 10GS score is a close-contact
numerical stress case.

Job 4214 ran on server3, RTX 5070 Ti. Job 4215 ran on server1, RTX 4070
Ti SUPER. The release binary SHA-256 matched across both builds
(`95604b8dcc3c06b32faead3238e4fa648d9d5880ddc46097c22c5d7188217380`).
The earlier server3 job 4198 used the pre-repair PTX, passed its CUDA
crate control and timed scores, and failed the compact 10GS regression
described below.

### Independent classical map check

On both final GPU jobs, the pinned 1IEP CPU and CUDA imported-map tests each passed
their three translations against separately recorded AutoDock 4.2.6
`epdb` intermolecular scores. The largest absolute CUDA difference was
0.0000429535 kcal/mol. This evidence covers rigid poses on the supplied
classical maps. Native analytic grids use unsmoothed radial potentials.
[Map pins and upstream protocol](../../../docs/ad4-scoring-parity.md)

### Precision changes and control outcomes

Jobs 4198 and 4199 both measured a compact 10GS absolute discrepancy of
0.001112771 kcal/mol. Job 4202 isolated +0.001864140 kcal/mol in native
map construction and −0.000751369 kcal/mol in lookup and accumulation.
The repair kept receptor-relative coordinates, distance geometry and
cutoff classification in FP64, with FP32 radial terms and map samples.

Jobs 4207 and 4205 verified the repaired compact case. Job 4205 identified
a remaining 0.002747748 kcal/mol discrepancy on wide 10GS. Job 4209
attributed −0.002828518 kcal/mol to the FP32 lookup coordinate frame.
Compensated FP32 summation alone left an absolute error above 0.0022 kcal/mol
on that case. The final fixed-pose path uses FP64 lattice addresses and
compensated FP32 intermolecular accumulation. Legacy optimizer and imported
map lookup retain their existing arithmetic. Both fixture boxes and the
0.001 kcal/mol tolerance were retained. Job 4204, queued for the intermediate
revision, was cancelled before execution.

The RTX 5070 Ti `fd-cuda` control passed all 204 tests. The RTX 4070 Ti
SUPER control had 203 passes and the
known CR-06 failure on 1HSG, opt00, batch 16. Thread and warp mean energies
were −16.014291003346443 and −16.2478546500206 kcal/mol, an absolute
difference of 0.2335636 kcal/mol against the 0.2 bound. Its CPU FP64 endpoint
replay passed. The independently recorded AD4 score, minimize, dock, CPU
oracle and CUDA oracle lanes passed. Slurm recorded exit 1 for the
combined job because the CR-06 failure remained visible.

The first pinned baseline regeneration, job 4201, did not reproduce the
previous checked-in PTX digest. The rebuilt baseline differed in the
existing LGA child function. Job 4208 checked the older bundle against the
first repaired bundle at fixed parameters on 3PTB. For Vina and Vinardo,
direct and grid score stdout matched after removing the PTX digest line,
and resident LGA pose and score files, configuration and effort matched
exactly. The normalized Vina, Vinardo and resident LGA PTX instruction
bodies matched between the first repair and the final regeneration. The
final instruction change is confined to the AD4 fixed-pose kernel.
[Job 4208 compatibility receipt](grid-score/geometry-repair/vina-vinardo-compatibility.json)

Job 4222 directly compared the original and final CUDA release binaries on
3PTB with the RTX 4070 Ti SUPER. All six cases matched exactly under the
same comparison, including both Vina and Vinardo resident LGA outputs.
[Job 4222 compatibility receipt](grid-score/final/vina-vinardo-compatibility-4222.json)

### 3PTB GPU trace

Both GPUs used driver 595.99.02, advertising CUDA 13.2. On the RTX 5070
Ti (compute capability 12.0), the trace recorded 47.258 ms for grid
construction and 26.560 µs for pose evaluation. It recorded 2.044 MB in 11
uploads (83.041 µs) and 1.930 MB in two downloads (68.129 µs).

On the RTX 4070 Ti SUPER (compute capability 8.9), the
Nsight Systems trace captured 52.014 ms for analytic grid construction and
20.864 µs for fixed-pose evaluation. The trace recorded 2.044 MB uploaded
over 11 transfers (92.066 µs of transfer time) and 1.930 MB downloaded over
two transfers (76.129 µs). These are device-stage observations from one
profiled invocation. The SM89 grid entry assembled with 48 registers per
thread and no spills. Both devices denied Nsight Compute performance
counter access (`ERR_NVGPUCTRPERM`), leaving achieved occupancy and kernel
DRAM throughput unmeasured.

Job 4213 passed formatting, strict Clippy, locked offline workspace tests
(1,545 passed, 87 ignored), CLI status and help, 47 Python tools tests and
the 424-test benchmark suite (4 skipped).

[Slurm script](score_grid.sbatch) · [Runner](score_grid.py) ·
[Slurm accounting](grid-score/slurm-accounting.tsv) ·
[RTX 5070 Ti run](grid-score/final/rtx5070ti/score-complex.json) ·
[RTX 4070 Ti SUPER run](grid-score/final/rtx4070tisuper/score-complex.json) ·
[Environment and binary hash](grid-score/final/rtx4070tisuper/environment.json) ·
[Workspace results](grid-score/workspace-summary.json) · [Checksums](SHA256SUMS)

Published raw logs retain numerical output and statuses. Private paths and
terminal-only trailing whitespace were removed.
