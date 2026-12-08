# Correctness and performance protocol

Measured results and their scope are recorded in the [results summary](results-summary-2026-12-08.md).

The component support matrix, fixture provenance and numerical gate proposals
are in [compatibility-and-validation.md](compatibility-and-validation.md).
Result-file and task/attempt accounting are in [cli-and-artifacts.md](cli-and-artifacts.md).

## 1. Questions to answer

1. Does the implementation evaluate the intended objective and derivatives correctly?
2. Does moving work to CUDA improve the intended workload after transfer and scheduling costs?
3. Does a faster search preserve or improve useful docking outcomes at a stated compute budget?

These questions require different experiments. A synthetic optimizer test answers neither docking accuracy nor CUDA speed. A pair-term match establishes neither the full empirical scoring function nor upstream docking compatibility.

## 2. Validation ladder

| Level | Check | Required evidence |
| --- | --- | --- |
| Primitive | Pair energies/derivatives; transforms; reductions | Analytic cases, finite differences, invalid-input behavior |
| Prepared objective | Intramolecular/receptor terms, exclusions, grid derivatives | Pinned fixtures and scorer/preparation details |
| CPU versus CUDA | Same prepared poses and declared objective | Absolute/relative errors by term and ligand class |
| Local optimization | Same starting poses | Energy/gradient distribution, failures, evaluation counts, latency |
| Full docking | Same benchmark tasks and declared budgets | Pose validity, Top-1/Top-k success, runtime, seed variation |
| Deployment workload | Real batch composition and device count | Throughput, latency distribution, total wall time, scaling |

Choose numerical tolerances from the objective, precision, and downstream sensitivity. Do not quietly loosen a tolerance to make a test pass. Record the reason for any change. Finite-difference tests should avoid exact nonsmooth cutoffs, while separate tests exercise both sides of those boundaries.

Use the atom-record, typing, molecular-pair, grid, and reported-score golden-fixture groups in [chemistry-and-scoring.md](chemistry-and-scoring.md#9-golden-fixtures-and-completion-gates). Preserve preparation metadata and original atom maps so a numerical discrepancy can be separated from an input/typing discrepancy.

## 3. Comparators

The baseline set should include a pinned GNINA build with CNN scoring disabled and at least one relevant GPU docking engine, such as Uni-Dock or Vina-GPU. Select exact versions before running; record executable/build hashes, scoring settings, preparation, search box, and hardware [R1–R3, R7](references.md).

For independent receptor–ligand pairs, include Uni-Dock's documented `paired_batch` mode where applicable, with its Vina scoring and paired-input contract. Do not compare only a per-complex invocation if the upstream program already supports the relevant batched workload.

Do not compare default commands as if their effort and scientific behavior were identical. `exhaustiveness`, MC steps, trajectories, local iterations, and scoring evaluations may have different meanings. Record them individually. Compare both:

- **Equal elapsed GPU/host time:** quality achieved at a fixed wall-time budget.
- **Matched quality:** time needed to reach a predeclared success criterion.

A fixed-evaluation-budget experiment is useful for isolating search behavior, but it does not replace the wall-time comparison. CPU reference thread counts must always be shown. A GPU-to-single-CPU-core ratio and a GPU-to-multicore ratio are different claims.

### Reproducing the development comparator stages

Use the pinned workloads and executables in the [Vina/FerrumDock protocol](../benchmarks/results/external_comparator_2026-12-08/PROTOCOL.md) and [AutoDock-GPU/AutoGrid protocol](../benchmarks/results/autodock_gpu_comparator_2026-12-08/PROTOCOL.md). The former pairs `stage1.sbatch` with `run_stage1.py`. The latter uses `run_stage.sbatch`, `build_maps.py` and `run_adgpu.py`. Run `oms slurm-lint` on the relevant job scripts before submission. Check the per-stage `environment.json` receipts for execution and hardware evidence, including CPU affinity, GPU identity where applicable, and Slurm accounting. [Vina/FerrumDock Slurm script](../benchmarks/results/external_comparator_2026-12-08/stage1.sbatch) · [AutoDock-GPU Slurm script](../benchmarks/results/autodock_gpu_comparator_2026-12-08/run_stage.sbatch) · [Stage-one worker](../benchmarks/results/external_comparator_2026-12-08/run_stage1.py) · [Map builder](../benchmarks/results/autodock_gpu_comparator_2026-12-08/build_maps.py) · [AutoDock-GPU worker](../benchmarks/results/autodock_gpu_comparator_2026-12-08/run_adgpu.py)

## 4. Workload matrix

| Workload | What it reveals | Minimum variation |
| --- | --- | --- |
| One receptor, one ligand | Single-task latency and launch overhead | Atom/torsion counts, easy/difficult poses |
| One receptor, many ligands | Saturated throughput and grid reuse | Batch sizes, heterogeneous ligand sizes |
| Many independent receptor–ligand pairs | Grid turnover and scheduling | Receptor sizes, pocket boxes, ligand sizes |
| Many initial poses, fixed complex | Local optimizer performance | Initial strain/clashes and pose quality |
| Multiple GPUs | Scaling and host bottlenecks | Same total workload and per-device assignment |

Start small and representative. The exact dataset and sample counts must be declared with a selection rationale; this plan does not prescribe an arbitrary large dataset as a prerequisite for the first prototype.

## 5. Timing rules

Report at least three boundaries:

1. Device evaluation/optimization time after data and kernels are ready.
2. Docking execution including required transfers, grid setup, and scheduling.
3. End-to-end time including declared preparation/input/output work.

Synchronize at measured boundaries or use correctly scoped CUDA events. An asynchronous kernel-launch call returning is not completed work. Separate warmup/JIT/cache effects from steady-state time and report cold-start costs where relevant. Include all batches and failed jobs in throughput calculations rather than dropping slow or failed cases.

Record median and tail latency, total wall time, and throughput. For memory, distinguish global allocation from register pressure, spills, and shared-memory occupancy. Profile only after correctness gates pass and identify the limiting operation before changing algorithms.

## 6. Scientific outcomes

For pose benchmarks, state the coordinate alignment, atom mapping, symmetry handling, heavy-atom definition, success threshold, and number of retained candidates. Report Top-1 and an explicit Top-k separately. Receptor/reference-frame errors can otherwise masquerade as optimizer failures.

Report chemical/geometric validity as well as RMSD. Score improvement alone does not establish a better pose. A strong affinity scorer and a strong pose-ranking scorer also need not be the same function.

For repeated search, predeclare seeds and summarize per-complex variation with uncertainty. Avoid selecting favorable seeds. If later experiments use learned scorers, audit overlap with their training data. That later requirement should not be used to imply that any AI model is part of the current baseline.

Virtual-screening enrichment metrics are a later benchmark once screening is a supported workload. They should not delay the initial energy/gradient prototype or replace pose validation.

## 7. Run-manifest requirements

The following is a schema proposal, not an implemented serialization format:

| Group | Required fields |
| --- | --- |
| Code | Repository commit, dirty-state flag, compiler, build/profile flags |
| Device | GPU model/count, driver, CUDA toolkit/runtime, CPU model/thread count |
| Input | Fixture/dataset ID, content hash, preparation version, typing/charge schemes |
| Objective | Scorer name/version/parameters, grid size/spacing, cutoffs, precision |
| Search | Algorithm, seeds, trajectories, steps, mutation settings, acceptance rules |
| Local optimizer | Algorithm/history, line search, tolerances, iteration/evaluation limits |
| Execution | Batch strategy, streams, transfer policy, warmup, timing boundaries |
| Output | Result checksums, raw timings, termination/failure counts, quality metrics |

Do not fill unknown fields with invented values. Record unavailable profiling or hardware measurements as unavailable.

## 8. Reporting a result

Each report should identify its question, setup, baseline, measurements, uncertainty, and limitations. Include raw per-task results or a reproducible artifact location alongside aggregate tables. A “speedup” needs both numerator and denominator and a statement of scientific comparability.

The initial go/no-go report is FD-005 in [implementation-plan.md](implementation-plan.md). The first full docking-quality report is FD-008. Optimization promotion requires both numerical evidence and the relevant end-to-end measurements.
