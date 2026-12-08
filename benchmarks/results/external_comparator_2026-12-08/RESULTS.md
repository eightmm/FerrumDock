# External comparator stage 1

Frozen development subset of 24 holo self-redocking targets, 10 seeds per target and operating point, 1440 command attempts overall. Direct receptor-frame heavy-atom RMSD at or below 2 Å defines success. Every failed attempt contributes to the denominator. The analysis includes coordinate verification, target-level counts and paired differences. [Machine-readable analysis](analysis.json)

| Arm | Budget | Top-1 successes | Top-9 successes | Failures | Median command E2E |
| --- | ---: | ---: | ---: | ---: | ---: |
| vina_cpu | 2 | 113/240 | 140/240 | 0 | 6.1241 s |
| vina_cpu | 8 | 124/240 | 160/240 | 21 | 22.7740 s |
| fd_cpu | 4 | 46/240 | 55/240 | 0 | 0.8659 s |
| fd_cpu | 16 | 79/240 | 94/240 | 0 | 1.1165 s |
| fd_cuda | 4 | 43/240 | 43/240 | 0 | 0.7713 s |
| fd_cuda | 16 | 78/240 | 86/240 | 0 | 0.7239 s |

## Measured systems

Slurm arrays 2767 (CPU) and 2765 (CUDA). Host CPU model Intel(R) Core(TM) Ultra 7 265KF. CUDA device NVIDIA GeForce RTX 5070 Ti.

FerrumDock revision `e1854f4a6d9ddb5cd04c962f205b298aba2012f7`, build job 2760.

Vina 1.2.7 used one CPU thread. FerrumDock used one pinned host CPU, resident Monte Carlo on CUDA, 15 proposals per chain, and opt00 with a local evaluation cap of 128. Low and high settings were Vina exhaustiveness 2 and 8 and FerrumDock 4 and 16 chains. Each command requested nine modes. The scheduler receipts record logical-CPU placement on the hybrid host. Each target shard started with a fresh CUDA JIT cache and reused it across fresh command processes. OS cache and process warm-up conditions reflect the recorded run order. These measurements describe command latency on the tested systems. Workload throughput is outside this stage.

Timeouts 21, pose-output rejections 0, other failures 0. The JSON analysis records each failure stage and exit status.

The stage protocol and Slurm accounting describe the frozen workload, execution and hardware. [Protocol](PROTOCOL.md) · [Build environment](build/environment.json) · [CPU environment and sacct](measure-cpu/environment.json) · [CUDA environment and sacct](measure-cuda/environment.json)

Scalar run receipts retain every seed, failure and reported RMSD. [CPU runs](measure-cpu/runs.jsonl.xz) · [CUDA runs](measure-cuda/runs.jsonl.xz)

## Measured common support

The comparison applies a shared median command E2E cap or a shared success-count floor within both observed ranges. Each selected setting was measured. These development-set results reflect the recorded hardware and engine-specific budgets.

| Pair | RMSD rank | At common time cap | At common quality floor |
| --- | --- | --- | --- |
| vina_cpu vs. fd_cpu | top1 | failures before pose evaluation can shorten or censor latency | failures before pose evaluation can shorten or censor latency |
| vina_cpu vs. fd_cpu | top9 | failures before pose evaluation can shorten or censor latency | failures before pose evaluation can shorten or censor latency |
| vina_cpu vs. fd_cuda | top1 | failures before pose evaluation can shorten or censor latency | failures before pose evaluation can shorten or censor latency |
| vina_cpu vs. fd_cuda | top9 | failures before pose evaluation can shorten or censor latency | failures before pose evaluation can shorten or censor latency |
| fd_cpu vs. fd_cuda | top1 | Unavailable | 46 → 46 in 0.8659 s vs. 78 in 0.7239 s<br>78 → 79 in 1.1165 s vs. 78 in 0.7239 s |
| fd_cpu vs. fd_cuda | top9 | Unavailable | 55 → 55 in 0.8659 s vs. 86 in 0.7239 s<br>86 → 94 in 1.1165 s vs. 86 in 0.7239 s |

## Stage timing and failures

Times are in seconds. The observed count reports telemetry coverage. Command E2E measures prepared-input invocation including process startup and output generation. Prepared-input creation and analysis are outside that interval. Commands timed out at the configured 150 s limit. Observed durations include the wait through failed attempts. CUDA device subtimings may overlap the engine stages.

| Arm | Budget | Stage | Observed/attempts | Median |
| --- | ---: | --- | ---: | ---: |
| vina_cpu | 2 | cuda_dtoh | 0/240 | Unavailable |
| vina_cpu | 2 | cuda_grid_kernel | 0/240 | Unavailable |
| vina_cpu | 2 | cuda_grid_upload | 0/240 | Unavailable |
| vina_cpu | 2 | cuda_grid_validate_dtoh | 0/240 | Unavailable |
| vina_cpu | 2 | cuda_htod | 0/240 | Unavailable |
| vina_cpu | 2 | cuda_kernel | 0/240 | Unavailable |
| vina_cpu | 2 | grid_build | 0/240 | Unavailable |
| vina_cpu | 2 | refine_direct | 0/240 | Unavailable |
| vina_cpu | 2 | search | 0/240 | Unavailable |
| vina_cpu | 2 | total | 0/240 | Unavailable |
| vina_cpu | 2 | write | 0/240 | Unavailable |
| vina_cpu | 8 | cuda_dtoh | 0/240 | Unavailable |
| vina_cpu | 8 | cuda_grid_kernel | 0/240 | Unavailable |
| vina_cpu | 8 | cuda_grid_upload | 0/240 | Unavailable |
| vina_cpu | 8 | cuda_grid_validate_dtoh | 0/240 | Unavailable |
| vina_cpu | 8 | cuda_htod | 0/240 | Unavailable |
| vina_cpu | 8 | cuda_kernel | 0/240 | Unavailable |
| vina_cpu | 8 | grid_build | 0/240 | Unavailable |
| vina_cpu | 8 | refine_direct | 0/240 | Unavailable |
| vina_cpu | 8 | search | 0/240 | Unavailable |
| vina_cpu | 8 | total | 0/240 | Unavailable |
| vina_cpu | 8 | write | 0/240 | Unavailable |
| fd_cpu | 4 | cuda_dtoh | 0/240 | Unavailable |
| fd_cpu | 4 | cuda_grid_kernel | 0/240 | Unavailable |
| fd_cpu | 4 | cuda_grid_upload | 0/240 | Unavailable |
| fd_cpu | 4 | cuda_grid_validate_dtoh | 0/240 | Unavailable |
| fd_cpu | 4 | cuda_htod | 0/240 | Unavailable |
| fd_cpu | 4 | cuda_kernel | 0/240 | Unavailable |
| fd_cpu | 4 | grid_build | 240/240 | 0.7719 |
| fd_cpu | 4 | refine_direct | 0/240 | Unavailable |
| fd_cpu | 4 | search | 240/240 | 0.0833 |
| fd_cpu | 4 | total | 240/240 | 0.8418 |
| fd_cpu | 4 | write | 240/240 | 0.0007 |
| fd_cpu | 16 | cuda_dtoh | 0/240 | Unavailable |
| fd_cpu | 16 | cuda_grid_kernel | 0/240 | Unavailable |
| fd_cpu | 16 | cuda_grid_upload | 0/240 | Unavailable |
| fd_cpu | 16 | cuda_grid_validate_dtoh | 0/240 | Unavailable |
| fd_cpu | 16 | cuda_htod | 0/240 | Unavailable |
| fd_cpu | 16 | cuda_kernel | 0/240 | Unavailable |
| fd_cpu | 16 | grid_build | 240/240 | 0.7715 |
| fd_cpu | 16 | refine_direct | 0/240 | Unavailable |
| fd_cpu | 16 | search | 240/240 | 0.3309 |
| fd_cpu | 16 | total | 240/240 | 1.1105 |
| fd_cpu | 16 | write | 240/240 | 0.0007 |
| fd_cuda | 4 | cuda_dtoh | 240/240 | 0.0001 |
| fd_cuda | 4 | cuda_grid_kernel | 240/240 | 0.2106 |
| fd_cuda | 4 | cuda_grid_upload | 240/240 | 0.0000 |
| fd_cuda | 4 | cuda_grid_validate_dtoh | 240/240 | 0.0000 |
| fd_cuda | 4 | cuda_htod | 240/240 | 0.0000 |
| fd_cuda | 4 | cuda_kernel | 240/240 | 0.2167 |
| fd_cuda | 4 | grid_build | 240/240 | 0.2361 |
| fd_cuda | 4 | refine_direct | 0/240 | Unavailable |
| fd_cuda | 4 | search | 240/240 | 0.2179 |
| fd_cuda | 4 | total | 240/240 | 0.6164 |
| fd_cuda | 4 | write | 240/240 | 0.0008 |
| fd_cuda | 16 | cuda_dtoh | 240/240 | 0.0000 |
| fd_cuda | 16 | cuda_grid_kernel | 240/240 | 0.2108 |
| fd_cuda | 16 | cuda_grid_upload | 240/240 | 0.0000 |
| fd_cuda | 16 | cuda_grid_validate_dtoh | 240/240 | 0.0000 |
| fd_cuda | 16 | cuda_htod | 240/240 | 0.0000 |
| fd_cuda | 16 | cuda_kernel | 240/240 | 0.2233 |
| fd_cuda | 16 | grid_build | 240/240 | 0.2311 |
| fd_cuda | 16 | refine_direct | 0/240 | Unavailable |
| fd_cuda | 16 | search | 240/240 | 0.2245 |
| fd_cuda | 16 | total | 240/240 | 0.6107 |
| fd_cuda | 16 | write | 240/240 | 0.0009 |

Failure stages and input and environment receipts are in the JSON analysis.
