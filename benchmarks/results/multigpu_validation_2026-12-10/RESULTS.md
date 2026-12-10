# Two-device CUDA screening validation — 2026-12-10

## Results

- **2× RTX 4070 Ti SUPER** (job 3720) matched all 32 tasks in both paired comparisons. The two-device arm was **1.72×** as fast by median paired wall-time ratio (1.70× and 1.74×). [RTX 4070 Ti SUPER report](rtx4070tisuper-report.json)
- **2× RTX 5070 Ti** (job 3719) matched all 32 tasks in both paired comparisons. The two-device arm was **1.74×** as fast by median paired wall-time ratio (1.74× and 1.75×). [RTX 5070 Ti report](rtx5070ti-report.json)

| GPU model | Arm | GPUs | Completed / planned | Wall (s) | First result (s) | Completed/s | Tasks by ordinal | Peak host RSS (MiB) | Ordinal 0 peak MiB (samples) | Ordinal 1 peak MiB (samples) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| RTX 5070 Ti | warmup | 2 | 4/4 | 1.247 | 0.904 | 3.21 | 2,2 | 329.4 | 316 (12) | 316 (12) |
| RTX 5070 Ti | repeat-1-gpu-1 | 1 | 32/32 | 8.398 | 1.871 | 3.81 | 32 | 185.8 | 344 (84) | 4 (84) |
| RTX 5070 Ti | repeat-1-gpu-2 | 2 | 32/32 | 4.825 | 1.259 | 6.63 | 16,16 | 335.9 | 316 (48) | 316 (48) |
| RTX 5070 Ti | repeat-2-gpu-2 | 2 | 32/32 | 4.814 | 1.246 | 6.65 | 16,16 | 336.4 | 316 (48) | 316 (48) |
| RTX 5070 Ti | repeat-2-gpu-1 | 1 | 32/32 | 8.405 | 1.842 | 3.81 | 32 | 185.9 | 344 (84) | 4 (84) |
| RTX 4070 Ti SUPER | warmup | 2 | 4/4 | 1.347 | 0.945 | 2.97 | 2,2 | 337.1 | 288 (13) | 288 (13) |
| RTX 4070 Ti SUPER | repeat-1-gpu-1 | 1 | 32/32 | 15.199 | 2.739 | 2.11 | 32 | 184.4 | 316 (152) | 4 (152) |
| RTX 4070 Ti SUPER | repeat-1-gpu-2 | 2 | 32/32 | 8.952 | 1.756 | 3.57 | 16,16 | 335.8 | 288 (90) | 288 (90) |
| RTX 4070 Ti SUPER | repeat-2-gpu-2 | 2 | 32/32 | 8.732 | 1.781 | 3.66 | 16,16 | 337.2 | 288 (87) | 288 (87) |
| RTX 4070 Ti SUPER | repeat-2-gpu-1 | 1 | 32/32 | 15.157 | 2.718 | 2.11 | 32 | 183.9 | 316 (151) | 4 (151) |

The benchmark CSV includes one row per attempted arm, terminal counts, device
assignments, memory measurements, CLI stage timing totals and realized work. The JSON
reports include the corresponding per-task receipts and paired comparisons.
[Benchmark CSV](benchmark.csv), [GPU memory samples](gpu-memory.csv)

| GPU model | Arm | Validated tasks | Chains started successfully / requested | Proposals completed / requested | Total evaluations |
| --- | --- | ---: | ---: | ---: | ---: |
| RTX 5070 Ti | warmup | 4 | 16/16 | 32/32 | 6,288 |
| RTX 5070 Ti | repeat-1-gpu-1 | 32 | 2,017/2,048 | 60,510/61,440 | 7,877,096 |
| RTX 5070 Ti | repeat-1-gpu-2 | 32 | 2,017/2,048 | 60,510/61,440 | 7,877,096 |
| RTX 5070 Ti | repeat-2-gpu-2 | 32 | 2,017/2,048 | 60,510/61,440 | 7,877,096 |
| RTX 5070 Ti | repeat-2-gpu-1 | 32 | 2,017/2,048 | 60,510/61,440 | 7,877,096 |
| RTX 4070 Ti SUPER | warmup | 4 | 16/16 | 32/32 | 6,167 |
| RTX 4070 Ti SUPER | repeat-1-gpu-1 | 32 | 2,015/2,048 | 60,450/61,440 | 7,873,655 |
| RTX 4070 Ti SUPER | repeat-1-gpu-2 | 32 | 2,015/2,048 | 60,450/61,440 | 7,873,655 |
| RTX 4070 Ti SUPER | repeat-2-gpu-2 | 32 | 2,015/2,048 | 60,450/61,440 | 7,873,655 |
| RTX 4070 Ti SUPER | repeat-2-gpu-1 | 32 | 2,015/2,048 | 60,450/61,440 | 7,873,655 |

All 256 measured task attempts completed with no failed, cancelled, missing,
unexpected or duplicate terminal rows. Each measured arm requested 2,048
chains and 61,440 proposals. The CLI's `chains_completed` field counts chains
that initialized successfully. In each RTX 5070 Ti arm, 2,017 chains started
and 31 failed to start. Each arm completed 60,510 proposals across 7,877,096
evaluations. In each RTX 4070 Ti SUPER arm, 2,015 chains started and 33 failed
to start. Each arm completed 60,450 proposals across 7,873,655 evaluations.
The paired audit confirmed that realized effort matched for each task within
each hardware pair.
[Resident search accounting](../../../crates/fd-cli/src/dock.rs#L8401),
[CLI receipt mapping](../../../crates/fd-cli/src/dock.rs#L6206)

## Test gates

| GPU model | Two-device CLI | Single-device CUDA crate | Single-device CLI | Driver / CUDA Driver API |
| --- | --- | --- | --- | --- |
| RTX 4070 Ti SUPER | exit 0, 1 passed, 0 failed, 0 ignored | exit 101, 139 passed, 1 failed, 0 ignored | exit 0, 20 passed, 0 failed, 0 ignored | 595.99.02 / 13020 |
| RTX 5070 Ti | exit 0, 1 passed, 0 failed, 0 ignored | exit 0, 238 passed, 0 failed, 0 ignored | exit 0, 20 passed, 0 failed, 0 ignored | 595.99.02 / 13020 |

On RTX 4070 Ti SUPER, the single-device CUDA crate lane stopped at
`live_cuda_cooperative_local_opt_matches_cpu_and_thread` with exit 101.
For 1HSG/opt00, batch 16, the thread and warp mean energies were
−16.014291003346443 and −16.2478546500206, respectively. The warp mean energy
was lower, and the absolute gap of 0.23356 exceeded the test's strict
requirement of less than 0.2. Cargo skipped the remaining CUDA
crate binaries in this invocation. Job 3720 exited 1 after completing the
separate single-device CLI tests and the resident benchmark successfully.
[CUDA failure output](rtx4070tisuper-tests.log),
[CR-06 assertion](../../../crates/fd-cuda/tests/cuda_rust_cr06_coop_opt.rs#L288)

Slurm job 3721 used source revision `3ff0aa7b8580817a15b820693cf26e9a2f3a7147`
and one assigned RTX 4070 Ti SUPER on the same host. The recheck matched
the original failing device by PCI bus ID. The focused CR-06 test reproduced
the same failed assertion and exact energy means. Job 3721 exited 1.
[Recheck commands and output](rtx4070-recheck-tests.log)

| Recheck gate | Exit | Passed | Failed | Ignored |
| --- | ---: | ---: | ---: | ---: |
| Focused CR-06 recheck | 101 | 0 | 1 | 0 |
| Remaining CUDA integration binaries | 0 | 98 | 0 | 0 |
| CUDA doc tests | 0 | 0 | 0 | 0 |

CPU prebuild job 3718 ran formatting, strict workspace Clippy, locked offline
workspace tests (1,099 passed, 0 failed, 102 ignored), and the
release CLI build. [CPU build and tests](cpu-build-tests.log)

- RTX 4070 Ti SUPER [test commands and output](rtx4070tisuper-tests.log) and [screen commands and output](rtx4070tisuper-screen.log).
- RTX 5070 Ti [test commands and output](rtx5070ti-tests.log) and [screen commands and output](rtx5070ti-screen.log).

## Provenance

Source revision `3ff0aa7b8580817a15b820693cf26e9a2f3a7147`.
Release executable SHA-256 `bad107fe092f563969cc6781acbd7d193aef6c5e161724613ae8f4f5d60aadd8`.
The executable was built in the CPU job with Rust 1.85.1 and used on both GPU
platforms. The environment receipt records the bundled PTX hash, target,
device compiler, driver API, GPU memory capacities and visibility mapping.
[Environment receipt](environment.json), [Paired runner](paired_screen.py)

## Workload and audit

Each GPU model used one node. Each hardware job ran the two-device CLI
integration test and both single-device controls before the resident-MC
benchmark. The integration test exercised four 3PTB tasks with both static
sharding and the dynamic queue, and compared dynamic task artifacts to
single-device runs on the ordinal that handled each task. The controls
restricted `CUDA_VISIBLE_DEVICES` to the first assigned selector. The
benchmark retained both assigned selectors with `CUDA_DEVICE_ORDER=PCI_BUS_ID`.
Its one-device arms selected CUDA ordinal `0`, and its two-device arms
selected `0,1` using `--device-schedule static`. The CUDA driver enumerated
distinct PCI devices. The environment receipt maps CUDA ordinals to
`nvidia-smi` indices by matching those bus IDs.

The release CLI used prepared 3PTB, 1STP, 1HSG and 10GS inputs with eight
seeds (100–107) per complex, Vina, `opt00`, resident MC, direct RMSD and
direct refinement disabled. The measured arms requested 64 chains per
task, 30 proposals per chain, 128 local evaluations per solve and up to
nine output modes. The CPU thread budget was eight. Each job ran a
four-task two-device warm-up with four chains and two proposals, then
fresh CLI processes in 1→2 and 2→1 order with all 32 tasks in each arm.

The audit checked terminal identity, order and multiplicity, stable
seeds and `pcg32-device-splitmix-v1` policy, device assignment, output
manifest and artifact digests, pose geometry, scores and realized work.
Each paired comparison includes all 32 planned tasks. Completed
throughput uses completed rows divided by full arm wall time.
Speedup is the one-device wall time divided by the paired two-device
wall time when both arms pass and all task comparisons match.

Wall time spans child process launch through the harness observing exit,
including preparation, grid builds, search and output publication.
First-result latency is the first observed completed task manifest with
all three pose/score artifacts, polled approximately every 20 ms.
The CSV also carries the CLI's stage totals, which accumulate work across
tasks and can overlap. Host memory is peak child RSS from Linux `wait4`. Device memory is
device-wide `nvidia-smi memory.used`, sampled at a nominal 100 ms and
filtered to timestamps within the child lifetime. Samples include baseline
driver and other device usage. Short-lived peaks between samples can
escape measurement. The memory CSV includes the idle ordinal during
one-device arms. This run collected neither kernel occupancy nor
process-isolated VRAM.

The evidence applies to static 1→2-device scaling for this prepared Vina
resident-MC workload. Dynamic-schedule throughput, four-device scaling,
this workload on other GPU types, broader chemistry and release qualification
remain open.

The published logs compact successful Rust gates to commands, test outcomes
and suite summaries. They retain failed-gate output and screen stdout and
stderr. Private paths and device identifiers are redacted. The environment
receipt preserves ordinal mappings and omits raw PCI addresses and host names.
