# Stage E Panel v2 CPU baseline environment

The Panel v2 GPU timing ratios are indicative comparisons against a shared-node CPU baseline. Slurm allocated one CPU per CPU array task and four host CPUs per GPU job. The CPU and GPU allocations overlapped on both nodes, and visible allocations reached all 14 schedulable CPUs on `server1` during both CPU arrays. The accounting does not quantify any contention or its effect on timings.

| CPU array | Node | Completed tasks | Peak baseline tasks / allocated CPUs | Peak baseline + comparator GPU allocated CPUs | Peak visible allocated CPUs | Slurm CPU capacity |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `2478` dev | `server1` | 42 | 14 / 14 | 14 | 14 | 14 |
| `2478` dev | `server3` | 40 | 8 / 8 | 12 | 12 | 20 |
| `2575` held-out | `server1` | 21 | 9 / 9 | 13 | 14 | 14 |
| `2575` held-out | `server3` | 18 | 6 / 6 | 10 | 13 | 20 |

All 121 distinct array tasks had native Slurm state `COMPLETED` and exit code `0:0`. The [accounting record](stage_e_cpu_baseline_environment.json) lists each task's start, end, elapsed time, allocation and state. Peaks count half-open `[Start, End)` intervals at Slurm's one-second resolution. The visible-allocation column includes other jobs returned by `sacct -a` while the baseline was active. None of the observed peaks exceeded the node's Slurm CPU capacity. The Panel v2 dev GPU jobs used `server3` (`2479`) and `server1` (`2480`). The CPU arrays co-resided with those GPU jobs for 220 and 322 seconds on `server1` and `server3`, respectively, during dev, and for 240 and 195 seconds during held-out. The held-out comparison here describes CPU node occupancy. The GPU jobs ran the dev panel.

A same-day archive for job `2442` identifies `server1` as Intel Core i5-14600KF. Local Slurm configuration documents 14 physical cores and 20 hardware logical CPUs for that host. The controller presents the hybrid nodes using CPU-only topology fields and reports 14 schedulable CPUs for `server1` and 20 for `server3`. The hardware core count, hardware logical CPU count and CPU model on `server3` remain unverified. The archived Intel Core Ultra 7 265KF observation from job `2443` belongs to `server4`.

The archived CPU script requests `--cpus-per-task=1` and invokes the harness with `--grid-threads 1`. The recorded submissions use `--array=0-81%22` for dev and `--array=0-38%14` for held-out. The [accounting record](stage_e_cpu_baseline_environment.json) includes the script hash, directives, exact argument values with private path prefixes represented by aliases, and a digest of each original Slurm submission line. The script and submission commands specify no explicit CPU binding. The current controller reports `task/cgroup,task/affinity` and the local cgroup configuration enables `ConstrainCores`. Historical affinity masks, hardware thread placement, utilization and interference remain unverified. The controller no longer returned the live job records and denied archived-script retrieval. Evidence was collected with scheduler queries and existing archives, without running a new job. [Panel v2 run provenance](panel_v2_provenance_and_jobs.md)
