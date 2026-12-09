#!/usr/bin/env bash
#SBATCH --job-name=fd-s0-prefix
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:1
#SBATCH --mem=4G
#SBATCH --time=00:05:00
#SBATCH --array=0-1%2
#SBATCH --no-requeue
#SBATCH --output=target/s0-profile/slurm/prefix-%A_%a.out
#SBATCH --error=target/s0-profile/slurm/prefix-%A_%a.err
set -euo pipefail
umask 077
cd -- "${SLURM_SUBMIT_DIR:?}"
panel=$(realpath "${1:?frozen panel root}")
sha256sum --check --strict --status "${2:?source checksum file}"
targets=(10gs 1stp)
target=${targets[${SLURM_ARRAY_TASK_ID:?}]}
base="$PWD/target/s0-profile"
(cd "$base/baseline-src" && sha256sum --check --strict --status binary.sha256)
root="$base/baseline-prefix/$target"
mkdir -p "$base/baseline-prefix"
mkdir "$root"
cp -a "$base/baseline/$target/cuda-cache" "$root/"
export CUDA_CACHE_PATH="$root/cuda-cache" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
srun --ntasks=1 --cpus-per-task=1 --cpu-bind=threads python3 - "$panel" "$target" "$base" "$root" <<'PY'
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import time

panel, target, base, root = sys.argv[1:]
base, root = Path(base), Path(root)
worker = runpy.run_path("benchmarks/results/ferrumscore_s0_dock_profile_2026-12-09/profile_worker.py")
s0, prior = worker["s0"], worker["prior"]
record = json.loads((prior.BENCH / "panel_v1/manifest.json").read_text())["targets"][target]
assert record["split"] == "dev" and len(os.sched_getaffinity(0)) == 1
case = prior.checked_case(Path(panel) / "targets" / target, record["files"])
device = s0["assigned_gpu"]()
assert device["name"] == s0["GPU"]
binary = base / "baseline-src/target/release/ferrumdock"
argv = s0["command"](binary, case[0], root / "dock", 42)
nsys = "/usr/local/cuda/bin/nsys"
# End capture while the native process is alive, before its deadline, so CUPTI can drain.
# The target carries its own timeout if the profiler returns before the target exits.
cmd = [nsys, "profile", "--trace=cuda", "--sample=none", "--cpuctxsw=none", "--export=sqlite",
       "--duration=75", "--kill=none", "--wait=all", "--output", str(root/"trace"),
       "/usr/bin/time","-q","-f","%x %e","-o",str(root/"command.tsv"),
       "timeout", "--kill-after=2s", "150s", *argv]
with (root/"process.log").open("w") as log:
    process = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, timeout=190)
# Nsight can leave its target running after --duration. Wait for GNU time's terminal row.
deadline = time.monotonic() + 80
while not (root/"command.tsv").stat().st_size and time.monotonic() < deadline:
    time.sleep(1)
receipt = dict(target=target, seed=42, chains=128, steps=30, capture_seconds=75, workload_cap_seconds=150,
               job=os.environ["SLURM_JOB_ID"], nsight_exit=process.returncode,
               binary_sha256=s0["full"].cmp.digest(binary), input_sha256={p.name:s0["full"].cmp.digest(p) for p in case[0].values()},
               driver=device["driver"], gpu=device["name"], tool=subprocess.check_output([nsys,"--version"],text=True).strip(),
               command_terminal=(root/"command.tsv").read_text().strip(), warm_cache_from="baseline-16x5-128x30",
               perf_event_paranoid=Path("/proc/sys/kernel/perf_event_paranoid").read_text().strip(),
               trace=worker["trace_summary"](root/"trace.sqlite"))
s0["write_json"](root/"receipt.json", receipt)
assert receipt["trace"]["kernels"], "missing kernel activities"
PY
