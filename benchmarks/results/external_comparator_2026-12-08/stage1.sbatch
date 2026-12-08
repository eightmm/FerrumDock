#!/usr/bin/env bash
#SBATCH --job-name=fd-ext-stage1
#SBATCH --partition=cpu
#SBATCH --account=compute
#SBATCH --qos=normal
#SBATCH --nodelist=server3
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --array=0-23%6
#SBATCH --time=01:00:00
#SBATCH --no-requeue
#SBATCH --output=target/external-comparator-stage1/slurm/stage1-%A_%a.out
#SBATCH --error=target/external-comparator-stage1/slurm/stage1-%A_%a.err
set -euo pipefail
umask 077
cd -- "${SLURM_SUBMIT_DIR:?}"
arm=${1:?expected cpu or cuda}
phase=${2:?expected smoke or measure}
data_dir=${3:?expected frozen panel root}
build_id=${4:?expected build job ID}
seal=${5:?expected stage source seal}
[[ "$arm" == cpu || "$arm" == cuda ]]
[[ "$phase" == smoke || "$phase" == measure ]]
work="$PWD/target/external-comparator-stage1"
release="$work/build/release/ferrumdock"
vina=/data/shared/appl/vina/1.2.7/bin/vina
protocol=benchmarks/results/external_comparator_2026-12-08
mapfile -t targets < "$protocol/targets.txt"
[[ ${#targets[@]} == 24 ]]
target=${targets[${SLURM_ARRAY_TASK_ID:?}]}
[[ "$target" =~ ^[0-9][a-z0-9]{3}$ ]]
receipts="$work/$phase/$arm/${SLURM_ARRAY_JOB_ID:?}"
mkdir -p -- "$receipts"
srun --ntasks=1 --cpus-per-task=1 --cpu-bind=threads bash -s -- \
    "$arm" "$phase" "$target" "$data_dir" "$release" "$vina" "$protocol" "$receipts" "$work" "$build_id" "$seal" <<'RUN'
set -euo pipefail
arm=$1 phase=$2 target=$3 data_dir=$4 release=$5 vina=$6 protocol=$7 receipts=$8 work=$9
build_id=${10} seal=${11}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
printf '%s  %s\n' "$seal" "$work/stage1-sources.sha256" | sha256sum --check --strict
sha256sum --check --strict "$work/stage1-sources.sha256"
sha256sum --check --strict "$work/build-$build_id/binary.sha256"
printf '%s  %s\n' 'ee982275d180db98dace89fe76393a5e2d7a34e430f78e081c46ad9603575950' \
    "$data_dir/panel_v2_manifest.json" | sha256sum --check --strict
if [[ "$arm" == cpu ]]; then
    printf '%s  %s\n' 'f31f774f723bba7bbe6e9d1c47577020eea9a8da16424284c043d22593570644' "$vina" \
        | sha256sum --check --strict
fi
scratch=$(mktemp -d "${TMPDIR:-/tmp}/fd-ext-stage1-${SLURM_JOB_ID:?}-XXXXXX")
trap 'rm -rf -- "$scratch"' EXIT
export TMPDIR="$scratch" CUDA_CACHE_PATH="$scratch/cuda-cache"
mkdir -- "$CUDA_CACHE_PATH"
python3 - "$receipts/$target.environment.json" "$arm" "$phase" "$target" "$seal" <<'PY'
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

out, arm, phase, target, seal = sys.argv[1:]
affinity = sorted(os.sched_getaffinity(0))
if len(affinity) != 1:
    raise SystemExit(f"expected one bound CPU, got {affinity}")
fields = ("SLURM_JOB_ID", "SLURM_ARRAY_JOB_ID", "SLURM_ARRAY_TASK_ID",
          "SLURM_JOB_ACCOUNT", "SLURM_JOB_PARTITION", "SLURM_CPUS_PER_TASK",
          "SLURM_CPU_BIND", "SLURM_JOB_GPUS", "CUDA_VISIBLE_DEVICES")
models = {
    line.split(":", 1)[1].strip()
    for line in Path("/proc/cpuinfo").read_text().splitlines()
    if line.startswith("model name")
}
evidence = {"arm": arm, "phase": phase, "target": target, "source_seal": seal,
            "host": platform.node(), "platform": platform.platform(),
            "cpu_models": sorted(models), "affinity": affinity,
            "recorded_at_unix": time.time(), "python": sys.version,
            "slurm": {key: os.environ.get(key) for key in fields}}
if arm == "cuda":
    gpu = os.environ.get("SLURM_JOB_GPUS", "")
    if not gpu or "," in gpu:
        raise SystemExit(f"expected one Slurm GPU, got {gpu!r}")
    evidence["gpu"] = subprocess.check_output(
        ["nvidia-smi", "--id", gpu, "--query-gpu=index,uuid,name,driver_version,compute_cap,memory.total",
         "--format=csv,noheader,nounits"], text=True
    ).strip()
with Path(out).open("x") as stream:
    json.dump(evidence, stream, indent=2, sort_keys=True)
    stream.write("\n")
PY
arguments=(--target "$target" --data-dir "$data_dir" --arm "$arm" --ferrumdock "$release"
           --out "$receipts/$target.json" --timeout 150)
if [[ "$arm" == cpu ]]; then arguments+=(--vina "$vina"); fi
if [[ "$phase" == smoke ]]; then arguments+=(--smoke); fi
python3 "$protocol/run_stage1.py" "${arguments[@]}"
python3 - "$receipts/$target.json" "$phase" <<'PY'
import json
from pathlib import Path
import sys

path, phase = sys.argv[1:]
report = json.loads(Path(path).read_text())
if not report["complete"]:
    raise SystemExit("missing terminal worker receipt")
rows = report["rows"]
print(f"{report['target']} / {report['arm']}: {sum(row['success'] for row in rows)}/{len(rows)} completed", flush=True)
if phase == "smoke" and (not rows or any(not row["success"] for row in rows)):
    for row in rows:
        if not row["success"]:
            print(row["engine"], row.get("failure_stage"), row["failure"], file=sys.stderr)
    raise SystemExit(1)
PY
RUN
