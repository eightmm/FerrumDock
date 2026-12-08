#!/usr/bin/env bash
#SBATCH --job-name=fd-adgpu-stage
#SBATCH --partition=cpu
#SBATCH --account=compute
#SBATCH --qos=normal
#SBATCH --nodelist=server3
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH --no-requeue
#SBATCH --output=target/adgpu-comparator/slurm/job-%j.out
#SBATCH --error=target/adgpu-comparator/slurm/job-%j.err
set -euo pipefail
umask 077
cd -- "${SLURM_SUBMIT_DIR:?}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
srun --ntasks=1 --cpus-per-task=1 --cpu-bind=threads bash -s -- "$@" <<'RUN'
set -euo pipefail
stage=${1:?maps or dock required}
phase=${2:?smoke or measure required}
panel=${3:?frozen panel path required}
policy=${4:?approved box policy required}
seal=${5:?source seal required}
prior_map_job=${6:-}
smoke_target=${7:-}
[[ "$stage" == maps || "$stage" == dock ]]
[[ "$phase" == smoke || "$phase" == measure ]]
[[ "$policy" == exact || "$policy" == cover ]]
work="$PWD/target/adgpu-comparator"
code=benchmarks/results/autodock_gpu_comparator_2026-12-08
baseline=benchmarks/results/external_comparator_2026-12-08
adgpu=/data/shared/appl/autodock-gpu/1.6/bin/autodock_gpu
printf '%s  %s\n' "$seal" "$work/source-files.sha256" | sha256sum --check --strict
sha256sum --check --strict "$work/source-files.sha256"
printf '%s  %s\n' ee982275d180db98dace89fe76393a5e2d7a34e430f78e081c46ad9603575950 \
    "$panel/panel_v2_manifest.json" | sha256sum --check --strict
mapfile -t targets < "$baseline/targets.txt"
[[ ${#targets[@]} == 24 ]]
case "$stage" in
    maps)
        output="$work/$phase/maps/${SLURM_ARRAY_JOB_ID:?}"
        target=${targets[${SLURM_ARRAY_TASK_ID:?}]}
        [[ "$target" =~ ^[0-9][a-z0-9]{3}$ ]]
        environment="$output/$target.environment.json"
        ;;
    dock)
        output="$work/$phase/dock/${SLURM_JOB_ID:?}"
        environment="$output/environment.json"
        printf '%s  %s\n' 37c85ec8ef0e1d6d0c1d7177f31ddc493122b625b309dc8159decf55cc064842 \
            "$adgpu" | sha256sum --check --strict
        ;;
esac
mkdir -p -- "$output"
scratch=$(mktemp -d "${TMPDIR:-/tmp}/fd-adgpu-${SLURM_JOB_ID:?}-XXXXXX")
trap 'rm -rf -- "$scratch"' EXIT
export TMPDIR="$scratch" CUDA_CACHE_PATH="$scratch/cuda-cache"
mkdir -- "$CUDA_CACHE_PATH"
python3 - "$environment" "$stage" "$phase" "$policy" "$seal" "${target:-}" <<'PY'
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

out, stage, phase, policy, seal, target = sys.argv[1:]
affinity = sorted(os.sched_getaffinity(0))
if len(affinity) != 1:
    raise SystemExit(f"expected one bound logical CPU, got {affinity}")
fields = ("SLURM_JOB_ID", "SLURM_ARRAY_JOB_ID", "SLURM_ARRAY_TASK_ID",
          "SLURM_JOB_ACCOUNT", "SLURM_JOB_PARTITION", "SLURM_CPUS_PER_TASK",
          "SLURM_CPU_BIND", "SLURM_JOB_GPUS", "CUDA_VISIBLE_DEVICES")
models = sorted({line.split(":", 1)[1].strip()
                 for line in Path("/proc/cpuinfo").read_text().splitlines()
                 if line.startswith("model name")})
receipt = {"stage": stage, "phase": phase, "target": target or None,
           "box_policy": policy, "source_seal": seal, "host": platform.node(),
           "cpu_models": models, "affinity": affinity, "platform": platform.platform(),
           "recorded_at_unix": time.time(),
           "slurm": {k: os.environ.get(k) for k in fields}}
if stage == "dock":
    gpu = os.environ.get("SLURM_JOB_GPUS", "")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not gpu or "," in gpu or not visible or "," in visible or visible == "-1":
        raise SystemExit("expected one allocated and visible GPU")
    receipt["gpu"] = subprocess.check_output(
        ["nvidia-smi", "--id", gpu,
         "--query-gpu=index,uuid,name,driver_version,compute_cap,memory.total",
         "--format=csv,noheader,nounits"], text=True).strip()
with Path(out).open("x") as f:
    json.dump(receipt, f, indent=2, sort_keys=True)
    f.write("\n")
PY
if [[ "$stage" == maps ]]; then
    status=0
    python3 "$code/build_maps.py" --data-dir "$panel" --target "$target" \
        --out-dir "$output/$target" --box-policy "$policy" || status=$?
    python3 - "$output/$target/map_receipt.json" "$target" "$phase" "$status" <<'PY'
import json
from pathlib import Path
import sys
path, target, phase, status = sys.argv[1:]
result = json.loads(Path(path).read_text())
if result["target"] != target or result["success"] != (status == "0"):
    raise SystemExit("missing or inconsistent AutoGrid receipt")
if not result["success"]:
    print(result.get("failure_stage"), result.get("failure"), file=sys.stderr)
    if phase == "smoke":
        raise SystemExit("smoke map build failed")
PY
else
    [[ "$prior_map_job" =~ ^[0-9]+$ ]]
    smoke=()
    if [[ "$phase" == smoke ]]; then
        [[ "$smoke_target" =~ ^[0-9][a-z0-9]{3}$ ]]
        targets=("$smoke_target")
        smoke=(--smoke)
    fi
    for target in "${targets[@]}"; do
        [[ "$target" =~ ^[0-9][a-z0-9]{3}$ ]]
        python3 "$code/run_adgpu.py" --data-dir "$panel" --target "$target" \
            --map-receipt "$work/$phase/maps/$prior_map_job/$target/map_receipt.json" \
            --adgpu "$adgpu" --out "$output/$target.json" --timeout 90 "${smoke[@]}"
        python3 - "$output/$target.json" "$phase" "$target" <<'PY'
import json
from pathlib import Path
import sys
path, phase, target = sys.argv[1:]
result = json.loads(Path(path).read_text())
rows = result["rows"]
if (not result["complete"] or result["target"] != target
        or len(rows) != (1 if phase == "smoke" else 20)):
    raise SystemExit("missing or inconsistent docking receipt")
print(f"{target}: {sum(row['success'] for row in rows)}/{len(rows)} completed", flush=True)
if phase == "smoke" and any(not row["success"] for row in rows):
    print(rows[0].get("failure_stage"), rows[0].get("failure"), file=sys.stderr)
    raise SystemExit("smoke docking failed")
PY
    done
fi
RUN
