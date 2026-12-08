#!/usr/bin/env bash
#SBATCH --job-name=fd-diag-measure
#SBATCH --partition=cpu
#SBATCH --account=compute
#SBATCH --qos=normal
#SBATCH --nodelist=server3
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:12:00
#SBATCH --array=0-4%3
#SBATCH --no-requeue
#SBATCH --output=target/search-vs-scoring-diagnostic/slurm/measure-%A_%a.out
#SBATCH --error=target/search-vs-scoring-diagnostic/slurm/measure-%A_%a.err
set -euo pipefail
umask 077
cd -- "${SLURM_SUBMIT_DIR:?}"
build_job=${1:?pass completed build job ID}
panel=${2:?pass frozen development panel root}
cohort_file=${3:?pass the precomputed cohort TSV}
cohort_file=$(realpath -- "$cohort_file")
work="$PWD/target/search-vs-scoring-diagnostic"
protocol="$PWD/benchmarks/results/search_vs_scoring_diagnostic_2026-12-09"
targets="$PWD/benchmarks/results/external_comparator_2026-12-08/targets.txt"
receipts="$work/measure-${SLURM_ARRAY_JOB_ID:?}"
mkdir -p -- "$receipts"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1
srun --ntasks=1 --cpus-per-task=1 --cpu-bind=threads bash -s -- \
    "$work/build-$build_job" "$panel" "$protocol" "$targets" "$receipts" "$cohort_file" <<'MEASURE'
set -euo pipefail
build=$1 panel=$2 protocol=$3 targets=$4 receipts=$5 cohort_file=$6
binary="$build/build/release/ferrumdock"
vina=/data/shared/appl/vina/1.2.7/bin/vina
task=${SLURM_ARRAY_TASK_ID:?}
printf '%s  %s\n' 'ee982275d180db98dace89fe76393a5e2d7a34e430f78e081c46ad9603575950' \
    "$panel/panel_v2_manifest.json" | sha256sum --check --strict
printf '%s  %s\n' 'f31f774f723bba7bbe6e9d1c47577020eea9a8da16424284c043d22593570644' \
    "$vina" | sha256sum --check --strict
python3 - "$receipts/task-$task.environment.json" "$build/environment.json" "$binary" <<'PY'
import hashlib
import json
import os
from pathlib import Path
import platform
import sys

output, build_environment, binary = sys.argv[1:]
affinity = sorted(os.sched_getaffinity(0))
if len(affinity) != 1:
    raise SystemExit(f"expected one bound CPU, got {affinity}")
build = json.loads(Path(build_environment).read_text())
digest = hashlib.sha256(Path(binary).read_bytes()).hexdigest()
if digest != build["ferrumdock_sha256"]:
    raise SystemExit("runtime binary changed since build")
cpu_models = {
    line.split(":", 1)[1].strip()
    for line in Path("/proc/cpuinfo").read_text().splitlines()
    if line.startswith("model name")
}
keys = ("SLURM_JOB_ID", "SLURM_ARRAY_JOB_ID", "SLURM_ARRAY_TASK_ID",
        "SLURM_CPUS_PER_TASK", "SLURM_CPU_BIND", "CUDA_VISIBLE_DEVICES")
record = {
    "affinity": affinity,
    "host": platform.node(),
    "platform": platform.platform(),
    "cpu_models": sorted(cpu_models),
    "python": sys.version,
    "ferrumdock_sha256": digest,
    "slurm": {key: os.environ.get(key) for key in keys},
}
with Path(output).open("x") as out:
    json.dump(record, out, indent=2, sort_keys=True)
    out.write("\n")
PY
scratch=$(mktemp -d "${TMPDIR:-/tmp}/fd-diag-${SLURM_JOB_ID}-XXXXXX")
trap 'rm -rf -- "$scratch"' EXIT
export TMPDIR="$scratch"
cohort=$(< "$cohort_file")
mapfile -t sentinels <<< "$cohort"
mapfile -t all_targets < "$targets"
[[ ${#sentinels[@]} -eq 5 && ${#all_targets[@]} -eq 24 ]]
IFS=$'\t' read -r sentinel seed <<< "${sentinels[task]}"
[[ "$sentinel" =~ ^[0-9][a-z0-9]{3}$ && "$seed" =~ ^4[2-9]$|^5[01]$ ]]
measure=(python3 "$protocol/measure.py" --ferrumdock "$binary" --vina "$vina")
if (( task == 0 )); then
    "${measure[@]}" --anchors --out "$receipts/anchors.jsonl"
fi
"${measure[@]}" --target "$sentinel" --data-dir "$panel" \
    --replay "fd-cpu:low:$seed" --replay "fd-cpu:high:$seed" --replay "vina:high:$seed" \
    --out "$receipts/$sentinel.jsonl"
index=0
for target in "${all_targets[@]}"; do
    if [[ "$cohort" == *"$target"$'\t'* ]]; then
        continue
    fi
    if (( index % 5 == task )); then
        "${measure[@]}" --target "$target" --data-dir "$panel" --out "$receipts/$target.jsonl"
    fi
    index=$((index + 1))
done
MEASURE
