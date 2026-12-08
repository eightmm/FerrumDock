#!/usr/bin/env bash
#SBATCH --job-name=fd-candidate-audit
#SBATCH --partition=gpu
#SBATCH --account=compute
#SBATCH --qos=normal
#SBATCH --nodelist=server3
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:nvidia_geforce_rtx_5070_ti:1
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH --array=0-23%2
#SBATCH --no-requeue
#SBATCH --output=target/candidate-diversity-audit/slurm/audit-%A_%a.out
#SBATCH --error=target/candidate-diversity-audit/slurm/audit-%A_%a.err
set -euo pipefail
umask 077
cd -- "${SLURM_SUBMIT_DIR:?}"
panel=${1:?pass the frozen development panel}
build_id=${2:?pass the completed build job ID}
private=$(realpath -- "${3:?pass the private evidence root}")
seal=$(realpath -- "${4:?pass the frozen source manifest}")
protocol="$PWD/benchmarks/results/candidate_diversity_audit_2026-12-09"
build="$PWD/target/candidate-diversity-audit/build-$build_id"
mapfile -t targets < benchmarks/results/external_comparator_2026-12-08/targets.txt
[[ ${#targets[@]} -eq 24 ]]
target=${targets[${SLURM_ARRAY_TASK_ID:?}]}
[[ "$target" =~ ^[0-9][a-z0-9]{3}$ ]]
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p -- "$private/environment"
srun --ntasks=1 --cpus-per-task=1 --cpu-bind=threads bash -s -- \
    "$target" "$panel" "$build" "$private" "$protocol" "$seal" <<'RUN'
set -euo pipefail
target=$1 panel=$2 build=$3 private=$4 protocol=$5 seal=$6
export CUDA_CACHE_PATH="$private/cuda-cache/${SLURM_JOB_ID:?}"
mkdir -p -- "$CUDA_CACHE_PATH"
sha256sum --check --strict --status "$seal"
printf '%s  %s\n' 'ee982275d180db98dace89fe76393a5e2d7a34e430f78e081c46ad9603575950' \
    "$panel/panel_v2_manifest.json" | sha256sum --check --strict --status
binary="$build/target/release/ferrumdock"
python3 "$protocol/worker_environment.py" "$target" "$private" "$build" "$binary" "$seal"
python3 "$protocol/measure.py" --target "$target" --data-dir "$panel" --ferrumdock "$binary" --private "$private"
RUN
