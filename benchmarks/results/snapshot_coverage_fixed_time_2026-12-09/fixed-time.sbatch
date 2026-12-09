#!/usr/bin/env bash
#SBATCH --job-name=fd-fixed-wall
#SBATCH --partition=gpu
#SBATCH --account=compute
#SBATCH --qos=normal
#SBATCH --nodelist=server3
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:nvidia_geforce_rtx_5070_ti:1
#SBATCH --mem=4G
#SBATCH --time=00:15:00
#SBATCH --array=0-47%2
#SBATCH --no-requeue
#SBATCH --output=target/snapshot-coverage-fixed-time/slurm/fixed-time-%A_%a.out
#SBATCH --error=target/snapshot-coverage-fixed-time/slurm/fixed-time-%A_%a.err
set -euo pipefail
umask 077
[[ $# == 5 && $2 == /* ]]
cd -- "${SLURM_SUBMIT_DIR:?}"
panel=$(realpath -- "$1")
binary=$2
private=$(realpath -- "$3")
seal=$(realpath -- "$4")
binary_seal=$(realpath -- "$5")
protocol="$PWD/benchmarks/results/snapshot_coverage_fixed_time_2026-12-09"
targets="$PWD/benchmarks/results/external_comparator_2026-12-08/targets.txt"
sha256sum --check --strict --status "$seal"
printf '%s  %s\n' 'ee982275d180db98dace89fe76393a5e2d7a34e430f78e081c46ad9603575950' \
    "$panel/panel_v2_manifest.json" | sha256sum --check --strict --status
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export CUDA_CACHE_PATH="$private/cuda-cache/${SLURM_JOB_ID:?}"
mkdir -p -- "$CUDA_CACHE_PATH"
srun --ntasks=1 --cpus-per-task=1 --cpu-bind=threads python3 "$protocol/fixed_time_worker.py" \
    --panel "$panel" --ferrumdock "$binary" --binary-seal "$binary_seal" \
    --out "$private" --source-seal "$seal" \
    --targets "$targets" --shard "${SLURM_ARRAY_TASK_ID:?}"
