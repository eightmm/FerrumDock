#!/usr/bin/env bash
#SBATCH --job-name=fd-s0-profile
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:1
#SBATCH --mem=5G
#SBATCH --time=00:12:00
#SBATCH --array=0-1%2
#SBATCH --no-requeue
#SBATCH --output=target/s0-profile/slurm/profile-%A_%a.out
#SBATCH --error=target/s0-profile/slurm/profile-%A_%a.err
set -euo pipefail
umask 077
cd -- "${SLURM_SUBMIT_DIR:?}"
build=$(realpath "${1:?build root containing binary.sha256}")
panel=$(realpath "${2:?frozen panel root}")
mode=${3:?trace or plain}
phase=${4:?study phase}
seal=${5:?frozen script sha256sum manifest}
[[ $phase =~ ^[a-z0-9-]+$ && ($mode == trace || $mode == plain) ]]
(cd "$build" && sha256sum -c --strict --status binary.sha256)
sha256sum --check --strict --status "$seal"
printf '%s  %s\n' 'ee982275d180db98dace89fe76393a5e2d7a34e430f78e081c46ad9603575950' \
    "$panel/panel_v2_manifest.json" | sha256sum -c --strict --status
targets=(10gs 1stp)
root="$PWD/target/s0-profile/$phase/${targets[${SLURM_ARRAY_TASK_ID:?}]}"
mkdir -p -- "$(dirname "$root")"
mkdir -- "$root"
export CUDA_CACHE_PATH="$root/cuda-cache" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
mkdir -- "$CUDA_CACHE_PATH"
srun --ntasks=1 --cpus-per-task=1 --cpu-bind=threads python3 \
    benchmarks/results/ferrumscore_s0_dock_profile_2026-12-09/profile_worker.py \
    "$build/target/release/ferrumdock" "$panel" "$root" "$mode"
