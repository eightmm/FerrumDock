#!/usr/bin/env bash
#SBATCH --job-name=fd-s0-resident-pilot
#SBATCH --array=0-1%1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gpus=1
#SBATCH --time=00:15:00
#SBATCH --no-requeue
set -euo pipefail
umask 077
cd -- "${SLURM_SUBMIT_DIR:?}"
gpu=${1:?expected nvidia-smi GPU model}
binary=$(realpath -- "${2:?ferrumdock executable}")
binary_seal=$(realpath -- "${3:?sealed binary checksum}")
panel=$(realpath -- "${4:?frozen prepared panel directory}")
ptx=${5:?expected bundled PTX hash}
output=${6:?new private output root for this GPU model}
seal=$(realpath -- "${7:?source checksum manifest}")
sha256sum --check --strict --status "$seal"
targets=(10gs 1stp)
target=${targets[${SLURM_ARRAY_TASK_ID:?}]}
cache=$(mktemp -d "${SLURM_TMPDIR:-${TMPDIR:-/tmp}}/fd-s0-pilot.XXXXXXXX")
trap 'rm -r -- "$cache"' EXIT
export CUDA_CACHE_PATH="$cache" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
srun --ntasks=1 --cpus-per-task=1 --cpu-bind=threads python3 \
    benchmarks/results/ferrumscore_s0_resident_2026-12-09/pilot.py --target "$target" --expected-gpu "$gpu" \
    --ferrumdock "$binary" --binary-seal "$binary_seal" --panel "$panel" --ptx-sha256 "$ptx" --output "$output/$target"
