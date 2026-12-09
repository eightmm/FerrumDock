#!/usr/bin/env bash
#SBATCH --job-name=fd-s0-resident-panel
#SBATCH --array=0-23%2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gpus=1
#SBATCH --time=00:35:00
#SBATCH --no-requeue
set -euo pipefail
umask 077
cd -- "${SLURM_SUBMIT_DIR:?}"
binary=$(realpath -- "${1:?sealed release executable}")
binary_seal=$(realpath -- "${2:?binary seal}")
panel=$(realpath -- "${3:?prepared development panel root}")
ptx=${4:?expected bundled PTX hash}
output=${5:?new private panel output root}
seal=$(realpath -- "${6:?source manifest}")
sha256sum --check --strict --status "$seal"
cache=$(mktemp -d "${SLURM_TMPDIR:-${TMPDIR:-/tmp}}/fd-s0-panel.XXXXXXXX")
trap 'rm -r -- "$cache"' EXIT
export CUDA_CACHE_PATH="$cache" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
srun --ntasks=1 --cpus-per-task=1 --cpu-bind=threads python3 \
    benchmarks/results/ferrumscore_s0_resident_2026-12-09/panel.py --shard "${SLURM_ARRAY_TASK_ID:?}" \
    --ferrumdock "$binary" --binary-seal "$binary_seal" --panel "$panel" --ptx-sha256 "$ptx" \
    --output "$output" --source-seal "$seal"
