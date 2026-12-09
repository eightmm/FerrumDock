#!/usr/bin/env bash
#SBATCH --job-name=fd-snapshot-coverage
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
#SBATCH --output=target/snapshot-coverage/slurm/snapshot-%A_%a.out
#SBATCH --error=target/snapshot-coverage/slurm/snapshot-%A_%a.err
set -euo pipefail
umask 077
cd -- "${SLURM_SUBMIT_DIR:?}"
panel=$(realpath -- "${1:?pass the frozen development panel}")
build=$(realpath -- "${2:?pass the completed build directory}")
private=$(realpath -- "${3:?pass the private evidence root}")
seal=$(realpath -- "${4:?pass the frozen source manifest}")
cohort=$(realpath -- "${5:?pass the frozen cohort JSON}")
build_seal=$(realpath -- "${6:?pass the frozen Rust build manifest}")
protocol="$PWD/benchmarks/results/snapshot_coverage_fixed_time_2026-12-09"
prior="$PWD/benchmarks/results/candidate_diversity_audit_2026-12-09"
mapfile -t targets < benchmarks/results/external_comparator_2026-12-08/targets.txt
[[ ${#targets[@]} -eq 24 ]]
target=${targets[${SLURM_ARRAY_TASK_ID:?}]}
[[ "$target" =~ ^[0-9][a-z0-9]{3}$ ]]
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p -- "$private/environment"
srun --ntasks=1 --cpus-per-task=1 --cpu-bind=threads bash -s -- \
    "$target" "$panel" "$build" "$private" "$protocol" "$prior" "$seal" "$cohort" "$build_seal" <<'RUN'
set -euo pipefail
target=$1 panel=$2 build=$3 private=$4 protocol=$5 prior=$6 seal=$7 cohort=$8 build_seal=$9
export CUDA_CACHE_PATH="$private/cuda-cache/${SLURM_JOB_ID:?}"
mkdir -p -- "$CUDA_CACHE_PATH"
sha256sum --check --strict --status "$seal"
printf '%s  %s\n' 'ee982275d180db98dace89fe76393a5e2d7a34e430f78e081c46ad9603575950' \
    "$panel/panel_v2_manifest.json" | sha256sum --check --strict --status
binary="$build/target/release/ferrumdock"
python3 "$prior/worker_environment.py" "$target" "$private" "$build" "$binary" "$build_seal"
python3 "$protocol/snapshot_worker.py" --target "$target" --data-dir "$panel" \
    --ferrumdock "$binary" --private "$private" --cohort "$cohort"
RUN
