#!/usr/bin/env bash
#SBATCH --job-name=fd-diag2-vina-recovery
#SBATCH --partition=cpu
#SBATCH --account=compute
#SBATCH --qos=normal
#SBATCH --nodelist=server3
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:08:00
#SBATCH --array=0-5%2
#SBATCH --no-requeue
#SBATCH --output=target/search-vs-scoring-full/slurm/recovery-%A_%a.out
#SBATCH --error=target/search-vs-scoring-full/slurm/recovery-%A_%a.err
set -euo pipefail
umask 077
cd -- "${SLURM_SUBMIT_DIR:?}"
panel=${1:?pass frozen development panel root}
build_id=${2:?pass completed build job ID}
private=$(realpath -- "${3:?pass recovery evidence root}")
primary=$(realpath -- "${4:?pass original 150-second replay evidence root}")
seal=$(realpath -- "${5:?pass source checksum file}")
plan=$(realpath -- "${6:?pass recovery plan}")
protocol="$PWD/benchmarks/results/search_vs_scoring_full_2026-12-09"
build="$PWD/target/search-vs-scoring-diagnostic/build-$build_id"
mapfile -t cases < "$plan"
read -r target seed <<< "${cases[${SLURM_ARRAY_TASK_ID:?}]}"
[[ "$target" =~ ^[0-9][a-z0-9]{3}$ && "$seed" =~ ^(4[2-9]|5[01])$ ]]
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p -- "$private/environment"
srun --ntasks=1 --cpus-per-task=1 --cpu-bind=threads bash -s -- \
    "$target" "$seed" "$panel" "$build" "$private" "$primary" "$protocol" "$seal" <<'RUN'
set -euo pipefail
target=$1 seed=$2 panel=$3 build=$4 private=$5 primary=$6 protocol=$7 seal=$8
export CUDA_VISIBLE_DEVICES=
binary="$build/build/release/ferrumdock"
vina=/data/shared/appl/vina/1.2.7/bin/vina
sha256sum --check --strict --status "$seal"
printf '%s  %s\n' 'ee982275d180db98dace89fe76393a5e2d7a34e430f78e081c46ad9603575950' \
    "$panel/panel_v2_manifest.json" | sha256sum --check --strict --status
python3 "$protocol/worker_environment.py" recover-vina "$private" "$build" "$binary" "$vina"
python3 "$protocol/measure_vina_recovery.py" --target "$target" --seed "$seed" --data-dir "$panel" \
    --ferrumdock "$binary" --vina "$vina" --private-root "$private" --primary-root "$primary"
RUN
