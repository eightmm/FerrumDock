#!/usr/bin/env bash
#SBATCH --job-name=fd-s0-frozen-rerank
#SBATCH --partition=cpu
#SBATCH --account=compute
#SBATCH --qos=normal
#SBATCH --nodelist=server3
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=3G
#SBATCH --time=00:25:00
#SBATCH --array=0-23%4
#SBATCH --no-requeue
#SBATCH --output=target/ferrumscore-vs-vina-dev/slurm/rerank-%A_%a.out
#SBATCH --error=target/ferrumscore-vs-vina-dev/slurm/rerank-%A_%a.err
set -euo pipefail
umask 077
cd -- "${SLURM_SUBMIT_DIR:?}"
panel=${1:?prepared development panel root}
binary=${2:?pinned ferrumdock executable}
private=${3:?private evidence root}
source_root=${4:?extracted c128-s30 root}
seal=${5:?source and executable sha256sum seal}
sha256sum --check --strict --status "$seal"
printf '%s  %s\n' 'ee982275d180db98dace89fe76393a5e2d7a34e430f78e081c46ad9603575950' \
    "$panel/panel_v2_manifest.json" | sha256sum --check --strict --status
mapfile -t targets < benchmarks/results/external_comparator_2026-12-08/targets.txt
[[ ${#targets[@]} -eq 24 ]]
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
srun --ntasks=1 --cpus-per-task=1 --cpu-bind=threads env CUDA_VISIBLE_DEVICES= python3 \
    benchmarks/results/ferrumscore_vs_vina_dev_2026-12-09/rerank_worker.py --target "${targets[${SLURM_ARRAY_TASK_ID:?}]}" \
    --data-dir "$panel" --binary "$binary" --private-root "$private" --source-root "$source_root"
