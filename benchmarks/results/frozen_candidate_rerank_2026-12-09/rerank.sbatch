#!/usr/bin/env bash
#SBATCH --job-name=fd-frozen-rerank
#SBATCH --partition=cpu
#SBATCH --account=compute
#SBATCH --qos=normal
#SBATCH --nodelist=server3
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:15:00
#SBATCH --array=0-23%6
#SBATCH --no-requeue
#SBATCH --output=target/frozen-candidate-rerank/slurm/rerank-%A_%a.out
#SBATCH --error=target/frozen-candidate-rerank/slurm/rerank-%A_%a.err
set -euo pipefail
umask 077
cd -- "${SLURM_SUBMIT_DIR:?}"
panel=${1:?pass the frozen development panel root}
frozen=$(realpath -- "${2:?pass the extracted private candidate bundles}")
build_id=${3:?pass the completed historical runtime build job ID}
private=$(realpath -- "${4:?pass the private receipt directory}")
seal=$(realpath -- "${5:?pass the source checksum file}")
protocol="$PWD/benchmarks/results/frozen_candidate_rerank_2026-12-09"
build="$PWD/target/search-vs-scoring-diagnostic/build-$build_id"
mapfile -t targets < benchmarks/results/external_comparator_2026-12-08/targets.txt
[[ ${#targets[@]} -eq 24 ]]
target=${targets[${SLURM_ARRAY_TASK_ID:?}]}
[[ "$target" =~ ^[0-9][a-z0-9]{3}$ ]]
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p -- "$private/environment"
srun --ntasks=1 --cpus-per-task=1 --cpu-bind=threads bash -s -- \
    "$target" "$panel" "$frozen" "$build" "$private" "$protocol" "$seal" <<'RUN'
set -euo pipefail
target=$1 panel=$2 frozen=$3 build=$4 private=$5 protocol=$6 seal=$7
export CUDA_VISIBLE_DEVICES=
sha256sum --check --strict --status "$seal"
printf '%s  %s\n' 'ee982275d180db98dace89fe76393a5e2d7a34e430f78e081c46ad9603575950' \
    "$panel/panel_v2_manifest.json" | sha256sum --check --strict --status
binary="$build/build/release/ferrumdock"
python3 "$protocol/worker_environment.py" "$target" "$private" "$build" "$binary"
worker=(python3 "$protocol/rerank_worker.py" --target "$target" --data-dir "$panel"
        --ferrumdock "$binary" --build-receipt "$build/environment.json" --private-root "$private")
for arm in vina-e8 fd-cpu-c4 fd-cpu-c16 fd-cuda-c4 fd-cuda-c16; do
    "${worker[@]}" --source 151 --source-root "$frozen/full" --arm "$arm"
done
for arm in c32-s15 c64-s15 c128-s15 c128-s30; do
    "${worker[@]}" --source 152 --source-root "$frozen/sweep" --arm "$arm"
done
if [[ "$target" == 1hpx || "$target" == 1hsg ]]; then
    "${worker[@]}" --source recovery --source-root "$frozen/full" --arm vina-e8
fi
RUN
