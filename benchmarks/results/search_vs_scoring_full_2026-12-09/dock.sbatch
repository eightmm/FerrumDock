#!/usr/bin/env bash
#SBATCH --job-name=fd-diag2-dock
#SBATCH --partition=cpu
#SBATCH --account=compute
#SBATCH --qos=normal
#SBATCH --nodelist=server3
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:20:00
#SBATCH --array=0-23%2
#SBATCH --no-requeue
#SBATCH --output=target/search-vs-scoring-full/slurm/dock-%A_%a.out
#SBATCH --error=target/search-vs-scoring-full/slurm/dock-%A_%a.err
set -euo pipefail
umask 077
cd -- "${SLURM_SUBMIT_DIR:?}"
phase=${1:?pass vina, fd-cpu, or fd-cuda}
panel=${2:?pass frozen development panel root}
build_id=${3:?pass completed build job ID}
private=$(realpath -- "${4:?pass private evidence root}")
seal=$(realpath -- "${5:?pass source checksum file}")
protocol="$PWD/benchmarks/results/search_vs_scoring_full_2026-12-09"
original="$PWD/benchmarks/results/external_comparator_2026-12-08"
build="$PWD/target/search-vs-scoring-diagnostic/build-$build_id"
index=${SLURM_ARRAY_TASK_ID:?}
case "$phase" in
    vina)
        mapfile -t shards < "$private/vina-shards.txt"
        [[ ${#shards[@]} -eq 48 ]]
        read -r target s0 s1 s2 s3 s4 <<< "${shards[index]}"
        seeds=(--seed "$s0" --seed "$s1" --seed "$s2" --seed "$s3" --seed "$s4")
        ;;
    fd-cpu|fd-cuda)
        mapfile -t targets < "$original/targets.txt"
        [[ ${#targets[@]} -eq 24 ]]
        target=${targets[index]}
        seeds=()
        ;;
    *) exit 2 ;;
esac
[[ "$target" =~ ^[0-9][a-z0-9]{3}$ ]]
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p -- "$private/environment"
srun --ntasks=1 --cpus-per-task=1 --cpu-bind=threads bash -s -- \
    "$phase" "$target" "$panel" "$build" "$private" "$protocol" "$seal" "${seeds[@]}" <<'RUN'
set -euo pipefail
phase=$1 target=$2 panel=$3 build=$4 private=$5 protocol=$6 seal=$7
shift 7
if [[ "$phase" != fd-cuda ]]; then
    export CUDA_VISIBLE_DEVICES=
else
    export CUDA_CACHE_PATH="$private/cuda-cache/${SLURM_JOB_ID:?}"
    mkdir -p -- "$CUDA_CACHE_PATH"
fi
binary="$build/build/release/ferrumdock"
vina=/data/shared/appl/vina/1.2.7/bin/vina
sha256sum --check --strict --status "$seal"
printf '%s  %s\n' 'ee982275d180db98dace89fe76393a5e2d7a34e430f78e081c46ad9603575950' \
    "$panel/panel_v2_manifest.json" | sha256sum --check --strict --status
python3 "$protocol/worker_environment.py" "$phase" "$private" "$build" "$binary" "$vina"
python3 "$protocol/measure.py" dock --target "$target" --engine "$phase" \
    --data-dir "$panel" --ferrumdock "$binary" --vina "$vina" --private-root "$private" "$@"
RUN
