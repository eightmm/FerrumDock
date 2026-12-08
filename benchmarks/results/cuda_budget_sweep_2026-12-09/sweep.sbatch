#!/usr/bin/env bash
#SBATCH --job-name=fd-cuda-budget
#SBATCH --partition=gpu
#SBATCH --account=compute
#SBATCH --qos=normal
#SBATCH --nodelist=server3
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:45:00
#SBATCH --array=0-47%2
#SBATCH --no-requeue
#SBATCH --output=target/cuda-budget-sweep/slurm/sweep-%A_%a.out
#SBATCH --error=target/cuda-budget-sweep/slurm/sweep-%A_%a.err
set -euo pipefail
umask 077
cd -- "${SLURM_SUBMIT_DIR:?}"
stage=${1:?pass dock or probe}
panel=${2:?pass the frozen development panel root}
build_id=${3:?pass the historical source build job ID}
private=$(realpath -- "${4:?pass the private evidence root}")
seal=$(realpath -- "${5:?pass the source checksum file}")
steps=${6:?pass 15 or 30 MC steps}
shift 6
[[ $# -gt 0 && "$steps" =~ ^(15|30)$ ]]
protocol="$PWD/benchmarks/results/cuda_budget_sweep_2026-12-09"
original="$PWD/benchmarks/results/external_comparator_2026-12-08"
build="$PWD/target/search-vs-scoring-diagnostic/build-$build_id"
mapfile -t targets < "$original/targets.txt"
[[ ${#targets[@]} -eq 24 ]]
index=${SLURM_ARRAY_TASK_ID:?}
case "$stage" in
    dock) target=${targets[index / 2]}; first_seed=$((42 + (index % 2) * 5)) ;;
    probe) target=${targets[index]}; first_seed=42 ;;
    *) exit 2 ;;
esac
[[ "$target" =~ ^[0-9][a-z0-9]{3}$ ]]
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p -- "$private/environment"
srun --ntasks=1 --cpus-per-task=1 --cpu-bind=threads bash -s -- \
    "$stage" "$target" "$first_seed" "$panel" "$build" "$private" "$protocol" "$seal" "$steps" "$@" <<'RUN'
set -euo pipefail
stage=$1 target=$2 first_seed=$3 panel=$4 build=$5 private=$6 protocol=$7 seal=$8 steps=$9
shift 9
chains=("$@")
if [[ "$stage" == dock ]]; then
    export CUDA_CACHE_PATH="$private/cuda-cache/${SLURM_JOB_ID:?}"
    mkdir -p -- "$CUDA_CACHE_PATH"
else
    export CUDA_VISIBLE_DEVICES=
fi
sha256sum --check --strict --status "$seal"
printf '%s  %s\n' 'ee982275d180db98dace89fe76393a5e2d7a34e430f78e081c46ad9603575950' \
    "$panel/panel_v2_manifest.json" | sha256sum --check --strict --status
binary="$build/build/release/ferrumdock"
python3 "$protocol/sweep_environment.py" "$stage" "$target" "$first_seed" "$steps" \
    "$private" "$build" "$binary" "${chains[@]}"
worker=(python3 "$protocol/sweep_worker.py")
args=(--target "$target" --steps "$steps" --data-dir "$panel" --ferrumdock "$binary" --private-root "$private")
if [[ "$stage" == dock ]]; then
    for ((seed = first_seed; seed < first_seed + 5; seed++)); do
        for ((offset = 0; offset < ${#chains[@]}; offset++)); do
            slot=$(((seed - 42 + offset) % ${#chains[@]}))
            "${worker[@]}" dock "${args[@]}" --chains "${chains[slot]}" --seed "$seed"
        done
    done
else
    if (( steps == 15 )); then
        "${worker[@]}" crystal "${args[@]}" --chains 32
    fi
    for chain in "${chains[@]}"; do
        "${worker[@]}" probe "${args[@]}" --chains "$chain"
    done
fi
RUN
