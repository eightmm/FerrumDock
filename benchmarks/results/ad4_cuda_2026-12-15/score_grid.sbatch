#!/usr/bin/env bash
#SBATCH --job-name=fd-ad4-grid-score
#SBATCH --partition=gpu
#SBATCH --account=compute
#SBATCH --qos=normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:45:00
#SBATCH --no-requeue
#SBATCH --output=target/ad4-cuda/slurm/score-grid-%j.out
#SBATCH --error=target/ad4-cuda/slurm/score-grid-%j.err
# Submit from the checkout root after creating target/ad4-cuda/slurm.
# Pass --nodelist and a matching one-GPU --gres on submission.
# Arguments: exact full commit SHA, optional absolute 1IEP solution directory.
set -euo pipefail
umask 077
cd -- "${SLURM_SUBMIT_DIR:?}"
expected_sha=${1:?pass the exact commit SHA}
[[ $# -le 2 ]]
if [[ "$(git rev-parse HEAD)" != "$expected_sha" || -n "$(git status --porcelain --untracked-files=all)" ]]; then
    echo "Expected a clean checkout at $expected_sha" >&2
    exit 2
fi
if [[ -n "${2:-}" ]]; then
    export FD_AD4_1IEP_SOLUTION="$2"
fi
if [[ -n "${FD_AD4_1IEP_SOLUTION:-}" && "$FD_AD4_1IEP_SOLUTION" != /* ]]; then
    echo "FD_AD4_1IEP_SOLUTION must be absolute" >&2
    exit 2
fi

protocol="$PWD/benchmarks/results/ad4_cuda_2026-12-15"
evidence="$PWD/target/ad4-cuda/score-grid-${SLURM_JOB_ID:?}"
mkdir -- "$evidence"
export CARGO_TARGET_DIR="$evidence/build"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_CACHE_PATH="$evidence/cuda-cache"
mkdir -- "$CUDA_CACHE_PATH"
cpus=${SLURM_CPUS_PER_TASK:?}

srun --ntasks=1 --cpus-per-task="$cpus" --cpu-bind=threads \
    cargo +1.100.1 build --jobs "$cpus" --release --locked --offline -p fd-cli \
    >"$evidence/build.log" 2>&1
srun --ntasks=1 --cpus-per-task="$cpus" --cpu-bind=threads \
    cargo +1.100.1 test --jobs "$cpus" --locked --offline --no-run -p fd-cuda \
    >>"$evidence/build.log" 2>&1
srun --ntasks=1 --cpus-per-task="$cpus" --cpu-bind=threads \
    cargo +1.100.1 test --jobs "$cpus" --locked --offline --no-run -p fd-cli \
    --test ad4_cuda_score --test ad4_cuda_minimize --test ad4_cuda_autogrid --test ad4_dock_cli \
    >>"$evidence/build.log" 2>&1
if [[ -n "${FD_AD4_1IEP_SOLUTION:-}" ]]; then
    srun --ntasks=1 --cpus-per-task="$cpus" --cpu-bind=threads \
        cargo +1.100.1 test --jobs "$cpus" --locked --offline --no-run -p fd-chem \
        --test imported_autogrid_reference >>"$evidence/build.log" 2>&1
fi

srun --ntasks=1 --cpus-per-task=1 --cpu-bind=threads bash -s -- "$evidence" "$protocol" <<'RUN'
set -euo pipefail
evidence=$1
protocol=$2
binary="$CARGO_TARGET_DIR/release/ferrumdock"
python3 "$protocol/score_grid.py" environment "$binary" "$evidence/environment.json"

printf 'lane\tstatus\texit_code\n' >"$evidence/status.tsv"
failed=0
run() {
    local lane=$1 rc=0
    shift
    "$@" >"$evidence/$lane.log" 2>&1 || rc=$?
    if (( rc == 0 )); then
        printf '%s\tpassed\t0\n' "$lane" >>"$evidence/status.tsv"
    else
        printf '%s\tfailed\t%s\n' "$lane" "$rc" >>"$evidence/status.tsv"
        failed=1
    fi
}
cargo_test=(cargo +1.100.1 test --locked --offline --no-fail-fast)
ignored=(-- --ignored --test-threads=1 --nocapture)
run cuda-baseline "${cargo_test[@]}" -p fd-cuda -- --include-ignored --test-threads=1 --nocapture
if [[ -n "${FD_AD4_1IEP_SOLUTION:-}" ]]; then
    run cpu-oracle "${cargo_test[@]}" -p fd-chem --test imported_autogrid_reference "${ignored[@]}"
    run cuda-oracle "${cargo_test[@]}" -p fd-cli --test ad4_cuda_autogrid "${ignored[@]}"
else
    printf '%s\tskipped (FD_AD4_1IEP_SOLUTION unset)\t\n' cpu-oracle cuda-oracle >>"$evidence/status.tsv"
    failed=1
fi
run cuda-minimize "${cargo_test[@]}" -p fd-cli --test ad4_cuda_minimize "${ignored[@]}"
run cuda-dock "${cargo_test[@]}" -p fd-cli --test ad4_dock_cli "${ignored[@]}"
run cuda-grid-score "${cargo_test[@]}" -p fd-cli --test ad4_cuda_score "${ignored[@]}"
run score-complex python3 "$protocol/score_grid.py" score "$binary" "$evidence/score-complex.json"

profile_rc=0
python3 "$protocol/score_grid.py" profile "$binary" "$evidence/profiling.json" \
    >>"$evidence/status.tsv" 2>"$evidence/profiling.log" || profile_rc=$?
if (( profile_rc != 0 )); then
    printf 'profiling\tfailed\t%s\n' "$profile_rc" >>"$evidence/status.tsv"
fi

cat "$evidence/status.tsv"
exit "$failed"
RUN
