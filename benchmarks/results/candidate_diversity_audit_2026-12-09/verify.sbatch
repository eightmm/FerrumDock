#!/usr/bin/env bash
#SBATCH --job-name=fd-candidate-audit-checks
#SBATCH --partition=cpu
#SBATCH --account=compute
#SBATCH --qos=normal
#SBATCH --nodelist=server3
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --no-requeue
#SBATCH --output=target/candidate-diversity-audit/slurm/verify-%j.out
#SBATCH --error=target/candidate-diversity-audit/slurm/verify-%j.err
set -euo pipefail
umask 077
cd -- "${SLURM_SUBMIT_DIR:?}"
seal=$(realpath -- "${1:?pass the frozen source manifest}")
export CARGO_BUILD_JOBS="${SLURM_CPUS_PER_TASK:?}"
export CARGO_TARGET_DIR="${2:-$PWD/target/candidate-diversity-audit/verify-${SLURM_JOB_ID:?}}"
srun --ntasks=1 --cpus-per-task="$SLURM_CPUS_PER_TASK" --cpu-bind=threads bash -s -- "$seal" <<'CHECK'
set -euo pipefail
export CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1
sha256sum --check --strict --status "$1"
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --locked --offline -- -D warnings
cargo test --workspace --locked --offline
cargo test -p fd-cuda --example fd009_optimizer_bench --locked --offline
sha256sum --check --strict --status "$1"
CHECK
