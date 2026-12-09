#!/usr/bin/env bash
#SBATCH --job-name=fd-s0-profile-build
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=00:15:00
#SBATCH --no-requeue
#SBATCH --output=target/s0-profile/slurm/build-%j.out
#SBATCH --error=target/s0-profile/slurm/build-%j.err
set -euo pipefail
umask 077
cd -- "${SLURM_SUBMIT_DIR:?}"
cd -- "${1:?sealed source directory}"
export CARGO_BUILD_JOBS=1 CARGO_TARGET_DIR="$PWD/target"
srun --ntasks=1 --cpus-per-task=1 --cpu-bind=threads cargo build --release --locked --offline -p fd-cli
sha256sum -- target/release/ferrumdock > binary.sha256
rustc -Vv
