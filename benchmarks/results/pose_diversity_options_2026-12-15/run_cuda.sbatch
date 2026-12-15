#!/usr/bin/env bash
#SBATCH --job-name=fd-pose-selection-cuda
#SBATCH --partition=gpu
#SBATCH --gres=gpu:nvidia_geforce_rtx_5070_ti:1
#SBATCH --output=target/pose-selection-cuda-%j.out
#SBATCH --error=target/pose-selection-cuda-%j.err
#SBATCH --account=compute
#SBATCH --qos=normal
#SBATCH --nodelist=server3
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH --no-requeue
set -euo pipefail
umask 077
cd -- "${SLURM_SUBMIT_DIR:?submit from the FerrumDock checkout}"
candidate=${1:?pass the release candidate executable}
baseline=${2:?pass the exact baseline release executable}
output=${3:?pass a fresh output directory within target}
srun --ntasks=1 --cpus-per-task=1 --cpu-bind=threads \
    python3 benchmarks/results/pose_diversity_options_2026-12-15/run_evidence.py cuda \
    --candidate "$candidate" --baseline "$baseline" --output "$output"
