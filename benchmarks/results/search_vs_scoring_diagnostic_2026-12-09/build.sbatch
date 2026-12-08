#!/usr/bin/env bash
#SBATCH --job-name=fd-diag-build
#SBATCH --partition=cpu
#SBATCH --account=compute
#SBATCH --qos=normal
#SBATCH --nodelist=server3
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --no-requeue
#SBATCH --output=target/search-vs-scoring-diagnostic/slurm/build-%j.out
#SBATCH --error=target/search-vs-scoring-diagnostic/slurm/build-%j.err
set -euo pipefail
umask 077
cd -- "${SLURM_SUBMIT_DIR:?}"
revision=e1854f4a6d9ddb5cd04c962f205b298aba2012f7
workspace="$PWD/target/search-vs-scoring-diagnostic/build-${SLURM_JOB_ID:?}"
mkdir -- "$workspace"
mkdir -- "$workspace/source"
export CARGO_TARGET_DIR="$workspace/build" CARGO_BUILD_JOBS=1 CUDA_VISIBLE_DEVICES=
srun --ntasks=1 --cpus-per-task=1 --cpu-bind=threads bash -s -- "$workspace" "$revision" <<'BUILD'
set -euo pipefail
workspace=$1
revision=$2
git archive "$revision" Cargo.toml Cargo.lock rust-toolchain.toml crates device kernels \
    | tar -x -C "$workspace/source"
cd -- "$workspace/source"
[[ $(rustc -V) == 'rustc 1.85.1 '* ]]
cargo build --release --locked --offline -p fd-cli
binary="$CARGO_TARGET_DIR/release/ferrumdock"
"$binary" minimize --help > "$workspace/minimize-help.txt"
"$binary" score-complex --help > "$workspace/score-help.txt"
python3 - "$workspace/environment.json" "$revision" "$binary" <<'PY'
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

output, revision, binary = sys.argv[1:]
affinity = sorted(os.sched_getaffinity(0))
if len(affinity) != 1:
    raise SystemExit(f"expected one bound CPU, got {affinity}")
record = {
    "runtime_revision": revision,
    "ferrumdock_sha256": hashlib.sha256(Path(binary).read_bytes()).hexdigest(),
    "affinity": affinity,
    "host": platform.node(),
    "platform": platform.platform(),
    "rustc": subprocess.check_output(["rustc", "-Vv"], text=True).strip(),
    "cargo": subprocess.check_output(["cargo", "-V"], text=True).strip(),
    "slurm_job_id": os.environ["SLURM_JOB_ID"],
}
Path(output).write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
PY
BUILD
