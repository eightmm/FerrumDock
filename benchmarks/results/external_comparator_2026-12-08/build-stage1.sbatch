#!/usr/bin/env bash
#SBATCH --job-name=fd-ext-stage1-build
#SBATCH --partition=cpu
#SBATCH --account=compute
#SBATCH --qos=normal
#SBATCH --nodelist=server3
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:25:00
#SBATCH --no-requeue
#SBATCH --output=target/external-comparator-stage1/slurm/build-%j.out
#SBATCH --error=target/external-comparator-stage1/slurm/build-%j.err
set -euo pipefail
umask 077
cd -- "${SLURM_SUBMIT_DIR:?}"
revision=${1:?pass the expected runtime revision}
[[ $(git rev-parse HEAD) == "$revision" ]]
git diff --quiet "$revision" -- Cargo.toml Cargo.lock rust-toolchain.toml crates device kernels
workspace="$PWD/target/external-comparator-stage1"
receipt="$workspace/build-${SLURM_JOB_ID:?}"
mkdir -- "$receipt"
export CARGO_TARGET_DIR="$workspace/build" CARGO_BUILD_JOBS=1
srun --ntasks=1 --cpus-per-task=1 --cpu-bind=threads bash -s -- "$receipt" "$revision" <<'BUILD'
set -euo pipefail
receipt=$1
revision=$2
python3 - "$receipt/environment.json" "$revision" <<'PY'
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

affinity = sorted(os.sched_getaffinity(0))
if len(affinity) != 1:
    raise SystemExit(f"expected one bound CPU, got {affinity}")
keys = ("SLURM_JOB_ID", "SLURM_JOB_ACCOUNT", "SLURM_JOB_PARTITION",
        "SLURM_CPUS_PER_TASK", "SLURM_CPU_BIND")
env = {"revision": sys.argv[2], "affinity": affinity, "host": platform.node(),
       "platform": platform.platform(), "slurm": {k: os.environ.get(k) for k in keys},
       "rustc": subprocess.check_output(["rustc", "-Vv"], text=True),
       "cargo": subprocess.check_output(["cargo", "-V"], text=True)}
if "rustc 1.85.1 " not in env["rustc"]:
    raise SystemExit("unexpected host Rust toolchain")
Path(sys.argv[1]).write_text(json.dumps(env, indent=2, sort_keys=True) + "\n")
PY
cargo build --release --locked --offline -p fd-cli
binary="$CARGO_TARGET_DIR/release/ferrumdock"
"$binary" doctor --backend cpu --json > "$receipt/doctor.json"
"$binary" dock --help > "$receipt/dock-help.txt"
sha256sum "$binary" > "$receipt/binary.sha256"
printf '%s\n' "$revision" > "$receipt/revision.txt"
BUILD
