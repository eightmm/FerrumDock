#!/usr/bin/env bash
#SBATCH --job-name=fd-candidate-audit-build
#SBATCH --partition=cpu
#SBATCH --account=compute
#SBATCH --qos=normal
#SBATCH --nodelist=server3
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --no-requeue
#SBATCH --output=target/candidate-diversity-audit/slurm/build-%j.out
#SBATCH --error=target/candidate-diversity-audit/slurm/build-%j.err
set -euo pipefail
umask 077
cd -- "${SLURM_SUBMIT_DIR:?}"
seal=$(realpath -- "${1:?pass the frozen source manifest}")
revision=${2:?pass expected HEAD}
workspace="$PWD/target/candidate-diversity-audit/build-${SLURM_JOB_ID:?}"
mkdir -- "$workspace"
export CARGO_BUILD_JOBS=1 CARGO_TARGET_DIR="$workspace/target"
srun --ntasks=1 --cpus-per-task=1 --cpu-bind=threads bash -s -- "$workspace" "$seal" "$revision" <<'BUILD'
set -euo pipefail
workspace=$1 seal=$2 revision=$3
export CUDA_VISIBLE_DEVICES=
[[ $(git rev-parse HEAD) == "$revision" && $(rustc -V) == 'rustc 1.85.1 '* ]]
sha256sum --check --strict --status "$seal"
cargo fmt --all -- --check
cargo build --release --locked --offline -p fd-cli
sha256sum --check --strict --status "$seal"
binary="$CARGO_TARGET_DIR/release/ferrumdock"
"$binary" status > "$workspace/status.txt"
"$binary" dock --help > "$workspace/dock-help.txt"
python3 - "$workspace/environment.json" "$revision" "$binary" "$seal" <<'PY'
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

output, revision, binary, seal = sys.argv[1:]
if len(os.sched_getaffinity(0)) != 1:
    raise SystemExit("expected one bound build CPU")
record = {
    "runtime_base_revision": revision,
    "runtime_uses_opt_in_host_audit": True,
    "ferrumdock_sha256": hashlib.sha256(Path(binary).read_bytes()).hexdigest(),
    "source_manifest_sha256": hashlib.sha256(Path(seal).read_bytes()).hexdigest(),
    "allocated_logical_cpus": 1,
    "host": platform.node(),
    "platform": platform.platform(),
    "rustc": subprocess.check_output(["rustc", "-Vv"], text=True).strip(),
    "cargo": subprocess.check_output(["cargo", "-V"], text=True).strip(),
    "slurm_job_id": os.environ["SLURM_JOB_ID"],
}
with Path(output).open("x") as out:
    json.dump(record, out, indent=2, sort_keys=True)
    out.write("\n")
PY
BUILD
