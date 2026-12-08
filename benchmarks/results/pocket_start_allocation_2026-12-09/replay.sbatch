#!/usr/bin/env bash
#SBATCH --job-name=fd-pocket-allocation-replay
#SBATCH --partition=cpu
#SBATCH --account=compute
#SBATCH --qos=normal
#SBATCH --nodelist=server3
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:35:00
#SBATCH --no-requeue
#SBATCH --output=target/pocket-start-allocation/slurm/replay-%j.out
#SBATCH --error=target/pocket-start-allocation/slurm/replay-%j.err
set -euo pipefail
umask 077
cd -- "${SLURM_SUBMIT_DIR:?}"
export CARGO_BUILD_JOBS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=
srun --ntasks=1 --cpus-per-task=1 --cpu-bind=threads bash -s -- "$@" <<'RUN'
set -euo pipefail
revision=${1:?expected source revision}
panel=${2:?expected frozen panel directory}
seal=${3:?expected source seal}
[[ $(git rev-parse HEAD) == "$revision" ]]
work="$PWD/target/pocket-start-allocation"
output="$work/replay-${SLURM_JOB_ID:?}"
mkdir -- "$output" "$output/logs"
printf '%s  %s\n' "$seal" "$work/source-files.sha256" | sha256sum --check --strict
sha256sum --check --strict "$work/source-files.sha256"
printf '%s  %s\n' ee982275d180db98dace89fe76393a5e2d7a34e430f78e081c46ad9603575950 \
    "$panel/panel_v2_manifest.json" | sha256sum --check --strict
printf '%s  %s\n' 082761ea7f81c1c0a78adedf6315f5747eec2225f11ebc1e309b5ce32178c177 \
    "$panel/multipocket/1stp_sites.txt" | sha256sum --check --strict
case_dir="$panel/targets/1stp"
python3 - "$output/environment.json" "$panel" "$revision" "$seal" <<'PY'
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

out, panel, revision, seal = sys.argv[1:]
panel = Path(panel)
affinity = sorted(os.sched_getaffinity(0))
if len(affinity) != 1:
    raise SystemExit(f"expected one bound logical CPU, got {affinity}")
expected = json.loads((panel / "panel_v2_manifest.json").read_text())["targets"]["1stp"]
if expected["split"] != "dev":
    raise SystemExit("expected the frozen 1STP development target")
inputs = {}
for name, metadata in expected["files"].items():
    data = (panel / "targets" / "1stp" / name).read_bytes()
    actual = {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
    if actual != metadata:
        raise SystemExit(f"frozen input differs: {name}")
    inputs[name] = actual
pockets = (panel / "multipocket/1stp_sites.txt").read_bytes()
inputs["1stp_sites.txt"] = {"sha256": hashlib.sha256(pockets).hexdigest(), "bytes": len(pockets)}
fields = ("SLURM_JOB_ID", "SLURM_JOB_ACCOUNT", "SLURM_JOB_PARTITION",
          "SLURM_CPUS_PER_TASK", "SLURM_CPU_BIND")
models = sorted({line.split(":", 1)[1].strip()
                 for line in Path("/proc/cpuinfo").read_text().splitlines()
                 if line.startswith("model name")})
data = dict(revision=revision, source_seal=seal, inputs=inputs, affinity=affinity,
            host=platform.node(), platform=platform.platform(), cpu_models=models,
            slurm={key: os.environ.get(key) for key in fields},
            rustc=subprocess.check_output(["rustc", "-Vv"], text=True),
            cargo=subprocess.check_output(["cargo", "-V"], text=True))
if "rustc 1.85.1 " not in data["rustc"]:
    raise SystemExit("unexpected Rust toolchain")
Path(out).write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
PY
git diff HEAD -- crates/fd-cli/src | sha256sum > "$output/runtime-patch.sha256"
CARGO_TARGET_DIR="$work/build" cargo build --release --locked --offline -p fd-cli
binary="$work/build/release/ferrumdock"
sha256sum "$binary" > "$output/binary.sha256"
"$binary" status > "$output/status.txt"
"$binary" --help > "$output/help.txt"
printf 'seed\tpolicy\texit_code\twall_ns\n' > "$output/runs.tsv"
for seed in {42..61}; do
    order=(equal primary-weighted)
    if (( seed % 2 )); then order=(primary-weighted equal); fi
    for arm in "${order[@]}"; do
        option="$arm"
        if [[ "$arm" == primary-weighted ]]; then option="primary-weighted:primary"; fi
        stem="$seed-$arm"
        started=$(date +%s%N)
        code=0
        timeout --kill-after=5s 30s "$binary" dock \
            --receptor "$case_dir/receptor.fdmol" --ligand "$case_dir/ligand.fdmol" \
            --pocket-set "$panel/multipocket/1stp_sites.txt" --pocket-start-allocation "$option" \
            --backend cpu --scoring vina --optimizer opt00 --search-strategy mc \
            --exhaustiveness 18 --seed "$seed" --mc-steps 15 --local-evals 128 \
            --num-modes 54 --cpu-threads 1 --out-dir "$output/$stem" \
            > "$output/logs/$stem.stdout" 2> "$output/logs/$stem.stderr" || code=$?
        elapsed=$(($(date +%s%N)-started))
        printf '%s\t%s\t%s\t%s\n' "$seed" "$arm" "$code" "$elapsed" >> "$output/runs.tsv"
    done
done
python3 - "$output" <<'PY'
import csv
import json
from pathlib import Path
import sys
out = Path(sys.argv[1])
rows = {}
with (out / "runs.tsv").open() as source:
    for row in csv.DictReader(source, delimiter="\t"):
        policies = rows.setdefault(row["seed"], {})
        if row["policy"] in policies or int(row["wall_ns"]) < 0:
            raise SystemExit("duplicate attempt or invalid wall time")
        policies[row["policy"]] = int(row["exit_code"])
assert set(rows) == {str(seed) for seed in range(42, 62)}
assert all(set(policies) == {"equal", "primary-weighted"} for policies in rows.values())
(out / "runs.json").write_text(json.dumps(rows, indent=2, sort_keys=True) + "\n")
PY
cargo clippy --workspace --all-targets --locked --offline -- -D warnings > "$output/clippy.log" 2>&1
cargo test --workspace --locked --offline > "$output/workspace-tests.log" 2>&1
cargo test -p fd-cuda --example fd009_optimizer_bench --locked --offline > "$output/fd009.log" 2>&1
RUN
