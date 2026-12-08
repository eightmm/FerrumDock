"""Write a scalar environment receipt for an isolated benchmark worker."""

import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys


VINA_SHA256 = "f31f774f723bba7bbe6e9d1c47577020eea9a8da16424284c043d22593570644"
RUNTIME_REVISION = "e1854f4a6d9ddb5cd04c962f205b298aba2012f7"


def sha256(path):
    with path.open("rb") as reader:
        return hashlib.file_digest(reader, "sha256").hexdigest()


def main():
    phase, private, build, ferrumdock, vina = sys.argv[1:]
    affinity = os.sched_getaffinity(0)
    if len(affinity) != 1 or os.environ.get("SLURM_CPUS_PER_TASK") != "1":
        raise SystemExit("one pinned CPU required")
    binary_sha = sha256(Path(ferrumdock))
    build_receipt = json.loads((Path(build) / "environment.json").read_text())
    if (build_receipt["runtime_revision"], build_receipt["ferrumdock_sha256"]) != (RUNTIME_REVISION, binary_sha):
        raise SystemExit("frozen runtime revision or binary hash mismatch")
    if sha256(Path(vina)) != VINA_SHA256:
        raise SystemExit("Vina 1.2.7 executable hash mismatch")
    cpu_models = {
        line.partition(":")[2].strip()
        for line in Path("/proc/cpuinfo").read_text().splitlines()
        if line.startswith("model name")
    }
    receipt = {
        "phase": phase,
        "logical_cpus": len(affinity),
        "cpu_models": sorted(cpu_models),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "ferrumdock_sha256": binary_sha,
        "vina_sha256": VINA_SHA256,
        "slurm_array_job_id": os.environ["SLURM_ARRAY_JOB_ID"],
        "slurm_array_task_id": os.environ["SLURM_ARRAY_TASK_ID"],
        "slurm_partition": os.environ["SLURM_JOB_PARTITION"],
    }
    if phase == "fd-cuda":
        assigned = os.environ.get("SLURM_JOB_GPUS", "")
        if not assigned or "," in assigned or not os.environ.get("CUDA_VISIBLE_DEVICES"):
            raise SystemExit("expected one allocated visible GPU")
        result = subprocess.check_output(
            ["nvidia-smi", "--id", assigned, "--query-gpu=name,driver_version,compute_cap,memory.total",
             "--format=csv,noheader,nounits"], text=True, timeout=20
        )
        name, driver, capability, memory = [field.strip() for field in result.strip().split(",")]
        if name != "NVIDIA GeForce RTX 5070 Ti" or capability != "12.0":
            raise SystemExit("CUDA GPU class differs from the original comparator")
        receipt["gpu"] = {"name": name, "driver": driver, "compute_capability": capability, "memory_mib": int(memory)}
    elif os.environ.get("CUDA_VISIBLE_DEVICES"):
        raise SystemExit("CPU worker received CUDA visibility")
    key = f"{receipt['slurm_array_job_id']}_{receipt['slurm_array_task_id']}"
    with (Path(private) / "environment" / f"{key}.json").open("x") as out:
        json.dump(receipt, out, sort_keys=True)
        out.write("\n")


if __name__ == "__main__":
    main()
