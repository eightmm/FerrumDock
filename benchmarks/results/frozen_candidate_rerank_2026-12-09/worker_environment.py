"""Record a CPU worker's pinned environment and historical runtime identity."""

import hashlib
import json
import os
from pathlib import Path
import platform
import sys


RUNTIME_REVISION = "e1854f4a6d9ddb5cd04c962f205b298aba2012f7"


def main():
    target, private, build, binary = sys.argv[1:]
    if (len(os.sched_getaffinity(0)) != 1 or os.environ.get("SLURM_CPUS_PER_TASK") != "1"
            or os.environ.get("CUDA_VISIBLE_DEVICES") or os.environ.get("SLURM_JOB_GPUS")):
        raise SystemExit("expected one bound CPU and no assigned GPU")
    with Path(binary).open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    build_receipt = json.loads((Path(build) / "environment.json").read_text())
    if (build_receipt["runtime_revision"], build_receipt["ferrumdock_sha256"]) != (RUNTIME_REVISION, digest):
        raise SystemExit("historical source revision or binary hash differs")
    cpu_models = {
        line.partition(":")[2].strip()
        for line in Path("/proc/cpuinfo").read_text().splitlines()
        if line.startswith("model name")
    }
    job = os.environ["SLURM_ARRAY_JOB_ID"]
    index = os.environ["SLURM_ARRAY_TASK_ID"]
    receipt = {
        "target": target,
        "bound_logical_cpus": 1,
        "cpu_models": sorted(cpu_models),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "ferrumdock_sha256": digest,
        "slurm_array_job_id": job,
        "slurm_array_task_id": index,
        "slurm_partition": os.environ["SLURM_JOB_PARTITION"],
    }
    with (Path(private) / "environment" / f"{job}_{index}.json").open("x") as stream:
        json.dump(receipt, stream, sort_keys=True)
        stream.write("\n")


if __name__ == "__main__":
    main()
