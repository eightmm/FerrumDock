"""Validate the pinned worker and write a scalar launch receipt."""

from hashlib import file_digest
import json
import os
from pathlib import Path
import platform
import sys

from assigned_gpu import assigned_gpu


RUNTIME_REVISION = "e1854f4a6d9ddb5cd04c962f205b298aba2012f7"


def main():
    stage, target, first_seed, steps, private, build, binary, *chains = sys.argv[1:]
    if len(os.sched_getaffinity(0)) != 1 or os.environ.get("SLURM_CPUS_PER_TASK") != "1":
        raise SystemExit("expected one bound host CPU")
    with Path(binary).open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    build_receipt = json.loads((Path(build) / "environment.json").read_text())
    if (build_receipt["runtime_revision"], build_receipt["ferrumdock_sha256"]) != (RUNTIME_REVISION, digest):
        raise SystemExit("historical source revision or binary hash differs")
    cpu_models = {
        line.partition(":")[2].strip()
        for line in Path("/proc/cpuinfo").read_text().splitlines()
        if line.startswith("model name")
    }
    count = 5 if stage == "dock" else 10
    receipt = {
        "stage": stage,
        "target": target,
        "seeds": list(range(int(first_seed), int(first_seed) + count)),
        "chains": [int(value) for value in chains],
        "mc_steps_per_chain": int(steps),
        "allocated_logical_cpus": 1,
        "cpu_models": sorted(cpu_models),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "ferrumdock_sha256": digest,
        "slurm_array_job_id": os.environ["SLURM_ARRAY_JOB_ID"],
        "slurm_array_task_id": os.environ["SLURM_ARRAY_TASK_ID"],
        "slurm_partition": os.environ["SLURM_JOB_PARTITION"],
    }
    if stage == "dock":
        gpu = assigned_gpu()
        if gpu["name"] != "NVIDIA GeForce RTX 5070 Ti" or gpu["compute_capability"] != "12.0":
            raise SystemExit("GPU differs from the frozen comparator model")
        receipt["gpu"] = {key: gpu[key] for key in
                          ("name", "driver", "compute_capability", "memory_mib", "binding_method")}
    elif os.environ.get("CUDA_VISIBLE_DEVICES"):
        raise SystemExit("CPU probe received CUDA visibility")
    key = f"{receipt['slurm_array_job_id']}_{receipt['slurm_array_task_id']}"
    with (Path(private) / "environment" / f"{key}.json").open("x") as stream:
        json.dump(receipt, stream, sort_keys=True)
        stream.write("\n")


if __name__ == "__main__":
    main()
