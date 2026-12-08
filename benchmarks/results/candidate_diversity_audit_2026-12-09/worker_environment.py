"""Bind the diagnostic to the audited binary, one pinned CPU, and one assigned GPU."""

import hashlib
import json
import os
from pathlib import Path
import platform
import sys


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cuda_budget_sweep_2026-12-09"))
from assigned_gpu import assigned_gpu


def main():
    target, private, build, binary, seal = sys.argv[1:]
    if os.environ.get("SLURM_CPUS_PER_TASK") != "1" or len(os.sched_getaffinity(0)) != 1:
        raise SystemExit("expected one bound CPU")
    receipt = json.loads((Path(build) / "environment.json").read_text())
    digest = hashlib.sha256(Path(binary).read_bytes()).hexdigest()
    if (
        digest != receipt["ferrumdock_sha256"]
        or hashlib.sha256(Path(seal).read_bytes()).hexdigest() != receipt["source_manifest_sha256"]
    ):
        raise SystemExit("audited binary or source manifest changed after build")
    gpu = assigned_gpu()
    if gpu["name"] != "NVIDIA GeForce RTX 5070 Ti" or gpu["compute_capability"] != "12.0":
        raise SystemExit("expected the frozen comparator's GPU class")
    cpu_models = {
        line.partition(":")[2].strip()
        for line in Path("/proc/cpuinfo").read_text().splitlines()
        if line.startswith("model name")
    }
    job = os.environ["SLURM_ARRAY_JOB_ID"]
    index = os.environ["SLURM_ARRAY_TASK_ID"]
    env = {
        "target": target,
        "slurm_array_job_id": job,
        "slurm_array_task_id": index,
        "cpu_models": sorted(cpu_models),
        "allocated_logical_cpus": 1,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "ferrumdock_sha256": digest,
        "gpu": {key: gpu[key] for key in ("name", "driver", "compute_capability", "memory_mib", "binding_method")},
    }
    with (Path(private) / "environment" / f"{job}_{index}.json").open("x") as out:
        json.dump(env, out, sort_keys=True)
        out.write("\n")


if __name__ == "__main__":
    main()
