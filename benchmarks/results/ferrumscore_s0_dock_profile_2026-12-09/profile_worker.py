"""Capture two seed-42 S0 host-MC workloads on a single assigned GPU and CPU."""
import csv
import json
import os
from pathlib import Path
import runpy
import shutil
import sqlite3
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
s0 = runpy.run_path(str(HERE.parent / "ferrumscore_vs_vina_dev_2026-12-09/s0_worker.py"))
full, prior, require = s0["full"], s0["prior"], s0["require"]


def trace_summary(database):
    result = {}
    with sqlite3.connect(f"file:{database}?mode=ro", uri=True) as db:
        db.row_factory = sqlite3.Row
        queries = {
            "kernels": ("CUPTI_ACTIVITY_KIND_KERNEL", """
                SELECT s.value AS name, gridX,gridY,gridZ,blockX,blockY,blockZ,registersPerThread,
                staticSharedMemory,dynamicSharedMemory,localMemoryPerThread,count(*) AS calls,
                sum(end-start)*1e-9 AS seconds FROM CUPTI_ACTIVITY_KIND_KERNEL
                JOIN StringIds s ON s.id=shortName GROUP BY name,gridX,gridY,gridZ,blockX,blockY,blockZ,
                registersPerThread,staticSharedMemory,dynamicSharedMemory,localMemoryPerThread"""),
            "copies": ("CUPTI_ACTIVITY_KIND_MEMCPY", """SELECT copyKind,count(*) AS calls,sum(bytes) AS bytes,
                sum(end-start)*1e-9 AS seconds FROM CUPTI_ACTIVITY_KIND_MEMCPY GROUP BY copyKind""")
        }
        for suffix in ("DRIVER", "RUNTIME"):
            table = "CUPTI_ACTIVITY_KIND_" + suffix
            queries[suffix.lower()] = (table, f"""SELECT s.value AS name,count(*) AS calls,
                sum(end-start)*1e-9 AS seconds FROM {table} JOIN StringIds s ON s.id=nameId
                GROUP BY name ORDER BY seconds DESC""")
        tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        for key, (table, query) in queries.items():
            result[key] = [dict(r) for r in db.execute(query)] if table in tables else []
    return result


def run_case(binary, case, root, chains, steps, mode, nsys, device):
    output = root / f"c{chains}-s{steps}"
    output.mkdir()
    argv = s0["command"](binary, case[0], output / "dock", 42)
    for switch, value in (("--exhaustiveness", chains), ("--mc-steps", steps)):
        argv[argv.index(switch)+1] = str(value)
    # GNU time measures just the capped workload, excluding profiler startup/export.
    cost = output / "command.tsv"
    command = ["/usr/bin/time", "-q", "-f", "%x\t%e\t%U\t%S\t%M", "-o", str(cost),
               "timeout", "--kill-after=2s", "150s", *argv]
    if mode == "trace" and nsys:
        command = [nsys, "profile", "--trace=cuda", "--sample=none", "--cpuctxsw=none",
                   "--cuda-flush-interval=2000", "--export=sqlite", "--output", str(output / "trace"),
                   *command]
    memory = output / "device.csv"
    with memory.open("w") as log, (output / "process.log").open("w") as stdout:
        sampler = subprocess.Popen(["nvidia-smi", "-i", device["uuid"],
            "--query-gpu=timestamp,utilization.gpu,memory.used", "--format=csv,noheader,nounits",
            "-l", "1"], stdout=log, stderr=subprocess.DEVNULL)
        try:
            start = time.monotonic()
            process = subprocess.run(command, stdout=stdout, stderr=subprocess.STDOUT, timeout=240)
            external = time.monotonic() - start
        finally:
            sampler.terminate()
            sampler.wait(timeout=15)
    samples = list(csv.reader(memory.read_text().splitlines()))
    row = dict(chains=chains, steps=steps, seed=42, target=root.name, mode=mode,
               wrapper_exit=process.returncode, wrapper_wall_seconds=external,
               cuda_cache="fresh" if chains==16 else "reused_after_16x5",
               gpu_samples=len(samples), device_used_peak_mib=max((int(r[2]) for r in samples if r[2].strip().isdigit()), default=None),
               device_mean_utilization_percent=(sum(int(r[1]) for r in samples)/len(samples)
                         if samples and all(r[1].strip().isdigit() for r in samples) else None))
    if cost.exists() and cost.stat().st_size:
        code, elapsed, user, system, rss = cost.read_text().strip().splitlines()[-1].split("\t")
        row.update(exit_code=int(code), command_wall_seconds=float(elapsed), user_seconds=float(user),
                   system_seconds=float(system), max_rss_kib=int(rss))
    row["status"] = {0:"success",124:"timeout"}.get(row.get("exit_code"), "failure")
    if row["status"] == "success":
        manifest = json.loads((output / "dock/manifest.json").read_text())
        require((manifest["chains"], manifest["mc_steps"], manifest["seed"], manifest["local_evals"],
                 manifest["backend"], manifest["mode"], manifest["execution"], manifest["optimizer"],
                 manifest["scoring"], manifest["precision"], manifest["num_modes"],manifest["device_name"]) ==
                (chains,steps,42,128,"cuda","direct","host-mc","opt00","ferrum-s0","fp32",9,s0["GPU"]),
                "unexpected_docking_configuration")
        require(manifest["box_center"] == case[1]["center"] and manifest["box_size"] == case[1]["size"],
                "wrong_box")
        _, hashes = s0["read_artifacts"](output/"dock",manifest)
        row.update(artifacts=hashes,search_seconds=manifest["search_seconds"],ptx_sha256=manifest["ptx_sha256"],
                   effort={key:manifest[key] for key in s0["EFFORT_FIELDS"]}, stop_reason=manifest["stop_reason"],
                   **full.pose_metrics(full.cmp.parse_poses(output/"dock/poses.pdbqt"),case))
    database = output / "trace.sqlite"
    row["trace"] = trace_summary(database) if database.exists() else None
    s0["write_json"](output / "receipt.json", row)
    print(json.dumps({k:row.get(k) for k in ("target","chains","steps","status","command_wall_seconds","search_seconds")}),flush=True)


def main():
    binary, panel, root = map(Path,sys.argv[1:4])
    mode = sys.argv[4]
    require(root.name in ("10gs","1stp") and len(os.sched_getaffinity(0)) == 1, "invalid_scope_or_cpu")
    metadata = json.loads((prior.BENCH/"panel_v1/manifest.json").read_text())["targets"][root.name]
    require(metadata["split"] == "dev", "not_dev")
    case = prior.checked_case(panel/"targets"/root.name,metadata["files"])
    device=s0["assigned_gpu"]()
    require(device["name"] == s0["GPU"], "unexpected_gpu")
    nsys = shutil.which("nsys") or ("/usr/local/cuda/bin/nsys" if Path("/usr/local/cuda/bin/nsys").is_file() else None)
    params = Path("/proc/driver/nvidia/params").read_text().splitlines()
    env = dict(job=os.environ["SLURM_JOB_ID"],array_job=os.environ["SLURM_ARRAY_JOB_ID"],stage=mode,target=root.name,
               binary_sha256=full.cmp.digest(binary),worker_sha256=full.cmp.digest(Path(__file__)),
               cpu_threads=1,device={k: device[k] for k in ("name","driver","compute_capability","memory_mib","binding_method")},
               input_sha256={p.name:full.cmp.digest(p) for p in case[0].values()},
               nsys=subprocess.check_output([nsys,"--version"],text=True).strip() if nsys else None,
               ncu=bool(shutil.which("ncu") or Path("/usr/local/cuda/bin/ncu").exists()),
               driver_profiling_restriction=[s for s in params if "ProfilingAdminOnly" in s])
    s0["write_json"](root/"environment.json",env)
    for chains,steps in ((16,5),(128,30)):
        run_case(binary,case,root,chains,steps,mode,nsys,device)


if __name__=="__main__":
    main()
