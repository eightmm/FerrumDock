"""Measure native AD4 LGA docking for one authorized panel-v1 dev target."""

import argparse
import json
import math
import os
from pathlib import Path
import platform
import re
import socket
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET

BENCH = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BENCH))
import compare_engines as comparator

BINARY_SHA256 = "37c85ec8ef0e1d6d0c1d7177f31ddc493122b625b309dc8159decf55cc064842"
SOURCE_REVISION = "e63e6f6280ebfad18caa3e8f48afdc269e79e063"
PRESETS = {"low": 4, "high": 16}
NEV = 2048


def single_number(content, pattern, convert):
    matches = re.findall(pattern, content, re.MULTILINE)
    if len(matches) != 1:
        raise ValueError("missing or duplicate native counter: " + pattern)
    value = convert(matches[0])
    if not math.isfinite(value) or value < 0:
        raise ValueError("invalid native counter: " + pattern)
    return value


def xml_ranking(xml_path, runs, seed):
    xml = ET.parse(xml_path).getroot()
    expected = {"version": "v1.6", "ls_method": "ad", "autostop": "no", "heuristics": "no",
                "seed": str(seed), "run_requested": str(runs)}
    if xml.tag != "autodock_gpu" or any(xml.findtext(k) != v for k, v in expected.items()):
        raise ValueError("native XML configuration differs from request")
    ids = sorted(int(run.attrib["id"]) for run in xml.findall("runs/run"))
    if ids != list(range(1, runs + 1)):
        raise ValueError("native XML run identities incomplete")
    table = [(int(r.attrib["rank"]), int(r.attrib["sub_rank"]), int(r.attrib["run"]))
             for r in xml.findall("result/rmsd_table/run")]
    if sorted(r for _, _, r in table) != ids:
        raise ValueError("native XML cluster membership differs from completed runs")
    clusters = xml.findall("result/clustering_histogram/cluster")
    winners = []
    for rank, cluster in enumerate(clusters, 1):
        members = sorted((s, r) for k, s, r in table if k == rank)
        size = int(cluster.attrib["num_in_clus"])
        if (int(cluster.attrib["cluster_rank"]) != rank or size < 1 or
                [s for s, _ in members] != list(range(1, size + 1)) or
                int(cluster.attrib["run"]) != members[0][1]):
            raise ValueError("native XML cluster representative or membership disagrees")
        winners.append(members[0][1])
    if not winners or set(k for k, _, _ in table) != set(range(1, len(winners) + 1)):
        raise ValueError("incomplete native cluster histogram")
    return winners, table


def dlg_models(content, runs, template):
    models = {}
    ranking = []
    model = None
    for line in content.splitlines():
        if line.endswith(" RANKING"):
            fields = line.split()
            if len(fields) != 7:
                raise ValueError("invalid DLG ranking record")
            ranking.append(tuple(map(int, fields[:3])))
        if not line.startswith("DOCKED: "):
            continue
        record = line[8:]
        if record.startswith("MODEL "):
            number = int(record.split()[1])
            if model is not None or number in models or not 1 <= number <= runs:
                raise ValueError("invalid DLG model identifier")
            model, atoms, declared_run = number, {}, None
        elif record.startswith("USER    Run = "):
            if model is None or declared_run is not None:
                raise ValueError("invalid DLG run header")
            declared_run = int(record.split("=")[1])
        elif record.startswith(("ATOM  ", "HETATM")):
            serial, identity, xyz = comparator.parse_atom(record)
            if model is None or serial in atoms or serial not in template or template[serial][0] != identity:
                raise ValueError("DLG atom identity differs from prepared ligand")
            atoms[serial] = xyz
        elif record.startswith("ENDMDL"):
            if model is None or declared_run != model or set(atoms) != set(template):
                raise ValueError("incomplete DLG run or atom set")
            models[model] = atoms
            model = None
    if model is not None or sorted(models) != list(range(1, runs + 1)):
        raise ValueError("DLG lacks a complete model for every requested run")
    return models, ranking


def result(row, scratch, case):
    _, _, template, heavy, reference = case
    runs = PRESETS[row["preset"]]
    row["failure_stage"] = "provenance"
    winners, table = xml_ranking(scratch / "result.xml", runs, row["seed"])
    dlg = (scratch / "result.dlg").read_text(encoding="ascii")
    def integer(label):
        return single_number(dlg, "^" + label + r":[ \t]+(\d+)$", int)
    if integer("Number of energy evaluations") != NEV:
        raise ValueError("DLG evaluation threshold differs from request")
    row["effort"] = dict(runs_completed=runs, evaluations_requested_per_run=NEV,
                         evaluations_per_run_floor_mean=integer("Number of energy evaluations performed"),
                         generations_used=integer("Number of generations used"),
                         population=integer("Size of population"),
                         generation_limit=integer("Number of generations"))
    for label, key in (("Rate of crossover", "crossover_percent"),
                       ("Rate of mutation", "mutation_percent"),
                       ("Tournament selection probability limit", "tournament_percent"),
                       ("Rate of local search", "local_search_percent")):
        row["effort"][key] = single_number(dlg, "^" + label + r":[ \t]+([\d.]+)%$", float)
    row["effort"]["local_iteration_limit"] = integer("Maximal number of local search iterations")
    row["stages"] = dict(run_seconds=single_number(dlg, r"^Run time ([\d.]+) sec$", float),
                         idle_seconds=single_number(dlg, r"^Idle time ([\d.]+) sec$", float))
    log = (scratch / "process.log").read_text(errors="replace")
    for key, pattern in (("processing_seconds", r"^Processing time: ([\d.]+) sec$"),
                         ("job_set_seconds", r"^Run time of entire job set \(1 file\): ([\d.]+) sec$")):
        row["stages"][key] = single_number(log, pattern, float)
    setup = re.search(r"^CUDA Setup time ([\d.]+)s$", log, re.MULTILINE)
    if setup:
        row["stages"]["cuda_setup_seconds"] = float(setup[1])
    row["failure_stage"] = "pose"
    models, ranking = dlg_models(dlg, runs, template)
    if sorted(ranking) != sorted(table):
        raise ValueError("DLG native cluster rankings disagree with XML")
    coords = [[models[r][i] for i in heavy] for r in winners[:9]]
    direct = [math.sqrt(sum(math.dist(pos, reference[i]) ** 2 for pos, i in zip(pose, heavy)) / len(heavy))
              for pose in coords]
    row.update(rank_run_ids=winners[:9], heavy_xyz_by_rank=coords, direct_rmsd_by_rank=direct,
               pose_count=len(coords), top1_direct=direct[0], top9_direct=min(direct),
               failure_stage=None, success=True, backend="cuda")


def measure(row, exe, fld, case, timeout, scratch):
    argv = [str(exe), "--ffile", str(fld), "--lfile", str(case[0]["ligand"]), "--devnum", "1",
            "--resnam", "result", "--seed", str(row["seed"]), "--nrun", str(PRESETS[row["preset"]]),
            "--nev", str(NEV), "--heuristics", "0", "--autostop", "0", "--lsmet", "ad",
            "--clustering", "1", "--rmstol", "2", "--hsym", "1", "--output-cluster-poses", "all",
            "--dlgoutput", "1", "--xmloutput", "1"]
    row["argv"] = argv
    row["failure_stage"] = "subprocess"
    with (scratch / "process.log").open("wb") as log:
        start = time.perf_counter()
        try:
            process = subprocess.run(argv, cwd=scratch, stdout=log, stderr=subprocess.STDOUT, timeout=timeout)
        finally:
            row["wall_seconds"] = time.perf_counter() - start
    row["exit_code"] = process.returncode
    if process.returncode:
        raise ValueError(f"AutoDock-GPU exit {process.returncode}")
    result(row, scratch, case)


def validate_maps(path, target, inputs):
    receipt = json.loads(path.read_text())
    if receipt["schema"] != "fd-adgpu-map-v1" or receipt["target"] != target:
        raise ValueError("map receipt schema or target mismatch")
    if receipt["success"] is not True:
        raise ValueError("map generation failed at " + str(receipt.get("failure_stage")))
    if {k: v["sha256"] for k, v in receipt["inputs"].items()} != inputs:
        raise ValueError("map receipt input hashes differ from measured target")
    files = receipt["files"]
    for name, info in files.items():
        artifact = path.parent / name
        if (Path(name).name != name or artifact.stat().st_size != info["bytes"]
                or comparator.digest(artifact) != info["sha256"]):
            raise ValueError("grid artifact hash or size differs from receipt")
    fld = path.parent / "receptor.maps.fld"
    if not {"receptor.maps.fld", "receptor.maps.xyz", "receptor.gpf",
            "receptor.e.map", "receptor.d.map"} <= files.keys():
        raise ValueError("map receipt lacks required artifacts")
    referenced = re.findall(r"\bfile=([^\s]+)", fld.read_text())
    if not referenced or not set(referenced) <= files.keys():
        raise ValueError("field references missing or unverified map file")
    return fld


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--target", required=True)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--map-receipt", type=Path, required=True)
    p.add_argument("--adgpu", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--timeout", type=int, default=900)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    manifest = BENCH / "panel_v1/manifest.json"
    target = json.loads(manifest.read_text())["targets"].get(args.target, {})
    if target.get("split") != "dev" or args.timeout <= 0:
        p.error("registered panel-v1 dev target and positive timeout required")
    env = dict(node=socket.gethostname(), platform=platform.platform(), python=sys.version,
               affinity=sorted(os.sched_getaffinity(0)), variables={k: os.environ.get(k) for k in
                   ("SLURM_JOB_ID", "SLURM_ARRAY_TASK_ID", "SLURM_JOB_GPUS", "SLURM_CPUS_PER_TASK",
                    "CUDA_VISIBLE_DEVICES", "OMP_NUM_THREADS")})
    report = dict(schema="fd-adgpu-v1", engine="adgpu", target=args.target, environment=env,
                  inputs={}, reference_json=None, map_receipt_sha256=None, smoke=args.smoke,
                  manifest_sha256=comparator.digest(manifest), timeout_seconds=args.timeout, rows=[], complete=False)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as fp:
        json.dump(report, fp)
    error = None
    stage = "setup"
    try:
        case = comparator.load_case(args.data_dir.resolve() / "targets" / args.target)
        for path in case[0].values():
            sha = comparator.digest(path)
            report["inputs"][path.name] = sha
            if sha != target["files"][path.name]["sha256"]:
                raise ValueError("frozen panel input hash differs: " + path.name)
        report["reference_json"] = case[0]["reference"].read_bytes().decode("utf-8")
        stage = "map"
        receipt = args.map_receipt.resolve()
        report["map_receipt_sha256"] = comparator.digest(receipt)
        fld = validate_maps(receipt, args.target, report["inputs"])
        stage = "setup"
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        if len(env["affinity"]) != 1 or not visible or "," in visible or visible == "-1":
            raise ValueError("worker requires one pinned CPU and one visible GPU")
        gpu = os.environ.get("SLURM_JOB_GPUS") or visible
        probe = subprocess.run(["nvidia-smi", "-i", gpu, "--query-gpu=index,uuid,name,driver_version",
                                "--format=csv,noheader"], capture_output=True, text=True, timeout=20, check=True)
        if len(probe.stdout.strip().splitlines()) != 1:
            raise ValueError("GPU identity probe did not identify a single device")
        env["gpu_index_uuid_name_driver"] = probe.stdout.strip()
        stage = "tool"
        exe = args.adgpu.resolve()
        env["tool"] = dict(path=str(exe), source_revision=SOURCE_REVISION, sha256=comparator.digest(exe))
        if env["tool"]["sha256"] != BINARY_SHA256:
            raise ValueError("AutoDock-GPU executable differs from pinned 1.6 installation")
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        error = str(exc)
    for seed in range(42, 43 if args.smoke else 52):
        presets = ["low"] if args.smoke else list(PRESETS)
        if seed % 2:
            presets.reverse()
        for preset in presets:
            row = dict(engine="adgpu", preset=preset, seed=seed, success=False, failure=error,
                       failure_stage=stage if error else None, wall_seconds=None, top1_direct=None,
                       top9_direct=None, stages=None, effort=None, pose_count=0, backend=None)
            if not error:
                try:
                    row["failure_stage"] = "setup"
                    with tempfile.TemporaryDirectory(prefix="adgpu-stage-") as tmp:
                        measure(row, exe, fld, case, args.timeout, Path(tmp))
                except subprocess.TimeoutExpired:
                    row.update(failure_stage="timeout", failure=f"engine exceeded {args.timeout}s")
                except (ValueError, OSError, KeyError, ET.ParseError) as exc:
                    row["failure"] = str(exc)
            report["rows"].append(row)
            comparator.atomic_json(args.out, report)
    report["complete"] = True
    comparator.atomic_json(args.out, report)


if __name__ == "__main__":
    main()
