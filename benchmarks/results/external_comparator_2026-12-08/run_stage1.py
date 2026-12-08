"""One pinned, one-target worker for the 24-target panel-v1 dev experiment."""

import argparse
import json
import os
from pathlib import Path
import platform
import re
import socket
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

BENCH = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BENCH))
import compare_engines as comparator


def vina_127(version):
    r"""Match the pinned CLI release.

    >>> vina_127(b"AutoDock Vina v1.2.7\n")
    True
    >>> vina_127(b"AutoDock Vina v1.2.70\n")
    False
    """
    return bool(re.search(rb"\bv?1\.2\.7(?![.\w-])", version))


def command(engine, exe, paths, box, directory, seed, preset):
    high = preset == "high"
    if engine == "vina":
        pose = directory / "poses.pdbqt"
        argv = [exe, "--receptor", str(paths["receptor"]), "--ligand", str(paths["ligand"]),
                "--out", str(pose), "--scoring", "vina", "--seed", str(seed), "--cpu", "1",
                "--exhaustiveness", "8" if high else "2", "--num_modes", "9"]
        for field in ("center", "size"):
            for axis, value in zip("xyz", box[field]):
                argv.extend([f"--{field}_{axis}", str(value)])
        return argv, pose
    backend = engine.split("-")[1]
    config = SimpleNamespace(fd_backend=backend, fd_chains=16 if high else 4,
                             fd_steps=15, fd_local_evals=128, modes=9)
    argv, pose = comparator.commands("fd-opt00", exe, paths, box, directory, seed, config)
    argv.extend(["--cpu-threads", "1", "--search-strategy", "mc"])
    if backend == "cuda":
        argv.append("--resident-mc")
    return argv, pose


def measure(row, executable, case, directory, timeout):
    paths, box, template, heavy, reference = case
    engine, seed = row["engine"], row["seed"]
    argv, pose = command(engine, executable, paths, box, directory, seed, row["preset"])
    row["argv"] = [str(v).replace(str(directory), "{scratch}") for v in argv]
    row["failure_stage"] = "subprocess"
    start = time.perf_counter()
    try:
        with (directory / "stderr.log").open("wb") as stderr:
            result = subprocess.run(argv, stdout=subprocess.DEVNULL, stderr=stderr,
                                    timeout=timeout, check=False)
    finally:
        row["wall_seconds"] = time.perf_counter() - start
    row["exit_code"] = result.returncode
    if result.returncode:
        with (directory / "stderr.log").open("rb") as stderr:
            diagnostic = stderr.read(16384).lower()
        categories = (b"out of memory", b"cuda_error", b"unsupported", b"invalid",
                      b"unrecognised option", b"unknown option", b"permission denied",
                      b"no such file", b"could not open", b"parse error", b"overflow")
        category = next((key.decode() for key in categories if key in diagnostic), "unclassified")
        raise ValueError(f"engine exit {result.returncode} ({category})")
    if engine == "vina":
        row["backend"] = "cpu"
    else:
        row["failure_stage"] = "manifest"
        report = json.loads((pose.parent / "manifest.json").read_text())
        config = report["configuration"]
        backend = engine.split("-")[1]
        execution = "resident-mc" if backend == "cuda" else "host-mc"
        if (config["backend"], config["search_execution"], config["seed"]) != (backend, execution, seed):
            raise ValueError("engine manifest backend/execution/seed differs from request")
        row.update(backend=backend, configuration=config, effort=report["effort"],
                   stages=report["timing_ms"], cuda_execution=report.get("cuda_execution"))
    row["failure_stage"] = "pose"
    measured = comparator.evaluate_poses(pose, template, heavy, reference, [heavy], False)
    poses = measured["poses"]
    if len(poses) > 9:
        raise ValueError("more than nine output modes")
    coordinates = [[atoms[serial][1] for serial in heavy]
                   for atoms, _ in comparator.parse_poses(pose)]
    row.update(heavy_xyz_by_rank=coordinates, success=True, failure_stage=None, pose_count=len(poses), top1_direct=measured["top1_direct"],
               top9_direct=measured["best_direct"],
               direct_rmsd_by_rank=[p["direct_rmsd_angstrom"] for p in poses])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--arm", choices=["cpu", "cuda"], required=True)
    parser.add_argument("--ferrumdock", type=Path, required=True)
    parser.add_argument("--vina", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--timeout", type=int, default=900)
    parser.add_argument("--smoke", action="store_true", help="Only seed 42 and low effort")
    args = parser.parse_args()
    manifest_path = BENCH / "panel_v1/manifest.json"
    targets = json.loads(manifest_path.read_text())["targets"]
    if targets.get(args.target, {}).get("split") != "dev":
        parser.error("target must be a registered panel-v1 dev target")
    if args.arm == "cpu" and not args.vina:
        parser.error("--vina is required for the CPU arm")
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    executables = {f"fd-{args.arm}": args.ferrumdock.resolve()}
    if args.arm == "cpu":
        executables["vina"] = args.vina.resolve()
    environment = dict(node=socket.gethostname(), platform=platform.platform(), python=sys.version,
                       affinity=sorted(os.sched_getaffinity(0)), tools={},
                       variables={k: os.environ.get(k) for k in (
                           "SLURM_JOB_ID", "SLURM_ARRAY_TASK_ID", "SLURM_CPUS_PER_TASK",
                           "CUDA_VISIBLE_DEVICES", "OMP_NUM_THREADS")})
    report = dict(schema="fd-external-stage1-v1", target=args.target, arm=args.arm,
                  environment=environment, inputs={}, reference_json=None, manifest_sha256=comparator.digest(manifest_path),
                  timeout_seconds=args.timeout, smoke=args.smoke, complete=False, rows=[])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as output:
        json.dump(report, output)
    setup_error = None
    errors = {}
    try:
        if len(environment["affinity"]) != 1:
            raise ValueError("worker needs one pinned logical CPU")
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        if args.arm == "cuda" and (not visible or "," in visible or visible == "-1"):
            raise ValueError("worker needs one explicitly visible GPU")
        case = comparator.load_case(args.data_dir / "targets" / args.target)
        for path in case[0].values():
            actual = comparator.digest(path)
            report["inputs"][path.name] = actual
            if actual != targets[args.target]["files"][path.name]["sha256"]:
                raise ValueError(f"panel hash mismatch for {path.name}")
        report["reference_json"] = case[0]["reference"].read_bytes().decode("utf-8")
    except (OSError, KeyError, ValueError) as exc:
        setup_error = str(exc)
    for engine, exe in executables.items():
        try:
            tool = dict(path=str(exe), sha256=comparator.digest(exe))
            environment["tools"][engine] = tool
            if engine == "vina":
                result = subprocess.run([exe, "--version"], capture_output=True, timeout=15)
                if result.returncode or not vina_127(result.stdout + result.stderr):
                    raise ValueError("expected Vina version 1.2.7")
                tool["version"] = "1.2.7"
        except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
            errors[engine] = str(exc)
    order = [(e, p) for p in ("low", "high") for e in executables]
    if args.smoke:
        order = [(e, "low") for e in executables]
    for seed in range(42, 43 if args.smoke else 52):
        offset = (seed - 42) % len(order)
        for engine, preset in order[offset:] + order[:offset]:
            row = dict(engine=engine, preset=preset, seed=seed, success=False, failure=None,
                       wall_seconds=None, top1_direct=None, top9_direct=None, pose_count=0,
                       stages=None, effort=None, backend=None)
            row["failure"] = setup_error or errors.get(engine)
            row["failure_stage"] = "setup" if setup_error else "tool" if engine in errors else None
            if not row["failure"]:
                row["failure_stage"] = "setup"
                try:
                    with tempfile.TemporaryDirectory(prefix="fd-stage1-") as scratch:
                        measure(row, executables[engine], case, Path(scratch), args.timeout)
                except subprocess.TimeoutExpired:
                    row["failure_stage"] = "timeout"
                    row["failure"] = f"engine exceeded {args.timeout}s"
                except (ValueError, KeyError, OSError) as exc:
                    row["failure"] = str(exc)
            report["rows"].append(row)
            comparator.atomic_json(args.out, report)
    report["complete"] = True
    comparator.atomic_json(args.out, report)


if __name__ == "__main__":
    main()
