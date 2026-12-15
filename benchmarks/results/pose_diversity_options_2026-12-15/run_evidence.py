#!/usr/bin/env python3
"""Run paired FerrumDock pose-selection evidence on one bound logical CPU."""
import argparse
import csv
import hashlib
from itertools import combinations
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import time

ROOT = Path(__file__).resolve().parents[3]
FIXTURES = Path("fixtures/pdb_complexes")
BASE_REVISION = "761f06c6ef203da81cf04cc45f2d68e98c883fbd"
ARTIFACTS = ("poses.pdbqt", "poses.sdf", "scores.tsv")
ARMS = {
    "default": (2.0, None, ()),
    "cutoff1": (1.0, None, ("--rmsd-cutoff", "1")),
    "cutoff3": (3.0, None, ("--rmsd-cutoff", "3")),
    "window1": (2.0, 1.0, ("--energy-window", "1")),
    "window3": (2.0, 3.0, ("--energy-window", "3")),
    "window6": (2.0, 6.0, ("--energy-window", "6")),
}
SEED, MC_STEPS, LOCAL_EVALS, MODES = 42, 16, 128, 16
ATTEMPT_TIMEOUT = 25


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fixture_receipts(fixtures):
    expected = read_json(ROOT / FIXTURES / "manifest.json")["complexes"]
    receipts = {}
    for fixture in fixtures:
        receipts[fixture] = {}
        for name in ("box.json", "ligand.fdmol", "ligand.pdbqt", "receptor.fdmol", "receptor.pdbqt"):
            path = ROOT / FIXTURES / fixture / name
            receipt = {"sha256": digest(path), "bytes": path.stat().st_size}
            require(receipt == expected[fixture]["files"][name], f"fixture mismatch: {fixture}/{name}")
            receipts[fixture][name] = receipt
    return receipts


def minimum_exported_rmsd(path, pose_count):
    models = []
    for line in path.read_text().splitlines():
        if line.startswith("MODEL "):
            models.append({})
        elif line.startswith(("ATOM  ", "HETATM")) and line.split()[-1] not in {"H", "HD", "HS"}:
            require(models, "PDBQT atom before its model")
            serial = int(line[6:11])
            require(serial not in models[-1], "duplicate PDBQT atom serial")
            models[-1][serial] = tuple(float(line[start:start + 8]) for start in (30, 38, 46))
    require(len(models) == pose_count and models[0], "PDBQT model or heavy-atom count mismatch")
    require(all(model.keys() == models[0].keys() for model in models), "PDBQT heavy-atom identity mismatch")
    return min(
        (math.sqrt(sum(math.dist(a[key], b[key]) ** 2 for key in a) / len(a))
         for a, b in combinations(models, 2)),
        default=None,
    )


def run_attempt(args, binary_role, fixture, exhaustiveness, arm, binary_hashes):
    cutoff, window, flags = ARMS[arm]
    stem = f"{binary_role}-{fixture}-e{exhaustiveness}-{arm}"
    result = args.output / stem
    source = FIXTURES / fixture
    command = [
        str(getattr(args, binary_role)), "dock",
        "--receptor", str(source / "receptor.fdmol"),
        "--ligand", str(source / "ligand.fdmol"),
        "--box-json", str(source / "box.json"), "--backend", args.backend,
        "--scoring", "vina", "--optimizer", "opt00", "--search-strategy", "mc",
        "--rmsd-metric", "direct", "--refine-direct", "none", "--init-sampler", "random",
        "--spacing", "0.375",
        "--mc-steps", str(MC_STEPS), "--local-evals", str(LOCAL_EVALS),
        "--num-modes", str(MODES), "--seed", str(SEED), "--cpu-threads", "1",
        "--exhaustiveness", str(exhaustiveness),
        "--out-dir", str(result.relative_to(ROOT)), *flags,
    ]
    if args.backend == "cuda":
        command.append("--resident-mc")

    row = {
        "id": stem, "build": binary_role, "fixture": fixture,
        "exhaustiveness": exhaustiveness, "arm": arm, "status": "failed",
        "command": [binary_role, *command[1:]], "exit_code": None,
    }
    manifest = None
    started = time.monotonic()
    try:
        with (args.output / f"{stem}.stdout").open("wb") as out, (
            args.output / f"{stem}.stderr"
        ).open("wb") as err:
            row["exit_code"] = subprocess.run(
                command, cwd=ROOT, stdout=out, stderr=err, timeout=ATTEMPT_TIMEOUT,
                check=False,
            ).returncode
        manifest_path = result / "manifest.json"
        if manifest_path.is_file():
            manifest = read_json(manifest_path)
            row["manifest_status"] = manifest["status"]
            row["manifest_sha256"] = digest(manifest_path)
        require(row["exit_code"] == 0, f"dock exited {row['exit_code']}")
        require(manifest is not None and manifest["status"] == "completed", "run did not complete")
        config = manifest["configuration"]
        expected_config = {
            "seed": SEED, "backend": args.backend, "optimizer": "opt00",
            "search_strategy": "mc-chains@1", "search_execution": "resident-mc" if args.backend == "cuda" else "host-mc",
            "mc_steps_per_chain": MC_STEPS, "local_max_evaluations": LOCAL_EVALS,
            "num_modes": MODES, "exhaustiveness": exhaustiveness, "rmsd_metric": "direct",
        }
        if args.backend == "cpu":
            expected_config["cpu_threads"] = 1
        for key, value in expected_config.items():
            require(config[key] == value, f"{key}: expected {value!r}, got {config[key]!r}")

        objective = manifest["objective"]
        require(objective["scoring_profile"] == "vina" and objective["grid_spacing_angstrom"] == 0.375,
                "scoring profile or grid spacing mismatch")
        if args.backend == "cuda":
            require("RTX 5070 Ti" in manifest["cuda_execution"]["device_name"],
                    "expected an allocated RTX 5070 Ti")
        else:
            require(manifest["cuda_execution"] is None, "CPU run unexpectedly used CUDA")
        build = manifest["build"]
        require(build["executable_sha256"] == binary_hashes[binary_role], "wrong running executable")
        require(build["profile"] == "release" and build["rustc_release"] == "1.100.1", "wrong build profile or Rust release")
        if binary_role == "baseline":
            require(build["source_revision"] == BASE_REVISION and build["source_dirty"] is False,
                    f"baseline must be an exact clean build of {BASE_REVISION}")

        effort = manifest["effort"]
        expected_selection = {
            "rmsd_cutoff_angstrom": cutoff, "energy_window_kcal_mol": window,
            "energy_basis": "search_objective",
        }
        require(config["rmsd_cutoff_angstrom"] == cutoff, "configuration cutoff differs")
        if arm != "default":
            require(config["pose_selection"] == expected_selection, "configuration selection differs")
            require(effort["pose_selection"] == expected_selection, "effort selection differs")
        else:
            require("pose_selection" not in config and "pose_selection" not in effort,
                    "default manifest differs from legacy serialization")

        poses = manifest["poses"]
        require(0 < len(poses) == effort["num_modes_written"] <= MODES, "pose count mismatch")
        require(effort["chains_requested"] == effort["chains_completed"] == exhaustiveness, "chain count mismatch")
        requested = exhaustiveness * MC_STEPS
        require(effort["mc_proposals_requested"] == effort["mc_proposals_completed"] == requested,
                "proposal count mismatch")
        require(0 < effort["total_evaluations"] <= (requested + exhaustiveness) * LOCAL_EVALS,
                "evaluations outside per-solve budget")
        scores = [pose["reported_score"] for pose in poses]
        energies = [pose["search_objective"] for pose in poses]
        require(all(math.isfinite(value) for value in scores + energies), "nonfinite score/energy")
        require(energies == sorted(energies), "search energies not sorted")
        require([pose["rank"] for pose in poses] == list(range(1, len(poses) + 1)), "rank mismatch")
        # Manifest energy and RMSD values are separately rounded to six decimals.
        spread = round(max(energies) - min(energies), 6)
        require(window is None or spread <= window + 0.000001, "returned search energy outside window")
        require(all(pose["rmsd_from_best"] + 0.000001 >= cutoff for pose in poses[1:]),
                "pose RMSD from best below cutoff")

        artifacts = {art["name"]: art for art in manifest["artifacts"]}
        require(set(artifacts) == set(ARTIFACTS), "unexpected output artifact list")
        for name, artifact in artifacts.items():
            path = result / name
            require(
                artifact["path"] == name and artifact["sha256"] == digest(path)
                and artifact["bytes"] == path.stat().st_size,
                f"output artifact mismatch: {name}",
            )

        minimum_rmsd = minimum_exported_rmsd(result / "poses.pdbqt", len(poses))
        # Each PDBQT coordinate has a maximum rounding error of 0.0005 Å.
        # Two coordinates can differ by 0.001 Å per axis from their original difference.
        require(minimum_rmsd is None or minimum_rmsd + 0.001733 >= cutoff,
                "exported PDBQT heavy-atom RMSD below cutoff")
        with (result / "scores.tsv").open() as stream:
            score_rows = list(csv.DictReader(stream, delimiter="\t"))
        require(len(score_rows) == len(poses), "scores.tsv pose count mismatch")

        row.update(
            status="completed", build_receipt=build,
            selection=expected_selection, selection_explicit=bool(flags),
            effort=effort, pose_count=len(poses), best_reported_score=scores[0],
            reported_score_spread=round(max(scores) - min(scores), 6),
            best_search_objective=energies[0], search_objective_spread=spread,
            minimum_exported_rmsd_angstrom=minimum_rmsd,
            poses=poses, artifact_sha256={name: artifacts[name]["sha256"] for name in ARTIFACTS},
            cuda_execution=scientific_cuda(manifest["cuda_execution"]),
        )
    except subprocess.TimeoutExpired:
        row.update(status="timeout", error=f"dock exceeded {ATTEMPT_TIMEOUT} seconds")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        row["error"] = str(exc)
    row["elapsed_sec"] = round(time.monotonic() - started, 3)
    return row, manifest


def scientific_cuda(cuda):
    if cuda is None:
        return None
    timings = {"grid_upload_ms", "grid_kernel_ms", "grid_validate_dtoh_ms", "htod_ms", "kernel_ms", "dtoh_ms"}
    return {key: value for key, value in cuda.items() if key not in timings}


def scientific_manifest(manifest):
    result = {key: value for key, value in manifest.items() if key not in {"timing_ms", "build"}}
    result["cuda_execution"] = scientific_cuda(manifest["cuda_execution"])
    return result


def search_effort(row):
    return {key: value for key, value in row["effort"].items() if key not in {"num_modes_written", "pose_selection"}}


def check_pair(attempts):
    baseline, baseline_manifest = attempts["baseline"]
    default, default_manifest = attempts["default"]
    completed = all(row["status"] == "completed" for row, _ in attempts.values())
    if not completed:
        return {"all_completed": False}, False

    left = scientific_manifest(baseline_manifest)
    right = scientific_manifest(default_manifest)
    different_sections = sorted(
        key for key in left.keys() | right.keys()
        if key not in left or key not in right or left[key] != right[key]
    )
    build_keys = ("rustc_release", "rustc_commit_hash", "rustc_vv_sha256", "target", "profile", "numeric_flags_sha256")
    matched_build_parameters = all(baseline_manifest["build"][key] == default_manifest["build"][key] for key in build_keys)
    effort_matches = {
        arm: search_effort(row) == search_effort(default)
        for arm, (row, _) in attempts.items()
    }
    checks = {
        "all_completed": True,
        "different_scientific_manifest_sections_for_default": different_sections,
        "default_byte_identical_artifacts": baseline["artifact_sha256"] == default["artifact_sha256"],
        "matched_build_parameters": matched_build_parameters,
        "fixed_search_effort": effort_matches,
        "changed_selected_poses": {
            arm: row["poses"] != default["poses"] for arm, (row, _) in attempts.items() if arm in ARMS and arm != "default"
        },
    }
    ok = not different_sections and checks["default_byte_identical_artifacts"] and matched_build_parameters
    return checks, ok and all(effort_matches.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("cpu", "cuda"))
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.candidate = args.candidate.resolve(strict=True)
    args.baseline = args.baseline.resolve(strict=True)
    require(args.output.is_relative_to(ROOT / "target"), "output must be under the ignored target directory")
    require(args.baseline != args.candidate, "provide separate baseline and candidate executables")
    affinity = sorted(os.sched_getaffinity(0))
    require(len(affinity) == 1, f"expected one bound logical CPU, got {affinity}")
    os.umask(0o077)
    args.output.mkdir(parents=True, exist_ok=False)

    fixtures = ("10gs", "1hsg", "1stp", "3ptb") if args.backend == "cpu" else ("10gs", "3ptb")
    budgets = (8, 32) if args.backend == "cpu" else (32,)
    binary_hashes = {role: digest(getattr(args, role)) for role in ("baseline", "candidate")}
    os.environ["OMP_NUM_THREADS"] = "1"
    if args.backend == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    else:
        cache = args.output / "cuda-cache"
        cache.mkdir()
        os.environ["CUDA_CACHE_PATH"] = str(cache)
    cpu_models = sorted({
        line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
        if line.startswith("model name")
    })
    write_json(args.output / "environment.json", {
        "backend": args.backend, "binary_sha256": binary_hashes, "fixtures": fixture_receipts(fixtures),
        "cpu_affinity": affinity, "cpu_models": cpu_models, "node": platform.node(),
        "python": platform.python_version(), "protocol_sha256": digest(Path(__file__)),
        "baseline_revision": BASE_REVISION, "cuda_visible_devices": os.getenv("CUDA_VISIBLE_DEVICES"),
        "slurm_job_id": os.getenv("SLURM_JOB_ID"), "max_attempt_seconds": ATTEMPT_TIMEOUT,
        "seed": SEED, "mc_steps": MC_STEPS, "local_evals": LOCAL_EVALS, "num_modes": MODES,
    })

    checks = {}
    ok = True
    with (args.output / "runs.jsonl").open("w", buffering=1) as stream:
        for fixture in fixtures:
            for exhaustiveness in budgets:
                attempts = {}
                for arm in ("baseline", *ARMS):
                    role = "baseline" if arm == "baseline" else "candidate"
                    row, manifest = run_attempt(
                        args, role, fixture, exhaustiveness,
                        "default" if arm == "baseline" else arm, binary_hashes,
                    )
                    stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
                    print(f"{row['id']} {row['status']}", flush=True)
                    attempts[arm] = row, manifest
                pair, pair_ok = check_pair(attempts)
                checks[f"{fixture}-e{exhaustiveness}"] = pair
                ok = ok and pair_ok
    if args.backend == "cuda":
        visible_effects = {
            control: any(
                any(changed and arm.startswith(control) for arm, changed in pair.get("changed_selected_poses", {}).items())
                for pair in checks.values()
            )
            for control in ("cutoff", "window")
        }
        checks["visible_effects"] = visible_effects
        ok = ok and all(visible_effects.values())
    write_json(args.output / "checks.json", {"passed": ok, "checks": checks})
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
