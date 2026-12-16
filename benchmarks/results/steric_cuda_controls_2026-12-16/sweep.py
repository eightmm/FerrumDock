"""Screen budget choices on the development split using compare_engines."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
import os
import platform
from pathlib import Path
from statistics import median
import sys

BENCH = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BENCH))
import compare_engines as ce
import pose_diversity as diversity
from screen_scaling import physical_devices
from run_external_panel import bootstrap_target_cluster_ci

PANEL = BENCH / "panel_v2" / "manifest.json"
PIN = "1e3efe273d3f11529335f95a720cebcac003a24024434ccb36332d29017624cb"
SEEDS = (42, 43)
MODES = 50
TIMEOUT = 150
CAPS = (16384, 32768, 65536)
CELLS = [(mode, cap) for cap in CAPS for mode in ("mc", "serial", "batch")] + [("mc", 131072)]
DEPTHS = (1, 3, 5, 9, 10, 20, 50)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def pilot():
    require(ce.digest(PANEL) == PIN, "changed development manifest")
    cases = json.loads(PANEL.read_bytes())["targets"]
    groups = defaultdict(list)
    for target, spec in cases.items():
        if spec["split"] == "dev":
            groups[spec["ligand"]["torsion_stratum"]].append((spec["seeded_rank"], target))
    selected = sorted(target for group in groups.values() for _, target in sorted(group)[:2])
    require(len(selected) == 8 and len(groups) == 4, "incomplete development strata")
    return {t: cases[t] for t in selected}


def order(index, seed):
    # Give each condition the complementary position on a target's other seed.
    offset = (3 * index) % len(CELLS)
    cells = CELLS[offset:] + CELLS[:offset]
    return cells if seed == SEEDS[0] else cells[::-1]


def launches(cases):
    for index, target in enumerate(cases):
        for seed in SEEDS:
            for mode, cap in order(index, seed):
                yield target, seed, mode, cap


def config(exe, out, device, mode, cap):
    flags = ["--ferrumdock", str(exe), "--out", str(out), "--fd-backend", "cuda",
             "--fd-device-ordinal", str(device), "--fd-steric-comparison-cap", str(cap),
             "--modes", str(MODES), "--timeout", str(TIMEOUT)]
    if mode == "serial":
        flags.append("--fd-serial-promotion")
    return ce.parse_args(flags)


def load_inputs(targets, target, spec):
    case = ce.load_case(targets / target)
    pins = {k: v["sha256"] for k, v in spec["files"].items()}
    require({p.name: ce.digest(p) for p in case[0].values()} == pins, f"changed input {target}")
    return case


def grid_times(row):
    """Preserve the signed difference between wall time and the measured subintervals."""
    times = row["cuda_execution"]
    measured = {k: times[k] for k in ("grid_kernel_ms", "grid_upload_ms", "grid_validate_dtoh_ms")}
    wall = row["timing_ms"]["grid_build_ms"]
    require(all(type(v) in (int, float) and v >= 0 and math.isfinite(v)
                for v in (wall, *measured.values())), "invalid grid times")
    difference = wall - math.fsum(measured.values())
    return dict(measured, grid_ms=wall, grid_unattributed_ms=difference)


def validate_output(row, case, binary_hash, modes):
    """Bind input, artifact and executed build before accepting the measured result."""
    paths, box, _, heavy, _ = case
    run = Path(row["artifact_dir"]) / "dock"
    raw = (run / "manifest.json").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == row["manifest_sha256"], "changed receipt")
    data = ce.paired_json(raw)
    require(data["build"]["executable_sha256"] == binary_hash, "binary drift")
    for name in ("ligand", "receptor"):
        require(data["inputs"][name]["fdmol_sha256"] == ce.digest(paths[name + "_manifest"]),
                f"unexpected {name}")
    for field in ("center", "size"):
        executed = data["box"][field + "_angstrom"]
        require(len(executed) == 3 and len(box[field]) == 3
                and all(abs(a - b) <= 5.01e-7 for a, b in zip(executed, box[field])),
                "box changed beyond the six-decimal receipt precision")
    conf, counts = data["configuration"], data["effort"]
    require(conf["rmsd_metric"] == "direct" and conf["rmsd_cutoff_angstrom"] == 2.0
            and counts["chains_requested"] == 16 and counts["energy_only_evaluations"] == 0,
            "unexpected ranking or effort")
    require(counts["total_local_solves"] == counts["failed_local_solves"]
            + counts["truncated_local_solves"] + counts["converged_local_solves"],
            "incomplete solve accounting")
    receipt = row["steric_cooperative"]
    if receipt:
        require(receipt["slot_lambdas_repeating"] == [1.0, 0.8, 0.6, 0.4]
                and receipt["promotion_reserve"] == row["cap"] * 15 // 100
                and receipt["bank_capacity"] == 16 and receipt["bank_cutoff_angstrom"] == 2.0,
                "unexpected cooperative recipe")
    geometry = data["pose_geometry"]
    require(type(geometry["poses_valid"]) is int and type(geometry["poses_checked"]) is int and
            0 <= geometry["poses_valid"] <= geometry["poses_checked"], "invalid pose counts")
    row["geometry"] = geometry
    if row["status"] != "completed":
        return
    grid_times(row)
    n = len(row["metrics"]["poses"])
    require(1 <= n <= modes and counts["num_modes_written"] == n
            and row["geometry"]["poses_checked"] == n, "inconsistent pose counts")
    outputs = {}
    for name in ("poses.pdbqt", "poses.sdf", "scores.tsv"):
        digest = ce.digest(run / name)
        require([a["sha256"] for a in data["artifacts"] if a["name"] == name] == [digest],
                f"invalid artifact digest {name}")
        outputs[name] = digest
    require(outputs["poses.pdbqt"] == row["output_sha256"], "stale output")
    row["outputs"] = outputs
    # Identity at all ranks was checked by ce.evaluate_poses.
    poses = diversity._heavy_poses(run / "poses.pdbqt", n)
    row["diversity"] = (diversity._arm(poses, [], heavy, 2.0) if n > 1 else
                        {"representatives": 1})
    row["diversity"].pop("representatives_distinct_from_other", None)


def selected_device(ordinal):
    info, = physical_devices(1, first_ordinal=ordinal, details=True)
    return info


def collect(exe, targets, device, out):
    # CUDA manifests omit the CPU worker budget. Each child instead
    # inherits the same single allowed logical CPU for host work.
    allowed = os.sched_getaffinity(0)
    host = {min(allowed)}
    try:
        os.sched_setaffinity(0, host)
        collect_pinned(exe, targets, device, out, host)
    finally:
        os.sched_setaffinity(0, allowed)


def collect_pinned(exe, targets, device, out, host):
    cohort = pilot()
    binary = ce.executable(exe)
    binary_hash = ce.digest(binary)
    cases = {t: load_inputs(targets, t, spec) for t, spec in cohort.items()}
    # Preflight all inputs and flags before launching the first process.
    configs = {(mode, cap): config(binary, out, device, mode, cap) for mode, cap in CELLS}
    assigned = selected_device(device)
    out.mkdir(parents=True, exist_ok=False)
    ce.atomic_json(out / "plan.json", {"panel_sha256": PIN, "binary_sha256": binary_hash,
                                     "targets": list(cases), "device_ordinal": device,
                                     "cells": CELLS, "seeds": SEEDS, "modes": MODES,
                                     "timeout": TIMEOUT, "device": assigned,
                                     "platform": platform.platform(),
                                     "cpu_affinity": sorted(os.sched_getaffinity(0)),
                                     "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")})
    expected = None
    with (out / "attempts.jsonl").open("x") as stream:
        for target, seed, mode, cap in launches(cases):
            case = cases[target]
            paths, box, template, heavy, reference = case
            # Only direct RMSD is an endpoint. Do not enumerate graph permutations.
            cfg = configs[mode, cap]
            engine = "fd-opt00" if mode == "mc" else ce.COOPERATIVE_ENGINE
            run = out / f"{target}-{seed}-{mode}-{cap}"
            require(os.sched_getaffinity(0) == host, "host CPU affinity changed")
            row = ce.run_one(engine, binary, paths, box, template, heavy, reference,
                             [heavy], False, run, seed, cfg)
            row.update(target=target, mode=mode, cap=cap)
            if "manifest_sha256" in row:
                try:
                    validate_output(row, case, binary_hash, cfg.modes)
                except (OSError, ValueError, KeyError, TypeError, OverflowError) as exc:
                    row.update(status="failed", receipt_error=str(exc))
            if "cuda_execution" in row and expected is None:
                expected = (assigned["name"], assigned["driver_version"],
                            tuple(assigned["compute_capability"]),
                            row["cuda_execution"]["ptx_sha256"])
            expected = ce.check_panel_device(row, expected)
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            stream.flush()
    require(selected_device(device) == assigned, "CUDA device identity changed during the panel")

def first_hit(row):
    if row["status"] != "completed":
        return None
    return next((p["rank"] for p in row["metrics"]["poses"] if p["direct_rmsd_angstrom"] <= 2), None)


def success(row, depth):
    rank = first_hit(row)
    return rank is not None and rank <= depth


def quantile(values, fraction):
    return sorted(values)[math.ceil(fraction * len(values)) - 1] if values else None


def stratified(rows, cases):
    # Report small strata as counts. Keep each target and both of its seeds.
    groups = defaultdict(list)
    for row in rows:
        ligand = cases[row["target"]]["ligand"]
        size = ligand["heavy_atoms"]
        for group in (row["target"], "torsions:" + ligand["torsion_stratum"],
                      "atoms:" + ("1-19" if size < 20 else "20-29" if size < 30 else "30+")):
            groups[group].append(row)
    return {key: dict(attempts=len(group), top1=sum(success(r, 1) for r in group),
                      top9=sum(success(r, 9) for r in group)) for key, group in groups.items()}


def summarize_arm(rows, modes=MODES):
    completed = [r for r in rows if r["status"] == "completed"]
    walls = [r["process_wall_seconds"] for r in rows if "process_wall_seconds" in r]
    valid = len(completed) == len(rows) == len(walls)
    result = dict(attempts=len(rows), failures=len(rows) - len(completed),
                  hits={k: sum(success(r, k) for r in rows) for k in DEPTHS},
                  returned=sum(len(r["metrics"]["poses"]) for r in completed),
                  valid_poses=sum(r["geometry"]["poses_valid"] for r in completed),
                  missing_work=sum("effort" not in r for r in rows),
                  spent=sum(r["effort"]["total_evaluations"] for r in rows if "effort" in r))
    result["missing"] = modes * len(rows) - result["returned"]
    solved = [r["process_wall_seconds"] for r in completed if success(r, 1)]
    result["successful_top1_median_s"] = median(solved) if solved else None
    for name in ("top1_direct", "best_direct"):
        result[name] = median(r["metrics"][name] for r in completed) if completed else None
    for name in ("mean_pairwise_rmsd", "mean_nearest_neighbor_rmsd", "representatives"):
        values = [r["diversity"][name] for r in completed if name in r["diversity"]]
        result[name] = {"n": len(values), "mean": sum(values) / len(values) if values else None}
    if valid:
        require(all(type(w) in (int, float) and math.isfinite(w) and w > 0 for w in walls),
                "invalid latency")
        grids = [grid_times(row) for row in rows]
        result.update({k: median(g[k] for g in grids) for k in grids[0]})
        result.update(wall_s=median(walls), p95_s=quantile(walls, 0.95), p99_s=quantile(walls, 0.99),
                      search_ms=median(r["timing_ms"]["search_ms"] for r in rows),
                      cold_per_s=len(walls) / sum(walls), hits_per_hour=3600 * result["hits"][1] / sum(walls))
    return result


def paired(left, right):
    require(len(left) == len(right) > 0, "unequal arm sizes")
    gains = losses = 0
    targets = defaultdict(list)
    for a, b in zip(left, right, strict=True):
        require((a["target"], a["seed"]) == (b["target"], b["seed"]), "unpaired rows")
        delta = int(success(b, 1)) - int(success(a, 1))
        targets[a["target"]].append(delta)
        gains += delta > 0
        losses += delta < 0
    clusters = [(sum(ds), len(ds)) for ds in targets.values()]
    return dict(gains=gains, losses=losses, delta_pp=100 * (gains - losses) / len(left),
                target_wtl=[sum((v > 0) - (v < 0) == sign for v, _ in clusters) for sign in (1, 0, -1)],
                ci95_pp=bootstrap_target_cluster_ci(clusters, n_draws=10000, seed=20261216))


def batching_parity(a, b):
    if any(row["status"] != "completed" for row in (a, b)):
        return False
    def science(row):
        policy = row["steric_cooperative"]
        return (row["target"], row["seed"], row["cap"], row["outputs"], row["effort"],
                {k: v for k, v in policy.items() if k != "resident_epochs"})
    return science(a) == science(b)


def used_grouped_promotion(row):
    if row["status"] != "completed":
        return False
    policy = row["steric_cooperative"]
    solves = policy["checkpoint_promotions_attempted"] + policy["terminal_promotions_attempted"]
    groups = policy["resident_epochs"]["hard_solve_batches"] - policy["fresh_restarts_attempted"]
    return 0 < groups < solves <= 16 * groups


def compare(table):
    # Missing rows invalidate the measurement. A recorded failure counts as a miss.
    cases = pilot()
    keys = [(t, s) for t in cases for s in SEEDS]
    require(set(table) == set(CELLS), "wrong cells")
    for rows in table.values():
        require([(r["target"], r["seed"]) for r in rows] == keys, "incomplete or reordered panel")
    stats = {k: dict(summarize_arm(v), strata=stratified(v, cases)) for k, v in table.items()}
    mismatch = {cap: [(a["target"], a["seed"])
                      for a, b in zip(table["serial", cap], table["batch", cap], strict=True)
                      if not batching_parity(a, b)] for cap in CAPS}
    grouped = {cap: sum(map(used_grouped_promotion, table["batch", cap])) for cap in CAPS}
    report = {"cells": {f"{mode}-{cap}": v for (mode, cap), v in stats.items()},
              "attempts_with_grouped_promotion": grouped,
              "primary": paired(table["mc", 32768], table["batch", 32768]),
              "serial_batch_disagreement_or_failure": mismatch}
    if any(mismatch.values()) or any(r["failures"] for r in stats.values()):
        report["comparison_blocked"] = "failed attempts or serial and batched execution differ"
        return report
    if not all(grouped.values()):
        report["comparison_blocked"] = "no observed grouping at one or more evaluation caps"
        return report
    def dominates(x, y):
        weak = x["wall_s"] <= y["wall_s"] and x["hits"][1] >= y["hits"][1]
        return weak and (x["wall_s"], x["hits"][1]) != (y["wall_s"], y["hits"][1])
    report["pareto_top1_wall"] = [k for k, r in stats.items()
                                  if not any(dominates(o, r) for o in stats.values())]
    for cap in CAPS:
        wall = stats["batch", cap]["wall_s"]
        independent = min((*CAPS, 131072), key=lambda b: abs(stats["mc", b]["wall_s"] - wall))
        error = abs(stats["mc", independent]["wall_s"] - wall) / wall
        report[f"nearest_mc_for_batch_{cap}"] = dict(
            cap=independent, relative_gap=error,
            paired_top1=paired(table["mc", independent], table["batch", cap]) if error <= 0.10 else None)
    return report


def summarize(out):
    with (out / "attempts.jsonl").open() as stream:
        table = defaultdict(list)
        first = None
        for planned, line in zip(launches(pilot()), stream, strict=True):
            row = ce.paired_json(line)
            require(row["status"] in {"failed", "completed"}, "unknown terminal state")
            identity = ("target", "seed", "mode", "cap")
            require(tuple(row[k] for k in identity) == planned, "unexpected launch order")
            if first is None:
                first = {k: row[k] for k in (*identity, "status", "process_wall_seconds") if k in row}
                if first["status"] == "completed":
                    first.update(grid_times(row))
            table[row["mode"], row["cap"]].append(row)
    result = compare(table)
    result["first_launch"] = first
    ce.atomic_json(out / "summary.json", result)
    print(json.dumps(result, allow_nan=False))
    return 3 if "comparison_blocked" in result else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ferrumdock", required=True)
    parser.add_argument("--targets", required=True, type=Path)
    parser.add_argument("--device", required=True, type=int, help="assigned visible device ordinal")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    dest = args.out.resolve()
    collect(args.ferrumdock, args.targets.resolve(), args.device, dest)
    raise SystemExit(summarize(dest))
