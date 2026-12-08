#!/usr/bin/env python3
"""Audit the 20 paired 1STP runs comparing production pocket allocations."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

from pocket_allocation_replay import geometry, identity, read


SEEDS = range(42, 62)
ARMS = {
    "equal": ("equal", {"decoy_a": 6, "decoy_b": 6, "primary": 6}),
    "primary-weighted": ("primary-weighted:primary", {"decoy_a": 4, "decoy_b": 3, "primary": 11}),
}
FIXED_REQUEST = {
    "schema": "fd-pocket-plan-v1",
    "backend": "cpu",
    "precision": "f64",
    "search": "mc",
    "scoring": "vina",
    "optimizer": "opt00",
    "rng_domain": "fd-pocket-start-v1",
    "starts": 18,
    "mc_steps": 15,
    "local_evals": 128,
    "max_init_attempts": 5,
    "num_modes": 54,
    "cpu_threads": 1,
}
CONTRACT_FIELDS = (
    *FIXED_REQUEST, "pocket_set_sha256", "receptor_manifest_sha256",
    "ligand_manifest_sha256", "receptor_pdbqt_sha256", "ligand_pdbqt_sha256",
    "spacing_angstrom", "feasibility_tolerance_angstrom", "box_penalty_stiffness",
    "rmsd_metric", "rmsd_cutoff_angstrom",
)
RESERVED = {"reserved_starts": 1, "reserved_proposals": 15,
            "reserved_joint_evaluations": 2560, "reserved_direct_rank": 1}
STAGE_COUNTS = ("local_solves", "joint_evaluations", "energy_only_evaluations",
                "other_evaluations", "errors", "rejected_local_solves")
WORK_COUNTS = ("direct_rank_evaluations", "unresolved_evaluations")


def digest(content):
    return hashlib.sha256(content).hexdigest()


def verify_ref(ref, name, content):
    if ref != {"path": name, "sha256": digest(content), "bytes": len(content)}:
        raise ValueError(f"{name} differs from its published artifact reference")


def sum_work(rows):
    totals = Counter({field: 0 for field in WORK_COUNTS})
    stages = {name: Counter({field: 0 for field in STAGE_COUNTS})
              for name in ("initialization", "proposals")}
    for row in rows:
        work = row["work"]
        if any(work[field] != per_start for field, per_start in RESERVED.items()):
            raise ValueError(f"wrong work reservation for {identity(row)}")
        totals.update({field: work[field] for field in WORK_COUNTS})
        for name, stage in stages.items():
            stage.update(work[name])
    return {
        **totals,
        **{name: dict(stage) for name, stage in stages.items()},
        "exact": all(row["work"]["exact"] for row in rows),
    }


def run(directory, seed, arm, exit_code, reference):
    request, quotas = ARMS[arm]
    if type(exit_code) is not int:
        raise ValueError("missing or invalid process exit status")
    result = {"request": {**FIXED_REQUEST, "master_seed": seed, "policy": request},
              "planned_work": {field: 18 * value for field, value in RESERVED.items()},
              "exit_code": exit_code, "status": "missing", "top1": None,
              "observed_terminal_work": None, "terminal_complete": False}
    rows, coordinates, expected = {}, {}, {}
    contract = None
    plan_path = directory / "plan.json"
    if not plan_path.exists():
        if exit_code == 0:
            raise ValueError("successful command has no plan")
        return result, contract, expected, rows, coordinates

    plan_bytes = plan_path.read_bytes()
    plan = json.loads(plan_bytes)
    if any(plan[field] != value for field, value in FIXED_REQUEST.items()):
        raise ValueError("fixed production request changed")
    allocation = {"policy": arm, "primary_pocket_id": "primary" if arm == "primary-weighted" else None}
    if (plan["master_seed"] != seed or plan["policy"] != arm
            or plan["start_allocation"] != allocation):
        raise ValueError("wrong seed or allocation request")
    pockets = {p["pocket_id"]: p for p in plan["pockets"]}
    if len(pockets) != len(plan["pockets"]) or {
        pid: p["starts"] for pid, p in pockets.items()
    } != quotas:
        raise ValueError("unexpected resolved quotas")
    for pid, p in pockets.items():
        for field, per_start in RESERVED.items():
            if field != "reserved_starts" and p[field] != p["starts"] * per_start:
                raise ValueError(f"wrong plan reservation for {pid}")
        if len(p["seeds"]) != p["starts"]:
            raise ValueError(f"wrong seed count for {pid}")
        expected.update({(pid, i): value for i, value in enumerate(p["seeds"])})
    contract = {field: plan[field] for field in CONTRACT_FIELDS}
    contract["pockets"] = {pid: {field: p[field] for field in ("grid_sha256", "center", "size")}
                           for pid, p in pockets.items()}
    result.update(status="unpublished", plan_sha256=digest(plan_bytes), quotas=quotas)

    manifest_path = directory / "manifest.json"
    manifest = read(manifest_path) if manifest_path.exists() else None
    ledger_path = directory / "work-ledger.jsonl"
    ledger_bytes = ledger_path.read_bytes() if ledger_path.exists() else b""
    result["ledger_sha256"] = digest(ledger_bytes) if ledger_path.exists() else None
    # A killed process may leave its last ledger line only partly written.
    lines = ledger_bytes.splitlines()
    if lines and not ledger_bytes.endswith(b"\n") and manifest is None:
        result["truncated_ledger_tail"] = True
        lines.pop()
    dispatched = set()
    for line in lines:
        row = json.loads(line)
        event = row["event"]
        if event in ("dispatch", "terminal"):
            key = identity(row)
            if row["attempt"] != 1 or key not in expected or row["seed"] != expected[key]:
                raise ValueError(f"mismatched {event} receipt {key}")
            if key in rows or (event == "dispatch" and key in dispatched):
                raise ValueError(f"duplicate or out-of-order {event} receipt {key}")
            if event == "dispatch":
                dispatched.add(key)
            else:
                rows[key] = row

    work = sum_work(rows.values())
    result.update(terminal_complete=rows.keys() == expected.keys(), terminals=len(rows),
                  dispatched_starts=len(dispatched), dispatches_without_terminal=len(dispatched - rows.keys()),
                  terminal_statuses=dict(Counter(row["status"] for row in rows.values())),
                  observed_terminal_work=work)
    if manifest is None:
        if exit_code == 0:
            raise ValueError("successful command has no manifest")
        return result, contract, expected, rows, coordinates

    verify_ref(manifest["plan"], "plan.json", plan_bytes)
    verify_ref(manifest["work_ledger"], "work-ledger.jsonl", ledger_bytes)
    if (manifest["schema"] != "fd-dock-pockets-v1" or manifest["start_allocation"] != allocation
            or manifest["cpu_threads"] != 1
            or manifest["ranking"] != "raw_direct_inter_plus_intra_kcal_mol"):
        raise ValueError("unexpected rank contract")
    status = manifest["status"]
    if status not in ("success", "incomplete", "no_feasible_pose") or (
        (exit_code == 0) != (status == "success")
    ):
        raise ValueError("manifest and process completion disagree")
    if result["terminal_complete"]:
        for field, value in (work | result["planned_work"]).items():
            if manifest["work"][field] != value:
                raise ValueError(f"terminal ledger disagrees with manifest work for {field}")
    elif status != "incomplete":
        raise ValueError("complete manifest has missing terminal work")

    result.update(status=status, manifest_sha256=digest(manifest_path.read_bytes()),
                  artifact_errors=manifest["artifact_errors"], exported_modes=len(manifest["poses"]))
    ranks = {}
    for pose in manifest["poses"]:
        terminal = rows.get(identity(pose))
        if not terminal or terminal["status"] != "candidate" or any(
            pose[field] != terminal[field] for field in ("candidate_id", "seed", "common_score")
        ):
            raise ValueError("exported pose conflicts with its terminal receipt")
        if pose["rank"] in ranks:
            raise ValueError("duplicate pose rank")
        artifact = pose["artifact"]
        name = f"pose-{pose['rank']:06d}.pdbqt"
        if artifact["path"] != name or (directory / name).stat().st_size != artifact["bytes"]:
            raise ValueError("exported artifact path or size differs from the pose reference")
        ranks[pose["rank"]] = pose

    coordinates = geometry(directory, manifest, reference)
    if 1 in ranks:
        first = ranks[1]
        best = min(
            (row for row in rows.values() if row["status"] == "candidate"),
            key=lambda row: (row["common_score"], math.copysign(1, row["common_score"]), identity(row)),
        )
        if identity(first) != identity(best):
            raise ValueError("exported rank one differs from the best terminal score")
        points = coordinates[identity(first)]
        rmsd = math.sqrt(math.fsum(math.dist(a, b) ** 2
                                  for a, b in zip(points, reference.values())) / len(points))
        if not math.isfinite(rmsd):
            raise ValueError("invalid pose coordinates")
        result["top1"] = {field: first[field] for field in
                          ("pocket_id", "start_ordinal", "candidate_id", "common_score")}
        result["top1"].update(direct_rmsd_angstrom=rmsd, hit=rmsd <= 2.0)
    elif status == "success":
        raise ValueError("successful run has no published rank one")
    return result, contract, expected, rows, coordinates


def panel(directory, crystal):
    crystal_bytes = crystal.read_bytes()
    atoms = json.loads(crystal_bytes)
    reference = {a["serial"]: a["coords"] for a in atoms}
    if not reference or len(reference) != len(atoms) or any(
        len(coords) != 3 or not all(map(math.isfinite, coords)) for coords in reference.values()
    ):
        raise ValueError("invalid crystal heavy-atom map")
    inputs = read(directory / "environment.json")["inputs"]
    crystal_sha = digest(crystal_bytes)
    if crystal_sha != inputs["crystal_ligand_heavy.json"]["sha256"]:
        raise ValueError("crystal map differs from the job's frozen input")
    runs = read(directory / "runs.json")
    if set(runs) != set(map(str, SEEDS)) or any(set(arms) != ARMS.keys() for arms in runs.values()):
        raise ValueError("job receipt must declare both outcomes for all 20 planned seeds")

    pairs = []
    contract = None
    for seed in SEEDS:
        arms, expected, rows, coords = {}, {}, {}, {}
        for arm in ARMS:
            exit_code = runs[str(seed)][arm]
            try:
                arms[arm], observed, expected[arm], rows[arm], coords[arm] = run(
                    directory / f"{seed}-{arm}", seed, arm, exit_code, reference)
                if observed is not None:
                    if contract is not None and observed != contract:
                        raise ValueError("fixed request, frozen inputs or grids differ")
                    contract = observed
            except (OSError, ValueError, KeyError) as error:
                raise ValueError(f"seed {seed}, {arm}: {error}") from error
        a, b = ARMS
        shared_plans = expected[a].keys() & expected[b].keys()
        shared_rows = rows[a].keys() & rows[b].keys()
        shared_exported = coords[a].keys() & coords[b].keys()
        if (any(expected[a][k] != expected[b][k] for k in shared_plans)
                or any(coords[a][k] != coords[b][k] for k in shared_exported)):
            raise ValueError(f"seed {seed}: shared start RNG or geometry differs")
        mismatches = sorted(key for key in shared_rows if rows[a][key] != rows[b][key])
        if mismatches and all(arms[arm]["status"] == "success" for arm in ARMS):
            raise ValueError(f"seed {seed}: shared terminal receipts differ")
        if expected[a] and expected[b] and len(shared_plans) != 13:
            raise ValueError(f"seed {seed}: wrong overlap in planned starts")
        pairs.append({"seed": seed, **arms, "matched_planned_seeds": len(shared_plans),
                      "matched_terminal_receipts": len(shared_rows) - len(mismatches),
                      "differing_shared_terminal_identities": mismatches,
                      "matched_exported_coordinates": len(shared_exported)})
    if contract is not None:
        input_fields = {"pocket_set_sha256": "1stp_sites.txt",
                        "receptor_manifest_sha256": "receptor.fdmol",
                        "ligand_manifest_sha256": "ligand.fdmol",
                        "receptor_pdbqt_sha256": "receptor.pdbqt",
                        "ligand_pdbqt_sha256": "ligand.pdbqt"}
        for field, name in input_fields.items():
            if contract[field] != inputs[name]["sha256"]:
                raise ValueError(f"plans differ from the job's frozen input {name}")
    return {"crystal_sha256": crystal_sha, "fixed_contract": contract, "pairs": pairs}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("crystal", type=Path)
    args = parser.parse_args()
    print(json.dumps(panel(args.output, args.crystal), indent=2, allow_nan=False))
