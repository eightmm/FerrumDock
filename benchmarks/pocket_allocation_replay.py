#!/usr/bin/env python3
"""Compare fixed pocket allocations on identical start trajectories for one seed."""
import argparse
import hashlib
from collections import Counter
import json
import math
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def identity(row):
    return row["pocket_id"], row["start_ordinal"]


def load_run(directory, width):
    manifest = read(directory / "manifest.json")
    plan = read(directory / "plan.json")
    if manifest["ranking"] != "raw_direct_inter_plus_intra_kcal_mol":
        raise ValueError("unexpected pocket ranking contract")
    expected = {
        (pocket["pocket_id"], i): seed
        for pocket in plan["pockets"]
        for i, seed in enumerate(pocket["seeds"])
    }
    if set(expected) != {
        (p, i) for p in ("primary", "decoy_a", "decoy_b") for i in range(width)
    }:
        raise ValueError("unexpected pocket IDs or number of starts")
    rows = {}
    for line in (directory / "work-ledger.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["event"] == "terminal":
            key = identity(row)
            if key not in expected or key in rows or row["seed"] != expected[key]:
                raise ValueError(f"duplicate or mismatched terminal receipt {key}")
            rows[key] = row
    if rows.keys() != expected.keys():
        raise ValueError("missing terminal receipts")
    # Compare the scientific request while allowing allocation and output size to vary.
    fields = ("schema", "pocket_set_sha256", "receptor_manifest_sha256",
              "ligand_manifest_sha256", "receptor_pdbqt_sha256", "ligand_pdbqt_sha256",
              "backend", "precision", "search", "scoring", "optimizer", "policy",
              "rng_domain", "master_seed", "mc_steps", "local_evals", "max_init_attempts",
              "spacing_angstrom", "feasibility_tolerance_angstrom", "box_penalty_stiffness",
              "rmsd_metric", "rmsd_cutoff_angstrom")
    contract = {field: plan[field] for field in fields}
    contract["grids"] = {p["pocket_id"]: p["grid_sha256"] for p in plan["pockets"]}
    for pose in manifest["poses"]:
        key = identity(pose)
        receipt = rows.get(key)
        if (not receipt or receipt["status"] != "candidate"
                or any(pose[k] != receipt[k] for k in ("candidate_id", "seed"))):
            raise ValueError(f"exported pose disagrees with terminal identity {key}")
    return manifest, rows, contract


def geometry(directory, manifest, reference):
    result = {}
    for pose in manifest["poses"]:
        key = identity(pose)
        if key in result:
            raise ValueError(f"duplicate exported pose identity {key}")
        coords = {}
        artifact = pose["artifact"]
        content = (directory / artifact["path"]).read_bytes()
        if hashlib.sha256(content).hexdigest() != artifact["sha256"]:
            raise ValueError("pose artifact checksum mismatch")
        lines = content.decode().splitlines()
        remark = "REMARK FERRUMDOCK POCKET_ID="
        tags = [line.split()[2:5] for line in lines if line.startswith(remark)]
        expected = [f"POCKET_ID={key[0]}", f"START_ORDINAL={key[1]}",
                    f"POCKET_CANDIDATE={pose['candidate_id']}"]
        if tags != [expected]:
            raise ValueError(f"PDBQT candidate identity disagrees with manifest for {key}")
        for line in lines:
            if line.startswith(("ATOM  ", "HETATM")):
                serial = int(line[6:11])
                if serial in coords:
                    raise ValueError("duplicate pose serial")
                coords[serial] = tuple(float(line[i:i+8]) for i in (30, 38, 46))
        missing = sorted(reference.keys() - coords.keys())
        if missing:
            raise ValueError(f"pose {key} missing crystal heavy-atom serials {missing}")
        result[key] = tuple(coords[serial] for serial in reference)
    return result


def summarize(rows, distances):
    candidates = [r for r in rows if r["status"] == "candidate"]
    def winner(score):
        if not candidates:
            return None
        first = min(candidates, key=lambda r: (r[score], identity(r)))
        return dict(pocket=first["pocket_id"], ordinal=first["start_ordinal"],
                    score=first[score], direct_rmsd_A=distances.get(identity(first)))
    work = [r["work"] for r in rows]
    observed = [distances[identity(r)] for r in candidates if identity(r) in distances]
    return dict(
        statuses=dict(Counter(r["status"] for r in rows)), starts=len(rows),
        reserved_search_evals=sum(w["reserved_joint_evaluations"] for w in work),
        init_joint=sum(w["initialization"]["joint_evaluations"] for w in work),
        proposal_joint=sum(w["proposals"]["joint_evaluations"] for w in work),
        direct_rank_evals=sum(w["direct_rank_evaluations"] for w in work),
        exact_work=all(w["exact"] for w in work),
        unresolved_evals=sum(w["unresolved_evaluations"] for w in work),
        primary_candidates=sum(r["pocket_id"] == "primary" for r in candidates),
        either_run_exported_geometry_count=len(observed),
        best_either_run_exported_direct_rmsd_A=min(observed, default=None),
        common_direct=winner("common_score"), grid_objective=winner("grid_search_objective"),
        grid_reported=winner("grid_reported_score"),
    )


def replay(mp6, mp18, crystal):
    short, prefix, short_contract = load_run(mp6, 6)
    long, full, long_contract = load_run(mp18, 18)
    if short_contract != long_contract:
        raise ValueError("scientific requests or grids differ")
    if any(row != full[key] for key, row in prefix.items()):
        raise ValueError("shared terminal receipts differ")
    reference = {r["serial"]: r["coords"] for r in crystal}
    if not reference or len(reference) != len(crystal):
        raise ValueError("empty or duplicated crystal atom map")
    coords = geometry(mp18, long, reference)
    shared_exported = 0
    for key, points in geometry(mp6, short, reference).items():
        shared_exported += key in coords
        if key in coords and points != coords[key]:
            raise ValueError("shared artifact geometry differs")
        coords[key] = points
    distances = {key: math.sqrt(sum(math.dist(a, b) ** 2
                                     for a, b in zip(points, reference.values())) / len(points))
                 for key, points in coords.items()}
    return dict(run_status=[short["status"], long["status"]], matched_receipts=len(prefix),
                shared_exported_coordinates=shared_exported, master_seed=short_contract["master_seed"],
                pools={name: summarize(rows, distances) for name, rows in (
                    ("primary6", [r for (p, _), r in prefix.items() if p == "primary"]),
                    ("primary18", [r for (p, _), r in full.items() if p == "primary"]),
                    ("multipocket3x6", list(prefix.values())),
                )})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("mp6", "mp18", "crystal"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(replay(args.mp6, args.mp18, read(args.crystal)), indent=2))
