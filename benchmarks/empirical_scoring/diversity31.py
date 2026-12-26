"""Q31 exploratory replay of Q24 G1 pool20, using NumPy and SciPy.

Run with PB2_ROOT and a new OUTDIR. Q25 typed residue/ligand-role contacts
are proximity heuristics. Only the evaluation pass reads frozen symmetry
RMSD labels. No docking, adaptive search, or PoseBusters validation.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from scipy.spatial import cKDTree

from contacts25 import atoms, fingerprint, jaccard
from frozen24 import EXCLUDED, TERMS, features, read, require, sha


THRESHOLDS = (0.50, 0.75)
POLICIES = ("G1", *(f"jaccard_{t:.2f}" for t in THRESHOLDS))
BASELINE = (851, 1117, 1268, 1323)


def select(fingerprints, threshold):
    """Return zero-based G1 ranks and backfill count, with the prefix locked.

    Admit a pose when its similarity to every retained pose is <= threshold.
    Empty sets supply no evidence of diversity. Defer them and use stable
    G1 backfill if the strict pass cannot fill all nine slots.
    """
    require(len(fingerprints) == 20, "expected 20 fingerprints")
    selected = [0, 1, 2]
    deferred = []
    for rank in range(3, 20):
        fp = fingerprints[rank]
        if fp and all(jaccard(fp, fingerprints[i]) <= threshold for i in selected):
            selected.append(rank)
            if len(selected) == 9:
                break
        else:
            deferred.append(rank)
    shortfall = 9 - len(selected)
    return selected + deferred[:shortfall], shortfall


def roster(pool, z):
    seal = read(pool / "sealed.json")
    require(seal["width"] == 20 and sha(pool / "sealed.json") == str(z["seal_sha"]),
            "pool20 seal mismatch")
    rows = sorted(seal["rows"], key=lambda r: (r["target"], r["seed"]))
    targets = sorted({r["target"] for r in rows})
    keys = [(r["target"], r["seed"]) for r in rows]
    require(len(targets) == 308 and EXCLUDED.issubset(targets)
            and keys == [(t, s) for t in targets for s in range(42, 47)]
            and len({r["task"] for r in rows}) == len(rows)
            and keys == list(zip(z["targets"], z["seeds"])), "PB2 roster mismatch")
    require(z["terms"].tolist() == TERMS and z["ids"].shape == (1540, 20)
            and z["x"].shape == (1540, 20, len(TERMS)), "Q24 feature schema")
    return rows


def prepared(entry):
    path = Path(entry["fdmol_path"])
    require(sha(path) == entry["fdmol_sha256"]
            and sha(path.with_suffix(".pdbqt")) == entry["pdbqt_sha256"],
            f"prepared input drift: {path}")
    # Q25 also checks the sidecar's PDBQT digest and removes H/HD.
    return atoms(path)


def poses(pool, row, x, ids):
    task = row["task"]
    root = pool / str(row["part"]) / "tasks" / task
    manifest, dump = root / "manifest.json", root / "empirical_pool.json"
    require(not row["effort_mismatch"] and row["prior_sdf_equal"]
            and sha(manifest) == row["manifest_sha"] and sha(dump) == row["pool_sha"],
            f"seal drift: {task}")
    m, p = read(manifest), read(dump)
    require(m["status"] == "completed" and m["configuration"]["seed"] == row["seed"]
            and p["pose_ranking"] == "empirical-core-v1" and not p["pb_clash_polish"]
            and p["pre_rmsd_cutoff"] == 2, f"policy drift: {task}")
    cs = p["candidates"]
    require(len(cs) == 20 and all(c["feasible"] and not c["polished"]
                                  and c["pool_index"] == i for i, c in enumerate(cs)),
            f"candidate eligibility: {task}")
    raw, order = features(cs)
    require(np.array_equal(raw, x) and (ids >= 0).all() and len(set(ids)) == 20
            and [c["candidate_id"] for c in cs] == ids.tolist(), f"frozen pool drift: {task}")
    require(ids[order[:9]].tolist() == [pose["candidate_id"] for pose in m["poses"]],
            f"G1 ID order mismatch: {task}")
    xyz = np.asarray([c["heavy_coords"] for c in cs], dtype=float)
    serials = p["heavy_serials"]
    require(xyz.shape == (20, len(serials), 3) and np.isfinite(xyz).all()
            and len(set(serials)) == len(serials), f"heavy coordinates: {task}")
    return m["inputs"], serials, xyz[order], order


def fingerprints(xyz, serials, ligand, receptor, tree):
    require(set(serials) == set(ligand), "ligand heavy serial mismatch")
    lig = [ligand[s] for s in serials]
    return [fingerprint(pose, lig, receptor, tree)[0] for pose in xyz]


def predict(pool, rows, x, ids):
    orders, picks, fills, empty = [], [], [], []
    for i, row in enumerate(rows):
        inputs, serials, xyz, order = poses(pool, row, x[i], ids[i])
        if i % 5 == 0:
            target_inputs = inputs
            receptor = list(prepared(inputs["receptor"]).values())
            ligand = prepared(inputs["ligand"])
            tree = cKDTree([atom[-1] for atom in receptor])
        require(inputs == target_inputs, f"prepared input drift: {row['task']}")
        fps = fingerprints(xyz, serials, ligand, receptor, tree)
        choices = [(list(range(9)), 0)] + [select(fps, t) for t in THRESHOLDS]
        orders.append(order)
        picks.append([ranks for ranks, _ in choices])
        fills.append([count for _, count in choices])
        empty.append(sum(not fp for fp in fps))
    return np.array(orders), np.array(picks), np.array(fills), np.array(empty)


def evaluate(targets, rmsd, orders, picks):
    excluded = np.isin(targets, list(EXCLUDED))
    require(rmsd.shape == orders.shape and np.isposinf(rmsd[excluded]).all()
            and np.isfinite(rmsd[~excluded]).all() and (rmsd >= 0).all(),
            "invalid Q24 RMSD labels")
    hit = np.take_along_axis(rmsd, orders, axis=1) <= 2
    counts = tuple(int(hit[:, :k].any(axis=1).sum()) for k in (1, 3, 9, 20))
    require(counts == BASELINE, f"G1 baseline mismatch: {counts}")
    require(np.array_equal(picks[:, 0], np.broadcast_to(np.arange(9), picks[:, 0].shape))
            and (picks[:, :, :3] == np.arange(3)).all()
            and (np.diff(np.sort(picks, axis=2), axis=2) > 0).all()
            and (picks >= 0).all() and (picks < 20).all(), "invalid selections")
    successes = np.take_along_axis(hit[:, None, :], picks, axis=2).any(axis=2)
    return hit, successes, excluded


def paired(control, selected, covered):
    gains = ~control & selected
    losses = control & ~selected
    return dict(g1_top9=int(control.sum()), top9=int(selected.sum()),
                gains=int(gains.sum()), losses=int(losses.sum()),
                delta=int(gains.sum() - losses.sum()),
                covered_misses=int((covered & ~selected).sum()))


def write_csv(path, rows):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def report(out, rows, ids, orders, picks, fills, empty, hit, successes, excluded):
    ranked_ids = np.take_along_axis(ids, orders, axis=1)
    covered = hit.any(axis=1)
    control = successes[:, 0]
    trials, targets, policies = [], [], {}
    for j, policy in enumerate(POLICIES):
        selected = successes[:, j]
        changed = (picks[:, j] >= 9).any(axis=1)
        policies[policy] = dict(**paired(control, selected, covered),
                                changed_slots=int(changed.sum()),
                                backfilled_slots=int((fills[:, j] > 0).sum()),
                                backfilled_poses=int(fills[:, j].sum()))
        for start in range(0, len(rows), 5):
            group = slice(start, start + 5)
            targets.append(dict(target=rows[start]["target"], policy=policy,
                                excluded=int(excluded[start]), covered=int(covered[group].sum()),
                                **paired(control[group], selected[group], covered[group])))
        for i, row in enumerate(rows):
            ranks = picks[i, j]
            trials.append(dict(target=row["target"], seed=row["seed"], policy=policy,
                               excluded=int(excluded[i]), covered=int(covered[i]),
                               g1_top9=int(control[i]), top9=int(selected[i]),
                               delta=int(selected[i]) - int(control[i]),
                               empty_fingerprints=int(empty[i]), backfill=int(fills[i, j]),
                               g1_ranks=" ".join(map(str, ranks + 1)),
                               candidate_ids=" ".join(map(str, ranked_ids[i, ranks]))))
    write_csv(out / "trials.csv", trials)
    write_csv(out / "targets.csv", targets)
    return dict(slots=len(rows), excluded_slots=int(excluded.sum()),
                g1_top1=BASELINE[0], g1_top3=BASELINE[1], g1_top9=BASELINE[2],
                verified_g1_ids=9 * len(rows), coverage20=int(covered.sum()),
                max_possible_gains=int((covered & ~control).sum()),
                max_possible_losses=int((control & ~hit[:, :3].any(axis=1)).sum()),
                uncovered_labeled_slots=int((~covered & ~excluded).sum()),
                empty_fingerprints=int(empty.sum()), policies=policies)


def main(pb2_root, outdir):
    q = pb2_root / "quality24"
    pool, data = q / "pool20", q / "x20.npz"
    outdir.mkdir()
    with np.load(data, allow_pickle=False) as z:
        rows = roster(pool, z)
        ids = z["ids"]
        orders, picks, fills, empty = predict(pool, rows, z["x"], ids)
        hit, successes, excluded = evaluate(z["targets"], z["rmsd"], orders, picks)
    summary = report(outdir, rows, ids, orders, picks, fills, empty, hit, successes, excluded)
    summary.update(experiment="exploratory frozen Q24 replay; symmetry RMSD <= 2 A only",
                   data_sha256=sha(data), seal_sha256=sha(pool / "sealed.json"))
    result = json.dumps(summary, indent=2)
    (outdir / "summary.json").write_text(result + "\n")
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pb2_root", type=Path, metavar="PB2_ROOT")
    parser.add_argument("outdir", type=Path, metavar="OUTDIR")
    main(**vars(parser.parse_args()))
