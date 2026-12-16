"""Paired direct-score comparisons on the original CPU cooperative development bank."""
import argparse
import csv
import hashlib
import json
import math
import runpy
from pathlib import Path
from statistics import median
import subprocess
import sys
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
# The archive loader adds its own helper directories to sys.path.
_original_path = sys.path[:]
try:
    archive = SimpleNamespace(**runpy.run_path(str(HERE.parent / "steric_colony_cpu_2026-12-16/analyze.py")))
finally:
    sys.path[:] = _original_path

source = archive.source
require = source.require
digest = source.bench.digest
SEARCH_SHA = "1d9af5a30718bd5e535fc63728f50f5e7a8e8d36a150578473545e8636f1f4a5"
DEPTHS = (20, 9, 50)
ARMS = ("vina_inter", "vinardo_inter", "vina_sum", "vinardo_sum")
FIELDS = ("target", "seed", "vina_ns", "vinardo_ns", *(f"{a}_{k}" for k in DEPTHS for a in ARMS))


def scores(lines, expected):
    """Keep each output bound to its input row, including the seed."""
    out = {}
    for line, key in zip(lines, expected, strict=True):
        seed, cid, vi, va, vt, ri, ra, rt = line.split("\t")
        require((seed, int(cid)) == key and key not in out, "wrong score identity")
        vi, va, ri, ra = map(float, (vi, va, ri, ra))
        values = (vi, ri, vi + va, ri + ra)
        times = (int(vt), int(rt))
        require(all(map(math.isfinite, values)) and min(times) > 0, "invalid score or time")
        out[key] = (values, times)
    return out


def orders(poses, values):
    ids = tuple(p.cid for p in poses)
    require(ids and len(set(ids)) == len(ids) and set(ids) == set(values), "wrong pool")
    # Python sort is stable. Exact ties keep the original published order.
    return [tuple(sorted(ids[:k], key=lambda i: values[i][0][arm]))
            for k in DEPTHS for arm in range(len(ARMS))]


def freeze(binary, runs, targets, pins):
    cfg = SimpleNamespace(fd_backend="cpu", fd_chains=16, fd_steps=2048, fd_local_evals=128,
                          modes=max(DEPTHS), fd_steric_comparison_cap=32768)
    frozen = {}
    receipt = hashlib.sha256()
    binary_sha = digest(binary)
    for target, files in source.panel().items():
        directory = targets / target
        for name in ("ligand.fdmol", "receptor.fdmol", "ligand.pdbqt", "receptor.pdbqt", "box.json"):
            require(digest(directory / name) == files[name]["sha256"], "input mismatch")
        box = json.loads((directory / "box.json").read_bytes())
        pool, keys, rows = {}, [], []
        for s in source.SEEDS:
            seed = str(s)
            run = runs / f"{target}-{seed}"
            rc = json.loads((run / "receipt.json").read_bytes())["exit_code"]
            require(type(rc) is int and rc == 0, "missing successful attempt")
            bank = source.selection.read_selection(run, directory / "ligand.pdbqt", s, cfg, exit_code=rc)
            manifest = (run / "dock/manifest.json").read_bytes()
            require(hashlib.sha256(manifest).hexdigest() == bank.manifest_sha256
                    and json.loads(manifest)["build"]["executable_sha256"] == SEARCH_SHA,
                    "different search executable")
            require((source.bank_digest(bank), len(bank.published)) == pins[target, seed], "changed bank")
            poses = archive.colony.freeze(bank, cfg.modes)
            require(len(poses) == len(bank.published), "truncated published pool")
            pool[seed] = bank.serials, poses
            for pose in poses:
                keys.append((seed, pose.cid))
                xyz = (f"{i} {x} {y} {z}" for i, (x, y, z) in zip(bank.serials, pose.points, strict=True))
                rows.append(f"{seed} {pose.cid} " + " ".join(xyz))
        args = [binary, directory, *map(str, box["center"] + box["size"])]
        proc = subprocess.run(args, input="\n".join(rows) + "\n", stdout=subprocess.PIPE,
                              text=True, check=True, timeout=120)
        scored = scores(proc.stdout.splitlines(), keys)
        for seed, (serials, poses) in pool.items():
            values = {p.cid: scored[seed, p.cid] for p in poses}
            ranks = orders(poses, values)
            seal = [target, seed, pins[target, seed], [(i, v[0]) for i, v in values.items()], ranks]
            receipt.update((json.dumps(seal, separators=(",", ":"), allow_nan=False) + "\n").encode())
            times = tuple(sum(v[1][i] for v in values.values()) for i in (0, 1))
            frozen[target, seed] = serials, poses, ranks, times
    require(list(frozen) == list(pins) and digest(binary) == binary_sha, "incomplete or changed run")
    print("scorer", binary_sha, "energies and orders", receipt.hexdigest(), flush=True)
    return frozen


def collect(args, cohort):
    pins = {key: (r["bank_sha256"], int(r["published"])) for key, r in cohort.items()}
    frozen = freeze(args.binary, args.runs, args.targets, pins)
    # The scorer opens prepared inputs in the target directory. Only this
    # label pass reads the reference coordinates, after all orders are sealed.
    table = []
    for t, files in source.panel().items():
        case = source.bench.load_case(args.targets / t)
        source.check_files(case, files)
        for s in source.SEEDS:
            seed = str(s)
            serials, poses, ranks, times = frozen[t, seed]
            require(set(case[-1]) == set(serials), "reference map changed")
            ref = source.selection._coordinates([case[-1][i] for i in serials], len(serials))
            hits = {p.cid for p in poses if source.selection._rmsd(p.points, ref) <= 2.0}
            require(archive.first((p.cid for p in poses), hits) == int(cohort[t, seed]["first_hit"]),
                    "baseline changed")
            table.append((t, seed, *times, *(archive.first(order, hits) for order in ranks)))
    with args.output.open("x", newline="") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow(FIELDS)
        writer.writerows(table)


def checked_rows(path, cohort):
    with path.open(newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        require(reader.fieldnames == list(FIELDS), "wrong columns")
        table = list(reader)
    expected = [(t, str(s)) for t in source.panel() for s in source.SEEDS]
    require([(r["target"], r["seed"]) for r in table] == list(cohort) == expected, "missing or reordered run")
    for row, run in zip(table, cohort.values(), strict=True):
        require(None not in row and None not in row.values()
                and min(int(row[k]) for k in FIELDS[2:4]) > 0, "invalid run")
        require(0 < int(run["published"]) <= max(DEPTHS), "invalid pool size")
        for k in DEPTHS:
            for arm in ARMS:
                rank = int(row[f"{arm}_{k}"])
                require(0 <= rank <= min(k, int(run["published"]))
                        and bool(rank) == (0 < int(run["first_hit"]) <= k), "changed hit set")
    return table


def summarize(path, cohort):
    table = checked_rows(path, cohort)
    sizes = [int(r["published"]) for r in cohort.values()]
    for k in DEPTHS:
        print("depth", k, "complete pools", sum(n >= k for n in sizes), "poses", sum(min(k, n) for n in sizes))
    print("poses", sum(sizes),
          "median ms per whole bank", [median(int(r[k]) for r in table) / 1e6 for k in FIELDS[2:4]])
    for k in DEPTHS:
        for arm in ARMS:
            print(k, arm, [(n, sum(0 < int(r[f"{arm}_{k}"]) <= n for r in table))
                           for n in (1, 3, 9, 20, 50) if n <= k])
    for before, after in (("vina_inter", "vinardo_inter"), ("published", "vina_inter"),
                          ("published", "vinardo_inter")):
        counts = dict.fromkeys((r["target"] for r in table), 0)
        changes = []
        for row, run in zip(table, cohort.values(), strict=True):
            old = run["first_hit"] if before == "published" else row[f"{before}_20"]
            delta = (int(row[f"{after}_20"]) == 1) - (int(old) == 1)
            counts[row["target"]] += delta
            changes.append(delta)
        ci = source.bootstrap_target_cluster_ci([(x, len(source.SEEDS)) for x in counts.values()],
                                                n_draws=10000, seed=20261216)
        print(before, "to", after, "gains/losses", changes.count(1), changes.count(-1),
              "delta pp", round(100 * sum(changes) / len(changes), 2), "95% CI pp", ci,
              "targets W/T/L", [sum((v > 0) - (v < 0) == i for v in counts.values()) for i in (1, 0, -1)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    run = sub.add_parser("run")
    for name in ("binary", "runs", "targets", "output"):
        run.add_argument(name, type=Path)
    sub.add_parser("check")
    args = parser.parse_args()
    cohort = archive.cases()
    if args.action == "run":
        path = args.output
        collect(args, cohort)
    else:
        path = HERE / "ranks.tsv"
        require((HERE / "SHA256SUMS").read_text() == f"{digest(path)}  ranks.tsv\n", "table changed")
    summarize(path, cohort)
