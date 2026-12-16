"""Evaluate ranking alone on the fixed CPU development archive."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median
import sys
import time
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
BENCH = HERE.parents[1]
CAPTURE = HERE.parent / "steric_selection_cpu_2026-12-16"
sys.path[:0] = [str(BENCH), str(CAPTURE)]
import steric_colony as colony
import replay as source

check = source.require
selection = source.selection
digest = source.bench.digest
PIN = "72d72a7d23d7763343cf36682bdddc24d5bcfa1c2d419b75fca1a71c2cf2814c"
# Temperature stays at 1.0. Only one factor changes per secondary comparison.
ARMS = {"roots20": (20, True, 2.0), "uniform20": (20, False, 2.0),
        "narrow20": (20, True, 1.0), "wide20": (20, True, 4.0),
        "roots9": (9, True, 2.0), "roots50": (50, True, 2.0)}
FIELDS = ("target", "seed", "arm", "first_hit", "winner_rank", "elapsed_ns")


def cases():
    path = CAPTURE / "attempts.tsv"
    check(digest(path) == PIN, "unrecognized archive")
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    keys = [(t, str(s)) for t in source.panel() for s in source.SEEDS]
    check([(r["target"], r["seed"]) for r in rows] == keys and all(
        r["status"] == "ok" for r in rows), "requires the complete frozen cohort")
    return dict(zip(keys, rows, strict=True))


def freeze_runs(runs, targets, cohort):
    cfg = SimpleNamespace(fd_backend="cpu", fd_chains=16, fd_steps=2048, fd_local_evals=128,
                          modes=50, fd_steric_comparison_cap=32768)
    frozen = {}
    # All inputs and all policies must validate before the label pass starts.
    for (target, seed), expected in cohort.items():
        run = runs / f"{target}-{seed}"
        rc = json.loads((run / "receipt.json").read_bytes())["exit_code"]
        check(type(rc) is int and rc == 0, "nonzero return")
        bank = selection.read_selection(run, targets / target / "ligand.pdbqt",
                                        int(seed), cfg, exit_code=rc)
        check(source.bank_digest(bank) == expected["bank_sha256"]
              and len(bank.published) == int(expected["published"]), "bank mismatch")
        results = {}
        for name, (k, balanced, sigma) in ARMS.items():
            start = time.process_time_ns()
            ranks = colony.rank(bank, k, balanced=balanced, sigma=sigma)
            elapsed = time.process_time_ns() - start
            order = tuple(cid for cid, _ in ranks)
            check(sorted(order) == sorted(bank.published[:k]), "candidate substitution")
            results[name] = (order, elapsed)
        points = {cid: bank.candidates[cid]["heavy_coords"] for cid in bank.published}
        frozen[target, seed] = (bank.serials, bank.published, points, results)
    return frozen


def first(order, hits):
    return next((i for i, cid in enumerate(order, 1) if cid in hits), 0)


def collect(runs, targets, output, cohort):
    frozen = freeze_runs(runs, targets, cohort)
    dataset = source.panel()
    table = []
    for target, files in dataset.items():
        case = source.bench.load_case(targets / target)
        source.check_files(case, files)
        reference = case[-1]
        for s in source.SEEDS:
            seed = str(s)
            serials, published, points, results = frozen[target, seed]
            check(set(reference) == set(serials), "wrong reference map")
            ref = selection._coordinates([reference[i] for i in serials], len(serials))
            hits = {cid for cid, pose in points.items() if selection._rmsd(pose, ref) <= 2.0}
            check(first(published, hits) == int(cohort[target, seed]["first_hit"]),
                  "baseline rank changed")
            for arm, (order, elapsed) in results.items():
                table.append((target, seed, arm, first(order, hits),
                              published.index(order[0]) + 1, elapsed))
    with output.open("x", newline="") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow(FIELDS)
        writer.writerows(table)


def summarize(path, cohort):
    with path.open(newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        check(reader.fieldnames == list(FIELDS), "invalid columns")
        rows = list(reader)
    check(all(None not in r and None not in r.values() for r in rows), "incomplete rank row")
    check([(r["target"], r["seed"], r["arm"]) for r in rows]
          == [(t, s, a) for t, s in cohort for a in ARMS], "incomplete or reordered panel")
    for arm, (k, _, _) in ARMS.items():
        target_counts = {t: 0 for t in source.panel()}
        pairs, elapsed, changes = [], [], 0
        for r in rows:
            if r["arm"] != arm:
                continue
            old = cohort[r["target"], r["seed"]]
            n = min(int(old["published"]), k)
            baseline, ranked, winner, ns = (int(old["first_hit"]), int(r["first_hit"]),
                                            int(r["winner_rank"]), int(r["elapsed_ns"]))
            check(0 <= ranked <= n and 1 <= winner <= n and ns > 0
                  and bool(ranked) == (0 < baseline <= k)
                  and (winner != baseline or ranked == 1)
                  and (winner != 1 or (baseline == 1) == (ranked == 1)),
                  "invalid ranked receipt")
            target_counts[r["target"]] += (ranked == 1) - (baseline == 1)
            pairs.append((baseline, ranked))
            elapsed.append(ns)
            changes += winner != 1
        deltas = list(target_counts.values())
        interval = source.bootstrap_target_cluster_ci(
            [(n, len(source.SEEDS)) for n in deltas], n_draws=10000, seed=20261216)
        print(arm, "hits", [(sum(0 < a <= d for a, b in pairs),
                            sum(0 < b <= d for a, b in pairs)) for d in (1, 3, 9, 20, 50) if d <= k],
              "gains", sum(a != 1 and b == 1 for a, b in pairs),
              "losses", sum(a == 1 and b != 1 for a, b in pairs),
              "delta pp", round(100 * sum(deltas) / len(pairs), 2), interval,
              "targets", sum(n > 0 for n in deltas), deltas.count(0), sum(n < 0 for n in deltas),
              "changes", changes, "median us", median(elapsed) / 1000)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("check")
    run = sub.add_parser("run")
    for name in ("runs", "targets", "output"):
        run.add_argument(name, type=Path)
    args = parser.parse_args()
    cohort = cases()
    if args.action == "run":
        path = args.output
        collect(args.runs, args.targets, path, cohort)
    else:
        path = HERE / "ranks.tsv"
        check((HERE / "SHA256SUMS").read_text() == f"{digest(path)}  ranks.tsv\n", "table changed")
    summarize(path, cohort)
