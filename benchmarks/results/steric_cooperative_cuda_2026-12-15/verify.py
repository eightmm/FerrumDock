"""Check the published development tables and recompute paired effect estimates."""
import csv
import hashlib
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

HERE = Path(__file__).resolve().parent
BENCH = HERE.parents[1]

DRAWS = 10_000
SEED = 20261209


def checked(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"unexpected content in {path.name}")
    return data.decode("utf-8")


def read(name, digest):
    return list(csv.DictReader(checked(HERE / name, digest).splitlines(), delimiter="\t"))


def interval(groups, estimate, *, hit_rates=False):
    rng = random.Random(SEED)
    n = len(groups)

    # The original hit-rate estimator sampled integer indices with randrange.
    # Other endpoints used choices, which consumes a different RNG stream.
    def sample():
        if hit_rates:
            return [groups[rng.randrange(n)] for _ in range(n)]
        return rng.choices(groups, k=n)

    draws = sorted(estimate(sample()) for _ in range(DRAWS))
    return estimate(groups), draws[int(0.025 * (DRAWS - 1))], draws[int(0.975 * (DRAWS - 1))]


def main():
    panel = json.loads(checked(BENCH / "panel_v2/manifest.json",
                               "1e3efe273d3f11529335f95a720cebcac003a24024434ccb36332d29017624cb"))
    targets = {t: m for t, m in panel["targets"].items() if m["split"] == "dev"}
    rows = read("by_target.tsv",
                "a18633a9ad315c400e99a2a3b9e0a719f23c1b438d9f083fff67e0ae1aa74b73")
    diversity = read("diversity.tsv",
                     "303d8e51a7543611648ab784f4c6446e10f5299c407bde50968a45a54eb32ab2")
    groups = defaultdict(list)
    for row in rows:
        target = row.pop("target")
        for key, value in row.items():
            if key.startswith("replay_") and value == "NA":
                row[key] = None
            else:
                row[key] = float(value) if key.endswith("_A") else int(value)
        groups[target].append(row)
    if groups.keys() != targets.keys() or [r["target"] for r in diversity] != list(groups):
        raise ValueError("target mismatch")
    stages = ("initialization", "mutation", "fresh_restart",
              "checkpoint_promotion", "terminal_promotion")
    for d in diversity:
        pairs = groups[d["target"]]
        complete = sum(r["mc_modes"] == r["sc_modes"] == 9 for r in pairs)
        if int(d["paired_seeds"]) != complete or [r["seed"] for r in pairs] != list(range(42, 52)):
            raise ValueError("seed mismatch")
        for r in pairs:
            replay = targets[d["target"]]["origin"] == "panel_v1"
            if any((v is not None) != replay for k, v in r.items() if k.startswith("replay_")):
                raise ValueError("unqualified replay")
            if replay and not 0 < r["replay_sc_batches"] <= r["sc_batches"]:
                raise ValueError("hard solve batch mismatch")
            charges = sum(r[f"sc_{stage}_evals"] for stage in stages)
            if charges != r["sc_evals"]:
                raise ValueError("incorrect cooperative accounting")
            for a in ("mc", "sc"):
                hit, modes = r[a + "_hit"], r[a + "_modes"]
                if not (0 <= hit <= modes <= 9 and 0 < r[a + "_evals"] <= 32768):
                    raise ValueError("invalid rank or effort")
                first, best = r[a + "_top1_A"], r[a + "_best_A"]
                if first == 2 or best == 2:
                    raise ValueError("need unrounded RMSD at threshold")
                if not (math.isfinite(first) and 0 <= best <= first):
                    raise ValueError("invalid RMSD")
                if (hit == 1) != (first <= 2) or bool(hit) != (best <= 2):
                    raise ValueError("inconsistent direct RMSD")

    all_rows = [r for pairs in groups.values() for r in pairs]
    print(len(targets), "targets,", len(all_rows), "pairs")
    print("pose RMSDs", sum(r["mc_modes"] + r["sc_modes"] for r in all_rows))
    print("SC stage evaluations", {s: sum(r[f"sc_{s}_evals"] for r in all_rows) for s in stages})
    for k in (1, 3, 9):
        by_target = [[int(0 < r["sc_hit"] <= k) - int(0 < r["mc_hit"] <= k) for r in pairs]
                     for pairs in groups.values()]
        delta = [v for t in by_target for v in t]
        net = [sum(t) for t in by_target]
        # All targets have exactly ten seeds, including in each resample.
        _, low, high = interval(net, lambda t: sum(t) / len(delta), hit_rates=True)
        ci = round(low * 100, 2), round(high * 100, 2)
        print("target wins/ties/losses", sum(n > 0 for n in net), net.count(0), sum(n < 0 for n in net))
        print("Top", k, "gains/losses, pp, CI", delta.count(1), delta.count(-1), mean(delta) * 100, ci)
        for cohort in (True, False, None):
            subset = [r for t in groups if cohort is None or (targets[t]["origin"] == "panel_v1") == cohort
                      for r in groups[t]]
            print(len(subset), "pairs, hits", [sum(0 < r[a + "_hit"] <= k for r in subset) for a in ("mc", "sc")])

    replayed = [p for p in groups.values() if p[0]["replay_sc_batches"] is not None]
    for a in ("mc", "sc"):
        print(a, "evaluations, failed solves, proposals, solves",
              [sum(r[f"{a}_{key}"] for r in all_rows)
               for key in ("evals", "failed_solves", "proposals", "solves")])
        print("median Top-1 / best RMSD (A)",
              [median(r[f"{a}_{key}_A"] for r in all_rows) for key in ("top1", "best")])
        wall = sorted(r[a + "_wall_us"] for r in all_rows)
        print("median, p95 wall and median search, grid (us)",
              median(wall), wall[math.ceil(.95 * len(wall)) - 1],
              median(r[a + "_search_us"] for r in all_rows), median(r[a + "_grid_us"] for r in all_rows))
        deltas = [[r[f"replay_{a}_wall_us"] - r[f"{a}_wall_us"] for r in p] for p in replayed]
        print("validated subset, median paired change (us), CI",
              interval(deltas, lambda g: median(v for t in g for v in t)))
        print("median original / replay wall (us)",
              [median(r[prefix + a + "_wall_us"] for p in replayed for r in p)
               for prefix in ("", "replay_")])
    print("median batches", [median(r[k] for r in all_rows if r["replay_sc_batches"] is not None)
                             for k in ("sc_batches", "replay_sc_batches")])
    for key in ("checkpoint_attempts", "checkpoint_qualified", "terminal_attempts",
                "terminal_qualified", "bank", "fresh"):
        print(key, sum(r["sc_" + key] for r in all_rows))
    print(sum(int(d["paired_seeds"]) for d in diversity), "pairs at depth nine")
    for key in ("mean_nearest_neighbor_rmsd", "mean_pairwise_rmsd",
                "representatives", "representatives_distinct_from_other"):
        x, y = [[float(d[a + "_" + key]) for d in diversity] for a in ("mc", "sc")]
        delta = [b - a for a, b in zip(x, y)]
        print(key, mean(x), mean(y), "change, CI", interval(delta, mean))


if __name__ == "__main__":
    main()
