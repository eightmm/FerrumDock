"""Recompute the frozen paired CPU depth study. Optional raw replay reads local receipts only."""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
from statistics import mean, median
import sys

HERE = Path(__file__).resolve().parent
BENCH = HERE.parents[1]
sys.path.insert(0, str(BENCH))
import compare_engines as ce
from pose_diversity import pose_diversity
from run_external_panel import bootstrap_target_cluster_ci

PANEL = "1e3efe273d3f11529335f95a720cebcac003a24024434ccb36332d29017624cb"
SEEDS = list(range(42, 52))
ARMS = ("mc", "sc")
ENGINES = ("fd-opt00", ce.COOPERATIVE_ENGINE)
CUTOFFS = (1, 3, 9, 10, 20, 50)
FIELDS = ("status", "modes", "hit", "evals", "reps20", "distinct20", "nearest20", "pair20")
HEADER = ["target", "seed"] + [a + "_" + f for a in ARMS for f in FIELDS]


def require(ok, context):
    if not ok:
        raise ValueError(context)


def targets():
    path = BENCH / "panel_v2/manifest.json"
    require(ce.digest(path) == PANEL, "unexpected panel revision")
    dev = {t: case["files"] for t, case in json.loads(path.read_bytes())["targets"].items()
           if case["split"] == "dev"}
    require(len(dev) == 82, "expected 82 development targets")
    return dict(sorted(dev.items()))


def measured(run, row, engine, seed, cfg, binary_hash, geometry):
    receipt = ce.paired_work(run, engine, seed, cfg)
    require(all(row[k] == v for k, v in receipt.items()), "receipt mismatch")
    manifest = json.loads((run / "dock/manifest.json").read_bytes())
    require(manifest["build"]["executable_sha256"] == binary_hash
            and manifest["objective"]["grid_spacing_angstrom"] == 0.375
            and manifest["exit_code"] == row["exit_code"] == 0, "build or execution mismatch")
    names = ["poses.pdbqt", "poses.sdf", "scores.tsv"]
    require([a["path"] for a in manifest["artifacts"]] == names, "artifact inventory")
    for a in manifest["artifacts"]:
        path = run / "dock" / a["path"]
        require(path.stat().st_size == a["bytes"] and ce.digest(path) == a["sha256"], path)
    pose = run / "dock/poses.pdbqt"
    metrics = ce.evaluate_poses(pose, *geometry)
    require(metrics == row["metrics"] and ce.digest(pose) == row["output_sha256"], pose)
    distances = [p["direct_rmsd_angstrom"] for p in metrics["poses"]]
    require(len(distances) == len(manifest["poses"]) == receipt["effort"]["num_modes_written"]
            and 1 <= len(distances) <= cfg.modes and all(math.isfinite(x) for x in distances), pose)
    hit = next((i for i, d in enumerate(distances, 1) if d <= 2.0), 0)
    return ["ok", len(distances), hit, receipt["effort"]["total_evaluations"]]


def recover(reports, inputs, binary_hash):
    """Recreate the TSV from one compare_engines report per target in its original directory."""
    require(len(binary_hash) == 64 and set(binary_hash) <= set("0123456789abcdef"), "binary digest")
    stream = io.StringIO()
    writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
    writer.writerow(HEADER)
    for t, files in targets().items():
        paths, box, template, heavy, reference = ce.load_case(inputs / t)
        require({p.name: ce.digest(p) for p in paths.values()} ==
                {k: v["sha256"] for k, v in files.items()}, t)
        geometry = (template, heavy, reference, *ce.graph_permutations(paths["ligand_manifest"],
                                                                      template, heavy))
        root = reports / t
        data = json.loads((root / "report.json").read_bytes())
        exe = data["settings"]["ferrumdock"]
        cfg = ce.parse_args(["--ferrumdock", exe, "--out", str(root), "--cases", t,
                             "--seeds", *map(str, SEEDS), "--fd-backend", "cpu",
                             "--fd-steric-comparison-cap", "32768", "--fd-local-evals", "128",
                             "--modes", "50", "--timeout", "150"])
        require(data["schema"] == "fd-engine-latency-v1" and data["settings"] == vars(cfg)
                and data["cases"] == {t: {k: ce.digest(p) for k, p in paths.items()}}
                and set(data["engines"]) == set(ENGINES)
                and all(e["sha256"] == binary_hash and e["path"] == exe
                        for e in data["engines"].values()), t)
        require(len(data["runs"]) == 2 * len(SEEDS), t)
        for i, seed in enumerate(SEEDS):
            pair, poses = {}, {}
            order = ENGINES if i % 2 == 0 else ENGINES[::-1]
            for e, row in zip(order, data["runs"][2*i:2*i+2], strict=True):
                run = root / f"{t}-{seed}-0-{e}"
                cmd, poses[e] = ce.commands(e, exe, paths, box, run, seed, cfg)
                require((row["case"], row["seed"], row["repeat"], row["engine"]) == (t, seed, 0, e)
                        and row["artifact_dir"] == str(run) and row["argv"] == cmd, run)
                if row["status"] == "completed":
                    pair[e] = measured(run, row, e, seed, cfg, binary_hash, geometry)
                else:
                    require(row["status"] == "failed" and row.get("error"), run)
                    pair[e] = ["failed", 0, 0, "NA"]
            a, b = (pair[e] for e in ENGINES)
            if min(a[1], b[1]) >= 20:
                d = pose_diversity(*(poses[e] for e in ENGINES), depth=20)
                for values, score in ((a, d["a"]), (b, d["b"])):
                    values.extend([score["representatives"], score["representatives_distinct_from_other"],
                                   score["mean_nearest_neighbor_rmsd"], score["mean_pairwise_rmsd"]])
            else:
                a.extend(["NA"] * 4)
                b.extend(["NA"] * 4)
            writer.writerow([t, seed, *a, *b])
    return stream.getvalue().encode("ascii")


def parse(raw):
    stream = csv.reader(io.StringIO(raw.decode("ascii")), delimiter="\t")
    require(next(stream) == HEADER, "unexpected table header")
    rows = []
    expected = ((t, str(s)) for t in targets() for s in SEEDS)
    for key, cells in zip(expected, stream, strict=True):
        require(tuple(cells[:2]) == key, "unexpected target or seed")
        r = dict(zip(HEADER, cells, strict=True))
        for a in ARMS:
            modes, hit = (int(r[a + "_" + f]) for f in ("modes", "hit"))
            work = r[a + "_evals"]
            if r[a + "_status"] == "failed":
                require(modes == hit == 0 and work == "NA", key)
            else:
                require(r[a + "_status"] == "ok" and 0 <= hit <= modes <= 50 and modes > 0
                        and 1 <= int(work) <= 32768, key)
            r[a + "_modes"], r[a + "_hit"] = modes, hit
        for a in ARMS:
            metrics = [r[a + "_" + f] for f in FIELDS[4:]]
            if min(r["mc_modes"], r["sc_modes"]) < 20:
                require(metrics == ["NA"] * 4, key)
            else:
                reps, distinct, nearest, pair = metrics
                require(1 <= int(reps) <= 20 and 0 <= int(distinct) <= int(reps)
                        and 0 <= float(nearest) <= float(pair) < math.inf, key)
        rows.append(r)
    return rows


def summarize(rows):
    for a in ARMS:
        modes = [r[a + "_modes"] for r in rows]
        work = [int(r[a + "_evals"]) for r in rows if r[a + "_status"] == "ok"]
        print(a, "failures", modes.count(0), "modes min/median/max/sum",
              min(modes), median(modes), max(modes), sum(modes), "known evaluations", sum(work))
    for k in CUTOFFS:
        def hits(r):
            return tuple(int(0 < r[a + "_hit"] <= k) for a in ARMS)

        delta = [b - a for a, b in map(hits, rows)]
        # Every target contributes its full ten-seed cluster, including failures.
        n = len(SEEDS)
        net = [(sum(delta[i:i+n]), n) for i in range(0, len(delta), n)]
        ci = bootstrap_target_cluster_ci(net, n_draws=10000, seed=20261216)
        both = [r for r in rows if min(r["mc_modes"], r["sc_modes"]) >= k]
        totals = [sum(v) for v in zip(*map(hits, rows))]
        full = [sum(v) for v in zip(*map(hits, both))] if both else None
        print("K", k, "hits MC/SC", totals, "of", len(rows), "gains/losses",
              delta.count(1), delta.count(-1), "pp", round(100 * mean(delta), 2), "CI", ci,
              "full depth MC/SC", [sum(r[a + "_modes"] >= k for r in rows) for a in ARMS],
              "paired full depth hits", full, "of", len(both),
              "across", len({r["target"] for r in both}), "targets")
        if k > 9:
            print("First hits after rank nine through", k,
                  [sum(9 < r[a + "_hit"] <= k for r in rows) for a in ARMS])
    matched = [r for r in rows if r["mc_reps20"] != "NA"]
    if matched:
        for field in FIELDS[4:]:
            print(field, "paired means MC/SC",
                  [mean(float(r[a + "_" + field]) for r in matched) for a in ARMS])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recover", nargs=3, metavar=("REPORTS", "TARGETS", "BINARY_SHA256"),
                        help="reconstruct a TSV on stdout from the original local run directories")
    args = parser.parse_args()
    if args.recover:
        reports, inputs, binary_hash = args.recover
        raw = recover(Path(reports).resolve(), Path(inputs).resolve(), binary_hash)
        parse(raw)
        sys.stdout.buffer.write(raw)
        return
    raw = (HERE / "attempts.tsv").read_bytes()
    require((HERE / "SHA256SUMS").read_bytes() ==
            f"{hashlib.sha256(raw).hexdigest()}  attempts.tsv\n".encode("ascii"), "checksum mismatch")
    summarize(parse(raw))


if __name__ == "__main__":
    main()
