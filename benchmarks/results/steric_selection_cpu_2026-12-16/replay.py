"""Measure CPU cooperative selection losses on the pinned development panel."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
BENCH = HERE.parents[1]
sys.path.insert(0, str(BENCH))
import steric_selection as selection
from run_external_panel import bootstrap_target_cluster_ci

bench = selection.bench
PANEL = BENCH / "panel_v2/manifest.json"
SEEDS = range(42, 52)
GROUPS = ("eligible", "published", "suppressed", "unvisited")
FIELDS = ("target", "seed", "status", "evaluations", *GROUPS,
          *(f"{k}_hits" for k in GROUPS), "first_hit", "exported_hit", "bank_sha256")


def require(ok, label):
    if not ok:
        raise ValueError(label)


def panel():
    raw = PANEL.read_bytes()
    require(hashlib.sha256(raw).hexdigest() ==
            "1e3efe273d3f11529335f95a720cebcac003a24024434ccb36332d29017624cb", PANEL)
    cases = json.loads(raw)["targets"]
    targets = {t: cases[t]["files"] for t in sorted(cases) if cases[t]["split"] == "dev"}
    require(len(targets) == 82, "wrong development panel")
    return targets


def bank_digest(replay):
    # Keep coordinates and ancestry tied to the same candidate without including any labels.
    frozen = [replay.ligand_sha256, replay.serials,
              [replay.candidates[cid] for cid in sorted(replay.candidates)]]
    return hashlib.sha256(json.dumps(frozen, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def check_files(case, files):
    paths = case[0]
    require({p.name: bench.digest(p) for p in paths.values()}
            == {name: meta["sha256"] for name, meta in files.items()}, "panel input mismatch")


def analyze(run, case, cfg, seed, binary_hash, exit_code):
    paths, _, template, heavy, reference = case
    replay = selection.read_selection(run, paths["ligand"], seed, cfg, exit_code=exit_code)
    dock = run / "dock"
    raw = (dock / "manifest.json").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == replay.manifest_sha256, "manifest changed")
    man = json.loads(raw)
    require(man["build"]["executable_sha256"] == binary_hash and man["exit_code"] == 0
            and man["objective"]["grid_spacing_angstrom"] == 0.375, "build or spacing mismatch")
    for key in ("receptor", "ligand"):
        item = man["inputs"][key]
        require(bench.digest(paths[key + "_manifest"]) == item["fdmol_sha256"]
                and bench.digest(paths[key]) == item["pdbqt_sha256"], "unexpected prepared input")
    digest = bank_digest(replay)
    hits = selection.measure_hits(replay, paths["ligand"].parent)
    exported = bench.evaluate_poses(dock / "poses.pdbqt", template, heavy, reference, [heavy], False)
    require([a["path"] for a in man["artifacts"]] == ["poses.pdbqt", "poses.sdf", "scores.tsv"],
            "artifact inventory mismatch")
    for artifact in man["artifacts"]:
        path = dock / artifact["path"]
        require(path.stat().st_size == artifact["bytes"]
                and bench.digest(path) == artifact["sha256"], "artifact mismatch")
    first = next((p["rank"] for p in exported["poses"] if p["direct_rmsd_angstrom"] <= 2.0), 0)
    return dict(status="ok", evaluations=man["effort"]["total_evaluations"],
                eligible=len(replay.candidates), published=len(replay.published),
                suppressed=len(replay.suppressed_by), unvisited=len(replay.after_limit),
                **hits, exported_hit=first, bank_sha256=digest)


def collect(binary, targets, output):
    cases = panel()
    binary = str(binary.resolve(strict=True))
    output = output.resolve()
    cfg = bench.parse_args(["--ferrumdock", binary, "--out", str(output), "--cases", *cases,
                            "--seeds", *map(str, SEEDS), "--fd-steric-comparison-cap", "32768",
                            "--fd-local-evals", "128", "--modes", "50", "--timeout", "150"])
    identity = {str(p): bench.digest(p) for p in (binary, Path(__file__), PANEL,
                BENCH / "compare_engines.py", BENCH / "steric_lineage.py", BENCH / "steric_selection.py")}
    output.mkdir(mode=0o700)
    bench.atomic_json(output / "inputs.json", dict(files=identity, settings=vars(cfg)))
    table = output / "attempts.tsv"
    with table.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, FIELDS, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        for target, files in cases.items():
            case = bench.load_case(targets / target)
            check_files(case, files)
            for seed in SEEDS:
                run = output / f"{target}-{seed}"
                run.mkdir()
                command, _ = bench.commands(bench.COOPERATIVE_ENGINE, binary, *case[:2], run, seed, cfg)
                command.extend(["--spacing", "0.375", "--audit-steric-lineage", "--audit-steric-hard-poses"])
                receipt = dict(argv=command, exit_code=None)
                row = dict(target=target, seed=seed, status="failed")
                try:
                    with (run / "stderr.log").open("xb") as log:
                        rc = subprocess.run(command, cwd=run, timeout=cfg.timeout,
                                            stdout=subprocess.DEVNULL, stderr=log, check=False).returncode
                    receipt["exit_code"] = rc
                    if rc == 1:
                        work = bench.paired_work(run, bench.COOPERATIVE_ENGINE, seed, cfg,
                                                 terminal_no_pose=True)
                        row.update(status="no_valid_pose", evaluations=work["effort"]["total_evaluations"])
                    else:
                        row.update(analyze(run, case, cfg, seed, identity[binary], rc))
                except subprocess.TimeoutExpired:
                    row["status"] = "timeout"
                except (ValueError, KeyError, TypeError, IndexError, OSError) as exc:
                    receipt["error"] = str(exc)
                bench.atomic_json(run / "receipt.json", dict(receipt, row=row))
                writer.writerow(row)
                stream.flush()
            check_files(case, files)
            print(target, flush=True)
    require(all(bench.digest(p) == sha for p, sha in identity.items()), "collection software changed")
    return table


def check(path, *, published=False):
    if published:
        expected = (HERE / "SHA256SUMS").read_text()
        require(expected == f"{bench.digest(path)}  attempts.tsv\n", "changed public table")
    targets = panel()
    with path.open(newline="") as stream:
        table = csv.DictReader(stream, delimiter="\t")
        require(table.fieldnames == list(FIELDS), "unexpected columns")
        rows = list(table)
    require([(r["target"], r["seed"]) for r in rows]
            == [(t, str(s)) for t in targets for s in SEEDS], "missing, repeated or reordered attempt")
    good = []
    for r in rows:
        require(None not in r and None not in r.values()
                and r["status"] in ("ok", "timeout", "failed", "no_valid_pose"), "invalid row")
        if r["status"] != "ok":
            require(not any(r[k] for k in FIELDS[4:]) and (
                0 <= int(r["evaluations"]) <= 32768 if r["status"] == "no_valid_pose"
                else not r["evaluations"]), "unexpected failure data")
            continue
        for k in FIELDS[3:-1]:
            r[k] = int(r[k])
        require(1 <= r["evaluations"] <= 32768 and 1 <= r["published"] <= 50
                and re.fullmatch("[0-9a-f]{64}", r["bank_sha256"]), "invalid work or bank")
        for suffix in ("", "_hits"):
            require(r["eligible" + suffix] == sum(r[k + suffix] for k in GROUPS[1:]),
                    "archive partition mismatch")
        require(all(0 <= r[k + "_hits"] <= r[k] for k in GROUPS)
                and (r["published"] == 50 or r["unvisited"] == 0)
                and 0 <= r["exported_hit"] <= r["published"]
                and (1 <= r["first_hit"] <= r["published"] - r["published_hits"] + 1
                     if r["published_hits"] else r["first_hit"] == 0), "inconsistent selection")
        good.append(r)

    lost = [r for r in good if r["eligible_hits"] and not r["published_hits"]]
    by_target = [(sum(r["target"] == t for r in lost), len(SEEDS)) for t in targets]
    ci = bootstrap_target_cluster_ci(by_target, n_draws=10000, seed=20261216)
    print("attempts, complete, lost, percent and target bootstrap bounds", len(rows), len(good),
          len(lost), round(100 * len(lost) / len(rows), 2), ci)
    print("only suppressed, only unvisited, both",
          sum(not r["unvisited_hits"] for r in lost), sum(not r["suppressed_hits"] for r in lost),
          sum(bool(r["suppressed_hits"] and r["unvisited_hits"]) for r in lost))
    for k in GROUPS:
        print(k, sum(r[k] for r in good), "hits", sum(r[k + "_hits"] for r in good),
              "attempts with hits", sum(r[k + "_hits"] > 0 for r in good))
    for k in ("first_hit", "exported_hit"):
        print(k, {n: sum(0 < r[k] <= n for r in good) for n in (1, 3, 9, 10, 20, 50)})
    print("changed first-hit ranks", sum(r["first_hit"] != r["exported_hit"] for r in good))
    print("completed joint evaluations", sum(r["evaluations"] for r in good))
    return len(good) == len(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("check")
    run_parser = sub.add_parser("run")
    for key in ("binary", "targets", "output"):
        run_parser.add_argument(key, type=Path)
    args = parser.parse_args()
    if args.action == "run":
        complete = check(collect(args.binary, args.targets, args.output))
    else:
        complete = check(HERE / "attempts.tsv", published=True)
    raise SystemExit(0 if complete else 1)
