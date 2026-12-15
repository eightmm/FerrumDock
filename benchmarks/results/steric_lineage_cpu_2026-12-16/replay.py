"""Replay the fixed development panel or recompute statistics from its public table."""
import argparse
import csv
import hashlib
import io
import json
import random
import subprocess
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
BENCH = HERE.parents[1]
sys.path.insert(0, str(BENCH))
import compare_engines as bench  # noqa: E402
from steric_lineage import audit_lineage  # noqa: E402

SEEDS = range(42, 52)
LEVELS = ("1.0", "0.8", "0.6", "0.4")
PHASES = ("eligible", "published")
COUNTS = ("roots", *LEVELS, "checkpoint", "terminal", "bank", "fresh")
FIELDS = ("target", "seed", "status", "evaluations", "first_hit", "level", "event", "source",
          *(f"{phase}_{field}" for phase in PHASES for field in COUNTS))


def panel():
    path = BENCH / "panel_v2/manifest.json"
    if bench.digest(path) != "1e3efe273d3f11529335f95a720cebcac003a24024434ccb36332d29017624cb":
        raise ValueError("different panel revision")
    targets = json.loads(path.read_bytes())["targets"]
    return {t: targets[t]["files"] for t in sorted(targets) if targets[t]["split"] == "dev"}


def measure(directory, cfg, inputs, target, seed):
    paths, box, template, heavy, reference = inputs
    directory.mkdir()
    argv, poses = bench.commands(bench.COOPERATIVE_ENGINE, cfg.ferrumdock, paths, box,
                                 directory, seed, cfg)
    argv.extend(["--spacing", "0.375", "--audit-steric-lineage"])
    log = dict(argv=argv, exit_code=None)
    row = dict(target=target, seed=seed, status="failed")
    try:
        with (directory / "stderr.log").open("xb") as err:
            log["exit_code"] = subprocess.run(argv, cwd=directory, stdout=subprocess.DEVNULL,
                                              stderr=err, timeout=cfg.timeout, check=False).returncode
        if log["exit_code"] == 1:
            work = bench.paired_work(directory, bench.COOPERATIVE_ENGINE, seed, cfg, terminal_no_pose=True)
            row.update(status="no_valid_pose", evaluations=work["effort"]["total_evaluations"])
            log["manifest_sha256"] = work["manifest_sha256"]
        else:
            audit = audit_lineage(directory, seed, cfg, exit_code=log["exit_code"])
            raw = (directory / "dock/manifest.json").read_bytes()
            if hashlib.sha256(raw).hexdigest() != audit["manifest_sha256"]:
                raise ValueError("manifest changed after audit")
            manifest = json.loads(raw)
            pose_hash = bench.digest(poses)
            if ([(a["sha256"], a["bytes"]) for a in manifest["artifacts"] if a["path"] == "poses.pdbqt"]
                    != [(pose_hash, poses.stat().st_size)]):
                raise ValueError("pose file disagrees with manifest")
            # Reference coordinates are used only after the command and audit complete.
            metrics = bench.evaluate_poses(poses, template, heavy, reference, [heavy], False)["poses"]
            if bench.digest(poses) != pose_hash or len(metrics) != audit["published"]["candidates"]:
                raise ValueError("pose file disagrees with manifest or scores")
            log.update(audit=audit, poses_sha256=pose_hash,
                       direct_rmsd=[p["direct_rmsd_angstrom"] for p in metrics])
            top = audit["top1"]
            row.update(status="ok", evaluations=manifest["effort"]["total_evaluations"],
                       first_hit=next((p["rank"] for p in metrics if p["direct_rmsd_angstrom"] <= 2), 0),
                       level=LEVELS[top["source_levels"].index(1)], event=next(iter(top["events"])),
                       source=next(iter(top["sources"])))
            for phase in PHASES:
                group = audit[phase]
                events, sources = Counter(group["events"]), Counter(group["sources"])
                values = (group["roots"], *group["source_levels"], events["checkpoint_promotion"],
                          events["terminal_promotion"], sources["bank"],
                          sources["fresh"] + sources["fresh_fallback"])
                row.update({f"{phase}_{key}": v for key, v in zip(COUNTS, values, strict=True)})
    except subprocess.TimeoutExpired:
        row["status"] = "timeout"
    except (ValueError, KeyError, IndexError, TypeError, OSError) as exc:
        log["error"] = str(exc)
    bench.atomic_json(directory / "receipt.json", dict(log, row=row))
    return row


def run(binary, targets, output):
    cases = {}
    for target, expected in panel().items():
        case = bench.load_case(targets / target)
        paths = case[0]
        if ({p.name: bench.digest(p) for p in paths.values()}
                != {name: meta["sha256"] for name, meta in expected.items()}):
            raise ValueError(f"input mismatch for {target}")
        cases[target] = case
    binary = str(binary.resolve(strict=True))
    output = output.resolve()
    cfg = bench.parse_args(["--ferrumdock", binary, "--out", str(output),
                            "--cases", *cases, "--seeds", *map(str, SEEDS),
                            "--fd-steric-comparison-cap", "32768", "--fd-local-evals", "128",
                            "--modes", "9", "--timeout", "150"])
    output.mkdir()
    identity = {str(p): bench.digest(p) for p in (binary, Path(__file__),
                BENCH / "compare_engines.py", BENCH / "steric_lineage.py", BENCH / "panel_v2/manifest.json")}
    bench.atomic_json(output / "inputs.json", dict(files=identity, settings=vars(cfg)))
    with (output / "by_target.tsv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, FIELDS, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        for target, case in cases.items():
            for seed in SEEDS:
                writer.writerow(measure(output / f"{target}-{seed}", cfg, case, target, seed))
                stream.flush()
            print(target, flush=True)
    if any(bench.digest(name) != sha for name, sha in identity.items()):
        raise ValueError("analysis software changed during collection")
    return check(output / "by_target.tsv")


def check(path, *, published=False):
    expected = [(t, str(s)) for t in panel() for s in SEEDS]
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if published and (HERE / "SHA256SUMS").read_bytes() != f"{digest}  by_target.tsv\n".encode():
        raise ValueError("unexpected published attempt table")
    reader = csv.DictReader(io.StringIO(raw.decode(), newline=""), delimiter="\t")
    rows = list(reader)
    if (reader.fieldnames != list(FIELDS) or len(rows) != 820
            or [(r["target"], r["seed"]) for r in rows] != expected):
        raise ValueError("expected every development target and seed once in order")
    success = []
    for row in rows:
        if (None in row or None in row.values()
                or row["status"] not in ("ok", "failed", "timeout", "no_valid_pose")):
            raise ValueError("malformed attempt")
        if row["status"] != "ok":
            if any(row[f] for f in FIELDS[4:]) or (
                    row["status"] == "no_valid_pose" and not 0 <= int(row["evaluations"]) <= 32768
                    or row["status"] != "no_valid_pose" and row["evaluations"]):
                raise ValueError("failed attempt with inconsistent results")
            continue
        if (row["level"] not in LEVELS or not 1 <= int(row["evaluations"]) <= 32768
                or row["source"] not in ("bank", "independent", "fresh", "fresh_fallback")
                or row["event"] not in ("initialization", "prefix_mc", "suffix_mc", "fresh_restart",
                                        "checkpoint_promotion", "terminal_promotion")):
            raise ValueError("unknown top choice or effort")
        counts = {phase: {f: int(row[f"{phase}_{f}"]) for f in COUNTS} for phase in PHASES}
        final, eligible = counts["published"], counts["eligible"]
        for group in (final, eligible):
            n = sum(group[x] for x in LEVELS)
            promotions = group["checkpoint"] + group["terminal"]
            if (any(x < 0 for x in group.values()) or not 1 <= group["roots"] <= min(n, 20)
                    or not promotions <= n - group["1.0"] <= promotions + group["bank"]
                    or promotions + group["bank"] + group["fresh"] > n):
                raise ValueError("inconsistent hard candidate counts")
        event, source = row["event"], row["source"]
        promoted = event.endswith("_promotion")
        if ((promoted and (not final[event.split("_")[0]] or source != "independent"))
                or (source != "bank" and (row["level"] != "1.0") != promoted)
                or (source == "bank" and (not final["bank"] or event != "suffix_mc"))
                or (source.startswith("fresh") and (not final["fresh"]
                                                    or event not in ("suffix_mc", "fresh_restart")))
                or (event == "fresh_restart" and not source.startswith("fresh"))):
            raise ValueError("inconsistent top pose source")
        modes = sum(final[x] for x in LEVELS)
        if (not 0 <= int(row["first_hit"]) <= modes <= 9 or not final[row["level"]]
                or any(final[f] > eligible[f] for f in COUNTS)):
            raise ValueError("inconsistent publication counts")
        success.append(row)
    soft = Counter(r["target"] for r in success if r["level"] != "1.0")
    groups = [soft[t] for t in panel()]
    rng = random.Random(20261216)
    draws = sorted(sum(rng.choices(groups, k=len(groups))) / len(rows) for _ in range(10000))
    result = dict(table_sha256=digest, attempts=len(rows), statuses=Counter(r["status"] for r in rows),
                  top1_soft=sum(groups), fraction=sum(groups) / len(rows),
                  ci95=[draws[249], draws[9749]], evaluations=sum(int(r["evaluations"] or 0) for r in rows),
                  direct_hits={k: sum(0 < int(r["first_hit"]) <= k for r in success) for k in (1, 3, 9)},
                  winners={f: Counter(r[f] for r in success) for f in ("level", "source", "event")},
                  totals={f: sum(int(r[f]) for r in success) for f in FIELDS[8:]})
    print(json.dumps(result, sort_keys=True))
    return int(len(success) != len(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("check").add_argument("table", type=Path, nargs="?", default=HERE / "by_target.tsv")
    rerun = actions.add_parser("run")
    for arg in ("binary", "targets", "output"):
        rerun.add_argument(arg, type=Path)
    args = parser.parse_args()
    if args.action == "check":
        sys.exit(check(args.table, published=True))
    sys.exit(run(args.binary, args.targets, args.output))
