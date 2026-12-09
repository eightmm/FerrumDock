"""Pair the resident S0 development panel with frozen #152 and partial #163 evidence."""
import argparse
import collections
import hashlib
import itertools
import json
import lzma
from pathlib import Path
import runpy
import statistics

HERE = Path(__file__).resolve().parent
HOST_DIR = HERE.parent / "ferrumscore_s0_dock_profile_2026-12-09"
HOST = runpy.run_path(str(HOST_DIR / "analyze.py"))
PILOT = runpy.run_path(str(HERE / "analyze.py"))
ARCHIVES = {
    "vina": (HERE.parent / "cuda_budget_sweep_2026-12-09/attempts.jsonl.xz",
             "03871e9f70085e5ee874344a1b5ab1387434b21aabce415b1151bfd063ac3208"),
    "host": (HOST_DIR / "attempts.jsonl.xz", "f23b612d7bf4af93ace7b89165d9dd96a6921d9ba5c2e6a83f4f1a4b62547218"),
}
HOST_MASK_SHA = "de92ea45b82d0e379cdfc5e7b9c4c5a7a14b8c32cc298883d40c6bc0b3f53afe"
SEEDS = range(42, 52)
ENDPOINTS = ("top1", "top9")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def metric(row):
    return (HOST["hits"](row["direct_rmsd_by_rank"]) if row["status"] == "success"
            else dict.fromkeys(ENDPOINTS, False))


def source_rows(expected):
    refs = {}
    for arm, (path, sha) in ARCHIVES.items():
        if digest(path) != sha:
            raise ValueError(f"{arm} archive checksum mismatch")
        index = {}
        with lzma.open(path, "rt") as stream:
            for row in map(json.loads, stream):
                use = (row.get("preset") == "c128-s30" and row.get("engine") == "fd-cuda"
                       if arm == "vina" else row.get("stage") == "development_panel")
                if not use:
                    continue
                key = row["target"], row["seed"]
                if key in index or key not in expected:
                    raise ValueError(f"invalid {arm} archive key")
                index[key] = row
        refs[arm] = index
    mask_path = HOST_DIR / "measurements.json"
    if digest(mask_path) != HOST_MASK_SHA:
        raise ValueError("host cancellation mask checksum mismatch")
    mask = json.loads(mask_path.read_text())["panel_coverage"]
    by_key = {(row["target"], row["seed"]): row["status"] for row in mask}
    if (len(mask) != 240 or set(by_key) != expected or refs["vina"].keys() != expected
            or len(refs["host"]) != 74
            or {key: status for key, status in by_key.items() if status != "not_run"} !=
                {key: row["status"] for key, row in refs["host"].items()}):
        raise ValueError("historical archive and cancellation mask disagree")
    return refs, by_key


def panel_rows(root, targets, expected, refs, mask, args):
    envs = {}
    for target in targets:
        path = root / target / "environment.json"
        if not path.exists():
            continue
        row = json.loads(path.read_text())
        if (row["target"], row["shard"], row["seeds"], row["binary_sha256"], row["ptx_sha256"],
                row["reference_archive_sha256"], row["allocated_logical_cpus"], row["gpu"]["name"],
                row["gpu"]["compute_capability"]) != (
                target, targets.index(target), list(SEEDS), args.binary_sha256, args.ptx_sha256,
                ARCHIVES["vina"][1], 1, "NVIDIA GeForce RTX 5070 Ti", "12.0"):
            raise ValueError(f"environment identity mismatch for {target}")
        if any(row["input_sha256"] != refs["vina"][target, seed]["input_sha256"] for seed in SEEDS):
            raise ValueError("retained input/box hash mismatch")
        row["gpu"] = PILOT["gpu"](row["gpu"])
        envs[target] = PILOT["keep"](row, ("target", "shard", "seeds", "job", "gpu", "allocated_logical_cpus",
                                             "binary_sha256", "ptx_sha256", "input_sha256", "reference_archive_sha256",
                                             "source_seal_sha256", "panel_manifest_sha256", "rm_profiling_admin_only"))
    files = {(path.parts[-3], int(path.parts[-2])): path for path in root.glob("*/*/receipt.json")}
    if not files.keys() <= expected or (not args.partial and files.keys() != expected):
        raise ValueError("missing or unexpected resident terminal receipts")
    if not args.partial and set(envs) != set(targets):
        raise ValueError("missing resident environment receipts")
    if len({env["source_seal_sha256"] for env in envs.values()}) > 1:
        raise ValueError("resident panel source seal mismatch")
    results = []
    for key in itertools.product(targets, SEEDS):
        target, seed = key
        vina = refs["vina"][key]
        host = refs["host"].get(key)
        result = dict(target=target, seed=seed, vina_profile=dict(status=vina["status"], hits=metric(vina),
            **PILOT["keep"](vina, ("wall_seconds", "effort", "direct_rmsd_by_rank"))),
            historical_host_status=mask[key],
            historical_host=(dict(status=host["status"], hits=metric(host),
                **PILOT["keep"](host, ("wall_seconds", "effort", "direct_rmsd_by_rank", "reason"))) if host else None))
        if key not in files:
            entry = root / target / str(seed)
            result["status"] = "unavailable"
            result["availability"] = "worker_entry_without_receipt" if entry.is_dir() else "no_worker_entry_observed"
            results.append(result)
            continue
        row = json.loads(files[key].read_text())
        if (row["target"], row["seed"], row["arm"], row["chains"], row["steps"], row["timeout_seconds"],
                row["binary_sha256"], row["ptx_sha256"], row["device_model"]) != (
                target, seed, "resident", 128, 30, 150, args.binary_sha256, args.ptx_sha256,
                envs[target]["gpu"]["name"]):
            raise ValueError("resident terminal receipt identity mismatch")
        if row["status"] not in ("success", "timeout", "failure"):
            raise ValueError("invalid resident terminal status")
        if row["status"] == "success" and (row["full_atom_identity_verified"] is not True
                or len(row["direct_rmsd_by_rank"]) != row["pose_count"]):
            raise ValueError("resident pose verification mismatch")
        result.update(PILOT["keep"](row, PILOT["ARM_FIELDS"]), receipt_sha256=digest(files[key]), hits=metric(row))
        results.append(result)
    return results, list(envs.values())


def count(rows, arm, endpoint):
    return sum((row[arm] if arm else row)["hits"][endpoint] for row in rows)


def report(rows, targets, partial):
    terminal = [r for r in rows if r["status"] != "unavailable"]
    statuses = collections.Counter(row["status"] for row in rows)
    lines = [
        "# Resident CUDA FerrumScore S0 development panel",
        "",
        "Frozen #152 development boxes and inputs, 24 target blocks and seeds 42–51. Resident CUDA S0",
        "used 128 chains × 30 steps, a 128-joint-evaluation local cap plus separate replay accounting,",
        "up to nine poses, and one pinned host CPU and one assigned RTX 5070 Ti per target shard.",
        "Success is direct receptor-frame heavy-atom RMSD ≤2 Å. Held-out inputs were untouched.",
        "",
        "Terminal outcome counts: " + ", ".join(f"{key} {value}" for key, value in sorted(statuses.items())) + ".",
    ]
    reasons = collections.Counter(row.get("reason") or "unspecified" for row in terminal if row["status"] != "success")
    if reasons:
        lines.append("Terminal non-success reasons: " + ", ".join(f"{key} {value}" for key, value in sorted(reasons.items())) + ".")
        by_target = collections.Counter(row["target"] for row in terminal if row["status"] != "success")
        lines.append("Terminal non-successes by target: "
                     + ", ".join(f"{target.upper()} {value}" for target, value in sorted(by_target.items())) + ".")
    lines.extend(["", "## Archived Vina-profile comparison", ""])
    if partial:
        lines.append(f"Partial evidence: {len(terminal)}/240 terminal keys. Missing receipts are unavailable, "
                     "not failures or misses. Counts are descriptive on the exact terminal-key intersection "
                     "with archived #152. A whole-panel estimate and confidence interval are unavailable.")
        lines.extend(["", "| Endpoint | Archived hits | Resident S0 hits |", "| --- | ---: | ---: |"])
        for label in ENDPOINTS:
            lines.append(f"| {label} | {count(terminal, 'vina_profile', label)}/{len(terminal)} | "
                         f"{count(terminal, None, label)}/{len(terminal)} |")
    else:
        lines.extend(["All 240 planned attempts per arm are included. Terminal chemistry failures and timeouts",
                      "contribute zero hits. The paired 95% CIs resample all 24 target blocks with all of their",
                      "ten seeds using 10,000 draws and seed 20261209. Vina profile refers to FerrumDock's",
                      "archived CUDA resident MC, with different scorer and work accounting.",
                      "", "| Endpoint | Archived hits /240 | Resident S0 hits /240 | Δ pp [95% CI] |",
                      "| --- | ---: | ---: | ---: |"])
        for label in ENDPOINTS:
            a, b, delta, lo, hi = HOST["paired"](rows, targets, label)
            lines.append(f"| {label} | {a} | {b} | {delta:+.2f} [{lo:+.2f}, {hi:+.2f}] |")
    lines.extend(["", "## Partial archived host-S0 comparison", "",
                  "The cancelled #163 host panel has 74 terminal keys and 166 without a terminal receipt.",
                  "Only overlapping terminal keys enter this comparison. The successful subset also requires both",
                  "poses to be available. These are descriptive comparisons on selected keys without a host panel estimate.",
                  "", "| Subset | Pairs | Host top-1 / top-9 | Resident top-1 / top-9 |",
                  "| --- | ---: | ---: | ---: |"])
    overlap = [row for row in terminal if row["historical_host"] is not None]
    both_successful = [r for r in overlap if r["status"] == r["historical_host"]["status"] == "success"]
    for label, subset in (("Both terminal", overlap), ("Both successful", both_successful)):
        a, b = [tuple(count(subset, arm, e) for e in ENDPOINTS) for arm in ("historical_host", None)]
        lines.append(f"| {label} | {len(subset)} | {a[0]} / {a[1]} | {b[0]} / {b[1]} |")
    if both_successful:
        same_rmsd = sum(r["direct_rmsd_by_rank"] == r["historical_host"]["direct_rmsd_by_rank"]
                        for r in both_successful)
        fields = ("initialized_chains", "proposals_attempted", "joint_evaluations", "replay_evaluations")
        same_work = sum(all(r["effort"][k] == r["historical_host"]["effort"][k] for k in fields)
                        for r in both_successful)
        lines.extend(["", f"All ranked RMSD values matched in {same_rmsd}/{len(both_successful)} successful pairs. "
                      f"The four work counters shared by both archives matched in {same_work}/{len(both_successful)} "
                      "pairs. The older host rows have no initialization-attempt, acceptance or iteration counters."])
    lines.extend(["", "## Timing and scope", ""])
    for label, sample in (("Resident S0", terminal), ("Archived Vina profile", [r["vina_profile"] for r in terminal]),
                          ("Partial archived host S0", [r["historical_host"] for r in overlap])):
        observed = [r["wall_seconds"] for r in sample if r.get("wall_seconds") is not None]
        successful = [r["wall_seconds"] for r in sample if r["status"] == "success" and r.get("wall_seconds") is not None]
        for boundary, times in (("terminal", observed), ("successful", successful)):
            if times:
                lines.append(f"- {label} median {boundary} command time {statistics.median(times):.4f} s ({len(times)}).")
    if both_successful:
        host_median = statistics.median(row["historical_host"]["wall_seconds"] for row in both_successful)
        resident_median = statistics.median(row["wall_seconds"] for row in both_successful)
        lines.append(f"- Host-overlap successful keys: median host {host_median:.4f} s and resident "
                     f"{resident_median:.4f} s ({len(both_successful)} each).")
    lines.extend(["", "These command latencies are descriptive. Archived and resident engines differ in scoring or",
                  "work accounting and were measured in distinct jobs. The rows preserve native ledgers and stage timing.",
                  "", "## Conclusion", "",
                  "1. The resident panel uses frozen development targets and seed keys.",
                  "2. The reported pose endpoint uses direct receptor-frame RMSD.",
                  "3. Terminal failures are distinct from keys without receipts.",
                  "4. The cancelled host cohort supplies descriptive same-key counts only.",
                  "5. These operating points do not establish matched-effort or held-out performance.",
                  "", "[Scalar attempts](panel-attempts.jsonl.xz) · [Environment](panel-environment.json) · [Checksums](panel-SHA256SUMS)", ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--binary-sha256", required=True)
    parser.add_argument("--ptx-sha256", required=True)
    parser.add_argument("--partial", action="store_true", help="explicitly archive an interrupted panel without whole-panel inference")
    args = parser.parse_args()
    targets = (HERE.parent / "external_comparator_2026-12-08/targets.txt").read_text().split()
    expected = set(itertools.product(targets, SEEDS))
    if len(expected) != 240:
        raise ValueError("unexpected frozen development cohort")
    refs, mask = source_rows(expected)
    rows, envs = panel_rows(args.raw, targets, expected, refs, mask, args)
    root = args.out_dir
    root.mkdir(parents=True, exist_ok=True)
    (root / "PANEL_RESULTS.md").write_text(report(rows, targets, args.partial), encoding="utf-8")
    (root / "panel-environment.json").write_text(json.dumps(dict(partial=args.partial, environments=envs,
        source_archives={k: sha for k, (_, sha) in ARCHIVES.items()}, host_mask_sha256=HOST_MASK_SHA),
        sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    with lzma.open(root / "panel-attempts.jsonl.xz", "wt", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
    names = ("PANEL_RESULTS.md", "panel-environment.json", "panel-attempts.jsonl.xz")
    (root / "panel-SHA256SUMS").write_text("".join(f"{digest(root / name)}  {name}\n" for name in names))


if __name__ == "__main__":
    main()
