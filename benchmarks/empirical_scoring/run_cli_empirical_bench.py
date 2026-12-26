#!/usr/bin/env python3
"""End-to-end `ferrumdock dock` CLI benchmark for wide-pool empirical pose
ranking and opt-in post-search empirical local BFGS refinement.

Evaluates on Panel v2 dev and held-out cohorts under matched search budget
(`--policy-preset steric-cooperative-v1 --search-evaluation-budget 32768 --num-modes 9`),
measuring Top-1/Top-3/Top-9/MRR (direct heavy-atom RMSD <= 2.0 A vs
`crystal_ligand_heavy.json`, strictly post-seal), paired target-cluster
bootstrap 95% CIs, all seeds and failures in denominators, and exact wall-time
overhead.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import random
import shutil
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

CLI_ARMS: dict[str, list[str]] = {
    "default": ["--pose-ranking", "default"],
    "empirical-core-v1": ["--pose-ranking", "empirical-core-v1"],
    "empirical-core-v1-refine": [
        "--pose-ranking",
        "empirical-core-v1-refine",
        "--empirical-refine-evals",
        "32",
    ],
    "empirical-rank-v2-fitted": ["--pose-ranking", "empirical-rank-v2-fitted"],
    "empirical-rank-v2-fitted-refine": [
        "--pose-ranking",
        "empirical-rank-v2-fitted-refine",
        "--empirical-refine-evals",
        "32",
    ],
}


def bootstrap_ci_pp(
    per_target_deltas: list[tuple[int, int]], n_draws: int = 10000, seed: int = 20261224
) -> list[float]:
    rng = random.Random(seed)
    k = len(per_target_deltas)
    means = [d / n for d, n in per_target_deltas]
    draws = [100.0 * sum(means[rng.randrange(k)] for _ in range(k)) / k for _ in range(n_draws)]
    draws.sort()
    return [
        round(draws[int(0.025 * (n_draws - 1))], 2),
        round(draws[int(0.975 * (n_draws - 1))], 2),
    ]


def parse_pdbqt_models(path: Path) -> list[dict[int, tuple[float, float, float]]]:
    models: list[dict[int, tuple[float, float, float]]] = []
    cur: dict[int, tuple[float, float, float]] = {}
    in_model = False
    for line in path.read_text().splitlines():
        if line.startswith("MODEL "):
            in_model = True
            cur = {}
        elif line.startswith("ENDMDL"):
            models.append(cur)
            in_model = False
        elif in_model and line.startswith(("ATOM  ", "HETATM")) and len(line) >= 54:
            serial = int(line[6:11])
            cur[serial] = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
    return models


def rmsd_direct(
    model: dict[int, tuple[float, float, float]],
    crystal: list[tuple[int, tuple[float, float, float]]],
) -> float:
    s = 0.0
    for serial, (cx, cy, cz) in crystal:
        x, y, z = model[serial]
        s += (x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2
    return math.sqrt(s / len(crystal))


def run_one(args: tuple) -> dict:
    binary, tdir, tid, arm, extra_flags, seed, budget, work_root = args
    out_dir = work_root / f"{tid}_s{seed}_{arm}"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    cmd = [
        str(binary),
        "dock",
        "--receptor",
        str(tdir / "receptor.fdmol"),
        "--ligand",
        str(tdir / "ligand.fdmol"),
        "--box-json",
        str(tdir / "box.json"),
        "--backend",
        "cpu",
        "--scoring",
        "vina",
        "--policy-preset",
        "steric-cooperative-v1",
        "--search-evaluation-budget",
        str(budget),
        "--num-modes",
        "9",
        "--cpu-threads",
        "1",
        "--seed",
        str(seed),
        "--out-dir",
        str(out_dir),
        *extra_flags,
    ]
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=240
        )
        wall_ms = (time.perf_counter() - t0) * 1000.0
        if proc.returncode != 0 or not (out_dir / "poses.pdbqt").is_file():
            shutil.rmtree(out_dir, ignore_errors=True)
            return {
                "target": tid,
                "arm": arm,
                "seed": seed,
                "status": "failed",
                "returncode": proc.returncode,
                "first_hit": 0,
                "top1_rmsd": float("nan"),
                "modes": 0,
                "wall_ms": round(wall_ms, 2),
            }
        # Post-seal label pass only after output files are finalized
        crys_raw = json.loads((tdir / "crystal_ligand_heavy.json").read_text())
        crystal = [(int(c["serial"]), tuple(map(float, c["coords"]))) for c in crys_raw]
        models = parse_pdbqt_models(out_dir / "poses.pdbqt")
        first_hit = 0
        top1_rmsd = float("nan")
        best_rmsd = float("inf")
        for rk, m in enumerate(models, 1):
            r = rmsd_direct(m, crystal)
            if rk == 1:
                top1_rmsd = r
            if r < best_rmsd:
                best_rmsd = r
            if first_hit == 0 and r <= 2.0:
                first_hit = rk
        shutil.rmtree(out_dir, ignore_errors=True)
        return {
            "target": tid,
            "arm": arm,
            "seed": seed,
            "status": "ok",
            "returncode": 0,
            "first_hit": first_hit,
            "top1_rmsd": round(top1_rmsd, 4),
            "best_rmsd": round(best_rmsd, 4),
            "modes": len(models),
            "wall_ms": round(wall_ms, 2),
        }
    except Exception as exc:
        shutil.rmtree(out_dir, ignore_errors=True)
        return {
            "target": tid,
            "arm": arm,
            "seed": seed,
            "status": "failed",
            "error": repr(exc),
            "first_hit": 0,
            "top1_rmsd": float("nan"),
            "modes": 0,
            "wall_ms": 0.0,
        }


def summarize(cohort: list[str], arms: list[str], rows: list[dict], base_arm: str) -> list[dict]:
    by_arm = {a: [r for r in rows if r["arm"] == a] for a in arms}
    base_pt: dict[str, list[int]] = {}
    for r in by_arm[base_arm]:
        base_pt.setdefault(r["target"], []).append(1 if r["status"] == "ok" and r["first_hit"] == 1 else 0)
    base_med_ms = statistics.median(r["wall_ms"] for r in by_arm[base_arm])

    out = []
    for arm in arms:
        rs = by_arm[arm]
        n = len(rs)
        fails = sum(1 for r in rs if r["status"] != "ok")
        t1 = sum(1 for r in rs if r["status"] == "ok" and r["first_hit"] == 1)
        t3 = sum(1 for r in rs if r["status"] == "ok" and 0 < r["first_hit"] <= 3)
        t9 = sum(1 for r in rs if r["status"] == "ok" and 0 < r["first_hit"] <= 9)
        mrr = sum(
            (1.0 / r["first_hit"]) if (r["status"] == "ok" and r["first_hit"] > 0) else 0.0
            for r in rs
        ) / n
        med_ms = statistics.median(r["wall_ms"] for r in rs)
        overhead_pct = 100.0 * (med_ms - base_med_ms) / base_med_ms if base_med_ms > 0 else 0.0
        pt: dict[str, list[int]] = {}
        for r in rs:
            pt.setdefault(r["target"], []).append(1 if r["status"] == "ok" and r["first_hit"] == 1 else 0)
        g = l = 0
        per_t = []
        for t in cohort:
            dl = [a - b for a, b in zip(pt[t], base_pt[t], strict=True)]
            g += sum(1 for x in dl if x == 1)
            l += sum(1 for x in dl if x == -1)
            per_t.append((sum(dl), len(dl)))
        ci = bootstrap_ci_pp(per_t)
        out.append(
            {
                "arm": arm,
                "n": n,
                "failures": fails,
                "top1": t1,
                "top1_pct": round(100.0 * t1 / n, 2),
                "top3": t3,
                "top3_pct": round(100.0 * t3 / n, 2),
                "top9": t9,
                "top9_pct": round(100.0 * t9 / n, 2),
                "mrr": round(mrr, 4),
                "median_wall_ms": round(med_ms, 1),
                "wall_overhead_pct": round(overhead_pct, 2),
                f"vs_{base_arm}": {
                    "gains": g,
                    "losses": l,
                    "delta_pp": round(100.0 * (g - l) / n, 2),
                    "ci95_pp": ci,
                },
            }
        )
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=REPO / "target/release/ferrumdock")
    parser.add_argument("--manifest", type=Path, default=REPO / "benchmarks/panel_v2/manifest.json")
    parser.add_argument("--targets-dir", type=Path, default=REPO / "data/local/panel_v2/targets")
    parser.add_argument("--split", choices=["dev", "held_out"], required=True)
    parser.add_argument("--max-targets", type=int, default=0, help="0 = all targets in split")
    parser.add_argument("--seeds", type=str, default="42,43,44,45,46")
    parser.add_argument("--arms", type=str, default=",".join(CLI_ARMS.keys()))
    parser.add_argument("--budget", type=int, default=32768)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args()

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    man = json.loads(args.manifest.read_text())
    all_targets = sorted(k for k, v in man["targets"].items() if v["split"] == args.split)
    if args.max_targets > 0 and args.max_targets < len(all_targets):
        step = len(all_targets) / float(args.max_targets)
        cohort = [all_targets[int(i * step)] for i in range(args.max_targets)]
    else:
        cohort = all_targets

    work_root = Path(tempfile.mkdtemp(prefix=f"fd-cli-emp-{args.split}-"))
    try:
        jobs = [
            (args.binary, args.targets_dir / t, t, arm, CLI_ARMS[arm], s, args.budget, work_root)
            for t in cohort
            for s in seeds
            for arm in arms
        ]
        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            rows = list(ex.map(run_one, jobs))
        elapsed = time.perf_counter() - t0
    finally:
        shutil.rmtree(work_root, ignore_errors=True)

    summary_def = summarize(cohort, arms, rows, arms[0])
    summary_core = (
        summarize(cohort, arms, rows, "empirical-core-v1")
        if "empirical-core-v1" in arms
        else None
    )

    print(
        f"\n[CLI {args.split}] targets={len(cohort)} seeds={len(seeds)} attempts/arm={len(cohort)*len(seeds)} "
        f"total_runs={len(rows)} wall={elapsed:.1f}s"
    )
    print(
        f"{'Arm':32s} | {'T1':>4s} {'%':>6s} {'T3':>4s} {'T9':>4s} {'MRR':>6s} | "
        f"{'Med ms':>7s} {'Ovhd%':>6s} | {'vs default (G/L, d pp, CI95)':>28s}"
    )
    print("-" * 116)
    for rec in summary_def:
        c = rec[f"vs_{arms[0]}"]
        print(
            f"{rec['arm']:32s} | {rec['top1']:4d} {rec['top1_pct']:6.2f} {rec['top3']:4d} {rec['top9']:4d} {rec['mrr']:6.4f} | "
            f"{rec['median_wall_ms']:7.1f} {rec['wall_overhead_pct']:+6.1f} | "
            f"{c['gains']:3d}/{c['losses']:<3d} {c['delta_pp']:+6.2f} [{c['ci95_pp'][0]:+5.2f},{c['ci95_pp'][1]:+5.2f}]"
        )

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(
        json.dumps(
            {
                "split": args.split,
                "cohort": cohort,
                "seeds": seeds,
                "arms": arms,
                "budget": args.budget,
                "wall_s": round(elapsed, 2),
                "summary_vs_default": summary_def,
                "summary_vs_core_v1": summary_core,
                "rows": rows,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"Wrote {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
