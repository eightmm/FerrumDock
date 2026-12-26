#!/usr/bin/env python3
"""Properly powered P5b matched-budget sampling ablation on Panel v2 dev & held-out.

Compares under a strict 32,768 search evaluation cap (final output = 9 modes):
  - S00_vina_mc:                    default Vina MC (9 modes)
  - S01w_vina_mc_wide_emp_rank:     Vina MC + wide-pool (20) empirical-core-v1 -> 9 modes
  - S01r_vina_mc_wide_emp_refine:   Vina MC + wide-pool (20) + short empirical BFGS (32 evals) -> 9 modes
  - S02w_emp_accept_wide:           S02 empirical MC accept (T=1.5) + wide-pool (20) -> 9 modes
  - S03w_mixed_accept_wide:         S03 mixed 50/50 MC accept (T=1.35) + wide-pool (20) -> 9 modes
  - S05_multiconf_torsion_init:     low-strain diverse torsion conformer init + Vina MC + wide-pool -> 9 modes
  - S05r_multiconf_wide_emp_refine: low-strain diverse torsion conformer init + Vina MC + wide-pool + emp BFGS -> 9 modes
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import random
import statistics
import subprocess
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DEFAULT_ARMS = [
    "S00_vina_mc",
    "S01w_vina_mc_wide_emp_rank",
    "S01r_vina_mc_wide_emp_refine",
    "S02w_emp_accept_wide",
    "S03w_mixed_accept_wide",
    "S05_multiconf_torsion_init",
    "S05r_multiconf_wide_emp_refine",
]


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


def run_one(args: tuple) -> dict:
    binary, tdir, tid, arm, seed, max_evals = args
    box = json.loads((tdir / "box.json").read_bytes())
    cmd = [
        str(binary),
        str(tdir),
        *map(str, box["center"] + box["size"]),
        arm,
        str(seed),
        str(max_evals),
    ]
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=240
        )
        wall_ms = (time.perf_counter() - t0) * 1000.0
        if proc.returncode != 0:
            return {
                "target": tid,
                "arm": arm,
                "seed": seed,
                "status": "failed",
                "error": proc.stderr.strip()[-300:],
                "first_hit": 0,
                "top1_rmsd": float("nan"),
                "modes": 0,
                "total_evals": 0,
                "emp_evals": 0,
                "emp_refine_evals": 0,
                "emp_refine_accepted": 0,
                "multiconf_init_ms": 0.0,
                "search_ms": 0.0,
                "refine_ms": 0.0,
                "total_ms": round(wall_ms, 2),
            }
        rec = json.loads(proc.stdout.strip().splitlines()[-1])
        rec["target"] = tid
        rec["status"] = "ok"
        return rec
    except Exception as exc:
        return {
            "target": tid,
            "arm": arm,
            "seed": seed,
            "status": "failed",
            "error": repr(exc),
            "first_hit": 0,
            "top1_rmsd": float("nan"),
            "modes": 0,
            "total_evals": 0,
            "emp_evals": 0,
            "emp_refine_evals": 0,
            "emp_refine_accepted": 0,
            "multiconf_init_ms": 0.0,
            "search_ms": 0.0,
            "refine_ms": 0.0,
            "total_ms": 0.0,
        }


def summarize_arms(cohort: list[str], arms: list[str], rows: list[dict], baseline_arm: str) -> list[dict]:
    by_arm = {a: [r for r in rows if r["arm"] == a] for a in arms}
    base_pt: dict[str, list[int]] = {}
    for r in by_arm[baseline_arm]:
        base_pt.setdefault(r["target"], []).append(1 if r["status"] == "ok" and r["first_hit"] == 1 else 0)
    base_med_total = statistics.median(r["total_ms"] for r in by_arm[baseline_arm])

    summary = []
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
        med_search = statistics.median(r["search_ms"] for r in rs)
        med_refine = statistics.median(r["refine_ms"] for r in rs)
        med_total = statistics.median(r["total_ms"] for r in rs)
        med_evals = statistics.median(r["total_evals"] for r in rs)
        med_emp = statistics.median(r.get("emp_evals", 0) for r in rs)
        med_ref_ev = statistics.median(r.get("emp_refine_evals", 0) for r in rs)
        med_ref_acc = statistics.median(r.get("emp_refine_accepted", 0) for r in rs)
        med_mc_ms = statistics.median(r.get("multiconf_init_ms", 0.0) for r in rs)
        overhead_pct = 100.0 * (med_total - base_med_total) / base_med_total if base_med_total > 0 else 0.0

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
        summary.append(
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
                "median_search_ms": round(med_search, 1),
                "median_refine_ms": round(med_refine, 1),
                "median_multiconf_init_ms": round(med_mc_ms, 2),
                "median_total_ms": round(med_total, 1),
                "wall_overhead_pct": round(overhead_pct, 2),
                "median_total_evals": int(med_evals),
                "median_emp_evals": int(med_emp),
                "median_emp_refine_evals": int(med_ref_ev),
                "median_emp_refine_accepted": round(med_ref_acc, 1),
                f"vs_{baseline_arm}": {
                    "gains": g,
                    "losses": l,
                    "delta_pp": round(100.0 * (g - l) / n, 2),
                    "ci95_pp": ci,
                },
            }
        )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=REPO / "target/release/examples/p5_search_bench")
    parser.add_argument("--manifest", type=Path, default=REPO / "benchmarks/panel_v2/manifest.json")
    parser.add_argument("--targets-dir", type=Path, default=REPO / "data/local/panel_v2/targets")
    parser.add_argument("--split", choices=["dev", "held_out"], required=True)
    parser.add_argument("--seeds", type=str, default="42,43,44,45,46")
    parser.add_argument("--arms", type=str, default=",".join(DEFAULT_ARMS))
    parser.add_argument("--max-evals", type=int, default=32768)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args()

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    man = json.loads(args.manifest.read_text())
    cohort = sorted(k for k, v in man["targets"].items() if v["split"] == args.split)

    jobs = [
        (args.binary, args.targets_dir / t, t, arm, s, args.max_evals)
        for t in cohort
        for s in seeds
        for arm in arms
    ]
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        rows = list(ex.map(run_one, jobs))
    elapsed = time.perf_counter() - t0

    summary_s00 = summarize_arms(cohort, arms, rows, arms[0])
    summary_s01w = (
        summarize_arms(cohort, arms, rows, "S01w_vina_mc_wide_emp_rank")
        if "S01w_vina_mc_wide_emp_rank" in arms
        else None
    )

    print(
        f"\n[P5b {args.split}] targets={len(cohort)} seeds={len(seeds)} attempts/arm={len(cohort)*len(seeds)} "
        f"total_runs={len(rows)} wall={elapsed:.1f}s"
    )
    print(
        f"{'Arm':30s} | {'T1':>4s} {'%':>6s} {'T3':>4s} {'T9':>4s} {'MRR':>6s} | "
        f"{'Srch':>6s} {'Ref':>5s} {'Tot':>6s} {'Ovhd%':>6s} | {'vs S00 (G/L, d pp, CI95)':>28s}"
    )
    print("-" * 124)
    for rec in summary_s00:
        c = rec[f"vs_{arms[0]}"]
        print(
            f"{rec['arm']:30s} | {rec['top1']:4d} {rec['top1_pct']:6.2f} {rec['top3']:4d} {rec['top9']:4d} {rec['mrr']:6.4f} | "
            f"{rec['median_search_ms']:6.1f} {rec['median_refine_ms']:5.1f} {rec['median_total_ms']:6.1f} {rec['wall_overhead_pct']:+6.1f} | "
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
                "max_evals": args.max_evals,
                "wall_s": round(elapsed, 2),
                "summary_vs_s00": summary_s00,
                "summary_vs_s01w": summary_s01w,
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
