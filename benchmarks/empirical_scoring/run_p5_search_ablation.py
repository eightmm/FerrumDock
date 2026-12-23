#!/usr/bin/env python3
"""Controlled P5 matched-budget search ablation across 24 stratified Panel v2 dev targets."""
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
ARMS = [
    "S00_vina_mc",
    "S01_vina_mc_emp_rank",
    "S02_emp_accept",
    "S03_mixed_accept",
    "S04_clash_fast_full_emp",
    "S04b_fast_full_only",
]
SEEDS = [42, 43, 44]


def bootstrap_ci_pp(
    per_target_deltas: list[tuple[int, int]], n_draws: int = 10000, seed: int = 20261223
) -> list[float]:
    rng = random.Random(seed)
    k = len(per_target_deltas)
    means = [d / n for d, n in per_target_deltas]
    draws = [100.0 * sum(means[rng.randrange(k)] for _ in range(k)) / k for _ in range(n_draws)]
    draws.sort()
    return [round(draws[int(0.025 * (n_draws - 1))], 2), round(draws[int(0.975 * (n_draws - 1))], 2)]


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
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True, timeout=180)
    rec = json.loads(proc.stdout.strip().splitlines()[-1])
    rec["target"] = tid
    return rec


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=REPO / "target/release/examples/p5_search_bench")
    parser.add_argument("--manifest", type=Path, default=REPO / "benchmarks/panel_v2/manifest.json")
    parser.add_argument("--targets-dir", type=Path, default=REPO / "data/local/panel_v2/targets")
    parser.add_argument("--max-evals", type=int, default=32768)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--out-dir", type=Path, default=REPO / "benchmarks/results/p5_search_ablation_2026-12-23")
    args = parser.parse_args()

    man = json.loads(args.manifest.read_text())
    dev_targets = sorted(k for k, v in man["targets"].items() if v["split"] == "dev")
    # Pick 24 evenly spaced stratified targets across dev list deterministically
    step = len(dev_targets) / 24.0
    cohort = [dev_targets[int(i * step)] for i in range(24)]

    jobs = [
        (args.binary, args.targets_dir / t, t, arm, s, args.max_evals)
        for t in cohort
        for s in SEEDS
        for arm in ARMS
    ]
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        rows = list(ex.map(run_one, jobs))
    elapsed = time.perf_counter() - t0
    print(f"[P5 DONE] runs={len(rows)} wall={elapsed:.1f}s targets={len(cohort)} seeds={SEEDS} cap={args.max_evals}")

    by_arm = {a: [r for r in rows if r["arm"] == a] for a in ARMS}
    base_pt = {}
    for r in by_arm["S00_vina_mc"]:
        base_pt.setdefault(r["target"], []).append(1 if r["first_hit"] == 1 else 0)

    summary = []
    print(
        f"{'Arm':25s} | {'T1':>4s} {'%':>6s} {'T3':>3s} {'T9':>3s} {'MRR':>6s} | "
        f"{'Med ms':>6s} {'Evals':>6s} {'Clash%':>6s} {'Promo%':>6s} {'EmpEv':>5s} | {'vs S00 (G/L, d pp, CI95)':>28s}"
    )
    print("-" * 130)
    for arm in ARMS:
        rs = by_arm[arm]
        n = len(rs)
        t1 = sum(1 for r in rs if r["first_hit"] == 1)
        t3 = sum(1 for r in rs if 0 < r["first_hit"] <= 3)
        t9 = sum(1 for r in rs if 0 < r["first_hit"] <= 9)
        mrr = sum(1.0 / r["first_hit"] if r["first_hit"] > 0 else 0.0 for r in rs) / n
        med_ms = statistics.median(r["search_ms"] for r in rs)
        med_ev = statistics.median(r["total_evals"] for r in rs)
        tot_prop = sum(r["proposals"] for r in rs)
        tot_clash = sum(r["clash_rejected"] for r in rs)
        tot_fast = sum(r["fast_min"] for r in rs)
        tot_full = sum(r["full_ref"] for r in rs)
        clash_pct = 100.0 * tot_clash / tot_prop if tot_prop else 0.0
        promo_pct = 100.0 * tot_full / tot_fast if tot_fast else 100.0
        med_emp = statistics.median(r["emp_evals"] for r in rs)
        audit_chk = sum(r["clash_audit_checked"] for r in rs)
        audit_bet = sum(r["clash_audit_better"] for r in rs)

        pt = {}
        for r in rs:
            pt.setdefault(r["target"], []).append(1 if r["first_hit"] == 1 else 0)
        g = l = 0
        per_t = []
        for t in cohort:
            dl = [a - b for a, b in zip(pt[t], base_pt[t])]
            g += sum(1 for x in dl if x == 1)
            l += sum(1 for x in dl if x == -1)
            per_t.append((sum(dl), len(dl)))
        ci = bootstrap_ci_pp(per_t)
        rec = {
            "arm": arm,
            "n": n,
            "top1": t1,
            "top1_pct": round(100.0 * t1 / n, 2),
            "top3": t3,
            "top9": t9,
            "mrr": round(mrr, 4),
            "median_search_ms": round(med_ms, 1),
            "median_total_evals": int(med_ev),
            "clash_reject_pct": round(clash_pct, 2),
            "clash_audit_checked": audit_chk,
            "clash_audit_better_than_best": audit_bet,
            "fast_to_full_promo_pct": round(promo_pct, 2),
            "median_emp_evals": int(med_emp),
            "vs_s00": {"gains": g, "losses": l, "delta_pp": round(100.0 * (g - l) / n, 2), "ci95_pp": ci},
        }
        summary.append(rec)
        print(
            f"{arm:25s} | {t1:4d} {rec['top1_pct']:6.2f} {t3:3d} {t9:3d} {mrr:6.4f} | "
            f"{med_ms:6.1f} {int(med_ev):6d} {clash_pct:6.1f} {promo_pct:6.1f} {int(med_emp):5d} | "
            f"{g:3d}/{l:<3d} {rec['vs_s00']['delta_pp']:+6.2f} [{ci[0]:+5.2f},{ci[1]:+5.2f}]"
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "summary.json").write_text(
        json.dumps({"cohort": cohort, "seeds": SEEDS, "max_evals": args.max_evals, "wall_s": round(elapsed, 2), "summary": summary, "rows": rows}, indent=2) + "\n"
    )
    print(f"Wrote {args.out_dir / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
