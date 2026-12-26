#!/usr/bin/env python3
"""Controlled P5 matched-budget search ablation across 24 stratified Panel v2 dev targets."""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import sys
import random
import statistics
import subprocess
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(REPO/'benchmarks'))
from compare_engines import atomic_json, digest

ROLE_ARMS = ['R0_score_control', 'R1_accept_only', 'R2_retain_only']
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


def run_one(args: tuple, *, cap_search_and_final=False, wide_control=False) -> dict:
    binary, tdir, tid, arm, seed, max_evals, *logs = args
    box = json.loads((tdir / "box.json").read_bytes())
    cmd = [
        str(binary),
        str(tdir),
        *map(str, box["center"] + box["size"]),
        arm,
        str(seed),
        str(max_evals),
    ]
    if cap_search_and_final:
        cmd.append('--cap-search-and-final')
    start = time.perf_counter()
    stdout,stderr,code = '', '', None
    rec = dict(target=tid,arm=arm,seed=seed,max_evals=max_evals,status='failed',first_hit=0,
               top1_rmsd=None,best_rmsd=None,modes=0)
    try:
        proc = subprocess.run(cmd,capture_output=True,text=True,timeout=240 if wide_control else 180)
        stdout,stderr,code = proc.stdout,proc.stderr,proc.returncode
        if code:
            raise ValueError(f'child exit {code}')
        result = json.loads(stdout.strip().splitlines()[-1])
        if not isinstance(result,dict) or any(result.get(k)!=rec[k] for k in ('seed','arm','max_evals')):
            raise ValueError('wrong arm, seed, or budget')
        json.dumps(result,allow_nan=False)
        for k in ('first_hit','modes','total_evals','proposals','clash_rejected','fast_min','full_ref',
                  'emp_evals','clash_audit_checked','clash_audit_better'):
            if type(result[k]) is not int or result[k]<0:
                raise ValueError(f'invalid counter: {k}')
        calls = ('screen_evals','fast_evals','full_evals','emp_evals','audit_evals','final_evals','fast_promotions')
        if any(type(result[k]) is not int or result[k]<0 for k in calls):
            raise ValueError('invalid evaluation breakdown')
        if sum(result[k] for k in calls[:-1])!=result['total_evals'] or result['fast_promotions']>result['fast_min']:
            raise ValueError('inconsistent evaluation or promotion count')
        work = result['total_evals']
        if wide_control:
            fields = ['search_evals', 'post_evals', 'emp_refine_evals', 'emp_refine_accepted']
            if arm != 'S00_vina_mc':
                fields.extend(['baseline_evals', 'verification_evals'])
                if result['search_and_final_capped'] is not cap_search_and_final:
                    raise ValueError('wrong budget policy')
            if any(type(result[k]) is not int or result[k] < 0 for k in fields):
                raise ValueError('invalid wide control counters')
            checks = result.get('verification_evals', 0)
            baselines = result.get('baseline_evals', 0)
            final = 2*result['post_evals'] + result['emp_refine_evals'] + baselines + checks
            if not (result['emp_refine_accepted'] <= checks <= baselines <= 20 and
                    final == result['final_evals'] and result['search_evals'] + final == work):
                raise ValueError('inconsistent final work')
            if arm.endswith('_emp_refine'):
                if result['post_evals'] or baselines < result['modes'] or result['emp_refine_evals'] > 32*baselines:
                    raise ValueError('invalid refinement roster')
            elif (baselines or result['emp_refine_evals'] or result['post_evals'] > 20 or
                  (arm != 'S00_vina_mc' and result['post_evals'] < result['modes'])):
                raise ValueError('invalid rerank roster')
            for field in ('refine_ms', 'multiconf_init_ms'):
                if type(result[field]) not in (int, float) or result[field] < 0:
                    raise ValueError('invalid wide control timing')
            if not cap_search_and_final:
                work = result['search_evals']
        if work>max_evals or result['first_hit']>result['modes'] or result['modes']>9:
            raise ValueError('evaluation cap or rank out of range')
        for k in ('search_ms','total_ms'):
            if type(result[k]) not in (float,int) or result[k]<0:
                raise ValueError('invalid timing')
        for k in ('top1_rmsd','best_rmsd'):
            if result['modes']:
                if type(result[k]) not in (float,int) or not math.isfinite(result[k]) or result[k]<0:
                    raise ValueError('invalid RMSD')
            elif result[k] is not None:
                raise ValueError('empty archive requires null RMSD')
        rec.update(result,target=tid,status='completed' if result['modes'] else 'no_valid_pose')
        if not result['modes']:
            rec['reason'] = result.get('reason') or 'empty candidate archive'
    except subprocess.TimeoutExpired as exc:
        stdout,stderr = [(s.decode(errors='replace') if isinstance(s,bytes) else s or '') for s in (exc.stdout,exc.stderr)]
        rec['reason'] = 'timeout'
    except (ValueError,KeyError,IndexError,TypeError,OSError) as exc:
        rec['reason'] = str(exc)
    rec.update(returncode=code,wall_s=time.perf_counter()-start,command=cmd)
    if logs:
        stem = logs[0]/f'{tid}-{seed}-{arm}'
        stem.with_suffix('.stdout').write_text(stdout)
        stem.with_suffix('.stderr').write_text(stderr)
    return rec


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=REPO / "target/release/examples/p5_search_bench")
    parser.add_argument("--manifest", type=Path, default=REPO / "benchmarks/panel_v2/manifest.json")
    parser.add_argument("--targets-dir", type=Path, default=REPO / "data/local/panel_v2/targets")
    parser.add_argument("--max-evals", type=int, default=32768)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--out-dir", type=Path, default=REPO / "benchmarks/results/p5_search_ablation_2026-12-23")
    parser.add_argument('--role-controls', action='store_true', help='run three equal-score-cost controls instead of the historical six arms')
    args = parser.parse_args()
    arms = ROLE_ARMS if args.role_controls else ARMS
    comparison = 'vs_r0' if args.role_controls else 'vs_s00'

    man = json.loads(args.manifest.read_text())
    dev_targets = sorted(k for k, v in man["targets"].items() if v["split"] == "dev")
    # Pick 24 evenly spaced stratified targets across dev list deterministically
    step = len(dev_targets) / 24.0
    cohort = [dev_targets[int(i * step)] for i in range(24)]

    if len(set(cohort))!=24 or len(dev_targets)!=82 or args.max_evals<=0 or args.workers<=0:
        parser.error('expected 24 unique targets of 82 dev and positive budget/workers')
    for t in cohort:
        for name,info in man['targets'][t]['files'].items():
            if digest(args.targets_dir/t/name)!=info['sha256']:
                raise ValueError(f'input drift: {t}/{name}')
    args.out_dir.mkdir(parents=True,exist_ok=False)
    logs = args.out_dir/'logs'
    logs.mkdir()
    binary_sha = digest(args.binary)
    atomic_json(args.out_dir/'plan.json',dict(binary=binary_sha,manifest=digest(args.manifest),cohort=cohort,
                arms=arms,seeds=SEEDS,max_evals=args.max_evals,workers=args.workers))
    jobs = [
        (args.binary, args.targets_dir / t, t, arm, s, args.max_evals, logs)
        for t in cohort
        for s in SEEDS
        for arm in arms
    ]
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        rows = []
        with (args.out_dir/'attempts.jsonl').open('x') as stream:
            for row in ex.map(run_one,jobs):
                stream.write(json.dumps(row,allow_nan=False)+'\n')
                stream.flush()
                rows.append(row)
    expected = 24 * len(SEEDS) * len(arms)
    if len(rows)!=expected or len({(r['target'],r['arm'],r['seed']) for r in rows})!=expected or digest(args.binary)!=binary_sha:
        raise ValueError('incomplete trial set or executable drift')
    elapsed = time.perf_counter() - t0
    print(f"[P5 DONE] runs={len(rows)} wall={elapsed:.1f}s targets={len(cohort)} seeds={SEEDS} cap={args.max_evals}")

    by_arm = {a: [r for r in rows if r["arm"] == a] for a in arms}
    base_pt = {}
    for r in by_arm[arms[0]]:
        base_pt.setdefault(r["target"], []).append(1 if r["first_hit"] == 1 else 0)

    summary = []
    print(
        f"{'Arm':25s} | {'T1':>4s} {'%':>6s} {'T3':>3s} {'T9':>3s} {'MRR':>6s} | "
        f"{'Med ms':>6s} {'Evals':>6s} {'Clash%':>6s} {'Promo%':>6s} {'EmpEv':>5s} | {comparison:>10s} (G/L, d pp, CI95)"
    )
    print("-" * 130)
    for arm in arms:
        rs = by_arm[arm]
        n = len(rs)
        t1 = sum(1 for r in rs if r["first_hit"] == 1)
        t3 = sum(1 for r in rs if 0 < r["first_hit"] <= 3)
        t9 = sum(1 for r in rs if 0 < r["first_hit"] <= 9)
        mrr = sum(1.0 / r["first_hit"] if r["first_hit"] > 0 else 0.0 for r in rs) / n
        measured = [r for r in rs if r['status']!='failed']
        med_ms = statistics.median(r['search_ms'] for r in measured) if measured else None
        med_ev = statistics.median(r['total_evals'] for r in measured) if measured else None
        tot_prop = sum(r['proposals'] for r in measured)
        tot_clash = sum(r['clash_rejected'] for r in measured)
        tot_fast = sum(r['fast_min'] for r in measured)
        tot_full = sum(r['fast_promotions'] for r in measured)
        clash_pct = 100.0 * tot_clash / tot_prop if tot_prop else 0.0
        promo_pct = 100.0 * tot_full / tot_fast if tot_fast else None
        med_emp = statistics.median(r['emp_evals'] for r in measured) if measured else None
        audit_chk = sum(r['clash_audit_checked'] for r in measured)
        audit_bet = sum(r['clash_audit_better'] for r in measured)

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
            'failed': n-len(measured),
            'no_valid_pose':sum(r['status']=='no_valid_pose' for r in rs),
            'median_search_ms':med_ms,
            'median_total_evals':med_ev,
            "clash_reject_pct": round(clash_pct, 2),
            "clash_audit_checked": audit_chk,
            "clash_audit_better_than_best": audit_bet,
            'fast_to_full_promo_pct':promo_pct,
            'median_emp_evals':med_emp,
            comparison: {"gains": g, "losses": l, "delta_pp": round(100.0 * (g - l) / n, 2), "ci95_pp": ci},
        }
        summary.append(rec)
        print(
            f"{arm:25s} | {t1:4d} {rec['top1_pct']:6.2f} {t3:3d} {t9:3d} {mrr:6.4f} | "
            f"{med_ms!s:>6} {med_ev!s:>6} {clash_pct:6.1f} {promo_pct!s:>6} {med_emp!s:>5} | "
            f"{g:3d}/{l:<3d} {rec[comparison]['delta_pp']:+6.2f} [{ci[0]:+5.2f},{ci[1]:+5.2f}]"
        )

    atomic_json(args.out_dir/'summary.json',dict(cohort=cohort,seeds=SEEDS,max_evals=args.max_evals,
                wall_s=elapsed,summary=summary,rows=rows))
    return int(any(r['failed'] for r in summary))


if __name__ == "__main__":
    raise SystemExit(main())
