#!/usr/bin/env python3
"""P5b: wide-pool and initialization controls on Panel v2.

The historical budget is search-only. --cap-search-and-final reserves the
worst-case final work before MC. Neither counts conformer construction as a
search call; its elapsed time is included in the process wall measurement.
"""
import argparse
import concurrent.futures
from functools import partial
import json
from pathlib import Path
import statistics
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_p5_search_ablation as p5

REPO = p5.REPO
DEFAULT_ARMS = [
    'S00_vina_mc', 'S01w_vina_mc_wide_emp_rank', 'S01r_vina_mc_wide_emp_refine',
    'S02w_emp_accept_wide', 'S03w_mixed_accept_wide', 'S05_multiconf_torsion_init',
    'S05r_multiconf_wide_emp_refine',
]


def run_one(args, *, strict=False):
    row = p5.run_one(args, cap_search_and_final=strict, wide_control=True)
    if row['status'] == 'completed':
        row['status'] = 'ok'
    return row


def summarize_arms(cohort, arms, rows, baseline_arm):
    seeds = sorted({r['seed'] for r in rows})
    index = {(r['arm'], r['target'], r['seed']): r for r in rows}
    expected = {(a, t, s) for a in arms for t in cohort for s in seeds}
    if not expected or index.keys() != expected or len(index) != len(rows):
        raise ValueError('missing, duplicate or unexpected attempt')

    def hit(arm, t, s):
        r = index[arm, t, s]
        return int(r['status'] == 'ok' and r['first_hit'] == 1)

    def wall(arm):
        return statistics.median(index[arm, t, s]['wall_s'] for t in cohort for s in seeds)

    baseline_wall = wall(baseline_arm)
    summary = []
    for arm in arms:
        attempts = [index[arm, t, s] for t in cohort for s in seeds]
        n = len(attempts)
        ranks = [r['first_hit'] if r['status'] == 'ok' else 0 for r in attempts]
        failed = sum(r['status'] == 'failed' for r in attempts)
        med = wall(arm)
        rec = dict(arm=arm, n=n, failures=failed,
                   no_pose=sum(r['status'] == 'no_valid_pose' for r in attempts),
                   mrr=round(sum(1/k for k in ranks if k)/n, 4), median_wall_s=med,
                   wall_overhead_pct=round(100*(med/baseline_wall-1), 2) if baseline_wall else None)
        for depth in (1, 3, 9):
            hits = sum(0 < k <= depth for k in ranks)
            rec[f'top{depth}'] = hits
            rec[f'top{depth}_pct'] = round(100*hits/n, 2)
        for field in ('search_ms','refine_ms','multiconf_init_ms','total_ms','total_evals',
                      'emp_evals','emp_refine_evals','emp_refine_accepted','search_evals','final_evals'):
            rec['median_'+field] = None if failed else statistics.median(r[field] for r in attempts)
        if failed:
            rec['missing_medians_reason'] = 'incomplete attempt telemetry'
        diffs = [[hit(arm, t, s) - hit(baseline_arm, t, s) for s in seeds] for t in cohort]
        gains = sum(d.count(1) for d in diffs)
        losses = sum(d.count(-1) for d in diffs)
        rec['vs_'+baseline_arm] = dict(gains=gains, losses=losses, delta_pp=round(100*(gains-losses)/n, 2),
            ci95_pp=p5.bootstrap_ci_pp([(sum(d), len(d)) for d in diffs], seed=20261224))
        summary.append(rec)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', type=Path, default=REPO/'target/release/examples/p5_search_bench')
    parser.add_argument('--manifest', type=Path, default=REPO/'benchmarks/panel_v2/manifest.json')
    parser.add_argument('--targets-dir', type=Path, default=REPO/'data/local/panel_v2/targets')
    parser.add_argument('--split', choices=['dev','held_out'], required=True)
    parser.add_argument('--seeds', default='42,43,44,45,46')
    parser.add_argument('--arms', default=','.join(DEFAULT_ARMS))
    parser.add_argument('--max-evals', type=int, default=32768)
    parser.add_argument('--workers', type=int, default=16)
    parser.add_argument('--out-json', type=Path, required=True)
    parser.add_argument('--cap-search-and-final', action='store_true')
    args = parser.parse_args()
    seeds = [int(s) for s in args.seeds.split(',')]
    arms = [a.strip() for a in args.arms.split(',')]
    if (not set(arms) <= set(DEFAULT_ARMS) or len(set(arms)) != len(arms) or
            len(set(seeds)) != len(seeds) or min(seeds) < 0 or args.max_evals <= 0 or args.workers <= 0):
        parser.error('invalid arm, seed, evaluation or worker setting')
    targets = json.loads(args.manifest.read_text())['targets']
    cohort = sorted(t for t, v in targets.items() if v['split'] == args.split)
    if len(cohort) != {'dev':82, 'held_out':39}[args.split] or args.out_json.exists():
        parser.error('expected complete split and new output path')
    for t in cohort:
        if not t.isalnum() or len(t) != 4:
            parser.error('invalid target ID')
        for name, info in targets[t]['files'].items():
            if p5.digest(args.targets_dir/t/name) != info['sha256']:
                parser.error(f'input drift: {t}/{name}')
    root = args.out_json.with_name(args.out_json.name+'.run')
    root.mkdir(parents=True)
    logs = root/'logs'
    logs.mkdir()
    plan = dict(split=args.split, cohort=cohort, seeds=seeds, arms=arms, max_evals=args.max_evals,
                cap_search_and_final=args.cap_search_and_final, binary=p5.digest(args.binary),
                manifest=p5.digest(args.manifest), workers=args.workers)
    p5.atomic_json(root/'plan.json', plan)
    jobs = [(args.binary, args.targets_dir/t, t, a, s, args.max_evals, logs)
            for t in cohort for s in seeds for a in arms]
    start = time.perf_counter()
    rows = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool, (root/'attempts.jsonl').open('x') as f:
        for r in pool.map(partial(run_one, strict=args.cap_search_and_final), jobs):
            print(json.dumps(r, allow_nan=False), file=f, flush=True)
            rows.append(r)
    elapsed = time.perf_counter()-start
    if p5.digest(args.binary) != plan['binary'] or len(rows) != len(jobs):
        raise ValueError('binary drift or incomplete attempts')
    summary = summarize_arms(cohort, arms, rows, arms[0])
    wide = 'S01w_vina_mc_wide_emp_rank'
    other = summarize_arms(cohort, arms, rows, wide) if wide in arms else None
    with args.out_json.open('x') as f:
        json.dump(dict(plan, wall_s=elapsed, summary_vs_s00=summary, baseline=arms[0],
                       summary_vs_s01w=other, rows=rows), f, indent=2, allow_nan=False)
        f.write('\n')
    print(json.dumps(summary, allow_nan=False))
    return int(any(r['failures'] for r in summary))


if __name__ == '__main__':
    raise SystemExit(main())
