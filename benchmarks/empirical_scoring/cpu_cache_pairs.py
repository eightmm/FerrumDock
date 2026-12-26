"""Paired, cold CPU screens. Measure preparation plus empirical work together."""
import argparse
import json
from pathlib import Path
import random
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from compare_engines import digest, atomic_json
from run_throughput_bench import Runner, require, REPO


def workload():
    tasks = []
    for target in ('10gs', '1stp', '3ptb', '1hsg'):
        f = REPO / 'fixtures/pdb_complexes' / target
        for seed in range(42, 58):
            tasks.append(dict(task_id=f'{target}-{seed}', seed=seed, receptor=str(f/'receptor.fdmol'),
                              ligand=str(f/'ligand.fdmol'), box_json=str(f/'box.json')))
    return tasks


def validate(folder, tasks):
    manifest = json.loads((folder/'batch_manifest.json').read_text())
    require(manifest['configuration']['backend'] == 'cpu', 'not CPU')
    rows = []
    for task, r in zip(tasks, manifest['tasks'], strict=True):
        require(r['status'] == 'completed' and r['evaluations_complete'] and r['device_ordinal'] is None,
                'incomplete CPU task')
        require(r['task_id'] == task['task_id'] and r['seed'] == task['seed'], 'wrong task')
        path = folder / 'tasks' / r['task_id']
        rows.append(dict(id=r['task_id'], seed=r['seed'], calls=r['total_evaluations'],
                         empirical=r['empirical_evaluations'], modes=r['modes_written'],
                         hashes=[digest(path/name) for name in ('scores.tsv', 'poses.pdbqt', 'poses.sdf')]))
    st = manifest['stage_timing_ms']
    return rows, dict(prepare_ms=st['prepare_ms_total'], empirical_ms=st['empirical_ms_total'],
                      combined_ms=st['prepare_ms_total'] + st['empirical_ms_total'])


def paired(rows, key):
    ratios = [100 * (r['B'][key]/r['A'][key]-1) for r in rows]
    rng = random.Random(20261226)
    bootstrap = sorted(statistics.median(rng.choices(ratios, k=len(rows))) for _ in range(10000))
    ci = [bootstrap[int(q * (len(bootstrap) - 1))] for q in (0.025, 0.975)]
    return dict(paired_delta_pct=statistics.median(ratios), ci95=ci,
                medians={k: statistics.median(r[k][key] for r in rows) for k in 'AB'},
                variance={k: statistics.variance(r[k][key] for r in rows) for k in 'AB'})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for field in ('base', 'candidate', 'out'):
        p.add_argument(field, type=Path)
    p.add_argument('--pairs', type=int, default=10)
    args = p.parse_args()
    require(args.pairs >= 2 and args.pairs % 2 == 0, 'even pair count required')
    binaries = {'A': args.base.resolve(), 'B': args.candidate.resolve()}
    hashes = {k: digest(v) for k, v in binaries.items()}
    out = args.out.resolve()
    out.mkdir()
    tasks = workload()
    manifest = out / 'input.json'
    atomic_json(manifest, dict(schema_version='fd-screen-manifest-v1', tasks=tasks))
    flags = ['screen', '--manifest', str(manifest), '--backend', 'cpu', '--cpu-threads', '1',
             '--exhaustiveness', '8', '--mc-steps', '4', '--local-evals', '32', '--num-modes', '3',
             '--pose-ranking', 'empirical-core-v1', '--pose-ranking-pool', '8', '--max-inflight', '8']
    atomic_json(out/'plan.json', dict(binaries=hashes, script=digest(__file__), flags=flags,
                manifest=digest(manifest), pairs=args.pairs, warmups=1))
    runner = Runner(out, timeout_s=300)
    reference = None
    results = []
    for rep in range(args.pairs + 1):
        pair = {}
        for arm in ('AB' if rep == 0 or rep % 2 else 'BA'):
            name = f'{rep:03}-{arm}'
            folder = out / name
            require(digest(binaries[arm]) == hashes[arm], 'binary drift')
            record = runner.attempt(name, [str(binaries[arm]), *flags, '--out-dir', str(folder)])
            rows, stats = validate(folder, tasks)
            if reference is None:
                reference = rows
                atomic_json(out/'science.json', rows)
            require(reference == rows, f'{name}: changed outputs or work')
            pair[arm] = dict(stats, wall_ms=record['wall_ms'], rss_mib=record['peak_rss_mib'])
        with (out/'pairs.jsonl').open('a') as stream:
            print(json.dumps(dict(rep=rep, warmup=not rep, values=pair), allow_nan=False), file=stream)
        if rep:
            results.append(pair)
    report = {key: paired(results, key) for key in results[0]['A']}
    atomic_json(out/'summary.json', report)
    print(json.dumps(report, allow_nan=False))


if __name__ == '__main__':
    main()
