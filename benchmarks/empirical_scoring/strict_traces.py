"""Full CPU trajectories, first 16 proposals observed; diagnostic C++ driver is external."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import time

from strict_panel import atomic_json, digest, require, FLAGS


def run(target, source, out, ref, cpp):
    folder = Path(source['directory'])
    box = json.loads((folder/'box.json').read_text())
    base = FLAGS.copy()
    index = base.index('--cpu-workers')
    del base[index:index+2]  # observed CPU search requires serial chains
    commands = {'cpp':[str(cpp), str(folder), '42', *map(str,box['center']+box['size']), '8', '0'],
                'serial':[str(ref), str(folder), *base],
                'observed':[str(ref), str(folder), *base, '--trace-prefix']}
    rows = []
    for arm, cmd in commands.items():
        path = out/f'{target}.{arm}'
        log = out/f'{target}.{arm}.stderr'
        rec = dict(target=target, arm=arm, cmd=cmd, returncode=None)
        start = time.monotonic()
        try:
            require(all(digest(folder/key)==value for key,value in source['inputs'].items()), 'input drift')
            with path.open('xb') as stdout, log.open('xb') as stderr:
                rec['returncode'] = subprocess.run(cmd, stdout=stdout, stderr=stderr, timeout=1800).returncode
            rec.update(stdout_sha=digest(path), stderr_sha=digest(log))
        except (subprocess.TimeoutExpired, OSError, ValueError) as error:
            rec['error'] = str(error)
        rec['wall_s'] = time.monotonic()-start
        rows.append(rec)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ['full','ref','cpp','out']:
        p.add_argument(name, type=Path)
    p.add_argument('--workers', type=int, default=5)
    a = p.parse_args()
    plan = json.loads((a.full/'plan.json').read_text())
    require(plan['binary'] == digest(a.ref) and plan['flags']==FLAGS, 'full-search build mismatch')
    rows = [json.loads(s) for s in (a.full/'attempts.jsonl').read_text().splitlines()]
    require(len(rows)==len({r['target'] for r in rows})==139 and all(r['status']=='completed' and
            r['sha']==digest(a.full/(r['target']+'.stdout')) for r in rows), 'invalid original run')
    selected = sorted(r['target'] for r in rows if not r['all_match'])
    controls = sorted(r['target'] for r in rows if r['all_match'])[:4]
    a.out.mkdir()
    atomic_json(a.out/'plan.json',dict(full=digest(a.full/'plan.json'), attempts=digest(a.full/'attempts.jsonl'),
                binary=digest(a.ref), driver=digest(a.cpp), script=digest(__file__), workers=a.workers,
                mismatches=selected, controls=controls))
    failed = 0
    with ThreadPoolExecutor(max_workers=a.workers) as pool, (a.out/'attempts.jsonl').open('x') as stream:
        for attempts in pool.map(lambda t: run(t,plan['targets'][t],a.out,a.ref,a.cpp), controls+selected):
            for rec in attempts:
                failed += rec['returncode'] != 0
                print(json.dumps(rec,allow_nan=False), file=stream, flush=True)
    print(len(selected), 'mismatches;', len(controls), 'controls;', failed, 'failed attempts')
    return int(failed != 0)


if __name__ == '__main__':
    raise SystemExit(main())
