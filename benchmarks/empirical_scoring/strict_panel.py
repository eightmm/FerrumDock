"""Full strict CPU search, frozen PB139 wheel comparison. No shortened trajectories."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from compare_engines import atomic_json, digest, parse_poses
from run_throughput_bench import require

LIMIT = 0.00050001  # historical per-axis and affinity serialized comparison
FLAGS = '--cpp-search --vina-finalize --seed 42 --chains 8 --grid-threads 8 --cpu-workers 8 --dock-only'.split()


def historical(folder, arm):
    with (folder/'times.csv').open() as f:
        rows = [r for r in csv.DictReader(f) if r['arm'] == arm]
    require(len(rows) == len({r['target'] for r in rows}) == 139, 'incomplete history')
    files = {}
    for r in rows:
        target = r['target']
        require(re.fullmatch(r'[A-Za-z0-9_-]+', target) and
                [r[k] for k in ('repeat','seeds','chains','steps','exit')] == ['0','1','8','0','0'],
                'not full search')
        path = folder/f'{target}.{arm}.0'
        normalized = '\n'.join(path.read_text().splitlines()).encode()
        require(hashlib.sha256(normalized).hexdigest() == r['hash'], f'history drift {target}')
        files[target] = path
    return files


def compare(raw, order, upstream):
    require('numerics=cpp-search-audit\n' in raw and 'seed=42 chains=8 probe_steps=None Work {' in raw
            and 'finalization=vina127 ' in raw, 'not strict full search')
    work = dict((k,int(v)) for k,v in re.findall(r'(\w+): (\d+)', raw.split('Work {',1)[1].split('}',1)[0]))
    require(work['proposals'] > 0 and work['search_calls'] > 0, 'missing search effort')
    lines = [line for line in raw.splitlines() if line.startswith('rank=')]
    total = re.search(r'\btotal=(\d+)', raw)
    require(total and 0 < len(lines) <= int(total[1]) <= 9 and 0 < len(upstream) <= 9,
            'bad rank count')
    deltas = []
    for i, line in enumerate(lines, 1):
        rank, affinity, _, coords = line.split(maxsplit=3)
        require(rank == f'rank={i}' and affinity.startswith('affinity=') and coords.startswith('coords='), 'bad rank')
        score = float(affinity.split('=')[1])
        xyz = json.loads(coords[7:])
        require(math.isfinite(score) and len(xyz) == len(order) and all(len(v) == 3 and
                all(type(x) in (int,float) and math.isfinite(x) for x in v) for v in xyz), 'invalid pose')
        if i <= len(upstream):
            atoms, ref = upstream[i-1]
            require(atoms.keys() == order.keys() and ref is not None, 'atom serial or score drift')
            axis = max(abs(x-y) for serial,v in zip(order, xyz, strict=True)
                       for x,y in zip(v, atoms[serial][1], strict=True))
            deltas.append((axis, abs(score-ref)))
    matches = [max(pair) <= LIMIT for pair in deltas]
    first = next((i for i,x in enumerate(matches,1) if not x), None)
    if first is None and len(lines) != len(upstream):
        first = len(matches)+1
    return dict(stock_modes=len(upstream), rust_modes=len(lines), finalization_total=int(total[1]), matching_ranks=sum(matches),
                all_match=int(first is None), first_output_difference=first, rank_deltas=deltas, work=work)


def freeze(manifest, old, wheel):
    native, stock = historical(old, 'native'), historical(wheel, 'wheel')
    rows = [r for r in json.loads(manifest.read_text())['targets'] if r['prep_status'] == 'prepared']
    frozen = {}
    for row in rows:
        folder = Path(row['target_dir'])
        target = folder.name
        hashes = row['prepared_sha256']
        require(target not in frozen and {'receptor.pdbqt','ligand.pdbqt','box.json'} <= hashes.keys()
                and all(digest(folder/name) == h for name,h in hashes.items()), f'input drift: {target}')
        prev = native[target]
        ref = stock[target]
        report = compare(prev.read_text(), parse_poses(folder/'ligand.pdbqt')[0][0], parse_poses(ref))
        frozen[target] = dict(directory=str(folder), inputs=hashes, reference=str(ref), wheel_sha=digest(ref),
                              previous_sha=digest(prev), previous=report)
    require(len(frozen) == 139 and [sum(r['previous'][k] for r in frozen.values()) for k in
            ('stock_modes','rust_modes','matching_ranks','all_match')] == [1250,1249,801,89], 'baseline changed')
    return frozen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('manifest','old','wheel','out'):
        parser.add_argument(key, type=Path)
    parser.add_argument('--binary', type=Path, help='omit to verify and freeze only')
    a = parser.parse_args()
    frozen = freeze(a.manifest, a.old, a.wheel)
    a.out.mkdir()
    binary = a.binary.resolve() if a.binary else None
    sha = digest(binary) if binary else None
    atomic_json(a.out/'plan.json', dict(script=digest(__file__), binary=sha, flags=FLAGS,
                manifest=digest(a.manifest), targets=frozen, tolerance=LIMIT))
    if not binary:
        print('verified 139 historical rows; 89 exact targets at serialized precision')
        return 0
    records = []
    for target, source in frozen.items():
        folder, ref = Path(source['directory']), Path(source['reference'])
        cmd = [str(binary), str(folder), *FLAGS]
        rec = dict(target=target, cmd=cmd, returncode=None, status='failed', previous=source['previous']['all_match'])
        stdout = a.out/f'{target}.stdout'
        try:
            require(digest(binary) == sha and digest(ref) == source['wheel_sha'] and all(
                    digest(folder/name) == h for name,h in source['inputs'].items()), 'input drift')
            with stdout.open('xb') as out, (a.out/f'{target}.stderr').open('xb') as err:
                start = time.monotonic()
                try:
                    rec['returncode'] = subprocess.run(cmd, stdout=out, stderr=err, timeout=900).returncode
                finally:
                    rec['wall_s'] = time.monotonic() - start
            require(rec['returncode'] == 0, 'nonzero exit')
            rec.update(compare(stdout.read_text(), parse_poses(folder/'ligand.pdbqt')[0][0], parse_poses(ref)))
            rec.update(status='completed', sha=digest(stdout), same_as_previous=digest(stdout)==source['previous_sha'])
        except (OSError, subprocess.TimeoutExpired, ValueError, TypeError, KeyError, IndexError, OverflowError) as exc:
            rec['error'] = str(exc)
        records.append(rec)
        with (a.out/'attempts.jsonl').open('a') as f:
            print(json.dumps(rec, allow_nan=False),file=f)
    summary = dict(planned=139, completed=sum(r['status']=='completed' for r in records),
                   matched=sum(r.get('all_match',0) for r in records), same_as_previous=sum(r.get('same_as_previous',False) for r in records),
                   regressions=[r['target'] for r in records if r['previous'] and not r.get('all_match')])
    atomic_json(a.out/'summary.json', summary)
    print(summary)
    return 1 if summary['completed'] != 139 else 3 if summary['matched'] != 139 else 0


if __name__ == '__main__':
    raise SystemExit(main())
