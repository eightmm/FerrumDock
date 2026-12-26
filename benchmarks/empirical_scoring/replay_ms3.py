"""Fresh ordered MS3 screen, compared with Q23 inputs/work and Q24 guarded IDs."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import time


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atoms(path):
    return [[line for line in part.splitlines() if line.startswith(('ATOM  ', 'HETATM'))]
            for part in path.read_text().split('MODEL')[1:]]


def structures(path):
    # Ignore titles and rank-dependent properties, not coordinates or graph.
    blocks = path.read_text().split('$$$$')
    assert len(blocks) == 10 and not blocks[-1].strip()
    result = []
    for block in blocks[:-1]:
        lines = block.lstrip('\r\n').splitlines()
        stop = lines.index('M  END')
        assert stop > 4
        result.append(tuple(lines[3:stop]))
    return result


def main(binary, data, out):
    if not __debug__:
        raise RuntimeError('assertions required')
    prev = data / 'quality23/ordered1'
    guarded = data / 'quality24/guard2/candidates.csv'
    with guarded.open() as f:
        expected = {r['target'] + '__s' + r['seed']: r for r in csv.DictReader(f)
                    if r['model'] == 'metal_strain' and r['reorder_first'] == '3'}
    prior = {r['task_id']: r for r in read(prev/'sealed.json') if r['arm'] == 'G1'}
    tasks = [t for part in range(2) for t in read(prev/f'part{part}.json')['tasks']]
    assert {t['task_id'] for t in tasks} == set(expected) == set(prior) and len(tasks) == len(prior) == 1540
    flags = read(prev/'plan.json')['flags'] + ['--pose-ranking', 'empirical-core-v1-ms3', '--pose-ranking-pool', '20']
    out.mkdir()
    digest = sha(binary)
    (out/'plan.json').write_text(json.dumps(dict(binary=digest, guard=sha(guarded), flags=flags)))
    rows = []
    for name, items in [('warmup', tasks[:5]), ('full', tasks)]:
        manifest = out / (name + '.json')
        manifest.write_text(json.dumps(dict(tasks=items)))
        dest = out / name
        assert sha(binary) == digest
        with (out/(name+'.log')).open('x') as log:
            start = time.monotonic()
            subprocess.run([binary, *flags, '--manifest', manifest, '--out-dir', dest], check=True, stdout=log, stderr=log)
            wall = time.monotonic() - start
        batch = read(dest/'batch_manifest.json')
        assert batch['configuration']['ordered_pair_gradients']
        for item in items:
            key = item['task_id']
            folder = dest/'tasks'/key
            ref = Path(prior[key]['task_dir'])
            assert sha(ref/'manifest.json') == prior[key]['sha256']
            x,y = read(folder/'manifest.json'), read(ref/'manifest.json')
            effort = x['effort'].copy()
            calls = effort.pop('empirical_evaluations')
            assert x['status'] == 'completed' and effort == y['effort'] and x['inputs'] == y['inputs'], key
            assert 'empirical-core-v1-ms3' in x['configuration']['empirical_policy'] and calls == 43
            old, new = [[p['candidate_id'] for p in z['poses']] for z in (y,x)]
            r = expected[key]
            assert new == [int(r[f'id{k}']) for k in range(1,10)], (key,new)
            assert sorted(old[:3]) == sorted(new[:3]) and old[3:] == new[3:]
            for p,z in [(folder,x),(ref,y)]:
                for artifact in ('poses.pdbqt', 'poses.sdf'):
                    assert sha(p/artifact) == next(a['sha256'] for a in z['artifacts'] if a['name']==artifact)
            orig = structures(ref/'poses.sdf')
            assert structures(folder/'poses.sdf') == [orig[old.index(i)] for i in new],key
            a,b = atoms(ref/'poses.pdbqt'),atoms(folder/'poses.pdbqt')
            assert len(a)==len(b)==9 and all(a) and b==[a[old.index(i)] for i in new],key
            assert all(p['intramolecular_reference']==x['poses'][0]['intramolecular'] for p in x['poses']), key
            if name=='full':
                rows.append(dict(task=key,old=old[0],new=new[0],rmsd=r['rmsd1'],search_evals=effort['total_evaluations'],empirical_calls=calls,empirical_ms=x['timing_ms']['empirical_ms']))
        print(name,len(items),wall,flush=True)
        (out/(name+'-timing.json')).write_text(json.dumps(dict(wall=wall,stages=batch['stage_timing_ms'])))
    with (out/'verified.csv').open('x') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print('changes',sum(r['old']!=r['new'] for r in rows),'hits',sum(float(r['rmsd'])<=2 for r in rows))


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for field in ('binary','data','out'):
        p.add_argument(field,type=Path)
    main(**vars(p.parse_args()))
