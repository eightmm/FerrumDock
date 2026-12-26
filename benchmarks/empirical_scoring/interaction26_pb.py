"""Evaluate unique changed native rank-1 selections with the Q24 PB worker."""
import csv
import multiprocessing as mp
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import joint24 as j


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def main(pb, run, out, all_three=False):
    if not __debug__:
        raise RuntimeError('assertions required')
    out.mkdir()
    q = pb/'quality24'
    pool = q/'pool20'
    for filename, digest in j.read(run/'seal.json').items():
        assert j.sha(run/filename) == digest
    source = pb/'source'
    assert j.sha(source/'source.json') == '8ff74780ed7f05a2cead087381e46bd3559dbb4e76381e59b8b455d4a1496e38'
    ref = {r['target_id']: r['files'] for r in j.read(source/'source.json')['targets']}
    z = np.load(run/'keys.npz')
    picks = np.load(run/'picks.npy')[:, :308]
    old = {(r['target'], int(r['seed'])): int(r['pb1']) for r in rows(pb/'quality23/eval5ordered/joint.csv') if r['arm']=='G1'}
    labels = {(t, s, 0): v for (t,s),v in old.items()}
    groups = {}
    for index, r in enumerate(sorted(j.read(pool/'sealed.json')['rows'], key=lambda v:(v['target'],v['seed']))):
        i, k = divmod(index, 5)
        t, seed = r['target'], r['seed']
        assert z['names'][i] == t and seed == k+42
        task = pool/str(r['part'])/'tasks'/r['task']
        assert j.sha(task/'manifest.json') == r['manifest_sha']
        ids = [p['candidate_id'] for p in j.read(task/'manifest.json')['poses']]
        assert ids[:3] == list(z['ids'][i,k])
        changes = []
        for n in ([1, 2] if all_three else sorted(set(picks[:,i,k]) - {0})):
            # Only PB1 is needed: suppress all secondary RMSD checks.
            pred = dict(seed=seed, width=20, model=int(n))
            for rank in range(1, 10):
                pred[f'rmsd{rank}'] = float('inf')
            pred['id1'] = ids[n]
            changes.append(pred)
        if changes:
            groups.setdefault(t, []).append((task, r['pool_sha'], changes))
    jobs = []
    for t, group in groups.items():
        paths = []
        for key in ('reference', 'receptor'):
            a = ref[t][key]
            p = source/a['path']
            assert j.sha(p) == a['sha256']
            paths.append(p)
        jobs.append((t, *paths, group))
    with ProcessPoolExecutor(6, mp_context=mp.get_context('spawn'), initializer=j.engine._init_eval_worker, initargs=(True,)) as executor:
        for result in executor.map(j.worker, jobs):
            for t,s,_,n,v,_,_ in result:
                labels[t,s,n] = v
    if all_three:
        assert len(labels) == 3 * 1540
    j.csvfile(out/'labels.csv',['target','seed','index','valid'],[[*key,v] for key,v in sorted(labels.items())])
    result = []
    for mask, indices in enumerate(picks):
        valid = np.array([[labels[t,k+42,int(indices[i,k])] for k in range(5)] for i,t in enumerate(z['names'][:308])])
        hit = np.take_along_axis(z['rms'][:308], indices[...,None], axis=2)[...,0] <= 2
        result.append([mask,int(valid.sum()),int((valid * hit).sum())])
    assert result[0] == [0,1456,862]
    j.csvfile(out/'pb.csv',['mask','pb1','joint1'],result)
    print('targets',len(jobs),'labels',len(labels),[result[m] for m in (0,1,2,4,7,8,16,32,63)])


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('pb', 'run', 'out'):
        parser.add_argument(key, type=Path)
    parser.add_argument('--all-three', action='store_true')
    main(**vars(parser.parse_args()))
