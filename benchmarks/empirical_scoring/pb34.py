"""Audit novel native PB2 winners, retaining prior same-task candidate labels."""
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
import multiprocessing as mp
from pathlib import Path
import sys

import joint24 as j
from frozen24 import read, sha
from pbconf33 import worker
from screen32 import load, save


def main(local,run,*extra):
    if not __debug__:
        raise RuntimeError('assertions required')
    root = local/'quality33/pb1'
    assert sha(run/'trials.csv')==read(run/'seal.json')['trials.csv']
    def key(r):
        return r['task'],r['candidate_id']
    labels = {}
    for r in load(root/'joint.csv'):
        val = (r['top1'],int(r['valid']),int(r['joint']))
        assert labels.setdefault(key(r),val)==val
    assert len(labels)==346
    groups = defaultdict(dict)
    rows = [r for r in load(run/'trials.csv') if r['block']=='pb1']
    for r in rows:
        assert int(r['native_rank'])>=1
        if key(r) not in labels:
            groups[r['target']][key(r)] = r.copy()
    reused = len(labels)
    jobs = [(local,root,t,list(v.values()),*extra) for t,v in groups.items()]
    with ProcessPoolExecutor(5,mp_context=mp.get_context('spawn'),initializer=j.engine._init_eval_worker,initargs=(True,)) as pool:
        for result in pool.map(worker,jobs):
            for r in result:
                labels[key(r)] = r['top1'],r['valid'],r['joint']
    for r in rows:
        hit,r['valid'],r['joint'] = labels[key(r)]
        assert hit==r['top1'] and r['joint']==r['valid']*int(hit)
    save(run/'joint.csv',rows)
    print(len(rows),'predictions',reused,'prior winners',len(labels)-reused,'new winners',len(jobs),'targets')


if __name__=='__main__':
    main(*(Path(s).resolve() for s in sys.argv[1:]))
