"""Native Q38 validity, same-pose joint and fixed-prediction bootstrap."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path
import sys

import numpy as np
import joint24 as j
from frozen24 import read, require, sha
from pbconf33 import worker
from report34 import pair
from screen32 import load, save


def main(local,root,run):
    if not __debug__:
        raise RuntimeError('assertions required')
    for file,digest in read(run/'seal.json').items():
        require(sha(run/file)==digest,'changed evaluation file')
    groups = defaultdict(list)
    for row in load(run/'winners.csv'):
        groups[row['target']].append(row)
    jobs = [(local,root,t,g) for t,g in sorted(groups.items())]
    with ProcessPoolExecutor(5,mp_context=mp.get_context('spawn'),initializer=j.engine._init_eval_worker,initargs=(True,)) as pool:
        checked = [r for batch in pool.map(worker,jobs) for r in batch]
    labels = {r['task']:r for r in checked}
    require(len(labels)==len(checked)==sum(map(len,groups.values())),'missing/duplicate native winners')
    save(run/'pb.csv',checked)
    rows = load(run/'trials.csv')
    table = defaultdict(dict)
    for row in rows:
        r = labels[row['task']]
        require(all(row[k]==r[k] for k in ('target','candidate_id','seed','top1')),'winner mismatch')
        row.update(valid=r['valid'],joint=r['joint'])
        arm = table[row['arm'],row['policy']]
        key = row['target'],int(row['seed'])
        require(key not in arm,'duplicate prediction')
        arm[key] = row
    save(run/'joint.csv',rows)
    n = len(groups)
    ids = [(t,s) for t in sorted(groups) for s in range(42,47)]
    draws = np.random.default_rng(20261226).integers(n,size=(10000,n))
    summary = []
    require(len(table)==9 and n==215,'cohort drift')
    for (arm,policy),g in sorted(table.items()):
        require(sorted(g)==ids,'unpaired outcomes')
        for metric in ('top1','top3','top9','oracle','valid','joint'):
            y,ref = [np.array([int(a[k][metric]) for k in ids]).reshape(n,5) for a in (g,table['single','direct'])]
            summary.append(dict(arm=arm,policy=policy,metric=metric,**pair(y,ref,draws)))
            if policy=='direct':
                print(arm,metric,y.sum(),ref.sum(),summary[-1]['lo'],summary[-1]['hi'])
    save(run/'summary.csv',summary)


if __name__=='__main__':
    main(*(Path(p).resolve() for p in sys.argv[1:]))
