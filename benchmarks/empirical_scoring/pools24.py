"""Generate a new CPU-labeled-later CUDA replay pool; never open crystal labels.

The control is the ordered1 plan + two original prepared-input task manifests
and native manifest hashes. Run on the assigned GPU under the benchmark lock.
"""
import argparse
import json
from pathlib import Path
import subprocess
import time

from frozen24 import read, require, sha


def generate(binary, control, output, width):
    flags = read(control/'plan.json')['flags']
    require('--ordered-pair-gradients' in flags and '--dump-empirical-pool' not in flags,
            'requires ordered control')
    old = {r['task_id']:r for r in read(control/'sealed.json') if r['arm']=='G1'}
    require(len(old)==1540,'control roster')
    binary = binary.resolve(strict=True)
    digest = sha(binary)
    output.mkdir()
    rows = []
    for part in (0,1):
        man = control/f'part{part}.json'
        dest = output/str(part)
        cmd = [binary,*flags,'--manifest',man,'--out-dir',dest,'--pose-ranking',
               'empirical-core-v1','--pose-ranking-pool',str(width),'--dump-empirical-pool']
        start=time.monotonic()
        with (output/f'{part}.log').open('x') as log:
            subprocess.run(cmd,stdout=log,stderr=log,check=True)
        print('dump diagnostic wall',part,time.monotonic()-start,flush=True)
        require(read(dest/'batch_manifest.json')['configuration']['ordered_pair_gradients'], 'unordered')
        for task in read(man)['tasks']:
            tid = task['task_id']
            prior = old[tid]
            root = dest/'tasks'/tid
            pool = root/'empirical_pool.json'
            m = read(root/'manifest.json')
            cfg = m['configuration']
            require(m['status']=='completed' and cfg['seed']==prior['seed']
                    and f'pool={width};' in cfg['empirical_policy'], tid)
            prev = Path(prior['task_dir'])/'manifest.json'
            require(sha(prev)==prior['sha256'],'control manifest drift')
            ref = read(prev)
            for key in ('inputs','box'):
                require(m[key]==ref[key],f'{key} drift {tid}')
            require(m['cuda_execution']['ptx_sha256']==ref['cuda_execution']['ptx_sha256'], 'PTX drift')
            mismatch = [k for k in ref['effort'] if k!='num_modes_written'
                        and m['effort'][k]!=ref['effort'][k]]
            for a in m['artifacts']:
                require(sha(root/a['path'])==a['sha256'],'artifact drift')
            rows.append(dict(task=tid,seed=prior['seed'],target=prior['target'],part=part,
                             pool_sha=sha(pool),manifest_sha=sha(root/'manifest.json'),
                             effort_mismatch=mismatch,
                             prior_sdf_equal=sha(root/'poses.sdf')==prior['poses_sdf_sha256']))
    require(sha(binary)==digest and len(rows)==len({r['task'] for r in rows})==1540, 'seal failure')
    seal = dict(binary=digest,runner=sha(Path(__file__)),width=width,rows=rows)
    (output/'sealed.json').write_text(json.dumps(seal))
    require(not any(r['effort_mismatch'] for r in rows),'work mismatch')
    if width==20:
        require(all(r['prior_sdf_equal'] for r in rows),'control poses changed')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('binary','control','output'):
        p.add_argument(arg,type=Path)
    p.add_argument('width',type=int,choices=(20,32,50))
    generate(**vars(p.parse_args()))
