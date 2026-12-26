"""Fresh, ordered Panel-v2 sampler sensitivity. Compare actual work, not limits."""
import json
import subprocess
import sys
import time
from pathlib import Path
from panel_ms3 import sha


def run(binary, panel, prior, out, retry_digest=None):
    plan = json.loads((prior/'plan.json').read_text())
    src = Path('benchmarks/panel_v2/manifest.json')
    assert sha(src)==plan['panel'] and sha(binary)==(retry_digest or plan['binary'])
    if retry_digest:
        assert plan['binary'] != retry_digest
        plan['binary'] = retry_digest
    meta = json.loads(src.read_text())['targets']
    assert len(meta) == len(set(plan['targets'])) == 121
    for t in plan['targets']:
        for file,info in meta[t]['files'].items():
            assert sha(panel/'targets'/t/file)==info['sha256']
    tasks = []
    for part in ('a','b'):
        tasks.extend(json.loads((prior/(part+'.json')).read_text())['tasks'])
    assert [task['task_id'] for task in tasks] == [f'{t}__s{s}' for t in plan['targets'] for s in range(42,47)]
    for task in tasks:
        folder = panel/'targets'/task['task_id'].split('__')[0]
        for key,file in [('ligand','ligand.fdmol'),('receptor','receptor.fdmol'),('box_json','box.json')]:
            assert Path(task[key]).resolve()==folder/file
    flags = [*plan['flags'], plan['profiles']['G1']]
    arms = ['random','research-halton-mutate4'] if retry_digest else ['random','halton','torsion-bank']
    out.mkdir()
    (out/'plan.json').write_text(json.dumps(dict(plan,arms=arms,script=sha(Path(__file__)))))
    for part,group,order in [('warm',tasks[:5],arms),('a',tasks[:300],arms),('b',tasks[300:],arms[::-1])]:
        path = out/(part+'.json')
        path.write_text(json.dumps(dict(tasks=group)))
        for arm in order:
            name = part+'-'+arm
            dest = out/name
            assert sha(binary)==plan['binary']
            with (out/(name+'.log')).open('x') as f:
                start = time.monotonic()
                subprocess.run([binary,*flags,'--init-sampler',arm,'--manifest',path,'--out-dir',dest],stdout=f,stderr=f,timeout=1200,check=True)
                wall = time.monotonic()-start
            batch = json.loads((dest/'batch_manifest.json').read_text())
            assert batch['configuration']['ordered_pair_gradients'] and batch['accounting']['completed']==len(group)
            hashes = {t['task_id']:sha(dest/'tasks'/t['task_id']/'manifest.json') for t in group}
            (out/(name+'.seal.json')).write_text(json.dumps(dict(wall=wall,hashes=hashes,batch=sha(dest/'batch_manifest.json'))))
            print(name,len(group),wall,flush=True)


def evaluate(panel, prior, out):
    from eval_panel_ms3 import read, save, poses, load_heavy_crystal, compute_heavy_automorphisms, symmetry_rmsd
    import numpy as np
    plan = read(out/'plan.json')
    trials = []
    for part in ('a','b'):
        for arm in plan['arms']:
            name = part+'-'+arm
            seal = read(out/(name+'.seal.json'))
            assert sha(out/name/'batch_manifest.json') == seal['batch']
            old = read(prior/(part+'-G1.seal.json'))['hashes']
            assert old.keys() == seal['hashes'].keys()
            for t in dict.fromkeys(key.split('__')[0] for key in old):
                p = panel/'targets'/t
                serials,ref,_,_ = load_heavy_crystal(p/'crystal_ligand_heavy.json')
                perms,method = compute_heavy_automorphisms(p/'ligand.fdmol',p/'ligand.pdbqt',serials,ref,max_matches=4097)
                assert 0 < len(perms) <= 4096
                for s in range(42,47):
                    k = f'{t}__s{s}'
                    m,ids,coords = poses(out/name/'tasks'/k,seal['hashes'][k],serials)
                    baseline,bi,bc = poses(prior/(part+'-G1')/'tasks'/k,old[k],serials)
                    assert m['inputs'] == baseline['inputs']
                    if arm=='random':
                        assert bi==ids and bc==coords and m['effort']==baseline['effort'], k
                    hits = [symmetry_rmsd(coords[i],ref,perms)[1] <= 2 for i in ids]
                    r = dict(target=t,seed=s,arm=arm,method=method,modes=len(ids))
                    for n in (1,3,9):
                        r[f'top{n}'] = int(any(hits[:n]))
                    for key in ('chains_completed','mc_proposals_completed','total_evaluations','failed_local_solves'):
                        r[key] = m['effort'][key]
                    trials.append(r)
    assert len(trials)==605*len(plan['arms'])
    save(out/'trials.csv',trials)
    summary = []
    for arm in plan['arms']:
        group = [r for r in trials if r['arm']==arm]
        totals = {k:sum(r[k] for r in group) for k in list(group[0])[5:]}
        y = np.array([r['top1'] for r in group]).reshape(121,5)
        if arm=='random':
            base = y
        d = (y-base).mean(axis=1)*100
        low,high = np.quantile(np.random.default_rng(20261226).choice(d,(10000,121)).mean(axis=1),[.025,.975])
        summary.append(dict(arm=arm,**totals,delta=d.mean(),lo=low,hi=high))
        print(summary[-1])
    save(out/'summary.csv',summary)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ('binary','panel','prior','out'):
        parser.add_argument(k,type=lambda s:Path(s).resolve())
    parser.add_argument('--retry-digest')
    a = parser.parse_args()
    binary, panel, prior, out = a.binary, a.panel, a.prior, a.out
    run(binary,panel,prior,out,a.retry_digest)
    evaluate(panel,prior,out)
