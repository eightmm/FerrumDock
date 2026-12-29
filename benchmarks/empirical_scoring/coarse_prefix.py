"""CH49: same-budget coarse or fine prefix, rigid migration to a fine receiver."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import shutil
import subprocess
import numpy as np
import cooperative_ensemble as ce
import elite_migration as em
from cooperative_donors import CONTROLS,SOURCES


def spacing(path,expected):
    with path.open() as stream:
        p = json.loads(next(stream))
    ce.require(p['record']=='protocol' and p['grid_spacing_angstrom']==expected,'spacing drift')


def prefix(run,t,folder,job,conf,replay):
    output = run/f'{t}-coarse.jsonl'
    info = run/f'{t}-coarse.json'
    args = [str(run/'bench'),'--fixtures',str(folder),'--complexes',t,'--seeds',','.join(map(str,ce.SEEDS)),
            '--budgets',str(ce.TOTAL//2),'--local-evals','128','--repeats','1','--grid-threads','1',
            '--arms',ce.ARMS,'--capture-hard-pool','--prepared-ladders','2','--coarse-prefix','--output',str(output)]
    if not replay:
        with (run/f'{t}-coarse.log').open('x') as log:
            try:
                code = subprocess.run(args,stdout=log,stderr=log,timeout=480).returncode
            except subprocess.TimeoutExpired:
                code = 'timeout'
        info.write_text(json.dumps(dict(args=args,exit=code,sha=ce.sha(output) if output.exists() else None)))
    receipt = ce.read(info)
    ce.require(receipt['args']==args and receipt['exit']==0,'coarse attempt failed: '+t)
    spacing(output,0.75)
    return em.checked_stream(output,receipt['sha'],folder/t,job,conf,ce.SEEDS)


def study(local,root,split,out,binary,workers,replay):
    import fdprep_state_library as lib
    lib.pi.load_backend()
    raw = root/f'ce-l2-{split}-1'
    old = root/f'migrate-{split}-1/trials.csv'
    ce.require(ce.sha(raw/'seal.json')==SOURCES[split][0] and ce.sha(old)==CONTROLS[split][1],'baseline drift')
    with old.open(newline='') as f:
        previous = {(r['target'],int(r['seed'])):r for r in csv.DictReader(f) if r['method']=='migrate'}
    plan = ce.read(raw/'plan.json')
    source = ce.library(root/('expand1' if split=='dev' else 'expand-held1'),split)
    ids = sorted(source)
    hashes = ce.check_jobs(raw,plan,ids,ce.SEEDS,source)
    out.mkdir()
    run = replay or out
    if not replay:
        shutil.copy2(binary,out/'bench')
    config = dict(split=split,baseline=ce.sha(raw/'seal.json'),control=ce.sha(old),binary=ce.sha(binary),
                  source=ce.sha(Path(__file__)),targets=ids,seeds=ce.SEEDS)
    ce.require(ce.sha(run/'bench')==config['binary'],'binary drift')
    if replay:
        ce.require(ce.read(run/'plan.json')==config,'plan drift')
    else:
        (out/'plan.json').write_text(json.dumps(config))

    def one(t):
        v = source[t]
        mol,perms = ce.symmetry(v['smiles'])
        perms = np.asarray(perms)
        def inputs(i,j):
            label = f'{t}-{i}-{j}-{ce.TOTAL//2}'
            job = plan['jobs'][label]
            ce.require((t,i,j)==(job['target'],job['index'],job['slot']),'stream drift')
            folder,conf = raw/'fixtures'/str(i),v['selected'][i]
            seeds = [s+1000*j for s in ce.SEEDS]
            path = raw/(label+'.jsonl')
            spacing(path,0.375)
            return (folder,t,job,conf,seeds),em.checked_stream(path,hashes[label],folder/t,job,conf,seeds)
        args,original = inputs(0,0)
        i = ce.recipes(v)['diverse2'][1][0]
        second,receiver = inputs(i,1)
        fine = em.launch(run,t+'-fine',*args,None,bool(replay))
        spacing(run/f'{t}-fine.jsonl',0.375)
        coarse = prefix(run,t,args[0],args[2],args[3],bool(replay))
        ce.require(fine[2]==coarse[2]==original[2],'prefix cohort mismatch')
        for s in ce.SEEDS:
            a,b = fine[-1][s][0],original[-1][s][0]
            ce.require(all(a[k]==b[k] for k in ('hard_pool','measured_joint_evaluations','local_terminations')),
                       'historical fine prefix drift: '+t)
        arms = []
        for name,first in [('fine',fine),('coarse',coarse)]:
            text,fit = em.schedule([first],receiver,ce.SEEDS,perms)
            label = f'{t}-{name}-receiver'
            last = em.launch(run,label,*second,text,bool(replay))
            spacing(run/(label+'.jsonl'),0.375)
            em.verify_frames(receiver[2],last[2],fit)
            arms.append((name,first,last,fit))
        ref = em.references(local,'panel',t,v,mol,perms)
        rows = []
        for s in ce.SEEDS:
            for name,first,last,fit in arms:
                parts = [first[-1][s],last[-1][s+1000]]
                row = em.outcome(t,s,name,parts,perms,ref)
                row.update(distinct=1+int(i!=0),frames=sum((s+1000,k) in fit for k in (0,4)))
                if name=='fine':
                    ce.require(all(str(x)==previous[t,s][k] for k,x in row.items() if k!='method'),'migration control drift')
                rows.append(row)
        return rows

    with ThreadPoolExecutor(workers) as pool:
        rows = [r for group in pool.map(one,ids) for r in group]
    a,b = rows[1::2],rows[::2]
    summary = ce.contrast(a,b,ce.SEEDS,split,ce.BASE[-1],'coarse',ce.BASE[-1],'fine')
    for k in ('top1','top3','top9','pool','evals','post','failed','empty','frames'):
        summary['control_'+k] = sum(r[k] for r in b)
    summary['frames'] = sum(r['frames'] for r in a)
    ce.save(out/'trials.csv',rows)
    ce.save(out/'summary.csv',[summary])


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('local','root','out','binary'):
        parser.add_argument(key,type=Path)
    parser.add_argument('--split',choices=SOURCES,required=True)
    parser.add_argument('--workers',type=int,choices=range(1,13),default=4)
    parser.add_argument('--replay',type=Path)
    study(**vars(parser.parse_args()))
