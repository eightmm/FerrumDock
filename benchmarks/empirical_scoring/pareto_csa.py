"""Change the second conformer only in the two-ladder CPU CSA+RE8 control."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import numpy as np

from cooperative_ensemble import (BASE, PANEL, SEEDS, TOTAL, check_jobs, contrast, fixture,
    library, read, recipes, require, save, sha, symmetry)
from elite_migration import checked_stream, launch, outcome
from pool34 import references
from start_diversity import pareto8
import fdprep_state_library as lib


def study(local,root,raw,out,replay,workers):
    lib.pi.load_backend()
    plan = read(raw/'plan.json')
    require(plan['ladders']==2 and not plan['pilot'] and 1<=workers<=12,'invalid protocol')
    source = library(root,plan['split'])
    ids = sorted(source)
    hashes = check_jobs(raw,plan,ids,SEEDS,source)
    meta = read(PANEL)['targets']
    run = replay or out
    out.mkdir()
    config = dict(input=sha(raw/'seal.json'),binary=plan['binary'],targets=ids,seeds=SEEDS,
                  selector=sha(Path(__file__).with_name('start_diversity.py')), runner=sha(Path(__file__)))
    if replay:
        require(read(run/'plan.json')==config,'incompatible replay')
    else:
        shutil.copy2(raw/'bench',run/'bench')
        (run/'plan.json').write_text(json.dumps(config))
    require(sha(run/'bench')==plan['binary'],'benchmark mismatch')

    def one(t):
        v = source[t]
        mol, perms = symmetry(v['smiles'])
        choices = v['selected']
        picks = pareto8([c['energy'] for c in choices],lambda i,j:lib.symmetry_rmsd(
            choices[i]['coords'],choices[j]['coords'],perms))
        other = picks[1] if len(picks)>1 else 0
        control = recipes(v)['diverse2'][1][0]
        cap = TOTAL//2
        def stream(c,slot):
            label = f'{t}-{c}-{slot}-{cap}'
            seeds = [s+1000*slot for s in SEEDS]
            if label in plan['jobs']:
                job = plan['jobs'][label]
                require((job['target'],job['index'],job['slot'],job['cap'])==(t,c,slot,cap),'wrong job')
                for name in ('receptor.fdmol','receptor.pdbqt','box.json'):
                    require(job['hashes'][name]==meta[t]['files'][name]['sha256'],'input mismatch')
                return checked_stream(raw/(label+'.jsonl'),hashes[label],raw/'fixtures'/str(c)/t,
                                      job,choices[c],seeds)[-1]
            folder = run/'fixtures'/str(c)
            if not replay:
                inputs = fixture(local,folder,t,v,c,meta)
                (run/(label+'.inputs')).write_text(json.dumps(inputs))
            job = dict(target=t,index=c,slot=slot,cap=cap,hashes=read(run/(label+'.inputs')))
            for name in ('receptor.fdmol','receptor.pdbqt','box.json'):
                require(job['hashes'][name]==meta[t]['files'][name]['sha256'],'new input mismatch')
            return launch(run,label,folder,t,job,choices[c],seeds,None,replay)[-1]
        base = stream(0,0)
        second = {i:stream(i,1) for i in sorted({control,other})}
        perms = np.asarray(perms)
        ref = references(local,'panel',t,v,mol,perms)
        rows = []
        for s in SEEDS:
            for name,i in [('diverse2',control),('pareto2',other)]:
                parts = [base[s],second[i][s+1000]]
                row = outcome(t,s,name,parts,perms,ref)
                row.update(index=i,distinct=1+int(i!=0),initial_failed=sum(r['initial_slots_failed'] for r,_ in parts))
                rows.append(row)
        return rows
    with ThreadPoolExecutor(workers) as pool:
        rows = [r for batch in pool.map(one,ids) for r in batch]
    a,b = rows[1::2],rows[::2]
    summary = contrast(a,b,SEEDS,plan['split'],BASE[-1],'pareto2',BASE[-1],'diverse2')
    summary.update(changed=sum(x['index']!=y['index'] for x,y in zip(a,b,strict=True)),
                   initial_failed=sum(r['initial_failed'] for r in a),
                   **{'control_'+k:sum(r[k] for r in b) for k in
                      ('evals','post','failed','errors','empty','top1','top3','top9','pool','initial_failed')})
    save(out/'trials.csv',rows)
    save(out/'summary.csv',[summary])
    print(summary)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('local','root','raw','out'):
        parser.add_argument(key,type=Path)
    parser.add_argument('--workers',type=int,default=5)
    parser.add_argument('--replay',type=Path)
    args = parser.parse_args()
    study(args.local.resolve(),args.root.resolve(),args.raw.resolve(),args.out.resolve(),
          args.replay.resolve() if args.replay else None,args.workers)
