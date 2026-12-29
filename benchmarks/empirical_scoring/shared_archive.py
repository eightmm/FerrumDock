"""CH37/38: compare four-stage typed-contact and energy-only donor selection."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import numpy as np
import scipy
import elite_migration as em
import pocket_frames as pf
from cooperative_ensemble import BASE, PANEL, SEEDS, TOTAL, check_jobs, contrast, library, read, recipes, require, save, sha, symmetry


class Archive(pf.Pocket):
    """A/B/A/B: evaluate contacts with each archived pose's own prepared graph."""
    def novel(self,bank):
        if len(bank)<2:
            return bank
        rank = pf.novel_rank([self.fp(x[3],self.receiver if x[1]%2 else self.donor) for x in bank[:4]])
        self.changed += int(rank!=1)
        self.older += sum(x[1]+1<self.stage for x in (bank[0],bank[rank]))
        return [bank[0],bank[rank]]


def study(local,root,split,out,replay,workers):
    import fdprep_state_library as lib
    lib.pi.load_backend()
    raw = root/f'ce-l2-{split}-1'
    elite = root/f'migrate-{split}-1'
    novel = root/f'cf-novel-1-{split}'
    four = root/f'gen4-{split}-1'
    plan = read(raw/'plan.json')
    source = library(root/('expand1' if split=='dev' else 'expand-held1'),split)
    ids = sorted(source)
    require(1<=workers<=12 and not plan['pilot'] and plan['split']==split and plan['ladders']==2,'invalid baseline')
    hashes = check_jobs(raw,plan,ids,SEEDS,source)
    meta = read(PANEL)['targets']
    config = dict(baseline=sha(raw/'seal.json'),binary=sha(elite/'bench'),targets=ids,seeds=SEEDS,split=split)
    expected = dict(config,policy='novel',numpy=np.__version__,scipy=scipy.__version__,
                    frames=sha(Path(pf.__file__)),runner=sha(Path(em.__file__)),contacts=sha(Path(pf.__file__).with_name('contacts25.py')))
    require(read(elite/'plan.json')==config and read(novel/'plan.json')==expected and
            read(four/'plan.json')==dict(config,generations=4,prefix=sha(elite/'plan.json')) and
            sha(four/'bench')==sha(novel/'bench')==config['binary'],'prior arm drift')
    config.update(generations=4,control=sha(four/'plan.json'),prefix=sha(novel/'plan.json'),runner=sha(Path(__file__)))
    run = replay or out
    out.mkdir()
    if replay:
        require(read(run/'plan.json')==config and sha(run/'bench')==config['binary'],'replay drift')
    else:
        shutil.copy2(elite/'bench',run/'bench')
        (run/'plan.json').write_text(json.dumps(config))

    def one(t):
        v = source[t]
        mol,perms = symmetry(v['smiles'])
        perms = np.asarray(perms)
        c = recipes(v)['diverse2'][1][0]
        archive = Archive(raw/'fixtures'/'0'/t,v['selected'][0],v['selected'][c])
        archive.older = 0
        histories = [[],[]]
        installed = [{s:0 for s in SEEDS} for _ in histories]
        for j in range(4):
            archive.stage = j
            idx = c if j%2 else 0
            label = f'{t}-{idx}-{j%2}-{TOTAL//2}'
            base = plan['jobs'][label]
            require((base['target'],base['index'],base['slot'])==(t,idx,j%2),'wrong stream')
            for name in ('receptor.fdmol','receptor.pdbqt','box.json'):
                require(base['hashes'][name]==meta[t]['files'][name]['sha256'],'input drift')
            folder = raw/'fixtures'/str(idx)
            job = dict(base,slot=j)
            conf = v['selected'][idx]
            seeds = [s+1000*j for s in SEEDS]
            args = (folder,t,job,conf,seeds)
            if j<2:
                plain = em.checked_stream(raw/(label+'.jsonl'),hashes[label],folder/t,job,conf,seeds)
            else:
                plain = em.launch(four,f'{t}-{j}-plain',*args,None,True)
            for arm,history in enumerate(histories):
                if not j:
                    history.append(plain)
                    continue
                text,fit = em.schedule(history,plain,SEEDS,perms,novel=archive if arm else None)
                parent = (novel if arm else elite) if j==1 else (run if arm else four)
                stage = em.launch(parent,t if j==1 else f'{t}-{j}-elite',*args,text,parent!=run or bool(replay))
                em.verify_frames(plain[2],stage[2],fit)
                history.append(stage)
                for s in SEEDS:
                    installed[arm][s] += sum((s+1000*j,i) in fit for i in (0,4))
        ref = em.references(local,'panel',t,v,mol,perms)
        rows = []
        for s in SEEDS:
            for arm,history in enumerate(histories):
                parts = [stream[-1][s+1000*j] for j,stream in enumerate(history)]
                row = em.outcome(t,s,'novel4' if arm else 'migrate',parts,perms,ref)
                row.update(distinct=1+int(c!=0),frames=installed[arm][s],
                           initial_failed=sum(r['initial_slots_failed'] for r,_ in parts),
                           incomplete_starts=sum(not r['initial_starts_match'] for r,_ in parts))
                rows.append(row)
        return rows,dict(target=t,contacts=archive.contacts,changed=archive.changed,older=archive.older)

    with ThreadPoolExecutor(workers) as pool:
        batches = list(pool.map(one,ids))
    rows = [r for batch,_ in batches for r in batch]
    a,b = rows[1::2],rows[::2]
    summary = contrast(a,b,SEEDS,split,BASE[-1],'novel4',BASE[-1],'migrate')
    summary.update({k:sum(stats[k] for _,stats in batches) for k in ('contacts','changed','older')})
    for key in ('frames','initial_failed','incomplete_starts'):
        summary[key] = sum(x[key] for x in a)
    for key in ('evals','post','failed','errors','empty','top1','top3','top9','pool','frames','initial_failed'):
        summary['control_'+key] = sum(x[key] for x in b)
    save(out/'trials.csv',rows)
    save(out/'archive.csv',[stats for _,stats in batches])
    save(out/'summary.csv',[summary])
    print(summary)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('local','root','out'):
        parser.add_argument(key,type=Path)
    parser.add_argument('--split',required=True,choices=('dev','held_out'))
    parser.add_argument('--replay',type=Path)
    parser.add_argument('--workers',type=int,default=6)
    args = parser.parse_args()
    study(args.local.resolve(),args.root.resolve(),args.split,args.out.resolve(),
          args.replay.resolve() if args.replay else None,args.workers)
