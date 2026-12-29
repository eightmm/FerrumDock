"""CH48/51/56: separate two-stream receiver controls at fixed CE search cap."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import shutil
import numpy as np
import cooperative_ensemble as ce
import elite_migration as em
import pocket_frames as pf
from cooperative_clusters import SOURCES

BINARY = '41d16899458f9e082e9ebd32fa31dc6b8a4d8530d2412d364fe050a1712d8fd2'
CONTROLS = {
    'dev': ('986f1abb55b7fc76bbade2cea9ee704b0947da66865247df24f6aa1b37e388b5',
            '21f56bac1cb9554dab16a9bfc6292d742012a126297ba8322c2d77a6662f357a'),
    'held_out': ('ed0395fff389fc2c05b977f6ee4ec50b468bb3fd9af356eca0e61285b30924d8',
                 '4cb0e2aa8c62d6b7f52c38960de949f11c403ed8aab597ac54ca6268f12d6fce')}


class Surface(pf.Pocket):
    def spread(self,candidates,indices,center,size,worst):
        # Preserve at least 90% of the best *distance*, not squared distance.
        # Penalize the worse member rather than letting one good fit hide a clash.
        scores = [self.assess(x[:,indices],center,size) for _,x in candidates]
        pick = max(np.flatnonzero(worst>=0.81*worst.max()),
                   key=lambda i:(min(s[i] for s in scores),sum(s[i] for s in scores),worst[i]))
        self.changed += int(pick!=int(worst.argmax()))
        return pick


class Balanced(pf.Pocket):
    def novel(self,bank):
        if len(bank)<2:
            return bank
        # Restrict the second parent to a 2 kcal/mol band around runner-up.
        options = [x for x in bank[1:4] if x[0]<=bank[1][0]+2.]
        leader = self.fp(bank[0][3],self.donor)
        def key(x):
            contacts = self.fp(x[3],self.donor)
            novelty = 1-pf.jaccard(leader,contacts) if leader and contacts else 0.
            distance = np.square(x[3][self.perms]-bank[0][3]).sum(axis=2).mean(axis=1).min()**0.5
            return novelty+distance/(distance+2.)
        partner = max(options,key=key)
        self.changed += int(partner is not bank[1])
        return [bank[0],partner]


def adaptive_bank(pool,perms):
    # Prefer the widest separation admitting a second representative within
    # 2 kcal/mol of the leader. Always keep a 1 A floor, never pad.
    for radius in (3.,2.,1.):
        bank = ce.select(pool,perms,cutoff=radius)
        if len(bank)>=2 and bank[1][0]<=bank[0][0]+2.:
            break
    return bank,radius


def study(local,root,split,policy,out,replay,workers):
    import fdprep_state_library as lib
    lib.pi.load_backend()
    surface = policy=='surface'
    control = 'spread' if surface else 'migrate'
    old = root/(f'spread1-{split}' if surface else f'migrate-{split}-1')
    raw = root/f'ce-l2-{split}-1'
    plan = ce.read(raw/'plan.json')
    ce.require(ce.sha(raw/'seal.json')==SOURCES[split][0] and ce.sha(old/'bench')==BINARY and
               ce.sha(old/'trials.csv')==CONTROLS[split][int(not surface)],'control drift')
    with (old/'trials.csv').open(newline='') as f:
        prior = {(r['target'],int(r['seed']),r['method']):r for r in csv.DictReader(f)}
    source = ce.library(root/('expand1' if split=='dev' else 'expand-held1'),split)
    ids = sorted(source)
    hashes = ce.check_jobs(raw,plan,ids,ce.SEEDS,source)
    config = dict(split=split,policy=policy,binary=BINARY,targets=ids,baseline=ce.sha(raw/'seal.json'),
                  modules={m.name:ce.sha(m) for m in map(Path,(__file__,ce.__file__,pf.__file__,em.__file__))})
    out.mkdir()
    run = replay or out
    if replay:
        ce.require(ce.read(run/'plan.json')==config and ce.sha(run/'bench')==BINARY,'replay drift')
    else:
        shutil.copy2(old/'bench',out/'bench')
        (out/'plan.json').write_text(json.dumps(config))

    def one(t):
        v = source[t]
        mol,perms = ce.symmetry(v['smiles'])
        perms = np.asarray(perms)
        streams = []
        for i,j,n in ce.recipes(v)['diverse2']:
            label = f'{t}-{i}-{j}-{n}'
            job = plan['jobs'][label]
            folder,conf = raw/'fixtures'/str(i),v['selected'][i]
            seeds = [s+1000*j for s in ce.SEEDS]
            streams.append(em.checked_stream(raw/(label+'.jsonl'),hashes[label],folder/t,job,conf,seeds))
        first,second = streams
        guide = (Surface if surface else Balanced)(raw/'fixtures'/'0'/t,v['selected'][0],conf)
        guide.perms = perms
        radii = {}
        if surface:
            text,fit,_ = em.spread_schedule(second,ce.SEEDS,guide)
        elif policy=='balanced':
            text,fit = em.schedule([first],second,ce.SEEDS,perms,novel=guide)
        else:
            selected = {}
            for seed,(r,pool) in first[-1].items():
                bank,radii[seed] = adaptive_bank(pool,perms)
                selected[seed] = r,bank
            # Pass only the selected pair, without reapplying a fixed 2 A cutoff.
            class Donors:
                def __init__(self):
                    self.seeds = iter(ce.SEEDS)
                def novel(self,bank):
                    s = next(self.seeds)
                    pair = selected[s][1][:2] if bank else []
                    guide.changed += int([x[:3] for x in pair]!=[x[:3] for x in bank[:2]])
                    return pair
            text,fit = em.schedule([first],second,ce.SEEDS,perms,novel=Donors())
        new = em.launch(run,t,folder,t,job,conf,seeds,text,bool(replay))
        em.verify_frames(second[2],new[2],fit)
        ref = em.references(local,'panel',t,v,mol,perms)
        rows = []
        for s in ce.SEEDS:
            def outcome(receiver,name):
                parts = [first[-1][s],receiver[-1][s+1000]]
                row = em.outcome(t,s,name,parts,perms,ref)
                row['distinct'] = 1+int(i!=0)
                return row
            plain = outcome(second,'continue')
            ce.require(all(str(x)==prior[t,s,'continue'][k] for k,x in plain.items()),'shared control drift')
            base = {k:int(prior[t,s,control][k]) if k not in ('target','method') else prior[t,s,control][k] for k in plain}
            rows.append((base,outcome(new,policy)))
        return rows,dict(target=t,changed=guide.changed,contacts=guide.contacts,probes=guide.probes,
                         narrow=sum(r==1 for r in radii.values()),wide=sum(r==3 for r in radii.values()))

    with ThreadPoolExecutor(workers) as pool:
        batches = list(pool.map(one,ids))
    pairs = [pair for group,_ in batches for pair in group]
    base,trial = zip(*pairs,strict=True)
    row = ce.contrast(trial,base,ce.SEEDS,split,ce.BASE[-1],policy,ce.BASE[-1],control)
    for k in ('top1','top3','top9','pool','evals','post','failed','empty'):
        row['control_'+k] = sum(x[k] for x in base)
    for k in ('changed','contacts','probes','narrow','wide'):
        row[k] = sum(x[k] for _,x in batches)
    ce.save(out/'probes.csv',[x for _,x in batches])
    ce.save(out/'trials.csv',[r for pair in pairs for r in pair])
    ce.save(out/'summary.csv',[row])


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('local','root','out'):
        parser.add_argument(name,type=Path)
    parser.add_argument('--split',choices=SOURCES,required=True)
    parser.add_argument('--policy',choices=('surface','balanced','radius'),required=True)
    parser.add_argument('--workers',type=int,choices=range(1,13),default=4)
    parser.add_argument('--replay',type=Path)
    study(**vars(parser.parse_args()))
