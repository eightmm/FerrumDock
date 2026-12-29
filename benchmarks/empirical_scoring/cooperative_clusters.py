"""CH42 frozen hard-pool clustering: change only suppression, not the hit criterion."""
import argparse
import csv
from pathlib import Path
import numpy as np
import cooperative_ensemble as ce
import elite_migration as em

SOURCES = {
    'dev': ('0589352255618cc1000864909eda1010cedb5947f5c6237a48a326896aa41a12',
            '5ad41563b0aae3fa8e577ae642b3d254214a10b80f6c8711c7b070afe21bc586'),
    'held_out': ('f79885341fed9c57c698d87c6301d16d7672406cfc56fc04e98e6bffa8a26670',
                 '107a77801d37b278201f71ece88daa026c7e296e46d8dff6b8262cb2aa7fd078')}
CUTOFFS = (0.,1.,1.5,2.,2.5,3.)


def classify(pool,perms,ref,cutoff):
    selected = ce.select(pool,perms,cutoff=cutoff)
    def hit(pose):
        return np.square(ref-pose[3]).sum(axis=2).mean(axis=1).min()<=4
    hits = [hit(x) for x in selected]
    return dict(top1=int(any(hits[:1])),top3=int(any(hits[:3])),top9=int(any(hits)),modes=len(selected))


def study(local,root,split,out,binary=None):
    import fdprep_state_library as lib
    lib.pi.load_backend()
    raw = root/f'ce-l2-{split}-1'
    prev = root/f'ce-l2-{split}-1-report/trials.csv'
    ce.require((ce.sha(raw/'seal.json'),ce.sha(prev))==SOURCES[split],'historical control changed')
    plan = ce.read(raw/'plan.json')
    source = ce.library(root/('expand1' if split=='dev' else 'expand-held1'),split)
    ids = sorted(source)
    hashes = ce.check_jobs(raw,plan,ids,ce.SEEDS,source)
    with prev.open(newline='') as f:
        controls = {(r['target'],int(r['seed'])):r for r in csv.DictReader(f)
                    if r['method']=='diverse2' and r['arm']==ce.BASE[-1]}
    meta = ce.read(ce.PANEL)['targets']
    out.mkdir()
    rows = {c:[] for c in ((2.,'direct32') if binary else CUTOFFS)}
    if binary:
        import cooperative_refine as cr
        import shutil
        shutil.copy2(binary,out/'bench')
        binary = out/'bench'
        (out/'binary.sha256').write_text(ce.sha(binary))
    for t in ids:
        v = source[t]
        mol,perms = ce.symmetry(v['smiles'])
        perms = np.asarray(perms)
        streams,fixtures = [],[]
        for i,j,n in ce.recipes(v)['diverse2']:
            label = f'{t}-{i}-{j}-{n}'
            job = plan['jobs'][label]
            ce.require((t,i,j,n)==(job['target'],job['index'],job['slot'],job['cap']),'incorrect stream')
            folder = raw/'fixtures'/str(i)/t
            _,indices,_,runs = em.checked_stream(raw/(label+'.jsonl'),hashes[label],folder,
                            job,v['selected'][i],[s+1000*j for s in ce.SEEDS])
            streams.append(runs)
            fixtures.append((folder,indices))
        ref = em.references(local,'panel',t,v,mol,perms)
        for seed in ce.SEEDS:
            parts = [stream[seed+1000*j] for j,stream in enumerate(streams)]
            control = em.outcome(t,seed,'diverse2',parts,perms,ref)
            control['distinct'] = len({i for i,_,_ in ce.recipes(v)['diverse2']})
            ce.require(all(str(value)==controls[t,seed][key] for key,value in control.items()),'control drift')
            pool = [] if control['failed'] else [x for _,candidates in parts for x in candidates]
            for c in rows:
                if c=='direct32':
                    if pool:
                        moved,work = cr.refine(binary,out,t,seed,parts,fixtures,perms)
                    else:
                        moved,work = [],dict(refine_calls=0,improved=0,kept=0,solve_failed=0)
                    result = classify(moved,perms,ref,2.)
                    result['pool'] = int(any(np.square(ref-x[3]).sum(axis=2).mean(axis=1).min()<=4 for x in moved))
                    rows[c].append(dict(control,**result,**work,cutoff=c,torsions=meta[t]['ligand']['active_torsions']))
                    continue
                result = classify(pool,perms,ref,c)
                ce.require(result['top1']==control['top1'] and result['top9']<=control['pool'] and
                           (c!=2 or all(control[k]==x for k,x in result.items())), 'selection drift')
                rows[c].append(dict(control,**result,refine_calls=0,improved=0,kept=0,solve_failed=0,
                                    cutoff=c,torsions=meta[t]['ligand']['active_torsions']))
    summary = []
    for group in ('all','0-7','8+'):
        subset = {c:[r for r in items if group=='all' or (r['torsions']>=8)==(group=='8+')]
                  for c,items in rows.items()}
        for c,items in subset.items():
            result = ce.contrast(items,subset[2.],ce.SEEDS,split,ce.BASE[-1],str(c),ce.BASE[-1],'2.0')
            for key in ('refine_calls','improved','kept','solve_failed'):
                result[key] = sum(r[key] for r in items)
            summary.append(dict(result,group=group))
    ce.save(out/'summary.csv',summary)
    ce.save(out/'trials.csv',[r for batch in rows.values() for r in batch])


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('local','root','out'):
        parser.add_argument(key,type=Path)
    parser.add_argument('--split',choices=SOURCES,required=True)
    parser.add_argument('--binary',type=Path,help='run the separate direct32 refinement comparison')
    study(**vars(parser.parse_args()))
