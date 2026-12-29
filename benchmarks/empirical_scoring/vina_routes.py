"""CH64: strict Vina CPU vs prepared GPU screening routes, distinct work policies."""
import argparse
import json
import shutil
import subprocess
from pathlib import Path
from time import monotonic
from conf33 import sha,read
from ensemble64 import require
from diversity_shared import cohort
from diversity_timing import SOURCE

# Each arm uses exactly the same first conformer and seed. Extra streams use
# the existing diverse2 assignment. No cross-tree pose copying.
POLICIES = {
    'plain': (1,1024,30,False),
    'single_g1': (1,1024,30,True),
    'two_g1': (2,512,30,True),
    'eight_g1': (8,128,30,True),
    'plain15': (1,1024,15,False),
    'two15': (2,512,15,True),
    'plain256': (1,256,15,False),
}


PILOT_SOURCE = '704020385a1f0b7f59c2c8e868391523db857ff1bd0ee7a9bedc471e9a09362d'
LARGE_POLICIES = ('plain','plain15','two_g1','eight_g1')


def roster(root,fd,native,large=False):
    plan = cohort(root,fd,64 if large else 16)['B']
    source = root/'expand1/gpu2/plan.json'
    require(sha(source)==SOURCE,'source drift')
    if native:
        originals = read(source)['prepared']
        for t,v in plan['prepared'].items():
            for key in ('box','receptor'):
                v[key] = originals[t][key]
                v[key+'_sha'] = originals[t][key+'_sha']
                require(sha(Path(v[key]))==v[key+'_sha'],'native drift')
    return plan['prepared']


def jobs(data,policy,seed):
    width,_,_,_ = POLICIES[policy]
    for t,v in data.items():
        for j in range(width):
            c = v['arms']['diverse2'][j]
            yield dict(task_id=f'{t}_s{seed}_r{j}_c{c}',ligand=v['selected'][c]['path'],receptor=v['receptor'],
                       box_json=v['box'],seed=seed+1000*j)


def flags(policy):
    _,chains,steps,g1 = POLICIES[policy]
    return ['screen','--backend','cuda','--device-ordinal','0','--policy-preset','resident-wide@1',
            '--scoring','vina','--exhaustiveness',str(chains),'--mc-steps',str(steps),'--local-evals','128',
            '--num-modes','9','--max-inflight','32','--device-budget-mib','8192','--profile-stages',
            '--optimizer','opt00','--ordered-pair-gradients',
            *(['--pose-ranking-pool','20','--pose-ranking','empirical-core-v1','--dump-empirical-pool'] if g1 else [])]


def execute(cmd,dest,limit):
    with dest.with_suffix('.log').open('x') as log, dest.with_suffix('.err').open('x') as err:
        start = monotonic()
        try:
            code = subprocess.run(cmd,stdout=log,stderr=err,timeout=limit).returncode
        except subprocess.TimeoutExpired:
            code = 'timeout'
        return dict(command=cmd,exit=code,wall=monotonic()-start)


def run(root,fd,out,reference,native,large):
    data = roster(root,fd,native,large)
    out.mkdir(mode=0o700)
    plan = dict(source=sha(Path(__file__)),prepared=data,native=native,large=large,fd=sha(fd),ref=sha(reference) if reference else None,
                revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),seed=42)
    (out/'plan.json').write_text(json.dumps(plan))
    failed = False
    with (out/'attempts.jsonl').open('x') as log:
        if reference:
            for t,v in data.items():
                d = out/t
                d.mkdir()
                for path in (Path(v['receptor']),Path(v['selected'][0]['path'])):
                    for src in (path,path.with_suffix('.pdbqt')):
                        shutil.copyfile(src,d/src.name)
                shutil.copyfile(v['box'],d/'box.json')
                cmd = [str(reference),str(d),'--seed','42','--chains','8','--cpp-search','--vina-finalize',
                       '--grid-threads','8','--cpu-workers','8','--dock-only']
                r = execute(cmd,d,300)
                r.update(target=t,output=sha(d.with_suffix('.log')),error=sha(d.with_suffix('.err')),
                         files={p.name:sha(p) for p in d.iterdir()})
                print(json.dumps(r),file=log,flush=True)
                failed |= r['exit']!=0
        else:
            policies = LARGE_POLICIES if large else list(POLICIES)
            for rep in range(2 if large and native else 4):
                for policy in (policies if rep%2==0 else reversed(policies)):
                    d = out/f'{rep}-{policy}'
                    d.mkdir()
                    items = list(jobs(data,policy,42))
                    for group,part in [('warm',items[:2]),('all',items)]:
                        inp = d/(group+'.json')
                        inp.write_text(json.dumps(dict(tasks=part)))
                        cmd = [str(fd),*flags(policy),'--manifest',str(inp),'--out-dir',str(d/group)]
                        r = execute(cmd,d/group,180)
                        r.update(rep=rep,policy=policy,group=group,manifest=sha(inp))
                        if r['exit']==0:
                            r['batch'] = sha(d/group/'batch_manifest.json')
                            r['files'] = {p.relative_to(d/group).as_posix():sha(p) for p in (d/group/'tasks').glob('*/*')}
                        print(json.dumps(r),file=log,flush=True)
                        failed |= r['exit']!=0
    require(sha(fd)==plan['fd'] and (not reference or sha(reference)==plan['ref']),'binary changed')
    seal = out/'seal.json'
    seal.write_text(json.dumps({name:sha(out/name) for name in ('attempts.jsonl','plan.json')}))
    print(sha(seal))
    return 3 if failed else 0


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('root','fd','out'):
        p.add_argument(k,type=lambda x:Path(x).resolve())
    p.add_argument('--reference',type=lambda x:Path(x).resolve())
    p.add_argument('--native',action='store_true')
    p.add_argument('--large',action='store_true',help='64 unique dev ligands; reduced set of arms')
    raise SystemExit(run(**vars(p.parse_args())))
