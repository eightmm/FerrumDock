"""CH65/66: paired build parity and accuracy on an exposed 39-target panel."""
import argparse
import json
from pathlib import Path
import numpy as np
import vina_routes as routes
from vina_route_report import decode_gpu, lib, references, symmetry
from conf33 import read, save, sha
from ensemble64 import require

SOURCES = {'gpu1':'160318204027709b50950b50920cd2eb407777cf019bee136ae6eaa1a18cd204',
           'hgpu1':'5da27d1a9a177d650f0a35af744ff10d115b3792cccbbb6dac43fe2877e139fe'}
ARMS = ('plain','plain15','two_g1')
SEEDS = tuple(range(42,47))


def prepared(root):
    data = {}
    for bank,digest in SOURCES.items():
        source = root/'expand-held1'/bank/'plan.json'
        require(sha(source)==digest,'source drift')
        for t,v in read(source)['prepared'].items():
            picks = v['arms']['diverse2']
            require(t not in data and picks==[0,picks[1]]*4,'invalid assignments')
            for k in ('receptor','box'):
                require(sha(Path(v[k]))==v[k+'_sha'],'target input drift')
            for c in set(picks):
                row = v['selected'][c]
                p = Path(row['path'])
                require(sha(p)==row['receipt']['fdmol_sha256'] and
                        sha(p.with_suffix('.pdbqt'))==row['receipt']['pdbqt_sha256'],'ligand drift')
            data[t] = v
    require(len(data)==39,'incomplete panel')
    return dict(sorted(data.items()))


def order():
    for seed in SEEDS:
        for i,arm in enumerate(ARMS):
            for build in ((0,1) if (seed+i)%2==0 else (1,0)):
                yield seed,arm,build


def command(fd,d,arm):
    return [str(fd),*routes.flags(arm),'--manifest',str(d/'all.json'),'--out-dir',str(d/'all')]


def hashes(d):
    return {p.relative_to(d).as_posix():sha(p) for p in sorted((d/'all/tasks').glob('*/*'))}


def run(root,binaries,raw):
    data = prepared(root)
    plan = dict(builds=list(map(sha,binaries)),source=sha(Path(__file__)),routes=sha(Path(routes.__file__)),inputs=SOURCES)
    require(len(set(plan['builds']))==2,'distinct binaries required')
    raw.mkdir(mode=0o700)
    (raw/'plan.json').write_text(json.dumps(plan))
    failed = False
    with (raw/'attempts.jsonl').open('x') as log:
        for seed,arm,build in order():
            d = raw/f'{arm}-{seed}-{build}'
            d.mkdir()
            fd = binaries[build]
            require(sha(fd)==plan['builds'][build],'binary drift')
            (d/'all.json').write_text(json.dumps(dict(tasks=list(routes.jobs(data,arm,seed)))))
            record = routes.execute(command(fd,d,arm),d/'all',300)
            record.update(seed=seed,arm=arm,build=build,manifest=sha(d/'all.json'),error=sha(d/'all.err'))
            if record['exit']==0:
                record.update(batch=sha(d/'all/batch_manifest.json'),files=hashes(d))
            else:
                failed = True
            print(json.dumps(record),file=log,flush=True)
    seal = raw/'seal.json'
    seal.write_text(json.dumps({k:sha(raw/k) for k in ('plan.json','attempts.jsonl')}))
    print(sha(seal))
    return 3 if failed else 0


def summarize(rows,targets):
    # Keep five seeds together; the independent resampling unit is a target.
    keys = {(r['target'],r['seed'],r['policy']):r for r in rows}
    require(len(keys)==len(rows)==len(targets)*len(SEEDS)*len(ARMS),'missing or duplicate trial')
    samples = np.random.default_rng(20261226).integers(len(targets),size=(10000,len(targets)))
    summaries = []
    for metric in ('top1','top9'):
        for arm in ARMS:
            def hits(policy):
                return np.array([sum(keys[t,s,policy][metric] for s in SEEDS) for t in targets])
            observed = hits(arm)
            delta = (observed-hits('plain'))*100/len(SEEDS)
            lo,hi = np.percentile(delta[samples].mean(axis=1),[2.5,97.5])
            summaries.append(dict(metric=metric,policy=arm,targets=len(targets),trials=len(targets)*len(SEEDS),
                                  hits=int(observed.sum()),vs_plain_pp=delta.mean(),lo=lo,hi=hi))
    return summaries


def report(local,root,binaries,raw,output,digest):
    lib.pi.load_backend()
    data = prepared(root)
    require(sha(raw/'seal.json')==digest and read(raw/'seal.json')=={k:sha(raw/k) for k in ('plan.json','attempts.jsonl')},'receipt drift')
    sha_cached = list(map(sha,binaries))
    require(read(raw/'plan.json')==dict(builds=sha_cached,source=sha(Path(__file__)),
                                     routes=sha(Path(routes.__file__)),inputs=SOURCES),'build or input drift')
    graphs = {t:symmetry(v['smiles']) for t,v in data.items()}
    refs = {t:references(local,'panel',t,v,*graphs[t]) for t,v in data.items()}
    records = [json.loads(line) for line in (raw/'attempts.jsonl').read_text().splitlines()]
    baseline,rows,timing = {},[],[]
    for (seed,arm,build),r in zip(order(),records,strict=True):
        d = raw/f'{arm}-{seed}-{build}'
        require((r['seed'],r['arm'],r['build'])==(seed,arm,build) and r['command']==command(binaries[build],d,arm)
                and r['manifest']==sha(d/'all.json') and r['error']==sha(d/'all.err') and r['exit']==0
                and r['batch']==sha(d/'all/batch_manifest.json') and r['files']==hashes(d),'failed or altered run')
        stats = decode_gpu(d,arm,data,graphs,0,refs,seed=seed)
        for key in r['files']:
            if key.endswith('/manifest.json'):
                require(read(d/key)['build']['executable_sha256']==sha_cached[build],'wrong runtime')
        require(baseline.setdefault((arm,seed),stats)==stats,'per-target cross-build drift')
        if build==0:
            rows.extend(dict(seed=seed,**{k:v for k,v in item.items() if k not in ('signature','rep')}) for item in stats)
        profile = read(d/'all/batch_manifest.json')['stage_profile_ms']
        timing.append(dict(seed=seed,policy=arm,build=build,screen_seconds=r['wall'],
                           selection_ms=profile['resident_candidate_selection'],calls=sum(x['calls'] for x in stats)))
    output.mkdir()
    save(output/'timings.csv',timing)
    save(output/'trials.csv',rows)
    save(output/'summary.csv',summarize(rows,list(data)))
    return 0


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('local','base','candidate','raw'):
        p.add_argument(k,type=lambda x:Path(x).resolve())
    p.add_argument('--report',type=Path)
    p.add_argument('--digest')
    a = p.parse_args()
    require(bool(a.report)==bool(a.digest),'supply report and digest together')
    root = a.local/'coop-csa-20261228'
    binaries = a.base,a.candidate
    raise SystemExit(report(a.local,root,binaries,a.raw,a.report,a.digest) if a.report else run(root,binaries,a.raw))
