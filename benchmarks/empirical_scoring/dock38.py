"""Q38: one new CUDA task per unique (target, seed, stream, input)."""
from pathlib import Path
import subprocess
import sys
import time

from frozen24 import EXCLUDED, read, require, sha
from pbconf33 import inputs as suffix
from rings35 import characterize
from screen32 import load, save
from streams36 import FLAGS, inputs, rdBase, tasks, validate_batch, write


def schedules(alt):
    if alt not in (1,2,3):
        raise ValueError('invalid ring alternative')
    return {'single':(0,0,0,0),'multi':(0,1,2,3),'ring':(0,alt,0,alt)}


def unique(alt):
    return tuple(tuple(sorted(set(cs))) for cs in zip(*schedules(alt).values()))


def main(binary,local,source,out):
    if not __debug__:
        raise RuntimeError('assertions required')
    plan = read(source/'plan.json')
    roster = load(source/'roster.csv')
    require([v['target'] for v in roster]==suffix(local,True),'wrong partition')
    require([v['target'] for v in roster if int(v['eligible'])]==list(plan['prepared']),'eligibility drift')
    require(plan['binary']==sha(binary) and plan['flags']==FLAGS and plan['pb2'] and
            plan['rdkit']==rdBase.rdkitVersion,'binary, flags or environment drift')
    lookup,rings,items = {},[],[]
    for t,meta in plan['prepared'].items():
        require(t not in EXCLUDED,'unresolved ligand identity')
        state = inputs(t,meta,None)
        for c in meta['selected']:
            require(c['path'] not in lookup,'duplicate input path')
            lookup[c['path']] = c,state
        ring = characterize(meta)
        rings.append(dict(target=t,**ring))
        items.extend(tasks({t:meta},unique(ring['alternative'])))
    require(items and len(items)==len({r['task_id'] for r in items}) and
            35*len(rings)<=len(items)<=45*len(rings),'task schedule')
    out.mkdir()
    save(out/'rings.csv',rings)
    write(out/'plan.json',dict(source=sha(source/'plan.json'),roster=sha(source/'roster.csv'),
                               rings=sha(out/'rings.csv'),binary=sha(binary),flags=FLAGS))
    for name,batch in [('warm',items[:5]),('all',items)]:
        manifest = out/(name+'.json')
        write(manifest,dict(tasks=batch))
        with (out/(name+'.log')).open('x') as f:
            start = time.monotonic()
            subprocess.run([binary,*FLAGS,'--manifest',manifest,'--out-dir',out/name],
                           stdout=f,stderr=f,check=True,timeout=2400)
            wall = time.monotonic()-start
        hashes = validate_batch(out,name,batch,lookup)
        write(out/(name+'.seal.json'),dict(hashes=hashes,wall=wall,plan=sha(out/'plan.json'),manifest=sha(manifest)))
        print(name,len(batch),wall,flush=True)


if __name__=='__main__':
    main(*(Path(p).resolve() for p in sys.argv[1:]))
