"""Generate paired ordered G1/MS3 screens using the local pinned Panel v2."""
from pathlib import Path
import hashlib
import json
import subprocess
import sys
import time


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main(binary, root, out):
    if not __debug__:
        raise RuntimeError('assertions required')
    src = Path('benchmarks/panel_v2/manifest.json')
    assert sha(src)=='1e3efe273d3f11529335f95a720cebcac003a24024434ccb36332d29017624cb'
    panel=json.loads(src.read_text())['targets']
    assert len(panel)==121
    ids=sorted(panel,key=lambda t:hashlib.sha256(t.encode()).digest())
    tasks=[]
    for t in ids:
        folder=root/'targets'/t
        assert len(panel[t]['files'])==6
        for name,entry in panel[t]['files'].items():
            assert sha(folder/name)==entry['sha256'],(t,name)
        for seed in range(42,47):
            tasks.append(dict(task_id=f'{t}__s{seed}',seed=seed,ligand=str(folder/'ligand.fdmol'),receptor=str(folder/'receptor.fdmol'),box_json=str(folder/'box.json')))
    flags='screen --backend cuda --device-ordinal 0 --policy-preset resident-wide@1 --scoring vina --exhaustiveness 1024 --mc-steps 30 --local-evals 128 --num-modes 9 --max-inflight 5 --device-budget-mib 8192 --profile-stages --optimizer opt00 --ordered-pair-gradients --pose-ranking-pool 20 --pose-ranking'.split()
    arms={'G1':'empirical-core-v1','MS3':'empirical-core-v1-ms3'}
    digest=sha(binary);out.mkdir()
    (out/'plan.json').write_text(json.dumps(dict(flags=flags,profiles=arms,binary=digest,panel=sha(src),targets=ids)))
    for part,group,order in [('warm',tasks[:5],arms),('a',tasks[:300],arms),('b',tasks[300:],list(reversed(arms)))]:
        path=out/f'{part}.json';path.write_text(json.dumps(dict(tasks=group)))
        for arm in order:
            name=part+'-'+arm;dest=out/name
            assert sha(binary)==digest
            with (out/f'{name}.log').open('x') as log:
                start=time.monotonic()
                subprocess.run([binary,*flags,arms[arm],'--manifest',path,'--out-dir',dest],stdout=log,stderr=log,check=True)
                wall=time.monotonic()-start
            batch=json.loads((dest/'batch_manifest.json').read_text())
            assert batch['configuration']['ordered_pair_gradients'] and batch['accounting']['completed']==len(group)
            hashes={t['task_id']:sha(dest/'tasks'/t['task_id']/'manifest.json') for t in group}
            (out/f'{name}.seal.json').write_text(json.dumps(dict(wall=wall,hashes=hashes,batch=sha(dest/'batch_manifest.json'))))
            print(name,len(group),wall,flush=True)


if __name__=='__main__':
    main(*(Path(s).resolve() for s in sys.argv[1:]))
