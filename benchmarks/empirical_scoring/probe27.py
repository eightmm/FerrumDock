"""Run a frozen heavy-only probe; labels and references never enter stdin."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys

import numpy as np
from frozen24 import read, sha, features, CORE


def collect(local, binary, out):
    if not __debug__:
        raise RuntimeError('assertions required')
    checksum = sha(binary)
    pb = local/'pb2-308-v1/quality24/pool20'
    panel = local/'panel-ms3/terms1/tasks'
    run = local/'interaction26/run1'
    assert sha(run/'keys.npz') == read(run/'seal.json')['keys.npz']
    z = dict(np.load(run/'keys.npz'))
    tasks = sorted(read(pb/'sealed.json')['rows'], key=lambda r:(r['target'],r['seed']))
    assert len(tasks)==1540 and len(z['names'])==429

    def evaluate(i):
        t = z['names'][i]
        lines, raw, hashes = [], [], []
        for k in range(5):
            if i < 308:
                r = tasks[5*i+k]
                assert (r['target'],r['seed']) == (t,k+42)
                folder = pb/str(r['part'])/'tasks'/r['task']
                assert sha(folder/'manifest.json') == r['manifest_sha'] and sha(folder/'empirical_pool.json') == r['pool_sha']
            else:
                folder = panel/f'{t}__s{k+42}'
            m = read(folder/'manifest.json')
            obj = read(folder/'empirical_pool.json')
            hashes.append(sha(folder/'empirical_pool.json'))
            if k == 0:
                paths = []
                inputs = m['inputs']
                for kind in ('receptor','ligand'):
                    entry = inputs[kind]
                    p = Path(entry['fdmol_path'])
                    assert sha(p)==entry['fdmol_sha256'] and sha(p.with_suffix('.pdbqt'))==entry['pdbqt_sha256']
                    paths.append(p)
                restricted = any('charge-domain=' in p.read_text() for p in paths)
                serials = obj['heavy_serials']
                lines.append(' '.join(map(str,serials)))
            assert m['inputs']==inputs and serials==obj['heavy_serials']
            cs = obj['candidates']
            x, order = features(cs)
            ids = z['ids'][i,k].tolist()
            assert ids == [c['candidate_id'] for c in m['poses'][:3]] == [cs[a]['candidate_id'] for a in order[:3]]
            assert np.allclose(np.add.accumulate(x[order[:3]]*CORE,axis=1)[:,-1],z['base'][i,k,:,0],atol=1e-10,rtol=0)
            raw.append(x[order[:3]])
            for a in order[:3]:
                xyz = np.asarray(cs[a]['heavy_coords'])
                assert xyz.shape == (len(serials),3) and np.isfinite(xyz).all()
                lines.append(' '.join(map(str,xyz.flatten())))
        proc = subprocess.run([binary,*paths],capture_output=True,text=True,input='\n'.join(lines)+'\n',timeout=300)
        if proc.returncode:
            raise RuntimeError((t,proc.stderr))
        f = np.loadtxt(proc.stdout.splitlines(),ndmin=2)
        assert f.shape[0]==15 and np.isfinite(f).all(), t
        return f.reshape(5,3,-1),raw,restricted,hashes

    with ThreadPoolExecutor(6) as ex:
        f,x,restricted,hashes = map(np.array, zip(*ex.map(evaluate,range(429))))
    assert sha(binary)==checksum
    print(binary,checksum,f.shape,'restricted',restricted[:308].sum(),restricted[308:].sum())
    print('min/max',f.min(axis=(0,1,2)),f.max(axis=(0,1,2)))
    if binary.name in ('basin29','relax29'):
        error = np.abs(x[...,0]-f[...,0])
        print('max Vina inter drift',error.max())
        assert error.max() < 1e-7
    with out.open('xb') as stream:
        np.savez_compressed(stream, f=f, raw=x, restricted=restricted, hashes=hashes, ids=z['ids'],names=z['names'],binary=checksum)


if __name__=='__main__':
    collect(*map(Path,sys.argv[1:]))
