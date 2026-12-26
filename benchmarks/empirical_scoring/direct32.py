"""First fixed chiral graph mapping (PB2) or serial identity (Panel), no alignment."""
from pathlib import Path
import sys

import numpy as np
from rdkit import Chem
from frozen24 import EXCLUDED, read, sha
from eval_panel_ms3 import load_heavy_crystal, poses


def main(local, out):
    if not __debug__:
        raise RuntimeError('assertions required')
    base = local/'interaction26/run1'
    assert sha(base/'keys.npz') == read(base/'seal.json')['keys.npz']
    z = dict(np.load(base/'keys.npz'))
    pb = local/'pb2-308-v1'
    pool = pb/'quality24/pool20'
    files = {r['target_id']:r['files'] for r in read(pb/'source/source.json')['targets']}
    direct = np.full_like(z['rms'], np.inf)
    for n,r in enumerate(sorted(read(pool/'sealed.json')['rows'],key=lambda x:(x['target'],x['seed']))):
        i,k = divmod(n,5)
        t = r['target']
        assert (t,r['seed']) == (z['names'][i],k+42)
        if t in EXCLUDED:
            continue
        root = pool/str(r['part'])/'tasks'/r['task']
        assert sha(root/'empirical_pool.json')==r['pool_sha'] and sha(root/'manifest.json')==r['manifest_sha']
        m = read(root/'manifest.json')
        assert sha(root/'poses.sdf') == next(a['sha256'] for a in m['artifacts'] if a['name']=='poses.sdf')
        ref = files[t]['reference']
        p = pb/'source'/ref['path']
        assert sha(p)==ref['sha256']
        rm = Chem.RemoveHs(Chem.SDMolSupplier(str(p),removeHs=False)[0])
        Chem.AssignStereochemistryFrom3D(rm)
        mol = Chem.SDMolSupplier(str(root/'poses.sdf'),removeHs=False,sanitize=False)[0]
        Chem.SanitizeMol(mol)
        pm = Chem.RemoveHs(mol)
        Chem.AssignStereochemistryFrom3D(pm,replaceExistingTags=True)
        matches = pm.GetSubstructMatches(rm,uniquify=False,useChirality=True,maxMatches=4097)
        assert 0 < len(matches) <= 4096 and rm.GetNumAtoms()==pm.GetNumAtoms() and rm.GetNumBonds()==pm.GetNumBonds()
        coords = {v['candidate_id']:v['heavy_coords'] for v in read(root/'empirical_pool.json')['candidates']}
        xyz = np.array([coords[a] for a in z['ids'][i,k]])
        ref_xyz = rm.GetConformer().GetPositions()
        distances = np.array([np.sqrt(np.square(xyz[:,perm,:]-ref_xyz).sum(axis=2).mean(axis=1)) for perm in matches])
        assert np.allclose(distances.min(axis=0),z['rms'][i,k],rtol=0,atol=1e-10)
        direct[i,k] = distances[0]
    panel = local/'panel-ms3/paired1'
    for i,t in enumerate(z['names'][308:],308):
        arm = 'a-G1' if i<368 else 'b-G1'
        seals = read(panel/(arm+'.seal.json'))['hashes']
        serials, ref, _, _ = load_heavy_crystal(local/'panel_v2/targets'/t/'crystal_ligand_heavy.json')
        for k in range(5):
            task = f'{t}__s{k+42}'
            _,ids,coords = poses(panel/arm/'tasks'/task,seals[task],serials)
            assert ids[:3]==z['ids'][i,k].tolist()
            xyz = np.array([coords[a] for a in ids[:3]])
            direct[i,k] = np.sqrt(np.square(xyz-ref).sum(axis=2).mean(axis=1))
    assert np.isfinite(direct).sum()==6360 and np.all(direct+1e-8 >= z['rms'])
    assert (direct[308:,:,0]<=2).sum()==364
    with out.open('xb') as f:
        np.savez_compressed(f,ids=z['ids'],names=z['names'],direct=direct)
    print('direct control hits', (direct[:308,:,0]<=2).sum(), (direct[308:,:,0]<=2).sum())


if __name__ == '__main__':
    main(*map(Path,sys.argv[1:]))
