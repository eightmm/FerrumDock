"""Validate a sealed ordered PB2 pool; join labels only after verifying every digest.

Run under the benchmark RDKit venv. Uses native SDF atom order as an independent
check on heavy_xyz order; never uses crystal geometry to choose a chemical state.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

TERMS = ('vina_inter vina_intra vinardo_inter vinardo_intra hbond pi_parallel pi_tshaped '
         'cation_pi ionic_attract ionic_repulse hydrophobic_sat torsion_strain electrostatic '
         'vdw buried_polar halogen_bond pb_wall metal_coord hbond_geom_resid torsion_strain_hinge').split()
CORE = np.array([1.,1.,0,0,0,0,0,0,.6,.4,.15,0,0,0,0,.3,0,0,0,0])
EXCLUDED = {'5SAK_ZRY','6XHT_V2V','7B94_ANP','8D5D_5DK','8G0V_YHT'}


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def fold(target):
    return int(hashlib.sha256(target.encode()).hexdigest(), 16) % 5


def features(candidates):
    require(all(set(c['raw_terms']) == set(TERMS) for c in candidates), 'raw feature schema')
    x = np.array([[c['raw_terms'][k] for k in TERMS] for c in candidates], dtype=np.float64)
    require(np.isfinite(x).all(), 'nonfinite raw term')
    scores = np.add.accumulate(x * CORE, axis=1)[:, -1]
    require(np.allclose(scores, [c['core_v1_score'] for c in candidates], rtol=0, atol=5.1e-9), 'core score drift')
    return x, np.argsort(scores, kind='stable')


def main(pool, source, output):
    from rdkit import Chem
    seal = read(pool / 'sealed.json')
    rows = sorted(seal['rows'], key=lambda r: (r['target'], r['seed']))
    width = seal['width']
    require(sha(source / 'source.json') == '8ff74780ed7f05a2cead087381e46bd3559dbb4e76381e59b8b455d4a1496e38', 'source manifest')
    files = {t['target_id']: t['files'] for t in read(source / 'source.json')['targets']}
    require([(r['target'],r['seed']) for r in rows] == [(t,s) for t in sorted(files) for s in range(42,47)], 'roster')
    def folder(r):
        return pool / str(r['part']) / 'tasks' / r['task']
    for r in rows:
        root = folder(r)
        require(not r['effort_mismatch'] and sha(root/'empirical_pool.json') == r['pool_sha']
                and sha(root/'manifest.json') == r['manifest_sha'], r['task'])
        m = read(root/'manifest.json')
        require(sha(root/'poses.sdf') == next(a['sha256'] for a in m['artifacts'] if a['name']=='poses.sdf'), 'SDF drift')
    x = np.zeros((len(rows), width, len(TERMS)))
    ids = np.full((len(rows),width),-1,dtype=np.int64)
    rmsd = np.full(ids.shape,np.inf)
    unassigned = np.zeros(len(rows), dtype=bool)
    for i,r in enumerate(rows):
        t = r['target']
        root = folder(r)
        m = read(root/'manifest.json')
        rec = Path(m['inputs']['receptor']['fdmol_path'])
        require(sha(rec) == m['inputs']['receptor']['fdmol_sha256'], 'receptor drift')
        unassigned[i] = 'charge-domain=' in rec.read_text()
        p = read(root/'empirical_pool.json')
        cs = p['candidates']
        n = len(cs)
        require(not p['pb_clash_polish'] and p['pre_rmsd_cutoff']==2 and 9 <= n <= width, r['task'])
        require(all(c['feasible'] and not c['polished'] and c['pool_index']==j for j,c in enumerate(cs)), 'candidate eligibility '+r['task'])
        x[i,:n],order = features(cs)
        ids[i,:n] = [c['candidate_id'] for c in cs]
        require(len(set(ids[i,:n]))==n and ids[i,order[:9]].tolist()==[z['candidate_id'] for z in m['poses']], 'rank drift '+r['task'])
        xyz = np.array([c['heavy_coords'] for c in cs])
        require(np.isfinite(xyz).all() and len(set(p['heavy_serials']))==xyz.shape[1], 'coordinates')
        mols = list(Chem.SDMolSupplier(str(root/'poses.sdf'),removeHs=False,sanitize=False))
        require(len(mols)==9, 'modes')
        for mol,j in zip(mols,order):
            heavy = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum()!=1]
            require(np.allclose(mol.GetConformer().GetPositions()[heavy],xyz[j],atol=.000051,rtol=0), 'atom order '+r['task'])
        if t in EXCLUDED:
            continue
        ref = files[t]['reference']
        path = source/ref['path']
        require(sha(path)==ref['sha256'],'reference drift')
        rm = Chem.RemoveHs(Chem.SDMolSupplier(str(path), removeHs=False)[0])
        Chem.AssignStereochemistryFrom3D(rm)
        Chem.SanitizeMol(mols[0])
        pm = Chem.RemoveHs(mols[0])
        Chem.AssignStereochemistryFrom3D(pm,replaceExistingTags=True)
        matches = pm.GetSubstructMatches(rm,uniquify=False,useChirality=True,maxMatches=4097)
        require(0<len(matches)<=4096 and rm.GetNumAtoms()==pm.GetNumAtoms()==xyz.shape[1]
                and rm.GetNumBonds()==pm.GetNumBonds(), 'graph '+r['task'])
        rx = rm.GetConformer().GetPositions()
        for perm in matches:
            dist = np.sqrt(np.square(xyz[:,perm,:]-rx).sum(axis=2).mean(axis=1))
            rmsd[i,:n] = np.minimum(rmsd[i,:n],dist)
    with output.open('xb') as stream:
        np.savez_compressed(stream, x=x, terms=TERMS, rmsd=rmsd, ids=ids, charge_domain=unassigned,
                            targets=[r['target'] for r in rows], seeds=[r['seed'] for r in rows],
                            seal_sha=sha(pool/'sealed.json'))
    print(width, 'candidates', int((ids>=0).sum()), 'charge restricted', int(unassigned.sum()),
          'oracle', int((rmsd.min(axis=1)<=2).sum()),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('pool','source','output'):
        ap.add_argument(name,type=Path)
    main(**vars(ap.parse_args()))
