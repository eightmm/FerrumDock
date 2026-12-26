"""Check per-conformer state, mapping, local native winner and task receipts."""
from pathlib import Path
import sys
from collections import Counter
import numpy as np
from rdkit import Chem
from frozen24 import read,sha
from strain33 import identity,check,graph
from screen32 import load,save


def main(work,out):
    if not __debug__:
        raise RuntimeError('assertions required')
    rows = []
    for block in ('pilot1','rest1','pb1'):
        p = work/block
        seal = read(p/'all.seal.json')
        assert sha(p/'plan.json')==seal['plan']
        plan = read(p/'plan.json')
        wins = {(r['task'],int(r['candidate_id'])) for r in load(p/'trials.csv')}
        found = set()
        for t,meta in plan['prepared'].items():
            mol = graph(meta['smiles'])
            expected = identity(mol)
            elements = [a.GetAtomicNum() for a in mol.GetAtoms()]
            for idx,conf in enumerate(meta['selected']):
                ligand = Path(conf['path'])
                receipt = conf['receipt']
                assert sha(ligand)==receipt['fdmol_sha256'] and sha(ligand.with_suffix('.pdbqt'))==receipt['pdbqt_sha256']
                assert receipt['isomeric_smiles']==expected and receipt['formal_charge']==Chem.GetFormalCharge(mol)
                assert conf['serials']==[receipt['rdkit_index_to_serial'][str(i)] for i in range(len(elements))]
                effort = Counter()
                for key,digests in seal['hashes'].items():
                    if not key.startswith(t+'_s') or not key.endswith('_c'+str(idx)):
                        continue
                    folder = p/'all/tasks'/key
                    assert [sha(folder/name) for name in ('manifest.json','empirical_pool.json')]==digests
                    m = read(folder/'manifest.json')
                    assert m['inputs']['ligand']['fdmol_sha256']==receipt['fdmol_sha256']
                    dump = read(folder/'empirical_pool.json')
                    assert len(set(dump['heavy_serials']))==len(elements) and set(dump['heavy_serials'])==set(conf['serials'])
                    sdf = folder/'poses.sdf'
                    assert sha(sdf)==next(a['sha256'] for a in m['artifacts'] if a['name']=='poses.sdf')
                    winner = Chem.SDMolSupplier(str(sdf),removeHs=False)[0]
                    assert winner is not None and identity(winner)==expected,key
                    check(winner,expected)
                    pairs = [tuple(map(int,pair.split(':'))) for pair in winner.GetProp('FERRUMDOCK_ATOM_SERIAL_MAP').split(',')]
                    assert len(pairs)==winner.GetNumAtoms() and len(set(v[1] for v in pairs))==len(pairs)
                    assert [v[0] for v in pairs]==list(range(1,len(pairs)+1))
                    ptr = {serial:i-1 for i,serial in pairs}
                    assert [winner.GetAtomWithIdx(ptr[s]).GetAtomicNum() for s in conf['serials']]==elements
                    pos = winner.GetConformer().GetPositions()[[ptr[s] for s in dump['heavy_serials']]]
                    cid = m['poses'][0]['candidate_id']
                    candidate, = [c for c in dump['candidates'] if c['candidate_id']==cid]
                    assert np.allclose(pos,candidate['heavy_coords'],atol=.000051,rtol=0)
                    if (key,cid) in wins:
                        found.add((key,cid))
                    effort.update(tasks=1,evaluations=m['effort']['total_evaluations'],chains=m['effort']['chains_completed'])
                assert effort['tasks']==(20 if idx==0 else 5)
                rows.append(dict(block=block,target=t,conformer=idx,seed=conf['seed'],energy=conf['energy'],delta=conf['energy']-meta['selected'][0]['energy'],rotors=receipt['torsions'],**effort))
        assert found==wins
        print(block,len(seal['hashes']),'verified tasks',len(found),'unique pooled winners')
    save(out,rows)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
