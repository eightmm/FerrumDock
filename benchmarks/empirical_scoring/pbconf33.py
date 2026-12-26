"""PB2 adapter and native rank-1 PB check for the Q33 conformer pilot."""
import hashlib
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path
import sys
import tempfile

import numpy as np
from rdkit import Chem
from frozen24 import read, sha
from screen32 import load, save


def inputs(local,remainder=False):
    root = local/'pb2-308-v1'
    index = root/'source/source.json'
    assert sha(index)=='8ff74780ed7f05a2cead087381e46bd3559dbb4e76381e59b8b455d4a1496e38'
    roster = sorted((r['target_id'] for r in read(index)['targets']),key=lambda t:hashlib.sha256(t.encode()).digest())
    assert len(set(roster))==308
    assert len(roster)==308
    return roster[48:] if remainder else roster[:48]


def files(local,t):
    folder = local/'pb2-308-v1/quality23/all23b'/t
    for role in ('ligand','receptor'):
        receipt = read(folder/role/'receipt.json')
        for suffix in ('fdmol','pdbqt'):
            assert sha(folder/role/(role+'.'+suffix))==receipt[suffix+'_sha256']
    return folder/'receptor/receptor.fdmol',folder/'box.json',folder/'ligand/ligand.pdbqt'


def refs(local,t):
    source = local/'pb2-308-v1/source'
    item, = [r['files'] for r in read(source/'source.json')['targets'] if r['target_id']==t]
    for k in ('reference','receptor'):
        assert sha(source/item[k]['path'])==item[k]['sha256']
    return source/item['reference']['path'],source/item['receptor']['path']


def references(local,t,mol):
    path,_ = refs(local,t)
    ref = Chem.RemoveHs(Chem.SDMolSupplier(str(path),removeHs=False)[0])
    Chem.AssignStereochemistryFrom3D(ref,replaceExistingTags=True)
    matches = ref.GetSubstructMatches(mol,uniquify=False,useChirality=True,maxMatches=4097)
    assert 0<len(matches)<=4096 and ref.GetNumAtoms()==mol.GetNumAtoms() and ref.GetNumBonds()==mol.GetNumBonds(),t
    return ref.GetConformer().GetPositions()[np.array(matches)]


def worker(args):
    import joint24 as j
    local,out,t,rows,*additional = args
    ref,rec = refs(local,t)
    seal = read(out/'all.seal.json')
    extra = read(additional[0]/'all.seal.json') if additional else None
    with tempfile.TemporaryDirectory() as tmp:
        file = Path(tmp)/'winners.sdf'
        with Chem.SDWriter(str(file)) as writer:
            for row in rows:
                root,source = out,seal
                if row['task'] not in seal['hashes']:
                    root,source = additional[0],extra
                folder = root/'all/tasks'/row['task']
                assert sha(folder/'manifest.json')==source['hashes'][row['task']][0]
                m = read(folder/'manifest.json')
                rank = int(row.get('native_rank',1))
                assert 1<=rank<=len(m['poses']) and int(row['candidate_id'])==m['poses'][rank-1]['candidate_id']
                assert sha(folder/'poses.sdf')==next(a['sha256'] for a in m['artifacts'] if a['name']=='poses.sdf')
                mol = Chem.SDMolSupplier(str(folder/'poses.sdf'),removeHs=False)[rank-1]
                mol = Chem.AddHs(Chem.RemoveHs(mol),addCoords=True)
                mol.SetProp('_Name',t)
                writer.write(mol)
        checks = j.pb._evaluate_pb_df(j.engine._WORKER_PB,file,ref,rec)
    assert len(rows)==len(checks)>0
    for row,check in zip(rows,checks):
        assert not check['pb_missing_checks']
        row['valid']=int(check['pb_valid'])
        row['joint']=int(row['valid'] and int(row['top1']))
        row['failed']=';'.join(check['pb_failed_checks'])
    return rows


def main(local,out):
    import joint24 as j
    if not __debug__:
        raise RuntimeError('assertions required')
    rows = load(out/'trials.csv')
    jobs = [(local,out,t,[r for r in rows if r['target']==t]) for t in sorted({r['target'] for r in rows})]
    with ProcessPoolExecutor(5,mp_context=mp.get_context('spawn'),initializer=j.engine._init_eval_worker,initargs=(True,)) as ex:
        checked = [r for sub in ex.map(worker,jobs) for r in sub]
    assert len(checked)==len(jobs)*10
    save(out/'joint.csv',checked)
    for arm in ('single','multi'):
        group = [r for r in checked if r['arm']==arm]
        print(arm,len(group),sum(v['valid'] for v in group),sum(v['joint'] for v in group))


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
