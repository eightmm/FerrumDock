"""PoseBusters audit of locked predictions. Evaluate rank 1 and every RMSD hit.

Reconstruct a heavy conformer from its own task's native SDF template. Use
native 4-decimal V2000 precision for PB checks and retain original frozen RMSD.
"""
import argparse
import csv
import json
import multiprocessing as mp
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from rdkit import Chem
import eval_pb2_308_gpu as engine
from frozen24 import require, sha, read
from sweep24 import csvfile
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'posebusters_v2'))
import run_posebusters_v2 as pb


def worker(args):
    target, ref, rec, trials = args
    unique = {}
    grouped = []
    for path, digest, preds in trials:
        require(sha(path/'empirical_pool.json')==digest, 'changed pool')
        cs = {c['candidate_id']:c for c in read(path/'empirical_pool.json')['candidates']}
        m = read(path/'manifest.json')
        sdf = path/'poses.sdf'
        require(sha(sdf)==next(a['sha256'] for a in m['artifacts'] if a['name']=='poses.sdf'), 'SDF drift')
        native = {z['candidate_id']:mol for z,mol in zip(m['poses'],Chem.SDMolSupplier(str(sdf),removeHs=False),strict=True)}
        template = Chem.RemoveHs(next(iter(native.values())))
        for pred in preds:
            keys=[]
            for rank in range(1,10):
                hit=float(pred[f'rmsd{rank}'])<=2
                if rank>1 and not hit:
                    continue
                c=cs[int(pred[f'id{rank}'])]
                xyz=c['heavy_coords']
                if c['candidate_id'] in native:
                    # Preserve stereo-defining explicit imine H (5SAK/8D5D).
                    mol=Chem.RemoveHs(native[c['candidate_id']])
                    hi=[a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum()!=1]
                    require(np.allclose(mol.GetConformer().GetPositions()[hi],xyz,atol=.000051,rtol=0),'native pose mismatch')
                else:
                    mol=Chem.Mol(template)
                    require(len(xyz)==mol.GetNumAtoms(), 'cannot reconstruct stereo-defining H: '+target)
                    for i,point in enumerate(xyz):
                        mol.GetConformer().SetAtomPosition(i,tuple(float(f'{v:.4f}') for v in point))
                    Chem.AssignStereochemistryFrom3D(mol,replaceExistingTags=True)
                mol=Chem.AddHs(mol,addCoords=True)
                mol.SetProp('_Name',target)
                key=Chem.MolToMolBlock(mol)
                unique.setdefault(key,mol)
                keys.append((rank,key,hit))
            grouped.append((pred,keys))
    with tempfile.TemporaryDirectory() as tmp:
        sdf=Path(tmp)/'selected.sdf'
        with Chem.SDWriter(str(sdf)) as writer:
            for mol in unique.values():
                writer.write(mol)
        checks=pb._evaluate_pb_df(engine._WORKER_PB,sdf,ref,rec)
        require(len(checks)==len(unique) and not any(x['pb_missing_checks'] for x in checks),'PB checks')
        by_key=dict(zip(unique,checks))
    result=[]
    for p,keys in grouped:
        first=by_key[keys[0][1]]
        joint=next((rank for rank,key,hit in keys if hit and by_key[key]['pb_valid']),0)
        result.append([target,p['seed'],p['width'],p['model'],int(first['pb_valid']),joint,';'.join(first['pb_failed_checks'])])
    return result


def main(root,source,predictions,out,workers):
    out.mkdir()
    pred_sha=sha(predictions)
    require(sha(source/'source.json')=='8ff74780ed7f05a2cead087381e46bd3559dbb4e76381e59b8b455d4a1496e38','source manifest')
    groups={}
    with predictions.open() as f:
        for row in csv.DictReader(f):
            key=row['target'],int(row['seed']),int(row['width'])
            groups.setdefault(key,[]).append(row)
    tasks={}
    for width in (20,32,50):
        pool=root/f'pool{width}'
        for row in read(pool/'sealed.json')['rows']:
            key=row['target'],row['seed'],width
            path=pool/str(row['part'])/'tasks'/row['task']
            require(sha(path/'manifest.json')==row['manifest_sha'],'manifest drift')
            preds=groups.pop(key)
            require(len(preds)==4 and {p['model'] for p in preds}=={'G1','mask_cv','core_grid_cv','coef_cv'},'models')
            tasks.setdefault(row['target'],[]).append((path,row['pool_sha'],preds))
    require(not groups and len(tasks)==308 and sha(predictions)==pred_sha, 'prediction provenance')
    jobs=[]
    for t in read(source/'source.json')['targets']:
        paths=[]
        for name in ('reference','receptor'):
            info=t['files'][name]
            path=source/info['path']
            require(sha(path)==info['sha256'],'reference drift')
            paths.append(path)
        jobs.append((t['target_id'],*paths,tasks[t['target_id']]))
    rows=[]
    with ProcessPoolExecutor(workers,mp_context=mp.get_context('spawn'),initializer=engine._init_eval_worker,initargs=(True,)) as pool:
        for result in pool.map(worker,jobs):
            (out/(result[0][0]+'.json')).write_text(json.dumps(result))
            rows.extend(result)
    require(len(rows)==1540*12,'missing predictions')
    csvfile(out/'joint.csv',['target','seed','width','model','pb1','joint','failed_checks'],rows)
    summary=[]
    for width,model in sorted({tuple(row[2:4]) for row in rows}):
        sub=[r for r in rows if r[2:4]==[width,model]]
        require(len(sub)==1540,'denominator')
        summary.append([width,model,sum(r[4] for r in sub),*[sum(0<r[5]<=k for r in sub) for k in (1,3,9)]])
    csvfile(out/'summary.csv',['width','model','pb1','joint1','joint3','joint9'],summary)
    (out/'predictions.sha256').write_text(pred_sha+'\n')
    print(summary)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('root','source','predictions','out'):
        p.add_argument(arg,type=Path)
    p.add_argument('--workers',type=int,default=6)
    main(**vars(p.parse_args()))
