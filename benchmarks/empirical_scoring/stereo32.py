"""Locate RDKit bond-direction warnings on native PB inputs without changing any labels."""
import csv
import logging
import sys
from pathlib import Path
from rdkit import Chem, rdBase
from frozen24 import read, sha


class Capture(logging.Handler):
    def __init__(self):
        super().__init__()
        self.messages = []

    def emit(self, record):
        self.messages.append((self.stage,record.getMessage()))


def main(pb, out):
    if not __debug__:
        raise RuntimeError('assertions required')
    pool = pb/'quality24/pool20'
    rdBase.LogToPythonLogger()
    logger = logging.getLogger('rdkit')
    capture = Capture()
    capture.stage = 'setup'
    logger.addHandler(capture)
    rows = []
    checked = 0
    refs = read(pb/'source/source.json')['targets']
    for target in refs:
        entry = target['files']['reference']
        path = pb/'source'/entry['path']
        assert sha(path) == entry['sha256']
        capture.messages.clear()
        capture.stage = 'reference_load'
        ref = Chem.SDMolSupplier(str(path), removeHs=False)[0]
        assert ref is not None
        capture.stage = 'reference_assign_3d'
        Chem.AssignStereochemistryFrom3D(ref,replaceExistingTags=True)
        if capture.messages:
            rows.append(dict(target=target['target_id'],seed='',rank='',same_smiles='',
                             stages=';'.join(s for s,_ in capture.messages),warnings=';'.join(v for _,v in capture.messages)))
    for r in read(pool/'sealed.json')['rows']:
        root = pool/str(r['part'])/'tasks'/r['task']
        assert sha(root/'manifest.json') == r['manifest_sha']
        m = read(root/'manifest.json')
        sdf = root/'poses.sdf'
        assert sha(sdf)==next(a['sha256'] for a in m['artifacts'] if a['name']=='poses.sdf')
        capture.stage = 'supplier'
        supplier = Chem.SDMolSupplier(str(sdf),removeHs=False)
        for rank in range(3):
            capture.messages.clear()
            capture.stage = 'load'
            mol = supplier[rank]
            assert mol is not None
            capture.stage = 'remove_h'
            heavy = Chem.RemoveHs(mol)
            capture.stage = 'add_h'
            full = Chem.AddHs(heavy,addCoords=True)
            capture.stage = 'write'
            block = Chem.MolToMolBlock(full)
            capture.stage = 'reload'
            check = Chem.MolFromMolBlock(block,removeHs=False)
            assert check is not None
            capture.stage = 'compare'
            before = Chem.MolToSmiles(Chem.RemoveHs(full),isomericSmiles=True)
            after = Chem.MolToSmiles(Chem.RemoveHs(check),isomericSmiles=True)
            capture.stage = 'assign_3d'
            Chem.AssignStereochemistryFrom3D(check,replaceExistingTags=True)
            checked += 1
            if capture.messages or before!=after:
                rows.append(dict(target=r['target'],seed=r['seed'],rank=rank+1,same_smiles=int(before==after),
                                 stages=';'.join(s for s,_ in capture.messages),warnings=';'.join(v for _,v in capture.messages)))
    assert checked==4620
    with out.open('x',newline='') as f:
        w = csv.DictWriter(f,fieldnames=['target','seed','rank','same_smiles','stages','warnings'])
        w.writeheader()
        w.writerows(rows)
    print('checked',checked,'flagged',len(rows),'changed',sum(r['same_smiles']==0 for r in rows),'targets',sorted({v['target'] for v in rows}))


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
