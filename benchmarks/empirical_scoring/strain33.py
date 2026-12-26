"""Q33 within-state MMFF94s strain on audited native top-three candidates.

No RMSD, receptor, reference coordinates, or PB labels enter the force field.
Use the native SDF graph, prepared SMILES identity and full-precision poses.
"""
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from rdkit import Chem, rdBase
from rdkit.Chem import AllChem
from frozen24 import read, sha


class Unavailable(ValueError):
    pass


def identity(mol):
    return Chem.MolToSmiles(Chem.RemoveHs(mol),isomericSmiles=True)


def check(mol, expected):
    copy = Chem.Mol(mol)
    Chem.RemoveStereochemistry(copy)
    Chem.AssignStereochemistryFrom3D(copy,replaceExistingTags=True)
    if identity(copy)!=expected:
        raise Unavailable('3D identity mismatch')


def graph(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or len(Chem.GetMolFrags(mol))!=1 or mol.GetStereoGroups():
        raise Unavailable('unsupported graph')
    if any(a.GetIsotope() or a.GetAtomMapNum() or a.GetNumRadicalElectrons() or not a.GetAtomicNum() for a in mol.GetAtoms()):
        raise Unavailable('unsupported atom')
    if any(s.specified!=Chem.StereoSpecified.Specified or s.type not in
           (Chem.StereoType.Atom_Tetrahedral,Chem.StereoType.Bond_Double)
           for s in Chem.FindPotentialStereo(Chem.AddHs(mol))):
        raise Unavailable('unassigned stereo')
    if not AllChem.MMFFHasAllMoleculeParams(Chem.AddHs(mol)):
        raise Unavailable('MMFF parameters')
    return mol


def minimize(mol, fixed, expected):
    props = AllChem.MMFFGetMoleculeProperties(mol,mmffVariant='MMFF94s')
    if props is None:
        raise Unavailable('MMFF typing')
    ff = AllChem.MMFFGetMoleculeForceField(mol,props,nonBondedThresh=100.)
    if ff is None:
        raise Unavailable('MMFF force field')
    heavy = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum()!=1]
    before = mol.GetConformer().GetPositions()[heavy]
    if fixed:
        for idx in heavy:
            ff.AddFixedPoint(idx)
    ff.Initialize()
    start = ff.CalcEnergy()
    status = ff.Minimize(maxIts=1000)
    end = ff.CalcEnergy()
    if status:
        raise Unavailable('fixed nonconvergence' if fixed else 'free nonconvergence')
    if not np.isfinite([start,end]).all() or end > start + 1e-5:
        raise Unavailable('nonfinite or increased energy')
    if fixed and not np.array_equal(before,mol.GetConformer().GetPositions()[heavy]):
        raise RuntimeError('fixed heavy coordinates changed')
    # RDKit MMFF typing changes aromatic flags on its input. Re-sanitize a
    # copy before comparing graph/stereo; never edit the prepared files.
    clean = Chem.Mol(mol)
    Chem.SanitizeMol(clean)
    check(clean,expected)
    return end


def pose_energy(native, xyz, expected):
    if native is None or identity(native)!=expected:
        raise Unavailable('native graph mismatch')
    mol = Chem.RemoveHs(native)
    # RemoveHs retains explicit hydrogens defining imine geometry. Preserve
    # their native coordinates until hydrogen minimization, not as heavy slots.
    heavy = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum()!=1]
    if len(heavy)!=len(xyz):
        raise Unavailable('heavy count mismatch')
    conf = mol.GetConformer()
    if not np.allclose(conf.GetPositions()[heavy],xyz,atol=.000051,rtol=0):
        raise RuntimeError('heavy order mismatch')
    for i,p in zip(heavy,xyz,strict=True):
        conf.SetAtomPosition(i,p.tolist())
    check(mol,expected)
    full = Chem.AddHs(mol,addCoords=True)
    check(full,expected)
    frozen = minimize(full,True,expected)
    relaxed = minimize(full,False,expected)
    if relaxed > frozen+1e-4:
        raise Unavailable('energy inconsistency')
    return frozen,relaxed


def reference(mol,expected):
    energies = []
    for seed in range(3330,3334):
        m = Chem.AddHs(mol)
        p = AllChem.ETKDGv3()
        p.numThreads = 1
        p.randomSeed = seed
        p.enforceChirality = True
        if AllChem.EmbedMolecule(m,p)!=0:
            continue
        try:
            check(m,expected)
            energies.append(minimize(m,False,expected))
        except Unavailable:
            continue
    return energies


def target(args):
    t, folders, ids, ref_subset = args
    records = []
    attempts = []
    error = ''
    for k,folder in enumerate(folders):
        manifest = read(folder/'manifest.json')
        file = manifest['inputs']['ligand']
        if not k:
            inp = file
            path = Path(file['fdmol_path']).with_suffix('.pdbqt')
            assert sha(path)==file['pdbqt_sha256']
            text = path.read_text().splitlines()
            smiles, = [s.split()[2] for s in text if s.startswith('REMARK SMILES ') and not s.startswith('REMARK SMILES IDX ')]
            try:
                mol = graph(smiles)
                expected = identity(mol)
                if ref_subset:
                    attempts = reference(mol,expected)
            except Unavailable as exc:
                error = str(exc)
        assert file==inp
        assert ids[k].tolist()==[r['candidate_id'] for r in manifest['poses'][:3]]
        sdf = folder/'poses.sdf'
        assert sha(sdf)==next(a['sha256'] for a in manifest['artifacts'] if a['name']=='poses.sdf')
        poses = Chem.SDMolSupplier(str(sdf),removeHs=False)
        pool = read(folder/'empirical_pool.json')
        candidates = {a['candidate_id']:a for a in pool['candidates']}
        for rank,idx in enumerate(ids[k]):
            r = dict(target=t,seed=k+42,rank=rank+1,id=idx,rotors=inp['active_torsion_count'],
                     reason=error,frozen='',relaxed='',strain='',etkdg_attempted=int(ref_subset and not error)*4,
                     etkdg_success=len(attempts),etkdg_min=min(attempts) if attempts else '')
            if not error:
                try:
                    native = poses[rank]
                    if native is not None:
                        pairs = [tuple(map(int,v.split(':'))) for v in native.GetProp('FERRUMDOCK_ATOM_SERIAL_MAP').split(',')]
                        assert [v[0] for v in pairs]==list(range(1,native.GetNumAtoms()+1))
                        assert len(set(v[1] for v in pairs))==len(pairs)
                        assert [pairs[a.GetIdx()][1] for a in native.GetAtoms() if a.GetAtomicNum()!=1]==pool['heavy_serials']
                    frozen,relaxed = pose_energy(native,np.array(candidates[idx]['heavy_coords']),expected)
                    r.update(frozen=frozen,relaxed=relaxed,strain=max(0.,frozen-relaxed))
                except Unavailable as exc:
                    r['reason'] = str(exc)
            records.append(r)
    return records


def main(local,out):
    if not __debug__:
        raise RuntimeError('assertions required')
    out.mkdir()
    run = local/'interaction26/run1'
    assert sha(run/'keys.npz')==read(run/'seal.json')['keys.npz']
    z = dict(np.load(run/'keys.npz'))
    pool = local/'pb2-308-v1/quality24/pool20'
    tasks = sorted(read(pool/'sealed.json')['rows'],key=lambda r:(r['target'],r['seed']))
    sealed = np.load(local/'quality27/fixed/network.npz')
    assert np.array_equal(z['ids'],sealed['ids']) and np.array_equal(z['names'],sealed['names'])
    jobs = []
    for i,t in enumerate(z['names']):
        folders = []
        for k in range(5):
            if i<308:
                r = tasks[5*i+k]
                assert (t,k+42)==(r['target'],r['seed'])
                folder = pool/str(r['part'])/'tasks'/r['task']
                assert sha(folder/'manifest.json')==r['manifest_sha']
            else:
                folder = local/'panel-ms3/terms1/tasks'/f'{t}__s{k+42}'
            assert sha(folder/'empirical_pool.json')==sealed['hashes'][i,k]
            folders.append(folder)
        jobs.append((t,folders,z['ids'][i],i<32 or 308<=i<340))
    rows = []
    with ProcessPoolExecutor(6) as executor:
        for sub in executor.map(target,jobs):
            rows.extend(sub)
    assert len(rows)==6435
    with (out/'energies.csv').open('x',newline='') as stream:
        w = csv.DictWriter(stream,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out/'seal.json').write_text(json.dumps(dict(rdkit=rdBase.rdkitVersion,script=sha(Path(__file__)),energies=sha(out/'energies.csv'),source=sha(run/'keys.npz'))))
    from collections import Counter
    print(Counter(v['reason'] for v in rows))


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
