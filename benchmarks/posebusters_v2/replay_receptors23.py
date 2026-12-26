"""Rebuild the mixed-policy PB2 cohort from original inputs only (not a default success rate).

Run with the pinned offline chemistry Python. The output directory must be new.
The known-pocket reference is used for the box only, never for branch selection.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

SOURCE = '8ff74780ed7f05a2cead087381e46bd3559dbb4e76381e59b8b455d4a1496e38'
HIS = {'7NUT': ['B:306'], '7PIH': ['B:23'], '7QPP': ['A:377'], '7UJ5': ['A:0'],
       '7ZCC': ['A:273','C:273'], '7CTM': ['A:0']}
COMPLETION = {'7AFX':'ser00', '7XPO':'nad130', '6XBO':'olc-forward'}
POCKET = {'7M31', '8F4J'}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def options(tid, data, repair, box):
    entry, ligand = tid.split('_')
    h = data / 'research09'
    header = h / (entry + ('.cif' if entry in {'7PRI','7Q5I','7A9H'} else '.pdb'))
    ccd = ['--ccd', data/'gap09/resources']
    fix = ['--repair-sidechains','--repair-python',repair]
    special = {
        '7Q27': ['--n-glycans','--linked-components','--pb2-q27-no-boric-acid',header],
        '7TOM': ['--pb2-tom-model',header,'060-300'],
        '7ZTL': [*fix,'--ion02','--linked-components','--pb2-ztl-model',header],
        '7PRI': [*fix,'--n-glycans','--pb2-pri-model',header],
        '7Q5I': ['--pb2-q5i-model',header,'thiol'],
        '7WKL': ['--pb2-wkl-model',header,'B'],
        '7A9H': [*fix,'--pb2-a9h-model',header,'psi-150'],
        '7WUX': [*fix,'--drop-orphan-h','--ligand-name',ligand,'--pb2-wux-model',header,'rot1'],
        '8BTI': [*fix,'--n-glycans','--pb2-bti-model',header],
        '7XRL': ['--pb2-xrl-model',header,'--xrl-nonbonded-hypothesis'],
        '7O1T': [*fix,'--free-thiol','--pb2-o1t-model',header,'extended'],
        '7SUC': ['--pb2-suc-model',header],
        '7B2C': [*fix,'--pb2-b2c-no-xenon',header],
        '7D6O': ['--pb2-d6o-model',header],
        '7WY1': ['--pb2-wy1-model',header],
        '7RZL': ['--pb2-rzl-model',header,'od-rot'],
        '7M31': ['--pb2-m31-pocket',header,box],
        '8F4J': ['--pb2-f4j-pocket',header,box],
        '7W06': [*fix,'--ion02','--pb2-w06-mse',header],
    }
    if entry in special:
        return 'pocket' if entry in POCKET else 'experimental', ([] if entry=='7A9H' else ccd) + special[entry]
    common = [*fix,'--ion02','--linked-components','--n-glycans','--repair-alpha','--free-thiol',
              '--ligand-name',ligand,'--drop-orphan-h','--repair-carbonyl']
    if entry != '7RNI':
        ccd = ['--ccd',data/'resources']
    if entry in HIS:
        return 'experimental', common + ccd + [x for k in HIS[entry] for x in ('--histidine',k+'=HID')]
    if entry in ('6YSP','7Q25'):
        return 'experimental', common + ccd + ['--pb2-his-model',entry,header]
    specific = {'7PJQ':['--repair-gly-start','A:344','B'],
                '8F8E':['--repair-gly-end',header,'az030-pl060'],
                '7RNI':['--pb2-rni-free-ace',header]}
    if entry in COMPLETION:
        specific[entry] = ['--pb2-completion',COMPLETION[entry],header]
    control = {'7P1F':['--snn-links','7P1F','944d855b98d29bbc12e724245c059e52d8b21265fa6fcf558f1a7bfe915c0d10',header],
               '8CSD':['--kdo-links',h/'kdo.json']}
    return ('experimental' if entry in specific else 'biological',
            common + ccd + ['--his-ph','7.4'] + specific.get(entry,control.get(entry,[])))


def make_box(path):
    from rdkit import Chem
    mol = Chem.SDMolSupplier(str(path), removeHs=False, strictParsing=True)[0]
    conf = mol.GetConformer()
    xyz = [tuple(conf.GetAtomPosition(a.GetIdx())) for a in mol.GetAtoms() if a.GetAtomicNum()>1]
    ranges = [(min(v),max(v)) for v in zip(*xyz)]
    return dict(center=[round((a+b)/2,4) for a,b in ranges], size=[round(max(b-a+10,20),4) for a,b in ranges],
                face_padding_angstrom=5.0,total_padding_angstrom=10.0,min_size_angstrom=20.0,
                box_policy='known-pocket-holo-redocking',source='reference_ligand_heavy_atoms')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('data','fdprep','binary','repair-python','out'):
        parser.add_argument('--'+field, required=True, type=Path)
    parser.add_argument('--jobs',type=int,default=4,choices=range(1,13))
    args = parser.parse_args()
    source = args.data/'source'
    if sha(source/'source.json') != SOURCE:
        raise ValueError('source manifest mismatch')
    targets = json.loads((source/'source.json').read_text())['targets']
    roster = (source/'roster.txt').read_text().split()
    if [t['target_id'] for t in targets] != roster or len(set(roster)) != 308 or len(roster) != 308:
        raise ValueError('roster mismatch')
    args.out.mkdir()
    binary_hash = sha(args.binary)

    def prepare(t):
        tid = t['target_id']
        dest = args.out/tid
        dest.mkdir()
        paths = {}
        for k in ('start','receptor','reference'):
            item = t['files'][k]
            paths[k] = source/item['path']
            if sha(paths[k]) != item['sha256']:
                raise ValueError(f'{tid} {k} digest mismatch')
        box = dest/'box.json'
        box.write_text(json.dumps(make_box(paths['reference']),indent=2)+'\n')
        tier, opts = options(tid,args.data,args.repair_python,box)
        row = dict(target=tid,tier=tier,box_sha256=sha(box))
        for role in ('ligand','receptor'):
            f = paths['start' if role=='ligand' else role]
            folder = dest/role
            cmd = [sys.executable,args.fdprep,role,f,'--binary',args.binary,'-o',folder]
            if role=='receptor':
                cmd.extend(['--preset','biological','--require-complete-residues',*opts])
            (dest/(role+'.argv.json')).write_text(json.dumps(list(map(str,cmd))))
            with (dest/(role+'.log')).open('x') as log:
                proc = subprocess.run(cmd,stdout=log,stderr=log,timeout=1800)
                row[role] = 'rejected'
                row[role+'_sha256'] = ''
                if proc.returncode:
                    if folder.exists():
                        raise ValueError(f'published failed {tid} {role}')
                    continue
                m = json.loads((folder/'receipt.json').read_text())
                fd = folder/(role+'.fdmol')
                digest = sha(folder/(role+'.pdbqt'))
                if (m['source_sha256']!=sha(f) or m['binary_sha256']!=binary_hash or m['pdbqt_sha256']!=digest
                        or sha(fd)!=m['fdmol_sha256'] or m.get('omitted_residues')):
                    raise ValueError(f'invalid receipt: {tid} {role}')
                subprocess.run([args.binary,'inspect-prepared',fd],stdout=log,stderr=log,check=True)
                row[role], row[role+'_sha256'] = 'verified',digest
        return row

    totals = Counter()
    with ThreadPoolExecutor(args.jobs) as pool, (args.out/'audit.csv').open('x',newline='') as f:
        for i,row in enumerate(pool.map(prepare,targets)):
            if not i:
                writer = csv.DictWriter(f,fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            totals[row['tier'],row['ligand'],row['receptor']] += 1
    print(totals)
    if any(l!='verified' or r!='verified' for _,l,r in totals):
        raise SystemExit('one or more targets rejected; see audit.csv')


if __name__ == '__main__':
    main()
