"""Audit Q33 Panel v2 conformer mappings. Does not transfer any dihedral angles."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

from cooperative_panel import SEEDS, require
from run_frozen_ablation import bootstrap_ci_pp


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def topology(folder, serials):
    indices = {s:i for i,s in enumerate(serials)}
    require(len(indices)==len(serials)>0, 'duplicate or empty serial map')
    axes,types = [],{}
    for line in (folder/'ligand.pdbqt').read_text().splitlines():
        if line.startswith(('ATOM  ','HETATM')):
            serial = int(line[6:11])
            require(serial not in types,'duplicate PDBQT serial')
            types[serial] = line[77:].strip()
        if line.startswith('BRANCH '):
            _,a,b = line.split()
            axes.append((indices[int(a)],indices[int(b)]))
    # Panel v2 atom records are sparse. Absence is not evidence of charge zero.
    require(set(indices)<=types.keys() and all(t in ('HD','H') for i,t in types.items() if i not in indices),
            'unmapped heavy atom')
    atoms = {idx:types[s] for s,idx in indices.items()}
    retained = Counter()
    bonds = {}
    for line in (folder/'ligand.fdmol').read_text().splitlines():
        if line.startswith('bond '):
            _,a,b,*fields = line.split()
            if int(a) in indices and int(b) in indices:
                key = tuple(sorted((indices[int(a)],indices[int(b)])))
                require(key not in bonds,'duplicate mapped heavy bond')
                bonds[key] = tuple(fields)
            else:
                a,b = int(a),int(b)
                if a not in indices:
                    a,b = b,a
                require(a in indices and b not in indices and b in types,'invalid retained H bond')
                retained[indices[a],types[b]] += 1
    undirected = {tuple(sorted(axis)) for axis in axes}
    require(len(undirected)==len(axes) and undirected<=bonds.keys(), 'unmapped or duplicate axis')
    return axes, (atoms,retained), bonds


def classify(source, candidate):
    original,atoms,bonds = source
    trial,other,edges = candidate
    require(atoms==other and bonds==edges, 'mapped heavy graph differs')
    require({frozenset(p) for p in original}=={frozenset(p) for p in trial}, 'axis identity drift')
    if set(original)!=set(trial):
        return 'reversed'
    return 'reordered' if original!=trial else 'same'


def audit(local, manifest):
    targets = json.loads(manifest.read_text())['targets']
    categories,rows = {},{}
    for subset in ('pilot1','rest1'):
        root = local/'quality33'/subset
        plan = json.loads((root/'plan.json').read_text())
        require(plan['panel']==sha(manifest) and sha(root/'plan.json')==json.loads(
            (root/'all.seal.json').read_text())['plan'], 'plan mismatch')
        for code,v in plan['prepared'].items():
            require(code not in categories and len(v['selected'])==4,'overlap or incomplete conformer set')
            original = local/'panel_v2/targets'/code
            for name in ('ligand.pdbqt','ligand.fdmol'):
                require(sha(original/name)==targets[code]['files'][name]['sha256'],'input drift')
            source = topology(original,v['source_serials'])
            flags = set()
            for c in v['selected']:
                folder = root/code/str(c['seed'])
                rec = c['receipt']
                require(c['serials']==[rec['rdkit_index_to_serial'][str(i)] for i in range(len(v['source_serials']))],
                        'conformer indexing drift')
                for suffix in ('pdbqt','fdmol'):
                    require(sha(folder/('ligand.'+suffix))==rec[suffix+'_sha256'],'conformer input drift')
                flags.add(classify(source,topology(folder,c['serials'])))
            categories[code] = 'reversed' if 'reversed' in flags else 'reordered' if 'reordered' in flags else 'same'
        with (root/'coverage.csv').open() as f:
            for row in csv.DictReader(f):
                key = row['target'],int(row['seed']),row['arm']
                require(key not in rows and key[0] in plan['prepared'],'unexpected coverage row')
                rows[key] = row
    require(set(rows)=={(c,s,a) for c in categories for s in SEEDS for a in ('single','multi')},'incomplete coverage')
    for split in ('dev','held_out'):
        ids = sorted(c for c in categories if targets[c]['split']==split)
        counts = Counter(categories[c] for c in ids)
        output = dict(split=split,eligible=len(ids),roster=sum(v['split']==split for v in targets.values()),
                      same=counts['same'],reordered=counts['reordered'],reversed=counts['reversed'])
        for metric in ('top1','top9','oracle','total_evaluations'):
            def values(arm):
                return [sum(int(rows[c,s,arm][metric]) for s in SEEDS) for c in ids]
            a,b = values('single'),values('multi')
            output[metric+'_single'],output[metric+'_multi'] = sum(a),sum(b)
            if metric!='total_evaluations':
                groups = [(y-x,len(SEEDS)) for x,y in zip(a,b,strict=True)]
                output[metric+'_low_pp'],output[metric+'_high_pp'] = bootstrap_ci_pp(groups,seed=20261226)
        yield output


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('local',type=Path)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    rows = list(audit(args.local,Path(__file__).resolve().parents[1]/'panel_v2/manifest.json'))
    with args.output.open('x',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(rows)
