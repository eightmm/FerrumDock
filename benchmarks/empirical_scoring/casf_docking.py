"""Fixed-pool docking power, not redocking. Use private CASF directories only.

CASF_ROOT NA_RUN POSE_PANEL NEW. Lower is better; never break ties by RMSD.
Score complete pools or count the complex as missing. No fitting or relaxation.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import re
import subprocess
import time

from casf_native import atomic_json, digest, require
from casf_report import collect

METHODS = ('vina_inter','vina_total','vinardo_inter','vinardo_total','g1')
TOP = (1,2,3,5,9)
MARKER = '@<TRIPOS>MOLECULE'


def molecule(block):
    header, body = block.split('@<TRIPOS>ATOM')
    head = header.strip().splitlines()
    name = head[0].strip()
    n, m = map(int,head[1].split()[:2])
    sites, edges = body.split('@<TRIPOS>BOND')
    atoms, coords, bonds = [], [], {}
    for line in sites.splitlines():
        if not line.strip():
            continue
        fields = line.split()
        require(len(fields)>=6 and int(fields[0])==len(atoms)+1, 'atom order')
        # Decoy exporters may replace PDB names (CA, CB) with C. The
        # numbered atom types and all numbered bond endpoints/orders must agree.
        atoms.append(fields[5])
        xyz = tuple(map(float,fields[2:5]))
        require(all(math.isfinite(v) for v in xyz), 'nonfinite coordinate')
        coords.append(xyz)
    for line in edges.split('@<TRIPOS>')[0].splitlines():
        if not line.strip() or line.startswith('#'):
            continue
        fields = line.split()
        pair = tuple(sorted(map(int,fields[1:3])))
        require(1<=pair[0]<pair[1]<=n and pair not in bonds, 'invalid bond')
        bonds[pair] = fields[3]
    require(n==len(atoms)>0 and m==len(bonds), 'atom or bond count')
    return name,(atoms,bonds),coords


def labels(text, names, native):
    rows = {}
    for line in text.splitlines():
        if not line.strip() or line.startswith('#'):
            continue
        name, value = line.split()
        rmsd = float(value)
        require(name not in rows and math.isfinite(rmsd) and rmsd>=0,'invalid RMSD')
        rows[name] = rmsd
    require(rows.keys()==set(names) and len(rows)==len(names) and rows[native]==0,'RMSD roster')
    return rows


def ranking(scores, rmsd):
    require(scores and scores.keys()==rmsd.keys() and all(math.isfinite(v) for v in scores.values()),
            'bad score roster')
    # Numeric IDs and the native suffix are never chosen using the labels.
    order = sorted(scores,key=lambda name:(scores[name],name))
    hit = next((i for i,name in enumerate(order,1) if rmsd[name]<=2.0),None)
    return dict(first_hit=hit,top_rmsd=rmsd[order[0]],top_tied=sum(v==scores[order[0]] for v in scores.values())>1)


def normalized_graph(block):
    """Compare indexed chemistry, not SMILES; no permutations or coordinate edits."""
    from rdkit import Chem
    mol = Chem.MolFromMol2Block(MARKER+block,removeHs=False)
    require(mol is not None,'MOL2 normalization failed')
    atoms = [(a.GetAtomicNum(),a.GetIsotope(),a.GetFormalCharge(),a.GetNumRadicalElectrons(),
              a.GetTotalNumHs(),a.GetIsAromatic()) for a in mol.GetAtoms()]
    edges = {tuple(sorted((b.GetBeginAtomIdx(),b.GetEndAtomIdx()))):str(b.GetBondType())
             for b in mol.GetBonds()}
    require(all(a[0]>0 for a in atoms),'unknown atom')
    return atoms,edges


def pose_rows(root, run, code, normalize=False, *, screen_target=None):
    folder = run/code/'ligand'
    receipt = json.loads((folder/'receipt.json').read_text())
    mapping = {int(i):v for i,v in receipt['rdkit_index_to_serial'].items()}
    control = {}
    for line in (folder/'ligand.pdbqt').read_text().splitlines():
        if line.startswith(('ATOM  ','HETATM')):
            serial = int(line[6:11])
            require(serial not in control,'duplicate prepared atom')
            control[serial] = tuple(float(line[i:i+8]) for i in (30,38,46))
    require(len(mapping)==len(control) and set(mapping.values())==control.keys(),'serial map')
    decoys = root/'decoys_docking'/code
    native = root/'coreset'/code/f'{code}_ligand.mol2'
    _,block = native.read_text().split(MARKER)
    _,graph,xyz = molecule(block)
    native_block = block
    reference = None
    normalized = 0
    require(receipt['input_atoms']==len(xyz) and all(0<=i<len(xyz) for i in mapping),'native atom count')
    require(all(abs(a-b)<=0.00050001 for i,s in mapping.items() for a,b in zip(control[s],xyz[i])),
            'native coordinate map')
    def render(data):
        return ' '.join(f'{s} {x} {y} {z}' for s,(x,y,z) in sorted(data.items()))+'\n'
    # Row zero is an unranked control at PDBQT precision. All ranked poses
    # including the native use the original MOL2 coordinates without rounding.
    names = [code+'_ligand']
    rows = [render(control),render({s:xyz[i] for i,s in mapping.items()})]
    path = decoys/f'{code}_decoys.mol2'
    pattern = code+r'_\d+'
    if screen_target is not None:
        path = root/'decoys_screening'/screen_target/f'{screen_target}_{code}.mol2'
        pattern = code+r'_ligand_\d+'
        # No native or crystal control coordinates in the cross-target screen.
        names,rows = [],[]
    for block in path.read_text().split(MARKER)[1:]:
        name, candidate, points = molecule(block)
        require(re.fullmatch(pattern,name) and name not in names,'invalid decoy ID')
        if candidate!=graph:
            require(normalize,'decoy atom type or bond mismatch')
            require(len(points)==len(xyz) and candidate[1].keys()==graph[1].keys(), 'connectivity mismatch')
            if reference is None:
                reference = normalized_graph(native_block)
            require(len(reference[0])==len(xyz) and normalized_graph(block)==reference,
                    'normalized atom state or bond mismatch')
            normalized += 1
        names.append(name)
        rows.append(render({s:points[i] for i,s in mapping.items()}))
    if screen_target is not None:
        require(len(names)==100,'incomplete screen panel')
        rows.insert(0,rows[0])  # unranked repeat for process consistency
    require(len(names)>1,'no decoys')
    return names,''.join(rows),normalized


def score_rows(text,names,control):
    lines = text.splitlines()
    require(len(lines)==len(names)+1,'missing score')
    result = {key:{} for key in METHODS}
    for i,line in enumerate(lines):
        index,*fields = line.split()
        require(index==str(i) and len(fields)==5,'score order')
        a,b,c,d,g = map(float,fields)
        require(all(map(math.isfinite,(a,b,c,d,g))),'nonfinite score')
        if not i:
            if control is None:
                require(fields==lines[1].split()[1:], 'screen repeat drift')
            else:
                require(all(abs(x-y)<=1e-10 for x,y in zip((a,b,c,d),control,strict=True)), 'native replay drift')
            continue
        for key,value in zip(METHODS,(a,a+b,c,c+d,g),strict=True):
            result[key][names[i-1]] = value
    return result


def attempt(args,row):
    code = row['code']
    folder = args.run/code
    dest = args.out/code
    dest.mkdir()
    start = time.monotonic()
    record = dict(code=code,target=row['target'],stage='preparation',status='failed',returncode=None)
    try:
        require(row['vina'] is not None and row['vinardo'] is not None,'no native pair')
        record['stage'] = 'identity'
        decoys = args.root/'decoys_docking'/code
        sources = [decoys/f'{code}_{suffix}' for suffix in ('decoys.mol2','rmsd.dat')]
        record['inputs'] = [digest(p) for p in sources]
        names,data,record['normalized'] = pose_rows(args.root,args.run,code,args.normalize)
        record['stage'] = 'score'
        cmd = [str(args.binary),*[str(folder/k/f'{k}.fdmol') for k in ('receptor','ligand')]]
        record['cmd'] = cmd
        with (dest/'stdout').open('xb') as out,(dest/'stderr').open('xb') as err:
            record['returncode'] = subprocess.run(cmd,input=data.encode('ascii'),stdout=out,stderr=err,timeout=180).returncode
        require(record['returncode']==0,'score process failed')
        record['stdout'] = digest(dest/'stdout')
        ref = json.loads((folder/'result.json').read_text())['scores']
        scores = score_rows((dest/'stdout').read_text(),names,[ref[p][k] for p in ('vina','vinardo')
                                                              for k in ('intermolecular','intramolecular')])
        record['stage'] = 'evaluate'
        rmsd = labels(sources[1].read_text(),names,names[0])
        require(record['inputs']==[digest(p) for p in sources],'decoy input drift')
        def evaluate(keys):
            truth = {k:rmsd[k] for k in keys}
            return {p:ranking({k:values[k] for k in keys},truth) for p,values in scores.items()}
        record.update(count=len(names),with_native=evaluate(names),decoys_only=evaluate(names[1:]),status='completed')
    except (ValueError,KeyError,IndexError,OSError,subprocess.TimeoutExpired) as exc:
        record['error'] = str(exc)
    record['wall_s'] = time.monotonic()-start
    return record


def paired_top1(good, mode, baseline):
    from run_external_panel import bootstrap_target_cluster_ci
    groups = {}
    gains = losses = 0
    for r in good:
        diff = int(r[mode]['g1']['first_hit']==1)-int(r[mode][baseline]['first_hit']==1)
        gains += diff>0
        losses += diff<0
        delta,n = groups.get(r['target'],(0,0))
        groups[r['target']] = (delta+diff,n+1)
    return dict(gains=gains,losses=losses,targets=len(groups),matched=len(good),
                delta_pp=100*(gains-losses)/len(good) if good else None,
                ci95_pp=bootstrap_target_cluster_ci([groups[t] for t in sorted(groups)],seed=20261226)
                if len(groups)>1 else None)


def summarize(records):
    good = [r for r in records if r['status']=='completed']
    result = dict(planned=len(records),completed=len(good),poses=sum(r['count'] for r in good),
                  failures=Counter(r['stage'] for r in records if r['status']!='completed'))
    for mode in ('with_native','decoys_only'):
        result[mode] = {}
        result.setdefault('g1_top1_minus',{})[mode] = {k:paired_top1(good,mode,k)
                                                     for k in ('vina_inter','vina_total')}
        for key in METHODS:
            ranks = [r[mode][key]['first_hit'] for r in good]
            result[mode][key] = dict(covered=sum(x is not None for x in ranks),
                top_ties=sum(r[mode][key]['top_tied'] for r in good),
                hits={str(k):sum(x is not None and x<=k for x in ranks) for k in TOP})
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('root','run','binary','out'):
        p.add_argument(name,type=lambda v:Path(v).resolve())
    p.add_argument('--workers',type=int,choices=range(1,9),default=4)
    p.add_argument('--normalize',action='store_true',help='allow equivalent sanitized graph encodings')
    args = p.parse_args()
    rows,_ = collect(args.root,args.run)
    args.out.mkdir()
    plan = dict(script=digest(__file__),binary=digest(args.binary),native=digest(args.run/'summary.json'),
                workers=args.workers,threshold=2.0,top=TOP)
    if args.normalize:
        import rdkit
        plan['normalized_graph_rdkit'] = rdkit.__version__
    atomic_json(args.out/'plan.json',plan)
    records = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool,(args.out/'attempts.jsonl').open('x') as stream:
        for record in pool.map(lambda row:attempt(args,row),rows):
            print(json.dumps(record,allow_nan=False),file=stream,flush=True)
            records.append(record)
    require(digest(args.binary)==plan['binary'],'binary drift')
    summary = summarize(records)
    summary['normalized_poses'] = sum(r.get('normalized',0) for r in records if r['status']=='completed')
    summary['attempts'] = digest(args.out/'attempts.jsonl')
    atomic_json(args.out/'summary.json',summary)
    print(summary)
    return 0 if summary['completed']==len(rows) else 3


if __name__=='__main__':
    raise SystemExit(main())
