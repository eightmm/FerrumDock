"""CASF-2016 local crystal-pose scoring, no embedding, search, fitting or optimization.

Run with the optional pinned chemistry Python. Never publish the local run directory.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from compare_engines import atomic_json, digest
from run_throughput_bench import require

INDEX = '16d21363f368b0d92fca3c70c35627d11efa2ed5169b7c97e21cdf9aca80d9da'
PROFILES = ('vina', 'vinardo')


def roster(root):
    index = root/'power_scoring/CoreSet.dat'
    require(digest(index) == INDEX, 'unrecognized index revision')
    rows = {}
    for line in index.read_text().splitlines()[1:]:
        code, _, _, label, assay, target = line.split()
        require(re.fullmatch('[a-z0-9]{4}', code) and code not in rows, 'invalid or duplicate complex')
        rows[code] = dict(code=code, logKa=float(label), assay=assay.split('=')[0], target=int(target))
    require(len(rows) == 285 and Counter(t['target'] for t in rows.values()) ==
            Counter({i: 5 for i in range(1, 58)}), 'wrong target groups')
    require(set(rows) == {p.name for p in (root/'coreset').iterdir() if p.is_dir()}, 'wrong structure roster')
    return rows


def protein_heavy(text):
    # Rebuild protein H with the pinned templates; retain every heavy atom, ion,
    # link and heavy-heavy CONECT. Reject isotope/element ambiguity.
    lines = text.splitlines()
    ids, hydrogens = set(), set()
    for line in lines:
        if line.startswith(('ATOM  ', 'HETATM')):
            serial, elem = int(line[6:11]), line[76:78].strip().upper()
            require(serial not in ids and elem and elem not in ('D','T'), 'ambiguous protein atom')
            ids.add(serial)
            if elem == 'H':
                hydrogens.add(serial)
    require(ids - hydrogens, 'no heavy atoms')
    out = []
    for line in lines:
        if line.startswith(('ATOM  ', 'HETATM')) and int(line[6:11]) in hydrogens:
            continue
        if line.startswith('CONECT'):
            links = [int(line[i:i+5]) for i in range(6,len(line.rstrip()),5) if line[i:i+5].strip()]
            require(links and set(links) <= ids, 'unknown CONECT atom')
            if links[0] in hydrogens:
                continue
            links = [i for i in links if i not in hydrogens]
            if len(links) < 2:
                continue
            line = 'CONECT' + ''.join(f'{i:5}' for i in links)
        out.append(line)
    return '\n'.join(out)+'\n', len(hydrogens)


def normalize_records(text):
    """CASF working-copy metadata only. Never change an atom serial, element or position."""
    lines = text.splitlines()
    edits = []
    sites = {line[21:27] for line in lines if line.startswith('ATOM  ')}
    occupied = {line[21:27] for line in lines if line.startswith(('ATOM  ','HETATM'))}
    collisions = [line for line in lines if line.startswith('HETATM') and line[21:27] in sites]
    if collisions:
        require(not any(line.startswith(('LINK  ','ANISOU','MODRES','SITE  ')) for line in lines),
                'cannot move ambiguous linked site')
    aliases = {}
    for line in collisions:
        name, key = line[17:20].strip(), line[21:27]
        element = line[76:78].strip().upper()
        # Do not reinterpret CAS or another ambiguous residue as a metal.
        if name not in ('CA','MG','ZN','NA') or element!=name:
            continue
        require(sum(l.startswith('HETATM') and l[21:27]==key for l in lines)==1,
                'collision is not a singleton ion')
        new = next((c+key[1:] for c in 'ZYXWVUTSRQPONMLKJIHGFEDCBA' if c+key[1:] not in occupied),None)
        require(new is not None, 'no free residue identifier')
        occupied.add(new)
        aliases[name,key] = new
    for i,line in enumerate(lines):
        change = None
        if line.startswith('SSBOND') and '\t' in line:
            require('\t' not in line[:35], 'tab inside SSBOND identifier')
            change = line.expandtabs(8)
        elif line.startswith('HETATM'):
            key = (line[17:20].strip(),line[21:27])
            if key in aliases:
                change = line[:21]+aliases[key]+line[27:]
        elif line.startswith('HET   '):
            key = (line[7:10].strip(),line[12:18])
            if key in aliases:
                change = line[:12]+aliases[key]+line[18:]
        if change is not None:
            lines[i] = change
            edits.append(dict(line=i+1,before=line,after=change))
    return '\n'.join(lines)+'\n',edits


# RCSB NA.cif: one atom, formal charge +1 in both component and atom tables.
NA_CCD = '20217f27f1a323c0fca9496de452bff6823168bd91029c69525e61e90785048c'


def annotate_sodium(text):
    """Explicit CCD model on the working copy; never infer Na from a name alone."""
    lines = text.splitlines()
    atoms = [line for line in lines if line.startswith(('ATOM  ','HETATM'))]
    counts = Counter(line[21:27] for line in atoms)
    edits, ids = [], set()
    for i,line in enumerate(lines):
        if not line.startswith('HETATM') or line[76:78].strip().upper()!='NA':
            continue
        require(line[12:16].strip()==line[17:20].strip()=='NA' and counts[line[21:27]]==1
                and line[16]==' ' and line[78:80].strip() in ('','1+'), 'ambiguous sodium site')
        ids.add(int(line[6:11]))
        if not line[78:80].strip():
            lines[i] = line[:78]+'1+'+line[80:]
            edits.append(dict(line=i+1,before=line,after=lines[i]))
    if ids:
        for line in lines:
            if line.startswith('CONECT'):
                require(not ids.intersection(int(line[i:i+5]) for i in range(6,len(line),5)
                                             if line[i:i+5].strip()), 'bonded sodium')
    # fdprep --ion02 independently rejects links, close contacts and charge mismatches.
    return '\n'.join(lines)+'\n', edits


def parse_score(text, profile):
    fields = {}
    for line in text.splitlines():
        if ' = ' in line:
            key, value = line.split(' = ', 1)
            require(key not in fields, 'duplicate score field')
            fields[key] = value
    expected = dict(scoring=profile, evaluation_mode='direct', pose='identity', energy_unit='kcal/mol',
                    reporting_mode='ScoreOnly', score_direction='lower-is-better')
    require(text.startswith('CPU molecular scoring reference') and
            all(fields.get(k)==v for k,v in expected.items()), 'unexpected scoring protocol')
    keys = ('intermolecular','intramolecular','intramolecular_reference','box_penalty','constraint_penalty',
            'reported_score','conformational_divisor','vina_effective_torsions','ligand_xs_sites','receptor_xs_sites')
    require(set(keys) <= fields.keys(), 'incomplete score')
    values = {k:float(fields[k]) for k in keys}
    require(all(math.isfinite(v) for v in values.values()) and values['conformational_divisor']>=1 and
            values['box_penalty']==values['constraint_penalty']==0 and
            values['intramolecular']==values['intramolecular_reference'] and
            math.isclose(values['intermolecular']/values['conformational_divisor'], values['reported_score'],
                         abs_tol=2e-12, rel_tol=1e-12), 'invalid score-only accounting')
    return values


def ligand_sdf(source, dest):
    from rdkit import Chem
    mol = Chem.MolFromMol2File(str(source), removeHs=False)
    require(mol is not None and mol.GetNumConformers()==1 and mol.GetConformer().Is3D(), 'invalid MOL2')
    Chem.MolToMolFile(mol, str(dest))
    check = Chem.MolFromMolFile(str(dest), removeHs=False)
    require(check is not None and Chem.MolToSmiles(mol)==Chem.MolToSmiles(check), 'SDF graph changed')
    require(mol.GetNumAtoms()==check.GetNumAtoms() and all(
        a.GetAtomicNum()==check.GetAtomWithIdx(i).GetAtomicNum() and
        math.dist(mol.GetConformer().GetAtomPosition(i),check.GetConformer().GetAtomPosition(i))<1e-6
        for i,a in enumerate(mol.GetAtoms())), 'MOL2 atom order or coordinates changed')
    return mol


def audit_ligand(mol, folder):
    mapping = json.loads((folder/'receipt.json').read_text())['rdkit_index_to_serial']
    coords = {}
    for line in (folder/'ligand.pdbqt').read_text().splitlines():
        if line.startswith(('ATOM  ', 'HETATM')) and line[77:].strip() not in ('H','HD'):
            serial = int(line[6:11])
            require(serial not in coords, 'duplicate ligand serial')
            coords[serial] = tuple(float(line[i:i+8]) for i in (30,38,46))
    heavy = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum()>1]
    serials = [mapping[str(i)] for i in heavy]
    require(len(set(serials))==len(heavy) and set(serials)==set(coords), 'ligand serial drift')
    delta = max(abs(x-y) for i,s in zip(heavy,serials,strict=True)
                for x,y in zip(mol.GetConformer().GetAtomPosition(i), coords[s],strict=True))
    require(delta<=0.00050001, 'crystal heavy atom moved')
    return delta


STEREO_SOURCE = 'fc905161455c43d84bdbb90ee750476239f5ccfa7a198422512bc23643f18396'


def audit_stereo(source, sdf, receipt):
    # Run outside the thread pool's RDKit process. Never set stereo tags manually.
    require(digest(source)==STEREO_SOURCE and 'stereo=rdkit-modern' in receipt['options'], 'stereo scope drift')
    proc = subprocess.run([sys.executable,'-B','-c', '''
import sys,json
from rdkit import Chem
Chem.SetUseLegacyStereoPerception(False)
for m in (Chem.MolFromMol2File(sys.argv[1],removeHs=False),Chem.MolFromMolFile(sys.argv[2],removeHs=False)):
    if m is None or not m.GetConformer().Is3D(): raise ValueError('missing stereo coordinates')
    print(json.dumps([Chem.MolToSmiles(Chem.RemoveHs(m),isomericSmiles=True),
                      [[s.centeredOn,str(s.specified),str(m.GetAtomWithIdx(s.centeredOn).GetChiralTag())]
                       for s in Chem.FindPotentialStereo(m)]]))
''',str(source),str(sdf)],capture_output=True,text=True,timeout=30)
    require(proc.returncode==0,'stereo replay failed')
    raw,converted = map(json.loads,proc.stdout.splitlines())
    require(raw==converted and raw[0]==receipt['isomeric_smiles'] and
            [i for i,state,tag in raw[1] if state=='Specified' and tag.startswith('CHI_TETRAHEDRAL_')]==[1,2,4,6,10]
            and len(raw[1])==5,'stereo identity drift')
    return raw[1]


THIOL_CODES = ('1owh','1sqa')
GRAPH_CODES = ('4k18','1pxn')
TOPOLOGY_CODES = ('1gpn','1e66','2p15','2wer')


def audit_thiol(folder,receipt):
    """A133 is a modeled neutral thiol, not a disulfide or an observed SG."""
    model = receipt['repair']
    require(model['free_thiol'] is True and receipt['modeled_heavy_atoms']==1 and
            len(model['added'])==1 and receipt['templates']['A:133']=='CYS','thiol template drift')
    added = model['added'][0]
    require(added['residue']==['A',133,'','CYS'] and added['atom']=='SG', 'thiol site drift')
    mapped = receipt['heavy_serial_map']
    atoms = [l for l in (folder/'receptor.pdbqt').read_text().splitlines() if l.startswith('ATOM  ')]
    ids = {l[12:16].strip():int(l[6:11]) for l in atoms if l[17:27]=='CYS A 133 '}
    sg = ids['SG']
    require(mapped[str(added['serial'])]==sg,'modeled sulfur identity drift')
    lines = (folder/'receptor.fdmol').read_text().splitlines()
    bonds = {tuple(sorted(map(int,l.split()[1:3]))):l.split()[3] for l in lines if l.startswith('bond ')}
    require(f'atom {sg} formal_charge=0' in lines and
            {b if a==sg else a:order for (a,b),order in bonds.items() if sg in (a,b)}==
            {ids['CB']:'single',ids['HG']:'single'}, 'thiol bond drift')
    source = (folder.parent/'heavy.pdb').read_text().splitlines()
    sulfurs = {(l[21],int(l[22:26])):mapped[str(int(l[6:11]))] for l in source
               if l.startswith('ATOM  ') and l[12:20]==' SG  CYS'}
    for line in source:
        if line.startswith('SSBOND'):
            edge = tuple(sorted(sulfurs[line[i],int(line[i+2:i+6])] for i in (15,29)))
            require(bonds.get(edge)=='single','lost source disulfide')


def audit_topology(code,receipt):
    graph = receipt['casf_graph']
    terminal = code=='1gpk'
    require(graph['policy']=='casf-topology-v1' and
            graph['modeled_edges']==len(receipt['repair']['added_edges'])+terminal and
            receipt['modeled_heavy_atoms']==len(receipt['repair']['added'])+terminal and
            ('terminal' in graph)==terminal,'modeled graph drift')
    if terminal:
        t = graph['terminal']
        require(t['policy']=='oxt-anchored-v1' and t['edge']==[8172,8186] and
                t['anchors']==[8171,8172,8177] and t['xyz']==[15.748,37.284,68.774] and
                receipt['carbonyl']==[t], 'terminal model drift')


def run_one(args, code, inputs):
    folder = args.out/code
    folder.mkdir()
    record = dict(code=code, scores={}, commands=[], failures=[])
    stage = 'input'

    def run(command):
        cmd = list(map(str,command))
        # Include the repair worker's own 1200s limit plus validation and I/O.
        limit = 1350 if stage=='receptor' and args.repair_python else 180
        item = dict(stage=stage,cmd=cmd,returncode=None,timeout_s=limit)
        record['commands'].append(item)
        start = time.monotonic()
        output = folder/f'{stage}.stdout'
        error = folder/f'{stage}.stderr'
        try:
            with output.open('xb') as stdout, error.open('xb') as stderr:
                item['returncode'] = subprocess.run(cmd, stdout=stdout, stderr=stderr, timeout=limit).returncode
        finally:
            item['wall_s'] = time.monotonic()-start
        item.update(stdout=digest(output),stderr=digest(error))
        if item['returncode']:
            raise ValueError(error.read_text(errors='replace').strip()[-1500:] or 'nonzero exit')
        return output.read_text()

    def fail(exc):
        record['failures'].append(dict(stage=stage,error=f'{type(exc).__name__}: {exc}'))

    try:
        ligand, protein = (Path(x) for x in inputs)
        require(all(digest(k)==v for k,v in inputs.items()), 'source drift')
        stage = 'mol2'
        sdf = folder/'native.sdf'
        mol = ligand_sdf(ligand,sdf)
        if args.protein_h == 'rebuild':
            stage = 'protein_h'
            text, record['source_h_removed'] = protein_heavy(protein.read_text(encoding='ascii'))
            if args.normalize_records:
                text,record['record_edits'] = normalize_records(text)
            if args.ccd_sodium:
                text,record['sodium_edits'] = annotate_sodium(text)
            protein = folder/'heavy.pdb'
            protein.write_text(text,encoding='ascii')
        receptor_flags = ['--preset','biological','--water','none']
        if args.ccd_sodium and record['sodium_edits']:
            receptor_flags.append('--ion02')
        if args.repair_carbonyl:
            receptor_flags.append('--repair-carbonyl')
        if args.ccd:
            receptor_flags.extend(['--ccd',args.ccd])
        if args.repair_python:
            receptor_flags.extend(['--repair-sidechains','--repair-python',args.repair_python])
        terminal = args.terminal_oxygen and code=='1gpk'
        if (args.protein_graph and code in GRAPH_CODES) or (args.topology and code in TOPOLOGY_CODES) or terminal:
            graph = args.root/'coreset'/code/f'{code}_protein.mol2'
            record['protein_graph'] = digest(graph)
            receptor_flags.extend(['--casf-protein-mol2',graph])
            if terminal:
                receptor_flags.append('--casf-terminal-oxygen')
        if args.model_thiol and code in THIOL_CODES:
            receptor_flags.append('--free-thiol')
        ligand_flags = ['--modern-stereo'] if args.modern_stereo and code=='2wvt' else []
        for role,source,flags in [('ligand',sdf,ligand_flags),('receptor',protein,receptor_flags)]:
            stage = role
            dest = folder/role
            run([sys.executable,'-B',args.prep,role,source,'--binary',args.binary,'-o',dest,*flags])
            stage = role+'_audit'
            receipt = json.loads((dest/'receipt.json').read_text())
            require(receipt['binary_sha256']==args.sha and receipt['source_sha256']==digest(source) and
                    all(receipt[k+'_sha256']==digest(dest/f'{role}.{k}') for k in ('fdmol','pdbqt')), 'prep drift')
            record[role+'_receipt'] = digest(dest/'receipt.json')
            if role=='ligand':
                record['max_heavy_axis_delta'] = audit_ligand(mol,dest)
                if ligand_flags:
                    record['modern_stereo'] = audit_stereo(ligand,sdf,receipt)
            else:
                require(not receipt['removed'] and not receipt['omitted_residues'], 'unexpected receptor omission')
                if '--casf-protein-mol2' in flags:
                    evidence = receipt['casf_graph']
                    require(evidence['mol2_sha256']==record['protein_graph']==digest(graph) and
                            evidence['heavy_atoms']==receipt['retained_heavy_atoms'], 'companion graph drift')
                    if code in TOPOLOGY_CODES or terminal:
                        audit_topology(code,receipt)
                    else:
                        require(not receipt['modeled_heavy_atoms'],'unexpected graph repair')
                if '--free-thiol' in flags:
                    audit_thiol(dest,receipt)
                record['modeled_heavy_atoms'] = receipt['modeled_heavy_atoms']
                require(not record['modeled_heavy_atoms'] or args.repair_python, 'unrequested modeling')
        for profile in PROFILES:
            stage = profile
            try:
                text = run([args.binary,'score-complex','--mode','direct','--backend','cpu','--scoring',profile,
                            '--receptor',folder/'receptor/receptor.fdmol','--ligand',folder/'ligand/ligand.fdmol'])
                record['scores'][profile] = parse_score(text,profile)
            except (ValueError,OSError,subprocess.TimeoutExpired) as exc:
                fail(exc)
    except (ValueError,KeyError,RuntimeError,OSError,subprocess.TimeoutExpired) as exc:
        fail(exc)
    atomic_json(folder/'result.json',record)
    return record


def main():
    import rdkit, meeko
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('root','binary','prep','out'):
        p.add_argument(name,type=lambda s:Path(s).resolve())
    p.add_argument('--workers',type=int,choices=range(1,17),default=4)
    p.add_argument('--protein-h',choices=['rebuild','source'],required=True)
    p.add_argument('--ccd-sodium',action='store_true',help='experimental CCD Na+ model for isolated blank-charge sodium')
    p.add_argument('--repair-carbonyl',action='store_true',help='explicit fdprep peptide oxygen repair arm')
    p.add_argument('--normalize-records',action='store_true',help='disambiguate singleton ion IDs and expand SSBOND tabs')
    p.add_argument('--ccd',type=Path,help='local pinned component cache for fdprep')
    p.add_argument('--repair-python',type=Path,help='separate modeled-receptor arm, pinned PDBFixer Python')
    p.add_argument('--model-thiol',action='store_true',help='experimental CYS A133 SG model for 1owh and 1sqa only')
    p.add_argument('--modern-stereo',action='store_true',help='use modern RDKit stereo perception for pinned 2wvt only')
    p.add_argument('--protein-graph',action='store_true',help='pinned companion connectivity for 4k18 and 1pxn only')
    p.add_argument('--topology',action='store_true',help='pinned observed MOL2 edges plus modeled side chains on four cases')
    p.add_argument('--terminal-oxygen',action='store_true',help='1gpk OXT-anchored terminal O model')
    args = p.parse_args()
    require(not args.terminal_oxygen or (args.topology and args.repair_carbonyl),'terminal requires topology and carbonyl')
    require(not args.topology or (args.protein_graph and args.repair_python),'topology requires --protein-graph and repair')
    require(not args.protein_graph or args.protein_h=='rebuild','graph arm requires rebuilt hydrogen')
    require(not args.model_thiol or args.repair_python,'thiol modeling requires side-chain repair')
    if args.ccd_sodium:
        require(args.normalize_records and args.ccd and digest(args.ccd/'ccd/NA.cif')==NA_CCD
                and json.loads((args.ccd/'ccd.json').read_text())['NA']['sha256']==NA_CCD,
                'sodium model requires normalized records and pinned NA CCD')
    require(not args.repair_carbonyl or args.repair_python, 'carbonyl arm requires side-chain repair')
    require(not args.normalize_records or args.protein_h=='rebuild','record normalization requires rebuild arm')
    if args.ccd:
        args.ccd = args.ccd.resolve()
        require((args.ccd/'ccd.json').is_file(),'missing CCD index')
    if args.repair_python:
        require(args.repair_python.is_file() and args.protein_h=='rebuild', 'repair requires worker and rebuilt H')
        args.repair_python = args.repair_python.absolute()
    rows = roster(args.root)
    args.sha = digest(args.binary)
    args.out.mkdir()
    inputs = {}
    for code in rows:
        folder = args.root/'coreset'/code
        inputs[code] = {str(f):digest(f) for f in (folder/f'{code}_ligand.mol2',folder/f'{code}_protein.pdb')}
    atomic_json(args.out/'inputs.json',inputs)
    atomic_json(args.out/'plan.json',dict(index=INDEX,script=digest(__file__),profiles=PROFILES,
        inputs=digest(args.out/'inputs.json'),binary=args.sha,prep=digest(args.prep),argv=sys.argv,
        python=sys.version,rdkit=rdkit.__version__,meeko=meeko.__version__,affinity=sorted(os.sched_getaffinity(0)),
        protein_h=args.protein_h,workers=args.workers,
        sodium_ccd=NA_CCD if args.ccd_sodium else None,
        thiol_codes=THIOL_CODES if args.model_thiol else [],
        graph_codes=(GRAPH_CODES+TOPOLOGY_CODES+(('1gpk',) if args.terminal_oxygen else ())
                     if args.topology else GRAPH_CODES if args.protein_graph else []),
        modern_stereo=STEREO_SOURCE if args.modern_stereo else None,
        graph_script=digest(args.prep.with_name('fdprep_casf_graph.py')) if args.protein_graph else None,
        repair_script=digest(args.prep.with_name('fdprep_model.py')) if args.repair_python else None,
        repair_carbonyl=args.repair_carbonyl,normalize_records=args.normalize_records,ccd=digest(args.ccd/'ccd.json') if args.ccd else None,
        repair_python=digest(args.repair_python) if args.repair_python else None))
    counts = Counter()
    failures = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool, (args.out/'attempts.jsonl').open('x') as f:
        for result in pool.map(lambda k:run_one(args,k,inputs[k]), rows):
            print(json.dumps(result,allow_nan=False),file=f,flush=True)
            counts.update(result['scores'].keys())
            if result['failures']:
                failures.append(dict(code=result['code'],failures=result['failures']))
    atomic_json(args.out/'failures.json',failures)
    valid = digest(args.binary)==args.sha and all(digest(k)==v for row in inputs.values() for k,v in row.items())
    summary = dict(planned=len(rows),completed={k:counts[k] for k in PROFILES},failed_complexes=len(failures),
                   unchanged=valid,attempts=digest(args.out/'attempts.jsonl'))
    atomic_json(args.out/'summary.json',summary)
    print(summary)
    return 1 if not valid else 3 if failures else 0


if __name__=='__main__':
    sys.exit(main())
