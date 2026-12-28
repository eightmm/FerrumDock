"""Replay native CPU receipts against the private CASF-2016 scoring-power roster."""
import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path

from casf_native import INDEX, PROFILES, atomic_json, digest, parse_score, require, roster

EXAMPLE = '9010710df6b947f1a3356e39e4e03d501f8ff2b6670694503ef4da6499cef8ee'


def example_scores(root, panel):
    path = root/'power_scoring/examples/AutodockVina.dat'
    require(digest(path)==EXAMPLE, 'wrong CASF example')
    examples = {}
    for line in path.read_text().splitlines()[1:]:
        code, value = line.split()
        require(code not in examples and math.isfinite(float(value)), 'invalid example')
        examples[code] = float(value)
    require(examples.keys()==panel.keys(), 'incomplete examples')
    return examples


def verify_companion_graph(source, graph, path, receipt):
    """Compare exported FDMOL heavy edges to source MOL2 plus explicit repair edges."""
    lines = [l for l in source.read_text().splitlines() if l.startswith('ATOM  ')]
    block = graph.read_text().split('@<TRIPOS>ATOM')[1]
    sites, bonds = block.split('@<TRIPOS>BOND')
    atoms = [l.split() for l in sites.splitlines() if l.strip() and l.split()[5]!='H']
    mapping = {int(k):v for k,v in receipt['heavy_serial_map'].items()}
    ids = {int(a[0]):mapping[int(l[6:11])] for a,l in zip(atoms,lines,strict=True)}
    expected = set()
    for line in bonds.split('@<TRIPOS>')[0].splitlines():
        if line.strip():
            i,j = map(int,line.split()[1:3])
            if i in ids and j in ids:
                expected.add(tuple(sorted((ids[i],ids[j]))))
    require(len(expected)==receipt['casf_graph']['heavy_edges'],'observed edge count drift')
    if 'terminal' in receipt['casf_graph']:
        i,j = receipt['casf_graph']['terminal']['edge']
        expected.add(tuple(sorted((mapping[i],mapping[j]))))
    for i,j in (receipt.get('repair') or {}).get('added_edges',[]):
        expected.add(tuple(sorted((mapping[i],mapping[j]))))
    heavy = set(mapping.values())
    actual = set()
    for line in (path/'receptor.fdmol').read_text().splitlines():
        if line.startswith('bond '):
            edge = tuple(sorted(map(int,line.split()[1:3])))
            if set(edge)<=heavy:
                actual.add(edge)
    require(expected==actual,'exported heavy connectivity drift')


def replay(folder, record, plan, sources):
    from casf_native import THIOL_CODES, GRAPH_CODES, TOPOLOGY_CODES, STEREO_SOURCE, audit_thiol, audit_stereo, audit_topology
    code = record['code']
    require(plan.get('modern_stereo') in (None,STEREO_SOURCE),'invalid stereo policy')
    modern = bool(plan.get('modern_stereo') and code=='2wvt')
    graphs = plan.get('graph_codes',[])
    require(graphs==[] or (graphs in (list(GRAPH_CODES),list(GRAPH_CODES+TOPOLOGY_CODES),
                                    list(GRAPH_CODES+TOPOLOGY_CODES+('1gpk',))) and
                           plan.get('graph_script')), 'invalid graph scope')
    thiols = plan.get('thiol_codes',[])
    require(thiols==[] or (thiols==list(THIOL_CODES) and plan.get('repair_python') and
                           plan.get('repair_script')), 'invalid thiol scope')
    binary = plan['binary']
    require(json.loads((folder/'result.json').read_text())==record, 'attempt record drift')
    commands = {}
    for item in record['commands']:
        stage = item['stage']
        require(stage in (*PROFILES,'receptor','ligand') and stage not in commands, 'invalid stage')
        commands[stage] = item
        require(item.get('cmd',[]).count('--modern-stereo')==int(stage=='ligand' and modern),'stereo flag drift')
        if 'repair_carbonyl' in plan:  # first plan version recording stage deadlines
            deadline = 1350 if stage=='receptor' and plan.get('repair_python') else 180
            require(item.get('timeout_s')==deadline, 'stage deadline drift')
        if stage=='receptor':
            flags = item.get('cmd',[])
            require(flags.count('--casf-protein-mol2')==int(code in graphs) and
                    flags.count('--casf-terminal-oxygen')==int(code in graphs and code=='1gpk'),'graph policy drift')
            if code in graphs:
                graph = sources[1].with_name(f'{code}_protein.mol2')
                i = flags.index('--casf-protein-mol2')
                require(flags[i+1:i+2]==[str(graph)] and digest(graph)==record['protein_graph'], 'graph input drift')
            require(item.get('cmd',[]).count('--free-thiol')==int(code in thiols),'thiol policy drift')
            require(item.get('cmd',[]).count('--ion02')==int(bool(plan.get('sodium_ccd') and record.get('sodium_edits'))),
                    'unexpected ion model')
            for key, flag in [('repair_carbonyl','--repair-carbonyl'), ('ccd','--ccd'),
                              ('repair_python','--repair-sidechains')]:
                require(item.get('cmd',[]).count(flag)==int(bool(plan.get(key))), 'repair policy drift')
        for stream in ('stdout','stderr'):
            if stream in item:
                require(digest(folder/f'{stage}.{stream}')==item[stream], 'command log drift')
    scores = record['scores']
    require(set(scores)<=set(PROFILES) and bool(record['failures'])==(len(scores)<len(PROFILES)),
            'missing or unaccounted score')
    if not scores:
        return {}
    require(0<=record['max_heavy_axis_delta']<=0.00050001, 'ligand displacement')
    require((plan['protein_h']=='rebuild')==('source_h_removed' in record), 'receptor H policy drift')
    if plan['protein_h']=='rebuild':
        from casf_native import normalize_records, protein_heavy
        text, count = protein_heavy(sources[1].read_text(encoding='ascii'))
        if plan.get('normalize_records'):
            text, edits = normalize_records(text)
            require(record['record_edits']==edits, 'metadata changes not accounted for')
        if plan.get('sodium_ccd'):
            from casf_native import NA_CCD, annotate_sodium
            require(plan['sodium_ccd']==NA_CCD and plan.get('ccd') and plan.get('normalize_records'), 'sodium CCD drift')
            text, edits = annotate_sodium(text)
            require(record['sodium_edits']==edits, 'sodium annotation drift')
        require(text==(folder/'heavy.pdb').read_text() and count==record['source_h_removed'], 'protein input drift')
    for role in ('ligand','receptor'):
        path = folder/role
        require(commands[role]['returncode']==0 and digest(path/'receipt.json')==record[role+'_receipt'],
                'prep command or receipt drift')
        receipt = json.loads((path/'receipt.json').read_text())
        source = folder/'native.sdf' if role=='ligand' else (
            folder/'heavy.pdb' if 'source_h_removed' in record else sources[1])
        if role=='ligand' and modern:
            require(audit_stereo(sources[0],source,receipt)==record['modern_stereo'],'stereo replay drift')
        if role=='receptor':
            require(not receipt['removed'] and not receipt['omitted_residues'], 'unaccounted omission')
            if code in graphs:
                evidence = receipt['casf_graph']
                require(evidence['mol2_sha256']==record['protein_graph'] and
                        evidence['heavy_atoms']==receipt['retained_heavy_atoms'], 'graph receipt drift')
                if code in TOPOLOGY_CODES or code=='1gpk':
                    audit_topology(code,receipt)
                else:
                    require(evidence['policy']=='casf-clash-v1' and not receipt['modeled_heavy_atoms'], 'clash drift')
                verify_companion_graph(source,graph,path,receipt)
            if code in thiols:
                audit_thiol(path,receipt)
            if record.get('sodium_edits'):
                expected = sorted(int(edit['before'][6:11]) for edit in record['sodium_edits'])
                ions = receipt['ions']
                require(sorted(ion['source_serial'] for ion in ions)==expected and
                        all(ion['element']=='Na' and type(ion['charge']) is int and ion['charge']==1
                            for ion in ions), 'sodium model receipt drift')
            require(receipt['modeled_heavy_atoms']==record.get('modeled_heavy_atoms',0), 'model count drift')
            require(not receipt['modeled_heavy_atoms'] or plan.get('repair_python'), 'unrequested modeling')
        require(receipt['source_sha256']==digest(source) and receipt['binary_sha256']==binary and
                all(digest(path/f'{role}.{k}')==receipt[k+'_sha256'] for k in ('fdmol','pdbqt')), 'prepared input drift')
    for profile in scores:
        cmd = commands[profile]
        require(cmd['returncode']==0 and cmd['cmd'][1:]==['score-complex','--mode','direct','--backend','cpu',
                '--scoring',profile,'--receptor',str(folder/'receptor/receptor.fdmol'),
                '--ligand',str(folder/'ligand/ligand.fdmol')], f'{code}: invalid command')
        require(parse_score((folder/f'{profile}.stdout').read_text(),profile)==scores[profile], 'score drift')
    return {p:s['reported_score'] for p,s in scores.items()}


def collect(root, run):
    panel = roster(root)
    examples = example_scores(root,panel)
    plan, summary, inputs = [json.loads((run/f'{key}.json').read_text()) for key in ('plan','summary','inputs')]
    require(plan['index']==INDEX and plan['inputs']==digest(run/'inputs.json') and inputs.keys()==panel.keys()
            and summary['planned']==len(panel) and summary['unchanged'] is True
            and summary['attempts']==digest(run/'attempts.jsonl'), 'run identity drift')
    seen, counts, failures = set(), Counter(), []
    for line in (run/'attempts.jsonl').read_text().splitlines():
        record = json.loads(line)
        code = record['code']
        require(code in panel and code not in seen, 'duplicate or unplanned attempt')
        seen.add(code)
        paths = [root/'coreset'/code/f'{code}_{suffix}' for suffix in ('ligand.mol2','protein.pdb')]
        require(inputs[code]=={str(p):digest(p) for p in paths}, 'native input drift')
        scores = replay(run/code,record,plan,paths)
        counts.update(scores.keys())
        stages = [row['stage'] for row in record['failures']]
        if stages:
            failures.append(dict(code=code,failures=record['failures']))
        panel[code].update({p:scores.get(p) for p in PROFILES},example=examples[code],failed_stages=';'.join(stages))
    require(seen==panel.keys() and summary['completed']=={k:counts[k] for k in PROFILES}
            and summary['failed_complexes']==len(failures) and failures==json.loads((run/'failures.json').read_text()),
            'denominator or failure drift')
    return list(panel.values()), plan


def report(rows, draws):
    from affinity_stats import paired_pearson, summarize
    def series(profile, eligible=lambda r:True):
        return [dict(code=r['code'],target=r['target'],logKa=r['logKa'],
                     score=r[profile] if eligible(r) else None) for r in rows]
    def metric(profile, eligible=lambda r:True):
        return summarize(series(profile,eligible),draws=draws,seed=20261226)
    # The legacy CASF script drops non-favorable scores; never do this in the main estimates.
    common = lambda r:all(r[k] is not None for k in PROFILES)
    return dict(all_available={p:metric(p) for p in (*PROFILES,'example')},
                matched={p:metric(p,common) for p in (*PROFILES,'example')},
                paired_pearson={f'{b}_minus_{a}':paired_pearson(series(a),series(b),draws=draws)
                                for a,b in [('vina','vinardo'),('example','vina'),('example','vinardo')]},
                by_assay={assay:{p:summarize([s for s,r in zip(series(p),rows,strict=True) if r['assay']==assay],
                                             draws=draws,seed=20261226) for p in PROFILES}
                          for assay in sorted({r['assay'] for r in rows})},
                legacy_favorable_only={p:metric(p,lambda r:r[p] is not None and r[p]<0) for p in PROFILES})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root','run','out'):
        parser.add_argument(name,type=lambda p:Path(p).resolve())
    args = parser.parse_args()
    import affinity_stats
    stats_hash = digest(affinity_stats.__file__)
    rows, plan = collect(args.root,args.run)
    args.out.mkdir()
    with (args.out/'scores.private.csv').open('x',newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result = dict(binary=plan['binary'],protein_h=plan['protein_h'],repair_python=plan.get('repair_python'),
                  normalize_records=plan.get('normalize_records',False),ccd=plan.get('ccd'),
                  repair_carbonyl=plan.get('repair_carbonyl',False),sodium_ccd=plan.get('sodium_ccd'),
                  thiol_codes=plan.get('thiol_codes',[]),graph_codes=plan.get('graph_codes',[]),
                  modern_stereo=plan.get('modern_stereo'),
                  script=digest(__file__),stats=stats_hash,
                  run=digest(args.run/'summary.json'),
                  rows=digest(args.out/'scores.private.csv'),example=EXAMPLE,index=INDEX,
                  failure_stages=Counter(r['failed_stages'] for r in rows if r['failed_stages']),
                  **report(rows,10000))
    atomic_json(args.out/'summary.json',result)


if __name__=='__main__':
    main()
