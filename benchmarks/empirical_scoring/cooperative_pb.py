"""CH43 CPU single-start-structure, five-seed screen of fixed Q23 PB2 fixtures.

A retained-graph diagnostic, not PB-valid, an independent panel or GPU evidence.
All five excluded identities remain in the denominator as misses.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys
import cooperative_panel as cp
from cooperative_depth import command,sha

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'posebusters_v2'))
ARMS = (*cp.BASE,cp.FEEDBACK_RE)
FLAGS = 'factorial_s1,steric-cooperative-v1,coop_re8,coop_csa_re8,coop_feedback_re8'


def prepare(local,out):
    import pbconf33 as pb
    import prepare_posebusters_v2 as prep
    from frozen24 import EXCLUDED
    prep.pi.load_backend()
    chem = prep.pi.Chem
    root = local/'pb2-308-v1/source'
    ids = pb.inputs(local)+pb.inputs(local,True)
    inputs = {v['target_id']:v['files'] for v in json.loads((root/'source.json').read_bytes())['targets']}
    cp.require(len(ids)==308 and set(ids)==set(inputs) and EXCLUDED<=set(ids),'PB2 roster drift')
    out.mkdir(mode=0o700)
    rows = {}
    for t in sorted(ids):
        receptor,box,ligand = pb.files(local,t)
        ref,_ = pb.refs(local,t)
        start = root/inputs[t]['start']['path']
        receipt = json.loads((ligand.parent/'receipt.json').read_bytes())
        cp.require(sha(start)==receipt['source_sha256']==inputs[t]['start']['sha256'] and
                   json.loads(box.read_bytes())['box_policy']=='known-pocket-holo-redocking','input drift: '+t)
        a,b = [chem.SDMolSupplier(str(p),removeHs=False)[0] for p in (start,ref)]
        try:
            mapping,heavy,_ = prep._match_start_to_ref_heavy(a,b)
        except ValueError as e:
            if t not in EXCLUDED or not str(e).startswith('reference vs start_conf identity mismatch:'):
                raise
            rows[t] = dict(status='identity_mismatch',start=sha(start),ref=sha(ref))
            continue
        cp.require(t not in EXCLUDED,'unexpected resolved identity')
        serial = receipt['rdkit_index_to_serial']
        atoms = [dict(serial=serial[str(i)],coords=list(b.GetConformer().GetAtomPosition(mapping[i]))) for i in heavy]
        cp.require(len({x['serial'] for x in atoms})==len(heavy),'nonbijective serial map')
        folder = out/t
        folder.mkdir()
        for path in (box,receptor,receptor.with_suffix('.pdbqt'),ligand,ligand.with_suffix('.fdmol')):
            shutil.copyfile(path,folder/path.name)
        (folder/'crystal_ligand_heavy.json').write_text(json.dumps(atoms,allow_nan=False))
        rows[t] = dict(status='ready',start=sha(start),ref=sha(ref),torsions=receipt['torsions'],
                       files={p.name:sha(p) for p in folder.iterdir()})
    (out/'inputs.json').write_text(json.dumps(rows,sort_keys=True))
    print(sha(out/'inputs.json'))


def launch(fixtures,digest,binary,out,workers):
    cp.require(sha(fixtures/'inputs.json')==digest,'input manifest drift')
    inputs = json.loads((fixtures/'inputs.json').read_bytes())
    ids = [t for t,v in inputs.items() if v['status']=='ready']
    cp.require(len(inputs)==308 and len(ids)==303,'wrong coverage')
    out.mkdir(mode=0o700)
    shutil.copy2(binary,out/'bench')
    commands = {}
    for t in ids:
        cmd = command(out/'bench',fixtures,out,t,128)
        cmd[cmd.index('--arms')+1] = FLAGS
        commands[t] = cmd
    plan = dict(inputs=digest,binary=sha(out/'bench'),commands=commands,workers=workers,source=sha(Path(__file__)))
    (out/'plan.json').write_text(json.dumps(plan))
    def one(t):
        with (out/(t+'.log')).open('x') as log:
            try:
                code = subprocess.run(commands[t],stdout=log,stderr=log,timeout=600).returncode
            except subprocess.TimeoutExpired:
                code = 'timeout'
        path = out/(t+'.jsonl')
        return dict(target=t,exit=code,output=sha(path) if path.exists() else None)
    with ThreadPoolExecutor(workers) as pool, (out/'attempts.jsonl').open('x') as stream:
        for r in pool.map(one,ids):
            print(json.dumps(r),file=stream,flush=True)
    seal = out/'seal.json'
    seal.write_text(json.dumps({p.name:sha(p) for p in out.iterdir()},sort_keys=True))
    print(sha(seal))


def report(fixtures,raw,digest,out):
    seal = raw/'seal.json'
    cp.require(sha(seal)==digest and json.loads(seal.read_bytes())=={p.name:sha(p) for p in raw.iterdir() if p!=seal},'run drift')
    plan = json.loads((raw/'plan.json').read_bytes())
    cp.require(plan['inputs']==sha(fixtures/'inputs.json') and plan['binary']==sha(raw/'bench') and
               plan['source']==sha(Path(__file__)),'receipt drift')
    inputs = json.loads((fixtures/'inputs.json').read_bytes())
    attempts = [json.loads(line) for line in (raw/'attempts.jsonl').read_text().splitlines()]
    ids = sorted(t for t,v in inputs.items() if v['status']=='ready')
    cp.require(len(inputs)==308 and len(ids)==303 and [r['target'] for r in attempts]==ids==sorted(plan['commands']),'roster drift')
    panel = {arm:{} for arm in ARMS}
    for r in attempts:
        t = r['target']
        if r['exit']!=0:
            continue
        path = raw/(t+'.jsonl')
        cp.require(sha(path)==r['output'],'changed output')
        audit = cp.validate_records(cp.load_records(path)[0])
        p = audit['protocol']
        cp.require(audit['arms']==ARMS and audit['budgets']==[32768] and p['seeds']==cp.SEEDS and
                   p['complexes']==[t] and p['repeats']==p['grid_threads']==1 and p['starts']==16 and
                   p['grid_spacing_angstrom']==0.375 and p['local_evaluations']==p['local_max_iterations']==128 and
                   p['backend']=='single_thread_cpu_fp64_vina_grid' and p['top_k']==9 and
                   audit['fixtures'][t]['input_sha256']==inputs[t]['files']=={f.name:sha(f) for f in (fixtures/t).iterdir()},
                   'protocol drift: '+t)
        for row in audit['runs'].values():
            cp.require(row['controller_matches_measured'],'unverified effort')
            panel[row['strategy']][t,row['seed']] = row
    results = []
    for group,targets in [('full',sorted(inputs)),('identity',ids),('8+',[t for t in ids if inputs[t]['torsions']>=8])]:
        for arm,rows in panel.items():
            runs = [rows.get((t,s)) for t in targets for s in cp.SEEDS]
            good = [x for x in runs if x and x['status'] in cp.COMPLETE_STATUSES]
            results.append(dict(group=group,arm=arm,planned=len(runs),complete=len(good),excluded=5*sum(t not in ids for t in targets),
                                failed=sum(t in ids for t in targets)*5-len(good),
                                measured_calls=sum(r['measured_joint_evaluations'] for r in runs if r),
                                top1=sum(x['common_output']['top1_success_2a'] for x in good),
                                top9=sum(x['common_output']['topk_success_2a'] for x in good)))
    with out.open('x',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)
    return 3 if any(r['failed'] for r in results) else 0


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('input validation requires assertions')
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action',required=True)
    for mode,keys in [('prepare','local out'),('launch','fixtures binary out'),('report','fixtures raw out')]:
        p = sub.add_parser(mode)
        for key in keys.split():
            p.add_argument(key,type=lambda x:Path(x).resolve())
        if mode!='prepare':
            p.add_argument('--digest',required=True)
        if mode=='launch':
            p.add_argument('--workers',type=int,choices=range(1,13),default=4)
    args = vars(parser.parse_args())
    raise SystemExit({'prepare':prepare,'launch':launch,'report':report}[args.pop('action')](**args))
