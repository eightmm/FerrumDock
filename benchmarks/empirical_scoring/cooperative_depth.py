"""CH41: paired CPU OPT00 depth controls against the sealed CH40 panel."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import cooperative_panel as cp

BINARY = '69fa9fad2f1f3f68f6d052e6b7dc6c6c744d2389f64ef5c7157fe7aabdaba774'
SEALS = {'dev':'0e96a3383a631516e0eb3dcd81f2f7e1e72ab79cd3d47cb51a020f86b3395c09',
         'held_out':'49b25d3f6ca358b692f21146122edf3fcb7b46f30e1c12d41e0ac65adf847006'}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(folder, digest):
    seal = folder/'seal.json'
    cp.require(sha(seal)==digest and sha(folder/'bench')==BINARY,'seal or binary drift')
    cp.require(json.loads(seal.read_bytes())=={p.name:sha(p) for p in folder.iterdir() if p!=seal},'content drift')


def command(binary,fixtures,folder,target,depth):
    return list(map(str,[binary,'--fixtures',fixtures,'--complexes',target,'--seeds',','.join(map(str,cp.SEEDS)),
                         '--budgets',32768,'--local-evals',depth,'--repeats',1,'--grid-threads',1,
                         '--arms','factorial_s1,steric-cooperative-v1,coop_re8,coop_csa_re8',
                         '--output',folder/(target+'.jsonl')]))


def generate(control,fixtures,out,split,depth,workers):
    verify(control,SEALS[split])
    ids = sorted(p.stem for p in control.glob('*.jsonl'))
    out.mkdir(mode=0o700)
    shutil.copy2(control/'bench',out/'bench')
    commands = {t:command(out/'bench',fixtures,out,t,depth) for t in ids}
    (out/'plan.json').write_text(json.dumps(dict(commands=commands,control=SEALS[split],runner=sha(Path(__file__)))))
    def launch(t):
        with (out/(t+'.log')).open('x') as log:
            try:
                return subprocess.run(commands[t],stdout=log,stderr=log,timeout=600).returncode
            except subprocess.TimeoutExpired:
                return 'timeout'
    with ThreadPoolExecutor(workers) as pool:
        exits = dict(zip(ids,pool.map(launch,ids),strict=True))
    (out/'exits.json').write_text(json.dumps(exits))
    seal = out/'seal.json'
    seal.write_text(json.dumps({p.name:sha(p) for p in out.iterdir()},sort_keys=True))
    print(sha(seal),flush=True)
    cp.require(not any(exits.values()),'failed shard; see exits.json')


def report(control,fixtures,out,split,depth,digest,output):
    verify(control,SEALS[split])
    verify(out,digest)
    ids = sorted(p.stem for p in control.glob('*.jsonl'))
    plan = json.loads((out/'plan.json').read_bytes())
    cp.require(plan==dict(commands={t:command(out/'bench',fixtures,out,t,depth) for t in ids},
                          control=SEALS[split],runner=sha(Path(__file__))) and
               json.loads((out/'exits.json').read_bytes())==dict.fromkeys(ids,0),'experiment drift')
    base = cp.read_panel(control,fixtures,ids)
    panel = cp.read_panel(out,fixtures,ids,depth)
    cp.require(tuple(panel)==cp.BASE and tuple(base)[:4]==cp.BASE,'wrong arms')
    rows = list(cp.by_flexibility(panel,ids,{arm:base[arm] for arm in panel}))
    for r in rows:
        r.update(split=split,local_cap=depth,control_local_cap=128)
    with output.open('x',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('control','fixtures','out'):
        parser.add_argument(key,type=Path)
    parser.add_argument('--split',choices=SEALS,required=True)
    parser.add_argument('--depth',type=int,choices=(64,192),required=True)
    parser.add_argument('--workers',type=int,choices=range(1,13),default=4)
    parser.add_argument('--replay',metavar='SEAL_SHA256')
    parser.add_argument('--output',type=Path)
    a = parser.parse_args()
    args = (a.control.resolve(),a.fixtures.resolve(),a.out.resolve(),a.split,a.depth)
    if a.replay and a.output:
        report(*args,a.replay,a.output)
    elif not a.replay and not a.output:
        generate(*args,a.workers)
    else:
        parser.error('--replay and --output are required together')
