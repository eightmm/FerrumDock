"""Run a fixed CPU proposal/exchange research panel with one receipt per shard."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import subprocess
from cooperative_depth import sha,command,cp


def run(binary,fixtures,out,arms,split,workers):
    manifest = Path(__file__).resolve().parents[1]/'panel_v2/manifest.json'
    targets = json.loads(manifest.read_bytes())['targets']
    ids = sorted(t for t,v in targets.items() if v['split']==split)
    cp.require(len(ids)=={'dev':82,'held_out':39}[split],'unexpected split')
    out.mkdir(mode=0o700)
    shutil.copy2(binary,out/'bench')
    commands = {}
    for t in ids:
        args = command(out/'bench',fixtures,out,t,128)
        args[args.index('--arms')+1] = arms
        commands[t] = args
    plan = dict(binary=sha(binary),panel=sha(manifest),split=split,workers=workers,commands=commands,
                runner=sha(Path(__file__)),revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())
    (out/'plan.json').write_text(json.dumps(plan))
    def one(t):
        with (out/(t+'.log')).open('x') as log:
            try:
                return subprocess.run(commands[t],stdout=log,stderr=log,timeout=600).returncode
            except subprocess.TimeoutExpired:
                return 'timeout'
    with ThreadPoolExecutor(workers) as pool:
        exits = dict(zip(ids,pool.map(one,ids),strict=True))
    (out/'exit.json').write_text(json.dumps(exits))
    seal = out/'seal.json'
    seal.write_text(json.dumps({f.name:sha(f) for f in out.iterdir()},sort_keys=True))
    print(sha(seal),flush=True)
    cp.require(not any(exits.values()) and sha(out/'bench')==plan['binary'],'failed shard or executable drift')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('binary','fixtures','out'):
        parser.add_argument(key,type=lambda p:Path(p).resolve())
    parser.add_argument('--arms',required=True)
    parser.add_argument('--split',choices=('dev','held_out'),required=True)
    parser.add_argument('--workers',type=int,choices=range(1,13),default=4)
    run(**vars(parser.parse_args()))
