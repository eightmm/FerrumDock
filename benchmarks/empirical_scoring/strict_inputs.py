"""Strict CPU diagnostic: compare pre-search topology and active FP64 map values.

The separately supplied local drivers export (1) atom serial/XS and pairs,
(2) x,y,z,channel FP64 little-endian values plus channel indices on stderr.
No upstream binary, implementation, or map values are bundled here.
"""
import argparse
import csv
import json
import math
from pathlib import Path
import re
import subprocess
import tempfile

from strict_panel import check_inputs, digest, require, atomic_json


def topology(text):
    atoms, pairs, seen = {}, set(), set()
    for line in text.splitlines():
        key, a, b = line.split()
        a,b=int(a),int(b)
        if key=='atom':
            require(a>0 and a not in seen and 0<=b<=32, 'invalid serial or type')
            seen.add(a)
            if b != 32:  # upstream non-scoring hydrogen sentinel
                atoms[a]=b
        else:
            pair=tuple(sorted((a,b)))
            require(key=='pair' and a!=b and a in atoms and b in atoms and pair not in pairs, 'invalid pair')
            pairs.add(pair)
    require(atoms,'empty atom table')
    return atoms, pairs


def probe(args, folder, target, record):
    import numpy as np
    def launch(name, cmd):
        result = subprocess.run(list(map(str,cmd)),capture_output=True,timeout=180)
        with (args.out/'attempts.jsonl').open('a') as f:
            print(json.dumps(dict(target=target, name=name, cmd=result.args, returncode=result.returncode)),file=f)
        if result.returncode:
            (args.out/f'{target}.{name}.stderr').write_bytes(result.stderr)
            raise ValueError(f'{target}: {name} exited {result.returncode}')
        return result
    oracle=launch('pairs',[args.pairs,folder/'ligand.pdbqt'])
    native=launch('topology',[args.ref,folder,'--cpp-search','--audit-topology'])
    for name, data in [('oracle',oracle.stdout),('native',native.stdout)]:
        (args.out/f'{target}.{name}').write_bytes(data)
    atoms,pairs=topology(oracle.stdout.decode())
    ours,actual=topology(native.stdout.decode())
    box=json.loads((folder/'box.json').read_text())
    shape=[math.ceil(v/.375)+1 for v in box['size']]
    raw=launch('cpp-grid',[args.maps,folder,42,*box['center'],*box['size'],1,1])
    types=list(map(int,raw.stderr.split()))
    require(len(set(types))==len(types) and set(types)==set(atoms.values()), 'oracle channel drift')
    a=np.frombuffer(raw.stdout,dtype='<f8').reshape(*shape,len(types)).transpose(3,2,1,0)
    with tempfile.TemporaryDirectory(dir=args.out) as tmp:
        file=Path(tmp)/'map.bin'
        header=launch('native-grid',[args.ref,folder,'--cpp-search','--audit-maps',file]).stdout.decode()
        match=re.fullmatch(r'channels=(\[.*\]) stride=(\d+)\n',header)
        require(match and int(match[2])==math.prod(shape), 'native map dimensions')
        channels=json.loads(match[1])
        require(channels==sorted(set(ours.values())) and set(types)==set(channels), 'channel identity drift')
        b=np.fromfile(file,dtype='<f8').reshape(len(channels),*shape[::-1])
    errors = [np.abs(a[i]-b[channels.index(ty)]) for i,ty in enumerate(types)]
    require(all(np.isfinite(e).all() for e in errors),'invalid map value')
    return dict(target=target,rank_match=record['all_match'],atoms_equal=atoms==ours,
                missing_pairs=len(pairs-actual),extra_pairs=len(actual-pairs),map_values=a.size,
                different=sum(np.count_nonzero(e) for e in errors),max_abs=float(max(e.max() for e in errors)))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('full','ref','pairs','maps','out'):
        p.add_argument(name,type=Path)
    args=p.parse_args()
    args.out.mkdir()
    frozen=json.loads((args.full/'plan.json').read_text())['targets']
    records=[json.loads(s) for s in (args.full/'attempts.jsonl').read_text().splitlines()]
    require(len(records)==len(frozen)==139 and {r['target'] for r in records}==set(frozen), 'incomplete panel')
    def identity():
        return dict(ref=digest(args.ref),pairs=digest(args.pairs),maps=digest(args.maps),script=digest(__file__),
                    full_plan=digest(args.full/'plan.json'),full_log=digest(args.full/'attempts.jsonl'))
    plan=identity()
    atomic_json(args.out/'plan.json',plan)
    failures=[]
    with (args.out/'targets.csv').open('x',newline='') as stream:
        writer=None
        for record in records:
            t=record['target']
            folder=Path(frozen[t]['directory'])
            try:
                require(record['status']=='completed' and digest(args.full/f'{t}.stdout')==record['sha'],'full output drift')
                check_inputs(folder,frozen[t]['inputs'])
                row=probe(args,folder,t,record)
                if writer is None:
                    writer=csv.DictWriter(stream,fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                stream.flush()
            except (OSError,ValueError,subprocess.TimeoutExpired) as exc:
                failures.append(dict(target=t,error=str(exc)))
    atomic_json(args.out/'failures.json',failures)
    require(plan==identity() and not failures, 'failed targets or changed provenance')


if __name__=='__main__':
    main()
