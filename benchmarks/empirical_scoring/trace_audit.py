"""Locate first observed prefix differences, independently of final serialized agreement."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import re

from strict_panel import atomic_json, digest, require, parse_poses
from vina127_trace import read, pose_delta


def first_difference(cpp, rust, *, exact=False):
    for events in (cpp,rust):
        require(re.fullmatch(r'init(?:trialhunt(?:save)?){16}', ''.join(k for k,_ in events)),
                'incomplete 16-proposal prefix')
    step = 0
    for i, ((stage, a),(other,b)) in enumerate(zip(cpp,rust)):
        step += stage == 'trial'
        delta = pose_delta(a,b)
        # Raw serialized values include the observer's relative-to-absolute
        # origin conversion. An ULP here is not proof of an RNG mismatch.
        if stage != other or a[:2] != b[:2] or (a != b if exact else delta > 1e-12):
            return dict(event=i, proposal=step, stage=stage, native_stage=other,
                        cpp_calls=int(a[0]), rust_calls=int(b[0]), cpp_energy=a[1], rust_energy=b[1],
                        max_pose_delta=delta)
    if len(cpp)!=len(rust):
        return dict(event=min(len(cpp),len(rust)),proposal=16,stage='terminal-save-count')
    return dict(stage='no-observed-prefix-difference')


def analyze(full, traces):
    plan = json.loads((traces/'plan.json').read_text())
    original = json.loads((full/'plan.json').read_text())
    require(plan['full']==digest(full/'plan.json') and plan['attempts']==digest(full/'attempts.jsonl')
            and plan['binary']==original['binary'], 'full run drift')
    refs = {x['target']:x for x in map(json.loads,(full/'attempts.jsonl').read_text().splitlines())}
    require(plan['mismatches']==sorted(k for k,r in refs.items() if not r['all_match']) and
            plan['controls']==sorted(k for k,r in refs.items() if r['all_match'])[:4], 'roster drift')
    keys = plan['mismatches']+plan['controls']
    attempts = list(map(json.loads,(traces/'attempts.jsonl').read_text().splitlines()))
    require(Counter((a['target'],a['arm']) for a in attempts)==Counter((t,k) for t in keys
            for k in ('cpp','serial','observed')), 'wrong attempts')
    for row in attempts:
        path = traces/(row['target']+'.'+row['arm'])
        require(row['returncode']==0 and digest(path)==row['stdout_sha']
                and digest(Path(str(path)+'.stderr'))==row['stderr_sha'], 'failed or changed trace')
    chains, targets = [], []
    for t in keys:
        first = len(chains)
        parallel = full/f'{t}.stdout'
        reference = original['targets'][t]
        require(digest(parallel)==refs[t]['sha'] and digest(reference['reference'])==reference['wheel_sha'], 'reference drift')
        plain = (traces/f'{t}.serial').read_bytes()
        observed = (traces/f'{t}.observed').read_bytes()
        require(plain==observed, f'{t}: trace changes Rust output')
        require(parallel.read_bytes().replace(b'cpu_workers=8\n',b'',1)==plain, f'{t}: parallel output drift')
        cpp, calls = read(traces/f'{t}.cpp.stderr',True)
        rust, _ = read(traces/f'{t}.observed.stderr',False,dock_only=True)
        require(len(cpp)==len(rust)==8,'missing chain')
        for i, (left,right) in enumerate(zip(cpp,rust,strict=True)):
            raw = first_difference(left, right, exact=True)
            chains.append(dict(target=t,chain=i,**first_difference(left,right),
                               **{'raw_'+k:v for k,v in raw.items()}))
        scores = [float(line) for line in (traces/f'{t}.cpp').read_text().splitlines() if line.strip()]
        wheel = [s for _,s in parse_poses(reference['reference'])]
        targets.append(dict(target=t,all_ranks_match=refs[t]['all_match'],cpu_trace_exact=True,
            parallel_exact=True,cpp_calls=calls,rust_calls=refs[t]['work']['search_calls'],
            cpp_scores_match_wheel=len(scores)==len(wheel) and all(abs(a-b)<=0.00050001 for a,b in zip(scores,wheel)),
            divergent_chains=sum('event' in c for c in chains[first:])))
    return targets,chains


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('full','traces','out'):
        p.add_argument(k,type=Path)
    args=p.parse_args()
    targets,chains=analyze(args.full,args.traces)
    args.out.mkdir()
    for name,rows in [('targets',targets),('chains',chains)]:
        with (args.out/f'{name}.csv').open('x',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
            writer.writeheader()
            writer.writerows(rows)
    report=dict(targets=len(targets),chains=len(chains),stages=Counter(r['stage'] for r in chains),
                raw_stages=Counter(r['raw_stage'] for r in chains),
                cpp_wheel_scores=sum(t['cpp_scores_match_wheel'] for t in targets),
                full_calls_equal=sum(t['cpp_calls']==t['rust_calls'] for t in targets),
                trace_plan=digest(args.traces/'plan.json'),trace_attempts=digest(args.traces/'attempts.jsonl'))
    atomic_json(args.out/'summary.json',report)
    print(report)
