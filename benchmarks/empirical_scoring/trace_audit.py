"""Locate first observed prefix differences, independently of final serialized agreement."""
import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
import re

from strict_panel import (FLAGS, atomic_json, check_inputs, compare_files, digest,
                          max_solve_calls, parse_poses, require, search_schedule)
from strict_traces import cpp_effort, prefix_calls
from vina127_trace import FOOTER, pose_delta, read


def first_difference(cpp, rust, *, exact=False):
    for events in (cpp,rust):
        require(re.fullmatch(r'init(?:trialhunt(?:save)?){16}', ''.join(k for k,_ in events)),
                'incomplete 16-proposal prefix')
        for _, values in events:
            require(len(values) >= 9
                    and all(type(v) in (int, float) and math.isfinite(v) for v in values)
                    and values[0] >= 0 and float(values[0]).is_integer(),
                    'nonfinite or malformed prefix event')
    step = 0
    for i, ((stage, a),(other,b)) in enumerate(zip(cpp,rust)):
        step += stage == 'trial'
        delta = pose_delta(a,b)
        require(math.isfinite(delta), 'nonfinite pose delta')
        # Raw serialized values include the observer's relative-to-absolute
        # origin conversion. An ULP here is not proof of an RNG mismatch.
        if stage != other or a[:2] != b[:2] or (a != b if exact else delta > 1e-12):
            return dict(event=i, proposal=step, stage=stage, native_stage=other,
                        cpp_calls=int(a[0]), rust_calls=int(b[0]), cpp_energy=a[1], rust_energy=b[1],
                        max_pose_delta=delta)
    if len(cpp)!=len(rust):
        return dict(event=min(len(cpp),len(rust)),proposal=16,stage='terminal-save-count')
    return dict(stage='no-observed-prefix-difference')


def _check_timing_footer(path, label):
    text = path.read_text()
    require(text.endswith('\n'), f'{label}: truncated stderr')
    footer = re.fullmatch(FOOTER, text[:-1])
    require(footer and all(math.isfinite(float(v)) for v in footer.groups()),
            f'{label}: missing timing or unexpected stderr')


def _check_rust_prefix(chains, ligand):
    atoms = len(parse_poses(ligand)[0][0])
    _, branches = search_schedule(ligand, atoms)
    max_calls = max_solve_calls(atoms)
    for index, events in enumerate(chains):
        prefix_calls(events, index, branches, max_calls)


def analyze(full, traces):
    plan = json.loads((traces/'plan.json').read_text())
    original = json.loads((full/'plan.json').read_text())
    for key in ('binary', 'driver'):
        require(isinstance(plan.get(key), str) and re.fullmatch(r'[0-9a-f]{64}', plan[key]),
                f'invalid {key} build digest')
    require(plan['full']==digest(full/'plan.json') and plan['attempts']==digest(full/'attempts.jsonl')
            and plan['binary']==original['binary'] and original.get('flags')==FLAGS, 'full run drift')
    ref_rows = list(map(json.loads,(full/'attempts.jsonl').read_text().splitlines()))
    refs = {x['target']:x for x in ref_rows}
    require(refs and len(ref_rows)==len(refs) and refs.keys()==original['targets'].keys(),
            'missing or duplicate full run target')
    require(all(r.get('status')=='completed' and 'error' not in r
                and type(r.get('returncode')) is int and r['returncode']==0
                for r in refs.values()), 'failed full run')
    for t, row in refs.items():
        parallel = full/f'{t}.stdout'
        reference = original['targets'][t]
        require(digest(parallel)==row['sha'] and digest(reference['reference'])==reference['wheel_sha'], 'reference drift')
        folder = Path(reference['directory'])
        check_inputs(folder, reference['inputs'])
        replay = compare_files(parallel.read_text(), folder, reference['reference'])
        require(type(row['all_match']) is int and row['all_match']==replay['all_match']
                and row['work']==replay['work']
                and all(type(v) is int for v in row['work'].values()), f'{t}: full output drift')
    require(plan['mismatches']==sorted(k for k,r in refs.items() if not r['all_match']) and
            plan['controls']==sorted(k for k,r in refs.items() if r['all_match'])[:4], 'roster drift')
    keys = plan['mismatches']+plan['controls']
    attempts = list(map(json.loads,(traces/'attempts.jsonl').read_text().splitlines()))
    require(Counter((a['target'],a['arm']) for a in attempts)==Counter((t,k) for t in keys
            for k in ('cpp','serial','observed')), 'wrong attempts')
    by_arm = {}
    for row in attempts:
        path = traces/(row['target']+'.'+row['arm'])
        require('error' not in row and type(row.get('returncode')) is int and row['returncode']==0
                and 'stdout_sha' in row and 'stderr_sha' in row
                and digest(path)==row['stdout_sha']
                and digest(Path(str(path)+'.stderr'))==row['stderr_sha'], 'failed or changed trace')
        by_arm[(row['target'],row['arm'])] = row
    base = FLAGS.copy()
    index = base.index('--cpu-workers')
    del base[index:index+2]
    chains, targets = [], []
    ref_bins, cpp_bins = set(), set()
    for t in keys:
        first = len(chains)
        parallel = full/f'{t}.stdout'
        reference = original['targets'][t]
        folder = Path(reference['directory'])
        box = json.loads((folder/'box.json').read_text())
        require(isinstance(box, dict) and isinstance(box.get('center'), list) and isinstance(box.get('size'), list)
                and len(box['center'])==len(box['size'])==3
                and all(type(v) in (int, float) and math.isfinite(v) for v in box['center'] + box['size'])
                and all(v > 0 for v in box['size']), f'{t}: invalid box')
        expected_args = {
            'cpp': [str(folder), '42', *map(str, box['center']+box['size']), '8', '0'],
            'serial': [str(folder), *base],
            'observed': [str(folder), *base, '--trace-prefix'],
        }
        for arm, expected in expected_args.items():
            cmd = by_arm[(t, arm)].get('cmd')
            require(isinstance(cmd, list) and len(cmd)>=1 and isinstance(cmd[0], str) and bool(cmd[0])
                    and cmd[1:]==expected, f'{t}: {arm} command drift')
        ref_bins.update((by_arm[(t, 'serial')]['cmd'][0], by_arm[(t, 'observed')]['cmd'][0]))
        cpp_bins.add(by_arm[(t, 'cpp')]['cmd'][0])
        plain = (traces/f'{t}.serial').read_bytes()
        observed = (traces/f'{t}.observed').read_bytes()
        require(plain==observed, f'{t}: trace changes Rust output')
        require(parallel.read_bytes().replace(b'cpu_workers=8\n',b'',1)==plain, f'{t}: parallel output drift')
        cpp_log = traces/f'{t}.cpp.stderr'
        effort = cpp_effort(cpp_log, folder/'ligand.pdbqt')
        cpp_row = by_arm[(t, 'cpp')]
        has_steps, has_calls = 'steps_per_chain' in cpp_row, 'chain_calls' in cpp_row
        require(has_steps==has_calls, f'{t}: incomplete C++ effort receipt')
        if has_steps:
            require(type(cpp_row['steps_per_chain']) is int
                    and cpp_row['steps_per_chain']==effort['steps_per_chain']
                    and isinstance(cpp_row['chain_calls'], list)
                    and all(type(c) is int for c in cpp_row['chain_calls'])
                    and cpp_row['chain_calls']==effort['chain_calls'],
                    f'{t}: C++ effort receipt mismatch')
        cpp, calls = read(cpp_log, True)
        require(calls==sum(effort['chain_calls']), f'{t}: C++ call total drift')
        _check_timing_footer(traces/f'{t}.serial.stderr', f'{t}: serial')
        observed_log = traces/f'{t}.observed.stderr'
        require(observed_log.read_text().endswith('\n'), f'{t}: truncated observed stderr')
        rust, _ = read(observed_log,False,dock_only=True)
        require(len(cpp)==len(rust)==8,'missing chain')
        _check_rust_prefix(rust, folder/'ligand.pdbqt')
        for i, (left,right) in enumerate(zip(cpp,rust,strict=True)):
            raw = first_difference(left, right, exact=True)
            chains.append(dict(target=t,chain=i,**first_difference(left,right),
                               **{'raw_'+k:v for k,v in raw.items()}))
        scores = [float(line) for line in (traces/f'{t}.cpp').read_text().splitlines() if line.strip()]
        require(all(math.isfinite(s) for s in scores), f'{t}: nonfinite C++ score')
        wheel = [s for _,s in parse_poses(reference['reference'])]
        targets.append(dict(target=t,all_ranks_match=refs[t]['all_match'],cpu_trace_exact=True,
            parallel_exact=True,cpp_calls=calls,rust_calls=refs[t]['work']['search_calls'],
            cpp_scores_match_wheel=len(scores)==len(wheel) and all(abs(a-b)<=0.00050001 for a,b in zip(scores,wheel)),
            divergent_chains=sum('event' in c for c in chains[first:])))
    require(len(ref_bins)<=1 and len(cpp_bins)<=1, 'mixed trace binaries')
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
