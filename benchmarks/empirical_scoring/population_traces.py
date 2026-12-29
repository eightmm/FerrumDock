"""Compare ordered host-visible CUDA observations, not individual kernel operations."""
import argparse
import csv
from itertools import zip_longest
from pathlib import Path
import re


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def parse(path):
    text = path.read_text()
    require('test result: ok. 1 passed; 0 failed;' in text, 'expected one successful test')
    blocks = {}
    key = None
    for line in text.splitlines():
        if 'trace_begin ' in line:
            require(key is None, 'unfinished population')
            target,policy,epoch = line.split('trace_begin ')[1].split()
            key = (target,policy,int(epoch))
            require(key not in blocks, 'duplicate population')
            solves, init, start, calls = [], {}, None, None
        elif line.startswith('start_hash '):
            require(key is not None and start is None and re.fullmatch('start_hash [0-9a-f]{64}',line), 'invalid starts')
            start = line
        elif line.startswith('observed '):
            require(key is not None and start and calls is None, 'unexpected observation')
            fields = line.split()
            slot,proposal = map(int,fields[1:3])
            require(0<=slot<16 and proposal>=0 and re.fullmatch('[0-9a-f]{64}',fields[-1]),'invalid observation')
            if not proposal:
                require(fields[3]=='Some(0)' and slot not in init,'unexpected retry')
                init[slot] = int(line.split('evaluations: ')[1].split(',')[0])
            solves.append(line)
        elif line.startswith('hard initialization calls: '):
            require(key is not None and calls is None and set(init)==set(range(16)),'missing initialization')
            calls = list(map(int,line.split(': ')[1].split(',')))
            require(calls==[init[0],init[4]] and min(calls)>0,'hard slot debit mismatch')
        elif line.startswith('population '):
            require(key is not None and calls and solves,'missing observation log')
            info = dict(x.split('=') for x in line.split()[2:])
            require((line.split()[1],info['carry'],int(info['epoch']))==key
                    and int(info['init'])==sum(init.values()) and sum(init.values())<=int(info['work'])<=16384
                    and int(info['seed'])==42+1000*key[2] and re.fullmatch('[0-9a-f]{64}',info['coords']),
                    'population metadata mismatch')
            blocks[key] = (start,solves,line)
            key = None
    require(key is None and set(blocks)=={(t,c,e) for t in ('10gs','1hsg') for c in ('none','elite','novel')
                                        for e in range(4)},'incomplete matrix')
    return blocks


def first_difference(a,b):
    if a[0]!=b[0]:
        return 'start',None,None,None
    for i,(left,right) in enumerate(zip_longest(a[1],b[1]),1):
        if left!=right:
            slot,proposal = (left or right).split()[1:3]
            return 'observation',i,int(slot),int(proposal)
    return ('outcome' if a[2]!=b[2] else 'equal'),None,None,None


def compare(paths,out):
    require(len(paths)>=2 and len(set(p.resolve() for p in paths))==len(paths),'need distinct runs')
    baseline = parse(paths[0])
    rows = []
    for repeat,path in enumerate(paths[1:],2):
        actual = parse(path)
        for key,a in baseline.items():
            b = actual[key]
            stage,index,slot,proposal = first_difference(a,b)
            rows.append(dict(repeat=repeat,fixture=key[0],carry=key[1],epoch=key[2],first=stage,
                             record=index,slot=slot,proposal=proposal,observations=len(b[1]),
                             starts_equal=a[0]==b[0],observations_equal=a[1]==b[1],outcome_equal=a[2]==b[2]))
    with out.open('x') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return 3 if any(r['first']!='equal' for r in rows) else 0


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('logs',type=Path,nargs='+')
    args = parser.parse_args()
    raise SystemExit(compare(args.logs,args.out))
