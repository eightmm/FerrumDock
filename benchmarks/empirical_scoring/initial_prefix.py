"""Compare finite f32 bit patterns from the CH33 10GS slot-8 prefix diagnostic."""
import argparse
import csv
import math
from pathlib import Path
import re
import struct
from population_traces import parse, require

FIELDS = ('inter','intra','penalty','total','gradient_norm','box_violation')


def f32(value):
    x = struct.unpack('<f',struct.pack('<I',value))[0]
    require(math.isfinite(x),'nonfinite diagnostic')
    return x


def decode(line):
    match = re.fullmatch(r'prefix_reference (\d+) \(\[([0-9, ]+)\], \[([0-9, ]+)\], (true|false), Some\(\[([0-9, ]+)\]\)\)',line)
    require(match,'invalid prefix row')
    cap = int(match[1])
    energy,work,pose = [tuple(map(int,match[i].split(', '))) for i in (2,3,5)]
    require(len(energy)==6 and len(work)==4 and len(pose)==23 and 1<=work[1]<=cap<=48
            and all(0<=i<2**32 for i in energy+work+pose),'invalid prefix shape or effort')
    for value in energy+pose:
        f32(value)
    return cap,(energy,work,match[4],pose)


def read(path):
    parse(path)
    lines = path.read_text().splitlines()
    inputs = [line for line in lines if line.startswith('prefix_input ')]
    require(len(inputs)==1 and re.fullmatch(r'prefix_input [0-9a-f]{64} rust-bundled',inputs[0]),'invalid upload')
    require([line for line in lines if line.startswith('prefix_complete')]==['prefix_complete comparisons=1488 differences=0']
            and not any(line.startswith('prefix_drift') for line in lines),'failed or incomplete prefix')
    data = [decode(line) for line in lines if line.startswith('prefix_reference')]
    require([c for c,_ in data]==list(range(1,49)),'missing, duplicate or unordered prefix')
    return inputs[0],dict(data)


def repeats(paths):
    require(len(paths)>=3 and len({p.resolve() for p in paths})==len(paths),'need distinct runs')
    baseline = read(paths[0])
    for path in paths[1:]:
        require(read(path)==baseline,'between-process prefix drift')
    return baseline


def compare(left,right):
    # Different carry policies/builds may change other slots. Never infer a
    # matched full upload or a causal kernel instruction from slot equality.
    for c in range(1,49):
        a,b = left[1][c],right[1][c]
        row = dict(cap=c,same_upload=left[0]==right[0],same_work=a[1]==b[1],same_accept=a[2]==b[2],
                   same_pose=a[3]==b[3],different_pose_components=sum(x!=y for x,y in zip(a[3],b[3],strict=True)))
        for name,x,y in zip(FIELDS,a[0],b[0],strict=True):
            row.update({name+'_equal':x==y,name+'_base':f32(x),name+'_probe':f32(y)})
        yield row


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--base',type=Path,nargs='+',required=True)
    parser.add_argument('--probe',type=Path,nargs='+',required=True)
    args = parser.parse_args()
    rows = list(compare(repeats(args.base),repeats(args.probe)))
    with args.output.open('x',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
