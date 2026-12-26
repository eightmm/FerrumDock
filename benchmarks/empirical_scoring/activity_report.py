"""Reduce local CUPTI activity TSVs. Do not add overlapping stream intervals as wall time."""
import argparse
import collections
import csv
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from compare_engines import atomic_json, digest
from run_throughput_bench import require


def reduce_activity(rows):
    events = collections.defaultdict(lambda: [0, 0])
    by_name = {}
    devices = set()
    streams = set()
    for row in rows:
        devices.add(row['device'])
        streams.add((row['device'], row['context'], row['stream']))
        kind = row['kind']
        require(kind in ('kernel', 'copy'), 'unrecognized CUPTI record')
        start, end, size = (int(row[k]) for k in ('start', 'end', 'bytes'))
        require(0 < start <= end and size >= 0, 'invalid activity timestamp or size')
        key = f"{kind}:{row['name']}"
        s = by_name.setdefault(key, dict(calls=0, sum_ns=0, bytes=0, launch_shapes=set()))
        s['calls'] += 1
        s['sum_ns'] += end - start
        s['bytes'] += size
        if kind == 'kernel':
            s['launch_shapes'].add(tuple(int(row[k]) for k in ('grid_x', 'block_x', 'registers', 'local_bytes')))
        i = int(kind == 'copy')
        events[start][i] += 1
        events[end][i] -= 1
    require(len(devices) == 1 and events, 'expected one device with activity')
    for s in by_name.values():
        s['launch_shapes'] = sorted(s['launch_shapes'])
    kernels = copies = kernel_ns = copy_ns = overlap_ns = multi_ns = peak = 0
    previous = min(events)
    for t in sorted(events):
        elapsed = t - previous
        kernel_ns += elapsed * (kernels > 0)
        copy_ns += elapsed * (copies > 0)
        overlap_ns += elapsed * (kernels > 0 and copies > 0)
        multi_ns += elapsed * (kernels > 1)
        kernels += events[t][0]
        copies += events[t][1]
        peak = max(peak, kernels)
        previous = t
    require(kernels == copies == 0 and kernel_ns > 0, 'incomplete kernel timeline')
    return dict(streams=len(streams), trace_span_ns=max(events)-min(events), kernel_union_ns=kernel_ns,
                copy_union_ns=copy_ns, simultaneous_copy_kernel_ns=overlap_ns,
                concurrent_kernels_ns=multi_ns, peak_simultaneous_kernels=peak,
                activity_union_ns=kernel_ns+copy_ns-overlap_ns, by_name=by_name)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('out', type=Path)
    args = p.parse_args()
    require(not args.out.exists(), 'provide a new output path')
    trace = args.root/'trace.tsv'
    manifest = args.root/'run/batch_manifest.json'
    require('CUPTI flush complete' in (args.root/'stderr').read_text(), 'missing successful profiling flush')
    m = json.loads(manifest.read_text())
    require(m['configuration']['backend'] == 'cuda' and m['accounting']['pipeline_drained'] and
            m['accounting']['tasks_total'] == m['accounting']['completed'], 'incomplete CUDA run')
    with trace.open() as f:
        report = reduce_activity(csv.DictReader(f, delimiter='\t'))
    report.update(trace_sha256=digest(trace), manifest_sha256=digest(manifest),
                  event_totals=m['stage_timing_ms'], process_reported_ms=m['total_ms'])
    atomic_json(args.out, report)
    print({k: v for k, v in report.items() if k.endswith('_ns')})


if __name__ == '__main__':
    main()
