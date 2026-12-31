"""Split each resident MC chunk's snapshot readback into gaps and copy time, offline.

Reads the CUPTI activity TSV consumed by activity_report.py. Within one
(device, context, stream) FIFO, an ordinary MC chunk owns only the contiguous
DtoH copies immediately following its kernel. Require positive durations for
interval accounting. All sums are per-stream device intervals: streams run
concurrently, so never add them up as wall time. Check collector stderr for
successful flush and zero drops separately. Without an independent snapshot
inventory a truncated full snapshot can resemble a valid smaller snapshot.
"""
import argparse
import collections
import csv
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_engines import atomic_json, digest
from run_throughput_bench import require

FIELDS = ('kind', 'device', 'context', 'stream', 'start', 'end', 'bytes',
          'grid_x', 'block_x', 'registers', 'local_bytes', 'name')
# Entries launched by GpuMcWorkspace::launch_impl, which fixes the snapshot copies.
# Exclude ragged and steric paths with different or additional readbacks.
MC_KERNELS = frozenset((
    'fd_vina_mc_chunk_f32',
    'fd_vina_mc_chunk_warp_f32', 'fd_vina_mc_chunk_warp_opt00_f32'))
DTOH = '2'  # CUpti_ActivityMemcpyKind
# 7/5: current and best poses with/without torsions. 4/3: best pose only.
COPY_COUNTS = (3, 4, 5, 7)
FULL_SNAPSHOT_COUNTS = (5, 7)
STATE_BYTES, VEC_BYTES, ANGLE_BYTES = 120, 16, 4
METRICS = ('initial_gap_ns', 'copy_sum_ns', 'inter_copy_gap_ns', 'span_ns', 'bytes', 'copies')


def parse_record(row):
    require(set(row) == set(FIELDS) and all(row[k] not in (None, '') for k in FIELDS),
            'missing or extra activity fields')
    require(row['kind'] in ('kernel', 'copy'), 'unrecognized CUPTI record')
    r = dict(row)
    for key in FIELDS[1:-1]:
        require(row[key].isascii() and row[key].isdigit(), f'non-integer or negative {key}')
        r[key] = int(row[key])
    require(0 < r['start'] < r['end'], 'invalid activity timestamp')
    name = r['name']
    if r['kind'] == 'kernel':
        require(r['bytes'] == 0 and r['grid_x'] > 0 and r['block_x'] > 0, 'nonsensical kernel record')
        require(name in MC_KERNELS or not any(s in name for s in ('mc_chunk', '_mc_', 'exchange')),
                f'unknown or unsupported MC kernel: {name}')
    else:
        require(r['bytes'] > 0 and name.isascii() and name.isdigit() and
                not any(r[k] for k in ('grid_x', 'block_x', 'registers', 'local_bytes')),
                'nonsensical copy record')
    return r


def check_snapshot(sizes, allowed):
    """Match the byte pattern of launch_impl: states, then (translation,
    orientation[, torsions]) for the current pose (if read) and the best pose."""
    count = len(sizes)
    require(count in allowed, f'chunk has {count} DtoH copies, expected one of {sorted(allowed)}')
    chains, remainder = divmod(sizes[0], STATE_BYTES)
    require(chains > 0 and remainder == 0, 'malformed chain state copy')
    vec = chains * VEC_BYTES
    torsions = 0
    if count in (3, 5):
        require(sizes[1:] == [vec] * (count - 1), 'malformed rigid snapshot copy sizes')
    else:
        angles = sizes[3]
        require(angles % (chains * ANGLE_BYTES) == 0 and
                sizes[1:] == [vec, vec, angles] * (count // 3),
                'malformed torsional snapshot copy sizes')
        torsions = angles // (chains * ANGLE_BYTES)
    return chains, torsions, count in (5, 7)


def mc_timelines(chunks):
    """Intersect each pre-copy gap with the union of MC kernels in its context.

    Gaps are summed per chunk, not unioned. Concurrent kernels cover a gap
    only once. Activity timestamps do not establish occupancy or causality.
    """
    events = collections.defaultdict(list)
    for chunk in chunks:
        start, end = chunk['kernel_start'], chunk['kernel_end']
        gap_end = end + chunk['initial_gap_ns']
        events[chunk['device'], chunk['context']].extend(
            [(start, 1, 0), (end, -1, 1), (gap_end, 0, -1)])
    for (device, context), timeline in sorted(events.items()):
        timeline.sort()
        first = previous = last = timeline[0][0]
        kernels = gaps = union = kernel_sum = gap_sum = covered = 0
        for timestamp, dk, dg in timeline:
            elapsed = timestamp - previous
            gap_sum += elapsed * gaps
            if kernels:
                last = timestamp
                union += elapsed
                kernel_sum += elapsed * kernels
                covered += elapsed * gaps
            kernels += dk
            gaps += dg
            previous = timestamp
        yield dict(device=device, context=context, kernel_span_ns=last - first,
                   kernel_union_ns=union, kernel_sum_ns=kernel_sum,
                   gap_sum_ns=gap_sum, gap_during_kernel_ns=covered)


def reduce_copy_intervals(rows, expected_chunks, copy_counts=FULL_SNAPSHOT_COUNTS, *,
                          expected_shapes=None):
    """Optional independent inventory: one (chains, torsions, include_current)
    per launch, compared as a multiset since the trace lacks task IDs."""
    require(type(expected_chunks) is int and expected_chunks > 0, 'expected chunk count must be positive')
    copy_counts = frozenset(copy_counts)
    require(copy_counts and copy_counts.issubset(COPY_COUNTS), 'unsupported copy count')
    streams = collections.defaultdict(list)
    for row in rows:
        r = parse_record(row)
        streams[r['device'], r['context'], r['stream']].append(r)

    chunks = []
    unrelated = collections.defaultdict(lambda: dict(calls=0, sum_ns=0, bytes=0))
    for key, records in sorted(streams.items()):
        records.sort(key=lambda r: (r['start'], r['end']))
        require(all(a['end'] <= b['start'] for a, b in zip(records, records[1:])),
                'overlapping or duplicate records on the same stream')
        groups = []  # (MC kernel, its DtoH copies)
        copies = None  # Set only during a contiguous MC snapshot.
        for r in records:
            if r['kind'] == 'kernel':
                copies = None
                if r['name'] in MC_KERNELS:
                    copies = []
                    groups.append((r, copies))
            elif r['name'] == DTOH and copies is not None:
                copies.append(r)
            else:
                copies = None
                u = unrelated[r['name']]
                u['calls'] += 1
                u['sum_ns'] += r['end'] - r['start']
                u['bytes'] += r['bytes']
        for kernel, copies in groups:
            shape = check_snapshot([c['bytes'] for c in copies], copy_counts)
            span = copies[-1]['end'] - kernel['end']
            initial = copies[0]['start'] - kernel['end']
            copy_sum = sum(c['end'] - c['start'] for c in copies)
            chunks.append(dict(
                device=key[0], context=key[1], stream=key[2], kernel=kernel['name'],
                chains=shape[0], torsions=shape[1], include_current=shape[2],
                kernel_start=kernel['start'], kernel_end=kernel['end'],
                initial_gap_ns=initial, copy_sum_ns=copy_sum,
                inter_copy_gap_ns=span - initial - copy_sum, span_ns=span,
                bytes=sum(c['bytes'] for c in copies), copies=len(copies)))
    require(len(chunks) == expected_chunks,
            f'found {len(chunks)} MC chunks, expected {expected_chunks}')
    if expected_shapes is not None:
        expected = collections.Counter()
        for chains, torsions, current in expected_shapes:
            require(type(chains) is int and chains > 0 and type(torsions) is int and
                    torsions >= 0 and type(current) is bool, 'invalid snapshot inventory')
            expected[chains, torsions, current] += 1
        actual = collections.Counter((c['chains'], c['torsions'], c['include_current']) for c in chunks)
        require(actual == expected, 'snapshot inventory mismatch')
    return dict(
        inventory_checked=expected_shapes is not None,
        chunk_count=len(chunks),
        mc_timeline_by_context=list(mc_timelines(chunks)),
        totals={k: sum(c[k] for c in chunks) for k in METRICS},
        chunks_by_copy_count=dict(sorted(collections.Counter(str(c['copies']) for c in chunks).items())),
        unrelated_copies_by_kind=dict(sorted(unrelated.items())),
        chunks=chunks)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('trace', type=Path, help='CUPTI activity TSV')
    p.add_argument('out', type=Path, help='new JSON report')
    p.add_argument('--expected-chunks', type=int, required=True,
                   help='MC kernel launches from an independent source')
    p.add_argument('--copies-per-chunk', type=int, nargs='+', choices=COPY_COUNTS,
                   default=list(FULL_SNAPSHOT_COUNTS),
                   help='allowed DtoH copies per chunk (default: 5 7, full snapshots; '
                        'add 3 4 for best-only chunks)')
    p.add_argument('--inventory', type=Path,
                   help='JSON array of [chains, torsions, include_current] per expected launch')
    args = p.parse_args(argv)
    require(not args.out.exists(), 'provide a new output path')
    shapes = None
    if args.inventory is not None:
        shapes = json.loads(args.inventory.read_bytes())
        require(isinstance(shapes, list) and all(isinstance(x, list) and len(x) == 3 for x in shapes),
                'expected an array of snapshot triples')
    with args.trace.open(newline='') as f:
        reader = csv.DictReader(f, delimiter='\t', quoting=csv.QUOTE_NONE)
        require(tuple(reader.fieldnames or ()) == FIELDS, 'unexpected trace header')
        report = reduce_copy_intervals(reader, args.expected_chunks, args.copies_per_chunk,
                                       expected_shapes=shapes)
    if args.inventory is not None:
        report['inventory_sha256'] = digest(args.inventory)
    report.update(trace_sha256=digest(args.trace), expected_chunks=args.expected_chunks,
                  allowed_copies_per_chunk=sorted(set(args.copies_per_chunk)))
    atomic_json(args.out, report)
    print(report['totals'])


if __name__ == '__main__':
    main()
