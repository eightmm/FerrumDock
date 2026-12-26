"""Audit a complete, unfiltered regular screen SDF export against its verified DB."""
import argparse
import hashlib
import json
import math
from pathlib import Path

from verify_scale import digest, require


END = b'$$$$\n'


def expected(rows, count, modes):
    index = {}
    for row in rows:
        task = row['task_id']
        score = row['best_score']
        require(task and task not in index and row['status'] == 'completed' and
                math.isfinite(score) and row['modes_written'] == modes, 'invalid or duplicate task')
        data = row['poses_sdf'].encode()
        require(data.endswith(b'\n' + END) and data.count(b'\n' + END) == modes,
                'bad DB record count')
        require(len(index) < count, 'extra task')
        index[task] = (score, hashlib.sha256(data).digest())
    require(len(index) == count, 'missing tasks')
    return index


def audit(stream, index, modes):
    # Restore each original record by removing just the trailing provenance
    # fields. No SDF coordinate rounding or chemistry re-serialization.
    for rank, task in enumerate(sorted(index, key=lambda t: (index[t][0], t)), 1):
        h = hashlib.sha256()
        for mode in range(1, modes + 1):
            for line in stream:
                if line == b'>  <FD_TASK_ID>\n':
                    break
                require(line != END, 'record ended before provenance')
                h.update(line)
            else:
                raise ValueError('truncated export')
            suffix = f'{task}\n\n>  <FD_TASK_RANK>\n{rank}\n\n>  <FD_MODE>\n{mode}\n\n$$$$\n'.encode()
            require(stream.read(len(suffix)) == suffix, f'wrong provenance at {rank}/{mode}')
            h.update(END)
        require(h.digest() == index[task][1], f'changed SDF payload at rank {rank}')
    require(not stream.read(1), 'unexpected trailing records')


def main():
    import pyarrow.parquet as pq
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('proof', 'db', 'sdf', 'out'):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    proof = json.loads(args.proof.read_text())
    report, = proof['reports']
    require(proof['source_verified'] and digest(args.db) == report['sha256'], 'DB receipt mismatch')
    count = report['n']
    total = report['effort']['num_modes_written']
    require(count > 0 and total > 0 and total % count == 0, 'expected uniform modes')
    modes = total // count
    cols = ['task_id', 'status', 'best_score', 'modes_written', 'poses_sdf']
    blocks = pq.ParquetFile(args.db).iter_batches(batch_size=128, columns=cols)
    index = expected((row for block in blocks for row in block.to_pylist()), count, modes)
    with args.sdf.open('rb') as stream:
        audit(stream, index, modes)
    with args.out.open('x') as f:
        json.dump(dict(tasks=count, poses=total, db=report['sha256'], export=digest(args.sdf),
                       bytes=args.sdf.stat().st_size, proof=digest(args.proof), verifier=digest(__file__)),
                  f, indent=2)


if __name__ == '__main__':
    main()
