"""Score staged_search --redeploy outputs; one subprocess shares all four policies."""
import argparse
import csv
import hashlib
import math
from pathlib import Path
import subprocess
import time

import run_external_panel as panel

ARMS = ('continue', 'warm', 'protected', 'random')


def score(text, heavy, ref, permutations):
    lines = iter(text.splitlines())
    rows = []
    for arm in ARMS:
        label, name, replaced, calls, proposals, init, failed, truncated, converged, event, modes = next(lines).split()
        if label != 'arm' or name != arm or not 0 <= int(modes) <= 9:
            raise ValueError('unexpected policy or mode count')
        if int(init) + int(proposals) != int(failed) + int(truncated) + int(converged):
            raise ValueError('solve accounting mismatch')
        if not 0 <= int(replaced) <= 32 or not 0 < int(calls) <= 128*(int(init)+int(proposals)):
            raise ValueError('invalid work')
        direct, sym, records = [], [], []
        for _ in range(int(modes)):
            record = next(lines)
            records.append(record)
            tag, slot, objective, *values = record.split()
            if tag != 'mode' or not 0 <= int(slot) < 256 or not math.isfinite(float(objective)):
                raise ValueError('invalid mode')
            coords = {int(values[j]): tuple(map(float, values[j+1:j+4])) for j in range(0, len(values), 4)}
            if len(values) != 4*len(heavy) or sorted(coords) != heavy or not all(
                    math.isfinite(x) for xyz in coords.values() for x in xyz):
                raise ValueError('invalid coordinates')

            def distance(perm):
                return math.sqrt(sum(math.dist(ref[h], coords[heavy[j]])**2 for h,j in zip(heavy, perm, strict=True))/len(heavy))

            direct.append(distance(range(len(heavy))))
            sym.append(min(map(distance, permutations)))
        rows.append(dict(arm=arm, replaced=int(replaced), evaluations=int(calls), proposals=int(proposals),
                         init=int(init), failed=int(failed), truncated=int(truncated), converged=int(converged),
                         kernel_ms=float(event), modes=len(sym), pose_hash=hashlib.sha256('\n'.join(records).encode()).hexdigest(),
                         hit1=int(bool(sym) and sym[0]<=2), hit9=int(any(x<=2 for x in sym)),
                         direct1=int(bool(direct) and direct[0]<=2), direct9=int(any(x<=2 for x in direct))))
    if list(lines) or rows[2]['replaced'] != rows[3]['replaced']:
        raise ValueError('unmatched replacement counts')
    if not rows[2]['replaced'] and len({r['pose_hash'] for r in rows[1:]}) != 1:
        raise ValueError('no-op replacement changed the bank')
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('panel','binary','out'):
        parser.add_argument('--'+flag, type=Path, required=True)
    parser.add_argument('--seeds', type=int, nargs='+', default=[42,43])
    args = parser.parse_args()
    cases = sorted(p.parent for p in args.panel.glob('*/ligand.fdmol'))
    if not cases or len(set(args.seeds)) != len(args.seeds):
        parser.error('empty cohort or repeated seeds')
    args.out.mkdir(parents=True)
    with (args.out/'results.csv').open('x', newline='') as f:
        writer = None
        for case in cases:
            _,_,_,heavy,ref = panel.ce.load_case(case)
            sym,method = panel.rdkit_symmetry_permutations(case,heavy,ref)
            if method != 'rdkit_chiral_substruct':
                raise ValueError(method)
            for seed in args.seeds:
                start = time.monotonic()
                run = subprocess.run([args.binary,'--redeploy',case,str(seed)], timeout=120, text=True, capture_output=True)
                wall = time.monotonic()-start
                if run.returncode:
                    raise RuntimeError(f'{case} seed {seed}: {run.stderr}')
                (args.out/f'{case.name}-{seed}.txt').write_text(run.stdout)
                for result in score(run.stdout,heavy,ref,sym):
                    row = dict(target=case.name,seed=seed,shared_wall=wall,**result)
                    if writer is None:
                        writer = csv.DictWriter(f,row.keys())
                        writer.writeheader()
                    writer.writerow(row)
                f.flush()


if __name__ == '__main__':
    main()
