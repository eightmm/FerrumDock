"""Compare the experimental Rust reference probe with PyPI Vina 1.2.7.

Run in the optional chemistry environment after building --example vina127_reference.
CPU or CUDA map interpolation is explicit; this is not a throughput benchmark.
"""
import argparse
import csv
import json
import math
from pathlib import Path
import subprocess
import sys


def oracle(folder):
    import vina
    if vina.__version__ != '1.2.7':
        raise ValueError('expected Vina 1.2.7')
    box = json.loads((folder / 'box.json').read_text())
    for maps in (False, True):
        engine = vina.Vina(sf_name='vina', seed=42, cpu=1, verbosity=0, no_refine=maps)
        engine.set_receptor(str(folder / 'receptor.pdbqt'))
        engine.set_ligand_from_file(str(folder / 'ligand.pdbqt'))
        engine.compute_vina_maps(center=box['center'], box_size=box['size'], spacing=0.375)
        yield 'MapScore' if maps else 'DirectScore', engine.score()
        if not maps:
            yield 'Optimize', engine.optimize()


def check(binary, folder, device, cpp_order=False, cpp_search=False):
    args = [binary, folder]
    audit = 'cpp-search' if cpp_search else 'cpp-order' if cpp_order else None
    if audit:
        args.append('--' + audit)
    if device is not None:
        args.extend(['--check-cuda', str(device)])
    lines = subprocess.check_output(args, text=True).splitlines()
    if audit and f'numerics={audit}-audit' not in lines:
        raise ValueError('missing CPU arithmetic audit marker')
    if device is not None and not all(any(line.startswith(key) for line in lines)
                                      for key in ('cuda_map_only ', 'hybrid_hunt ')):
        raise ValueError('missing device evidence')
    for stage, reference in oracle(folder):
        line, = [line for line in lines if line.startswith(stage + ' ')]
        values = dict(token.split('=', 1) for token in line.split()[1:])
        for name, column in [('affinity', 0), ('inter', 1), ('intra', 5)]:
            actual = float(values[name])
            expected = float(reference[column])
            if not (math.isfinite(actual) and math.isfinite(expected)):
                raise ValueError('nonfinite result')
            backend = 'cpu-' + audit if audit else 'cpu'
            yield [folder.name, backend if device is None else f'cuda-map:{device}', stage,
                   name, expected, actual, actual - expected, round(actual, 3) == expected]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', type=Path, default=Path('target/release/examples/vina127_reference'))
    backend = parser.add_mutually_exclusive_group()
    backend.add_argument('--cuda-device', type=int)
    backend.add_argument('--cpp-order', action='store_true')
    backend.add_argument('--cpp-search', action='store_true')
    args = parser.parse_args()
    writer = csv.writer(sys.stdout)
    writer.writerow(['target', 'search_map', 'stage', 'term', 'vina127', 'rust', 'delta', 'equal_at_3dp'])
    failed = False
    for target in ('3ptb', '1stp', '1hsg', '10gs'):
        for row in check(args.binary, Path('fixtures/pdb_complexes') / target, args.cuda_device, args.cpp_order, args.cpp_search):
            writer.writerow(row)
            failed |= not row[-1]
    return int(failed)


if __name__ == '__main__':
    raise SystemExit(main())
