"""Compare two explicit binaries under the same multi-receptor overlap policy."""
import argparse
import json
from pathlib import Path

from compare_overlap import compare, inspect, require, sha
from overlap_pairs import validate_receipt


def compare_builds(root, binaries, reader, size):
    hashes = {key: sha(path) for key, path in binaries.items()}
    require(set(hashes) == {'base', 'candidate'} and len(set(hashes.values())) == 2,
            'two distinct builds required')
    results = {}
    expected = None
    for key in ('base', 'candidate'):
        folder = root/key
        identity, signatures, measures = inspect(folder, reader, size, True)
        require(identity['binary'] == hashes[key] and identity['multi'], 'wrong executable or policy')
        proof = json.loads((root/(key+'.json')).read_text())
        effort = validate_receipt(folder, size, identity, proof)
        plan = json.loads((folder/'plan.json').read_text())
        common = (effort, plan['inputs'], plan['script'], plan['flags'], proof['verifier'])
        if expected is None:
            expected = common
        require(expected == common, 'effort, input or runner drift')
        # The executable is the sole allowed difference and both digests are
        # recorded separately. Never loosen the ordinary same-build guard.
        identity.pop('binary')
        batch = json.loads((folder/str(size)/'batch_manifest.json').read_text())
        measures['prepare_ms_total'] = batch['stage_timing_ms']['prepare_ms_total']
        results[key] = identity, signatures, measures
    result = compare(results['base'], results['candidate'])
    result['base'] = result.pop('inline')
    result['candidate'] = result.pop('overlap')
    result['builds'] = hashes
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('root', 'base', 'candidate', 'reader', 'out'):
        parser.add_argument(field, type=Path)
    parser.add_argument('size', type=int)
    args = parser.parse_args()
    report = compare_builds(args.root, dict(base=args.base, candidate=args.candidate),
                            args.reader.resolve(), args.size)
    with args.out.open('x') as stream:
        json.dump(report, stream, allow_nan=False, indent=2)
        print(file=stream)
    print(report['tasks'], report['evaluations'], report['throughput_delta_pct'])
