"""Audit raw PB2 starts and receptor composition, not docking results."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from freeze_sources import digest_file, parse_roster
from clean_cohort import ROSTER
import prepare_posebusters_v2 as prep

SOURCE_SHA256 = '8ff74780ed7f05a2cead087381e46bd3559dbb4e76381e59b8b455d4a1496e38'


def audit(root):
    src = root / 'source'
    manifest = src / 'source.json'
    roster = src / 'roster.txt'
    if digest_file(manifest, 'sha256') != SOURCE_SHA256 or digest_file(roster, 'sha256') != ROSTER:
        raise ValueError('not the PB2-308-v1 source snapshot')
    rows = json.loads(manifest.read_text())['targets']
    if [r['target_id'] for r in rows] != parse_roster(roster.read_bytes()):
        raise ValueError('unexpected roster')
    prep.pi.load_backend()
    for row in rows:
        paths = {}
        for role, info in row['files'].items():
            path = src / info['path']
            if path.resolve() != path.absolute() or path.stat().st_nlink != 1 or digest_file(path, 'sha256') != info['sha256']:
                raise ValueError(f'changed or linked source: {path}')
            paths[role] = path
        lines = paths['receptor'].read_text().splitlines()
        atoms = [l for l in lines if l.startswith(('ATOM  ', 'HETATM'))]
        heterogens = sorted({l[17:20].strip() for l in atoms if l.startswith('HETATM')})
        elements = Counter(l[76:78].strip() for l in atoms)
        status, reason, count = 'matched', '', None
        try:
            start = prep._parse_single_sdf(paths['start'], 'start')
            ref = prep._parse_single_sdf(paths['reference'], 'reference')
            mapping, _, _ = prep._match_start_to_ref_heavy(start, ref)
            count = len(mapping)
        except ValueError as exc:
            status, reason = 'review', str(exc)
        yield dict(target_id=row['target_id'], start_reference_identity=status,
                   mapped_heavy_atoms=count, identity_diagnostic=reason,
                   receptor_records=len(atoms), altloc_records=sum(l[16] != ' ' for l in atoms),
                   receptor_elements=json.dumps(elements, sort_keys=True), heterogens=' '.join(heterogens))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    root = parser.parse_args().root.resolve()
    results = list(audit(root))
    (root / 'audit').mkdir(exist_ok=True)
    with (root / 'audit' / 'source_checks.csv').open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    print(len(results), Counter(x['start_reference_identity'] for x in results))
