"""Create or verify the source-only PB2-308 v1 snapshot. No pilot imports."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

from freeze_sources import ARCHIVE_URL, ROSTER_URL, ROLES, digest_file, index_archive, parse_roster

ARCHIVE = '495a8f432ee5612c0dfa3cc582829f112bfca3c29dddc2db2c3a8dc7609e721c'
ROSTER = 'a69a7b6b9a5a52531933078ef983e6c069e3a987a1d7a733bd7d72cbe1793de6'


def snapshot(source, dest, create=False):
    archive = source / 'posebusters_paper_data.zip'
    roster = (source / 'posebusters_pdb_ccd_ids.txt').read_bytes()
    if hashlib.sha256(roster).hexdigest() != ROSTER or digest_file(archive, 'sha256') != ARCHIVE:
        raise ValueError('unrecognized PB2 archive or roster')
    ids = parse_roster(roster)
    if dest.is_symlink():
        raise ValueError('snapshot cannot be a link')
    if create:
        dest.mkdir(parents=True, exist_ok=False)
    expected = set()

    def store(relative, data):
        path = dest / relative
        expected.add(path)
        if create:
            path.parent.mkdir(exist_ok=True, parents=True)
            with path.open('xb') as f:
                f.write(data)
        if path.is_symlink() or path.stat().st_nlink != 1 or path.read_bytes() != data:
            raise ValueError(f'source differs or is shared: {relative}')

    with ZipFile(archive) as z:
        rows = index_archive(z, ids, set())
        for row in rows:
            tid = row['target_id']
            del row['exact_pdb_overlap']  # no development panel used in this snapshot
            if row['missing_roles']:
                raise ValueError(f'incomplete official source: {tid}')
            for role, info in row['files'].items():
                group = 'inputs' if role in ('receptor', 'start') else 'references'
                info['path'] = f'{group}/{tid}/{tid}{ROLES[role]}'
                store(info['path'], z.read(info['member']))
    store('roster.txt', roster)
    manifest = dict(schema='pb2-308-v1-source-only', license='CC-BY-4.0',
                    citation='https://doi.org/10.1039/D3SC04185A', archive_url=ARCHIVE_URL,
                    archive_sha256=ARCHIVE, roster_url=ROSTER_URL, roster_sha256=ROSTER,
                    seeds=list(range(42, 47)), targets=rows)
    store('source.json', (json.dumps(manifest, indent=2, sort_keys=True)+'\n').encode())
    paths = list(dest.rglob('*'))
    if any(p.is_symlink() for p in paths) or {p for p in paths if not p.is_dir()} != expected:
        raise ValueError('foreign files or links in source snapshot')
    print(len(rows), 'source targets;', len(expected)-2, 'members;', digest_file(dest/'source.json', 'sha256'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['create', 'verify'])
    parser.add_argument('source', type=Path)
    parser.add_argument('dest', type=Path)
    args = parser.parse_args()
    snapshot(args.source, args.dest, args.action == 'create')
