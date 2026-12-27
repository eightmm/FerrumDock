"""Offline PDBbind 2020 general PL metadata audit. Only aggregate counts leave memory.

Usage: python3 affinity_index.py INDEX_general_PL_data.2020 power_scoring/CoreSet.dat
Exact refers to the '=' operator. Eligibility checks only assay syntax, duplicate
IDs and exact CASF overlap. It does not establish independence or authorize fitting.
"""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import sys


GENERAL_SHA256 = '3d9b9f3bcf852829b727721448add7207b96906ea7268e6da19d1247da180067'
CASF_SHA256 = '16d21363f368b0d92fca3c70c35627d11efa2ed5169b7c97e21cdf9aca80d9da'
PDB_ID = re.compile(r'[0-9][a-zA-Z0-9]{3}')
MEASUREMENT = re.compile(r'(Ki|Kd|IC50)(=|[<>]=?|~)([0-9]+(?:\.[0-9]+)?)([fpnum]?M)')


def read_index(path, digest):
    data = Path(path).read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError('unrecognized index revision')
    return data.decode('ascii').splitlines()


def casf_ids(lines):
    ids = set()
    for line in lines:
        if not line.strip() or line.lstrip().startswith('#'):
            continue
        fields = line.split()
        code = fields[0].lower()
        if len(fields) != 6 or not PDB_ID.fullmatch(code) or code in ids:
            raise ValueError('invalid CASF roster')
        ids.add(code)
    if len(ids) != 285:
        raise ValueError('incomplete CASF roster')
    return ids


def classify(fields):
    if (len(fields) < 8 or not PDB_ID.fullmatch(fields[0])
            or not re.fullmatch(r'NMR|[0-9]*\.[0-9]+', fields[1])
            or not re.fullmatch(r'[0-9]{4}', fields[2])
            or not re.fullmatch(r'[0-9]+\.[0-9]+', fields[3])
            or fields[5] != '//' or not re.fullmatch(r'[a-zA-Z0-9]{4}\.pdf', fields[6])
            or not fields[7].startswith('(') or not fields[-1].endswith(')')):
        return 'malformed'
    match = MEASUREMENT.fullmatch(fields[4])
    if not match or not match[3].strip('0.'):
        return 'malformed'
    assay, operator = match[1], match[2]
    if operator == '~':
        return 'approximate'
    if operator != '=':
        return 'inequalities'
    return 'exact_' + assay


def audit(lines, excluded):
    """Partition rows by measurement, then count overlapping ID exclusions."""
    rows = [line.split() for line in lines if line.strip() and not line.lstrip().startswith('#')]
    if not rows or not excluded:
        raise ValueError('empty input')
    counts = Counter(row[0].lower() for row in rows if PDB_ID.fullmatch(row[0]))
    report = dict(rows=len(rows), exact_Ki=0, exact_Kd=0, exact_IC50=0,
                  IC50=0, inequalities=0, approximate=0, malformed=0,
                  duplicate_ids=sum(n > 1 for n in counts.values()), duplicate_rows=0,
                  casf_ids=len(excluded), casf_exact_ids_excluded=len(counts.keys() & excluded),
                  casf_rows_excluded=0,
                  eligible_Ki=0, eligible_Kd=0)
    for row in rows:
        code = row[0].lower()
        category = classify(row)
        report[category] += 1
        # IC50 includes censored and approximate readings as well as exact ones.
        if category != 'malformed' and row[4].startswith('IC50'):
            report['IC50'] += 1
        duplicate = counts[code] > 1
        overlap = code in excluded
        report['duplicate_rows'] += duplicate
        report['casf_rows_excluded'] += overlap
        if not duplicate and not overlap and category in ('exact_Ki', 'exact_Kd'):
            report['eligible_' + category.removeprefix('exact_')] += 1
    return report


def main(args):
    # Avoid echoing untrusted arguments, file paths or exception details.
    if len(args) != 2 or args[0] in ('-h', '--help'):
        print(__doc__, file=sys.stderr)
        return 0 if args in (['-h'], ['--help']) else 2
    try:
        excluded = casf_ids(read_index(args[1], CASF_SHA256))
        report = audit(read_index(args[0], GENERAL_SHA256), excluded)
    except (OSError, ValueError):
        print('Audit failed: missing, invalid or unrecognized index.', file=sys.stderr)
        return 2
    print(json.dumps(report, sort_keys=True))
    return 1 if report['malformed'] or report['duplicate_ids'] else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
