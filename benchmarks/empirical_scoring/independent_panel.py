#!/usr/bin/env python3
"""Preflight a fresh external roster against both exposed Panel splits and PB2-308.

Provide a JSON manifest with a nonempty external "name", "fresh": true (the
submitter's declaration), and a nonempty "targets" list. Each entry has a
PDB-derived "target_id", boolean "ligand_identity_match", and "files" with
"receptor.pdbqt" and "ligand.pdbqt" entries containing "sha256", as in Panel
v2. Files live under EXTERNAL_TARGETS/target_id/. Include every target.

Exit 0 only if the entire roster clears the strict overlap checks, 1 for a
blocked roster with a report, 2 for invalid inputs. Keep pair records private.
This checks prepared inputs only. It cannot establish blindness or quality.
"""
import argparse
import hashlib
import json
import re
from pathlib import Path

import leakage_audit as audit

PANEL = Path(__file__).resolve().parents[1] / 'panel_v2/manifest.json'
PANEL_SHA256 = '1e3efe273d3f11529335f95a720cebcac003a24024434ccb36332d29017624cb'


def unique_keys(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError(f'duplicate JSON key: {key}')
        result[key] = value
    return result


def read_manifest(path):
    data = path.read_bytes()
    return json.loads(data, object_pairs_hook=unique_keys), hashlib.sha256(data).hexdigest()


def check_ids(rows):
    ids = [row['target_id'].casefold() for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError('duplicate target ID')


def load_targets(rows, root, *, external):
    if not isinstance(rows, list) or not rows:
        raise ValueError('expected a nonempty target list')
    check_ids(rows)
    targets = []
    for row in rows:
        tid = row['target_id']
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', tid) or not audit.pdb_code(tid):
            raise ValueError(f'invalid PDB-derived target ID: {tid!r}')
        if 'pdb_id' in row and audit.pdb_code(row['pdb_id']) != audit.pdb_code(tid):
            raise ValueError(f'{tid}: conflicting PDB ID')
        match = row['ligand_identity_match'] if external else True
        if type(match) is not bool:
            raise ValueError(f'{tid}: expected boolean ligand_identity_match')
        paths = {kind: root / tid / f'{kind}.pdbqt' for kind in ('receptor', 'ligand')}
        digests = {kind: row['files'][path.name]['sha256'] for kind, path in paths.items()}
        targets.append(audit.verified_target(tid, paths, digests, match))
    return targets


def external_name(manifest):
    name = manifest.get('name')
    if not isinstance(name, str) or manifest.get('fresh') is not True:
        raise ValueError('a fresh named external roster is required')
    key = re.sub(r'[^a-z0-9]', '', name.lower())
    if not key or key in {'panel', 'panelv2', 'pb2', 'pb2308', 'posebusters', 'posebustersv2'}:
        raise ValueError('a fresh named external roster is required')
    return name.strip()


def _compare(name, external, dev, held_out, pb2):
    """Retain every comparison and require strict separation from all three rosters."""
    references = {'panel_v2_dev': dev, 'panel_v2_held_out': held_out, 'pb2_308': pb2}
    if not external or any(not rows for rows in references.values()):
        raise ValueError('empty roster')
    check_ids(external)
    check_ids(dev + held_out)
    check_ids(pb2)
    ids = sorted(row['target_id'] for row in external)
    exclusions = {tid: {} for tid in ids}
    comparisons = {}
    for label, rows in references.items():
        report = audit.audit_pair(rows, external, label)
        comparisons[label] = report
        clean = set(report['clean_strict_ids'])
        for tid in ids:
            if tid in clean:
                continue
            reasons = list(report['missing_test'].get(tid, []))
            if report['missing_train']:
                reasons.append('incomplete_reference')
            for field in ('exact_pdb_overlap', 'exact_smiles_overlap', 'same_murcko_scaffold'):
                if tid in report[field]:
                    reasons.append(field)
            if any(hit['target_id'] == tid for hit in report['seq_ratio_ge_0_30']):
                reasons.append('seq_ratio_ge_0_30')
            exclusions[tid][label] = reasons
    excluded = {tid: reasons for tid, reasons in exclusions.items() if reasons}
    # An observed overlap is a rejection even when another reference is
    # incomplete. Do not conflate lack of evidence with measured similarity.
    overlaps = {'exact_pdb_overlap', 'exact_smiles_overlap', 'same_murcko_scaffold',
                'seq_ratio_ge_0_30'}
    decisions = {}
    for tid, by_reference in exclusions.items():
        hit = any(overlaps.intersection(reasons) for reasons in by_reference.values())
        decisions[tid] = 'FAIL' if hit else 'BLOCKED' if by_reference else 'PASS'
    return {
        'schema': 'fd-independent-panel-preflight-v1',
        'name': name,
        'freshness': 'submitter declaration',
        'scope': 'prepared-input overlap only, no blind or quality claim',
        'rdkit_version': audit.rdkit.__version__ if audit.rdkit is not None else None,
        'roster_count': len(ids),
        'target_ids': ids,
        'passed': not excluded,
        'decisions': decisions,
        'exclusions': excluded,
        'comparisons': comparisons,
    }


def run(args):
    external, external_sha = read_manifest(args.external_manifest)
    name = external_name(external)
    targets = load_targets(external['targets'], args.external_targets, external=True)
    panel, panel_sha = read_manifest(PANEL)
    if panel_sha != PANEL_SHA256:
        raise ValueError('exposed Panel v2 manifest drift')
    rows = panel['targets'].values()
    dev = load_targets([row for row in rows if row['split'] == 'dev'],
                       args.panel_v2_targets, external=False)
    held = load_targets([row for row in rows if row['split'] == 'held_out'],
                        args.panel_v2_targets, external=False)
    pb, pb_sha = read_manifest(args.pb2_manifest)
    report = _compare(name, targets, dev, held, audit.load_pb308(pb))
    report['manifest_sha256'] = {'external': external_sha, 'panel_v2': panel_sha, 'pb2': pb_sha}
    with args.out.open('x') as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write('\n')
    return 0 if report['passed'] else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ('external-manifest', 'external-targets', 'panel-v2-targets', 'pb2-manifest', 'out'):
        parser.add_argument('--' + option, type=Path, required=True)
    try:
        return run(parser.parse_args())
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    raise SystemExit(main())
