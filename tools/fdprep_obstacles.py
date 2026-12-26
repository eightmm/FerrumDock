"""Experimental observed-site geometry for an explicitly paired CPU docking job.

Only the native restraint path evaluates and differentiates the objective. The
partial typed receptor stays private: it is not a complete docking input.
"""
from pathlib import Path
import json
import math
import re
import subprocess
import tempfile

import meeko_offline as pi
from fdprep_policy import filter_pdb, link_sites, NONMETAL

# Candidate elements for geometric exclusion only. These are NOT XS types.
ELEMENTS = frozenset('B C N O F Si P S Cl Fe Co Ni Cu Zn Se Br Mo I Xe'.split())
AD_ELEMENTS = {'A': 'C', 'NA': 'N', 'OA': 'O', 'SA': 'S'}
SCALE = 0.75
STIFFNESS = 10.0


def partition(data, names):
    if not names or len(set(names)) != len(names) or any(not re.fullmatch('[A-Z0-9]{1,3}', n) for n in names):
        raise ValueError('expected unique obstacle residue names')
    typed, sites = filter_pdb(data, 'custom', obstacles=names)
    rows = {int(l[6:11]): l for l in pi.pdbqt_atoms(data.decode('ascii'))}
    atoms = []
    for site in sites:
        for rec in site['atoms']:
            symbol = rec['element'].title()
            if symbol == 'H':
                continue
            if symbol not in ELEMENTS:
                raise ValueError(f'unsupported geometry element {symbol} at {site["residue"]}')
            line = rows[rec['serial']]
            if not 0 < float(line[54:60]) <= 1:
                raise ValueError('invalid or zero obstacle heavy-atom occupancy')
            if rec['formal_charge'] and not re.fullmatch('[1-9][+-]', rec['formal_charge']):
                raise ValueError('invalid source formal charge')
            atoms.append(dict(serial=rec['serial'], element=symbol, point=pi.xyz(line)))
    if not atoms or len({a['point'] for a in atoms}) != len(atoms):
        raise ValueError('empty or coincident obstacle sites')
    return typed, sites, atoms


def check_header(sites, atoms, header):
    """A stripped receptor can lack LINK records to the removed ligand."""
    if not header:
        raise ValueError('all obstacle sites require --geometry-header')
    entry, digest, path = header
    with Path(path).open('rb') as stream:
        raw = stream.read(2_000_001)
    if len(raw) > 2_000_000:
        raise ValueError('oversized geometry header')
    if not re.fullmatch('[A-Z0-9]{4}', entry) or pi.sha256(raw) != digest:
        raise ValueError('geometry header identity or digest mismatch')
    lines = raw.decode('ascii').splitlines()
    if not lines or not lines[0].startswith('HEADER') or any(
            l.startswith(('ATOM  ', 'HETATM', 'MODEL ', 'ANISOU', 'HEADER')) for l in lines[1:]):
        raise ValueError('expected a coordinate-free PDB header')
    if lines[0][62:66] != entry:
        raise ValueError('wrong PDB entry in geometry header')
    expected = {(s['name'], s['residue']): len(s['serials']) for s in sites}
    found = {}
    for line in lines:
        if line.startswith('REMARK 610'):
            # PDB REMARK 610 has a five-column sequence field, HET only four.
            residue = line[19:20] + line[20:25].strip().rjust(4) + line[25:26].ljust(1)
            if (line[15:18].strip(), residue) in expected:
                raise ValueError('incomplete obstacle site listed under REMARK 610')
        if line.startswith('HET   '):
            site = (line[7:10].strip(), line[12:18])
            if site in expected:
                if site in found:
                    raise ValueError('duplicate geometry HET record')
                found[site] = int(line[20:25])
        if line.startswith('LINK'):
            ends = link_sites(line)
            if any(s['residue'] in ends for s in sites):
                raise ValueError('LINK to geometry site requires a separate bonded or coordination model')
    if found != expected:
        raise ValueError('geometry HET identities or atom counts differ from source')
    return dict(entry=entry, sha256=digest)


def windows(atoms, ligand_text, radii):
    ligand = {}
    for line in pi.pdbqt_atoms(ligand_text):
        ad = line[77:].strip()
        if ad in ('H', 'HD'):
            continue
        element = AD_ELEMENTS.get(ad, ad)
        serial = int(line[6:11])
        if element not in radii or serial in ligand or serial <= 0:
            raise ValueError(f'unsupported or ambiguous ligand site {serial} ({ad})')
        ligand[serial] = element
    if not 0 < len(ligand) * len(atoms) <= 4096:
        raise ValueError('geometry requires 1..4096 heavy pairs; no truncation')
    restraints = []
    for atom in atoms:
        for serial, element in ligand.items():
            lower = SCALE * (radii[element] + radii[atom['element']])
            restraints.append(dict(ligand_serial=serial, point=atom['point'], lower_angstrom=lower,
                                   upper_angstrom=1e6, force_constant=STIFFNESS))
    encoded = json.dumps(dict(schema='fd-restraints-v1', restraints=restraints),
                         separators=(',', ':'), allow_nan=False).encode()
    if len(encoded) > 1 << 20:
        raise ValueError('geometry exceeds native restraint size limit')
    return encoded, ligand


def verify_models(text, encoded, ligand, count):
    """Audit the rounded export independently of the native unrounded check."""
    restraints = json.loads(encoded)['restraints']
    margins, positions = [], None
    for line in text.splitlines():
        if line.startswith('MODEL '):
            if positions is not None or int(line[6:]) != len(margins) + 1:
                raise ValueError('unexpected geometry model order')
            positions = {}
        elif line.startswith(('ATOM  ', 'HETATM')):
            ad = line[77:].strip()
            if ad in ('H', 'HD'):
                continue
            serial = int(line[6:11])
            if (positions is None or serial in positions or ligand.get(serial) != AD_ELEMENTS.get(ad, ad)
                    or not all(map(math.isfinite, pi.xyz(line)))):
                raise ValueError('geometry output atom mismatch')
            positions[serial] = pi.xyz(line)
        elif line.startswith('ENDMDL'):
            if positions is None or positions.keys() != ligand.keys():
                raise ValueError('incomplete geometry model')
            margin = min(math.dist(positions[r['ligand_serial']], r['point']) - r['lower_angstrom']
                         for r in restraints)
            # x/y/z are rounded to 0.001 Å in PDBQT. This bound is for the
            # exported coordinates only; native FP64 checks remain mandatory.
            if margin < -math.sqrt(3) * 0.0005 - 1e-10:
                raise ValueError('geometry exclusion violated in exported pose')
            margins.append(margin)
            positions = None
    if positions is not None or not margins or len(margins) != count:
        raise ValueError('geometry model count mismatch')
    return margins


def dock_with_obstacles(args, binary, stage, receptor, ligand):
    if set(args.obstacle).intersection(args.keep + args.remove):
        raise ValueError('obstacle names must not also be kept or removed')
    if args.kdo_links or args.snn_links:
        raise ValueError('source-specific assignments require an unpartitioned receptor')
    data = args.source.read_bytes()
    typed, sites, atoms = partition(data, args.obstacle)
    header = check_header(sites, atoms, args.geometry_header)
    sdf, box = args.ligand_sdf.read_bytes(), args.box_json.read_bytes()
    table = pi.Chem.GetPeriodicTable()
    radii = {e: table.GetRvdw(table.GetAtomicNumber(e)) for e in sorted(ELEMENTS)}
    if not all(math.isfinite(r) and 0 < r <= 3 for r in radii.values()):
        raise ValueError('unsupported RDKit geometry radius')
    with tempfile.TemporaryDirectory(dir=stage.parent) as tmp:
        base = Path(tmp)
        rec = receptor(typed, base, args)
        lig = ligand(sdf, 'sdf', base, 'ligand')
        # Repair ran without the obstacles. Reject new heavy contacts rather
        # than accepting a modeled residue through a fixed component.
        observed = set(rec['retained_heavy_serial_map'].values())
        for line in pi.pdbqt_atoms((base / 'receptor.pdbqt').read_text()):
            if int(line[6:11]) in observed or line[77:].strip() in ('H', 'HD'):
                continue
            for atom in atoms:
                limit = 2.5 if atom['element'].upper() in NONMETAL else 3.5
                if math.dist(pi.xyz(line), atom['point']) <= limit:
                    raise ValueError('modeled atom contacts geometry component')
        encoded, ligand_sites = windows(atoms, (base / 'ligand.pdbqt').read_text(), radii)
        (stage / 'restraints.json').write_bytes(encoded)
        (stage / 'source.pdb').write_bytes(data)
        (stage / 'box.json').write_bytes(box)
        cmd = [binary, 'dock', '--backend', 'cpu', '--scoring', 'vina', '--optimizer', 'opt00',
               '--receptor', base / 'receptor.fdmol', '--ligand', base / 'ligand.fdmol',
               '--box-json', stage / 'box.json', '--out-dir', stage / 'poses',
               '--restraints-json', stage / 'restraints.json', '--require-restraints',
               '--refine-direct', 'minimize', '--seed', str(args.seed), '--num-modes', '9',
               '--exhaustiveness', str(args.exhaustiveness), '--mc-steps', str(args.mc_steps),
               '--local-evals', str(args.local_evals)]
        proc = subprocess.run(cmd, text=True, capture_output=True)
        if proc.returncode:
            raise ValueError(f'geometry dock failed ({proc.returncode}): {proc.stderr[-600:]}')
    manifest = json.loads((stage / 'poses/manifest.json').read_text())
    cfg = manifest['configuration']
    if (cfg.get('require_restraints') is not True or cfg.get('restraints_sha256') != pi.sha256(encoded)
            or cfg.get('restraint_count') != len(ligand_sites) * len(atoms)):
        raise ValueError('native geometry restraint receipt mismatch')
    margins = verify_models((stage / 'poses/poses.pdbqt').read_text(), encoded, ligand_sites,
                            manifest['effort']['num_modes_written'])
    return dict(schema='fdprep-geometry-v1', source_sha256=pi.sha256(data), ligand_sha256=pi.sha256(sdf),
                exported_minimum_margin_A=margins, geometry_header=header,
                box_sha256=pi.sha256(box), typed_subset=rec, ligand=lig, obstacle_sites=sites,
                geometry_atoms=atoms, ligand_elements=ligand_sites, radii_A=radii,
                radius_source='RDKit GetRvdw', scale=SCALE, force_constant=STIFFNESS,
                restraints_sha256=pi.sha256(encoded), pair_count=cfg['restraint_count'],
                scope='Observed heavy sites only. No metal chemistry or missing-atom inference. '
                      'Direct scores exclude obstacles; only the search and final distance filter include them.')
