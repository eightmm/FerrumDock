"""Standalone offline OpenMM 8.6.0 histidine tautomer/protonation resolver.

Usage:
    python tools/fdprep_histidine.py receptor.pdb A:80 7.4

Calls ``openmm.app.Modeller.addHydrogens(forcefield=None, pH=..., platform=CPU)``
solely for its returned variant label (``HID``, ``HIE``, or ``HIP``) and
discards all generated coordinates.

Scope and limits:
- Requires pinned OpenMM 8.6.0 on the deterministic single-threaded CPU
  platform; no network access, no downloads, and no forcefield.
- Accepts only a single-model ASCII PDB with explicit elements, no alternate
  locations, and a target ``ATOM`` ``HIS`` residue containing the full
  imidazole ring (CG, ND1, CD2, CE1, NE2) with no ``HD1``/``HE2`` (or other
  hydrogens bonded to ND1/NE2).
- Requires an explicit standard-protein local environment. Rejects nearby
  metals (<= 3.5 A), nonstandard/HETATM residues in the local environment
  (<= 3.5 A), LINK/MODRES/cross-residue CONECT conflicts, competing H-bond
  acceptors on both ND1 and NE2, steric/hydrogen conflicts, OpenMM's silent
  ``HID`` fallback when neither ND1 nor NE2 has an H-bond acceptor at pH > 6.5,
  and any unrecognized OpenMM variant (e.g. ``None`` or ``HIN``).
- OpenMM ``Modeller.addHydrogens(forcefield=None)`` is a local geometric
  heuristic (3.5 A donor-acceptor distance, < 50 deg angle, fixed pH <= 6.5
  threshold for ``HIP``). It does not compute pKa shifts, continuum
  electrostatics, donor/acceptor chemical typing, tautomer/flip networks, or
  crystallographic symmetry mates. Review the reported state before passing it
  to ``fdprep receptor --histidine``.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
import hashlib
from importlib import metadata
import io
import json
import math
import os
from pathlib import Path
import random
import re
import socket
import sys

PINNED_OPENMM = '8.6.0'
VALID_STATES = frozenset({'HID', 'HIE', 'HIP'})
HIS_ALIASES = frozenset({'HID', 'HIE', 'HIP', 'HSD', 'HSE', 'HSP', 'HIN'})
STANDARD_AMINO = frozenset(
    'ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL'.split()
)
NONMETAL = frozenset('H C N O F P S CL BR I'.split())
RING_ATOMS = {'CG': 'C', 'ND1': 'N', 'CD2': 'C', 'CE1': 'C', 'NE2': 'N'}
RING_BONDS = (
    ('CG', 'ND1'),
    ('ND1', 'CE1'),
    ('CE1', 'NE2'),
    ('NE2', 'CD2'),
    ('CD2', 'CG'),
)
ALLOWED_HIS_HEAVY = frozenset({'N', 'CA', 'C', 'O', 'OXT', 'CB', 'CG', 'ND1', 'CD2', 'CE1', 'NE2'})
RING_H_NAMES = frozenset({'HD1', 'HE2', 'HND1', 'HNE2', 'HN1', 'HN2', '1HD', '2HE'})

HBOND_CUTOFF_ANGSTROM = 3.5
HBOND_MAX_ANGLE_DEG = 50.0
METAL_CUTOFF_ANGSTROM = 3.5
NONSTANDARD_CUTOFF_ANGSTROM = 3.5
LOCAL_CONTEXT_CUTOFF_ANGSTROM = 6.0
RING_BOND_MIN_ANGSTROM = 0.9
RING_BOND_MAX_ANGSTROM = 1.8
NH_BOND_MAX_ANGSTROM = 1.35
PROTON_CLASH_ANGSTROM = 1.2
HIP_PH_THRESHOLD = 6.5
SEED = 42

LIMITS = (
    'Local geometric heuristic only (OpenMM Modeller.addHydrogens with forcefield=None); not a pKa or electrostatic calculation.',
    'OpenMM treats any neighboring O/N atom as a potential H-bond acceptor without chemical donor/acceptor typing or flip-network optimization.',
    'At pH <= 6.5 OpenMM assigns HIP from the fixed pH threshold without local pKa estimation.',
    'Evaluates only static supplied coordinates without crystallographic symmetry mates, solvent/cofactor effects, or conformational sampling.',
    'Returned OpenMM hydrogen coordinates are discarded; only the variant label is emitted.',
)

_KEY_RE = re.compile(r'^([A-Za-z0-9]):(-?\d+)([A-Za-z]?)$')


@dataclass(frozen=True)
class AtomRecord:
    record: str
    serial: int
    name: str
    resname: str
    chain: str
    resseq: int
    icode: str
    pos: tuple[float, float, float]
    element: str

    @property
    def rkey(self) -> tuple[str, int, str]:
        return (self.chain, self.resseq, self.icode)

    @property
    def key_str(self) -> str:
        return format_rkey(self.rkey)


def format_rkey(rkey: tuple[str, int, str]) -> str:
    chain, resseq, icode = rkey
    return f'{chain}:{resseq}{icode}'


def parse_key(key: str) -> tuple[str, int, str]:
    if not isinstance(key, str):
        raise ValueError(f'invalid residue key: {key!r}')
    match = _KEY_RE.fullmatch(key)
    if not match:
        raise ValueError(f'expected residue key CHAIN:NUMBER[ICODE], got {key!r}')
    chain, num_str, icode = match.groups()
    resseq = int(num_str)
    if not -999 <= resseq <= 9999:
        raise ValueError(f'residue number out of PDB range: {key!r}')
    rkey = (chain, resseq, icode)
    if format_rkey(rkey) != key:
        raise ValueError(f'non-canonical residue key {key!r}; expected {format_rkey(rkey)!r}')
    return rkey


def validate_ph(ph: float) -> float:
    if isinstance(ph, bool) or not isinstance(ph, (int, float)):
        raise ValueError(f'invalid pH value: {ph!r}')
    value = float(ph)
    if not math.isfinite(value) or not 0.0 <= value <= 14.0:
        raise ValueError(f'pH must be finite and within [0.0, 14.0], got {ph!r}')
    return value


def check_openmm_version() -> str:
    try:
        installed = metadata.version('openmm')
    except metadata.PackageNotFoundError as exc:
        raise ValueError(f'pinned openmm {PINNED_OPENMM} is required (not installed)') from exc
    if installed != PINNED_OPENMM:
        raise ValueError(f'expected openmm {PINNED_OPENMM}, got {installed}')
    return installed


def _vec_sub(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _vec_add(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _vec_norm(v: tuple[float, float, float]) -> float:
    return math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])


def _estimate_ring_h(
    nitrogen: tuple[float, float, float],
    nbr1: tuple[float, float, float],
    nbr2: tuple[float, float, float],
) -> tuple[float, float, float]:
    delta = _vec_add(_vec_sub(nitrogen, nbr1), _vec_sub(nitrogen, nbr2))
    length = _vec_norm(delta)
    if length < 1e-6:
        raise ValueError('degenerate histidine imidazole ring geometry')
    scale = 1.0 / length
    return (nitrogen[0] + delta[0] * scale, nitrogen[1] + delta[1] * scale, nitrogen[2] + delta[2] * scale)


def _hbond_geometry(
    donor: tuple[float, float, float],
    hydrogen: tuple[float, float, float],
    acceptor: tuple[float, float, float],
) -> tuple[bool, float, float]:
    dist_da = math.dist(donor, acceptor)
    if dist_da > HBOND_CUTOFF_ANGSTROM:
        return False, dist_da, 180.0
    dh = _vec_sub(hydrogen, donor)
    ha = _vec_sub(acceptor, hydrogen)
    norm_dh = _vec_norm(dh)
    norm_ha = _vec_norm(ha)
    if norm_dh < 1e-6 or norm_ha < 1e-6:
        raise ValueError('steric overlap at estimated histidine hydrogen position')
    cos_angle = (dh[0] * ha[0] + dh[1] * ha[1] + dh[2] * ha[2]) / (norm_dh * norm_ha)
    cos_angle = max(-1.0, min(1.0, cos_angle))
    angle_deg = math.degrees(math.acos(cos_angle))
    return angle_deg < HBOND_MAX_ANGLE_DEG, dist_da, angle_deg


def _parse_pdb(source: bytes) -> tuple[
    str,
    dict[int, AtomRecord],
    dict[tuple[str, int, str], list[AtomRecord]],
    dict[tuple[str, int, str], tuple[str, str]],
    list[list[int]],
    list[tuple[tuple[str, int, str], tuple[str, int, str]]],
    set[tuple[str, int, str]],
]:
    try:
        text = source.decode('ascii')
    except UnicodeDecodeError as exc:
        raise ValueError('PDB input must be ASCII') from exc
    lines = text.splitlines()
    atoms_by_serial: dict[int, AtomRecord] = {}
    residues: dict[tuple[str, int, str], list[AtomRecord]] = defaultdict(list)
    residue_meta: dict[tuple[str, int, str], tuple[str, str]] = {}
    residue_atom_names: dict[tuple[str, int, str], set[str]] = defaultdict(set)
    conect_links: list[list[int]] = []
    link_pairs: list[tuple[tuple[str, int, str], tuple[str, int, str]]] = []
    modres_keys: set[tuple[str, int, str]] = set()

    for line in lines:
        if line.startswith(('MODEL ', 'ENDMDL')):
            raise ValueError('select a single PDB model without MODEL/ENDMDL records')
        if line.startswith('MODRES'):
            if len(line) < 23:
                raise ValueError('malformed MODRES record')
            try:
                modres_keys.add((line[16].strip(), int(line[18:22]), line[22].strip()))
            except ValueError as exc:
                raise ValueError('malformed MODRES residue identifier') from exc
            continue
        if line.startswith('LINK  '):
            if len(line.rstrip()) < 57:
                raise ValueError('malformed LINK record')
            try:
                left = (line[21].strip(), int(line[22:26]), line[26].strip())
                right = (line[51].strip(), int(line[52:56]), line[56].strip())
            except ValueError as exc:
                raise ValueError('malformed LINK residue identifier') from exc
            link_pairs.append((left, right))
            continue
        if line.startswith('CONECT'):
            raw = line.rstrip()
            try:
                ids = [int(raw[i:i + 5]) for i in range(6, len(raw), 5) if raw[i:i + 5].strip()]
            except ValueError as exc:
                raise ValueError('malformed CONECT record') from exc
            if len(ids) < 2:
                raise ValueError('malformed CONECT record')
            conect_links.append(ids)
            continue
        if not line.startswith(('ATOM  ', 'HETATM')):
            continue
        if len(line) < 78:
            raise ValueError('PDB ATOM/HETATM record missing explicit element columns (77-78)')
        record = line[:6]
        try:
            serial = int(line[6:11])
            resseq = int(line[22:26])
            pos = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
        except ValueError as exc:
            raise ValueError(f'malformed PDB numeric field in line: {line[:30]!r}') from exc
        altloc = line[16]
        name = line[12:16].strip()
        resname = line[17:20].strip()
        chain = line[21].strip()
        icode = line[26].strip()
        element = line[76:78].strip().upper()
        if (
            serial <= 0
            or serial in atoms_by_serial
            or altloc != ' '
            or not name
            or not resname
            or not element.isalpha()
            or element in ('D', 'T')
            or not all(math.isfinite(v) for v in pos)
        ):
            raise ValueError(f'ambiguous atom, isotope, altloc, element or duplicate serial: {serial}')
        atom = AtomRecord(
            record=record,
            serial=serial,
            name=name,
            resname=resname,
            chain=chain,
            resseq=resseq,
            icode=icode,
            pos=pos,
            element=element,
        )
        rkey = atom.rkey
        meta = (record, resname)
        if rkey in residue_meta and residue_meta[rkey] != meta:
            raise ValueError(f'ambiguous residue identifier {format_rkey(rkey)!r}')
        if name in residue_atom_names[rkey]:
            raise ValueError(f'duplicate atom name {name!r} in residue {format_rkey(rkey)!r}')
        residue_meta[rkey] = meta
        residue_atom_names[rkey].add(name)
        atoms_by_serial[serial] = atom
        residues[rkey].append(atom)

    for ids in conect_links:
        if any(i not in atoms_by_serial for i in ids):
            raise ValueError('unresolved CONECT serial')

    return text, atoms_by_serial, residues, residue_meta, conect_links, link_pairs, modres_keys


def analyze_histidine(source: bytes, key: str, ph: float) -> dict:
    """Validate input PDB, target HIS, and explicit local environment without running OpenMM."""
    target_rkey = parse_key(key)
    ph_value = validate_ph(ph)
    text, atoms_by_serial, residues, residue_meta, conect_links, link_pairs, modres_keys = _parse_pdb(source)

    if target_rkey not in residues:
        raise ValueError(f'target residue {key} not found in PDB')
    if target_rkey in modres_keys:
        raise ValueError(f'target residue {key} is marked nonstandard in MODRES')
    for left, right in link_pairs:
        if target_rkey in (left, right):
            raise ValueError(f'target residue {key} participates in LINK record')
    for ids in conect_links:
        linked_rkeys = {atoms_by_serial[i].rkey for i in ids}
        if target_rkey in linked_rkeys and len(linked_rkeys) > 1:
            raise ValueError(f'target residue {key} participates in cross-residue CONECT record')

    record_type, resname = residue_meta[target_rkey]
    if record_type != 'ATOM  ':
        raise ValueError(f'target residue {key} must be an ATOM record, got {record_type.strip()}')
    if resname in HIS_ALIASES:
        raise ValueError(f'target residue {key} already specifies histidine state {resname}; expected ambiguous HIS')
    if resname != 'HIS':
        raise ValueError(f'target residue {key} is {resname}, expected ambiguous HIS')

    target_atoms = {atom.name: atom for atom in residues[target_rkey]}
    missing_ring = [name for name in RING_ATOMS if name not in target_atoms]
    if missing_ring:
        raise ValueError(f'target HIS {key} missing imidazole ring atoms: {sorted(missing_ring)}')
    for atom_name, expected_elem in RING_ATOMS.items():
        actual_elem = target_atoms[atom_name].element
        if actual_elem != expected_elem:
            raise ValueError(f'target HIS {key} atom {atom_name} has element {actual_elem}, expected {expected_elem}')
    for a_name, b_name in RING_BONDS:
        dist = math.dist(target_atoms[a_name].pos, target_atoms[b_name].pos)
        if not RING_BOND_MIN_ANGSTROM <= dist <= RING_BOND_MAX_ANGSTROM:
            raise ValueError(f'target HIS {key} distorted ring bond {a_name}-{b_name}: {dist:.3f} A')

    for atom in residues[target_rkey]:
        if atom.element != 'H' and atom.name not in ALLOWED_HIS_HEAVY:
            raise ValueError(f'target HIS {key} has nonstandard heavy atom {atom.name!r}')
        if atom.name in RING_H_NAMES:
            raise ValueError(f'target HIS {key} already has ring hydrogen {atom.name!r}')

    nd1_pos = target_atoms['ND1'].pos
    ne2_pos = target_atoms['NE2'].pos
    for atom in residues[target_rkey]:
        if atom.element == 'H':
            if math.dist(atom.pos, nd1_pos) <= NH_BOND_MAX_ANGSTROM:
                raise ValueError(f'target HIS {key} already has hydrogen {atom.name!r} bonded to ND1')
            if math.dist(atom.pos, ne2_pos) <= NH_BOND_MAX_ANGSTROM:
                raise ValueError(f'target HIS {key} already has hydrogen {atom.name!r} bonded to NE2')

    hd1_pos = _estimate_ring_h(nd1_pos, target_atoms['CG'].pos, target_atoms['CE1'].pos)
    he2_pos = _estimate_ring_h(ne2_pos, target_atoms['CE1'].pos, target_atoms['CD2'].pos)
    target_heavy = [atom for atom in residues[target_rkey] if atom.element != 'H']

    nearby_standard: set[str] = set()
    nd1_acceptors: list[dict] = []
    ne2_acceptors: list[dict] = []
    hd1_clashes: list[str] = []
    he2_clashes: list[str] = []

    for other_rkey, other_atoms in residues.items():
        if other_rkey == target_rkey:
            continue
        other_record, other_resname = residue_meta[other_rkey]
        other_key_str = format_rkey(other_rkey)
        is_standard = other_record == 'ATOM  ' and other_resname in STANDARD_AMINO
        for atom in other_atoms:
            min_heavy_dist = min(math.dist(atom.pos, t.pos) for t in target_heavy)
            if atom.element not in NONMETAL and min_heavy_dist <= METAL_CUTOFF_ANGSTROM:
                raise ValueError(
                    f'target HIS {key} is near metal {atom.element} ({other_resname} {other_key_str}) '
                    f'at {min_heavy_dist:.2f} A'
                )
            if min_heavy_dist <= NONSTANDARD_CUTOFF_ANGSTROM and not is_standard:
                raise ValueError(
                    f'nonstandard residue {other_resname} ({other_key_str}) in local environment '
                    f'of HIS {key} at {min_heavy_dist:.2f} A'
                )
            if is_standard and min_heavy_dist <= LOCAL_CONTEXT_CUTOFF_ANGSTROM:
                nearby_standard.add(other_key_str)
            # OpenMM's geometry search includes N, even peptide amide N.
            # Require independent carbonyl/carboxyl oxygen evidence, never
            # a nearby donor nitrogen or a protonated hydroxyl alone.
            if atom.element == 'O' and (atom.name == 'O' or (other_resname, atom.name) in {
                ('ASN', 'OD1'), ('GLN', 'OE1'), ('ASP', 'OD1'), ('ASP', 'OD2'),
                ('GLU', 'OE1'), ('GLU', 'OE2'),
            }):
                if any(a.element == 'H' and math.dist(a.pos, atom.pos) < 1.25
                       for a in other_atoms):
                    continue
                is_nd1, dist_nd1, angle_nd1 = _hbond_geometry(nd1_pos, hd1_pos, atom.pos)
                if is_nd1:
                    if not is_standard:
                        raise ValueError(
                            f'nonstandard H-bond partner {other_resname} ({other_key_str}) near ND1'
                        )
                    nd1_acceptors.append({
                        'residue': other_key_str,
                        'resname': other_resname,
                        'atom': atom.name,
                        'element': atom.element,
                        'distance_angstrom': round(dist_nd1, 4),
                        'angle_deg': round(angle_nd1, 2),
                    })
                is_ne2, dist_ne2, angle_ne2 = _hbond_geometry(ne2_pos, he2_pos, atom.pos)
                if is_ne2:
                    if not is_standard:
                        raise ValueError(
                            f'nonstandard H-bond partner {other_resname} ({other_key_str}) near NE2'
                        )
                    ne2_acceptors.append({
                        'residue': other_key_str,
                        'resname': other_resname,
                        'atom': atom.name,
                        'element': atom.element,
                        'distance_angstrom': round(dist_ne2, 4),
                        'angle_deg': round(angle_ne2, 2),
                    })
            if atom.element == 'H':
                if math.dist(atom.pos, hd1_pos) < PROTON_CLASH_ANGSTROM:
                    hd1_clashes.append(f'{other_key_str}:{atom.name}')
                if math.dist(atom.pos, he2_pos) < PROTON_CLASH_ANGSTROM:
                    he2_clashes.append(f'{other_key_str}:{atom.name}')

    if not nearby_standard:
        raise ValueError(
            f'no explicit standard-protein local environment within {LOCAL_CONTEXT_CUTOFF_ANGSTROM:.1f} A of HIS {key}'
        )

    nd1_acceptors.sort(key=lambda item: (item['residue'], item['atom']))
    ne2_acceptors.sort(key=lambda item: (item['residue'], item['atom']))

    if ph_value > HIP_PH_THRESHOLD:
        if nd1_acceptors and ne2_acceptors:
            raise ValueError(
                f'conflicting H-bond environment for HIS {key}: both ND1 and NE2 have acceptors'
            )
        if not nd1_acceptors and not ne2_acceptors:
            raise ValueError(
                f'no explicit local H-bond acceptor for neutral HIS {key} at pH {ph_value}; '
                'refusing OpenMM silent HID fallback'
            )
        if nd1_acceptors:
            if hd1_clashes:
                raise ValueError(f'hydrogen clash conflict at ND1 of HIS {key}: {sorted(hd1_clashes)}')
            expected_state = 'HID'
            decision_basis = 'hbond_nd1'
        else:
            if he2_clashes:
                raise ValueError(f'hydrogen clash conflict at NE2 of HIS {key}: {sorted(he2_clashes)}')
            expected_state = 'HIE'
            decision_basis = 'hbond_ne2'
    else:
        if hd1_clashes or he2_clashes:
            raise ValueError(
                f'hydrogen clash conflict for HIP at HIS {key}: {sorted(hd1_clashes + he2_clashes)}'
            )
        expected_state = 'HIP'
        decision_basis = 'ph_le_6.5'

    return {
        'text': text,
        'target_rkey': target_rkey,
        'canonical_key': format_rkey(target_rkey),
        'ph': ph_value,
        'expected_state': expected_state,
        'decision_basis': decision_basis,
        'nearby_standard_residues': sorted(nearby_standard),
        'nd1_acceptors': nd1_acceptors,
        'ne2_acceptors': ne2_acceptors,
    }


def _run_openmm_variant(text: str, target_rkey: tuple[str, int, str], ph: float):
    """Run OpenMM 8.6.0 Modeller.addHydrogens(forcefield=None) on deterministic CPU and return variant only."""
    os.environ['OPENMM_CPU_THREADS'] = '1'
    from openmm import Platform
    from openmm.app import Modeller, PDBFile

    platform = Platform.getPlatformByName('CPU')
    platform.setPropertyDefaultValue('Threads', '1')
    platform.setPropertyDefaultValue('DeterministicForces', 'true')

    pdb = PDBFile(io.StringIO(text))
    residues = list(pdb.topology.residues())
    matches = [
        idx
        for idx, res in enumerate(residues)
        if (res.chain.id.strip(), int(res.id), res.insertionCode.strip()) == target_rkey
    ]
    if len(matches) != 1:
        raise ValueError(f'expected unique OpenMM residue for {format_rkey(target_rkey)}, found {len(matches)}')
    target_index = matches[0]
    if residues[target_index].name != 'HIS':
        raise ValueError(f'OpenMM residue at {format_rkey(target_rkey)} is {residues[target_index].name!r}, expected HIS')

    modeller = Modeller(pdb.topology, pdb.positions)
    rng_state = random.getstate()
    try:
        random.seed(SEED)
        actual_variants = modeller.addHydrogens(forcefield=None, pH=ph, platform=platform)
    finally:
        random.setstate(rng_state)

    if len(actual_variants) != len(residues):
        raise ValueError('OpenMM addHydrogens returned unexpected variant list length')
    # Intentionally discard modeller.positions / modeller.topology; only the variant label is used.
    return actual_variants[target_index]


def resolve_histidine(source: bytes, key: str, ph: float) -> dict:
    """Resolve an ambiguous HIS residue state via pinned OpenMM 8.6.0 Modeller.addHydrogens."""
    analysis = analyze_histidine(source, key, ph)
    openmm_version = check_openmm_version()
    variant = _run_openmm_variant(analysis['text'], analysis['target_rkey'], analysis['ph'])

    if not isinstance(variant, str) or variant not in VALID_STATES:
        raise ValueError(f'unrecognized OpenMM histidine variant for {analysis["canonical_key"]}: {variant!r}')
    if variant != analysis['expected_state']:
        raise ValueError(
            f'OpenMM variant {variant!r} disagrees with explicit local environment expectation '
            f'{analysis["expected_state"]!r} for {analysis["canonical_key"]}'
        )

    return {
        'key': analysis['canonical_key'],
        'state': variant,
        'ph': analysis['ph'],
        'decision_basis': analysis['decision_basis'],
        'source_sha256': hashlib.sha256(source).hexdigest(),
        'tools': {'openmm': openmm_version},
        'platform': 'CPU',
        'method': 'openmm.app.Modeller.addHydrogens(forcefield=None)',
        'coordinates_used': False,
        'local_environment': {
            'hbond_cutoff_angstrom': HBOND_CUTOFF_ANGSTROM,
            'hbond_max_angle_deg': HBOND_MAX_ANGLE_DEG,
            'metal_cutoff_angstrom': METAL_CUTOFF_ANGSTROM,
            'nonstandard_cutoff_angstrom': NONSTANDARD_CUTOFF_ANGSTROM,
            'context_cutoff_angstrom': LOCAL_CONTEXT_CUTOFF_ANGSTROM,
            'nearby_standard_residues': analysis['nearby_standard_residues'],
            'nd1_acceptors': analysis['nd1_acceptors'],
            'ne2_acceptors': analysis['ne2_acceptors'],
        },
        'limits': list(LIMITS),
    }


def _disable_network() -> None:
    def offline(*args, **kwargs):
        raise RuntimeError('network access disabled for histidine resolution')

    socket.socket.connect = offline


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog='fdprep_histidine.py',
        description='Standalone offline OpenMM 8.6.0 histidine variant resolver (variant label only).',
    )
    parser.add_argument('pdb', type=Path, help='single-model receptor PDB file')
    parser.add_argument('key', help='target ambiguous HIS residue key (e.g. A:80 or A:80A)')
    parser.add_argument('ph', type=float, help='pH in [0.0, 14.0] (e.g. 7.4)')
    args = parser.parse_args(argv)
    _disable_network()
    try:
        result = resolve_histidine(args.pdb.read_bytes(), args.key, args.ph)
    except Exception as exc:
        print(f'fdprep_histidine: {exc}', file=sys.stderr)
        return 1
    print(json.dumps(result, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
