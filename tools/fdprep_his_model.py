"""Opt-in PB2 histidine hypotheses. Preserve annotations separately from model charges."""
import copy
import math
from pathlib import Path

import meeko_offline as pi
from fdprep_histidine import _estimate_ring_h, PROTON_CLASH_ANGSTROM

# Only these reviewed input/header pairs. No reference ligand or docking result.
CASES = {
    '6YSP': ('1b3e6e3c066955ed4a03fb9750560e0da393eaf3fc3a20866141063e7996cead',
             '6ce5c0509e96b85fa6e60a4f68a1db4d0397d0694aa61e01110e2288f5e79764', 'A:80', 12),
    '7Q25': ('0c03d9fdf9820824e2c60f3c98ed9d8c02e71e99ed3af32b2987c414d909c77b',
             '595e880b5f772167e749eb5a08196bb261d960ff5c8c976632829afda23de09a', 'A:388', 38),
}
POLICY = 'pb2-observed-ring-h-v1'


def _terminal_template():
    # NHIP, not internal HIP. The two possible resonance forms have identical
    # proton connectivity; use the one matching the source charge location.
    tpl = copy.deepcopy(pi.ResidueChemTemplates.create_from_defaults().residue_templates['NHIP'])
    nd, ne = (tpl.atom_names.index(n) for n in ('ND1', 'NE2'))
    [mol] = [m for m in pi.Chem.ResonanceMolSupplier(tpl.mol)
             if m.GetAtomWithIdx(nd).GetFormalCharge() == 1 and m.GetAtomWithIdx(ne).GetFormalCharge() == 0]
    pi.Chem.SanitizeMol(mol)
    if pi.Chem.GetFormalCharge(mol) != 2:
        raise ValueError('unexpected NHIP template charge')
    tpl.check(mol, tpl.link_labels, tpl.atom_names)
    tpl.mol = mol
    return tpl


def _rings(data):
    rings = {}
    for l in pi.pdbqt_atoms(data.decode('ascii')):
        if l[17:20] != 'HIS':
            continue
        k = f'{l[21]}:{int(l[22:26])}'
        atoms = rings.setdefault(k, {})
        name = l[12:16].strip()
        if name in atoms or l[16] != ' ' or l[26] != ' ':
            raise ValueError(f'ambiguous HIS {k}')
        atoms[name] = l
    return rings


def prepare(data, working, flag, variants, templates):
    entry, header = flag
    if entry not in CASES:
        raise ValueError('unreviewed HIS model entry')
    src, digest, unresolved, count = CASES[entry]
    with Path(header).open('rb') as fp:
        raw = fp.read(2_000_001)
    if pi.sha256(data) != src or pi.sha256(raw) != digest:
        raise ValueError('HIS model requires exact reviewed source and header')
    original, modeled = _rings(data), _rings(working)
    if original.keys() != modeled.keys() or len(original) != count or unresolved not in original:
        raise ValueError('changed HIS site inventory')
    sites = {}
    for key, atoms in original.items():
        current = modeled[key]
        names = {'ND1', 'NE2', 'HD1', 'HE2'}
        if (key in variants or not {'ND1', 'NE2'} <= atoms.keys() or
                atoms.keys() & names != current.keys() & names or
                any(pi.xyz(atoms[n]) != pi.xyz(current[n]) or atoms[n][78:80] != current[n][78:80]
                    for n in names & atoms.keys()) or atoms['ND1'][78:80] != '1+' or atoms['NE2'][78:80].strip()):
            raise ValueError(f'HIS source conflict at {key}')
        hydrogens = sorted({'HD1', 'HE2'} & atoms.keys())
        if key == unresolved and not hydrogens:
            if entry == '6YSP':
                state = 'NHIP_ND1'
                templates[state] = _terminal_template()
                basis = 'terminal charged hypothesis; both ring protons modeled'
            else:
                state = 'HIE'
                basis = 'HE2 hypothesis; alternate HD1 clashes with observed HIS A365 HD1'
        elif len(hydrogens) == 1 and key != unresolved:
            state = 'HID' if hydrogens == ['HD1'] else 'HIE'
            basis = 'observed single ring proton'
        else:
            raise ValueError(f'unreviewed HIS proton pattern at {key}')
        variants[key] = state
        sites[key] = dict(template=state, source_ND1='1+', source_NE2='', observed=hydrogens, basis=basis)
    if entry == '6YSP':
        # With no observed HZ Meeko otherwise selects neutral LYN despite NZ 1+.
        lys = {l[12:16].strip(): l for l in pi.pdbqt_atoms(data.decode('ascii'))
               if l[17:27] == 'LYS C 343 '}
        if ('C:343' in variants or lys.get('NZ', '')[78:80] != '1+'
                or any(name.startswith('HZ') for name in lys)):
            raise ValueError('unexpected C343 lysine evidence')
        variants['C:343'] = 'LYS'
    if entry == '7Q25':
        ring = original[unresolved]
        hypothetical = _estimate_ring_h(*(pi.xyz(ring[n]) for n in ('ND1', 'CG', 'CE1')))
        clash = math.dist(hypothetical, pi.xyz(original['A:365']['HD1']))
        if clash >= PROTON_CLASH_ANGSTROM:
            raise ValueError('expected A388 HD1 conflict not reproduced')
        sites[unresolved]['alternate_HD1_to_A365_HD1_A'] = clash
    return dict(policy=POLICY, entry=entry, header_sha256=digest, source_sha256=src, sites=sites,
                scope='Experimental microstate; model charges differ from source. Not a pH assignment.')


def validate(data, model, serials, metadata, parents, text, applied):
    source = _rings(data)
    out = {int(l[6:11]): l for l in pi.pdbqt_atoms(text)}
    changed = 0
    for key, site in model['sites'].items():
        state = site['template']
        if applied.get(key) != state:
            raise ValueError(f'HIS template mismatch at {key}')
        ring = source[key]
        site['export'] = {}
        for name, hydrogen in [('ND1', 'HD1'), ('NE2', 'HE2')]:
            s = serials[int(ring[name][6:11])]
            q = metadata[s][0]
            expected = state == 'NHIP_ND1' or (state == 'HID') == (name == 'ND1')
            children = [k for k, v in parents.items() if v == s]
            if (q != int(state == 'NHIP_ND1' and name == 'ND1') or len(children) != int(expected)
                    or out[s][77:].strip() != ('N' if expected else 'NA')):
                raise ValueError(f'HIS exported charge, type or hydrogen mismatch at {key} {name}')
            record = dict(serial=s, formal_charge=q, children=children)
            site['export'][name] = record
            if not children:
                continue
            h = out[children[0]]
            if (h[77:].strip() != 'HD' or h[12:16].strip() != hydrogen
                    or not .8 < math.dist(pi.xyz(h), pi.xyz(out[s])) < 1.2):
                raise ValueError(f'HIS polar H mismatch at {key} {name}')
            if hydrogen in ring:
                if pi.xyz(h) != pi.xyz(ring[hydrogen]):
                    raise ValueError(f'observed HIS H moved at {key}')
            else:
                others = [l for l in pi.pdbqt_atoms(data.decode('ascii')) if l[21:27] != ring[name][21:27]]
                for l in others:
                    cutoff = 1.2 if l[76:78].strip() == 'H' else 1.6
                    if math.dist(pi.xyz(h), pi.xyz(l)) < cutoff:
                        raise ValueError(f'added ring H conflict at {key} {hydrogen}')
                record['modeled_H'] = hydrogen
        changed += int(site['export']['ND1']['formal_charge'] != 1)
    if model['entry'] == '6YSP':
        nz = serials[13698]
        hz = [s for s, p in parents.items() if p == nz]
        if (applied.get('C:343') != 'LYS' or metadata[nz][0] != 1 or len(hz) != 3 or
                any(out[s][77:].strip() != 'HD' or not .8 < math.dist(pi.xyz(out[nz]), pi.xyz(out[s])) < 1.2
                    for s in hz)):
            raise ValueError('C343 lysine charge or hydrogen mismatch')
        model['lysine'] = dict(site='C:343', source_NZ='1+', template='LYS', NZ=nz, modeled_H=hz)
    if model['entry'] == '7Q25':
        for chain, zinc in [('A', 19831), ('B', 19933)]:
            zn = serials[zinc]
            if metadata[zn][0] != 2 or out[zn][77:].strip() != 'Zn':
                raise ValueError('coordinating zinc identity mismatch')
            for num in (361, 365):
                site = model['sites'][f'{chain}:{num}']
                donor = site['export']['NE2']
                distance = math.dist(pi.xyz(out[donor['serial']]), pi.xyz(out[zn]))
                if donor['children'] or not 1.9 < distance < 2.2:
                    raise ValueError('unexpected Zn-coordinating HIS donor')
                donor.update(zinc_serial=zn, zinc_distance_A=distance)
    model['charge_disagreements'] = changed
