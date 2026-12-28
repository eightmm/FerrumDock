"""Rigid receptor graph export shared by fdprep and the PB2 benchmark."""
from collections import Counter
import math

import meeko_offline as pi


def _contact_hint(text):
    """Diagnose two ambiguous contacts on parse failure, never infer a bond."""
    partners = {('LYS', 'NZ'): ('ASP', 'OD2'), ('CYS', 'SG'): ('BME', 'S2')}
    sites, edges, links, hydrogens = {}, set(), set(), {}
    for line in text.splitlines():
        if line.startswith(('ATOM  ', 'HETATM')):
            key = (line[17:20], line[12:16].strip())
            if key in partners or key in partners.values():
                sites.setdefault(key, []).append(line)
            elif key in (('CYS', 'HG'), ('BME', 'HS2')):
                hydrogens[line[17:27]] = f'{key[1]} occupancy={line[54:60].strip()}'
        elif line.startswith('CONECT'):
            for i in range(11, len(line), 5):
                if line[i:i+5].strip():
                    edges.add(frozenset((line[6:11], line[i:i+5])))
        elif line.startswith('LINK  '):
            links.add(frozenset((line[12:27], line[42:57].ljust(15))))
    for key, other in partners.items():
        if len(sites.get(key, ())) * len(sites.get(other, ())) > 100_000:
            continue  # Bound the optional diagnostic on unusually large structures.
        for a in sites.get(key, ()):
            for b in sites.get(other, ()):
                if (frozenset((a[6:11], b[6:11])) in edges
                        or frozenset((a[12:27], b[12:27])) in links):
                    continue
                d = math.dist(pi.xyz(a), pi.xyz(b))
                if d < (1.8 if key[0] == 'LYS' else 2.4):
                    extra = ', '.join(hydrogens[l[17:27]] for l in (a, b) if l[17:27] in hydrogens)
                    return (f'short contact {a[12:27].strip()} / {b[12:27].strip()} {d:.3f} A; '
                            f'no LINK/CONECT for this pair in parser input; '
                            + (extra + '; ' if extra else '') + 'review original connectivity; ')
    return ''


def check_atom_types(monomers):
    for key, monomer in monomers.items():
        for index, atom in enumerate(monomer.molsetup.atoms):
            if not atom.is_ignore and atom.atom_type is None:
                raise ValueError(f'untyped Meeko receptor atom {key}:{monomer.input_resname} '
                                 f'setup_index={index} atomic_number={atom.atomic_num}')


def convert(data, *, audit=None, rigid_macrocycles=True, variants=None, extra_templates=None, scoped_padders=None,
            casf_graph=None, casf_edges=None):
    """Strict unless a benchmark explicitly supplies an omission auditor."""
    text = data.decode('ascii')
    heavy = [line for line in text.splitlines() if line.startswith(('ATOM  ', 'HETATM'))
             and line[76:78].strip() not in ('H', 'D')]
    if not heavy:
        raise ValueError('empty receptor heavy atoms')
    templates = pi.ResidueChemTemplates.create_from_defaults()
    for label, padder in (scoped_padders or {}).items():
        if label in templates.padders:
            raise ValueError(f'cannot replace stock padder: {label}')
        templates.padders[label] = padder
    for name, template in (extra_templates or {}).items():
        if name in templates.residue_templates or name in templates.ambiguous:
            raise ValueError(f'reserved Meeko template name: {name}')
        templates.residue_templates[name] = template
    try:
        prep = pi.MoleculePreparation(rigid_macrocycles=rigid_macrocycles)
        if casf_graph and casf_graph['policy']=='casf-topology-v1':
            from fdprep_casf_graph import polymer_from_graph
            polymer = polymer_from_graph(heavy,casf_edges,templates,prep)
        else:
            polymer = pi.Polymer.from_pdb_string(
                text, templates, prep, allow_bad_res=audit is not None, set_template=variants,
                bonds_to_delete=[casf_graph['residues']] if casf_graph else None)
    except Exception as exc:
        msg = ' '.join(str(exc).split())
        hint = ''
        if 'tied for fewest missing and excess H' not in msg:
            try:
                hint = _contact_hint(text)
            except ValueError:
                pass  # Malformed coordinates must not mask the original Meeko error.
        raise ValueError(f'meeko receptor parse failed: {hint}{msg or type(exc).__name__}') from exc
    monomers = polymer.get_valid_monomers()
    omitted = []
    if audit is not None:
        heavy, omitted = audit(heavy, monomers, templates)
    elif len(monomers) != len(polymer.monomers):
        bad = [f'{k}:{m.input_resname}' for k, m in polymer.monomers.items() if k not in monomers]
        raise ValueError(f'meeko rejected receptor residues: {bad[:5]}')
    check_atom_types(monomers)
    try:
        output, flexible = pi.PDBQTWriterLegacy.write_from_polymer(polymer)
    except Exception as exc:
        raise ValueError(f'meeko write_from_polymer failed: {exc}') from exc
    if flexible:
        raise ValueError('unexpected flexible residues in rigid receptor')
    written = pi.pdbqt_atoms(output)
    out_heavy = [line for line in written if line[77:].strip() not in ('H', 'HD')]
    if Counter(map(pi.xyz, heavy)) != Counter(map(pi.xyz, out_heavy)):
        raise ValueError('retained receptor heavy coordinates differ from source')

    chem = pi.Chem
    offsets, mol = {}, chem.Mol()
    for key, monomer in monomers.items():
        offsets[key] = mol.GetNumAtoms()
        mol = chem.CombineMols(mol, monomer.rdkit_mol)
    editable = chem.RWMol(mol)
    links = 0
    for (first, second), pairs in polymer.bonds.items():
        if audit is not None and (first not in monomers or second not in monomers):
            continue
        for raw_a, raw_b in pairs:
            a = monomers[first].mapidx_from_raw[raw_a]
            b = monomers[second].mapidx_from_raw[raw_b]
            editable.AddBond(offsets[first] + a, offsets[second] + b, chem.BondType.SINGLE)
            links += 1
    serial_of = {}
    for key, monomer in monomers.items():
        for index, atom in enumerate(monomer.molsetup.atoms):
            if atom.is_ignore:
                continue
            local = monomer.molsetup_mapidx[index]
            count = len(serial_of) + 1
            if count > len(written):
                raise ValueError(f'missing receptor atom at {key} serial {count}')
            line = written[count - 1]
            pos = monomer.rdkit_mol.GetConformer().GetAtomPosition(local)
            sym = monomer.rdkit_mol.GetAtomWithIdx(local).GetAtomicNum()
            if int(line[6:11]) != count or sym != atom.atomic_num or math.dist(pi.xyz(line), tuple(pos)) > 2e-3:
                raise ValueError(f'receptor atom mapping failed at {key} serial {count}')
            serial_of[offsets[key] + local] = count
    if len(serial_of) != len(written):
        raise ValueError('receptor atom count mismatch')
    bonds, parents = pi.graph_from(editable, serial_of)
    metadata = {serial: (editable.GetAtomWithIdx(i).GetFormalCharge(), editable.GetAtomWithIdx(i).GetIsotope())
                for i, serial in serial_of.items()}
    info = dict(residues=len(monomers), heavy_atoms=len(out_heavy),
                inter_residue_bonds=links, omitted_residues=omitted)
    if variants is not None:
        info['templates'] = {k: m.residue_template_key for k, m in monomers.items()}
        if any(info['templates'].get(k) != v for k, v in variants.items()):
            raise ValueError('requested residue template not applied')
    return output, bonds, parents, metadata, info
