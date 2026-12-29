"""Prepare external inputs; the Rust docking executable never imports this code."""
import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from unittest.mock import patch

import meeko_offline as pi
from fdprep_library import build_library
from fdprep_names import normalize
from fdprep_policy import IONS, MONO, PRESETS, filter_pdb, link_sites, selection_policy
from meeko_receptor import convert


def emit(stage, name, role, text, options, parents, bonds, metadata):
    data = text.encode('ascii')
    manifest = pi.manifest_text(name, role, data, options, parents, bonds, metadata)
    (stage / f'{role}.pdbqt').write_bytes(data)
    (stage / f'{role}.fdmol').write_text(manifest)
    return dict(pdbqt_sha256=pi.sha256(data), fdmol_sha256=pi.sha256(manifest.encode()))


def ligand(data, fmt, stage, name, *, embed=False, seed=42, record=None):
    if fmt not in ('sdf', 'smi'):
        raise ValueError('expected .sdf or .smi input')
    if not 0 <= seed <= 2147483647:
        raise ValueError('seed must be in 0..2147483647')
    mol, index, count, smiles, charge = pi.ligand_from_input(data, fmt, record, embed, seed)
    axes = []
    text, bonds, parents, serials, torsions = pi.prepare_ligand(mol, rigid_macrocycles=True, axis_changes=axes)
    meta = {s: (mol.GetAtomWithIdx(i).GetFormalCharge(), mol.GetAtomWithIdx(i).GetIsotope())
            for i, s in serials.items()}
    options = f'fdprep-v1 rigid-macrocycles alkyne-single-v1 embed={int(embed)} seed={seed}'
    if not pi.Chem.GetUseLegacyStereoPerception():
        options += ' stereo=rdkit-modern'
    files = emit(stage, name, 'ligand', text, options, parents, bonds, meta)
    return dict(record=index, input_atoms=count, isomeric_smiles=smiles, formal_charge=charge,
                torsions=torsions, rdkit_index_to_serial=serials, axis_changes=axes, options=options, **files)


def _ions(data, enabled):
    if not enabled:
        return data, []
    lines = data.decode('ascii').splitlines(True)
    atoms = [line for line in lines if line.startswith(('HETATM', 'ATOM  '))]
    sites = Counter(line[21:27] for line in atoms)
    ions, embedded = [], []
    for line in atoms:
        symbol = line[76:78].strip().title()
        if not line.startswith('HETATM') or symbol not in IONS:
            continue
        if MONO.get(line[17:20].strip()) != symbol.upper() or sites[line[21:27]] != 1:
            embedded.append(f'{symbol} at {line[17:27].strip()} serial {int(line[6:11])}')
        else:
            ions.append(line)
    if embedded:
        raise ValueError('ion02 ambiguous or embedded metal; separate cofactor model required: '
                         + ', '.join(embedded[:5]))
    if not ions:
        return data, []
    ids = {int(line[6:11]) for line in ions}
    ion_sites = {line[21:27] for line in ions}
    for line in lines:
        if line.startswith('LINK  ') and ion_sites.intersection(link_sites(line)):
            raise ValueError('ion02 requires review of LINK')
        if line.startswith('CONECT') and ids.intersection(int(line[i:i+5]) for i in range(6, len(line.rstrip()), 5)
                                                         if line[i:i+5].strip()):
            raise ValueError('ion02 cannot represent bonded ions')
    # Parse fixed-width coordinates once, not twice for every ion/atom pair.
    positions = [pi.xyz(line) for line in atoms]
    ion_lines = set(ions)
    for index, line in enumerate(atoms):
        if line not in ion_lines:
            continue
        symbol = line[76:78].strip().title()
        if (line[78:80] != f'{IONS[symbol]}+'
                or any(math.dist(positions[index], other) <= 1.5
                       for j, other in enumerate(positions) if j != index)):
            raise ValueError('ambiguous ion identity, charge or contact')
    return ''.join(line for line in lines if line not in ion_lines).encode(), ions


def heavy_atom_map(source, text, metadata):
    """Reconcile typed field inputs against retained observed + modelled atoms."""
    expected = {}
    for line in source.decode('ascii').splitlines():
        if not line.startswith(('ATOM  ', 'HETATM')) or line[76:78].strip() == 'H':
            continue
        pos = pi.xyz(line)
        if pos in expected:
            raise ValueError('ambiguous coincident receptor heavy atoms')
        expected[pos] = line
    serials, unresolved = {}, []
    for atom in pi.pdbqt_atoms(text):
        ad = atom[77:].strip()
        if ad in ('H', 'HD'):
            continue
        element = {'A': 'C', 'NA': 'N', 'OA': 'O', 'SA': 'S'}.get(ad, ad)
        raw = expected.pop(pi.xyz(atom), None)
        if raw is None or raw[76:78].strip().title() != element:
            raise ValueError(f'receptor element or coordinate mismatch at {atom[6:11]}')
        old, new = int(raw[6:11]), int(atom[6:11])
        if old in serials or new not in metadata:
            raise ValueError('ambiguous receptor serial mapping')
        serials[old] = new
        if element in {'Mg', 'Mn', 'Zn', 'Ca', 'Fe', 'Ni', 'Mo', *IONS}:
            charge = raw[78:80].strip()
            if not charge:
                unresolved.append(dict(serial=old, element=element, exported_formal_charge=metadata[new][0]))
            elif not re.fullmatch('[1-9][+-]', charge) or int(charge[::-1]) != metadata[new][0]:
                raise ValueError(f'changed or invalid metal charge at serial {old}')
    if expected or len(set(serials.values())) != len(serials):
        raise ValueError('incomplete receptor heavy-atom bijection')
    return serials, unresolved


def retained_heavy_map(selected, text, serial_map):
    """Join observed atoms to the checked export even if repair renumbers atoms."""
    exported = {pi.xyz(l): (int(l[6:11]), l[77:].strip()) for l in pi.pdbqt_atoms(text)
                if l[77:].strip() not in ('H', 'HD')}
    if len(exported) != len(serial_map) or {v[0] for v in exported.values()} != set(serial_map.values()):
        raise ValueError('ambiguous heavy-atom export')
    observed = {}
    for line in selected.decode('ascii').splitlines():
        if not line.startswith(('ATOM  ', 'HETATM')) or line[76:78].strip() == 'H':
            continue
        serial, ad = exported.pop(pi.xyz(line), (None, None))
        if serial is None or line[76:78].strip().title() != {'A': 'C', 'NA': 'N', 'OA': 'O', 'SA': 'S'}.get(ad, ad):
            raise ValueError(f'selected heavy atom missing or changed: {line[6:11]}')
        observed[int(line[6:11])] = serial
    return observed


def resolve_his_tie(error, data, stage, args, variants):
    match = re.fullmatch(
        r"meeko receptor parse failed: for residue_key='([A-Za-z0-9]?:-?\d+)', "
        r"\d+ have passed: \[.*?\] and tied for fewest missing and excess H: ((?:HI[DEP] ?)+)",
        str(error))
    if not match or match[1] in variants:
        raise error
    key = match[1]
    src = stage / 'histidine-input.pdb'
    if not src.exists():
        src.write_bytes(data)
    proc = subprocess.run([args.repair_python, Path(__file__).with_name('fdprep_histidine.py'),
                           src, key, str(args.his_ph)], capture_output=True, text=True, timeout=600,
                          env={**os.environ, 'OPENMM_CPU_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'})
    if proc.returncode:
        diagnostic = (proc.stderr.strip().splitlines() or [f'exit {proc.returncode}'])[-1]
        raise ValueError(f'histidine review {key}: {diagnostic}') from error
    record = json.loads(proc.stdout)
    if (record['key'] != key or record['state'] not in match[2].split()
            or float(record['ph']) != args.his_ph):
        raise ValueError(f'OpenMM variant outside tied templates at {key}')
    record.update(tied=match[2].split(), input_sha256=pi.sha256(data))
    return record


def _his_ring(data, key):
    atoms = {}
    for line in data.decode('ascii').splitlines():
        if (line.startswith('ATOM  ') and line[17:20] == 'HIS'
                and f'{line[21].strip()}:{int(line[22:26])}{line[26].strip()}' == key):
            name = line[12:16].strip()
            if name in atoms or line[16] != ' ':
                raise ValueError(f'ambiguous histidine at {key}')
            atoms[name] = line
    return atoms


def _verify_hip(selected, working, key, serials, metadata, parents, text):
    """Check formal charges on the graph, not PDBQT partial charges."""
    original, current = (_his_ring(data, key) for data in (selected, working))
    atoms = {int(l[6:11]): l for l in pi.pdbqt_atoms(text)}
    charges = []
    for name in ('ND1', 'NE2'):
        if name not in original or name not in current:
            raise ValueError(f'HIP requires both observed ring nitrogens at {key}')
        raw, line = original[name], current[name]
        charge = raw[78:80].strip()
        serial = serials[int(raw[6:11])]
        q = metadata[serial][0]
        if (charge != line[78:80].strip() or q not in (0, 1)
                or (charge and (charge != '1+' or q != 1))):
            raise ValueError(f'HIP formal charge mismatch at {key} {name}')
        charges.append(q)
        children = [s for s, parent in parents.items() if parent == serial]
        if (len(children) != 1 or atoms[children[0]][77:].strip() != 'HD'
                or not 0.8 < math.dist(pi.xyz(raw), pi.xyz(atoms[children[0]])) < 1.2):
            raise ValueError(f'HIP polar hydrogen mismatch at {key} {name}')
    if sum(charges) != 1:
        raise ValueError(f'HIP ring charge mismatch at {key}')


def _histidine_overrides(data, assignments, variants):
    """Validate requested states against the exact atoms supplied to Meeko."""
    result = variants.copy()
    for assignment in assignments:
        key, _, state = assignment.partition('=')
        if state not in ('HID', 'HIE', 'HIP') or key in result:
            raise ValueError('expected unique --histidine CHAIN:NUMBER=HID|HIE|HIP for a generic HIS')
        atoms = _his_ring(data, key)
        charges = [atoms[n][78:80].strip() for n in ('ND1', 'NE2') if n in atoms and atoms[n][78:80].strip()]
        if (not {'ND1', 'NE2'} <= atoms.keys() or (state == 'HIE' and 'HD1' in atoms)
                or (state == 'HID' and 'HE2' in atoms)
                or (charges and (state != 'HIP' or charges != ['1+']))):
            raise ValueError(f'missing or conflicting histidine at {key}')
        result[key] = state
    return result


def receptor(data, stage, args):
    from meeko import chemtempgen
    if pi.version('gemmi') != '0.7.5':
        raise ValueError('expected gemmi 0.7.5')
    names = {l[17:20].strip() for l in data.decode('ascii').splitlines() if l.startswith(('ATOM  ', 'HETATM'))}
    if set(args.keep) - names:
        raise ValueError(f'unknown --keep residue names: {sorted(set(args.keep) - names)}')
    choices = dict(keep=args.keep, remove=args.remove, water=args.water,
                   center=args.water_center, radius=args.water_radius)
    protected_contacts = []
    pb2_models = [name for name in (
        'pb2_q27_no_boric_acid', 'pb2_his_model', 'pb2_tom_model',
        'pb2_ztl_model', 'pb2_pri_model', 'pb2_q5i_model',
        'pb2_wkl_model', 'pb2_a9h_model', 'pb2_wux_model', 'pb2_bti_model',
        'pb2_xrl_model', 'pb2_o1t_model', 'pb2_suc_model', 'pb2_b2c_no_xenon',
        'pb2_d6o_model', 'pb2_wy1_model', 'pb2_rzl_model',
        'pb2_m31_pocket', 'pb2_f4j_pocket', 'pb2_rni_free_ace', 'pb2_w06_mse', 'pb2_completion',
    ) if getattr(args, name, None)]
    if len(pb2_models) > 1:
        raise ValueError('do not combine pinned PB2 receptor models: ' + ', '.join(pb2_models))
    if bool(getattr(args, 'xrl_nonbonded_hypothesis', False)) != ('pb2_xrl_model' in pb2_models):
        raise ValueError('--pb2-xrl-model and --xrl-nonbonded-hypothesis must be used together: '
                         'this hypothesis excludes the original LYS E135 NZ–B12 E301 O5 LINK/CONECT '
                         '(11554–13512); not a source-preserving preparation')
    pocket_box = getattr(args, 'pocket_box', None)
    pocket_margin = getattr(args, 'pocket_margin', None)
    if pocket_box and pb2_models:
        raise ValueError('do not combine --pocket-box with pinned PB2 receptor models: ' + ', '.join(pb2_models))
    if pocket_margin is not None and not (
        pocket_box or getattr(args, 'pb2_m31_pocket', None) or getattr(args, 'pb2_f4j_pocket', None)
    ):
        raise ValueError('--pocket-margin requires --pocket-box, --pb2-m31-pocket, or --pb2-f4j-pocket')
    selection_input, q27, ztl, pri = data, None, None, None
    wkl, a9h, wux, bti = None, None, None, None
    xrl, o1t, suc, b2c = None, None, None, None
    d6o, wy1, rzl = None, None, None
    cropped_sel, pocket_crop, m31_pocket, f4j_pocket = None, None, None, None
    if getattr(args, 'pb2_q27_no_boric_acid', None):
        if (args.preset != 'biological' or not args.n_glycans or args.role != 'receptor'
                or any(choices.values()) or args.histidine or args.pb2_his_model):
            raise ValueError('7Q27 model requires biological receptor, --n-glycans and no selection or His overrides')
        import fdprep_q27
        selection_input, q27 = fdprep_q27.prepare(data, args.pb2_q27_no_boric_acid)
    if getattr(args, 'pb2_ztl_model', None):
        if (args.preset != 'biological' or not args.ccd or not args.ion02 or not args.linked_components
                or not args.repair_sidechains or args.role != 'receptor' or any(choices.values())
                or args.histidine or args.his_ph is not None or args.n_glycans or args.snn_links
                or args.kdo_links or args.repair_gly_end or args.repair_gly_start or args.repair_alpha
                or args.repair_carbonyl or args.free_thiol):
            raise ValueError('7ZTL model requires biological receptor, --ccd, --ion02, --linked-components, '
                             '--repair-sidechains and no selection, His or other modeling overrides')
        import fdprep_ztl
        selection_input, ztl_variants, adp_bonds, ztl = fdprep_ztl.prepare(data, args.pb2_ztl_model, args.ccd)
    if getattr(args, 'pb2_pri_model', None):
        if (args.preset != 'biological' or not args.ccd or not args.n_glycans or not args.repair_sidechains
                or args.role != 'receptor' or any(choices.values()) or args.histidine or args.his_ph is not None
                or args.linked_components or args.snn_links or args.kdo_links or args.ion02
                or args.repair_gly_end or args.repair_gly_start or args.repair_alpha
                or args.repair_carbonyl or args.free_thiol):
            raise ValueError('7PRI model requires biological receptor, --ccd, --n-glycans, '
                             '--repair-sidechains and no selection, His or other modeling overrides')
        import fdprep_pri
        pri_variants, nag_ccd, pri = fdprep_pri.prepare(data, args.pb2_pri_model, args.ccd)
    if getattr(args, 'pb2_wkl_model', None):
        if (args.preset != 'biological' or not args.ccd or args.role != 'receptor'
                or any(choices.values()) or args.histidine or args.his_ph is not None
                or args.repair_sidechains or args.linked_components or args.n_glycans
                or args.snn_links or args.kdo_links or args.ion02 or args.repair_gly_end
                or args.repair_gly_start or args.repair_alpha or args.repair_carbonyl
                or args.free_thiol):
            raise ValueError('7WKL model requires biological receptor, --ccd and no repair, selection, His or other modeling overrides')
        import fdprep_wkl
        selection_input, wkl = fdprep_wkl.prepare(data, *args.pb2_wkl_model)
    if getattr(args, 'pb2_a9h_model', None):
        if (args.preset != 'biological' or not args.repair_sidechains or args.role != 'receptor'
                or any(choices.values()) or args.histidine or args.his_ph is not None
                or args.linked_components or args.n_glycans or args.snn_links or args.kdo_links
                or args.ion02 or args.repair_gly_end or args.repair_gly_start
                or args.repair_alpha or args.repair_carbonyl or args.free_thiol):
            raise ValueError('7A9H model requires biological receptor, --repair-sidechains and no selection, His or other modeling overrides')
        import fdprep_a9h
        selection_input, a9h = fdprep_a9h.prepare(data, *args.pb2_a9h_model)
    if getattr(args, 'pb2_wux_model', None):
        if (args.preset != 'biological' or not args.ccd or not args.drop_orphan_h
                or args.ligand_name != '6OI' or not args.repair_sidechains
                or args.role != 'receptor' or any(choices.values()) or args.histidine
                or args.his_ph is not None or args.linked_components or args.n_glycans
                or args.snn_links or args.kdo_links or args.ion02 or args.repair_gly_end
                or args.repair_gly_start or args.repair_alpha or args.repair_carbonyl
                or args.free_thiol):
            raise ValueError('7WUX model requires biological receptor, --ccd, --drop-orphan-h, '
                             '--ligand-name 6OI, --repair-sidechains and no selection, His or other modeling overrides')
        import fdprep_wux
        selection_input, wux = fdprep_wux.prepare(data, *args.pb2_wux_model)
    if getattr(args, 'pb2_bti_model', None):
        if (args.preset != 'biological' or not args.ccd or not args.n_glycans
                or not args.repair_sidechains or args.role != 'receptor' or any(choices.values())
                or args.histidine or args.his_ph is not None or args.linked_components
                or args.snn_links or args.kdo_links or args.ion02 or args.repair_gly_end
                or args.repair_gly_start or args.repair_alpha or args.repair_carbonyl
                or args.free_thiol):
            raise ValueError('8BTI model requires biological receptor, --ccd, --n-glycans, '
                             '--repair-sidechains and no selection, His or other modeling overrides')
        import fdprep_bti
        selection_input, bti = fdprep_bti.prepare(data, args.pb2_bti_model)
    selected, removed = filter_pdb(selection_input, args.preset, drop_orphan_h=args.drop_orphan_h,
                                   ligand_name=args.ligand_name, protected_contacts=protected_contacts, **choices)
    policy = selection_policy(args.preset, **choices)
    his_flag = getattr(args, 'pb2_his_model', None)
    if his_flag and (args.role != 'receptor' or args.preset != 'biological' or args.histidine or args.his_ph is not None):
        raise ValueError('--pb2-his-model requires biological receptor without --histidine or --his-ph')
    gly_end = None
    normalization_input = selected
    completion = None
    if getattr(args, 'pb2_completion', None):
        if (args.preset != 'biological' or not args.ccd or any(choices.values()) or args.histidine
                or args.repair_gly_start or args.repair_gly_end or not args.repair_sidechains):
            raise ValueError('--pb2-completion requires biological preset, --ccd, --repair-sidechains and no overrides')
        import fdprep_completion
        normalization_input, completion = fdprep_completion.prepare(data, selected, *args.pb2_completion, args.ccd)
        (stage / 'source.pdb').write_bytes(data)
    if getattr(args, 'repair_gly_end', None):
        if args.repair_gly_start:
            raise ValueError('do not combine glycine boundary models')
        import fdprep_gly_end
        normalization_input, gly_end = fdprep_gly_end.prepare_branch(data, selected, args.repair_gly_end)
    tom = None
    if getattr(args, 'pb2_tom_model', None):
        if (args.preset != 'biological' or not args.ccd or selected != data or args.role != 'receptor'
                or args.histidine or args.his_ph is not None or args.repair_sidechains or args.linked_components
                or args.snn_links or args.n_glycans or args.kdo_links or any(choices.values())
                or args.repair_gly_end or args.repair_gly_start or args.repair_alpha or args.repair_carbonyl
                or args.free_thiol or args.pb2_his_model or args.ion02 or args.drop_orphan_h or args.ligand_name):
            raise ValueError('7TOM requires unmodified biological receptor, --ccd and no other modeling options')
        import fdprep_tom
        normalization_input, tom_view, tom_templates, tom_states, clusters, pairs, orders, tom = (
            fdprep_tom.prepare(data, *args.pb2_tom_model, args.ccd))
    q5i_flag = getattr(args, 'pb2_q5i_model', None)
    if q5i_flag:
        if (args.preset != 'biological' or not args.ccd or selected != data or args.role != 'receptor'
                or args.histidine or args.his_ph is not None or args.repair_sidechains or args.linked_components
                or args.snn_links or args.n_glycans or args.kdo_links or any(choices.values())
                or args.repair_gly_end or args.repair_gly_start or args.repair_alpha or args.repair_carbonyl
                or args.free_thiol or args.ion02):
            raise ValueError('7Q5I requires unmodified biological receptor, --ccd and no other modeling options')
    if getattr(args, 'pb2_xrl_model', None):
        if (args.preset != 'biological' or not args.ccd or selected != data or args.role != 'receptor'
                or args.histidine or args.his_ph is not None or args.repair_sidechains or args.linked_components
                or args.snn_links or args.n_glycans or args.kdo_links or any(choices.values())
                or args.repair_gly_end or args.repair_gly_start or args.repair_alpha or args.repair_carbonyl
                or args.free_thiol or args.ion02 or args.drop_orphan_h or args.ligand_name):
            raise ValueError('7XRL requires unmodified biological receptor, --ccd and no other modeling options')
        import fdprep_xrl
        normalization_input, xrl_view, xrl_tpls, xrl_co, xrl_co_pairs, xrl_k_ions, xrl_b12_orders, xrl = (
            fdprep_xrl.prepare(data, args.pb2_xrl_model, args.ccd))
    o1t_backbone = None
    if getattr(args, 'pb2_o1t_model', None):
        if (args.preset != 'biological' or not args.ccd or not args.repair_sidechains or not args.free_thiol
                or args.role != 'receptor' or args.histidine or args.his_ph is not None or args.linked_components
                or args.snn_links or args.n_glycans or args.kdo_links or any(choices.values())
                or args.repair_gly_end or args.repair_gly_start or args.repair_alpha or args.repair_carbonyl
                or args.ion02):
            raise ValueError('7O1T requires biological receptor, --ccd, --repair-sidechains, --free-thiol '
                             'and no selection, His or other modeling overrides')
        import fdprep_o1t
        o1t_backbone, o1t_sf4, o1t_sf4_pairs, o1t_orders, o1t = (
            fdprep_o1t.prepare_backbone(data, *args.pb2_o1t_model, args.ccd))
        normalization_input = o1t_backbone
    suc_flag = getattr(args, 'pb2_suc_model', None)
    if suc_flag:
        if (args.preset != 'biological' or not args.ccd or args.role != 'receptor'
                or args.histidine or args.his_ph is not None or args.repair_sidechains or args.linked_components
                or args.snn_links or args.n_glycans or args.kdo_links or any(choices.values())
                or args.repair_gly_end or args.repair_gly_start or args.repair_alpha or args.repair_carbonyl
                or args.free_thiol or args.ion02):
            raise ValueError('7SUC requires biological receptor, --ccd and no repair, selection, His or other modeling overrides')
    b2c_pre_repair = None
    if getattr(args, 'pb2_b2c_no_xenon', None):
        if (args.preset != 'biological' or not args.ccd or not args.repair_sidechains
                or args.role != 'receptor' or args.histidine or args.his_ph is not None or args.linked_components
                or args.snn_links or args.n_glycans or args.kdo_links or any(choices.values())
                or args.repair_gly_end or args.repair_gly_start or args.repair_alpha or args.repair_carbonyl
                or args.free_thiol or args.ion02):
            raise ValueError('7B2C requires biological receptor, --ccd, --repair-sidechains '
                             'and no selection, His or other modeling overrides')
        import fdprep_b2c
        b2c_pre_repair, b2c_usn_tpl, b2c_usn_orders, b2c_ni, b2c_ni_pairs, b2c_ion02, b2c = (
            fdprep_b2c.prepare_pre_repair(data, selected, args.pb2_b2c_no_xenon, args.ccd))
        normalization_input = b2c_pre_repair
    d6o_flag = getattr(args, 'pb2_d6o_model', None)
    if d6o_flag:
        if (args.preset != 'biological' or not args.ccd or selected != data or args.role != 'receptor'
                or args.histidine or args.his_ph is not None or args.repair_sidechains or args.linked_components
                or args.snn_links or args.n_glycans or args.kdo_links or any(choices.values())
                or args.repair_gly_end or args.repair_gly_start or args.repair_alpha or args.repair_carbonyl
                or args.free_thiol or args.ion02):
            raise ValueError('7D6O requires unmodified biological receptor, --ccd and no other modeling options')
    wy1_flag = getattr(args, 'pb2_wy1_model', None)
    if wy1_flag:
        if (args.preset != 'biological' or not args.ccd or selected != data or args.role != 'receptor'
                or args.histidine or args.his_ph is not None or args.repair_sidechains or args.linked_components
                or args.snn_links or args.n_glycans or args.kdo_links or any(choices.values())
                or args.repair_gly_end or args.repair_gly_start or args.repair_alpha or args.repair_carbonyl
                or args.free_thiol or args.ion02):
            raise ValueError('7WY1 requires unmodified biological receptor, --ccd and no other modeling options')
    rzl_flag = getattr(args, 'pb2_rzl_model', None)
    if rzl_flag:
        if (args.preset != 'biological' or not args.ccd or args.role != 'receptor'
                or args.histidine or args.his_ph is not None or args.repair_sidechains or args.linked_components
                or args.snn_links or args.n_glycans or args.kdo_links or any(choices.values())
                or args.repair_gly_end or args.repair_gly_start or args.repair_alpha or args.repair_carbonyl
                or args.free_thiol or args.ion02):
            raise ValueError('7RZL requires biological receptor, --ccd and no repair, selection, His or other modeling overrides')
    if pocket_box:
        if args.role != 'receptor' or args.repair_gly_end or args.repair_gly_start:
            raise ValueError('--pocket-box requires receptor role without glycine boundary models')
        import fdprep_pocket
        margin = fdprep_pocket.DEFAULT_MARGIN_A if pocket_margin is None else pocket_margin
        cropped_sel, pocket_crop = fdprep_pocket.crop(selected, pocket_box, margin=margin)
        normalization_input = cropped_sel
    m31_pocket_flag = getattr(args, 'pb2_m31_pocket', None)
    if m31_pocket_flag:
        if (args.preset != 'biological' or not args.ccd or selected != data or args.role != 'receptor'
                or args.histidine or args.his_ph is not None or args.repair_sidechains or args.linked_components
                or args.snn_links or args.n_glycans or args.kdo_links or any(choices.values())
                or args.repair_gly_end or args.repair_gly_start or args.repair_alpha or args.repair_carbonyl
                or args.free_thiol or args.ion02 or args.drop_orphan_h or args.ligand_name):
            raise ValueError('7M31-pocket requires unmodified biological receptor, --ccd and no other modeling options')
        import fdprep_pocket
        import fdprep_m31_pocket
        margin = fdprep_pocket.DEFAULT_MARGIN_A if pocket_margin is None else pocket_margin
        (m31_cropped, m31_view, m31_tpls, m31_vars, m31_sf4,
         m31_sf4_pairs, m31_orders, m31_pocket) = fdprep_m31_pocket.prepare(
            data, m31_pocket_flag[0], m31_pocket_flag[1], args.ccd, margin=margin)
        normalization_input = m31_cropped
    f4j_pocket_flag = getattr(args, 'pb2_f4j_pocket', None)
    if f4j_pocket_flag:
        if (args.preset != 'biological' or not args.ccd or selected != data or args.role != 'receptor'
                or args.histidine or args.his_ph is not None or args.repair_sidechains or args.linked_components
                or args.snn_links or args.n_glycans or args.kdo_links or any(choices.values())
                or args.repair_gly_end or args.repair_gly_start or args.repair_alpha or args.repair_carbonyl
                or args.free_thiol or args.ion02 or args.drop_orphan_h or args.ligand_name):
            raise ValueError('8F4J-pocket requires unmodified biological receptor, --ccd and no other modeling options')
        import fdprep_pocket
        import fdprep_f4j_pocket
        margin = fdprep_pocket.DEFAULT_MARGIN_A if pocket_margin is None else pocket_margin
        f4j_working, f4j_vars, f4j_orders, f4j_pocket = fdprep_f4j_pocket.prepare(
            data, f4j_pocket_flag[0], f4j_pocket_flag[1], args.ccd, margin=margin)
        normalization_input = f4j_working
    normalized, aliases, variants = normalize(normalization_input)
    gly_start = None
    if getattr(args, 'repair_gly_start', None):
        from fdprep_gly_start import repair as repair_gly_start
        normalized, gly_start = repair_gly_start(normalized, args.repair_gly_start)
    alpha = []
    if args.repair_alpha:
        if not args.repair_sidechains:
            raise ValueError('--repair-alpha requires --repair-sidechains')
        from fdprep_alpha import repair as repair_alpha
        normalized, alpha = repair_alpha(normalized)
    carbonyl = []
    terminal = None
    if getattr(args,'casf_terminal_oxygen',False):
        if (not args.casf_protein_mol2 or normalized!=data or not args.repair_sidechains
                or not args.repair_carbonyl):
            raise ValueError('terminal model requires pinned CASF graph and side-chain/carbonyl repair')
        import fdprep_casf_graph
        normalized, terminal = fdprep_casf_graph.terminal_oxygen(data)
        carbonyl = [terminal]
    elif args.repair_carbonyl:
        from fdprep_carbonyl import repair_missing_oxygen
        normalized, carbonyl = repair_missing_oxygen(normalized, repair_sidechains=args.repair_sidechains)
    if args.free_thiol and not args.repair_sidechains:
        raise ValueError('--free-thiol requires --repair-sidechains')
    working = normalized
    model = None
    if args.repair_sidechains:
        src, dest = stage / 'selected.pdb', stage / 'modeled.pdb'
        src.write_bytes(normalized)
        worker = [args.repair_python, Path(__file__).with_name('fdprep_model.py'), src, dest]
        if args.free_thiol:
            worker.append('--free-thiol')
        if getattr(args, 'casf_protein_mol2', None):
            worker.append('--graph-edges')
        proc = subprocess.run(worker,
                              capture_output=True, text=True, timeout=1200,
                              env={**os.environ, 'OPENMM_CPU_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'})
        if proc.returncode:
            raise ValueError('repair failed: ' + (proc.stderr.strip().splitlines() or [f'exit {proc.returncode}'])[-1])
        model = json.loads(proc.stdout)
        working = dest.read_bytes()
        if (model['source_sha256'] != pi.sha256(normalized)
                or model.get('modeled_sha256', model['source_sha256']) != pi.sha256(working)):
            raise ValueError('repair identity mismatch')
    variants = _histidine_overrides(working, args.histidine, variants)
    if ztl:
        variants.update(ztl_variants)
    if pri:
        variants.update(pri_variants)
    polymer, ions = _ions(working, args.ion02)
    if gly_end:
        polymer = fdprep_gly_end.template_view(polymer)
    used, extra_templates, plp_sites, adducts, glycans = {}, {}, [], [], []
    snn, scoped, crosslinks, csd = [], {}, [], []
    if tom:
        if working != normalization_input or variants or ions:
            raise ValueError('7TOM model input changed')
        polymer = tom_view
        variants.update(tom_states)
        extra_templates.update(tom_templates)
        used.update(fdprep_tom.CCD)
    q5i = None
    if q5i_flag:
        if working != data or variants or ions:
            raise ValueError('7Q5I model input changed')
        import fdprep_q5i
        polymer, q5i_tpls, q5i_pads, q5i_variants, bme_lines, q5i_ccds, q5i = (
            fdprep_q5i.prepare(data, *q5i_flag, args.ccd))
        variants.update(q5i_variants)
        extra_templates.update(q5i_tpls)
        scoped.update(q5i_pads)
        used.update(fdprep_q5i.CCD)
    if xrl:
        if working != normalization_input or variants or ions:
            raise ValueError('7XRL model input changed')
        polymer = xrl_view
        extra_templates.update(xrl_tpls)
        used['B12'] = fdprep_xrl.CCD['B12']
    if o1t:
        if variants or ions:
            raise ValueError('7O1T model input changed')
        polymer, o1t_tpls, o1t_vars = fdprep_o1t.prepare_view(working, o1t_sf4, o1t)
        variants.update(o1t_vars)
        extra_templates.update(o1t_tpls)
        used['SF4'] = fdprep_o1t.CCD['SF4']
        used['CPS'] = fdprep_o1t.CCD['CPS']
    if suc_flag:
        if working != selected or variants or ions:
            raise ValueError('7SUC model input changed')
        import fdprep_suc
        polymer, suc_tpls, suc_pads, suc_vars, suc_ni, suc_ni_pairs, suc_f43_orders, suc = (
            fdprep_suc.prepare(data, selected, suc_flag, args.ccd))
        variants.update(suc_vars)
        extra_templates.update(suc_tpls)
        scoped.update(suc_pads)
        used.update(fdprep_suc.CCD)
    if b2c:
        if variants or ions:
            raise ValueError('7B2C model input changed')
        polymer, b2c_tpls, b2c_pads = fdprep_b2c.prepare_view(working, b2c_usn_tpl, b2c_ni, b2c_ion02, b2c)
        extra_templates.update(b2c_tpls)
        scoped.update(b2c_pads)
        used.update(fdprep_b2c.CCD)
    if d6o_flag:
        if working != data or variants or ions:
            raise ValueError('7D6O model input changed')
        import fdprep_d6o
        (working, polymer, d6o_tpls, d6o_vars, d6o_mos, d6o_mos_pairs,
         d6o_fes, d6o_fes_pairs, d6o_orders, d6o) = fdprep_d6o.prepare(data, selected, d6o_flag, args.ccd)
        variants.update(d6o_vars)
        extra_templates.update(d6o_tpls)
        used.update(fdprep_d6o.CCD)
    if wy1_flag:
        if working != data or variants or ions:
            raise ValueError('7WY1 model input changed')
        import fdprep_wy1
        (working, polymer, wy1_tpls, wy1_vars, wy1_mo, wy1_oxo,
         wy1_pairs, wy1_orders, wy1) = fdprep_wy1.prepare(data, selected, wy1_flag, args.ccd)
        variants.update(wy1_vars)
        extra_templates.update(wy1_tpls)
        used.update(fdprep_wy1.CCD)
    if rzl_flag:
        if working != selected or variants or ions:
            raise ValueError('7RZL model input changed')
        import fdprep_rzl
        working, polymer, rzl_tpls, rzl = fdprep_rzl.prepare(data, selected, *rzl_flag, args.ccd)
        extra_templates.update(rzl_tpls)
        used.update(fdprep_rzl.CCD)
    if m31_pocket:
        if working != m31_cropped or ions:
            raise ValueError('7M31-pocket model input changed')
        polymer = m31_view
        variants = dict(m31_vars)
        extra_templates.update(m31_tpls)
        used.update(fdprep_m31_pocket.CCD)
    if f4j_pocket:
        if working != f4j_working or ions:
            raise ValueError('8F4J-pocket model input changed')
        polymer = f4j_working
        variants = dict(f4j_vars)
        used.update(fdprep_f4j_pocket.CCD)
    w06 = None
    if getattr(args, 'pb2_w06_mse', None):
        if args.preset != 'biological' or not args.ccd or args.histidine or args.his_ph is not None:
            raise ValueError('7W06 requires biological preset, --ccd and no His override')
        import fdprep_rzl, fdprep_w06
        extra_templates['MSE'], w06 = fdprep_w06.prepare(data, args.pb2_w06_mse, args.ccd)
        used['MSE'] = fdprep_rzl.CCD['MSE']
    free_ace = None
    if getattr(args, 'pb2_rni_free_ace', None):
        if args.preset != 'biological' or not args.ccd or 'XAC' in extra_templates:
            raise ValueError('7RNI free ACE requires biological preset and --ccd')
        import fdprep_free_ace
        polymer, extra_templates['XAC'], free_ace = fdprep_free_ace.assemble(
            data, polymer, args.pb2_rni_free_ace, args.ccd)
        used['ACE'] = fdprep_free_ace.CCD
    his_model = None
    if his_flag:
        import fdprep_his_model
        his_model = fdprep_his_model.prepare(data, working, his_flag, variants, extra_templates)
    if policy['version'] == 'fdprep-filter-v3' and any(
            l.startswith(b'HETATM') and l[17:20] == b'WAT' for l in polymer.splitlines()):
        # Same checked neutral water composition; retain the input residue label.
        extra_templates['WAT'] = pi.ResidueChemTemplates.create_from_defaults().residue_templates['HOH']
        aliases.append(dict(residue='WAT', template='HOH'))
    if args.snn_links:
        import fdprep_snn
        if not args.ccd:
            raise ValueError('--snn-links requires --ccd')
        polymer, templates, snn = fdprep_snn.assemble(polymer, args.ccd, args.snn_links)
        if not snn:
            raise ValueError('--snn-links supplied without SNN residues')
        extra_templates.update(templates)
        scoped.update(fdprep_snn.padders())
        used['SNN'] = fdprep_snn.PINNED_SNN_SHA256
    if pri:
        polymer, nag405_lines = fdprep_pri.strip_for_meeko(polymer)
    if args.n_glycans:
        import fdprep_glycan
        if not args.ccd:
            raise ValueError('--n-glycans requires --ccd')
        polymer, templates, glycans = fdprep_glycan.assemble_if_present(polymer, args.ccd)
        extra_templates.update(templates)
        for site in glycans:
            used.update(site['ccd'])
    kdo = None
    if args.kdo_links:
        import fdprep_kdo
        if not args.linked_components:
            raise ValueError('--kdo-links requires --linked-components')
        kdo = fdprep_kdo.assignment(args.kdo_links, data)
    if args.linked_components:
        import linked_plp
        import linked_components
        if not args.ccd:
            raise ValueError('--linked-components requires --ccd')
        records = pi.pdbqt_atoms(polymer.decode('ascii'))
        if any(l[17:20] == 'PLP' for l in records) and not any(
                l[17:20] == 'PLP' and l[12:16].strip() == 'O4A' for l in records):
            if any(l[17:20] == 'LLP' for l in records):
                raise ValueError('pre-existing LLP template conflict')
            polymer, tpl, plp_sites, plp_orders = linked_plp.assemble(polymer, args.ccd)
            extra_templates['LLP'] = tpl
            used.update(linked_plp.CCD)
        polymer, templates, adducts = linked_components.assemble(polymer, args.ccd, kdo=kdo)
        extra_templates.update(templates)
        for rec in adducts:
            name = rec['site'][:3]
            if kdo and name in fdprep_kdo.CCD:
                used[name] = fdprep_kdo.CCD[name]
            if name in linked_components.FINGERPRINTS:
                used[name] = linked_components.FINGERPRINTS[name]
            if rec['tag'] == 'XSU':
                used['FRU'] = linked_components.FINGERPRINTS['FRU']
        if 'CSD' in names:
            import fdprep_csd
            polymer, templates, csd = fdprep_csd.assemble(polymer, args.ccd)
            if not csd or templates.keys() & extra_templates.keys():
                raise ValueError('CSD site missing or template collision')
            extra_templates.update(templates)
            used.update(fdprep_csd.CCD)
        import fdprep_crosslinks
        polymer, templates, crosslinks = fdprep_crosslinks.assemble_checked(polymer, args.ccd)
        if crosslinks:
            pads = fdprep_crosslinks.padders()
            if templates.keys() & extra_templates.keys() or pads.keys() & scoped.keys():
                raise ValueError('crosslink template or padder name collision')
            extra_templates.update(templates)
            scoped.update(pads)
            for site in crosslinks:
                used.update(site['linker']['ccd'])

    def local(component, **kwargs):
        if not args.ccd or not re.fullmatch('[A-Z0-9]{1,3}', component):
            raise ValueError(f'offline CCD required for {component}')
        path = args.ccd / 'ccd' / (component + '.cif')
        if tom and component not in ('SCN', 'LPP'):
            raise ValueError('7TOM unexpected CCD request')
        entry = json.loads((args.ccd / 'ccd.json').read_text())[component]
        used[component] = pi.sha256(path.read_bytes())
        if entry['sha256'] != used[component] or entry['name'] != component:
            raise ValueError(f'CCD identity mismatch for {component}')
        return str(path)

    decisions = []
    if args.his_ph is not None and not 0 <= args.his_ph <= 14:
        raise ValueError('--his-ph must be in [0, 14]')
    casf_graph = casf_edges = None
    if getattr(args, 'casf_protein_mol2', None):
        import fdprep_casf_graph
        if (args.role!='receptor' or args.preset!='biological' or polymer!=working or (not terminal and normalized!=data)
                or ions or variants or extra_templates or scoped or args.his_ph is not None):
            raise ValueError('CASF graph requires unmodified observed biological receptor')
        casf_edges, casf_graph = fdprep_casf_graph.prepare(data, args.casf_protein_mol2.read_bytes())
        if terminal:
            casf_graph['terminal'] = terminal
            casf_edges.add(tuple(terminal['edge']))
        if working!=normalized:
            if not model or casf_graph['policy']!='casf-topology-v1':
                raise ValueError('unexpected CASF modeling')
            casf_edges = fdprep_casf_graph.extend_model(normalized,working,casf_edges,model)
            casf_graph['modeled_edges'] = len(casf_edges)-casf_graph['heavy_edges']
    with patch.object(chemtempgen, 'fetch_from_pdb', local):
        if rzl or w06:
            if w06 and (variants or scoped):
                raise ValueError('7W06 does not support other template overrides')
            text, bonds, parents, metadata = fdprep_rzl.convert_with_se(polymer, extra_templates)
            out_atoms = pi.pdbqt_atoms(text)
            info = dict(
                residues=len({l[17:27] for l in out_atoms}),
                heavy_atoms=sum(1 for l in out_atoms if l[77:].strip() not in ('H', 'HD')),
                omitted_residues=[],
            )
        else:
            while True:
                try:
                    text, bonds, parents, metadata, info = convert(polymer, variants=variants, extra_templates=extra_templates,
                                                                   scoped_padders=scoped, casf_graph=casf_graph,
                                                                   casf_edges=casf_edges)
                    break
                except ValueError as exc:
                    if args.his_ph is None or len(decisions) >= 16:
                        raise
                    decision = resolve_his_tie(exc, working, stage, args, variants)
                    variants[decision['key']] = decision['state']
                    decisions.append(decision)
    if tom:
        if used != fdprep_tom.CCD:
            raise ValueError('7TOM CCD mismatch')
        text = fdprep_tom.restore(text, bonds, metadata, clusters, pairs)
        text = fdprep_tom.resolve_hydroxyls(text, bonds, parents, tom)
        info['residues'] += 3
        info['heavy_atoms'] += len(clusters)
    if ztl:
        text = fdprep_ztl.resolve_hydroxyls(text, bonds, parents, ztl)
    if pri:
        text, bonds, parents, metadata, ah, ar = fdprep_pri.restore(
            working, text, bonds, parents, metadata, nag405_lines, nag_ccd, pri)
        info['heavy_atoms'] += ah
        info['residues'] += ar
    if q5i:
        if q5i['branch'] == 'thiol':
            text, ah, ar = fdprep_q5i.restore_thiol(
                text, bonds, parents, metadata, bme_lines, q5i_ccds, q5i)
            info['heavy_atoms'] += ah
            info['residues'] += ar
        text = fdprep_q5i.resolve_zero_occ_hydroxyls(text, bonds, parents, data, q5i)
    restored_ions = []
    if xrl:
        text, restored_ions = fdprep_xrl.restore(
            text, bonds, metadata, xrl_co, xrl_co_pairs, xrl_k_ions, fdprep_xrl._atoms(working.decode('ascii')))
        info['heavy_atoms'] += 4
        info['residues'] += 2
    if o1t:
        text = fdprep_o1t.restore(text, bonds, metadata, o1t_sf4, o1t_sf4_pairs)
        text = fdprep_o1t.resolve_hydroxyls(text, bonds, parents, o1t)
        info['heavy_atoms'] += 8
        info['residues'] += 1
    if suc:
        text = fdprep_suc.restore(
            text, bonds, metadata, suc_ni, suc_ni_pairs, fdprep_suc._atoms(selected.decode('ascii')))
        info['heavy_atoms'] += 2
    if b2c:
        text, restored_ions = fdprep_b2c.restore(
            text, bonds, metadata, b2c_ni, b2c_ni_pairs, b2c_ion02, fdprep_b2c._atoms(working.decode('ascii')))
        info['heavy_atoms'] += 24
        info['residues'] += 22
    if d6o:
        text = fdprep_d6o.restore(text, bonds, metadata, d6o_mos, d6o_mos_pairs, d6o_fes, d6o_fes_pairs)
        info['heavy_atoms'] += len(d6o_mos) + len(d6o_fes)
        info['residues'] += len(fdprep_d6o.MOS_SITES) + len(fdprep_d6o.FES_SITES)
    if wy1:
        text = fdprep_wy1.restore(
            text, bonds, metadata, wy1_mo, wy1_oxo, wy1_pairs, fdprep_wy1._atoms(working.decode('ascii')))
        info['heavy_atoms'] += len(wy1_mo) + len(wy1_oxo)
    if pocket_crop:
        text = fdprep_pocket.annotate_pdbqt(text, pocket_crop)
    if m31_pocket:
        text = fdprep_m31_pocket.restore(text, bonds, metadata, m31_sf4, m31_sf4_pairs, m31_pocket)
        info['heavy_atoms'] += len(m31_sf4)
        info['residues'] += 1
    if f4j_pocket:
        text = fdprep_f4j_pocket.finalize_pdbqt(working, text, metadata, f4j_pocket)
    info['ions'] = list(restored_ions)
    for line in ions:
        element = line[76:78].strip().title()
        q, serial = IONS[element], len(metadata) + 1
        if serial > 99999 or serial in metadata:
            raise ValueError('invalid ion serial')
        record = f'HETATM{serial:5}' + line[11:66] + f'    {q:+6.3f} {element}\n'
        if record[77:].strip() != element or float(record[70:76]) != q or pi.xyz(record) != pi.xyz(line):
            raise ValueError('ion output mismatch')
        text = text.rstrip('\n') + '\n' + record
        metadata[serial] = (q, 0)
        info['ions'].append(dict(source_serial=int(line[6:11]), serial=serial, element=element, charge=q))
    serial_map, unassigned = heavy_atom_map(working, text, metadata)
    observed_base = selected
    if xrl:
        added_xrl = {a['serial'] for a in xrl['tail_transfer']['atoms']}
        observed_base = b''.join(
            l for l in working.splitlines(True)
            if not (l.startswith((b'ATOM  ', b'HETATM')) and int(l[6:11]) in added_xrl)
        )
    elif o1t:
        cps_ids = set(o1t['excluded_detergent']['serials'])
        observed_base = b''.join(
            l for l in selected.splitlines(True)
            if not (l.startswith((b'ATOM  ', b'HETATM')) and int(l[6:11]) in cps_ids)
        )
    elif b2c:
        observed_base = b2c_pre_repair
    elif rzl:
        observed_base = working
    elif pocket_crop:
        observed_base = cropped_sel
    elif m31_pocket:
        observed_base = working
    elif f4j_pocket:
        tail_ids = {item['serial'] for item in f4j_pocket['completed_lipid_tails']}
        observed_base = b''.join(
            l for l in working.splitlines(True)
            if not (l.startswith((b'ATOM  ', b'HETATM')) and int(l[6:11]) in tail_ids)
        )
    observed = retained_heavy_map(observed_base, text, serial_map)
    if gly_start:
        nitrogen = serial_map[gly_start['serial']]
        ca = observed[gly_start['ca_serial']]
        neighbors = {b if a == nitrogen else a for a, b in bonds if nitrogen in (a, b)}
        heavy = neighbors - parents.keys()
        if heavy != {ca} or bonds.get(tuple(sorted((nitrogen, ca)))) != ('single', False):
            raise ValueError('unexpected peptide link at modeled chain-start GLY N')
        info['gly_start'] = dict(gly_start, exported_serial=nitrogen)
    if his_model:
        fdprep_his_model.validate(data, his_model, observed, metadata, parents, text, info['templates'])
        (stage / 'source.pdb').write_bytes(data)
        info['histidine_model'] = his_model
        print(f"fdprep: experimental HIS model: {his_model['charge_disagreements']} ring charges differ from source; see receipt", file=sys.stderr)
    requested = dict(a.split('=') for a in args.histidine)
    requested.update((d['key'], d['state']) for d in decisions)
    for key, state in requested.items():
        if state == 'HIP':
            _verify_hip(selected, working, key, observed, metadata, parents, text)
        else:
            ring = _his_ring(selected, key)
            if any(ring[n][78:80].strip() for n in ('ND1', 'NE2') if n in ring):
                raise ValueError(f'neutral histidine conflicts with source charge at {key}')
    if info['omitted_residues'] or len(serial_map) != info['heavy_atoms'] + len(ions):
        raise ValueError('receptor export accounting mismatch')
    if csd:
        fdprep_csd.validate(csd, serial_map, bonds, metadata, parents, pdbqt_text=text)
        for rec in csd:
            for atom, other in [('N', 'prev_c_serial'), ('C', 'next_n_serial')]:
                edge = tuple(sorted((serial_map[rec['serials'][atom]], serial_map[rec['flanks'][other]])))
                if bonds.get(edge) != ('single', False):
                    raise ValueError('CSD peptide endpoint mismatch')
    if crosslinks:
        fdprep_crosslinks.validate(crosslinks, serial_map, bonds, metadata, parents)
    if ztl:
        fdprep_ztl.validate(data, working, text, serial_map, bonds, metadata, parents, crosslinks, adp_bonds, ztl)
        (stage / 'source.pdb').write_bytes(data)
        info['ztl_model'] = ztl
        print(f"fdprep: experimental 7ZTL Vina model; GLN A335 flipped, LYS B85 NZ neutral amide, "
              f"{len(ztl['charge_differences'])} charge differences; see receipt", file=sys.stderr)
    if snn:
        fdprep_snn.validate(snn, serial_map, bonds, metadata, parents)
    completeness = None
    if gly_end:
        fdprep_gly_end.validate(working, text, serial_map, bonds, metadata, parents, gly_end)
        info['gly_end'] = gly_end
    if tom:
        fdprep_tom.validate(working, text, serial_map, bonds, metadata, parents, orders, tom)
        (stage / 'source.pdb').write_bytes(data)
        (stage / 'modeled.pdb').write_bytes(working)
        info['tom_model'] = tom
        print('fdprep: experimental 7TOM Vina model; SF4 Fe charges unknown, review coordination and charge differences', file=sys.stderr)
    if q5i:
        fdprep_q5i.validate(data, text, serial_map, bonds, metadata, parents, q5i_ccds, q5i)
        (stage / 'source.pdb').write_bytes(data)
        info['q5i_model'] = q5i
        print(f"fdprep: experimental 7Q5I ({q5i['branch']}) model; "
              f"{len(q5i['charge_differences'])} charge differences; see receipt", file=sys.stderr)
    if wkl:
        fdprep_wkl.validate(data, working, text, serial_map, bonds, metadata, parents, wkl)
        (stage / 'source.pdb').write_bytes(data)
        (stage / 'modeled.pdb').write_bytes(working)
        info['wkl_model'] = wkl
        print(f"fdprep: experimental 7WKL (donor {wkl['branch']}) model; "
              f"4 LYS A109 side-chain atoms transferred; see receipt", file=sys.stderr)
    if a9h:
        fdprep_a9h.validate(data, working, text, serial_map, bonds, metadata, parents, a9h)
        (stage / 'source.pdb').write_bytes(data)
        info['a9h_model'] = a9h
        print(f"fdprep: experimental 7A9H ({a9h['branch']}) model; "
              f"ALA B63 HA repositioned and GLY B222 N/CA added (no loop bridging); see receipt", file=sys.stderr)
    if wux:
        fdprep_wux.validate(data, selected, working, text, serial_map, bonds, metadata, parents, wux)
        (stage / 'source.pdb').write_bytes(data)
        info['wux_model'] = wux
        print(f"fdprep: experimental 7WUX ({wux['branch']}) model; "
              f"ARG A190/D180/D80 rotamers modeled; see receipt", file=sys.stderr)
    if xrl:
        fdprep_xrl.validate(working, text, serial_map, bonds, metadata, parents, xrl_b12_orders, xrl)
        (stage / 'source.pdb').write_bytes(data)
        (stage / 'modeled.pdb').write_bytes(working)
        info['xrl_model'] = xrl
        print(f"fdprep: experimental 7XRL Vina model; B12 Co under {fdprep_xrl.DOMAIN}, "
              f"{len(xrl['charge_differences'])} charge differences; see receipt", file=sys.stderr)
    if o1t:
        fdprep_o1t.validate(working, text, serial_map, bonds, metadata, parents, o1t_orders, o1t)
        (stage / 'source.pdb').write_bytes(data)
        (stage / 'modeled.pdb').write_bytes(working)
        removed.append(o1t['excluded_detergent'])
        info['o1t_model'] = o1t
        print(f"fdprep: experimental 7O1T ({o1t['branch']}) Vina model; CPS A408 excluded, "
              f"SF4 under {fdprep_o1t.DOMAIN}; see receipt", file=sys.stderr)
    if suc:
        fdprep_suc.validate(selected, text, serial_map, bonds, metadata, parents, suc_f43_orders, suc)
        (stage / 'source.pdb').write_bytes(data)
        info['suc_model'] = suc
        print(f"fdprep: experimental 7SUC Vina model; F43 Ni under {fdprep_suc.DOMAIN}, "
              f"{len(suc['charge_differences'])} charge differences; see receipt", file=sys.stderr)
    if b2c:
        fdprep_b2c.validate(working, text, serial_map, bonds, metadata, parents, b2c_usn_orders, b2c)
        (stage / 'source.pdb').write_bytes(data)
        (stage / 'modeled.pdb').write_bytes(working)
        removed.extend(b2c['excluded_xenon'] + [b2c['excluded_uwt_c301']])
        info['b2c_model'] = b2c
        print(f"fdprep: experimental 7B2C no-xenon Vina model; 14 XE + UWT C301 excluded, "
              f"USN Ni under {fdprep_b2c.DOMAIN}; see receipt", file=sys.stderr)
    if d6o:
        fdprep_d6o.validate(working, text, serial_map, bonds, metadata, parents, d6o_orders, d6o)
        (stage / 'source.pdb').write_bytes(data)
        info['d6o_model'] = d6o
        print(f"fdprep: experimental 7D6O Vina model; MOS Mo under {fdprep_d6o.DOMAIN} "
              f"(spherical Met_D approximation, no Mo-S coordination attraction); see receipt", file=sys.stderr)
    if wy1:
        fdprep_wy1.validate(working, text, serial_map, bonds, metadata, parents, wy1_orders, wy1)
        (stage / 'source.pdb').write_bytes(data)
        info['wy1_model'] = wy1
        print(f"fdprep: experimental 7WY1 Vina model; MI9 Mo under {fdprep_wy1.DOMAIN} "
              f"(spherical Met_D approximation); see receipt", file=sys.stderr)
    if rzl:
        fdprep_rzl.validate(working, text, serial_map, bonds, metadata, parents, rzl)
        (stage / 'source.pdb').write_bytes(data)
        (stage / 'modeled.pdb').write_bytes(working)
        info['rzl_model'] = rzl
        print(f"fdprep: experimental 7RZL ({rzl['branch']}) Vina model; 15 MSE Se under {fdprep_rzl.DOMAIN}, "
              f"MSE B74 occ=0.00 disclosed; see receipt", file=sys.stderr)
    if pocket_crop:
        fdprep_pocket.validate(selected, cropped_sel, text, serial_map, bonds, metadata, parents, pocket_crop)
        (stage / 'source.pdb').write_bytes(data)
        info['pocket_crop'] = pocket_crop
        info['scope'] = fdprep_pocket.SCOPE
    if m31_pocket:
        fdprep_m31_pocket.validate(data, working, text, serial_map, bonds, metadata, parents, m31_orders, m31_pocket)
        (stage / 'source.pdb').write_bytes(data)
        info['m31_pocket'] = m31_pocket
        info['pocket_crop'] = m31_pocket['pocket_crop']
        info['scope'] = fdprep_pocket.SCOPE
        print(f"fdprep: experimental 7M31 pocket-cropped Vina model (scope={fdprep_pocket.SCOPE}); "
              f"SF4 C1103 under {fdprep_m31_pocket.DOMAIN}; see receipt", file=sys.stderr)
    if f4j_pocket:
        fdprep_f4j_pocket.validate(data, working, text, serial_map, bonds, metadata, parents, f4j_orders, f4j_pocket)
        (stage / 'source.pdb').write_bytes(data)
        (stage / 'modeled.pdb').write_bytes(working)
        removed.extend(f4j_pocket['excluded_incomplete_boundary_lipids'])
        info['f4j_pocket'] = f4j_pocket
        info['pocket_crop'] = f4j_pocket['pocket_crop']
        info['scope'] = fdprep_pocket.SCOPE
        print(f"fdprep: experimental 8F4J pocket-cropped Vina model (scope={fdprep_pocket.SCOPE}); "
              f"18 tail carbons modeled, 3 boundary lipids excluded, CLA Mg under {fdprep_f4j_pocket.DOMAIN}; "
              "see receipt", file=sys.stderr)
    if (gly_start or gly_end or q27 or tom or ztl or pri or q5i or wkl or a9h or wux or bti
            or xrl or o1t or suc or b2c or d6o or wy1 or rzl or m31_pocket or f4j_pocket
            or getattr(args, 'require_complete_residues', False)):
        from fdprep_residues import reconcile
        reconcile_base = (o1t_backbone if o1t else (
            b2c_pre_repair if b2c else (
                working if (xrl or m31_pocket or f4j_pocket) else (
                    cropped_sel if pocket_crop else selected))))
        completeness = reconcile(reconcile_base, working, validated_snn=snn)
        info['residue_completeness'] = completeness
    if glycans:
        fdprep_glycan.validate(glycans, serial_map, bonds, metadata, parents)
    if pri:
        fdprep_pri.validate(data, working, text, serial_map, bonds, metadata, parents, glycans, nag_ccd, pri)
        (stage / 'source.pdb').write_bytes(data)
        info['pri_model'] = pri
        print(f"fdprep: experimental 7PRI model; ASN B203--NAG B405 restored, "
              f"{len(pri['charge_differences'])} charge differences; see receipt", file=sys.stderr)
    if bti:
        fdprep_bti.validate(data, selected, working, text, serial_map, bonds, metadata, parents, glycans, bti)
        (stage / 'source.pdb').write_bytes(data)
        info['bti_model'] = bti
        print("fdprep: experimental 8BTI model; CYS285-ALA286-PRO287 refitted and ASN A96--NAG A501 preserved; "
              "see receipt", file=sys.stderr)
    if q27:
        fdprep_q27.validate(data, q27, observed, text, metadata, parents, bonds, glycans)
        (stage / 'source.pdb').write_bytes(data)
        removed.extend(q27['excluded_boric_acid'])
        info['q27_model'] = q27
        print('fdprep: experimental 7Q27: excluded five boric acids; ASN A109 HD22 modeled as HD21 alias; '
              f"{len(q27['charge_differences'])} annotated charge differences; see receipt", file=sys.stderr)
    if plp_sites:
        linked_plp.validate(plp_sites, plp_orders, serial_map, bonds, metadata, parents)
    if adducts:
        linked_components.validate(adducts, serial_map, bonds, metadata, parents)
    if unassigned:
        print(f'fdprep: {len(unassigned)} metal atoms lack source charge; review receipt', file=sys.stderr)
    info['heavy_atoms'] += len(ions)
    info['residues'] += len(ions)
    prefix = 'pb2-308-ion02 ' if (args.ion02 or xrl or b2c) else ''
    options = (f'{prefix}fdprep-v2 preset={args.preset} repair={int(args.repair_sidechains)} '
               f'drop_orphan_h={int(args.drop_orphan_h)} carbonyl={int(args.repair_carbonyl)} '
               f'alpha={int(args.repair_alpha)} his_ph={args.his_ph} free_thiol={int(args.free_thiol)} linked={int(args.linked_components)} '
               f'n_glycans={int(args.n_glycans)} selection={policy["sha256"]}')
    if casf_graph:
        fdprep_casf_graph.validate(casf_edges, serial_map, bonds)
        info['casf_graph'] = casf_graph
        options += ' ' + casf_graph['policy'] + '=' + casf_graph['mol2_sha256']
    if policy['version'] == 'fdprep-filter-v3':
        evidence = dict(selected_sha256=pi.sha256(selected), ligand_name=args.ligand_name,
                        histidine=sorted(args.histidine), ccd=used, ion02=bool(args.ion02 or xrl or b2c))
        if pocket_crop:
            evidence['pocket_crop'] = pocket_crop
        if m31_pocket:
            evidence['m31_pocket'] = m31_pocket
            options += (f' {fdprep_pocket.options_token(m31_pocket["pocket_crop"])}'
                        f' m31_pocket={m31_pocket["policy"]} charge-domain={fdprep_m31_pocket.DOMAIN}')
        if f4j_pocket:
            evidence['f4j_pocket'] = f4j_pocket
            options += (f' {fdprep_pocket.options_token(f4j_pocket["pocket_crop"])}'
                        f' f4j_pocket={f4j_pocket["policy"]} charge-domain={fdprep_f4j_pocket.DOMAIN}')
        if tom:
            evidence['tom_model'] = tom
            options += ' charge-domain=' + fdprep_tom.DOMAIN
        if xrl:
            evidence['xrl_model'] = xrl
            options += f' xrl_model={xrl["policy"]} charge-domain={fdprep_xrl.DOMAIN}'
        if o1t:
            evidence['o1t_model'] = o1t
            options += f' o1t_model={o1t["policy"]}:{o1t["branch"]} charge-domain={fdprep_o1t.DOMAIN}'
        if suc:
            evidence['suc_model'] = suc
            options += f' suc_model={suc["policy"]} charge-domain={fdprep_suc.DOMAIN}'
        if b2c:
            evidence['b2c_model'] = b2c
            options += f' b2c_model={b2c["policy"]} charge-domain={fdprep_b2c.DOMAIN}'
        if d6o:
            evidence['d6o_model'] = d6o
            options += f' d6o_model={d6o["policy"]} charge-domain={fdprep_d6o.DOMAIN}'
        if wy1:
            evidence['wy1_model'] = wy1
            options += f' wy1_model={wy1["policy"]} charge-domain={fdprep_wy1.DOMAIN}'
        if rzl:
            evidence['rzl_model'] = rzl
            options += f' rzl_model={rzl["policy"]}:{rzl["branch"]} charge-domain={fdprep_rzl.DOMAIN}'
        if ztl:
            evidence['ztl_model'] = ztl
            options += ' ztl_model=' + ztl['policy']
        if pri:
            evidence['pri_model'] = pri
            options += ' pri_model=' + pri['policy']
        if q5i:
            evidence['q5i_model'] = q5i
            options += f' q5i_model={q5i["policy"]}:{q5i["branch"]}'
        if wkl:
            evidence['wkl_model'] = wkl
            options += f' wkl_model={wkl["policy"]}:{wkl["branch"]}'
        if a9h:
            evidence['a9h_model'] = a9h
            options += f' a9h_model={a9h["policy"]}:{a9h["branch"]}'
        if wux:
            evidence['wux_model'] = wux
            options += f' wux_model={wux["policy"]}:{wux["branch"]}'
        if bti:
            evidence['bti_model'] = bti
            options += ' bti_model=' + bti['policy']
        if completion:
            fdprep_completion.validate(completion, working, serial_map, bonds, metadata, parents, args.ccd)
            info['completion'] = evidence['completion'] = completion
            options += ' pb2-completion=' + completion['model']
        if w06:
            info['w06_model'] = evidence['w06_model'] = fdprep_w06.validate(
                working, text, serial_map, bonds, metadata, parents, w06)
            options += f' w06_model=internal-MSE-v1 charge-domain={fdprep_rzl.DOMAIN}'
        if free_ace:
            fdprep_free_ace.validate(free_ace, serial_map, bonds, metadata, parents)
            info['free_ace'] = evidence['free_ace'] = dict(
                header_sha256=fdprep_free_ace.HEADER, sites=free_ace)
            options += ' free_ace=7RNI-C2H4O'
        if q27:
            evidence['q27_model'] = q27
            options += ' q27_model=' + q27['policy']
        if his_model:
            evidence['histidine_model'] = his_model
            options += ' his_model=' + his_model['policy']
        options += ' evidence=' + pi.sha256(json.dumps(evidence, sort_keys=True).encode())
    if pocket_crop:
        options += ' ' + fdprep_pocket.options_token(pocket_crop)
    if completeness:
        options += ' residue_check=standard-heavy-v2'
    if gly_end:
        options += ' gly_end=' + pi.sha256(json.dumps(gly_end, sort_keys=True).encode())
    if gly_start:
        options += ' gly_start=' + pi.sha256(json.dumps(gly_start, sort_keys=True).encode())
    if snn:
        options += f' snn_header={snn[0]["header_sha256"]}'
    if kdo:
        options += f' kdo_assignment={kdo["sha256"]}'
    if pb2_models or pocket_box:
        import fdprep_source_delta
        delta = fdprep_source_delta.compare(data, text, bonds)
        info['raw_heavy_delta'] = delta
        if xrl:
            if delta['conect_absent_from_bonds'] != [[11554, 13512]] or delta['conect_unmapped']:
                raise ValueError('unexpected 7XRL source connectivity difference')
            options += ' xrl-nonbonded-hypothesis=11554-13512'
        if delta['conect_absent_from_bonds']:
            print('fdprep: original heavy CONECT pairs missing from exported bonds: '
                  f"{delta['conect_absent_from_bonds'][:8]}; review raw_heavy_delta", file=sys.stderr)
    files = emit(stage, 'receptor', 'receptor', text, options, parents, bonds, metadata)
    return dict(**files, **info, ccd=used, removed=removed, aliases=aliases, repair=model, options=options,
                alpha=alpha, carbonyl=carbonyl, histidine_decisions=decisions, heavy_serial_map=serial_map,
                linked_plp=plp_sites, adducts=adducts, n_glycans=glycans, snn=snn, kdo_assignment=kdo,
                crosslinks=crosslinks, csd=csd,
                unassigned_metal_charges=unassigned,
                histidine_overrides=args.histidine, keep=args.keep, remove=args.remove,
                retained_heavy_atoms=len(observed), modeled_heavy_atoms=len(serial_map) - len(observed),
                retained_heavy_serial_map=observed, protected_contacts=protected_contacts,
                gemmi=pi.version('gemmi'), selection=policy,
                ligand_name=args.ligand_name,
                selected_sha256=pi.sha256(selected), prepared_source_sha256=pi.sha256(working))


def arguments(argv):
    parser = argparse.ArgumentParser(prog='fdprep', description='Offline FerrumDock input preparation (experimental)')
    commands = parser.add_subparsers(dest='role', required=True)
    for name in ('receptor', 'ligand', 'library', 'state-library', 'aggregate', 'elements', 'geometry', 'states', 'residues'):
        cmd = commands.add_parser(name, help={
            'state-library': 'expand multi-ligand R/S, E/Z, tautomer, and 3D conformer states into a native prepared-library',
            'aggregate': 'aggregate ferrumdock screen results by parent_id and chemical state',
            'elements': 'read-only periodic inventory; not a scoring parameter assignment',
            'residues': 'audit standard ATOM residue completeness and possible peptide breaks',
            'geometry': 'experimental paired CPU dock with fixed heterogen exclusion distances',
        }.get(name, f'prepare {name}'))
        cmd.add_argument('source', type=Path)
        cmd.add_argument('-o', '--out', required=True, help='new output directory')
        if name in ('elements', 'residues'):
            continue
        if name == 'aggregate':
            cmd.add_argument('--screen-dir', required=True, type=Path,
                             help='completed ferrumdock screen output directory')
            cmd.add_argument('--binary', default=shutil.which('ferrumdock'),
                             help='native exporter (required for DOF result databases)')
            cmd.add_argument('--export-timeout', type=int, default=120,
                             help='native export timeout in seconds (default 120)')
            cmd.add_argument('--allow-failed', action='store_true',
                             help='explicitly allow failed screen tasks while retaining them in all denominators')
            continue
        cmd.add_argument('--binary', default='ferrumdock', help='native validation executable')
        if name == 'state-library':
            import fdprep_relax
            import fdprep_diversity
            fdprep_relax.add_argument(cmd)
            fdprep_diversity.add_argument(cmd)
            cmd.add_argument('--enumerate-stereo', action='store_true',
                             help='expand unassigned R/S and E/Z sites only')
            cmd.add_argument('--tautomers', action='store_true',
                             help='expand same-charge tautomers only (no pKa)')
            cmd.add_argument('--conformers', type=int, default=1,
                             help='attempts per state (1..16); with --conformer-pool, maximum exported per state')
            cmd.add_argument('--conformer-rmsd', type=float, default=0.5,
                             help='heavy-atom Kabsch RMSD deduplication threshold in A within each state (0 disables)')
            cmd.add_argument('--seed', type=int, default=42, help='base deterministic RNG seed')
            cmd.add_argument('--receptor', type=Path,
                             help='optional prepared receptor .fdmol for screen-manifest.json')
            cmd.add_argument('--box-json', type=Path,
                             help='optional search box JSON for screen-manifest.json')
            cmd.add_argument('--screen-seed', type=int,
                             help='optional fixed docking seed written into screen-manifest.json')
            continue
        if name == 'states':
            cmd.add_argument('--conformers', type=int, default=1, help='ETKDG attempts per state (1..16); replaces input coordinates')
            cmd.add_argument('--enumerate-stereo', action='store_true', help='expand unassigned sites only')
            cmd.add_argument('--tautomers', action='store_true', help='explore same-charge tautomers, not pH prediction')
            cmd.add_argument('--seed', type=int, default=42)
            continue
        if name == 'geometry':
            cmd.add_argument('--obstacle', required=True, action='append', metavar='RESNAME',
                             help='all separate HETATM sites with this name, observed heavy atoms only')
            cmd.add_argument('--geometry-header', required=True, nargs=3, metavar=('ENTRY', 'SHA256', 'PDB_HEADER'),
                             help='reviewed coordinate-free PDB header for all obstacles; linked sites rejected')
            cmd.add_argument('--ligand-sdf', required=True, type=Path)
            cmd.add_argument('--box-json', required=True, type=Path)
            cmd.add_argument('--seed', type=int, default=42)
            cmd.add_argument('--exhaustiveness', type=int, default=8)
            cmd.add_argument('--mc-steps', type=int, default=15)
            cmd.add_argument('--local-evals', type=int, default=128)
        if name in ('receptor', 'geometry'):
            cmd.add_argument('--preset', choices=PRESETS if name == 'receptor' else ('biological', 'custom'),
                             default='standard' if name == 'receptor' else 'biological')
            cmd.add_argument('--keep', action='append', default=[], metavar='RESNAME')
            cmd.add_argument('--remove', action='append', default=[], metavar='RESNAME',
                             help='custom/biological only: exclude qualified free components by residue name')
            cmd.add_argument('--water', choices=('all', 'none', 'pocket'),
                             help='custom/biological only; pocket uses the supplied oxygen-distance sphere')
            cmd.add_argument('--water-center', nargs=3, type=float, metavar=('X', 'Y', 'Z'))
            cmd.add_argument('--water-radius', type=float, metavar='ANGSTROMS')
            cmd.add_argument('--ligand-name', help='named ligand for orphan-only nonstandard ATOM sites')
            cmd.add_argument('--drop-orphan-h', action='store_true',
                             help='exclude free uncharged H-only heterogens; never intact components')
            if name == 'receptor':
                cmd.add_argument('--repair-gly-end', nargs=2, metavar=('HEADER', 'BRANCH'),
                                 help='experimental pinned 8F8E GLY1390 CGLY hypothesis, e.g. az090-pl030')
                cmd.add_argument('--repair-gly-start', nargs=2, metavar=('CHAIN:NUMBER', 'DONOR_CHAIN'),
                                 help='experimental chain-start GLY N azimuth transfer; requires local chain match')
                cmd.add_argument('--require-complete-residues', action='store_true',
                                 help='require complete standard ATOM heavy sites after repair; no missing-loop inference')
                cmd.add_argument('--pb2-tom-model', nargs=2, metavar=('HEADER', 'BRANCH'),
                                 help='pinned 7TOM Vina hypothesis, 060-300 or 300-180; no SF4 electrostatics')
                cmd.add_argument('--pb2-ztl-model', type=Path, metavar='HEADER',
                                 help='experimental pinned 7ZTL crosslink + GLN A335 flip Vina model')
                cmd.add_argument('--pb2-pri-model', type=Path, metavar='HEADER',
                                 help='experimental pinned 7PRI header-confirmed ASN B203--NAG B405 glycan model')
                cmd.add_argument('--pb2-q5i-model', nargs=2, metavar=('HEADER', 'BRANCH'),
                                 help='experimental pinned 7Q5I CYS A783--BME A905 branch (disulfide or thiol)')
                cmd.add_argument('--pb2-wkl-model', nargs=2, metavar=('HEADER', 'DONOR'),
                                 help='experimental pinned 7WKL LYS A109 chain-transfer model (donor B, C, or D)')
                cmd.add_argument('--pb2-a9h-model', nargs=2, metavar=('HEADER', 'BRANCH'),
                                 help='experimental pinned 7A9H ALA B63 HA + GLY B222 chain-break psi branch (e.g. psi-150)')
                cmd.add_argument('--pb2-wux-model', nargs=2, metavar=('HEADER', 'BRANCH'),
                                 help='experimental pinned 7WUX ARG A190/D180/D80 rotamer branch (rot1 or rot2)')
                cmd.add_argument('--pb2-bti-model', type=Path, metavar='HEADER',
                                 help='experimental pinned 8BTI CYS285-ALA286-PRO287 refit + ASN96-NAG501 model')
                cmd.add_argument('--pb2-completion', nargs=2, metavar=('MODEL', 'HEADER'),
                                 help='experimental add-only 7AFX ser00, 7XPO nad130 or 6XBO olc-forward branch')
                cmd.add_argument('--pb2-w06-mse', type=Path, metavar='HEADER',
                                 help='experimental 7W06 internal MSE with selenium preserved (Vina only)')
                cmd.add_argument('--pb2-rni-free-ace', type=Path, metavar='HEADER',
                                 help='experimental pinned 7RNI free C2H4O model (not a peptide cap)')
                cmd.add_argument('--pb2-xrl-model', type=Path, metavar='HEADER',
                                 help='experimental 7XRL B12 Co + tail + LYS refit; requires --xrl-nonbonded-hypothesis')
                cmd.add_argument('--xrl-nonbonded-hypothesis', action='store_true',
                                 help='7XRL only: explicitly model deposited NZ–O5 LINK/CONECT 11554–13512 as nonbonded')
                cmd.add_argument('--pb2-o1t-model', nargs=2, metavar=('HEADER', 'BRANCH'),
                                 help='experimental pinned 7O1T no-CHAPS SF4+FE2 Vina hypothesis (extended or ppii)')
                cmd.add_argument('--pb2-suc-model', type=Path, metavar='HEADER',
                                 help='experimental pinned 7SUC F43 Ni + 6 MCR PTMs Vina model')
                cmd.add_argument('--pb2-b2c-no-xenon', type=Path, metavar='HEADER',
                                 help='experimental pinned 7B2C no-Xe/no-incomplete-UWT USN Ni + 7 MCR PTMs Vina model')
                cmd.add_argument('--pb2-d6o-model', type=Path, metavar='HEADER',
                                 help='experimental pinned 7D6O MOS Mo + 4 FES Vina model (experimental-mo-metd-v1)')
                cmd.add_argument('--pb2-wy1-model', type=Path, metavar='HEADER',
                                 help='experimental pinned 7WY1 MI9 Mo + axial CYS Vina model (experimental-mo-metd-v1)')
                cmd.add_argument('--pb2-rzl-model', nargs=2, metavar=('HEADER', 'BRANCH'),
                                 help='experimental pinned 7RZL 15 MSE Se + CSX B177 Vina model (od-rot or lys65-rot)')
                cmd.add_argument('--pocket-box', type=Path, metavar='BOX_JSON',
                                 help='experimental pocket-cropped receptor mode (scope: pocket-cropped-v1); crops to box + margin with exact ACE/NME caps')
                cmd.add_argument('--pocket-margin', type=float, metavar='ANGSTROMS',
                                 help='pocket crop margin in Angstroms outside every box face (default 10.0, minimum 8.0)')
                cmd.add_argument('--pb2-m31-pocket', nargs=2, metavar=('HEADER', 'BOX_JSON'),
                                 help='experimental pinned 7M31_TDR pocket-cropped Vina model (scope: pocket-cropped-v1, sf4-unassigned-v1)')
                cmd.add_argument('--pb2-f4j-pocket', nargs=2, metavar=('HEADER', 'BOX_JSON'),
                                 help='experimental pinned 8F4J_PHO pocket-cropped Vina model (scope: pocket-cropped-v1, cofactor-unassigned-v1)')
                cmd.add_argument('--pb2-q27-no-boric-acid', type=Path, metavar='HEADER',
                                 help='experimental pinned 7Q27: exclude five boric acids and alias ASN A109 HD22 to HD21')
                cmd.add_argument('--pb2-his-model', nargs=2, metavar=('ENTRY', 'HEADER'),
                                 help='experimental 6YSP/7Q25 observed-H model; charges differ from source, not pH prediction')
            cmd.add_argument('--histidine', action='append', default=[], metavar='A:80=HIE')
            cmd.add_argument('--his-ph', type=float, help='OpenMM resolution of ambiguous His only; not global pKa')
            cmd.add_argument('--repair-alpha', action='store_true', help='experimental internal N/C/O-only CA fit before side-chain repair')
            if name == 'receptor':
                cmd.add_argument('--casf-terminal-oxygen',action='store_true',help='pinned 1gpk OXT-anchored O hypothesis')
            cmd.add_argument('--casf-protein-mol2', type=Path, help='pinned CASF companion heavy graph; retains source geometry defects')
            cmd.add_argument('--repair-carbonyl', action='store_true', help='eligible missing peptide oxygen only')
            cmd.add_argument('--repair-sidechains', action='store_true')
            cmd.add_argument('--kdo-links', type=Path,
                             help='experimental reviewed Cys–KDO assignment JSON bound to the input SHA-256')
            cmd.add_argument('--snn-links', nargs=3, metavar=('ENTRY', 'SHA256', 'HEADER'),
                             help='experimental internal SNN–Gly; require pinned local PDB header LINK records')
            cmd.add_argument('--n-glycans', action='store_true',
                             help='experimental explicit ASN–NAG trees with local CCD and export checks')
            cmd.add_argument('--linked-components', action='store_true',
                             help='experimental CCD-qualified component templates and free Gly/Ala')
            cmd.add_argument('--free-thiol', action='store_true', help='experimental missing Cys SG as reduced thiol')
            cmd.add_argument('--repair-python', default=sys.executable)
            cmd.add_argument('--ccd', type=Path, help='local verified ccd.json + ccd/*.cif directory')
            cmd.add_argument('--ion02', action='store_true', help='experimental: preserve isolated Na+, K+, Co2+, Cu2+, Cd2+ as Vina metal donors')
        else:
            cmd.add_argument('--embed', action='store_true', help='generate new ETKDG coordinates (required for SMILES)')
            cmd.add_argument('--seed', type=int, default=42)
            if name == 'ligand':
                cmd.add_argument('--record', type=int, help='zero-based SDF record')
                cmd.add_argument('--modern-stereo', action='store_true', help='use modern RDKit stereo perception on supplied 3D SDF; no enumeration')
    return parser.parse_args(argv)


def require_ion02(binary):
    result = subprocess.run([binary, 'atom-types'], text=True, capture_output=True, timeout=15)
    rows = set(result.stdout.splitlines())
    missing = sorted(s for s in IONS if f'{s}\telement={s}\tcategory=Metal' not in rows)
    if result.returncode or missing:
        raise ValueError('--ion02 requires a --binary with explicit metal types; '
                         f'unverified: {", ".join(missing) or "atom-types failed"}')


def run(args):
    out = pi.resolve_output_path(args.out)
    if args.role in ('elements', 'residues'):
        if args.role == 'elements':
            from fdprep_elements import inventory
            pi.load_backend()
        else:
            from fdprep_residues import inventory
        report = inventory(args.source.read_bytes())
        with tempfile.TemporaryDirectory(dir=out.parent, prefix='.fdprep-') as tmp:
            stage = Path(tmp) / 'output'
            stage.mkdir()
            (stage / (args.role + '.json')).write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
            pi.publish_directory(stage, out)
        return out
    if args.role == 'aggregate':
        from fdprep_aggregate import aggregate as aggregate_screen, write_aggregated
        report = aggregate_screen(
            args.source,
            args.screen_dir,
            allow_failed=args.allow_failed,
            binary=args.binary,
            export_timeout=args.export_timeout,
        )
        return write_aggregated(report, args.out)
    binary = shutil.which(args.binary)
    if not binary:
        raise ValueError(f'cannot find FerrumDock executable: {args.binary}')
    if args.role in ('receptor', 'geometry') and args.ion02:
        require_ion02(binary)
    pi.load_backend()
    with tempfile.TemporaryDirectory(dir=out.parent, prefix='.fdprep-') as tmp:
        stage = Path(tmp) / 'output'
        stage.mkdir()
        if args.role == 'states':
            from fdprep_states import prepare as prepare_states
            receipt = prepare_states(args, binary, stage, ligand)
        elif args.role == 'geometry':
            from fdprep_obstacles import dock_with_obstacles
            receipt = dock_with_obstacles(args, binary, stage, receptor, ligand)
        elif args.role == 'library':
            def prepare(data, fmt, folder, name):
                return ligand(data, fmt, folder, name, embed=args.embed, seed=args.seed)
            info = build_library(args.source, stage, binary, prepare)
            receipt = dict(record_count=info['record_count'], source_sha256=info['source']['sha256'])
        elif args.role == 'state-library':
            from fdprep_state_library import build_state_library
            build_state_library(
                args.source,
                stage,
                binary,
                ligand,
                enumerate_stereo=args.enumerate_stereo,
                tautomers=args.tautomers,
                conformers=args.conformers,
                seed=args.seed,
                conformer_rmsd=args.conformer_rmsd,
                conformer_relax=getattr(args, 'conformer_relax', 'none'),
                conformer_pool=getattr(args, 'conformer_pool', None),
                receptor=args.receptor,
                box_json=args.box_json,
                screen_seed=args.screen_seed,
            )
            pi.publish_directory(stage, out)
            return out
        else:
            data = args.source.read_bytes()
            if args.role == 'receptor':
                receipt = receptor(data, stage, args)
            else:
                fmt = args.source.suffix.lower()[1:]
                if args.modern_stereo and (fmt!='sdf' or args.embed):
                    raise ValueError('--modern-stereo requires supplied SDF coordinates without embedding')
                # Stereo perception is process-wide. fdprep handles one ligand
                # here, never switch this setting in a parallel library worker.
                original = pi.Chem.GetUseLegacyStereoPerception()
                try:
                    if args.modern_stereo:
                        pi.Chem.SetUseLegacyStereoPerception(False)
                    receipt = ligand(data, fmt, stage, 'ligand',
                                     embed=args.embed, seed=args.seed, record=args.record)
                finally:
                    if args.modern_stereo:
                        pi.Chem.SetUseLegacyStereoPerception(original)
            receipt['source_sha256'] = pi.sha256(data)
            proc = subprocess.run([binary, 'inspect-prepared', stage / (args.role + '.fdmol')],
                                  text=True, capture_output=True)
            if proc.returncode:
                raise ValueError('native rejection: ' + proc.stderr.strip()[-500:])
            for flag, expected_domain, label in (
                ('pb2_tom_model', 'sf4-unassigned-v1', '7TOM'),
                ('pb2_o1t_model', 'sf4-unassigned-v1', '7O1T'),
                ('pb2_xrl_model', 'cofactor-unassigned-v1', '7XRL'),
                ('pb2_suc_model', 'cofactor-unassigned-v1', '7SUC'),
                ('pb2_b2c_no_xenon', 'cofactor-unassigned-v1', '7B2C'),
                ('pb2_d6o_model', 'experimental-mo-metd-v1', '7D6O'),
                ('pb2_wy1_model', 'experimental-mo-metd-v1', '7WY1'),
                ('pb2_rzl_model', 'vina-se-v1', '7RZL'),
                ('pb2_w06_mse', 'vina-se-v1', '7W06'),
                ('pb2_m31_pocket', 'sf4-unassigned-v1', '7M31-pocket'),
                ('pb2_f4j_pocket', 'cofactor-unassigned-v1', '8F4J-pocket'),
            ):
                if getattr(args, flag, None) and not any(
                        line.startswith('AD4 charge domain rejected: ') and expected_domain in line
                        for line in proc.stdout.splitlines()):
                    raise ValueError(f'{label} requires a binary enforcing the {expected_domain} AD4 charge guard')
        receipt.update(role=args.role, versions=pi.PINNED, binary_sha256=pi.sha256(Path(binary).read_bytes()))
        (stage / 'receipt.json').write_text(json.dumps(receipt, indent=2, allow_nan=False) + '\n')
        pi.publish_directory(stage, out)
    return out


def main():
    args = arguments(sys.argv[1:])
    try:
        print(run(args))
    except Exception as exc:
        print(f'fdprep: {exc}', file=sys.stderr)
        return 1
    return 0
