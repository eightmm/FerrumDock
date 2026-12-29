"""Bounded, opt-in ligand hypotheses. No pKa, populations or reference fitting."""
import io
import shutil
import subprocess

import meeko_offline as pi


def identity(mol):
    return pi.Chem.MolToSmiles(pi.Chem.RemoveHs(mol), isomericSmiles=True)


def stereo(mol):
    # Compare local configuration on the same atom order, not CIP labels
    # (which can change when a remote substituent changes).
    Chem = pi.Chem
    result = {}
    for site in Chem.FindPotentialStereo(mol):
        if site.type not in (Chem.StereoType.Atom_Tetrahedral, Chem.StereoType.Bond_Double):
            raise ValueError('unsupported stereo class')
        if site.specified == Chem.StereoSpecified.Specified:
            result[str(site.type), site.centeredOn] = (str(site.descriptor), tuple(site.controllingAtoms))
        elif site.specified != Chem.StereoSpecified.Unspecified:
            raise ValueError('ambiguous stereo marker')
    return result


def source_molecule(data, suffix):
    Chem = pi.Chem
    if suffix == '.smi':
        lines = [l.strip() for l in data.decode('ascii').splitlines() if l.strip()]
        if len(lines) != 1 or len(lines[0].split()) != 1:
            raise ValueError('expected one untitled SMILES')
        mol = Chem.MolFromSmiles(lines[0])
    elif suffix == '.sdf':
        reader = Chem.ForwardSDMolSupplier(io.BytesIO(data), sanitize=True, removeHs=False, strictParsing=True)
        mol = next(reader, None)
        if next(reader, False) is not False:
            raise ValueError('expected one SDF record')
    else:
        raise ValueError('expected .smi or .sdf')
    if mol is None or len(Chem.GetMolFrags(mol)) != 1 or mol.GetStereoGroups():
        raise ValueError('expected one connected molecule without stereo groups')
    if any(a.GetIsotope() or a.GetAtomicNum() == 0 or a.GetNumRadicalElectrons() or a.GetAtomMapNum()
           for a in mol.GetAtoms()):
        raise ValueError('isotopes, dummy atoms, radicals and mapped atoms require review')
    mol = Chem.RemoveHs(mol)
    mol.RemoveAllConformers()
    if not 1 <= mol.GetNumHeavyAtoms() <= 256:
        raise ValueError('expected 1..256 heavy atoms')
    return mol


def stereoisomers(mol, enumerate_stereo):
    from rdkit.Chem import rdEnumerateStereoisomers as se
    Chem = pi.Chem
    # Terminal C=NH needs its H as a stereo-defining neighbour during
    # enumeration. Never discard a site just because AddHs changes perception.
    source_fixed = stereo(mol)
    explicit = Chem.AddHs(mol)
    fixed = stereo(explicit)
    original_sites = {(str(s.type), s.centeredOn) for s in Chem.FindPotentialStereo(mol)}
    explicit_sites = {(str(s.type), s.centeredOn) for s in Chem.FindPotentialStereo(explicit)}
    if (not original_sites <= explicit_sites or source_fixed.keys() != fixed.keys()
            or identity(explicit) != identity(mol)):
        raise ValueError('hydrogen expansion changed stereo perception; review ligand')
    missing = len(explicit_sites) - len(fixed)
    if not missing:
        return [mol]
    if not enumerate_stereo:
        raise ValueError('unassigned stereo; explicitly request --enumerate-stereo')
    if missing > 4:
        raise ValueError('more than four unassigned stereo sites; refusing partial enumeration')
    opts = se.StereoEnumerationOptions(onlyUnassigned=True, unique=True, maxIsomers=0)
    states = {}
    for item in se.StereoisomerEnumerator(explicit, opts):
        assigned = stereo(item)
        if (not fixed.items() <= assigned.items() or len(assigned) != len(Chem.FindPotentialStereo(item))
                or len(assigned) != missing + len(fixed)):
            raise ValueError('stereo enumeration did not preserve or resolve the source sites')
        reduced = Chem.RemoveHs(item)
        if not source_fixed.items() <= stereo(reduced).items():
            raise ValueError('stereo enumeration changed assigned source labels')
        states[identity(item)] = reduced
    if not 1 <= len(states) <= 16:
        raise ValueError('invalid stereo enumeration count')
    return [states[k] for k in sorted(states)]


def hypotheses(mol, tautomers):
    """Keep the source state first. Reject modifications of assigned stereo."""
    from rdkit.Chem.MolStandardize import rdMolStandardize as ms
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    Chem = pi.Chem
    yield mol, None
    if not tautomers:
        return
    # A hydrogen retained by RemoveHs can define stereo (e.g. an imine).
    if any(a.GetAtomicNum() == 1 for a in mol.GetAtoms()):
        yield None, 'explicit hydrogen retained; tautomer changes require review'
        return
    enum = ms.TautomerEnumerator()
    enum.SetMaxTautomers(32)
    enum.SetMaxTransforms(256)
    enum.SetRemoveBondStereo(False)
    enum.SetRemoveSp3Stereo(False)
    result = enum.Enumerate(mol)
    if result.status != ms.TautomerEnumeratorStatus.Completed:
        yield None, f'tautomer enumeration incomplete: {result.status}; no subset used'
        return
    original = identity(mol)
    fixed = stereo(mol)
    for item in sorted(result.tautomers, key=identity):
        if identity(item) == original:
            continue
        try:
            state_stereo = stereo(item)
        except ValueError as exc:
            yield None, f'{exc}: {identity(item)}'
            continue
        if (CalcMolFormula(mol) != CalcMolFormula(item) or Chem.GetFormalCharge(mol) != Chem.GetFormalCharge(item)
                or state_stereo != fixed or len(Chem.FindPotentialStereo(item)) != len(fixed)):
            yield None, f'formula, charge or stereo requires review: {identity(item)}'
        else:
            yield item, None


def embed(mol, seed, *, small_ring=False, random_coords=False):
    Chem = pi.Chem
    m = Chem.AddHs(mol)
    params = pi.AllChem.srETKDGv3() if small_ring else pi.AllChem.ETKDGv3()
    if random_coords:
        params.useRandomCoords = True
    params.numThreads = 1
    params.randomSeed = seed
    params.enforceChirality = True
    if len(stereo(m)) != len(Chem.FindPotentialStereo(m)):
        raise ValueError('unresolved stereo after hydrogen expansion')
    if pi.AllChem.EmbedMolecule(m, params) != 0:
        raise ValueError('ETKDG embedding failed')
    Chem.RemoveStereochemistry(m)
    Chem.AssignStereochemistryFrom3D(m, replaceExistingTags=True)
    if identity(m) != identity(mol):
        raise ValueError('3D conformer changed stereochemistry')
    block = (Chem.MolToMolBlock(m) + '$$$$\n').encode('ascii')
    if identity(source_molecule(block, '.sdf')) != identity(mol):
        raise ValueError('SDF round trip changed stereochemistry')
    return block


def check_export(block, text, mapping, expected):
    """Re-perceive 3D stereo after rounding the retained atoms to PDBQT."""
    Chem = pi.Chem
    m = Chem.MolFromMolBlock(block.decode('ascii'), removeHs=False, strictParsing=True)
    coords = {int(l[6:11]): pi.xyz(l) for l in pi.pdbqt_atoms(text)}
    if m is None or set(mapping.values()) != set(coords) or any(
            a.GetIdx() not in mapping for a in m.GetAtoms() if a.GetAtomicNum() != 1):
        raise ValueError('incomplete prepared ligand mapping')
    for idx, serial in mapping.items():
        m.GetConformer().SetAtomPosition(idx, coords[serial])
    Chem.RemoveStereochemistry(m)
    Chem.AssignStereochemistryFrom3D(m, replaceExistingTags=True)
    if identity(m) != expected:
        raise ValueError('PDBQT export changed stereochemistry')


def prepare(args, binary, stage, ligand):
    if not 1 <= args.conformers <= 16 or not 0 <= args.seed <= 2147483647:
        raise ValueError('expected 1..16 conformer attempts and seed 0..2147483647')
    data = args.source.read_bytes()
    original = source_molecule(data, args.source.suffix.lower())
    isomers = stereoisomers(original, args.enumerate_stereo)
    states, reviews, seen = [], [], set()
    for i, isomer in enumerate(isomers):
        for candidate, reason in hypotheses(isomer, args.tautomers):
            if reason:
                reviews.append(dict(isomer=i, reason=reason))
                continue
            key = identity(candidate)
            if key not in seen:
                states.append((i, candidate))
                seen.add(key)
    if len(states) * args.conformers > 128:
        raise ValueError('more than 128 conformer attempts; reduce --conformers or split states')
    rows, prepared = [], 0
    for i, (parent, state) in enumerate(states):
        for j in range(args.conformers):
            seed = (args.seed + i * args.conformers + j) % (1 << 31)
            name = f'state-{i:03d}-conf-{j:02d}'
            row = dict(name=name, isomer=parent, state=i, conformer=j, seed=seed, smiles=identity(state),
                       formal_charge=pi.Chem.GetFormalCharge(state), tautomer=identity(state) != identity(isomers[parent]))
            rows.append(row)
            folder = stage / name
            folder.mkdir()
            try:
                block = embed(state, seed)
                info = ligand(block, 'sdf', folder, name, seed=seed)
                if info['isomeric_smiles'] != row['smiles'] or info['formal_charge'] != row['formal_charge']:
                    raise ValueError('ligand preparation changed the state')
                check_export(block, (folder / 'ligand.pdbqt').read_text(), info['rdkit_index_to_serial'], row['smiles'])
                check = subprocess.run([binary, 'inspect-prepared', folder / 'ligand.fdmol'],
                                       capture_output=True, text=True, timeout=60)
                if check.returncode:
                    raise ValueError('native rejection: ' + check.stderr.strip()[-500:])
            except ValueError as exc:
                shutil.rmtree(folder)
                row.update(status='rejected', reason=str(exc))
                continue
            (folder / 'input.sdf').write_bytes(block)
            row.update(status='prepared', input_sha256=pi.sha256(block), preparation=info)
            prepared += 1
    if not prepared:
        raise ValueError(f'no usable conformers: {rows[0]["reason"]}')
    return dict(schema='fdprep-states-v1', source_sha256=pi.sha256(data), source_smiles=identity(original),
                enumerate_stereo=args.enumerate_stereo, enumerate_tautomers=args.tautomers,
                method='ETKDGv3', stereoisomers=len(isomers), states=len(states), attempts=len(rows),
                prepared=prepared, rejected=len(rows)-prepared, reviews=reviews, records=rows,
                scope='Exploratory only. No pH, population, pKa or affinity inference. No stereoisomer ranking.')
