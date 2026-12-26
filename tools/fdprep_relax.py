"""Fixed-state MMFF94s relaxation of one explicit-H ETKDGv3 conformer."""
import math

import fdprep_states as states
import meeko_offline as pi


METHOD = 'mmff94s'
# 1HXW reached the 500-step cap on all eight Q33 attempts; keep the
# tolerances fixed and allow the same 1,000-step budget for every parent.
MAX_ITERATIONS = 1000
FORCE_TOLERANCE = 1e-4
ENERGY_TOLERANCE = 1e-6
NONBONDED_THRESHOLD = 100.0


def add_argument(parser):
    parser.add_argument('--conformer-relax', choices=('none', METHOD), default='none',
                        help='relax all atoms after ETKDGv3 and before deduplication '
                             'with MMFF94s (default: none)')


def settings():
    return dict(method=METHOD, variant='MMFF94s', atoms='all', max_iterations=MAX_ITERATIONS,
                force_tolerance=FORCE_TOLERANCE, energy_tolerance=ENERGY_TOLERANCE,
                nonbonded_threshold=NONBONDED_THRESHOLD, energy_unit='kcal/mol',
                energy_reference='same-state absolute', input='ETKDGv3 SDF')


def attempt():
    return dict(method=METHOD, energy_before=None, energy_after=None,
                status=None, converged=None, error=None)


def _graph(mol):
    if len(pi.Chem.GetMolFrags(mol)) != 1:
        raise ValueError('MMFF94s requires a single connected molecule')
    atoms = tuple((a.GetAtomicNum(), a.GetIsotope(), a.GetFormalCharge(),
                   a.GetNumRadicalElectrons(), a.GetNumImplicitHs(), a.GetNumExplicitHs())
                  for a in mol.GetAtoms())
    bonds = {tuple(sorted((b.GetBeginAtomIdx(), b.GetEndAtomIdx()))): b.GetBondType()
             for b in mol.GetBonds()}
    return atoms, bonds


def _coordinates(mol):
    if mol is None or mol.GetNumConformers() != 1 or not mol.GetConformer().Is3D():
        raise ValueError('MMFF94s requires one 3D conformer')
    conf = mol.GetConformer()
    coords = [tuple(conf.GetAtomPosition(i)) for i in range(mol.GetNumAtoms())]
    if not all(math.isfinite(v) for point in coords for v in point):
        raise ValueError('nonfinite MMFF94s coordinates')
    return coords


def _validate(mol, reference, stage):
    """Check ordered atoms and bonds, declared stereo and independent 3D perception."""
    Chem = pi.Chem
    coords = _coordinates(mol)
    if _graph(mol) != _graph(reference):
        raise ValueError(f'{stage} changed connectivity, atom identity or charge')
    expected = states.stereo(reference)
    if states.stereo(mol) != expected or states.identity(mol) != states.identity(reference):
        raise ValueError(f'{stage} changed stereochemistry')
    measured = Chem.Mol(mol)
    Chem.RemoveStereochemistry(measured)
    Chem.AssignStereochemistryFrom3D(measured, replaceExistingTags=True)
    if states.stereo(measured) != expected or states.identity(measured) != states.identity(reference):
        raise ValueError(f'{stage} changed 3D stereochemistry')
    return coords


def _energy(force):
    energy = float(force.CalcEnergy())
    if not math.isfinite(energy):
        raise ValueError('nonfinite MMFF94s energy')
    return energy


def relax(block, state, report):
    """Update the attempt report as work completes, including on rejection."""
    Chem, AllChem = pi.Chem, pi.AllChem
    reference = Chem.AddHs(state)
    mol = Chem.MolFromMolBlock(block.decode('ascii'), removeHs=False, strictParsing=True)
    _validate(mol, reference, 'ETKDGv3 SDF')

    # MMFF perception can change aromaticity flags. Only transfer coordinates
    # back to the authoritative graph, and check the re-sanitized working copy.
    work = Chem.Mol(mol)
    if not AllChem.MMFFHasAllMoleculeParams(work):
        raise ValueError('missing MMFF94s parameters')
    props = AllChem.MMFFGetMoleculeProperties(work, mmffVariant='MMFF94s')
    if props is None:
        raise ValueError('missing MMFF94s properties')
    force = AllChem.MMFFGetMoleculeForceField(
        work, props, nonBondedThresh=NONBONDED_THRESHOLD, ignoreInterfragInteractions=False)
    if force is None:
        raise ValueError('MMFF94s force field unavailable')
    report['energy_before'] = _energy(force)
    status = force.Minimize(maxIts=MAX_ITERATIONS, forceTol=FORCE_TOLERANCE,
                            energyTol=ENERGY_TOLERANCE)
    report.update(status=int(status), converged=status == 0)
    report['energy_after'] = _energy(force)
    if status != 0:
        raise ValueError(f'MMFF94s did not converge (status {status})')
    if report['energy_after'] > report['energy_before'] + ENERGY_TOLERANCE:
        raise ValueError('MMFF94s energy increased during relaxation')
    Chem.SanitizeMol(work)
    coords = _validate(work, reference, 'MMFF94s')
    for i, point in enumerate(coords):
        mol.GetConformer().SetAtomPosition(i, point)
    result = (Chem.MolToMolBlock(mol) + '$$$$\n').encode('ascii')
    restored = Chem.MolFromMolBlock(result.decode('ascii'), removeHs=False, strictParsing=True)
    _validate(restored, reference, 'MMFF94s SDF round trip')
    if states.identity(states.source_molecule(result, '.sdf')) != states.identity(state):
        raise ValueError('MMFF94s SDF round trip changed chemical state')
    return result
