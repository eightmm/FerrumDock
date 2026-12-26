"""Exercise the optional repair worker on a packaged ideal residue, not PB2."""
import importlib.util
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@unittest.skipUnless(importlib.util.find_spec('pdbfixer') and importlib.util.find_spec('scipy'), 'repair environment only')
class GeometryTests(unittest.TestCase):
    def test_defer_only_future_additions_and_recheck_final_contacts(self):
        import numpy as np
        from unittest.mock import patch
        from fdprep_geometry import refine

        def atom(i, name, residue, x):
            return (f'ATOM  {i:5d} {name:>4} ALA A{residue:4d}    {x:8.3f}{0:8.3f}{0:8.3f}'
                    '  1.00 20.00           C  \n').encode()

        ca1, ca2 = atom(1, 'CA', 1, 0), atom(2, 'CA', 2, 5)
        candidate = ca1 + atom(3, 'CB', 1, 1.5) + ca2 + atom(4, 'CB', 2, 3.5)
        for move in (False, True):
            calls = []

            def fit(template, local, pos, names, environment, hydrogens):
                calls.append(sorted(environment[:, 0]))
                if len(calls) <= 2:
                    raise ValueError('provisional clash')
                if local['CA'] == 2 and move:
                    pos[local['CB'], 0] = 6.5
                return 0., 2.8, 0.025, 0, False

            receipt = {'added': [{'serial': 3}, {'serial': 4}]}
            with patch('fdprep_geometry.PDBFixer') as fixer, patch('fdprep_geometry._fit', side_effect=fit):
                fixer.return_value.templates = {'ALA': None}
                if move:
                    refine(ca1+ca2, candidate, receipt)
                    self.assertEqual(receipt['fit'][0]['deferred_added_serials'], [4])
                else:
                    with self.assertRaisesRegex(ValueError, 'short contact at modeled atom'):
                        refine(ca1+ca2, candidate, receipt)
            self.assertEqual(calls, [[3.5, 5], [3.5, 5], [5], [0, 1.5]])

    def test_lysine_terminal_seed_preserves_every_anchor(self):
        import numpy as np
        from scipy.spatial.transform import Rotation
        from fdprep_geometry import PDBFixer, unit, _fit
        import pdbfixer
        template = PDBFixer(filename=str(Path(pdbfixer.__file__).parent/'templates/LYS.pdb')).templates['LYS']
        atoms = {a.name: a.index for a in template.topology.atoms()}
        ideal = np.array(template.positions.value_in_unit(unit.angstrom))
        nz, ce, cd = (atoms[k] for k in ('NZ','CE','CD'))
        axis = ideal[cd]-ideal[ce]
        axis /= np.linalg.norm(axis)
        hydrogens = ideal[ce] + Rotation.from_rotvec(np.outer(np.deg2rad([120,-120]), axis)).apply(
            (ideal[nz]-ideal[ce])/np.linalg.norm(ideal[nz]-ideal[ce]))
        pos = ideal.copy()
        pos[nz] = hydrogens[0] + 0.01
        # Force ordinary starts to report nonconvergence; exercise the fallback
        # with the real solver, not a preselected coordinate.
        from unittest.mock import patch
        from scipy.optimize import least_squares
        attempts = []

        def solve(*args, **kwargs):
            fit = least_squares(*args, **kwargs)
            attempts.append(fit)
            if len(attempts) <= 8:
                fit.success = False
            return fit

        with patch('fdprep_geometry.least_squares', side_effect=solve):
            result = _fit(template, atoms, pos, {'NZ'}, np.empty((0,3)), hydrogens)
        self.assertTrue(result[-1])
        self.assertLessEqual(result[0], 0.10)
        self.assertGreaterEqual(np.linalg.norm(pos[nz]-hydrogens, axis=1).min(), 1.6)
        self.assertTrue(np.array_equal(np.delete(pos,nz,0),np.delete(ideal,nz,0)))
        self.assertLess(np.linalg.norm(pos[nz]-ideal[nz]), 0.3)

        # Surround CE with fixed points: no valid terminal NZ placement.
        blocked = ideal.copy()
        shell = ideal[ce] + np.vstack((np.eye(3), -np.eye(3))) * 1.5
        with self.assertRaisesRegex(ValueError, r'short contact: NZ to external'):
            _fit(template, atoms, blocked, {'NZ'}, shell, hydrogens)
        self.assertTrue(np.array_equal(blocked, ideal))
