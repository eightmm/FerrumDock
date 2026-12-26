"""Fixed-pose diagnostics: run numerical tests in the pinned chemistry venv."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import aromatic_field as pi
import hard_pool_replay as replay

try:
    import numpy as np
except ImportError:
    np = None


class Coordinates(unittest.TestCase):
    def test_serial_mapping_keeps_tree_and_charges(self):
        record = 'ATOM      3  CA  UNL     1       1.000   2.000   3.000  1.00  0.00    +0.100 A '
        source = 'ROOT\n' + record + '\nENDROOT\nTORSDOF 0\n'
        expected = source.replace('   1.000   2.000   3.000', '  -1.000   4.000   5.000')
        self.assertEqual(replay.posed_ligand(source, [3], [[-1, 4, 5]]), expected)
        for serials, coords in [([3], [[1e5, 1, 2]]), ([3], [[float('nan'), 1, 2]]),
                                ([3, 3], [[1, 2, 3]] * 2), ([3, 5], [[1, 2, 3]] * 2)]:
            with self.assertRaises(ValueError):
                replay.posed_ligand(source, serials, coords)


@unittest.skipUnless(np is not None, 'run with data/local/chem-venv/bin/python')
class NumericalReplay(unittest.TestCase):
    def test_field_matches_pair_sum_on_nodes_and_is_axis_sign_invariant(self):
        # A skew normal makes every off-diagonal tensor element observable.
        m = np.array([[1., 2., 3.]]) / np.sqrt(14.)
        c = np.zeros((1, 3))
        p = np.repeat(3.6*m, 3, axis=0)
        n = np.vstack((m, -m, [2 / np.sqrt(5), -1 / np.sqrt(5), 0]))
        for sign in (1, -1):
            values = pi.field(p, n, c, sign*m, p[0])
            np.testing.assert_allclose(values, [1, 1, 0], atol=1e-14)
        with self.assertRaises(ValueError):
            pi.frames(np.zeros((5, 3)), [list(range(5))])

    def test_midpoint_interpolation_and_translation(self):
        c = np.array([[0., 0., 0.]])
        m = np.array([[0., 0., 1.]])
        p = np.array([[.5, .5, 3.5]])
        corners = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (3, 4)])
        expected = pi.weights(corners, c, m).mean()
        for shift in [np.zeros(3), np.array([-5., 4., 6.])]:
            self.assertAlmostEqual(pi.field(p+shift, m, c+shift, m, shift, 1.)[0], expected)

    def test_cutoff_is_strict_and_reference_cannot_affect_ranking(self):
        points = np.array([0., 1.99, 2., 4.])
        self.assertEqual(replay.greedy([0, 1, 2, 3], lambda i: (points - points[i])**2, 2.), [0, 2, 3])
        fixture = dict(atom_count=1, heavy_atom_indices=[0], graph_automorphisms=[[0]],
                       retained_graph_automorphisms_exact=True, reference_heavy_coords_angstrom=[[0, 0, 0]])
        pool = [dict(atom_coords_angstrom=[[x, 0, 0]], candidate_id=i, chain_id=0, proposal_index=i,
                     grid_objective=i, direct_objective=-i, direct_inter=-i, direct_replay_max_shift_angstrom=0.)
                for i, x in enumerate((0, 5))]
        run = dict(hard_pool=pool, common_pool_count=2, post_search_direct_calls=2, status='ok',
                   controller_matches_measured=True, run_id='test', complex='test', strategy='coop_re8', seed=42)
        common = [dict(c, search_objective_kcal_mol=c['grid_objective']) for c in pool]
        before = replay.replay(run, fixture, common)['methods']
        fixture['reference_heavy_coords_angstrom'] = [[5, 0, 0]]
        after = replay.replay(run, fixture, common)['methods']
        self.assertEqual(before['direct_fixed9']['ids'], [1, 0])
        self.assertNotEqual(before['direct_fixed9']['top1'], after['direct_fixed9']['top1'])
        for name in before:
            self.assertEqual(before[name]['ids'], after[name]['ids'])
        with self.assertRaises(ValueError):
            replay.replay(run, fixture, common[::-1])
