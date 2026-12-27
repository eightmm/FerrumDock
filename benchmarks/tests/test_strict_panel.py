import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'empirical_scoring'))
from strict_panel import compare


class StrictPanelTests(unittest.TestCase):
    raw = ('numerics=cpp-search-audit\ncpu_workers=8\n'
           'cpu_mc rng=mt19937-boost182-gcc-v1 seed=42 chains=8 probe_steps=None Work { proposals: 16000, '
           'accepted: 3000, extra_solves: 10, search_calls: 400000, refinement_calls: 51, score_calls: 2 }\n'
           'finalization=vina127 margin=0.0001 slope=1000000 energy_range=100 outside=1 total=2 best_penalty=0\n'
           'rank=1 affinity=-3.0015 penalty=0 coords=[[2.0005, 0, 1], [4, 1, 3]]\n'
           'outside_energy_range=2 affinity=150 penalty=151\n')
    atoms = {1: (('C', 'C'), (4, 1, 3)), 2: (('O', 'OA'), (2, 0, 1))}

    def test_compare_serials_not_dict_iteration_and_keep_energy_range(self):
        result = compare(self.raw, {2: None, 1: None}, [(self.atoms, -3.002)])
        self.assertEqual((result['finalization_total'], result['rust_modes'], result['all_match']), (2, 1, 1))
        self.assertIsNone(result['first_output_difference'])
        for score in (-3.003, -3.0):
            mismatch = compare(self.raw, {2: None, 1: None}, [(self.atoms, score)])
            self.assertEqual(mismatch['first_output_difference'], 1)
        missing = compare(self.raw, {2: None, 1: None}, [(self.atoms, -3.002)] * 2)
        self.assertEqual(missing['first_output_difference'], 2)

    def test_reject_prefix_wrong_numerics_and_invalid_coordinates(self):
        for old, new in [('None', '16'), ('cpp-search-audit', 'cpp-order'), ('2.0005', 'NaN'),
                         ('2.0005, 0, 1', '2.0005, 0'), ('rank=1', 'rank=2')]:
            with self.subTest(old=old), self.assertRaises(ValueError):
                compare(self.raw.replace(old, new), {2: None, 1: None}, [(self.atoms, -3.002)])
