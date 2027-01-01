import itertools
import random
import struct
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'empirical_scoring'))
try:
    import ordered_pull_model as model
finally:
    sys.path.pop(0)

ZERO = (0.0, 0.0, 0.0)


def bits(vectors):
    return [struct.pack('<3f', *v) for v in vectors]


def sequential(initial, pairs, grads):
    """Independent reference: sort all contributions by (tile, side, lane)."""
    out = [list(v) for v in initial]
    order = sorted((k // 32, side, k % 32) for k in range(len(pairs)) for side in (0, 1))
    for tile, side, lane in order:
        k = 32 * tile + lane
        if any(grads[k]):
            atom = out[pairs[k][side]]
            for axis, value in enumerate(grads[k]):
                # Python narrows binary64 to binary32 with the same rounding.
                value = atom[axis] + (-value if side else value)
                atom[axis] = struct.unpack('<f', struct.pack('<f', value))[0]
    return out


def random_case(rng, num_atoms, num_pairs, zero_rate):
    pairs = rng.sample(list(itertools.combinations(range(num_atoms), 2)), num_pairs)
    pairs = [p if rng.random() < 0.5 else p[::-1] for p in pairs]

    def value():
        if rng.random() < 0.1:
            return rng.choice((0.0, -0.0))
        return model.f32(rng.uniform(-1, 1) * 2.0 ** rng.randint(-30, 30))

    grads = [rng.choice((ZERO, (-0.0, 0.0, -0.0))) if rng.random() < zero_rate
             else (value(), value(), value()) for _ in pairs]
    return [(value(), value(), value()) for _ in range(num_atoms)], pairs, grads


class FoldTests(unittest.TestCase):
    def test_pull_matches_scatter_and_sequential_bits(self):
        rng = random.Random(20270101)
        pair_order_differs = 0
        for num_atoms, num_pairs in [(1, 0), (2, 1), (9, 31), (9, 32), (12, 33), (33, 64), (40, 65), (70, 401)]:
            for zero_rate in (0.0, 0.4, 1.0):
                with self.subTest(atoms=num_atoms, pairs=num_pairs, zero_rate=zero_rate):
                    case = random_case(rng, num_atoms, num_pairs, zero_rate)
                    expected = bits(sequential(*case))
                    masks = model.nonzero_masks(case[2])
                    self.assertEqual(bits(model.fold_scatter(*case, masks)), expected)
                    self.assertEqual(bits(model.fold_pull(*case, masks)), expected)
                    pair_order_differs += bits(model.fold_pull(*case, pair_order=True)) != expected
        self.assertGreater(pair_order_differs, 0)

    def test_pair_index_order_is_not_the_contract(self):
        # Atom 0 is B in lane 0 and A in lane 1, so A must be added first.
        big = 2.0**24
        initial, pairs = [(1.0, 0.0, 0.0), ZERO, ZERO], [(1, 0), (0, 2)]
        grads = [(big, 0.0, 0.0), (big, 0.0, 0.0)]
        self.assertEqual(model.incident_entries(pairs)[0], [2, 1])
        # (1 + 2^24) rounds to 2^24, then cancels. The other order keeps 1.
        for fold in (model.fold_scatter, model.fold_pull):
            self.assertEqual(fold(initial, pairs, grads)[0][0], 0.0)
        self.assertEqual(model.fold_pull(initial, pairs, grads, pair_order=True)[0][0], 1.0)

    def test_tile_precedes_endpoint_side(self):
        # Atom 0 is B in the last lane of tile 0 and A in the first of tile 1.
        pairs = [(a, a + 1) for a in range(1, 32)] + [(40, 0), (0, 41)]
        self.assertEqual(model.incident_entries(pairs)[0], [31 << 1 | 1, 32 << 1])

    def test_signed_zero(self):
        initial, pairs = [(-0.0, -0.0, -0.0)] * 2, [(0, 1)]
        for fold in (model.fold_scatter, model.fold_pull):
            for zero in (ZERO, (-0.0, -0.0, -0.0)):
                self.assertEqual(bits(fold(initial, pairs, [zero], [0])), bits(initial))
            # One nonzero component makes the zero components real additions:
            # A adds +0 and loses the sign; B adds -0 and keeps it.
            out = fold(initial, pairs, [(0.0, 1.0, 0.0)], [1])
            self.assertEqual(bits(out), bits([(0.0, 1.0, 0.0), (-0.0, -1.0, -0.0)]))

    def test_rounding_boundaries(self):
        self.assertEqual(model.f32(2.0**24 + 1), 2.0**24)
        self.assertEqual(model.f32(2.0**24 + 3), 2.0**24 + 4)
        largest, smallest = model.f32((2 - 2.0**-23) * 2.0**127), 2.0**-149
        initial = [(largest, smallest, 0.0), ZERO]
        for fold in (model.fold_scatter, model.fold_pull):
            out = fold(initial, [(0, 1)], [(largest, smallest, 0.0)])
            self.assertEqual(out[0], [float('inf'), 2 * smallest, 0.0])

    def test_fold_inputs_are_checked(self):
        initial, pairs = [ZERO, ZERO], [(0, 1)]
        for fold in (model.fold_scatter, model.fold_pull):
            for grads in ([], [(1.0, 0.0)], [(0.1, 0.0, 0.0)], [(float('nan'), 0.0, 0.0)],
                          [(float('inf'), 0.0, 0.0)], [(1e300, 0.0, 0.0)]):
                with self.subTest(grads=grads), self.assertRaises(ValueError):
                    fold(initial, pairs, grads)
            with self.assertRaisesRegex(ValueError, 'do not match'):
                fold(initial, pairs, [(1.0, 0.0, 0.0)], [0])


class CensusTests(unittest.TestCase):
    def test_hub_rounds_follow_the_endpoint_side(self):
        pairs = [(0, a) for a in range(1, 33)]
        got = model.census(33, pairs)
        self.assertEqual(got['scatter'], dict(
            match_calls=2, peer_rounds_a=31, peer_rounds_b=0, peer_rounds=31,
            vote_calls=33, shuffle_calls=93, deepest_match=32, mask_shuffles=1))
        # Atom 32 is alone in the second slice.
        self.assertEqual(got['pull'], dict(eligible=True, slices=2, steps=33, nonzero_steps=33,
                                           mask_shuffles=33, table_words=3 + 33 * 32,
                                           padding_words=33 * 32 - 64))
        flipped = model.census(33, [(b, a) for a, b in pairs])['scatter']
        self.assertEqual((flipped['peer_rounds_a'], flipped['peer_rounds_b']), (0, 31))

    def test_disjoint_pairs_need_no_peer_round(self):
        got = model.census(32, [(a, a + 16) for a in range(16)])
        self.assertEqual(got['scatter']['peer_rounds'], 0)
        self.assertEqual(got['scatter']['vote_calls'], 2)
        self.assertEqual(got['pull']['steps'], 1)
        self.assertEqual(got['pull']['padding_words'], 0)

    def test_irregular_masks(self):
        pairs = [(0, a) for a in range(1, 35)]
        got = model.census(35, pairs, [0b10110, 0b10])
        self.assertEqual((got['nonzero_pairs'], got['additions']), (4, 8))
        self.assertEqual(got['scatter']['peer_rounds_a'], 2)
        self.assertEqual(got['pull']['steps'], 35)
        self.assertEqual(got['pull']['nonzero_steps'], 5)
        empty = model.census(35, pairs, [0, 0])
        # Completely masked tiles only shuffle their masks; no replay calls.
        self.assertEqual(empty['scatter']['match_calls'], 0)
        self.assertEqual(empty['scatter']['vote_calls'], 0)
        self.assertEqual(empty['scatter']['mask_shuffles'], 2)
        self.assertEqual(empty['scatter']['peer_rounds'], 0)
        self.assertEqual(empty['estimated_lines']['scatter']['stage'], 0)
        self.assertEqual(empty['estimated_lines']['scatter']['pairs'], 0)
        self.assertEqual(empty['estimated_lines']['pull']['stage'], 0)
        self.assertEqual((empty['pull']['steps'], empty['pull']['nonzero_steps']), (35, 0))

    def test_line_estimates_by_hand(self):
        got = model.census(32, [(a, a + 16) for a in range(16)])['estimated_lines']
        self.assertIn('not a measurement', got['assumptions'][0])
        # Planes start at bytes 0, 64, 128. Gradients hold eight atoms per line.
        self.assertEqual(got['scatter'], dict(stage=3, pairs=1, gradient_load=4, gradient_store=4))
        # Two offset words precede the 32 entries, which straddle two lines.
        self.assertEqual(got['pull'], dict(slice_offsets=1, entries=2, stage=3,
                                           gradient_load=4, gradient_store=4))
        self.assertEqual((got['scatter_total'], got['pull_total']), (12, 14))

    def test_slices_hold_every_endpoint_once(self):
        _, pairs, _ = random_case(random.Random(7), 70, 401, 0)
        next_start, seen = 4, []
        for index, start, columns in model.pull_slices(70, pairs):
            self.assertEqual(start, next_start)
            next_start += 32 * len(columns)
            for column in columns:
                for lane, entry in enumerate(column):
                    if entry != model.PAD:
                        self.assertEqual(pairs[entry >> 1][entry & 1], 32 * index + lane)
                        seen.append(entry)
        self.assertEqual(sorted(seen), list(range(2 * len(pairs))))
        self.assertEqual(model.census(70, pairs)['pull']['table_words'], next_start)

    def test_above_mask_cap_uses_unmasked_stock_replay(self):
        pairs = [(0, a) for a in range(1, 1026)]
        got = model.census(1026, pairs, [0] * 33)
        self.assertFalse(got['pull']['eligible'])
        self.assertEqual(got['scatter']['mask_shuffles'], 0)
        self.assertEqual(got['scatter']['match_calls'], 66)
        self.assertGreater(got['estimated_lines']['scatter']['stage'], 0)

    def test_empty_pair_list(self):
        got = model.census(1, [])
        self.assertEqual((got['tiles'], got['scatter']['match_calls'], got['pull']['steps']), (0, 0, 0))
        self.assertEqual(got['estimated_lines']['pull_total'], 0)


class ValidationTests(unittest.TestCase):
    def test_host_pair_rules(self):
        for pairs, message in [
            ([(0, 0)], 'out of range'), ([(0, 3)], 'out of range'), ([(-1, 0)], 'out of range'),
            ([(model.U32_MAX, 0)], 'out of range'), ([(0, 1), (0, 1)], 'duplicate'),
            ([(0, 1), (1, 0)], 'duplicate'), ([(0, 1.0)], 'integers'), ([(False, 1)], 'integers'),
        ]:
            with self.subTest(pairs=pairs), self.assertRaisesRegex(ValueError, message):
                model.census(3, pairs)
        # A repeated atom is valid; only a repeated unordered pair is not.
        model.census(3, [(0, 1), (0, 2), (2, 1)])

    def test_shape_caps(self):
        top = model.U32_MAX
        model.check_shape(top - 1, 0)
        model.check_shape(2, (top - 3) // 2)
        for atoms, pairs in [(0, 0), (top + 1, 0), (top, 0), (1, top + 1), (2, (top - 3) // 2 + 1)]:
            with self.subTest(atoms=atoms, pairs=pairs), self.assertRaises(ValueError):
                model.check_shape(atoms, pairs)
        # Only referenced atoms cost host memory, even near the cap.
        self.assertEqual(model.census(2**31, [(0, 2**31 - 1)])['pull']['slices'], 2)

    def test_mask_shape(self):
        pairs = [(0, a) for a in range(1, 34)]
        model.census(34, pairs, [2**32 - 1, 1])
        for masks in ([], [0], [0, 0, 0], [0, 2], [2**32, 0], [-1, 0], [0, True]):
            with self.subTest(masks=masks), self.assertRaises(ValueError):
                model.census(34, pairs, masks)


if __name__ == '__main__':
    unittest.main()
