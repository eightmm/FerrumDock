"""Offline unit tests for CH52/55 CPU sealed contact-budget replay."""
import sys
import unittest
from pathlib import Path

try:
    import numpy as np
except ImportError:
    np = None


class FakePocket:
    """Deterministic stub matching pf.Pocket.fp accounting without external files."""

    def __init__(self, fp_map):
        self.donor = 'donor-conf0'
        self.receiver = 'receiver-conf1'
        self.contacts = 0
        self.calls = []
        self._fp_map = fp_map

    def fp(self, xyz, ligand):
        self.contacts += 1
        key = tuple(np.asarray(xyz, dtype=float).ravel().tolist())
        self.calls.append((key, ligand))
        return set(self._fp_map.get(key, set()))


def make_run(seed, status='ok', evals=16384, post=12, errors=0, children=2):
    return dict(
        seed=seed,
        status=status,
        measured_joint_evaluations=evals,
        post_search_direct_calls=post,
        local_errors=errors,
        factorial_bank=dict(crossover_installed=children),
    )


def make_pose(energy, slot, cid, x):
    return (float(energy), slot, cid, np.array([[float(x), 0.0, 0.0]]))


@unittest.skipIf(np is None, 'NumPy required')
class ContactBudgetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'empirical_scoring'))
        import contact_budget
        import elite_migration
        cls.cb = contact_budget
        cls.em = elite_migration

    def test_archive_persists_across_first_half_and_rejects_second_half(self):
        pocket = FakePocket({
            (0.0, 0.0, 0.0): {('polar', 'ALA1', 'lig_donor'), ('hydrophobic', 'VAL2', 'C')},
            (3.0, 0.0, 0.0): {('hydrophobic', 'VAL2', 'C'), ('aromatic', 'PHE3', 'A')},
            (6.0, 0.0, 0.0): set(),
        })
        proposals = [
            make_pose(-5.0, 0, 2, 6.0),
            make_pose(-7.0, 0, 0, 0.0),
            make_pose(-6.0, 0, 1, 3.0),
        ]
        archive = self.cb.ContactArchive().ingest(proposals, lambda xyz: pocket.fp(xyz, pocket.donor))
        self.assertEqual(archive.evaluated, 3)
        self.assertEqual(pocket.contacts, 3)
        self.assertEqual([k[0] for k, _ in pocket.calls], [0.0, 3.0, 6.0])
        self.assertTrue(all(lig == 'donor-conf0' for _, lig in pocket.calls))
        self.assertEqual(len(archive.contacts), 3)
        self.assertEqual(len(archive.fingerprints), 2)
        with self.assertRaisesRegex(ValueError, 'first-half proposals only'):
            archive.record(make_pose(-8.0, 1, 0, 0.0), lambda xyz: pocket.fp(xyz, pocket.donor))

    def test_decide_rule_thresholds_and_edge_cases(self):
        perms = np.array([[0]])
        c_set = {('polar', f'R{i}', 'lig_donor') for i in range(6)}

        # Incomplete first half: 0 contact calls, falls back to diverse2.
        pocket = FakePocket({(0.0, 0.0, 0.0): c_set})
        res = self.cb.decide(make_run(42, status='failed'), [make_pose(-7, 0, 0, 0)], perms, pocket)
        self.assertEqual((res['chosen'], res['reason'], res['first_incomplete'], res['contact_calls']),
                         ('diverse2', 'incomplete', 1, 0))

        # Complete (no_common_candidate) with no poses: 0 contact calls, falls back to diverse2.
        pocket = FakePocket({})
        res = self.cb.decide(make_run(42, status='no_common_candidate'), [], perms, pocket)
        self.assertEqual((res['chosen'], res['reason'], res['first_incomplete'],
                          res['first_no_pose'], res['contact_calls']),
                         ('diverse2', 'no_pose', 0, 1, 0))

        # Enough contacts & fps, but too few structures (< 3): chooses diverse2.
        pocket = FakePocket({
            (0.0, 0.0, 0.0): {('polar', f'R{i}', 'lig_donor') for i in range(4)},
            (3.0, 0.0, 0.0): {('polar', f'R{i}', 'lig_donor') for i in range(3, 7)},
        })
        pool = [make_pose(-7, 0, 0, 0), make_pose(-6, 0, 1, 3)]
        res = self.cb.decide(make_run(42), pool, perms, pocket)
        self.assertEqual((res['chosen'], res['reason'], res['first_structures'], res['contact_calls']),
                         ('diverse2', 'low_structures', 2, 2))

        # Enough structures (3), but too few contacts (< 6): chooses diverse2.
        pocket = FakePocket({
            (0.0, 0.0, 0.0): {('polar', 'R0', 'lig_donor')},
            (3.0, 0.0, 0.0): {('polar', 'R1', 'lig_donor')},
            (6.0, 0.0, 0.0): {('polar', 'R2', 'lig_donor')},
        })
        pool = [make_pose(-7, 0, 0, 0), make_pose(-6, 0, 1, 3), make_pose(-5, 0, 2, 6)]
        res = self.cb.decide(make_run(42), pool, perms, pocket)
        self.assertEqual((res['chosen'], res['reason'], res['archive_contacts']),
                         ('diverse2', 'low_contacts', 3))

        # Enough structures (3) and contacts (6), but identical fingerprint (1): chooses diverse2.
        pocket = FakePocket({
            (0.0, 0.0, 0.0): c_set,
            (3.0, 0.0, 0.0): c_set,
            (6.0, 0.0, 0.0): c_set,
        })
        res = self.cb.decide(make_run(42), pool, perms, pocket)
        self.assertEqual((res['chosen'], res['reason'], res['archive_fingerprints']),
                         ('diverse2', 'low_contact_diversity', 1))

        # Meets all thresholds: retains split and charges all 3 first-half proposals.
        pocket = FakePocket({
            (0.0, 0.0, 0.0): {('polar', f'R{i}', 'lig_donor') for i in range(3)},
            (3.0, 0.0, 0.0): {('polar', f'R{i}', 'lig_donor') for i in range(3, 6)},
            (6.0, 0.0, 0.0): {('hydrophobic', 'R6', 'C')},
        })
        res = self.cb.decide(make_run(42), pool, perms, pocket)
        self.assertEqual((res['chosen'], res['reason'], res['first_structures'],
                          res['archive_contacts'], res['archive_fingerprints'], res['contact_calls']),
                         ('split', 'retained_split', 3, 7, 3, 3))

    def test_replay_seed_no_reference_control_verification_and_summary(self):
        perms = np.array([[0]])
        ref_near = np.array([[[0.0, 0.0, 0.0]]])
        ref_far = np.array([[[50.0, 0.0, 0.0]]])

        # Target A (low torsions): seed 42 retains split (hits), seed 43 no_pose -> diverse2 (hits).
        # Target B (high torsions): seed 42 incomplete first half -> diverse2 (failed), seed 43 retains split.
        fp_rich = {
            (0.0, 0.0, 0.0): {('polar', f'R{i}', 'lig_donor') for i in range(3)},
            (3.0, 0.0, 0.0): {('polar', f'R{i}', 'lig_donor') for i in range(3, 6)},
            (6.0, 0.0, 0.0): {('hydrophobic', 'R6', 'C')},
        }
        rich_first = (make_run(42, post=5), [make_pose(-7, 0, 0, 0), make_pose(-6, 0, 1, 3), make_pose(-5, 0, 2, 6)])
        empty_first = (make_run(43, post=0), [])
        bad_first = (make_run(42, status='failed', evals=1000, post=0), [make_pose(-9, 0, 0, 0)])

        same_hit = (make_run(1042, post=4), [make_pose(-8, 1, 0, 0.5)])
        same_miss = (make_run(1043, post=4), [make_pose(-8, 1, 0, 10.0)])
        div_hit = (make_run(1043, post=6), [make_pose(-8, 1, 0, 0.2)])
        div_miss = (make_run(1042, post=6), [make_pose(-8, 1, 0, 10.0)])

        def pinned_for(t, s, first_p, same_p, div_p, distinct_div, ref):
            sp = self.em.outcome(t, s, 'split', [first_p, same_p], perms, ref)
            sp['distinct'] = 1
            dv = self.em.outcome(t, s, 'diverse2', [first_p, div_p], perms, ref)
            dv['distinct'] = distinct_div
            return {'split': sp, 'diverse2': dv}

        # Changing reference changes hits, never the choice or contact calls.
        p1, p2 = FakePocket(fp_rich), FakePocket(fp_rich)
        _, _, pol_near = self.cb.replay_seed(
            'tA', 42, rich_first, same_hit, div_miss, 2, perms, ref_near, p1,
            pinned_for('tA', 42, rich_first, same_hit, div_miss, 2, ref_near), torsions=4)
        _, _, pol_far = self.cb.replay_seed(
            'tA', 42, rich_first, same_hit, div_miss, 2, perms, ref_far, p2,
            pinned_for('tA', 42, rich_first, same_hit, div_miss, 2, ref_far), torsions=4)
        self.assertEqual(pol_near['chosen'], pol_far['chosen'])
        self.assertEqual(pol_near['contact_calls'], pol_far['contact_calls'])
        self.assertNotEqual(pol_near['top1'], pol_far['top1'])

        # Tampered pinned control must fail closed.
        bad_pinned = pinned_for('tA', 42, rich_first, same_hit, div_miss, 2, ref_near)
        bad_pinned['split'] = dict(bad_pinned['split'], top1=0)
        with self.assertRaisesRegex(ValueError, 'split control drift'):
            self.cb.replay_seed(
                'tA', 42, rich_first, same_hit, div_miss, 2, perms, ref_near,
                FakePocket(fp_rich), bad_pinned, torsions=4)

        # Full summary across two targets x two seeds including no_pose and incomplete.
        pocket = FakePocket(fp_rich)
        triples = [
            self.cb.replay_seed('tA', 42, rich_first, same_hit, div_miss, 2, perms, ref_near, pocket,
                                pinned_for('tA', 42, rich_first, same_hit, div_miss, 2, ref_near), 4),
            self.cb.replay_seed('tA', 43, empty_first, same_miss, div_hit, 2, perms, ref_near, pocket,
                                pinned_for('tA', 43, empty_first, same_miss, div_hit, 2, ref_near), 4),
            self.cb.replay_seed('tB', 42, bad_first, same_hit, div_miss, 2, perms, ref_near, pocket,
                                pinned_for('tB', 42, bad_first, same_hit, div_miss, 2, ref_near), 9),
            self.cb.replay_seed('tB', 43, rich_first, same_miss, div_hit, 1, perms, ref_near, pocket,
                                pinned_for('tB', 43, rich_first, same_miss, div_hit, 1, ref_near), 9),
        ]
        summary = self.cb.summarize(triples, [42, 43], 'dev')
        by_key = {(r['group'], r['reference']): r for r in summary}
        self.assertEqual(set(by_key), {('all', 'split'), ('all', 'diverse2'),
                                       ('0-7', 'split'), ('0-7', 'diverse2'),
                                       ('8+', 'split'), ('8+', 'diverse2')})
        all_split = by_key['all', 'split']
        self.assertEqual(all_split['planned'], 4)
        self.assertEqual(all_split['failed'], 1)
        self.assertEqual(all_split['first_incomplete'], 1)
        self.assertEqual(all_split['first_no_pose'], 1)
        self.assertEqual(all_split['chose_split'], 2)
        self.assertEqual(all_split['chose_diverse'], 2)
        self.assertEqual(all_split['contact_calls'], 6)
        self.assertEqual(pocket.contacts, 6)
        self.assertFalse(all_split['gpu_claimed'])
        self.assertEqual(all_split['top1'], 2)
        self.assertEqual(all_split['control_top1'], 1)
        self.assertEqual(by_key['all', 'diverse2']['control_top1'], 2)

    def test_real_pocket_fp_integration_counts_contacts(self):
        from scipy.spatial import cKDTree
        import pocket_frames as pf

        pocket = pf.Pocket.__new__(pf.Pocket)
        pocket.rec = [('ALA1', 'C', False, False, 0, True, (0.0, 0.0, 0.0)),
                      ('ASP2', 'OA', False, True, -1, False, (3.0, 0.0, 0.0))]
        pocket.tree = cKDTree([x[-1] for x in pocket.rec])
        pocket.donor = [('UNL', 'C', True, False, 1, True, (0.0, 0.0, 0.0))]
        pocket.receiver = pocket.donor
        pocket.probes = pocket.contacts = pocket.changed = 0

        pool = [make_pose(-7, 0, 0, 3.0), make_pose(-6, 0, 1, 0.0)]
        res = self.cb.decide(make_run(42), pool, np.array([[0]]), pocket)
        self.assertEqual((res['chosen'], res['reason'], res['contact_calls'], pocket.contacts),
                         ('diverse2', 'low_structures', 2, 2))
        self.assertGreaterEqual(res['archive_contacts'], 1)


if __name__ == '__main__':
    unittest.main()
