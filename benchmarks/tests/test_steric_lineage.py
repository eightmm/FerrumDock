"""Trace joins must preserve identities even when two branches have the same ancestor."""
import csv
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import steric_lineage as lineage  # noqa: E402


class PublishedReplay(unittest.TestCase):
    def test_ancestry_and_direct_hits_against_the_prior_cpu_study(self):
        results = Path(__file__).resolve().parents[1] / "results"
        prior = results / "steric_cooperative_cpu_2026-12-15"
        study = results / "steric_lineage_cpu_2026-12-16"
        attempts = {}
        with (study / "by_target.tsv").open() as stream:
            for row in csv.DictReader(stream, delimiter="\t"):
                attempts.setdefault(row["target"], []).append(row)
        self.assertEqual(len(attempts), 82)
        rows = [r for group in attempts.values() for r in group]
        self.assertEqual(sum(r["level"] != "1.0" for r in rows), 687)
        self.assertEqual([sum(0 < int(r["first_hit"]) <= k for r in rows) for k in (1, 3, 9)],
                         [284, 356, 394])
        for name in ("by_target.tsv", "extra_panel.tsv"):
            with (prior / name).open() as stream:
                for old in csv.DictReader(stream, delimiter="\t"):
                    group = attempts.pop(old["target"])
                    self.assertEqual([int(r["seed"]) for r in group], list(range(42, 52)))
                    self.assertTrue(all(r["status"] == "ok" for r in group))
                    self.assertEqual("".join(r["first_hit"] for r in group), old["sc_first_hit_ranks"])
                    self.assertEqual(sum(int(r["evaluations"]) for r in group), int(old["sc_evaluations"]))
        self.assertFalse(attempts)


class Contribution(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        dock = self.root / "dock"
        dock.mkdir()
        self.cfg = lineage.bench.parse_args(["--ferrumdock", "fd", "--out", "out",
                                             "--fd-steric-comparison-cap", "101"])
        # The queue parent has no emitted row. Its promotion subsequently donates to slot 8.
        self.promotion = dict(version=1, seed=42, ligand_identity_hash=2**64 - 1, candidate_id=29,
                              chain=1, slot=1, proposal_index=1, parent_id=17, root_id=2,
                              original_walker=1, current_level=0, source_level=1, source_epoch=0,
                              restart_generation=0, promotion_generation=1,
                              event="checkpoint_promotion", source="independent",
                              search_objective=-7.12345678)
        self.donor_child = dict(self.promotion, candidate_id=33, chain=8, slot=8, proposal_index=3,
                                parent_id=29, event="suffix_mc", source="bank", restart_generation=1)
        self.fresh = dict(self.promotion, candidate_id=30, chain=0, slot=0, original_walker=0,
                          source_level=0, root_id=30, parent_id=None, source_epoch=None,
                          restart_generation=1, promotion_generation=0, event="fresh_restart",
                          source="fresh")
        scores = (b"rank\tcandidate_id\tchain_id\tproposal_index\tsearch_objective\tfeasible\n"
                  b"1\t33\t8\t3\t-7.123457\ttrue\n2\t29\t1\t1\t-7.123457\ttrue\n")
        (dock / "scores.tsv").write_bytes(scores)
        policy = lineage.bench.COOPERATIVE
        self.receipt = dict(policy=policy, ranking_lambda=1.0, evaluation_cap=101,
                            joint_evaluations=98, unused_evaluations=3, initialization_evaluations=16,
                            mutation_evaluations=73, fresh_restart_evaluations=2,
                            initialization_attempts=16, mutation_attempts=20,
                            bank_restarts_installed=1, bank_underfill=0,
                            checkpoint_promotion_evaluations=7, terminal_promotion_evaluations=0,
                            slot_lambdas_repeating=[1., .8, .6, .4], hard_archive_entries=3,
                            checkpoint_promotions_qualified=1, terminal_promotions_qualified=0,
                            fresh_restarts_installed=1, fresh_slots=[0, 4], bank_slots=[8, 12],
                            checkpoint_fraction=[2, 3])
        self.run = dict(
            schema_version="fd-dock-run-v1", status="completed", objective=dict(scoring_profile="vina"),
            inputs=dict(ligand=dict(pdbqt_sha256="f" * 64)), steric_cooperative=self.receipt,
            effort=dict(total_evaluations=98, feasible_candidates_observed=3, num_modes_written=2),
            configuration=dict(seed=42, backend="cpu", optimizer="opt00", cpu_threads=1,
                               exhaustiveness=16, search_evaluation_budget=101, mc_steps_per_chain=7,
                               local_max_evaluations=128, num_modes=9, search_strategy=policy),
            timing_ms=dict(grid_build_ms=1, search_ms=2, write_ms=0, total_ms=3),
            poses=[dict(rank=i, candidate_id=r["candidate_id"], chain_id=r["slot"],
                        proposal_index=r["proposal_index"], feasible=True, search_objective=-7.123457)
                   for i, r in enumerate([self.donor_child, self.promotion], 1)],
            artifacts=[dict(path="scores.tsv", bytes=len(scores), sha256=hashlib.sha256(scores).hexdigest())])

    def audit(self, *rows, code=0):
        (self.root / "dock/manifest.json").write_text(json.dumps(self.run))
        (self.root / "stderr.log").write_text("diagnostic\n" + "".join(
            "FD_STERIC_LINEAGE\t" + json.dumps(row) + "\n"
            for row in (rows or [self.promotion, self.fresh, self.donor_child])))
        return lineage.audit_lineage(self.root, 42, self.cfg, exit_code=code)

    def test_bank_child_and_parent_share_one_root(self):
        result = self.audit()
        self.assertEqual(result["eligible"]["roots"], 2)
        self.assertEqual(result["published"]["roots"], 1)
        self.assertEqual(result["published"]["source_levels"], [0, 2, 0, 0])
        self.assertEqual(result["top1"]["sources"], {"bank": 1})
        self.assertEqual(result["top1"]["events"], {"suffix_mc": 1})
        digest = hashlib.sha256((self.root / "stderr.log").read_bytes()).hexdigest()
        self.assertEqual(result["stderr_sha256"], digest)

    def test_hard_observations_and_inconsistent_ancestors(self):
        init = dict(self.fresh, event="initialization", source="independent", restart_generation=0,
                    root_id=1, candidate_id=1, proposal_index=0)
        prefix = dict(init, event="prefix_mc", parent_id=1, proposal_index=9, source_epoch=1,
                      candidate_id=25)
        self.receipt["hard_archive_entries"] = self.run["effort"]["feasible_candidates_observed"] = 5
        rows = [init, prefix, self.promotion, self.fresh, self.donor_child]
        self.assertEqual(self.audit(*rows)["eligible"]["roots"], 3)
        for key, bad in (("initialization_attempts", 0), ("mutation_attempts", 1),
                         ("bank_restarts_installed", 0), ("bank_underfill", 2)):
            old = self.receipt[key]
            self.receipt[key] = bad
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "attempts|bank restarts"):
                self.audit(*rows)
            self.receipt[key] = old
        for i, fields, reason in ((2, dict(root_id=1), "root owner"),
                                  (1, dict(root_id=3, parent_id=4), "initial root"),
                                  (4, dict(parent_id=30), "ancestry")):
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                self.audit(*rows[:i], dict(rows[i], **fields), *rows[i + 1:])
        with self.assertRaisesRegex(ValueError, "suffix root"):
            self.audit(*rows[:4], dict(prefix, event="suffix_mc", candidate_id=32))

    def test_missing_truncated_or_incompatible_evidence(self):
        self.audit()
        log = self.root / "stderr.log"
        log.write_bytes(log.read_bytes().rstrip())
        with self.assertRaisesRegex(ValueError, "truncated"):
            lineage.audit_lineage(self.root, 42, self.cfg, exit_code=0)
        log.unlink()
        with self.assertRaisesRegex(ValueError, "incomplete"):
            lineage.audit_lineage(self.root, 42, self.cfg, exit_code=0)
        with self.assertRaisesRegex(ValueError, "comparison"):
            lineage.audit_lineage(self.root, 42, None, exit_code=0)
        for key, bad in (("bank_slots", [12, 8]), ("fresh_slots", [False, 4]),
                         ("checkpoint_fraction", [1, 2])):
            old = self.receipt[key]
            self.receipt[key] = bad
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                self.audit()
            self.receipt[key] = old
        del self.receipt["slot_lambdas_repeating"]
        with self.assertRaisesRegex(ValueError, "incomplete"):
            self.audit()

    def test_rejects_unusable_or_cross_run_records(self):
        for fields in (dict(ligand_identity_hash=2**64 - 2), dict(source_level=True), dict(seed=41),
                       dict(parent_id=33), dict(root_id=3), dict(current_level=1),
                       dict(search_objective=float("nan")), dict(search_objective=-7.123451),
                       dict(source_epoch=1), dict(event="terminal_promotion"), dict(chain=12),
                       dict(promotion_generation=0), dict(restart_generation=0)):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                self.audit(self.promotion, self.fresh, dict(self.donor_child, **fields))
        with self.assertRaisesRegex(ValueError, "unsuccessful"):
            self.audit(code=1)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            self.audit(self.promotion, self.donor_child)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.audit(self.promotion, self.promotion, self.donor_child)
        with self.assertRaisesRegex(ValueError, "bank donor"):
            self.audit(dict(self.promotion, event="terminal_promotion"), self.fresh, self.donor_child)
        with self.assertRaisesRegex(ValueError, "fresh restart"):
            self.audit(self.promotion, self.fresh, dict(self.donor_child, source="fresh_fallback",
                                                       root_id=9, original_walker=8, source_level=0,
                                                       promotion_generation=0, parent_id=20))

    def test_rejects_drift_between_receipt_trace_and_scores(self):
        self.receipt["checkpoint_promotions_qualified"] = 0
        with self.assertRaisesRegex(ValueError, "checkpoint_promotion"):
            self.audit()
        self.receipt["checkpoint_promotions_qualified"] = 1
        self.run["poses"][0]["chain_id"] = 0
        with self.assertRaisesRegex(ValueError, "chain_id"):
            self.audit()
        self.run["poses"][0]["chain_id"] = 8
        (self.root / "dock/scores.tsv").write_text("")
        with self.assertRaisesRegex(ValueError, "unbound"):
            self.audit()
