"""Synthetic-metadata tests for paired PoseBusters v2 receipt comparison (no structures, no runs).

Receipts follow the #209 runner contract (fd-posebusters-v2-metrics-v2) at unit scale:
basename-only manifest/binary, binary SHA, frozen roster receipt, run_scope, input_failed.
"""
from collections import Counter
import hashlib
import importlib.util
import json
import lzma
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

PB_DIR = Path(__file__).resolve().parents[1] / "posebusters_v2"
spec = importlib.util.spec_from_file_location("compare_posebusters_v2", PB_DIR / "compare_posebusters_v2.py")
CMP = importlib.util.module_from_spec(spec)
sys.modules["compare_posebusters_v2"] = CMP
spec.loader.exec_module(CMP)

SEEDS = (42, 43)
TARGETS = [("1ABC_AAA", "0-2", False), ("2ABC_BBB", "3-6", False),
           ("3ABC_CCC", "3-6", True), ("4ABC_DDD", "13+", False)]
T1, T2, T3, T4 = (t for t, _, _ in TARGETS)
EXTRA_INPUTS = ("ligand_graph_map.json", "crystal_ligand_heavy.json", "ref_sdf", "rec_pdb")


def d64(*parts) -> str:
    return hashlib.sha256(":".join(map(str, parts)).encode()).hexdigest()


def prepared_digests(tid):
    return {n: d64(tid, n) for n in CMP.PREPARED_FILES}


def rec(tid, seed, status="completed", hit=False, top9=None, wall=1.0, evals=100, **kw):
    prepared = status not in CMP.PREP_ONLY_STATUSES
    r = {
        "target_id": tid, "seed": seed, "status": status, "backend": "cpu", "scoring": "vina",
        "optimizer": "opt00", "resident_mc": False, "pdb_id": tid[:4], "ccd_id": tid[5:],
        "prep_status": "prepared" if prepared else status,
        "prepared_sha256": prepared_digests(tid) if prepared else {},
        "input_sha256": {},
    }
    if prepared and status != "input_failed":
        r["input_sha256"] = {**prepared_digests(tid), **{n: d64(tid, n) for n in EXTRA_INPUTS}}
    if status == "completed":
        r.update(wall_seconds=wall, exit_code=0, poses_sha256=d64("poses", tid, seed, wall),
                 run_manifest_sha256=d64("man", tid, seed, wall), engine_schema="fd-dock-run-v1",
                 search_execution="cpu", ptx_sha256=None, search_seconds=wall / 2,
                 total_evaluations=evals, symmetry_method=CMP.MEASURED_SYMMETRY_METHOD,
                 top1_sym_rmsd=1.0 if hit else 5.0, top1_pb_valid=True,
                 top9_joint=hit if top9 is None else top9)
    elif status == "input_failed":
        r["failure_reason"] = "target artifact validation: ValueError"
    elif status in ("timeout", "dock_failed"):
        r.update(wall_seconds=wall, failure_reason="dock execution: TimeoutExpired")
    r.update(kw)
    return r


def seal(summary_path: Path, records: list[dict]) -> None:
    """Rewrite the record file and bring summary digest/aggregates in line (for mutation tests)."""
    rp = summary_path.parent / "runs.jsonl.xz"
    with lzma.open(rp, "wt") as fh:
        fh.writelines(json.dumps(r, sort_keys=True) + "\n" for r in records)
    s = json.loads(summary_path.read_text())
    s["records_sha256"] = hashlib.sha256(rp.read_bytes()).hexdigest()
    s["aggregates"]["overall"]["n_planned"] = len(records)
    s["aggregates"]["overall"]["status_counts"] = dict(Counter(r["status"] for r in records))
    s["plan_coverage"]["records"] = len(records)
    summary_path.write_text(json.dumps(s))


class Env:
    """Shared frozen inputs (manifest + roster bytes) plus per-arm receipts under one root."""

    def __init__(self, root: Path, prep_failed=()):
        self.root = root
        self.prep_failed = tuple(prep_failed)
        self.roster = root / "roster.txt"
        self.roster.write_bytes("\n".join(t for t, _, _ in TARGETS).encode() + b"\n")
        self.manifest = root / "manifest.json"
        self.manifest.write_text(json.dumps({
            "schema": CMP.MANIFEST_SCHEMA, "prep_arm": "rust_native",
            "targets": [{"target_id": t, "torsion_stratum": s, "exact_pdb_overlap": o,
                         "prep_status": "prep_failed" if t in prep_failed else "prepared",
                         "prepared_sha256": {} if t in prep_failed else prepared_digests(t)}
                        for t, s, o in TARGETS],
        }))

    def receipt(self, name, hits=(), *, salt=None, over=None, modern=True, failed=(), input_failed=(),
                prep_failed=None, evals=100, record_over=None):
        prep_failed = self.prep_failed if prep_failed is None else prep_failed
        d = self.root / name
        d.mkdir()
        wall_base = 1.0 + (int(d64(salt or name)[:4], 16) % 997) / 1000.0
        recs = []
        for t, _, _ in TARGETS:
            for s in SEEDS:
                if t in prep_failed:
                    recs.append(rec(t, s, status="prep_failed"))
                elif (t, s) in failed:
                    recs.append(rec(t, s, status="timeout", wall=180.0))
                elif (t, s) in input_failed:
                    recs.append(rec(t, s, status="input_failed"))
                else:
                    r = rec(t, s, hit=(t, s) in hits, wall=wall_base, evals=evals)
                    if not modern:
                        for k in ("prepared_sha256", "input_sha256", "poses_sha256", "run_manifest_sha256",
                                  "engine_schema", "resident_mc", "total_evaluations", "search_execution"):
                            r.pop(k)
                        r.update(execution="cpu", evaluations=evals)
                    recs.append(r)
        for r in recs:
            r.update((record_over or {}).get((r["target_id"], r["seed"]), {}))
        rpath = d / "runs.jsonl.xz"
        with lzma.open(rpath, "wt") as fh:
            fh.writelines(json.dumps(r, sort_keys=True) + "\n" for r in recs)
        summary = {
            "schema": CMP.SUMMARY_SCHEMA, "backend": "cpu", "scoring": "vina", "optimizer": "opt00",
            "seeds": list(SEEDS), "posebusters_version": "0.6.0", "prep_arm": "rust_native",
            "resident_mc": False,
            "aggregates": {"overall": {"n_planned": len(recs), "top1_joint": {},
                                       "status_counts": dict(Counter(r["status"] for r in recs))}},
        }
        if modern:
            summary.update({
                "metrics_version": CMP.METRICS_VERSION, "generated_utc": "2026-12-11T00:00:00Z",
                "manifest_path": self.manifest.name,
                "manifest_sha256": hashlib.sha256(self.manifest.read_bytes()).hexdigest(),
                "ferrumdock_bin": "ferrumdock", "ferrumdock_bin_sha256": d64("bin", name),
                "records_sha256": hashlib.sha256(rpath.read_bytes()).hexdigest(),
                "expected_roster": {"name": self.roster.name, "count": len(TARGETS),
                                    "sha256": hashlib.sha256(self.roster.read_bytes()).hexdigest()},
                "run_scope": "full_cohort", "full_cohort_target_count": len(TARGETS),
                "selected_target_count": len(TARGETS),
                "requested_exhaustiveness": 0, "requested_mc_steps": 0, "requested_local_evals": 0,
                "num_modes": 9, "timeout_s": 180,
                "resident_mc_policy": {"requested": False, "resolved": False, "reason": "not-requested"},
                "plan_coverage": {"coverage": "partial", "exact_roster_checked": True,
                                  "roster_membership_checked": True, "selected_targets": len(TARGETS),
                                  "records": len(recs)},
                "posebusters_helper_restarts": 0,
            })
        else:
            summary["manifest_path"] = str(self.manifest)
        summary.update(over or {})
        sp = d / "summary.json"
        sp.write_text(json.dumps(summary))
        return sp

    def cmp(self, a, b, **kw):
        kw.setdefault("prepared_manifest", self.manifest)
        kw.setdefault("expected_roster", self.roster)
        return CMP.compare(a, b, expected_targets=len(TARGETS), expected_seeds=SEEDS, n_draws=200, **kw)


class Base(unittest.TestCase):
    prep_failed = ()

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.env = Env(self.root, self.prep_failed)

    def mutate(self, name, fn, **kw):
        sp = self.env.receipt(name, **kw)
        recs = [json.loads(line) for line in lzma.open(sp.parent / "runs.jsonl.xz", "rt")]
        fn(recs)
        seal(sp, recs)
        return sp


class TestPairedReceipts(Base):
    def test_unknown_overlap_is_not_a_nonoverlap_control(self):
        manifest = json.loads(self.env.manifest.read_text())
        for target in manifest['targets']:
            target.pop('exact_pdb_overlap')
        self.env.manifest.write_text(json.dumps(manifest))
        out = self.env.cmp(self.env.receipt('a'), self.env.receipt('b'))
        self.assertEqual(out['exact_pdb_nonoverlap_top1_joint']['n_targets'], 0)
        self.assertEqual(out['endpoints']['top1_joint']['n_targets'], len(TARGETS))
        for i, (key, bad) in enumerate([('exact_pdb_overlap', 0), ('torsion_stratum', '8+')]):
            manifest['targets'][0][key] = bad
            self.env.manifest.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(CMP.ReceiptError, 'invalid .* in prepared manifest'):
                self.env.cmp(self.env.receipt(f'a{i}'), self.env.receipt(f'b{i}'))
            del manifest['targets'][0][key]

    def test_signed_target_level_differences_and_strata(self):
        a = self.env.receipt("a", {(T1, 42), (T2, 42)})
        b = self.env.receipt("b", {(T1, 42), (T1, 43), (T3, 42), (T3, 43)}, failed={(T4, 42)})
        out = self.env.cmp(a, b)
        e = out["endpoints"]["top1_joint"]
        # a rates: T1 .5, T2 .5, T3 0, T4 0 ; b: T1 1, T2 0, T3 1, T4 0
        self.assertEqual(e["mean_diff_b_minus_a_pct"], 25.0)
        self.assertEqual((e["targets_b_better"], e["targets_a_better"], e["targets_tied"]), (2, 1, 1))
        self.assertEqual(len(e["ci95_diff_pct"]), 2)
        st = out["by_torsion_stratum_top1_joint"]
        self.assertEqual(st["3-6"]["n_targets"], 2)
        self.assertEqual(st["3-6"]["mean_diff_b_minus_a_pct"], 25.0)
        self.assertNotIn("7-12", st)
        self.assertEqual(out["exact_pdb_nonoverlap_top1_joint"]["n_targets"], 3)
        self.assertEqual(out["seed_level_top1_joint_discordance"]["b_only"], 3)

    def test_failed_rows_stay_in_denominator_and_effort_unknown_reported(self):
        a = self.env.receipt("a")
        b = self.env.receipt("b", failed={(T1, 42), (T1, 43)})
        out = self.env.cmp(a, b)
        arm = out["arms"]["b"]
        self.assertEqual(out["cohort"]["n_rows_per_arm"], 8)
        self.assertEqual(arm["status_counts"]["timeout"], 2)
        self.assertEqual(arm["effort"]["rows_effort_unknown"], 2)
        self.assertEqual(arm["effort"]["raw_evaluations_sum_known"], 600)
        self.assertIsNone(arm["effort"]["cap_enforced"])
        self.assertEqual(arm["per_arm_summary"]["n_planned"], 8)

    def test_observed_failed_work_counts_and_unavailable_is_not_zero(self):
        def failed_row(tid, seed, manifest, **kw):
            path = self.root / "engine_manifest.json"
            path.unlink(missing_ok=True)
            if manifest is not None:
                path.write_text(manifest)
            return rec(tid, seed, status="dock_failed", exit_code=1,
                       failure_reason="nonzero exit or missing poses.pdbqt",
                       symmetry_status=CMP.MEASURED_SYMMETRY_METHOD,
                       **CMP.RUN._failure_receipt(path, 1), **kw)

        def work(evals, search_ms=60000):
            return json.dumps({
                "schema_version": "fd-dock-run-v1", "status": "no_valid_pose", "exit_code": 1,
                "configuration": {"search_execution": "host-mc"}, "timing_ms": {"search_ms": search_ms},
                "effort": {"total_evaluations": evals, "energy_only_evaluations": 0},
            })

        def arm(name, failed, evals=100):
            def fn(recs):
                for i, r in enumerate(recs):
                    key = (r["target_id"], r["seed"])
                    if key in failed:
                        recs[i] = failed_row(*key, failed[key], wall=90.0)
                    else:
                        r.update(wall_seconds=10.0 + i, search_seconds=float(i), total_evaluations=evals)
            return self.mutate(name, fn, hits={(t, s) for t, _, _ in TARGETS for s in SEEDS})

        keys = [(t, s) for t, _, _ in TARGETS for s in SEEDS]
        a = self.env.receipt("a", set(keys))

        # One valid receipt: a miss in every planned denominator, but its work is observed.
        path = arm("valid", {keys[0]: work(100)})
        with lzma.open(path.parent / "runs.jsonl.xz", "rt") as fh:
            row = json.loads(fh.readline())
        self.assertEqual((row["engine_receipt"], row["engine_status"], row["engine_inconsistency"]),
                         ("valid", "no_valid_pose", []))
        out = self.env.cmp(a, path)
        b = out["arms"]["b"]
        self.assertEqual(out["cohort"]["n_rows_per_arm"], 8)
        self.assertEqual(b["status_counts"], {"completed": 7, "dock_failed": 1})
        self.assertEqual(out["seed_level_top1_joint_discordance"]["a_only"], 1)
        summary = b["per_arm_summary"]
        self.assertEqual((summary["top1_joint"]["hits"], summary["top1_joint"]["planned"]), (7, 8))
        self.assertEqual(out["endpoints"]["top1_joint"]["mean_rate_b_pct"], 87.5)
        self.assertEqual((b["effort"]["rows_with_evaluations"], b["effort"]["raw_evaluations_sum_known"]), (8, 800))
        match = out["pairing"]["work_match"]
        self.assertEqual((match["status"], match["rows_both_known"], match["rows_equal"]), ("observed_equal", 8, 8))
        self.assertIsNone(match["cap_enforced"])
        self.assertIsNone(b["effort"]["cap_enforced"])
        self.assertEqual(out["pairing"]["work_cap"]["status"], "unavailable")
        self.assertEqual(out["pairing"]["arm_identity"]["status"], "unavailable")
        # search_seconds 1..7 for completed rows plus the failed row's 60 s
        self.assertEqual(b["time"]["search_median_s"], 4.5)
        self.assertEqual((summary["search_median_s"], summary["search_timed"]), (4.0, 7))
        # walls 11..17 plus the failed row's 90 s: both populations include it
        self.assertEqual((b["time"]["rows_with_wall"], b["time"]["wall_median_s"], summary["wall_median_s"]),
                         (8, 14.5, 14.5))

        out = self.env.cmp(a, arm("differs", {keys[0]: work(101)}))
        self.assertEqual(out["pairing"]["work_match"]["status"], "observed_different")

        # Absent and invalid receipts: 7/7 known pairs agree, which is still not agreement.
        for name, manifest, receipt in (("absent", None, "absent"), ("invalid", "{", "invalid")):
            path = arm(name, {keys[0]: manifest})
            with lzma.open(path.parent / "runs.jsonl.xz", "rt") as fh:
                self.assertEqual(json.loads(fh.readline())["engine_receipt"], receipt)
            out = self.env.cmp(a, path)
            b = out["arms"]["b"]
            match = out["pairing"]["work_match"]
            self.assertEqual((match["status"], match["rows_both_known"], match["rows_equal"]), ("unknown", 7, 7), name)
            self.assertEqual((b["effort"]["rows_with_evaluations"], b["effort"]["rows_effort_unknown"],
                              b["effort"]["raw_evaluations_sum_known"]), (7, 1, 700), name)
            self.assertEqual(b["time"]["search_median_s"], 4.0, name)  # None is not a 0 s measurement
            self.assertEqual((b["time"]["wall_median_s"], b["per_arm_summary"]["wall_median_s"]), (14.5, 14.5), name)
            self.assertEqual(b["per_arm_summary"]["top1_joint"]["planned"], 8, name)

        # A reported zero is a known value; it never matches an unavailable one.
        zero = arm("zero", {keys[0]: work(0)}, evals=0)
        gone = arm("gone", {keys[0]: None}, evals=0)
        out = self.env.cmp(zero, gone)
        self.assertEqual(out["arms"]["a"]["effort"]["rows_with_evaluations"], 8)
        match = out["pairing"]["work_match"]
        self.assertEqual((match["status"], match["rows_both_known"], match["rows_equal"]), ("unknown", 7, 7))

    def test_no_winner_and_labels_are_claimed_only(self):
        a = self.env.receipt("a", {(T1, 42)})
        b = self.env.receipt("b", over={"algorithm_label": "fancy"})
        out = self.env.cmp(a, b)
        self.assertNotIn("winner", json.dumps(out).lower().replace("no winner", ""))
        self.assertEqual(out["arms"]["b"]["claimed_labels"]["algorithm_label"], "fancy")
        self.assertEqual(out["arms"]["b"]["execution_values"], ["cpu"])

    def test_records_sha_mismatch_rejected(self):
        a = self.env.receipt("a", over={"records_sha256": "0" * 64})
        b = self.env.receipt("b")
        with self.assertRaisesRegex(CMP.ReceiptError, "SHA mismatch"):
            self.env.cmp(a, b)

    def test_partial_or_duplicate_cohort_rejected(self):
        a = self.env.receipt("a")
        drop = self.mutate("p", lambda recs: recs.pop())
        dup = self.mutate("d", lambda recs: recs.append(dict(recs[0])))
        for bad in (drop, dup):
            with self.assertRaises(CMP.ReceiptError, msg=bad):
                self.env.cmp(a, bad)

    def test_wrong_cohort_size_and_seeds_rejected(self):
        a, b = self.env.receipt("a"), self.env.receipt("b")
        with self.assertRaisesRegex(CMP.ReceiptError, "cohort size|expected 308"):
            CMP.compare(a, b, prepared_manifest=self.env.manifest, expected_roster=self.env.roster,
                        expected_seeds=SEEDS, n_draws=10)
        with self.assertRaisesRegex(CMP.ReceiptError, "seeds"):
            CMP.compare(a, b, prepared_manifest=self.env.manifest, expected_roster=self.env.roster,
                        expected_targets=4, n_draws=10)  # default 5 seeds

    def test_protocol_and_manifest_mismatch_rejected(self):
        a = self.env.receipt("a")
        with self.assertRaisesRegex(CMP.ReceiptError, "scoring"):
            self.env.cmp(a, self.env.receipt("o", over={"scoring": "ad4"}))  # rows say 'vina'
        other = self.env.receipt("o2", over={"num_modes": 5})
        with self.assertRaisesRegex(CMP.ReceiptError, "num_modes"):
            self.env.cmp(a, other)
        with self.assertRaisesRegex(CMP.ReceiptError, "opt00"):
            self.env.cmp(a, self.env.receipt("n", over={"optimizer": "opt01"}))
        with self.assertRaisesRegex(CMP.ReceiptError, "prepared manifest SHA differs"):
            self.env.cmp(a, self.env.receipt("m", over={"manifest_sha256": d64("other manifest")}))

    def test_unknown_status_and_negative_rmsd_rejected(self):
        a = self.env.receipt("a")
        for name, upd in (
            ("st", {"status": "running"}), ("neg", {"top1_sym_rmsd": -1.0}),
            ("nan", {"top1_sym_rmsd": float("nan")}), ("pb", {"top1_pb_valid": "yes"}),
            ("cnt", {"total_evaluations": -1}), ("cnt2", {"total_evaluations": 1.5}),
        ):
            sp = self.mutate(name, lambda recs, upd=upd: recs[0].update(upd))
            with self.assertRaises(CMP.ReceiptError, msg=name):
                self.env.cmp(a, sp)

    def test_self_and_byte_identical_pairs_rejected(self):
        a = self.env.receipt("a", {(T1, 42)}, salt="same")
        with self.assertRaisesRegex(CMP.ReceiptError, "self/byte-identical"):
            self.env.cmp(a, a)
        b = self.env.receipt("b", {(T1, 42)}, salt="same")  # exact content replay
        with self.assertRaisesRegex(CMP.ReceiptError, "self/byte-identical"):
            self.env.cmp(a, b)

    def test_identical_endpoint_metrics_of_distinct_runs_are_allowed(self):
        a = self.env.receipt("a", {(T1, 42)}, salt="run-one")
        b = self.env.receipt("b", {(T1, 42)}, salt="run-two", over={"ferrumdock_bin_sha256": d64("bin2")})
        out = self.env.cmp(a, b)
        self.assertEqual(out["endpoints"]["top1_joint"]["mean_diff_b_minus_a_pct"], 0.0)
        self.assertTrue(out["pairing"]["binary_sha256_differs"])

    def test_prep_status_must_match_manifest(self):
        a = self.env.receipt("a")
        b = self.mutate("b", lambda recs: recs[0].update(status="prep_failed", prep_status="prep_failed"))
        with self.assertRaisesRegex(CMP.ReceiptError, "prep_status"):
            self.env.cmp(a, b)

    def test_unmeasured_symmetry_completed_row_is_a_miss_not_an_error(self):
        a = self.env.receipt("a", {(T1, 42)})
        b = self.mutate("b", lambda recs: recs[0].update(
            symmetry_method="identity_only", top1_sym_rmsd=None, top9_joint=None))
        out = self.env.cmp(a, b)
        self.assertEqual(out["arms"]["b"]["symmetry_unmeasured_completed_rows"], 1)
        self.assertEqual(out["seed_level_top1_joint_discordance"]["a_only"], 1)
        bad = self.mutate("c", lambda recs: recs[0].update(symmetry_method="identity_only"))
        with self.assertRaisesRegex(CMP.ReceiptError, "unmeasured symmetry"):
            self.env.cmp(a, bad)

    def test_bootstrap_rejects_nonpositive_draws(self):
        for bad in (0, -5, True, 2.5):
            with self.assertRaises(ValueError, msg=bad):
                CMP.bootstrap_paired_diff([0.1], bad)

    def test_bootstrap_is_deterministic(self):
        d = [0.5, -0.5, 0.0, 1.0]
        self.assertEqual(CMP.bootstrap_paired_diff(d, 300), CMP.bootstrap_paired_diff(d, 300))
        self.assertIsNone(CMP.bootstrap_paired_diff([]))


class TestLegacyReceipts(Base):
    def test_historical_schema_needs_opt_in_and_is_flagged(self):
        a = self.env.receipt("a", modern=False)
        b = self.env.receipt("b", modern=False, failed={(T1, 42)})
        with self.assertRaisesRegex(CMP.ReceiptError, "historical"):
            self.env.cmp(a, b)
        out = self.env.cmp(a, b, allow_historical=True, prepared_manifest=None, expected_roster=None)
        arm = out["arms"]["a"]
        self.assertFalse(arm["records_sha256_verified"])
        self.assertTrue(arm["legacy"])
        self.assertEqual(arm["verification"], "historical_unverifiable")
        self.assertTrue(out["pairing"]["legacy_receipt_present"])
        self.assertTrue(out["pairing"]["observational"])
        self.assertEqual(out["pairing"]["prepared_artifacts"]["status"], "unavailable")
        self.assertEqual(arm["effort"]["raw_evaluations_sum_known"], 800)

    def test_mixed_legacy_and_modern_rejected(self):
        a = self.env.receipt("a", modern=False)
        b = self.env.receipt("b")
        with self.assertRaisesRegex(CMP.ReceiptError, "mixed legacy"):
            self.env.cmp(a, b, allow_historical=True)


class TestModernRunnerContract(Base):
    prep_failed = (T4,)

    def test_modern_full_contract_shape_cwd_independent(self):
        """input_failed terminal, prep-only rows, basename-only fields; valid same-cohort pair from any cwd."""
        a = self.env.receipt("a", {(T1, 42)}, prep_failed={T4}, input_failed={(T3, 42)})
        b = self.env.receipt("b", {(T1, 42), (T2, 43)}, prep_failed={T4}, input_failed={(T3, 43)})
        sa = json.loads(a.read_text())
        self.assertEqual(sa["manifest_path"], "manifest.json")
        self.assertEqual(sa["ferrumdock_bin"], "ferrumdock")
        self.assertEqual(sa["run_scope"], "full_cohort")
        other = tempfile.TemporaryDirectory()
        self.addCleanup(other.cleanup)
        cwd = os.getcwd()
        os.chdir(other.name)
        self.addCleanup(os.chdir, cwd)
        out = self.env.cmp(a, b)
        self.assertEqual(out["arms"]["a"]["status_counts"],
                         {"completed": 5, "input_failed": 1, "prep_failed": 2})
        self.assertEqual(out["arms"]["b"]["verification"], "modern_verified")
        self.assertEqual(out["arms"]["a"]["binary"], {"name": "ferrumdock", "sha256": d64("bin", "a")})
        self.assertEqual(out["cohort"]["n_rows_per_arm"], 8)
        self.assertEqual(out["endpoints"]["top1_joint"]["mean_diff_b_minus_a_pct"], 12.5)
        pair = out["pairing"]
        self.assertTrue(pair["observational"])
        self.assertFalse(pair["legacy_receipt_present"])
        self.assertEqual(pair["work_match"]["status"], "unknown")  # this fixture's input_failed/prep_failed rows have no evaluations
        self.assertEqual(pair["prepared_artifacts"]["status"], "observed_equal_partial")
        self.assertEqual(pair["input_artifacts"]["rows_both_available"], 4)
        self.assertEqual(pair["work_cap"]["status"], "unavailable")
        self.assertEqual(pair["arm_identity"]["status"], "unavailable")

    def test_explicit_inputs_are_required_and_bound_by_sha(self):
        a, b = self.env.receipt("a"), self.env.receipt("b", {(T1, 42)})
        with self.assertRaisesRegex(CMP.ReceiptError, "explicit prepared manifest"):
            self.env.cmp(a, b, prepared_manifest=None)
        with self.assertRaisesRegex(CMP.ReceiptError, "frozen author roster"):
            self.env.cmp(a, b, expected_roster=None)
        with self.assertRaisesRegex(CMP.ReceiptError, "prepared manifest SHA differs"):
            self.env.cmp(a, b, prepared_manifest=self.root / "a" / "summary.json")
        edited = self.root / "edited.json"
        doc = json.loads(self.env.manifest.read_text())
        doc["prep_arm"] = "other"
        edited.write_text(json.dumps(doc))
        with self.assertRaisesRegex(CMP.ReceiptError, "prepared manifest SHA differs"):
            self.env.cmp(a, b, prepared_manifest=edited)

    def test_roster_bytes_ids_and_pin_checked(self):
        a, b = self.env.receipt("a"), self.env.receipt("b", {(T1, 42)})
        reordered = self.root / "roster2.txt"
        reordered.write_bytes(b"\n".join(t.encode() for t, _, _ in reversed(TARGETS)) + b"\n")
        with self.assertRaisesRegex(CMP.ReceiptError, "roster bytes differ"):
            self.env.cmp(a, b, expected_roster=reordered)
        with self.assertRaisesRegex(CMP.ReceiptError, "pinned"):
            self.env.cmp(a, b, expected_roster_sha256="b" * 64)
        pin = hashlib.sha256(self.env.roster.read_bytes()).hexdigest()
        self.assertEqual(self.env.cmp(a, b, expected_roster_sha256=pin)["arms"]["a"]["roster_sha256"], pin)
        # receipts consistently bound to a roster whose ids differ from the manifest
        swapped = self.root / "roster3.txt"
        swapped.write_bytes(b"\n".join([b"9ZZZ_XXX"] + [t.encode() for t, _, _ in TARGETS[1:]]) + b"\n")
        sha = hashlib.sha256(swapped.read_bytes()).hexdigest()
        er = {"name": "roster3.txt", "count": 4, "sha256": sha}
        a2 = self.env.receipt("a2", over={"expected_roster": er})
        b2 = self.env.receipt("b2", {(T1, 42)}, over={"expected_roster": er})
        with self.assertRaisesRegex(CMP.ReceiptError, "differ from the frozen expected roster"):
            self.env.cmp(a2, b2, expected_roster=swapped)

    def test_modern_requires_declared_identities(self):
        a = self.env.receipt("a")
        for missing in ("manifest_sha256", "posebusters_version", "resident_mc", "metrics_version",
                        "ferrumdock_bin_sha256", "run_scope", "expected_roster"):
            b = self.env.receipt("b_" + missing)
            s = json.loads(b.read_text())
            del s[missing]
            b.write_text(json.dumps(s))
            with self.assertRaises(CMP.ReceiptError, msg=missing):
                self.env.cmp(a, b)

    def test_scope_metrics_and_basename_contract(self):
        a = self.env.receipt("a")
        for name, over, pat in (
            ("smoke", {"run_scope": "smoke"}, "run_scope"),
            ("metrics", {"metrics_version": "fd-posebusters-v2-metrics-v1"}, "metrics_version"),
            ("abs_manifest", {"manifest_path": str(self.env.manifest)}, "basename"),
            ("abs_bin", {"ferrumdock_bin": "/usr/bin/ferrumdock"}, "basename"),
            ("count", {"selected_target_count": 3}, "target counts"),
            ("exact", {"plan_coverage": {"exact_roster_checked": False, "selected_targets": 4}}, "exact frozen roster"),
        ):
            b = self.env.receipt("b_" + name, over=over)
            with self.assertRaisesRegex(CMP.ReceiptError, pat, msg=name):
                self.env.cmp(a, b)
        c = self.env.receipt("c", over={"metrics_version": "fd-posebusters-v2-metrics-v1"})
        with self.assertRaises(CMP.ReceiptError):
            self.env.cmp(c, self.env.receipt("d"))

    def test_row_digests_bound_to_manifest_and_inputs(self):
        a = self.env.receipt("a")

        def set_prepared(recs):
            recs[0]["prepared_sha256"]["box.json"] = d64("tampered")

        def set_input(recs):
            recs[0]["input_sha256"]["ligand.fdmol"] = d64("tampered")

        def drop_input(recs):
            del recs[0]["input_sha256"]["box.json"]

        def bad_resident(recs):
            recs[0]["resident_mc"] = True

        def input_failed_no_reason(recs):
            recs[0].update(status="input_failed", input_sha256={})
            recs[0].pop("failure_reason", None)

        for name, fn, pat in (
            ("prep", set_prepared, "manifest-declared"), ("inp", set_input, "does not match"),
            ("drop", drop_input, "does not match"), ("res", bad_resident, "resident_mc"),
            ("nr", input_failed_no_reason, "failure_reason"),
        ):
            with self.assertRaisesRegex(CMP.ReceiptError, pat, msg=name):
                self.env.cmp(a, self.mutate("b_" + name, fn))

    def test_raw_evaluations_and_digests_are_observed_not_validated(self):
        a = self.env.receipt("a", {(T1, 42)}, prep_failed={T4})
        b = self.env.receipt("b", prep_failed={T4}, evals=200)
        p = self.env.cmp(a, b)["pairing"]
        self.assertEqual(p["work_match"]["status"], "unknown")  # prep-failed rows have no evaluations
        (self.root / "x").mkdir()
        env2 = Env(self.root / "x")
        a2 = env2.receipt("a2", {(T1, 42)})
        b2 = env2.receipt("b2", evals=200)
        p2 = env2.cmp(a2, b2)["pairing"]
        self.assertEqual(p2["work_match"]["status"], "observed_different")
        self.assertIsNone(p2["work_match"]["cap_enforced"])
        self.assertEqual(p2["prepared_artifacts"]["status"], "observed_equal")
        self.assertEqual(p2["input_artifacts"]["status"], "observed_equal")
        c2 = env2.receipt("c2", {(T2, 42)})
        self.assertEqual(env2.cmp(a2, c2)["pairing"]["work_match"]["status"], "observed_equal")
        # AD4-style rows report joint + energy-only counts and no total
        d2 = self.mutate_in(env2, "d2", lambda recs: [
            r.update(total_evaluations=None, joint_evaluations=60, energy_only_evaluations=40)
            for r in recs if r["status"] == "completed"])
        self.assertEqual(env2.cmp(a2, d2)["pairing"]["work_match"]["status"], "observed_equal")
        e2 = self.mutate_in(env2, "e2", lambda recs: recs[0]["input_sha256"].update(rec_pdb=d64("other")))
        self.assertEqual(env2.cmp(a2, e2)["pairing"]["input_artifacts"]["status"], "observed_different")
        self.assertEqual(env2.cmp(a2, e2)["pairing"]["prepared_artifacts"]["status"], "observed_equal")

    def mutate_in(self, env, name, fn):
        sp = env.receipt(name)
        recs = [json.loads(line) for line in lzma.open(sp.parent / "runs.jsonl.xz", "rt")]
        fn(recs)
        seal(sp, recs)
        return sp


class TestSummaryAggregateHonesty(Base):
    def _full_receipt(self, name, hits=(), *, failed=(), record_over=None, agg_fn=None):
        """Modern receipt with full RUN.aggregate_all blocks and row subgroup metadata."""
        meta = {t: {"torsion_stratum": st, "exact_pdb_overlap": ov} for t, st, ov in TARGETS}
        merged = {(t, s): {**meta[t], **(record_over or {}).get((t, s), {})}
                  for t, _, _ in TARGETS for s in SEEDS}
        sp = self.env.receipt(name, hits, failed=failed, record_over=merged)
        recs = [json.loads(line) for line in lzma.open(sp.parent / "runs.jsonl.xz", "rt")]
        s = json.loads(sp.read_text())
        s["aggregates"] = CMP.RUN.aggregate_all(recs, expected_pb=True)
        if agg_fn is not None:
            agg_fn(s["aggregates"])
        sp.write_text(json.dumps(s))
        return sp

    def test_honest_full_aggregates_and_symmetry_conventions(self):
        a = self._full_receipt("a", {(T1, 42)})
        # Completed row with unmeasured symmetry is a non-hit and increments unavailable,
        # while top1_pb_valid stays measured; failed check counts are preserved.
        b = self._full_receipt(
            "b", {(T1, 42), (T2, 42)}, failed={(T4, 43)},
            record_over={
                (T3, 42): {"symmetry_method": "identity_only", "top1_sym_rmsd": None, "top9_joint": None,
                           "top1_pb_valid": True},
                (T3, 43): {"top1_pb_valid": False, "top1_pb_failed_checks": ["clash"]},
            },
        )
        out = self.env.cmp(a, b)
        self.assertEqual(out["arms"]["b"]["symmetry_unmeasured_completed_rows"], 1)

        # Dishonest symmetry accounting: hiding unavailable or counting unmeasured row as hit fails closed.
        for name, mutate in (
            ("unavail", lambda agg: agg["overall"]["top1_joint"].update(unavailable=0)),
            ("sym_hit", lambda agg: agg["overall"]["top1_joint"].update(hits=3, pct=37.5)),
            ("sym_map", lambda agg: agg["overall"]["symmetry_methods"].update(identity_only=0)),
            ("pb_fail", lambda agg: agg["overall"]["top1_pb_failed_checks"].update(clash=2)),
        ):
            bad = self._full_receipt(
                "bad_" + name, {(T1, 42), (T2, 42)}, failed={(T4, 43)},
                record_over={
                    (T3, 42): {"symmetry_method": "identity_only", "top1_sym_rmsd": None, "top9_joint": None,
                               "top1_pb_valid": True},
                    (T3, 43): {"top1_pb_valid": False, "top1_pb_failed_checks": ["clash"]},
                },
                agg_fn=mutate,
            )
            with self.assertRaisesRegex(CMP.ReceiptError, "summary aggregates", msg=name):
                self.env.cmp(a, bad)

        # Omitted symmetry_method on a row preserves legacy-measured convention ("unrecorded" in symmetry_methods).
        def drop_sym(recs):
            recs[0].pop("symmetry_method", None)
        c = self.mutate("c", drop_sym, hits={(T1, 42)})
        recs = [json.loads(line) for line in lzma.open(c.parent / "runs.jsonl.xz", "rt")]
        s = json.loads(c.read_text())
        s["aggregates"] = {"overall": CMP.RUN.summarize_records(recs, expected_pb=True)}
        c.write_text(json.dumps(s))
        self.assertEqual(self.env.cmp(a, c)["arms"]["b"]["symmetry_unmeasured_completed_rows"], 0)

    def test_dishonest_counts_endpoints_and_subgroups_rejected(self):
        a = self._full_receipt("a", {(T1, 42)})
        cases = (
            ("n_targets", lambda agg: agg["overall"].update(n_targets=3)),
            ("n_completed", lambda agg: agg["overall"].update(n_completed=7)),
            ("n_failed", lambda agg: agg["overall"].update(n_failed=1)),
            ("search_timed", lambda agg: agg["overall"].update(search_timed=0)),
            ("search_unavail", lambda agg: agg["overall"].update(search_unavailable=1)),
            ("hits", lambda agg: agg["overall"]["top1_joint"].update(hits=2)),
            ("planned", lambda agg: agg["overall"]["top1_joint"].update(planned=7)),
            ("pct", lambda agg: agg["overall"]["top1_joint"].update(pct=25.0)),
            ("ci_inv", lambda agg: agg["overall"]["top1_joint"].update(ci95_pct=[50.0, 10.0])),
            ("ci_hi", lambda agg: agg["overall"]["top1_joint"].update(ci95_pct=[0.0, 101.0])),
            ("ci_plausible", lambda agg: agg["overall"]["top1_joint"].update(ci95_pct=[1.0, 31.0])),
            ("time", lambda agg: agg["overall"].update(wall_median_s=0.0001)),
            ("top9_hits", lambda agg: agg["overall"]["top9_joint"].update(hits=2)),
            ("sym_hits", lambda agg: agg["overall"]["top1_sym_le_2"].update(hits=2)),
            ("pb_hits", lambda agg: agg["overall"]["top1_pb_valid"].update(hits=7)),
            ("direct_unavail", lambda agg: agg["overall"]["top1_direct_le_2"].update(unavailable=1)),
            ("nonoverlap_hits", lambda agg: agg["exact_pdb_nonoverlap"]["top1_joint"].update(hits=2)),
            ("nonoverlap_n", lambda agg: agg["exact_pdb_nonoverlap"].update(n_planned=8)),
            ("prepared_only", lambda agg: agg["prepared_only"].update(n_planned=7)),
            ("stratum_hits", lambda agg: agg["by_torsion_stratum"]["0-2"]["top1_joint"].update(hits=2)),
            ("stratum_missing", lambda agg: agg["by_torsion_stratum"].pop("13+")),
            ("stratum_extra", lambda agg: agg["by_torsion_stratum"].update({"7-12": {}})),
        )
        for name, mutate in cases:
            bad = self._full_receipt("b_" + name, {(T1, 42)}, agg_fn=mutate)
            with self.assertRaisesRegex(CMP.ReceiptError, "summary aggregates", msg=name):
                self.env.cmp(a, bad)

        # Record subgroup metadata cannot disagree with the manifest on modern rows.
        for name, upd in (("stratum", {"torsion_stratum": "13+"}), ("overlap", {"exact_pdb_overlap": True})):
            bad = self.mutate("rec_" + name, lambda recs, upd=upd: recs[0].update(upd))
            with self.assertRaisesRegex(CMP.ReceiptError, "differs from manifest", msg=name):
                self.env.cmp(a, bad)

    def test_malformed_blocks_and_null_distinguished_from_missing(self):
        a = self.env.receipt("a", {(T1, 42)})
        for name, over, pat in (
            ("agg_list", {"aggregates": ["bad"]}, "aggregates must be a JSON object"),
            ("agg_null", {"aggregates": None}, "aggregates must be a JSON object"),
            ("overall_list", {"aggregates": {"overall": ["bad"]}}, "overall must be a JSON object"),
            ("overall_null", {"aggregates": {"overall": None}}, "overall must be a JSON object"),
            ("top1_skip", {"aggregates": {"overall": {"n_planned": 8, "status_counts": {"completed": 8},
                                                      "top1_joint": None}}}, "skip-pb"),
            ("top1_str", {"aggregates": {"overall": {"n_planned": 8, "status_counts": {"completed": 8},
                                                     "top1_joint": "fake"}}}, "top1_joint must be a JSON object"),
            ("n_comp_null", {"aggregates": {"overall": {"n_planned": 8, "status_counts": {"completed": 8},
                                                        "top1_joint": {}, "n_completed": None}}}, "n_completed"),
            ("top9_null", {"aggregates": {"overall": {"n_planned": 8, "status_counts": {"completed": 8},
                                                      "top1_joint": {}, "top9_joint": None}}}, "top9_joint"),
            ("hits_null", {"aggregates": {"overall": {"n_planned": 8, "status_counts": {"completed": 8},
                                                      "top1_joint": {"hits": None}}}}, "top1_joint.hits"),
            ("planned_null", {"aggregates": {"overall": {"n_planned": 8, "status_counts": {"completed": 8},
                                                         "top1_joint": {"planned": None}}}}, "top1_joint.planned"),
            ("pct_null", {"aggregates": {"overall": {"n_planned": 8, "status_counts": {"completed": 8},
                                                     "top1_joint": {"pct": None}}}}, "top1_joint.pct"),
            ("nonov_null", {"aggregates": {"overall": {"n_planned": 8, "status_counts": {"completed": 8},
                                                       "top1_joint": {}}, "exact_pdb_nonoverlap": None}}, "nonoverlap"),
            ("prep_null", {"aggregates": {"overall": {"n_planned": 8, "status_counts": {"completed": 8},
                                                      "top1_joint": {}}, "prepared_only": None}}, "prepared_only"),
            ("strata_null", {"aggregates": {"overall": {"n_planned": 8, "status_counts": {"completed": 8},
                                                        "top1_joint": {}}, "by_torsion_stratum": None}}, "stratum"),
            ("stratum_val", {"aggregates": {"overall": {"n_planned": 8, "status_counts": {"completed": 8},
                                                        "top1_joint": {}},
                                            "by_torsion_stratum": {"0-2": None, "3-6": {}, "13+": {}}}}, "0-2"),
        ):
            b = self.env.receipt("m_" + name, over=over)
            with self.assertRaisesRegex(CMP.ReceiptError, pat, msg=name):
                self.env.cmp(a, b)

    def test_bool_counts_rejected_everywhere(self):
        a = self._full_receipt("a", {(T1, 42)})
        # 1 hit and 1 timeout so True == 1 and False == 0 would pass plain == checks.
        for name, mutate in (
            ("status_bool", lambda agg: agg["overall"]["status_counts"].update(timeout=True)),
            ("hits_bool", lambda agg: agg["overall"]["top1_joint"].update(hits=True)),
            ("unavail_bool", lambda agg: agg["overall"]["top1_joint"].update(unavailable=False)),
            ("n_failed_bool", lambda agg: agg["overall"].update(n_failed=True)),
            ("search_unavail_bool", lambda agg: agg["overall"].update(search_unavailable=False)),
        ):
            bad = self._full_receipt("bool_" + name, {(T1, 42)}, failed={(T4, 43)}, agg_fn=mutate)
            with self.assertRaisesRegex(CMP.ReceiptError, "summary aggregates", msg=name):
                self.env.cmp(a, bad)

        # 1-target x 1-seed cohort: True == 1 on top-level/plan_coverage/overall counts must still fail.
        one_dir = self.root / "one"
        one_dir.mkdir()
        roster = one_dir / "roster.txt"
        roster.write_bytes(f"{T1}\n".encode())
        manifest = one_dir / "manifest.json"
        manifest.write_text(json.dumps({
            "schema": CMP.MANIFEST_SCHEMA, "prep_arm": "rust_native",
            "targets": [{"target_id": T1, "torsion_stratum": "0-2", "exact_pdb_overlap": False,
                         "prep_status": "prepared", "prepared_sha256": prepared_digests(T1)}],
        }))

        def make_one(name, over):
            d = one_dir / name
            d.mkdir()
            r = rec(T1, 42, hit=True, wall=1.5 if name == "a" else 2.5)
            rp = d / "runs.jsonl.xz"
            with lzma.open(rp, "wt") as fh:
                fh.write(json.dumps(r, sort_keys=True) + "\n")
            s = {
                "schema": CMP.SUMMARY_SCHEMA, "backend": "cpu", "scoring": "vina", "optimizer": "opt00",
                "seeds": [42], "posebusters_version": "0.6.0", "prep_arm": "rust_native", "resident_mc": False,
                "metrics_version": CMP.METRICS_VERSION, "manifest_path": manifest.name,
                "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
                "ferrumdock_bin": "ferrumdock", "ferrumdock_bin_sha256": d64("bin", name),
                "records_sha256": hashlib.sha256(rp.read_bytes()).hexdigest(),
                "expected_roster": {"name": roster.name, "count": 1,
                                    "sha256": hashlib.sha256(roster.read_bytes()).hexdigest()},
                "run_scope": "full_cohort", "full_cohort_target_count": 1, "selected_target_count": 1,
                "num_modes": 9,
                "plan_coverage": {"exact_roster_checked": True, "selected_targets": 1, "records": 1, "planned_rows": 1},
                "aggregates": {"overall": {"n_planned": 1, "n_targets": 1, "n_completed": 1, "n_failed": 0,
                                           "status_counts": {"completed": 1},
                                           "top1_joint": {"hits": 1, "planned": 1, "pct": 100.0}}},
            }
            over(s)
            sp = d / "summary.json"
            sp.write_text(json.dumps(s))
            return sp

        a1 = make_one("a", lambda s: None)
        for name, mutate in (
            ("sel", lambda s: s.update(selected_target_count=True)),
            ("full", lambda s: s.update(full_cohort_target_count=True)),
            ("cov_sel", lambda s: s["plan_coverage"].update(selected_targets=True)),
            ("cov_rec", lambda s: s["plan_coverage"].update(records=True)),
            ("cov_plan", lambda s: s["plan_coverage"].update(planned_rows=True)),
            ("n_planned", lambda s: s["aggregates"]["overall"].update(n_planned=True)),
            ("planned", lambda s: s["aggregates"]["overall"]["top1_joint"].update(planned=True)),
        ):
            b1 = make_one("b_" + name, mutate)
            with self.assertRaises(CMP.ReceiptError, msg=name):
                CMP.compare(a1, b1, prepared_manifest=manifest, expected_roster=roster,
                            expected_targets=1, expected_seeds=(42,), n_draws=20)

    def test_historical_receipts_keep_legacy_flexibility_but_reject_malformed_and_bool(self):
        # Legit historical receipt with pre-metrics-v2 top1_joint denominator still loads with allow_historical.
        a = self.env.receipt("ha", {(T1, 42)}, modern=False, over={"aggregates": {"overall": {
            "n_planned": 8, "status_counts": {"completed": 8},
            "top1_joint": {"hits": 1, "planned": 7, "pct": 14.29},
        }}})
        b = self.env.receipt("hb", {(T1, 42), (T2, 42)}, modern=False, failed={(T4, 42)})
        out = self.env.cmp(a, b, allow_historical=True, prepared_manifest=None, expected_roster=None)
        self.assertTrue(out["pairing"]["legacy_receipt_present"])

        # Malformed blocks and bool status counts fail closed even on historical receipts.
        bad_struct = self.env.receipt("hc", modern=False, over={"aggregates": []})
        with self.assertRaisesRegex(CMP.ReceiptError, "aggregates must be a JSON object"):
            self.env.cmp(a, bad_struct, allow_historical=True, prepared_manifest=None, expected_roster=None)
        bad_bool = self.env.receipt("hd", modern=False, failed={(T4, 42)})
        s = json.loads(bad_bool.read_text())
        s["aggregates"]["overall"]["status_counts"] = {"completed": 7, "timeout": True}
        bad_bool.write_text(json.dumps(s))
        with self.assertRaisesRegex(CMP.ReceiptError, "summary aggregates"):
            self.env.cmp(a, bad_bool, allow_historical=True, prepared_manifest=None, expected_roster=None)


class TestCli(Base):
    def run_cli(self, a, b, *extra):
        cwd = tempfile.TemporaryDirectory()
        self.addCleanup(cwd.cleanup)
        cli = [sys.executable, str(PB_DIR / "compare_posebusters_v2.py"), "--summary-a", str(a),
               "--summary-b", str(b), "--prepared-manifest", str(self.env.manifest),
               "--expected-targets", "4", "--seeds", "42", "43", "--n-draws", "50", *extra]
        return subprocess.run(cli, cwd=cwd.name, capture_output=True, text=True)

    def test_cli_shared_inputs_from_arbitrary_cwd(self):
        a = self.env.receipt("a", {(T1, 42)})
        b = self.env.receipt("b", {(T1, 42), (T2, 42)})
        proc = self.run_cli(a, b, "--expected-roster", str(self.env.roster))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        out = json.loads(proc.stdout)
        self.assertEqual(out["endpoints"]["top1_joint"]["targets_b_better"], 1)
        self.assertEqual(out["pairing"]["work_cap"]["status"], "unavailable")

    def test_cli_refuses_without_frozen_roster_or_at_default_cohort(self):
        a, b = self.env.receipt("a"), self.env.receipt("b", {(T1, 42)})
        proc = self.run_cli(a, b)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("frozen author roster", proc.stderr)
        proc = subprocess.run([sys.executable, str(PB_DIR / "compare_posebusters_v2.py"), "--summary-a", str(a),
                               "--summary-b", str(b), "--prepared-manifest", str(self.env.manifest),
                               "--expected-roster", str(self.env.roster)], capture_output=True, text=True)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("seeds", proc.stderr)


if __name__ == "__main__":
    unittest.main()
