"""Invariant tests of the benchmark comparator protocol (stdlib only).

Expected values in the hand-computed cases are worked out in the comments.
"""
import contextlib
import importlib.util
import io
import json
import math
import random
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("pareto_protocol", HERE / "pareto_protocol.py")
PP = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PP)

DIGESTS = {"A": {"receptor": "a" * 64}, "B": {"receptor": "b" * 64}}


def mk(engine, case, seed, wall, raw, sym=None, status="completed", repeat=0, profile="vina",
       exact=True, digests="auto", evaluations=None):
    d = DIGESTS.get(case) if digests == "auto" else digests
    return PP.run_record(engine, case, seed, repeat, profile, status, wall, raw, sym,
                         None, None, exact, evaluations, d)


def cfg(**kw):
    return PP.Config("base", "cand", **kw)


def hand_runs():
    # (case, seed): baseline (time, raw)  candidate (time, raw)
    table = {("A", 1): ((4, 1.0), (1, 1.2)), ("A", 2): ((8, 3.0), (2, 1.0)),
             ("B", 1): ((2, 1.5), (1.1, 2.5)), ("B", 2): ((6, 1.0), (3, 0.5))}
    runs = []
    for (case, seed), (b, c) in table.items():
        runs.append(mk("base", case, seed, float(b[0]), b[1]))
        runs.append(mk("cand", case, seed, float(c[0]), c[1]))
    return runs


class Metrics(unittest.TestCase):
    def test_matched_quality_counts_every_unit_and_uses_the_geometric_mean(self):
        # Threshold 2.0: A1 both succeed (4/1 = 4), B2 both succeed (6/3 = 2).
        # A2: only candidate (baseline raw 3.0). B1: only baseline (candidate 2.5).
        # Geometric mean sqrt(4*2) = 2.828427, median 3, min 2, max 4.
        entry = PP.analyze(hand_runs(), cfg())["matched_quality"]["by_threshold"]["2"]
        self.assertEqual((entry["units"], entry["both_succeed"], entry["only_candidate_succeeds"],
                          entry["only_baseline_succeeds"], entry["neither_succeeds"]), (4, 2, 1, 1, 0))
        self.assertAlmostEqual(entry["geometric_mean_runtime_ratio"], math.sqrt(8), places=6)
        self.assertEqual((entry["median_runtime_ratio"], entry["min_runtime_ratio"],
                          entry["max_runtime_ratio"]), (3.0, 2.0, 4.0))
        # A tighter threshold changes which units are matched: only B2 (0.5 vs 1.0 <= 1.0).
        tight = PP.analyze(hand_runs(), cfg(quality_thresholds=[1.0]))["matched_quality"]["by_threshold"]["1"]
        self.assertEqual(tight["both_succeed"], 1)
        self.assertEqual(tight["geometric_mean_runtime_ratio"], 2.0)
        # No matched unit: no ratio, with a reason, never 0 or NaN.
        none = PP.analyze(hand_runs(), cfg(quality_thresholds=[0.1]))["matched_quality"]["by_threshold"]["0.1"]
        self.assertIsNone(none["geometric_mean_runtime_ratio"])
        self.assertIn("no unit", none["reason"])

    def test_fixed_time_success_counts_failures_and_is_monotone_in_the_budget(self):
        # Baseline solves A1 (4 s), B1 (2 s), B2 (6 s); candidate A1 (1), A2 (2), B2 (3).
        r = PP.analyze(hand_runs(), cfg(time_budgets_s=(1, 2, 3, 5, 10)))["fixed_time_success"]["by_engine"]
        self.assertEqual([r["base"][k]["rate"] for k in ("1", "2", "3", "5", "10")], [0, .25, .25, .5, .75])
        self.assertEqual([r["cand"][k]["rate"] for k in ("1", "2", "3", "5", "10")], [.25, .5, .75, .75, .75])
        # A failed run is a miss at every budget, and the denominator stays all units.
        runs = hand_runs()
        runs[1] = mk("cand", "A", 1, 1.0, None, status="failed")
        out = PP.analyze(runs, cfg(time_budgets_s=(100,)))["fixed_time_success"]["by_engine"]["cand"]["100"]
        self.assertEqual((out["successes"], out["units"]), (2, 4))
        # Property: success rate never decreases as the budget grows.
        rng = random.Random(3)
        random_runs = []
        for case in "AB":
            for seed in range(1, 8):
                for engine in ("base", "cand"):
                    random_runs.append(mk(engine, case, seed, rng.uniform(0.1, 20.0), rng.uniform(0.2, 4.0)))
        budgets = tuple(sorted(rng.uniform(0.1, 25.0) for _ in range(12)))
        rates = PP.analyze(random_runs, cfg(time_budgets_s=budgets))["fixed_time_success"]["by_engine"]
        for engine in ("base", "cand"):
            series = [rates[engine][f"{b:g}"]["rate"] for b in budgets]
            self.assertEqual(series, sorted(series))

    def test_a_repeat_that_misses_the_budget_fails_the_whole_unit(self):
        runs = hand_runs()
        runs += [mk("base", "A", 1, 9.0, 1.0, repeat=1), mk("cand", "A", 1, 0.9, 1.2, repeat=1)]
        rate = PP.analyze(runs, cfg(time_budgets_s=(5,)))["fixed_time_success"]["by_engine"]["base"]["5"]
        self.assertEqual(rate["successes"], 1, "A1 has a 9 s repeat, so only B1... counts")  # B1 (2 s)

    def test_symmetry_delta_flips_and_inexact_enumeration(self):
        def runs(base_rows):
            out = []
            for i, (raw, sym, exact) in enumerate(base_rows, 1):
                out.append(mk("base", "A", i, 1.0 + i, raw, sym, exact=exact))
                out.append(mk("cand", "A", i, 0.5 + i, raw, raw))
            return out
        rows = [(2.5, 1.0, True), (1.0, 1.0, True), (3.0, 2.5, False)]
        s = PP.analyze(runs(rows), cfg())["symmetry_vs_raw"]["base"]
        # Deltas 1.5, 0, 0.5: mean 0.666667; one flip across 2.0 (2.5 -> 1.0); one inexact.
        self.assertEqual((s["pairs"], s["success_flips_raw_to_sym"], s["inexact_symmetry"]), (3, 1, 1))
        self.assertAlmostEqual(s["mean_delta_angstrom"], 2 / 3, places=6)
        self.assertEqual(s["max_delta_angstrom"], 1.5)
        s2 = PP.analyze(runs(rows), cfg(exclude_inexact_symmetry=True))["symmetry_vs_raw"]["base"]
        self.assertEqual((s2["pairs"], s2["mean_delta_angstrom"]), (2, 0.75))

    def test_seed_variance_uses_the_sample_stdev_and_admits_too_few_seeds(self):
        runs = []
        for seed, wall in zip((1, 2, 3), (1.0, 2.0, 3.0)):
            runs += [mk("base", "A", seed, wall, 1.0), mk("cand", "A", seed, wall + 0.5, 1.0)]
        runs += [mk("base", "B", 1, 5.0, 1.0), mk("cand", "B", 1, 6.0, 1.0)]
        v = PP.analyze(runs, cfg())["seed_variance"]["by_engine"]["base"]
        # times 1,2,3: mean 2, sample stdev 1 (not the population value 0.816497), CV 0.5
        self.assertEqual((v["A"]["wall_seconds"]["mean"], v["A"]["wall_seconds"]["stdev"],
                          v["A"]["wall_seconds"]["cv"]), (2.0, 1.0, 0.5))
        self.assertEqual(v["A"]["rmsd_angstrom"]["stdev"], 0.0)
        self.assertIsNone(v["B"]["wall_seconds"]["stdev"])
        self.assertEqual(v["B"]["wall_seconds"]["reason"], "fewer than 2 seeds")


class Validation(unittest.TestCase):
    @staticmethod
    def valid():
        runs, i = [], 0
        for case in "AB":
            for seed in (1, 2):
                for engine in ("base", "cand"):
                    i += 1
                    runs.append(mk(engine, case, seed, 1.0 + 0.01 * i, 1.0 + 0.001 * i, 0.9))
        return runs

    def problems(self, runs, **kw):
        declared = kw.pop("declared", None)
        with self.assertRaises(PP.ProtocolError) as ctx:
            PP.analyze(runs, cfg(**kw), declared)
        return ctx.exception.problems

    def test_a_valid_input_passes_and_is_unchanged_by_input_order(self):
        runs = self.valid()
        first = PP.to_json(PP.analyze(runs, cfg()))
        shuffled = runs[:]
        random.Random(1).shuffle(shuffled)
        self.assertNotEqual([r["seed"] for r in runs], [r["seed"] for r in shuffled])
        self.assertEqual(first, PP.to_json(PP.analyze(shuffled, cfg())))
        self.assertNotIn("NaN", first)
        self.assertEqual(json.loads(first)["runs_analyzed"], 8)

    def test_mismatched_units_inputs_profiles_and_seeds_are_rejected(self):
        base = self.valid()
        # Candidate ran seed 3 instead of seed 2 for case B.
        wrong_seed = [dict(r, seed=3) if (r["engine"], r["case"], r["seed"]) == ("cand", "B", 2) else r for r in base]
        self.assertTrue(any("differ in case/seed/repeat units" in p for p in self.problems(wrong_seed)))
        # Candidate missing a case entirely.
        self.assertTrue(any("differ" in p for p in self.problems([r for r in base if not (r["engine"] == "cand" and r["case"] == "B")])))
        # A different repeat count is also a different unit set.
        extra = base + [mk("cand", "A", 1, 7.0, 1.0, repeat=1)]
        self.assertTrue(any("differ" in p for p in self.problems(extra)))
        # Different receptor digest for the same case across engines.
        other = [dict(r, input_digests={"receptor": "c" * 64}) if (r["engine"], r["case"]) == ("cand", "A") else r for r in base]
        self.assertTrue(any("different inputs" in p for p in self.problems(other)))
        # Mixed scoring profiles, an unexpected profile, and a missing one.
        mixed = [dict(r, profile="vinardo") if (r["engine"], r["case"], r["seed"]) == ("cand", "A", 1) else r for r in base]
        self.assertTrue(any("mixed scoring profiles" in p for p in self.problems(mixed)))
        self.assertTrue(any("'vinardo' is required" in p for p in self.problems(base, expected_profile="vinardo")))
        self.assertTrue(any("name its scoring profile" in p for p in self.problems([dict(r, profile=None) for r in base])))
        # Digests are mandatory unless explicitly waived, and empty dicts never satisfy strict mode.
        no_digest = [dict(r, input_digests=None) for r in base]
        self.assertTrue(any("digests are required" in p for p in self.problems(no_digest)))
        empty_digest = [dict(r, input_digests={}) for r in base]
        self.assertTrue(any("non-empty string mapping" in p for p in self.problems(empty_digest)))
        PP.analyze(no_digest, cfg(require_input_digests=False))
        # Comparing an engine with itself, or naming an engine that has no runs.
        with self.assertRaises(PP.ProtocolError):
            PP.Config("base", "base")
        self.assertTrue(any("'ghost' has no runs" in p for p in self._ghost(base)))

    def _ghost(self, base):
        with self.assertRaises(PP.ProtocolError) as ctx:
            PP.analyze(base, PP.Config("base", "ghost"))
        return ctx.exception.problems

    def test_inflated_or_duplicated_counts_are_rejected(self):
        base = self.valid()
        dup = base + [dict(base[0])]
        self.assertTrue(any("duplicate run" in p for p in self.problems(dup)))
        # One real measurement relabelled as other seeds: identical timing and quality.
        copied = [r for r in base if r["engine"] != "cand" or r["case"] != "B"]
        template = next(r for r in base if r["engine"] == "cand" and r["case"] == "A")
        copied += [dict(template, case="B", seed=1, input_digests=DIGESTS["B"]),
                   dict(template, case="B", seed=2, input_digests=DIGESTS["B"])]
        self.assertTrue(any("duplicated" in p for p in self.problems(copied)))
        # A declared run count that disagrees with the rows.
        self.assertTrue(any("declared 99 runs but 8 rows" in p for p in self.problems(base, declared=99)))
        self.assertTrue(any("fewer than 9" in p for p in self.problems(base, min_units=9)))

    def test_bad_values_are_rejected_and_all_problems_are_listed_together(self):
        base = self.valid()
        cases = {
            "seed must be an integer": dict(base[0], seed=True),
            "seed must be an integer in 1.": dict(base[1], seed=0),
            "wall time must be finite and positive": dict(base[2], wall_s=float("nan")),
            "wall time must be finite and positive ": dict(base[3], wall_s=-1.0),
            "top1_raw must be finite": dict(base[4], top1_raw=float("inf")),
            "status must be": dict(base[5], status="timeout"),
            "evaluations must be": dict(base[6], evaluations=-5),
            "lacks top1_raw": dict(base[7], top1_raw=None),
            "symmetric RMSD exceeds raw": dict(base[0], seed=1, top1_sym=5.0),
        }
        for needle, row in cases.items():
            runs = [row if r is base[base.index(r)] and False else r for r in base]
            index = next(i for i, r in enumerate(base) if (r["engine"], r["case"], r["seed"]) == (row["engine"], row["case"], row["seed"]) or False) \
                if False else None
            runs = base[:]
            key = (row["engine"], row["case"])
            target = next(i for i, r in enumerate(base) if (r["engine"], r["case"]) == key and r is not None)
            runs[target] = row
            found = self.problems(runs)
            self.assertTrue(any(needle.strip() in p for p in found), f"{needle!r}: {found}")
        # Two independent defects are both reported in one error.
        runs = base[:]
        runs[0] = dict(base[0], wall_s=-1.0)
        runs[1] = dict(base[1], status="oops")
        self.assertGreaterEqual(len(self.problems(runs)), 2)

    def test_config_rejects_unusable_settings(self):
        for kwargs in ({"success_rmsd": 0}, {"success_rmsd": float("nan")}, {"rmsd_kind": "median"},
                       {"time_budgets_s": ()}, {"time_budgets_s": (1, -2)}, {"quality_thresholds": (0,)},
                       {"min_units": 0}):
            with self.assertRaises(PP.ProtocolError, msg=str(kwargs)):
                PP.Config("base", "cand", **kwargs)


class Adapters(unittest.TestCase):
    def report(self):
        argv = ["x", "--scoring", "vina"]
        ok = lambda eng, seed, wall: {
            "engine": eng, "case": "3ptb", "seed": seed, "repeat": 0, "argv": argv, "status": "completed",
            "process_wall_seconds": wall, "wall_seconds_including_validation": wall + 9,
            "output_sha256": "d" * 64,
            "metrics": {"top1_direct": 1.5, "top1_graph_diagnostic": 1.0, "best_direct": 1.2,
                        "best_graph_diagnostic": 1.0, "graph_enumeration_complete": True}}
        failed = {"engine": "fd-opt01", "case": "3ptb", "seed": 2, "repeat": 0, "argv": argv,
                  "status": "failed", "wall_seconds_including_validation": 3.5, "error": "boom"}
        return {"schema": "fd-engine-latency-v1", "cases": {"3ptb": {"receptor": "e" * 64}},
                "runs": [ok("fd-opt00", 1, 2.0), ok("fd-opt01", 1, 1.0), failed, ok("fd-opt00", 2, 2.5)]}

    def test_latency_report_adapter_keeps_failures_profile_and_process_time(self):
        report = self.report()
        report["runs"][0]["effort"] = {"total_evaluations": 98}
        report["runs"][2]["effort"] = {"total_evaluations": 7}
        rows = PP.runs_from_latency_report(report)
        self.assertEqual([r["evaluations"] for r in rows], [98, None, 7, None])
        for bad in ([], {"total_evaluations": True}, {"total_evaluations": -1}):
            report["runs"][0]["effort"] = bad
            with self.subTest(bad=bad), self.assertRaises(PP.ProtocolError):
                PP.runs_from_latency_report(report)
        self.assertEqual(len(rows), 4)
        first = rows[0]
        self.assertEqual((first["profile"], first["wall_s"], first["top1_raw"], first["top1_sym"], first["sym_exact"]),
                         ("vina", 2.0, 1.5, 1.0, True))
        self.assertEqual(first["input_digests"], {"receptor": "e" * 64})
        self.assertEqual((rows[2]["status"], rows[2]["wall_s"], rows[2]["top1_raw"]), ("failed", 3.5, None))
        with self.assertRaises(PP.ProtocolError):
            PP.runs_from_latency_report({"schema": "other"})
        out = PP.analyze(rows, PP.Config("fd-opt00", "fd-opt01"))
        self.assertEqual(out["fixed_time_success"]["by_engine"]["fd-opt01"]["60"]["successes"], 1)

    def test_recorded_fd008_manifest_is_analyzable_for_one_profile(self):
        doc = json.loads((HERE / "fd008_upstream_manifest.json").read_text())
        rows = PP.runs_from_fd008(doc, "vina")
        self.assertTrue(rows and {r["profile"] for r in rows} == {"vina"})
        # No digests are recorded there, so the strict default refuses it.
        with self.assertRaises(PP.ProtocolError) as ctx:
            PP.analyze(rows, PP.Config("vina-1.2.7-cpu8", "ferrumdock-cuda-baseline"))
        self.assertTrue(any("digests are required" in p for p in ctx.exception.problems))
        out = PP.analyze(rows, PP.Config("vina-1.2.7-cpu8", "ferrumdock-cuda-baseline", require_input_digests=False))
        self.assertEqual(out["scoring_profile"], "vina")
        self.assertEqual(out["units"], 12)
        self.assertIn("ferrumdock-cuda-deep", out["ignored_engines"])
        ratio = out["matched_quality"]["by_threshold"]["2"]["geometric_mean_runtime_ratio"]
        self.assertTrue(ratio is None or ratio > 0)
        with self.assertRaises(PP.ProtocolError):
            PP.runs_from_fd008({"schema": "x"}, "vina")
        # Explicit failed rows keep failure status and mixed timing sources are flagged.
        synthetic = {
            "schema": "fd008-upstream-comparison-v1",
            "runs": [
                {"tool": "vina-1.2.7-cpu8", "complex": "3ptb", "profile": "vina", "seed": 42,
                 "total_ms": 500.0, "top1_raw_rmsd_a": 1.1, "status": "failed"},
                {"tool": "ferrumdock-cuda-baseline", "complex": "3ptb", "profile": "vina", "seed": 42,
                 "manifest_total_ms": 100.0, "top1_raw_rmsd_a": 1.2},
            ],
        }
        srows = PP.runs_from_fd008(synthetic, "vina")
        sout = PP.analyze(srows, PP.Config("vina-1.2.7-cpu8", "ferrumdock-cuda-baseline", require_input_digests=False))
        self.assertEqual(sout["fixed_time_success"]["by_engine"]["vina-1.2.7-cpu8"]["60"]["successes"], 0)
        self.assertIn("baseline and candidate timings use different recorded timing fields", sout["limits"])


class Cli(unittest.TestCase):
    def test_cli_writes_atomically_and_refuses_to_overwrite_or_accept_bad_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            report = Adapters().report()
            report["runs"] = [r for r in report["runs"] if r["seed"] == 1]
            path = tmp / "report.json"
            path.write_text(json.dumps(report))
            out = tmp / "result.json"
            argv = ["--report", str(path), "--baseline", "fd-opt00", "--candidate", "fd-opt01", "--out", str(out)]
            self.assertEqual(PP.main(argv), 0)
            self.assertEqual(json.loads(out.read_text())["schema"], PP.SCHEMA)
            self.assertEqual([p.name for p in tmp.iterdir() if p.suffix == ".tmp"], [])
            before = out.read_text()
            with contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(PP.main(argv), 2)
            self.assertIn("refusing to overwrite", err.getvalue())
            self.assertEqual(out.read_text(), before)
            # Mismatched seeds across engines: exit 2, message on stderr, nothing written.
            bad = tmp / "bad.json"
            bad_report = Adapters().report()
            bad_report["runs"] = [r for r in bad_report["runs"] if not (r["engine"] == "fd-opt01" and r["seed"] == 2)]
            bad.write_text(json.dumps(bad_report))
            target = tmp / "bad-result.json"
            with contextlib.redirect_stderr(io.StringIO()) as err:
                code = PP.main(["--report", str(bad), "--baseline", "fd-opt00", "--candidate", "fd-opt01",
                                "--out", str(target)])
            self.assertEqual(code, 2)
            self.assertIn("differ in case/seed/repeat units", err.getvalue())
            self.assertFalse(target.exists())
            # Truncated report missing a seed declared in settings is rejected, and existing .tmp is preserved.
            sidecar_tmp = tmp / "fresh.json.tmp"
            sidecar_tmp.write_text("keep-me")
            truncated = Adapters().report()
            truncated["settings"] = {"cases": ["3ptb"], "seeds": [1, 2], "repeats": 1}
            truncated["engines"] = {"fd-opt00": {}, "fd-opt01": {}}
            truncated["runs"] = [r for r in truncated["runs"] if r["seed"] == 1]
            trunc_path = tmp / "trunc.json"
            trunc_path.write_text(json.dumps(truncated))
            fresh_out = tmp / "fresh.json"
            with contextlib.redirect_stderr(io.StringIO()) as err:
                code = PP.main(["--report", str(trunc_path), "--baseline", "fd-opt00", "--candidate", "fd-opt01",
                                "--out", str(fresh_out)])
            self.assertEqual(code, 2)
            self.assertIn("declared 4 runs", err.getvalue())
            # Verify --out leaves an unrelated <out>.tmp untouched on valid write.
            report["settings"] = {"cases": ["3ptb"], "seeds": [1], "repeats": 1}
            report["engines"] = {"fd-opt00": {}, "fd-opt01": {}}
            path.write_text(json.dumps(report))
            self.assertEqual(PP.main(["--report", str(path), "--baseline", "fd-opt00", "--candidate", "fd-opt01",
                                      "--out", str(fresh_out)]), 0)
            self.assertEqual(sidecar_tmp.read_text(), "keep-me")
            # Missing --out parent directory exits 2 cleanly without traceback.
            missing_parent = tmp / "no-such-dir" / "res.json"
            with contextlib.redirect_stderr(io.StringIO()) as err:
                code = PP.main(["--report", str(path), "--baseline", "fd-opt00", "--candidate", "fd-opt01",
                                "--out", str(missing_parent)])
            self.assertEqual(code, 2)
            self.assertIn("error:", err.getvalue())


if __name__ == "__main__":
    unittest.main()
