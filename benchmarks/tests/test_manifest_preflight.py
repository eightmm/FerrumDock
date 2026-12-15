"""CPU checks for the manifest preflight benchmark, using stub executables only."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

path = Path(__file__).resolve().parents[1] / "manifest_preflight.py"
spec = importlib.util.spec_from_file_location("manifest_preflight", path)
preflight = importlib.util.module_from_spec(spec)
spec.loader.exec_module(preflight)

# Finds the duplicate itself, so a manifest without one cannot pass.
REJECT = """
value = json.load(open(args["--manifest"]))
tasks = value["tasks"] if isinstance(value, dict) else value
seen = set()
for task in tasks:
    if task["task_id"] in seen:
        sys.stderr.write(f"error: duplicate task_id '{task['task_id']}'\\n")
        sys.exit(2)
    seen.add(task["task_id"])
"""


class ManifestPreflight(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def stub(self, body):
        binary = self.root / "stub"
        binary.write_text(f"#!{sys.executable} -S\nimport json, os, sys\n"
                          "assert sys.argv[1] == 'screen'\n"
                          "args = dict(zip(sys.argv[2::2], sys.argv[3::2]))\n"
                          "assert args['--backend'] == 'cpu'\n" + body)
        binary.chmod(0o755)
        return binary

    def run_main(self, binary, *extra):
        out = self.root / "report.json"
        out.unlink(missing_ok=True)
        with contextlib.redirect_stderr(io.StringIO()):
            code = preflight.main(["--binary", str(binary), "--out", str(out),
                                   "--tasks", "4", "--repeats", "2", *extra])
        return code, json.loads(out.read_text())

    def test_both_forms_carry_one_late_duplicate_and_are_deterministic(self):
        tasks = {}
        for form in preflight.FORMS:
            files = [self.root / f"{form}-{copy}" for copy in range(2)]
            for file in files:
                preflight.write_manifest(file, 5, form)
            self.assertEqual(files[0].read_bytes(), files[1].read_bytes())
            tasks[form] = json.loads(files[0].read_text())
        self.assertEqual(tasks["object"], {"schema_version": "fd-screen-manifest-v1",
                                           "tasks": tasks["array"]})
        rows = tasks["array"]
        ids = [row["task_id"] for row in rows]
        self.assertEqual((len(rows), len(set(ids[:-1])), ids[-1]), (5, 4, ids[0]))
        self.assertEqual(len({row["ligand"] for row in rows}), 5)
        for row in rows:
            self.assertEqual(set(row), {"task_id", "receptor", "ligand", "box_json", "seed"})

    def test_count_and_byte_caps_stop_before_any_launch(self):
        marker = self.root / "launched"
        binary = self.stub(f"open({str(marker)!r}, 'w')\n" + REJECT)
        for count in ("1", str(preflight.MAX_TASKS + 1)):
            code, report = self.run_main(binary, "--tasks", "4", count)
            self.assertEqual((code, report["status"], report["rows"]), (1, "failed", []))
            self.assertIn("outside", report["error"])
        exact = self.root / "exact"
        preflight.write_manifest(exact, 4, "array")
        size = exact.stat().st_size
        with mock.patch.object(preflight, "MAX_MANIFEST_BYTES", size):
            preflight.write_manifest(self.root / "at-cap", 4, "array")
        with mock.patch.object(preflight, "MAX_MANIFEST_BYTES", size - 1):
            code, report = self.run_main(binary)
        self.assertEqual((code, report["rows"]), (1, []))
        self.assertIn("manifest bytes", report["error"])
        self.assertFalse(marker.exists())

    def test_expected_rejection_is_recorded_as_preflight_only(self):
        binary = self.stub(REJECT)
        code, report = self.run_main(binary)
        self.assertEqual((code, report["status"], report["scope"]), (0, "passed", "preflight_only"))
        self.assertEqual(report["binary_sha256"], preflight.digest(binary))
        self.assertEqual([row["form"] for row in report["rows"]], ["array", "object"])
        for row in report["rows"]:
            manifest = self.root / row["form"]
            preflight.write_manifest(manifest, 4, row["form"])
            self.assertEqual((row["tasks"], row["input_bytes"], row["input_sha256"], len(row["runs"])),
                             (4, manifest.stat().st_size, preflight.digest(manifest), 2))
            self.assertGreater(row["elapsed_seconds"]["min"], 0)
            self.assertGreater(row["root_path_bytes"], len(tempfile.gettempdir()))
        with self.assertRaises(FileExistsError):
            preflight.main(["--binary", str(binary), "--out", str(self.root / "report.json")])

    def test_any_other_outcome_fails_without_a_timing_summary(self):
        outcomes = {
            "success": "sys.exit(0)",
            "wrong exit": REJECT.replace("sys.exit(2)", "sys.exit(1)"),
            "wrong diagnostic": "sys.stderr.write('error: invalid JSON\\n'); sys.exit(2)",
            "extra diagnostic": "sys.stderr.write('warning\\n')\n" + REJECT,
            "stdout": "print('row', flush=True)\n" + REJECT,
            "signal": "os.kill(os.getpid(), 9)",
            "output directory": "os.mkdir(args['--out-dir'])\n" + REJECT,
            "stray file": "open(args['--out-dir'] + '.lock', 'w')\n" + REJECT,
        }
        for name, body in outcomes.items():
            with self.subTest(name):
                code, report = self.run_main(self.stub(body))
                self.assertEqual((code, report["status"]), (1, "failed"))
                self.assertIn("preflight rejection", report["error"])
                self.assertEqual(report["rows"][0]["outcome"], "failed")
                self.assertNotIn("elapsed_seconds", report["rows"][0])

    def test_rss_is_per_child_and_unresolved_at_the_launcher_floor(self):
        preflight.write_manifest(self.root / "manifest.json", 4, "array")
        work = self.root / "work"
        work.mkdir()
        (self.root / "manifest.json").rename(work / "manifest.json")
        extra = preflight.launcher_peak_bytes() + (64 << 20)
        large = preflight.run_once(self.stub(f"data = b'x' * {extra}\n" + REJECT), work)
        self.assertGreater(large["peak_rss_bytes"], extra)
        small = preflight.run_once(self.stub(REJECT), work)
        self.assertLess(small["wait4_maxrss_bytes"], extra)
        with mock.patch.object(preflight, "launcher_peak_bytes", return_value=1 << 50):
            self.assertIsNone(preflight.run_once(self.stub(REJECT), work)["peak_rss_bytes"])

    def test_non_linux_is_rejected(self):
        with mock.patch.object(preflight.sys, "platform", "darwin"):
            code, report = self.run_main(self.stub(REJECT))
        self.assertEqual((code, report["rows"]), (1, []))
        self.assertIn("Linux", report["error"])


if __name__ == "__main__":
    unittest.main()
