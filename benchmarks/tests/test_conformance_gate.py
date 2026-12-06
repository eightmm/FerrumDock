"""Qualification policy tests. The measured Rust matrix runs in its own lane."""

import contextlib
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

SPEC = importlib.util.spec_from_file_location(
    "conformance_gate", Path(__file__).resolve().parents[1] / "conformance_gate.py")
gate = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(gate)
ARTIFACT = "a" * 64
PTX = "b" * 64


def matrix(cpu_only=False):
    rows = []
    for key, case in gate.CASES.items():
        gpu = case.backend == "cuda"
        unrun = cpu_only and gpu
        rows.append(dict(**case.policy(), row_id=key, status="not_run" if unrun else "passed",
                         artifact_digest=ARTIFACT, ptx_sha256=PTX if gpu else None,
                         observed_error=None if unrun else case.absolute,
                         device_evaluated=gpu and not unrun))
    payload = dict(schema_version=gate.SCHEMA, rows=rows, hardware_available=not cpu_only, suite_exit_code=0)
    if not cpu_only:
        payload["cuda_execution"] = dict(
            ptx_sha256=PTX, ptx_source="rust-bundled", kernel_ms=0.1,
            batches_executed=1, driver_version=13000, device_name="test GPU",
        )
    return payload


def validate(data, cpu=False):
    return gate.validate(data, ARTIFACT, PTX, cpu)


def row(data, key):
    return next(r for r in data["rows"] if r["row_id"] == key)


class ConformanceTests(unittest.TestCase):
    def rejected(self, data, reason, cpu=False):
        report = validate(data, cpu)
        self.assertEqual(report["qualification"], "rejected")
        self.assertIn(reason, "\n".join(report["errors"]))

    def test_live_complete_matrix_including_absolute_limits(self):
        report = validate(matrix())
        self.assertEqual(report["qualification"], "live_gpu_qualified")
        self.assertEqual(report["errors"], [])
        self.assertEqual(report["expected_ptx_sha256"], PTX)
        self.assertEqual(len(report["rows"]), 11)

    def test_cpu_label_requires_explicit_opt_out(self):
        self.assertEqual(validate(matrix(True), True)["qualification"], "cpu_only_not_gpu_qualified")
        self.assertEqual(validate(matrix(), True)["qualification"], "cpu_only_not_gpu_qualified")
        self.rejected(matrix(True), "required case did not pass")
        data = matrix()
        for unavailable in (False, None, "false", 1):
            data["hardware_available"] = unavailable
            self.rejected(data, "full qualification requires live GPU hardware")
        del data["hardware_available"]
        self.rejected(data, "hardware_available must be")

    def test_all_required_nonpassing_statuses(self):
        for cpu in (True, False):
            for key in ("score-vina-grid", "cuda-dock"):
                for status in ("failed", "skipped", "ignored", "not_run", "green", None):
                    if cpu and key == "cuda-dock" and status == "not_run":
                        continue
                    with self.subTest(cpu=cpu, key=key, status=status):
                        data = matrix(cpu)
                        row(data, key)["status"] = status
                        self.rejected(data, "required case did not pass", cpu)

    def test_missing_duplicate_unknown_and_downgraded_cases(self):
        data = matrix()
        data["rows"].pop()
        self.rejected(data, "missing row ID cuda-ensemble")
        data["rows"].append(data["rows"][0])
        self.rejected(data, "duplicate row ID")
        for change in ({"row_id": ""}, {"row_id": []}, {"row_id": "unexpected"},
                       {"expected_gate": "optional"}, {"expected_gate": "required_cpu"},
                       {"profile": "ad4"}, {"operation": "mock"}, {"objective_mode": "direct"},
                       {"search_or_optimizer": "none"}, {"backend": "cpu"}):
            with self.subTest(change=change):
                data = matrix()
                row(data, "cuda-dock").update(change)
                self.assertEqual(validate(data)["qualification"], "rejected")

    def test_every_field_required_and_schema_checked(self):
        for key in gate.FIELDS:
            data = matrix()
            del data["rows"][0][key]
            with self.subTest(key=key):
                self.assertTrue(validate(data)["errors"])
        for bad in ([], {}, {"schema_version": "future"}, {"schema_version": gate.SCHEMA, "rows": {}}):
            with self.assertRaises(ValueError):
                validate(bad)
        for rows in ([], [None], [3]):
            self.rejected(dict(matrix(), rows=rows), "missing row ID")

    def test_provenance_and_mock_or_fallback_guards(self):
        for key, field, value, reason in [
            ("cuda-dock", "ptx_sha256", "0"*64, "PTX provenance mismatch"),
            ("cuda-screen", "ptx_sha256", None, "PTX provenance mismatch"),
            ("status", "ptx_sha256", PTX, "PTX provenance mismatch"),
            ("ensemble-singleton", "artifact_digest", "0"*64, "artifact digest mismatch"),
            ("cuda-dock", "artifact_digest", None, "artifact digest mismatch"),
            ("cuda-ensemble", "device_evaluated", False, "device evidence inconsistent"),
            ("cuda-dock", "device_evaluated", 1, "device evidence inconsistent"),
            ("cuda-screen", "device_evaluated", "true", "device evidence inconsistent"),
            ("status", "device_evaluated", True, "device evidence inconsistent"),
        ]:
            with self.subTest(field=field, value=value):
                data = matrix()
                row(data, key)[field] = value
                self.rejected(data, reason)
        for field, value, reason in [("device_evaluated", True, "device evidence"),
                                     ("ptx_sha256", None, "PTX provenance"),
                                     ("observed_error", 0, "unexecuted row")]:
            data = matrix(True)
            row(data, "cuda-screen")[field] = value
            self.rejected(data, reason, True)

    def test_numeric_measurements_and_policy_are_fail_closed(self):
        for bad in (0.02001, -1, "0", True, None, float("nan"), float("inf")):
            data = matrix()
            row(data, "cuda-dock")["observed_error"] = bad
            self.rejected(data, "observed error")
        for bad in (None, 0, {}, {"absolute": True}, {"absolute": -1}, {"absolute": "0"},
                    {"absolute": float("inf")}, {"absolute": 1000}, {"relative": 0}):
            data = matrix()
            row(data, "cuda-dock")["tolerances"] = bad
            self.rejected(data, "tolerances differs")
        data = matrix()
        row(data, "status")["tolerances"] = {"absolute": False}
        self.rejected(data, "invalid absolute tolerance")

    def test_optional_failures_remain_visible_without_downgrading_required_cases(self):
        for status in ("skipped", "failed", "passed"):
            data = matrix()
            extra = dict(row(data, "status"), row_id="optional-detail", expected_gate="optional",
                         status=status, observed_error=0 if status == "passed" else None)
            data["rows"].append(extra)
            self.assertEqual(validate(data)["qualification"], "live_gpu_qualified")
            extra["status"] = "not_run"
            self.rejected(data, "not_run requires", True)

    def test_runtime_device_record_must_agree_with_rows(self):
        device = dict(ptx_sha256=PTX, ptx_source="rust-bundled", kernel_ms=0.1,
                      batches_executed=1, driver_version=13000, device_name="test GPU")
        data = dict(matrix(), cuda_execution=device)
        self.assertFalse(validate(data)["errors"])
        for change in ({"ptx_sha256": ARTIFACT}, {"ptx_source": "mock"}, {"driver_version": 0},
                       {"kernel_ms": 0}, {"batches_executed": False}, {"device_name": ""}):
            self.rejected(dict(data, cuda_execution=dict(device, **change)), "CUDA execution record")
        self.rejected(dict(data, hardware_available=False), "requires observed hardware")
        self.rejected(dict(data, cuda_execution=[]), "CUDA execution record")
        missing_device = matrix()
        del missing_device["cuda_execution"]
        self.rejected(missing_device, "requires a CUDA execution record")
        missing_device["cuda_execution"] = None
        self.rejected(missing_device, "requires a CUDA execution record")

    def test_suite_exit_is_an_independent_gate(self):
        for code in (1, 101, None, False):
            self.rejected(dict(matrix(), suite_exit_code=code), "test process did not exit")
        missing_code = matrix()
        del missing_code["suite_exit_code"]
        self.rejected(missing_code, "requires suite_exit_code == 0")

    def test_json_and_markdown_cli_modes_and_independent_hashes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            binary = root / "binary"
            binary.write_bytes(b"test executable")
            data = matrix(True)
            for r in data["rows"]:
                r["artifact_digest"] = gate.sha256(binary)
                if r["backend"] == "cuda":
                    r["ptx_sha256"] = gate.bundle_sha()
            src = root / "input.json"
            src.write_text(json.dumps(data))
            base = ["--input", str(src), "--artifact", str(binary)]
            out = root / "out.json"
            self.assertEqual(gate.main(base + ["--allow-gpu-not-run", "--out", str(out)]), 0)
            self.assertEqual(json.loads(out.read_text())["qualification"], "cpu_only_not_gpu_qualified")
            self.assertEqual(gate.main(base + ["--require-gpu", "--out", str(out)]), 1)
            self.assertEqual(json.loads(out.read_text())["qualification"], "rejected")
            md = root / "out.md"
            self.assertEqual(gate.main(base + ["--allow-gpu-not-run", "--out", str(md)]), 0)
            for expected in ("cpu_only_not_gpu_qualified", "score-vina-grid", "not_run", "cuda-dock"):
                self.assertIn(expected, md.read_text())
            binary.write_bytes(b"substitution")
            self.assertEqual(gate.main(base + ["--allow-gpu-not-run", "--out", str(out)]), 1)
            self.assertIn("artifact digest mismatch", out.read_text())
            for args in (["--allow-gpu-not-run", "--require-gpu"], ["--out", str(src)],
                         ["--out", str(root / "wrong.txt")]):
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    gate.main(base + args)

    def test_invalid_json_even_in_ignored_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "input"
            for contents in ('{"unused":NaN}', '{"unused":Infinity}', '{"unused":1e999}',
                             '{"rows":[],"rows":[]}', '[bad'):
                file.write_text(contents)
                with self.subTest(contents=contents), self.assertRaises(ValueError):
                    gate.read_json(file)

    def test_ptx_bytes_checked_against_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp) / "manifest.json"
            manifest.write_text(json.dumps({"ptx_sha256": PTX, "ptx_path": "fd_cuda_kernels.ptx"}))
            manifest.with_name("fd_cuda_kernels.ptx").write_bytes(b"changed")
            with mock.patch.object(gate, "BUNDLE", manifest), self.assertRaisesRegex(ValueError, "bundled PTX"):
                gate.bundle_sha()
            manifest.write_text(json.dumps({"ptx_sha256": PTX}))
            with mock.patch.object(gate, "BUNDLE", manifest), self.assertRaisesRegex(ValueError, "ptx_path"):
                gate.bundle_sha()

    def test_staged_artifact_is_pinned_and_prebuilt_runner_bypasses_cargo(self):
        with tempfile.TemporaryDirectory() as tmp:
            artifact = Path(tmp) / "binary"
            artifact.write_bytes(b"first")
            runner = Path(tmp) / "qa-runner"
            def mutate(command, **kwargs):
                self.assertEqual(command, [str(runner), "--test-threads=1"])
                self.assertEqual(kwargs["env"]["FD_WS26_ARTIFACT"], str(artifact))
                artifact.write_bytes(b"second")
                return mock.Mock(returncode=0)
            with mock.patch.object(gate.subprocess, "run", side_effect=mutate):
                with self.assertRaisesRegex(ValueError, "changed during conformance"):
                    gate.collect(artifact, PTX, True, runner, True)

    def test_collection_never_fills_missing_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            artifact = Path(tmp) / "binary"
            artifact.write_bytes(b"binary")
            for cpu in (False, True):
                with mock.patch.object(gate.subprocess, "run") as runner:
                    runner.return_value.returncode = 0
                    data = gate.collect(artifact, PTX, cpu)
                    self.assertEqual("--include-ignored" in runner.call_args.args[0], not cpu)
                    self.assertEqual(runner.call_args.kwargs["env"]["FD_WS26_ARTIFACT"], str(artifact.resolve()))
                    self.assertEqual(len(data["rows"]), 3 if cpu else 0)
                    self.assertTrue(all(r["status"] == "not_run" for r in data["rows"]))
                    self.assertIn("missing row ID status", gate.validate(data, gate.sha256(artifact), PTX, cpu)["errors"])


if __name__ == "__main__":
    unittest.main()
