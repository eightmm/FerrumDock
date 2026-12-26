"""Library policy tests with a mocked preparer and native binary."""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

SPEC = importlib.util.spec_from_file_location(
    "fdprep_library", Path(__file__).resolve().parents[1] / "fdprep_library.py"
)
LIB = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(LIB)


class BuildLibrary(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.stage = self.root / "stage"
        self.stage.mkdir()
        self.calls, self.commands, self.listed = [], [], []
        self.fail = None
        self.verified_rows = None
        patcher = patch.object(LIB.subprocess, "run", side_effect=self.native)
        patcher.start()
        self.addCleanup(patcher.stop)

    def native(self, command, **_):
        self.commands.append(command[2])
        if command[2] == self.fail:
            return SimpleNamespace(returncode=1, stdout="", stderr="row 0: bad\n")
        if command[2] == "build":
            listing = Path(command[command.index("--fdmol-list") + 1])
            self.listed = listing.read_text().splitlines()
            self.assertTrue(all((listing.parent / p).is_file() for p in self.listed))
            out = Path(command[command.index("--out") + 1])
            out.mkdir()
            for name in LIB.LIBRARY_FILES:
                (out / name).write_text(name)
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        self.assertEqual(Path(command[3]), self.stage.resolve())
        rows = self.verified_rows or len(self.listed)
        return SimpleNamespace(
            returncode=0, stdout=f"rows_sha256 = abc\nverified_rows = {rows}\n", stderr="")

    def prepare(self, data, fmt, folder, name):
        self.assertTrue(folder.is_dir())
        self.calls.append((data, fmt, name))
        if b"bad" in data:
            raise ValueError("invalid SMILES")
        (folder / "ligand.fdmol").write_text(name)
        (folder / "ligand.pdbqt").write_text(name)
        return {"canonical": name}

    def build(self, filename, data, prepare=None):
        source = self.root / filename
        source.write_bytes(data)
        return LIB.build_library(source, self.stage, "ferrumdock", prepare or self.prepare)

    def assert_clean_failure(self):
        self.assertEqual(list(self.stage.iterdir()), [])
        self.assertEqual(list(self.root.glob(".fdprep-library-*")), [])

    def test_smiles_stable_ids_pack_at_root_and_receipt(self):
        result = self.build("a.smi", b"CCO\r\n\n  \nCCN")
        self.assertEqual(self.calls, [
            (b"CCO\n", "smi", "ligand-000001"), (b"CCN\n", "smi", "ligand-000002")])
        self.assertEqual(self.listed, [
            "ligand-000001/ligand.fdmol", "ligand-000002/ligand.fdmol"])
        self.assertEqual(self.commands, ["build", "verify"])
        self.assertEqual(sorted(p.name for p in self.stage.iterdir()),
                         sorted([*LIB.LIBRARY_FILES, LIB.RECEIPT_NAME]))
        self.assertEqual(json.loads((self.stage / LIB.RECEIPT_NAME).read_text()), result)
        self.assertEqual([(r["row"], r["source_line"]) for r in result["records"]],
                         [(0, 1), (1, 4)])
        self.assertEqual(result["records"][1]["preparation"], {"canonical": "ligand-000002"})
        self.assertEqual(list(self.root.glob(".fdprep-library-*")), [])

    def test_sdf_records_keep_blank_titles_and_unterminated_tail(self):
        first, second = b"\nx\n\nM  END\n$$$$\n", b"\ny\n\nM  END\n"
        self.build("a.SDF", first + second)
        self.assertEqual([c[:2] for c in self.calls], [(first, "sdf"), (second, "sdf")])
        self.calls.clear()
        for path in self.stage.iterdir():
            path.unlink()
        self.build("b.sdf", first + b"\n\n")
        self.assertEqual([c[0] for c in self.calls], [first])

    def test_record_error_rejects_whole_build(self):
        with self.assertRaisesRegex(ValueError, r"record 2 \(source line 3\): invalid SMILES"):
            self.build("a.smi", b"CCO\n\nbad\nCCN\n")
        self.assertEqual(len(self.calls), 2)
        self.assertEqual(self.commands, [])
        self.assert_clean_failure()

    def test_missing_output_and_unserializable_receipt(self):
        with self.assertRaisesRegex(ValueError, "record 1 .*ligand.fdmol"):
            self.build("a.smi", b"C\n", lambda *_: {})
        with self.assertRaisesRegex(ValueError, "record 1 .*not JSON serializable"):
            self.build("a.smi", b"C\n", lambda *_: {"x": object()})
        self.assert_clean_failure()

    def test_native_failures_leave_stage_empty(self):
        for step in ("build", "verify"):
            self.fail = step
            with self.assertRaisesRegex(ValueError, f"{step} failed.*row 0: bad"):
                self.build("a.smi", b"C\n")
            self.assert_clean_failure()
        self.fail, self.verified_rows = None, 7
        with self.assertRaisesRegex(ValueError, "expected 1"):
            self.build("a.smi", b"C\n")
        self.assert_clean_failure()

    def test_bounds_and_empty_input(self):
        with self.assertRaisesRegex(ValueError, "no records"):
            self.build("a.smi", b"\n \n")
        with patch.object(LIB, "MAX_SMILES_LINE_BYTES", 4):
            with self.assertRaisesRegex(ValueError, "record 2: input exceeds"):
                self.build("a.smi", b"C\nCCCCCCCC\n")
        with patch.object(LIB, "MAX_SDF_RECORD_BYTES", 8):
            with self.assertRaisesRegex(ValueError, "record 1: input exceeds"):
                self.build("a.sdf", b"a\nb\nc\nd\ne\n")
        with patch.object(LIB, "MAX_RECORDS", 1):
            with self.assertRaisesRegex(ValueError, "record 2: source exceeds"):
                self.build("a.smi", b"C\nN\n")
        self.assert_clean_failure()

    def test_rejects_nonempty_stage_and_unknown_format(self):
        with self.assertRaisesRegex(ValueError, ".smi or .sdf"):
            self.build("a.mol2", b"C\n")
        (self.stage / "keep").write_text("keep")
        with self.assertRaisesRegex(ValueError, "empty directory"):
            self.build("a.smi", b"C\n")
        self.assertEqual((self.stage / "keep").read_text(), "keep")


if __name__ == "__main__":
    unittest.main()
