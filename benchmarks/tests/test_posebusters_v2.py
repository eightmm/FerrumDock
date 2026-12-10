"""Dependency-free tests for PoseBusters source indexing."""
import importlib.util
import io
from pathlib import Path
import unittest
from zipfile import ZipFile

SCRIPT = Path(__file__).resolve().parents[1] / "posebusters_v2" / "freeze_sources.py"
SPEC = importlib.util.spec_from_file_location("freeze_posebusters", SCRIPT)
MOD = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MOD)


def archive_with(members):
    stream = io.BytesIO()
    with ZipFile(stream, "w") as archive:
        for name, data in members:
            archive.writestr(name, data)
    stream.seek(0)
    return ZipFile(stream)


class TestPoseBustersSources(unittest.TestCase):
    def test_roster_is_sorted_and_duplicates_rejected(self):
        self.assertEqual(MOD.parse_roster(b"7abc_LIG\n6DEF_ABC\n", 2),
                         ["6DEF_ABC", "7ABC_LIG"])
        with self.assertRaises(ValueError):
            MOD.parse_roster(b"7abc_LIG\n7ABC_LIG\n", 2)
        with self.assertRaises(ValueError):
            MOD.parse_roster(b"unknown\n", 1)

    def test_full_roster_preserved_with_missing_files_and_overlap(self):
        names = [("data/7abc_LIG/7abc_LIG" + suffix, b"source")
                 for suffix in MOD.ROLES.values()]
        with archive_with(names) as archive:
            rows = MOD.index_archive(archive, ["6DEF_ABC", "7ABC_LIG"], {"7ABC"})
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["source_status"], "missing_source")
        self.assertEqual(rows[1]["source_status"], "indexed")
        self.assertTrue(rows[1]["exact_pdb_overlap"])
        self.assertEqual(len(rows[1]["files"]["reference"]["sha256"]), 64)

    def test_duplicate_member_role_rejected(self):
        with archive_with([
            ("a/7ABC_LIG_protein.pdb", b"first"),
            ("b/7ABC_LIG_protein.pdb", b"second"),
        ]) as archive:
            with self.assertRaises(ValueError):
                MOD.index_archive(archive, ["7ABC_LIG"], set())

    def test_archive_paths_not_extracted(self):
        with archive_with([("../7ABC_LIG_protein.pdb", b"data")]) as archive:
            with self.assertRaises(ValueError):
                MOD.index_archive(archive, ["7ABC_LIG"], set())


if __name__ == "__main__":
    unittest.main()
