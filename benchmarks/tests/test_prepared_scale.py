"""Offline inventory checks using packed copies of existing real ligand fixtures."""
import contextlib
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

MODULE = Path(__file__).resolve().parents[1] / "prepared_scale.py"
spec = importlib.util.spec_from_file_location("prepared_scale", MODULE)
scale = importlib.util.module_from_spec(spec)
spec.loader.exec_module(scale)
FIXTURES = MODULE.parents[1] / "fixtures" / "pdb_complexes"


class PreparedScale(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def shard(self, name, ligands):
        root = self.root / name
        root.mkdir()
        rows = []
        with (root / "prepared-library.pack").open("wb") as pack:
            pack.write(b"FDPLPAK2")
            for ordinal, ligand in enumerate(ligands):
                base = FIXTURES / ligand
                fdmol = (base / "ligand.fdmol").read_bytes()
                pdbqt = (base / "ligand.pdbqt").read_bytes()
                rows.append(f"row {ordinal} {pack.tell()} {len(fdmol)} {len(pdbqt)} "
                            f"{hashlib.sha256(fdmol).hexdigest()} "
                            f"{hashlib.sha256(pdbqt).hexdigest()} {ligand}/ligand.fdmol\n")
                pack.write(fdmol)
                pack.write(pdbqt)
            size = pack.tell()
        body = "".join(rows)
        (root / "prepared-library.manifest").write_text(
            f"fd-prepared-library-v2\nrows {len(rows)}\npack_bytes {size}\n"
            f"rows_sha256 {hashlib.sha256(body.encode()).hexdigest()}\n{body}end\n"
        )
        return root

    def run_inventory(self, *shards, target=2):
        out = self.root / "report.json"
        out.unlink(missing_ok=True)
        with contextlib.redirect_stderr(io.StringIO()):
            code = scale.main([*map(str, shards), "--target", str(target), "--out", str(out)])
        return code, json.loads(out.read_text())

    def test_distinct_shards_and_shortfall(self):
        first = self.shard("first", ["3ptb", "1stp"])
        second = self.shard("second", ["1hsg", "10gs"])
        with mock.patch.object(scale, "CHUNK_BYTES", 17):
            code, report = self.run_inventory(first, second, target=4)
        self.assertEqual(code, 0)
        self.assertEqual(report["status"], "passed")
        self.assertEqual(report["scope"], "prepared_byte_inventory_only")
        self.assertEqual(report["unique_pairs"], 4)
        self.assertEqual(report["unique_pdbqt"], 4)
        self.assertEqual(report["duplicate_pdbqt"], 0)
        self.assertEqual(report["pack_bytes"], sum(
            (s / "prepared-library.pack").stat().st_size for s in (first, second)))
        for target in (100_000, 1_000_000):
            code, report = self.run_inventory(first, second, target=target)
            self.assertEqual(code, 1)
            self.assertEqual(report["shortfall"], target - 4)

    def test_duplicate_payload_across_shards_fails_even_at_target(self):
        first = self.shard("first", ["3ptb", "1stp"])
        second = self.shard("second", ["3ptb", "10gs"])
        code, report = self.run_inventory(first, second, target=3)
        self.assertEqual(code, 1)
        self.assertEqual(report["rows"], 4)
        self.assertEqual(report["unique_pairs"], 3)
        self.assertEqual(report["duplicate_pairs"], 1)
        self.assertEqual(report["duplicate_pdbqt"], 1)
        self.assertEqual(report["shortfall"], 0)
        self.assertIn("duplicate", report["error"])

    def test_metadata_change_cannot_hide_duplicate_pdbqt(self):
        first = self.shard("first", ["3ptb"])
        second = self.shard("second", ["3ptb"])
        pack = second / "prepared-library.pack"
        manifest = second / "prepared-library.manifest"
        original = pack.read_bytes()
        modified = original.replace(b"molecule_id 3ptb-ligand-BEN", b"molecule_id 3ptb-ligand-NEW", 1)
        self.assertNotEqual(original, modified)
        pack.write_bytes(modified)
        lines = manifest.read_bytes().splitlines(keepends=True)
        fields = lines[4].split(b" ", 7)
        end = 8 + int(fields[3])
        fields[5] = hashlib.sha256(modified[8:end]).hexdigest().encode()
        lines[4] = b" ".join(fields)
        lines[3] = b"rows_sha256 " + hashlib.sha256(lines[4]).hexdigest().encode() + b"\n"
        manifest.write_bytes(b"".join(lines))
        code, report = self.run_inventory(first, second, target=2)
        self.assertEqual(code, 1)
        self.assertEqual(report["unique_pairs"], 2)
        self.assertEqual(report["unique_pdbqt"], 1)
        self.assertEqual(report["duplicate_pdbqt"], 1)

    def test_duplicate_path_within_shard_fails(self):
        shard = self.shard("repeat", ["3ptb", "3ptb"])
        code, report = self.run_inventory(shard)
        self.assertEqual(code, 1)
        self.assertIn("duplicate path", report["error"])
        self.assertEqual(report["shards"], [])

    def test_corrupted_pack_rejected(self):
        shard = self.shard("corrupt", ["3ptb"])
        pack = shard / "prepared-library.pack"
        with pack.open("r+b") as stream:
            stream.seek(-1, 2)
            byte = stream.read(1)
            stream.seek(-1, 2)
            stream.write(bytes([byte[0] ^ 1]))
        code, report = self.run_inventory(shard, target=1)
        self.assertEqual(code, 1)
        self.assertIn("payload hash mismatch", report["error"])

    def test_malformed_manifest_rejected(self):
        shard = self.shard("malformed", ["3ptb"])
        manifest = shard / "prepared-library.manifest"
        original = manifest.read_bytes()
        cases = [
            (original.replace(b"library-v2", b"library-v1"), "version"),
            (original.replace(b"rows 1", b"rows 100001"), "out of bounds"),
            (original.replace(b"row 0 8 ", b"row 0 9 "), "invalid row"),
            (original.replace(b"3ptb/ligand.fdmol", b"../ligand.fdmol"), "invalid row"),
            (original.replace(b"3ptb/ligand.fdmol", b"other/ligand.fdmol"), "rows_sha256 mismatch"),
            (original + b"extra\n", "trailing"),
            (original[:-1], "truncated"),
        ]
        for data, message in cases:
            with self.subTest(message=message):
                manifest.write_bytes(data)
                code, report = self.run_inventory(shard, target=1)
                self.assertEqual(code, 1)
                self.assertIn(message, report["error"])

    def test_existing_report_and_symlink_refused(self):
        shard = self.shard("linked", ["3ptb"])
        pack = shard / "prepared-library.pack"
        moved = shard / "moved"
        pack.rename(moved)
        pack.symlink_to(moved)
        code, report = self.run_inventory(shard, target=1)
        self.assertEqual(code, 1)
        self.assertEqual(report["shards"], [])
        with self.assertRaises(FileExistsError):
            scale.main([str(shard), "--out", str(self.root / "report.json")])


if __name__ == "__main__":
    unittest.main()
