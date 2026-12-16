"""Cross-profile rankings must use exactly the original per-seed hard pool."""
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

path = Path(__file__).resolve().parents[1] / "results/steric_cross_rank_cpu_2026-12-16/cross_rank.py"
cross = runpy.run_path(str(path))


class CrossRank(unittest.TestCase):
    def test_receipt_requires_complete_rows_and_matching_hit_sets(self):
        checked = cross["checked_rows"]
        cohort = cross["archive"].cases()
        receipt = path.with_name("ranks.tsv")
        self.assertEqual(len(checked(receipt, cohort)), 820)
        header, row, rest = receipt.read_text().split("\n", 2)
        cols = row.split("\t")
        cols[4] = "0" if int(cols[4]) else "1"
        with TemporaryDirectory() as tmp:
            altered = Path(tmp) / "ranks.tsv"
            for bad in (row.rsplit("\t", 1)[0], row + "\t0", "\t".join(cols)):
                altered.write_text(f"{header}\n{bad}\n{rest}")
                with self.subTest(row=bad), self.assertRaises(ValueError):
                    checked(altered, cohort)
            altered.write_text(f"{header}\n{rest}")
            cohort.pop(next(iter(cohort)))
            with self.assertRaisesRegex(ValueError, "missing or reordered"):
                checked(altered, cohort)

    def test_returned_identity_and_finite_energy(self):
        row = "44\t58\t-3\t2\t10\t-2\t4\t12"
        keys = [("44", 58)]
        parse = cross["scores"]
        self.assertEqual(parse([row], keys)[keys[0]], ((-3.0, -2.0, -1.0, 2.0), (10, 12)))
        for bad in ([], [row, row], [row.replace("44", "45")], [row.replace("58", "59")],
                    [row.replace("-3", "nan")], [row.replace("12", "0")],
                    [row.replace("-3\t2", "1e308\t1e308")]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse(bad, keys)
        with self.assertRaises(ValueError):
            parse([row, row], keys * 2)

    def test_truncate_before_sort_and_keep_published_ties(self):
        ids = tuple(range(21, 0, -1))
        poses = [SimpleNamespace(cid=i) for i in ids]
        values = {i: ((i, -i, 0, 0), (1, 1)) for i in ids}
        ranks = cross["orders"](poses, values)
        for k, group in zip((20, 9, 50), (ranks[:4], ranks[4:8], ranks[8:]), strict=True):
            self.assertEqual(group, [ids[:k][::-1], ids[:k], ids[:k], ids[:k]])
        with self.assertRaises(ValueError):
            cross["orders"](poses[:-1], values)
        with self.assertRaises(ValueError):
            cross["orders"](poses + poses[:1], values)


if __name__ == "__main__":
    unittest.main()
