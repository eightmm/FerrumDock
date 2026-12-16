"""Dependency-free tests of the final-output pose diversity metric."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pose_diversity as pd  # noqa: E402


def atom(serial, name, x, kind="C"):
    return (f"ATOM  {serial:5d} {name:4s} LIG A   1    "
            f"{x:8.3f}{0.:8.3f}{0.:8.3f}{1.:6.2f}{0.:6.2f}    {0.:6.3f} {kind}")


def model(*atoms):
    return "MODEL 1\n" + "\n".join(atoms) + "\nENDMDL\n"


def one(x, kind="C"):
    return model(atom(1, "A", x, kind))


class Diversity(unittest.TestCase):
    def run_pair(self, a, b, **kw):
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for name, text in (("a", a), ("b", b)):
                p = Path(tmp) / f"{name}.pdbqt"
                p.write_text(text)
                paths.append(p)
            return pd.pose_diversity(*paths, **kw)

    def test_rigid_displacement_and_asymmetry(self):
        # a: poses at x=0,10,20 ; b: three poses at x=0.5
        a = "".join(one(x) for x in (0., 10., 20.))
        b = "".join(one(0.5) for _ in range(3))
        r = self.run_pair(a, b, depth=3)
        self.assertAlmostEqual(r["a"]["mean_pairwise_rmsd"], (10 + 20 + 10) / 3)
        self.assertAlmostEqual(r["a"]["mean_nearest_neighbor_rmsd"], 10.0)
        self.assertEqual(r["a"]["representatives"], 3)
        self.assertEqual(r["a"]["representatives_distinct_from_other"], 2)
        self.assertEqual(r["b"]["mean_pairwise_rmsd"], 0.0)
        self.assertEqual(r["b"]["representatives"], 1)
        self.assertEqual(r["b"]["representatives_distinct_from_other"], 0)

    def test_strict_boundary_is_inclusive_and_duplicates_collapse(self):
        a = one(0.) + one(2.) + one(0.) + one(1.999)
        r = self.run_pair(a, a, depth=4, cutoff=2.0)
        self.assertEqual(r["a"]["representatives"], 2)  # 0 kept, 2.0 kept (>=), dup and 1.999 dropped
        self.assertEqual(self.run_pair(a, a, depth=4, cutoff=2.001)["a"]["representatives"], 1)

    def test_self_comparison_has_no_distinct_representatives(self):
        a = one(0.) + one(5.)
        r = self.run_pair(a, a, depth=2)
        self.assertEqual(r["a"], r["b"])
        self.assertEqual(r["a"]["representatives"], 2)
        self.assertEqual(r["a"]["representatives_distinct_from_other"], 0)

    def test_hydrogens_excluded(self):
        a = model(atom(1, "A", 0.), atom(2, "H", 50., "HD")) + model(atom(1, "A", 3.), atom(2, "H", 0., "HD"))
        b = model(atom(1, "A", 0.)) + model(atom(1, "A", 3.))
        self.assertEqual(self.run_pair(a, b, depth=2)["a"]["representatives"], 2)

    def test_rejections(self):
        two = one(0.) + one(3.)
        for text, kw in (
            (one(0.), {"depth": 2}),                                   # partial: too few poses
            (two, {"depth": 2, "cutoff": 0}),
            (two, {"depth": 2, "cutoff": float("nan")}),
            (two, {"depth": 2, "cutoff": float("inf")}),
            (two, {"depth": 1}),
            (two, {"depth": True}),
            (two, {"depth": 2, "cutoff": True}),                       # bool is not a cutoff
            (two, {"depth": 2, "cutoff": 10 ** 400}),                  # float() overflow
            (two, {"depth": 2, "cutoff": -2.0}),
            (one(0.) + model(atom(1, "B", 3.)), {"depth": 2}),         # name mismatch in a later pose
            (one(0.) + one(3., "N"), {"depth": 2}),                    # type mismatch
            (one(0.) + model(atom(2, "A", 3.)), {"depth": 2}),         # serial mismatch
            (one(0.) + model(atom(1, "A", 3.), atom(2, "B", 0.)), {"depth": 2}),  # extra heavy atom
        ):
            with self.subTest(kw=kw, text=text[-60:]), self.assertRaises(ValueError):
                self.run_pair(text, two, **kw)
            with self.assertRaises(ValueError):
                self.run_pair(two, text, **kw)

    def test_identity_is_fixed_not_permutation_invariant(self):
        # Same two positions, swapped between the two heavy atoms: a fixed frame sees 10 A.
        a = model(atom(1, "A", 0.), atom(2, "B", 10.)) + model(atom(1, "A", 10.), atom(2, "B", 0.))
        r = self.run_pair(a, a, depth=2)
        self.assertAlmostEqual(r["a"]["mean_pairwise_rmsd"], 10.0)
        self.assertEqual(r["a"]["representatives"], 2)

    def test_invalid_atom_identity_rejected_in_any_model(self):
        head = one(0.) + one(3.)
        for bad in (model(atom(0, "A", 3.)),                           # zero serial
                    model(atom(-1, "A", 3.)),                          # negative serial
                    model(atom(1, "", 3.)),                            # missing name
                    one(3., "Xx"),                                     # unknown AD type
                    one(3., "c")):                                     # AD types are case-sensitive
            for text in (bad + head, head + bad, head + head + bad):   # head, depth window, tail
                with self.subTest(bad=bad[-60:]), self.assertRaises(ValueError):
                    self.run_pair(text, head, depth=2)
                with self.assertRaises(ValueError):
                    self.run_pair(head, text, depth=2)

    def test_package_import_from_repository_root(self):
        root = Path(__file__).resolve().parents[2]
        done = subprocess.run([sys.executable, "-B", "-I", "-c",
                               f"import sys; sys.path.insert(0, {str(root)!r}); "
                               "import benchmarks.pose_diversity"],
                              capture_output=True, text=True, check=False)
        self.assertEqual(done.returncode, 0, done.stderr)

    def test_nonfinite_coordinate_rejected(self):
        bad = one(0.) + one(3.).replace("   3.000", "     nan", 1)
        with self.assertRaises(ValueError):
            self.run_pair(bad, one(0.) + one(3.), depth=2)

    def test_nonfinite_distance_rejected(self):
        far = {1: (("A", "C"), (1e200, 0., 0.))}
        near = {1: (("A", "C"), (-1e200, 0., 0.))}
        with self.assertRaises(ValueError):
            pd._rmsd(far, near, [1])

    def test_depth_limit_bounds_pairwise_workspace(self):
        fifty = "".join(one(float(i)) for i in range(50))
        self.assertEqual(self.run_pair(fifty, fifty, depth=50)["depth"], 50)
        fifty_one = fifty + one(50.)
        with self.assertRaises(ValueError):
            self.run_pair(fifty_one, fifty_one, depth=51)

    def test_excluded_tail_is_validated_but_does_not_change_metrics(self):
        head = one(0.) + one(3.)
        base = self.run_pair(head, head, depth=2)
        self.assertEqual(self.run_pair(head + one(40.), head, depth=2), base)
        for tail in (model(atom(1, "B", 3.)),                          # name mismatch
                     one(3., "N"),                                     # type mismatch
                     model(atom(2, "A", 3.)),                          # serial mismatch
                     model(atom(1, "A", 3.), atom(2, "B", 0.))):       # extra heavy atom
            with self.subTest(tail=tail[-60:]):
                with self.assertRaises(ValueError):
                    self.run_pair(head + tail, head, depth=2)
                with self.assertRaises(ValueError):
                    self.run_pair(head, head + tail, depth=2)

    def test_default_depth_is_nine(self):
        eight = "".join(one(float(i)) for i in range(8))
        with self.assertRaises(ValueError):
            self.run_pair(eight, eight)
        nine = eight + one(8.)
        self.assertEqual(self.run_pair(nine, nine)["depth"], 9)


if __name__ == "__main__":
    unittest.main()
