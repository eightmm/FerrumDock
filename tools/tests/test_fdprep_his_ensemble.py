"""Tests for tools/fdprep_his_ensemble.py.

Synthetic tests use a fake ``fdprep receptor`` runner. Real-source tests need the
pinned chemistry environment and are skipped unless FDPREP_HIS_REAL_ROOT (the
read-only pb2-308-v1 directory), FDPREP_BINARY, FDPREP_CCD and
FDPREP_REPAIR_PYTHON are set.
"""

import pickle
import sys
import json
import os
from pathlib import Path
import tempfile
import unittest

# ProcessPoolExecutor pickles by module name. Use the normal import so the
# submitted function and the module's registered worker are the same object.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fdprep_his_ensemble as MOD


class WorkerTests(unittest.TestCase):
    def test_parallel_worker_round_trip(self):
        self.assertIs(pickle.loads(pickle.dumps(MOD._worker)), MOD._worker)

RING = ("CB", "CG", "ND1", "CD2", "CE1", "NE2")


def atom_line(serial, name, res, chain, seq, xyz, kind, record="ATOM  "):
    x, y, z = xyz
    return (f"{record}{serial:5d} {name:<4s} {res:3s} {chain}{seq:4d}    {x:8.3f}{y:8.3f}{z:8.3f}"
            f"  1.00  0.00    {0.0:+6.3f} {kind:<2s}")


def source_text(residues=(("A", 5), ("C", 7)), extra_names=()):
    lines, serial = [], 1
    for chain, seq in residues:
        for i, name in enumerate(RING + tuple(extra_names)):
            lines.append(f"ATOM  {serial:5d} {name:<4s} HIS {chain}{seq:4d}    "
                         f"{1.0 + i + seq:8.3f}{2.0 + seq:8.3f}{3.0 + i:8.3f}  1.00 20.00"
                         f"           {name[0]}")
            serial += 1
    return "\n".join(lines) + "\n"


def tie_error(key, states="HID HIE"):
    return ValueError(
        f"meeko receptor parse failed: for residue_key='{key}', 2 have passed: ['HID', 'HIE'] "
        f"and tied for fewest missing and excess H: {states}")


class Fake:
    """Fake fdprep receptor: ties on every key in ``ties`` until overridden."""

    def __init__(self, source, ties, states="HID HIE", **flaws):
        self.source, self.ties, self.states, self.flaws = Path(source), ties, states, flaws
        self.calls = []
        self.data = self.source.read_bytes()

    def __call__(self, argv):
        dest = Path(argv[argv.index("-o") + 1])
        over = {a.partition("=")[0]: a.partition("=")[2]
                for i, a in enumerate(argv) if i and argv[i - 1] == "--histidine"}
        self.calls.append(over)
        for key in self.ties:
            if key not in over:
                raise tie_error(key, self.states)
        dest.mkdir()
        rows, serial = [], 1
        for chain, seq in (("A", 5), ("C", 7)):
            key = f"{chain}:{seq}"
            for i, name in enumerate(RING):
                x, y = 1.0 + i + seq, 2.0 + seq
                if self.flaws.get("shift") and over.get(key) == "HIE":
                    x += 0.5
                rows.append(atom_line(serial, name, "HIS", chain, seq, (x, y, 3.0 + i), name[0]))
                serial += 1
            state = over.get(key)
            if state and not self.flaws.get('missing_h'):
                hname = "HD1" if state == "HID" else "HE2"
                if self.flaws.get("wrong_h"):
                    hname = "HE2" if state == "HID" else "HD1"
                rows.append(atom_line(serial, hname, "HIS", chain, seq, (0.0, 0.0, 0.0), "HD"))
                serial += 1
        (dest / "receptor.pdbqt").write_text("\n".join(rows) + "\n")
        (dest / 'receptor.fdmol').write_bytes(b'mock')
        templates = {k: v for k, v in over.items()}
        if self.flaws.get("bad_template"):
            templates["A:5"] = "HID"
        receipt = dict(
            omitted_residues=[{"residue": "A 9"}] if self.flaws.get("omit") else [],
            source_sha256=MOD.sha256_bytes(self.data), histidine_decisions=[],
            histidine_overrides=[f"{k}={v}" for k, v in over.items()], templates=templates,
            pdbqt_sha256=MOD.sha256_bytes((dest / 'receptor.pdbqt').read_bytes()),
            fdmol_sha256=MOD.sha256_bytes(b'mock'), heavy_atoms=12)
        if self.flaws.get('tamper'):
            (dest / 'receptor.fdmol').write_bytes(b'changed')
        (dest / "receipt.json").write_text(json.dumps(receipt))


class EnsembleTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.src = self.root / "src.pdb"
        self.src.write_text(source_text())

    def tearDown(self):
        self._tmp.cleanup()

    def run_case(self, runner, **kwargs):
        return MOD.enumerate_ensemble(self.src, self.root / "out", runner=runner, **kwargs)

    def test_parse_tie(self):
        self.assertEqual(MOD.parse_tie(tie_error("A:273")), ("A:273", ("HID", "HIE")))
        self.assertEqual(MOD.parse_tie(tie_error(":5", "HID HIP")), (":5", ("HID", "HIP")))
        self.assertIsNone(MOD.parse_tie(ValueError("other failure")))

    def test_two_residues_all_four_branches_reuse_discovery(self):
        fake = Fake(self.src, ["A:5", "C:7"])
        manifest = self.run_case(fake)
        self.assertEqual(manifest["branch_count"], 4)
        self.assertEqual(
            sorted(b["name"] for b in manifest["branches"]),
            ["A5-HID_C7-HID", "A5-HID_C7-HIE", "A5-HIE_C7-HID", "A5-HIE_C7-HIE"])
        # two failed discovery runs + one reused success + three remaining = 6, not 2 + 4
        self.assertEqual(len(fake.calls), 6)
        self.assertEqual(manifest["invariant_heavy_atoms"], 12)
        self.assertIsNone(manifest["selection"])
        self.assertFalse(manifest["unique_state_claimed"])
        self.assertTrue((self.root / "out" / "branches" / "A5-HID_C7-HID" / "receipt.json").exists())
        self.assertEqual(json.loads((self.root / "out" / "ensemble.json").read_text()), manifest)
        self.assertFalse(any(p.name.startswith(".discovery") for p in (self.root / "out").iterdir()))

    def test_single_tie_two_branches(self):
        manifest = self.run_case(Fake(self.src, ["C:7"]))
        self.assertEqual(manifest["tied_residues"], {"C:7": ["HID", "HIE"]})
        self.assertEqual([b["states"] for b in manifest["branches"]], [{"C:7": "HID"}, {"C:7": "HIE"}])

    def test_hip_in_tie_is_excluded_and_recorded(self):
        manifest = self.run_case(Fake(self.src, ["C:7"], states="HID HIE HIP"))
        self.assertEqual(manifest["excluded_charged_states"], {"C:7": ["HIP"]})
        self.assertEqual({s for b in manifest["branches"] for s in b["states"].values()}, {"HID", "HIE"})

    def test_non_neutral_pair_rejected(self):
        with self.assertRaisesRegex(ValueError, "not a HID/HIE neutral tie"):
            self.run_case(Fake(self.src, ["C:7"], states="HID HIP"))
        self.assertFalse((self.root / "out").exists())

    def test_no_tie_is_not_an_ensemble(self):
        with self.assertRaisesRegex(ValueError, "no tied histidine"):
            self.run_case(Fake(self.src, []))

    def test_other_failures_propagate(self):
        def boom(argv):
            raise ValueError("native rejection: bad")
        with self.assertRaisesRegex(ValueError, "native rejection"):
            self.run_case(boom)

    def test_too_many_ties_refused(self):
        with self.assertRaisesRegex(ValueError, "refusing 2"):
            self.run_case(Fake(self.src, ["A:5", "C:7"]), max_residues=1)

    def test_missing_ring_h_rejected(self):
        with self.assertRaisesRegex(ValueError, 'carries'):
            self.run_case(Fake(self.src, ['A:5'], missing_h=True))

    def test_tampered_graph_rejected(self):
        with self.assertRaisesRegex(ValueError, 'fdmol hash mismatch'):
            self.run_case(Fake(self.src, ['A:5'], tamper=True))

    def test_heavy_coordinate_change_rejected(self):
        with self.assertRaisesRegex(ValueError, "heavy-atom records differ|not preserved"):
            self.run_case(Fake(self.src, ["A:5"], shift=True))

    def test_omission_rejected(self):
        with self.assertRaisesRegex(ValueError, "omitted residues"):
            self.run_case(Fake(self.src, ["A:5"], omit=True))

    def test_template_mismatch_rejected(self):
        with self.assertRaisesRegex(ValueError, "template at A:5"):
            self.run_case(Fake(self.src, ["A:5"], bad_template=True))

    def test_wrong_ring_hydrogen_rejected(self):
        with self.assertRaisesRegex(ValueError, "carries"):
            self.run_case(Fake(self.src, ["A:5"], wrong_h=True))

    def test_source_ring_hydrogen_rejected(self):
        self.src.write_text(source_text(extra_names=("HD1",)))
        with self.assertRaisesRegex(ValueError, "ring hydrogens"):
            self.run_case(Fake(self.src, ["A:5"]))

    def test_managed_and_charged_arguments_rejected(self):
        for bad in (["--histidine", "A:5=HIP"], ["--his-ph", "7.4"], ["-o", "x"], ["--out=x"]):
            with self.assertRaisesRegex(ValueError, "managed"):
                MOD.enumerate_ensemble(self.src, self.root / "n", bad, runner=Fake(self.src, []))
        with self.assertRaisesRegex(ValueError, "non-neutral"):
            MOD._argv(self.src, self.root / "d", [], {"A:5": "HIP"})

    def test_output_must_be_new(self):
        (self.root / "out").mkdir()
        with self.assertRaises(FileExistsError):
            self.run_case(Fake(self.src, ["A:5"]))
        self.assertTrue((self.root / "out").exists())  # pre-existing dir is not deleted

    def test_missing_source_residue_rejected(self):
        with self.assertRaisesRegex(ValueError, "not a generic HIS"):
            self.run_case(Fake(self.src, ["B:9"]))

    def test_jobs_need_default_runner(self):
        with self.assertRaisesRegex(ValueError, "--jobs"):
            self.run_case(Fake(self.src, ["A:5"]), jobs=2)


REAL = {"7NUT": ["B:306"], "7PIH": ["B:23"], "7QPP": ["A:377"], "7UJ5": ["A:0"], "7ZCC": ["A:273", "C:273"]}
ENV = [os.environ.get(k) for k in ("FDPREP_HIS_REAL_ROOT", "FDPREP_BINARY", "FDPREP_CCD", "FDPREP_REPAIR_PYTHON")]


@unittest.skipUnless(all(ENV), "pinned chemistry environment and read-only PB2 data not configured")
class RealCaseTests(unittest.TestCase):
    """Real originals, temp outputs only. Expected keys come from the task, not from a prior run."""

    def test_real_cases(self):
        import hashlib
        root, binary, ccd, python = (Path(v) for v in ENV)
        targets = json.loads((root / "source" / "source.json").read_text())["targets"]
        for entry, keys in REAL.items():
            with self.subTest(entry=entry), tempfile.TemporaryDirectory() as tmp:
                target = next(t for t in targets if t["target_id"].startswith(entry + "_"))
                spec = target["files"]["receptor"]
                source = root / "source" / spec["path"]
                self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(), spec["sha256"])
                extra = ["--binary", str(binary), "--ccd", str(ccd), "--linked-components",
                         "--n-glycans", "--repair-alpha", "--free-thiol", "--ligand-name",
                         target["target_id"].split("_")[1], "--drop-orphan-h", "--repair-carbonyl",
                         "--repair-sidechains", "--repair-python", str(python)]
                if os.environ.get("FDPREP_ION02"):
                    extra.append("--ion02")
                manifest = MOD.enumerate_ensemble(source, Path(tmp) / "out", extra,
                                                  jobs=int(os.environ.get("FDPREP_JOBS", "1")))
                self.assertEqual(sorted(manifest["tied_residues"]), sorted(keys))
                self.assertEqual(manifest["branch_count"], 2 ** len(keys))
                self.assertTrue(all(not b["omitted_residues"] for b in manifest["branches"]))
                self.assertFalse(manifest["unique_state_claimed"])


if __name__ == "__main__":
    unittest.main()
