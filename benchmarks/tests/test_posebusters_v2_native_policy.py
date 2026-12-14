"""Native-prep disulfide/outside-box policy wiring and preparation failure-stage tests."""
import argparse
import hashlib
import importlib.util
import json
import lzma
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock
import zipfile

POSEBUSTERS_DIR = Path(__file__).resolve().parents[1] / "posebusters_v2"
TOOLS_DIR = Path(__file__).resolve().parents[2] / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

_spec = importlib.util.spec_from_file_location(
    "prepare_posebusters_v2_policy", POSEBUSTERS_DIR / "prepare_posebusters_v2.py"
)
PREP = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = PREP
_spec.loader.exec_module(PREP)

_run_spec = importlib.util.spec_from_file_location(
    "run_posebusters_v2_policy_compat", POSEBUSTERS_DIR / "run_posebusters_v2.py"
)
RUN = importlib.util.module_from_spec(_run_spec)
sys.modules[_run_spec.name] = RUN
_run_spec.loader.exec_module(RUN)

HELP_NEW = "prepare-complex-native ... [--disulfides declared|infer] [--omit-incomplete-outside-box BOX_JSON]"
HELP_ZN = HELP_NEW + " [--drop-hetero | --allow-fixed-zinc]"
HELP_DIV = HELP_NEW + " [--drop-hetero | --allow-fixed-zinc | --allow-fixed-divalent-ions]"
HELP_OLD = "prepare-complex-native ... [--termini charged|neutral-n] [--cache-dir DIR]"
COORDS = [(1.0, 2.0, 3.0), (4.5, -1.0, 7.25), (0.0, 0.5, 2.0)]
STEREO_POLICY = "native-stereo-v2000-observed-carbon-parity-3d-v1"
STEREO_COORDS = "source-atom-block-3d-angstrom-v1"


def solvent_group(code="EDO", observed=True, legacy=False, seq=401, base=10, **over):
    """One retained EDO/GOL group shaped exactly like the CLI report (united-atom H policy)."""
    heavy, pairs = PREP.SOLVENT_CCD[code]
    n = len(heavy)
    polar = [p for p in pairs if p[1].startswith("O")]
    out = list(range(base, base + n + len(polar)))
    parent_out = {name: out[i] for i, name in enumerate(heavy)}
    g = {
        "model": None, "chain": "A", "residue_name": code, "residue_seq": seq, "insertion_code": None,
        "atom_names": list(heavy), "source_serials": [base * 10 + i for i in range(n)],
        "source_lines": [base * 10 + 100 + i for i in range(n)], "output_serials": out,
    }
    if not legacy:
        hs = []
        for i, (h, parent) in enumerate(pairs):
            rec = {"atom_name": h, "parent_atom_name": parent, "source_serial": base * 10 + 50 + i,
                   "source_line": base * 10 + 150 + i, "source_ordinal": base * 10 + 50 + i,
                   "source_formal_charge": None}
            if parent.startswith("O"):
                rec.update(output_identity="retained", output_serial=out[n + polar.index((h, parent))],
                           merged_parent_output_serial=None, transferred_charge_e=None)
            else:
                rec.update(output_identity="merged-into-parent", output_serial=None,
                           merged_parent_output_serial=parent_out[parent], transferred_charge_e=0.05)
            hs.append(rec)
        g["hydrogen_source"] = "observed-source" if observed else "modeled-heavy-only"
        g["source_hydrogens"] = hs if observed else []
    g.update(over)
    return g


def reordered_hydrogens(g):
    """Same CLI group with source_hydrogens and heavy source_serials listed in reverse."""
    return {**g, "source_serials": g["source_serials"][::-1], "source_hydrogens": g["source_hydrogens"][::-1]}


def output_position_corruptions(g):
    """Observed group whose hydrogen output serials keep membership/distinctness but not position."""
    heavy, _ = PREP.SOLVENT_CCD[g["residue_name"]]
    pos = dict(zip(heavy, g["output_serials"]))
    retained = {h["atom_name"]: h["output_serial"] for h in g["source_hydrogens"] if h["output_serial"] is not None}

    def patched(fn):
        hs = [dict(h) for h in g["source_hydrogens"]]
        for h in hs:
            fn(h)
        return {**g, "source_hydrogens": hs}

    def swap_c1_c2(h):
        swap = {"C1": "C2", "C2": "C1"}
        if h["parent_atom_name"] in swap:
            h["merged_parent_output_serial"] = pos[swap[h["parent_atom_name"]]]

    def retained_on_heavy(h):
        if h["atom_name"] == "HO1":
            h["output_serial"] = pos["O1"]

    def swap_retained(h):
        swap = {"HO1": "HO2", "HO2": "HO1"}
        if h["atom_name"] in swap:
            h["output_serial"] = retained[swap[h["atom_name"]]]

    code, out = g["residue_name"], g["output_serials"]
    return {
        f"{code} C1/C2 merged parents swapped": patched(swap_c1_c2),
        f"{code} retained H on unused heavy position": patched(retained_on_heavy),
        f"{code} retained H serials swapped": patched(swap_retained),
        f"{code} extra output serial": {**g, "output_serials": out + [max(out) + 100]},
        f"{code} missing output serial": {**g, "output_serials": out[:-1]},
    }


def solvent_report(groups, **over):
    rec = {"options": "pdb x retain-solvent=edo-gol-ccd-v1", "retained_solvent_policy": "edo-gol-ccd-v1",
           "retained_solvent_group_count": len(groups), "retained_solvent_groups": groups}
    rec.update(over)
    return {"receptor": rec, "ligand": {"options": "y"}}


class FakeAtom:
    def __init__(self, idx, num, charge=0, isotope=0, chiral=0):
        self.idx, self.num = idx, num
        self.charge, self.isotope, self.chiral = charge, isotope, chiral

    def GetIdx(self):
        return self.idx

    def GetAtomicNum(self):
        return self.num

    def GetSymbol(self):
        return "C" if self.num > 1 else "H"

    def GetFormalCharge(self):
        return self.charge

    def GetIsotope(self):
        return self.isotope

    def GetChiralTag(self):
        return self.chiral


class FakeMol:
    """Three heavy atoms plus one hydrogen far away (must not affect the box)."""

    def __init__(self):
        self.atoms = [FakeAtom(i, 6) for i in range(3)] + [FakeAtom(3, 1)]
        self.pos = COORDS + [(50.0, 50.0, 50.0)]

    def GetAtoms(self):
        return self.atoms

    def GetAtomWithIdx(self, i):
        return self.atoms[i]

    def GetConformer(self):
        pos = self.pos
        return SimpleNamespace(
            GetAtomPosition=lambda i: SimpleNamespace(x=pos[i][0], y=pos[i][1], z=pos[i][2])
        )


PDBQT = "\n".join(["ROOT", "BRANCH 1 2", "ENDBRANCH 1 2", "ENDROOT"]) + "\n"


class Harness:
    """Patches molecule parsing and the subprocess so no chemistry backend is required."""

    def __init__(self, tc, help_text=HELP_NEW):
        self.tc, self.help_text, self.calls, self.box_text = tc, help_text, [], None

    def run(self, cmd, **_kw):
        self.calls.append(list(cmd))
        if "--help" in cmd:
            return subprocess.CompletedProcess(cmd, 0, self.help_text, "")
        if "--omit-incomplete-outside-box" in cmd:
            box_path = Path(cmd[cmd.index("--omit-incomplete-outside-box") + 1])
            self.box_text = box_path.read_text(encoding="utf-8")
            self.box_path = box_path
        out = Path(cmd[cmd.index("--out-dir") + 1])
        out.mkdir(parents=True)
        for fn in ("receptor.pdbqt", "receptor.fdmol", "ligand.fdmol"):
            (out / fn).write_text(fn)
        (out / "ligand.pdbqt").write_text(PDBQT)
        return subprocess.CompletedProcess(cmd, 0, "", "")

    def __enter__(self):
        mol = FakeMol()
        self.patches = [
            mock.patch.object(PREP.subprocess, "run", self.run),
            mock.patch.object(PREP, "_parse_single_sdf", lambda *_a: mol),
            mock.patch.object(PREP, "_match_start_to_ref_heavy",
                              lambda *_a: ({0: 0, 1: 1, 2: 2}, [], [])),
            mock.patch.object(PREP, "_map_pdbqt_heavy_to_start",
                              lambda *_a: {1: 0, 2: 1, 3: 2}),
            mock.patch.object(PREP, "_run_fd_validation", lambda *_a: None),
            mock.patch.object(PREP.pi, "load_backend", lambda: None),
            mock.patch.object(PREP, "version", lambda _p: "0"),
        ]
        for p in self.patches:
            p.start()
        return self

    def __exit__(self, *exc):
        for p in self.patches:
            p.stop()


def raw_paths(root: Path) -> dict:
    out = {}
    for role in ("receptor", "reference", "start"):
        out[role] = root / f"{role}.dat"
        out[role].write_text(role)
    return out


class TestNativePolicy(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.root = Path(self._td.name)
        self.addCleanup(self._td.cleanup)
        self.fd = self.root / "ferrumdock"
        self.fd.write_bytes(b"bin")
        self.targets = self.root / "targets"
        self.targets.mkdir()

    def one(self, h, policy):
        return PREP._prepare_one_native(
            {"target_id": "1ABC_LIG"}, raw_paths(self.root), self.targets, self.fd, None, policy
        )

    def test_fixed_ion_records_reach_target_metadata_without_paths(self):
        policy = PREP.resolve_native_policy(True, allow_fixed_zinc=True)
        block = ComposedReceiptForgeryTests._ion_block()
        report = {"receptor": {"options": "pdb x fixed-ions=zn-pdb-hetatm-v1", **block},
                  "ligand": {"options": "y"}}
        with Harness(self) as h, mock.patch.object(
            PREP.subprocess, "run", self._report_run(report)
        ):
            res = self.one(h, policy)
        self.assertEqual(res["native_preparation_receipt"], block)
        self.assertNotIn(str(self.root), json.dumps(res["native_preparation_receipt"]))

    def test_gol_peg_joined_argv_and_cli(self):
        for gol, peg in ((False, False), (True, False), (False, True), (True, True)):
            with self.subTest(gol=gol, peg=peg), Harness(self) as h:
                policy = PREP.resolve_native_policy(True, model_gol_oh=gol, retain_peg=peg)
                with mock.patch.object(PREP, "_native_receipt", return_value=None):
                    self.one(h, policy)
                cmd = h.calls[0]
                self.assertEqual("--model-gol-oh" in cmd, gol)
                self.assertEqual("--retain-peg" in cmd, peg)
        for flag, key in (("--model-gol-oh", "model_gol_oh"), ("--retain-peg", "retain_peg")):
            with mock.patch.object(sys, "argv", ["prepare", "--ferrumdock", str(self.fd), flag]), \
                    mock.patch.object(PREP, "prepare_cohort") as cohort, self.assertRaises(SystemExit):
                PREP.main()
            cohort.assert_not_called()
            with Harness(self, HELP_OLD) as h, mock.patch.object(PREP, "_extract_raw_target") as extract:
                with self.assertRaisesRegex(ValueError, flag):
                    self._cohort(h, **{key: True})
            extract.assert_not_called()
            with mock.patch.object(sys, "argv", ["prepare", "--ferrumdock", str(self.fd),
                                                 "--native-prep", flag]), \
                    mock.patch.object(PREP, "prepare_cohort", return_value={"summary": {}}) as cohort:
                PREP.main()
            self.assertTrue(cohort.call_args.kwargs[key])

    def test_defaults_emit_no_policy_flags(self):
        with Harness(self) as h:
            res = self.one(h, None)
        cmd = h.calls[0]
        self.assertNotIn("--drop-hetero", cmd)
        self.assertNotIn("--disulfides", cmd)
        self.assertNotIn("--omit-incomplete-outside-box", cmd)
        self.assertEqual(res["prep_status"], "prepared")
        self.assertNotIn("failure_stage", res)

    def test_opt_in_command_and_exact_box(self):
        policy = PREP.resolve_native_policy(True, True, True)
        with Harness(self) as h:
            res = self.one(h, policy)
        cmd = h.calls[0]
        self.assertEqual(cmd[cmd.index("--disulfides") + 1], "infer")
        self.assertIn("--omit-incomplete-outside-box", cmd)
        expected = PREP.compute_reference_box(COORDS)
        sent = json.loads(h.box_text)
        self.assertEqual(sent, {"center": expected["center"], "size": expected["size"]})
        self.assertEqual(res["box"]["center"], sent["center"])
        self.assertEqual(res["box"]["size"], sent["size"])

    def test_box_file_is_private_and_outside_stage_dir(self):
        policy = PREP.resolve_native_policy(True, False, True)
        with Harness(self) as h:
            self.one(h, policy)
        self.assertNotIn("--disulfides", h.calls[0])
        self.assertFalse(h.box_path.is_relative_to(self.targets))
        self.assertFalse(h.box_path.exists())  # temp storage removed after prep
        self.assertFalse((self.targets / "1ABC_LIG" / "omit_box.json").exists())

    def test_disulfides_only_does_not_write_box(self):
        policy = PREP.resolve_native_policy(True, True, False)
        with Harness(self) as h:
            self.one(h, policy)
        self.assertIn("--disulfides", h.calls[0])
        self.assertNotIn("--omit-incomplete-outside-box", h.calls[0])
        self.assertIsNone(h.box_text)

    def test_fixed_zinc_flag_passed_once_and_composes_with_other_policy(self):
        policy = PREP.resolve_native_policy(True, True, True, True)
        with Harness(self) as h:
            res = self.one(h, policy)
        cmd = h.calls[0]
        self.assertEqual(cmd.count("--allow-fixed-zinc"), 1)
        self.assertNotIn("--drop-hetero", cmd)
        self.assertEqual(cmd[cmd.index("--disulfides") + 1], "infer")
        self.assertIn("--omit-incomplete-outside-box", cmd)
        self.assertEqual(cmd[cmd.index("--scoring") + 1], "vina")
        self.assertEqual(res["prep_status"], "prepared")

    def test_fixed_zinc_only_leaves_other_defaults(self):
        with Harness(self) as h:
            self.one(h, PREP.resolve_native_policy(True, allow_fixed_zinc=True))
        cmd = h.calls[0]
        self.assertEqual(cmd.count("--allow-fixed-zinc"), 1)
        self.assertNotIn("--disulfides", cmd)
        self.assertNotIn("--omit-incomplete-outside-box", cmd)
        self.assertIsNone(h.box_text)

    def test_fixed_zinc_policy_is_distinct_and_default_unchanged(self):
        zn = PREP.resolve_native_policy(True, allow_fixed_zinc=True)
        self.assertEqual(zn["hetero"], "fixed-zinc-pdb")
        self.assertNotEqual(zn["name"], PREP.DEFAULT_NATIVE_POLICY["name"])
        self.assertIn("hetero=fixed-zinc-pdb", zn["name"])
        self.assertEqual(PREP.DEFAULT_NATIVE_POLICY["hetero"], "reject")
        self.assertEqual(PREP.resolve_native_policy(True), PREP.DEFAULT_NATIVE_POLICY)
        self.assertEqual(PREP._native_policy_switches(PREP.DEFAULT_NATIVE_POLICY), [])
        self.assertEqual(PREP._native_policy_switches(zn), ["--allow-fixed-zinc"])

    def test_fixed_zinc_requires_native_prep(self):
        with self.assertRaises(ValueError):
            PREP.resolve_native_policy(False, allow_fixed_zinc=True)

    def test_fixed_zinc_unsupported_binary_fails_before_any_target(self):
        with Harness(self, HELP_OLD) as h, \
                mock.patch.object(PREP, "_extract_raw_target") as extract:
            with self.assertRaisesRegex(ValueError, "--allow-fixed-zinc"):
                self._cohort(h, allow_fixed_zinc=True)
        extract.assert_not_called()
        self.assertEqual(len(h.calls), 1)
        self.assertIn("--help", h.calls[0])
        self.assertFalse((self.root / "out.json").exists())

    def test_fixed_zinc_manifest_records_distinct_policy_and_stage_accounting(self):
        def reject(cmd, **kw):
            if "--help" in cmd:
                return subprocess.CompletedProcess(cmd, 0, HELP_ZN, "")
            return subprocess.CompletedProcess(cmd, 1, "", "Zn site occupancy is not 1.00")

        with Harness(self, HELP_ZN) as h, mock.patch.object(PREP.subprocess, "run", reject), \
                mock.patch.object(PREP, "_extract_raw_target", lambda *_a: raw_paths(self.root)):
            m = self._cohort(h, allow_fixed_zinc=True)
        pol = m["native_preparation_policy"]
        self.assertEqual(pol["hetero"], "fixed-zinc-pdb")
        self.assertEqual(pol["cli_preflight"], "supported")
        self.assertEqual(pol["disulfides"], "declared")
        self.assertEqual(pol["incomplete_residues"], "reject")
        self.assertIn("hetero=fixed-zinc-pdb", pol["name"])
        # CLI rejection keeps the original reason and the native-prep stage.
        self.assertEqual(m["targets"][0]["prep_status"], "prep_failed")
        self.assertEqual(m["targets"][0]["failure_stage"], PREP.STAGE_NATIVE_COMPLEX_PREP)
        self.assertEqual(m["targets"][0]["rejection_reason"], "Zn site occupancy is not 1.00")
        self.assertEqual(m["summary"]["planned"], 2)

    def test_fixed_divalent_flag_passed_once_and_is_distinct_policy(self):
        policy = PREP.resolve_native_policy(True, True, True, allow_fixed_divalent_ions=True)
        with Harness(self) as h:
            res = self.one(h, policy)
        cmd = h.calls[0]
        self.assertEqual(cmd.count("--allow-fixed-divalent-ions"), 1)
        self.assertNotIn("--allow-fixed-zinc", cmd)
        self.assertNotIn("--drop-hetero", cmd)
        self.assertEqual(cmd[cmd.index("--disulfides") + 1], "infer")
        self.assertEqual(cmd[cmd.index("--scoring") + 1], "vina")
        self.assertEqual(res["prep_status"], "prepared")
        self.assertEqual(policy["hetero"], "fixed-divalent-pdb")
        zn = PREP.resolve_native_policy(True, allow_fixed_zinc=True)
        self.assertIn("hetero=fixed-divalent-pdb", policy["name"])
        self.assertNotEqual(policy["name"], zn["name"])
        self.assertEqual(PREP.resolve_native_policy(True), PREP.DEFAULT_NATIVE_POLICY)
        self.assertEqual(PREP.DEFAULT_NATIVE_POLICY["hetero"], "reject")
        self.assertEqual(
            PREP._native_policy_switches(PREP.resolve_native_policy(True, allow_fixed_divalent_ions=True)),
            ["--allow-fixed-divalent-ions"],
        )

    def test_fixed_divalent_conflicts_and_requires_native_prep(self):
        with self.assertRaisesRegex(ValueError, "mutually exclusive"):
            PREP.resolve_native_policy(True, allow_fixed_zinc=True, allow_fixed_divalent_ions=True)
        with self.assertRaises(ValueError):
            PREP.resolve_native_policy(False, allow_fixed_divalent_ions=True)
        argv = ["prepare", "--ferrumdock", str(self.fd), "--native-prep",
                "--allow-fixed-zinc", "--allow-fixed-divalent-ions"]
        with mock.patch.object(sys, "argv", argv), \
                mock.patch.object(PREP, "prepare_cohort") as cohort, \
                self.assertRaises(SystemExit):
            PREP.main()
        cohort.assert_not_called()

    def test_fixed_divalent_unavailable_binary_fails_before_any_target(self):
        # A Zn-only binary must not satisfy the divalent switch.
        with Harness(self, HELP_ZN) as h, \
                mock.patch.object(PREP, "_extract_raw_target") as extract:
            with self.assertRaisesRegex(ValueError, "--allow-fixed-divalent-ions"):
                self._cohort(h, allow_fixed_divalent_ions=True)
        extract.assert_not_called()
        self.assertFalse((self.root / "out.json").exists())

    def test_fixed_divalent_cli_flag_and_failed_row_receipt(self):
        argv = ["prepare", "--ferrumdock", str(self.fd), "--native-prep", "--allow-fixed-divalent-ions"]
        with mock.patch.object(sys, "argv", argv), \
                mock.patch.object(PREP, "prepare_cohort", return_value={"summary": {}}) as cohort:
            PREP.main()
        self.assertTrue(cohort.call_args.kwargs["allow_fixed_divalent_ions"])
        self.assertFalse(cohort.call_args.kwargs["allow_fixed_zinc"])

        calls = []

        def reject(cmd, **kw):
            calls.append(cmd)
            if "--help" in cmd:
                return subprocess.CompletedProcess(cmd, 0, HELP_DIV, "")
            return subprocess.CompletedProcess(cmd, 1, "", "Mg site is not isolated")

        with Harness(self, HELP_DIV) as h, mock.patch.object(PREP.subprocess, "run", reject), \
                mock.patch.object(PREP, "_extract_raw_target", lambda *_a: raw_paths(self.root)):
            m = self._cohort(h, allow_fixed_divalent_ions=True)
        pol = m["native_preparation_policy"]
        self.assertEqual(pol["hetero"], "fixed-divalent-pdb")
        self.assertEqual(pol["cli_preflight"], "supported")
        self.assertEqual(m["targets"][0]["prep_status"], "prep_failed")
        self.assertEqual(m["targets"][0]["failure_stage"], PREP.STAGE_NATIVE_COMPLEX_PREP)
        self.assertEqual(m["targets"][0]["rejection_reason"], "Mg site is not isolated")
        self.assertEqual(m["summary"]["planned"], 2)
        build = [c for c in calls if "--help" not in c][0]
        self.assertEqual(build.count("--allow-fixed-divalent-ions"), 1)

    def _report_run(self, report, raw=None):
        self.cmds = []

        def run(cmd, **_kw):
            self.cmds.append(list(cmd))
            if "--help" in cmd:
                return subprocess.CompletedProcess(cmd, 0, HELP_NEW + " [--observed-v2000-carbon-stereo] [--retain-edo-gol] [--retain-sulfate] [--retain-dms]", "")
            out = Path(cmd[cmd.index("--out-dir") + 1])
            out.mkdir(parents=True)
            for fn in ("receptor.pdbqt", "receptor.fdmol", "ligand.fdmol"):
                (out / fn).write_text(fn)
            (out / "ligand.pdbqt").write_text(PDBQT)
            if raw is not None:
                (out / "complex-preparation.json").write_text(raw)
            elif report is not None:
                (out / "complex-preparation.json").write_text(json.dumps(report))
            return subprocess.CompletedProcess(cmd, 0, "", "")
        return run

    def test_stereo_and_solvent_opt_ins_are_independent_and_compose(self):
        base = PREP.resolve_native_policy(True)
        stereo = PREP.resolve_native_policy(True, observed_v2000_carbon_stereo=True)
        solvent = PREP.resolve_native_policy(True, retain_edo_gol=True)
        both = PREP.resolve_native_policy(
            True, True, False, allow_fixed_divalent_ions=True,
            observed_v2000_carbon_stereo=True, retain_edo_gol=True,
        )
        self.assertEqual(base, PREP.DEFAULT_NATIVE_POLICY)
        self.assertEqual(len({base["name"], stereo["name"], solvent["name"], both["name"]}), 4)
        self.assertNotIn("omitted", solvent["name"])
        self.assertFalse(solvent["omit_incomplete_outside_box"])
        self.assertEqual(PREP._native_policy_switches(stereo), ["--observed-v2000-carbon-stereo"])
        self.assertEqual(PREP._native_policy_switches(solvent), ["--retain-edo-gol"])
        with self.assertRaises(ValueError):
            PREP.resolve_native_policy(False, retain_edo_gol=True)
        with self.assertRaises(ValueError):
            PREP.resolve_native_policy(False, observed_v2000_carbon_stereo=True)
        with Harness(self) as h:
            res = self.one(h, None)
        self.assertNotIn("native_preparation_receipt", res)
        self.assertNotIn("--retain-edo-gol", h.calls[0])
        self.assertNotIn("--observed-v2000-carbon-stereo", h.calls[0])

    def test_opt_ins_pass_flags_once_and_record_receipt(self):
        policy = PREP.resolve_native_policy(
            True, True, True, allow_fixed_divalent_ions=True,
            observed_v2000_carbon_stereo=True, retain_edo_gol=True,
        )
        report = solvent_report([solvent_group("EDO")])
        report["ligand"].update({
            "options": "native 3d sdf v2000 stereo=y", "stereo_policy": STEREO_POLICY,
            "stereo_coordinates": STEREO_COORDS, "observed_parity_source_atoms": [3],
        })
        with Harness(self) as h, mock.patch.object(PREP.subprocess, "run", self._report_run(report)):
            res = self.one(h, policy)
        self.assertEqual(res["prep_status"], "prepared")
        rec = res["native_preparation_receipt"]
        self.assertEqual(rec["ligand_observed_parity_source_atoms"], [3])
        self.assertEqual(rec["retained_solvent_groups"][0]["source_serials"], [100, 101, 102, 103])
        self.assertEqual(rec["retained_solvent_hydrogen_provenance"], "observed-source")
        self.assertEqual(rec["retained_solvent_policy"], "edo-gol-ccd-v1")
        build = self.cmds[0]
        self.assertEqual(build.count("--retain-edo-gol"), 1)
        self.assertEqual(build.count("--observed-v2000-carbon-stereo"), 1)
        self.assertEqual(build.count("--allow-fixed-divalent-ions"), 1)
        self.assertNotIn("--drop-hetero", build)

    def test_opt_in_report_missing_fails_row_without_fallback(self):
        policy = PREP.resolve_native_policy(True, retain_edo_gol=True)
        with Harness(self) as h, mock.patch.object(
            PREP.subprocess, "run", self._report_run({"receptor": {"options": "x"}, "ligand": {"options": "y"}})
        ):
            with self.assertRaisesRegex(ValueError, "retained_solvent_groups"):
                self.one(h, policy)
        self.assertFalse((self.targets / "1ABC_LIG").exists())

    def _sulfate_group(self, **over):
        g = {
            "model": None, "chain": "A", "residue_name": "SO4", "residue_seq": 301,
            "insertion_code": None, "policy": "so4-ccd-v1",
            "charge_domain": "native-gasteiger12-sulfate-approx-v1",
            "atom_names": ["S", "O1", "O2", "O3", "O4"],
            "source_serials": [30, 31, 32, 33, 34], "source_lines": [40, 41, 42, 43, 44],
            "source_ordinals": [30, 31, 32, 33, 34],
            "source_formal_charges": [None, None, None, None, None],
            "formal_charges": [0, 0, 0, -1, -1],
            "partial_charges_e": [0.0, -0.5, -0.5, -0.5, -0.5],
            "formal_total_e": -2, "partial_total_e": -2.0, "output_serials": [20, 21, 22, 23, 24],
        }
        g.update(over)
        return g

    def _sulfate_report(self, groups=None, **over):
        groups = [self._sulfate_group()] if groups is None else groups
        rec = {
            "options": "pdb x retain-sulfate=so4-ccd-v1",
            "retained_sulfate_policy": "so4-ccd-v1",
            "retained_sulfate_charge_domain": "native-gasteiger12-sulfate-approx-v1",
            "retained_sulfate_group_count": len(groups),
            "retained_sulfate_groups": groups,
        }
        rec.update(over)
        return {"receptor": rec, "ligand": {"options": "y"}}

    def test_sulfate_policy_is_independent_distinct_and_default_unchanged(self):
        base = PREP.resolve_native_policy(True)
        sulf = PREP.resolve_native_policy(True, retain_sulfate=True)
        solv = PREP.resolve_native_policy(True, retain_edo_gol=True)
        both = PREP.resolve_native_policy(True, retain_edo_gol=True, retain_sulfate=True)
        zn = PREP.resolve_native_policy(True, allow_fixed_zinc=True, retain_sulfate=True)
        self.assertEqual(base, PREP.DEFAULT_NATIVE_POLICY)
        self.assertEqual(len({p["name"] for p in (base, sulf, solv, both, zn)}), 5)
        self.assertIn("sulfate=retain-so4-ccd", sulf["name"])
        self.assertNotIn("solvent", sulf["name"])
        self.assertEqual(sulf["hetero"], "reject")
        self.assertEqual(zn["hetero"], "fixed-zinc-pdb")
        self.assertFalse(sulf["omit_incomplete_outside_box"])
        self.assertEqual(PREP._native_policy_switches(sulf), ["--retain-sulfate"])
        self.assertEqual(
            PREP._native_policy_switches(both), ["--retain-edo-gol", "--retain-sulfate"]
        )
        with self.assertRaises(ValueError):
            PREP.resolve_native_policy(False, retain_sulfate=True)

    def test_sulfate_flag_passed_once_and_receipt_recorded_alone_and_combined(self):
        for kw, want_solvent in (({}, False), ({"retain_edo_gol": True}, True)):
            policy = PREP.resolve_native_policy(True, retain_sulfate=True, **kw)
            report = self._sulfate_report()
            if want_solvent:
                report["receptor"].update(solvent_report([solvent_group("EDO", legacy=True)])["receptor"])
            with Harness(self) as h, mock.patch.object(PREP.subprocess, "run", self._report_run(report)):
                res = self.one(h, policy)
            build = self.cmds[0]
            self.assertEqual(build.count("--retain-sulfate"), 1)
            self.assertEqual(build.count("--retain-edo-gol"), int(want_solvent))
            self.assertNotIn("--drop-hetero", build)
            rec = res["native_preparation_receipt"]
            self.assertEqual(rec["retained_sulfate_policy"], "so4-ccd-v1")
            self.assertEqual(rec["retained_sulfate_group_count"], 1)
            self.assertEqual(rec["retained_sulfate_groups"][0]["source_serials"], [30, 31, 32, 33, 34])
            self.assertEqual("retained_solvent_policy" in rec, want_solvent)
            if want_solvent:
                # Older CLI report without source-H fields: provenance is unknown, not observed.
                self.assertEqual(rec["retained_solvent_hydrogen_provenance"], "unknown")
            shutil.rmtree(self.targets / "1ABC_LIG")

    def test_sulfate_requested_with_zero_groups_is_explicit(self):
        policy = PREP.resolve_native_policy(True, retain_sulfate=True)
        with Harness(self) as h, mock.patch.object(
            PREP.subprocess, "run", self._report_run(self._sulfate_report(groups=[]))
        ):
            res = self.one(h, policy)
        rec = res["native_preparation_receipt"]
        self.assertEqual(rec["retained_sulfate_group_count"], 0)
        self.assertEqual(rec["retained_sulfate_groups"], [])

    def test_sulfate_requested_receipt_is_strictly_typed_and_never_unknown(self):
        policy = PREP.resolve_native_policy(True, retain_sulfate=True)
        bad_reports = {
            "absent keys (older CLI)": {"receptor": {"options": "x"}, "ligand": {"options": "y"}},
            "wrong policy": self._sulfate_report(retained_sulfate_policy="so4-ccd-v0"),
            "wrong domain": self._sulfate_report(retained_sulfate_charge_domain="other"),
            "count mismatch": self._sulfate_report(retained_sulfate_group_count=2),
            "bool count": self._sulfate_report(groups=[], retained_sulfate_group_count=False),
            "short serial array": self._sulfate_report(
                groups=[self._sulfate_group(source_serials=[30, 31, 32, 33])]),
            "string serial": self._sulfate_report(
                groups=[self._sulfate_group(source_lines=[40, 41, "42", 43, 44])]),
            "bad names": self._sulfate_report(
                groups=[self._sulfate_group(atom_names=["S", "O1", "O2", "O3", "O5"])]),
            "short charges": self._sulfate_report(
                groups=[self._sulfate_group(partial_charges_e=[0.1, -0.5])]),
            "bool charge": self._sulfate_report(
                groups=[self._sulfate_group(partial_charges_e=[0.1, True, -0.5, -0.5, -0.5])]),
            "bad declared charge": self._sulfate_report(
                groups=[self._sulfate_group(source_formal_charges=[None, None, None, "x", None])]),
            "group not object": self._sulfate_report(groups=["x"]),
            "wrong residue": self._sulfate_report(groups=[self._sulfate_group(residue_name="GOL")]),
            "bad chain": self._sulfate_report(groups=[self._sulfate_group(chain="")]),
            "bool residue_seq": self._sulfate_report(groups=[self._sulfate_group(residue_seq=True)]),
            "bad model": self._sulfate_report(groups=[self._sulfate_group(model="1")]),
            "bad insertion code": self._sulfate_report(groups=[self._sulfate_group(insertion_code="AB")]),
            "formal charges contradict CCD": self._sulfate_report(
                groups=[self._sulfate_group(formal_charges=[0, -1, 0, -1, 0])]),
            "formal total not -2": self._sulfate_report(groups=[self._sulfate_group(formal_total_e=-1)]),
            "declared charge contradicts": self._sulfate_report(
                groups=[self._sulfate_group(source_formal_charges=[None, None, None, 0, -1])]),
            "partial total not conserved": self._sulfate_report(
                groups=[self._sulfate_group(partial_charges_e=[0.0, -0.4, -0.5, -0.5, -0.5], partial_total_e=-1.9)]),
            "partial total not the sum": self._sulfate_report(
                groups=[self._sulfate_group(partial_total_e=-2.5)]),
            "nan partial": self._sulfate_report(groups=[self._sulfate_group(
                partial_charges_e=[float("nan"), -0.5, -0.5, -0.5, -0.5])]),
            "nan total": self._sulfate_report(groups=[self._sulfate_group(partial_total_e=float("nan"))]),
            "huge partial": self._sulfate_report(groups=[self._sulfate_group(
                partial_charges_e=[10 ** 400, -0.5, -0.5, -0.5, -0.5])]),
            "repeated serial": self._sulfate_report(groups=[self._sulfate_group(source_serials=[30, 30, 32, 33, 34])]),
            "zero line": self._sulfate_report(groups=[self._sulfate_group(source_lines=[0, 41, 42, 43, 44])]),
            "repeated ordinal": self._sulfate_report(
                groups=[self._sulfate_group(source_ordinals=[30, 31, 31, 33, 34])]),
            "repeated output serial": self._sulfate_report(
                groups=[self._sulfate_group(output_serials=[20, 21, 22, 23, 23])]),
            "repeated residue identity": self._sulfate_report(
                groups=[self._sulfate_group(), self._sulfate_group(
                    source_lines=[50, 51, 52, 53, 54], source_ordinals=[40, 41, 42, 43, 44],
                    output_serials=[30, 31, 32, 33, 34])]),
            "groups share output serials": self._sulfate_report(
                groups=[self._sulfate_group(), self._sulfate_group(
                    residue_seq=302, source_lines=[50, 51, 52, 53, 54],
                    source_ordinals=[40, 41, 42, 43, 44])]),
            "group policy": self._sulfate_report(groups=[self._sulfate_group(policy="x")]),
        }
        for label, report in bad_reports.items():
            with self.subTest(label), Harness(self) as h, mock.patch.object(
                PREP.subprocess, "run", self._report_run(report)
            ):
                with self.assertRaises(ValueError):
                    self.one(h, policy)
            self.assertFalse((self.targets / "1ABC_LIG").exists(), label)

    def _dms_group(self, observed=False, seq=501, base=60, **over):
        heavy, pairs = PREP.DMS_CCD
        out = [base + i for i in range(4)]
        g = {
            "model": None, "chain": "A", "residue_name": "DMS", "residue_seq": seq,
            "insertion_code": None, "atom_names": list(heavy),
            "source_serials": [base * 10 + i for i in range(4)],
            "source_lines": [base * 10 + 100 + i for i in range(4)], "output_serials": out,
            "hydrogen_source": "observed-source" if observed else "modeled-heavy-only",
            "source_hydrogens": [],
        }
        if observed:
            g["source_hydrogens"] = [
                {"atom_name": h, "parent_atom_name": parent, "source_serial": base * 10 + 50 + i,
                 "source_line": base * 10 + 150 + i, "source_ordinal": base * 10 + 50 + i,
                 "source_formal_charge": None, "output_identity": "merged-into-parent",
                 "output_serial": None, "merged_parent_output_serial": out[heavy.index(parent)],
                 "transferred_charge_e": 0.0 if i == 0 else 0.03}
                for i, (h, parent) in enumerate(pairs)
            ]
        g.update(over)
        return g

    def _dms_report(self, groups=None, options=None, **over):
        groups = [self._dms_group()] if groups is None else groups
        if options is None:
            options = "pdb x" + (" retain-dms=dms-ccd-v1" if groups else "")
            if any(g.get("source_hydrogens") for g in groups if isinstance(g, dict)):
                options += " dms-hydrogens=observed-complete-v1"
        rec = {
            "options": options, "retained_dms_policy": "dms-ccd-v1",
            "retained_dms_charge_domain": "native-gasteiger12-dms-approx-v1",
            "retained_dms_group_count": len(groups), "retained_dms_groups": groups,
        }
        rec.update(over)
        return {"receptor": rec, "ligand": {"options": "y"}}

    def test_dms_policy_is_independent_distinct_and_default_unchanged(self):
        base = PREP.resolve_native_policy(True)
        dms = PREP.resolve_native_policy(True, retain_dms=True)
        every = PREP.resolve_native_policy(
            True, retain_edo_gol=True, retain_sulfate=True, retain_dms=True, allow_fixed_zinc=True)
        self.assertEqual(base, PREP.DEFAULT_NATIVE_POLICY)
        self.assertEqual(dms["dms"], "retain-dms-ccd")
        self.assertIn("dms=retain-dms-ccd", dms["name"])
        self.assertTrue(dms["name"].startswith(base["name"]))
        for key in ("solvent", "sulfate", "ligand_stereo"):
            self.assertNotIn(key, dms)
        self.assertEqual(PREP._native_policy_switches(dms), ["--retain-dms"])
        self.assertEqual(
            PREP._native_policy_switches(every),
            ["--allow-fixed-zinc", "--retain-edo-gol", "--retain-sulfate", "--retain-dms"],
        )
        with self.assertRaises(ValueError):
            PREP.resolve_native_policy(False, retain_dms=True)

    def test_dms_preflight_requires_help_switch(self):
        policy = PREP.resolve_native_policy(True, retain_dms=True)

        def run(help_text):
            return lambda cmd, **_kw: subprocess.CompletedProcess(cmd, 0, help_text, "")

        with mock.patch.object(PREP.subprocess, "run", run(HELP_NEW + " [--retain-sulfate]")):
            with self.assertRaisesRegex(ValueError, "--retain-dms"):
                PREP.preflight_native_cli(Path("x"), policy)
        with mock.patch.object(PREP.subprocess, "run", run(HELP_NEW + " [--retain-dms]")):
            self.assertEqual(PREP.preflight_native_cli(Path("x"), policy), "supported")

    def test_dms_flag_passed_once_and_receipt_recorded_heavy_only_observed_and_zero(self):
        policy = PREP.resolve_native_policy(True, retain_dms=True)
        cases = {
            "modeled-heavy-only": ([self._dms_group()], "modeled-heavy-only", 1),
            "observed-source": ([self._dms_group(observed=True)], "observed-source", 1),
            "mixed": ([self._dms_group(), self._dms_group(observed=True, seq=502, base=80)], "mixed", 2),
            "none": ([], "none", 0),
        }
        for label, (groups, want, count) in cases.items():
            with self.subTest(label), Harness(self) as h, mock.patch.object(
                PREP.subprocess, "run", self._report_run(self._dms_report(groups))
            ):
                res = self.one(h, policy)
                self.assertEqual(self.cmds[0].count("--retain-dms"), 1)
                self.assertNotIn("--drop-hetero", self.cmds[0])
                rec = res["native_preparation_receipt"]
                self.assertEqual(rec["retained_dms_policy"], "dms-ccd-v1")
                self.assertEqual(rec["retained_dms_charge_domain"], "native-gasteiger12-dms-approx-v1")
                self.assertEqual(rec["retained_dms_group_count"], count)
                self.assertEqual(rec["retained_dms_hydrogen_provenance"], want)
                self.assertEqual(len(rec["retained_dms_groups"]), count)
                shutil.rmtree(self.targets / "1ABC_LIG")

    def test_dms_composes_with_other_retention_and_requires_disjoint_outputs(self):
        policy = PREP.resolve_native_policy(
            True, retain_edo_gol=True, retain_sulfate=True, retain_dms=True, allow_fixed_zinc=True)
        report = self._dms_report([self._dms_group(observed=True)])
        report["receptor"].update(solvent_report([solvent_group("EDO"), solvent_group("GOL", seq=402, base=30)])["receptor"]
                                  | {"options": report["receptor"]["options"] + " retain-solvent=edo-gol-ccd-v1"})
        report["receptor"].update(self._sulfate_report()["receptor"] | {"options": report["receptor"]["options"]})
        with Harness(self) as h, mock.patch.object(PREP.subprocess, "run", self._report_run(report)):
            res = self.one(h, policy)
        rec = res["native_preparation_receipt"]
        self.assertEqual(rec["retained_dms_group_count"], 1)
        self.assertEqual(rec["retained_solvent_group_count"], 2)
        self.assertEqual(rec["retained_sulfate_group_count"], 1)
        for cmd_flag in ("--retain-dms", "--retain-edo-gol", "--retain-sulfate", "--allow-fixed-zinc"):
            self.assertEqual(self.cmds[0].count(cmd_flag), 1)
        shutil.rmtree(self.targets / "1ABC_LIG")
        # Output-serial collision with any other retained family fails the row.
        for label in ("solvent output", "sulfate output"):
            bad = json.loads(json.dumps(report))
            if label == "solvent output":
                bad["receptor"]["retained_solvent_groups"] = [solvent_group("EDO", base=60)]
                bad["receptor"]["retained_solvent_group_count"] = 1
            else:
                bad["receptor"]["retained_sulfate_groups"][0]["output_serials"] = [60, 61, 62, 63, 64]
            with self.subTest(label), Harness(self) as h, mock.patch.object(
                PREP.subprocess, "run", self._report_run(bad)
            ):
                with self.assertRaisesRegex(ValueError, "share"):
                    self.one(h, policy)

    def test_dms_observed_h_source_line_may_not_collide_with_other_family(self):
        policy = PREP.resolve_native_policy(
            True, retain_edo_gol=True, retain_sulfate=True, retain_dms=True, allow_fixed_zinc=True)
        base = self._dms_report([self._dms_group(observed=True)])
        base["receptor"].update(self._sulfate_report()["receptor"] | {"options": base["receptor"]["options"]})
        base["receptor"].update(solvent_report([solvent_group("EDO")])["receptor"]
                                | {"options": base["receptor"]["options"] + " retain-solvent=edo-gol-ccd-v1"})
        dms = base["receptor"]["retained_dms_groups"][0]
        self.assertTrue(dms["source_hydrogens"])
        sources = {
            "sulfate heavy": base["receptor"]["retained_sulfate_groups"][0]["source_lines"][0],
            "solvent heavy": base["receptor"]["retained_solvent_groups"][0]["source_lines"][0],
            "solvent H": base["receptor"]["retained_solvent_groups"][0]["source_hydrogens"][0]["source_line"]
            if base["receptor"]["retained_solvent_groups"][0]["source_hydrogens"] else None,
        }
        for label, line in sources.items():
            if line is None:
                continue
            bad = json.loads(json.dumps(base))
            bad["receptor"]["retained_dms_groups"][0]["source_hydrogens"][0]["source_line"] = line
            with self.subTest(label), Harness(self) as h, mock.patch.object(
                PREP.subprocess, "run", self._report_run(bad)
            ):
                with self.assertRaisesRegex(ValueError, "share source_lines"):
                    self.one(h, policy)
        shutil.rmtree(self.targets / "1ABC_LIG", ignore_errors=True)

    def test_dms_requested_receipt_is_strictly_validated_and_never_unknown(self):
        policy = PREP.resolve_native_policy(True, retain_dms=True)
        obs = self._dms_group(observed=True)

        def hs_edit(idx=2, **kw):
            g = self._dms_group(observed=True)
            g["source_hydrogens"][idx].update(kw)
            return g

        def swapped():
            g = self._dms_group(observed=True)
            g["source_hydrogens"][0], g["source_hydrogens"][1] = g["source_hydrogens"][1], g["source_hydrogens"][0]
            return g

        dup_line = self._dms_group(observed=True)
        dup_line["source_hydrogens"][1]["source_line"] = dup_line["source_hydrogens"][0]["source_line"]
        heavy_clash = self._dms_group(observed=True)
        heavy_clash["source_hydrogens"][0]["source_line"] = heavy_clash["source_lines"][0]
        short = self._dms_group(observed=True)
        short["source_hydrogens"] = short["source_hydrogens"][:5]
        no_prov = self._dms_group()
        del no_prov["hydrogen_source"], no_prov["source_hydrogens"]
        bad = {
            "absent keys (older CLI)": {"receptor": {"options": "x"}, "ligand": {"options": "y"}},
            "wrong policy": self._dms_report(retained_dms_policy="dms-ccd-v0"),
            "wrong domain": self._dms_report(retained_dms_charge_domain="other"),
            "count mismatch": self._dms_report(retained_dms_group_count=2),
            "bool count": self._dms_report(groups=[], retained_dms_group_count=False),
            "null groups": self._dms_report(retained_dms_groups=None),
            "group not object": self._dms_report(groups=["x"], options="retain-dms=dms-ccd-v1"),
            "wrong residue": self._dms_report(groups=[self._dms_group(residue_name="EDO")]),
            "bad names": self._dms_report(groups=[self._dms_group(atom_names=["S", "O", "C2", "C1"])]),
            "five output atoms": self._dms_report(groups=[self._dms_group(output_serials=[60, 61, 62, 63, 64])]),
            "repeated output": self._dms_report(groups=[self._dms_group(output_serials=[60, 61, 62, 62])]),
            "repeated source line": self._dms_report(groups=[self._dms_group(source_lines=[1, 1, 2, 3])]),
            "bool serial": self._dms_report(groups=[self._dms_group(source_serials=[True, 2, 3, 4])]),
            "zero line": self._dms_report(groups=[self._dms_group(source_lines=[0, 1, 2, 3])]),
            "bad model": self._dms_report(groups=[self._dms_group(model="1")]),
            "bad chain": self._dms_report(groups=[self._dms_group(chain="")]),
            "missing hydrogen provenance": self._dms_report(groups=[no_prov]),
            "hydrogen_source contradicts": self._dms_report(
                groups=[self._dms_group(hydrogen_source="observed-source")]),
            "observed claims modeled": self._dms_report(groups=[self._dms_group(
                observed=True, hydrogen_source="modeled-heavy-only")]),
            "partial observed set": self._dms_report(groups=[short]),
            "hydrogen out of CCD order": self._dms_report(groups=[swapped()]),
            "wrong parent": self._dms_report(groups=[hs_edit(5, parent_atom_name="C1")]),
            "retained methyl hydrogen": self._dms_report(groups=[hs_edit(
                output_identity="retained", output_serial=60, merged_parent_output_serial=None,
                transferred_charge_e=None)]),
            "wrong merged parent serial": self._dms_report(groups=[hs_edit(merged_parent_output_serial=63)]),
            "nan transfer": self._dms_report(groups=[hs_edit(transferred_charge_e=float("nan"))]),
            "null transfer": self._dms_report(groups=[hs_edit(transferred_charge_e=None)]),
            "bool transfer": self._dms_report(groups=[hs_edit(transferred_charge_e=True)]),
            "charged source hydrogen": self._dms_report(groups=[hs_edit(source_formal_charge=1)]),
            "duplicate source hydrogen line": self._dms_report(groups=[dup_line]),
            "hydrogen line equals heavy line": self._dms_report(groups=[heavy_clash]),
            "repeated residue identity": self._dms_report(
                groups=[self._dms_group(), self._dms_group(source_lines=[1, 2, 3, 4], output_serials=[1, 2, 3, 4],
                                                           source_serials=[1, 2, 3, 4])]),
            "groups share output serials": self._dms_report(
                groups=[self._dms_group(), self._dms_group(residue_seq=502, source_lines=[1, 2, 3, 4],
                                                           source_serials=[1, 2, 3, 4])]),
            "options lack token for groups": self._dms_report(options="pdb x"),
            "options carry token for zero groups": self._dms_report(groups=[], options="pdb x retain-dms=dms-ccd-v1"),
            "options claim observed without any": self._dms_report(
                options="pdb x retain-dms=dms-ccd-v1 dms-hydrogens=observed-complete-v1"),
            "options omit observed token": self._dms_report(groups=[obs], options="pdb x retain-dms=dms-ccd-v1"),
        }
        for label, report in bad.items():
            with self.subTest(label), Harness(self) as h, mock.patch.object(
                PREP.subprocess, "run", self._report_run(report)
            ):
                with self.assertRaises(ValueError):
                    self.one(h, policy)
            self.assertFalse((self.targets / "1ABC_LIG").exists(), label)

    def test_dms_not_requested_keeps_older_receipts_without_dms_keys(self):
        policy = PREP.resolve_native_policy(True, retain_sulfate=True)
        with Harness(self) as h, mock.patch.object(
            PREP.subprocess, "run", self._report_run(self._sulfate_report())
        ):
            res = self.one(h, policy)
        rec = res["native_preparation_receipt"]
        self.assertFalse([k for k in rec if "dms" in k])
        self.assertNotIn("--retain-dms", self.cmds[0])

    def test_sulfate_not_requested_keeps_older_artifacts_and_adds_no_sulfate_receipt(self):
        policy = PREP.resolve_native_policy(True, retain_edo_gol=True)
        report = solvent_report([solvent_group("EDO", legacy=True)])
        with Harness(self) as h, mock.patch.object(PREP.subprocess, "run", self._report_run(report)):
            res = self.one(h, policy)
        rec = res["native_preparation_receipt"]
        self.assertFalse(any(k.startswith("retained_sulfate") for k in rec))
        self.assertNotIn("--retain-sulfate", self.cmds[0])
        self.assertEqual(rec["retained_solvent_hydrogen_provenance"], "unknown")

    def _solvent_row(self, groups, **over):
        policy = PREP.resolve_native_policy(True, retain_edo_gol=True)
        with Harness(self) as h, mock.patch.object(
            PREP.subprocess, "run", self._report_run(solvent_report(groups, **over))
        ):
            return self.one(h, policy)

    def test_solvent_source_hydrogen_receipt_classes_are_exact(self):
        cases = (
            ([], "none"),
            ([solvent_group("EDO", legacy=True), solvent_group("GOL", legacy=True, seq=402, base=30)], "unknown"),
            ([solvent_group("EDO")], "observed-source"),
            ([solvent_group("GOL", observed=False)], "modeled-heavy-only"),
            ([solvent_group("EDO"), solvent_group("GOL", observed=False, seq=402, base=30)], "mixed"),
            ([solvent_group("GOL"), solvent_group("EDO", seq=402, base=30)], "observed-source"),
            # Position binding assumes no order of source_hydrogens/source_serials and no numbering.
            ([reordered_hydrogens(solvent_group("EDO", base=77)),
              reordered_hydrogens(solvent_group("GOL", seq=402, base=3))], "observed-source"),
        )
        for groups, want in cases:
            with self.subTest(want=want, n=len(groups)):
                res = self._solvent_row(groups)
                self.assertEqual(res["native_preparation_receipt"]["retained_solvent_hydrogen_provenance"], want)
                self.assertEqual(res["native_preparation_receipt"]["retained_solvent_group_count"], len(groups))
                shutil.rmtree(self.targets / "1ABC_LIG")

    def test_solvent_receipt_rejects_malformed_mixed_and_contradictory_groups(self):
        def with_h(g, i, **kw):
            hs = [dict(h) for h in g["source_hydrogens"]]
            hs[i].update(kw)
            return {**g, "source_hydrogens": hs}
        e, gol = solvent_group("EDO"), solvent_group("GOL", seq=402, base=30)
        legacy = solvent_group("EDO", legacy=True, seq=403, base=50)
        bad = {
            "malformed group after legacy group": [legacy, "x"],
            "malformed group after legacy group (dict)": [legacy, {**e, "residue_seq": None}],
            "legacy mixed with current": [legacy, e],
            "current mixed with legacy": [e, legacy],
            "half-present provenance": [{k: v for k, v in e.items() if k != "source_hydrogens"}],
            "observed with empty list": [{**e, "source_hydrogens": []}],
            "modeled with hydrogens": [{**e, "hydrogen_source": "modeled-heavy-only"}],
            "unknown source class": [{**e, "hydrogen_source": "invented"}],
            "partial observed set": [{**e, "source_hydrogens": e["source_hydrogens"][:2]}],
            "duplicate hydrogen": [{**e, "source_hydrogens": e["source_hydrogens"][:5] + [e["source_hydrogens"][0]]}],
            "wrong CCD parent": [with_h(e, 0, parent_atom_name="O1")],
            "carbon H reported retained": [with_h(e, 0, output_identity="retained", output_serial=10,
                                                  merged_parent_output_serial=None, transferred_charge_e=None)],
            "oxygen H reported merged": [with_h(e, 2, output_identity="merged-into-parent", output_serial=None,
                                                merged_parent_output_serial=11, transferred_charge_e=0.1)],
            "retained carries merge fields": [with_h(e, 2, transferred_charge_e=0.1)],
            "merged carries output serial": [with_h(e, 0, output_serial=14)],
            "merged parent not an output atom": [with_h(e, 0, merged_parent_output_serial=99)],
            "retained serial not an output atom": [with_h(e, 2, output_serial=99)],
            "inconsistent parent serial": [with_h(e, 1, merged_parent_output_serial=11)],
            "nan charge": [with_h(e, 0, transferred_charge_e=float("nan"))],
            "inf charge": [with_h(e, 0, transferred_charge_e=float("inf"))],
            "huge int charge": [with_h(e, 0, transferred_charge_e=10 ** 400)],
            "bool charge": [with_h(e, 0, transferred_charge_e=True)],
            "nonzero source charge": [with_h(e, 0, source_formal_charge=1)],
            "string ordinal": [with_h(e, 0, source_ordinal="1")],
            "zero line": [with_h(e, 0, source_line=0)],
            "repeated ordinal": [with_h(e, 1, source_ordinal=e["source_hydrogens"][0]["source_ordinal"])],
            "hydrogen reuses heavy line": [with_h(e, 0, source_line=e["source_lines"][0])],
            "missing hydrogen field": [{**e, "source_hydrogens": [
                {k: v for k, v in e["source_hydrogens"][0].items() if k != "source_formal_charge"}
            ] + e["source_hydrogens"][1:]}],
            "wrong heavy atoms": [{**e, "atom_names": ["C1", "O1", "C2"]}],
            "unknown residue": [{**e, "residue_name": "SO4"}],
            "bad chain": [{**e, "chain": "AB"}],
            "bool residue_seq": [{**e, "residue_seq": True}],
            "repeated heavy serial": [{**e, "source_serials": [100, 100, 102, 103]}],
            "short heavy lines": [{**e, "source_lines": [200, 201]}],
            "zero output serial": [{**e, "output_serials": [0, 11, 12, 13, 14, 15]}],
            "output fewer than atoms": [{**e, "output_serials": [10, 11]}],
            "repeated residue identity": [e, {**gol, "residue_seq": e["residue_seq"]}],
            "groups share output serials": [e, {**gol, "output_serials": list(range(14, 14 + 9))}],
        }
        for group in (e, gol, reordered_hydrogens(e), reordered_hydrogens(gol)):
            for label, corrupt in output_position_corruptions(group).items():
                bad[f"{label} (hydrogens {'reversed' if group['source_hydrogens'][0]['atom_name'] != 'H11' else 'CCD'})"] = [corrupt]
        for label, groups in bad.items():
            with self.subTest(label):
                with self.assertRaises(ValueError):
                    self._solvent_row(groups)
                self.assertFalse((self.targets / "1ABC_LIG").exists(), label)
        for label, over in (
            ("wrong policy", {"retained_solvent_policy": "edo-gol-ccd-v0"}),
            ("count mismatch", {"retained_solvent_group_count": 2}),
            ("bool count", {"retained_solvent_group_count": True}),
            ("groups not list", {"retained_solvent_groups": {}}),
        ):
            with self.subTest(label), self.assertRaises(ValueError):
                self._solvent_row([e], **over)

    def test_strict_envelope_and_ligand_stereo_types_fail_the_row(self):
        policy = PREP.resolve_native_policy(True, observed_v2000_carbon_stereo=True)
        good = {"options": "y", "stereo_policy": STEREO_POLICY, "stereo_coordinates": STEREO_COORDS,
                "observed_parity_source_atoms": [1, 3]}
        reports = {
            "report not object": [],
            "receptor not object": {"receptor": "x", "ligand": good},
            "ligand missing": {"receptor": {"options": "x"}},
            "options not string": {"receptor": {"options": 5}, "ligand": good},
            "ligand options not string": {"receptor": {"options": "x"}, "ligand": {**good, "options": None}},
            "wrong stereo policy": {"receptor": {"options": "x"}, "ligand": {**good, "stereo_policy": "native-stereo-chiral-flag-v1"}},
            "wrong coordinates": {"receptor": {"options": "x"}, "ligand": {**good, "stereo_coordinates": "c"}},
            "atoms not list": {"receptor": {"options": "x"}, "ligand": {**good, "observed_parity_source_atoms": "1"}},
            "zero atom": {"receptor": {"options": "x"}, "ligand": {**good, "observed_parity_source_atoms": [0]}},
            "duplicate atom": {"receptor": {"options": "x"}, "ligand": {**good, "observed_parity_source_atoms": [2, 2]}},
            "bool atom": {"receptor": {"options": "x"}, "ligand": {**good, "observed_parity_source_atoms": [True]}},
        }
        for label, report in reports.items():
            with self.subTest(label), Harness(self) as h, mock.patch.object(
                PREP.subprocess, "run", self._report_run(report)
            ):
                with self.assertRaises(ValueError):
                    self.one(h, policy)
            self.assertFalse((self.targets / "1ABC_LIG").exists(), label)
        with Harness(self) as h, mock.patch.object(
            PREP.subprocess, "run", self._report_run({"receptor": {"options": "x"}, "ligand": {**good, "observed_parity_source_atoms": []}})
        ):
            res = self.one(h, policy)
        self.assertEqual(res["native_preparation_receipt"]["ligand_observed_parity_source_atoms"], [])

    def test_is_num_is_finite_and_never_overflows(self):
        for v in (0, 1, -2.5, 10 ** 300):
            self.assertTrue(PREP._is_num(v), v)
        for v in (True, float("nan"), float("inf"), -float("inf"), 10 ** 400, "1", None):
            self.assertFalse(PREP._is_num(v), v)

    def test_sulfate_requested_with_solvent_rejects_shared_output_serials(self):
        policy = PREP.resolve_native_policy(True, retain_edo_gol=True, retain_sulfate=True)
        report = self._sulfate_report()
        report["receptor"].update(solvent_report([solvent_group("EDO", base=20)])["receptor"])
        with Harness(self) as h, mock.patch.object(PREP.subprocess, "run", self._report_run(report)):
            with self.assertRaises(ValueError):
                self.one(h, policy)

    def test_sulfate_unsupported_binary_fails_before_any_target_and_cli_exposes_flag(self):
        with Harness(self, HELP_DIV) as h, mock.patch.object(PREP, "_extract_raw_target") as extract:
            with self.assertRaisesRegex(ValueError, "--retain-sulfate"):
                self._cohort(h, retain_sulfate=True)
        extract.assert_not_called()
        argv = ["prepare", "--ferrumdock", str(self.fd), "--native-prep", "--retain-sulfate"]
        with mock.patch.object(sys, "argv", argv), \
                mock.patch.object(PREP, "prepare_cohort", return_value={"summary": {}}) as cohort:
            PREP.main()
        self.assertTrue(cohort.call_args.kwargs["retain_sulfate"])
        self.assertFalse(cohort.call_args.kwargs["retain_edo_gol"])
        with mock.patch.object(sys, "argv", ["prepare", "--ferrumdock", str(self.fd), "--retain-sulfate"]), \
                mock.patch.object(PREP, "prepare_cohort") as cohort, self.assertRaises(SystemExit):
            PREP.main()
        cohort.assert_not_called()

    def _omit_receipt(self, receptor_extra, policy=None):
        policy = policy or PREP.resolve_native_policy(True, omit_incomplete_outside_box=True)
        report = {"receptor": {"options": "x", **receptor_extra}, "ligand": {"options": "y"}}
        with Harness(self) as h, mock.patch.object(PREP.subprocess, "run", self._report_run(report)):
            return self.one(h, policy)

    def test_omission_receipt_distinguishes_zero_nonzero_and_unknown(self):
        res = self._omit_receipt({"omitted_incomplete_residues": []})
        zero = res["native_preparation_receipt"]["incomplete_residue_omission"]
        self.assertEqual((zero["status"], zero["count"], zero["residues"]), ("none", 0, []))
        self.assertEqual(zero["source"], PREP.OMISSION_SOURCE)
        entry = {"chain": "B", "resseq": 1, "insertion_code": None, "resname": "SER",
                 "missing_atoms": ["OG"], "min_distance_to_box_angstrom": 9.5}
        res = self._omit_receipt({"omitted_incomplete_residues": [entry]})
        some = res["native_preparation_receipt"]["incomplete_residue_omission"]
        self.assertEqual((some["status"], some["count"]), ("omitted", 1))
        self.assertEqual(some["residues"], [
            {"chain": "B", "resseq": 1, "insertion_code": None, "resname": "SER"}])
        self.assertFalse(some["residues_truncated"])
        # Older CLI report without the key: unknown, never zero; row still prepares.
        res = self._omit_receipt({})
        unk = res["native_preparation_receipt"]["incomplete_residue_omission"]
        self.assertEqual(res["prep_status"], "prepared")
        self.assertEqual((unk["status"], unk["count"], unk["residues"]), ("unknown", None, []))

    def test_omission_receipt_absent_report_is_unknown_and_not_requested_is_absent(self):
        with Harness(self) as h:  # omit policy, CLI wrote no complex-preparation.json
            res = self.one(h, PREP.resolve_native_policy(True, omit_incomplete_outside_box=True))
        self.assertEqual(
            res["native_preparation_receipt"]["incomplete_residue_omission"]["status"], "unknown")
        # Stereo-only policy: omission was not requested, so no omission observation.
        report = {"receptor": {"options": "x", "omitted_incomplete_residues": []},
                  "ligand": {"options": "y", "stereo_policy": STEREO_POLICY, "stereo_coordinates": STEREO_COORDS,
                             "observed_parity_source_atoms": []}}
        with Harness(self) as h, mock.patch.object(PREP.subprocess, "run", self._report_run(report)):
            res = self.one(h, PREP.resolve_native_policy(True, observed_v2000_carbon_stereo=True))
        self.assertNotIn("incomplete_residue_omission", res["native_preparation_receipt"])

    def test_omission_receipt_is_bounded_and_malformed_source_fails_row(self):
        many = [{"chain": "A", "resseq": i, "insertion_code": None, "resname": "SER"}
                for i in range(PREP.OMISSION_LISTED_MAX + 5)]
        res = self._omit_receipt({"omitted_incomplete_residues": many})
        r = res["native_preparation_receipt"]["incomplete_residue_omission"]
        self.assertEqual(r["count"], len(many))
        self.assertEqual(len(r["residues"]), PREP.OMISSION_LISTED_MAX)
        self.assertTrue(r["residues_truncated"])
        good = {"chain": "A", "resseq": 1, "insertion_code": None, "resname": "SER"}
        for bad in ("3", {"n": 1}, [1], [{**good, "resseq": True}], [{**good, "chain": 7}],
                    [{**good, "resname": "X" * 40}], [{k: v for k, v in good.items() if k != "chain"}]):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(ValueError, "omitted_incomplete_residues"):
                    self._omit_receipt({"omitted_incomplete_residues": bad})
                self.assertFalse((self.targets / "1ABC_LIG").exists())

    def test_omission_receipt_validates_entries_beyond_listing_bound(self):
        good = {"chain": "A", "resseq": 1, "insertion_code": None, "resname": "SER"}
        items = [dict(good, resseq=i) for i in range(PREP.OMISSION_LISTED_MAX)]
        for bad in ("x", {**good, "resseq": True}, {**good, "resname": "X" * 40}):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(ValueError, "omitted_incomplete_residues"):
                    self._omit_receipt({"omitted_incomplete_residues": items + [bad]})
                self.assertFalse((self.targets / "1ABC_LIG").exists())

    def test_omission_receipt_wrong_parent_type_is_malformed_not_unknown(self):
        policy = PREP.resolve_native_policy(True, omit_incomplete_outside_box=True)
        for report in ({"receptor": [], "ligand": {"options": "y"}},
                       {"receptor": None, "ligand": {"options": "y"}}, []):
            with self.subTest(report=report):
                with Harness(self) as h, mock.patch.object(
                        PREP.subprocess, "run", self._report_run(report)):
                    with self.assertRaises(ValueError):
                        self.one(h, policy)
                self.assertFalse((self.targets / "1ABC_LIG").exists())
        # A present on-disk JSON null is malformed; only an absent file is unknown.
        with Harness(self) as h, mock.patch.object(
                PREP.subprocess, "run", self._report_run(None, raw="null")):
            with self.assertRaisesRegex(ValueError, "parent is not an object"):
                self.one(h, policy)
        self.assertFalse((self.targets / "1ABC_LIG").exists())
        # Truly absent receptor key stays unknown.
        res = self._omit_receipt_report({"ligand": {"options": "y"}})
        self.assertEqual(
            res["native_preparation_receipt"]["incomplete_residue_omission"]["status"], "unknown")

    def _omit_receipt_report(self, report):
        policy = PREP.resolve_native_policy(True, omit_incomplete_outside_box=True)
        with Harness(self) as h, mock.patch.object(PREP.subprocess, "run", self._report_run(report)):
            return self.one(h, policy)

    def test_unsupported_binary_for_new_switches_fails_before_any_target(self):
        for kw, flag in (
            ({"retain_edo_gol": True}, "--retain-edo-gol"),
            ({"observed_v2000_carbon_stereo": True}, "--observed-v2000-carbon-stereo"),
            ({"observed_v2000_phosphorus_stereo": True}, "--observed-v2000-phosphorus-stereo"),
        ):
            with Harness(self, HELP_DIV) as h, \
                    mock.patch.object(PREP, "_extract_raw_target") as extract:
                with self.assertRaisesRegex(ValueError, flag):
                    self._cohort(h, **kw)
            extract.assert_not_called()

    def test_cli_exposes_new_opt_ins(self):
        argv = ["prepare", "--ferrumdock", str(self.fd), "--native-prep",
                "--retain-edo-gol", "--observed-v2000-carbon-stereo"]
        with mock.patch.object(sys, "argv", argv), \
                mock.patch.object(PREP, "prepare_cohort", return_value={"summary": {}}) as cohort:
            PREP.main()
        self.assertTrue(cohort.call_args.kwargs["retain_edo_gol"])
        self.assertTrue(cohort.call_args.kwargs["observed_v2000_carbon_stereo"])
        with mock.patch.object(sys, "argv", ["prepare", "--ferrumdock", str(self.fd), "--retain-edo-gol"]), \
                mock.patch.object(PREP, "prepare_cohort") as cohort, \
                self.assertRaises(SystemExit):
            PREP.main()
        cohort.assert_not_called()

    def test_cli_exposes_flag_and_rejects_without_native_prep(self):
        argv = ["prepare", "--ferrumdock", str(self.fd), "--allow-fixed-zinc"]
        with mock.patch.object(sys, "argv", argv), \
                mock.patch.object(PREP, "prepare_cohort") as cohort, \
                self.assertRaises(SystemExit):
            PREP.main()
        cohort.assert_not_called()
        cohort.reset_mock()
        with mock.patch.object(sys, "argv", argv + ["--native-prep"]), \
                mock.patch.object(PREP, "prepare_cohort", return_value={"summary": {}}) as cohort:
            PREP.main()
        self.assertTrue(cohort.call_args.kwargs["allow_fixed_zinc"])

    def test_policy_requires_native_prep(self):
        for kwargs in ({"infer_disulfides": True}, {"omit_incomplete_outside_box": True}):
            with self.assertRaises(ValueError):
                PREP.resolve_native_policy(False, **kwargs)
        self.assertEqual(PREP.resolve_native_policy(False), PREP.DEFAULT_NATIVE_POLICY)

    def _cohort(self, h, **kw):
        src = self.root / "source.json"
        src.write_text(json.dumps({
            "schema": "fd-posebusters-v2-source-v1",
            "targets": [
                {"target_id": "1ABC_LIG", "pdb_id": "1ABC", "ccd_id": "LIG",
                 "exact_pdb_overlap": False, "source_status": "indexed"},
                {"target_id": "2DEF_LIG", "pdb_id": "2DEF", "ccd_id": "LIG",
                 "exact_pdb_overlap": False, "source_status": "missing_source",
                 "missing_roles": ["start"]},
            ],
        }))
        archive = self.root / "a.zip"
        import zipfile
        zipfile.ZipFile(archive, "w").close()
        return PREP.prepare_cohort(
            src, archive, self.root / "data", self.fd, self.root / "out.json",
            native_prep=kw.pop("native_prep", True), **kw
        )

    def test_unsupported_cli_preflight_once_before_any_target(self):
        with Harness(self, HELP_OLD) as h, \
                mock.patch.object(PREP, "_extract_raw_target") as extract:
            with self.assertRaisesRegex(ValueError, "does not support"):
                self._cohort(h, infer_disulfides=True)
        extract.assert_not_called()
        self.assertEqual(len(h.calls), 1)
        self.assertIn("--help", h.calls[0])
        self.assertFalse((self.root / "out.json").exists())

    def test_manifest_records_policy_and_keeps_all_rows(self):
        with Harness(self) as h, mock.patch.object(
            PREP, "_extract_raw_target", lambda *_a: raw_paths(self.root)
        ):
            m = self._cohort(h, infer_disulfides=True, omit_incomplete_outside_box=True)
        self.assertEqual(
            m["native_preparation_policy"],
            {
                "hetero": "reject",
                "termini": "neutral-n",
                "disulfides": "infer",
                "omit_incomplete_outside_box": True,
                "incomplete_residues": "omit-outside-box-reject-in-pocket",
                "name": (
                    "native-receptor-v1/hetero=reject/termini=neutral-n/disulfides=infer/"
                    "incomplete_residues=omit-outside-box-reject-in-pocket"
                ),
                "cli_preflight": "supported",
            },
        )
        self.assertEqual([t["prep_status"] for t in m["targets"]], ["prepared", "missing_source"])
        self.assertNotIn("failure_stage", m["targets"][0])
        self.assertEqual(m["targets"][1]["failure_stage"], PREP.STAGE_MISSING_SOURCE)
        self.assertEqual(m["summary"]["failure_stages"], {PREP.STAGE_MISSING_SOURCE: 1})
        self.assertEqual(sum("--help" in c for c in h.calls), 1)
        on_disk = json.loads((self.root / "out.json").read_text())
        self.assertEqual(on_disk["native_preparation_policy"], m["native_preparation_policy"])

    def test_default_native_manifest_records_strict_policy_without_preflight(self):
        with Harness(self) as h, mock.patch.object(
            PREP, "_extract_raw_target", lambda *_a: raw_paths(self.root)
        ):
            m = self._cohort(h)
        self.assertEqual(m["native_preparation_policy"]["cli_preflight"], "not_required")
        self.assertEqual(m["native_preparation_policy"]["disulfides"], "declared")
        self.assertEqual(m["native_preparation_policy"]["hetero"], "reject")
        self.assertFalse(any("--help" in c for c in h.calls))

    def test_unsupported_receptor_record_is_counted_as_preparation_failure(self):
        def reject_hetero(cmd, **_kw):
            self.assertNotIn("--drop-hetero", cmd)
            return subprocess.CompletedProcess(cmd, 1, "", "unsupported HETATM")

        with Harness(self) as h, mock.patch.object(PREP.subprocess, "run", reject_hetero), \
                mock.patch.object(PREP, "_extract_raw_target", lambda *_a: raw_paths(self.root)):
            m = self._cohort(h)
        self.assertEqual([t["prep_status"] for t in m["targets"]], ["prep_failed", "missing_source"])
        self.assertEqual(
            [t["failure_stage"] for t in m["targets"]],
            [PREP.STAGE_NATIVE_COMPLEX_PREP, PREP.STAGE_MISSING_SOURCE],
        )
        self.assertIn("unsupported HETATM", m["targets"][0]["rejection_reason"])
        self.assertEqual(m["summary"]["planned"], 2)
        self.assertEqual(
            m["summary"]["failure_stages"],
            {PREP.STAGE_MISSING_SOURCE: 1, PREP.STAGE_NATIVE_COMPLEX_PREP: 1},
        )
        self.assertFalse((self.root / "data" / "targets_native" / "1ABC_LIG").exists())

    def test_meeko_manifest_has_no_native_policy(self):
        with Harness(self) as h, mock.patch.object(PREP, "_extract_raw_target"), \
                mock.patch.object(PREP, "_prepare_one_meeko",
                                  side_effect=ValueError("x")):
            m = self._cohort(h, native_prep=False)
        self.assertNotIn("native_preparation_policy", m)
        self.assertEqual(m["summary"]["planned"], 2)
        self.assertEqual(
            m["summary"]["failure_stages"],
            {PREP.STAGE_MISSING_SOURCE: 1, PREP.STAGE_UNKNOWN: 1},
        )


def _pdbqt_atom(serial: int, name: str, xyz: tuple[float, float, float], ad_type: str = "C") -> str:
    x, y, z = xyz
    return (
        f"ATOM  {serial:5d}  {name:<3s} LIG A   1    "
        f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00    +0.000 {ad_type:<2s}"
    )


SYNTHETIC_LIGAND_PDBQT = "\n".join([
    "ROOT",
    _pdbqt_atom(1, "C1", COORDS[0]),
    _pdbqt_atom(2, "C2", COORDS[1]),
    "ENDROOT",
    "BRANCH   2   3",
    _pdbqt_atom(3, "C3", COORDS[2]),
    "ENDBRANCH   2   3",
    "TORSDOF 1",
]) + "\n"

SYNTHETIC_RECEPTOR_PDB = (
    "ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00 10.00           N\n"
    "TER\nEND\n"
)
SYNTHETIC_RECEPTOR_PDBQT = _pdbqt_atom(1, "N", (0.0, 0.0, 0.0), "NA") + "\n"


def _archive_entry(member: str, payload: bytes, sha_override: str | None = None) -> dict:
    return {
        "member": member,
        "sha256": sha_override or hashlib.sha256(payload).hexdigest(),
        "bytes": len(payload),
    }


def _build_archive_and_manifest(
    root: Path,
    indexed_specs: list[dict],
    missing_specs: list[dict] | None = None,
) -> tuple[Path, Path]:
    archive_path = root / "cohort.zip"
    targets = []
    with zipfile.ZipFile(archive_path, "w") as zf:
        for spec in indexed_specs:
            tid = spec["target_id"]
            pdb, ccd = tid.split("_", 1)
            files = {}
            for role, (member, data, sha_override) in spec["roles"].items():
                if data is not None:
                    zf.writestr(member, data)
                files[role] = _archive_entry(member, data or b"", sha_override)
            targets.append({
                "target_id": tid,
                "pdb_id": pdb,
                "ccd_id": ccd,
                "exact_pdb_overlap": bool(spec.get("exact_pdb_overlap", False)),
                "source_status": "indexed",
                "missing_roles": [],
                "files": files,
            })
    for mspec in missing_specs or []:
        tid = mspec["target_id"]
        pdb, ccd = tid.split("_", 1)
        targets.append({
            "target_id": tid,
            "pdb_id": pdb,
            "ccd_id": ccd,
            "exact_pdb_overlap": bool(mspec.get("exact_pdb_overlap", False)),
            "source_status": "missing_source",
            "missing_roles": mspec.get("missing_roles", ["start"]),
            "files": {},
        })
    src_path = root / "source_manifest.json"
    src_path.write_text(
        json.dumps({"schema": "fd-posebusters-v2-source-v1", "targets": targets}),
        encoding="utf-8",
    )
    return src_path, archive_path


def _standard_roles(tid: str, rec_bytes: bytes = SYNTHETIC_RECEPTOR_PDB.encode("ascii")) -> dict:
    return {
        "receptor": (f"{tid}/{tid}_protein.pdb", rec_bytes, None),
        "reference": (f"{tid}/{tid}_ligand.sdf", b"ref-sdf", None),
        "start": (f"{tid}/{tid}_ligand_start_conf.sdf", b"start-sdf", None),
    }


class TestFailureStageTracking(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.root = Path(self._td.name)
        self.addCleanup(self._td.cleanup)
        self.fd = self.root / "ferrumdock"
        self.fd.write_bytes(b"bin")

    def _assert_partition(self, manifest: dict) -> None:
        summary = manifest["summary"]
        targets = manifest["targets"]
        self.assertEqual(summary["planned"], len(targets))
        self.assertEqual(
            summary["prepared"] + summary["prep_failed"] + summary["missing_source"],
            summary["planned"],
        )
        self.assertEqual(
            sum(summary["failure_stages"].values()),
            summary["prep_failed"] + summary["missing_source"],
        )
        self.assertEqual(
            summary["failure_stages"].get(PREP.STAGE_MISSING_SOURCE, 0),
            summary["missing_source"],
        )
        for row in targets:
            if row["prep_status"] == "prepared":
                self.assertNotIn("failure_stage", row)
                self.assertNotIn("rejection_reason", row)
            else:
                self.assertIn(row["failure_stage"], PREP.FAILURE_STAGES)
                self.assertTrue(row["rejection_reason"])

    def test_native_arm_distinguishes_stages_without_free_text_substage_claims(self):
        specs = [
            {"target_id": "1AAA_OK1", "roles": _standard_roles("1AAA_OK1")},
            {
                "target_id": "2BBB_SHA",
                "roles": {
                    **_standard_roles("2BBB_SHA"),
                    "start": ("2BBB_SHA/2BBB_SHA_ligand_start_conf.sdf", b"tampered", "0" * 64),
                },
            },
            {
                "target_id": "3CCC_ROL",
                "roles": {
                    k: v for k, v in _standard_roles("3CCC_ROL").items() if k != "start"
                },
            },
            {"target_id": "4DDD_SDF", "roles": _standard_roles("4DDD_SDF")},
            {"target_id": "5EEE_IDN", "roles": _standard_roles("5EEE_IDN")},
            {"target_id": "6FFF_HET", "roles": _standard_roles("6FFF_HET")},
            {"target_id": "7GGG_LIG", "roles": _standard_roles("7GGG_LIG")},
            {"target_id": "8HHH_OPQ", "roles": _standard_roles("8HHH_OPQ")},
            {"target_id": "9III_MAP", "roles": _standard_roles("9III_MAP")},
            {"target_id": "1JJJ_VAL", "roles": _standard_roles("1JJJ_VAL")},
        ]
        missing = [
            {"target_id": "2KKK_MIS", "missing_roles": ["receptor", "start"]},
        ]
        src_path, archive_path = _build_archive_and_manifest(self.root, specs, missing)
        mol = FakeMol()
        match_calls: list[str] = []
        native_cli_targets: list[str] = []

        def parse_sdf(path: Path, role: str):
            if "4DDD_SDF" in path.name and role == "reference":
                raise ValueError(f"expected single valid molecule in {role} ({path.name})")
            if "4DDD_SDF" in path.name and role == "start":
                raise AssertionError("downstream start parse must not run after reference fails")
            return mol

        def match_heavy(mol_start, mol_ref):
            match_calls.append("called")
            if len(match_calls) == 2:  # 1AAA_OK1 is 1st, 5EEE_IDN is 2nd
                raise ValueError("formal charge mismatch between reference and start_conf")
            return ({0: 0, 1: 1, 2: 2}, [0, 1, 2], [0, 1, 2])

        def fake_subprocess(cmd, **_kw):
            if "prepare-complex-native" in cmd:
                out_dir = Path(cmd[cmd.index("--out-dir") + 1])
                tid = out_dir.name
                native_cli_targets.append(tid)
                if tid == "6FFF_HET":
                    return subprocess.CompletedProcess(
                        cmd, 1, "", "error: unsupported HETATM ZN in chain A"
                    )
                if tid == "7GGG_LIG":
                    return subprocess.CompletedProcess(
                        cmd, 1, "", "error: ligand source rejected (UnsatisfiedValence)"
                    )
                if tid == "8HHH_OPQ":
                    return subprocess.CompletedProcess(cmd, 1, "", "")
                out_dir.mkdir(parents=True)
                for fn in ("receptor.pdbqt", "receptor.fdmol", "ligand.fdmol"):
                    (out_dir / fn).write_text(fn, encoding="ascii")
                if tid == "9III_MAP":
                    # Missing 3rd heavy atom breaks coordinate bijection in _map_pdbqt_heavy_to_start.
                    bad_pdbqt = "\n".join(["ROOT", _pdbqt_atom(1, "C1", COORDS[0]), "ENDROOT"]) + "\n"
                    (out_dir / "ligand.pdbqt").write_text(bad_pdbqt, encoding="ascii")
                else:
                    (out_dir / "ligand.pdbqt").write_text(SYNTHETIC_LIGAND_PDBQT, encoding="ascii")
                return subprocess.CompletedProcess(cmd, 0, "", "")
            if "score-complex" in cmd:
                rec_arg = cmd[cmd.index("--receptor") + 1]
                if "1JJJ_VAL" in rec_arg:
                    return subprocess.CompletedProcess(cmd, 1, "", "grid clash validation error")
            return subprocess.CompletedProcess(cmd, 0, "ok", "")

        with mock.patch.object(PREP.pi, "load_backend", lambda: None), \
                mock.patch.object(PREP, "version", lambda _p: "0"), \
                mock.patch.object(PREP, "_parse_single_sdf", parse_sdf), \
                mock.patch.object(PREP, "_match_start_to_ref_heavy", match_heavy), \
                mock.patch.object(PREP.subprocess, "run", fake_subprocess):
            manifest = PREP.prepare_cohort(
                src_path, archive_path, self.root / "data_native", self.fd,
                self.root / "native_manifest.json", native_prep=True,
            )

        self._assert_partition(manifest)
        self.assertNotIn("4DDD_SDF", native_cli_targets)
        self.assertNotIn("5EEE_IDN", native_cli_targets)
        by_id = {r["target_id"]: r for r in manifest["targets"]}
        self.assertEqual(by_id["1AAA_OK1"]["prep_status"], "prepared")
        self.assertEqual(by_id["2BBB_SHA"]["failure_stage"], PREP.STAGE_SOURCE_EXTRACTION)
        self.assertIn("SHA-256 mismatch", by_id["2BBB_SHA"]["rejection_reason"])
        self.assertEqual(by_id["3CCC_ROL"]["failure_stage"], PREP.STAGE_SOURCE_EXTRACTION)
        self.assertIn("start", by_id["3CCC_ROL"]["rejection_reason"])
        self.assertEqual(by_id["4DDD_SDF"]["failure_stage"], PREP.STAGE_LIGAND_PARSING)
        self.assertIn("expected single valid molecule", by_id["4DDD_SDF"]["rejection_reason"])
        self.assertEqual(by_id["5EEE_IDN"]["failure_stage"], PREP.STAGE_REFERENCE_IDENTITY)
        self.assertEqual(
            by_id["5EEE_IDN"]["rejection_reason"],
            "formal charge mismatch between reference and start_conf",
        )
        # Receptor-like, ligand-like, and empty CLI errors all stay in combined native_complex_prep.
        for tid in ("6FFF_HET", "7GGG_LIG", "8HHH_OPQ"):
            self.assertEqual(by_id[tid]["failure_stage"], PREP.STAGE_NATIVE_COMPLEX_PREP)
        self.assertIn("unsupported HETATM", by_id["6FFF_HET"]["rejection_reason"])
        self.assertIn("UnsatisfiedValence", by_id["7GGG_LIG"]["rejection_reason"])
        self.assertEqual(by_id["8HHH_OPQ"]["rejection_reason"], "prepare-complex-native failed")
        self.assertEqual(by_id["9III_MAP"]["failure_stage"], PREP.STAGE_OUTPUT_VERIFICATION)
        self.assertIn("bijection failed", by_id["9III_MAP"]["rejection_reason"])
        self.assertFalse((self.root / "data_native" / "targets_native" / "9III_MAP").exists())
        self.assertEqual(by_id["1JJJ_VAL"]["failure_stage"], PREP.STAGE_OUTPUT_VERIFICATION)
        self.assertIn("score-complex vina failed", by_id["1JJJ_VAL"]["rejection_reason"])
        self.assertFalse((self.root / "data_native" / "targets_native" / "1JJJ_VAL").exists())
        self.assertEqual(by_id["2KKK_MIS"]["prep_status"], "missing_source")
        self.assertEqual(by_id["2KKK_MIS"]["failure_stage"], PREP.STAGE_MISSING_SOURCE)
        self.assertEqual(
            manifest["summary"]["failure_stages"],
            {
                PREP.STAGE_LIGAND_PARSING: 1,
                PREP.STAGE_MISSING_SOURCE: 1,
                PREP.STAGE_NATIVE_COMPLEX_PREP: 3,
                PREP.STAGE_OUTPUT_VERIFICATION: 2,
                PREP.STAGE_REFERENCE_IDENTITY: 1,
                PREP.STAGE_SOURCE_EXTRACTION: 2,
            },
        )

    def test_meeko_arm_separates_ligand_and_receptor_stages_and_prevents_masking(self):
        specs = [
            {"target_id": "1AAA_MOK", "roles": _standard_roles("1AAA_MOK"), "exact_pdb_overlap": True},
            {"target_id": "2BBB_EXT", "roles": {
                **_standard_roles("2BBB_EXT"),
                "receptor": ("../2BBB_EXT_protein.pdb", SYNTHETIC_RECEPTOR_PDB.encode("ascii"), None),
            }},
            {"target_id": "3CCC_PRS", "roles": _standard_roles("3CCC_PRS")},
            {"target_id": "4DDD_IDN", "roles": _standard_roles("4DDD_IDN")},
            # Empty receptor PDB would fail receptor prep if reached, but ligand prep fails first.
            {"target_id": "5EEE_MLG", "roles": _standard_roles("5EEE_MLG", rec_bytes=b"REMARK empty\n")},
            {"target_id": "6FFF_BIJ", "roles": _standard_roles("6FFF_BIJ", rec_bytes=b"REMARK empty\n")},
            {"target_id": "7GGG_MRC", "roles": _standard_roles("7GGG_MRC", rec_bytes=b"REMARK empty\n")},
            {"target_id": "8HHH_OUT", "roles": _standard_roles("8HHH_OUT")},
        ]
        missing = [{"target_id": "9III_MIS", "missing_roles": ["reference"]}]
        src_path, archive_path = _build_archive_and_manifest(self.root, specs, missing)
        mol = FakeMol()
        current_tid = {"id": ""}
        receptor_calls: list[str] = []

        def parse_sdf(path: Path, role: str):
            current_tid["id"] = path.parent.name
            if current_tid["id"] == "3CCC_PRS":
                raise ValueError(f"missing 3D conformer in {role} ({path.name})")
            return mol

        def match_heavy(mol_start, mol_ref):
            if current_tid["id"] == "4DDD_IDN":
                raise ValueError("heavy atom count mismatch between reference and start_conf")
            return ({0: 0, 1: 1, 2: 2}, [0, 1, 2], [0, 1, 2])

        def fake_prepare_ligand(_mol_h):
            tid = current_tid["id"]
            if tid == "5EEE_MLG":
                raise ValueError("meeko atom typing rejected hypervalent group")
            bonds = {(1, 2): ("single", False), (2, 3): ("single", True)}
            if tid == "6FFF_BIJ":
                # Collapses two heavy atoms onto serial 1 so serial_to_ref bijection fails.
                return (SYNTHETIC_LIGAND_PDBQT, bonds, {}, {0: 1, 1: 1, 2: 2}, 1)
            return (
                SYNTHETIC_LIGAND_PDBQT,
                bonds,
                {},
                {0: 1, 1: 2, 2: 3},
                1,
            )

        orig_meeko_rec = PREP._prepare_meeko_receptor

        def tracked_meeko_receptor(pdb_bytes: bytes):
            tid = current_tid["id"]
            receptor_calls.append(tid)
            if tid == "7GGG_MRC":
                return orig_meeko_rec(pdb_bytes)  # raises ValueError("empty receptor heavy atoms")
            return (
                SYNTHETIC_RECEPTOR_PDBQT,
                {},
                {},
                {1: (0, 0)},
                {"residues": 1, "heavy_atoms": 1, "inter_residue_bonds": 0},
            )

        def fake_fd_cli(cmd, **_kw):
            if "inspect-prepared" in cmd and "8HHH_OUT" in cmd[-1]:
                return subprocess.CompletedProcess(cmd, 1, "", "fdmol digest mismatch")
            return subprocess.CompletedProcess(cmd, 0, "ok", "")

        fake_chem = SimpleNamespace(AddHs=lambda m, addCoords=True: m)
        with mock.patch.object(PREP.pi, "load_backend", lambda: None), \
                mock.patch.object(PREP.pi, "Chem", fake_chem, create=True), \
                mock.patch.object(PREP.pi, "prepare_ligand", fake_prepare_ligand, create=True), \
                mock.patch.object(PREP.pi, "version", lambda _p: "0"), \
                mock.patch.object(PREP, "version", lambda _p: "0"), \
                mock.patch.object(PREP, "_parse_single_sdf", parse_sdf), \
                mock.patch.object(PREP, "_match_start_to_ref_heavy", match_heavy), \
                mock.patch.object(PREP, "_prepare_meeko_receptor", tracked_meeko_receptor), \
                mock.patch.object(PREP.subprocess, "run", fake_fd_cli):
            manifest = PREP.prepare_cohort(
                src_path, archive_path, self.root / "data_meeko", self.fd,
                self.root / "meeko_manifest.json", native_prep=False,
            )

        self._assert_partition(manifest)
        self.assertEqual(manifest["prep_arm"], "meeko_canonical")
        # Ligand failures must never invoke or blame downstream receptor preparation.
        self.assertNotIn("5EEE_MLG", receptor_calls)
        self.assertNotIn("6FFF_BIJ", receptor_calls)
        by_id = {r["target_id"]: r for r in manifest["targets"]}
        self.assertEqual(by_id["1AAA_MOK"]["prep_status"], "prepared")
        self.assertEqual(by_id["2BBB_EXT"]["failure_stage"], PREP.STAGE_SOURCE_EXTRACTION)
        self.assertIn("unsafe archive member path", by_id["2BBB_EXT"]["rejection_reason"])
        self.assertEqual(by_id["3CCC_PRS"]["failure_stage"], PREP.STAGE_LIGAND_PARSING)
        self.assertEqual(by_id["4DDD_IDN"]["failure_stage"], PREP.STAGE_REFERENCE_IDENTITY)
        self.assertEqual(by_id["5EEE_MLG"]["failure_stage"], PREP.STAGE_MEEKO_LIGAND_PREP)
        self.assertEqual(
            by_id["5EEE_MLG"]["rejection_reason"],
            "meeko atom typing rejected hypervalent group",
        )
        self.assertEqual(by_id["6FFF_BIJ"]["failure_stage"], PREP.STAGE_MEEKO_LIGAND_PREP)
        self.assertEqual(
            by_id["6FFF_BIJ"]["rejection_reason"], "ligand heavy serial bijection incomplete"
        )
        self.assertEqual(by_id["7GGG_MRC"]["failure_stage"], PREP.STAGE_MEEKO_RECEPTOR_PREP)
        self.assertEqual(by_id["7GGG_MRC"]["rejection_reason"], "empty receptor heavy atoms")
        self.assertEqual(by_id["8HHH_OUT"]["failure_stage"], PREP.STAGE_OUTPUT_VERIFICATION)
        self.assertIn("inspect-prepared", by_id["8HHH_OUT"]["rejection_reason"])
        self.assertEqual(by_id["9III_MIS"]["failure_stage"], PREP.STAGE_MISSING_SOURCE)
        self.assertEqual(
            manifest["summary"]["failure_stages"],
            {
                PREP.STAGE_LIGAND_PARSING: 1,
                PREP.STAGE_MEEKO_LIGAND_PREP: 2,
                PREP.STAGE_MEEKO_RECEPTOR_PREP: 1,
                PREP.STAGE_MISSING_SOURCE: 1,
                PREP.STAGE_OUTPUT_VERIFICATION: 1,
                PREP.STAGE_REFERENCE_IDENTITY: 1,
                PREP.STAGE_SOURCE_EXTRACTION: 1,
            },
        )

        # Verify old-reader compatibility and status denominators in run_posebusters_v2.
        run_out = self.root / "bench_out"

        def fake_dock(cmd, **_kw):
            out_dir = Path(cmd[cmd.index("--out-dir") + 1])
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "poses.pdbqt").write_text(
                "MODEL 1\n" + SYNTHETIC_LIGAND_PDBQT + "ENDMDL\n", encoding="ascii"
            )
            # Minimal valid engine receipt: the runner hashes and parses manifest.json.
            (out_dir / "manifest.json").write_text(
                json.dumps({
                    "schema_version": "fd-dock-run-v1",
                    "timing_ms": {"search_ms": 12.5},
                    "effort": {"total_evaluations": 100},
                }) + "\n",
                encoding="utf-8",
            )
            return subprocess.CompletedProcess(cmd, 0, "", "")

        args = argparse.Namespace(
            manifest=self.root / "meeko_manifest.json",
            ferrumdock=self.fd,
            out_dir=run_out,
            backend="cpu",
            scoring="vina",
            optimizer="opt00",
            resident_mc=False,
            exhaustiveness=0,
            mc_steps=0,
            local_evals=0,
            num_modes=9,
            seeds=[42, 43],
            max_targets=0,
            smoke=True,  # synthetic 9-target cohort; max_targets=0 keeps all nine fixtures
            timeout_s=30,
            pb_python=self.root / "unused",
            skip_pb=True,
            gpu_lock=None,
        )
        with mock.patch.object(
            RUN.rep, "rdkit_symmetry_permutations", lambda *_a: ([(0, 1, 2)], "rdkit")
        ), mock.patch.object(RUN.subprocess, "run", fake_dock):
            bench_summary = RUN.run_benchmark(args)

        overall = bench_summary["aggregates"]["overall"]
        self.assertEqual(overall["n_targets"], 9)
        self.assertEqual(overall["n_planned"], 18)
        self.assertEqual(overall["n_completed"], 2)
        self.assertEqual(overall["n_failed"], 16)
        self.assertEqual(
            overall["status_counts"],
            {"completed": 2, "prep_failed": 14, "missing_source": 2},
        )
        with lzma.open(run_out / "runs.jsonl.xz", "rt", encoding="utf-8") as fh:
            run_rows = [json.loads(line) for line in fh]
        by_target_seed = {(r["target_id"], r["seed"]): r for r in run_rows}
        # Legacy runners copy the prepared-manifest reason into the row; the receipt-hashing
        # runner points at the hashed prepared manifest instead. The original reason is
        # always preserved verbatim in the prepared manifest (asserted above).
        pointer = "see rejection_reason in hashed prepared manifest"
        self.assertEqual(by_target_seed[("5EEE_MLG", 42)]["status"], "prep_failed")
        self.assertIn(
            by_target_seed[("5EEE_MLG", 42)]["failure_reason"],
            ("meeko atom typing rejected hypervalent group", pointer),
        )
        self.assertEqual(by_target_seed[("9III_MIS", 43)]["status"], "missing_source")
        self.assertIn(
            by_target_seed[("9III_MIS", 43)]["failure_reason"],
            ("missing roles: ['reference']", pointer),
        )

    def test_native_unknown_stage_fallback_and_missing_input_group_preservation(self):
        specs = [
            {"target_id": "1AAA_UNK", "roles": _standard_roles("1AAA_UNK")},
            {"target_id": "2BBB_BAD", "roles": _standard_roles("2BBB_BAD")},
        ]
        missing = [
            {"target_id": "3CCC_MS1", "missing_roles": ["start"]},
            {"target_id": "4DDD_MS2", "missing_roles": ["receptor"]},
        ]
        src_path, archive_path = _build_archive_and_manifest(self.root, specs, missing)

        def unstaged_native(row, *_a, **_kw):
            if row["target_id"] == "1AAA_UNK":
                raise RuntimeError("unexpected native wrapper failure")
            err = ValueError("bogus stage tag")
            err.failure_stage = "native_receptor_guessed_from_text"
            raise err

        with mock.patch.object(PREP.pi, "load_backend", lambda: None), \
                mock.patch.object(PREP, "version", lambda _p: "0"), \
                mock.patch.object(PREP, "_prepare_one_native", unstaged_native):
            manifest = PREP.prepare_cohort(
                src_path, archive_path, self.root / "data_unk", self.fd,
                self.root / "unk_manifest.json", native_prep=True,
            )

        self._assert_partition(manifest)
        by_id = {r["target_id"]: r for r in manifest["targets"]}
        self.assertEqual(by_id["1AAA_UNK"]["failure_stage"], PREP.STAGE_UNKNOWN)
        self.assertEqual(
            by_id["1AAA_UNK"]["rejection_reason"], "unexpected native wrapper failure"
        )
        self.assertEqual(by_id["2BBB_BAD"]["failure_stage"], PREP.STAGE_UNKNOWN)
        self.assertEqual(by_id["2BBB_BAD"]["rejection_reason"], "bogus stage tag")
        self.assertEqual(by_id["3CCC_MS1"]["failure_stage"], PREP.STAGE_MISSING_SOURCE)
        self.assertEqual(by_id["4DDD_MS2"]["failure_stage"], PREP.STAGE_MISSING_SOURCE)
        self.assertEqual(
            manifest["summary"]["failure_stages"],
            {PREP.STAGE_MISSING_SOURCE: 2, PREP.STAGE_UNKNOWN: 2},
        )

        # Legacy pre-stage rows also partition cleanly without losing missing_source.
        legacy_rows = [
            {"target_id": "A", "prep_status": "prepared"},
            {"target_id": "B", "prep_status": "missing_source", "rejection_reason": "missing roles: ['start']"},
            {"target_id": "C", "prep_status": "prep_failed", "rejection_reason": "old failure"},
        ]
        self.assertEqual(
            PREP.summarize_failure_stages(legacy_rows),
            {PREP.STAGE_MISSING_SOURCE: 1, PREP.STAGE_UNKNOWN: 1},
        )

    def test_missing_raw_files_classify_as_source_extraction_not_chemistry(self):
        missing_sdf = self.root / "absent.sdf"
        fake_chem = SimpleNamespace(
            SDMolSupplier=lambda *_a, **_kw: (_ for _ in ()).throw(OSError("Bad input file"))
        )
        with mock.patch.object(PREP.pi, "Chem", fake_chem, create=True):
            with self.assertRaises(OSError) as cm:
                PREP._parse_single_sdf(missing_sdf, "reference")
        self.assertEqual(cm.exception.failure_stage, PREP.STAGE_SOURCE_EXTRACTION)

        present_sdf = self.root / "empty.sdf"
        present_sdf.write_text("", encoding="ascii")
        fake_empty_chem = SimpleNamespace(SDMolSupplier=lambda *_a, **_kw: [])
        with mock.patch.object(PREP.pi, "Chem", fake_empty_chem, create=True):
            with self.assertRaises(ValueError) as cm2:
                PREP._parse_single_sdf(present_sdf, "reference")
        self.assertEqual(cm2.exception.failure_stage, PREP.STAGE_LIGAND_PARSING)


class GolPegControlsTest(unittest.TestCase):
    def test_new_controls_do_not_fabricate_or_modify_receipts(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = Path(tmp) / "complex-preparation.json"
            raw = b'{"receptor": {"unrecognized": true}}\n'
            report.write_bytes(raw)
            for gol, peg in ((True, False), (False, True), (True, True)):
                with self.subTest(gol=gol, peg=peg):
                    policy = PREP.resolve_native_policy(True, model_gol_oh=gol, retain_peg=peg)
                    with self.assertRaises(ValueError):
                        PREP._native_receipt(Path(tmp), policy)
                    self.assertEqual(report.read_bytes(), raw)

    def test_independent_policy_and_exact_routing(self):
        base = PREP.resolve_native_policy(True)
        self.assertEqual(PREP.native_policy_args(base), [])
        for gol, peg in ((False, False), (True, False), (False, True), (True, True)):
            with self.subTest(gol=gol, peg=peg):
                policy = PREP.resolve_native_policy(True, model_gol_oh=gol, retain_peg=peg)
                flags = (["--model-gol-oh"] if gol else []) + (["--retain-peg"] if peg else [])
                self.assertEqual(PREP.native_policy_args(policy), [("receptor", [f]) for f in flags])
                self.assertEqual(PREP._native_policy_switches(policy), flags)
                self.assertEqual("gol_oh" in policy, gol)
                self.assertEqual("peg" in policy, peg)
                if flags:
                    self.assertNotEqual(policy["name"], base["name"])
                    with self.assertRaises(ValueError):
                        PREP.resolve_native_policy(False, model_gol_oh=gol, retain_peg=peg)
        composed = PREP.resolve_native_policy(True, retain_edo_gol=True, retain_dms=True,
                                              model_gol_oh=True, retain_peg=True)
        self.assertEqual(PREP.native_policy_args(composed), [
            ("receptor", ["--retain-edo-gol"]), ("receptor", ["--retain-dms"]),
            ("receptor", ["--model-gol-oh"]), ("receptor", ["--retain-peg"])])

    def test_preflight_requires_exact_requested_flags(self):
        policy = PREP.resolve_native_policy(True, model_gol_oh=True, retain_peg=True)
        with mock.patch.object(PREP.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, "--model-gol-oh --retain-peg-extra", "")):
            with self.assertRaisesRegex(ValueError, "--retain-peg"):
                PREP.preflight_native_cli(Path("binary"), policy)


class NewReceiptTests(unittest.TestCase):
    def test_peg_rejects_swapped_polar_outputs_and_stale_token(self):
        import copy
        PREP.SOLVENT_CCD["PEG"] = PREP.PEG_CCD
        try:
            group = solvent_group("PEG", seq=501, base=60)
            rec = {"options": "retain-peg=peg-ccd-v1 peg-hydrogens=observed-complete-v1",
                   "retained_peg_policy": PREP.PEG_POLICY, "retained_peg_group_count": 1,
                   "retained_peg_groups": [group]}
            bad = copy.deepcopy(rec)
            hs = [h for h in bad["retained_peg_groups"][0]["source_hydrogens"] if h["output_identity"] == "retained"]
            hs[0]["output_serial"], hs[1]["output_serial"] = hs[1]["output_serial"], hs[0]["output_serial"]
            with self.assertRaises(ValueError):
                self.receipt(bad, retain_peg=True)
            bad = copy.deepcopy(rec)
            bad.update(retained_peg_group_count=0, retained_peg_groups=[])
            with self.assertRaises(ValueError):
                self.receipt(bad, retain_peg=True)
        finally:
            del PREP.SOLVENT_CCD["PEG"]
    def receipt(self, rec, **flags):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "complex-preparation.json").write_text(json.dumps(
                {"receptor": rec, "ligand": {"options": ""}}))
            return PREP._native_receipt(Path(tmp), PREP.resolve_native_policy(True, **flags))

    def test_requested_receipts_are_required_and_zero_is_valid(self):
        for flag, prefix, version in (("model_gol_oh", "modeled_gol_oh", "gol-missing-oh-modeled-v1"),
                                      ("retain_peg", "retained_peg", "peg-ccd-v1")):
            policy = PREP.resolve_native_policy(True, **{flag: True})
            rec = {"options": ""}
            if flag == "model_gol_oh":
                rec.update(retained_solvent_policy=PREP.SOLVENT_POLICY, retained_solvent_group_count=0,
                           retained_solvent_groups=[])
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "complex-preparation.json"
                def write():
                    path.write_text(json.dumps({"receptor": rec, "ligand": {"options": ""}}))
                write()
                with self.assertRaises(ValueError):
                    PREP._native_receipt(Path(tmp), policy)
                rec[prefix + "_policy"] = version
                rec[prefix + ("_count" if flag == "model_gol_oh" else "_group_count")] = 0
                rec[prefix + ("_hydrogens" if flag == "model_gol_oh" else "_groups")] = []
                write()
                self.assertEqual(PREP._native_receipt(Path(tmp), policy)[prefix + "_policy"], version)

    def test_partial_gol_requires_exact_matching_modeled_row(self):
        import copy
        group = solvent_group("GOL")
        group["source_hydrogens"] = [h for h in group["source_hydrogens"] if h["atom_name"] != "HO2"]
        h = dict(model=None, chain="A", residue_name="GOL", residue_seq=401, insertion_code=None,
                 atom_name="HO2", parent_atom_name="O2", parent_source_serial=103, parent_source_line=203,
                 source_serial=None, hydrogen_source="modeled", output_serial=17, parent_output_serial=13,
                 position_angstrom=[1.0, 2.0, 3.0], policy=PREP.GOL_OH_POLICY)
        rec = solvent_report([group])["receptor"]
        rec["options"] += " solvent-hydrogens=observed-with-modeled-gol-oh-v1"
        rec.update(modeled_gol_oh_policy=PREP.GOL_OH_POLICY, modeled_gol_oh_count=1,
                   modeled_gol_oh_hydrogens=[h])
        self.assertEqual(self.receipt(rec, model_gol_oh=True)["retained_solvent_hydrogen_provenance"], "mixed")
        # A modeled outer hydroxyl H keeps its full-layout slot; observed ones keep theirs.
        for name in ("HO1", "HO3"):
            outer = copy.deepcopy(rec)
            g = outer["retained_solvent_groups"][0]
            g["source_hydrogens"] = [x for x in solvent_group("GOL")["source_hydrogens"] if x["atom_name"] != name]
            idx = g["atom_names"].index(name[1:])
            outer["modeled_gol_oh_hydrogens"][0].update(
                atom_name=name, parent_atom_name=name[1:], parent_source_serial=g["source_serials"][idx],
                parent_source_line=g["source_lines"][idx], parent_output_serial=g["output_serials"][idx],
                output_serial=g["output_serials"][6 + int(name[-1]) - 1])
            with self.subTest(modeled=name):
                self.assertEqual(self.receipt(outer, model_gol_oh=True)["retained_solvent_hydrogen_provenance"], "mixed")
        for mutation in ("missing_identity", "missing_provenance", "swapped_output", "stale_token"):
            bad = copy.deepcopy(rec)
            g = bad["retained_solvent_groups"][0]
            if mutation == "missing_identity":
                del g["model"]
            elif mutation == "missing_provenance":
                del g["hydrogen_source"]
                del g["source_hydrogens"]
            elif mutation == "swapped_output":
                g["source_hydrogens"][2]["output_serial"], bad["modeled_gol_oh_hydrogens"][0]["output_serial"] = 17, 16
            else:
                bad["options"] += " solvent-hydrogens=observed-complete-v1"
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                self.receipt(bad, model_gol_oh=True)
        group["hydrogen_source"] = "observed-source-with-modeled-oh"
        with self.assertRaises(ValueError):
            self.receipt(rec, model_gol_oh=True)
        group["hydrogen_source"] = "observed-source"
        for field, value in (("parent_output_serial", 10), ("source_serial", 5),
                             ("position_angstrom", [0, float("nan"), 0]), ("policy", "wrong")):
            bad = copy.deepcopy(rec)
            bad["modeled_gol_oh_hydrogens"][0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.receipt(bad, model_gol_oh=True)
        bad = copy.deepcopy(rec)
        bad.update(modeled_gol_oh_count=0, modeled_gol_oh_hydrogens=[])
        with self.assertRaises(ValueError):
            self.receipt(bad, model_gol_oh=True)

    def test_peg_observed_and_modeled_and_overlap(self):
        import copy
        original = PREP.SOLVENT_CCD.get("PEG")
        PREP.SOLVENT_CCD["PEG"] = PREP.PEG_CCD
        try:
            group = solvent_group("PEG", seq=501, base=60)
            rec = {"options": "retain-peg=peg-ccd-v1 peg-hydrogens=observed-complete-v1", "retained_peg_policy": PREP.PEG_POLICY,
                   "retained_peg_group_count": 1, "retained_peg_groups": [group]}
            self.receipt(rec, retain_peg=True)
            modeled = copy.deepcopy(rec)
            modeled["retained_peg_groups"][0].update(hydrogen_source="modeled-heavy-only", source_hydrogens=[])
            modeled["options"] = "retain-peg=peg-ccd-v1"
            self.receipt(modeled, retain_peg=True)
            bad = copy.deepcopy(rec)
            bad["retained_peg_groups"][0]["source_hydrogens"][1]["merged_parent_output_serial"] = 60
            with self.assertRaises(ValueError):
                self.receipt(bad, retain_peg=True)
            rec.update(solvent_report([solvent_group("EDO", base=60)])["receptor"])
            with self.assertRaisesRegex(ValueError, "share"):
                self.receipt(rec, retain_peg=True, retain_edo_gol=True)
        finally:
            if original is None:
                del PREP.SOLVENT_CCD["PEG"]
            else:
                PREP.SOLVENT_CCD["PEG"] = original


class PhosphorusPolicyTests(unittest.TestCase):
    def test_switch_combinations_and_native_only(self):
        with self.assertRaises(ValueError):
            PREP.resolve_native_policy(False, observed_v2000_phosphorus_stereo=True)
        for carbon in (False, True):
            policy = PREP.resolve_native_policy(True, observed_v2000_carbon_stereo=carbon,
                                                observed_v2000_phosphorus_stereo=True, retain_peg=True)
            switches = PREP._native_policy_switches(policy)
            self.assertIn('--observed-v2000-phosphorus-stereo', switches)
            self.assertEqual('--observed-v2000-carbon-stereo' in switches, carbon)
            self.assertIn(('ligand', ['--observed-v2000-phosphorus-stereo']), PREP.native_policy_args(policy))
        self.assertNotIn('ligand_phosphorus_stereo', PREP.DEFAULT_NATIVE_POLICY)

    def test_receipt_valid_zero_and_malformed(self):
        center = {'source_center': 1, 'source_ordered_neighbors': [2, 3, 4, 5],
                  'source_terminal_oxo': 2, 'source_hydroxyl_oxygen': 3,
                  'source_hydroxyl_hydrogen': 6, 'source_bridging_oxygens': [4, 5],
                  'source_parity': 1, 'parity': 'Cw', 'prepared_center_index': 0,
                  'prepared_ordered_neighbor_indices': [1, 2, 3, 4]}
        for carbon in (False, True):
            policy = PREP.resolve_native_policy(True, observed_v2000_carbon_stereo=carbon,
                                                observed_v2000_phosphorus_stereo=True)
            identifier = ('native-stereo-v2000-observed-carbon-and-neutral-oxo-pv-parity-3d-v1' if carbon
                          else 'native-stereo-v2000-observed-neutral-oxo-pv-parity-3d-v1')
            ligand = {'options': 'x', 'atom_count': 5, 'phosphorus_stereo_policy': identifier,
                      'observed_phosphorus_centers': [center]}
            if carbon:
                ligand.update(stereo_policy=STEREO_POLICY, stereo_coordinates=STEREO_COORDS,
                              observed_parity_source_atoms=[])
            with tempfile.TemporaryDirectory() as d:
                path = Path(d) / 'complex-preparation.json'
                def check(lig):
                    path.write_text(json.dumps({'receptor': {'options': 'x'}, 'ligand': lig}))
                    return PREP._native_receipt(Path(d), policy)
                self.assertEqual(check(ligand)['ligand_observed_phosphorus_centers'], [center])
                self.assertEqual(check({**ligand, 'observed_phosphorus_centers': []})['ligand_observed_phosphorus_centers'], [])
                for change in ({'observed_phosphorus_centers': None}, {'atom_count': True},
                               {'phosphorus_stereo_policy': 'wrong'}):
                    with self.subTest(change=change), self.assertRaises(ValueError):
                        check({**ligand, **change})
                for change in ({'source_center': 0}, {'source_ordered_neighbors': [2, 3, 4, 4]},
                               {'source_hydroxyl_hydrogen': 2}, {'source_bridging_oxygens': [2, 5]},
                               {'source_parity': True}, {'parity': 'Ccw'},
                               {'prepared_center_index': 5}, {'prepared_ordered_neighbor_indices': [0, 2, 3, 4]},
                               {'prepared_ordered_neighbor_indices': [1, 2, 3, 5]}):
                    with self.subTest(change=change), self.assertRaises(ValueError):
                        check({**ligand, 'observed_phosphorus_centers': [{**center, **change}]})
                with self.assertRaises(ValueError):
                    check({**ligand, 'observed_phosphorus_centers': [center, center]})


class ComposedReceiptForgeryTests(unittest.TestCase):
    """Regression coverage for forged unrequested receptor selection evidence on the composed gate."""

    def _check(self, rec, lig=None, **policy_flags):
        ligand = {"options": ""} if lig is None else lig
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "complex-preparation.json").write_text(
                json.dumps({"receptor": rec, "ligand": ligand}), encoding="utf-8"
            )
            return PREP._native_receipt(Path(tmp), PREP.resolve_native_policy(True, **policy_flags))

    @staticmethod
    def _peg_zero_rec(options="native pdb gasteiger12-v1 chains=all his=hie termini=neutral-n scoring=vina"):
        return {
            "options": options,
            "retained_peg_policy": PREP.PEG_POLICY,
            "retained_peg_group_count": 0,
            "retained_peg_groups": [],
        }

    @staticmethod
    def _peg_one_rec():
        heavy, pairs = PREP.PEG_CCD
        polar = [p for p in pairs if p[1].startswith("O")]
        out = list(range(60, 69))
        parent_out = {name: out[i] for i, name in enumerate(heavy)}
        hs = []
        for i, (h, parent) in enumerate(pairs):
            row = {
                "atom_name": h, "parent_atom_name": parent,
                "source_serial": 650 + i, "source_line": 750 + i, "source_ordinal": 650 + i,
                "source_formal_charge": None,
            }
            if parent.startswith("O"):
                row.update(output_identity="retained", output_serial=out[7 + polar.index((h, parent))],
                           merged_parent_output_serial=None, transferred_charge_e=None)
            else:
                row.update(output_identity="merged-into-parent", output_serial=None,
                           merged_parent_output_serial=parent_out[parent], transferred_charge_e=0.04)
            hs.append(row)
        group = {
            "model": None, "chain": "A", "residue_name": "PEG", "residue_seq": 501,
            "insertion_code": None, "atom_names": list(heavy),
            "source_serials": list(range(600, 607)),
            "source_lines": list(range(700, 707)),
            "output_serials": out,
            "hydrogen_source": "observed-source",
            "source_hydrogens": hs,
        }
        return {
            "options": "native pdb retain-peg=peg-ccd-v1 peg-hydrogens=observed-complete-v1",
            "retained_peg_policy": PREP.PEG_POLICY,
            "retained_peg_group_count": 1,
            "retained_peg_groups": [group],
        }

    @staticmethod
    def _ion_entry(code="ZN", element="Zn", seq=901, serial=9001, line=9010, out_serial=900):
        return {
            "source_serial": serial, "source_line": line,
            "model": None, "chain": "A", "residue_name": code, "residue_seq": seq,
            "insertion_code": None, "atom_name": code, "element": element,
            "formal_charge": 2, "position_angstrom": [4.314, 7.6, -32.076],
            "output_serial": out_serial,
        }

    @classmethod
    def _ion_block(cls, policy_id="zn-pdb-hetatm-v1", ions=None):
        rows = [cls._ion_entry()] if ions is None else ions
        return {
            "fixed_ion_policy": policy_id,
            "charge_domain": "native-gasteiger12-fixed-formal-ion-v1",
            "ad4_compatible": False,
            "fixed_ion_count": len(rows),
            "fixed_ions": rows,
        }

    def test_rejects_unrequested_option_tokens_variants_duplicates_and_opposite_ion_policy(self):
        # 1. Known unrequested selection tokens under --retain-peg alone.
        for forged in (
            "retain-solvent=edo-gol-ccd-v1",
            "solvent-hydrogens=observed-complete-v1",
            "solvent-hydrogens=observed-with-modeled-gol-oh-v1",
            "retain-sulfate=so4-ccd-v1",
            "retain-dms=dms-ccd-v1",
            "dms-hydrogens=observed-complete-v1",
            "fixed-ions=zn-pdb-hetatm-v1",
            "fixed-ions=divalent-pdb-hetatm-v1",
        ):
            with self.subTest(unrequested=forged):
                rec = self._peg_zero_rec(f"native pdb {forged}")
                with self.assertRaisesRegex(ValueError, "options contradict selection provenance"):
                    self._check(rec, retain_peg=True)

        # Unrequested PEG tokens under --model-gol-oh alone, and modeled-GOL token without --model-gol-oh.
        gol_zero = {
            "options": "native pdb",
            "retained_solvent_policy": PREP.SOLVENT_POLICY,
            "retained_solvent_group_count": 0,
            "retained_solvent_groups": [],
            "modeled_gol_oh_policy": PREP.GOL_OH_POLICY,
            "modeled_gol_oh_count": 0,
            "modeled_gol_oh_hydrogens": [],
        }
        for forged in ("retain-peg=peg-ccd-v1", "peg-hydrogens=observed-complete-v1"):
            with self.subTest(gol_only=forged):
                with self.assertRaisesRegex(ValueError, "options contradict selection provenance"):
                    self._check({**gol_zero, "options": f"native pdb {forged}"}, model_gol_oh=True)

        solv_peg = {
            **self._peg_zero_rec("native pdb retain-solvent=edo-gol-ccd-v1 solvent-hydrogens=observed-with-modeled-gol-oh-v1"),
            "retained_solvent_policy": PREP.SOLVENT_POLICY,
            "retained_solvent_group_count": 1,
            "retained_solvent_groups": [solvent_group("EDO")],
        }
        with self.assertRaisesRegex(ValueError, "options contradict selection provenance"):
            self._check(solv_peg, retain_edo_gol=True, retain_peg=True)

        # 2. Wrong variant / prefix tokens (both when family is disabled and when enabled).
        for bad_variant in (
            "retain-solvent=edo-gol-ccd-v0",
            "solvent-hydrogens=modeled-heavy-only",
            "retain-peg=peg-ccd-v0",
            "peg-hydrogens=modeled-heavy-only",
            "retain-sulfate=so4-ccd-v0",
            "retain-dms=dms-ccd-v0",
            "dms-hydrogens=modeled-heavy-only",
            "fixed-ions=ca-pdb-hetatm-v1",
            "fixed-ion=zn-pdb-hetatm-v1",
            "retain-water=h2o-ccd-v1",
            "model-gol-oh=gol-missing-oh-modeled-v1",
            "peg=retain-peg-v1",
            "solvent=retain-edo-gol-ccd",
            "sulfate-hydrogens=observed-complete-v1",
            "omit-solvent-outside-box=EDO,GOL",
            "report=peg-v1",
            "--retain-peg",
        ):
            with self.subTest(variant=bad_variant):
                rec = self._peg_zero_rec(f"native pdb {bad_variant}")
                with self.assertRaisesRegex(ValueError, "options contain conflicting selection provenance"):
                    self._check(rec, retain_peg=True)

        # Unrequested disulfide / omission option tokens when those flags are off.
        with self.assertRaisesRegex(ValueError, "unrequested disulfide provenance"):
            self._check(self._peg_zero_rec("native pdb disulfides=infer"), retain_peg=True)
        with self.assertRaisesRegex(ValueError, "unrequested omission provenance"):
            self._check(
                self._peg_zero_rec("native pdb omit-incomplete-outside-box=center:0.0,0.0,0.0;size:20.0,20.0,20.0;min-distance:8.0"),
                retain_peg=True,
            )

        # 3. Duplicated option counts and required absence on zero selections.
        one_peg = self._peg_one_rec()
        self._check(one_peg, retain_peg=True)
        for dup_opts in (
            one_peg["options"] + " retain-peg=peg-ccd-v1",
            one_peg["options"] + " peg-hydrogens=observed-complete-v1",
        ):
            with self.subTest(dup=dup_opts):
                with self.assertRaisesRegex(ValueError, "options contradict selection provenance"):
                    self._check({**one_peg, "options": dup_opts}, retain_peg=True)
        for zero_present in (
            "native pdb retain-peg=peg-ccd-v1",
            "native pdb retain-peg=peg-ccd-v1 retain-peg=peg-ccd-v1",
            "native pdb peg-hydrogens=observed-complete-v1",
        ):
            with self.subTest(zero_present=zero_present):
                with self.assertRaisesRegex(ValueError, "options contradict selection provenance"):
                    self._check(self._peg_zero_rec(zero_present), retain_peg=True)

        # 4. Forbidden opposite ion policy (options token, fixed_ion_policy, and ion species).
        zn_rec = {
            **self._peg_zero_rec("native pdb fixed-ions=zn-pdb-hetatm-v1"),
            **self._ion_block("zn-pdb-hetatm-v1", [self._ion_entry("ZN", "Zn")]),
        }
        self._check(zn_rec, retain_peg=True, allow_fixed_zinc=True)
        # Duplicated valid ion token.
        with self.assertRaisesRegex(ValueError, "options contradict selection provenance"):
            self._check(
                {**zn_rec, "options": "native pdb fixed-ions=zn-pdb-hetatm-v1 fixed-ions=zn-pdb-hetatm-v1"},
                retain_peg=True, allow_fixed_zinc=True,
            )
        # Opposite divalent option token under --allow-fixed-zinc (even with 0 ions or with valid Zn block).
        with self.assertRaisesRegex(ValueError, "options contradict selection provenance"):
            self._check(
                self._peg_zero_rec("native pdb fixed-ions=divalent-pdb-hetatm-v1"),
                retain_peg=True, allow_fixed_zinc=True,
            )
        with self.assertRaisesRegex(ValueError, "options contradict selection provenance"):
            self._check(
                {**zn_rec, "options": "native pdb fixed-ions=zn-pdb-hetatm-v1 fixed-ions=divalent-pdb-hetatm-v1"},
                retain_peg=True, allow_fixed_zinc=True,
            )
        # Opposite fixed_ion_policy field under --allow-fixed-zinc and under --allow-fixed-divalent-ions.
        with self.assertRaisesRegex(ValueError, "fixed_ion_policy contradicts requested hetero policy"):
            self._check(
                {**zn_rec, "fixed_ion_policy": "divalent-pdb-hetatm-v1"},
                retain_peg=True, allow_fixed_zinc=True,
            )
        div_rec = {
            **self._peg_zero_rec("native pdb fixed-ions=divalent-pdb-hetatm-v1"),
            **self._ion_block("divalent-pdb-hetatm-v1", [self._ion_entry("MG", "Mg")]),
        }
        self._check(div_rec, retain_peg=True, allow_fixed_divalent_ions=True)
        with self.assertRaisesRegex(ValueError, "options contradict selection provenance"):
            self._check(
                self._peg_zero_rec("native pdb fixed-ions=zn-pdb-hetatm-v1"),
                retain_peg=True, allow_fixed_divalent_ions=True,
            )
        with self.assertRaisesRegex(ValueError, "fixed_ion_policy contradicts requested hetero policy"):
            self._check(
                {**div_rec, "fixed_ion_policy": "zn-pdb-hetatm-v1"},
                retain_peg=True, allow_fixed_divalent_ions=True,
            )
        # Non-Zn species smuggled under --allow-fixed-zinc.
        with self.assertRaisesRegex(ValueError, "fixed ion entry is malformed"):
            self._check(
                {**zn_rec, "fixed_ions": [self._ion_entry("MG", "Mg")]},
                retain_peg=True, allow_fixed_zinc=True,
            )

    def test_rejects_unrequested_complete_empty_and_orphan_selection_receipts(self):
        base_peg = self._peg_zero_rec()
        unrequested_under_peg = [
            ("retained_solvent", {"retained_solvent_policy": PREP.SOLVENT_POLICY,
                                  "retained_solvent_group_count": 1,
                                  "retained_solvent_groups": [solvent_group("EDO")]}),
            ("retained_solvent", {"retained_solvent_policy": PREP.SOLVENT_POLICY,
                                  "retained_solvent_group_count": 0,
                                  "retained_solvent_groups": []}),
            ("retained_solvent", {"retained_solvent_policy": PREP.SOLVENT_POLICY}),
            ("retained_solvent", {"retained_solvent_group_count": 0}),
            ("retained_solvent", {"retained_solvent_groups": []}),
            ("modeled_gol_oh", {"modeled_gol_oh_policy": PREP.GOL_OH_POLICY,
                                "modeled_gol_oh_count": 0,
                                "modeled_gol_oh_hydrogens": []}),
            ("modeled_gol_oh", {"modeled_gol_oh_policy": PREP.GOL_OH_POLICY}),
            ("modeled_gol_oh", {"modeled_gol_oh_count": 0}),
            ("modeled_gol_oh", {"modeled_gol_oh_hydrogens": []}),
            ("retained_sulfate", {"retained_sulfate_policy": PREP.SULFATE_POLICY,
                                  "retained_sulfate_charge_domain": PREP.SULFATE_CHARGE_DOMAIN,
                                  "retained_sulfate_group_count": 0,
                                  "retained_sulfate_groups": []}),
            ("retained_sulfate", {"retained_sulfate_policy": PREP.SULFATE_POLICY}),
            ("retained_sulfate", {"retained_sulfate_charge_domain": PREP.SULFATE_CHARGE_DOMAIN}),
            ("retained_sulfate", {"retained_sulfate_group_count": 0}),
            ("retained_sulfate", {"retained_sulfate_groups": []}),
            ("retained_dms", {"retained_dms_policy": PREP.DMS_POLICY,
                              "retained_dms_charge_domain": PREP.DMS_CHARGE_DOMAIN,
                              "retained_dms_group_count": 0,
                              "retained_dms_groups": []}),
            ("retained_dms", {"retained_dms_policy": PREP.DMS_POLICY}),
            ("retained_dms", {"retained_dms_charge_domain": PREP.DMS_CHARGE_DOMAIN}),
            ("retained_dms", {"retained_dms_group_count": 0}),
            ("retained_dms", {"retained_dms_groups": []}),
            ("fixed_ion", self._ion_block()),
            ("fixed_ion", self._ion_block(ions=[])),
            ("fixed_ion", {"fixed_ions": []}),
            ("fixed_ion", {"fixed_ion_count": 0}),
            ("fixed_ion", {"fixed_ion_policy": "zn-pdb-hetatm-v1"}),
            ("fixed_ion", {"charge_domain": "native-gasteiger12-fixed-formal-ion-v1"}),
            ("fixed_ion", {"ad4_compatible": False}),
        ]
        for label, extra in unrequested_under_peg:
            with self.subTest(label=label, keys=sorted(extra)):
                with self.assertRaisesRegex(ValueError, f"contains unrequested {label} receipt"):
                    self._check({**base_peg, **extra}, retain_peg=True)

        # Under --model-gol-oh alone, any retained_peg complete/empty/orphan field is rejected.
        gol_zero = {
            "options": "native pdb",
            "retained_solvent_policy": PREP.SOLVENT_POLICY,
            "retained_solvent_group_count": 0,
            "retained_solvent_groups": [],
            "modeled_gol_oh_policy": PREP.GOL_OH_POLICY,
            "modeled_gol_oh_count": 0,
            "modeled_gol_oh_hydrogens": [],
        }
        for extra in (
            self._peg_one_rec(),
            {"retained_peg_policy": PREP.PEG_POLICY, "retained_peg_group_count": 0, "retained_peg_groups": []},
            {"retained_peg_policy": PREP.PEG_POLICY},
            {"retained_peg_group_count": 0},
            {"retained_peg_groups": []},
        ):
            payload = {**gol_zero, **{k: v for k, v in extra.items() if k != "options"}}
            with self.subTest(peg_extra=sorted(extra)):
                with self.assertRaisesRegex(ValueError, "contains unrequested retained_peg receipt"):
                    self._check(payload, model_gol_oh=True)

        # Under --retain-edo-gol + --retain-peg (without --model-gol-oh), modeled_gol_oh_* is rejected.
        solv_peg_zero = {
            **base_peg,
            "retained_solvent_policy": PREP.SOLVENT_POLICY,
            "retained_solvent_group_count": 0,
            "retained_solvent_groups": [],
        }
        self._check(solv_peg_zero, retain_edo_gol=True, retain_peg=True)
        for extra in (
            {"modeled_gol_oh_policy": PREP.GOL_OH_POLICY, "modeled_gol_oh_count": 0, "modeled_gol_oh_hydrogens": []},
            {"modeled_gol_oh_hydrogens": []},
        ):
            with self.assertRaisesRegex(ValueError, "contains unrequested modeled_gol_oh receipt"):
                self._check({**solv_peg_zero, **extra}, retain_edo_gol=True, retain_peg=True)

        # Actual enabled-zero under --allow-fixed-zinc / --allow-fixed-divalent-ions omits fixed_ion_* keys,
        # whereas forged empty fixed_ions: [] or orphan fixed_ion_* keys under an active ion policy fail.
        self._check(base_peg, retain_peg=True, allow_fixed_zinc=True)
        self._check(base_peg, retain_peg=True, allow_fixed_divalent_ions=True)
        with self.assertRaisesRegex(ValueError, "fixed ion selection is malformed"):
            self._check({**base_peg, **self._ion_block(ions=[])}, retain_peg=True, allow_fixed_zinc=True)
        for partial in (
            {"fixed_ions": [self._ion_entry()]},
            {"fixed_ion_count": 1},
            {"fixed_ion_policy": "zn-pdb-hetatm-v1"},
        ):
            with self.subTest(partial=sorted(partial)):
                with self.assertRaisesRegex(ValueError, "fixed ion selection is incomplete"):
                    self._check({**base_peg, **partial}, retain_peg=True, allow_fixed_zinc=True)

        # Cross-family collision between an enabled PEG group and an enabled fixed ion is rejected.
        peg_one = self._peg_one_rec()
        colliding_ion = self._ion_entry(seq=901, serial=9001, line=9010, out_serial=60)
        with self.assertRaisesRegex(ValueError, "groups share output_serial"):
            self._check(
                {**peg_one, "options": peg_one["options"] + " fixed-ions=zn-pdb-hetatm-v1",
                 **self._ion_block("zn-pdb-hetatm-v1", [colliding_ion])},
                retain_peg=True, allow_fixed_zinc=True,
            )

    def test_modeled_gol_child_requires_explicit_identity_keys_while_allowing_null(self):
        import copy
        group = solvent_group("GOL")
        group["source_hydrogens"] = [x for x in group["source_hydrogens"] if x["atom_name"] != "HO2"]
        child = {
            "model": None, "chain": "A", "residue_name": "GOL", "residue_seq": 401,
            "insertion_code": None, "atom_name": "HO2", "parent_atom_name": "O2",
            "parent_source_serial": 103, "parent_source_line": 203, "source_serial": None,
            "hydrogen_source": "modeled", "output_serial": 17, "parent_output_serial": 13,
            "position_angstrom": [1.0, 2.0, 3.0], "policy": PREP.GOL_OH_POLICY,
        }
        rec = {
            "options": "native pdb retain-solvent=edo-gol-ccd-v1 solvent-hydrogens=observed-with-modeled-gol-oh-v1",
            "retained_solvent_policy": PREP.SOLVENT_POLICY,
            "retained_solvent_group_count": 1,
            "retained_solvent_groups": [group],
            "modeled_gol_oh_policy": PREP.GOL_OH_POLICY,
            "modeled_gol_oh_count": 1,
            "modeled_gol_oh_hydrogens": [child],
        }
        # Permitted null values when keys are present.
        out = self._check(rec, model_gol_oh=True)
        self.assertEqual(out["retained_solvent_hydrogen_provenance"], "mixed")

        # Absent keys on modeled_gol_oh_hydrogens child row must fail, even when parent has null.
        for missing_key in ("model", "chain", "residue_seq", "insertion_code"):
            bad = copy.deepcopy(rec)
            del bad["modeled_gol_oh_hydrogens"][0][missing_key]
            with self.subTest(missing_key=missing_key):
                with self.assertRaisesRegex(ValueError, "modeled GOL hydrogen identity is incomplete"):
                    self._check(bad, model_gol_oh=True)

        # Non-null model and insertion_code match when identical, and fail when mismatched with parent.
        explicit = copy.deepcopy(rec)
        explicit["retained_solvent_groups"][0].update(model=2, insertion_code="B")
        explicit["modeled_gol_oh_hydrogens"][0].update(model=2, insertion_code="B")
        self._check(explicit, model_gol_oh=True)
        mismatch = copy.deepcopy(explicit)
        mismatch["modeled_gol_oh_hydrogens"][0]["insertion_code"] = None
        with self.assertRaisesRegex(ValueError, "modeled GOL hydrogen has no unique group"):
            self._check(mismatch, model_gol_oh=True)

    def test_real_7uxs_combined_ho2_two_phosphorus_mixed_provenance_and_explicit_zeros(self):
        gol_b = {
            "model": None, "chain": "B", "residue_name": "GOL", "residue_seq": 502, "insertion_code": None,
            "atom_names": ["C1", "O1", "C2", "O2", "C3", "O3"],
            "source_serials": [6210, 6211, 6212, 6213, 6214, 6215],
            "source_lines": [6213, 6214, 6215, 6216, 6217, 6218],
            "output_serials": [3830, 3831, 3832, 3833, 3834, 3835, 3836, 3837, 3838],
            "hydrogen_source": "observed-source",
            "source_hydrogens": [
                {"atom_name": "H11", "parent_atom_name": "C1", "source_serial": 6216, "source_line": 6219, "source_ordinal": 6216, "source_formal_charge": None, "output_identity": "merged-into-parent", "output_serial": None, "merged_parent_output_serial": 3830, "transferred_charge_e": 0.059207},
                {"atom_name": "H12", "parent_atom_name": "C1", "source_serial": 6217, "source_line": 6220, "source_ordinal": 6217, "source_formal_charge": None, "output_identity": "merged-into-parent", "output_serial": None, "merged_parent_output_serial": 3830, "transferred_charge_e": 0.059207},
                {"atom_name": "HO1", "parent_atom_name": "O1", "source_serial": 6218, "source_line": 6221, "source_ordinal": 6218, "source_formal_charge": None, "output_identity": "retained", "output_serial": 3836, "merged_parent_output_serial": None, "transferred_charge_e": None},
                {"atom_name": "H2", "parent_atom_name": "C2", "source_serial": 6219, "source_line": 6222, "source_ordinal": 6219, "source_formal_charge": None, "output_identity": "merged-into-parent", "output_serial": None, "merged_parent_output_serial": 3832, "transferred_charge_e": 0.064947},
                {"atom_name": "HO2", "parent_atom_name": "O2", "source_serial": 6220, "source_line": 6223, "source_ordinal": 6220, "source_formal_charge": None, "output_identity": "retained", "output_serial": 3837, "merged_parent_output_serial": None, "transferred_charge_e": None},
                {"atom_name": "H31", "parent_atom_name": "C3", "source_serial": 6221, "source_line": 6224, "source_ordinal": 6221, "source_formal_charge": None, "output_identity": "merged-into-parent", "output_serial": None, "merged_parent_output_serial": 3834, "transferred_charge_e": 0.059207},
                {"atom_name": "H32", "parent_atom_name": "C3", "source_serial": 6222, "source_line": 6225, "source_ordinal": 6222, "source_formal_charge": None, "output_identity": "merged-into-parent", "output_serial": None, "merged_parent_output_serial": 3834, "transferred_charge_e": 0.059207},
                {"atom_name": "HO3", "parent_atom_name": "O3", "source_serial": 6223, "source_line": 6226, "source_ordinal": 6223, "source_formal_charge": None, "output_identity": "retained", "output_serial": 3838, "merged_parent_output_serial": None, "transferred_charge_e": None},
            ],
        }
        gol_a = {
            "model": None, "chain": "A", "residue_name": "GOL", "residue_seq": 502, "insertion_code": None,
            "atom_names": ["C1", "O1", "C2", "O2", "C3", "O3"],
            "source_serials": [6229, 6230, 6231, 6232, 6233, 6234],
            "source_lines": [6232, 6233, 6234, 6235, 6236, 6237],
            "output_serials": [3839, 3840, 3841, 3842, 3843, 3844, 3845, 3846, 3847],
            "hydrogen_source": "observed-source",
            "source_hydrogens": [
                {"atom_name": "H11", "parent_atom_name": "C1", "source_serial": 6235, "source_line": 6238, "source_ordinal": 6235, "source_formal_charge": None, "output_identity": "merged-into-parent", "output_serial": None, "merged_parent_output_serial": 3839, "transferred_charge_e": 0.059207},
                {"atom_name": "H12", "parent_atom_name": "C1", "source_serial": 6236, "source_line": 6239, "source_ordinal": 6236, "source_formal_charge": None, "output_identity": "merged-into-parent", "output_serial": None, "merged_parent_output_serial": 3839, "transferred_charge_e": 0.059207},
                {"atom_name": "HO1", "parent_atom_name": "O1", "source_serial": 6237, "source_line": 6240, "source_ordinal": 6237, "source_formal_charge": None, "output_identity": "retained", "output_serial": 3845, "merged_parent_output_serial": None, "transferred_charge_e": None},
                {"atom_name": "H2", "parent_atom_name": "C2", "source_serial": 6238, "source_line": 6241, "source_ordinal": 6238, "source_formal_charge": None, "output_identity": "merged-into-parent", "output_serial": None, "merged_parent_output_serial": 3841, "transferred_charge_e": 0.064947},
                {"atom_name": "H31", "parent_atom_name": "C3", "source_serial": 6239, "source_line": 6242, "source_ordinal": 6239, "source_formal_charge": None, "output_identity": "merged-into-parent", "output_serial": None, "merged_parent_output_serial": 3843, "transferred_charge_e": 0.059207},
                {"atom_name": "H32", "parent_atom_name": "C3", "source_serial": 6240, "source_line": 6243, "source_ordinal": 6240, "source_formal_charge": None, "output_identity": "merged-into-parent", "output_serial": None, "merged_parent_output_serial": 3843, "transferred_charge_e": 0.059207},
                {"atom_name": "HO3", "parent_atom_name": "O3", "source_serial": 6241, "source_line": 6244, "source_ordinal": 6241, "source_formal_charge": None, "output_identity": "retained", "output_serial": 3847, "merged_parent_output_serial": None, "transferred_charge_e": None},
            ],
        }
        rec = {
            "options": (
                "native pdb gasteiger12-v1 chains=all his=hie termini=neutral-n scoring=vina "
                "disulfides=infer retain-solvent=edo-gol-ccd-v1 "
                "solvent-hydrogens=observed-with-modeled-gol-oh-v1 retain-sulfate=so4-ccd-v1"
            ),
            "dropped_hetero_count": 0,
            "omitted_incomplete_residues": [],
            "retained_solvent_policy": "edo-gol-ccd-v1",
            "retained_solvent_group_count": 2,
            "retained_solvent_groups": [gol_b, gol_a],
            "modeled_gol_oh_policy": "gol-missing-oh-modeled-v1",
            "modeled_gol_oh_count": 1,
            "modeled_gol_oh_hydrogens": [{
                "model": None, "chain": "A", "residue_name": "GOL", "residue_seq": 502,
                "insertion_code": None, "atom_name": "HO2", "parent_atom_name": "O2",
                "parent_source_serial": 6232, "parent_source_line": 6235, "source_serial": None,
                "hydrogen_source": "modeled", "output_serial": 3846, "parent_output_serial": 3842,
                "position_angstrom": [-2.479, 48.475, -20.566], "policy": "gol-missing-oh-modeled-v1",
            }],
            "retained_peg_policy": "peg-ccd-v1",
            "retained_peg_group_count": 0,
            "retained_peg_groups": [],
            "retained_sulfate_policy": "so4-ccd-v1",
            "retained_sulfate_charge_domain": "native-gasteiger12-sulfate-approx-v1",
            "retained_sulfate_group_count": 1,
            "retained_sulfate_groups": [{
                "model": None, "chain": "B", "residue_name": "SO4", "residue_seq": 503,
                "insertion_code": None, "policy": "so4-ccd-v1",
                "charge_domain": "native-gasteiger12-sulfate-approx-v1",
                "atom_names": ["S", "O1", "O2", "O3", "O4"],
                "source_serials": [6224, 6225, 6226, 6227, 6228],
                "source_lines": [6227, 6228, 6229, 6230, 6231],
                "source_ordinals": [6224, 6225, 6226, 6227, 6228],
                "source_formal_charges": [None, None, None, -1, -1],
                "formal_charges": [0, 0, 0, -1, -1],
                "partial_charges_e": [0.013221, -0.503305, -0.503305, -0.503305, -0.503305],
                "formal_total_e": -2, "partial_total_e": -2.0,
                "output_serials": [3848, 3849, 3850, 3851, 3852],
            }],
            "retained_dms_policy": "dms-ccd-v1",
            "retained_dms_charge_domain": "native-gasteiger12-dms-approx-v1",
            "retained_dms_group_count": 0,
            "retained_dms_groups": [],
        }
        lig = {
            "options": (
                "native 3d sdf v2000 scoring=vina hydrogens=keep "
                "stereo=native-stereo-v2000-observed-carbon-parity-3d-v1 validation=monocycle-proof-v1 "
                "phosphorus-stereo=native-stereo-v2000-observed-carbon-and-neutral-oxo-pv-parity-3d-v1"
            ),
            "atom_count": 42,
            "stereo_policy": STEREO_POLICY,
            "stereo_coordinates": STEREO_COORDS,
            "observed_parity_source_atoms": [8, 9, 10, 11, 13, 14, 15, 16],
            "phosphorus_stereo_policy": "native-stereo-v2000-observed-carbon-and-neutral-oxo-pv-parity-3d-v1",
            "observed_phosphorus_centers": [
                {"source_center": 34, "source_ordered_neighbors": [22, 26, 27, 28],
                 "source_terminal_oxo": 26, "source_hydroxyl_oxygen": 27, "source_hydroxyl_hydrogen": 55,
                 "source_bridging_oxygens": [22, 28], "source_parity": 2, "parity": "Ccw",
                 "prepared_center_index": 33, "prepared_ordered_neighbor_indices": [21, 25, 26, 27]},
                {"source_center": 35, "source_ordered_neighbors": [28, 29, 30, 31],
                 "source_terminal_oxo": 29, "source_hydroxyl_oxygen": 30, "source_hydroxyl_hydrogen": 56,
                 "source_bridging_oxygens": [28, 31], "source_parity": 2, "parity": "Ccw",
                 "prepared_center_index": 34, "prepared_ordered_neighbor_indices": [27, 28, 29, 30]},
            ],
        }
        out = self._check(
            rec, lig,
            infer_disulfides=True, allow_fixed_divalent_ions=True,
            observed_v2000_carbon_stereo=True, observed_v2000_phosphorus_stereo=True,
            retain_edo_gol=True, retain_sulfate=True, retain_dms=True,
            model_gol_oh=True, retain_peg=True,
        )
        self.assertEqual(out["retained_solvent_hydrogen_provenance"], "mixed")
        self.assertEqual(out["modeled_gol_oh_count"], 1)
        self.assertEqual(out["modeled_gol_oh_hydrogens"][0]["atom_name"], "HO2")
        self.assertEqual(out["retained_peg_group_count"], 0)
        self.assertEqual(out["retained_dms_group_count"], 0)
        self.assertEqual(out["retained_dms_hydrogen_provenance"], "none")
        self.assertEqual([c["source_center"] for c in out["ligand_observed_phosphorus_centers"]], [34, 35])


class FixedIonReceiptForwardingTests(unittest.TestCase):
    """Validated fixed-ion records reach the per-target receipt and nothing is inferred."""

    ION_KINDS = (
        ("allow_fixed_zinc", "zn-pdb-hetatm-v1", "ZN", "Zn"),
        ("allow_fixed_divalent_ions", "divalent-pdb-hetatm-v1", "MG", "Mg"),
    )
    ZINC = {"allow_fixed_zinc": True}
    TOKEN = "fixed-ions=zn-pdb-hetatm-v1"

    def _run(self, report, raw=None, **flags):
        with tempfile.TemporaryDirectory() as tmp:
            text = json.dumps(report) if raw is None else raw
            if text != "":
                (Path(tmp) / "complex-preparation.json").write_text(text, encoding="utf-8")
            return PREP._native_receipt(Path(tmp), PREP.resolve_native_policy(True, **flags))

    @staticmethod
    def _entry(**over):
        return {**ComposedReceiptForgeryTests._ion_entry(), **over}

    @staticmethod
    def _block(rows=None, policy_id="zn-pdb-hetatm-v1"):
        return ComposedReceiptForgeryTests._ion_block(policy_id, rows)

    @classmethod
    def _with_ions(cls, report, block=None, token=None):
        rec = dict(report["receptor"])
        rec["options"] = rec["options"] + " " + (cls.TOKEN if token is None else token)
        rec.update(cls._block() if block is None else block)
        return {**report, "receptor": rec}

    @staticmethod
    def _plain():
        return {"receptor": {"options": "pdb x"}, "ligand": {"options": "y"}}

    def _families(self):
        fx = TestNativePolicy()
        sulfate, dms = fx._sulfate_report(), fx._dms_report()
        both = {**sulfate["receptor"], **dms["receptor"]}
        both["options"] = "pdb x retain-sulfate=so4-ccd-v1 retain-dms=dms-ccd-v1"
        peg = ComposedReceiptForgeryTests._peg_one_rec()
        return {
            "standalone": (self._plain(), {}),
            "stereo": (
                {"receptor": {"options": "pdb x"}, "ligand": {
                    "options": "y", "stereo_policy": PREP.LIGAND_STEREO_POLICY,
                    "stereo_coordinates": PREP.LIGAND_STEREO_COORDINATES,
                    "observed_parity_source_atoms": [1],
                }},
                {"observed_v2000_carbon_stereo": True},
            ),
            "solvent": (
                {"receptor": {
                    "options": "pdb x", "retained_solvent_policy": PREP.SOLVENT_POLICY,
                    "retained_solvent_group_count": 0, "retained_solvent_groups": [],
                }, "ligand": {"options": "y"}},
                {"retain_edo_gol": True},
            ),
            "sulfate": (sulfate, {"retain_sulfate": True}),
            "dms": (dms, {"retain_dms": True}),
            "sulfate+dms": (
                {"receptor": both, "ligand": {"options": "y"}},
                {"retain_sulfate": True, "retain_dms": True},
            ),
            "peg": ({"receptor": peg, "ligand": {"options": "y"}}, {"retain_peg": True}),
            "gol_oh": (
                {"receptor": {
                    "options": "pdb x", "retained_solvent_policy": PREP.SOLVENT_POLICY,
                    "retained_solvent_group_count": 0, "retained_solvent_groups": [],
                    "modeled_gol_oh_policy": PREP.GOL_OH_POLICY, "modeled_gol_oh_count": 0,
                    "modeled_gol_oh_hydrogens": [],
                }, "ligand": {"options": "y"}},
                {"model_gol_oh": True},
            ),
            "phosphorus": (
                {"receptor": {"options": "pdb x"}, "ligand": {
                    "options": "y", "atom_count": 5, "observed_phosphorus_centers": [],
                    "phosphorus_stereo_policy":
                        "native-stereo-v2000-observed-neutral-oxo-pv-parity-3d-v1",
                }},
                {"observed_v2000_phosphorus_stereo": True},
            ),
            "omission": (self._plain(), {"omit_incomplete_outside_box": True}),
        }

    def test_forwards_exact_records_for_both_policies_standalone_and_composed(self):
        for flag, policy_id, code, element in self.ION_KINDS:
            rows = [self._entry(residue_name=code, atom_name=code, element=element)]
            block = self._block(rows, policy_id)
            for label, (report, flags) in self._families().items():
                with self.subTest(policy=policy_id, label=label):
                    flags = {**flags, flag: True}
                    before = self._run(report, **flags)
                    got = self._run(
                        self._with_ions(report, block, "fixed-ions=" + policy_id), **flags
                    )
                    self.assertEqual({k: got[k] for k in PREP.FIXED_ION_RECEIPT_KEYS}, block)
                    others = {k for k in got if k not in PREP.FIXED_ION_RECEIPT_KEYS}
                    self.assertEqual(others, set(before or {}))
                    if label == "standalone":
                        self.assertEqual(got, block)

    def test_absent_and_enabled_zero_claims_keep_existing_output(self):
        for flag, *_ in self.ION_KINDS:
            flags = {flag: True}
            self.assertIsNone(self._run(None, raw="", **flags))
            self.assertIsNone(self._run(None, raw='{"receptor": {}}', **flags))
            for raw in ("{", "null", "[]", '{"receptor": null}'):
                with self.subTest(flag=flag, raw=raw), self.assertRaises(ValueError):
                    self._run(None, raw=raw, **flags)
            self.assertIsNone(self._run(self._plain(), **flags))
            for label, (report, family) in self._families().items():
                with self.subTest(flag=flag, label=label):
                    got = self._run(report, **family, **flags)
                    self.assertEqual(got, self._run(report, **family))
        omit = {"omit_incomplete_outside_box": True, **self.ZINC}
        self.assertEqual(
            self._run(None, raw="", **omit),
            {"incomplete_residue_omission": PREP._omission_receipt({})},
        )
        with self.assertRaises(ValueError):
            self._run(None, raw="{", **omit)

    def test_default_policy_rejects_present_invalid_reports(self):
        self.assertIsNone(self._run(None, raw=""))
        self.assertIsNone(self._run(self._plain()))
        with self.assertRaisesRegex(ValueError, "unrequested fixed_ion receipt"):
            self._run(self._with_ions(self._plain()))
        with self.assertRaises(ValueError):
            self._run(None, raw="{")

    def _assert_rejected_everywhere(self, block, token=None, pattern="receptor report"):
        for label, (report, family) in self._families().items():
            with self.subTest(label=label):
                with self.assertRaisesRegex(ValueError, pattern):
                    self._run(self._with_ions(report, block, token), **family, **self.ZINC)

    def test_rejects_partial_and_malformed_blocks(self):
        good = self._block()
        cases = [{k: v} for k, v in good.items()]
        cases += [{k: v for k, v in good.items() if k != key} for key in good]
        cases += [
            {**good, **over} for over in (
                {"fixed_ion_policy": "divalent-pdb-hetatm-v1"},
                {"charge_domain": "other"}, {"ad4_compatible": True}, {"ad4_compatible": 0},
                {"fixed_ion_count": 2}, {"fixed_ion_count": True},
                {"fixed_ion_count": 0, "fixed_ions": []},
                {"fixed_ions": {}}, {"fixed_ions": [None]},
            )
        ]
        entry = self._entry()
        cases += [self._block([{k: v for k, v in entry.items() if k != key}]) for key in entry]
        cases += [self._block([self._entry(**over)]) for over in (
            {"element": []}, {"element": "Mg"}, {"atom_name": {}}, {"residue_name": None},
            {"formal_charge": 2.0}, {"model": "1"}, {"chain": 1}, {"residue_seq": "901"},
            {"insertion_code": 1}, {"source_serial": None}, {"source_line": 0},
            {"output_serial": "900"}, {"output_serial": None},
            {"position_angstrom": [0.0, float("nan"), 0.0]}, {"position_angstrom": [0.0, 0.0]},
            {"output_serials": 5}, {"source_hydrogens": 5}, {"source_hydrogens": [5]},
        )]
        for i, block in enumerate(cases):
            with self.subTest(case=i):
                self._assert_rejected_everywhere(block)

    def test_rejects_contradictory_policy_tokens(self):
        for token in (
            "", "fixed-ions=divalent-pdb-hetatm-v1", self.TOKEN + " " + self.TOKEN,
            self.TOKEN + " fixed-ions=divalent-pdb-hetatm-v1",
            self.TOKEN + " fixed-ions=ca-pdb-hetatm-v1",
        ):
            with self.subTest(token=token):
                self._assert_rejected_everywhere(self._block(), token, "selection provenance")
        self._assert_rejected_everywhere({}, self.TOKEN, "selection provenance")
        for options in (None, 7):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self._run({"receptor": {**self._block(), "options": options}}, **self.ZINC)

    def test_rejects_ion_claims_when_the_ion_option_is_off(self):
        for label, (report, family) in self._families().items():
            with self.subTest(label=label), self.assertRaises(ValueError):
                self._run(self._with_ions(report), **family)

    def test_rejects_duplicate_identities_between_ions(self):
        second = self._entry(residue_seq=902, source_serial=9002, source_line=9011,
                             output_serial=901)
        self.assertEqual(
            self._run(self._with_ions(self._plain(), self._block([self._entry(), second])),
                      **self.ZINC)["fixed_ion_count"], 2)
        for name in ("residue_seq", "source_serial", "source_line", "output_serial"):
            with self.subTest(name=name):
                block = self._block([self._entry(), {**second, name: self._entry()[name]}])
                self._assert_rejected_everywhere(block, pattern="share")

    def test_rejects_collisions_with_retained_family_records(self):
        families = self._families()
        fx = TestNativePolicy()
        observed = fx._dms_report([fx._dms_group(observed=True)])
        for report, flags, overrides in (
            (*families["sulfate"], (
                {"output_serial": 20}, {"source_serial": 30}, {"source_line": 40},
                {"residue_seq": 301},
            )),
            (observed, {"retain_dms": True}, (
                {"output_serial": 60}, {"source_serial": 650}, {"source_line": 750},
                {"residue_seq": 501},
            )),
        ):
            for over in overrides:
                with self.subTest(flags=flags, over=over):
                    bad = self._with_ions(report, self._block([self._entry(**over)]))
                    with self.assertRaisesRegex(ValueError, "share"):
                        self._run(bad, **flags, **self.ZINC)

    def test_unvalidated_family_values_do_not_break_ion_identity_checks(self):
        report, flags = self._families()["sulfate"]
        for extra in ({"source_ordinals": [[1]]}, {"output_serial": {}}):
            with self.subTest(extra=extra):
                group = {**report["receptor"]["retained_sulfate_groups"][0], **extra}
                families = [group]
                got = PREP._fixed_ion_receipt(
                    self._with_ions(report)["receptor"],
                    PREP.resolve_native_policy(True, **flags, **self.ZINC), families,
                )
                self.assertEqual(got, self._block())

    def test_unknown_entry_fields_are_not_forwarded(self):
        block = self._block([self._entry(source_path="/tmp/x", extra=float("nan"))])
        for label, (report, family) in self._families().items():
            with self.subTest(label=label):
                got = self._run(self._with_ions(report, block), **family, **self.ZINC)
                self.assertEqual(got["fixed_ions"], [self._entry()])


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class NativeReportBindingTests(unittest.TestCase):
    """A v1 report must describe the hashed sources and the published artifacts."""

    setUp = TestNativePolicy.setUp
    _report_run = TestNativePolicy._report_run
    SCHEMA = "ferrumdock-native-complex-preparation-v1"
    ROW = {"target_id": "1ABC_LIG", "files": {
        role: {"sha256": _sha(role)} for role in ("receptor", "reference", "start")
    }}
    DIGESTS = (
        ("receptor", "source_sha256", _sha("receptor")),
        ("ligand", "source_sha256", _sha("start")),
        ("receptor", "receptor_pdbqt_sha256", _sha("receptor.pdbqt")),
        ("receptor", "receptor_fdmol_sha256", _sha("receptor.fdmol")),
        ("ligand", "ligand_pdbqt_sha256", _sha(PDBQT)),
        ("ligand", "ligand_fdmol_sha256", _sha("ligand.fdmol")),
    )
    ION_FLAGS = {"allow_fixed_zinc": True}

    def _v1(self, report):
        out = {**report, "schema": self.SCHEMA}
        for block in ("receptor", "ligand"):
            out[block] = dict(report[block])
        for block, field, value in self.DIGESTS:
            out[block][field] = value
        out["receptor"]["dropped_hetero_count"] = 0
        return out

    def _prepare(self, report, flags, row=None, raw=None):
        shutil.rmtree(self.targets / "1ABC_LIG", ignore_errors=True)
        with Harness(self) as h, mock.patch.object(
            PREP.subprocess, "run", self._report_run(report, raw)
        ):
            return PREP._prepare_one_native(
                row or self.ROW, raw_paths(self.root), self.targets, self.fd, None,
                PREP.resolve_native_policy(True, **flags),
            )

    def _assert_rejected(self, report, flags, pattern="report", row=None, raw=None, error=ValueError):
        with self.assertRaisesRegex(error, pattern) as caught:
            self._prepare(report, flags, row, raw)
        self.assertEqual(caught.exception.failure_stage, PREP.STAGE_OUTPUT_VERIFICATION)
        self.assertEqual(list(self.targets.iterdir()), [])

    def _consumers(self):
        ions = FixedIonReceiptForwardingTests
        families = ions()._families()
        plain, sulfate, peg = (families[k][0] for k in ("standalone", "sulfate", "peg"))
        return {
            "standalone ion": (ions._with_ions(plain), self.ION_FLAGS),
            "stereo": families["stereo"],
            "sulfate": families["sulfate"],
            "sulfate+ion": (ions._with_ions(sulfate), {"retain_sulfate": True, **self.ION_FLAGS}),
            "peg": (peg, {"retain_peg": True}),
            "peg+ion": (ions._with_ions(peg), {"retain_peg": True, **self.ION_FLAGS}),
            "gol_oh": families["gol_oh"],
            "phosphorus": families["phosphorus"],
            "omission": families["omission"],
        }

    def test_bound_v1_report_publishes_the_same_receipt_as_the_legacy_report(self):
        for label, (report, flags) in self._consumers().items():
            with self.subTest(label=label):
                legacy = self._prepare(report, flags)
                bound = self._prepare(self._v1(report), flags)
                self.assertEqual(bound, legacy)
                self.assertTrue((self.targets / "1ABC_LIG" / "receptor.pdbqt").is_file())

    def test_every_digest_is_required_exact_and_lower_case(self):
        consumers = self._consumers()
        for label in ("standalone ion", "sulfate", "peg", "omission"):
            report, flags = consumers[label]
            for block, field, value in self.DIGESTS:
                for bad in ("0" * 64, value.upper(), value[:-1], value + "\n", 7, None):
                    with self.subTest(label=label, field=(block, field), bad=bad):
                        forged = self._v1(report)
                        forged[block][field] = bad
                        self._assert_rejected(forged, flags)
                with self.subTest(label=label, missing=(block, field)):
                    forged = self._v1(report)
                    del forged[block][field]
                    self._assert_rejected(forged, flags)

    def test_source_digests_bind_receptor_and_start_and_never_the_reference(self):
        report, flags = self._consumers()["standalone ion"]
        for block, other in (("receptor", "start"), ("ligand", "reference"), ("ligand", "receptor")):
            with self.subTest(block=block, other=other):
                forged = self._v1(report)
                forged[block]["source_sha256"] = _sha(other)
                self._assert_rejected(forged, flags, "source_sha256")
        for row in ({"target_id": "1ABC_LIG"}, {"target_id": "1ABC_LIG", "files": {}}):
            with self.subTest(row=row):
                self._assert_rejected(self._v1(report), flags, "source_sha256", row)
                self.assertIn("native_preparation_receipt", self._prepare(report, flags, row))

    def test_digest_claims_need_the_v1_schema_and_the_complete_group(self):
        for label, (report, flags) in self._consumers().items():
            for schema in (None, "ferrumdock-native-complex-preparation-v2", 1):
                with self.subTest(label=label, schema=schema):
                    forged = self._v1(report)
                    forged["schema"] = schema
                    self._assert_rejected(forged, flags, "schema")
            with self.subTest(label=label, schema="omitted"):
                forged = self._v1(report)
                del forged["schema"]
                self._assert_rejected(forged, flags, "schema")
            for block, field, value in self.DIGESTS:
                with self.subTest(label=label, only=(block, field)):
                    partial = {**report, block: {**report[block], field: value}}
                    self._assert_rejected(partial, flags, "schema")
            with self.subTest(label=label, dropped="absent"):
                forged = self._v1(report)
                del forged["receptor"]["dropped_hetero_count"]
                self._assert_rejected(forged, flags, "dropped_hetero_count")

    def test_artifacts_changed_after_the_report_are_rejected(self):
        report, flags = self._consumers()["standalone ion"]
        writer = self._report_run(self._v1(report))
        for name in ("receptor.pdbqt", "receptor.fdmol", "ligand.pdbqt", "ligand.fdmol"):
            def tamper(cmd, _name=name, **kwargs):
                result = writer(cmd, **kwargs)
                path = Path(cmd[cmd.index("--out-dir") + 1]) / _name
                path.write_text(path.read_text() + "\n")
                return result

            with self.subTest(name=name), mock.patch.object(self, "_report_run", lambda *_a: tamper):
                self._assert_rejected(self._v1(report), flags, "does not match " + name)

    def test_cohort_binds_the_indexed_source_hashes(self):
        src, archive = _build_archive_and_manifest(
            self.root, [{"target_id": "1ABC_LIG", "roles": _standard_roles("1ABC_LIG")}])
        files = json.loads(src.read_text())["targets"][0]["files"]
        sulfate = ({"retain_sulfate": True}, TestNativePolicy()._sulfate_report())
        default = ({}, FixedIonReceiptForwardingTests._plain())
        for label, (flags, base), role, raw, reason in (
            ("start", sulfate, "start", None, None),
            ("reference", sulfate, "reference", None, "ligand.source_sha256"),
            ("default start", default, "start", None, None),
            ("default reference", default, "reference", None, "ligand.source_sha256"),
            ("default bad json", default, "start", "{", "Expecting property name"),
        ):
            report = self._v1(base)
            report["receptor"]["source_sha256"] = files["receptor"]["sha256"]
            report["ligand"]["source_sha256"] = files[role]["sha256"]
            data = self.root / label.replace(" ", "-")
            with self.subTest(label=label), Harness(self), mock.patch.object(
                PREP.subprocess, "run", self._report_run(report, raw)
            ):
                row = PREP.prepare_cohort(
                    src, archive, data, self.fd, data.with_suffix(".json"),
                    native_prep=True, **flags,
                )["targets"][0]
            status = "prep_failed" if reason else "prepared"
            self.assertEqual(row["prep_status"], status, row.get("rejection_reason"))
            published = data / "targets_native" / "1ABC_LIG"
            self.assertEqual(published.exists(), status == "prepared")
            self.assertEqual("native_preparation_receipt" in row, label == "start")
            if reason:
                self.assertEqual(row["failure_stage"], PREP.STAGE_OUTPUT_VERIFICATION)
                self.assertIn(reason, row["rejection_reason"])

    def test_dropped_hetero_count_must_be_integer_zero_when_declared(self):
        for label, (report, flags) in self._consumers().items():
            for count in (1, -1, False, True, 0.0, "0", None):
                for version, base in (("legacy", report), ("v1", self._v1(report))):
                    with self.subTest(label=label, count=count, version=version):
                        forged = {**base, "receptor": {**base["receptor"], "dropped_hetero_count": count}}
                        self._assert_rejected(forged, flags, "dropped_hetero_count")

    def test_ion_records_are_not_forwarded_with_drop_hetero_tokens(self):
        consumers = self._consumers()
        for label in ("standalone ion", "sulfate+ion", "peg+ion"):
            report, flags = consumers[label]
            for token in ("drop-hetero", "--drop-hetero", "drop-hetero=true", "--drop-hetero=1"):
                with self.subTest(label=label, token=token):
                    rec = report["receptor"]
                    forged = {**report, "receptor": {**rec, "options": rec["options"] + " " + token}}
                    for version in (forged, self._v1(forged)):
                        self._assert_rejected(version, flags, "selection provenance")

    # Modes whose valid report yields no receipt: a present report is still checked.
    NO_RECEIPT_MODES = {
        "default": {}, "infer-disulfides": {"infer_disulfides": True},
        "zinc zero-ion": {"allow_fixed_zinc": True},
        "divalent zero-ion": {"allow_fixed_divalent_ions": True},
    }

    def _invalid_reports(self, flags):
        """label -> (report, raw, expected message) that must fail the row under flags."""
        ions = FixedIonReceiptForwardingTests
        plain = ions._plain()
        v1 = self._v1(plain)
        cases = {f"raw {raw}": (None, raw, pattern) for raw, pattern in (
            ("{", "Expecting property name"), ("null", "parent is not an object"),
            ("[]", "parent is not an object"), ('{"receptor": null}', "receptor is not an object"),
            ('{"receptor": [], "ligand": {}}', "receptor is not an object"),
            ('{"receptor": {}, "ligand": "y"}', "ligand is not an object"),
            ('{"receptor": {}, "receptor": {}}', "repeats a key"),
        )}
        for block, field, value in self.DIGESTS:
            for label, bad, pattern in (
                ("mismatched", "0" * 64, "does not match"), ("missing", None, "missing or malformed"),
            ):
                forged = self._v1(plain)
                forged[block][field] = bad
                if bad is None:
                    del forged[block][field]
                cases[f"{label} {block}.{field}"] = (forged, None, pattern)
            unbound = {**plain, block: {**plain[block], field: value}}
            cases[f"schema-less {block}.{field}"] = (unbound, None, "schema")
        cases["schema v2"] = ({**v1, "schema": self.SCHEMA[:-1] + "2"}, None, "schema")
        cases["v1 without dropped count"] = (
            {**v1, "receptor": {k: v for k, v in v1["receptor"].items() if k != "dropped_hetero_count"}},
            None, "lacks dropped_hetero_count")
        forged = self._v1(plain)
        forged["receptor"].update(source_sha256="bad", dropped_hetero_count=3)
        cases["bad source and dropped count"] = (forged, None, "dropped_hetero_count")
        if flags.get("allow_fixed_zinc"):
            opposite = ions._with_ions(plain, ions._block(
                [ions._entry(residue_name="MG", atom_name="MG", element="Mg")],
                "divalent-pdb-hetatm-v1"), "fixed-ions=divalent-pdb-hetatm-v1")
        else:
            opposite = ions._with_ions(plain)
        for version, base in (("legacy", plain), ("v1", v1)):
            rec = base["receptor"]
            receptors = {
                "dropped 3": ({**rec, "dropped_hetero_count": 3}, "dropped_hetero_count"),
                "stray fixed_ion key": ({**rec, "fixed_ion_note": "x"}, "unrequested selection field"),
                "partial ion block": ({**rec, "fixed_ion_policy": "zn-pdb-hetatm-v1"}, "fixed.ion"),
                "empty ion block": ({**rec, **ions._block([])}, "fixed.ion"),
                "opposite ion block": (
                    {**opposite["receptor"], **{k: rec[k] for k in rec if k != "options"}}, "fixed.ion"),
                "options 7": ({**rec, "options": 7}, "options are not a string"),
            }
            for token in ("hetero=drop-selected", "drop-hetero", "--drop-hetero",
                          "fixed-ions=zn-pdb-hetatm-v1", "fixed-ions=divalent-pdb-hetatm-v1",
                          "fixed-ions=zn-pdb-hetatm-v1 fixed-ions=zn-pdb-hetatm-v1",
                          "fixed-ion=zn-pdb-hetatm-v1"):
                receptors[f"options {token}"] = (
                    {**rec, "options": "pdb x " + token}, "selection provenance")
            for label, (receptor, pattern) in receptors.items():
                cases[f"{version} {label}"] = ({**base, "receptor": receptor}, None, pattern)
        return cases

    def test_every_present_report_is_checked_in_every_mode_and_read_once(self):
        plain = FixedIonReceiptForwardingTests._plain()
        writer = self._report_run(None)

        def unreadable(make):
            def run(cmd, **kwargs):
                result = writer(cmd, **kwargs)
                make(Path(cmd[cmd.index("--out-dir") + 1]) / "complex-preparation.json")
                return result
            return lambda *_a: run

        for mode, flags in self.NO_RECEIPT_MODES.items():
            for report, raw in ((None, None), (plain, None), (self._v1(plain), None),
                                (None, '{"receptor": {}}'), (None, '{"ligand": {"options": "y"}}')):
                with self.subTest(mode=mode, valid=raw or report):
                    shutil.rmtree(self.targets / "1ABC_LIG", ignore_errors=True)
                    self.assertNotIn("native_preparation_receipt", self._prepare(report, flags, raw=raw))
                    self.assertTrue((self.targets / "1ABC_LIG" / "receptor.pdbqt").is_file())
            shutil.rmtree(self.targets / "1ABC_LIG", ignore_errors=True)
            for label, (report, raw, pattern) in self._invalid_reports(flags).items():
                with self.subTest(mode=mode, invalid=label):
                    self._assert_rejected(report, flags, pattern, raw=raw)
            for label, make, error in (
                ("directory", Path.mkdir, OSError),
                ("not utf-8", lambda path: path.write_bytes(b'{"receptor": "\xff"}'), ValueError),
            ):
                with self.subTest(mode=mode, unreadable=label), \
                        mock.patch.object(self, "_report_run", unreadable(make)):
                    self._assert_rejected(None, flags, "", error=error)

        report, flags = self._consumers()["standalone ion"]
        reads = []
        for name in ("read_text", "read_bytes"):
            original = getattr(Path, name)

            def spy(path, *args, _original=original, **kwargs):
                if path.parent == self.targets / "1ABC_LIG":
                    reads.append(path.name)
                return _original(path, *args, **kwargs)

            patcher = mock.patch.object(Path, name, spy)
            patcher.start()
            self.addCleanup(patcher.stop)
        self._prepare(self._v1(report), flags)
        self.assertEqual(reads.count("complex-preparation.json"), 1)
        for name in ("receptor.pdbqt", "receptor.fdmol", "ligand.fdmol"):
            self.assertEqual(reads.count(name), 1, name)

    def test_isolated_receipt_checks_v1_structure_without_artifact_context(self):
        report = self._v1(FixedIonReceiptForwardingTests._with_ions(
            {"receptor": {"options": "pdb x"}, "ligand": {"options": "y"}}))
        run = FixedIonReceiptForwardingTests()._run
        self.assertIn("fixed_ions", run(report, **self.ION_FLAGS))
        report["ligand"]["source_sha256"] = "bad"
        with self.assertRaisesRegex(ValueError, "source_sha256"):
            run(report, **self.ION_FLAGS)


if __name__ == "__main__":
    unittest.main()
