"""Synthetic tests for the independent PoseBusters v2 preparation-diagnostics collector."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock
import zipfile

DIR = Path(__file__).resolve().parents[1] / "posebusters_v2"
sys.path.insert(0, str(DIR))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
_spec = importlib.util.spec_from_file_location(
    "collect_preparation_diagnostics", DIR / "collect_preparation_diagnostics.py")
MOD = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = MOD
_spec.loader.exec_module(MOD)
PREP, AUDIT = MOD.PREP, MOD.audit

COORDS = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)]
HELP = ("--sdf --hydrogens --disulfides --allow-fixed-zinc --observed-v2000-carbon-stereo "
        "--retain-edo-gol --omit-incomplete-outside-box")


def sha(data):
    return hashlib.sha256(data).hexdigest()


class FakeMol:
    def __init__(self):
        self.atoms = [SimpleNamespace(GetIdx=lambda i=i: i, GetAtomicNum=lambda: 6)
                      for i in range(3)]

    def GetAtoms(self):
        return self.atoms

    def GetConformer(self):
        return SimpleNamespace(GetAtomPosition=lambda i: SimpleNamespace(
            x=COORDS[i][0], y=COORDS[i][1], z=COORDS[i][2]))


def pdb(*groups):
    """HETATM groups: (resname, seq, x) -> one atom line each."""
    lines = ["ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00  0.00           N"]
    for name, seq, x in groups:
        lines.append(f"HETATM{seq:5d}  C1  {name:>3s} A{seq:4d}    {x:8.3f}   0.000   0.000"
                     "  1.00  0.00           C")
    return "\n".join(lines) + "\n"


# role contents steer the fake CLI/RDKit outcomes deterministically
RECEPTOR = {
    "1AAA_LIG": pdb(("HEM", 10, 2.0), ("HEM", 11, 300.0), ("SO4", 12, 3.0)),
    "2BBB_LIG": pdb(),
    "3CCC_LIG": pdb(),
    "4DDD_LIG": pdb() + "RECTIMEOUT\n",
    "5EEE_LIG": pdb(("ZN", 20, 1.0)),
    "6FFF_LIG": pdb(),
}


def role_text(tid, role):
    if role == "receptor":
        return RECEPTOR[tid]
    if role == "start":
        return "LIGFAIL" if tid == "2BBB_LIG" else "MISMATCH" if tid == "3CCC_LIG" else "start"
    return "reference"


class Env(unittest.TestCase):
    policy_kw = {"omit_incomplete_outside_box": True, "observed_v2000_carbon_stereo": True,
                 "allow_fixed_zinc": True}

    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.root = Path(td.name)
        self.binary = self.root / "ferrumdock"
        self.binary.write_bytes(b"binary")
        self.calls, self.cwds = [], []
        self.help_text = HELP
        self.build()

    def build(self):
        ids = ["1AAA_LIG", "2BBB_LIG", "3CCC_LIG", "4DDD_LIG", "5EEE_LIG", "6FFF_LIG"]
        archive = self.root / "pb2.zip"
        targets = []
        with zipfile.ZipFile(archive, "w") as z:
            for tid in ids:
                files, missing = {}, []
                for role, suffix in (("receptor", "_protein.pdb"), ("reference", "_ligand.sdf"),
                                     ("start", "_ligand_start_conf.sdf")):
                    if (tid, role) in {("5EEE_LIG", "reference")} or tid == "6FFF_LIG":
                        missing.append(role)
                        continue
                    data = role_text(tid, role).encode()
                    member = f"set/{tid.lower()}{suffix}"
                    z.writestr(member, data)
                    files[role] = {"member": member, "sha256": sha(data), "bytes": len(data)}
                targets.append({"target_id": tid, "source_status":
                                "missing_source" if missing else "indexed",
                                "missing_roles": missing, "files": files})
        self.src = {"schema": MOD.SOURCE_SCHEMA, "archive": {"sha256": sha(archive.read_bytes())},
                    "targets": targets}
        self.source_path = self.root / "source.json"
        self.source_path.write_text(json.dumps(self.src), encoding="utf-8")
        self.archive = archive
        self.policy = PREP.resolve_native_policy(True, **self.policy_kw)
        status = {"1AAA_LIG": ("prepared", None), "2BBB_LIG": ("prep_failed", "native_complex_prep"),
                  "3CCC_LIG": ("prep_failed", "reference_identity"),
                  "4DDD_LIG": ("prep_failed", "native_complex_prep"),
                  "5EEE_LIG": ("missing_source", "missing_source"),
                  "6FFF_LIG": ("missing_source", "missing_source")}
        self.joined = {
            "schema": PREP.SCHEMA, "prep_arm": "rust_native",
            "source_manifest_sha256": sha(self.source_path.read_bytes()),
            "ferrumdock_bin_sha256": sha(b"binary"),
            "native_preparation_policy": {**self.policy, "cli_preflight": "supported"},
            "targets": [{"target_id": t, "prep_status": status[t][0],
                         **({"failure_stage": status[t][1]} if status[t][1] else {})}
                        for t in ids]}
        self.write_joined()

    def write_joined(self):
        self.joined_path = self.root / "joined.json"
        self.joined_path.write_text(json.dumps(self.joined), encoding="utf-8")

    def fake_run(self, cmd, **kw):
        self.calls.append(list(cmd))
        self.cwds.append(kw.get("cwd"))
        base = Path(kw["cwd"]) if kw.get("cwd") else Path(".")
        if cmd[2:] == ["--help"]:
            return subprocess.CompletedProcess(cmd, 0, self.help_text, "")
        if "--pdb" in cmd:
            src = base / cmd[cmd.index("--pdb") + 1]
            side = "receptor"
        else:
            src = base / cmd[cmd.index("--sdf") + 1]
            side = "ligand"
        text = src.read_text()
        if "RECTIMEOUT" in text:
            raise subprocess.TimeoutExpired(cmd, 5)
        if "LIGFAIL" in text:
            return subprocess.CompletedProcess(cmd, 1, "", f"error: bad atom in {src}\nsecond\n")
        out = base / cmd[cmd.index("--out-dir") + 1]
        out.mkdir(parents=True)
        for name in MOD.OUTPUTS[side]:
            (out / name).write_text("x")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    def parse(self, path, role):
        text = Path(path).read_text()
        if text == "BAD":
            raise ValueError("expected single valid molecule")
        return FakeMol()

    def collect(self, **kw):
        out = self.root / "diag.json"

        def fake_match(start, ref):
            if getattr(start, "mismatch", False):
                exc = ValueError("reference vs start_conf identity mismatch: CCO != CCN")
                exc.failure_stage = PREP.STAGE_REFERENCE_IDENTITY
                raise exc

        def parse(path, role):
            mol = self.parse(path, role)
            mol.mismatch = Path(path).read_text() == "MISMATCH"
            return mol

        with mock.patch.object(MOD.subprocess, "run", self.fake_run), \
                mock.patch.object(PREP, "_parse_single_sdf", parse), \
                mock.patch.object(PREP, "_match_start_to_ref_heavy", fake_match), \
                mock.patch.object(PREP.pi, "load_backend", lambda: None):
            diag = MOD.collect(self.source_path, self.archive, self.joined_path, self.binary,
                               out, **kw)
        return diag, out

    def rows(self, diag):
        return {r["target_id"]: r for r in diag["targets"]}


class TestCollector(Env):
    def test_independent_outcomes_and_reducer_round_trip(self):
        diag, out = self.collect(stage_timeout=5)
        rows = self.rows(diag)
        st = lambda t, s: rows[t][s]["status"]  # noqa: E731
        self.assertEqual([st("1AAA_LIG", s) for s in AUDIT.STAGES], ["pass"] * 3)
        # ligand fails while identity and receptor still run
        self.assertEqual((st("2BBB_LIG", "identity"), st("2BBB_LIG", "ligand"),
                          st("2BBB_LIG", "receptor")), ("pass", "fail", "pass"))
        self.assertIn("<path>", rows["2BBB_LIG"]["ligand"]["reason"])
        self.assertNotIn(str(self.root), json.dumps(diag))
        # identity fails (SMILES suffix withheld) while both CLI stages still pass
        self.assertEqual((st("3CCC_LIG", "identity"), st("3CCC_LIG", "ligand"),
                          st("3CCC_LIG", "receptor")), ("fail", "pass", "pass"))
        self.assertEqual(rows["3CCC_LIG"]["identity"]["reason"],
                         "reference_identity: reference vs start_conf identity mismatch")
        self.assertEqual(st("4DDD_LIG", "receptor"), "timeout")
        self.assertEqual(st("4DDD_LIG", "ligand"), "pass")
        # missing reference: box policy is blocked, never silently dropped
        r5 = rows["5EEE_LIG"]
        self.assertEqual((r5["identity"]["status"], r5["receptor"]["status"],
                          r5["ligand"]["status"]), ("blocked", "blocked", "pass"))
        self.assertTrue(r5["receptor"]["reason"].startswith("reference_box_unavailable"))
        self.assertEqual(r5["hetero"]["ZN"]["unknown_box"], 1)
        self.assertEqual(r5["joined_status"], "missing_source")
        r6 = rows["6FFF_LIG"]
        self.assertEqual([r6[s]["status"] for s in AUDIT.STAGES], ["blocked"] * 3)
        self.assertEqual(r6["hetero"], {})
        # hetero by named method: HEM inside the 20 A box and outside it
        self.assertEqual(rows["1AAA_LIG"]["hetero"]["HEM"],
                         {"groups": 2, "in_shell": 1, "outside_shell": 1, "unknown_box": 0})
        self.assertEqual(diag["hetero_method"], MOD.HETERO_METHOD)
        # existing reducer consumes the whole matched table without turning failures into passes
        src = json.loads(self.source_path.read_text())
        report = AUDIT.build_report(json.loads(out.read_text()), src, self.source_path)
        c = report["counts"]
        self.assertEqual((c["targets"], c["stages_clear"], c["stages_blocked"]), (6, 1, 5))
        self.assertEqual(c["stage_status"]["receptor"],
                         {"blocked": 2, "pass": 3, "timeout": 1})
        self.assertEqual(c["joined_status"], {"missing_source": 2, "prep_failed": 3,
                                              "prepared": 1})

    def test_exact_stage_argv_from_recorded_policy(self):
        self.collect(stage_timeout=5)
        stages = [c for c in self.calls if c[2:] != ["--help"]]
        lig = next(c for c in stages if c[1] == "prepare-ligand-native")
        rec = next(c for c in stages if c[1] == "prepare-receptor-native")
        self.assertEqual(lig[2:5], ["--sdf", lig[3], "--hydrogens"])
        self.assertEqual(lig[5:8], ["keep", "--scoring", "vina"])
        self.assertEqual(lig[-1], "--observed-v2000-carbon-stereo")
        self.assertNotIn("--allow-fixed-zinc", lig)
        self.assertEqual(rec[4:8], ["--termini", "neutral-n", "--scoring", "vina"])
        self.assertIn("--allow-fixed-zinc", rec)
        self.assertNotIn("--observed-v2000-carbon-stereo", rec)
        self.assertEqual(rec[-2], "--omit-incomplete-outside-box")
        self.assertNotIn("--cache-dir", rec + lig)
        # constant relative inputs under an explicit isolated cwd: no source or host names
        self.assertEqual((lig[3], rec[3]), ("raw/start/start.sdf", "raw/receptor/receptor.pdb"))
        self.assertEqual(lig[lig.index("--out-dir") + 1], "stages/ligand")
        self.assertTrue(all(c for c in self.cwds[2:]))
        self.assertNotIn("1aaa", " ".join(lig + rec).lower())

    def test_phosphorus_policy_replays_only_to_ligand(self):
        self.policy_kw = {"observed_v2000_carbon_stereo": True,
                          "observed_v2000_phosphorus_stereo": True}
        self.help_text = HELP + " --observed-v2000-phosphorus-stereo"
        self.build()
        self.collect()
        lig = next(c for c in self.calls if c[1] == "prepare-ligand-native" and "--sdf" in c)
        rec = next(c for c in self.calls if c[1] == "prepare-receptor-native" and "--pdb" in c)
        self.assertIn("--observed-v2000-phosphorus-stereo", lig)
        self.assertIn("--observed-v2000-carbon-stereo", lig)
        self.assertNotIn("--observed-v2000-phosphorus-stereo", rec)

    def test_phosphorus_missing_capability_blocks_ligand(self):
        self.policy_kw = {"observed_v2000_phosphorus_stereo": True}
        self.help_text = HELP
        self.build()
        diag, _ = self.collect()
        self.assertEqual(self.rows(diag)["1AAA_LIG"]["ligand"]["status"], "blocked")
        self.assertFalse(any("--sdf" in c for c in self.calls))

    def test_gol_peg_policy_roundtrip_and_receptor_only_replay(self):
        for gol, peg in ((False, False), (True, False), (False, True), (True, True)):
            with self.subTest(gol=gol, peg=peg):
                self.policy_kw = {"model_gol_oh": gol, "retain_peg": peg,
                                  "observed_v2000_carbon_stereo": True}
                self.help_text = HELP + " --model-gol-oh --retain-peg"
                self.calls.clear()
                self.build()
                self.collect()
                lig = next(c for c in self.calls if c[1] == "prepare-ligand-native" and "--sdf" in c)
                rec = next(c for c in self.calls if c[1] == "prepare-receptor-native" and "--pdb" in c)
                for flag, enabled in (("--model-gol-oh", gol), ("--retain-peg", peg)):
                    self.assertNotIn(flag, lig)
                    self.assertEqual(flag in rec, enabled)
                self.root.joinpath("diag.json").unlink()

    def test_gol_peg_missing_receptor_capability_blocks_replay(self):
        self.policy_kw = {"model_gol_oh": True, "retain_peg": True}
        self.help_text = HELP + " --model-gol-oh --retain-peg-extra"
        self.build()
        diag, _ = self.collect()
        row = self.rows(diag)["1AAA_LIG"]
        self.assertEqual(row["receptor"]["status"], "blocked")
        self.assertIn("--retain-peg", row["receptor"]["reason"])
        self.assertEqual(row["ligand"]["status"], "pass")

    def test_default_policy_adds_no_switches_but_still_probes_help(self):
        self.policy_kw = {}
        self.build()
        self.collect()
        self.assertEqual(len([c for c in self.calls if c[-1] == "--help"]), 2)
        rec = next(c for c in self.calls if c[1] == "prepare-receptor-native" and "--pdb" in c)
        self.assertEqual(rec[-2:], ["--out-dir", rec[-1]])
        self.assertNotIn("--omit-incomplete-outside-box", rec)
        # no box policy: the receptor stage of the reference-less target still runs
        self.assertEqual(self.rows(self.collect_again())["5EEE_LIG"]["receptor"]["status"], "pass")

    def collect_again(self):
        self.root.joinpath("diag.json").unlink()
        return self.collect()[0]

    def test_unsupported_switch_blocks_stage_instead_of_passing(self):
        self.help_text = "--sdf --hydrogens"
        diag, _ = self.collect()
        r = self.rows(diag)["1AAA_LIG"]
        self.assertEqual((r["ligand"]["status"], r["receptor"]["status"]), ("blocked", "blocked"))
        self.assertIn("cli_switch_unsupported", r["ligand"]["reason"])
        self.assertEqual(r["identity"]["status"], "pass")

    def test_unrunnable_cli_is_blocked_not_chemistry_fail(self):
        for policy_kw in (self.policy_kw, {}):
            self.policy_kw = policy_kw
            self.build()
            real = self.fake_run

            def broken(cmd, **kw):
                raise PermissionError("not executable")

            self.fake_run = broken
            diag, out = self.collect()
            self.fake_run = real
            out.unlink()
            for r in diag["targets"]:
                self.assertNotIn("fail", (r["ligand"]["status"], r["receptor"]["status"]))
            r = self.rows(diag)["1AAA_LIG"]
            self.assertEqual((r["ligand"]["status"], r["receptor"]["status"]),
                             ("blocked", "blocked"))
            self.assertIn("cli_unrunnable", r["ligand"]["reason"])

    def test_stage_run_failures_distinguish_infrastructure_and_usage(self):
        cmd = ["x", "prepare-ligand-native"]
        run = lambda **kw: mock.patch.object(  # noqa: E731
            MOD.subprocess, "run", mock.Mock(**kw))
        with run(side_effect=OSError("boom")):
            self.assertEqual(MOD._run_stage("ligand", cmd, self.root, 5)["status"], "blocked")
        with run(return_value=subprocess.CompletedProcess(cmd, 127, "", "")):
            self.assertEqual(MOD._run_stage("ligand", cmd, self.root, 5)["status"], "blocked")
        with run(return_value=subprocess.CompletedProcess(cmd, 2, "", "error: unknown option --x")):
            cell = MOD._run_stage("ligand", cmd, self.root, 5)
        self.assertEqual(cell["status"], "blocked")
        self.assertTrue(cell["reason"].startswith("cli_usage"))
        # native usage errors always exit 2 with a plain message: blocked whatever it says
        with run(return_value=subprocess.CompletedProcess(
                cmd, 2, "", "error: invalid --termini value broken")):
            cell = MOD._run_stage("receptor", cmd, self.root, 5)
        self.assertEqual(cell["status"], "blocked")
        self.assertTrue(cell["reason"].startswith("cli_usage: error: invalid --termini"))
        # an ordinary scientific failure stays a fail even with a usage-like keyword
        with run(return_value=subprocess.CompletedProcess(cmd, 1, "", "error: unknown option X")):
            self.assertEqual(MOD._run_stage("ligand", cmd, self.root, 5)["status"], "fail")
        # a signal (negative code), exec failure or timeout is never a scientific
        # result and never carries child text, on either side or stream
        known = os.fsdecode(b"/fdq/SECRET\xff dir")
        secret = b"error: contact 1.998 A bad /fdq/SECRET\xff dir/s.sdf\n"
        for side, sub in MOD.SUBCOMMAND.items():
            for code in (-11, -6, 126, 127):
                for out, err in ((b"", secret), (secret, b" \n")):
                    with self.subTest(side=side, code=code, stdout=bool(out)), \
                            run(return_value=subprocess.CompletedProcess(cmd, code, out, err)):
                        self.assertEqual(MOD._run_stage(side, cmd, self.root, 5, (known,)), {
                            "status": "blocked", "reason": f"cli_unrunnable: {sub} exit {code}"})
            with run(side_effect=subprocess.TimeoutExpired(cmd, 5, output=secret, stderr=secret)):
                self.assertEqual(MOD._run_stage(side, cmd, self.root, 5, (known,)),
                                 {"status": "timeout", "reason": f"{sub} exceeded 5s"})
        # whitespace-only stderr keeps the informative, redacted stdout reason
        with run(return_value=subprocess.CompletedProcess(cmd, 1, secret, b" \r\n\t\n")):
            self.assertEqual(MOD._run_stage("ligand", cmd, self.root, 5, (known,)),
                             {"status": "fail", "reason": "error: contact 1.998 A bad <path><path>"})

    def test_scrub_redacts_known_paths_with_spaces(self):
        known = ["/home/a b/work dir/src;1", "/tmp/x  y"]
        out = MOD.scrub("bad /home/a b/work dir/src;1/ligand.sdf and /tmp/x  y/z done",
                        known=known)
        self.assertNotIn("a b", out)
        self.assertNotIn("work dir", out)
        self.assertNotIn("ligand.sdf", out.replace("<path>/ligand.sdf", ""))
        self.assertNotIn("x y", out)
        self.assertIn("done", out)
        self.assertIn("<path>", out)

    def test_adversarial_known_paths_are_redacted_whole(self):
        cmd = ["x", "prepare-ligand-native"]
        cases = {
            "multi space": "/tmp/a  b   c/work",
            "literal marker": "/tmp/<path> q/work",
            "escaped quotes": '/tmp/q "x" \\y/work',
            "embedded newlines": "/tmp/n\nl\n2/work",
        }
        for name, path in cases.items():
            escaped = path.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
            for spelling in (path, escaped):
                with self.subTest(case=name, escaped=spelling is escaped):
                    msg = f"error: contact 1.998 A\nbad {spelling}/start.sdf, read {spelling}."
                    with mock.patch.object(MOD.subprocess, "run", mock.Mock(
                            return_value=subprocess.CompletedProcess(cmd, 1, "", msg))):
                        cell = MOD._run_stage("ligand", cmd, self.root, 5, (path,))
                    self.assertEqual(cell["status"], "fail")
                    self.assertTrue(cell["reason"].startswith("error: contact 1.998 A bad <path>"))
                    for frag in ("tmp", "a  b", "q ", "work", "n l", "2/"):
                        self.assertNotIn(frag, cell["reason"].replace("<path>", ""))
        # filesystem exceptions give a typed cause, never the raw repr with a name
        exc = FileNotFoundError(2, "No such file", "/tmp/secret name/x.sdf")
        self.assertEqual(MOD._reason(exc), "FileNotFoundError: ENOENT")
        # Interior whitespace defeats the generic absolute-path fallback, so only
        # whole known-path matching redacts these. Every spelling the native child
        # can print is matched on the full stream before the line cut, whatever
        # this process's filesystem charset (the suite runs under C and UTF-8).
        spaced = b"/fdq/SECRETA  SECRETB\xff   SECRETC/work"
        quoted = b'/fdq/SECRETA "SECRETB\xff SECRETC/work'
        crlf = b"/fdq/\xc3\xa9SECRETA \r\nSECRETB\r\nSECRETC\r\nSECRETD/work"

        def lossy(b):
            return b.replace(b"\xff", b"\xef\xbf\xbd")

        def escaped(b):
            return (b.replace(b"\\", b"\\\\").replace(b'"', b'\\"').replace(b"\r", b"\\r")
                    .replace(b"\n", b"\\n"))

        def debug(b, hexed):
            return escaped(b).replace(b"\xff", hexed)

        cases = []  # (name, known str, emitted path bytes, Debug-quoted)
        for name, raw in (("spaced", spaced), ("quoted", quoted)):
            known = os.fsdecode(raw)
            cases += [(f"{name} raw", known, raw, False),
                      (f"{name} collapsed", known, b" ".join(raw.split()), False),
                      (f"{name} lossy", known, lossy(raw), False),
                      (f"{name} collapsed lossy", known, b" ".join(lossy(raw).split()), False),
                      (f"{name} escaped lossy", known, escaped(lossy(raw)), True),
                      (f"{name} debug upper hex", known, debug(raw, b"\\xFF"), True),
                      (f"{name} debug lower hex", known, debug(raw, b"\\xff"), True)]
        for name, known in (("crlf", os.fsdecode(crlf)), ("crlf literal", crlf.decode("utf-8"))):
            cases += [(f"{name} raw", known, crlf, False),
                      (f"{name} debug", known, debug(crlf, b""), True)]
        for name, known, emitted, debug_quoted in cases:
            token = b'"' + emitted + b'/s.sdf"' if debug_quoted else emitted + b"/s.sdf"
            msg = b"error: contact 1.998 A\r\nbad " + token + b"\r\nl3\r\nl4 " + token + b"\r\n"
            want = ("error: contact 1.998 A bad "
                    + ('"<path><path>"' if debug_quoted else "<path><path>") + " l3")
            streams = {"stderr": (b"", msg), "stdout": (msg, b" \r\n\t \n"),
                       "surrogate text": ("", msg.decode("utf-8", "surrogateescape"))}
            for stream, (out, err) in streams.items():
                for code, status, prefix in ((1, "fail", ""), (2, "blocked", "cli_usage: ")):
                    with self.subTest(case=name, stream=stream, code=code):
                        with mock.patch.object(MOD.subprocess, "run", mock.Mock(
                                return_value=subprocess.CompletedProcess(cmd, code, out, err))):
                            cell = MOD._run_stage("ligand", cmd, self.root, 5, (known,))
                        self.assertEqual(cell, {"status": status, "reason": prefix + want})

    def test_real_subprocess_crlf_path_is_redacted_before_line_cut(self):
        # A real child emits a filename with CRLF inside an error. Text-mode capture
        # would turn the CRLFs into LFs before matching and leak path fragments
        # across the 3-line restriction.
        child = Path(self.root) / "child.py"
        child.write_text(
            "import sys\n"
            "p = sys.argv[1]\n"
            "sys.stderr.buffer.write(b'error: contact 1.998 A bad ' + p.encode() + b'/s.sdf\\r\\n"
            "l2\\r\\nl3\\r\\nl4 ' + p.encode() + b'\\r\\n')\n"
            "sys.exit(1)\n")
        path = str(self.root / "pa\r\nsec\r\nret\r\nname")
        for stream_to in ("stderr", "stdout"):
            with self.subTest(stream=stream_to):
                cmd = [sys.executable, str(child), path]
                if stream_to == "stdout":
                    child.write_text(child.read_text().replace("sys.stderr", "sys.stdout"))
                cell = MOD._run_stage("ligand", cmd, self.root, 30, (path,))
                self.assertEqual(cell["status"], "fail")
                self.assertTrue(cell["reason"].startswith(
                    "error: contact 1.998 A bad <path>"), cell["reason"])
                self.assertIn(" l2 l3", cell["reason"])
                for frag in ("pa", "sec", "ret", "name", "\r", "\n", str(self.root)):
                    self.assertNotIn(frag, cell["reason"].replace("<path>", ""))
        # undecodable bytes never raise and keep the native reason
        child.write_text("import sys\nsys.stderr.buffer.write(b'error: bad \\xff atom\\r\\n')\nsys.exit(1)\n")
        cell = MOD._run_stage("ligand", [sys.executable, str(child)], self.root, 30, ())
        self.assertEqual(cell["status"], "fail")
        self.assertIn("error: bad", cell["reason"])

    def test_real_subprocess_invalid_utf8_path_is_redacted(self):
        # Invalid bytes inside the known path itself, plus CRLF, on both streams;
        # also Rust-style lossy (U+FFFD) spelling of the same path.
        raw = os.fsencode(str(self.root)) + b"/pa\xff\r\nsec\r\nname"
        path = os.fsdecode(raw)
        for stream_to in ("stderr", "stdout"):
            for lossy in (False, True):
                with self.subTest(stream=stream_to, lossy=lossy):
                    child = Path(self.root) / "child.py"
                    child.write_text(
                        "import os, sys\n"
                        "raw = os.fsencode(sys.argv[1])\n"
                        "if sys.argv[2] == '1':\n"
                        "    raw = raw.decode('utf-8', 'replace').encode()\n"
                        f"sys.{stream_to}.buffer.write(b'error: contact 1.998 A bad ' + raw + b'/s.sdf\\r\\nl2\\r\\nl3\\r\\nl4 ' + raw + b'\\r\\n')\n"
                        "sys.exit(1)\n")
                    cmd = [sys.executable, str(child), path, "1" if lossy else "0"]
                    cell = MOD._run_stage("ligand", cmd, self.root, 30, (path,))
                    self.assertEqual(cell["status"], "fail")
                    self.assertTrue(cell["reason"].startswith(
                        "error: contact 1.998 A bad <path>"), cell["reason"])
                    for frag in ("pa", "sec", "name", "\r", "\n", "\ufffd", str(self.root)):
                        self.assertNotIn(frag, cell["reason"].replace("<path>", ""))
                    json.dumps(cell, ensure_ascii=True).encode("ascii")

    def test_filesystem_byte_redaction_under_ascii_and_utf8_filesystem_encoding(self):
        # Outer and child processes share the forced filesystem charset. The work
        # directory is a real mix of valid UTF-8, an invalid byte and CRLF; the
        # child prints its raw getcwd bytes and the Rust-style lossy spelling.
        outer = self.root / "outer.py"
        outer.write_text(
            "import json, os, sys\n"
            f"sys.path.insert(0, {str(DIR)!r})\n"
            f"sys.path.insert(0, {str(DIR.parents[1] / 'tools')!r})\n"
            "import collect_preparation_diagnostics as MOD\n"
            "root = os.fsencode(sys.argv[1])\n"
            "work = os.fsdecode(root + b'/w\\xc3\\xa9\\xff\\r\\nz')\n"
            "os.mkdir(work)\n"
            "child = os.path.join(sys.argv[1], 'child.py')\n"
            "out = {'fsenc': sys.getfilesystemencoding()}\n"
            "for code in (1, 2, 0):\n"
            "    for lossy in (0, 1):\n"
            "        cell = MOD._run_stage('ligand', [sys.executable, child, str(code), str(lossy)],\n"
            "                              os.path.join('stages', 'ligand'), 30, (work,), cwd=work)\n"
            "        out[f'{code}{lossy}'] = cell\n"
            "print(json.dumps(out))\n")
        (self.root / "child.py").write_text(
            "import os, sys\n"
            "code, lossy = int(sys.argv[1]), sys.argv[2] == '1'\n"
            "raw = os.fsencode(os.getcwd())\n"
            "if lossy:\n"
            "    raw = raw.decode('utf-8', 'replace').encode()\n"
            "if code == 0:\n"
            "    os.makedirs('stages/ligand', exist_ok=True)\n"
            "    for n in ('ligand.pdbqt', 'ligand.fdmol'):\n"
            "        open('stages/ligand/' + n, 'w').close()\n"
            "    sys.exit(0)\n"
            "sys.stderr.buffer.write(b'error: contact 1.998 A bad ' + raw + b'/s.sdf\\r\\nl2\\r\\nl3\\r\\nl4 ' + raw + b'\\r\\n')\n"
            "sys.exit(code)\n")
        base = {k: v for k, v in os.environ.items() if not k.startswith(("LC_", "PYTHON"))}
        modes = {"ascii": {"LC_ALL": "C", "PYTHONCOERCECLOCALE": "0", "PYTHONUTF8": "0"},
                 "utf-8": {"LC_ALL": "C.UTF-8", "PYTHONUTF8": "1"}}
        for name, extra in modes.items():
            with self.subTest(fs=name):
                shutil.rmtree(self.root / "stages", ignore_errors=True)
                for d in self.root.glob("w*"):
                    shutil.rmtree(d)
                res = subprocess.run([sys.executable, str(outer), str(self.root)],
                                     env={**base, **extra}, capture_output=True, timeout=120)
                self.assertEqual(res.returncode, 0, res.stderr.decode(errors="replace"))
                out = json.loads(res.stdout)
                self.assertEqual(out["fsenc"].lower().replace("_", "-"),
                                 "ascii" if name == "ascii" else "utf-8")
                for lossy in (0, 1):
                    fail, usage = out[f"1{lossy}"], out[f"2{lossy}"]
                    self.assertEqual(fail["status"], "fail")
                    self.assertEqual(usage["status"], "blocked")
                    self.assertTrue(fail["reason"].startswith(
                        "error: contact 1.998 A bad <path><path> l2 l3"), fail)
                    self.assertTrue(usage["reason"].startswith(
                        "cli_usage: error: contact 1.998 A bad <path>"), usage)
                    for cell in (fail, usage):
                        for frag in ("\ufffd", "\r", "\n", "\\x", "tmp", "z"):
                            self.assertNotIn(frag, cell["reason"].replace("<path>", ""))
                    self.assertEqual(out[f"0{lossy}"], {"status": "pass"})  # relative cwd kept

    def test_surrogate_text_is_safe_and_source_digest_surrogate_is_a_source_failure(self):
        for ch in ("\ud800", "\udbff", "\udc00", "\udcff"):
            out = MOD.scrub(f"bad {ch} /tmp/zzzz/x", known=["/tmp/zzzz"])
            self.assertEqual(out, "bad \ufffd <path><path>")
            out.encode("utf-8")
        # any stray surrogate in child text or a known path is replaced, never raised
        for ch in ("\ud800", "\udbff", "\udc00", "\udc7f", "\udd00", "\udfff"):
            out = MOD.redact_stream(f"bad {ch} /tmp/zzzz/x", (f"/tmp/zz{ch}z", "/tmp/zzzz"))
            self.assertEqual(out, "bad \ufffd <path>/x")
        info = self.src["targets"][1]["files"]["start"]
        info["sha256"] = "\\ud800"
        text = json.dumps(self.src).replace('"\\\\ud800"', '"\\ud800"')
        self.assertIn("\\ud800", text)
        self.source_path.write_text(text, encoding="utf-8")
        self.joined["source_manifest_sha256"] = sha(self.source_path.read_bytes())
        self.write_joined()
        diag = self.collect()[0]
        r = self.rows(diag)["2BBB_LIG"]
        self.assertEqual((r["identity"]["status"], r["ligand"]["status"]), ("blocked", "blocked"))
        self.assertIn("source_extraction: start: ", r["ligand"]["reason"])
        self.assertIn("SHA-256 mismatch", r["ligand"]["reason"])
        self.assertEqual(r["receptor"]["status"], "pass")
        json.dumps(diag).encode("ascii")

    def test_relative_output_dot_parent_keeps_numbers_and_reason(self):
        known = MOD.known_path_tuple(Path("diag.json"), Path(self.root / "in put.json"))
        self.assertIn(Path("."), known)
        cmd = ["x", "prepare-ligand-native"]
        msg = f"error: contact 1.998 A; bad {self.root}/in put.json."
        with mock.patch.object(MOD.subprocess, "run", mock.Mock(
                return_value=subprocess.CompletedProcess(cmd, 1, "", msg))):
            cell = MOD._run_stage("ligand", cmd, self.root, 5, known)
        self.assertEqual(cell["status"], "fail")
        self.assertEqual(cell["reason"], "error: contact 1.998 A; bad <path>.")
        self.assertEqual(MOD.scrub("v1.2 a.b /x y", known=[Path("."), "/", "<path>", "ab"]),
                         "v1.2 a.b <path> y")

    def test_rejects_malformed_pins_and_inputs(self):
        def tamper(mut):
            self.build()
            mut()
            self.write_joined()
            with self.assertRaises(ValueError):
                self.collect()

        tamper(lambda: self.joined.update(ferrumdock_bin_sha256="0" * 64))
        tamper(lambda: self.joined.update(source_manifest_sha256="0" * 64))
        tamper(lambda: self.joined.update(prep_arm="meeko_canonical"))
        tamper(lambda: self.joined["targets"].reverse())
        tamper(lambda: self.joined["targets"].append(dict(self.joined["targets"][0])))
        tamper(lambda: self.joined["native_preparation_policy"].update(name="x"))
        tamper(lambda: self.joined["targets"][0].update(prep_status="maybe"))
        tamper(lambda: self.joined["targets"][4].update(prep_status="prepared"))
        self.build()
        self.archive.write_bytes(b"tampered")
        with self.assertRaises(ValueError):
            self.collect()

    def test_output_is_exclusive_and_timeout_bounded(self):
        self.build()
        (self.root / "diag.json").write_text("keep")
        with self.assertRaises(FileExistsError):
            self.collect()
        self.assertEqual((self.root / "diag.json").read_text(), "keep")
        (self.root / "diag.json").unlink()
        for bad in (0, -1, MOD.MAX_TIMEOUT + 1):
            with self.assertRaises(ValueError):
                self.collect(stage_timeout=bad)

    def test_extraction_digest_gap_is_recorded_with_cause(self):
        info = self.src["targets"][1]["files"]["start"]
        info["sha256"] = "0" * 64
        self.source_path.write_text(json.dumps(self.src), encoding="utf-8")
        self.joined["source_manifest_sha256"] = sha(self.source_path.read_bytes())
        self.write_joined()
        r = self.rows(self.collect()[0])["2BBB_LIG"]
        self.assertEqual((r["identity"]["status"], r["ligand"]["status"]), ("blocked", "blocked"))
        self.assertIn("SHA-256 mismatch", r["ligand"]["reason"])
        self.assertEqual(r["receptor"]["status"], "pass")


class TestHetero(unittest.TestCase):
    def test_boundary_and_unknown(self):
        box = {"center": [0.0, 0.0, 0.0], "size": [20.0, 20.0, 20.0]}
        text = pdb(("HOH", 1, 10.0), ("HOH", 2, 10.001))
        got = MOD.hetero_groups(text, box)["HOH"]
        self.assertEqual((got["groups"], got["in_shell"], got["outside_shell"]), (2, 1, 1))
        self.assertEqual(MOD.hetero_groups(text, None)["HOH"]["unknown_box"], 2)
        bad = "HETATM    1  C1  ABC A   1       x.xx   0.000   0.000\n"
        self.assertEqual(MOD.hetero_groups(bad, box)["ABC"]["unknown_box"], 1)
        for token in ("nan", "inf", "-inf"):
            line = f"HETATM    1  C1  ABC A   1    {token:>8s}   0.000   0.000\n"
            got = MOD.hetero_groups(line, box)["ABC"]
            self.assertEqual((got["unknown_box"], got["in_shell"], got["outside_shell"]),
                             (1, 0, 0))


if __name__ == "__main__":
    unittest.main()
