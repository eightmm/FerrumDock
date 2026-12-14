"""Offline tests for the opt-in PoseBusters v2 run journal (synthetic subprocesses only)."""
import copy
import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

import test_posebusters_v2 as base

RUN = base.RUN
RJ = RUN.RJ
SEEDS = [1, 2, 3]


class Crash(BaseException):
    """Simulated process death: nothing after it may run or be recorded."""


# One pose frame shaped exactly as RUN._evaluate_pb_df writes it.
PB_POSE = {"pb_valid": True, "pb_rmsd_le_2": True, "pb_checks": {"sanity": True},
           "pb_failed_checks": [], "pb_missing_checks": []}


def measured(poses_path, pb_rows, method=RUN.MEASURED_SYMMETRY_METHOD):
    """Every key RUN._evaluate_run_result writes, for a single synthetic pose."""
    direct = float(len(poses_path.read_text()))
    first = pb_rows[0] if pb_rows else None
    sym = 1.0 if method == RUN.MEASURED_SYMMETRY_METHOD else None
    return {"pose_count": 1, "top1_direct_rmsd": direct, "top9_direct_rmsd": direct,
            "top1_sym_rmsd": sym, "top9_sym_rmsd": sym, "top1_score": None, "symmetry_method": method,
            "top1_pb_valid": first["pb_valid"] if first else None,
            "top1_pb_failed_checks": first["pb_failed_checks"] if first else None,
            "pb_pose_checks": pb_rows, "top9_joint": first["pb_valid"] if first and sym else None}


class JournalTestCase(unittest.TestCase):
    _prepared_target = base.TestPoseBustersSources._prepared_target
    _fake_geometry = base.TestPoseBustersSources._fake_geometry
    _prepared_args = base.TestPoseBustersSources._prepared_args

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = self._tmp.name
        self.targets = [
            {"target_id": "0001_PRP", "pdb_id": "1", "ccd_id": "A", "prep_status": "prep_failed"},
            self._prepared_target(self.tmp, "0002_AAA"),
            self._prepared_target(self.tmp, "0003_BBB"),
        ]
        self.docked = []  # (target, seed) per synthetic dock subprocess
        self.payload = base.TestPoseBustersSources._dock_run_payload(types.SimpleNamespace(PTX="0" * 64), cuda=False)

    def args(self, out="out", **flags):
        args = self._prepared_args(self.tmp, self.targets, SEEDS)
        args.out_dir = Path(self.tmp) / out
        for key, value in {"journal": False, "resume": False, **flags}.items():
            setattr(args, key, value)
        return args

    def fake_run(self, cmd, **kwargs):
        run_dir = Path(cmd[cmd.index("--out-dir") + 1])
        target = Path(cmd[cmd.index("--receptor") + 1]).parent.name
        seed = int(cmd[cmd.index("--seed") + 1])
        self.docked.append((target, seed))
        run_dir.mkdir()
        if seed == 2:
            return mock.Mock(returncode=1)
        (run_dir / "poses.pdbqt").write_text(f"poses {target} {seed}")
        (run_dir / "manifest.json").write_text(self.payload)
        return mock.Mock(returncode=0)

    def run_bench(self, args, symmetry=None, **patches):
        def evaluate(poses_path, *a, symmetry_method=RUN.MEASURED_SYMMETRY_METHOD, **k):
            return measured(poses_path, None if args.skip_pb else [copy.deepcopy(PB_POSE)], symmetry_method)

        outcome = ({"side_effect": symmetry} if symmetry is not None
                   else {"return_value": ([(0,)], RUN.MEASURED_SYMMETRY_METHOD)})
        with mock.patch.object(RUN, "_load_target_geometry", self._fake_geometry), \
                mock.patch.object(RUN.rep, "rdkit_symmetry_permutations", **outcome), \
                mock.patch.object(RUN, "_evaluate_run_result", evaluate), \
                mock.patch.object(RUN.subprocess, "run", self.fake_run):
            with contextlib_ExitStack(patches) as _:
                return RUN.run_benchmark(args)

    @staticmethod
    def _without_timing(value):
        """Wall-clock fields differ between any two real runs; everything else must match exactly."""
        if isinstance(value, dict):
            return {k: JournalTestCase._without_timing(v) for k, v in value.items()
                    if k not in ("wall_seconds", "wall_median_s", "wall_p90_s", "generated_utc", "records_sha256")}
        if isinstance(value, list):
            return [JournalTestCase._without_timing(v) for v in value]
        return value

    def records(self, out):
        with RUN.lzma.open(Path(self.tmp) / out / "runs.jsonl.xz", "rt") as stream:
            return [self._without_timing(json.loads(line)) for line in stream]

    def summary(self, out):
        return self._without_timing(json.loads((Path(self.tmp) / out / "summary.json").read_text()))

    def journal_path(self, out):
        return Path(self.tmp) / out / RJ.JOURNAL_NAME

    def baseline(self):
        """Uninterrupted run without journaling, for result-equivalence comparisons."""
        self.run_bench(self.args("plain"))
        calls, self.docked = list(self.docked), []
        return calls

    def assertSameResults(self, out):
        self.assertEqual(self.records(out), self.records("plain"))
        self.assertEqual(self.summary(out), self.summary("plain"))

    def crash_at(self, out, target, seed, *, where="start"):
        """Run with a journal and die at a precise point; return nothing."""
        original = RJ.RunJournal.append_start

        def die_before_attempt(journal, key):
            if key == (target, seed):
                raise Crash
            return original(journal, key)

        def die_after_start(journal, key):
            original(journal, key)
            if key == (target, seed):
                raise Crash

        patch = die_before_attempt if where == "start" else die_after_start
        with mock.patch.object(RJ.RunJournal, "append_start", patch), self.assertRaises(Crash):
            self.run_bench(self.args(out, journal=True))

    def rewrite(self, out, mutate):
        """Re-emit the journal after `mutate(frames)` with a valid checksum chain."""
        path = self.journal_path(out)
        frames, _ = RJ._scan(path.read_bytes())
        frames = mutate([{k: v for k, v in f.items() if k not in ("seq", "prev")} for f in frames])
        prev, lines = "", []
        for seq, frame in enumerate(frames):
            body = RJ.canonical({**frame, "seq": seq, "prev": prev})
            prev = hashlib.sha256(body).hexdigest()
            lines.append(prev.encode() + b" " + body + b"\n")
        path.write_bytes(b"".join(lines))


class contextlib_ExitStack:
    """Apply a dict of name -> replacement on the RUN module for one call."""

    def __init__(self, patches):
        self.patches = [mock.patch.object(RUN, name, value) for name, value in patches.items()]

    def __enter__(self):
        for p in self.patches:
            p.start()
        return self

    def __exit__(self, *exc):
        for p in reversed(self.patches):
            p.stop()


class TestJournalResume(JournalTestCase):
    def test_no_journal_default_is_unchanged_and_journal_run_matches_it(self):
        expected_calls = self.baseline()
        self.assertEqual(sorted(p.name for p in (Path(self.tmp) / "plain").iterdir()),
                         ["runs.jsonl.xz", "summary.json"])
        self.docked = []
        self.run_bench(self.args("j", journal=True))
        self.assertEqual(self.docked, expected_calls)
        self.assertSameResults("j")
        self.assertEqual(sorted(p.name for p in (Path(self.tmp) / "j").iterdir()),
                         [RJ.JOURNAL_NAME, "runs.jsonl.xz", "summary.json"])
        self.assertEqual(self.journal_path("j").stat().st_mode & 0o777, 0o600)

    def test_resume_after_crash_between_rows_reruns_nothing_known_and_matches_normal(self):
        self.baseline()
        self.crash_at("r", "0003_BBB", 2)  # clean death before attempt 0003_BBB/2 begins
        done = list(self.docked)
        self.assertEqual(done, [("0002_AAA", 1), ("0002_AAA", 2), ("0002_AAA", 3), ("0003_BBB", 1)])
        self.docked = []
        self.run_bench(self.args("r", resume=True))
        self.assertEqual(self.docked, [("0003_BBB", 2), ("0003_BBB", 3)])
        self.assertSameResults("r")
        records = self.records("r")
        self.assertEqual(len(records), 9)
        self.assertEqual(len({(r["target_id"], r["seed"]) for r in records}), 9)

    def test_resume_of_every_row_boundary_is_equivalent(self):
        self.baseline()
        for index, (target, seed) in enumerate([(t, s) for t in ("0002_AAA", "0003_BBB") for s in SEEDS]):
            with self.subTest(target=target, seed=seed):
                out = f"b{index}"
                self.docked = []
                self.crash_at(out, target, seed)
                self.run_bench(self.args(out, resume=True))
                self.assertSameResults(out)
                self.assertEqual(self.docked.count((target, seed)), 1)

    def test_valid_zero_replay_runs_nothing_and_starts_no_helper(self):
        real, started = RUN.PoseBustersWorker, []

        def spy(python, **kw):
            started.append(python)
            worker = real(None, **kw)
            if python is not None:
                worker.pb_version = "1"  # an enabled helper has always reported its version
            return worker

        def args(**flags):
            a = self.args("z", **flags)
            a.skip_pb, a.pb_python = False, Path("/nonexistent/pb-python")
            return a

        with mock.patch.object(RUN, "PoseBustersWorker", spy), \
                mock.patch.object(RJ.RunJournal, "append_final", side_effect=Crash), self.assertRaises(Crash):
            self.run_bench(args(journal=True))
        self.docked = []
        with mock.patch.object(RUN, "PoseBustersWorker", spy):
            self.run_bench(args(resume=True))
        self.assertEqual(self.docked, [])
        self.assertEqual(started, [Path("/nonexistent/pb-python"), None])
        self.assertEqual(len(self.records("z")), 9)

    def test_unresolved_started_attempt_is_rejected_without_any_rerun(self):
        self.crash_at("u", "0003_BBB", 1, where="after_start")
        self.docked = []
        with self.assertRaises(RJ.JournalError) as ctx:
            self.run_bench(self.args("u", resume=True))
        self.assertEqual(ctx.exception.reason, "unresolved_attempt")
        self.assertEqual(self.docked, [])
        self.assertFalse((Path(self.tmp) / "u" / "summary.json").exists())

    def test_crash_between_records_and_completion_marker_is_classified(self):
        self.baseline()
        real_link = RUN.os.link
        for name, victim in (("no-links", "runs.jsonl.xz"), ("records-only", "summary.json")):
            with self.subTest(case=name):
                def die(src, dst, victim=victim):
                    if Path(dst).name == victim:
                        raise Crash
                    return real_link(src, dst)

                with mock.patch.object(RUN.os, "link", die), self.assertRaises(Crash):
                    self.run_bench(self.args(name, journal=True))
                out = Path(self.tmp) / name
                self.assertEqual((out / "runs.jsonl.xz").exists(), name == "records-only")
                self.assertFalse((out / "summary.json").exists())
                self.docked = []
                self.run_bench(self.args(name, resume=True))
                self.assertEqual(self.docked, [])
                self.assertSameResults(name)
                self.assertEqual(json.loads((out / "summary.json").read_text())["records_sha256"],
                                 RUN._sha256(out / "runs.jsonl.xz"))

    def test_unprovable_publication_state_fails_closed(self):
        real_link = RUN.os.link

        def die(src, dst):
            if Path(dst).name == "summary.json":
                raise Crash
            return real_link(src, dst)

        with mock.patch.object(RUN.os, "link", die), self.assertRaises(Crash):
            self.run_bench(self.args("t", journal=True))
        records = Path(self.tmp) / "t" / "runs.jsonl.xz"
        good = records.read_bytes()
        # Foreign/tampered records are never adopted.
        records.unlink()
        with RUN.lzma.open(records, "wt") as stream:
            stream.write('{"tampered":true}\n')
        with self.assertRaises(RJ.JournalError) as ctx:
            self.run_bench(self.args("t", resume=True))
        self.assertEqual(ctx.exception.reason, "unproven_publication")
        records.write_bytes(b"not xz")
        with self.assertRaises(RJ.JournalError) as ctx:
            self.run_bench(self.args("t", resume=True))
        self.assertEqual(ctx.exception.reason, "unproven_publication")
        records.write_bytes(good)
        self.run_bench(self.args("t", resume=True))
        self.assertTrue((Path(self.tmp) / "t" / "summary.json").is_file())

    def test_records_without_a_final_marker_are_not_adopted(self):
        self.crash_at("f", "0003_BBB", 1)
        (Path(self.tmp) / "f" / "runs.jsonl.xz").write_bytes(b"foreign")
        with self.assertRaises(RJ.JournalError) as ctx:
            self.run_bench(self.args("f", resume=True))
        self.assertEqual(ctx.exception.reason, "unproven_publication")

    def test_no_clobber_and_no_resume_after_committed_summary(self):
        self.run_bench(self.args("c", journal=True))
        snapshot = {p.name: p.read_bytes() for p in (Path(self.tmp) / "c").iterdir()}
        self.docked = []
        for flags, error in (({"resume": True}, RJ.JournalError), ({"journal": True}, FileExistsError),
                             ({}, FileExistsError)):
            with self.subTest(flags=flags), self.assertRaises(error) as ctx:
                self.run_bench(self.args("c", **flags))
            if error is RJ.JournalError:
                self.assertEqual(ctx.exception.reason, "committed_summary")
        self.assertEqual({p.name: p.read_bytes() for p in (Path(self.tmp) / "c").iterdir()}, snapshot)
        self.assertEqual(self.docked, [])

    def test_existing_journal_is_never_overwritten_or_silently_resumed(self):
        self.crash_at("e", "0003_BBB", 1)
        snapshot = self.journal_path("e").read_bytes()
        for flags in ({"journal": True}, {}):
            with self.subTest(flags=flags), self.assertRaises(RJ.JournalError) as ctx:
                self.run_bench(self.args("e", **flags))
            self.assertEqual(ctx.exception.reason, "journal_exists")
        self.assertEqual(self.journal_path("e").read_bytes(), snapshot)
        with self.assertRaises(RJ.JournalError) as ctx:
            self.run_bench(self.args("absent", resume=True))
        self.assertEqual(ctx.exception.reason, "journal_missing")
        (Path(self.tmp) / "empty").mkdir()
        with self.assertRaises(RJ.JournalError) as ctx:
            self.run_bench(self.args("empty", resume=True))
        self.assertEqual(ctx.exception.reason, "journal_missing")

    def test_concurrent_writer_is_refused_and_lock_is_released_afterwards(self):
        self.crash_at("l", "0003_BBB", 1)
        args = self.args("l", resume=True)
        plan = [(t, s) for t in ("0001_PRP", "0002_AAA", "0003_BBB") for s in SEEDS]
        holder = RJ._scan(self.journal_path("l").read_bytes())[0][0]["identity"]
        journal, _ = RJ.RunJournal.reopen(self.journal_path("l"), holder, plan)
        try:
            self.docked = []
            with self.assertRaises(RJ.JournalError) as ctx:
                self.run_bench(args)
            self.assertEqual(ctx.exception.reason, "locked")
            self.assertEqual(self.docked, [])
            code = ("import sys; sys.path.insert(0, %r); "
                    "import run_posebusters_v2 as R; R.main()" % str(base.POSEBUSTERS_DIR))
            proc = subprocess.run(
                [sys.executable, "-c", code, "--manifest", str(args.manifest), "--ferrumdock", str(args.ferrumdock),
                 "--out-dir", str(args.out_dir), "--smoke", "--skip-pb", "--backend", "cpu", "--resume",
                 "--seeds", *map(str, SEEDS)],
                capture_output=True, text=True, timeout=120)
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("locked", proc.stderr)
        finally:
            journal.close()
        self.run_bench(args)
        self.assertTrue((Path(self.tmp) / "l" / "summary.json").is_file())


class TestJournalIntegrity(JournalTestCase):
    def interrupted(self, out="i"):
        self.crash_at(out, "0003_BBB", 2)
        self.docked = []
        return self.journal_path(out)

    def resume_reason(self, out="i", **flags):
        with self.assertRaises(RJ.JournalError) as ctx:
            self.run_bench(self.args(out, resume=True, **flags))
        self.assertEqual(self.docked, [], "known or unknown work must not be rerun")
        return ctx.exception.reason

    def test_torn_final_frame_is_dropped_only_when_checked(self):
        self.baseline()
        for n, tail in enumerate((b"", b"3f", b"0" * 64 + b' {"kind":"row","ke', b"0" * 64 + b" ")):
            with self.subTest(tail=tail):
                out = f"torn{n}"
                path = self.interrupted(out)
                path.write_bytes(path.read_bytes() + tail)
                self.run_bench(self.args(out, resume=True))
                self.assertSameResults(out)
                self.docked = []
        path = self.interrupted("torn")
        committed = path.read_bytes()
        for tail in (b"\x00\xff", b"x" * 65, b"UPPER"):
            with self.subTest(garbage=tail):
                path.write_bytes(committed + tail)
                self.assertEqual(self.resume_reason("torn"), "corrupt")
                self.assertEqual(path.read_bytes(), committed + tail)

    def test_torn_truncated_tail_is_removed_from_the_file(self):
        path = self.interrupted()
        committed = path.read_bytes()
        path.write_bytes(committed + b"abc")
        self.run_bench(self.args("i", resume=True))
        self.assertTrue(path.read_bytes().startswith(committed))
        self.assertNotIn(b"abc\n", path.read_bytes())

    def test_checksum_chain_and_sequence_corruption_is_typed(self):
        path = self.interrupted()
        good = path.read_bytes()
        lines = good.split(b"\n")[:-1]
        cases = {
            "flipped byte": b"\n".join(lines[:3] + [lines[3][:-3] + b"xx" + lines[3][-1:]] + lines[4:]) + b"\n",
            "deleted middle frame": b"\n".join(lines[:3] + lines[4:]) + b"\n",
            "reordered frames": b"\n".join(lines[:3] + [lines[4], lines[3]] + lines[5:]) + b"\n",
            "dropped header": b"\n".join(lines[1:]) + b"\n",
            "empty file": b"",
        }
        for name, data in cases.items():
            with self.subTest(name):
                path.write_bytes(data)
                self.assertEqual(self.resume_reason(), "corrupt")
                self.assertEqual(path.read_bytes(), data)

    def test_duplicate_foreign_and_out_of_order_rows_are_typed(self):
        path = self.interrupted()
        original = path.read_bytes()

        def row_indexes(frames):
            return [i for i, f in enumerate(frames) if f["kind"] == "row"]

        def duplicate(frames):
            i = row_indexes(frames)[-1]
            frames.insert(i + 1, copy.deepcopy(frames[i]))
            return frames

        def foreign_key(frames):
            frames[row_indexes(frames)[-1]]["key"][0] = "9999_XXX"
            return frames

        def foreign_row_body(frames):
            frames[row_indexes(frames)[-1]]["row"]["target_id"] = "9999_XXX"
            return frames

        def edited_identity_field(frames):
            frames[row_indexes(frames)[1]]["row"]["optimizer"] = "other"
            return frames

        def swapped(frames):
            a, b = row_indexes(frames)[:2]
            frames[a]["key"], frames[b]["key"] = frames[b]["key"], frames[a]["key"]
            frames[a]["row"], frames[b]["row"] = frames[b]["row"], frames[a]["row"]
            return frames

        def gap(frames):
            del frames[row_indexes(frames)[0]]
            return frames

        def extra_start(frames):
            frames.append({"kind": "start", "key": ["0003_BBB", 2]})
            frames.append({"kind": "start", "key": ["0003_BBB", 2]})
            return frames

        def nonterminal(frames):
            frames[row_indexes(frames)[-1]]["row"]["status"] = "running"
            return frames

        def forged_final(frames):
            frames.append({"kind": "final", "rows": 9})
            return frames

        expected = {
            duplicate: "duplicate_row", foreign_key: "foreign_row", foreign_row_body: "foreign_row",
            edited_identity_field: "foreign_row", swapped: "non_prefix_row", gap: "non_prefix_row",
            extra_start: "unresolved_attempt", nonterminal: "foreign_row", forged_final: "corrupt",
        }
        for mutate, reason in expected.items():
            with self.subTest(mutation=mutate.__name__):
                path.write_bytes(original)
                self.rewrite("i", mutate)
                rewritten = path.read_bytes()
                self.assertEqual(self.resume_reason(), reason)
                self.assertEqual(path.read_bytes(), rewritten)
                self.assertFalse((Path(self.tmp) / "i" / "summary.json").exists())

    def test_identity_mismatch_names_fields_and_blocks_every_frozen_input(self):
        self.interrupted()
        changes = {
            "optimizer": lambda a: setattr(a, "optimizer", "opt01"),
            "backend": lambda a: setattr(a, "backend", "cuda"),
            "scoring": lambda a: setattr(a, "scoring", "vinardo"),
            "seeds": lambda a: setattr(a, "seeds", [1, 3, 2]),
            "num_modes": lambda a: setattr(a, "num_modes", 8),
            "requested_mc_steps": lambda a: setattr(a, "mc_steps", 7),
            "timeout_s": lambda a: setattr(a, "timeout_s", 6),
            "binary": lambda a: a.ferrumdock.write_bytes(b"different executable"),
            "manifest": lambda a: None,
        }
        for name, change in changes.items():
            with self.subTest(name):
                args = self.args("i", resume=True)
                change(args)
                if name == "manifest":
                    doc = json.loads(args.manifest.read_text())
                    doc["prep_arm"] = "other"
                    args.manifest.write_text(json.dumps(doc))
                try:
                    with self.assertRaises(RJ.JournalError) as ctx:
                        self.run_bench(args)
                    self.assertEqual(ctx.exception.reason, "identity_mismatch")
                    self.assertEqual(self.docked, [])
                finally:
                    # Restore shared fixtures for the next case.
                    args.ferrumdock.write_bytes(b"synthetic executable")
                    doc = json.loads(args.manifest.read_text())
                    doc.pop("prep_arm", None)
                    args.manifest.write_text(json.dumps(doc))
        with self.assertRaises(RJ.JournalError) as ctx:
            a = self.args("i", resume=True)
            a.optimizer = "opt01"
            self.run_bench(a)
        self.assertIn("optimizer", str(ctx.exception))

    def test_changed_prepared_inputs_for_a_partial_target_are_rejected(self):
        self.interrupted()
        Path(self.targets[2]["target_dir"], "ref.sdf").write_text("edited reference")
        self.assertEqual(self.resume_reason(), "identity_mismatch")

class TestJournalBounds(JournalTestCase):
    def interrupted(self, out="i"):
        self.crash_at(out, "0003_BBB", 2)
        self.docked = []
        return self.journal_path(out)

    def resume_reason(self, out="i"):
        with self.assertRaises(RJ.JournalError) as ctx:
            self.run_bench(self.args(out, resume=True))
        self.assertEqual(self.docked, [])
        return ctx.exception.reason

    @staticmethod
    def line(body: bytes) -> bytes:
        return hashlib.sha256(body).hexdigest().encode() + b" " + body + b"\n"

    def test_oversized_frame_or_file_is_rejected_before_decoding(self):
        path = self.interrupted()
        good = path.read_bytes()
        for name, extra, reason in (
                ("huge terminated line", b"0" * (RJ.MAX_FRAME_BYTES + 1) + b"\n", "too_large"),
                ("huge unterminated tail", b"0" * (RJ.MAX_FRAME_BYTES + 1), "corrupt")):
            with self.subTest(name):
                path.write_bytes(good + extra)
                self.assertEqual(self.resume_reason(), reason)
                with mock.patch.object(RJ.json, "loads", side_effect=AssertionError("decoded")):
                    with self.assertRaises(RJ.JournalError) as ctx:
                        RJ._scan(extra)
                self.assertEqual(ctx.exception.reason, reason)
        with mock.patch.object(RJ, "MAX_JOURNAL_BYTES", len(good) - 1):
            path.write_bytes(good)
            self.assertEqual(self.resume_reason(), "too_large")

    def test_frame_count_beyond_the_planned_rows_is_rejected(self):
        path = self.interrupted()
        self.assertEqual(RJ.limits(9)[0], 30)
        frames, _ = RJ._scan(path.read_bytes())
        self.assertLessEqual(len(frames), RJ.limits(9)[0])
        filler = [{"kind": "restart"}] * (RJ.limits(9)[0] + 1)
        self.rewrite("i", lambda fs: fs[:2] + filler)
        self.assertEqual(self.resume_reason(), "too_large")

    def test_writer_enforces_the_same_caps(self):
        out = Path(self.tmp) / "w"
        out.mkdir()
        plan = [("a", 1)]
        with RJ.RunJournal.create(out / "j", {"x": 1}, plan) as journal:
            with self.assertRaises(RJ.JournalError) as ctx:
                journal.append_row(("a", 1), {"blob": "x" * RJ.MAX_FRAME_BYTES})
            self.assertEqual(ctx.exception.reason, "too_large")
            with self.assertRaises(RJ.JournalError):  # a failed append stops the run
                journal.append_restart()
        out2 = Path(self.tmp) / "w2"
        out2.mkdir()
        with RJ.RunJournal.create(out2 / "j", {"x": 1}, plan) as journal:
            for _ in range(RJ.limits(1)[0] - 1):
                journal.append_restart()
            with self.assertRaises(RJ.JournalError) as ctx:
                journal.append_restart()
            self.assertEqual(ctx.exception.reason, "too_large")

    def test_malformed_json_and_field_types_are_typed_not_crashes(self):
        path = self.interrupted()
        good = path.read_bytes()
        frames, _ = RJ._scan(good)
        head = good.split(b"\n")[0] + b"\n"
        prev = hashlib.sha256(head.split(b" ", 1)[1][:-1]).hexdigest()
        for name, body in (
                ("NaN", b'{"kind":"pb","prev":"%s","seq":1,"version":NaN}' % prev.encode()),
                ("deep", b'{"kind":"pb","prev":"%s","seq":1,"version":%s%s}' % (
                    prev.encode(), b"[" * 200000, b"]" * 200000))):
            with self.subTest(name):
                path.write_bytes(head + self.line(body))
                self.assertEqual(self.resume_reason(), "corrupt")

        def row_index(fs):
            return [i for i, f in enumerate(fs) if f["kind"] == "row"][0]

        def status_list(fs):
            fs[row_index(fs)]["row"]["status"] = ["completed"]
            return fs

        def seed_bool(fs):
            fs[row_index(fs)]["row"]["seed"] = True
            return fs

        def no_version(fs):
            del fs[1]["version"]
            return fs

        def bad_planned_rows(fs):
            fs[0]["planned_rows"] = 1
            return fs

        for name, mutate, reason in (("status type", status_list, "foreign_row"),
                                     ("seed type", seed_bool, "foreign_row"),
                                     ("missing pb version", no_version, "corrupt"),
                                     ("planned rows", bad_planned_rows, "corrupt")):
            with self.subTest(name):
                path.write_bytes(good)
                self.rewrite("i", mutate)
                self.assertEqual(self.resume_reason(), reason)

    def test_decompression_bomb_records_are_rejected_without_expansion(self):
        self.run_bench(self.args("b", journal=True))
        out = Path(self.tmp) / "b"
        (out / "summary.json").unlink()
        records = out / "runs.jsonl.xz"
        good = records.read_bytes()
        expected = RUN.lzma.decompress(good)
        for name, payload in (("bomb", RUN.lzma.compress(b"\0" * (1 << 28))),
                              ("trailing data", good + b"\0"),
                              ("short", RUN.lzma.compress(expected[:-1]))):
            with self.subTest(name):
                records.write_bytes(payload)
                with self.assertRaises(RJ.JournalError) as ctx:
                    self.run_bench(self.args("b", resume=True))
                self.assertEqual(ctx.exception.reason, "unproven_publication")
        records.write_bytes(good)
        self.run_bench(self.args("b", resume=True))
        self.assertTrue((out / "summary.json").is_file())

    def test_publication_is_fsynced_in_durable_order(self):
        events = []
        real_fsync, real_link = RUN.os.fsync, RUN.os.link
        names = {}

        def fsync(fd):
            try:
                names[fd] = RUN.os.readlink(f"/proc/self/fd/{fd}")
            except OSError:
                pass
            events.append(("fsync", Path(names.get(fd, "?")).name))
            return real_fsync(fd)

        def link(src, dst):
            events.append(("link", Path(dst).name))
            return real_link(src, dst)

        with mock.patch.object(RUN.os, "fsync", fsync), mock.patch.object(RUN.os, "link", link):
            self.run_bench(self.args("d", journal=True))
        out = Path(self.tmp).joinpath("d").name
        final = max(i for i, e in enumerate(events) if e == ("fsync", RJ.JOURNAL_NAME))
        rec, summ = events.index(("link", "runs.jsonl.xz")), events.index(("link", "summary.json"))
        self.assertLess(final, rec)
        self.assertIn(("fsync", "runs.jsonl.xz"), events[:rec])
        self.assertIn(("fsync", out), events[rec:summ])
        self.assertIn(("fsync", "summary.json"), events[:summ])
        self.assertEqual(events[-1], ("fsync", out))


class TestJournalRecoveryContinuity(JournalTestCase):
    """The one helper restart per logical run survives --resume (synthetic helper only)."""

    PB = Path("/nonexistent/separate-pb-python")

    def setUp(self):
        super().setUp()
        self.spawned = []  # pb_python of every helper construction
        self.on_spawn = None
        self.transport = set()  # (target, seed) whose evaluation loses the helper transport
        self.reported = set()  # (target, seed) whose evaluation fails inside a healthy helper
        self.versions = {}  # 1-based spawn index -> reported version of an enabled helper (default "1")
        self.closed = []  # spawn index of every helper close

    def pb_args(self, out, **flags):
        args = self.args(out, **flags)
        args.skip_pb, args.pb_python = False, self.PB
        return args

    def worker(self, python, **kw):
        self.spawned.append(python)
        index = len(self.spawned)
        if self.on_spawn is not None:
            self.on_spawn(index)

        def bust(poses, graph, sdf):
            if python is None:
                return None
            _, target, seed = poses.read_text().split()
            if (target, int(seed)) in self.transport:
                raise RUN.PoseBustersTransportError("dead helper")
            if (target, int(seed)) in self.reported:
                raise RuntimeError("helper-reported evaluation error")
            return None

        return types.SimpleNamespace(pb_version=None if python is None else self.versions.get(index, "1"),
                                     bust=bust, close=lambda: self.closed.append(index))

    @staticmethod
    def evaluate(poses_path, template, heavy, reference, perms, graph, worker, sdf, **kw):
        worker.bust(poses_path, graph, sdf)  # fault injection only; an enabled helper yields frames
        return measured(poses_path, [copy.deepcopy(PB_POSE)])

    def run_pb(self, args):
        return self.run_bench(args, PoseBustersWorker=self.worker, _evaluate_run_result=self.evaluate)

    def pb_baseline(self):
        """Uninterrupted unjournaled run with the same helper faults."""
        self.run_pb(self.pb_args("plain"))
        calls, self.docked, self.spawned, self.closed = list(self.docked), [], [], []
        return calls

    def frames(self, out):
        return RJ._scan(self.journal_path(out).read_bytes())[0]

    def restart_frames(self, out):
        return sum(f["kind"] == "restart" for f in self.frames(out))

    def crash_journaled(self, out, name, die):
        """Journaled PB run killed by `die` (patched over RunJournal.<name>)."""
        with mock.patch.object(RJ.RunJournal, name, die), self.assertRaises(Crash):
            self.run_pb(self.pb_args(out, journal=True))

    def crash_before_start(self, out, key):
        original = RJ.RunJournal.append_start

        def die(journal, k):
            if k == key:
                raise Crash
            return original(journal, k)

        self.crash_journaled(out, "append_start", die)

    def test_recovery_continuity_exhausted_allowance_refuses_before_further_dispatch(self):
        # Transport faults at 0002/1 (restarted before 0002/2) and 0002/3 spend the allowance:
        # the uninterrupted run aborts without a summary before the 0003/1 attempt.
        self.transport = {("0002_AAA", 1), ("0002_AAA", 3)}
        with self.assertRaisesRegex(RuntimeError, "recovery exhausted"):
            self.run_pb(self.pb_args("x", journal=True))
        self.assertEqual(self.docked, [("0002_AAA", 1), ("0002_AAA", 2), ("0002_AAA", 3)])
        self.assertEqual(self.restart_frames("x"), 1)
        committed = self.journal_path("x").read_bytes()
        self.docked, self.spawned, self.transport = [], [], set()
        with self.assertRaisesRegex(RuntimeError, "recovery exhausted"):
            self.run_pb(self.pb_args("x", resume=True))
        self.assertEqual(self.docked, [])
        self.assertEqual(self.journal_path("x").read_bytes(), committed)  # no start, restart or row
        self.assertEqual(self.spawned, [self.PB])  # the resumed helper only; no second restart
        self.assertEqual(sorted(p.name for p in (Path(self.tmp) / "x").iterdir()), [RJ.JOURNAL_NAME])

    def test_recovery_continuity_uncounted_restart_is_counted_exactly_once_on_resume(self):
        self.transport = {("0002_AAA", 1)}
        expected_calls = self.pb_baseline()
        self.assertEqual(self.summary("plain")["posebusters_helper_restarts"], 1)
        self.assertEqual(self.records("plain")[3]["failure_reason"], RJ.HELPER_TRANSPORT_FAULT)

        def die_in_restart_spawn(index):
            if index == 2:
                raise Crash

        def die_in_restart_frame(journal):
            raise Crash

        for name in ("spawn", "frame"):  # death before the restart frame is durable
            with self.subTest(crash=name):
                out = "u" + name
                self.docked, self.spawned = [], []
                if name == "spawn":
                    self.on_spawn = die_in_restart_spawn
                    with self.assertRaises(Crash):
                        self.run_pb(self.pb_args(out, journal=True))
                    self.on_spawn = None
                else:
                    self.crash_journaled(out, "append_restart", die_in_restart_frame)
                first = list(self.docked)
                self.assertEqual(first, [("0002_AAA", 1)])
                self.assertEqual(self.restart_frames(out), 0)
                self.docked, self.spawned = [], []
                self.run_pb(self.pb_args(out, resume=True))
                self.assertEqual(first + self.docked, expected_calls)  # no seed is docked twice
                self.assertEqual(self.spawned, [self.PB, self.PB])  # resumed helper, then the one restart
                self.assertEqual(self.restart_frames(out), 1)
                self.assertSameResults(out)
                self.assertEqual(json.loads((Path(self.tmp) / out / "summary.json").read_text())
                                 ["posebusters_helper_restarts"], 1)

    def test_recovery_continuity_crash_after_restart_frame_does_not_recount(self):
        self.transport = {("0002_AAA", 1)}
        expected_calls = self.pb_baseline()
        self.crash_before_start("a", ("0002_AAA", 2))
        self.assertEqual(self.restart_frames("a"), 1)
        first, self.docked, self.spawned = list(self.docked), [], []
        self.run_pb(self.pb_args("a", resume=True))
        self.assertEqual(first + self.docked, expected_calls)
        self.assertEqual(self.spawned, [self.PB])
        self.assertEqual(self.restart_frames("a"), 1)
        self.assertSameResults("a")

    def test_recovery_continuity_nonobject_response_is_the_saved_transport_fault_across_resume(self):
        # The real PoseBustersWorker talks to an in-process fake helper over an OS pipe; no
        # interpreter starts. A valid JSON non-object reply must take the same restart path.
        self.transport = {("0002_AAA", 1)}
        real_worker, fixture_evaluate = RUN.PoseBustersWorker, self.evaluate
        helpers, requests, causes = [], [], []

        def worker(python, **kw):
            self.spawned.append(python)
            if self.on_spawn is not None:
                self.on_spawn(len(self.spawned))
            return real_worker(python, **kw)

        def popen(argv, **kw):
            self.assertEqual(argv[1:], [str(Path(RUN.__file__).resolve()), "--pb-worker"])
            read_fd, write_fd = RUN.os.pipe()
            proc = types.SimpleNamespace(killed=False, write_fd=write_fd, stderr=None,
                                         stdout=open(read_fd, "rb", buffering=0))

            def reply(obj):
                RUN.os.write(proc.write_fd, (json.dumps(obj) + "\n").encode())

            def request(text):
                _, target, seed = Path(json.loads(text)["poses_pdbqt"]).read_text().split()
                key = (target, int(seed))
                requests.append(key)
                reply([] if key in self.transport else {"ok": True, "rows": []})

            def release(*a, **k):
                if proc.write_fd is not None:
                    RUN.os.close(proc.write_fd)
                    proc.write_fd = None
                return 0

            proc.stdin = types.SimpleNamespace(write=request, flush=lambda: None, close=release)
            proc.kill, proc.wait = lambda: (setattr(proc, "killed", True), release()), release
            helpers.append(proc)
            reply({"posebusters_version": "1"})
            return proc

        def evaluate(*a, **kw):
            try:
                return fixture_evaluate(*a, **kw)
            except RUN.PoseBustersTransportError as exc:
                causes.append(exc.__cause__)
                raise

        def leg():
            """Requests, parser causes and fake helpers seen since the previous leg."""
            got = (list(requests), list(causes), list(helpers))
            del requests[:], causes[:], helpers[:]
            return got

        self.worker, self.evaluate = worker, evaluate
        evaluated = [("0002_AAA", 1), ("0002_AAA", 3), ("0003_BBB", 1), ("0003_BBB", 3)]
        with mock.patch.object(RUN.subprocess, "Popen", popen):
            expected_calls = self.pb_baseline()
            sent, failed, procs = leg()
            self.assertEqual(sent, evaluated)
            self.assertEqual([(type(c), str(c)) for c in failed],
                             [(ValueError, "malformed PoseBusters worker response")])
            self.assertEqual([p.killed for p in procs], [True, False])
            self.assertEqual(self.records("plain")[3]["status"], "eval_failed")
            self.assertEqual(self.records("plain")[3]["failure_reason"], RJ.HELPER_TRANSPORT_FAULT)
            self.assertEqual(self.summary("plain")["posebusters_helper_restarts"], 1)

            def die_in_restart_frame(journal):
                raise Crash

            for out, restarts_before, resumed_spawns in (("n_uncounted", 0, [self.PB, self.PB]),
                                                         ("n_counted", 1, [self.PB])):
                with self.subTest(out=out):
                    self.docked, self.spawned = [], []
                    if restarts_before == 0:
                        self.crash_journaled(out, "append_restart", die_in_restart_frame)
                    else:
                        self.crash_before_start(out, ("0002_AAA", 2))
                    first = list(self.docked)
                    sent, failed, procs = leg()
                    self.assertEqual((first, sent), ([("0002_AAA", 1)], [("0002_AAA", 1)]))
                    self.assertEqual([type(c) for c in failed], [ValueError])
                    self.assertTrue(procs[0].killed)
                    self.assertEqual(self.restart_frames(out), restarts_before)
                    self.docked, self.spawned = [], []
                    self.run_pb(self.pb_args(out, resume=True))
                    resent, failed, _ = leg()
                    self.assertEqual(first + self.docked, expected_calls)  # no attempt is dispatched twice
                    self.assertEqual(sent + resent, evaluated)  # 0002/1 is never re-sent to a helper
                    self.assertEqual(failed, [])
                    self.assertEqual(self.spawned, resumed_spawns)
                    self.assertEqual(self.restart_frames(out), 1)
                    self.assertSameResults(out)
                    self.assertEqual(self.summary(out)["posebusters_helper_restarts"], 1)

    def test_recovery_continuity_helper_reported_error_is_not_a_transport_fault(self):
        self.reported = {("0002_AAA", 1)}
        expected_calls = self.pb_baseline()
        self.assertEqual(self.records("plain")[3]["failure_reason"], "result evaluation: RuntimeError")
        self.crash_before_start("h", ("0003_BBB", 1))
        first, self.docked, self.spawned = list(self.docked), [], []
        self.run_pb(self.pb_args("h", resume=True))
        self.assertEqual(first + self.docked, expected_calls)
        self.assertEqual(self.spawned, [self.PB])
        self.assertEqual(self.restart_frames("h"), 0)
        self.assertSameResults("h")
        self.assertEqual(self.summary("h")["posebusters_helper_restarts"], 0)

    def test_recovery_continuity_complete_journal_with_restart_replays_zero_and_starts_no_helper(self):
        self.transport = {("0002_AAA", 1)}
        self.pb_baseline()
        with mock.patch.object(RJ.RunJournal, "append_final", side_effect=Crash), self.assertRaises(Crash):
            self.run_pb(self.pb_args("z", journal=True))
        self.docked, self.spawned = [], []
        self.run_pb(self.pb_args("z", resume=True))
        self.assertEqual(self.docked, [])
        self.assertEqual(self.spawned, [None])
        self.assertSameResults("z")
        self.assertEqual(self.summary("z")["posebusters_helper_restarts"], 1)

    def test_recovery_continuity_finished_journal_ending_on_a_spent_allowance_is_accepted(self):
        # The last evaluation loses the helper after the one restart was used; no prepared attempt
        # follows, so the uninterrupted run publishes and so must every resume.
        self.transport = {("0002_AAA", 1), ("0003_BBB", 3)}
        self.pb_baseline()
        self.assertEqual(self.summary("plain")["posebusters_helper_restarts"], 1)
        real_link = RUN.os.link

        def die_at_records_link(src, dst):
            if Path(dst).name == "runs.jsonl.xz":
                raise Crash
            return real_link(src, dst)

        for out, crash in (("complete", mock.patch.object(RJ.RunJournal, "append_final", side_effect=Crash)),
                           ("final", mock.patch.object(RUN.os, "link", die_at_records_link))):
            with self.subTest(crash=out):
                with crash, self.assertRaises(Crash):
                    self.run_pb(self.pb_args(out, journal=True))
                self.docked, self.spawned = [], []
                self.run_pb(self.pb_args(out, resume=True))
                self.assertEqual(self.docked, [])
                self.assertEqual(self.spawned, [None] if out == "complete" else [])
                self.assertEqual(self.restart_frames(out), 1)
                self.assertSameResults(out)
                self.assertEqual(self.summary(out)["posebusters_helper_restarts"], 1)

    def resume_refused(self, out):
        with self.assertRaises(RJ.JournalError) as ctx:
            self.run_pb(self.pb_args(out, resume=True))
        self.assertEqual(self.docked, [], "known or unknown work must not be rerun")
        self.assertEqual(self.spawned, [], "a refused replay starts no helper")
        self.assertFalse((Path(self.tmp) / out / "summary.json").exists())
        return ctx.exception

    def test_recovery_continuity_malformed_restart_order_is_corrupt(self):
        self.transport = {("0002_AAA", 1)}
        self.crash_before_start("m", ("0003_BBB", 2))
        self.docked, self.spawned = [], []
        original = self.journal_path("m").read_bytes()

        def at(frames, kind, key=None):
            return next(i for i, f in enumerate(frames)
                        if f["kind"] == kind and (key is None or f.get("key") == list(key)))

        def restart_inside_start(fs):
            fs.insert(at(fs, "start", ("0002_AAA", 1)) + 1, {"kind": "restart"})
            return fs

        def deleted_restart(fs):
            del fs[at(fs, "restart")]
            return fs

        def fabricated_restart(fs):
            fs.insert(at(fs, "start", ("0002_AAA", 1)), {"kind": "restart"})
            return fs

        def relabeled_as_helper_reported(fs):
            fs[at(fs, "row", ("0002_AAA", 1))]["row"]["failure_reason"] = "result evaluation: RuntimeError"
            return fs

        def second_restart(fs):
            row = fs[at(fs, "row", ("0002_AAA", 3))]["row"]
            row.update(status="eval_failed", failure_reason=RJ.HELPER_TRANSPORT_FAULT)
            fs.insert(at(fs, "start", ("0003_BBB", 1)), {"kind": "restart"})
            return fs

        for mutate, rule in ((restart_inside_start, "inside the attempt"),
                             (deleted_restart, "after an unrecovered helper fault"),
                             (fabricated_restart, "without a preceding transport fault"),
                             (relabeled_as_helper_reported, "without a preceding transport fault"),
                             (second_restart, "more helper restarts than the run permits")):
            with self.subTest(mutation=mutate.__name__):
                self.journal_path("m").write_bytes(original)
                self.rewrite("m", mutate)
                rewritten = self.journal_path("m").read_bytes()
                error = self.resume_refused("m")
                self.assertEqual(error.reason, "corrupt")
                self.assertIn(rule, str(error))
                self.assertEqual(self.journal_path("m").read_bytes(), rewritten)

    def test_recovery_continuity_final_marker_binds_the_replayed_restarts(self):
        self.transport = {("0002_AAA", 1)}
        real_link = RUN.os.link

        def die(src, dst):
            if Path(dst).name == "runs.jsonl.xz":
                raise Crash
            return real_link(src, dst)

        with mock.patch.object(RUN.os, "link", die), self.assertRaises(Crash):
            self.run_pb(self.pb_args("f", journal=True))
        self.docked, self.spawned = [], []
        original = self.journal_path("f").read_bytes()
        for field, value in (("posebusters_helper_restarts", True), ("posebusters_helper_restarts", 0),
                             ("posebusters_helper_restarts", 1.0), ("rows", 9.0)):
            with self.subTest(field=field, value=value):
                self.journal_path("f").write_bytes(original)
                self.rewrite("f", lambda fs: fs[:-1] + [{**fs[-1], field: value}])
                self.assertEqual(self.resume_refused("f").reason, "corrupt")
        self.journal_path("f").write_bytes(original)
        self.run_pb(self.pb_args("f", resume=True))
        self.assertEqual(self.summary("f")["posebusters_helper_restarts"], 1)

    def test_recovery_continuity_identity_and_static_row_types_are_strict(self):
        self.crash_before_start("t", ("0003_BBB", 2))
        self.docked, self.spawned = [], []
        original = self.journal_path("t").read_bytes()

        def header(fs):
            identity = {**fs[0]["identity"], "num_modes": 9.0}
            fs[0] = {**fs[0], "identity": identity, "policy_sha256": RJ.digest_of(identity)}
            return fs

        def row_field(name, value):
            def mutate(fs):
                next(f for f in fs if f["kind"] == "row" and f["key"] == ["0002_AAA", 1])["row"][name] = value
                return fs
            return mutate

        cases = (("header num_modes 9.0", header, "identity_mismatch"),
                 ("row exact_pdb_overlap 0", row_field("exact_pdb_overlap", 0), "foreign_row"),
                 ("row resident_mc 0", row_field("resident_mc", 0), "foreign_row"),
                 ("row prep hashes", row_field("prepared_sha256", {}), "foreign_row"))
        for name, mutate, reason in cases:
            with self.subTest(name):
                self.journal_path("t").write_bytes(original)
                self.rewrite("t", mutate)
                error = self.resume_refused("t")
                self.assertEqual(error.reason, reason)
                if reason == "identity_mismatch":
                    self.assertIn("num_modes", str(error))

    def test_recovery_continuity_identity_binds_imported_row_sources(self):
        self.crash_before_start("s", ("0003_BBB", 2))
        self.docked, self.spawned = [], []
        code = self.frames("s")[0]["identity"]["code_sha256"]
        sources = {Path(m.__file__).name: Path(m.__file__) for m in (RUN, RJ, RUN.ce, RUN.rep)}
        sources["freeze_sources.py"] = base.POSEBUSTERS_DIR / "freeze_sources.py"
        self.assertEqual(code, {name: hashlib.sha256(path.read_bytes()).hexdigest()
                                for name, path in sources.items()})
        for module in (RUN.ce, RUN.rep):
            with self.subTest(module=module.__name__):
                edited = Path(self.tmp) / "edited" / Path(module.__file__).name
                edited.parent.mkdir(exist_ok=True)
                edited.write_bytes(Path(module.__file__).read_bytes() + b"\n# edited\n")
                with mock.patch.object(module, "__file__", str(edited)):
                    error = self.resume_refused("s")
                self.assertEqual(error.reason, "identity_mismatch")
                self.assertIn("code_sha256", str(error))

    def test_recovery_continuity_staging_failure_releases_the_journal_lock(self):
        real = RUN.tempfile.TemporaryDirectory

        def failing(*a, **kw):
            if kw.get("prefix") == ".fd-pb-receipts-":
                raise OSError("synthetic staging failure")
            return real(*a, **kw)

        with mock.patch.object(RUN.tempfile, "TemporaryDirectory", failing), self.assertRaises(OSError):
            self.run_pb(self.pb_args("k", journal=True))
        self.assertEqual(self.docked, [])
        self.run_pb(self.pb_args("k", resume=True))  # same process: a leaked lock would be `locked`
        self.assertTrue((Path(self.tmp) / "k" / "summary.json").is_file())

    def test_recovery_continuity_adopted_records_digest_is_of_the_verified_bytes(self):
        real_link = RUN.os.link

        def die(src, dst):
            if Path(dst).name == "summary.json":
                raise Crash
            return real_link(src, dst)

        with mock.patch.object(RUN.os, "link", die), self.assertRaises(Crash):
            self.run_pb(self.pb_args("p", journal=True))
        records = Path(self.tmp) / "p" / "runs.jsonl.xz"
        rehashed = []
        real_sha = RUN._sha256

        def spy(path):
            rehashed.append(Path(path))
            return real_sha(path)

        self.docked, self.spawned = [], []
        with mock.patch.object(RUN, "_sha256", spy):
            summary = self.run_pb(self.pb_args("p", resume=True))
        self.assertNotIn(records, rehashed)
        self.assertEqual(summary["records_sha256"], hashlib.sha256(records.read_bytes()).hexdigest())
        self.assertEqual(self.docked, [])
        self.assertEqual(self.spawned, [])  # final-marker recovery starts no helper at all

    def assertRestartRejected(self, out, before=None):
        """A replacement helper whose version differs from the bound one ends the run before new work."""
        with self.assertRaises(RJ.JournalError) as ctx:
            self.run_pb(self.pb_args(out, resume=before is not None, journal=before is None))
        self.assertEqual(ctx.exception.reason, "identity_mismatch")
        self.assertIn("PoseBusters", str(ctx.exception))
        self.assertIn(2, self.closed, "the rejected replacement helper is closed")
        self.assertEqual(sorted(p.name for p in (Path(self.tmp) / out).iterdir()), [RJ.JOURNAL_NAME])
        frames = self.frames(out)
        if before is not None:
            self.assertEqual(self.journal_path(out).read_bytes(), before)  # no restart, start or row
        last = frames[-1]
        self.assertEqual((last["kind"], last["key"]), ("row", ["0002_AAA", 1]))
        self.assertEqual(last["row"]["failure_reason"], RJ.HELPER_TRANSPORT_FAULT)
        self.assertEqual(self.restart_frames(out), 0)  # the one restart allowance remains unspent
        self.assertEqual(sum(f["kind"] == "row" for f in frames), 4)  # three no-dock rows + the faulted seed

    def assertRecoversAfterRejection(self, out, expected_calls, first):
        self.docked, self.spawned, self.closed, self.versions = [], [], [], {}
        self.run_pb(self.pb_args(out, resume=True))  # same process: a leaked lock would be `locked`
        self.assertEqual(first + self.docked, expected_calls)  # no seed is docked twice
        self.assertEqual(self.spawned, [self.PB, self.PB])  # resumed helper, then the one restart
        self.assertEqual(self.restart_frames(out), 1)
        self.assertSameResults(out)
        summary = json.loads((Path(self.tmp) / out / "summary.json").read_text())
        self.assertEqual((summary["posebusters_version"], summary["posebusters_helper_restarts"]), ("1", 1))

    def test_restart_identity_fresh_run_rejects_changed_or_missing_replacement_version(self):
        self.transport = {("0002_AAA", 1)}
        expected_calls = self.pb_baseline()
        for name, version in (("changed", "2"), ("missing", None)):
            with self.subTest(replacement=name):
                out = "f" + name
                self.docked, self.spawned, self.closed = [], [], []
                self.versions = {2: version}
                self.assertRestartRejected(out)
                self.assertEqual(self.docked, [("0002_AAA", 1)])  # no engine call after the fault
                self.assertEqual(self.spawned, [self.PB, self.PB])
                self.assertEqual([f["version"] for f in self.frames(out) if f["kind"] == "pb"], ["1"])
                self.assertRecoversAfterRejection(out, expected_calls, [("0002_AAA", 1)])

    def test_restart_identity_resumed_run_rejects_changed_or_missing_replacement_version(self):
        self.transport = {("0002_AAA", 1)}
        expected_calls = self.pb_baseline()

        def die_in_restart_spawn(index):
            if index == 2:
                raise Crash

        for name, version in (("changed", "2"), ("missing", None)):
            with self.subTest(replacement=name):
                out = "r" + name
                self.docked, self.spawned, self.closed, self.versions = [], [], [], {}
                self.on_spawn = die_in_restart_spawn
                with self.assertRaises(Crash):
                    self.run_pb(self.pb_args(out, journal=True))
                self.on_spawn = None
                first = list(self.docked)
                self.assertEqual(first, [("0002_AAA", 1)])
                committed = self.journal_path(out).read_bytes()
                self.docked, self.spawned, self.closed = [], [], []
                self.versions = {2: version}  # the resumed helper matches; its replacement does not
                self.assertRestartRejected(out, before=committed)
                self.assertEqual(self.docked, [])
                self.assertEqual(self.spawned, [self.PB, self.PB])
                self.assertRecoversAfterRejection(out, expected_calls, first)

    def test_restart_identity_matching_replacement_succeeds(self):
        self.transport = {("0002_AAA", 1)}
        expected_calls = self.pb_baseline()
        self.run_pb(self.pb_args("m", journal=True))
        self.assertEqual(self.docked, expected_calls)
        self.assertEqual(self.spawned, [self.PB, self.PB])
        self.assertEqual(self.closed, [1, 2])
        self.assertEqual(self.restart_frames("m"), 1)
        self.assertSameResults("m")
        self.assertEqual(self.summary("m")["posebusters_version"], "1")

    def test_restart_identity_unjournaled_replacement_is_unchanged(self):
        # Without a journal no version is bound, so the existing replacement behavior is retained.
        self.transport = {("0002_AAA", 1)}
        self.versions = {2: "2"}
        summary = self.run_pb(self.pb_args("u"))
        self.assertFalse(self.journal_path("u").exists())
        self.assertEqual(self.spawned, [self.PB, self.PB])
        self.assertEqual(self.closed, [1, 2])
        self.assertEqual(len(self.docked), 6)
        self.assertEqual((summary["posebusters_version"], summary["posebusters_helper_restarts"]), ("2", 1))


def pose_model(model, x):
    """One-atom pose that the real compare_engines.parse_poses and evaluate_pdbqt_poses accept."""
    return (f"MODEL {model}\nREMARK VINA RESULT:    -7.100      0.000      0.000\n"
            f"{'ATOM':<6}{1:>5} {'C1':<4}{'':14}{x:8.3f}{0.0:8.3f}{0.0:8.3f}{'':23}C\nENDMDL\n")


def pose_atoms(*atoms):
    """One pose of (serial, name, AD type, x, y) atoms in the record layout parse_atom reads."""
    lines = "".join(f"{'ATOM':<6}{serial:>5} {name:<4}{'':14}{x:8.3f}{y:8.3f}{0.0:8.3f}{'':23}{adtype}\n"
                    for serial, name, adtype, x, y in atoms)
    return f"MODEL 1\nREMARK VINA RESULT:    -7.100      0.000      0.000\n{lines}ENDMDL\n"


POSE_TEXT = pose_model(1, 0.5)
TWO_POSES = pose_model(1, 2.5) + pose_model(2, 0.2)
SOURCES = types.SimpleNamespace(PTX="ab" * 32)


class FakePoseBusters:
    """Just enough of PoseBusters(config='redock') for the real RUN._evaluate_pb_df."""

    config = {"modules": [{"function": "checks", "chosen_binary_test_output": ["sanity", "clash_free"]},
                          {"function": "rmsd", "chosen_binary_test_output": ["rmsd_le2"]}]}

    def __init__(self, poses, valid):
        self.poses, self.valid = poses, valid

    def bust(self, pred, ref, rec):
        checks = {"sanity": True, "clash_free": True if self.valid else None, "rmsd_le2": True}
        frame = types.SimpleNamespace(columns=list(checks))
        frame.iterrows = lambda: iter([(("pred", i), dict(checks)) for i in range(self.poses)])
        return frame


class TestJournalReplayIntegrity(JournalTestCase):
    """Persisted rows and frames are checked against their writers before resume mutates anything."""

    def interrupted(self, out):
        self.crash_at(out, "0003_BBB", 2)
        self.docked = []
        return self.journal_path(out)

    def refuse(self, out, reason, args=None, run=None):
        """Two reopen attempts give the same typed refusal: no work, truncation or file change."""
        path = self.journal_path(out)
        before = path.read_bytes()
        truncated, real = [], RJ.os.ftruncate

        def spy(fd, length):
            truncated.append(length)
            return real(fd, length)

        self.docked = []
        with mock.patch.object(RJ.os, "ftruncate", spy):
            for _ in range(2):
                with self.assertRaises(RJ.JournalError) as ctx:
                    (run or self.run_bench)(args() if args else self.args(out, resume=True))
                self.assertEqual(ctx.exception.reason, reason, str(ctx.exception))
        self.assertEqual(truncated, [])
        self.assertEqual(self.docked, [])
        self.assertEqual(path.read_bytes(), before)
        self.assertFalse((Path(self.tmp) / out / "summary.json").exists())
        return ctx.exception

    def restore(self, out, journal):
        """Reset one mutation case: the journal bytes, and no receipts from a wrongly accepted case."""
        for name in ("summary.json", "runs.jsonl.xz"):
            (Path(self.tmp) / out / name).unlink(missing_ok=True)
        self.journal_path(out).write_bytes(journal)

    def crash_after_row(self, out, key, run, args):
        original = RJ.RunJournal.append_row

        def die(journal, k, row):
            original(journal, k, row)
            if k == key:
                raise Crash

        with mock.patch.object(RJ.RunJournal, "append_row", die), self.assertRaises(Crash):
            run(args)

    @staticmethod
    def frame_bytes(frame):
        body = RJ.canonical(frame)
        return hashlib.sha256(body).hexdigest().encode() + b" " + body

    def test_replay_integrity_torn_tail_grammar_refuses_writer_impossible_bytes(self):
        self.baseline()
        path = self.interrupted("g")
        committed = path.read_bytes()
        frames, _ = RJ._scan(committed)
        nxt = {"kind": "start", "key": ["0003_BBB", 2], "seq": len(frames),
               "prev": committed.split(b"\n")[-2][:64].decode()}
        digest = b"0" * 64
        refused = {
            "short checksum then space": b"3f ",
            "short checksum then spaces": b"3f    ",
            "short checksum then object": b'abc {"kind"',
            "full checksum then two spaces": digest + b"  ",
            "full checksum then array": digest + b" [1,",
            "full checksum then string": digest + b' "kind',
            "missing colon": digest + b' {"kind"}',
            "bytes after the object": digest + b' {"a":1}}',
            "leading zero": digest + b' {"a":01',
            "control byte in a string": digest + b' {"a":"\x01',
            "escape the writer never emits": digest + b' {"a":"\\u00E9',
            "complete object with a bad checksum": digest + b' {"a":1}',
            "complete frame out of sequence": self.frame_bytes({**nxt, "seq": len(frames) + 1}),
            "complete frame off the chain": self.frame_bytes({**nxt, "prev": "0" * 64}),
        }
        for name, tail in refused.items():
            with self.subTest(name):
                path.write_bytes(committed + tail)
                self.refuse("g", "corrupt")
        # A complete frame without its newline was never committed: it is dropped, not replayed.
        path.write_bytes(committed + self.frame_bytes(nxt))
        self.docked = []
        self.run_bench(self.args("g", resume=True))
        self.assertEqual(self.docked, [("0003_BBB", 2), ("0003_BBB", 3)])
        self.assertSameResults("g")

    def test_replay_integrity_refusals_precede_truncation_and_new_work(self):
        self.baseline()
        path = self.interrupted("o")
        torn_tail = b"0" * 64 + b' {"kind":"st'
        committed = path.read_bytes()
        path.write_bytes(committed + torn_tail)
        torn = path.read_bytes()

        with self.subTest("invalid committed row value"):
            self.rewrite("o", lambda fs: [{**f, "row": {**f["row"], "wall_seconds": True}}
                                          if f.get("key") == ["0002_AAA", 1] and f["kind"] == "row" else f
                                          for f in fs])
            path.write_bytes(path.read_bytes() + torn_tail)
            self.assertIn("wall_seconds", str(self.refuse("o", "foreign_row")))
        path.write_bytes(torn)
        with self.subTest("changed inputs of the partly finished target"):
            ref = Path(self.targets[2]["target_dir"], "ref.sdf")
            original = ref.read_bytes()
            ref.write_text("edited reference")
            try:
                self.refuse("o", "identity_mismatch")
            finally:
                ref.write_bytes(original)
        with self.subTest("changed run identity"):
            def changed():
                args = self.args("o", resume=True)
                args.optimizer = "opt01"
                return args
            self.refuse("o", "identity_mismatch", args=changed)
        with self.subTest("summary published while the lock was awaited"):
            real_reopen = RJ.RunJournal.reopen
            summary = Path(self.tmp) / "o" / "summary.json"

            def reopen(journal_path, identity, plan):
                opened = real_reopen(journal_path, identity, plan)
                summary.write_text("{}")
                return opened

            with mock.patch.object(RJ.RunJournal, "reopen", reopen), \
                    self.assertRaises(RJ.JournalError) as ctx:
                self.run_bench(self.args("o", resume=True))
            self.assertEqual(ctx.exception.reason, "committed_summary")
            self.assertEqual(self.docked, [])
            self.assertEqual(path.read_bytes(), torn)
            summary.unlink()
        self.assertEqual(path.read_bytes(), torn)
        self.run_bench(self.args("o", resume=True))
        self.assertEqual(self.docked, [("0003_BBB", 2), ("0003_BBB", 3)])
        self.assertNotIn(torn_tail, self.journal_path("o").read_bytes())
        self.assertSameResults("o")

    def test_replay_integrity_reopen_defers_truncation_to_the_first_append(self):
        path = self.interrupted("d")
        committed = path.read_bytes()
        torn = committed + b"0" * 64 + b' {"kind":"st'
        path.write_bytes(torn)
        identity = RJ._scan(committed)[0][0]["identity"]
        plan = [(t["target_id"], s) for t in self.targets for s in SEEDS]
        journal, state = RJ.RunJournal.reopen(path, identity, plan)
        journal.close()
        self.assertEqual(len(state.rows), 4 + 3)
        self.assertEqual(path.read_bytes(), torn)
        journal, _ = RJ.RunJournal.reopen(path, identity, plan)
        with journal:
            journal.append_start(("0003_BBB", 2))
        data = path.read_bytes()
        frames, good = RJ._scan(data)
        self.assertTrue(data.startswith(committed))
        self.assertEqual(good, len(data))
        self.assertEqual(frames[-1]["key"], ["0003_BBB", 2])

    def test_replay_integrity_dynamic_row_values_are_strict_before_any_work(self):
        with mock.patch.object(RJ.RunJournal, "append_final", side_effect=Crash), self.assertRaises(Crash):
            self.run_bench(self.args("v", journal=True))
        original = self.journal_path("v").read_bytes()
        rows = {tuple(f["key"]): f["row"] for f in RJ._scan(original)[0] if f["kind"] == "row"}
        self.assertEqual([rows[("0002_AAA", s)]["status"] for s in SEEDS], ["completed", "dock_failed", "completed"])
        hashes = rows[("0002_AAA", 1)]["input_sha256"]
        delete = object()
        done, failed, prep = ("0002_AAA", 1), ("0002_AAA", 2), ("0001_PRP", 1)
        cases = (
            ("wall_seconds bool", done, {"wall_seconds": True}),
            ("wall_seconds int", done, {"wall_seconds": 1}),
            ("wall_seconds beyond float range", done, {"wall_seconds": 10 ** 400}),
            ("wall_seconds negative", done, {"wall_seconds": -1.0}),
            ("wall_seconds string", done, {"wall_seconds": "1.0"}),
            ("exit_code float", done, {"exit_code": 0.0}),
            ("exit_code bool", done, {"exit_code": False}),
            ("nonzero exit_code on a completed row", done, {"exit_code": 1}),
            ("top1_sym_rmsd bool", done, {"top1_sym_rmsd": True}),
            ("top1_sym_rmsd list", done, {"top1_sym_rmsd": [1.0]}),
            ("top1_direct_rmsd null", done, {"top1_direct_rmsd": None}),
            ("top1_pb_failed_checks string", done, {"top1_pb_failed_checks": "ab"}),
            ("top9_joint int", done, {"top9_joint": 1}),
            ("pb frame on a skip_pb run", done, {"pb_pose_checks": [PB_POSE], "top1_pb_valid": True,
                                                 "top1_pb_failed_checks": [], "top9_joint": True}),
            ("missing measured field", done, {"top1_pb_valid": delete}),
            ("symmetry_method differs from symmetry_status", done, {"symmetry_method": "other"}),
            ("search_seconds bool", done, {"search_seconds": True}),
            ("total_evaluations float", done, {"total_evaluations": 1234.0}),
            ("engine_schema unknown", done, {"engine_schema": "x"}),
            ("poses_sha256 malformed", done, {"poses_sha256": "x"}),
            ("failure_reason on a completed row", done, {"failure_reason": "x"}),
            ("unexpected field", done, {"tampered": 1}),
            ("input digest missing", done, {"input_sha256": {k: v for k, v in hashes.items() if k != "rec_pdb"}}),
            ("input digest differs from the declared one", done,
             {"input_sha256": {**hashes, "receptor.pdbqt": "0" * 64}}),
            ("unhashable engine_status", failed, {"engine_receipt": "valid", "engine_status": []}),
            ("unknown engine_receipt", failed, {"engine_receipt": "bogus"}),
            ("receipt metric without a receipt", failed, {"search_seconds": 1.0}),
            ("dock_failed with the timeout reason", failed, {"failure_reason": "dock execution: TimeoutExpired"}),
            ("dock_failed without failure_reason", failed, {"failure_reason": delete}),
            ("dock_failed without exit_code", failed, {"exit_code": delete}),
            ("prep_failed with input digests", prep, {"input_sha256": {"receptor.pdbqt": "0" * 64}}),
            ("prep_failed failure_reason", prep, {"failure_reason": "x"}),
            ("prep_failed wall time", prep, {"wall_seconds": 1.0}),
            ("seeds of one target disagree", done, {"symmetry_status": "unavailable_direct_only",
                                                    "symmetry_method": "unavailable_direct_only",
                                                    "top1_sym_rmsd": None, "top9_sym_rmsd": None}),
        )
        for name, key, changes in cases:
            def mutate(fs, key=key, changes=changes):
                for f in fs:
                    if f["kind"] == "row" and tuple(f["key"]) == key:
                        for field, value in changes.items():
                            if value is delete:
                                del f["row"][field]
                            else:
                                f["row"][field] = copy.deepcopy(value)
                return fs

            with self.subTest(name):
                self.restore("v", original)
                self.rewrite("v", mutate)
                self.refuse("v", "foreign_row")
        self.restore("v", original)
        self.run_bench(self.args("v", resume=True))
        self.assertEqual(self.docked, [])

    def test_replay_integrity_frame_fields_and_final_marker_are_typed(self):
        real_link = RUN.os.link

        def die(src, dst):
            if Path(dst).name == "runs.jsonl.xz":
                raise Crash
            return real_link(src, dst)

        with mock.patch.object(RUN.os, "link", die), self.assertRaises(Crash):
            self.run_bench(self.args("f", journal=True))
        path = self.journal_path("f")
        original = path.read_bytes()

        def kind(name, **changes):
            def mutate(fs):
                index = max(i for i, f in enumerate(fs) if f["kind"] == name)
                fs[index] = {**fs[index], **changes}
                return fs
            return mutate

        cases = {
            "final timestamp type": kind("final", generated_utc=5),
            "final timestamp format": kind("final", generated_utc="yesterday"),
            "final records digest": kind("final", records_content_sha256="x"),
            "final summary digest": kind("final", summary_body_sha256=None),
            "final extra field": kind("final", note="x"),
            "pb extra field": kind("pb", note="x"),
            "start extra field": kind("start", note="x"),
            "row extra field": kind("row", note="x"),
            "header extra field": kind("header", note="x"),
        }
        for name, mutate in cases.items():
            with self.subTest(name):
                path.write_bytes(original)
                self.rewrite("f", mutate)
                self.refuse("f", "corrupt")
        with self.subTest("torn bytes after the final marker"):
            path.write_bytes(original + b"0" * 64 + b' {"kind":"st')
            self.refuse("f", "corrupt")
        path.write_bytes(original)
        self.run_bench(self.args("f", resume=True))
        self.assertEqual(self.docked, [])
        self.assertTrue((Path(self.tmp) / "f" / "summary.json").is_file())

    def test_replay_integrity_identity_binds_published_names_and_selection(self):
        self.interrupted("n")
        renamed_manifest = Path(self.tmp) / "m-renamed.json"
        renamed_binary = Path(self.tmp) / "fd-renamed"

        def manifest():
            args = self.args("n", resume=True)
            renamed_manifest.write_bytes(args.manifest.read_bytes())
            args.manifest = renamed_manifest
            return args

        def binary():
            args = self.args("n", resume=True)
            renamed_binary.write_bytes(args.ferrumdock.read_bytes())
            args.ferrumdock = renamed_binary
            return args

        def selection():
            args = self.args("n", resume=True)
            args.max_targets = len(self.targets)  # selects the same rows, but is published
            return args

        for field, args in (("manifest_path", manifest), ("ferrumdock_bin", binary), ("max_targets", selection)):
            with self.subTest(field):
                error = self.refuse("n", "identity_mismatch", args=args)
                self.assertIn(field, str(error))
        self.run_bench(self.args("n", resume=True))
        self.assertEqual(self.docked, [("0003_BBB", 2), ("0003_BBB", 3)])

    def test_replay_integrity_partial_target_must_reproduce_its_input_outcome(self):
        def symmetry_failure(tdir, heavy, reference):
            if Path(tdir).name == "0002_AAA":
                raise ValueError("synthetic symmetry failure")
            return [(0,)], RUN.MEASURED_SYMMETRY_METHOD

        def unmeasured(tdir, heavy, reference):
            return [(0,)], "unavailable_direct_only"

        for out, first in (("x1", symmetry_failure), ("x2", unmeasured)):
            with self.subTest(first=first.__name__):
                self.docked = []
                self.crash_after_row(out, ("0002_AAA", 1),
                                     lambda a, first=first: self.run_bench(a, symmetry=first),
                                     self.args(out, journal=True))
                row = RJ._scan(self.journal_path(out).read_bytes())[0][-1]["row"]
                self.assertEqual(row["status"], "input_failed" if out == "x1" else "completed")
                self.assertEqual(len(row["input_sha256"]), 9)
                error = self.refuse(out, "identity_mismatch")
                self.assertIn("input validation differs", str(error))
                self.run_bench(self.args(out, resume=True), symmetry=first)
                self.assertTrue((Path(self.tmp) / out / "summary.json").is_file())

    # Every status and stored shape the runner writes, keyed by the target-id suffix.
    INPUT_FAILURES = {"IN0": 0, "IN2": 2, "IN5": 5, "IN7": 7, "IN9": 9}
    DOCK_SHAPES = {"TMO": "timeout", "OSE": "dock_failed", "ABS": "dock_failed", "INV": "dock_failed",
                   "VAL": "dock_failed", "VA4": "dock_failed", "ZER": "dock_failed", "EVP": "eval_failed",
                   "EVM": "eval_failed", "EVE": "eval_failed", "CMP": "completed", "CMU": "completed",
                   "CMV": "completed", "CA4": "completed", "CCU": "completed"}

    def zoo_targets(self):
        targets = [{"target_id": "0001_PRP", "pdb_id": "1", "ccd_id": "A", "prep_status": "prep_failed"},
                   {"target_id": "0002_MIS", "pdb_id": "2", "ccd_id": "B", "prep_status": "missing_source"}]
        for index, suffix in enumerate((*self.INPUT_FAILURES, *self.DOCK_SHAPES), 10):
            targets.append(self._prepared_target(self.tmp, f"00{index}_{suffix}"))
        by_suffix = {t["target_id"][-3:]: t for t in targets}
        del by_suffix["IN0"]["target_dir"]
        by_suffix["IN2"]["prepared_sha256"]["receptor.fdmol"] = "0" * 64
        Path(by_suffix["IN5"]["target_dir"], "ligand_graph_map.json").unlink()
        Path(by_suffix["IN7"]["target_dir"], "ref.sdf").unlink()
        return targets

    def zoo_dock(self, cmd, **kwargs):
        run_dir = Path(cmd[cmd.index("--out-dir") + 1])
        target = Path(cmd[cmd.index("--receptor") + 1]).parent.name
        self.docked.append((target, int(cmd[cmd.index("--seed") + 1])))
        shape = target[-3:]
        if shape == "TMO":
            raise subprocess.TimeoutExpired(cmd, 1)
        if shape == "OSE":
            raise FileNotFoundError("synthetic missing executable")
        run_dir.mkdir()
        no_pose = self.payload.replace('"status": "completed"', '"status": "no_valid_pose"').replace(
            '"exit_code": 0', '"exit_code": 1')
        ad4 = base.TestPoseBustersSources._ad4_payload(SOURCES, cuda=True)
        cuda = base.TestPoseBustersSources._dock_run_payload(SOURCES, cuda=True)
        poses = {"EVP": POSE_TEXT, "EVM": POSE_TEXT, "EVE": "garbage\n", "CMP": POSE_TEXT, "CMU": POSE_TEXT,
                 "CMV": TWO_POSES, "CA4": POSE_TEXT, "CCU": POSE_TEXT}
        manifests = {"INV": "not json", "VAL": no_pose, "ZER": self.payload, "EVM": "not json",
                     "EVE": self.payload, "CMP": self.payload, "CMU": self.payload, "CMV": self.payload,
                     "CA4": ad4, "CCU": cuda,
                     "VA4": ad4.replace('"status": "completed"', '"status": "no_valid_pose"')}
        if shape in poses:
            (run_dir / "poses.pdbqt").write_text(poses[shape])
        if shape in manifests:
            (run_dir / "manifest.json").write_text(manifests[shape])
        return mock.Mock(returncode=1 if shape in ("ABS", "INV", "VAL", "VA4") else 0)

    def run_zoo(self, args):
        real = RUN.PoseBustersWorker

        def bust(poses, graph, sdf):
            # Pose frames follow the evaluated poses; the CMV target's poses pass every check.
            fake = FakePoseBusters(len(RUN.ce.parse_poses(poses)), "_CMV_" in Path(poses).parts[-3])
            return RUN._evaluate_pb_df(fake, sdf, Path(graph["ref_sdf"]), Path(graph["rec_pdb"]))

        def worker(python, **kw):
            self.zoo_spawned.append(python)
            if python is None:
                return real(None, **kw)
            return types.SimpleNamespace(pb_version=self.zoo_pb_version, close=lambda: None, bust=bust)

        def geometry(tdir):
            return ({1: (("C1", "C"), (0.0, 0.0, 0.0))}, [1], {1: (0.0, 0.0, 0.0)},
                    {"ref_sdf": str(tdir / "ref.sdf"), "rec_pdb": str(tdir / "rec.pdb")})

        def symmetry(tdir, heavy, reference):
            shape = Path(tdir).name[-3:]
            if shape == "IN9":
                raise ValueError("synthetic symmetry failure")
            return [(0,)], "unavailable_direct_only" if shape == "CMU" else RUN.MEASURED_SYMMETRY_METHOD

        with mock.patch.object(RUN, "_load_target_geometry", geometry), \
                mock.patch.object(RUN.rep, "rdkit_symmetry_permutations", symmetry), \
                mock.patch.object(RUN.subprocess, "run", self.zoo_dock), \
                mock.patch.object(RUN, "PoseBustersWorker", worker):
            return RUN.run_benchmark(args)

    zoo_spawned: list = []
    zoo_pb_version = "1"  # what an enabled synthetic helper reports

    def test_replay_integrity_every_producer_shape_round_trips(self):
        self.zoo_spawned = []
        self.targets = self.zoo_targets()
        for skip_pb in (True, False):
            def args(out, **flags):
                a = self.args(f"{out}-{skip_pb}", **flags)
                a.seeds, a.skip_pb, a.pb_python = [1, 2], skip_pb, Path("/nonexistent/pb-python")
                return a

            with self.subTest(skip_pb=skip_pb):
                self.docked = []
                self.run_zoo(args("plain"))
                plain = f"plain-{skip_pb}"
                expected_calls, rows = list(self.docked), self.records(plain)
                by_target = {r["target_id"][-3:]: r for r in rows if r["seed"] == 1}
                self.assertEqual({k: len(by_target[k]["input_sha256"]) for k in self.INPUT_FAILURES},
                                 self.INPUT_FAILURES)
                self.assertTrue(all(by_target[k]["status"] == "input_failed" for k in self.INPUT_FAILURES))
                self.assertEqual({k: by_target[k]["status"] for k in self.DOCK_SHAPES}, self.DOCK_SHAPES)
                self.assertEqual([by_target[k]["engine_receipt"] for k in ("ABS", "INV", "VAL", "VA4", "ZER")],
                                 ["absent", "invalid", "valid", "valid", "valid"])
                self.assertEqual(by_target["ZER"]["exit_code"], 0)
                self.assertEqual((by_target["VA4"]["engine_exit_code"], by_target["VA4"]["joint_evaluations"],
                                  by_target["CA4"]["engine_schema"], by_target["CA4"]["search_label"]),
                                 (None, 321, RUN.AD4_DOCK_SCHEMA, "single-seed-host-mc"))
                self.assertEqual(by_target["CCU"]["ptx_sha256"], SOURCES.PTX)
                self.assertEqual((by_target["CMV"]["pose_count"], by_target["CMV"]["top9_joint"]),
                                 (2, None if skip_pb else True))
                self.assertEqual([len(set(by_target[k]) & {"poses_sha256", "run_manifest_sha256", "engine_schema"})
                                  for k in ("EVP", "EVM", "EVE")], [1, 2, 3])
                self.assertEqual(by_target["CMP"]["pb_pose_checks"] is None, skip_pb)
                self.assertIsNone(by_target["CMU"]["top1_sym_rmsd"])

                # Crash after every target's first row, resuming each time.
                self.docked = []
                for index, target in enumerate(self.targets):
                    self.crash_after_row("chain", (target["target_id"], 1), self.run_zoo,
                                         args("chain", journal=index == 0, resume=index > 0))
                self.run_zoo(args("chain", resume=True))
                self.assertEqual(self.docked, expected_calls)
                self.assertEqual(self.records(f"chain-{skip_pb}"), rows)
                self.assertEqual(self.summary(f"chain-{skip_pb}"), self.summary(plain))

                with mock.patch.object(RJ.RunJournal, "append_final", side_effect=Crash), \
                        self.assertRaises(Crash):
                    self.run_zoo(args("full", journal=True))
                self.docked = []
                self.run_zoo(args("full", resume=True))
                self.assertEqual(self.docked, [])
                self.assertEqual(self.records(f"full-{skip_pb}"), rows)
                self.assertEqual(self.summary(f"full-{skip_pb}"), self.summary(plain))


    def test_replay_integrity_zoo_mutations_name_the_failed_check(self):
        self.zoo_spawned = []
        self.targets = self.zoo_targets()

        def args(**flags):
            a = self.args("m", **flags)
            a.seeds, a.skip_pb, a.pb_python = [1, 2], False, Path("/nonexistent/pb-python")
            return a

        with mock.patch.object(RJ.RunJournal, "append_final", side_effect=Crash), self.assertRaises(Crash):
            self.run_zoo(args(journal=True))
        original = self.journal_path("m").read_bytes()
        rows = {(f["key"][0][-3:], f["key"][1]): f["row"] for f in RJ._scan(original)[0] if f["kind"] == "row"}
        delete = object()

        def pose(**changes):
            return [{**rows[("CMP", 1)]["pb_pose_checks"][0], **changes}]

        hashes7 = rows[("IN7", 1)]["input_sha256"]
        cases = (
            ("pb check not binary", "CMP", {"pb_pose_checks": pose(pb_checks={"sanity": 1, "clash_free": None})},
             "pb_pose_checks"),
            ("pb_valid with a failed check", "CMP", {"pb_pose_checks": pose(pb_valid=True)}, "pb_pose_checks"),
            ("failed checks not derived", "CMP", {"pb_pose_checks": pose(pb_failed_checks=[])}, "pb_pose_checks"),
            ("missing checks not derived", "CMP", {"pb_pose_checks": pose(pb_missing_checks=[])}, "pb_pose_checks"),
            ("pose frame extra field", "CMP", {"pb_pose_checks": pose(note=1)}, "pb_pose_checks"),
            ("fewer pose frames than poses", "CMP", {"pb_pose_checks": []}, "pb_pose_checks"),
            ("no pose frames with PB enabled", "CMP", {"pb_pose_checks": None, "top1_pb_valid": None,
                                                       "top1_pb_failed_checks": None, "top9_joint": None},
             "pb_pose_checks"),
            ("top-1 validity differs", "CMP", {"top1_pb_valid": True}, "top-1 PoseBusters"),
            ("top-1 failed checks differ", "CMP", {"top1_pb_failed_checks": []}, "top-1 PoseBusters"),
            ("top9_joint unknown", "CMV", {"top9_joint": None}, "top9_joint"),
            ("symmetry RMSD without a measured method", "CMU", {"top1_sym_rmsd": 1.0}, "symmetry RMSD"),
            ("missing symmetry RMSD", "CMP", {"top9_sym_rmsd": None}, "symmetry RMSD"),
            ("pose_count zero", "CMP", {"pose_count": 0}, "pose_count"),
            ("top1_score string", "CMP", {"top1_score": "x"}, "top1_score"),
            ("evaluation without poses digest", "EVE", {"poses_sha256": delete}, "evaluation stages"),
            ("partial engine metrics", "EVE", {"engine_schema": delete}, "evaluation stages"),
            ("completed without one metric", "CMP", {"search_label": delete}, "evaluation stages"),
            ("metrics before the manifest digest", "EVP", {"engine_schema": RUN.DOCK_RUN_SCHEMA},
             "evaluation stages"),
            ("eval_failed nonzero exit", "EVE", {"exit_code": 1}, "exit_code"),
            ("eval_failed unnamed exception", "EVE", {"failure_reason": "result evaluation: "}, "failure_reason"),
            ("input digests out of order", "IN7", {"input_sha256": {k: v for k, v in hashes7.items()
                                                                    if k != "ligand_graph_map.json"}},
             "input_sha256"),
            ("earlier prepared digest differs", "IN7", {"input_sha256": {**hashes7, "receptor.pdbqt": "0" * 64}},
             "input_sha256"),
            ("only the last recorded prepared digest may differ", "IN2",
             {"input_sha256": {**rows[("IN2", 1)]["input_sha256"], "receptor.pdbqt": "0" * 64}}, "input_sha256"),
            ("digests without their predecessors", "IN0", {"input_sha256": {"receptor.fdmol": "0" * 64}},
             "input_sha256"),
            ("seeds of one input failure disagree", "IN7",
             {"input_sha256": {k: hashes7[k] for k in RUN._INPUT_KEYS[:5]}}, "disagrees"),
            ("timeout with an exit code", "TMO", {"exit_code": 0}, "unexpected fields"),
            ("dock execution error with an exit code", "OSE", {"exit_code": 1}, "unexpected fields"),
            ("valid receipt without engine_exit_code", "VAL", {"engine_exit_code": delete}, "engine_receipt"),
            ("valid receipt bool engine_exit_code", "VAL", {"engine_exit_code": True}, "engine_receipt"),
            ("valid receipt manifest digest", "VAL", {"run_manifest_sha256": "x"}, "engine_receipt"),
            ("valid receipt unknown inconsistency", "VAL", {"engine_inconsistency": ["other"]}, "engine_receipt"),
            ("valid receipt unknown engine status", "VAL", {"engine_status": "running"}, "engine_receipt"),
            ("valid receipt negative count", "VA4", {"joint_evaluations": -1}, "joint_evaluations"),
            ("absent receipt with an engine status", "ABS", {"engine_status": "completed"}, "engine_receipt"),
            ("absent static field", "CMP", {"active_torsions": delete}, "static field"),
        )
        for name, shape, changes, problem in cases:
            def mutate(fs, shape=shape, changes=changes):
                for f in fs:
                    if f["kind"] == "row" and f["key"][0][-3:] == shape and f["key"][1] == 1:
                        for field, value in changes.items():
                            if value is delete:
                                del f["row"][field]
                            else:
                                f["row"][field] = copy.deepcopy(value)
                return fs

            with self.subTest(name):
                self.restore("m", original)
                self.rewrite("m", mutate)
                self.zoo_spawned = []
                error = self.refuse("m", "foreign_row", args=lambda: args(resume=True), run=self.run_zoo)
                self.assertIn(problem, str(error))
                self.assertEqual(self.zoo_spawned, [], "a refused replay starts no helper")
        self.restore("m", original)
        self.run_zoo(args(resume=True))
        self.assertEqual(self.docked, [])
        self.assertEqual(self.zoo_spawned, [None])


    def zoo_args(self, out, skip_pb, **flags):
        a = self.args(out, **flags)
        a.seeds, a.skip_pb, a.pb_python = [1, 2], skip_pb, Path("/nonexistent/pb-python")
        return a

    def zoo_journal(self, out, skip_pb, stop):
        """A zoo journal stopped after one row ("rows"), before its final marker ("complete"),
        or between the final marker and the records link ("final")."""
        self.zoo_spawned = []
        if not any(t["target_id"].endswith("_CMV") for t in self.targets):
            self.targets = self.zoo_targets()
        args = self.zoo_args(out, skip_pb, journal=True)
        if stop == "rows":
            self.crash_after_row(out, (self.targets[12]["target_id"], 1), self.run_zoo, args)
        else:
            real_link = RUN.os.link

            def die_at_records(src, dst):
                if Path(dst).name == "runs.jsonl.xz":
                    raise Crash
                return real_link(src, dst)

            crash = (mock.patch.object(RJ.RunJournal, "append_final", side_effect=Crash) if stop == "complete"
                     else mock.patch.object(RUN.os, "link", die_at_records))
            with crash, self.assertRaises(Crash):
                self.run_zoo(args)
        self.docked, self.zoo_spawned = [], []
        return self.journal_path(out).read_bytes()

    def zoo_refuse(self, out, skip_pb, reason, problem):
        self.zoo_spawned = []
        error = self.refuse(out, reason, args=lambda: self.zoo_args(out, skip_pb, resume=True), run=self.run_zoo)
        self.assertIn(problem, str(error))
        self.assertEqual(self.zoo_spawned, [], "a refused replay starts no helper")

    @staticmethod
    def row_change(shape, changes, seed=1):
        def mutate(fs):
            for f in fs:
                if f["kind"] == "row" and f["key"][0][-3:] == shape and f["key"][1] == seed:
                    f["row"].update(copy.deepcopy(changes))
            return fs
        return mutate

    def test_replay_producer_rows_hold_receipt_metric_and_rmsd_guarantees(self):
        original = self.zoo_journal("rp", False, "complete")
        rows = {(f["key"][0][-3:], f["key"][1]): f["row"] for f in RJ._scan(original)[0] if f["kind"] == "row"}
        # Valid producer rows satisfy every relation checked below.
        for row in rows.values():
            if row.get("engine_schema") is not None:
                self.assertTrue(all(row[k] is None for k in RUN._SCHEMA_ABSENT_METRICS[row["engine_schema"]]))
            if row.get("engine_receipt") == "valid":
                self.assertEqual(row["engine_inconsistency"], RUN._engine_inconsistency(
                    row["engine_status"], row["engine_exit_code"], row["exit_code"]))
        self.assertEqual(rows[("ZER", 1)]["engine_inconsistency"], ["completed_manifest_on_failed_row"])
        cmv = rows[("CMV", 1)]
        self.assertLess(cmv["top9_direct_rmsd"], cmv["top1_direct_rmsd"])  # multi-pose minimum
        self.assertFalse(any(p["pb_valid"] for p in rows[("CMP", 1)]["pb_pose_checks"]))
        cmp_ = rows[("CMP", 1)]
        cases = (
            ("dock-run search label", "CMP", {"search_label": "x"}, "search_label"),
            ("dock-run joint count", "CMP", {"joint_evaluations": 0}, "joint_evaluations"),
            ("dock-run search precision on eval_failed", "EVE", {"search_precision": "fp32"}, "search_precision"),
            ("AD4 total count", "CA4", {"total_evaluations": 1}, "total_evaluations"),
            ("dock-run joint count on a valid receipt", "VAL", {"joint_evaluations": 1}, "joint_evaluations"),
            ("AD4 total count on a valid receipt", "VA4", {"total_evaluations": 1}, "total_evaluations"),
            ("dock-run receipt without an exit code", "VAL", {"engine_exit_code": None}, "engine_exit_code"),
            ("AD4 receipt with an exit code", "VA4", {"engine_exit_code": 1}, "engine_exit_code"),
            ("derived inconsistency dropped", "ZER", {"engine_inconsistency": []}, "engine_inconsistency"),
            ("underived inconsistency", "VAL", {"engine_inconsistency": ["completed_manifest_on_failed_row"]},
             "engine_inconsistency"),
            ("process exit code differs from the declared one", "VAL", {"exit_code": 2}, "engine_inconsistency"),
            ("declared exit code differs from its status", "VAL", {"engine_exit_code": 0}, "engine_inconsistency"),
            ("inconsistencies out of producer order", "VAL",
             {"engine_exit_code": 0, "engine_inconsistency": ["declared_exit_code_differs_from_process_returncode",
                                                              "declared_status_exit_code_mismatch"]},
             "engine_inconsistency"),
            ("single pose top-9 direct below top-1", "CMP",
             {"top9_direct_rmsd": cmp_["top1_direct_rmsd"] / 2}, "top9_direct_rmsd ordering"),
            ("single pose top-9 symmetry above top-1", "CMP",
             {"top9_sym_rmsd": cmp_["top1_sym_rmsd"] + 0.25}, "top9_sym_rmsd ordering"),
            ("top-9 direct above top-1", "CMV", {"top9_direct_rmsd": cmv["top1_direct_rmsd"] + 1.0},
             "top9_direct_rmsd ordering"),
            ("top-9 symmetry above top-1", "CMV", {"top9_sym_rmsd": cmv["top1_sym_rmsd"] + 1.0},
             "top9_sym_rmsd ordering"),
            ("joint hit without a PoseBusters-valid pose", "CMP", {"top9_joint": True}, "top9_joint"),
        )
        for name, shape, changes, problem in cases:
            with self.subTest(name):
                self.restore("rp", original)
                self.rewrite("rp", self.row_change(shape, changes))
                self.zoo_refuse("rp", False, "foreign_row", problem)
        self.restore("rp", original)
        self.run_zoo(self.zoo_args("rp", False, resume=True))
        self.assertEqual((self.docked, self.zoo_spawned), ([], [None]))

    def test_replay_producer_pb_frame_matches_skip_pb_before_helper_startup(self):
        for skip_pb in (True, False):
            for stop in ("rows", "complete", "final"):
                out = f"pf-{skip_pb}-{stop}"
                with self.subTest(skip_pb=skip_pb, stop=stop):
                    original = self.zoo_journal(out, skip_pb, stop)
                    pb = next(f for f in RJ._scan(original)[0] if f["kind"] == "pb")
                    self.assertEqual(pb["version"], None if skip_pb else self.zoo_pb_version)
                    for forged in ((self.zoo_pb_version,) if skip_pb else (None,)):
                        self.restore(out, original)
                        self.rewrite(out, lambda fs: [{**f, "version": forged} if f["kind"] == "pb" else f
                                                      for f in fs])
                        self.zoo_refuse(out, skip_pb, "corrupt", "inconsistent with skip_pb")
                    self.restore(out, original)
                    self.run_zoo(self.zoo_args(out, skip_pb, resume=True))
                    self.assertTrue((Path(self.tmp) / out / "summary.json").is_file())
                    # Unreplayed rows need the requested helper; a complete journal starts a disabled
                    # one and final-marker recovery starts none.
                    helper = {"rows": None if skip_pb else Path("/nonexistent/pb-python"), "complete": None}
                    self.assertEqual(self.zoo_spawned, [helper[stop]] if stop in helper else [])

    def test_replay_producer_journal_capture_refuses_an_impossible_helper_version(self):
        self.targets = self.zoo_targets()
        for version in (None, 1):
            out = f"cap-{version}"
            with self.subTest(version=version):
                self.docked, self.zoo_spawned = [], []
                with mock.patch.object(self, "zoo_pb_version", version), \
                        self.assertRaises(RJ.JournalError) as ctx:
                    self.run_zoo(self.zoo_args(out, False, journal=True))
                self.assertEqual(ctx.exception.reason, "identity_mismatch")
                self.assertIn("inconsistent with skip_pb", str(ctx.exception))
                self.assertEqual(self.docked, [])
                self.assertEqual([f["kind"] for f in RJ._scan(self.journal_path(out).read_bytes())[0]], ["header"])
                self.assertEqual(sorted(p.name for p in (Path(self.tmp) / out).iterdir()), [RJ.JOURNAL_NAME])
                # The lock is released and nothing was journaled: a consistent helper resumes the run.
                self.run_zoo(self.zoo_args(out, False, resume=True))
                self.assertEqual(self.summary(out)["posebusters_version"], self.zoo_pb_version)
        with self.subTest("unjournaled run is unchanged"), mock.patch.object(self, "zoo_pb_version", None):
            self.run_zoo(self.zoo_args("cap-plain", False))
            self.assertIsNone(self.summary("cap-plain")["posebusters_version"])

    def test_replay_producer_skipped_helper_cannot_fault_or_restart(self):
        fault = {"failure_reason": RJ.HELPER_TRANSPORT_FAULT}

        def restarted(fs):
            fs = self.row_change("EVP", fault, seed=2)(fs)
            index = next(i for i, f in enumerate(fs) if f["kind"] == "row" and f["key"][0][-3:] == "EVP"
                         and f["key"][1] == 2)
            fs.insert(index + 1, {"kind": "restart"})
            return fs

        original = self.zoo_journal("sk", True, "complete")
        self.rewrite("sk", restarted)
        frames = RJ._scan(self.journal_path("sk").read_bytes())[0]
        self.assertEqual(sum(f["kind"] == "restart" for f in frames), 1)  # well-formed restart grammar
        self.zoo_refuse("sk", True, "foreign_row", "failure_reason")
        self.restore("sk", original)
        self.run_zoo(self.zoo_args("sk", True, resume=True))
        self.assertEqual((self.docked, self.zoo_spawned), ([], [None]))

        evp = next(t["target_id"] for t in self.targets if t["target_id"].endswith("_EVP"))
        self.zoo_spawned, self.docked = [], []
        self.crash_after_row("sk-last", (evp, 1), self.run_zoo, self.zoo_args("sk-last", True, journal=True))
        self.rewrite("sk-last", self.row_change("EVP", fault))  # an unrecovered fault as the last row
        self.zoo_refuse("sk-last", True, "foreign_row", "failure_reason")

    def test_replay_boundary_real_producer_rows_at_the_cutoff_are_accepted(self):
        # The real evaluators on synthetic poses: the joint test and the stored RMSDs disagree
        # about the 2.0 cutoff in both directions, so neither implication may be enforced.
        template, heavy, reference = {1: (("C1", "C"), (0.0, 0.0, 0.0))}, [1], {1: (0.0, 0.0, 0.0)}
        worker = types.SimpleNamespace(bust=lambda poses, graph, sdf: [copy.deepcopy(PB_POSE)])
        cases = (
            # sqrt(4.000001) rounds to a stored 2.0 hit, but the unrounded joint test misses.
            ("rounded 2.0", pose_atoms((1, "C1", "C", 2.0, 0.001)), 2.0, False, (1, 0)),
            ("exact 2.0", pose_atoms((1, "C1", "C", 2.0, 0.0)), 2.0, True, (1, 1)),
            # Renumbered heavy atom: stored RMSDs use the identity-order fallback (serial 2),
            # while the joint test reads the template serial (an H at the reference).
            ("serial fallback", pose_atoms((1, "H1", "HD", 0.0, 0.0), (2, "C1", "C", 3.0, 0.0)),
             3.0, True, (0, 1)),
        )
        for name, text, stored, joint, (top1_hits, top9_hits) in cases:
            with self.subTest(name):
                path = Path(self.tmp) / f"{name.replace(' ', '_')}.pdbqt"
                path.write_text(text)
                row = RUN._evaluate_run_result(path, template, heavy, reference, [(0,)], {}, worker,
                                               Path(self.tmp) / "pred.sdf")
                self.assertEqual((row["top1_sym_rmsd"], row["top9_sym_rmsd"], row["top9_joint"]),
                                 (stored, stored, joint))
                self.assertLessEqual(row["top1_sym_rmsd"], row["top1_direct_rmsd"])
                self.assertIsNone(RUN._measured_consistency_problem(
                    {**row, "symmetry_status": row["symmetry_method"]}, False))
                summary = RUN.summarize_records([{"target_id": "T", "status": "completed", **row}])
                self.assertEqual((summary["top1_joint"]["hits"], summary["top9_joint"]["hits"]),
                                 (top1_hits, top9_hits))

    def test_replay_boundary_symmetry_above_direct_is_refused_and_cutoff_shapes_replay(self):
        original = self.zoo_journal("sd", False, "complete")
        rows = {(f["key"][0][-3:], f["key"][1]): f["row"] for f in RJ._scan(original)[0] if f["kind"] == "row"}
        cmp_, cmv = rows[("CMP", 1)], rows[("CMV", 1)]
        self.assertEqual((cmv["top1_direct_rmsd"], cmv["top9_direct_rmsd"]), (2.5, 0.2))
        above = cmp_["top1_direct_rmsd"] + 0.5
        refused = (
            ("single pose symmetry above direct", "CMP", {"top1_sym_rmsd": above, "top9_sym_rmsd": above}),
            ("top-1 symmetry above direct", "CMV", {"top1_sym_rmsd": 2.6}),
            ("top-9 symmetry above direct, below top-1", "CMV", {"top9_sym_rmsd": 0.3}),
        )
        for name, shape, changes in refused:
            with self.subTest(name):
                self.restore("sd", original)
                self.rewrite("sd", self.row_change(shape, changes))
                self.zoo_refuse("sd", False, "foreign_row", "symmetry RMSD above direct")
        accepted = (
            ("symmetry below direct", "CMV", {"top1_sym_rmsd": 2.4, "top9_sym_rmsd": 0.1}),
            ("joint hit beside a stored symmetry RMSD above 2.0", "CMV",
             {k: 3.0 for k in ("top1_direct_rmsd", "top9_direct_rmsd", "top1_sym_rmsd", "top9_sym_rmsd")}),
            ("valid pose at a stored 2.0 without a joint hit", "CMV",
             {"top1_direct_rmsd": 2.0, "top1_sym_rmsd": 2.0, "top9_joint": False}),
        )
        for name, shape, changes in accepted:
            with self.subTest(name):
                self.restore("sd", original)
                self.rewrite("sd", self.row_change(shape, changes))
                self.docked, self.zoo_spawned = [], []
                self.run_zoo(self.zoo_args("sd", False, resume=True))
                self.assertEqual((self.docked, self.zoo_spawned), ([], [None]))
                self.assertTrue((Path(self.tmp) / "sd" / "summary.json").is_file())

    def test_replay_boundary_empty_helper_version_is_refused_only_in_journal_mode(self):
        self.targets = self.zoo_targets()
        with mock.patch.object(self, "zoo_pb_version", ""):
            with self.assertRaises(RJ.JournalError) as ctx:
                self.run_zoo(self.zoo_args("ev-cap", False, journal=True))
            self.assertEqual(ctx.exception.reason, "identity_mismatch")
            self.assertIn("inconsistent with skip_pb", str(ctx.exception))
            self.assertEqual(self.docked, [])
            self.assertEqual([f["kind"] for f in RJ._scan(self.journal_path("ev-cap").read_bytes())[0]], ["header"])
            self.assertEqual(sorted(p.name for p in (Path(self.tmp) / "ev-cap").iterdir()), [RJ.JOURNAL_NAME])
            self.run_zoo(self.zoo_args("ev-plain", False))  # an unjournaled run is unchanged
            self.assertEqual(self.summary("ev-plain")["posebusters_version"], "")
        self.run_zoo(self.zoo_args("ev-cap", False, resume=True))
        self.assertEqual(self.summary("ev-cap")["posebusters_version"], self.zoo_pb_version)
        for stop in ("rows", "complete", "final"):
            out = f"ev-{stop}"
            with self.subTest(stop=stop):
                original = self.zoo_journal(out, False, stop)
                self.rewrite(out, lambda fs: [{**f, "version": ""} if f["kind"] == "pb" else f for f in fs])
                self.zoo_refuse(out, False, "corrupt", "inconsistent with skip_pb")
                self.restore(out, original)
                self.run_zoo(self.zoo_args(out, False, resume=True))
                self.assertTrue((Path(self.tmp) / out / "summary.json").is_file())


class TestJournalFrameAdmission(JournalTestCase):
    """A helper frame that the persisted pose checks reject is never journaled as a completed row."""

    PB = Path("/nonexistent/admission-pb-python")
    MALFORMED = ("0002_AAA", 2)
    VARIANTS = (  # (name, corrupted frame index, fields)
        ("pb_valid with a failed check", 0, {"pb_valid": True}),
        ("pose frame extra field", 0, {"note": 1}),
        ("failed checks not derived", 0, {"pb_failed_checks": []}),
        ("missing checks not derived", 0, {"pb_missing_checks": []}),
        ("pb check not binary", 0, {"pb_checks": {"sanity": 1, "clash_free": None}}),
        ("second frame pb_valid with a failed check", 1, {"pb_valid": True}),
    )

    def setUp(self):
        super().setUp()
        self.spawned = []
        self.changes = None  # (frame index, fields) the helper corrupts for MALFORMED
        self.attempts = {}  # dock --out-dir -> (target, seed), from the recorded dock command

    def pb_args(self, out, **flags):
        args = self.args(out, **flags)
        args.skip_pb, args.pb_python = False, self.PB
        return args

    def dock(self, cmd, **kwargs):
        run_dir = Path(cmd[cmd.index("--out-dir") + 1])
        target = Path(cmd[cmd.index("--receptor") + 1]).parent.name
        key = target, int(cmd[cmd.index("--seed") + 1])
        self.docked.append(key)
        self.attempts[run_dir] = key
        run_dir.mkdir()
        (run_dir / "poses.pdbqt").write_text(TWO_POSES)
        (run_dir / "manifest.json").write_text(self.payload)
        return mock.Mock(returncode=0)

    def worker(self, python, **kw):
        """The real PoseBustersWorker.bust over a synthetic helper pipe (one JSON line per request)."""
        self.spawned.append(python)
        helper = self.real_worker(None, **kw)
        if python is None:
            return helper
        stdin = io.StringIO()

        def readline():
            req = json.loads(stdin.getvalue().splitlines()[-1])
            poses = Path(req["poses_pdbqt"])
            # The attempt directory's random suffix may itself contain "_s<digit>_", so the
            # identity comes from the dock command that produced these poses, not its name.
            tid, seed = self.attempts[poses.parent]
            fake = FakePoseBusters(len(RUN.ce.parse_poses(poses)), tid == "0003_BBB")
            rows = RUN._evaluate_pb_df(fake, Path(req["tmp_sdf"]), Path(req["graph_map"]["ref_sdf"]),
                                       Path(req["graph_map"]["rec_pdb"]))
            if self.changes is not None and (tid, seed) == self.MALFORMED:
                frame, fields = self.changes
                rows[frame].update(copy.deepcopy(fields))
            return json.dumps({"ok": True, "rows": rows})

        helper.enabled, helper.pb_version = True, "1"
        helper.proc = types.SimpleNamespace(stdin=stdin, stdout=io.StringIO())  # read via readline only
        helper._readline, helper.close = readline, lambda: None
        return helper

    def run_pb(self, args):
        def geometry(tdir):
            return ({1: (("C1", "C"), (0.0, 0.0, 0.0))}, [1], {1: (0.0, 0.0, 0.0)},
                    {"ref_sdf": str(tdir / "ref.sdf"), "rec_pdb": str(tdir / "rec.pdb")})

        self.real_worker = RUN.PoseBustersWorker
        with mock.patch.object(RUN, "_load_target_geometry", geometry), \
                mock.patch.object(RUN.rep, "rdkit_symmetry_permutations",
                                  return_value=([(0,)], RUN.MEASURED_SYMMETRY_METHOD)), \
                mock.patch.object(RUN.subprocess, "run", self.dock), \
                mock.patch.object(RUN, "PoseBustersWorker", self.worker):
            return RUN.run_benchmark(args)

    def journal_rows(self, out):
        return {tuple(f["key"]): f["row"] for f in RJ._scan(self.journal_path(out).read_bytes())[0]
                if f["kind"] == "row"}

    def crash_after_row(self, out, key):
        original = RJ.RunJournal.append_row

        def die(journal, k, row):
            original(journal, k, row)
            if tuple(k) == key:
                raise Crash

        with mock.patch.object(RJ.RunJournal, "append_row", die), self.assertRaises(Crash):
            self.run_pb(self.pb_args(out, journal=True))

    def fresh(self):
        self.docked, self.spawned = [], []

    def ambiguous_attempts(self, suffixes, used):
        """Give the named attempts a fixed 8-character suffix drawn from tempfile's own alphabet."""
        real = tempfile.TemporaryDirectory

        class Attempt:
            def __init__(self, name):
                self.name = name
                Path(name).mkdir(mode=0o700)

            def __enter__(self):
                return self.name

            def __exit__(self, *exc):
                shutil.rmtree(self.name)

        def make(*a, prefix=None, dir=None, **kw):
            if prefix in suffixes:
                used.append(prefix + suffixes[prefix])
                return Attempt(str(Path(dir) / used[-1]))
            return real(*a, prefix=prefix, dir=dir, **kw)

        return mock.patch.object(RUN.tempfile, "TemporaryDirectory", make)

    def test_frame_admission_healthy_frames_complete_and_match_unjournaled(self):
        self.run_pb(self.pb_args("plain"))
        expected_calls = list(self.docked)
        self.assertEqual(len(expected_calls), 6)
        plain = self.records("plain")
        prepared = [r for r in plain if r["target_id"] != "0001_PRP"]
        self.assertEqual({r["status"] for r in prepared}, {"completed"})
        self.assertTrue(all(RUN._pb_pose_ok(p) for r in prepared for p in r["pb_pose_checks"]))
        self.assertEqual({r["top1_pb_valid"] for r in prepared}, {True, False})  # both validity outcomes
        for stop in ("row", "final"):
            out = "healthy-" + stop
            with self.subTest(stop=stop):
                self.fresh()
                if stop == "row":
                    self.crash_after_row(out, self.MALFORMED)
                else:
                    with mock.patch.object(RJ.RunJournal, "append_final", side_effect=Crash), \
                            self.assertRaises(Crash):
                        self.run_pb(self.pb_args(out, journal=True))
                first = list(self.docked)
                self.fresh()
                self.run_pb(self.pb_args(out, resume=True))
                self.assertEqual(first + self.docked, expected_calls)
                self.assertEqual(self.spawned, [self.PB] if stop == "row" else [None])
                self.assertSameResults(out)

    def test_frame_admission_ambiguous_attempt_suffix_keeps_the_dock_identity(self):
        # Valid random suffixes that read as another seed of the same target ("_s3_") or that,
        # after the prefix's trailing "_", name another seed ("s2_").
        suffixes = {"0002_AAA_s2_": "q_s3_zzz", "0003_BBB_s1_": "s2_q0zzz"}
        self.assertTrue(all(len(v) == 8 and set(v) <= set("abcdefghijklmnopqrstuvwxyz0123456789_")
                            for v in suffixes.values()))
        self.changes = self.VARIANTS[0][1:]
        self.run_pb(self.pb_args("full", journal=True))
        expected_calls = list(self.docked)
        self.fresh()
        used = []
        with self.ambiguous_attempts(suffixes, used):
            self.run_pb(self.pb_args("ambiguous", journal=True))
        self.assertEqual(sorted(used), sorted(k + v for k, v in suffixes.items()))
        self.assertEqual(self.docked, expected_calls)
        self.assertEqual(self.journal_rows("ambiguous")[self.MALFORMED]["status"], "eval_failed")
        self.assertEqual(self.records("ambiguous"), self.records("full"))

    def test_frame_admission_rejected_frame_fails_evaluation_and_resumes_without_rework(self):
        stages = ("poses_sha256", "run_manifest_sha256", *RUN._METRIC_CHECKS)
        for index, (name, frame, changes) in enumerate(self.VARIANTS):
            with self.subTest(name):
                self.changes = frame, changes
                plain, full, crashed, final = (f"{kind}-{index}" for kind in ("plain", "full", "crash", "final"))
                # The unjournaled producer is unchanged: it still reports the frame it was given.
                self.fresh()
                self.run_pb(self.pb_args(plain))
                expected_calls = list(self.docked)
                forged = next(r for r in self.records(plain) if (r["target_id"], r["seed"]) == self.MALFORMED)
                self.assertEqual(forged["status"], "completed")
                self.assertEqual([RUN._pb_pose_ok(p) for p in forged["pb_pose_checks"]],
                                 [i != frame for i in range(2)])

                self.fresh()
                self.run_pb(self.pb_args(full, journal=True))
                self.assertEqual(self.docked, expected_calls)
                rows = self.journal_rows(full)
                failed = rows[self.MALFORMED]
                self.assertEqual(failed["status"], "eval_failed")
                self.assertEqual(failed["failure_reason"], "result evaluation: ValueError")
                self.assertNotEqual(failed["failure_reason"], RJ.HELPER_TRANSPORT_FAULT)
                self.assertEqual(failed["exit_code"], 0)
                self.assertTrue(all(k in failed for k in stages))  # the engine receipt is kept
                self.assertFalse(set(RUN._MEASURED_CHECKS) & set(failed))  # no fabricated pose frame
                self.assertEqual({k: r["status"] for k, r in rows.items() if k[0] != "0001_PRP"
                                  and k != self.MALFORMED}, {k: "completed" for k in rows
                                                             if k[0] != "0001_PRP" and k != self.MALFORMED})
                self.assertFalse(any(f["kind"] == "restart" for f in RJ._scan(
                    self.journal_path(full).read_bytes())[0]))
                self.assertEqual(json.loads((Path(self.tmp) / full / "summary.json").read_text())
                                 ["posebusters_helper_restarts"], 0)

                # Crash right after the failed row, and before the final marker: resume replays both.
                self.fresh()
                self.crash_after_row(crashed, self.MALFORMED)
                first = list(self.docked)
                self.assertEqual(self.journal_rows(crashed)[self.MALFORMED]["status"], "eval_failed")
                self.fresh()
                self.run_pb(self.pb_args(crashed, resume=True))
                self.assertEqual(first + self.docked, expected_calls)  # neither completed nor failed seeds rerun
                self.assertEqual(self.spawned, [self.PB])
                self.assertEqual(self.records(crashed), self.records(full))

                self.fresh()
                with mock.patch.object(RJ.RunJournal, "append_final", side_effect=Crash), \
                        self.assertRaises(Crash):
                    self.run_pb(self.pb_args(final, journal=True))
                journal = self.journal_path(final).read_bytes()
                self.fresh()
                self.run_pb(self.pb_args(final, resume=True))
                self.assertEqual((self.docked, self.spawned), ([], [None]))
                self.assertEqual(self.records(final), self.records(full))

                # The persisted check is not weakened: the completed row an unchecked producer would
                # journal for this frame is still refused before any work.
                (Path(self.tmp) / final / "summary.json").unlink()
                (Path(self.tmp) / final / "runs.jsonl.xz").unlink()
                self.journal_path(final).write_bytes(journal)

                def forge(fs):
                    for f in fs:
                        if f["kind"] == "row" and tuple(f["key"]) == self.MALFORMED:
                            f["row"] = {**copy.deepcopy(forged), "wall_seconds": f["row"]["wall_seconds"]}
                    return fs

                self.rewrite(final, forge)
                before = self.journal_path(final).read_bytes()
                self.fresh()
                with self.assertRaises(RJ.JournalError) as ctx:
                    self.run_pb(self.pb_args(final, resume=True))
                self.assertEqual(ctx.exception.reason, "foreign_row")
                self.assertIn("pb_pose_checks", str(ctx.exception))
                self.assertEqual((self.docked, self.spawned), ([], []))
                self.assertEqual(self.journal_path(final).read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
