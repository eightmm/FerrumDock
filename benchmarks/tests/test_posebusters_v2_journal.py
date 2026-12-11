"""Offline tests for the opt-in PoseBusters v2 run journal (synthetic subprocesses only)."""
import copy
import hashlib
import json
from pathlib import Path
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

    def run_bench(self, args, **patches):
        def evaluate(poses_path, *a, **k):
            return {"top1_direct_rmsd": float(len(poses_path.read_text())), "top1_sym_rmsd": 1.0,
                    "top9_sym_rmsd": 1.0, "symmetry_method": RUN.MEASURED_SYMMETRY_METHOD}

        with mock.patch.object(RUN, "_load_target_geometry", self._fake_geometry), \
                mock.patch.object(RUN.rep, "rdkit_symmetry_permutations",
                                  return_value=([(0,)], RUN.MEASURED_SYMMETRY_METHOD)), \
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
            return real(None, **kw)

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


if __name__ == "__main__":
    unittest.main()
