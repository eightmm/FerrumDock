from contextlib import redirect_stderr, redirect_stdout
import difflib
import hashlib
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'benchmarks' / 'empirical_scoring'))
import strict_checkpoint_instrument as sci


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


SYNTHETIC_LEGACY_CPP = (
    '// Modified for FerrumDock: single-ligand trace only.\n'
    'void mc() {\n'
    '    if (step < 16) emit("trial", candidate);\n'
    '    if (step < 16) emit("hunt", candidate);\n'
    '    if (step < 16) emit("save", tmp);\n'
    '    std::cerr << "calls " << evalcount << " " << global_steps << "\\n";\n'
    '}\n'
)


class StrictCheckpointInstrumentTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.repo_rust = ROOT / 'crates' / 'fd-optim' / 'src' / 'vina127.rs'

    def _run_cli(self, argv):
        buf = StringIO()
        with redirect_stdout(buf):
            receipt = sci.main(argv)
        emitted = json.loads(buf.getvalue())
        self.assertEqual(emitted, receipt)
        return emitted

    def test_rust_repository_source_minimal_diff_and_json(self):
        before = self.repo_rust.read_bytes()
        in_sha = hashlib.sha256(before).hexdigest()
        dest = self.tmp / 'observed.rs'

        receipt = self._run_cli(['rust', str(self.repo_rust), str(dest), '--source-sha256', in_sha])

        self.assertEqual(receipt['mode'], 'rust')
        self.assertEqual(receipt['source'], str(self.repo_rust))
        self.assertEqual(receipt['output'], str(dest))
        self.assertEqual(receipt['input_sha256'], in_sha)
        self.assertEqual(receipt['output_sha256'], _sha256(dest))
        self.assertEqual(self.repo_rust.read_bytes(), before)

        orig_lines = before.decode('utf-8').splitlines()
        out_lines = dest.read_text(encoding='utf-8').splitlines()
        diff = [
            line for line in difflib.unified_diff(orig_lines, out_lines, n=0)
            if line.startswith(('+', '-')) and not line.startswith(('+++', '---'))
        ]
        self.assertEqual(
            diff,
            [
                '-        if step < 16 {',
                '+        if step < 16 || step.is_power_of_two() || step + 1 == global {',
                '+    eprintln!("jan_chain {} {} {} {}", work.search_calls, work.proposals,'
                ' work.accepted, work.extra_solves);',
            ],
        )

    def test_cpp_reuses_legacy_instrument_and_changes_only_hunt_guard(self):
        src = self.tmp / 'monte_carlo.cpp'
        src.write_text('// synthetic upstream fixture\n', encoding='utf-8')
        dest = self.tmp / 'monte_mark.cpp'
        seen = []

        def fake_instrument(source, staged):
            seen.append((source, staged))
            with staged.open('x', encoding='utf-8') as out:
                out.write(SYNTHETIC_LEGACY_CPP)

        with patch.object(sci.vina127_trace, 'SOURCE', _sha256(src)), \
                patch.object(sci.vina127_trace, 'instrument', side_effect=fake_instrument):
            receipt = self._run_cli(['cpp', str(src), str(dest)])

        self.assertEqual(len(seen), 1)
        self.assertEqual(seen[0][0], src)
        self.assertNotEqual(seen[0][1], dest)
        self.assertEqual(receipt['mode'], 'cpp')
        self.assertEqual(receipt['input_sha256'], _sha256(src))
        self.assertEqual(receipt['output_sha256'], _sha256(dest))

        out_text = dest.read_text(encoding='utf-8')
        self.assertIn('if (step < 16) emit("trial", candidate);', out_text)
        self.assertIn(sci.CPP_HUNT_NEW, out_text)
        self.assertNotIn(sci.CPP_HUNT_OLD, out_text)
        self.assertIn('if (step < 16) emit("save", tmp);', out_text)
        self.assertIn('std::cerr << "calls " << evalcount << " " << global_steps << "\\n";', out_text)

    def test_fail_closed_unknown_source_and_bad_sha(self):
        unknown_cpp = self.tmp / 'unknown.cpp'
        unknown_cpp.write_text('int main() { return 0; }\n', encoding='utf-8')
        cpp_out = self.tmp / 'cpp_out.cpp'
        with self.assertRaises(ValueError):
            sci.instrument_cpp(unknown_cpp, cpp_out)
        self.assertFalse(cpp_out.exists())

        rust_out = self.tmp / 'rust_out.rs'
        for bad_sha in ('0' * 64, '', 'abc', 'A' * 64, None):
            with self.subTest(bad_sha=bad_sha), self.assertRaises(ValueError):
                sci.instrument_rust(self.repo_rust, rust_out, bad_sha)
            self.assertFalse(rust_out.exists())

        with self.assertRaises(FileNotFoundError):
            sci.instrument_cpp(self.tmp / 'missing.cpp', cpp_out)
        with self.assertRaises(FileNotFoundError):
            sci.instrument_rust(self.tmp / 'missing.rs', rust_out, '0' * 64)

    def test_fail_closed_missing_or_ambiguous_anchors(self):
        src = self.tmp / 'monte_carlo.cpp'
        src.write_text('fixture\n', encoding='utf-8')
        for label, staged_body in (
            ('missing_cpp_hunt', SYNTHETIC_LEGACY_CPP.replace(sci.CPP_HUNT_OLD, '')),
            ('duplicate_cpp_hunt', SYNTHETIC_LEGACY_CPP + sci.CPP_HUNT_OLD + '\n'),
        ):
            dest = self.tmp / f'{label}.cpp'
            def write_staged(_s, p, body=staged_body):
                with p.open('x', encoding='utf-8') as out:
                    out.write(body)

            with self.subTest(label=label):
                with patch.object(sci.vina127_trace, 'SOURCE', _sha256(src)), \
                        patch.object(sci.vina127_trace, 'instrument', side_effect=write_staged):
                    with self.assertRaises(ValueError):
                        sci.instrument_cpp(src, dest)
                self.assertFalse(dest.exists())

        base_rust = self.repo_rust.read_text(encoding='utf-8')
        for label, body in (
            ('missing_rust_hunt', base_rust.replace(sci.RUST_HUNT_OLD, '')),
            ('duplicate_rust_hunt', base_rust + '\n' + sci.RUST_HUNT_OLD + '\n'),
            ('missing_rust_return', base_rust.replace(sci.RUST_RETURN, '')),
            ('duplicate_rust_return', base_rust + '\n' + sci.RUST_RETURN + '\n'),
        ):
            fixture = self.tmp / f'{label}.rs'
            fixture.write_text(body, encoding='utf-8')
            dest = self.tmp / f'{label}_out.rs'
            with self.subTest(label=label):
                with self.assertRaises(ValueError):
                    sci.instrument_rust(fixture, dest, _sha256(fixture))
                self.assertFalse(dest.exists())

    def test_fail_closed_when_output_exists_or_is_broken_symlink(self):
        existing = self.tmp / 'exists.out'
        existing.write_text('keep me', encoding='utf-8')
        src_cpp = self.tmp / 'monte_carlo.cpp'
        src_cpp.write_text('fixture\n', encoding='utf-8')

        with patch.object(sci.vina127_trace, 'instrument') as mock_inst:
            with self.assertRaises(FileExistsError):
                sci.instrument_cpp(src_cpp, existing)
            mock_inst.assert_not_called()
        self.assertEqual(existing.read_text(encoding='utf-8'), 'keep me')

        in_sha = _sha256(self.repo_rust)
        with self.assertRaises(FileExistsError):
            sci.instrument_rust(self.repo_rust, existing, in_sha)
        self.assertEqual(existing.read_text(encoding='utf-8'), 'keep me')

        broken = self.tmp / 'broken.link'
        broken.symlink_to(self.tmp / 'does_not_exist')
        with self.assertRaises(FileExistsError):
            sci.instrument_rust(self.repo_rust, broken, in_sha)

    def test_cli_flag_validation(self):
        with redirect_stderr(StringIO()):
            with self.assertRaises(SystemExit):
                sci.main(['rust', str(self.repo_rust), str(self.tmp / 'a.rs')])
            with self.assertRaises(SystemExit):
                sci.main(['cpp', str(self.tmp / 'a.cpp'), str(self.tmp / 'b.cpp'),
                          '--source-sha256', '0' * 64])


if __name__ == '__main__':
    unittest.main()
