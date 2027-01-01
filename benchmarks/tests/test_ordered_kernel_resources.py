import hashlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'empirical_scoring'))
try:
    import ordered_kernel_resources as probe
finally:
    sys.path.pop(0)


SUMMARY = 'ptxas info    : Used 128 registers, used 1 barriers, 624 bytes cumulative stack size'
LOG = f"""ptxas info    : 772 bytes gmem
ptxas info    : Compiling entry function '{probe.ENTRY}' for 'sm_120'
ptxas info    : Function properties for {probe.ENTRY}
    624 bytes stack frame, 528 bytes spill stores, 1280 bytes spill loads
{SUMMARY}
ptxas info    : Compile time = 481.944 ms
ptxas info    : Function properties for {probe.EVAL}
    0 bytes stack frame, 68 bytes spill stores, 56 bytes spill loads
"""


def listing(*instructions):
    lines = ['code for sm_120', '.target\tsm_120', f'Function : {probe.ENTRY}',
             '.headerflags @"EF_CUDA_SM120 EF_CUDA_VIRTUAL_SM(EF_CUDA_SM75)"']
    for index, instruction in enumerate(instructions):
        lines.extend([f'  /*{16 * index:04x}*/ {instruction} ; /* 0x0000000000000000 */',
                      '                                /* 0x0000000000000000 */'])
    return '\n'.join([*lines, '..........', ''])


class SassTests(unittest.TestCase):
    def test_exact_opcodes_and_predicates(self):
        text = listing(
            'LDL.LU.64 R2, [R1+0x8]', '@!P1 STL [R1], R2', '@P0 LDG.E.64.SYS R4, [R2]',
            '@UP1 STG.E [R2], R4', 'FFMA.RZ R0, R1, R2, R3', 'FADD.FTZ R0, R1, R2',
            '@!P6 FMUL R1, R2, R3', 'WARPSYNC.ALL', 'WARPSYNC.COLLECTIVE R0, 0x80',
            'SHFL.BFLY PT, R0, R1, R2, 0x1f', 'SHFL.IDX PT, R0, R1, R2, 0x1f',
            'LDGSTS.E [R0], [R2]', 'UFFMA UR0, UR1, UR2, UR3', 'SHF.R.U32 R0, R1, R2, R3',
            'MATCH.ANY R29, R48', 'VOTE.ALL P0, P0', '@P2 VOTE.ANY P2, P3',
            'VOTE.ANY R2, PT, !P2', 'VOTEU.ANY UR4, UPT, PT',
            'MOV R0, c[LDL][0x0]', 'YIELD', 'EXIT')
        self.assertEqual(probe.sass_counts(text, 'sm_120'),
                         dict(LDL=1, STL=1, LDG=1, STG=1, FFMA=1, FADD=1, FMUL=1, WARPSYNC=2, SHFL=2,
                              MATCH=1, VOTE=3, VOTEU=1))

    def test_reject_wrong_scope_and_incomplete_or_unsupported_listings(self):
        text = listing('LDL R0, [R1]', 'EXIT')
        for invalid in [
            '', listing(), text + text, text.replace(probe.ENTRY, probe.EVAL),
            text.replace(probe.ENTRY, probe.ENTRY + '_other'),
            text.replace('EXIT', f'Function : {probe.EVAL}'),
            text.replace('..........', f'Function : {probe.ENTRY}\n..........'),
            text.replace('sm_120', 'sm_89'), text.replace('SM120', 'SM89'),
            text.replace('.target', '.unsupported'), text.replace('..........', ''),
            text.replace('0010', '0000'), text.replace('0010', '0020'),
            text.replace('0x0000000000000000', '0x00', 1),
            text.replace('/* 0x0000000000000000 */', '', 1),
            listing('@!P9 LDL R0, [R1]'), listing('LDL..64 R0, [R1]'), listing('LDL R0,'),
            listing('VOTE.ANY P0'), listing('VOTE.ALL P0, P1, P2, P3'),
            listing('VOTEU.ANY UR0'), listing('MATCH.ANY R1'),
            listing('FMUL R1, R2'), listing('UNKNOWN R1'), listing('.word 0x0'), listing('LDL R0, [R1'),
            text.replace('EXIT ;', 'EXIT'), text.replace('EXIT', 'EXIT ; LDL R0, [R1]'),
        ]:
            with self.subTest(text=invalid), self.assertRaises(ValueError):
                probe.sass_counts(invalid, 'sm_120')

    def test_comparison_uses_each_generated_cubin_only_when_requested(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            compiler, dump = root / 'ptxas', root / 'cuobjdump'
            compiler.write_bytes(b'compiler')
            dump.write_bytes(b'disassembler')
            for arm in ('baseline', 'candidate'):
                (root / arm).write_text(arm)
            args = ['probe', '--ptxas', str(compiler), '--arch', 'sm_120',
                    '--baseline', str(root / 'baseline'), '--candidate', str(root / 'candidate')]

            def run(cmd, cwd, **kwargs):
                if cmd[0] == str(compiler):
                    (cwd / 'kernel.cubin').write_bytes((cwd / 'kernel.ptx').read_bytes())
                    log = LOG
                    if cwd.name == 'candidate':
                        log = log.replace(SUMMARY, SUMMARY + ', 4096 bytes smem')
                    return subprocess.CompletedProcess(cmd, 0, log.encode())
                self.assertEqual(cmd, [str(dump), '--dump-sass', 'kernel.cubin'])
                arm = (cwd / cmd[-1]).read_text()
                self.assertEqual(arm, cwd.name)
                op = 'LDG.E R0, [R1]' if arm == 'baseline' else 'STG.E [R1], R0'
                return subprocess.CompletedProcess(cmd, 0, listing(op).encode(), b'')

            with (patch.object(probe.subprocess, 'check_output', return_value='version'),
                  patch.object(probe.subprocess, 'run', side_effect=run) as runner,
                  patch.object(sys, 'stdout', new_callable=io.StringIO)):
                with patch.object(sys, 'argv', args + [str(root / 'default')]):
                    probe.main()
                self.assertEqual(runner.call_count, 2)
                with patch.object(sys, 'argv', args + [str(root / 'static'), '--cuobjdump', str(dump)]):
                    probe.main()
                self.assertEqual(runner.call_count, 6)
                with patch.object(sys, 'argv', args + [str(root / 'invalid'), '--cuobjdump', str(dump)]):
                    with patch.object(probe, 'sass_counts', side_effect=ValueError('bad listing')):
                        with self.assertRaises(ValueError):
                            probe.main()
                self.assertFalse((root / 'invalid/comparison.json').exists())

            default = json.loads((root / 'default/comparison.json').read_text())
            static = json.loads((root / 'static/comparison.json').read_text())
            self.assertEqual(default['scope'], 'offline-static-only')
            self.assertEqual(default['baseline']['entry']['static_shared_bytes'], 0)
            self.assertEqual(default['candidate']['entry']['static_shared_bytes'], 4096)
            self.assertEqual(default['increased'], ['entry.static_shared_bytes'])
            self.assertNotIn('cuobjdump_sha256', default)
            tool_digest = hashlib.sha256(b'disassembler').hexdigest()
            self.assertEqual(static.pop('cuobjdump_sha256'), tool_digest)
            for arm, opcode in [('baseline', 'LDG'), ('candidate', 'STG')]:
                out = root / 'static' / arm
                self.assertNotIn('sass', default[arm])
                self.assertFalse((root / 'default' / arm / 'kernel.sass').exists())
                sass = static[arm].pop('sass')
                self.assertEqual(sass['function'], probe.ENTRY)
                self.assertEqual(sass['counts'][opcode], 1)
                self.assertEqual(sum(sass['counts'].values()), 1)
                self.assertEqual(sass['cubin_sha256'], hashlib.sha256(arm.encode()).hexdigest())
                self.assertEqual(sass['sass_sha256'], hashlib.sha256((out / 'kernel.sass').read_bytes()).hexdigest())
                self.assertEqual((out / 'cuobjdump.log').read_bytes(), b'')
                attempt = json.loads((out / 'cuobjdump.attempt.json').read_text())
                self.assertEqual(attempt['exit_code'], 0)
                self.assertEqual(attempt['cuobjdump_sha256'], tool_digest)
            self.assertEqual(default, static)

    def test_failed_dump_retains_diagnostics(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / 'kernel.cubin').write_bytes(b'fixture')
            for code, stdout, stderr, error in [
                (1, b'partial', b'failed', subprocess.CalledProcessError),
                (0, listing('EXIT').encode(), b'warning', ValueError),
                (0, b'bad dump', b'', ValueError),
            ]:
                result = subprocess.CompletedProcess([], code, stdout, stderr)
                with self.subTest(code=code, stdout=stdout), patch.object(probe.subprocess, 'run', return_value=result):
                    with self.assertRaises(error):
                        probe.disassemble('dump', 'sm_120', out, 'fixture-sha256')
                self.assertEqual((out / 'kernel.sass').read_bytes(), stdout)
                self.assertEqual((out / 'cuobjdump.log').read_bytes(), stderr)
                self.assertEqual(json.loads((out / 'cuobjdump.attempt.json').read_text())['exit_code'], code)


class ResourceTests(unittest.TestCase):
    def test_new_and_existing_outlined_helpers_are_included_in_gate(self):
        helper = ('ptxas info    : Function properties for extra.helper$1\n'
                  '    0 bytes stack frame, 4 bytes spill stores, 0 bytes spill loads\n')
        base = probe.resources(LOG, 'sm_120')
        candidate = probe.resources(LOG + helper, 'sm_120')
        changed = probe.resources(LOG + helper.replace('4 bytes', '8 bytes'), 'sm_120')
        expected = ['helpers.extra.helper$1.spill_store_bytes']
        self.assertEqual(probe.increases(base, candidate), expected)
        self.assertEqual(probe.increases(candidate, changed), expected)
        self.assertEqual(probe.increases(changed, base), [])
        self.assertEqual(probe.increases(base, probe.resources(LOG + helper.replace('4 bytes', '0 bytes'), 'sm_120')), [])
        for bad in (helper + helper, helper.replace('4 bytes', '-1 bytes'),
                    helper.replace('extra.helper$1', ''), helper.splitlines(keepends=True)[1]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                probe.resources(LOG + bad, 'sm_120')

    def test_entry_and_helper_are_distinct(self):
        got = probe.resources(LOG, 'sm_120')
        self.assertEqual(got['entry'], dict(stack_bytes=624, spill_store_bytes=528,
                                            spill_load_bytes=1280, registers=128, static_shared_bytes=0))
        self.assertEqual(got['evaluator'], dict(stack_bytes=0, spill_store_bytes=68, spill_load_bytes=56))

    def test_static_shared_memory_with_optional_stack_and_constant_banks(self):
        for counters, expected in [
            ('used 1 barriers', 0),
            ('used 1 barriers, 0 bytes smem', 0),
            ('used 1 barriers, 512 bytes cumulative stack size, 4096 bytes smem', 4096),
            ('used 1 barriers, 616 bytes cumulative stack size, 592 bytes cmem[0], 272 bytes cmem[2]', 0),
            ('used 1 barriers, 472 bytes cumulative stack size, 6144 bytes smem, '
             '592 bytes cmem[0], 272 bytes cmem[2]', 6144),
        ]:
            with self.subTest(counters=counters):
                log = LOG.replace(SUMMARY, 'ptxas info    : Used 128 registers, ' + counters)
                entry = probe.resources(log, 'sm_120')['entry']
                self.assertEqual(entry['static_shared_bytes'], expected)
                self.assertNotIn('dynamic_shared_bytes', entry)

    def test_missing_duplicate_or_malformed_entry_counters(self):
        for summary in [
            '', SUMMARY + '\n' + SUMMARY, SUMMARY + '\n' + SUMMARY + ', 32 bytes smem',
            SUMMARY.replace('128 registers', 'registers'),
            SUMMARY + ', 128 registers',
            SUMMARY + ', 32 bytes smem, 32 bytes smem',
            SUMMARY + ', 0 bytes smem, 32 bytes smem',
            SUMMARY + '\nptxas info    : 32 bytes smem',
            SUMMARY + ', bytes smem', SUMMARY + ', -1 bytes smem',
            SUMMARY + ', 1.5 bytes smem', SUMMARY + ', 32 smem',
            SUMMARY + ', 32 bytes smem[0]', SUMMARY + ', 32 bytes smem,',
            SUMMARY + ', 32 bytes dynamic smem', SUMMARY + ', 32 bytes smem extra',
        ]:
            with self.subTest(summary=summary), self.assertRaises(ValueError):
                probe.resources(LOG.replace(SUMMARY, summary), 'sm_120')
        with self.assertRaises(ValueError):
            probe.resources(LOG.replace(SUMMARY, '') + SUMMARY + '\n', 'sm_120')

    def test_malformed_or_mixed_report_cannot_pass(self):
        for text in [LOG * 2, LOG.replace('sm_120', 'sm_89'), LOG.replace(probe.EVAL, 'other'),
                     LOG.replace('68 bytes', '-1 bytes'), LOG.replace('128 registers', '0 registers'),
                     LOG.replace(probe.ENTRY, probe.ENTRY + '_other')]:
            with self.subTest(text=text), self.assertRaises(ValueError):
                probe.resources(text, 'sm_120')

    def test_failed_compiler_keeps_attempt_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / 'probe.ptx'
            src.write_bytes(b'fixture')
            failed = subprocess.CompletedProcess([], 1, stdout=b'compiler failure')
            with patch.object(probe.subprocess, 'run', return_value=failed) as runner:
                with self.assertRaises(subprocess.CalledProcessError):
                    probe.compile_one('compiler', 'sm_120', src, root / 'run')
                self.assertEqual((root / 'run/ptxas.log').read_bytes(), failed.stdout)
                self.assertIn('"exit_code": 1', (root / 'run/attempt.json').read_text())
                with self.assertRaises(FileExistsError):
                    probe.compile_one('compiler', 'sm_120', src, root / 'run')
                runner.assert_called_once()
