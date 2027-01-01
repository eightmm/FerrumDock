"""Offline K3a compiler resource comparison. Never loads a CUDA driver or launches a kernel.

Entry static_shared_bytes is the ptxas smem counter. Dynamic shared memory
is specified at launch and cannot be inferred from this report. Compare
outlined helper frames by symbol; a new symbol has a zero baseline.

Optional SASS counts describe static instructions in the compiled entry, including
predicated sites and embedded routines. They cannot establish executed traffic,
performance, or kernel qualification.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess

ENTRY = 'fd_vina_mc_chunk_warp_opt00_f32'
EVAL = 'fd_cuda_kernels__local_opt__eval_opt00_bounded'
OPERAND_COUNTS = {
    'LDL': 2, 'STL': 2, 'LDG': 2, 'STG': 2, 'FFMA': 4, 'FADD': 3, 'FMUL': 3,
    'WARPSYNC': 1, 'SHFL': 5, 'MATCH': 2, 'VOTE': 2, 'VOTEU': 3,
}
# cuobjdump may show VOTE.ANY with a register ballot destination in
# addition to the predicate output. Keep uniform VOTEU sites separate.
WARP_OPERANDS = {'WARPSYNC.ALL': (0,), 'WARPSYNC.COLLECTIVE': (2,), 'VOTE.ANY': (2, 3)}

# cuobjdump prints two 64-bit words per instruction on the supported targets.
WORD = r'/\* 0x[0-9a-fA-F]{16} \*/'
INSTRUCTION = re.compile(
    r'/\*([0-9a-fA-F]+)\*/\s+(?:@!?U?P[0-6T]\s+)?'
    r'([A-Z][A-Z0-9]*(?:\.[A-Z0-9_]+)*)'
    r'(?:\s+([a-zA-Z0-9_.,+\-\[\]~|! \t]+?))?\s*;\s+' + WORD
)


def sass_counts(output, arch):
    """Require a complete, single-entry cuobjdump listing for the requested target."""
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    if (len(lines) < 7 or not re.fullmatch(r'code for\s+' + arch, lines[0])
            or not re.fullmatch(r'\.target\s+' + arch, lines[1])
            or not re.fullmatch(r'Function\s*:\s*' + ENTRY, lines[2])
            or not re.fullmatch(r'\.headerflags\s+@"EF_CUDA_SM' + arch[3:] + r'(?: EF_CUDA_[A-Z0-9_()]+)*"', lines[3])
            or lines[-1] != '..........'):
        raise ValueError('expected one ordered SASS function for the requested architecture')

    # The evaluator is reported separately by ptxas but lives inside this
    # function in the cubin. Do not filter the dump and hide other functions.
    counts = dict.fromkeys(OPERAND_COUNTS, 0)
    body = lines[4:-1]
    if len(body) % 2:
        raise ValueError('incomplete SASS instruction')
    for index in range(0, len(body), 2):
        match = INSTRUCTION.fullmatch(body[index])
        if (not match or int(match[1], 16) != index // 2 * 16
                or not re.fullmatch(WORD, body[index + 1])):
            raise ValueError(f'malformed or unsupported SASS at instruction {index // 2}')
        mnemonic = match[2]
        opcode = mnemonic.partition('.')[0]
        operands = match[3].split(',') if match[3] else []
        if (opcode in ('INVALID', 'UNKNOWN', 'UNSUPPORTED')
                or any(not arg.strip() or arg.count('[') != arg.count(']') for arg in operands)):
            raise ValueError(f'unsupported SASS instruction {mnemonic}')
        if opcode in counts:
            if len(operands) not in WARP_OPERANDS.get(mnemonic, (OPERAND_COUNTS[opcode],)):
                raise ValueError(f'malformed SASS instruction {mnemonic}')
            counts[opcode] += 1
        elif not operands and opcode not in ('NOP', 'EXIT', 'ENDCOLLECTIVE', 'YIELD'):
            raise ValueError(f'unsupported SASS instruction {mnemonic}')
    return counts


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def disassemble(tool, arch, out, tool_digest):
    cubin = out / 'kernel.cubin'
    if not cubin.stat().st_size:
        raise ValueError('empty kernel.cubin')
    digest = sha256(cubin)
    cmd = [str(tool), '--dump-sass', cubin.name]
    run = subprocess.run(cmd, cwd=out, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    (out / 'kernel.sass').write_bytes(run.stdout)
    (out / 'cuobjdump.log').write_bytes(run.stderr)
    attempt = dict(command=cmd, exit_code=run.returncode, cuobjdump_sha256=tool_digest, cubin_sha256=digest,
                   sass_sha256=hashlib.sha256(run.stdout).hexdigest())
    (out / 'cuobjdump.attempt.json').write_text(json.dumps(attempt))
    run.check_returncode()
    if run.stderr or sha256(cubin) != digest:
        raise ValueError('cuobjdump diagnostic or changed cubin')
    return dict(function=ENTRY, cubin_sha256=digest, sass_sha256=attempt['sass_sha256'],
                counts=sass_counts(run.stdout.decode('ascii'), arch))


def entry_resources(log, tail):
    # With --entry there must be exactly one Used summary, immediately after
    # the entry frame. Helpers have their own frames but no Used summary.
    summaries = re.findall(r'^ptxas info +: Used\b.*$', log, re.M)
    if len(summaries) != 1 or summaries[0] != tail.partition('\n')[0]:
        raise ValueError('missing, duplicate or misplaced entry resource summary')

    # Validate the complete line before treating an omitted smem field as zero.
    # Older targets also report constant memory banks on the same line.
    match = re.fullmatch(
        r'ptxas info +: Used ([1-9][0-9]*) registers'
        r'(?:, used [0-9]+ barriers)?'
        r'(?:, [0-9]+ bytes cumulative stack size)?'
        r'(?:, ([0-9]+) bytes smem)?'
        r'(?:, [0-9]+ bytes cmem\[[0-9]+\])*',
        summaries[0],
    )
    if not match:
        raise ValueError('malformed entry resource summary')
    if len(re.findall(r'\bsmem\b', log)) != int(match[2] is not None):
        raise ValueError('unexpected smem counter outside the entry summary')
    return dict(registers=int(match[1]), static_shared_bytes=int(match[2] or 0))


def resources(log, arch):
    """Read one ptxas verbose report, not concatenated launches or mixed targets."""
    headers = re.findall(r"^ptxas info +: Compiling entry function '([^']+)' for '([^']+)'$", log, re.M)
    if headers != [(ENTRY, arch)]:
        raise ValueError('expected only the requested ordered entry and architecture')
    result = {'helpers': {}}
    frames = list(re.finditer(r'^ptxas info +: Function properties for (\S+)$', log, re.M))
    if (len(frames) != log.count('Function properties for')
            or len(frames) != log.count('bytes stack frame')):
        raise ValueError('malformed or unpaired function resource report')
    for match in frames:
        name = match[1]
        role = {ENTRY: 'entry', EVAL: 'evaluator'}.get(name)
        group, key = (result, role) if role else (result['helpers'], name)
        if key in group:
            raise ValueError(f'duplicate function report: {name}')
        tail = log[match.end():]
        frame = re.match(r'\n +([0-9]+) bytes stack frame, ([0-9]+) bytes spill stores, ([0-9]+) bytes spill loads\n', tail)
        if not frame:
            raise ValueError(f'malformed {name} resource report')
        group[key] = dict(zip(('stack_bytes', 'spill_store_bytes', 'spill_load_bytes'), map(int, frame.groups())))
        if role == 'entry':
            result[role].update(entry_resources(log, tail[frame.end():]))
    if 'entry' not in result or 'evaluator' not in result:
        raise ValueError('missing entry or evaluator')
    return result


def increases(baseline, candidate):
    changed = [f'{role}.{key}' for role in ('entry', 'evaluator')
               for key, value in baseline[role].items() if candidate[role][key] > value]
    for name, counters in sorted(candidate['helpers'].items()):
        old = baseline['helpers'].get(name, {})
        changed.extend(f'helpers.{name}.{key}' for key, value in counters.items() if value > old.get(key, 0))
    return changed


def compile_one(tool, arch, path, out):
    out.mkdir()
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    # Keep the exact input alongside the log instead of trusting a filename.
    (out / 'kernel.ptx').write_bytes(data)
    cmd = [str(tool), '-arch=' + arch, '-v', '--entry', ENTRY, 'kernel.ptx', '-o', 'kernel.cubin']
    run = subprocess.run(cmd, cwd=out, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    (out / 'ptxas.log').write_bytes(run.stdout)
    (out / 'attempt.json').write_text(json.dumps(dict(command=cmd, exit_code=run.returncode, ptx_sha256=digest)))
    run.check_returncode()
    return dict(ptx_sha256=digest, **resources(run.stdout.decode(), arch))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--ptxas', type=Path, required=True)
    parser.add_argument('--cuobjdump', type=Path, help='count static SASS instructions in each generated cubin')
    parser.add_argument('--arch', required=True)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--candidate', type=Path, required=True)
    args = parser.parse_args()
    if not re.fullmatch(r'sm_[0-9]{2,3}[af]?', args.arch):
        parser.error('expected an sm_XX architecture')
    out = args.output
    out.mkdir()
    tool = args.ptxas.resolve(strict=True)
    tool_digest = sha256(tool)
    receipt = dict(arch=args.arch, ptxas_sha256=tool_digest,
                   version=subprocess.check_output([tool, '--version'], text=True), scope='offline-static-only')
    if args.cuobjdump:
        cuobjdump = args.cuobjdump.resolve(strict=True)
        receipt['cuobjdump_sha256'] = sha256(cuobjdump)
    for key, path in [('baseline', args.baseline), ('candidate', args.candidate)]:
        receipt[key] = compile_one(tool, args.arch, path, out / key)
        if args.cuobjdump:
            receipt[key]['sass'] = disassemble(cuobjdump, args.arch, out / key, receipt['cuobjdump_sha256'])
    if sha256(tool) != tool_digest:
        raise ValueError('ptxas changed during comparison')
    if args.cuobjdump and sha256(cuobjdump) != receipt['cuobjdump_sha256']:
        raise ValueError('cuobjdump changed during comparison')
    receipt['increased'] = increases(receipt['baseline'], receipt['candidate'])
    (out / 'comparison.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt))


if __name__ == '__main__':
    main()
