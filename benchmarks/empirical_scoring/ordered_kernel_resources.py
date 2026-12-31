"""Offline K3a compiler resource comparison. Never loads a CUDA driver or launches a kernel."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess

ENTRY = 'fd_vina_mc_chunk_warp_opt00_f32'
EVAL = 'fd_cuda_kernels__local_opt__eval_opt00_bounded'


def resources(log, arch):
    """Read one ptxas verbose report, not concatenated launches or mixed targets."""
    headers = re.findall(r"^ptxas info +: Compiling entry function '([^']+)' for '([^']+)'$", log, re.M)
    if headers != [(ENTRY, arch)]:
        raise ValueError('expected only the requested ordered entry and architecture')
    result = {}
    for role, name in [('entry', ENTRY), ('evaluator', EVAL)]:
        header = rf'^ptxas info +: Function properties for {name}$'
        matches = list(re.finditer(header, log, re.M))
        if len(matches) != 1:
            raise ValueError(f'missing or duplicate {role}')
        tail = log[matches[0].end():]
        frame = re.match(r'\n +([0-9]+) bytes stack frame, ([0-9]+) bytes spill stores, ([0-9]+) bytes spill loads\n', tail)
        if not frame:
            raise ValueError(f'malformed {role} resource report')
        result[role] = dict(zip(('stack_bytes', 'spill_store_bytes', 'spill_load_bytes'), map(int, frame.groups())))
        if role == 'entry':
            registers = re.match(r'ptxas info +: Used ([1-9][0-9]*) registers\b', tail[frame.end():])
            if not registers:
                raise ValueError('missing entry register count')
            result[role]['registers'] = int(registers[1])
    return result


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
    parser.add_argument('--arch', required=True)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--candidate', type=Path, required=True)
    args = parser.parse_args()
    if not re.fullmatch(r'sm_[0-9]{2,3}[af]?', args.arch):
        parser.error('expected an sm_XX architecture')
    out = args.output
    out.mkdir()
    tool = args.ptxas.resolve(strict=True)
    with tool.open('rb') as stream:
        tool_digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    receipt = dict(arch=args.arch, ptxas_sha256=tool_digest,
                   version=subprocess.check_output([tool, '--version'], text=True), scope='offline-static-only')
    for key, path in [('baseline', args.baseline), ('candidate', args.candidate)]:
        receipt[key] = compile_one(tool, args.arch, path, out / key)
    with tool.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != tool_digest:
            raise ValueError('ptxas changed during comparison')
    receipt['increased'] = [f'{role}.{key}' for role in ('entry', 'evaluator')
                            for key, value in receipt['baseline'][role].items()
                            if receipt['candidate'][role][key] > value]
    (out / 'comparison.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt))


if __name__ == '__main__':
    main()
