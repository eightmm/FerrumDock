"""Offline generator for strict Vina 1.2.7 / FerrumDock sparse checkpoint observers.

Transforms a local pinned Vina 1.2.7 ``monte_carlo.cpp`` (via ``vina127_trace.instrument``)
or a pinned repository ``crates/fd-optim/src/vina127.rs`` into an exclusively created
caller-named output file. Never compiles, launches, or copies upstream source into Git.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import tempfile

_BENCH = Path(__file__).resolve().parents[1]
if str(_BENCH) not in sys.path:
    sys.path.insert(0, str(_BENCH))

import vina127_trace

SHA256_RE = re.compile(r'[0-9a-f]{64}')
CPP_HUNT_OLD = 'if (step < 16) emit("hunt", candidate);'
CPP_HUNT_NEW = 'if (step < 16 || ((step & (step - 1)) == 0) || step + 1 == global_steps) emit("hunt", candidate);'
RUST_HUNT_OLD = '        if step < 16 {\n            emit("hunt",'
RUST_HUNT_NEW = '        if step < 16 || step.is_power_of_two() || step + 1 == global {\n            emit("hunt",'
RUST_RETURN = '    Ok((bank, work))'
RUST_FOOTER = '    eprintln!("jan_chain {} {} {} {}", work.search_calls, work.proposals, work.accepted, work.extra_solves);\n'


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _replace_unique(text: str, old: str, new: str, label: str) -> str:
    count = text.count(old)
    if count != 1:
        raise ValueError(f'{label}: expected 1 anchor match, found {count}')
    return text.replace(old, new, 1)


def _write_exclusive(dest: Path, text: str) -> str:
    raw = text.encode('utf-8')
    with dest.open('xb') as out:
        out.write(raw)
    return _sha256(raw)


def _prepare(source: Path, dest: Path) -> tuple[Path, Path]:
    source, dest = Path(source), Path(dest)
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(f'output already exists: {dest}')
    if not source.is_file():
        raise FileNotFoundError(f'missing source: {source}')
    return source, dest


def instrument_cpp(source: Path, dest: Path) -> dict:
    source, dest = _prepare(source, dest)
    input_sha256 = _sha256(source.read_bytes())
    if input_sha256 != vina127_trace.SOURCE:
        raise ValueError('expected the unmodified PyPI vina 1.2.7 monte_carlo.cpp')
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        staged = Path(tmp) / 'monte_trace.cpp'
        vina127_trace.instrument(source, staged)
        staged_text = staged.read_text(encoding='utf-8')
    patched = _replace_unique(staged_text, CPP_HUNT_OLD, CPP_HUNT_NEW, 'cpp hunt guard')
    return dict(mode='cpp', source=str(source), output=str(dest),
                input_sha256=input_sha256, output_sha256=_write_exclusive(dest, patched))


def instrument_rust(source: Path, dest: Path, source_sha256: str) -> dict:
    source, dest = _prepare(source, dest)
    if not isinstance(source_sha256, str) or not SHA256_RE.fullmatch(source_sha256):
        raise ValueError('source_sha256 must be a 64-character lowercase hex SHA-256 digest')
    raw = source.read_bytes()
    input_sha256 = _sha256(raw)
    if input_sha256 != source_sha256:
        raise ValueError(f'source SHA-256 mismatch: expected {source_sha256}, got {input_sha256}')
    patched = _replace_unique(raw.decode('utf-8'), RUST_HUNT_OLD, RUST_HUNT_NEW, 'rust hunt guard')
    patched = _replace_unique(patched, RUST_RETURN, RUST_FOOTER + RUST_RETURN, 'rust chain return')
    return dict(mode='rust', source=str(source), output=str(dest),
                input_sha256=input_sha256, output_sha256=_write_exclusive(dest, patched))


def main(argv=None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('cpp', 'rust'))
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--source-sha256', help='required 64-hex SHA-256 pin for rust mode')
    args = parser.parse_args(argv)
    if args.mode == 'cpp':
        if args.source_sha256 is not None:
            parser.error('--source-sha256 is only supported for rust mode')
        receipt = instrument_cpp(args.source, args.output)
    else:
        if not args.source_sha256:
            parser.error('--source-sha256 is required for rust mode')
        receipt = instrument_rust(args.source, args.output, args.source_sha256)
    print(json.dumps(receipt, sort_keys=True))
    return receipt


if __name__ == '__main__':
    main()
