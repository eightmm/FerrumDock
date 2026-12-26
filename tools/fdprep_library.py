"""Library step of the optional offline fdprep CLI.

Splits a .smi or .sdf source into records, prepares each through a caller
callback and packs the results with the native `prepared-library` command.
Any failure rejects the whole build. Publication is the caller's job.
"""
import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path

MAX_RECORDS = 100_000  # native prepared-library row limit
MAX_SMILES_LINE_BYTES = 64 * 1024
MAX_SDF_RECORD_BYTES = 4 * 1024 * 1024
LIBRARY_FILES = ("prepared-library.manifest", "prepared-library.pack")
RECEIPT_NAME = "library-receipt.json"


def _lines(stream, limit, digest, number):
    """Yield lines without ever buffering more than `limit` + 1 bytes."""
    while line := stream.readline(limit + 1):
        if len(line) > limit:
            raise ValueError(f"record {number()}: input exceeds {limit} bytes")
        digest.update(line)
        yield line


def _smiles_records(stream, digest):
    """Yield (first source line, data) for each nonblank line."""
    count = 0
    lines = _lines(stream, MAX_SMILES_LINE_BYTES, digest, lambda: count + 1)
    for line_number, line in enumerate(lines, 1):
        if text := line.strip():
            count += 1
            yield line_number, text + b"\n"


def _sdf_records(stream, digest):
    """Yield (first source line, data) for each `$$$$`-delimited record.

    Blank lines are kept because an SDF title line may be blank. A final record
    without a delimiter is yielded; trailing whitespace is not a record.
    """
    count, start, record = 0, 1, bytearray()
    lines = _lines(stream, MAX_SDF_RECORD_BYTES, digest, lambda: count + 1)
    for line_number, line in enumerate(lines, 1):
        record += line
        if len(record) > MAX_SDF_RECORD_BYTES:
            raise ValueError(f"record {count + 1}: input exceeds {MAX_SDF_RECORD_BYTES} bytes")
        if line.startswith(b"$$$$"):
            count += 1
            yield start, bytes(record)
            start, record = line_number + 1, bytearray()
    if record.strip():
        yield start, bytes(record)


def _native(binary, *args):
    try:
        done = subprocess.run(
            [str(binary), "prepared-library", *args],
            capture_output=True, text=True, errors="replace", check=False,
        )
    except OSError as error:
        raise ValueError(f"cannot run native binary {binary}: {error}") from error
    if done.returncode != 0:
        raise ValueError(
            f"native prepared-library {args[0]} failed (exit {done.returncode}): {done.stderr.strip()}"
        )
    return dict(line.split(" = ", 1) for line in done.stdout.splitlines() if " = " in line)


def _file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        while block := stream.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def _prepare_records(source, fmt, work, prepare_one):
    split = _smiles_records if fmt == "smi" else _sdf_records
    digest = hashlib.sha256()
    records = []
    with open(source, "rb") as stream:
        for ordinal, (line, data) in enumerate(split(stream, digest), 1):
            if ordinal > MAX_RECORDS:
                raise ValueError(f"record {ordinal}: source exceeds {MAX_RECORDS} records")
            name = f"ligand-{ordinal:06d}"
            folder = work / name
            try:
                folder.mkdir()
                prepared = prepare_one(data, fmt, folder, name)
                if not isinstance(prepared, dict):
                    raise TypeError("preparation must return a dict")
                json.dumps(prepared, allow_nan=False)
                for output in ("ligand.fdmol", "ligand.pdbqt"):
                    path = folder / output
                    if path.is_symlink() or not path.is_file():
                        raise ValueError(f"preparation did not write a regular {output}")
            except Exception as error:
                raise ValueError(f"record {ordinal} (source line {line}): {error}") from error
            records.append({
                "record": ordinal,
                "row": ordinal - 1,  # zero-based library row
                "id": name,
                "source_line": line,
                "input_sha256": hashlib.sha256(data).hexdigest(),
                "preparation": prepared,
            })
    if not records:
        raise ValueError(f"no records in {source}")
    return records, digest.hexdigest()


def build_library(source: Path, stage: Path, binary: str, prepare_one) -> dict:
    """Fill the empty, unpublished `stage` with a verified library and receipt.

    Returns the receipt. On failure `stage` is left empty.
    """
    source, stage = Path(source), Path(stage).resolve()
    fmt = source.suffix.lower().lstrip(".")
    if fmt not in ("smi", "sdf"):
        raise ValueError(f"library source must be .smi or .sdf: {source}")
    if not source.is_file():
        raise ValueError(f"library source is not a regular file: {source}")
    if not stage.is_dir() or any(stage.iterdir()):
        raise ValueError(f"stage must be an empty directory: {stage}")

    # Loose per-record files live beside the stage and are always discarded.
    with tempfile.TemporaryDirectory(prefix=".fdprep-library-", dir=stage.parent) as scratch:
        work = Path(scratch)
        records, source_sha = _prepare_records(source, fmt, work, prepare_one)
        fdmol_list, packed = work / "fdmol-list.txt", work / "packed"
        fdmol_list.write_text(
            "".join(f"{r['id']}/ligand.fdmol\n" for r in records), encoding="ascii"
        )
        _native(binary, "build", "--fdmol-list", str(fdmol_list), "--out", str(packed))
        try:
            for name in LIBRARY_FILES:
                os.rename(packed / name, stage / name)
            verified = _native(binary, "verify", str(stage))
            if verified.get("verified_rows") != str(len(records)):
                raise ValueError(
                    f"native verify reported {verified.get('verified_rows')} rows, expected {len(records)}"
                )
            receipt = {
                "policy": "fail-closed",
                "source": {"name": source.name, "format": fmt, "sha256": source_sha},
                "record_count": len(records),
                "rows_sha256": verified.get("rows_sha256"),
                "files": {name: _file_sha256(stage / name) for name in LIBRARY_FILES},
                "records": records,
            }
            with open(stage / RECEIPT_NAME, "x", encoding="utf-8") as stream:
                json.dump(receipt, stream, indent=2, sort_keys=True, allow_nan=False)
                stream.write("\n")
        except BaseException:
            for name in (*LIBRARY_FILES, RECEIPT_NAME):
                (stage / name).unlink(missing_ok=True)
            raise
    return receipt
