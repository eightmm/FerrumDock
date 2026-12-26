#!/usr/bin/env python3
"""Offline scale preflight for existing fd-prepared-library-v2 directories.

Accept multiple shards (each limited to 100,000 rows and 2 GiB). Check the
manifest and packed payload hashes, and count distinct prepared byte pairs and
PDBQT payloads across all shards. Exact content identity cannot establish
chemical uniqueness or replace FerrumDock's prepared graph validation. No
preparation, docking, downloads or synthetic workload generation is performed.
"""

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import stat
import sys
import tempfile

MAX_ROWS = 100_000
MAX_PACK_BYTES = 2 << 30
MAX_MANIFEST_BYTES = 64 << 20
MAX_PATH_BYTES = 4096
MAX_FDMOL_BYTES = 16 << 20
MAX_PDBQT_BYTES = 8 << 20
CHUNK_BYTES = 1 << 20
HEX = re.compile(rb"[0-9a-f]{64}")


@contextmanager
def regular_file(path):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise ValueError(f"not a regular file: {path}")
        yield stream


def number(value):
    if not value.isdigit() or len(value) > 20:
        raise ValueError("invalid manifest number")
    return int(value)


def field(line, key):
    prefix = key + b" "
    if not line.startswith(prefix):
        raise ValueError(f"expected {key.decode()}")
    return line[len(prefix):]


def digest_payload(pack, length):
    digest = hashlib.sha256()
    while length:
        block = pack.read(min(length, CHUNK_BYTES))
        if not block:
            raise ValueError("truncated pack payload")
        digest.update(block)
        length -= len(block)
    return digest.hexdigest().encode("ascii")


def inspect_shard(root, db):
    with regular_file(root / "prepared-library.manifest") as manifest, regular_file(
        root / "prepared-library.pack"
    ) as pack:
        if os.fstat(manifest.fileno()).st_size > MAX_MANIFEST_BYTES:
            raise ValueError("manifest exceeds byte limit")

        def line():
            raw = manifest.readline(MAX_PATH_BYTES + 256)
            if not raw.endswith(b"\n") or manifest.tell() > MAX_MANIFEST_BYTES:
                raise ValueError("truncated or oversized manifest line")
            return raw[:-1]

        if line() != b"fd-prepared-library-v2":
            raise ValueError("unsupported manifest version")
        count = number(field(line(), b"rows"))
        size = number(field(line(), b"pack_bytes"))
        expected_hash = field(line(), b"rows_sha256")
        if not 1 <= count <= MAX_ROWS or not 8 <= size <= MAX_PACK_BYTES:
            raise ValueError("manifest row or pack byte count out of bounds")
        if not HEX.fullmatch(expected_hash):
            raise ValueError("invalid rows_sha256")
        if os.fstat(pack.fileno()).st_size != size or pack.read(8) != b"FDPLPAK2":
            raise ValueError("pack size or magic mismatch")

        body = hashlib.sha256()
        db.execute("DELETE FROM paths")
        for ordinal in range(count):
            raw = line()
            body.update(raw + b"\n")
            fields = raw.split(b" ", 7)
            if len(fields) != 8 or fields[0] != b"row":
                raise ValueError(f"row {ordinal}: malformed")
            _, index, offset, flen, plen, fhash, phash, path = fields
            flen, plen = number(flen), number(plen)
            if (number(index) != ordinal or number(offset) != pack.tell()
                    or not 1 <= flen <= MAX_FDMOL_BYTES
                    or not 1 <= plen <= MAX_PDBQT_BYTES
                    or pack.tell() + flen + plen > size
                    or not HEX.fullmatch(fhash) or not HEX.fullmatch(phash)
                    or not 1 <= len(path) <= MAX_PATH_BYTES
                    or not path.endswith(b".fdmol")
                    or any(c < 32 or c > 126 for c in path)
                    or b"\\" in path or b":" in path
                    or any(p in (b"", b".", b"..") for p in path.split(b"/"))):
                raise ValueError(f"row {ordinal}: invalid row metadata")
            if not db.execute("INSERT OR IGNORE INTO paths VALUES (?)", (path,)).rowcount:
                raise ValueError(f"row {ordinal}: duplicate path")
            if digest_payload(pack, flen) != fhash or digest_payload(pack, plen) != phash:
                raise ValueError(f"row {ordinal}: payload hash mismatch")
            db.execute("INSERT OR IGNORE INTO pairs VALUES (?, ?)", (fhash, phash))
            db.execute("INSERT OR IGNORE INTO pdbqt VALUES (?)", (phash,))
        if line() != b"end" or manifest.read(1):
            raise ValueError("missing end marker or trailing manifest data")
        if pack.tell() != size or pack.read(1):
            raise ValueError("rows do not cover pack bytes")
        if body.hexdigest().encode("ascii") != expected_hash:
            raise ValueError("rows_sha256 mismatch")
        return dict(directory=str(root), rows=count, pack_bytes=size,
                    rows_sha256=expected_hash.decode("ascii"))


def inventory(libraries, target, report):
    if target < 1:
        raise ValueError("target must be positive")
    # Disk-backed sets and a fixed SQLite page cache avoid an in-memory hash
    # table growing with the total number of ligands. Only one shard is open.
    with tempfile.TemporaryDirectory(prefix="fd-prepared-scale-") as tmp:
        db = sqlite3.connect(Path(tmp) / "inventory.sqlite")
        try:
            db.execute("PRAGMA cache_size = -4096")
            db.execute("PRAGMA temp_store = FILE")
            db.execute("CREATE TABLE paths (path BLOB PRIMARY KEY) WITHOUT ROWID")
            db.execute("CREATE TABLE pairs (fdmol BLOB, pdbqt BLOB, PRIMARY KEY (fdmol, pdbqt)) WITHOUT ROWID")
            db.execute("CREATE TABLE pdbqt (hash BLOB PRIMARY KEY) WITHOUT ROWID")
            for root in libraries:
                try:
                    with db:
                        shard = inspect_shard(root.resolve(strict=True), db)
                except (OSError, ValueError) as exc:
                    raise ValueError(f"{root}: {exc}") from exc
                report["shards"].append(shard)
            rows = sum(s["rows"] for s in report["shards"])
            pairs = db.execute("SELECT count(*) FROM pairs").fetchone()[0]
            pdbqt = db.execute("SELECT count(*) FROM pdbqt").fetchone()[0]
        finally:
            db.close()
    report.update(rows=rows, pack_bytes=sum(s["pack_bytes"] for s in report["shards"]),
                  unique_pairs=pairs, unique_pdbqt=pdbqt,
                  duplicate_pairs=rows - pairs, duplicate_pdbqt=rows - pdbqt,
                  shortfall=max(0, target - pdbqt))
    if rows != pdbqt:
        raise ValueError("duplicate PDBQT payloads across inventory")
    if pdbqt < target:
        raise ValueError("insufficient distinct prepared payloads for target")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("libraries", nargs="+", type=Path, help="existing v2 library directories")
    parser.add_argument("--target", type=int, default=100_000, help="required distinct payloads (default: 100000)")
    parser.add_argument("--out", type=Path, required=True, help="new JSON report")
    args = parser.parse_args(argv)
    report = dict(schema="fd-prepared-scale-v1", scope="prepared_byte_inventory_only",
                  target=args.target, status="failed", shards=[])
    with args.out.open("x") as stream:
        try:
            inventory(args.libraries, args.target, report)
            report["status"] = "passed"
        except (OSError, ValueError, sqlite3.Error) as exc:
            report["error"] = str(exc)
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print(report.get("error", "prepared inventory passed"), file=sys.stderr)
    return int(report["status"] != "passed")


if __name__ == "__main__":
    sys.exit(main())
