"""Verify and unpack the two private candidate bundles into a fresh local directory."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import tarfile
import tempfile


RESULTS = Path(__file__).resolve().parents[1]
SOURCES = {
    "full": RESULTS / "search_vs_scoring_full_2026-12-09/environment.json",
    "sweep": RESULTS / "cuda_budget_sweep_2026-12-09/environment-c128-s30.json",
}


def extract_verified(archive, expected, destination):
    with archive.open("rb") as stream:
        if archive.stat().st_size != expected["bytes"] or hashlib.file_digest(stream, "sha256").hexdigest() != expected["sha256"]:
            raise ValueError("private bundle differs from the merged evidence digest")
        stream.seek(0)
        with tarfile.open(fileobj=stream, mode="r|xz") as members:
            for member in members:
                path = PurePosixPath(member.name)
                if not member.isfile() or path.is_absolute() or not path.parts or ".." in path.parts:
                    raise ValueError("private bundle contains a nonlocal or nonregular entry")
                target = destination.joinpath(*path.parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                with members.extractfile(member) as source, target.open("xb") as sink:
                    shutil.copyfileobj(source, sink)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", type=Path, required=True)
    parser.add_argument("--sweep", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="frozen-poses-", dir=args.out.parent) as scratch:
        staged = Path(scratch) / "extracted"
        staged.mkdir(mode=0o700)
        for name, evidence in SOURCES.items():
            expected = json.loads(evidence.read_text())["private_evidence_bundle"]
            extract_verified(getattr(args, name), expected, staged / name)
        staged.rename(args.out)


if __name__ == "__main__":
    main()
