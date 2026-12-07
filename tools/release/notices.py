"""Collect the license files shared by the two Linux archive builders."""

import hashlib
import json
from pathlib import Path
import re

ROTAMER_COMMIT = "7b0c33dd2885380f44c49ede639d84d5e87abad9"
ROTAMER_DATA = Path(f"crates/fd-chem/data/rotamers/richardson-top8000-{ROTAMER_COMMIT[:8]}")

# Pins the inventory and digests of all embedded tables and their upstream notices.
ROTAMER_SUMS_SHA256 = "c28ca14ed8656a574e9c4d98a64df7a61ce8ff99e88a39a218840f0479a35482"


def json_bytes(value):
    return (json.dumps(value, indent=2, sort_keys=True, ensure_ascii=True) + "\n").encode()


PERMISSIVE_LICENSE_TERMS = {
    "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "CC0-1.0", "LLVM-exception",
    "MIT", "Unicode-3.0",
}


def include_rotamer_notices(root, members):
    directory = root / ROTAMER_DATA
    checksums = (directory / "SHA256SUMS").read_bytes()
    if hashlib.sha256(checksums).hexdigest() != ROTAMER_SUMS_SHA256:
        raise ValueError("Richardson Top8000 SHA256SUMS differs from the pinned manifest")

    notices = {name: (directory / name).read_bytes()
               for name in ("LICENSE", "UPSTREAM_README.md")}
    inputs = {path.name: path.read_bytes() for path in directory.glob("*.csv")}
    inputs.update(notices)
    actual_sums = sorted(f"{hashlib.sha256(data).hexdigest()}  {name}"
                         for name, data in inputs.items())
    if sorted(checksums.decode("ascii").splitlines()) != actual_sums:
        raise ValueError("Richardson Top8000 files differ from their pinned SHA256SUMS")

    notices["SHA256SUMS"] = checksums
    for name, data in notices.items():
        members[(ROTAMER_DATA / name).as_posix()] = (data, 0o644)


def third_party(root, target, metadata):
    members = {name: ((root / name).read_bytes(), 0o644)
               for name in ("LICENSE", "THIRD_PARTY_NOTICES")}
    include_rotamer_notices(root, members)
    rows = []
    blockers = ["bundled Rust PTX: review and include notices from the pinned NVIDIA/cuda-rust checkout"]
    packages = sorted(metadata["packages"], key=lambda p: (p["name"], p["version"]))
    for pkg in packages:
        if pkg["id"] in metadata["workspace_members"]:
            continue
        label = f'{pkg["name"]}-{pkg["version"]}'
        license_expression = pkg["license"]
        # Cargo's legacy slash separator meant a choice of licenses.
        spdx = license_expression.replace("/", " OR ") if license_expression else None
        row = {key: pkg[key] for key in ("name", "version", "license", "source", "repository")}
        rows.append({**row, "spdx_expression": spdx})
        terms = set(re.findall(r"[A-Za-z0-9][A-Za-z0-9.+-]*", spdx or ""))
        if not terms or terms - PERMISSIVE_LICENSE_TERMS - {"AND", "OR", "WITH"}:
            blockers.append(f'{label}: review license {pkg["license"] or "unknown"}')

        directory = Path(pkg["manifest_path"]).parent
        texts = {
            path for path in directory.rglob("*")
            if path.is_file() and re.match(
                r"^(?:LICEN[SC]E|COPYING|COPYRIGHT|NOTICE|UNLICENSE|APACHEL)(?:$|[.-])",
                path.name, re.IGNORECASE,
            )
        }
        if pkg["license_file"]:
            texts.add(directory / pkg["license_file"])
        if not texts and label == "flatbuffers-25.12.19" and pkg["source"] == (
                "registry+https://github.com/rust-lang/crates.io-index"):
            # The registry crate omits the exact upstream Apache text. See THIRD_PARTY_NOTICES.
            members[f"licenses/{label}/LICENSE"] = members["LICENSE"]
        elif not texts:
            blockers.append(f"{label}: no license or notice text found in cached crate source")
        for path in sorted(texts):
            relative = path.resolve().relative_to(directory.resolve()).as_posix()
            members[f"licenses/{label}/{relative}"] = (path.read_bytes(), 0o644)
    members["third-party-licenses.json"] = (
        json_bytes({"target": target, "packages": rows, "fd013_review_blockers": blockers}), 0o644
    )
    return members, blockers
