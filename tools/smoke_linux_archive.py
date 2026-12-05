#!/usr/bin/env python3
"""Run the staged executable inside a minimal, read-only, driver-free root."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
import tempfile
import uuid

from stage_linux import ROOT, SYSTEM_LIBS, file_digest


def prepare(archive, root):
    binary = root / "ferrumdock"
    with tarfile.open(archive, "r:gz") as src:
        # Extract only expected regular-file bytes, never archive paths or links.
        for name in ("ferrumdock", "provenance.json", "SHA256SUMS"):
            if not src.getmember(name).isfile():
                raise ValueError(f"missing regular file {name}")
        binary.write_bytes(src.extractfile("ferrumdock").read())
        manifest = json.load(src.extractfile("provenance.json"))
        checksums = src.extractfile("SHA256SUMS").read().decode().splitlines()
        for member in src.getmembers():
            if member.name == "SHA256SUMS":
                continue
            if not member.isfile():
                raise ValueError(f"unexpected non-file member {member.name}")
            digest = hashlib.sha256(src.extractfile(member).read()).hexdigest()
            if f"{digest}  {member.name}" not in checksums:
                raise ValueError(f"checksum mismatch for {member.name}")
    if manifest["binary_sha256"] != file_digest(binary):
        raise ValueError("binary differs from staging provenance")
    binary.chmod(0o555)
    ldd = subprocess.check_output(["ldd", binary], env={**os.environ, "LC_ALL": "C"}, text=True)
    for line in ldd.splitlines():
        if "linux-vdso" in line:
            continue
        match = re.fullmatch(r"\s*(?:\S+ => )?(/\S+) \(0x[\da-fA-F]+\)\s*", line)
        if not match or Path(match[1]).name not in SYSTEM_LIBS:
            raise ValueError(f"unexpected runtime resolution: {line}")
        dest = root / match[1].lstrip("/")
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(match[1], dest)
        dest.chmod(0o555)
    fixtures = root / "fixtures"
    fixtures.mkdir()
    for name in ("mini_receptor", "rigid_ligand"):
        for suffix in (".fdmol", ".pdbqt"):
            shutil.copyfile(ROOT / "fixtures" / (name + suffix), fixtures / (name + suffix))
    return manifest


def check(prefix, *args, code=0):
    result = subprocess.run([*prefix, "/ferrumdock", *args], text=True, capture_output=True, timeout=40)
    if result.returncode != code:
        raise ValueError(f"{args} exited {result.returncode} (expected {code}): {result.stderr}")
    return result.stdout


def exercise(prefix, manifest):
    check(prefix, "--help")
    check(prefix, "status")
    cpu = json.loads(check(prefix, "doctor", "--backend", "cpu", "--json"))
    if cpu["discovery"] != "not_probed" or cpu["source_revision"] != manifest["revision"]:
        raise ValueError("unexpected CPU diagnosis or build identity")
    for args, code in [((), 0), (("--backend", "cuda"), 1), (("--smoke",), 1)]:
        report = json.loads(check(prefix, "doctor", "--json", *args, code=code))
        if report["problem"]["kind"] != "missing_driver" or report["module_load"] != "not_probed":
            raise ValueError("expected missing driver without module load")
    inputs = ("--receptor", "/fixtures/mini_receptor.fdmol", "--ligand", "/fixtures/rigid_ligand.fdmol")
    score = check(prefix, "score-complex", "--backend", "cpu", "--mode", "direct", *inputs)
    if "reported_score = " not in score:
        raise ValueError("missing prepared score")
    check(prefix, "score-complex", "--backend", "cuda", "--mode", "grid", *inputs, code=1)


def run(archive, engine):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "root"
        root.mkdir()
        manifest = prepare(archive, root)
        if engine == "bwrap":
            exercise(["bwrap", "--clearenv", "--setenv", "HOME", "/", "--setenv", "PATH", "/empty",
                      "--ro-bind", str(root), "/", "--chdir", "/", "--"], manifest)
        else:
            # Import only the staged binary, system ELF dependencies, and fixtures.
            # This avoids pulls and does not include a shell, Rust, Python, or CUDA.
            tag = f"ferrumdock-stage-{uuid.uuid4().hex}"
            with tempfile.TemporaryFile() as image:
                with tarfile.open(fileobj=image, mode="w") as tar:
                    for item in sorted(root.rglob("*")):
                        tar.add(item, arcname=item.relative_to(root), recursive=False)
                image.seek(0)
                subprocess.run(["docker", "image", "import", "-", tag], stdin=image, check=True)
            try:
                exercise(["docker", "run", "--rm", "--network=none", "--read-only",
                          "--cap-drop=ALL", "--user=65534:65534", "--env=HOME=/", tag], manifest)
            finally:
                subprocess.run(["docker", "image", "rm", tag], check=True)
        print(f"Driver-free prepared CPU and explicit CUDA failure checks passed: {file_digest(archive)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--engine", choices=("docker", "bwrap"), default="docker")
    args = parser.parse_args()
    try:
        run(args.archive.resolve(), args.engine)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        parser.exit(1, f"archive check failed: {exc}\n")
