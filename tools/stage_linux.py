#!/usr/bin/env python3
"""Build, inspect and stage an internal Linux binary. Produces no public release."""
import argparse
import gzip
import hashlib
import io
import json
import os
import platform
import re
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "fixtures/pdb_complexes/3ptb"
sys.path.insert(0, str(ROOT / "benchmarks"))
from ops_qualification import file_digest, kernel_identity  # noqa: E402
from release.notices import json_bytes, third_party  # noqa: E402

TARGET = "x86_64-unknown-linux-gnu"
TOOLCHAIN = "1.100.1"
# Baseline GNU system libraries only. In particular, a driver/toolkit or
# compression library MUST NOT become an ELF startup dependency.
SYSTEM_LIBS = {
    "libc.so.6", "libm.so.6", "libdl.so.2", "libpthread.so.0", "librt.so.1",
    "libgcc_s.so.1", "ld-linux-x86-64.so.2",
}


def output(*args, env=None, cwd=ROOT):
    return subprocess.check_output(args, cwd=cwd, env=env, text=True).strip()


def source_revision():
    # Git walks upward, so a source export inside another worktree would
    # inherit that parent's revision. Require this ROOT to be the top level.
    top, revision = output("git", "rev-parse", "--show-toplevel", "HEAD").splitlines()
    if Path(top).resolve() != ROOT:
        raise ValueError(f"Git worktree root {top} is not the source root {ROOT}; "
                         "cannot identify the binary revision")
    return revision


def elf_info(binary):
    env = {**os.environ, "LC_ALL": "C"}
    header = output("readelf", "-hW", binary, env=env)
    if not re.search(r"Machine:\s+Advanced Micro Devices X86-64", header):
        raise ValueError("expected a Linux x86-64 ELF executable")
    dynamic = output("readelf", "-dW", binary, env=env)
    needed = sorted(re.findall(r"\(NEEDED\).*?\[(.*?)\]", dynamic))
    if not needed or set(needed) - SYSTEM_LIBS or re.search(r"\((?:RPATH|RUNPATH)\)", dynamic):
        raise ValueError(f"unexpected runtime dependency or search path: {dynamic}")
    versions = output("readelf", "-VW", binary, env=env)
    glibc = sorted(set(re.findall(r"\bGLIBC_(\d+(?:\.\d+)+)\b", versions)),
                   key=lambda v: tuple(map(int, v.split("."))))
    if not glibc:
        raise ValueError("could not measure the linked GLIBC symbol versions")
    return {"needed": needed, "glibc_symbol_versions": glibc}


def check_fixture_score(text):
    # The pinned Vina 1.2.7 fixture records the score to three decimals.
    expected = json.loads((FIXTURE / "vina_reference.json").read_text())["total"]
    match = re.search(r"^reported_score = ([-+.\deE]+)$", text, re.MULTILINE)
    if not match or abs(float(match[1]) - expected) > 0.0005:
        raise ValueError("prepared 3ptb CPU score differs from the pinned reference")


def archive(path, members, epoch):
    # Use a same-directory temporary and atomic no-clobber link. A failed
    # staging run cannot expose half an archive or replace a prior result.
    with tempfile.NamedTemporaryFile(dir=path.parent) as pending:
        with gzip.GzipFile(fileobj=pending, filename="", mode="wb", mtime=0) as compressed:
            with tarfile.open(fileobj=compressed, mode="w", format=tarfile.USTAR_FORMAT) as tar:
                for name, (content, mode) in sorted(members.items()):
                    info = tarfile.TarInfo(name)
                    info.size, info.mode, info.mtime = len(content), mode, epoch
                    tar.addfile(info, io.BytesIO(content))
        pending.flush()
        os.link(pending.name, path)


def stage(path):
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        raise ValueError(f"staging requires a {TARGET} build host")
    if path.exists():
        raise ValueError(f"output already exists: {path}")
    rustc = output("rustc", "-vV")
    if f"release: {TOOLCHAIN}" not in rustc.splitlines() or f"host: {TARGET}" not in rustc.splitlines():
        raise ValueError(f"expected pinned {TOOLCHAIN} {TARGET} compiler")
    revision = source_revision()
    if output("git", "status", "--porcelain", "--untracked-files=normal"):
        raise ValueError("stage from a clean source checkout to identify the binary revision")
    source_hash, ptx_hash = kernel_identity(ROOT)
    env = {**os.environ, "FD_BUILD_REVISION": revision, "FD_PACKAGE_DIRTY": "false",
           "RUSTFLAGS": "-C target-cpu=x86-64",
           "CFLAGS": "-O2 -march=x86-64", "CXXFLAGS": "-O2 -march=x86-64"}
    env.pop("CARGO_ENCODED_RUSTFLAGS", None)
    metadata = json.loads(output("cargo", "metadata", "--locked", "--offline",
                                 "--format-version=1", "--filter-platform", TARGET, env=env))
    members, blockers = third_party(ROOT, TARGET, metadata)
    subprocess.run(["cargo", "build", "--release", "--locked", "--offline", "-p", "fd-cli"],
                   cwd=ROOT, env=env, check=True)
    binary = Path(metadata["target_directory"]) / "release/ferrumdock"
    linkage = elf_info(binary)
    # Execute the same binary with no executable search path and no CUDA
    # discovery in a fresh working directory. Clean-root checks are separate.
    with tempfile.TemporaryDirectory() as scratch:
        runtime = {"HOME": scratch, "PATH": "", "LC_ALL": "C"}
        doctor = json.loads(output(binary, "doctor", "--backend", "cpu", "--json", env=runtime, cwd=scratch))
        if (doctor["ptx"]["sha256"], doctor["source_revision"], doctor["discovery"]) != (
                ptx_hash, revision, "not_probed"):
            raise ValueError("binary identity or CPU driver-independence check failed")
        scored = output(binary, "score-complex", "--backend", "cpu", "--mode", "direct",
                        "--receptor", FIXTURE / "receptor.fdmol",
                        "--ligand", FIXTURE / "ligand.fdmol", env=runtime, cwd=scratch)
        check_fixture_score(scored)
    members.update({
        "ferrumdock": (binary.read_bytes(), 0o755),
        "support-matrix.md": ((ROOT / "docs/release-checklist.md").read_bytes(), 0o644),
        "kernel-manifest.json": ((ROOT / "kernels/rust-ptx/manifest.json").read_bytes(), 0o644),
        "Cargo.lock": ((ROOT / "Cargo.lock").read_bytes(), 0o644),
    })
    packages = [{key: p[key] for key in ("name", "version", "license", "source")}
                for p in metadata["packages"]]
    manifest = {"schema": "fd-linux-internal-stage-v1", "scope": "internal_validation_only",
                "revision": revision, "target": TARGET, "rustc": rustc,
                "build_flags": {key: env[key] for key in ("RUSTFLAGS", "CFLAGS", "CXXFLAGS")},
                "runtime_linkage": linkage, "binary_sha256": file_digest(binary),
                "lock_sha256": hashlib.sha256(members["Cargo.lock"][0]).hexdigest(),
                "kernel_source_sha256": source_hash,
                "kernel_manifest_sha256": hashlib.sha256(members["kernel-manifest.json"][0]).hexdigest(),
                "ptx_sha256": ptx_hash, "cargo_packages": sorted(packages, key=lambda p: (p["name"], p["version"]))}
    members["provenance.json"] = (json_bytes(manifest), 0o644)
    members["README.txt"] = (b"FerrumDock internal Linux x86_64 validation artifact.\n"
                              b"Verify with sha256sum -c SHA256SUMS in the extracted directory.\n"
                              b"Run ./ferrumdock doctor --backend cpu or ./ferrumdock --help.\n"
                              b"On an assigned NVIDIA device: ./ferrumdock doctor --backend cuda --smoke.\n"
                              b"See support-matrix.md for evidence. Public distribution requires FD-013 review.\n", 0o644)
    sums = "".join(f"{hashlib.sha256(data).hexdigest()}  {name}\n"
                   for name, (data, _) in sorted(members.items()))
    members["SHA256SUMS"] = (sums.encode(), 0o644)
    archive(path, members, int(output("git", "show", "-s", "--format=%ct", revision)))
    print(f"{file_digest(path)}  {path}")
    for blocker in blockers:
        print(f"FD-013 review: {blocker}", file=sys.stderr)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    try:
        stage(parser.parse_args().archive.resolve())
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"staging failed: {exc}\n")
