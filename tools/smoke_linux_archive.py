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

from stage_linux import FIXTURE, SYSTEM_LIBS, check_fixture_score, file_digest
from release.notices import (BYTEMUCK_LICENSE_SHA256, BYTEMUCK_VERSION,
                             CUDA_RUST_LICENSE_SHA256, DEVICE_LOCK, ROTAMER_DATA,
                             ROTAMER_SUMS_SHA256, device_notice_receipt)


def _sha256_hex(value, label):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError(f"{label} must be a lowercase SHA-256 digest")
    return value


def verify_kernel_consistency(manifest, kernel_manifest_bytes):
    if not isinstance(manifest, dict):
        raise ValueError("provenance.json must be a JSON object")
    kernel_manifest = json.loads(kernel_manifest_bytes.decode("utf-8"))
    if not isinstance(kernel_manifest, dict):
        raise ValueError("kernel-manifest.json must be a JSON object")
    if type(kernel_manifest.get("schema_version")) is not int or kernel_manifest["schema_version"] != 1:
        raise ValueError("unsupported kernel-manifest.json schema_version")
    ptx_sha = _sha256_hex(kernel_manifest.get("ptx_sha256"), "kernel-manifest.json ptx_sha256")
    source_sha = _sha256_hex(kernel_manifest.get("source_sha256"), "kernel-manifest.json source_sha256")
    if _sha256_hex(manifest.get("ptx_sha256"), "provenance.json ptx_sha256") != ptx_sha:
        raise ValueError("kernel-manifest.json ptx_sha256 differs from staging provenance")
    if _sha256_hex(manifest.get("kernel_source_sha256"), "provenance.json kernel_source_sha256") != source_sha:
        raise ValueError("kernel-manifest.json source_sha256 differs from staging provenance")
    if "kernel_manifest_sha256" in manifest:
        expected_manifest_sha = _sha256_hex(
            manifest["kernel_manifest_sha256"], "provenance.json kernel_manifest_sha256"
        )
        if hashlib.sha256(kernel_manifest_bytes).hexdigest() != expected_manifest_sha:
            raise ValueError("kernel-manifest.json differs from staging provenance")
    source_files = kernel_manifest.get("source_files")
    if not isinstance(source_files, dict) or not source_files:
        raise ValueError("kernel-manifest.json source_files must be a non-empty object")
    source_lines = []
    for name, digest in source_files.items():
        if not isinstance(name, str) or not name or "\\" in name or any(
                part in ("", ".", "..") for part in name.split("/")):
            raise ValueError(f"invalid kernel-manifest.json source_files path: {name!r}")
        source_lines.append(
            f"{_sha256_hex(digest, f'kernel-manifest.json source_files[{name}]')}  {name}\n"
        )
    if hashlib.sha256("".join(source_lines).encode("utf-8")).hexdigest() != source_sha:
        raise ValueError("kernel-manifest.json source_files differ from source_sha256")
    return kernel_manifest


def verify_device_notices(src, names, kernel_manifest):
    notices = json.load(src.extractfile("third-party-licenses.json"))
    if not isinstance(notices, dict):
        raise ValueError("third-party-licenses.json must be a JSON object")
    if "device" not in notices and DEVICE_LOCK not in names:
        return  # Legacy archive; cannot infer the device notice inventory.
    if DEVICE_LOCK not in names or "device" not in notices:
        raise ValueError("missing device notice receipt or device Cargo.lock")
    receipt = device_notice_receipt(kernel_manifest, src.extractfile(DEVICE_LOCK).read())
    if notices["device"] != receipt:
        raise ValueError("device notice receipt differs from bundled lock and PTX manifest")


def prepare(archive, root):
    binary = root / "ferrumdock"
    with tarfile.open(archive, "r:gz") as src:
        # Read expected regular-file bytes, never archive paths or links.
        entries = src.getmembers()
        names = {member.name for member in entries}
        if len(names) != len(entries) or any(not member.isfile() for member in entries):
            raise ValueError("archive must contain unique regular-file members")
        pinned = {f"licenses/bytemuck-{BYTEMUCK_VERSION}/{name}": digest
                  for name, digest in BYTEMUCK_LICENSE_SHA256.items()}
        pinned["licenses/cuda-rust/LICENSE"] = CUDA_RUST_LICENSE_SHA256
        rotamer_sums = (ROTAMER_DATA / "SHA256SUMS").as_posix()
        rotamer_notices = {name: (ROTAMER_DATA / name).as_posix()
                           for name in ("LICENSE", "UPSTREAM_README.md")}
        required = {"ferrumdock", "kernel-manifest.json", "provenance.json",
                    "SHA256SUMS", "LICENSE", "THIRD_PARTY_NOTICES",
                    "third-party-licenses.json", *pinned,
                    rotamer_sums, *rotamer_notices.values()}
        if required - names:
            raise ValueError(f"missing archive members: {', '.join(sorted(required - names))}")
        # The archive's own checksums can be regenerated. Verify the
        # upstream inventory before using it to check the two packaged notices.
        inventory = src.extractfile(rotamer_sums).read()
        if hashlib.sha256(inventory).hexdigest() != ROTAMER_SUMS_SHA256:
            raise ValueError(f"archive member differs from the pinned text: {rotamer_sums}")
        upstream = {name: digest for digest, name in
                    (line.split("  ") for line in inventory.decode("ascii").splitlines())}
        for name, path in rotamer_notices.items():
            pinned[path] = upstream[name]
        for name, digest in pinned.items():
            if hashlib.sha256(src.extractfile(name).read()).hexdigest() != digest:
                raise ValueError(f"archive member differs from the pinned text: {name}")
        checksums = src.extractfile("SHA256SUMS").read().decode("ascii").splitlines()
        digests = {}
        for member in entries:
            if member.name == "SHA256SUMS":
                continue
            digests[member.name] = hashlib.sha256(src.extractfile(member).read()).hexdigest()
        expected = [f"{digest}  {name}" for name, digest in digests.items()]
        if sorted(checksums) != sorted(expected):
            raise ValueError("archive members differ from SHA256SUMS")
        manifest = json.load(src.extractfile("provenance.json"))
        kernel_manifest = verify_kernel_consistency(manifest, src.extractfile("kernel-manifest.json").read())
        verify_device_notices(src, names, kernel_manifest)
        # The versioned package records the host lock digest but omits the host lockfile.
        schema = manifest.get("schema")
        if schema not in ("fd-linux-internal-stage-v1", "fd-linux-package-v1"):
            raise ValueError("unsupported provenance.json schema")
        if schema == "fd-linux-package-v1" and any(
                key in manifest for key in ("git_tree", "tracked_modified", "tracked_diff_sha256")):
            revision = manifest.get("revision")
            tree = manifest.get("git_tree")
            modified = manifest.get("tracked_modified")
            dirty = manifest.get("dirty")
            if (not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}(?:[0-9a-f]{24})?", revision)
                    or not isinstance(tree, str) or len(tree) != len(revision)
                    or not re.fullmatch(r"[0-9a-f]+", tree)
                    or type(modified) is not bool or type(dirty) is not bool or (modified and not dirty)):
                raise ValueError("inconsistent versioned-package Git source receipt")
            diff = _sha256_hex(manifest.get("tracked_diff_sha256"), "provenance.json tracked_diff_sha256")
            if modified != (diff != hashlib.sha256(b"").hexdigest()):
                raise ValueError("tracked diff digest disagrees with tracked_modified")
        lock_sha = _sha256_hex(manifest.get("lock_sha256"), "provenance.json lock_sha256")
        if schema == "fd-linux-internal-stage-v1" and "Cargo.lock" not in digests:
            raise ValueError("missing archive members: Cargo.lock")
        if "Cargo.lock" in digests and digests["Cargo.lock"] != lock_sha:
            raise ValueError("Cargo.lock differs from staging provenance")
        binary.write_bytes(src.extractfile("ferrumdock").read())
    if manifest.get("binary_sha256") != file_digest(binary):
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
    for name in ("receptor", "ligand"):
        for suffix in (".fdmol", ".pdbqt"):
            shutil.copyfile(FIXTURE / (name + suffix), fixtures / (name + suffix))
    return manifest


def check(prefix, *args, code=0):
    result = subprocess.run([*prefix, "/ferrumdock", *args], text=True, capture_output=True, timeout=40)
    if result.returncode != code:
        raise ValueError(f"{args} exited {result.returncode} (expected {code}): {result.stderr}")
    return result.stdout


def exercise(prefix, manifest):
    check(prefix, "--help")
    status = check(prefix, "status").splitlines()
    cpu = json.loads(check(prefix, "doctor", "--backend", "cpu", "--json"))
    if (cpu.get("discovery") != "not_probed"
            or cpu.get("source_revision") != manifest["revision"]
            or not isinstance(cpu.get("ptx"), dict)
            or cpu["ptx"].get("sha256") != manifest["ptx_sha256"]):
        raise ValueError("unexpected CPU diagnosis, build identity, or bundled PTX digest")
    # Internal staging always requires a clean tree. The versioned package
    # permits explicitly dirty builds for validation, never relabel them clean.
    internal = manifest.get('schema') == 'fd-linux-internal-stage-v1'
    dirty = manifest.get('dirty', False if internal else None)
    identity = [line for line in status if line.startswith(('build_revision = ', 'build_dirty = '))]
    if (type(dirty) is not bool or (internal and dirty)
            or not re.fullmatch(r'[0-9a-f]{40}(?:[0-9a-f]{24})?', str(manifest['revision']))
            or identity != [f"build_revision = {manifest['revision']}", f"build_dirty = {str(dirty).lower()}"]):
        raise ValueError('binary build status differs from archive provenance')
    for args, code in [((), 0), (("--backend", "cuda"), 1), (("--smoke",), 1)]:
        report = json.loads(check(prefix, "doctor", "--json", *args, code=code))
        if report["problem"]["kind"] != "missing_driver" or report["module_load"] != "not_probed":
            raise ValueError("expected missing driver without module load")
    inputs = ("--receptor", "/fixtures/receptor.fdmol", "--ligand", "/fixtures/ligand.fdmol")
    score = check(prefix, "score-complex", "--backend", "cpu", "--mode", "direct", *inputs)
    check_fixture_score(score)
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
