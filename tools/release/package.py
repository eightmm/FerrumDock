#!/usr/bin/env python3
"""Build the internal FerrumDock Linux x86-64 distribution artifact."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stage_linux import (  # noqa: E402
    FIXTURE, ROOT, TARGET, TOOLCHAIN, archive, check_fixture_score, elf_info,
    file_digest, kernel_identity, output,
)

from release.notices import json_bytes, third_party  # noqa: E402

CARGO = ["cargo", f"+{TOOLCHAIN}"]
KERNEL_MANIFEST = ROOT / "kernels/rust-ptx/manifest.json"
NOTICE = Path(__file__).with_name("NOTICE.txt")


def source_state():
    # Git walks upward, so a source export inside another worktree would
    # inherit that parent's revision. Require this ROOT to be the top level.
    top, revision, tree = output(
        "git", "rev-parse", "--show-toplevel", "HEAD", "HEAD^{tree}", cwd=ROOT,
    ).splitlines()
    if Path(top).resolve() != ROOT:
        raise ValueError(f"Git worktree root {top} is not the source root {ROOT}; "
                         "cannot identify the binary revision")
    diff = subprocess.check_output(
        ["git", "diff", "--binary", "--no-color", "--no-ext-diff", "--no-textconv",
         "--ignore-submodules=none", revision, "--"],
        cwd=ROOT,
    )
    return {
        "revision": revision,
        "git_tree": tree,
        "tracked_modified": bool(diff),
        "tracked_diff_sha256": hashlib.sha256(diff).hexdigest(),
    }


def build_environment(revision, dirty, epoch, target_dir):
    # Explicit baseline flags override caller and Cargo target settings.
    env = {
        key: value for key, value in os.environ.items()
        if not (
            key in {"RUSTFLAGS", "TARGET_CFLAGS", "TARGET_CXXFLAGS"}
            or key.startswith(("CFLAGS_", "CXXFLAGS_"))
        )
    }
    env.update({
        "LC_ALL": "C",
        "CARGO_TARGET_DIR": str(target_dir),
        "CARGO_ENCODED_RUSTFLAGS": "\x1f".join([
            "-C", "target-cpu=x86-64",
            "--remap-path-prefix", f"{ROOT}=/ferrumdock",
            "--remap-path-prefix", f"{target_dir}=/ferrumdock-target",
        ]),
        "CFLAGS": "-O2 -march=x86-64",
        "CXXFLAGS": "-O2 -march=x86-64",
        "SOURCE_DATE_EPOCH": str(epoch),
        "FD_BUILD_REVISION": revision,
        "FD_PACKAGE_DIRTY": str(dirty).lower(),
    })
    return env


def build_package(out_dir, target_dir):
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        raise ValueError(f"packaging requires a {TARGET} build host")
    if out_dir.exists():
        raise ValueError(f"output directory already exists: {out_dir}")

    rustc = output("rustc", f"+{TOOLCHAIN}", "-vV")
    if f"release: {TOOLCHAIN}" not in rustc.splitlines() or f"host: {TARGET}" not in rustc.splitlines():
        raise ValueError(f"expected pinned Rust {TOOLCHAIN} for {TARGET}")

    source = source_state()
    revision = source["revision"]
    dirty = (
        bool(output("git", "status", "--porcelain", "--untracked-files=normal", cwd=ROOT))
        or source["tracked_modified"]
    )
    epoch_text = os.environ.get(
        "SOURCE_DATE_EPOCH", output("git", "show", "-s", "--format=%ct", revision, cwd=ROOT)
    )
    if not re.fullmatch(r"[0-9]+", epoch_text) or int(epoch_text) > 0o77777777777:
        raise ValueError("SOURCE_DATE_EPOCH must be a non-negative ustar-compatible integer")
    epoch = int(epoch_text)
    source_hash, ptx_hash = kernel_identity(ROOT)
    env = build_environment(revision, dirty, epoch, target_dir)
    metadata = json.loads(output(*CARGO, "metadata", "--locked", "--offline",
                                 "--format-version=1", "--filter-platform", TARGET, env=env))
    version = next(pkg["version"] for pkg in metadata["packages"] if pkg["name"] == "fd-cli")
    filename = f"ferrumdock-{version}-x86_64-linux-gnu.tar.gz"
    members, blockers = third_party(ROOT, TARGET, metadata)

    subprocess.run([*CARGO, "build", "--release", "--locked", "--offline", "-p", "fd-cli",
                    "--target", TARGET], cwd=ROOT, env=env, check=True)
    binary = target_dir / TARGET / "release/ferrumdock"
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out_dir.parent) as scratch:
        stage = Path(scratch)
        stripped = stage / "ferrumdock"
        subprocess.run(["strip", "--strip-unneeded", "-o", stripped, binary], env=env, check=True)
        linkage = elf_info(stripped)
        runtime = {"HOME": scratch, "PATH": "", "LC_ALL": "C"}
        version_output = output(stripped, "--version", env=runtime, cwd=stage)
        status = output(stripped, "status", env=runtime, cwd=stage)
        expected_identity = f"build_revision = {revision}\nbuild_dirty = {str(dirty).lower()}"
        if f"ferrumdock {version} " not in version_output or expected_identity not in version_output:
            raise ValueError("bundled version did not report expected build identity")
        if expected_identity not in status:
            raise ValueError("bundled status did not report expected build identity")
        doctor = json.loads(output(stripped, "doctor", "--backend", "cpu", "--json",
                                   env=runtime, cwd=stage))
        if (doctor["ptx"]["sha256"], doctor["source_revision"], doctor["discovery"]) != (
                ptx_hash, revision, "not_probed"):
            raise ValueError("bundled PTX or CPU diagnostic identity mismatch")
        check_fixture_score(output(stripped, "score-complex", "--backend", "cpu", "--mode", "direct",
                                   "--receptor", FIXTURE / "receptor.fdmol",
                                   "--ligand", FIXTURE / "ligand.fdmol", env=runtime, cwd=stage))

        provenance = {
            "schema": "fd-linux-package-v1",
            "scope": "internal_validation_only",
            "version": version,
            "revision": revision,
            "git_tree": source["git_tree"],
            "dirty": dirty,
            "tracked_modified": source["tracked_modified"],
            "tracked_diff_sha256": source["tracked_diff_sha256"],
            "rustc": rustc,
            "cargo": output(*CARGO, "--version", env=env),
            "target": TARGET,
            "source_date_epoch": epoch,
            "build_flags": {"rust_target_cpu": "x86-64", "CFLAGS": env["CFLAGS"],
                            "CXXFLAGS": env["CXXFLAGS"]},
            "runtime_linkage": linkage,
            "minimum_glibc_symbol_version": linkage["glibc_symbol_versions"][-1],
            "binary_sha256": file_digest(stripped),
            "lock_sha256": file_digest(ROOT / "Cargo.lock"),
            "kernel_source_sha256": source_hash,
            "kernel_manifest_sha256": file_digest(KERNEL_MANIFEST),
            "ptx_sha256": ptx_hash,
        }
        members.update({
            "ferrumdock": (stripped.read_bytes(), 0o755),
            "kernel-manifest.json": (KERNEL_MANIFEST.read_bytes(), 0o644),
            "NOTICE.txt": (NOTICE.read_bytes(), 0o644),
            "provenance.json": (json_bytes(provenance), 0o644),
            "README.txt": (
                b"FerrumDock internal Linux x86-64 validation artifact.\n"
                b"Verify the archive SHA-256 against a trusted copy before extraction.\n"
                b"From the extracted directory, run sha256sum -c SHA256SUMS.\n"
                b"Run ./ferrumdock --version and ./ferrumdock doctor --backend cpu.\n"
                b"See the project install guide for runtime requirements.\n",
                0o644,
            ),
        })
        checksums = "".join(f"{hashlib.sha256(data).hexdigest()}  {name}\n"
                            for name, (data, _) in sorted(members.items()))
        members["SHA256SUMS"] = (checksums.encode(), 0o644)

        artifacts = stage / "artifacts"
        artifacts.mkdir(mode=0o755)
        archive(artifacts / filename, members, epoch)
        (artifacts / filename).chmod(0o644)
        (artifacts / "provenance.json").write_bytes(members["provenance.json"][0])
        outer_sums = "".join(f"{file_digest(artifacts / name)}  {name}\n"
                             for name in (filename, "provenance.json"))
        (artifacts / "SHA256SUMS").write_text(outer_sums, encoding="ascii")
        if source_state() != source:
            raise ValueError("source HEAD, tree, or tracked diff drifted during packaging")
        artifacts.rename(out_dir)
    print(outer_sums, end="")
    for blocker in blockers:
        print(f"FD-013 review: {blocker}", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "target/release-package",
                        help="new output directory")
    parser.add_argument("--target-dir", type=Path, default=ROOT / "target/release-package-build",
                        help="Cargo build directory")
    args = parser.parse_args()
    try:
        build_package(args.out_dir.resolve(), args.target_dir.resolve())
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        parser.exit(1, f"packaging failed: {exc}\n")


if __name__ == "__main__":
    main()
