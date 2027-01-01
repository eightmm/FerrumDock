"""Test notice collection without fetching dependencies or building a binary."""

import hashlib
import io
import json
from pathlib import Path
import re
import shutil
import sys
import tarfile
import tempfile
import unittest

from notices import (BYTEMUCK_LICENSE_DIR, BYTEMUCK_LICENSE_SHA256, CUDA_RUST_COMMIT,
                     CUDA_RUST_LICENSE, CUDA_RUST_LICENSE_SHA256, ROTAMER_DATA, third_party)

ROOT = Path(__file__).resolve().parents[2]
TARGET = "x86_64-unknown-linux-gnu"


class NoticesTest(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.manifest = self.root / "kernels/rust-ptx/manifest.json"
        self.cuda_license = self.root / CUDA_RUST_LICENSE
        for name in ("LICENSE", "THIRD_PARTY_NOTICES", "kernels/rust-ptx/manifest.json",
                     CUDA_RUST_LICENSE, "device/fd-cuda-kernels/Cargo.lock",
                     *(BYTEMUCK_LICENSE_DIR / text for text in BYTEMUCK_LICENSE_SHA256)):
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            (self.root / name).write_bytes((ROOT / name).read_bytes())
        self.rotamer_data = self.root / ROTAMER_DATA
        shutil.copytree(ROOT / ROTAMER_DATA, self.rotamer_data)
        self.metadata = {"packages": [], "workspace_members": []}

    def test_locked_package_texts_and_flatbuffers_fallback(self):
        source = "registry+https://github.com/rust-lang/crates.io-index"
        for name, version, license_expression in (
            ("example", "0.1.0", "MIT/Apache-2.0"),
            ("flatbuffers", "25.12.19", "Apache-2.0"),
            ("flatbuffers", "25.12.20", "Apache-2.0"),
        ):
            directory = self.root / f"{name}-{version}"
            directory.mkdir()
            self.metadata["packages"].append({
                "id": directory.name, "name": name, "version": version, "license": license_expression,
                "source": source, "repository": f"https://example.com/{name}",
                "manifest_path": directory / "Cargo.toml", "license_file": None,
            })
        (self.root / "example-0.1.0/NOTICE.txt").write_bytes(b"Upstream notice\n")
        members, blockers = third_party(self.root, TARGET, self.metadata)
        self.assertEqual(members["licenses/example-0.1.0/NOTICE.txt"][0], b"Upstream notice\n")
        self.assertEqual(members["licenses/flatbuffers-25.12.19/LICENSE"], members["LICENSE"])
        self.assertNotIn("licenses/flatbuffers-25.12.20/LICENSE", members)
        self.assertTrue(any(blocker.startswith("flatbuffers-25.12.20") for blocker in blockers))
        row = json.loads(members["third-party-licenses.json"][0])["packages"][0]
        self.assertEqual(row, {"name": "example", "version": "0.1.0", "source": source,
                               "repository": "https://example.com/example", "license": "MIT/Apache-2.0",
                               "spdx_expression": "MIT OR Apache-2.0"})

    def test_cuda_rust_license_is_packaged_and_review_stays_open(self):
        members, blockers = third_party(self.root, TARGET, self.metadata)
        data, mode = members["licenses/cuda-rust/LICENSE"]
        self.assertEqual((data, mode), ((ROOT / CUDA_RUST_LICENSE).read_bytes(), 0o644))
        self.assertEqual(hashlib.sha256(data).hexdigest(), CUDA_RUST_LICENSE_SHA256)
        self.assertIn("bundled Rust PTX: review and include notices from the pinned "
                      "NVIDIA/cuda-rust checkout", blockers)
        self.assertIn("isolated device lockfile: review licenses and notices of the packages in "
                      "device/fd-cuda-kernels/Cargo.lock", blockers)
        self.assertTrue(any(reason.startswith("CUDA libdevice:") for reason in blockers))
        self.assertTrue(any(reason.startswith("Rust toolchains:") for reason in blockers))
        self.assertEqual(json.loads(members["third-party-licenses.json"][0])["fd013_review_blockers"],
                         blockers)

    def test_cuda_rust_license_rejects_missing_or_changed_text(self):
        self.cuda_license.write_bytes(self.cuda_license.read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "cuda-rust LICENSE differs"):
            third_party(self.root, TARGET, self.metadata)
        self.cuda_license.unlink()
        with self.assertRaises(FileNotFoundError):
            third_party(self.root, TARGET, self.metadata)

    def test_cuda_rust_license_rejects_wrong_manifest_pin(self):
        manifest = json.loads(self.manifest.read_bytes())
        manifest["cuda_rust_commit"] = "0" * 40
        self.manifest.write_text(json.dumps(manifest), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "revision differs"):
            third_party(self.root, TARGET, self.metadata)

    def test_cuda_rust_pin_matches_device_lockfile(self):
        lock = (ROOT / "device/fd-cuda-kernels/Cargo.lock").read_text(encoding="utf-8")
        pins = re.findall(r'"git\+https://github\.com/NVIDIA/cuda-rust\.git\?rev=(\w+)#(\w+)"', lock)
        self.assertTrue(pins)
        self.assertEqual(set(pins), {(CUDA_RUST_COMMIT, CUDA_RUST_COMMIT)})

    def test_device_notice_receipt_links_manifest_and_full_lock(self):
        members, _ = third_party(self.root, TARGET, self.metadata)
        lock = members['device/fd-cuda-kernels/Cargo.lock'][0]
        receipt = json.loads(members['third-party-licenses.json'][0])['device']
        manifest = json.loads(self.manifest.read_bytes())
        self.assertEqual(receipt['cargo_lock_sha256'], hashlib.sha256(lock).hexdigest())
        self.assertEqual(receipt['cuda_rust_commit'], manifest['cuda_rust_commit'])
        self.assertEqual(receipt['rustup_toolchain'], manifest['rustup_toolchain'])
        self.assertEqual(receipt['libdevice_sha256'], manifest['libdevice_sha256'])
        self.assertEqual({p['version'] for p in receipt['packages'] if p['name'] == 'syn'},
                         {'2.0.119', '3.0.10'})

    def test_device_lock_hash_and_git_pin_must_both_match(self):
        lock = self.root / 'device/fd-cuda-kernels/Cargo.lock'
        original = lock.read_bytes()
        lock.write_bytes(original + b'\n')
        with self.assertRaisesRegex(ValueError, 'device lockfile differs from the PTX manifest'):
            third_party(self.root, TARGET, self.metadata)
        revised = original.replace(('#' + CUDA_RUST_COMMIT).encode(), b'#' + b'0'*40, 1)
        lock.write_bytes(revised)
        manifest = json.loads(self.manifest.read_bytes())
        manifest['source_files']['Cargo.lock'] = hashlib.sha256(revised).hexdigest()
        self.manifest.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, 'cuda-rust lockfile revision differs'):
            third_party(self.root, TARGET, self.metadata)

    def test_device_archive_receipt_rejects_self_consistent_tar_rewrites(self):
        sys.path.insert(0, str(ROOT / 'tools'))
        self.addCleanup(sys.path.remove, str(ROOT / 'tools'))
        from smoke_linux_archive import verify_device_notices

        members, _ = third_party(self.root, TARGET, self.metadata)
        lock_name = 'device/fd-cuda-kernels/Cargo.lock'
        notices_name = 'third-party-licenses.json'
        lock = members[lock_name][0]
        notices = members[notices_name][0]
        manifest = json.loads(self.manifest.read_bytes())
        change = json.loads(notices)
        change['device']['libdevice_sha256'] = '0' * 64
        for texts, error in (
            ({notices_name: notices, lock_name: lock}, None),
            ({notices_name: b'{}'}, None),  # Backward-compatible legacy archive.
            ({notices_name: notices}, 'missing device notice receipt or device Cargo.lock'),
            ({notices_name: b'{}', lock_name: lock}, 'missing device notice receipt or device Cargo.lock'),
            ({notices_name: json.dumps(change).encode(), lock_name: lock}, 'device notice receipt differs'),
            ({notices_name: notices, lock_name: lock + b'\n'}, 'device lockfile differs'),
        ):
            with self.subTest(error=error, members=list(texts)):
                data = io.BytesIO()
                with tarfile.open(fileobj=data, mode='w') as tar:
                    for name, text in texts.items():
                        info = tarfile.TarInfo(name)
                        info.size = len(text)
                        tar.addfile(info, io.BytesIO(text))
                data.seek(0)
                with tarfile.open(fileobj=data, mode='r') as tar:
                    if error:
                        with self.assertRaisesRegex(ValueError, error):
                            verify_device_notices(tar, texts.keys(), manifest)
                    else:
                        verify_device_notices(tar, texts.keys(), manifest)

    def test_archive_smoke_requires_cuda_rust_license(self):
        sys.path.insert(0, str(ROOT / "tools"))
        self.addCleanup(sys.path.remove, str(ROOT / "tools"))
        from smoke_linux_archive import prepare

        members, _ = third_party(self.root, TARGET, self.metadata)
        archive = self.root / "archive.tar.gz"
        with tarfile.open(archive, "w:gz") as out:
            for name in ("ferrumdock", "kernel-manifest.json", "provenance.json",
                         "SHA256SUMS", *members):
                if name != "licenses/cuda-rust/LICENSE":
                    out.addfile(tarfile.TarInfo(name))
        with self.assertRaisesRegex(ValueError,
                                    "missing archive members: licenses/cuda-rust/LICENSE$"):
            prepare(archive, self.root)

    def test_bytemuck_licenses_are_packaged(self):
        members, _ = third_party(self.root, TARGET, self.metadata)
        for name, digest in BYTEMUCK_LICENSE_SHA256.items():
            data, mode = members[f"licenses/bytemuck-1.25.2/{name}"]
            self.assertEqual((data, mode), ((ROOT / BYTEMUCK_LICENSE_DIR / name).read_bytes(), 0o644))
            self.assertEqual(hashlib.sha256(data).hexdigest(), digest)

    def test_bytemuck_licenses_reject_missing_or_changed_text(self):
        for name in BYTEMUCK_LICENSE_SHA256:
            with self.subTest(name=name):
                path = self.root / BYTEMUCK_LICENSE_DIR / name
                original = path.read_bytes()
                path.write_bytes(original + b"\n")
                with self.assertRaisesRegex(ValueError, f"bytemuck {name} differs"):
                    third_party(self.root, TARGET, self.metadata)
                path.unlink()
                with self.assertRaisesRegex(FileNotFoundError, name):
                    third_party(self.root, TARGET, self.metadata)
                path.write_bytes(original)

    def test_bytemuck_licenses_reject_mismatched_device_lock(self):
        lock = self.root / "device/fd-cuda-kernels/Cargo.lock"
        original = lock.read_text(encoding="utf-8")
        block = next(part for part in original.split("[[package]]") if 'name = "bytemuck"' in part)
        for old, new in (('version = "1.25.2"', 'version = "1.25.3"'),
                         ("registry+https://github.com/rust-lang/crates.io-index", "registry+other"),
                         ("95832e849adf", "000000000000"),
                         ('name = "bytemuck"', 'name = "other"')):
            with self.subTest(new=new):
                self.assertIn(old, block)
                lock.write_text(original.replace(block, block.replace(old, new)), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "device lockfile bytemuck differs"):
                    third_party(self.root, TARGET, self.metadata)
        lock.write_text(original + "\n[[package]]" + block, encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "device lockfile bytemuck differs"):
            third_party(self.root, TARGET, self.metadata)

    def test_archive_smoke_requires_exact_bytemuck_licenses(self):
        sys.path.insert(0, str(ROOT / "tools"))
        self.addCleanup(sys.path.remove, str(ROOT / "tools"))
        from smoke_linux_archive import prepare

        members, _ = third_party(self.root, TARGET, self.metadata)
        archive = self.root / "archive.tar.gz"
        for name in BYTEMUCK_LICENSE_SHA256:
            target = f"licenses/bytemuck-1.25.2/{name}"
            for altered, error in ((False, f"missing archive members: {target}$"),
                                   (True, f"differs from the pinned text: {target}$")):
                with self.subTest(name=name, altered=altered):
                    with tarfile.open(archive, "w:gz") as out:
                        for member in ("ferrumdock", "kernel-manifest.json",
                                       "provenance.json", "SHA256SUMS", *members):
                            if member == target and not altered:
                                continue
                            data = members.get(member, (b"", 0))[0]
                            if member == target:
                                data += b"\n"
                            info = tarfile.TarInfo(member)
                            info.size = len(data)
                            out.addfile(info, io.BytesIO(data))
                    with self.assertRaisesRegex(ValueError, error):
                        prepare(archive, self.root)

    def test_rotamer_notices_preserve_canonical_files(self):
        members, _ = third_party(self.root, TARGET, self.metadata)
        notice = (ROOT / "THIRD_PARTY_NOTICES").read_bytes()
        self.assertEqual(members["THIRD_PARTY_NOTICES"], (notice, 0o644))
        self.assertEqual(notice.count(b"Richardson Lab Top8000 rotamer central values"), 1)
        self.assertIn(b"excluded from FerrumDock's", notice)
        for name in ("LICENSE", "UPSTREAM_README.md", "SHA256SUMS"):
            relative_path = ROTAMER_DATA / name
            self.assertEqual(members[relative_path.as_posix()],
                             ((ROOT / relative_path).read_bytes(), 0o644))

    def test_rotamer_notices_reject_missing_data(self):
        shutil.rmtree(self.rotamer_data)
        with self.assertRaises(FileNotFoundError):
            third_party(self.root, TARGET, self.metadata)

    def test_rotamer_notices_reject_missing_or_modified_table(self):
        table = self.rotamer_data / "ARG.csv"
        table.unlink()
        with self.assertRaisesRegex(ValueError, "differ from their pinned SHA256SUMS"):
            third_party(self.root, TARGET, self.metadata)
        table.write_bytes(b"changed\n")
        with self.assertRaisesRegex(ValueError, "differ from their pinned SHA256SUMS"):
            third_party(self.root, TARGET, self.metadata)

    def test_rotamer_notices_reject_modified_checksums(self):
        checksums = self.rotamer_data / "SHA256SUMS"
        checksums.write_bytes(checksums.read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "SHA256SUMS differs from the pinned manifest"):
            third_party(self.root, TARGET, self.metadata)
