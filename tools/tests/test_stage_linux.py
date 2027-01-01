import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import smoke_linux_archive  # noqa: E402
import stage_linux  # noqa: E402
from release import notices, package  # noqa: E402


class BuildReached(Exception):
    """Stops staging at the mocked Cargo build, before any output is written."""


class StageSourceLabel(unittest.TestCase):
    def stage(self, porcelain="", top=stage_linux.ROOT):
        """Run stage() on mocked commands; return its error and Cargo environments."""
        replies = {
            "rustc": f"release: {stage_linux.TOOLCHAIN}\nhost: {stage_linux.TARGET}\n",
            "git rev-parse": f"{top}\n{'a' * 40}", "git status": porcelain, "cargo metadata": "{}",
        }
        cargo = {}

        def check_output(args, *, env=None, **_):
            command = args[0] if args[0] == "rustc" else " ".join(args[:2])
            if args[0] == "cargo":
                cargo[args[1]] = env
            return replies[command]

        def run(args, *, env=None, **_):
            cargo[args[1]] = env
            raise BuildReached

        with mock.patch.object(subprocess, "check_output", check_output), \
                mock.patch.object(subprocess, "run", run), \
                mock.patch.object(stage_linux, "third_party", return_value=({}, [])), \
                mock.patch("platform.system", return_value="Linux"), \
                mock.patch("platform.machine", return_value="x86_64"), \
                self.assertRaises((BuildReached, ValueError)) as caught:
            stage_linux.stage(Path(__file__).with_name("unwritten.tar.gz"))
        return caught.exception, cargo

    def test_clean_label_ignores_ambient_value(self):
        for ambient in (None, "true", "invalid"):
            with self.subTest(ambient=ambient), mock.patch.dict(os.environ):
                os.environ.pop("FD_PACKAGE_DIRTY", None)
                if ambient is not None:
                    os.environ["FD_PACKAGE_DIRTY"] = ambient
                before = dict(os.environ)
                error, cargo = self.stage()
                self.assertIsInstance(error, BuildReached)
                self.assertEqual({name: (env["FD_BUILD_REVISION"], env.get("FD_PACKAGE_DIRTY"))
                                  for name, env in cargo.items()},
                                 dict.fromkeys(("metadata", "build"), ("a" * 40, "false")))
                self.assertEqual(dict(os.environ), before)

    def test_dirty_checkout_never_reaches_cargo(self):
        error, cargo = self.stage(" M Cargo.toml")
        self.assertRegex(str(error), "clean source checkout")
        self.assertEqual(cargo, {})

    def test_foreign_worktree_never_reaches_cargo(self):
        error, cargo = self.stage(top=stage_linux.ROOT.parent)
        self.assertIsInstance(error, ValueError)
        self.assertRegex(str(error), "not the source root")
        self.assertEqual(cargo, {})

    def test_symlinked_root_is_canonicalized(self):
        with tempfile.TemporaryDirectory() as scratch:
            link = Path(scratch) / "root"
            link.symlink_to(stage_linux.ROOT)
            self.assertIsInstance(self.stage(top=link)[0], BuildReached)


class PackageSourceLabel(unittest.TestCase):
    def build(self, top):
        """Run build_package() on mocked commands; return its error and Cargo calls."""
        metadata = '{"packages": [{"name": "fd-cli", "version": "0"}]}'
        replies = {"rustc": f"release: {package.TOOLCHAIN}\nhost: {package.TARGET}\n",
                   "git rev-parse": f"{top}\n{'a' * 40}", "git status": "", "git show": "1",
                   "cargo +%s" % package.TOOLCHAIN: metadata}
        cargo = []

        def check_output(args, **_):
            command = args[0] if args[0] == "rustc" else " ".join(args[:2])
            cargo.extend(args[:1] if args[0] == "cargo" else ())
            return replies[command]

        def run(args, **_):
            cargo.append(args)
            raise BuildReached

        with mock.patch.object(subprocess, "check_output", check_output), \
                mock.patch.object(subprocess, "run", run), \
                mock.patch.object(package, "third_party", return_value=({}, [])), \
                mock.patch.object(package, "kernel_identity", return_value=("s", "p")), \
                mock.patch.dict(os.environ), \
                mock.patch("platform.system", return_value="Linux"), \
                mock.patch("platform.machine", return_value="x86_64"), \
                tempfile.TemporaryDirectory() as scratch, \
                self.assertRaises((BuildReached, ValueError)) as caught:
            os.environ.pop("SOURCE_DATE_EPOCH", None)
            package.build_package(Path(scratch) / "out", Path(scratch) / "target")
        return caught.exception, cargo

    def test_foreign_worktree_never_reaches_cargo(self):
        error, cargo = self.build(package.ROOT.parent)
        self.assertRegex(str(error), "not the source root")
        self.assertEqual(cargo, [])

    def test_source_root_reaches_build(self):
        self.assertIsInstance(self.build(package.ROOT)[0], BuildReached)


class SmokeArchiveKernelConsistency(unittest.TestCase):
    def build_archive(self, path, *, kernel_manifest=None, provenance_overrides=None,
                      omit=(), include_manifest_sha=False, staged_lock=None, altered_notice=None):
        km_bytes = (
            (stage_linux.ROOT / "kernels/rust-ptx/manifest.json").read_bytes()
            if kernel_manifest is None
            else json.dumps(kernel_manifest).encode("utf-8")
        )
        km_obj = json.loads(km_bytes.decode("utf-8")) if isinstance(kernel_manifest, (type(None), dict)) else {}
        binary = b"stub-elf-binary"
        provenance = {
            "revision": "a" * 40,
            "binary_sha256": hashlib.sha256(binary).hexdigest(),
            "kernel_source_sha256": km_obj.get("source_sha256", "b" * 64),
            "ptx_sha256": km_obj.get("ptx_sha256", "c" * 64),
        }
        if include_manifest_sha:
            provenance["kernel_manifest_sha256"] = hashlib.sha256(km_bytes).hexdigest()
        if staged_lock is not None:
            provenance["schema"] = "fd-linux-internal-stage-v1"
            provenance["lock_sha256"] = hashlib.sha256(staged_lock).hexdigest()
        if provenance_overrides:
            provenance.update(provenance_overrides)

        members = {
            "ferrumdock": binary,
            "kernel-manifest.json": km_bytes,
            "provenance.json": json.dumps(provenance).encode("utf-8"),
            "LICENSE": b"Apache-2.0\n",
            "THIRD_PARTY_NOTICES": (stage_linux.ROOT / "THIRD_PARTY_NOTICES").read_bytes(),
            "third-party-licenses.json": b"{}\n",
            "licenses/cuda-rust/LICENSE": (stage_linux.ROOT / notices.CUDA_RUST_LICENSE).read_bytes(),
        }
        if staged_lock is not None:
            members["Cargo.lock"] = staged_lock
        for name in notices.BYTEMUCK_LICENSE_SHA256:
            members[f"licenses/bytemuck-{notices.BYTEMUCK_VERSION}/{name}"] = (
                stage_linux.ROOT / notices.BYTEMUCK_LICENSE_DIR / name
            ).read_bytes()
        for name in ("LICENSE", "UPSTREAM_README.md", "SHA256SUMS"):
            path_in_archive = notices.ROTAMER_DATA / name
            members[path_in_archive.as_posix()] = (stage_linux.ROOT / path_in_archive).read_bytes()
        if altered_notice:
            members[altered_notice] += b"\n"
        for name in omit:
            members.pop(name, None)
        sums = "".join(
            f"{hashlib.sha256(data).hexdigest()}  {name}\n"
            for name, data in sorted(members.items())
        )
        members["SHA256SUMS"] = sums.encode("ascii")
        with tarfile.open(path, "w:gz") as out:
            for name, data in sorted(members.items()):
                info = tarfile.TarInfo(name)
                info.size = len(data)
                out.addfile(info, io.BytesIO(data))
        return provenance

    def test_prepare_accepts_consistent_kernel_manifest_and_provenance(self):
        for include_manifest_sha in (False, True):
            with self.subTest(include_manifest_sha=include_manifest_sha), \
                    tempfile.TemporaryDirectory() as scratch:
                root = Path(scratch) / "root"
                root.mkdir()
                archive = Path(scratch) / "archive.tar.gz"
                expected = self.build_archive(
                    archive, include_manifest_sha=include_manifest_sha,
                    provenance_overrides={"schema": "fd-linux-package-v1", "lock_sha256": "d" * 64},
                )
                with mock.patch.object(subprocess, "check_output", return_value="linux-vdso.so.1 (0x0)\n"):
                    manifest = smoke_linux_archive.prepare(archive, root)
                self.assertEqual(manifest["ptx_sha256"], expected["ptx_sha256"])
                self.assertEqual(manifest["kernel_source_sha256"], expected["kernel_source_sha256"])

    def test_prepare_accepts_staged_lock_matching_provenance(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch) / "root"
            root.mkdir()
            archive = Path(scratch) / "archive.tar.gz"
            expected = self.build_archive(archive, staged_lock=b"version = 4\n")
            with mock.patch.object(subprocess, "check_output", return_value="linux-vdso.so.1 (0x0)\n"):
                manifest = smoke_linux_archive.prepare(archive, root)
            self.assertEqual(manifest["lock_sha256"], expected["lock_sha256"])

    def test_prepare_rejects_inconsistent_staged_lock_with_valid_checksums(self):
        cases = [
            ("missing", ("Cargo.lock",), {}, "missing archive members: Cargo.lock"),
            ("mismatch", (), {"lock_sha256": "0" * 64}, "Cargo.lock differs from staging provenance"),
            ("invalid", (), {"lock_sha256": None}, "provenance.json lock_sha256"),
            ("untyped", ("Cargo.lock",), {"schema": None}, "unsupported provenance.json schema"),
            ("package", ("Cargo.lock",), {"schema": "fd-linux-package-v1", "lock_sha256": "bad"},
             "provenance.json lock_sha256"),
        ]
        for label, omit, overrides, error in cases:
            with self.subTest(label=label), tempfile.TemporaryDirectory() as scratch:
                root = Path(scratch) / "root"
                root.mkdir()
                archive = Path(scratch) / "archive.tar.gz"
                self.build_archive(archive, staged_lock=b"version = 4\n",
                                   omit=omit, provenance_overrides=overrides)
                with mock.patch.object(subprocess, "check_output", return_value="linux-vdso.so.1 (0x0)\n") as ldd:
                    with self.assertRaisesRegex(ValueError, error):
                        smoke_linux_archive.prepare(archive, root)
                    ldd.assert_not_called()

    def test_prepare_rejects_missing_or_altered_pinned_notices_with_valid_checksums(self):
        archives = {
            "internal": {"staged_lock": b"version = 4\n"},
            "package": {"provenance_overrides": {"schema": "fd-linux-package-v1", "lock_sha256": "d" * 64}},
        }
        targets = ["licenses/cuda-rust/LICENSE", *(
            (notices.ROTAMER_DATA / name).as_posix()
            for name in ("LICENSE", "UPSTREAM_README.md", "SHA256SUMS")
        )]
        for schema, options in archives.items():
            for target in targets:
                for missing in (True, False):
                    with self.subTest(schema=schema, target=target, missing=missing), \
                            tempfile.TemporaryDirectory() as scratch:
                        root = Path(scratch) / "root"
                        root.mkdir()
                        archive = Path(scratch) / "archive.tar.gz"
                        self.build_archive(
                            archive, omit=(target,) if missing else (),
                            altered_notice=None if missing else target,
                            **options,
                        )
                        with mock.patch.object(subprocess, "check_output", return_value="") as ldd:
                            with self.assertRaisesRegex(ValueError, target):
                                smoke_linux_archive.prepare(archive, root)
                            ldd.assert_not_called()
                            self.assertFalse((root / "ferrumdock").exists())

    def test_prepare_rejects_missing_kernel_manifest(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch) / "root"
            root.mkdir()
            archive = Path(scratch) / "archive.tar.gz"
            self.build_archive(archive, omit=("kernel-manifest.json",))
            with self.assertRaisesRegex(ValueError, "missing archive members: kernel-manifest.json$"):
                smoke_linux_archive.prepare(archive, root)

    def test_prepare_rejects_kernel_manifest_and_provenance_mismatches(self):
        base_km = json.loads((stage_linux.ROOT / "kernels/rust-ptx/manifest.json").read_text(encoding="utf-8"))
        tampered_source_files = json.loads(json.dumps(base_km))
        first_file = next(iter(tampered_source_files["source_files"]))
        tampered_source_files["source_files"][first_file] = "0" * 64
        bad_schema = {**base_km, "schema_version": 2}

        cases = [
            ("ptx_mismatch", None, {"ptx_sha256": "0" * 64}, False, "ptx_sha256 differs"),
            ("source_mismatch", None, {"kernel_source_sha256": "0" * 64}, False, "source_sha256 differs"),
            ("manifest_sha_mismatch", None, {"kernel_manifest_sha256": "0" * 64}, True,
             "kernel-manifest.json differs from staging provenance"),
            ("source_files_tampered", tampered_source_files, None, False,
             "source_files differ from source_sha256"),
            ("unsupported_schema", bad_schema, None, False, "unsupported kernel-manifest.json schema_version"),
        ]
        for label, km, overrides, include_manifest_sha, pattern in cases:
            with self.subTest(label=label), tempfile.TemporaryDirectory() as scratch:
                root = Path(scratch) / "root"
                root.mkdir()
                archive = Path(scratch) / "archive.tar.gz"
                self.build_archive(
                    archive,
                    kernel_manifest=km,
                    provenance_overrides=overrides,
                    include_manifest_sha=include_manifest_sha,
                )
                with self.assertRaisesRegex(ValueError, pattern):
                    smoke_linux_archive.prepare(archive, root)

    def test_smoke_rejects_false_clean_claim_before_driver_checks(self):
        rev = 'a' * 40
        manifest = dict(schema='fd-linux-package-v1', revision=rev, dirty=False, ptx_sha256='b'*64)
        def fake_check(_prefix, *args, code=0):
            if args == ('status',):
                return f'build_revision = {rev}\nbuild_dirty = true\n'
            if args == ('doctor', '--backend', 'cpu', '--json'):
                return json.dumps(dict(discovery='not_probed', source_revision=rev,
                                       ptx=dict(sha256=manifest['ptx_sha256'])))
            if args != ('--help',):
                self.fail('continued despite false clean claim')
            return ''
        with mock.patch.object(smoke_linux_archive, 'check', side_effect=fake_check), \
                self.assertRaisesRegex(ValueError, 'build status'):
            smoke_linux_archive.exercise(['stub'], manifest)

    def test_exercise_rejects_mismatched_embedded_ptx_digest(self):
        manifest = {"revision": "a" * 40, "ptx_sha256": "b" * 64}
        bad_doctor = json.dumps({
            "discovery": "not_probed",
            "source_revision": "a" * 40,
            "ptx": {"sha256": "c" * 64},
        })

        def fake_check(_prefix, *args, code=0):
            if args == ("doctor", "--backend", "cpu", "--json"):
                return bad_doctor
            return ""

        with mock.patch.object(smoke_linux_archive, "check", side_effect=fake_check), \
                self.assertRaisesRegex(ValueError, "bundled PTX digest"):
            smoke_linux_archive.exercise(["stub"], manifest)


if __name__ == "__main__":
    unittest.main()
