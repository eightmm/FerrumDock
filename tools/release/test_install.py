"""Exercise the installer against local archives in isolated user directories."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import os
from pathlib import Path
import subprocess
import tarfile
import tempfile
import unittest

INSTALLER = Path(__file__).with_name("install.sh").resolve()
EXECUTABLE = b'#!/bin/sh\n[ "$1" = status ]\n'


class InstallTest(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.home = self.root / "home"
        self.home.mkdir()
        self.bin_dir = self.home / ".local/bin"
        self.installed = self.bin_dir / "ferrumdock"
        self.managed = self.bin_dir / ".ferrumdock-bin"
        self.archive = self.root / "ferrumdock.tar.gz"

    def build_archive(self, *entries):
        with tarfile.open(self.archive, "w:gz") as tar:
            for name, data in entries:
                info = tarfile.TarInfo(name)
                if isinstance(data, bytes):
                    info.size = len(data)
                    tar.addfile(info, io.BytesIO(data))
                else:
                    info.type, info.linkname = data
                    tar.addfile(info)
        return hashlib.sha256(self.archive.read_bytes()).hexdigest()

    def invoke(self, *args, path="/usr/bin:/bin"):
        return subprocess.run(
            [INSTALLER, *args],
            env={"HOME": str(self.home), "PATH": path, "TMPDIR": str(self.root)},
            text=True,
            capture_output=True,
            check=False,
        )

    def install(self, checksum):
        return self.invoke("--archive", self.archive, "--sha256", checksum)

    def test_install_repeat_update_and_uninstall(self):
        digest = self.build_archive(("ferrumdock", EXECUTABLE))
        first = self.install(digest)
        self.assertEqual(first.returncode, 0, first.stderr)
        self.assertEqual(self.installed.read_bytes(), EXECUTABLE)
        inode = self.installed.stat().st_ino

        second = self.install(digest)
        self.assertEqual(second.returncode, 0, second.stderr)
        self.assertEqual(self.installed.stat().st_ino, inode)

        updated = EXECUTABLE + b"# second package\n"
        third = self.install(self.build_archive(("ferrumdock", updated)))
        self.assertEqual(third.returncode, 0, third.stderr)
        self.assertEqual(self.installed.read_bytes(), updated)

        for _ in range(2):
            removed = self.invoke("--uninstall")
            self.assertEqual(removed.returncode, 0, removed.stderr)
            self.assertFalse(os.path.lexists(self.installed))
            self.assertFalse(os.path.lexists(self.managed))

    def test_concurrent_reinstall_keeps_one_complete_installation(self):
        digest = self.build_archive(("ferrumdock", EXECUTABLE))
        with ThreadPoolExecutor(max_workers=2) as workers:
            results = list(workers.map(self.install, [digest, digest]))
        for result in results:
            self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(sum("already installed" in result.stdout for result in results), 1)
        self.assertEqual(self.installed.read_bytes(), EXECUTABLE)

    def test_checksum_mismatch_precedes_execution_and_installation(self):
        sentinel = self.root / "executed"
        payload = f'#!/bin/sh\ntouch -- "{sentinel}"\n'.encode()
        self.build_archive(("ferrumdock", payload))
        refused = self.install("0" * 64)
        self.assertNotEqual(refused.returncode, 0)
        self.assertIn("SHA-256 mismatch", refused.stderr)
        self.assertFalse(sentinel.exists())
        self.assertFalse(self.bin_dir.exists())

    def test_duplicate_link_and_missing_executable_members_are_rejected(self):
        for entries in [
            (("ferrumdock", EXECUTABLE), ("ferrumdock", EXECUTABLE)),
            (("ferrumdock", (tarfile.SYMTYPE, "/bin/true")),),
            (("ferrumdock", (tarfile.LNKTYPE, "elsewhere")), ("elsewhere", EXECUTABLE)),
            (("../ferrumdock", EXECUTABLE),),
        ]:
            with self.subTest(entries=entries):
                refused = self.install(self.build_archive(*entries))
                self.assertNotEqual(refused.returncode, 0)
                self.assertFalse(self.bin_dir.exists())

    def test_only_verified_executable_bytes_are_extracted(self):
        outside = self.root / "unchanged"
        outside.write_bytes(b"original")
        digest = self.build_archive(
            ("ferrumdock", EXECUTABLE),
            (str(outside), b"unexpected write"),
            ("../../unchanged", b"unexpected write"),
        )
        result = self.install(digest)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.installed.read_bytes(), EXECUTABLE)
        self.assertEqual(outside.read_bytes(), b"original")

    def test_failed_publication_cleans_first_installation(self):
        tools = self.root / "command-stubs"
        tools.mkdir()
        ln = tools / "ln"
        ln.write_text(
            '#!/bin/sh\n'
            'if [ "$1" = -sT ]; then\n'
            '    [ -x "$HOME/.local/bin/.ferrumdock-bin" ] || exit 99\n'
            '    [ ! -L "$HOME/.local/bin/ferrumdock" ] || exit 98\n'
            '    echo "injected publication failure" >&2\n'
            '    exit 1\n'
            'fi\n'
            'exec /usr/bin/ln "$@"\n'
        )
        ln.chmod(0o700)
        digest = self.build_archive(("ferrumdock", EXECUTABLE))
        failed = self.invoke("--archive", self.archive, "--sha256", digest,
                             path=f"{tools}:/usr/bin:/bin")
        self.assertNotEqual(failed.returncode, 0)
        self.assertIn("injected publication failure", failed.stderr)
        self.assertEqual(list(self.bin_dir.iterdir()), [])
        recovered = self.install(digest)
        self.assertEqual(recovered.returncode, 0, recovered.stderr)

    def test_install_recovers_an_interrupted_first_publication(self):
        stage = self.bin_dir / ".ferrumdock-stage.A1b2C3d4"
        stage.mkdir(parents=True, mode=0o700)
        staged = stage / "ferrumdock"
        staged.write_bytes(EXECUTABLE)
        staged.chmod(0o755)
        os.link(staged, self.managed)
        self.assertFalse(os.path.lexists(self.installed))

        updated = EXECUTABLE + b"# new install\n"
        installed = self.install(self.build_archive(("ferrumdock", updated)))
        self.assertEqual(installed.returncode, 0, installed.stderr)
        self.assertEqual(self.installed.read_bytes(), updated)
        self.assertFalse(stage.exists())

    def test_recovery_preserves_similar_unmanaged_backup_files(self):
        for suffix, mode, extra in [("backup", 0o700, False),
                                    ("A1b2C3d4", 0o755, False),
                                    ("A1b2C3d4", 0o700, True)]:
            with self.subTest(suffix=suffix, mode=mode, extra=extra):
                stage = self.bin_dir / f".ferrumdock-stage.{suffix}"
                stage.mkdir(parents=True, mode=mode)
                stage.chmod(mode)
                staged = stage / "ferrumdock"
                staged.write_bytes(EXECUTABLE)
                staged.chmod(0o755)
                os.link(staged, self.managed)
                if extra:
                    (stage / ".backup-data").write_bytes(b"keep this")
                digest = self.build_archive(("ferrumdock", EXECUTABLE))

                self.assertNotEqual(self.install(digest).returncode, 0)
                self.assertNotEqual(self.invoke("--uninstall").returncode, 0)
                self.assertTrue(os.path.samefile(staged, self.managed))
                self.assertFalse(os.path.lexists(self.installed))
                if extra:
                    (stage / ".backup-data").unlink()
                self.managed.unlink()
                staged.unlink()
                stage.rmdir()

    def test_status_executes_from_the_destination_filesystem(self):
        payload = (
            b'#!/bin/sh\n'
            b'case "$0" in "$HOME"/.local/bin/.ferrumdock-stage.*/ferrumdock) [ "$1" = status ];;\n'
            b'*) exit 99;; esac\n'
        )
        result = self.install(self.build_archive(("ferrumdock", payload)))
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_unmanaged_files_and_failed_upgrade_are_preserved(self):
        self.bin_dir.mkdir(parents=True)
        self.installed.write_bytes(b"unmanaged")
        digest = self.build_archive(("ferrumdock", EXECUTABLE))
        self.assertNotEqual(self.install(digest).returncode, 0)
        self.assertNotEqual(self.invoke("--uninstall").returncode, 0)
        self.assertEqual(self.installed.read_bytes(), b"unmanaged")

        self.installed.unlink()
        self.managed.write_bytes(b"unmanaged hidden file")
        self.assertNotEqual(self.install(digest).returncode, 0)
        self.assertNotEqual(self.invoke("--uninstall").returncode, 0)
        self.assertEqual(self.managed.read_bytes(), b"unmanaged hidden file")
        self.managed.unlink()

        installed = self.install(digest)
        self.assertEqual(installed.returncode, 0, installed.stderr)
        unusable = self.build_archive(("ferrumdock", b"#!/bin/sh\nexit 1\n"))
        refused = self.install(unusable)
        self.assertNotEqual(refused.returncode, 0)
        self.assertIn("failed its status check", refused.stderr)
        self.assertEqual(self.installed.read_bytes(), EXECUTABLE)


if __name__ == "__main__":
    unittest.main()
