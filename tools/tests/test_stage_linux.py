import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import stage_linux  # noqa: E402
from release import package  # noqa: E402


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


if __name__ == "__main__":
    unittest.main()
