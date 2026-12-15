import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import stage_linux  # noqa: E402


class BuildReached(Exception):
    """Stops staging at the mocked Cargo build, before any output is written."""


class StageSourceLabel(unittest.TestCase):
    def stage(self, porcelain=""):
        """Run stage() on mocked commands; return its error and Cargo environments."""
        replies = {
            "rustc": f"release: {stage_linux.TOOLCHAIN}\nhost: {stage_linux.TARGET}\n",
            "git rev-parse": "a" * 40, "git status": porcelain, "cargo metadata": "{}",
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


if __name__ == "__main__":
    unittest.main()
