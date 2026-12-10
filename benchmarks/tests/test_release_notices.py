"""Check license notices, bundled PTX identity and release-checklist links."""

import hashlib
import json
from pathlib import Path
import re
import unittest

ROOT = Path(__file__).resolve().parents[2]
NOTICES = ("THIRD_PARTY_NOTICES", "docs/third-party-notices.md")


def text(path):
    return (ROOT / path).read_text(encoding="utf-8")


class ReleaseNoticesTest(unittest.TestCase):
    def test_license_is_apache_2(self):
        head = text("LICENSE")[:600]
        self.assertIn("Apache License", head)
        self.assertIn("Version 2.0, January 2004", head)

    def test_notices_cover_rotamer_data_and_ptx(self):
        for path in NOTICES:
            body = text(path)
            with self.subTest(path=path):
                self.assertIn("Top8000", body)
                self.assertIn("CC BY 4.0", body)
                self.assertIn("Richardson", body)
                self.assertRegex(body, r"excluded\s+from\s+FerrumDock's\s+Apache-2\.0")
                self.assertIn("cuda-oxide", body)
                self.assertIn("fd_cuda_kernels.ptx", body)

    def test_ptx_hash_matches_manifest_and_notices(self):
        manifest = json.loads(text("kernels/rust-ptx/manifest.json"))
        ptx = ROOT / manifest["ptx_path"]
        self.assertEqual(ptx.name, "fd_cuda_kernels.ptx")
        self.assertTrue(ptx.is_file())
        digest = hashlib.sha256(ptx.read_bytes()).hexdigest()
        self.assertEqual(digest, manifest["ptx_sha256"])
        for path in NOTICES:
            with self.subTest(path=path):
                self.assertIn(digest, text(path))
                self.assertIn(manifest["cuda_rust_commit"], text(path))

    def test_checklist_open_gates_and_links(self):
        body = text("docs/release-checklist.md")
        for gate in ("clean-machine rehearsal", "reproducibility CI", "banner",
                     "cuda-oxide"):
            with self.subTest(gate=gate):
                self.assertIn(gate, body)
        self.assertIn("unrecorded", text("docs/assets/PROVENANCE.md"))
        for name in ("docs/release-checklist.md", "docs/third-party-notices.md",
                     "docs/assets/PROVENANCE.md"):
            directory = (ROOT / name).parent
            for target in re.findall(r"\]\(([^)\s]+)\)", text(name)):
                if re.match(r"[a-z]+:|#", target):
                    continue
                with self.subTest(source=name, target=target):
                    self.assertTrue((directory / target.split("#")[0]).exists())


if __name__ == "__main__":
    unittest.main()
