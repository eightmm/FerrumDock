import importlib.util
from pathlib import Path
import unittest

SPEC = importlib.util.spec_from_file_location(
    "pr_stack_audit", Path(__file__).resolve().parents[1] / "pr_stack_audit.py"
)
AUDIT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(AUDIT)


def pr(n, head, base="main", *, owner="eightmm/FerrumDock", base_owner="eightmm/FerrumDock", base_sha=None):
    return {"number": n, "state": "open", "draft": True,
            "head": {"ref": head, "sha": head + "-sha", "repo": {"full_name": owner}},
            "base": {"ref": base, "sha": base_sha or base + "-sha", "repo": {"full_name": base_owner}}}


class StackAudit(unittest.TestCase):
    def test_stack_and_pages(self):
        data = [[pr(3, "child", "parent"), pr(2, "parent", "root")], [pr(1, "root")]]
        result = AUDIT.audit(data)["prs"]
        self.assertEqual([r["depth"] for r in result], [0, 1, 2])
        self.assertEqual([r["parent"] for r in result], [None, 1, 2])
        self.assertTrue(result[2]["parent_head_matches_base"])
        self.assertEqual(AUDIT.audit(data), AUDIT.audit(list(reversed(data))))

    def test_unresolved_and_fork(self):
        result = AUDIT.audit([pr(1, "root", owner="fork/repo"),
                              pr(2, "child", "root"), pr(3, "grandchild", "child")])["prs"]
        self.assertEqual([r["depth"] for r in result], [0, None, None])
        self.assertEqual(result[1]["kind"], "unresolved_base")

    def test_stale_base_and_draft(self):
        root = pr(1, "root")
        root["draft"] = False
        result = AUDIT.audit([root, pr(2, "child", "root", base_sha="old")])["prs"]
        self.assertFalse(result[0]["draft"])
        self.assertFalse(result[1]["parent_head_matches_base"])

    def test_reject_cycle(self):
        with self.assertRaisesRegex(ValueError, "cycle"):
            AUDIT.audit([pr(1, "a", "b"), pr(2, "b", "a")])

    def test_reject_duplicate(self):
        with self.assertRaisesRegex(ValueError, "duplicate PR"):
            AUDIT.audit([pr(1, "a"), pr(1, "b")])
        with self.assertRaisesRegex(ValueError, "duplicate head"):
            AUDIT.audit([pr(1, "a"), pr(2, "a")])

    def test_empty_and_bad_input(self):
        self.assertEqual(AUDIT.audit([])["count"], 0)
        with self.assertRaises(ValueError):
            AUDIT.audit([pr(1, "a"), []])
        closed = pr(1, "a")
        closed["state"] = "closed"
        with self.assertRaisesRegex(ValueError, "only open"):
            AUDIT.audit([closed])


if __name__ == "__main__":
    unittest.main()
