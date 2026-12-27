"""Contract tests for independent GitHub Actions CI lanes (P6-03).

Uses PyYAML when available and falls back to strict text/structure assertions
so this test stays runnable in minimal stdlib-only Python environments.
"""

from __future__ import annotations

import hashlib
import json
import re
import unittest
from pathlib import Path

try:
    import yaml
except ImportError:  # pragma: no cover - covered on minimal Python images
    yaml = None


REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS_DIR = REPO_ROOT / ".github" / "workflows"

EXPECTED_WORKFLOWS = {
    "ci.yml",
    "preparation-policy.yml",
    "benchmark-policy.yml",
    "release.yml",
    "upstream-vina.yml",
    "cuda-ptx.yml",
    "gpu-single.yml",
    "gpu-multi.yml",
    "soak-large.yml",
}

PINNED_ACTION_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+@[0-9a-f]{40}$")
SHA_USES_LINE_RE = re.compile(r"^\s*-?\s*uses:\s*([^\s#]+)")


def _load_yaml(path: Path) -> dict:
    assert yaml is not None
    # PyYAML 1.1 treats bare `on:` as boolean True; normalize for callers.
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and True in data and "on" not in data:
        data["on"] = data.pop(True)
    return data


def _workflow_triggers(doc: dict) -> set[str]:
    on_block = doc.get("on")
    if isinstance(on_block, str):
        return {on_block}
    if isinstance(on_block, list):
        return set(on_block)
    if isinstance(on_block, dict):
        return set(on_block.keys())
    return set()


def _runs_on_labels(runs_on) -> set[str]:
    if isinstance(runs_on, str):
        return {runs_on}
    if isinstance(runs_on, list):
        return {str(item) for item in runs_on}
    return set()


class CiWorkflowContractTests(unittest.TestCase):
    def test_expected_independent_lane_workflows_exist(self) -> None:
        actual = {p.name for p in WORKFLOWS_DIR.glob("*.yml")}
        missing = EXPECTED_WORKFLOWS - actual
        self.assertEqual(missing, set(), f"missing workflow files: {sorted(missing)}")

    def test_internal_archive_rebuild_uses_fresh_target_and_byte_comparison(self) -> None:
        text = (WORKFLOWS_DIR / "ci.yml").read_text(encoding="utf-8")
        self.assertEqual(text.count("python3 tools/stage_linux.py "), 2)
        self.assertIn('CARGO_TARGET_DIR="$(mktemp -d "$RUNNER_TEMP/rebuild.XXXXXX")"', text)
        self.assertIn('cmp "$original" "$rebuilt"', text)
        self.assertLess(text.index('cmp "$original" "$rebuilt"'), text.index('tools/smoke_linux_archive.py'))

    def test_all_workflows_have_readonly_permissions_and_pinned_actions(self) -> None:
        for path in sorted(WORKFLOWS_DIR.glob("*.yml")):
            text = path.read_text(encoding="utf-8")
            self.assertNotIn(
                "pull_request_target",
                text,
                f"{path.name} must never use pull_request_target",
            )
            self.assertIn(
                "contents: read",
                text,
                f"{path.name} must declare read-only contents permission",
            )
            for line_no, line in enumerate(text.splitlines(), start=1):
                m = SHA_USES_LINE_RE.match(line)
                if m:
                    ref = m.group(1)
                    self.assertRegex(
                        ref,
                        PINNED_ACTION_RE,
                        f"{path.name}:{line_no} action '{ref}' must be pinned to a 40-hex commit SHA",
                    )

    def test_no_direct_workflow_input_interpolation_in_shell_run_blocks(self) -> None:
        if yaml is None:
            self.skipTest("PyYAML not installed")
        for path in sorted(WORKFLOWS_DIR.glob("*.yml")):
            doc = _load_yaml(path)
            for job_name, job in (doc.get("jobs") or {}).items():
                for idx, step in enumerate(job.get("steps") or []):
                    run_cmd = step.get("run")
                    if isinstance(run_cmd, str):
                        self.assertNotIn(
                            "${{ inputs.",
                            run_cmd,
                            f"{path.name}:{job_name}:step[{idx}] interpolates inputs directly in run:",
                        )
                        self.assertNotIn(
                            "${{ github.event.inputs.",
                            run_cmd,
                            f"{path.name}:{job_name}:step[{idx}] interpolates github.event.inputs in run:",
                        )

    def test_self_hosted_jobs_require_protected_manual_gating_and_never_run_on_prs(self) -> None:
        if yaml is None:
            self.skipTest("PyYAML not installed")
        self_hosted_jobs = []
        for path in sorted(WORKFLOWS_DIR.glob("*.yml")):
            doc = _load_yaml(path)
            triggers = _workflow_triggers(doc)
            self.assertNotIn("pull_request_target", triggers, path.name)
            for job_name, job in (doc.get("jobs") or {}).items():
                labels = _runs_on_labels(job.get("runs-on"))
                if "self-hosted" not in labels:
                    continue
                self_hosted_jobs.append((path.name, job_name))
                # Protected GitHub Environment is mandatory for private infrastructure.
                env_name = job.get("environment")
                self.assertTrue(
                    isinstance(env_name, str) and env_name.strip(),
                    f"{path.name}:{job_name} runs on self-hosted runner without protected environment:",
                )
                # Must never be reachable from pull_request or push.
                job_if = str(job.get("if") or "")
                self.assertIn(
                    "github.event_name == 'workflow_dispatch'",
                    job_if,
                    f"{path.name}:{job_name} must explicitly gate on workflow_dispatch",
                )
                self.assertIn("github.repository == 'eightmm/FerrumDock'", job_if)
                self.assertIn("github.ref == 'refs/heads/main'", job_if)
                if path.name in {"gpu-single.yml", "gpu-multi.yml", "soak-large.yml"}:
                    self.assertEqual(
                        triggers,
                        {"workflow_dispatch"},
                        f"{path.name} must only trigger on workflow_dispatch",
                    )
                # Must enforce manual dispatch in shell and disable credential persistence on checkout.
                steps = job.get("steps") or []
                run_texts = "\n".join(str(s.get("run") or "") for s in steps)
                self.assertIn(
                    'GITHUB_EVENT_NAME}" != "workflow_dispatch"',
                    run_texts,
                    f"{path.name}:{job_name} missing shell guard for workflow_dispatch",
                )
                checkout_steps = [
                    s for s in steps if str(s.get("uses") or "").startswith("actions/checkout@")
                ]
                self.assertTrue(checkout_steps, f"{path.name}:{job_name} missing checkout step")
                for step in checkout_steps:
                    with_block = step.get("with") or {}
                    self.assertIs(
                        with_block.get("persist-credentials"),
                        False,
                        f"{path.name}:{job_name} checkout must set persist-credentials: false",
                    )

        self.assertEqual(
            set(self_hosted_jobs),
            {
                ("cuda-ptx.yml", "ptx-regenerate"),
                ("gpu-single.yml", "single-gpu"),
                ("gpu-multi.yml", "multi-gpu"),
                ("soak-large.yml", "gpu-soak"),
            },
        )

    def test_private_lanes_fail_closed_on_missing_prerequisites(self) -> None:
        gpu_single = (WORKFLOWS_DIR / "gpu-single.yml").read_text(encoding="utf-8")
        self.assertIn("command -v nvidia-smi", gpu_single)
        self.assertIn("doctor --backend cuda --device-ordinal 0 --smoke --json", gpu_single)
        self.assertIn("--skip live_two_ordinals_affinity_matches_static", gpu_single)
        self.assertIn("--skip live_two_device_screen_preserves_task_identity", gpu_single)

        gpu_multi = (WORKFLOWS_DIR / "gpu-multi.yml").read_text(encoding="utf-8")
        self.assertIn("command -v nvidia-smi", gpu_multi)
        self.assertIn('GPU_COUNT}" -lt 2', gpu_multi)
        self.assertIn("DISTINCT_BUSES", gpu_multi)
        self.assertIn("--device-ordinal \"${DEV0}\" --smoke --json", gpu_multi)
        self.assertIn("--device-ordinal \"${DEV1}\" --smoke --json", gpu_multi)
        self.assertIn("live_two_device_screen_preserves_task_identity", gpu_multi)
        self.assertIn("live_two_ordinals_affinity_matches_static", gpu_multi)

        soak_large = (WORKFLOWS_DIR / "soak-large.yml").read_text(encoding="utf-8")
        self.assertIn("manifest_preflight.py", soak_large)
        self.assertIn("prepared_scale.py", soak_large)
        self.assertIn("ops_qualification.py --mode sustained", soak_large)
        self.assertIn("prepared_library_shards", soak_large)
        self.assertIn("ops_evidence_json", soak_large)

        upstream_vina = (WORKFLOWS_DIR / "upstream-vina.yml").read_text(encoding="utf-8")
        self.assertIn("--only-binary=:all: vina==1.2.7", upstream_vina)
        self.assertIn("vina.__version__ == '1.2.7'", upstream_vina)
        self.assertIn("benchmarks/vina127_reference.py", upstream_vina)

    def test_toolchain_and_ptx_pins_match_repository_sources(self) -> None:
        toolchain_toml = (REPO_ROOT / "rust-toolchain.toml").read_text(encoding="utf-8")
        m = re.search(r'^channel\s*=\s*"([^"]+)"$', toolchain_toml, re.MULTILINE)
        self.assertIsNotNone(m, "rust-toolchain.toml missing channel")
        host_pin = m.group(1)

        for name in (
            "ci.yml",
            "release.yml",
            "upstream-vina.yml",
            "cuda-ptx.yml",
            "gpu-single.yml",
            "gpu-multi.yml",
            "soak-large.yml",
        ):
            text = (WORKFLOWS_DIR / name).read_text(encoding="utf-8")
            self.assertIn(host_pin, text, f"{name} must pin host Rust {host_pin}")

        manifest = json.loads(
            (REPO_ROOT / "kernels" / "rust-ptx" / "manifest.json").read_text(encoding="utf-8")
        )
        cuda_ptx = (WORKFLOWS_DIR / "cuda-ptx.yml").read_text(encoding="utf-8")
        self.assertIn(manifest["rustup_toolchain"], cuda_ptx)
        self.assertIn(manifest["libdevice_sha256"], cuda_ptx)
        self.assertIn("git diff --exit-code -- kernels/rust-ptx/fd_cuda_kernels.ptx kernels/rust-ptx/manifest.json", cuda_ptx)

        ptx_bytes = (REPO_ROOT / manifest["ptx_path"]).read_bytes()
        self.assertEqual(hashlib.sha256(ptx_bytes).hexdigest(), manifest["ptx_sha256"])


if __name__ == "__main__":
    unittest.main()
