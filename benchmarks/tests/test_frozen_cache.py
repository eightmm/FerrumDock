"""P0-04: reference-graph guard and fail-closed cache of the frozen-ranking drivers."""
import copy
import hashlib
import importlib.util
import json
import os
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent
REPO = BENCH.parent
ES = BENCH / "empirical_scoring"
for p in (str(BENCH), str(ES)):
    if p not in sys.path:
        sys.path.insert(0, p)


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


STALE_RUNNER = textwrap.dedent('''
    def _load_target_geometry(target_dir):
        return {}, [], {}, {}
''')
BINARY = "b" * 64
PTX = "c" * 64
RECEPTOR, LIGAND = "d" * 64, "e" * 64
CONFIG = {"backend": "cpu", "search_strategy": "steric-cooperative-v1", "num_modes": 2,
          "search_evaluation_budget": 32768, "cpu_threads": 1}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_run(run, *, seed=42, status="completed", exit_code=0, binary=BINARY, backend="cpu", ptx=None,
              n_poses=2, config_sha="a" * 64, tamper_manifest=None):
    run.mkdir(parents=True, exist_ok=True)
    models = "".join(
        f"MODEL {i}\n" + "ATOM      1  C   LIG A   1".ljust(30) + f"{float(i):8.3f}{0.0:8.3f}{0.0:8.3f}" + "  1.00  0.00    +0.000 C \nENDMDL\n"
        for i in range(1, n_poses + 1))
    (run / "poses.pdbqt").write_text(models)
    (run / "scores.tsv").write_text(
        "rank\tcandidate_id\treported_score\n" + "".join(f"{i}\t{i}\t-{i}.5\n" for i in range(1, n_poses + 1)))
    arts = [{"name": n, "path": n, "format": "x", "sha256": sha(run / n), "bytes": (run / n).stat().st_size}
            for n in ("poses.pdbqt", "scores.tsv")]
    manifest = {
        "schema_version": "fd-dock-run-v1", "status": status, "exit_code": exit_code,
        "build": {"executable_sha256": binary},
        "inputs": {"receptor": {"fdmol_sha256": RECEPTOR}, "ligand": {"fdmol_sha256": LIGAND}},
        "configuration": {**CONFIG, "backend": backend, "seed": seed, "config_sha256": config_sha},
        "effort": {"num_modes_written": n_poses},
        "cuda_execution": {"ptx_sha256": ptx} if ptx else None,
        "poses": [{"rank": i} for i in range(1, n_poses + 1)],
        "artifacts": arts,
    }
    if tamper_manifest:
        tamper_manifest(manifest)
    (run / "manifest.json").write_text(json.dumps(manifest))
    return run


def expected(**kw):
    base = dict(task_id="1abc-42", seed=42, binary_sha256=BINARY, backend="cpu",
                configuration=dict(CONFIG), input_sha256={"receptor": RECEPTOR, "ligand": LIGAND})
    base.update(kw)
    return base


class ReferenceGraphGuard(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def stale_repo(self):
        d = self.root / "repo/benchmarks/posebusters_v2"
        d.mkdir(parents=True, exist_ok=True)
        (d / "run_posebusters_v2.py").write_text(STALE_RUNNER)
        return self.root / "repo"

    def test_stale_runner_reproduces_signature_typeerror(self):
        spec = importlib.util.spec_from_file_location("stale_pb", self.stale_repo() / "benchmarks/posebusters_v2/run_posebusters_v2.py")
        stale = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(stale)
        with self.assertRaisesRegex(TypeError, "verify_reference_graph"):
            stale._load_target_geometry(Path("x"), verify_reference_graph=True)

    def test_stale_runner_is_refused_not_downgraded(self):
        import frozen_cache as FC
        sys.modules.pop("run_posebusters_v2", None)
        with self.assertRaises(FC.CacheError) as ctx:
            FC.load_pb_runner(self.stale_repo())
        self.assertEqual(ctx.exception.reason, "stale_reference_graph_api")
        self.assertNotIn("run_posebusters_v2", sys.modules.keys() - {"run_posebusters_v2"})

    def test_verified_geometry_always_passes_flag(self):
        import frozen_cache as FC
        calls = []

        class Fake:
            @staticmethod
            def _load_target_geometry(target_dir, *, verify_reference_graph=False):
                calls.append(verify_reference_graph)
                return "geometry"
        self.assertEqual(FC.verified_geometry(Fake, self.root), "geometry")
        self.assertEqual(calls, [True])

    def test_current_runner_supports_flag(self):
        import frozen_cache as FC
        sys.modules.pop("run_posebusters_v2", None)
        pb = FC.load_pb_runner(REPO)
        FC.require_reference_graph_support(pb)
        self.assertEqual(Path(pb.__file__).resolve(), (BENCH / "posebusters_v2/run_posebusters_v2.py").resolve())

    def test_positional_only_or_varargs_do_not_count(self):
        import frozen_cache as FC

        class Fake:
            @staticmethod
            def _load_target_geometry(target_dir, *args, **kwargs):
                return None
        with self.assertRaises(FC.CacheError):
            FC.require_reference_graph_support(Fake)

    def test_each_driver_refuses_stale_runner(self):
        import frozen_cache as FC
        for name in ("run_frozen_ablation", "confirm_p4_heldout", "generalization_audit"):
            module = load("drv_" + name, ES / f"{name}.py")
            old = module.REPO
            module.REPO = self.stale_repo()
            sys.modules.pop("run_posebusters_v2", None)
            try:
                with self.assertRaises(FC.CacheError, msg=name):
                    module._load_pb()
            finally:
                module.REPO = old


class DockRunCache(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        import frozen_cache as FC
        self.FC = FC

    def rejects(self, reason, **write_kw):
        run = write_run(self.root / f"r{len(list(self.root.iterdir()))}", **write_kw.pop("w", {}))
        kw = expected(**write_kw)
        with self.assertRaises(self.FC.CacheError) as ctx:
            self.FC.validate_dock_run(run, **kw)
        self.assertEqual(ctx.exception.reason, reason)

    def test_failed_attempts_are_distinct_from_pose_cache(self):
        from confirm_p4_heldout import DockFailed, record_failure
        staging = write_run(self.root/'stage', status='no_valid_pose', exit_code=1)
        path = staging/'manifest.json'
        manifest = json.loads(path.read_text())
        manifest['poses'] = []
        manifest['effort']['num_modes_written'] = 0
        path.write_text(json.dumps(manifest))
        final = self.root/'run'
        for seed in (42, 43):
            record_failure(staging, final, expected(seed=seed), DockFailed(1, 2.5, 'no pose'))
        self.assertFalse(final.exists())
        records = [json.loads(f.read_text()) for f in self.root.glob('run.failed-*/attempt.json')]
        self.assertEqual(sorted(r['status'] for r in records), ['no_valid_pose', 'process_error'])
        self.assertTrue(all(r['wall_s'] == 2.5 and 'manifest.json' in r['artifacts'] for r in records))

    def test_valid_run(self):
        receipt = self.FC.validate_dock_run(write_run(self.root / "ok"), **expected())
        self.assertEqual((receipt["seed"], receipt["pose_count"], receipt["binary_sha256"]), (42, 2, BINARY))

    def test_seed_and_task_identity(self):
        self.rejects("seed", seed=43)
        self.rejects("seed", w={"seed": 43})
        self.rejects("tasks", w={"n_poses": 2}, max_poses=1)

    def test_binary_ptx_config_input_hashes(self):
        self.rejects("binary_hash", binary_sha256="f" * 64)
        self.rejects("ptx_hash", w={"backend": "cuda", "ptx": PTX}, backend="cuda", ptx_sha256="9" * 64)
        self.rejects("ptx_hash", w={"ptx": PTX})  # CPU task must not carry CUDA data
        self.rejects("config", configuration={**CONFIG, "num_modes": 20})
        self.rejects("config_hash", config_sha256="0" * 64)
        self.rejects("config_hash", w={"config_sha": "xyz"})
        self.rejects("input_hash", input_sha256={"receptor": "0" * 64})

    def test_cuda_run_with_matching_ptx(self):
        run = write_run(self.root / "g", backend="cuda", ptx=PTX)
        self.FC.validate_dock_run(run, **expected(backend="cuda", ptx_sha256=PTX,
                                                  configuration={**CONFIG, "backend": "cuda"}))

    def test_no_valid_pose_is_never_a_hit(self):
        self.rejects("no_valid_pose", w={"status": "no_valid_pose", "exit_code": 1})

    def test_incomplete_status_or_exit(self):
        self.rejects("incomplete", w={"exit_code": 1})
        self.rejects("incomplete", w={"status": "failed"})

    def test_schema(self):
        self.rejects("schema", w={"tamper_manifest": lambda m: m.update(schema_version="fd-ad4-dock-v1")})

    def test_missing_and_truncated_artifacts(self):
        run = write_run(self.root / "m")
        (run / "scores.tsv").unlink()
        with self.assertRaises(self.FC.CacheError) as ctx:
            self.FC.validate_dock_run(run, **expected())
        self.assertEqual(ctx.exception.reason, "incomplete")
        run = write_run(self.root / "t")
        text = (run / "poses.pdbqt").read_text()
        (run / "poses.pdbqt").write_text(text[: len(text) // 2])
        with self.assertRaises(self.FC.CacheError) as ctx:
            self.FC.validate_dock_run(run, **expected())
        self.assertEqual(ctx.exception.reason, "checksum")

    def test_malformed_manifest(self):
        for body in ("", "{", "[]", '{"status": NaN}'):
            run = write_run(self.root / f"x{abs(hash(body))}")
            (run / "manifest.json").write_text(body)
            with self.assertRaises(self.FC.CacheError) as ctx:
                self.FC.validate_dock_run(run, **expected())
            self.assertEqual(ctx.exception.reason, "unparseable", body)

    def test_unparseable_poses_and_scores_with_valid_checksums(self):
        for name, content in (("poses.pdbqt", "MODEL 1\nATOM      1  C   LIG A   1       0.000   0.000   0.000\n"),
                              ("poses.pdbqt", "MODEL 1\nENDMDL\nENDMDL\n"),
                              ("scores.tsv", "rank\treported_score\n1\tnan\n2\t-1.0\n"),
                              ("scores.tsv", "rank\treported_score\n2\t-1.0\n1\t-1.0\n"),
                              ("scores.tsv", "rank\treported_score\n1\n2\t-1.0\n")):
            def tamper(manifest, name=name, content=content):
                pass
            run = write_run(self.root / f"u{abs(hash((name, content)))}")
            (run / name).write_text(content)
            m = json.loads((run / "manifest.json").read_text())
            for a in m["artifacts"]:
                if a["name"] == name:
                    a["sha256"], a["bytes"] = sha(run / name), (run / name).stat().st_size
            (run / "manifest.json").write_text(json.dumps(m))
            with self.assertRaises(self.FC.CacheError, msg=content):
                self.FC.validate_dock_run(run, **expected())

    def test_pose_count_disagreement(self):
        self.rejects("tasks", w={"tamper_manifest": lambda m: m["effort"].update(num_modes_written=5)})

    def test_stage_promotes_atomically_and_reuses(self):
        final = self.root / "runs/1abc-42"
        calls = []

        def produce(staging):
            calls.append(staging)
            write_run(staging)
        self.FC.stage_dock_run(final, produce, **expected())
        self.assertTrue((final / self.FC.RECEIPT_NAME).is_file())
        self.assertEqual([p.name for p in final.parent.iterdir()], ["1abc-42"])
        self.FC.stage_dock_run(final, produce, **expected())
        self.assertEqual(len(calls), 1)  # second call was a validated hit

    def test_failed_or_invalid_production_leaves_nothing(self):
        final = self.root / "runs/t-1"

        def boom(staging):
            write_run(staging)
            raise RuntimeError("killed")
        with self.assertRaises(RuntimeError):
            self.FC.stage_dock_run(final, boom, **expected())
        self.assertEqual(list(final.parent.iterdir()), [])
        with self.assertRaises(self.FC.CacheError):
            self.FC.stage_dock_run(final, lambda s: write_run(s, status="no_valid_pose", exit_code=1), **expected())
        self.assertEqual(list(final.parent.iterdir()), [])

    def test_partial_existing_dir_is_quarantined_not_trusted(self):
        final = self.root / "runs/t-2"
        write_run(final)  # complete files but never receipted: legacy / interrupted promotion
        (final / "scores.tsv").unlink()
        self.FC.stage_dock_run(final, lambda s: write_run(s), **expected())
        names = sorted(p.name for p in final.parent.iterdir())
        self.assertEqual(names, ["t-2", "t-2.rejected-0"])
        self.assertTrue((final / "scores.tsv").is_file())

    def test_receipt_tamper_and_substitution(self):
        final = self.root / "runs/t-3"
        self.FC.stage_dock_run(final, lambda s: write_run(s), **expected())
        receipt = json.loads((final / self.FC.RECEIPT_NAME).read_text())
        receipt["task_id"] = "other-42"
        (final / self.FC.RECEIPT_NAME).write_text(json.dumps(receipt))
        with self.assertRaises(self.FC.CacheError) as ctx:
            self.FC.validate_dock_run(final, **expected())
        self.assertEqual(ctx.exception.reason, "identity")
        # a run produced for another seed cannot stand in for this one
        other = self.root / "runs/t-4"
        self.FC.stage_dock_run(other, lambda s: write_run(s, seed=43), **expected(seed=43, task_id="t-43"))
        with self.assertRaises(self.FC.CacheError):
            self.FC.validate_dock_run(other, **expected())


class FeatureCache(unittest.TestCase):
    TARGETS = ["1abc", "2def"]
    SEEDS = [42, 43]

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        import frozen_cache as FC
        self.FC = FC
        self.header = list(FC.FEATURE_HEADER)
        self.identity = FC.feature_identity(kind="t", coord_mode="all-atom", saturation=True,
                                            scorer_binary_sha256=BINARY, seeds=self.SEEDS,
                                            targets=self.TARGETS, header=self.header)

    def rows(self):
        out = []
        for t in self.TARGETS:
            for s in self.SEEDS:
                for rank in (1, 2):
                    row = dict.fromkeys(self.header, "0.5")
                    row.update(target=t, seed=str(s), cid=str(s * 100 + rank), orig_rank=str(rank), valid="1")
                    out.append(row)
        return out

    def stage(self, rows=None, header=None, name="staged.tsv"):
        path = self.root / name
        header = header or self.header
        with path.open("w") as f:
            f.write("\t".join(header) + "\n")
            for r in (rows if rows is not None else self.rows()):
                f.write("\t".join(r.get(h, "0") for h in header) + "\n")
        return path

    def publish(self, **kw):
        final = self.root / "features.tsv"
        self.FC.write_feature_table(final, self.stage(**kw), self.identity)
        return final

    def test_round_trip(self):
        final = self.publish()
        self.assertEqual(len(self.FC.load_feature_table(final, self.identity)), 8)
        self.assertFalse((self.root / "staged.tsv").exists())

    def rejects(self, reason, final, identity=None):
        with self.assertRaises(self.FC.CacheError) as ctx:
            self.FC.load_feature_table(final, identity or self.identity)
        self.assertEqual(ctx.exception.reason, reason)

    def test_missing_marker_or_table(self):
        final = self.publish()
        Path(str(final) + self.FC.FEATURE_META_SUFFIX).unlink()
        self.rejects("incomplete", final)
        self.rejects("incomplete", self.root / "absent.tsv")

    def test_identity_mismatches(self):
        final = self.publish()
        for key, value in (("scorer_binary_sha256", "0" * 64), ("coord_mode", "heavy-only"),
                           ("saturation", False), ("seeds", [42]), ("targets", ["1abc"]), ("kind", "u")):
            self.rejects("identity", final, {**self.identity, key: value})

    def test_checksum_and_partial_append(self):
        final = self.publish()
        with final.open("a") as f:
            f.write("x\n")
        self.rejects("checksum", final)

    def test_header_schema(self):
        with self.assertRaises(self.FC.CacheError) as ctx:
            self.publish(header=self.header[:-1])
        self.assertEqual(ctx.exception.reason, "schema")

    def test_missing_task_is_no_valid_pose_not_cacheable(self):
        with self.assertRaises(self.FC.CacheError) as ctx:
            self.publish(rows=[r for r in self.rows() if not (r["target"] == "2def" and r["seed"] == "43")])
        self.assertEqual(ctx.exception.reason, "tasks")
        self.assertFalse((self.root / "features.tsv").exists())

    def test_unplanned_duplicate_nan_and_valid_flag(self):
        bad = []
        extra = self.rows() + [{**self.rows()[0], "seed": "99"}]
        bad.append(("tasks", extra))
        bad.append(("tasks", self.rows() + [self.rows()[0]]))
        nan = self.rows()
        nan[0]["vina_inter"] = "nan"
        bad.append(("unparseable", nan))
        flag = self.rows()
        flag[0]["valid"] = "2"
        bad.append(("unparseable", flag))
        for reason, rows in bad:
            with self.assertRaises(self.FC.CacheError) as ctx:
                self.publish(rows=rows)
            self.assertEqual(ctx.exception.reason, reason)

    def test_failed_publish_keeps_previous_pair_consistent(self):
        final = self.publish()
        with self.assertRaises(self.FC.CacheError):
            self.publish(rows=[r for r in self.rows() if r["target"] != "2def"])
        self.assertEqual(len(self.FC.load_feature_table(final, self.identity)), 8)

    def test_atomic_write_text(self):
        target = self.root / "sub/summary.json"
        self.FC.atomic_write_text(target, "{}\n")
        self.assertEqual(target.read_text(), "{}\n")
        self.assertEqual([p.name for p in target.parent.iterdir()], ["summary.json"])

    def test_header_constants_match_driver(self):
        ablation = load("ablation_hdr", ES / "run_frozen_ablation.py")
        self.assertEqual(tuple(ablation.RAW_COLS), self.FC.RAW_COLS)


if __name__ == "__main__":
    unittest.main()
