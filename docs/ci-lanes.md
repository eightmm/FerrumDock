# FerrumDock CI Lanes

This document summarizes the independent GitHub Actions CI lanes under
`.github/workflows/`, their execution boundaries, security gating for private
hardware, and realistic infrastructure constraints.

## Lane matrix

| Lane | Workflow | Runner | Triggers | Protected environment | Scope |
| --- | --- | --- | --- | --- | --- |
| CPU | [ci.yml](../.github/workflows/ci.yml) | `ubuntu-latest` | `push` (`main`, tags), `pull_request`, `workflow_dispatch` | None (hosted) | Pinned Rust `1.100.1` (`fmt`, strict `clippy`, locked offline workspace tests, example tests, release notices/installer tests, internal Linux archive staging, same-runner rebuild in a fresh Cargo target with byte-for-byte comparison, driver-free smoke, PyArrow Parquet cross-read, CLI reference smoke) |
| Python (tools & workflow contracts) | [preparation-policy.yml](../.github/workflows/preparation-policy.yml) | `ubuntu-latest` | `push` (`main`, tags, path-filtered), `pull_request` (path-filtered), `workflow_dispatch` | None (hosted) | `py_compile` across `tools/` and `tools/release/`, offline `tools/tests` unit tests including `.github/workflows` security/pin contract checks |
| Python (benchmarks & evidence) | [benchmark-policy.yml](../.github/workflows/benchmark-policy.yml) | `ubuntu-latest` | `push` (`main`, tags, path-filtered), `pull_request` (path-filtered), `workflow_dispatch` | None (hosted) | `py_compile` across `benchmarks/`, offline `benchmarks/tests` unit tests, `search_policy_comparison.py --self-test`, and committed search-policy/steric evidence replay checks |
| Upstream Vina 1.2.7 | [upstream-vina.yml](../.github/workflows/upstream-vina.yml) | `ubuntu-latest` | `push` (`main`, tags, path-filtered), `pull_request` (path-filtered), `workflow_dispatch` | None (hosted) | Checked-in `fd-scoring` / `fd-chem` Vina/Vinardo oracle tests, `vina127_reference` unit tests, and live PyPI `vina==1.2.7` wheel comparison on the four committed complexes (`3ptb`, `1stp`, `1hsg`, `10gs`) |
| CUDA build / PTX | [cuda-ptx.yml](../.github/workflows/cuda-ptx.yml) | Hosted `ubuntu-latest` (`ptx-provenance-and-abi`); private `[self-hosted, linux, x64, cuda-ptx-builder]` (`ptx-regenerate`) | Hosted job: `push`, `pull_request` (path-filtered), `workflow_dispatch`. Private job: `workflow_dispatch` with `regenerate_ptx=true` only | `cuda-ptx-builder` (private job only) | Hosted job checks `build_rust_ptx.sh` syntax, `kernels/rust-ptx/manifest.json` vs PTX/source SHA-256 and `.entry` exports, and host-side `fd-cuda` ABI tests (no GPU). Private job fails closed on missing Rust `1.99.1`, `cargo-oxide`, or CUDA 12.9.1 `libdevice.10.bc`, regenerates PTX, and requires zero git diff |
| Single GPU | [gpu-single.yml](../.github/workflows/gpu-single.yml) | `[self-hosted, linux, x64, gpu-single]` | `workflow_dispatch` only | `gpu-single` | Live CUDA `doctor --smoke`, `fd-cuda` ignored GPU suite (skipping 2-GPU affinity test), `dock_real_pdb`, `screen_cli` (skipping 2-GPU test), optional `ad4_dock_cli`/`ws21_operations` (skipping external 1IEP AutoGrid fixture), and optional WS26 `conformance_gate.py --run --require-gpu` |
| Multi-GPU | [gpu-multi.yml](../.github/workflows/gpu-multi.yml) | `[self-hosted, linux, x64, gpu-multi]` | `workflow_dispatch` only | `gpu-multi` | Requires `>= 2` distinct physical NVIDIA GPUs (verified via `nvidia-smi` count and distinct PCI bus IDs), `doctor --smoke` on both ordinals, `live_two_device_screen_preserves_task_identity`, `FD_AFFINITY_TEST_DEVICES` `live_two_ordinals_affinity_matches_static`, and two-device `ensemble_dock_cli` tests |
| Large / soak | [soak-large.yml](../.github/workflows/soak-large.yml) | Hosted `ubuntu-latest` (`cpu-large-release`); private `[self-hosted, linux, x64, gpu-soak]` (`gpu-soak`) | `workflow_dispatch` only | `gpu-soak` (private job only) | Hosted job runs release-mode slow CPU tests (`vinardo_grid_convergence_all_complexes_release`, `bench_o2_automorphism_pruning_before_vs_after`), `manifest_preflight.py` (1k/10k/100k tasks), `screen_scaling.py --cpu-smoke`, and `ops_qualification.py --self-test`. Private job runs live GPU `scaling-smoke`, or validates existing external `prepared-scale` shards / `ops-sustained` evidence JSON (never fabricates datasets) |
| Internal Linux package | [release.yml](../.github/workflows/release.yml) | `ubuntu-22.04` | `workflow_dispatch`, tag `push` | None (uploads artifact only when repository is private) | Reproducible two-build package comparison (`SHA256SUMS`) and local installer/notices tests |

## Security invariants for private infrastructure

1. **No untrusted PR code on self-hosted runners.** None of the self-hosted jobs
   (`ptx-regenerate`, `single-gpu`, `multi-gpu`, `gpu-soak`) can be triggered by
   `pull_request`, `pull_request_target`, or `push`. Every self-hosted job is
   gated by `github.event_name == 'workflow_dispatch'`, enforces the same check
   in its first shell step, disables credential persistence on checkout
   (`persist-credentials: false`), and declares a protected GitHub Environment.
2. **Protected GitHub Environments.** Before enabling any self-hosted runner,
   repository administrators must create and protect the four environments
   (`cuda-ptx-builder`, `gpu-single`, `gpu-multi`, `gpu-soak`) with required
   reviewers and deployment branch restrictions (`main` only). Private jobs also check
   the repository and `refs/heads/main` before runner selection. Configure two
   assigned devices as visible ordinals `0,1` for the multi-GPU CLI tests.
   Management-interface device counts alone do not certify CUDA visibility.
3. **No shell injection from dispatch inputs.** All `workflow_dispatch` inputs
   are passed through job `env:` variables rather than interpolated directly
   into `run:` scripts.
4. **Fail closed on missing prerequisites.** Private lanes check hardware,
   driver, toolchain, and external input paths before executing tests and exit
   non-zero on any missing requirement. Explicitly requested CUDA checks never
   fall back to CPU.

## Realistic constraints and non-claims

- **No self-hosted runners are provisioned by this repository.** Adding the
  workflow files does not create `cuda-ptx-builder`, `gpu-single`, `gpu-multi`,
  or `gpu-soak` runners; those require maintainer-managed Linux x86_64 hosts
  registered with the matching labels and protected environments.
- **CPU CI does not establish CUDA or GPU validation.** The hosted
  `ptx-provenance-and-abi` job verifies checked-in PTX digests, entry points,
  and host ABI layouts only; it does not invoke `cargo-oxide` or run device
  kernels.
- **Upstream Vina hosted lane relies on PyPI binary wheels.** `upstream-vina.yml`
  installs `vina==1.2.7` with `--only-binary=:all:` on Python 3.12 Linux x86_64
  and fails closed if no matching wheel is available. It covers the four
  committed PDB complexes (`3ptb`, `1stp`, `1hsg`, `10gs`), not external
  PoseBusters/Panel v2 datasets or AutoGrid4 `FD_AD4_1IEP_SOLUTION` files.
- **External large/soak datasets are not committed.** `soak-large.yml`
  (`prepared-scale` and `ops-sustained` modes) requires pre-existing prepared
  library shards or sustained operational evidence files on the private runner
  and fails closed if they are not supplied.
- **Workflow tests verify contracts, not live execution.** Running
  `python3 -m unittest tools/tests/test_ci_workflows.py` validates YAML
  structure, security gates, action SHA pins, and toolchain/PTX pin consistency
  locally; it does not simulate GitHub Actions runner scheduling or GPU
  hardware.
