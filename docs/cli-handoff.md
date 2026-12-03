# CLI 구현 인계

기준일 2026-12-03, 통합 기준 `53b663e`. 먼저 프로젝트 범위와 작업 규칙을
읽고 실제 HEAD, working tree, 관련 PR의 base/head 및 CI를 확인한다.
백로그에서 완료 근거와 선행조건을 확인해 다음 작업을 선택한다.
[프로젝트 개요](../PROJECT.md), [에이전트 규칙](../AGENTS.md), [문서 목차](README.md),
[작업 백로그](implementation-backlog.md), [결정 기록](open-decisions.md)

## 지금 실행할 명령

```bash
git status --short --branch
git log -1 --oneline
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --locked --offline -- -D warnings
cargo test --workspace --locked --offline
cargo test -p fd-cuda --example fd009_optimizer_bench --locked --offline
cargo run -p fd-cli --locked --offline -- status
cargo run -p fd-cli --locked --offline -- --help
cargo run -p fd-cli --locked --offline -- inspect-input fixtures/pdb_complexes/3ptb/receptor.pdbqt --format pdbqt
cargo run --release -p fd-cli --locked --offline -- dock \
  --receptor fixtures/pdb_complexes/3ptb/receptor.fdmol \
  --ligand fixtures/pdb_complexes/3ptb/ligand.fdmol \
  --box-json fixtures/pdb_complexes/3ptb/box.json \
  --out-dir /tmp/fd-dock-3ptb --backend cpu --refine-direct rescore
```

고정 Rust 1.85.1 toolchain을 설치한 뒤에는 외부 Cargo crate 없이 offline 빌드가
가능하다. `plan`은 설정 검사용이며 `demo`는 CPU 수치 예제다. 실제 도킹은
`dock`으로 실행한다. `--backend cuda`는 실제 장치에서 실행하며 driver 또는
장치 오류를 반환한다. Python 브리지·비교 도구는 각각 `tools/tests`,
`benchmarks/tests`를 `python3 -m unittest discover -s`로 검증한다.
실장치 테스트는 할당된 GPU에서 별도 실행한다.
[GPU 검증 명령](release-checklist.md#4-cpu-vs-gpu-validation)

## Current and Wave G CLI

`status`, `--help`로 13개 명령을 확인한다. 입력/타입 조회는 `atom-types`,
`inspect-pdbqt`, `inspect-prepared`, `inspect-input`을 사용한다. `score-complex`와
`score-pair`는 점수 레퍼런스, `plan`과 `demo`는 설정 검증과 수치 예제다.
`dock`, `screen`은 도킹을 실행하고 `prepare-input`, `rescore`는 외부
어댑터를 호출한다.
[명령과 산출물](cli-and-artifacts.md#1-current-command-surface)
[릴리스 검증 기록](release-checklist.md#3-recorded-verification-2026-12-02)

Wave O12 변경: CPU `dock`/`screen`은 준비된 evaluator로 시스템·grid·수용체
지문을 한 번만 검증한다. 산출물은 `e7e27bd`와 byte 단위로 같고, 고정된 네 복합체의
전체 프로세스 CPU 시간은 3.5–15.7배 짧아졌다([부록](../benchmarks/unidock_comparison_report.md)).
각 `manifest.json`에는 추가 필드 `pose_geometry`(기록된 모든 pose에 대한
`validate_pose_geometry` 요약)가, `multi_seed_manifest.json`에는 완료된 seed를 합친
RMSD 다양성 top-K인 `ensemble_poses`가 있다. `score-complex --scoring ferrum-s0`과 부분 구현 `--scoring ferrum-s1 --ferrum-features PATH`는 실험적
CPU direct 레퍼런스이며 `dock`/`screen`에서는 쓸 수 없다([FerrumScore](ferrumscore-effdock.md)).
`restraints`, `stratified_init`(Halton), `geom_precond`(대각 precondition)는 `dock`의 opt-in CPU 플래그로 연결되어 있다(`screen`/CUDA 제외).

| 명령과 작업 | 현재 동작 (`53b663e`) |
| --- | --- |
| `dock`, Q-007 | 준비된 `fdmol-v1`로 CPU/CUDA grid MC + local search를 수행한다. 기본 탐색 예산은 `--mc-steps auto`, `--local-evals auto` (`dof-scaled-v1`)이며, `--cpu-threads`/`--cpu`로 병렬 active-type FP64 그리드 및 병렬 체인 최적화를 제어한다. `--seeds S1,S2,...` 또는 `--num-seeds N`은 단일 그리드 + 동종 GPU 배치 패킹으로 멀티시드 실행을 수행하고 `<out-dir>/seeds/seed_<S>/` 및 `multi_seed_summary.tsv`/`multi_seed_manifest.json` (`fd-dock-multiseed-v1`)을 기록한다. CUDA는 Rust bundled PTX와 `rust-bundled` provenance를 사용한다. `--cuda-kernels` 선택은 제거되었고, `--cuda-mapping` 및 opt-in `--resident-mc`(`opt00`/`opt01`)는 유지된다. `--refine-direct none\|rescore\|minimize` 및 `--refine-top-k N`을 지원한다. CPU 전용 opt-in `--restraints-json PATH`(`fd-restraints-v1`, 탐색 목적함수에만 반영), `--init-sampler random\|halton`, `--precondition none\|diagonal`(`opt00`/`opt01`)은 `--backend cuda`에서 종료 코드 2이며 기본값에서는 manifest와 `config_sha256`이 바뀌지 않는다. [Q-007](open-decisions.md#q-007-resolution) |
| `screen`, FD-010/011 | `--manifest PATH --out-dir DIR`에 준비된 작업을 지정한다. `--mc-steps N\|auto`, `--local-evals N\|auto`(manifest 내 `"auto"` 포함), `--cpu-threads`/`--cpu`, opt-in `--resident-mc`를 지원하고, 호환되는 동일 리간드 CUDA 작업을 `--max-inflight` 하에서 동종 배치 패킹한다. PR #7/#11의 `--prep-prefetch`와 `--output-worker`는 CPU 작업을 도킹과 겹쳐 실행한다. `--host-budget-mib`, `--device-budget-mib`는 스케줄러 추정치다. PR #9의 `--devices` 또는 `--device-ordinals`에서 ordinal 하나는 단일 장치를 선택하고, 2개 이상이면 장치별 CUDA 소유 스레드가 정적 shard를 실행한다. 인자/manifest/출력 충돌 검증은 종료 코드 2, 장치 탐색 실패/비표시 ordinal은 코드 1이다. `--refine-direct none\|rescore\|minimize`와 `--refine-top-k N`은 `dock`과 같은 의미로 완료된 모든 작업에 적용된다(`--refine-top-k`는 `rescore` 또는 `minimize`가 필요). 물리 GPU 2대 이상 실행과 이종 리간드 단일 런치 패킹은 미구현·미검증이다. [다중 장치](multi-device-runtime.md), [Prefetch](prepared-prefetch.md), [Output worker](output-worker.md), [FD-010 보고서](../benchmarks/fd010_screening_report.md) |
| `inspect-input` | `--format`은 `pdb`, `pdbqt`, `sdf`(V2000/V3000), `mmcif`(`_atom_site`), `xyz`(단일 프레임)를 받는다. XYZ에는 chain, bond, model 정보가 없으므로 준비 정책을 적용하지 않고 `inspected-only`로 보고한다. [Gateway](../crates/fd-chem/src/gateway.rs) |
| `prepare-input` | `fd_chem::prep_adapter`로 외부 프로그램을 실행하고 요청한 역할의 `fdmol-v1`과 PDBQT를 검증한다. protonation, 수소, bond order, charge 결정은 외부 도구의 책임이다. [준비 어댑터](../crates/fd-chem/src/prep_adapter.rs) |
| `rescore`, FD-012.01/.02 | 완료된 `dock`의 최종 pose를 `fd_scoring::rescore`의 `fd-rescore-batch-v1` subprocess로 평가한다. pose ID, 외부 점수 방향과 단위를 확인하고 empirical 점수를 별도로 보존한다. 학습된 외부 모델 가중치는 구현되어 있지 않다. [Rescore 계약](../crates/fd-scoring/src/rescore.rs) |
| `score-pair --ad4`, FD-014.03/.04 | `--ad4-a TYPE --ad4-b TYPE --distance ANGSTROM`으로 `fd_scoring::ad4`의 AD4.2 CPU pair energy와 gradient를 계산한다. 라이브러리는 조합 가능한 CPU term 7개도 제공한다. AD4 GPU grid와 docking은 구현되어 있지 않다. [AD4](../crates/fd-scoring/src/ad4.rs), [custom terms](../crates/fd-scoring/src/custom.rs) |

Wave G3–G5에서는 Linux에서 `O_NOFOLLOW | O_NONBLOCK`과
`/proc/self/fd`로 준비 결과를 검증한다. 외부 프로세스는 private scratch의
파일 디스크립터를 사용한다. 준비 결과는 `(dev, ino)`로 확인하며 hard link로
게시하고 실패 시 확인된 객체만 정리한다. `rescore`는 `manifest.json`에
기록된 `poses.pdbqt`, `scores.tsv`의 SHA-256과 byte 수를 먼저 검증한다.
[파일 및 프로세스 경계](cli-and-artifacts.md#5-failure-cancellation-and-output-integrity)

## 비교 근거와 다음 작업

- FD-003.04는 네 복합체의 Vina/Vinardo 1.2.7 crystal-pose 점수, 버전 관리되는
  `vinardo_reference.json` fixture, release 빌드의 Vinardo grid convergence를
  기록한다. GPU 8 A cutoff 잔차가 FP32 좌표 양자화에서 생긴다는 근거도 있다.
  pair 항은 해석식이며 upstream Vina spline table은 구현되어 있지 않다.
  upstream per-term/gradient 비교는 남아 있다. [Vinardo 비교](compatibility-and-validation.md#92-vinardo-127-crystal-pose-comparison),
  [cutoff 검증](compatibility-and-validation.md#93-gpu-grid-8-a-cutoff-residual-root-cause)
- FD-008.04는 네 복합체에서 CUDA와 PyPI `vina 1.2.7` 도킹을 합쳐 총 86회 실행했다.
  보고서의 FerrumDock run은 grid 점수를 기록하며 Vina에서 별도 direct rescore를
  수행했다. [비교 보고서](../benchmarks/fd008_upstream_comparison.md)
- FD-009는 seed 42/43/44, automorphism 보정 RMSD, `opt01` history 3/5/7을
  기록한다. `m = 11`은 `FD_LBFGS_MAX_HISTORY=7`에서 거절되며 기본값은
  `opt00`이다. [보고서](../benchmarks/fd009_optimizer_report.md),
  [manifest](../benchmarks/fd009_manifest.json)
- FD-010의 `cross_ligand`와 CLI 동종 배치 패킹(`dock --seeds`/`--num-seeds`,
  `screen --max-inflight`), opt-in `--resident-mc`가 통합되었으며, `fd-cuda::multi_gpu`
  라이브러리는 GPU 1대와 모의 2/4대 테스트 기록이 있다. PR #12의 `fd-cuda::heterogeneous`와
  Wave H의 `hetero_dispatch`는 서로 다른 리간드의 host packing·계획을 구현했다.
  다음 핵심 과제는 `screen`의 **이종 리간드(heterogeneous) GPU 단일 런치 패킹 연결**,
  단일 고DOF 리간드용 **warp-cooperative 커널(`CR-06`) `dock` 연결**, `CR-08` 다중 복합체
  품질 격차 해소, 그리고 FD-011 물리 2+ GPU 검증이다.
  [다음 CUDA 작업](device-resident-search-next.md),
  [Pool 검증](../crates/fd-cuda/tests/multi_gpu_and_batch.rs)
- Wave M/N에서 `fd-scoring::ad4_grid`/`ad4_map`, `fd-scoring::custom` F0/F1 프로파일,
  `fd-optim::lga`, CPU active-type 병렬 그리드/탐색 및 `auto` 자유도 예산(`53b663e`)이
  추가되었다. 단일 복합체 CPU vs GPU 실측 및 53b663e 검증 수치는
  [릴리스 검증 기록](release-checklist.md#3-recorded-verification-2026-12-02)을 참조한다.
- PR #13의 `fd-core::geometry_metric`은 CPU fixed-chart scaling
  레퍼런스다. FD-009는 더 넓은 quality/time 비교와 별도 scaling 실험이
  남아 있다. [기하 실험](geometry-aware-optimizer.md)
- PR #8의 `tools/prepare_input.py`는 선택한 PDB, SDF, SMILES를 처리하는
  별도 도구다. Rust `prepare-input`의 subprocess 인터페이스와 호출
  형식이 다르다. PR #10의 `benchmarks/compare_engines.py`는 준비 입력의
  단일 복합체 latency 비교를 실행한다. pinned chemistry 및 GNINA/Uni-Dock
  실행 검증은 남아 있다. [준비 브리지](raw-preparation-bridge.md),
  [외부 비교 도구](external-benchmark-runner.md)
- 라이선스 `D-015`/`Q-019`와 배포는 열려 있다. 각 작업에서 실행한
  명령, 정량 결과, 지원 범위, 미실행 검증과 다음 작업을 기록한다.
  CUDA 작업은 source/PTX 일치와 실제 장치 검증을 확인한다.
  [릴리스 기준](release-checklist.md), [작업 우선순위](../PROJECT.md#execution-roadmap)

## 작업별로 추가로 읽을 문서

| 작업 | 상세 문서 |
| --- | --- |
| 입력/파싱/원자 대응 | [Prepared input](prepared-input-spec.md), [Chemistry/scoring](chemistry-and-scoring.md) |
| 좌표/미분/MC/후보 관리 | [Pose and search](search-and-pose-spec.md) |
| CUDA ABI/메모리/스트림/재시도 | [CUDA backend](cuda-backend-spec.md) |
| Scorer 교체/외부 rescoring | [Scoring extensions](scoring-extension-spec.md) |
| CLI/결과 파일/부분 실패 | [CLI and artifacts](cli-and-artifacts.md) |
| 수치/호환성/성능 검증 | [Compatibility/validation](compatibility-and-validation.md), [Benchmarks](benchmarks.md) |
| 빌드/지원 환경/배포 | [Runtime and release](runtime-and-release.md) |

## 반드시 보존할 계산 계약

- 좌표는 Å, 각도는 radian, gradient는 energy의 미분이다. Force와 부호가 반대다.
- 원자 순서/ID, 수소 처리, protonation, bond order, aromaticity가 scoring 결과를 바꾼다.
- PDBQT의 atom type 한 칸을 읽는 것과 화학적 타입 판정은 서로 다른 작업이다.
- Pair energy, ligand 내부 energy, box penalty, 최종 affinity 보정은 구분한다.
- Grid의 energy와 gradient는 동일한 보간식에서 계산한다.
- Vina/GNINA 호환성은 버전과 preparation 조건을 고정해 항목별로 검증한다.
- 단순 CPU→GPU 이식과 탐색 budget·optimizer 변경 효과를 분리한다.

이전 논의의 10배·30–50배 같은 숫자는 검증 결과나 합격 기준으로 채택하지 않았다.
Uni-Dock의 paired-batch 비교는 남아 있다. 연구 기능이나 학습된 모델의 채택은
별도 검증과 결정이 필요하다.
