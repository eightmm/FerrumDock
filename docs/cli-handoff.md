# CLI 구현 인계

기준일 2026-12-02. [문서 목차](README.md), [작업 백로그](implementation-backlog.md),
[결정 기록](open-decisions.md), [릴리스 체크리스트](release-checklist.md)에서
작업 범위와 검증 근거를 확인한다.

## 지금 실행할 명령

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --locked --offline -- -D warnings
cargo test --workspace --locked --offline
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
장치 오류를 반환한다.

## Current and Wave G CLI

Wave G1에서 아래 명령과 옵션을 `crates/fd-cli`에 통합했다. `status`와
최상위 `--help`, CPU 통합 테스트에서 지원 범위를 확인했다.
[릴리스 검증 기록](release-checklist.md#3-recorded-verification-2026-12-02)

| 명령과 작업 | 현재 동작 |
| --- | --- |
| `dock`, Q-007 | 준비된 `fdmol-v1`로 CPU/CUDA grid search를 수행한다. CLI와 최상위 도움말에 `--refine-direct none\|rescore\|minimize`가 있으며 기본값은 `none`이다. `rescore`는 최종 후보의 CPU direct 점수를 계산하고, `minimize`는 제한된 CPU local refinement를 추가한다. 두 모드 모두 grid/direct 점수를 각각 기록한다. [Q-007](open-decisions.md#q-007-resolution) |
| `screen`, FD-010/011 | `--manifest PATH --out-dir DIR`로 단일 장치에서 실행한다. receptor grid cache, atom/torsion bucket, stage timing을 기록한다. `cross_ligand` solver와 `multi_gpu` pool은 라이브러리에 있다. `--backend cuda --device-ordinals`는 실행 전에 `MultiGpuConfig`로 목록을 검증한다. ordinal 하나면 해당 장치에서 실행하고, 유효한 ordinal이 둘 이상이면 작업 시작 전에 종료 코드 1을 반환한다. 물리 GPU 2대 이상 검증, CLI 작업 분배, scaling은 남아 있다. [Screening 보고서](../benchmarks/fd010_screening_report.md), [CLI 테스트](../crates/fd-cli/tests/screen_cli.rs) |
| `inspect-input` | `--format`은 `pdb`, `pdbqt`, `sdf`(V2000/V3000), `mmcif`(`_atom_site`), `xyz`(단일 프레임)를 받는다. XYZ에는 chain, bond, model 정보가 없으므로 준비 정책을 적용하지 않고 `inspected-only`로 보고한다. [Gateway](../crates/fd-chem/src/gateway.rs) |
| `prepare-input` | `fd_chem::prep_adapter`로 외부 프로그램을 실행하고 요청한 역할의 `fdmol-v1`과 PDBQT를 검증한다. protonation, 수소, bond order, charge 결정은 외부 도구의 책임이다. [준비 어댑터](../crates/fd-chem/src/prep_adapter.rs) |
| `rescore`, FD-012.01/.02 | 완료된 `dock`의 최종 pose를 `fd_scoring::rescore`의 `fd-rescore-batch-v1` subprocess로 평가한다. pose ID, 외부 점수 방향과 단위를 확인하고 empirical 점수를 별도로 보존한다. 학습된 외부 모델 가중치는 구현되어 있지 않다. [Rescore 계약](../crates/fd-scoring/src/rescore.rs) |
| `score-pair --ad4`, FD-014.03/.04 | `--ad4-a TYPE --ad4-b TYPE --distance ANGSTROM`으로 `fd_scoring::ad4`의 AD4.2 CPU pair energy와 gradient를 계산한다. 라이브러리는 조합 가능한 CPU term 7개도 제공한다. AD4 GPU grid와 docking은 구현되어 있지 않다. [AD4](../crates/fd-scoring/src/ad4.rs), [custom terms](../crates/fd-scoring/src/custom.rs) |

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
- 후속 작업은 FD-003.04의 남은 비교, 더 넓은 FD-009 quality/time 평가,
  FD-011 물리 GPU 2대 이상 검증과 CLI 작업 분배다.
  프로젝트 라이선스 결정(`D-015`/`Q-019`)과 배포는 열려 있다.
  [작업 상태표](implementation-plan.md#task-graph)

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
