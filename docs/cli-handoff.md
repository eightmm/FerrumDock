# CLI 구현 인계

기준일: 2026-12-01. 이 문서는 로컬 CLI 코딩 에이전트가 현재 저장소를 읽고
다음 구현을 바로 시작하기 위한 지시문이다.

전체 탐색은 [문서 목차](README.md), 실제 작업 선택은
[60개 세부 작업 백로그](implementation-backlog.md)를 기준으로 한다.
[결정이 필요한 항목](open-decisions.md)은 확정 방향과 구분한 구현 초안이다.
이번 문서 보강으로 FD-001 이후의 구현 완료 상태가 바뀌지는 않는다.

## 현재 결정

FerrumDock의 첫 목표는 **empirical scoring을 이용하는 도킹의 CUDA 가속**이다.
Rust는 입력 검증·자원 관리·스케줄링을 맡고, CUDA C++는 계산을 맡는다.
새 AI 모델, neural-guided search, UI는 현재 범위에 포함하지 않는다.

Scoring function과 optimizer 교체는 설계 경계로 확보한다. 기본 hot loop는
native CUDA에서 실행하고, 외부 모델은 이후 명시적 batch 경계에서 연결한다.
BFGS를 기준으로 두고 L-BFGS, line search 변경, ADADELTA를 각각 비교한다.
CLS·geometric preconditioning·hybrid 조합을 기본 성능 개선으로 가정하지 않는다.

## 지금 실행할 명령

```bash
git clone https://github.com/eightmm/FerrumDock.git
cd FerrumDock
cargo test --workspace --locked --offline
cargo run -p fd-cli -- status
cargo run -p fd-cli -- atom-types
cargo run -p fd-cli -- inspect-pdbqt examples/atom-records.pdbqt
cargo run -p fd-cli -- --help
cargo run -p fd-cli -- plan --backend cuda --scoring vina --optimizer bfgs
cargo run -p fd-cli -- score-pair --distance 4.0 --hydrophobic
cargo run -p fd-cli -- score-pair --distance 3.4 --xs-a N_D --xs-b O_A
cargo run -p fd-cli -- demo
```

Rust toolchain 설치에는 네트워크가 필요할 수 있다. 설치 후 workspace 자체는
외부 crate 없이 offline 빌드 가능하다. 지금의 `plan`은 설계 설정 출력이고
`demo`는 CPU 수치 예제다. `dock`은 실제 분자 도킹이 구현될 때까지 오류를 낸다.

## 다음 세션에 전달할 작업 지시문

> 2026-12-02 (`fd-002-003-spec-align`): FD-002와 FD-003의 CPU 기준 구현이 있고
> FD-004a prototype 코드가 있다. 다음 작업은 아래 원문이 아니라
> [implementation-plan.md](implementation-plan.md#task-graph)의 상태표를 따른다.
> FD-003.04는 crystal pose 점수 비교만 했고 per-term/gradient 비교는 남았다.

> 2026-12-02: FD-001은 `fdmol-v1` 범위에서 구현했고 owner 검토를 기다린다
> ([근거](implementation-plan.md#fd-001-completion-note)).
> `cargo run -p fd-cli -- inspect-prepared fixtures/two_torsion_ligand.fdmol`로
> 확인한다. 아래 지시문은 FD-001의 원래 작업 지시로 남긴다. 승인 후 다음 작업은
> FD-002이며, 지시문은 [implementation-plan.md](implementation-plan.md)를 따른다.

```text
FerrumDock의 AGENTS.md, README.md, docs/README.md,
docs/implementation-plan.md, docs/implementation-backlog.md를 읽고 현재 코드를 확인해라.

다음 목표는 FD-001.01: prepared-molecule 스키마와 stable atom map이다.
docs/prepared-input-spec.md의 제안 스키마와 docs/chemistry-and-scoring.md를 읽고,
docs/open-decisions.md의 Q-001에 해당하는 선택을 구현 근거와 함께 확정하거나 수정해라.
작은 일관된 단위로 타입·필드 검증·source/internal/output 대응을 구현해라.
이 JSON 스키마가 현재 CLI에서 이미 지원된다고 가정하지 마라.

원소, raw AD 타입, topology로 결정하는 XS 타입, scoring parameter를 분리해라.
준비된 PDBQT와 authoritative graph sidecar의 대응, formal/partial charge,
explicit/merged hydrogen, source hash와 preparation provenance를 보존해라.
unknown 정보를 임의로 carbon/zero-charge/neutral/acceptor로 바꾸지 마라.
bare PDBQT의 connectivity 추정은 별도 호환 profile이며 strict 입력의 자동 fallback이 아니다.

검증: valid/invalid schema, 필수·미지 필드, version/profile 거절, duplicate/dangling ID,
noncontiguous serial, atom identity round-trip과 deterministic serialization 계약.
변경한 코드에 필요한 기존/추가 검증을 실행하고 실제 지원 범위와 완료 증거를 남겨라.

FD-001.02~.06은 whole-file parser, chemistry validation, contextual typing,
rigid/torsion 구조, molecule fixture를 순서대로 완성하는 다음 작업이다.
스키마만으로 FD-001 전체를 완료 처리하지 마라. 현재 atom-record 파서도 전체 importer가 아니다.
전체 chemistry toolkit이나 전체 CPU docking을 새로 만드는 것은 범위가 아니다.
routine 설계 선택은 해당 작업 안에서 결정하고 이유를 기록해라.
FD-001.01이 이미 증명 가능하게 완료됐다면 다음 eligible 세부 작업을 선택해라.
CUDA prototype은 FD-004에서 시작한다. 실제 docking/CUDA speedup/GNINA parity를
검증한 것처럼 쓰거나 AI integration을 시작하지 마라.
```

## 구현 순서와 완료 증거

| 단계 | 실제 산출물 | 통과 조건 |
| --- | --- | --- |
| FD-001 | Prepared molecule·타입·topology·provenance | 원자 대응 보존, 명시적 chemistry 정책, 잘못된 입력 거절 |
| FD-002 | Rigid/torsion 좌표 변환과 gradient projection | 거리 보존, subtree 일치, finite-difference 검사 |
| FD-003 | CPU molecular objective·grid reference | terms/exclusions/보간 미분 일치, 고정 upstream fixture 비교 |
| FD-004 | 작은 CUDA energy/gradient prototype | CPU와 수치 일치, batch별 timing, 실제 GPU profile |
| FD-005 | 가속 가능성 판단 보고 | correctness와 병목을 근거로 진행/수정 결정 |
| FD-006~008 | GPU optimizer·search·실제 CLI | 유효 pose 출력, 정확도·처리량·실패율을 함께 검증 |
| FD-009/010 | Optimizer 비교·한 receptor batch screening | 변경 요인 분리, 같은 effort, end-to-end 이점 |
| FD-013 | 지원 가능한 첫 배포 | 실제 환경 matrix, 설치·실패 처리, version/license·재현성 |
| FD-011/012/014 | Multi-GPU·외부 rescoring·추가 empirical SF | 선행 기준선과 별도 우선순위, 각 기능의 수치·실행 계약 |

각 단계의 상세 완료 기준은 [implementation-plan.md](implementation-plan.md)에 있다.
세부 작업 ID·의존성·구현 위치·완료 증거는
[implementation-backlog.md](implementation-backlog.md)에 있다.
현재 CLI 이름이나 enum이 존재한다는 사실은 해당 단계의 완료 증거가 아니다.

## 작업별로 추가로 읽을 문서

| 작업 | 상세 문서 |
| --- | --- |
| 입력/파싱/원자 대응 | [Prepared input](prepared-input-spec.md), [Chemistry/scoring](chemistry-and-scoring.md) |
| 좌표/미분/MC/후보 관리 | [Pose and search](search-and-pose-spec.md) |
| CUDA ABI/메모리/스트림/재시도 | [CUDA backend](cuda-backend-spec.md) |
| Scorer 교체/나중의 외부 모델 | [Scoring extensions](scoring-extension-spec.md) |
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
Uni-Dock의 paired_batch도 비교 대상으로 포함한다. 연구 아이디어는 검증 후 기본값으로
선정하고, AI 확장 구현은 도킹 가속 기준선을 확보한 뒤 별도 작업으로 진행한다.
