# CLI 구현 인계

기준일: 2026-12-01. 이 문서는 로컬 CLI 코딩 에이전트가 현재 저장소를 읽고
다음 구현을 바로 시작하기 위한 지시문이다.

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

> 2026-12-02: FD-001은 `fdmol-v1` 범위에서 구현했고 owner 검토를 기다린다
> ([근거](implementation-plan.md#fd-001-completion-note)).
> `cargo run -p fd-cli -- inspect-prepared fixtures/two_torsion_ligand.fdmol`로
> 확인한다. 아래 지시문은 FD-001의 원래 작업 지시로 남긴다. 승인 후 다음 작업은
> FD-002이며, 지시문은 [implementation-plan.md](implementation-plan.md)를 따른다.

```text
FerrumDock의 AGENTS.md, README.md, docs/chemistry-and-scoring.md,
docs/architecture.md, docs/implementation-plan.md를 읽고 현재 코드를 확인해라.

목표는 FD-001의 prepared-molecule 입력·원자 타입·provenance 계약을 완성하는 것이다.
현재 fd-chem의 atom-record 파서와 type registry가 전체 분자 importer인지 착각하지 마라.
원소, 파일의 AD 타입, 결합으로 결정하는 XS 타입, scoring 반지름/feature를 분리해라.
PDBQT에서 보존한 원자 ID와 SDF/sidecar의 결합·수소·전하·방향족성 정보를 대응시켜라.
사용한 preparation 도구/버전/옵션/입력 해시를 기록하고, unknown 타입이나 정보가
부족한 분자를 임의로 carbon/zero-charge/acceptor로 바꾸지 마라.

작은 prepared fixture의 입력부터 normalized molecule까지를 구현한다.
ROOT/BRANCH/TORSDOF, rigid group, torsion subtree, exclusions는 정의된 범위에서
검증하고, 미지원 macrocycle/flexible receptor 등은 명시적 오류를 내라.
전체 chemistry toolkit이나 전체 CPU docking을 새로 만드는 것은 범위가 아니다.

검증: atom identity round-trip, 잘못된 타입/전하/인덱스, malformed torsion tree,
수소 정책, type assignment와 예상 radius/feature, unsupported chemistry.
수치 reference 및 CLI의 기존 테스트도 실행하고 문서에 실제 지원 범위를 갱신해라.
FD-001 완료를 증명할 수 있을 때만 상태를 바꾸고 FD-002로 넘어가라.
CUDA prototype은 FD-004에서 시작하며 그 전의 source/test 계약을 사용한다.
실제 docking/CUDA speedup/GNINA parity가 검증됐다고 주장하지 마라.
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

각 단계의 상세 완료 기준은 [implementation-plan.md](implementation-plan.md)에 있다.
현재 CLI 이름이나 enum이 존재한다는 사실은 해당 단계의 완료 증거가 아니다.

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
